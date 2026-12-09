"""Optional Triton kernels for SIGReg (Epps-Pulley) with automatic pure-PyTorch fallback.

Fuses the Epps-Pulley characteristic-function statistic used by `SIGReg` (LeJEPA / LeWM):

    EP = (N / M) * sum_{m, k} w_k * ((mean_n cos(p_{n,m} t_k) - phi_k)^2
                                    + (mean_n sin(p_{n,m} t_k))^2)

Two CUDA Triton execution paths are provided:
- **Uniform-grid phasor recurrence + Split-N** (`uniform_step=dt`, `2 <= K <= 65`, the default for
  trapezoid Epps-Pulley `t_k = k * dt`): loads each projection tile once, evaluates `(cos, sin)`
  once at `dt`, and steps through `k = 2 .. K-1` via pure FP32 FMA complex multiplications
  (`e^{i k dt p} = (e^{i dt p})^k`), splitting `N` across CTAs in forward to saturate GPU SMs.
- **General arbitrary-knot kernel** (`uniform_step=None`, e.g. Gauss-Hermite nodes): streams over
  `N` per `(m_tile, k)` in registers and recomputes `cos`/`sin` analytically in backward.

On CPU or when Triton is not installed, falls back automatically to exact pure-PyTorch FP32.
"""

from __future__ import annotations

from typing import Any

import torch

from cleanjepa.accel import disable_autocast

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_MAX_PHASOR_KNOTS = 65


def _sigreg_epps_pulley_pytorch(
    proj: torch.Tensor,
    t: torch.Tensor,
    weights: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference Epps-Pulley statistic on `(N, M)` 1D projections."""
    proj_f = proj.float()
    t_f = t.float()
    w_f = weights.float()
    phi_f = phi.float()
    # (N, M, K)
    x_t = proj_f.unsqueeze(-1) * t_f
    err = (x_t.cos().mean(dim=0) - phi_f).square() + x_t.sin().mean(dim=0).square()  # (M, K)
    statistic = (err @ w_f) * proj_f.size(0)  # (M,)
    return statistic.mean()


def _sigreg_epps_pulley_analytic_backward(
    proj: torch.Tensor,
    diff_cos: torch.Tensor,
    mean_sin: torch.Tensor,
    t: torch.Tensor,
    weights: torch.Tensor,
    grad_out: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form backward of Epps-Pulley w.r.t. `(N, M)` projections (matches Triton bwd).

    Derivative derivation:
        dL / dp_{n,m} = (2 / M) * sum_k (w_k * t_k) *
                        (mean_sin_{m,k} * cos(p_{n,m} * t_k) - diff_cos_{m,k} * sin(p_{n,m} * t_k))
    Notice the factor N in L and 1 / N in the empirical mean cancel identically.
    """
    proj_f = proj.float()
    t_f = t.float()
    wt = weights.float() * t_f  # (K,)
    angle = proj_f.unsqueeze(-1) * t_f  # (N, M, K)
    term = mean_sin.unsqueeze(0) * angle.cos() - diff_cos.unsqueeze(0) * angle.sin()
    grad_proj = (term * wt).sum(dim=-1) * (grad_out.float() * (2.0 / proj_f.size(1)))
    return grad_proj.to(proj.dtype)


if HAS_TRITON:

    @triton.jit
    def _sigreg_epps_pulley_triton(
        proj_ptr,
        t_ptr,
        weights_ptr,
        phi_ptr,
        diff_cos_ptr,
        mean_sin_ptr,
        err_w_ptr,
        n_samples,
        n_proj,
        stride_pn,
        stride_pm,
        stride_om,
        stride_ok,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """General fused Triton forward kernel for arbitrary (possibly non-uniform) knots `t`."""
        pid_m = tl.program_id(axis=0)
        pid_k = tl.program_id(axis=1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < n_proj

        t_k = tl.load(t_ptr + pid_k).to(tl.float32)
        w_k = tl.load(weights_ptr + pid_k).to(tl.float32)
        phi_k = tl.load(phi_ptr + pid_k).to(tl.float32)

        sum_cos = tl.zeros((BLOCK_M,), dtype=tl.float32)
        sum_sin = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for n_start in range(0, n_samples, BLOCK_N):
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < n_samples
            mask_nm = n_mask[:, None] & m_mask[None, :]
            p = tl.load(
                proj_ptr + n_offs[:, None] * stride_pn + m_offs[None, :] * stride_pm,
                mask=mask_nm,
                other=0.0,
            ).to(tl.float32)
            angle = p * t_k
            # Out-of-bounds lanes have angle=0 -> cos(0)=1, so mask both cos and sin before sum.
            c = tl.where(mask_nm, tl.cos(angle), 0.0)
            s = tl.where(mask_nm, tl.sin(angle), 0.0)
            sum_cos += tl.sum(c, axis=0)
            sum_sin += tl.sum(s, axis=0)

        inv_n = 1.0 / n_samples
        diff_c = sum_cos * inv_n - phi_k
        mean_s = sum_sin * inv_n
        err_w = (diff_c * diff_c + mean_s * mean_s) * w_k

        out_offs = m_offs * stride_om + pid_k * stride_ok
        tl.store(diff_cos_ptr + out_offs, diff_c, mask=m_mask)
        tl.store(mean_sin_ptr + out_offs, mean_s, mask=m_mask)
        tl.store(err_w_ptr + out_offs, err_w, mask=m_mask)

    @triton.jit
    def _sigreg_epps_pulley_bwd_triton(
        proj_ptr,
        diff_cos_ptr,
        mean_sin_ptr,
        t_ptr,
        weights_ptr,
        grad_out_ptr,
        grad_proj_ptr,
        n_samples,
        n_proj,
        n_knots,
        stride_pn,
        stride_pm,
        stride_om,
        stride_ok,
        stride_gn,
        stride_gm,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """General fused Triton backward kernel for arbitrary (possibly non-uniform) knots `t`."""
        pid_n = tl.program_id(axis=0)
        pid_m = tl.program_id(axis=1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_mask = n_offs < n_samples
        m_mask = m_offs < n_proj
        mask_nm = n_mask[:, None] & m_mask[None, :]

        p = tl.load(
            proj_ptr + n_offs[:, None] * stride_pn + m_offs[None, :] * stride_pm,
            mask=mask_nm,
            other=0.0,
        ).to(tl.float32)

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k in range(0, n_knots):
            t_k = tl.load(t_ptr + k).to(tl.float32)
            w_k = tl.load(weights_ptr + k).to(tl.float32)
            wt_k = w_k * t_k
            ok_offs = m_offs * stride_om + k * stride_ok
            diff_c = tl.load(diff_cos_ptr + ok_offs, mask=m_mask, other=0.0).to(tl.float32)
            mean_s = tl.load(mean_sin_ptr + ok_offs, mask=m_mask, other=0.0).to(tl.float32)
            angle = p * t_k
            acc += wt_k * (mean_s[None, :] * tl.cos(angle) - diff_c[None, :] * tl.sin(angle))

        grad_out = tl.load(grad_out_ptr).to(tl.float32)
        scale = grad_out * (2.0 / n_proj)
        tl.store(
            grad_proj_ptr + n_offs[:, None] * stride_gn + m_offs[None, :] * stride_gm,
            acc * scale,
            mask=mask_nm,
        )

    @triton.jit
    def _sigreg_phasor_fwd_triton(
        proj_ptr,
        dt,
        part_cos_ptr,
        part_sin_ptr,
        n_samples,
        n_proj,
        stride_pn,
        stride_pm,
        stride_os,
        stride_om,
        stride_ok,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        N_KNOTS: tl.constexpr,
        K_PAD: tl.constexpr,
        SPLIT_N: tl.constexpr,
    ) -> None:
        """Fused Split-N forward kernel using Euler phasor recurrence for uniform `t_k = k * dt`."""
        pid_m = tl.program_id(axis=0)
        pid_s = tl.program_id(axis=1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < n_proj

        n_per_split = tl.cdiv(n_samples, SPLIT_N)
        n_begin = pid_s * n_per_split
        n_end = tl.minimum(n_begin + n_per_split, n_samples)

        k_offs = tl.arange(0, K_PAD)
        # Accumulate non-zero knots k = 1 .. N_KNOTS - 1 into row index (k - 1).
        sum_cos = tl.zeros((K_PAD, BLOCK_M), dtype=tl.float32)
        sum_sin = tl.zeros((K_PAD, BLOCK_M), dtype=tl.float32)

        for n_start in range(n_begin, n_end, BLOCK_N):
            n_offs = n_start + tl.arange(0, BLOCK_N)
            n_mask = n_offs < n_end
            mask_nm = n_mask[:, None] & m_mask[None, :]
            p = tl.load(
                proj_ptr + n_offs[:, None] * stride_pn + m_offs[None, :] * stride_pm,
                mask=mask_nm,
                other=0.0,
            ).to(tl.float32)
            mf = mask_nm.to(tl.float32)

            # One SFU (cos, sin) pair at dt; masking by mf zeroes padded lanes for all k >= 1.
            a1 = p * dt
            c1 = tl.cos(a1) * mf
            s1 = tl.sin(a1) * mf
            c = c1
            s = s1

            for k in tl.static_range(1, N_KNOTS):
                if k > 1:
                    cn = c * c1 - s * s1
                    sn = s * c1 + c * s1
                    c = cn
                    s = sn
                vc = tl.sum(c, axis=0)
                vs = tl.sum(s, axis=0)
                km = (k_offs == (k - 1))[:, None]
                sum_cos += tl.where(km, vc[None, :], 0.0)
                sum_sin += tl.where(km, vs[None, :], 0.0)

        k_store = k_offs + 1
        k_mask = k_store < N_KNOTS
        out_offs = pid_s * stride_os + m_offs[None, :] * stride_om + k_store[:, None] * stride_ok
        out_mask = k_mask[:, None] & m_mask[None, :]
        tl.store(part_cos_ptr + out_offs, sum_cos, mask=out_mask)
        tl.store(part_sin_ptr + out_offs, sum_sin, mask=out_mask)

    @triton.jit
    def _sigreg_phasor_reduce_triton(
        part_cos_ptr,
        part_sin_ptr,
        weights_ptr,
        phi_ptr,
        diff_cos_ptr,
        mean_sin_ptr,
        err_w_ptr,
        n_samples,
        n_proj,
        stride_ps,
        stride_pm,
        stride_pk,
        stride_om,
        stride_ok,
        BLOCK_M: tl.constexpr,
        SPLIT_N: tl.constexpr,
    ) -> None:
        """Fuse Split-N partial reduction and `(diff_cos, mean_sin, err_w)` into one kernel."""
        pid_m = tl.program_id(axis=0)
        pid_k = tl.program_id(axis=1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < n_proj

        if pid_k == 0:
            diff_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
            mean_s = tl.zeros((BLOCK_M,), dtype=tl.float32)
            err_w = tl.zeros((BLOCK_M,), dtype=tl.float32)
        else:
            sum_c = tl.zeros((BLOCK_M,), dtype=tl.float32)
            sum_s = tl.zeros((BLOCK_M,), dtype=tl.float32)
            base_mk = m_offs * stride_pm + pid_k * stride_pk
            for s in tl.static_range(0, SPLIT_N):
                offs = s * stride_ps + base_mk
                sum_c += tl.load(part_cos_ptr + offs, mask=m_mask, other=0.0).to(tl.float32)
                sum_s += tl.load(part_sin_ptr + offs, mask=m_mask, other=0.0).to(tl.float32)
            inv_n = 1.0 / n_samples
            phi_k = tl.load(phi_ptr + pid_k).to(tl.float32)
            w_k = tl.load(weights_ptr + pid_k).to(tl.float32)
            diff_c = sum_c * inv_n - phi_k
            mean_s = sum_s * inv_n
            err_w = (diff_c * diff_c + mean_s * mean_s) * w_k

        out_offs = m_offs * stride_om + pid_k * stride_ok
        tl.store(diff_cos_ptr + out_offs, diff_c, mask=m_mask)
        tl.store(mean_sin_ptr + out_offs, mean_s, mask=m_mask)
        tl.store(err_w_ptr + out_offs, err_w, mask=m_mask)

    @triton.jit
    def _sigreg_phasor_bwd_triton(
        proj_ptr,
        diff_cos_ptr,
        mean_sin_ptr,
        weights_ptr,
        grad_out_ptr,
        grad_proj_ptr,
        dt,
        n_samples,
        n_proj,
        n_knots,
        stride_pn,
        stride_pm,
        stride_om,
        stride_ok,
        stride_gn,
        stride_gm,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """Fused analytical backward kernel using Euler phasor recurrence for `t_k = k * dt`."""
        pid_n = tl.program_id(axis=0)
        pid_m = tl.program_id(axis=1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_mask = n_offs < n_samples
        m_mask = m_offs < n_proj
        mask_nm = n_mask[:, None] & m_mask[None, :]

        p = tl.load(
            proj_ptr + n_offs[:, None] * stride_pn + m_offs[None, :] * stride_pm,
            mask=mask_nm,
            other=0.0,
        ).to(tl.float32)

        a1 = p * dt
        c1 = tl.cos(a1)
        s1 = tl.sin(a1)
        c = c1
        s = s1

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        # k = 0 has t_0 = 0 -> w_0 * t_0 = 0, so start directly at k = 1.
        for k in range(1, n_knots):
            if k > 1:
                cn = c * c1 - s * s1
                sn = s * c1 + c * s1
                c = cn
                s = sn
            wt_k = tl.load(weights_ptr + k).to(tl.float32) * (k * dt)
            ok_offs = m_offs * stride_om + k * stride_ok
            diff_c = tl.load(diff_cos_ptr + ok_offs, mask=m_mask, other=0.0).to(tl.float32)
            mean_s = tl.load(mean_sin_ptr + ok_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc += wt_k * (mean_s[None, :] * c - diff_c[None, :] * s)

        grad_out = tl.load(grad_out_ptr).to(tl.float32)
        scale = grad_out * (2.0 / n_proj)
        tl.store(
            grad_proj_ptr + n_offs[:, None] * stride_gn + m_offs[None, :] * stride_gm,
            acc * scale,
            mask=mask_nm,
        )

else:  # pragma: no cover - CPU / non-Triton environments
    _sigreg_epps_pulley_triton: Any = None
    _sigreg_epps_pulley_bwd_triton: Any = None
    _sigreg_phasor_fwd_triton: Any = None
    _sigreg_phasor_reduce_triton: Any = None
    _sigreg_phasor_bwd_triton: Any = None


class _FusedSIGRegEppsPulleyFn(torch.autograd.Function):
    """Autograd bridge connecting Triton Epps-Pulley forward and analytical backward kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        proj: torch.Tensor,
        t: torch.Tensor,
        weights: torch.Tensor,
        phi: torch.Tensor,
        uniform_step: float | None,
    ) -> torch.Tensor:
        proj_f = proj.float().contiguous()
        t_f = t.float().contiguous()
        w_f = weights.float().contiguous()
        phi_f = phi.float().contiguous()
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()

        block_n, block_m = 64, 32
        use_phasor = uniform_step is not None and 2 <= n_knots <= _MAX_PHASOR_KNOTS

        diff_cos = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        mean_sin = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        err_w = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)

        with torch.cuda.device(proj_f.device):
            if use_phasor:
                assert uniform_step is not None
                num_m_tiles = triton.cdiv(n_proj, block_m)
                max_splits = max(1, n_samples // (block_n * 4))
                split_n = min(max_splits, 8, max(1, triton.cdiv(512, num_m_tiles)))
                k_pad = max(2, triton.next_power_of_2(n_knots - 1))

                part_cos = torch.empty(
                    (split_n, n_proj, n_knots), device=proj_f.device, dtype=torch.float32
                )
                part_sin = torch.empty(
                    (split_n, n_proj, n_knots), device=proj_f.device, dtype=torch.float32
                )
                _sigreg_phasor_fwd_triton[(num_m_tiles, split_n)](
                    proj_f,
                    float(uniform_step),
                    part_cos,
                    part_sin,
                    n_samples,
                    n_proj,
                    proj_f.stride(0),
                    proj_f.stride(1),
                    part_cos.stride(0),
                    part_cos.stride(1),
                    part_cos.stride(2),
                    BLOCK_N=block_n,
                    BLOCK_M=block_m,
                    N_KNOTS=n_knots,
                    K_PAD=k_pad,
                    SPLIT_N=split_n,
                )
                reduce_bm = 64
                _sigreg_phasor_reduce_triton[(triton.cdiv(n_proj, reduce_bm), n_knots)](
                    part_cos,
                    part_sin,
                    w_f,
                    phi_f,
                    diff_cos,
                    mean_sin,
                    err_w,
                    n_samples,
                    n_proj,
                    part_cos.stride(0),
                    part_cos.stride(1),
                    part_cos.stride(2),
                    diff_cos.stride(0),
                    diff_cos.stride(1),
                    BLOCK_M=reduce_bm,
                    SPLIT_N=split_n,
                )
            else:
                grid = (triton.cdiv(n_proj, block_m), n_knots)
                _sigreg_epps_pulley_triton[grid](
                    proj_f,
                    t_f,
                    w_f,
                    phi_f,
                    diff_cos,
                    mean_sin,
                    err_w,
                    n_samples,
                    n_proj,
                    proj_f.stride(0),
                    proj_f.stride(1),
                    diff_cos.stride(0),
                    diff_cos.stride(1),
                    BLOCK_N=block_n,
                    BLOCK_M=block_m,
                )

        ctx.save_for_backward(proj_f, diff_cos, mean_sin, t_f, w_f)
        ctx.proj_dtype = proj.dtype
        ctx.uniform_step = float(uniform_step) if use_phasor and uniform_step is not None else None
        return err_w.sum() * (float(n_samples) / float(n_proj))

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        proj_f, diff_cos, mean_sin, t_f, w_f = ctx.saved_tensors
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()
        grad_out_f = grad_output.float().contiguous()
        grad_proj = torch.empty_like(proj_f)

        block_n, block_m = 64, 32
        grid = (triton.cdiv(n_samples, block_n), triton.cdiv(n_proj, block_m))
        with torch.cuda.device(proj_f.device):
            if ctx.uniform_step is not None:
                _sigreg_phasor_bwd_triton[grid](
                    proj_f,
                    diff_cos,
                    mean_sin,
                    w_f,
                    grad_out_f,
                    grad_proj,
                    ctx.uniform_step,
                    n_samples,
                    n_proj,
                    n_knots,
                    proj_f.stride(0),
                    proj_f.stride(1),
                    diff_cos.stride(0),
                    diff_cos.stride(1),
                    grad_proj.stride(0),
                    grad_proj.stride(1),
                    BLOCK_N=block_n,
                    BLOCK_M=block_m,
                )
            else:
                _sigreg_epps_pulley_bwd_triton[grid](
                    proj_f,
                    diff_cos,
                    mean_sin,
                    t_f,
                    w_f,
                    grad_out_f,
                    grad_proj,
                    n_samples,
                    n_proj,
                    n_knots,
                    proj_f.stride(0),
                    proj_f.stride(1),
                    diff_cos.stride(0),
                    diff_cos.stride(1),
                    grad_proj.stride(0),
                    grad_proj.stride(1),
                    BLOCK_N=block_n,
                    BLOCK_M=block_m,
                )
        return grad_proj.to(ctx.proj_dtype), None, None, None, None


def fused_sigreg_epps_pulley(
    proj: torch.Tensor,
    t: torch.Tensor,
    weights: torch.Tensor,
    phi: torch.Tensor,
    *,
    use_triton: bool = True,
    uniform_step: float | None = None,
) -> torch.Tensor:
    """Compute the SIGReg Epps-Pulley statistic on 1D projections with optional Triton fusion.

    Always computes in FP32 even under AMP (`disable_autocast`). When `use_triton=True`,
    `HAS_TRITON` is True, and `proj` is on CUDA, uses the Euler phasor recurrence + Split-N
    kernel if `uniform_step` is given (for uniform knots `t_k = k * uniform_step`, `2 <= K <= 65`),
    or the general arbitrary-knot Triton kernel otherwise. Falls back automatically to exact
    pure-PyTorch FP32 on CPU or when Triton is unavailable.

    Args:
        proj: Projected embeddings of shape `(N, M)` (samples `N`, projections `M`) or
            `(G, N, M)` (groups `G`, samples `N`, projections `M`, folded to `(N, G * M)`).
        t: Quadrature knots of shape `(K,)`.
        weights: Quadrature weights of shape `(K,)`.
        phi: Target standard-normal characteristic function values `exp(-t^2 / 2)` of shape `(K,)`.
        use_triton: Use the Triton kernel on CUDA when Triton is installed.
        uniform_step: Optional positive spacing `dt` when `t` is a uniform grid `t_k = k * dt`
            starting at `t_0 = 0` (enables the 1-trig-call phasor recurrence fast path with zero
            CPU-GPU synchronization).

    Returns:
        Scalar FP32 Epps-Pulley statistic matching `SIGReg._epps_pulley`.

    Raises:
        ValueError: Invalid tensor ranks, empty axes, mismatched lengths, or non-positive
            `uniform_step`.
    """
    if proj.ndim == 2:
        proj_2d = proj
    elif proj.ndim == 3:
        G, N, M = proj.shape
        proj_2d = proj.transpose(0, 1).reshape(N, G * M)  # (N, G * M)
    else:
        raise ValueError(
            f"Expected 2D (N, M) or 3D (G, N, M) proj tensor, got shape {tuple(proj.shape)}."
        )

    if proj_2d.size(0) < 1 or proj_2d.size(1) < 1:
        raise ValueError(f"proj dimensions must be non-empty, got shape {tuple(proj.shape)}.")
    if t.ndim != 1 or weights.ndim != 1 or phi.ndim != 1:
        raise ValueError("t, weights, and phi must be 1D tensors of shape (K,).")
    if not (t.numel() == weights.numel() == phi.numel()) or t.numel() < 1:
        raise ValueError(
            f"t, weights, and phi must have the same non-zero length, got "
            f"{t.numel()}, {weights.numel()}, {phi.numel()}."
        )
    if uniform_step is not None and uniform_step <= 0.0:
        raise ValueError(f"uniform_step must be positive, got {uniform_step}.")

    with disable_autocast(proj_2d.device):
        if use_triton and HAS_TRITON and proj_2d.is_cuda:
            return _FusedSIGRegEppsPulleyFn.apply(proj_2d, t, weights, phi, uniform_step)
        return _sigreg_epps_pulley_pytorch(proj_2d, t, weights, phi)
