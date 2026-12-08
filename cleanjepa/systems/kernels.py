"""Optional Triton kernels with automatic pure-PyTorch fallbacks.

Fuses the Epps-Pulley characteristic-function statistic used by `SIGReg` (LeJEPA / LeWM):

    EP = (N / M) * sum_{m, k} w_k * ((mean_n cos(p_{n,m} t_k) - phi_k)^2
                                    + (mean_n sin(p_{n,m} t_k))^2)

Eager PyTorch materializes `(N, M, K)` tensors for `p * t`, `cos`, and `sin` in HBM for both
forward and backward. The Triton forward and analytical backward kernels stream over `N` and `K`
in registers, storing only `(M, K)` empirical characteristic-function means between forward and
backward. On CPU or when Triton is not installed, `fused_sigreg_epps_pulley` falls back
automatically to the exact pure-PyTorch FP32 reference path.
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
    # Broadcast diff_cos / mean_sin: (1, M, K)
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
        """Fused Triton forward kernel computing `(M, K)` empirical CF errors in registers."""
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
        """Fused Triton backward kernel computing `dL/dproj` directly from `(M, K)` CF means."""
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

else:  # pragma: no cover - CPU / non-Triton environments
    _sigreg_epps_pulley_triton: Any = None
    _sigreg_epps_pulley_bwd_triton: Any = None


class _FusedSIGRegEppsPulleyFn(torch.autograd.Function):
    """Autograd bridge connecting the Triton Epps-Pulley forward and analytical backward kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        proj: torch.Tensor,
        t: torch.Tensor,
        weights: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        proj_f = proj.float().contiguous()
        t_f = t.float().contiguous()
        w_f = weights.float().contiguous()
        phi_f = phi.float().contiguous()
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()

        diff_cos = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        mean_sin = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        err_w = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)

        block_n, block_m = 64, 32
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
        return err_w.sum() * (float(n_samples) / float(n_proj))

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        proj_f, diff_cos, mean_sin, t_f, w_f = ctx.saved_tensors
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()
        grad_out_f = grad_output.float().contiguous()
        grad_proj = torch.empty_like(proj_f)

        block_n, block_m = 64, 32
        grid = (triton.cdiv(n_samples, block_n), triton.cdiv(n_proj, block_m))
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
        return grad_proj.to(ctx.proj_dtype), None, None, None


def fused_sigreg_epps_pulley(
    proj: torch.Tensor,
    t: torch.Tensor,
    weights: torch.Tensor,
    phi: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute the SIGReg Epps-Pulley statistic on 1D projections with optional Triton fusion.

    Always computes in FP32 even under AMP (`disable_autocast`). Uses the fused Triton kernel
    when `use_triton=True`, `HAS_TRITON` is True, and `proj` is on CUDA; otherwise falls back
    automatically to the exact pure-PyTorch FP32 implementation.

    Args:
        proj: Projected embeddings of shape `(N, M)` (samples `N`, projections `M`) or
            `(G, N, M)` (groups `G`, samples `N`, projections `M`, folded to `(N, G * M)`).
        t: Quadrature knots of shape `(K,)`.
        weights: Quadrature weights of shape `(K,)`.
        phi: Target standard-normal characteristic function values `exp(-t^2 / 2)` of shape `(K,)`.
        use_triton: Use the Triton kernel on CUDA when Triton is installed.

    Returns:
        Scalar FP32 Epps-Pulley statistic matching `SIGReg._epps_pulley`.

    Raises:
        ValueError: Invalid tensor ranks, empty axes, or mismatched quadrature buffer lengths.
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

    with disable_autocast(proj_2d.device):
        if use_triton and HAS_TRITON and proj_2d.is_cuda:
            return _FusedSIGRegEppsPulleyFn.apply(proj_2d, t, weights, phi)
        return _sigreg_epps_pulley_pytorch(proj_2d, t, weights, phi)
