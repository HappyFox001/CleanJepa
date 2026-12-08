"""Optional Triton kernels with automatic pure-PyTorch fallbacks.

1. `fused_sigreg_epps_pulley`: fuses the Epps-Pulley characteristic-function statistic used by
   `SIGReg` (LeJEPA / LeWM):

       EP = (N / M) * sum_{m, k} w_k * ((mean_n cos(p_{n,m} t_k) - phi_k)^2
                                       + (mean_n sin(p_{n,m} t_k))^2)

   Eager PyTorch materializes `(N, M, K)` tensors for `p * t`, `cos`, and `sin` in HBM for both
   forward and backward. The Triton forward and analytical backward kernels stream over `N` and `K`
   in registers, storing only `(M, K)` empirical characteristic-function means between forward and
   backward.

2. `fused_apply_rope` / `fused_apply_rope_qk`: fuses 3D rotary position embeddings (RoPE) for
   `VideoViTEncoder` and `ACPredictor`, rotating Q and K jointly in a single kernel launch directly
   from strided QKV views with exact Jacobian-transpose backward for both interleaved and Meta
   V-JEPA 2 block-repeated (`repeat(..., 2)`) frequency layouts.

On CPU or when Triton is not installed, all kernels fall back automatically to their exact
pure-PyTorch reference implementations.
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


def _normalize_rope_table(table: torch.Tensor, batch: int, seq_len: int) -> tuple[torch.Tensor, bool]:
    """Normalize a RoPE `cos` or `sin` table to contiguous FP32 `(B_c, L, R)` and broadcast flag."""
    if table.ndim == 2:
        t3 = table.unsqueeze(0)  # (1, L, R)
    elif table.ndim == 3:
        t3 = table  # (1|B, L, R)
    elif table.ndim == 4:
        if table.size(1) != 1:
            raise ValueError(
                f"Expected RoPE table head dim == 1, got shape {tuple(table.shape)}."
            )
        t3 = table.squeeze(1)  # (1|B, L, R)
    else:
        raise ValueError(
            f"Expected 2D, 3D, or 4D RoPE table, got shape {tuple(table.shape)}."
        )

    if t3.size(0) not in (1, batch) or t3.size(1) != seq_len:
        raise ValueError(
            f"RoPE table shape {tuple(table.shape)} is incompatible with (B={batch}, L={seq_len})."
        )
    rot_dim = t3.size(2)
    if rot_dim <= 0 or rot_dim % 2 != 0:
        raise ValueError(f"RoPE rot_dim must be a positive even integer, got {rot_dim}.")
    return t3.float().contiguous(), (t3.size(0) == 1)


def _apply_rope_pytorch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Exact pure-PyTorch RoPE matching `cleanjepa.models.vit.apply_rope`."""
    if cos.ndim == 3:
        # Insert head broadcast dim so `(B, L, R)` never aligns onto the head axis.
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rot_dim = cos.size(-1)
    cos_t = cos.to(dtype=x.dtype)
    sin_t = sin.to(dtype=x.dtype)
    x_rot = x[..., :rot_dim]
    x1, x2 = x_rot.unflatten(-1, (-1, 2)).unbind(-1)
    y = torch.stack((-x2, x1), dim=-1).flatten(-2)
    out = x_rot * cos_t + y * sin_t
    if rot_dim < x.size(-1):
        return torch.cat([out, x[..., rot_dim:]], dim=-1)
    return out


if HAS_TRITON:

    @triton.jit
    def _rope_qk_triton(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        seq_len,
        n_heads,
        half_rot,
        rot_dim,
        tail_dim,
        stride_qb,
        stride_qh,
        stride_ql,
        stride_kb,
        stride_kh,
        stride_kl,
        stride_qob,
        stride_qoh,
        stride_qol,
        stride_kob,
        stride_koh,
        stride_kol,
        stride_cs_b,
        stride_cs_l,
        BLOCK_H: tl.constexpr,
        HALF_ROT_PAD: tl.constexpr,
        TAIL_PAD: tl.constexpr,
        HAS_TAIL: tl.constexpr,
        HAS_K: tl.constexpr,
        COS_BROADCAST_B: tl.constexpr,
        IS_BACKWARD: tl.constexpr,
    ) -> None:
        """Fused Triton kernel rotating Q (and optionally K) directly from strided QKV views.

        Forward per pair `(2i, 2i + 1)`:
            y_even = c_even * x_even - s_even * x_odd
            y_odd  = s_odd  * x_even + c_odd  * x_odd
        Backward (exact transpose for both interleaved `c_even == c_odd` and Meta V-JEPA 2
        block-repeated `c_even != c_odd` layouts):
            gx_even =  c_even * gy_even + s_odd  * gy_odd
            gx_odd  = -s_even * gy_even + c_odd  * gy_odd
        """
        pid_bl = tl.program_id(axis=0).to(tl.int64)
        pid_h = tl.program_id(axis=1).to(tl.int64)

        b = pid_bl // seq_len
        pos_idx = pid_bl - b * seq_len
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < n_heads

        pair_offs = tl.arange(0, HALF_ROT_PAD)
        pair_mask = pair_offs < half_rot

        b_cos = 0 if COS_BROADCAST_B else b
        cs_base = b_cos * stride_cs_b + pos_idx * stride_cs_l
        c_even = tl.load(cos_ptr + cs_base + 2 * pair_offs, mask=pair_mask, other=1.0).to(
            tl.float32
        )
        c_odd = tl.load(cos_ptr + cs_base + 2 * pair_offs + 1, mask=pair_mask, other=1.0).to(
            tl.float32
        )
        s_even = tl.load(sin_ptr + cs_base + 2 * pair_offs, mask=pair_mask, other=0.0).to(
            tl.float32
        )
        s_odd = tl.load(sin_ptr + cs_base + 2 * pair_offs + 1, mask=pair_mask, other=0.0).to(
            tl.float32
        )

        mask_2d = h_mask[:, None] & pair_mask[None, :]
        even_idx = 2 * pair_offs[None, :]
        odd_idx = even_idx + 1

        # Rotate Q (reads directly from arbitrary `(B, H, L)` strides with `stride_d == 1`).
        q_in_base = b * stride_qb + h_offs[:, None] * stride_qh + pos_idx * stride_ql
        q_even = tl.load(q_ptr + q_in_base + even_idx, mask=mask_2d, other=0.0).to(tl.float32)
        q_odd = tl.load(q_ptr + q_in_base + odd_idx, mask=mask_2d, other=0.0).to(tl.float32)

        if IS_BACKWARD:
            qo_even = q_even * c_even[None, :] + q_odd * s_odd[None, :]
            qo_odd = -q_even * s_even[None, :] + q_odd * c_odd[None, :]
        else:
            qo_even = q_even * c_even[None, :] - q_odd * s_even[None, :]
            qo_odd = q_odd * c_odd[None, :] + q_even * s_odd[None, :]

        q_out_base = b * stride_qob + h_offs[:, None] * stride_qoh + pos_idx * stride_qol
        tl.store(
            q_out_ptr + q_out_base + even_idx,
            qo_even.to(q_out_ptr.dtype.element_ty),
            mask=mask_2d,
        )
        tl.store(
            q_out_ptr + q_out_base + odd_idx,
            qo_odd.to(q_out_ptr.dtype.element_ty),
            mask=mask_2d,
        )
        if HAS_TAIL:
            tail_offs = tl.arange(0, TAIL_PAD)
            tail_mask = h_mask[:, None] & (tail_offs[None, :] < tail_dim)
            q_tail = tl.load(q_ptr + q_in_base + rot_dim + tail_offs[None, :], mask=tail_mask)
            tl.store(q_out_ptr + q_out_base + rot_dim + tail_offs[None, :], q_tail, mask=tail_mask)

        # Optionally rotate K in the same kernel launch, reusing `(c, s)` already in registers.
        if HAS_K:
            k_in_base = b * stride_kb + h_offs[:, None] * stride_kh + pos_idx * stride_kl
            k_even = tl.load(k_ptr + k_in_base + even_idx, mask=mask_2d, other=0.0).to(tl.float32)
            k_odd = tl.load(k_ptr + k_in_base + odd_idx, mask=mask_2d, other=0.0).to(tl.float32)

            if IS_BACKWARD:
                ko_even = k_even * c_even[None, :] + k_odd * s_odd[None, :]
                ko_odd = -k_even * s_even[None, :] + k_odd * c_odd[None, :]
            else:
                ko_even = k_even * c_even[None, :] - k_odd * s_even[None, :]
                ko_odd = k_odd * c_odd[None, :] + k_even * s_odd[None, :]

            k_out_base = b * stride_kob + h_offs[:, None] * stride_koh + pos_idx * stride_kol
            tl.store(
                k_out_ptr + k_out_base + even_idx,
                ko_even.to(k_out_ptr.dtype.element_ty),
                mask=mask_2d,
            )
            tl.store(
                k_out_ptr + k_out_base + odd_idx,
                ko_odd.to(k_out_ptr.dtype.element_ty),
                mask=mask_2d,
            )
            if HAS_TAIL:
                tail_offs = tl.arange(0, TAIL_PAD)
                tail_mask = h_mask[:, None] & (tail_offs[None, :] < tail_dim)
                k_tail = tl.load(k_ptr + k_in_base + rot_dim + tail_offs[None, :], mask=tail_mask)
                tl.store(
                    k_out_ptr + k_out_base + rot_dim + tail_offs[None, :], k_tail, mask=tail_mask
                )

    def _launch_rope_triton(
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos_3d: torch.Tensor,
        sin_3d: torch.Tensor,
        *,
        cos_broadcast_b: bool,
        is_backward: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Launch `_rope_qk_triton` for single-tensor (`k is None`) or paired Q/K rotation."""
        if q.stride(-1) != 1:
            q = q.contiguous()
        B, H, L, D = q.shape
        rot_dim = cos_3d.size(2)
        half_rot = rot_dim // 2
        tail_dim = D - rot_dim

        q_out = torch.empty((B, H, L, D), device=q.device, dtype=q.dtype)
        has_k = k is not None
        if has_k:
            assert k is not None
            if k.stride(-1) != 1:
                k = k.contiguous()
            k_out = torch.empty((B, H, L, D), device=k.device, dtype=k.dtype)
            k_arg, k_out_arg = k, k_out
            skb, skh, skl = k.stride(0), k.stride(1), k.stride(2)
            skob, skoh, skol = k_out.stride(0), k_out.stride(1), k_out.stride(2)
        else:
            k_out = None
            k_arg, k_out_arg = q, q_out
            skb = skh = skl = skob = skoh = skol = 0

        block_h = min(triton.next_power_of_2(H), 16)
        half_rot_pad = triton.next_power_of_2(half_rot)
        has_tail = tail_dim > 0
        tail_pad = triton.next_power_of_2(tail_dim) if has_tail else 1

        grid = (B * L, triton.cdiv(H, block_h))
        with torch.cuda.device(q.device):
            _rope_qk_triton[grid](
                q,
                k_arg,
                cos_3d,
                sin_3d,
                q_out,
                k_out_arg,
                L,
                H,
                half_rot,
                rot_dim,
                tail_dim,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                skb,
                skh,
                skl,
                q_out.stride(0),
                q_out.stride(1),
                q_out.stride(2),
                skob,
                skoh,
                skol,
                cos_3d.stride(0),
                cos_3d.stride(1),
                BLOCK_H=block_h,
                HALF_ROT_PAD=half_rot_pad,
                TAIL_PAD=tail_pad,
                HAS_TAIL=has_tail,
                HAS_K=has_k,
                COS_BROADCAST_B=cos_broadcast_b,
                IS_BACKWARD=is_backward,
            )
        return q_out, k_out

    class _FusedRoPEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            cos_3d: torch.Tensor,
            sin_3d: torch.Tensor,
            cos_broadcast_b: bool,
        ) -> torch.Tensor:
            out, _ = _launch_rope_triton(
                x, None, cos_3d, sin_3d, cos_broadcast_b=cos_broadcast_b, is_backward=False
            )
            ctx.save_for_backward(cos_3d, sin_3d)
            ctx.cos_broadcast_b = cos_broadcast_b
            return out

        @staticmethod
        def backward(
            ctx: Any, grad_out: torch.Tensor
        ) -> tuple[torch.Tensor, None, None, None]:
            cos_3d, sin_3d = ctx.saved_tensors
            grad_x, _ = _launch_rope_triton(
                grad_out,
                None,
                cos_3d,
                sin_3d,
                cos_broadcast_b=ctx.cos_broadcast_b,
                is_backward=True,
            )
            return grad_x, None, None, None

    class _FusedRoPEQKFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            cos_3d: torch.Tensor,
            sin_3d: torch.Tensor,
            cos_broadcast_b: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q_out, k_out = _launch_rope_triton(
                q, k, cos_3d, sin_3d, cos_broadcast_b=cos_broadcast_b, is_backward=False
            )
            assert k_out is not None
            ctx.save_for_backward(cos_3d, sin_3d)
            ctx.cos_broadcast_b = cos_broadcast_b
            return q_out, k_out

        @staticmethod
        def backward(
            ctx: Any,
            grad_q: torch.Tensor | None,
            grad_k: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
            cos_3d, sin_3d = ctx.saved_tensors
            if grad_q is not None and grad_k is not None:
                dq, dk = _launch_rope_triton(
                    grad_q,
                    grad_k,
                    cos_3d,
                    sin_3d,
                    cos_broadcast_b=ctx.cos_broadcast_b,
                    is_backward=True,
                )
                return dq, dk, None, None, None
            dq = (
                _launch_rope_triton(
                    grad_q,
                    None,
                    cos_3d,
                    sin_3d,
                    cos_broadcast_b=ctx.cos_broadcast_b,
                    is_backward=True,
                )[0]
                if grad_q is not None
                else None
            )
            dk = (
                _launch_rope_triton(
                    grad_k,
                    None,
                    cos_3d,
                    sin_3d,
                    cos_broadcast_b=ctx.cos_broadcast_b,
                    is_backward=True,
                )[0]
                if grad_k is not None
                else None
            )
            return dq, dk, None, None, None


def fused_apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply precomputed `(cos, sin)` RoPE tables to `x` with optional Triton fusion.

    Supports both standard interleaved RoPE (`repeat_interleave(2)`) and Meta V-JEPA 2
    block-repeated RoPE (`repeat(..., 2)`), including unrotated trailing channels when
    `rot_dim < head_dim`. Falls back automatically to exact pure PyTorch on CPU, when Triton
    is absent, or when `cos`/`sin` require gradients.

    Args:
        x: `(B, heads, L, head_dim)` queries or keys.
        cos: `(..., L, rot_dim)` cosine table (`rot_dim` even, `rot_dim <= head_dim`).
        sin: `(..., L, rot_dim)` sine table, matching `cos.shape`.
        use_triton: Use the fused Triton kernel on CUDA when Triton is installed.

    Returns:
        `(B, heads, L, head_dim)` rotated tensor with the same dtype as `x`.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D (B, heads, L, head_dim) tensor, got shape {tuple(x.shape)}.")
    if cos.shape != sin.shape:
        raise ValueError(f"cos shape {tuple(cos.shape)} must match sin shape {tuple(sin.shape)}.")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError(
            f"cos/sin devices ({cos.device}, {sin.device}) must match x device ({x.device})."
        )
    B, _, L, D = x.shape
    cos_3d, cos_broadcast_b = _normalize_rope_table(cos, B, L)
    sin_3d, _ = _normalize_rope_table(sin, B, L)
    if cos_3d.size(2) > D:
        raise ValueError(f"RoPE rot_dim {cos_3d.size(2)} exceeds head_dim {D}.")
    if x.numel() == 0:
        return x.clone()

    if (
        use_triton
        and HAS_TRITON
        and x.is_cuda
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        return _FusedRoPEFn.apply(x, cos_3d, sin_3d, cos_broadcast_b)
    return _apply_rope_pytorch(x, cos, sin)


def fused_apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `(q, k)` jointly in a single Triton kernel launch (or pure-PyTorch fallback).

    Reads `(cos, sin)` once per token and reuses it across all heads and both `q` and `k`,
    consuming strided views from `qkv.unbind(0)` directly without intermediate `.contiguous()`
    copies.

    Args:
        q: `(B, heads, L, head_dim)` queries.
        k: `(B, heads, L, head_dim)` keys with the same shape and dtype as `q`.
        cos: `(..., L, rot_dim)` cosine table (`rot_dim` even, `rot_dim <= head_dim`).
        sin: `(..., L, rot_dim)` sine table, matching `cos.shape`.
        use_triton: Use the fused Triton kernel on CUDA when Triton is installed.

    Returns:
        `(q_rot, k_rot)` rotated tensors with the same shapes and dtype as `(q, k)`.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, heads, L, head_dim) q and k, got {tuple(q.shape)} and {tuple(k.shape)}."
        )
    if q.shape != k.shape or q.dtype != k.dtype or q.device != k.device:
        raise ValueError(
            f"q and k must match in shape/dtype/device, got "
            f"{(tuple(q.shape), q.dtype, q.device)} vs {(tuple(k.shape), k.dtype, k.device)}."
        )
    if cos.shape != sin.shape:
        raise ValueError(f"cos shape {tuple(cos.shape)} must match sin shape {tuple(sin.shape)}.")
    if cos.device != q.device or sin.device != q.device:
        raise ValueError(
            f"cos/sin devices ({cos.device}, {sin.device}) must match q/k device ({q.device})."
        )
    B, _, L, D = q.shape
    cos_3d, cos_broadcast_b = _normalize_rope_table(cos, B, L)
    sin_3d, _ = _normalize_rope_table(sin, B, L)
    if cos_3d.size(2) > D:
        raise ValueError(f"RoPE rot_dim {cos_3d.size(2)} exceeds head_dim {D}.")
    if q.numel() == 0:
        return q.clone(), k.clone()

    if (
        use_triton
        and HAS_TRITON
        and q.is_cuda
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        return _FusedRoPEQKFn.apply(q, k, cos_3d, sin_3d, cos_broadcast_b)
    return _apply_rope_pytorch(q, cos, sin), _apply_rope_pytorch(k, cos, sin)
