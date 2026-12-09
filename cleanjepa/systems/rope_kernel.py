"""Optional Triton 3D RoPE kernels (`fused_apply_rope`, `fused_apply_rope_qk`) with PyTorch fallback.

Rotates Q and K jointly in a single kernel launch directly from strided QKV views with exact
Jacobian-transpose backward for both interleaved and Meta V-JEPA 2 block-repeated
(`repeat(..., 2)`) frequency layouts.
"""

from __future__ import annotations

from typing import Any

import torch

from cleanjepa.systems.sigreg_kernel import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl
else:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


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
        """Fused Triton kernel rotating Q (and optionally K) directly from strided QKV views."""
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
    """Apply precomputed `(cos, sin)` RoPE tables to `x` with optional Triton fusion."""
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
    """Rotate `(q, k)` jointly in a single Triton kernel launch (or pure-PyTorch fallback)."""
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
