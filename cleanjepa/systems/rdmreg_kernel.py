"""Memory-efficient chunked and optional Triton-fused RDMReg kernel.

Computes the sliced 2-Wasserstein distance used by `RDMReg` (Rectified LpJEPA / LpWM):

    L(z) = (1 / (G * B * M)) * sum_{g, k, m} (sort_B(z @ U)_{g, k, m} - sort_B(target @ U)_{g, k, m})^2

Eager PyTorch materializes `(G, B, M)` projections for both `z` and `target` simultaneously along
with sort values, int64 sort indices, and difference buffers kept alive until `backward()`, which
causes a large VRAM spike when `M` is large (default `num_proj = 8192`) or on patch-token grids.

This module partitions `M` into chunks of size `proj_chunk_size`, projects into a `(C, G, B)`
layout where the sort axis `B` is contiguous (eliminating internal sort transposes), computes each
chunk's squared quantile error and exact inverse-permutation gradient `grad_p` (via a fused Triton
kernel on CUDA when `use_triton=True` and Triton is installed, or a pure-PyTorch fallback
otherwise), and accumulates `grad_z` directly into a compact `(G, B, D)` buffer before freeing
chunk intermediates. The custom `torch.autograd.Function` saves only `(G, B, D)` for `backward()`.
"""

from __future__ import annotations

from typing import Any

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.systems.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _rdmreg_chunk_loss_and_scatter_triton(
        z_sorted_ptr,
        t_sorted_ptr,
        z_idx_ptr,
        grad_p_ptr,
        row_sq_ptr,
        n_rows,
        batch_size,
        scale,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ) -> None:
        """Fuse per-row squared quantile error reduction and inverse-permutation gradient scatter."""
        row = tl.program_id(axis=0)
        if row >= n_rows:
            return

        row_i64 = row.to(tl.int64)
        row_offset = row_i64 * batch_size
        acc = tl.zeros((BLOCK_B,), dtype=tl.float32)

        for b_start in range(0, batch_size, BLOCK_B):
            b_offs = b_start + tl.arange(0, BLOCK_B)
            mask = b_offs < batch_size
            offs = row_offset + b_offs.to(tl.int64)
            zs = tl.load(z_sorted_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            ts = tl.load(t_sorted_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, zs - ts, 0.0)
            acc += diff * diff
            if COMPUTE_GRAD:
                idx = tl.load(z_idx_ptr + offs, mask=mask, other=0).to(tl.int64)
                tl.store(grad_p_ptr + row_offset + idx, (diff * scale).to(tl.float32), mask=mask)

        tl.store(row_sq_ptr + row_i64, tl.sum(acc, axis=0))

else:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _rdmreg_chunk_loss_and_scatter_triton: Any = None


DEFAULT_PROJ_CHUNK_SIZE = 512


def _chunk_loss_and_scatter_triton(
    z_sorted: torch.Tensor,
    t_sorted: torch.Tensor,
    z_idx: torch.Tensor | None,
    scale: float,
    *,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the fused Triton kernel on contiguous `(R, B)` sorted chunk projections."""
    n_rows, batch_size = z_sorted.shape
    row_sq = torch.empty((n_rows,), device=z_sorted.device, dtype=torch.float32)
    if need_grad:
        if z_idx is None:
            raise ValueError("z_idx is required when need_grad=True.")
        grad_p: torch.Tensor | None = torch.empty_like(z_sorted)
        idx_arg = z_idx
        grad_arg = grad_p
    else:
        grad_p = None
        # Valid non-null typed pointers for dead branch when COMPUTE_GRAD=False.
        idx_arg = torch.empty((1,), device=z_sorted.device, dtype=torch.int64)
        grad_arg = z_sorted

    block_b = min(1024, max(32, triton.next_power_of_2(batch_size)))
    if block_b <= 64:
        num_warps = 2
    elif block_b <= 512:
        num_warps = 4
    else:
        num_warps = 8

    grid = (n_rows,)
    with torch.cuda.device(z_sorted.device):
        _rdmreg_chunk_loss_and_scatter_triton[grid](
            z_sorted,
            t_sorted,
            idx_arg,
            grad_arg,
            row_sq,
            n_rows,
            batch_size,
            scale,
            COMPUTE_GRAD=need_grad,
            BLOCK_B=block_b,
            num_warps=num_warps,
        )
    return row_sq.sum(), grad_p


def _chunk_loss_and_scatter_pytorch(
    z_sorted: torch.Tensor,
    t_sorted: torch.Tensor,
    z_idx: torch.Tensor | None,
    scale: float,
    *,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact pure-PyTorch fallback for chunked quantile error and inverse-permutation scatter."""
    diff = z_sorted - t_sorted
    sq_sum = diff.square().sum()
    if not need_grad:
        return sq_sum, None
    if z_idx is None:
        raise ValueError("z_idx is required when need_grad=True.")
    grad_p = torch.empty_like(diff)
    grad_p.scatter_(dim=-1, index=z_idx, src=diff.mul_(scale))
    return sq_sum, grad_p


def _rdmreg_chunked_impl(
    z: torch.Tensor,
    target: torch.Tensor,
    proj_dirs: torch.Tensor,
    *,
    proj_chunk_size: int,
    use_triton: bool,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute FP32 sliced 2-Wasserstein loss and optional exact `grad_z` in projection chunks.

    Args:
        z: Embeddings of shape `(G, B, D)`.
        target: Target distribution samples of shape `(G, B, D)`.
        proj_dirs: Projection directions of shape `(D, M)`.
        proj_chunk_size: Number of projection columns processed per chunk.
        use_triton: Whether to use the Triton kernel on CUDA when Triton is installed.
        need_grad: Whether to compute and accumulate `grad_z` of shape `(G, B, D)`.

    Returns:
        `(loss, grad_z)` where `loss` is an FP32 scalar and `grad_z` is FP32 `(G, B, D)` or None.
    """
    G, B, D = z.shape
    M = proj_dirs.size(1)
    total_elems = float(G * B * M)
    scale = 2.0 / total_elems

    # Transpose once to (D, G * B) so every chunk projection u_c^T @ z_dgb produces (C, G, B)
    # with contiguous B (stride 1), eliminating internal transpose copies inside torch.sort.
    z_dgb = z.float().permute(2, 0, 1).reshape(D, G * B).contiguous()  # (D, G * B)
    t_dgb = target.float().permute(2, 0, 1).reshape(D, G * B).contiguous()  # (D, G * B)
    proj_f = proj_dirs.float().contiguous()  # (D, M)

    grad_z_dgb = torch.zeros_like(z_dgb) if need_grad else None
    loss_acc = torch.zeros((), device=z.device, dtype=torch.float32)
    run_triton = bool(use_triton and HAS_TRITON and z.is_cuda)

    for c_start in range(0, M, proj_chunk_size):
        c_end = min(c_start + proj_chunk_size, M)
        c_len = c_end - c_start
        u_c = proj_f[:, c_start:c_end]  # (D, c_len)

        # Sort target first so its temporary projection and sort indices are freed before z sort.
        t_c = torch.matmul(u_c.T, t_dgb).reshape(c_len * G, B)  # (c_len * G, B)
        t_sorted = t_c.sort(dim=-1).values.contiguous()
        del t_c

        p_c = torch.matmul(u_c.T, z_dgb).reshape(c_len * G, B)  # (c_len * G, B)
        if need_grad:
            z_sorted, z_idx = p_c.sort(dim=-1)
            z_sorted = z_sorted.contiguous()
            z_idx = z_idx.contiguous()
        else:
            z_sorted = p_c.sort(dim=-1).values.contiguous()
            z_idx = None
        del p_c

        if run_triton:
            chunk_sq_sum, grad_p = _chunk_loss_and_scatter_triton(
                z_sorted, t_sorted, z_idx, scale, need_grad=need_grad
            )
        else:
            chunk_sq_sum, grad_p = _chunk_loss_and_scatter_pytorch(
                z_sorted, t_sorted, z_idx, scale, need_grad=need_grad
            )
        loss_acc = loss_acc + chunk_sq_sum / total_elems
        del z_sorted, t_sorted, z_idx

        if need_grad:
            assert grad_z_dgb is not None and grad_p is not None
            # Accumulate (D, c_len) @ (c_len, G * B) in-place into (D, G * B).
            grad_z_dgb.addmm_(u_c, grad_p.reshape(c_len, G * B))
            del grad_p

    if not need_grad:
        return loss_acc, None
    assert grad_z_dgb is not None
    grad_z = grad_z_dgb.reshape(D, G, B).permute(1, 2, 0).contiguous()  # (G, B, D)
    return loss_acc, grad_z


class _FusedRDMRegFn(torch.autograd.Function):
    """Autograd bridge storing only the compact `(G, B, D)` gradient for O(1) backward memory."""

    @staticmethod
    def forward(
        ctx: Any,
        z: torch.Tensor,
        target: torch.Tensor,
        proj_dirs: torch.Tensor,
        proj_chunk_size: int,
        use_triton: bool,
    ) -> torch.Tensor:
        loss, grad_z = _rdmreg_chunked_impl(
            z,
            target,
            proj_dirs,
            proj_chunk_size=proj_chunk_size,
            use_triton=use_triton,
            need_grad=True,
        )
        assert grad_z is not None
        ctx.save_for_backward(grad_z)
        ctx.z_dtype = z.dtype
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        (grad_z,) = ctx.saved_tensors
        return (grad_z * grad_output.float()).to(ctx.z_dtype), None, None, None, None


def fused_rdmreg_loss(
    z: torch.Tensor,
    target: torch.Tensor,
    proj_dirs: torch.Tensor,
    *,
    proj_chunk_size: int | None = DEFAULT_PROJ_CHUNK_SIZE,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute the RDMReg sliced 2-Wasserstein loss with projection chunking and optional Triton.

    Always computes in FP32 even under AMP (`disable_autocast`). Uses the fused Triton reduction
    and scatter kernel when `use_triton=True`, `HAS_TRITON` is True, and `z` is on CUDA; otherwise
    falls back automatically to the exact chunked pure-PyTorch FP32 path.

    Args:
        z: Embeddings of shape `(B, D)` or `(G, B, D)`.
        target: Target distribution samples with the exact same shape and device as `z`.
        proj_dirs: Projection directions of shape `(D, M)` on the same device as `z`.
        proj_chunk_size: Number of projection columns per chunk (default: 512).
        use_triton: Use the Triton kernel on CUDA when Triton is installed.

    Returns:
        Scalar FP32 sliced 2-Wasserstein loss matching `RDMReg._match`.

    Raises:
        ValueError: Invalid tensor ranks, mismatched shapes or devices, non-positive chunk size,
            or `requires_grad=True` on `target` or `proj_dirs`.
    """
    if z.ndim == 2:
        z_3d = z.unsqueeze(0)
        target_3d = target.unsqueeze(0) if target.ndim == 2 else target
    elif z.ndim == 3:
        z_3d = z
        target_3d = target
    else:
        raise ValueError(f"Expected 2D (B, D) or 3D (G, B, D) z tensor, got shape {tuple(z.shape)}.")

    if target.shape != z.shape:
        raise ValueError(
            f"target shape {tuple(target.shape)} must match z shape {tuple(z.shape)}."
        )
    if proj_dirs.ndim != 2 or proj_dirs.size(0) != z.size(-1):
        raise ValueError(
            f"Expected proj_dirs of shape ({z.size(-1)}, M), got {tuple(proj_dirs.shape)}."
        )
    if z_3d.size(0) < 1 or z_3d.size(1) < 1 or z_3d.size(2) < 1 or proj_dirs.size(1) < 1:
        raise ValueError(
            f"z and proj_dirs dimensions must be non-empty, got z={tuple(z.shape)} "
            f"and proj_dirs={tuple(proj_dirs.shape)}."
        )
    if target.device != z.device or proj_dirs.device != z.device:
        raise ValueError(
            f"z, target, and proj_dirs must be on the same device, got "
            f"{z.device}, {target.device}, {proj_dirs.device}."
        )
    chunk_size = DEFAULT_PROJ_CHUNK_SIZE if proj_chunk_size is None else int(proj_chunk_size)
    if chunk_size < 1:
        raise ValueError(f"proj_chunk_size must be positive, got {chunk_size}.")

    if torch.is_grad_enabled() and (target.requires_grad or proj_dirs.requires_grad):
        raise ValueError(
            "fused_rdmreg_loss only differentiates with respect to z; "
            "target and proj_dirs must not require gradients."
        )

    with disable_autocast(z_3d.device):
        if torch.is_grad_enabled() and z_3d.requires_grad:
            return _FusedRDMRegFn.apply(z_3d, target_3d, proj_dirs, chunk_size, bool(use_triton))
        loss, _ = _rdmreg_chunked_impl(
            z_3d,
            target_3d,
            proj_dirs,
            proj_chunk_size=chunk_size,
            use_triton=bool(use_triton),
            need_grad=False,
        )
        return loss
