"""Distributed data-parallel helpers: process-group setup and a differentiable all-gather.

Used with `torchrun`; every helper falls back to single-process behavior when WORLD_SIZE is 1.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def init_distributed() -> tuple[int, int, torch.device]:
    """Initialize DDP when launched via `torchrun`, or return single-process defaults.

    Returns:
        (rank, world_size, device). Zero overhead when WORLD_SIZE == 1.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world_size, device


def cleanup_distributed() -> None:
    """Destroy the default distributed process group if initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class _AllGather(torch.autograd.Function):
    """All-gather along dim 0 whose backward sums the gradients from every rank."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        # Materialize contiguous layout before allocating receive buffers: `empty_like` preserves
        # non-contiguous transposed strides (e.g. `(B, V, D)` multi-view tensors), which breaks
        # NCCL `newLikeFlat` staging when paired with a contiguous send buffer.
        x = x.contiguous()
        gathered = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, x)
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        # Every rank's loss depends on this rank's samples. Keeping only the local gradient would,
        # once DDP averages over ranks, shrink the regularizer gradient by 1 / world_size.
        grad = grad.contiguous().clone()
        dist.all_reduce(grad)
        return grad.chunk(dist.get_world_size(), dim=0)[dist.get_rank()]


def all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
    """Differentiably gather (B, ...) tensors from all DDP ranks into (B * world_size, ...).

    When each rank computes a loss on the gathered batch and DDP averages parameter gradients, the
    result is the full-batch gradient of the loss averaged over ranks. Ranks may therefore draw
    different random SIGReg projections. Every rank must pass the same shape (use `drop_last=True`)
    and run the matching backward pass.
    """
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return x
    return _AllGather.apply(x)
