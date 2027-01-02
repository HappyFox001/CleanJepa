"""Distributed helpers: process-group setup, a differentiable all-gather, and averaged logs.

Used with `torchrun`; every helper falls back to single-process behavior when WORLD_SIZE is 1.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch import nn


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


def mean_over_ranks(
    stats: Mapping[str, float | torch.Tensor], device: torch.device
) -> dict[str, float]:
    """Average scalars over all ranks for logging.

    Every rank must call it with the same keys. A single process gets its own values back.
    """
    # Sorted, so that ranks agree on the position of each key.
    values = {
        k: v.item() if isinstance(v, torch.Tensor) else float(v) for k, v in sorted(stats.items())
    }
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return values
    total = torch.tensor(list(values.values()), dtype=torch.float32, device=device)
    dist.all_reduce(total)
    return dict(zip(values, (total / dist.get_world_size()).tolist(), strict=True))


class _CpuSyncBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d whose training statistics span all ranks on CPU.

    PyTorch's `nn.SyncBatchNorm` only accepts GPU modules, so gloo-based CPU training would
    otherwise normalize with local batch statistics and diverge from a matched single-device full
    batch.
    Normalization and the running-stat updates use the globally gathered batch, matching
    `nn.BatchNorm1d` on the concatenated batch while preserving its state-dict layout.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            or not (dist.is_available() and dist.is_initialized())
            or dist.get_world_size() == 1
        ):
            return super().forward(input)
        if input.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D or 3D input for BatchNorm1d, got shape {tuple(input.shape)}."
            )
        lead = input.shape[:1] + input.shape[2:]
        flat = input.movedim(1, -1).reshape(-1, self.num_features)
        work = flat.float() if flat.dtype != torch.float32 else flat
        gathered = all_gather_with_grad(work)
        mean = gathered.mean(dim=0)
        var = gathered.var(dim=0, unbiased=False)
        normalized = (work - mean) * torch.rsqrt(var + self.eps)
        if self.weight is not None:
            normalized = normalized * self.weight.float()
        if self.bias is not None:
            normalized = normalized + self.bias.float()

        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                factor = self.momentum
                if factor is None:
                    factor = 1.0 / float(self.num_batches_tracked)
                count = gathered.size(0)
                unbiased_var = var.detach() * (count / (count - 1)) if count > 1 else var.detach()
                self.running_mean.mul_(1.0 - factor).add_(
                    mean.detach().to(dtype=self.running_mean.dtype, device=self.running_mean.device),
                    alpha=factor,
                )
                self.running_var.mul_(1.0 - factor).add_(
                    unbiased_var.to(dtype=self.running_var.dtype, device=self.running_var.device),
                    alpha=factor,
                )

        return (
            normalized.to(input.dtype)
            .reshape(*lead, self.num_features)
            .movedim(-1, 1)
            .contiguous()
        )


def _convert_cpu_batchnorm1d_inplace(model: nn.Module) -> nn.Module:
    """Make `nn.BatchNorm1d` children global-statistics layers for CPU ranks."""
    for module in model.modules():
        if type(module) is nn.BatchNorm1d:
            module.__class__ = _CpuSyncBatchNorm1d
    return model
