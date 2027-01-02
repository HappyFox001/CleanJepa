"""Thin, zero-dependency PyTorch acceleration primitives for CleanJepa.

Provides decoupled, opt-in building blocks (TF32/cuDNN fast math, fused AdamW,
selective torch.compile, and GPU batch pixel preprocessing) without hiding the
explicit PyTorch training loop. Multi-GPU helpers live in `cleanjepa.distributed`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device(name: str = "auto") -> torch.device:
    """Resolve a `--device` choice to a torch.device.

    Args:
        name: "auto" (CUDA if available, then Apple-silicon MPS, then CPU) or any device string
            torch accepts, such as "cpu", "mps", or "cuda:1".

    Returns:
        The device. An explicit "mps" or "cuda" that this machine lacks raises instead of quietly
        running elsewhere, so a reported latency always names the device that produced it.

    Raises:
        RuntimeError: The requested backend is not available.
    """
    # CUDA can report available with zero visible devices (e.g.
    # CUDA_VISIBLE_DEVICES="" on Windows); that device cannot be used.
    cuda_usable = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if name == "auto":
        if cuda_usable:
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not cuda_usable:
        raise RuntimeError(f"--device {name} requested, but CUDA is not available.")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"--device {name} requested, but only {torch.cuda.device_count()} CUDA device(s) are visible."
        )
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"--device {name} requested, but MPS is not available.")
    return device


def synchronize(device: torch.device) -> None:
    """Wait for queued kernels on `device` (CUDA or MPS) to finish; a no-op on CPU.

    GPU kernels run asynchronously, so wall-clock timing without this measures only the launch.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def enable_fast_math() -> None:
    """Enable TF32 matmul/cuDNN and cuDNN autotuner on CUDA (no-op on CPU)."""
    if not torch.cuda.is_available():
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def enable_determinism() -> None:
    """Make repeated runs bit-identical where PyTorch can, at some speed cost.

    Disables TF32 and the cuDNN autotuner, and asks PyTorch for deterministic kernels. Kernels that
    have no deterministic version warn instead of failing. Call this before any CUDA work: cuBLAS
    reads CUBLAS_WORKSPACE_CONFIG when it is first used.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def disable_autocast(device: torch.device) -> AbstractContextManager:
    """Return a context that disables autocast on `device`.

    Casting inputs with `.float()` alone is not enough for FP32 statistics: autocast casts
    matmul/einsum operands back to half precision.
    """
    try:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=False)
    except RuntimeError:
        # Older PyTorch rejects backends without autocast (e.g. MPS), so there is nothing to disable.
        return nullcontext()


def _infer_param_device(params: list[Any]) -> torch.device:
    for item in params:
        if isinstance(item, torch.Tensor):
            return item.device
        if isinstance(item, dict):
            for p in item.get("params", ()):
                if isinstance(p, torch.Tensor):
                    return p.device
    return torch.device("cpu")


def make_adamw(
    params: Iterable[Any],
    lr: float,
    weight_decay: float = 0.0,
    device: torch.device | str | None = None,
) -> torch.optim.AdamW:
    """Create AdamW with fused CUDA kernels when supported (eliminates per-tensor launch overhead).

    Materializes `params` up front so a fused-kernel fallback never exhausts a generator such as
    `model.parameters()`, and infers `device` from the parameters when omitted.
    """
    param_list = list(params)
    dev = _infer_param_device(param_list) if device is None else torch.device(device)
    if dev.type == "cuda":
        try:
            return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay)


def maybe_compile(module: nn.Module, mode: str = "none") -> nn.Module:
    """Optionally wrap a module with `torch.compile` when mode != 'none'.

    Args:
        module: PyTorch module to compile.
        mode: "none" (no-op), "default", or "reduce-overhead".
    """
    if mode == "none":
        return module
    return torch.compile(module, mode=mode)


def gpu_normalize_pixels(
    pixels: torch.Tensor,
    img_size: int | None = None,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Vectorized GPU preprocessing for image/video batches.

    Converts uint8 [0, 255] (or float [0, 1]) tensors of shape (B, ..., C, H, W)
    to ImageNet-normalized float32, optionally resizing (H, W) -> (img_size, img_size).
    """
    x = pixels.float()
    if pixels.dtype == torch.uint8:
        x = x.mul_(1.0 / 255.0)

    lead = x.shape[:-3]
    C, H, W = x.shape[-3:]
    if img_size is not None and (H != img_size or W != img_size):
        x = F.interpolate(
            x.reshape(-1, C, H, W),
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        ).reshape(*lead, C, img_size, img_size)

    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(*([1] * len(lead)), 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(*([1] * len(lead)), 3, 1, 1)
    return (x - m) / s
