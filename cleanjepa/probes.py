"""Frozen-representation evaluation primitives: feature extraction, weighted kNN, and linear probe.

Implements standard self-supervised visual evaluation protocols in pure PyTorch (`torch` only):
  - `extract_features`: frozen `(N, D)` FP32 feature extraction under `eval_mode` + `no_grad`.
  - `knn_evaluate`: cosine-similarity weighted kNN classification (Wu et al. 2018; DINO / I-JEPA),
    chunked over queries so memory stays bounded on large validation sets.
  - `linear_probe_evaluate`: frozen `BatchNorm1d(affine=False) + Linear` classifier trained with
    explicit SGD + cosine annealing (MAE / DINO / I-JEPA linear probe protocol).
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast, gpu_normalize_pixels
from cleanjepa.utils import eval_mode

_VALID_POOLS = ("mean", "cls", "concat")
_VALID_AMPS = ("none", "bf16", "fp16")
_IMAGE_KEYS = ("pixels", "image", "images", "pixel_values")
_LABEL_KEYS = ("label", "labels", "target", "targets")


def _autocast_context(device: torch.device, amp: str) -> AbstractContextManager[Any]:
    """Return an autocast context compatible with PyTorch 2.1 CPU/CUDA/MPS."""
    if amp not in _VALID_AMPS:
        raise ValueError(f"Unknown amp={amp!r}; expected one of {_VALID_AMPS}")
    if amp == "none" or device.type not in ("cuda", "cpu"):
        return nullcontext()
    # PyTorch 2.1 only allows bfloat16 for CPU autocast.
    amp_dtype = torch.float16 if (amp == "fp16" and device.type == "cuda") else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `(images, labels)` tensors from a tuple/list or mapping batch."""
    if isinstance(batch, Mapping):
        images = next((batch[k] for k in _IMAGE_KEYS if k in batch), None)
        labels = next((batch[k] for k in _LABEL_KEYS if k in batch), None)
        if images is None or labels is None:
            raise KeyError(
                f"Mapping batch must contain an image key in {_IMAGE_KEYS} and a label key in "
                f"{_LABEL_KEYS}; got keys {sorted(batch)}"
            )
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        images, labels = batch[0], batch[1]
    else:
        raise TypeError(
            f"Expected dataloader batch to be a (images, labels) tuple/list or mapping, "
            f"got {type(batch).__name__}"
        )

    if not isinstance(images, torch.Tensor):
        images = torch.as_tensor(images)
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels, dtype=torch.long)
    return images, labels


def _accepts_return_tokens(encoder: nn.Module) -> bool:
    """Return True if `encoder.forward` declares an explicit `return_tokens` parameter."""
    try:
        params = inspect.signature(encoder.forward).parameters
    except (TypeError, ValueError):
        return False
    return "return_tokens" in params


def _encode_batch(
    encoder: nn.Module,
    images: torch.Tensor,
    pool: str,
    accepts_return_tokens: bool,
) -> torch.Tensor:
    """Encode a batch `(B, ...)` into `(B, D)` pooled features."""
    if accepts_return_tokens:
        if pool == "cls":
            out = encoder(images, return_tokens="cls")
            if out.ndim != 2:
                raise ValueError(f"Expected (B, D) CLS output, got shape {tuple(out.shape)}")
            return out
        if pool == "mean":
            tokens = encoder(images, return_tokens="patches")
            if tokens.ndim == 2:
                return tokens
            if tokens.ndim != 3:
                raise ValueError(
                    f"Expected (B, N, D) patch tokens, got shape {tuple(tokens.shape)}"
                )
            return tokens.mean(dim=1)
        # pool == "concat": CLS token concatenated with mean patch token when CLS exists.
        tokens = encoder(images, return_tokens="all")
        if tokens.ndim == 2:
            return tokens
        if tokens.ndim != 3:
            raise ValueError(f"Expected (B, N, D) tokens, got shape {tuple(tokens.shape)}")
        if getattr(encoder, "use_cls_token", False) and tokens.size(1) > 1:
            return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)
        return tokens.mean(dim=1)

    out = encoder(images)
    if out.ndim == 2:
        return out
    if out.ndim == 3:
        if pool == "cls":
            return out[:, 0]
        if pool == "mean":
            return out.mean(dim=1)
        if out.size(1) > 1:
            return torch.cat([out[:, 0], out[:, 1:].mean(dim=1)], dim=-1)
        return out[:, 0]
    raise ValueError(
        f"Expected 2D (B, D) or 3D (B, N, D) encoder output, got shape {tuple(out.shape)}"
    )


@torch.no_grad()
def extract_features(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    pool: str = "mean",
    amp: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen FP32 features `(N, D)` and integer labels `(N,)` from a dataloader.

    Runs `encoder` under `eval_mode` and `torch.no_grad()`. Raw `uint8` image batches `(B, C, H, W)`
    or `(B, H, W, C)` are automatically moved to `device` and ImageNet-normalized via
    `gpu_normalize_pixels` (resizing to `encoder.img_size` when exposed). Floating-point batches are
    passed through to `encoder` unchanged.

    Args:
        encoder: Frozen visual encoder (`ViTEncoder`, `FrozenDINOv2Encoder`, or any `nn.Module`
            returning `(B, D)` or `(B, N, D)` tensors).
        dataloader: Iterable yielding `(images, labels)` tuples or mappings with image/label keys.
        device: Target compute device for the forward pass.
        pool: Token pooling strategy: `"mean"` (mean over patch tokens), `"cls"` (CLS token), or
            `"concat"` (CLS concatenated with mean patch tokens).
        amp: Autocast precision for the forward pass: `"none"`, `"bf16"`, or `"fp16"`.

    Returns:
        Tuple `(features, labels)` on CPU:
            - `features`: `(N, D)` float32 tensor.
            - `labels`: `(N,)` int64 tensor.
    """
    if pool not in _VALID_POOLS:
        raise ValueError(f"Unknown pool={pool!r}; expected one of {_VALID_POOLS}")
    if amp not in _VALID_AMPS:
        raise ValueError(f"Unknown amp={amp!r}; expected one of {_VALID_AMPS}")

    dev = torch.device(device)
    accepts_rt = _accepts_return_tokens(encoder)
    enc_img_size = getattr(encoder, "img_size", None)
    if not isinstance(enc_img_size, int):
        enc_img_size = None

    feat_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            images, labels = _unpack_batch(batch)
            if images.ndim == 4 and images.dtype == torch.uint8:
                if images.shape[-1] in (1, 3) and images.shape[1] not in (1, 3):
                    images = images.permute(0, 3, 1, 2)
                images = gpu_normalize_pixels(images.to(dev), img_size=enc_img_size)
            else:
                images = images.to(dev)

            with _autocast_context(dev, amp):
                feats = _encode_batch(encoder, images, pool, accepts_rt)

            feat_chunks.append(feats.detach().float().cpu())
            label_chunks.append(labels.detach().long().reshape(-1).cpu())

    if not feat_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(feat_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def knn_evaluate(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 1024,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate frozen features with cosine-similarity temperature-weighted kNN in FP32.

    Computes L2-normalized cosine similarities between chunked validation queries and the training
    memory bank, then aggregates class votes weighted by `exp(sim / temperature)` over the top-`k`
    neighbors. All math runs in FP32 with autocast disabled.

    Args:
        train_feats: `(N_train, D)` training feature bank.
        train_labels: `(N_train,)` non-negative integer class labels.
        val_feats: `(N_val, D)` validation query features.
        val_labels: `(N_val,)` non-negative integer class labels.
        k: Number of nearest neighbors (clamped to `N_train` if larger).
        temperature: Positive softmax temperature for similarity weighting (default `0.07`).
        chunk_size: Number of validation queries processed per matmul chunk (default `1024`).
        device: Optional device to run similarity matmuls on (defaults to `train_feats.device`).

    Returns:
        Dictionary with `"top1"` and `"top5"` accuracy in percent (`[0.0, 100.0]`).
    """
    if train_feats.ndim != 2 or val_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D (N, D) feature tensors, got train={tuple(train_feats.shape)} "
            f"and val={tuple(val_feats.shape)}"
        )
    if train_feats.size(1) != val_feats.size(1):
        raise ValueError(
            f"Feature dimension mismatch: train has D={train_feats.size(1)}, "
            f"val has D={val_feats.size(1)}"
        )
    if train_feats.size(0) == 0 or val_feats.size(0) == 0:
        raise ValueError("train_feats and val_feats must both be non-empty")
    if train_labels.ndim != 1 or train_labels.size(0) != train_feats.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_feats.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_feats.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_feats.size(0)},), got {tuple(val_labels.shape)}"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    dev = torch.device(device) if device is not None else train_feats.device
    with torch.no_grad(), disable_autocast(dev):
        train_x = F.normalize(train_feats.to(device=dev, dtype=torch.float32), dim=-1, eps=1e-12)
        train_y = train_labels.to(device=dev, dtype=torch.long)
        val_y_all = val_labels.to(device=dev, dtype=torch.long)

        if int(train_y.min().item()) < 0 or int(val_y_all.min().item()) < 0:
            raise ValueError("Labels must be non-negative integers")

        num_classes = int(max(int(train_y.max().item()), int(val_y_all.max().item()))) + 1
        k_eff = min(k, train_x.size(0))
        top5_k = min(5, num_classes)
        n_val = val_feats.size(0)

        top1_correct = 0
        top5_correct = 0

        for start in range(0, n_val, chunk_size):
            end = min(start + chunk_size, n_val)
            val_chunk = F.normalize(
                val_feats[start:end].to(device=dev, dtype=torch.float32), dim=-1, eps=1e-12
            )
            sim = val_chunk @ train_x.T  # (C, N_train)
            top_sim, top_idx = sim.topk(k_eff, dim=-1, largest=True, sorted=True)  # (C, k_eff)
            top_labels = train_y[top_idx]  # (C, k_eff)

            # Subtracting the row max scales all class votes by a positive constant per query,
            # preserving exact class rankings while preventing exp() overflow at small temperatures.
            weights = ((top_sim - top_sim[:, :1]) / temperature).exp()
            votes = torch.zeros(val_chunk.size(0), num_classes, device=dev, dtype=torch.float32)
            votes.scatter_add_(1, top_labels, weights)

            chunk_y = val_y_all[start:end]
            top1_correct += int((votes.argmax(dim=-1) == chunk_y).sum().item())
            top5_preds = votes.topk(top5_k, dim=-1, largest=True, sorted=True).indices
            top5_correct += int((top5_preds == chunk_y.unsqueeze(-1)).any(dim=-1).sum().item())

    return {
        "top1": 100.0 * top1_correct / n_val,
        "top5": 100.0 * top5_correct / n_val,
    }


def linear_probe_evaluate(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    epochs: int = 50,
    lr: float = 0.1,
    weight_decay: float = 0.0,
    batch_size: int = 256,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Train and evaluate a standardized frozen linear probe (`BatchNorm1d(affine=False) + Linear`).

    Uses an explicit FP32 SGD + cosine-annealing loop with isolated deterministic seeding so
    repeated calls with the same `seed` produce identical results without mutating global RNG.

    Args:
        train_feats: `(N_train, D)` frozen training features.
        train_labels: `(N_train,)` integer class labels in `[0, num_classes)`.
        val_feats: `(N_val, D)` frozen validation features.
        val_labels: `(N_val,)` integer class labels in `[0, num_classes)`.
        num_classes: Total number of target classes (`>= 2`).
        epochs: Number of training epochs over `train_feats`.
        lr: Initial SGD learning rate (decayed with cosine annealing to 0).
        weight_decay: L2 weight decay applied to the linear head.
        batch_size: Mini-batch size for probe training and validation.
        seed: Seed controlling head initialization and epoch shuffling.
        device: Optional device for training/eval (defaults to `train_feats.device`).

    Returns:
        Dictionary with `"top1"` (%), `"top5"` (%), and `"val_loss"` (mean cross-entropy).
    """
    if train_feats.ndim != 2 or val_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D (N, D) feature tensors, got train={tuple(train_feats.shape)} "
            f"and val={tuple(val_feats.shape)}"
        )
    if train_feats.size(1) != val_feats.size(1):
        raise ValueError(
            f"Feature dimension mismatch: train has D={train_feats.size(1)}, "
            f"val has D={val_feats.size(1)}"
        )
    if train_feats.size(0) < 2:
        raise ValueError(
            "linear_probe_evaluate requires at least 2 training samples, "
            f"got {train_feats.size(0)}"
        )
    if val_feats.size(0) == 0:
        raise ValueError("val_feats must be non-empty")
    if train_labels.ndim != 1 or train_labels.size(0) != train_feats.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_feats.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_feats.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_feats.size(0)},), got {tuple(val_labels.shape)}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 2:
        raise ValueError(f"batch_size must be >= 2 for BatchNorm1d, got {batch_size}")

    dev = torch.device(device) if device is not None else train_feats.device
    dim = train_feats.size(1)
    n_train = train_feats.size(0)
    n_val = val_feats.size(0)
    eff_batch = min(batch_size, n_train)

    train_x = train_feats.detach().to(device=dev, dtype=torch.float32)
    train_y = train_labels.detach().to(device=dev, dtype=torch.long)
    val_x = val_feats.detach().to(device=dev, dtype=torch.float32)
    val_y = val_labels.detach().to(device=dev, dtype=torch.long)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        head = nn.Sequential(
            nn.BatchNorm1d(dim, affine=False),
            nn.Linear(dim, num_classes),
        ).to(dev)

    optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                end = min(start + eff_batch, n_train)
                # BatchNorm1d in train mode requires >= 2 samples per step.
                if end - start < 2:
                    continue
                idx = perm[start:end]
                logits = head(train_x[idx])
                loss = F.cross_entropy(logits, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        top5_k = min(5, num_classes)
        top1_correct = 0
        top5_correct = 0
        val_loss_sum = 0.0
        eval_chunk = max(batch_size, 1024)

        with eval_mode(head), torch.no_grad():
            for start in range(0, n_val, eval_chunk):
                end = min(start + eval_chunk, n_val)
                logits = head(val_x[start:end])
                chunk_y = val_y[start:end]
                val_loss_sum += float(F.cross_entropy(logits, chunk_y, reduction="sum").item())
                top1_correct += int((logits.argmax(dim=-1) == chunk_y).sum().item())
                top5_preds = logits.topk(top5_k, dim=-1, largest=True, sorted=True).indices
                top5_correct += int((top5_preds == chunk_y.unsqueeze(-1)).any(dim=-1).sum().item())

    return {
        "top1": 100.0 * top1_correct / n_val,
        "top5": 100.0 * top5_correct / n_val,
        "val_loss": val_loss_sum / n_val,
    }
