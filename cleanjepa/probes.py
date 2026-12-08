"""Frozen-representation evaluation: feature extraction, kNN, linear, attentive, and dense probes.

Implements standard self-supervised visual and spatiotemporal evaluation protocols in pure PyTorch
(`torch` only):
  - `extract_features`: frozen pooled `(N, D)` FP32 features under `eval_mode` + `no_grad`.
  - `extract_token_features`: frozen unpooled `(N, M, D)` FP32 patch/tubelet sequence extraction.
  - `knn_evaluate`: cosine-similarity weighted kNN classification (Wu et al. 2018; DINO / I-JEPA),
    chunked over queries so memory stays bounded on large validation sets.
  - `linear_probe_evaluate`: frozen `BatchNorm1d(affine=False) + Linear` classifier trained with
    explicit SGD + cosine annealing (MAE / DINO / I-JEPA linear probe protocol).
  - `AttentiveProbe` / `attentive_probe_evaluate`: V-JEPA / V-JEPA 2 (Bardes et al.) cross-attention
    readout probe with a learned query token attending over frozen patch/tubelet token sequences.
  - `extract_patch_grids` / `DenseLinearProbe` / `train_dense_probe` / `eval_dense_probe`: DINOv2
    (Oquab et al. 2023) linear dense probe, a per-patch `1x1 Conv2d` on normalized frozen patch
    grids with bilinear upsampling, scored with pixel accuracy + mIoU or R^2 + RMSE.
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
_IMAGE_KEYS = ("pixels", "image", "images", "pixel_values", "video", "videos", "clip", "clips")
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
    """Extract `(inputs, labels)` tensors from a tuple/list or mapping batch."""
    if isinstance(batch, Mapping):
        inputs = next((batch[k] for k in _IMAGE_KEYS if k in batch), None)
        labels = next((batch[k] for k in _LABEL_KEYS if k in batch), None)
        if inputs is None or labels is None:
            raise KeyError(
                f"Mapping batch must contain an input key in {_IMAGE_KEYS} and a label key in "
                f"{_LABEL_KEYS}; got keys {sorted(batch)}"
            )
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        inputs, labels = batch[0], batch[1]
    else:
        raise TypeError(
            f"Expected dataloader batch to be a (inputs, labels) tuple/list or mapping, "
            f"got {type(batch).__name__}"
        )

    if not isinstance(inputs, torch.Tensor):
        inputs = torch.as_tensor(inputs)
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels, dtype=torch.long)
    return inputs, labels


def _accepts_return_tokens(encoder: nn.Module) -> bool:
    """Return True if `encoder.forward` declares an explicit `return_tokens` parameter."""
    try:
        params = inspect.signature(encoder.forward).parameters
    except (TypeError, ValueError):
        return False
    return "return_tokens" in params


def _encoder_img_size(encoder: nn.Module) -> int | None:
    """Infer spatial input size `img_size` from image or 3D video ViT encoders."""
    img_size = getattr(encoder, "img_size", None)
    if isinstance(img_size, int):
        return img_size
    h_grid = getattr(encoder, "h_grid", None)
    tubelet = getattr(encoder, "tubelet_embed", None)
    if isinstance(h_grid, int) and isinstance(tubelet, nn.Conv3d):
        return h_grid * int(tubelet.stride[1])
    return None


def _prepare_batch_inputs(
    inputs: torch.Tensor,
    encoder: nn.Module,
    device: torch.device,
    img_size: int | None,
) -> torch.Tensor:
    """Move image (4D) or video (5D) batches to `device`, normalizing uint8 and adapting layout."""
    is_video_encoder = isinstance(getattr(encoder, "tubelet_embed", None), nn.Conv3d)

    if inputs.ndim == 4 and inputs.dtype == torch.uint8:
        if inputs.shape[-1] in (1, 3) and inputs.shape[1] not in (1, 3):
            inputs = inputs.permute(0, 3, 1, 2)
        return gpu_normalize_pixels(inputs.to(device), img_size=img_size)

    if inputs.ndim == 5:
        if inputs.dtype == torch.uint8:
            # Handle channel-last (B, T, H, W, C) -> (B, T, C, H, W) before normalizing.
            if inputs.shape[-1] in (1, 3) and inputs.shape[2] not in (1, 3):
                inputs = inputs.permute(0, 1, 4, 2, 3)
            x = gpu_normalize_pixels(inputs.to(device), img_size=img_size)  # (B, T, C, H, W)
            if is_video_encoder:
                x = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W) for Conv3d tubelet_embed
            return x
        x = inputs.to(device)
        if is_video_encoder:
            in_chans = int(encoder.tubelet_embed.in_channels)
            if x.shape[1] != in_chans and x.shape[2] == in_chans:
                x = x.permute(0, 2, 1, 3, 4)
        return x

    return inputs.to(device)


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


def _encode_token_batch(
    encoder: nn.Module,
    inputs: torch.Tensor,
    accepts_return_tokens: bool,
) -> torch.Tensor:
    """Encode a batch `(B, ...)` into unpooled `(B, N, D)` patch/tubelet token sequences."""
    tokens = encoder(inputs, return_tokens="patches") if accepts_return_tokens else encoder(inputs)
    if tokens.ndim != 3:
        raise ValueError(
            "extract_token_features requires an encoder returning 3D (B, N, D) tokens, "
            f"got shape {tuple(tokens.shape)}"
        )
    return tokens


@torch.no_grad()
def extract_features(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    pool: str = "mean",
    amp: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen pooled FP32 features `(N, D)` and integer labels `(N,)` from a dataloader.

    Runs `encoder` under `eval_mode` and `torch.no_grad()`. Raw `uint8` image batches `(B, C, H, W)`
    / `(B, H, W, C)` and video batches `(B, T, C, H, W)` / `(B, T, H, W, C)` are automatically moved
    to `device` and ImageNet-normalized via `gpu_normalize_pixels` (resizing to the encoder's
    spatial size and permuting to `(B, C, T, H, W)` for 3D tubelet video encoders). Floating-point
    batches are passed through without re-normalizing.

    Args:
        encoder: Frozen encoder (`ViTEncoder`, `VideoViTEncoder`, `FrozenDINOv2Encoder`, or any
            `nn.Module` returning `(B, D)` or `(B, N, D)` tensors).
        dataloader: Iterable yielding `(inputs, labels)` tuples or mappings with input/label keys.
        device: Target compute device for the forward pass.
        pool: Token pooling strategy: `"mean"` (mean over patch/tubelet tokens), `"cls"` (CLS
            token), or `"concat"` (CLS concatenated with mean patch tokens).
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
    enc_img_size = _encoder_img_size(encoder)

    feat_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, labels = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with _autocast_context(dev, amp):
                feats = _encode_batch(encoder, prepared, pool, accepts_rt)

            feat_chunks.append(feats.detach().float().cpu())
            label_chunks.append(labels.detach().long().reshape(-1).cpu())

    if not feat_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(feat_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def extract_token_features(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    amp: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen unpooled FP32 token sequences `(N_samples, N_tokens, D)` and labels `(N,)`.

    Runs `encoder` under `eval_mode` and `torch.no_grad()`, returning per-sample spatial patch or
    spatiotemporal tubelet token sequences ready for `AttentiveProbe` / `attentive_probe_evaluate`.
    Handles both 4D image batches and 5D video clip batches identically to `extract_features`.

    Args:
        encoder: Frozen encoder (`ViTEncoder`, `VideoViTEncoder`, `FrozenDINOv2Encoder`, or any
            `nn.Module` returning `(B, N_tokens, D)` token sequences).
        dataloader: Iterable yielding `(inputs, labels)` tuples or mappings with input/label keys.
        device: Target compute device for the forward pass.
        amp: Autocast precision for the forward pass: `"none"`, `"bf16"`, or `"fp16"`.

    Returns:
        Tuple `(tokens, labels)` on CPU:
            - `tokens`: `(N_samples, N_tokens, D)` float32 tensor.
            - `labels`: `(N_samples,)` int64 tensor.
    """
    if amp not in _VALID_AMPS:
        raise ValueError(f"Unknown amp={amp!r}; expected one of {_VALID_AMPS}")

    dev = torch.device(device)
    accepts_rt = _accepts_return_tokens(encoder)
    enc_img_size = _encoder_img_size(encoder)

    token_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, labels = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with _autocast_context(dev, amp):
                tokens = _encode_token_batch(encoder, prepared, accepts_rt)

            token_chunks.append(tokens.detach().float().cpu())
            label_chunks.append(labels.detach().long().reshape(-1).cpu())

    if not token_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(token_chunks, dim=0), torch.cat(label_chunks, dim=0)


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


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block where a learned query attends over frozen tokens."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.dim_head = embed_dim // num_heads
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = dropout

        hidden = int(embed_dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Cross-attend `query` `(B, Q, D)` over `tokens` `(B, N, D)` -> `(B, Q, D)`."""
        B, Q, D = query.shape
        N = tokens.size(1)
        q = (
            self.q_proj(self.norm_q(query))
            .reshape(B, Q, self.num_heads, self.dim_head)
            .transpose(1, 2)
        )  # (B, H, Q, Dh)
        kv = (
            self.kv_proj(self.norm_kv(tokens))
            .reshape(B, N, 2, self.num_heads, self.dim_head)
            .permute(2, 0, 3, 1, 4)
        )  # (2, B, H, N, Dh)
        k, v = kv.unbind(0)
        drop = self.drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)  # (B, H, Q, Dh)
        attn = attn.transpose(1, 2).reshape(B, Q, D)
        query = query + self.proj(attn)
        query = query + self.mlp(self.norm_mlp(query))
        return query


class AttentiveProbe(nn.Module):
    """V-JEPA cross-attention readout probe over frozen patch/tubelet token sequences.

    Follows V-JEPA / V-JEPA 2 (Bardes et al.): a learned query token attends over frozen encoder
    token sequences `(B, N, D)` via `depth` cross-attention blocks, followed by `LayerNorm` and a
    linear classification head `(B, num_classes)`.

    Args:
        embed_dim: Token embedding dimension `D`.
        num_classes: Number of target classes (`>= 2`).
        num_heads: Number of attention heads (must divide `embed_dim`).
        depth: Number of cross-attention readout blocks (`>= 1`).
        mlp_ratio: FFN expansion ratio inside each cross-attention block.
        dropout: Attention and FFN dropout probability.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        num_heads: int = 6,
        depth: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.depth = depth

        self.query_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                _CrossAttentionBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.query_token, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Read out class logits from frozen token sequences `(B, N, D)` -> `(B, num_classes)`."""
        if tokens.ndim != 3 or tokens.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected tokens of shape (B, N, {self.embed_dim}), got {tuple(tokens.shape)}"
            )
        query = self.query_token.expand(tokens.size(0), -1, -1)  # (B, 1, D)
        for blk in self.blocks:
            query = blk(query, tokens)
        pooled = self.norm(query).squeeze(1)  # (B, D)
        return self.head(pooled)


def attentive_probe_evaluate(
    train_tokens: torch.Tensor,
    train_labels: torch.Tensor,
    val_tokens: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    num_heads: int = 6,
    depth: int = 1,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 128,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Train and evaluate a V-JEPA `AttentiveProbe` on frozen token sequences `(N, M, D)`.

    Runs an explicit FP32 AdamW + cosine-annealing training loop with isolated deterministic
    seeding so repeated calls with the same `seed` produce identical results without mutating
    global RNG state.

    Args:
        train_tokens: `(N_train, M, D)` frozen training token sequences.
        train_labels: `(N_train,)` integer class labels in `[0, num_classes)`.
        val_tokens: `(N_val, M, D)` frozen validation token sequences.
        val_labels: `(N_val,)` integer class labels in `[0, num_classes)`.
        num_classes: Total number of target classes (`>= 2`).
        num_heads: Number of cross-attention heads (must divide `D`).
        depth: Number of cross-attention readout blocks (`>= 1`).
        mlp_ratio: FFN expansion ratio inside each cross-attention block.
        dropout: Dropout rate inside the attentive probe.
        epochs: Number of training epochs over `train_tokens`.
        lr: Initial AdamW learning rate (decayed with cosine annealing to 0).
        weight_decay: AdamW weight decay.
        batch_size: Mini-batch size for training and chunked validation.
        seed: Seed controlling probe initialization and epoch shuffling.
        device: Optional compute device (defaults to `train_tokens.device`).

    Returns:
        Dictionary with `"top1"` (%), `"top5"` (%), and `"val_loss"` (mean cross-entropy).
    """
    if train_tokens.ndim != 3 or val_tokens.ndim != 3:
        raise ValueError(
            f"Expected 3D (N, M, D) token tensors, got train={tuple(train_tokens.shape)} "
            f"and val={tuple(val_tokens.shape)}"
        )
    if train_tokens.size(2) != val_tokens.size(2):
        raise ValueError(
            f"Token embedding dimension mismatch: train has D={train_tokens.size(2)}, "
            f"val has D={val_tokens.size(2)}"
        )
    if train_tokens.size(0) == 0 or val_tokens.size(0) == 0:
        raise ValueError("train_tokens and val_tokens must both be non-empty")
    if train_tokens.size(1) == 0 or val_tokens.size(1) == 0:
        raise ValueError("Token sequence length M must be >= 1")
    if train_labels.ndim != 1 or train_labels.size(0) != train_tokens.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_tokens.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_tokens.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_tokens.size(0)},), got {tuple(val_labels.shape)}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device) if device is not None else train_tokens.device
    dim = train_tokens.size(2)
    n_train = train_tokens.size(0)
    n_val = val_tokens.size(0)
    eff_batch = min(batch_size, n_train)

    train_x = train_tokens.detach().to(device=dev, dtype=torch.float32)
    train_y = train_labels.detach().to(device=dev, dtype=torch.long)
    val_x = val_tokens.detach().to(device=dev, dtype=torch.float32)
    val_y = val_labels.detach().to(device=dev, dtype=torch.long)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        probe = AttentiveProbe(
            embed_dim=dim,
            num_classes=num_classes,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        ).to(dev)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        probe.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                end = min(start + eff_batch, n_train)
                idx = perm[start:end]
                logits = probe(train_x[idx])
                loss = F.cross_entropy(logits, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        top5_k = min(5, num_classes)
        top1_correct = 0
        top5_correct = 0
        val_loss_sum = 0.0
        eval_chunk = max(batch_size, 256)

        with eval_mode(probe), torch.no_grad():
            for start in range(0, n_val, eval_chunk):
                end = min(start + eval_chunk, n_val)
                logits = probe(val_x[start:end])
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


_VALID_DENSE_TASKS = ("classification", "regression")
_VALID_DENSE_NORMS = ("batchnorm", "layernorm")


def _tokens_to_patch_grid(encoder: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Reshape patch/tubelet tokens `(B, N, D)` into a spatial grid `(B, H_p, W_p, D)`.

    Video encoders exposing `t_grid` / `h_grid` / `w_grid` return `N = T_p * H_p * W_p` tubelet
    tokens in `(t, h, w)` raster order; they are averaged over `T_p` so the grid is clip-level
    spatial. Image encoders use `grid_size` when present, else a square `N = H_p * W_p`.
    """
    B, N, D = tokens.shape
    t_grid = getattr(encoder, "t_grid", None)
    h_grid = getattr(encoder, "h_grid", None)
    w_grid = getattr(encoder, "w_grid", None)
    if all(isinstance(g, int) for g in (t_grid, h_grid, w_grid)):
        if N != t_grid * h_grid * w_grid:
            raise ValueError(f"Expected {t_grid}*{h_grid}*{w_grid} tubelet tokens, got N={N}")
        return tokens.reshape(B, t_grid, h_grid, w_grid, D).mean(dim=1)  # (B, H_p, W_p, D)

    grid = getattr(encoder, "grid_size", None)
    side = grid if isinstance(grid, int) else round(N**0.5)
    if side * side != N:
        raise ValueError(
            f"Cannot reshape N={N} patch tokens into a square grid; the encoder needs a "
            "`grid_size` (image) or `t_grid`/`h_grid`/`w_grid` (video) attribute"
        )
    return tokens.reshape(B, side, side, D)  # (B, H_p, W_p, D)


@torch.no_grad()
def extract_patch_grids(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    amp: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen FP32 patch grids `(N, H_p, W_p, D)` and dense targets for `DenseLinearProbe`.

    Runs `encoder` under `eval_mode` and `torch.no_grad()` with the same input handling as
    `extract_features`. Video tubelet tokens are averaged over the temporal grid. Dense targets
    are returned unchanged, at their own resolution.

    Args:
        encoder: Frozen `ViTEncoder`, `VideoViTEncoder`, or any encoder returning patch tokens
            `(B, N, D)` that form a square grid.
        dataloader: Iterable yielding `(inputs, targets)` tuples or mappings, where `targets` are
            integer masks `(B, H, W)` or float maps `(B, H, W)` / `(B, C, H, W)`.
        device: Target compute device for the forward pass.
        amp: Autocast precision for the forward pass: `"none"`, `"bf16"`, or `"fp16"`.

    Returns:
        Tuple `(grids, targets)` on CPU:
            - `grids`: `(N, H_p, W_p, D)` float32 tensor.
            - `targets`: `(N, H, W)` or `(N, C, H, W)` tensor with the dataloader's dtype.
    """
    if amp not in _VALID_AMPS:
        raise ValueError(f"Unknown amp={amp!r}; expected one of {_VALID_AMPS}")

    dev = torch.device(device)
    accepts_rt = _accepts_return_tokens(encoder)
    enc_img_size = _encoder_img_size(encoder)

    grid_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, targets = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with _autocast_context(dev, amp):
                tokens = _encode_token_batch(encoder, prepared, accepts_rt)
            grid_chunks.append(_tokens_to_patch_grid(encoder, tokens.detach().float()).cpu())
            target_chunks.append(targets.detach().cpu())

    if not grid_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(grid_chunks, dim=0), torch.cat(target_chunks, dim=0)


class DenseLinearProbe(nn.Module):
    """Per-patch linear head on frozen patch grids, upsampled bilinearly to the target size.

    Follows the DINOv2 (Oquab et al. 2023) linear segmentation protocol: a parameter-free
    normalization followed by a `1x1 Conv2d` maps each frozen patch embedding to per-class
    logits (or regression outputs), which are bilinearly upsampled to the label resolution.
    The head sees one patch at a time, so it only succeeds if the spatial structure is already
    present in the frozen patch tokens.

    Args:
        embed_dim: Patch embedding dimension `D`.
        num_outputs: Number of classes for dense classification, or output channels for dense
            regression.
        norm: `"batchnorm"` (`BatchNorm2d(affine=False)`) or `"layernorm"`
            (`LayerNorm(elementwise_affine=False)` over `D` per patch).
    """

    def __init__(self, embed_dim: int, num_outputs: int, norm: str = "batchnorm") -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if num_outputs < 1:
            raise ValueError(f"num_outputs must be >= 1, got {num_outputs}")
        if norm not in _VALID_DENSE_NORMS:
            raise ValueError(f"Unknown norm={norm!r}; expected one of {_VALID_DENSE_NORMS}")
        self.embed_dim = embed_dim
        self.num_outputs = num_outputs
        self.norm_type = norm
        if norm == "batchnorm":
            self.norm: nn.Module = nn.BatchNorm2d(embed_dim, affine=False)
        else:
            self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.head = nn.Conv2d(embed_dim, num_outputs, kernel_size=1)

    def forward(self, grid: torch.Tensor, out_size: tuple[int, int] | None = None) -> torch.Tensor:
        """Map patch grids `(B, H_p, W_p, D)` to dense outputs `(B, num_outputs, H, W)`.

        Args:
            grid: `(B, H_p, W_p, D)` frozen patch embeddings.
            out_size: Target `(H, W)`; outputs stay at `(H_p, W_p)` when `None`.
        """
        if grid.ndim != 4 or grid.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected grid of shape (B, H_p, W_p, {self.embed_dim}), got {tuple(grid.shape)}"
            )
        if self.norm_type == "layernorm":
            x = self.norm(grid).permute(0, 3, 1, 2)  # (B, D, H_p, W_p)
        else:
            x = self.norm(grid.permute(0, 3, 1, 2))  # (B, D, H_p, W_p)
        out = self.head(x)  # (B, num_outputs, H_p, W_p)
        if out_size is not None and tuple(out.shape[-2:]) != tuple(out_size):
            out = F.interpolate(out, size=tuple(out_size), mode="bilinear", align_corners=False)
        return out


def _check_dense_inputs(
    grids: torch.Tensor, targets: torch.Tensor, task: str, name: str
) -> torch.Tensor:
    """Validate `(N, H_p, W_p, D)` grids against dense targets; return targets in loss layout."""
    if task not in _VALID_DENSE_TASKS:
        raise ValueError(f"Unknown task={task!r}; expected one of {_VALID_DENSE_TASKS}")
    if grids.ndim != 4:
        raise ValueError(f"{name} grids must be 4D (N, H_p, W_p, D), got {tuple(grids.shape)}")
    if grids.size(0) == 0:
        raise ValueError(f"{name} grids must be non-empty")
    if targets.size(0) != grids.size(0):
        raise ValueError(f"{name} targets have {targets.size(0)} samples, grids {grids.size(0)}")
    if task == "classification":
        if targets.ndim != 3:
            raise ValueError(
                f"{name} classification targets must be (N, H, W), got {tuple(targets.shape)}"
            )
        return targets.long()
    if targets.ndim == 3:
        targets = targets.unsqueeze(1)  # (N, 1, H, W)
    if targets.ndim != 4:
        raise ValueError(
            f"{name} regression targets must be (N, H, W) or (N, C, H, W), "
            f"got {tuple(targets.shape)}"
        )
    return targets.float()


def train_dense_probe(
    train_grids: torch.Tensor,
    train_targets: torch.Tensor,
    num_outputs: int,
    task: str = "classification",
    norm: str = "batchnorm",
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    ignore_index: int = 255,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> DenseLinearProbe:
    """Train a `DenseLinearProbe` on frozen patch grids with an explicit AdamW + cosine loop.

    Classification uses per-pixel cross-entropy (skipping `ignore_index`); regression uses MSE.
    Outputs are upsampled to the target resolution before the loss. Seeding is isolated, so
    repeated calls with the same `seed` give identical probes without mutating global RNG.

    Args:
        train_grids: `(N, H_p, W_p, D)` frozen patch grids.
        train_targets: `(N, H, W)` integer masks in `[0, num_outputs)` (classification) or
            `(N, H, W)` / `(N, C, H, W)` float maps with `C = num_outputs` (regression).
        num_outputs: Number of classes or regression channels.
        task: `"classification"` or `"regression"`.
        norm: `"batchnorm"` or `"layernorm"` (see `DenseLinearProbe`).
        epochs: Number of training epochs.
        lr: Initial AdamW learning rate (cosine-annealed to 0).
        weight_decay: AdamW weight decay.
        batch_size: Mini-batch size.
        ignore_index: Mask value skipped by the classification loss.
        seed: Seed controlling head initialization and epoch shuffling.
        device: Optional compute device (defaults to `train_grids.device`).

    Returns:
        The trained `DenseLinearProbe` in eval mode.
    """
    targets = _check_dense_inputs(train_grids, train_targets, task, "train")
    if task == "classification" and num_outputs < 2:
        raise ValueError(f"num_outputs must be >= 2 for classification, got {num_outputs}")
    if task == "regression" and targets.size(1) != num_outputs:
        raise ValueError(
            f"Regression targets have {targets.size(1)} channels, num_outputs={num_outputs}"
        )
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device) if device is not None else train_grids.device
    n_train = train_grids.size(0)
    eff_batch = min(batch_size, n_train)
    out_size = (int(targets.size(-2)), int(targets.size(-1)))

    train_x = train_grids.detach().to(device=dev, dtype=torch.float32)
    train_y = targets.detach().to(dev)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        probe = DenseLinearProbe(train_x.size(-1), num_outputs, norm=norm).to(dev)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        probe.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                idx = perm[start : start + eff_batch]
                outputs = probe(train_x[idx], out_size=out_size)  # (b, C, H, W)
                if task == "classification":
                    loss = F.cross_entropy(outputs, train_y[idx], ignore_index=ignore_index)
                else:
                    loss = F.mse_loss(outputs, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()
    probe.eval()
    return probe


@torch.no_grad()
def eval_dense_probe(
    probe: DenseLinearProbe,
    val_grids: torch.Tensor,
    val_targets: torch.Tensor,
    task: str = "classification",
    ignore_index: int = 255,
    batch_size: int = 64,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate a `DenseLinearProbe` with standard dense metrics accumulated over all pixels.

    Classification: pixel accuracy and mean IoU (percent) from one confusion matrix over the
    whole split, skipping `ignore_index` pixels; mIoU averages over classes that appear in the
    targets or predictions. Regression: `R^2` (one minus residual over total sum of squares, per
    output channel, averaged over channels) and `RMSE`.

    Args:
        probe: Trained `DenseLinearProbe`.
        val_grids: `(N, H_p, W_p, D)` frozen patch grids.
        val_targets: Dense targets in the layout `train_dense_probe` accepts.
        task: `"classification"` or `"regression"`.
        ignore_index: Mask value skipped by classification metrics.
        batch_size: Evaluation chunk size.
        device: Optional compute device (defaults to the probe's device).

    Returns:
        Classification: `{"pixel_acc", "miou", "val_loss"}` (`val_loss` is mean cross-entropy).
        Regression: `{"r2", "rmse", "val_loss"}` (`val_loss` is mean squared error).
    """
    targets = _check_dense_inputs(val_grids, val_targets, task, "val")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    dev = torch.device(device) if device is not None else next(probe.parameters()).device
    n_val = val_grids.size(0)
    out_size = (int(targets.size(-2)), int(targets.size(-1)))
    c = probe.num_outputs

    with eval_mode(probe), disable_autocast(dev):
        if task == "classification":
            confusion = torch.zeros(c * c, dtype=torch.float64, device=dev)
            loss_sum, n_valid = 0.0, 0
            for start in range(0, n_val, batch_size):
                x = val_grids[start : start + batch_size].to(device=dev, dtype=torch.float32)
                y = targets[start : start + batch_size].to(dev)
                logits = probe(x, out_size=out_size)  # (b, C, H, W)
                valid = y != ignore_index
                true = y[valid]
                if true.numel() == 0:
                    continue
                if int(true.min().item()) < 0 or int(true.max().item()) >= c:
                    raise ValueError(f"Mask values must lie in [0, {c}) or equal ignore_index")
                loss_sum += float(
                    F.cross_entropy(logits, y, ignore_index=ignore_index, reduction="sum").item()
                )
                n_valid += true.numel()
                pred = logits.argmax(dim=1)[valid]
                confusion += torch.bincount(true * c + pred, minlength=c * c).to(confusion.dtype)
            if n_valid == 0:
                raise ValueError("val_targets contain no pixels other than ignore_index")
            conf = confusion.reshape(c, c)  # rows: target class, columns: predicted class
            tp = conf.diagonal()
            union = conf.sum(dim=0) + conf.sum(dim=1) - tp
            present = union > 0
            return {
                "pixel_acc": 100.0 * float(tp.sum().item()) / n_valid,
                "miou": 100.0 * float((tp[present] / union[present]).mean().item()),
                "val_loss": loss_sum / n_valid,
            }

        # Regression: per-channel float64 sums, so the total sum of squares is exact over the split.
        sq_err = torch.zeros(c, dtype=torch.float64, device=dev)
        y_sum = torch.zeros(c, dtype=torch.float64, device=dev)
        y_sq_sum = torch.zeros(c, dtype=torch.float64, device=dev)
        n_pix = 0
        for start in range(0, n_val, batch_size):
            x = val_grids[start : start + batch_size].to(device=dev, dtype=torch.float32)
            y = targets[start : start + batch_size].to(dev).double()
            if y.size(1) != c:
                raise ValueError(f"Regression targets have {y.size(1)} channels, probe outputs {c}")
            pred = probe(x, out_size=out_size).double()  # (b, C, H, W)
            sq_err += (pred - y).pow(2).sum(dim=(0, 2, 3))
            y_sum += y.sum(dim=(0, 2, 3))
            y_sq_sum += y.pow(2).sum(dim=(0, 2, 3))
            n_pix += y.size(0) * y.size(2) * y.size(3)
        sst = (y_sq_sum - y_sum.pow(2) / n_pix).clamp_min(1e-12)
        mse = float(sq_err.sum().item()) / (n_pix * c)
        return {
            "r2": float((1.0 - sq_err / sst).mean().item()),
            "rmse": mse**0.5,
            "val_loss": mse,
        }
