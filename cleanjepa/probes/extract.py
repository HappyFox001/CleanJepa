"""Frozen feature, token sequence, and spatial patch-grid extraction helpers."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.training import autocast_context
from cleanjepa.utils import eval_mode

_VALID_POOLS = ("mean", "cls", "concat")
_IMAGE_KEYS = ("pixels", "image", "images", "pixel_values", "video", "videos", "clip", "clips")
_LABEL_KEYS = ("label", "labels", "target", "targets")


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


def _layer_kwargs(last_n_layers: int) -> dict[str, int]:
    # Preserve the default call for third-party encoders without n_last_blocks.
    return {"n_last_blocks": last_n_layers} if last_n_layers != 1 else {}


def _encode_batch(
    encoder: nn.Module,
    images: torch.Tensor,
    pool: str,
    accepts_return_tokens: bool,
    **encoder_kwargs: int,
) -> torch.Tensor:
    """Encode a batch `(B, ...)` into `(B, D)` pooled features."""
    if accepts_return_tokens:
        if pool == "cls":
            out = encoder(images, return_tokens="cls", **encoder_kwargs)
            if out.ndim != 2:
                raise ValueError(f"Expected (B, D) CLS output, got shape {tuple(out.shape)}")
            return out
        if pool == "mean":
            tokens = encoder(images, return_tokens="patches", **encoder_kwargs)
            if tokens.ndim == 2:
                return tokens
            if tokens.ndim != 3:
                raise ValueError(
                    f"Expected (B, N, D) patch tokens, got shape {tuple(tokens.shape)}"
                )
            return tokens.mean(dim=1)
        # pool == "concat": CLS token concatenated with mean patch token when CLS exists.
        tokens = encoder(images, return_tokens="all", **encoder_kwargs)
        if tokens.ndim == 2:
            return tokens
        if tokens.ndim != 3:
            raise ValueError(f"Expected (B, N, D) tokens, got shape {tuple(tokens.shape)}")
        if getattr(encoder, "use_cls_token", False) and tokens.size(1) > 1:
            return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)
        return tokens.mean(dim=1)

    out = encoder(images, **encoder_kwargs)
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
    **encoder_kwargs: int,
) -> torch.Tensor:
    """Encode a batch `(B, ...)` into unpooled `(B, N, D)` patch/tubelet token sequences."""
    tokens = (
        encoder(inputs, return_tokens="patches", **encoder_kwargs)
        if accepts_return_tokens
        else encoder(inputs, **encoder_kwargs)
    )
    if tokens.ndim != 3:
        raise ValueError(
            "extract_token_features requires an encoder returning 3D (B, N, D) tokens, "
            f"got shape {tuple(tokens.shape)}"
        )
    return tokens


def _tokens_to_patch_grid(encoder: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Reshape patch/tubelet tokens `(B, N, D)` into a spatial grid `(B, H_p, W_p, D)`."""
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
def extract_features(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    pool: str = "mean",
    amp: str = "none",
    last_n_layers: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen pooled FP32 features `(N, D)` and integer labels `(N,)` from a dataloader.

    With last_n_layers=k, D includes the concatenated features of all k selected blocks.
    """
    if pool not in _VALID_POOLS:
        raise ValueError(f"Unknown pool={pool!r}; expected one of {_VALID_POOLS}")

    dev = torch.device(device)
    autocast_context(dev, amp)  # validate amp before iterating
    accepts_rt = _accepts_return_tokens(encoder)
    kwargs = _layer_kwargs(last_n_layers)
    enc_img_size = _encoder_img_size(encoder)

    feat_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, labels = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with autocast_context(dev, amp):
                feats = _encode_batch(encoder, prepared, pool, accepts_rt, **kwargs)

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
    last_n_layers: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen unpooled FP32 token sequences `(N_samples, N_tokens, D)` and labels `(N,)`.

    With last_n_layers=k, D includes the concatenated features of all k selected blocks.
    """
    dev = torch.device(device)
    autocast_context(dev, amp)
    accepts_rt = _accepts_return_tokens(encoder)
    kwargs = _layer_kwargs(last_n_layers)
    enc_img_size = _encoder_img_size(encoder)

    token_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, labels = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with autocast_context(dev, amp):
                tokens = _encode_token_batch(encoder, prepared, accepts_rt, **kwargs)

            token_chunks.append(tokens.detach().float().cpu())
            label_chunks.append(labels.detach().long().reshape(-1).cpu())

    if not token_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(token_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def extract_patch_grids(
    encoder: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    amp: str = "none",
    last_n_layers: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen FP32 patch grids `(N, H_p, W_p, D)` and dense targets for `DenseLinearProbe`.

    With last_n_layers=k, D includes the concatenated features of all k selected blocks.
    """
    dev = torch.device(device)
    autocast_context(dev, amp)
    accepts_rt = _accepts_return_tokens(encoder)
    kwargs = _layer_kwargs(last_n_layers)
    enc_img_size = _encoder_img_size(encoder)

    grid_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []

    with eval_mode(encoder), torch.no_grad():
        for batch in dataloader:
            inputs, targets = _unpack_batch(batch)
            prepared = _prepare_batch_inputs(inputs, encoder, dev, enc_img_size)
            with autocast_context(dev, amp):
                tokens = _encode_token_batch(encoder, prepared, accepts_rt, **kwargs)
            grid_chunks.append(_tokens_to_patch_grid(encoder, tokens.detach().float()).cpu())
            target_chunks.append(targets.detach().cpu())

    if not grid_chunks:
        raise ValueError("dataloader yielded no batches")

    return torch.cat(grid_chunks, dim=0), torch.cat(target_chunks, dim=0)
