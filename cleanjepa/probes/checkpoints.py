"""Encoder checkpoint loaders and synthetic probe datasets for Track A evaluation."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from cleanjepa.checkpoint import load_world_model
from cleanjepa.models import build_encoder
from cleanjepa.training import strip_compile_prefix


class SyntheticClusterDataset(Dataset):
    """Deterministic pure-PyTorch synthetic clustered RGB image dataset for smoke runs.

    Each class has a distinct spatial color pattern across quadrants plus per-sample Gaussian noise.
    Yields `(image, label)` where `image` is `(3, img_size, img_size)` uint8 in `[0, 255]` and
    `label` is an integer in `[0, num_classes)`.
    """

    def __init__(
        self,
        num_samples: int = 128,
        img_size: int = 32,
        num_classes: int = 4,
        seed: int = 0,
        noise_std: float = 20.0,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes

        proto_gen = torch.Generator().manual_seed(10_000 + num_classes * 31 + img_size)
        grid = max(2, min(4, img_size // 4))
        coarse = torch.rand(num_classes, 3, grid, grid, generator=proto_gen) * 190.0 + 32.0
        prototypes = torch.nn.functional.interpolate(
            coarse, size=(img_size, img_size), mode="nearest"
        )  # (C, 3, H, W)

        gen = torch.Generator().manual_seed(seed)
        labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        perm = torch.randperm(num_samples, generator=gen)
        self.labels = labels[perm]
        noise = torch.randn(num_samples, 3, img_size, img_size, generator=gen) * noise_std
        self.images = (prototypes[self.labels] + noise).clamp(0.0, 255.0).to(torch.uint8)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.labels[index].item())


class SyntheticVideoClusterDataset(Dataset):
    """Deterministic pure-PyTorch synthetic moving-square RGB video dataset for smoke runs.

    Yields `(clip, label)` where `clip` is `(T, 3, img_size, img_size)` uint8 in `[0, 255]`
    and `label` is an integer in `[0, num_classes)`.
    """

    def __init__(
        self,
        num_samples: int = 64,
        num_frames: int = 8,
        img_size: int = 16,
        num_classes: int = 4,
        seed: int = 0,
        noise_std: float = 12.0,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if num_frames < 2:
            raise ValueError(f"num_frames must be >= 2, got {num_frames}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.num_samples = num_samples
        self.num_frames = num_frames
        self.img_size = img_size
        self.num_classes = num_classes

        gen = torch.Generator().manual_seed(seed)
        labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        perm = torch.randperm(num_samples, generator=gen)
        self.labels = labels[perm]

        proto_gen = torch.Generator().manual_seed(20_000 + num_classes * 37 + img_size)
        colors = torch.rand(num_classes, 3, generator=proto_gen) * 160.0 + 75.0  # (C, 3)
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
        box = max(2, img_size // 4)
        span = max(1, img_size - box)

        clips = torch.full((num_samples, num_frames, 3, img_size, img_size), 32.0)
        for i in range(num_samples):
            cls = int(self.labels[i].item())
            dy, dx = directions[cls % len(directions)]
            r0 = int(torch.randint(0, span + 1, (1,), generator=gen).item())
            c0 = int(torch.randint(0, span + 1, (1,), generator=gen).item())
            color = colors[cls].view(3, 1, 1)
            for t in range(num_frames):
                r = (r0 + t * dy * max(1, span // num_frames)) % (span + 1)
                c = (c0 + t * dx * max(1, span // num_frames)) % (span + 1)
                clips[i, t, :, r : r + box, c : c + box] = color

        noise = torch.randn(clips.shape, generator=gen) * noise_std
        self.clips = (clips + noise).clamp(0.0, 255.0).to(torch.uint8)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.clips[index], int(self.labels[index].item())


class SyntheticDenseDataset(Dataset):
    """Deterministic pure-PyTorch synthetic segmentation dataset for dense-probe smoke runs.

    Yields `(image, mask)` where `image` is `(3, img_size, img_size)` uint8 (or
    `(num_frames, 3, img_size, img_size)` when `num_frames` is set) and `mask` is
    `(img_size, img_size)` int64.
    """

    def __init__(
        self,
        num_samples: int = 128,
        img_size: int = 32,
        num_classes: int = 4,
        seed: int = 0,
        noise_std: float = 20.0,
        num_frames: int | None = None,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if img_size < 2:
            raise ValueError(f"img_size must be >= 2, got {img_size}")
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.num_frames = num_frames

        proto_gen = torch.Generator().manual_seed(30_000 + num_classes * 41 + img_size)
        colors = torch.rand(num_classes, 3, generator=proto_gen) * 190.0 + 32.0  # (C, 3)

        gen = torch.Generator().manual_seed(seed)
        box = img_size // 2
        span = img_size - box
        fg = 1 + torch.arange(num_samples, dtype=torch.long) % (num_classes - 1)
        fg = fg[torch.randperm(num_samples, generator=gen)]
        masks = torch.zeros(num_samples, img_size, img_size, dtype=torch.long)
        for i in range(num_samples):
            r0 = int(torch.randint(0, span + 1, (1,), generator=gen).item())
            c0 = int(torch.randint(0, span + 1, (1,), generator=gen).item())
            masks[i, r0 : r0 + box, c0 : c0 + box] = fg[i]
        self.masks = masks
        images = colors[masks].permute(0, 3, 1, 2)  # (N, 3, H, W)
        noise = torch.randn(images.shape, generator=gen) * noise_std
        self.images = (images + noise).clamp(0.0, 255.0).to(torch.uint8)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.num_frames is not None:
            image = image.unsqueeze(0).expand(self.num_frames, -1, -1, -1).contiguous()
        return image, self.masks[index]


def _extract_encoder_module(model: nn.Module, which: str = "auto") -> nn.Module:
    """Unwrap a world model or JEPA container (`nn.ModuleDict`) to its visual encoder."""
    if isinstance(model, nn.ModuleDict):
        target_key = next((k for k in ("target_encoder", "target") if k in model), None)
        if which == "target":
            if target_key is None:
                raise ValueError(
                    "--which target requested, but bundle ModuleDict has no target encoder"
                )
            return model[target_key]
        if which == "encoder":
            if "encoder" not in model:
                raise ValueError(
                    "--which encoder requested, but bundle ModuleDict has no 'encoder'"
                )
            return model["encoder"]
        if target_key is not None:
            return model[target_key]
        if "encoder" in model:
            return model["encoder"]
        raise ValueError(f"ModuleDict bundle has no encoder key; got {sorted(model)}")
    inner = getattr(model, "encoder", None)
    if isinstance(inner, nn.Module):
        return inner
    return model


def is_video_encoder(encoder: nn.Module, enc_cfg: Mapping[str, object]) -> bool:
    """Return True if `encoder` or its config describes a 3D spatiotemporal video encoder."""
    if isinstance(getattr(encoder, "tubelet_embed", None), nn.Conv3d):
        return True
    name = str(enc_cfg.get("encoder", enc_cfg.get("name", "")))
    return name == "video_vit"


def infer_encoder_spatial_and_temporal(
    encoder: nn.Module,
    enc_cfg: Mapping[str, object],
    default_img_size: int,
    default_num_frames: int,
) -> tuple[int, int]:
    """Infer `(img_size, num_frames)` expected by `encoder`."""
    img_size = getattr(encoder, "img_size", None)
    if not isinstance(img_size, int):
        h_grid = getattr(encoder, "h_grid", None)
        tubelet = getattr(encoder, "tubelet_embed", None)
        if isinstance(h_grid, int) and isinstance(tubelet, nn.Conv3d):
            img_size = h_grid * int(tubelet.stride[1])
        else:
            img_size = int(enc_cfg.get("img_size", default_img_size))

    t_grid = getattr(encoder, "t_grid", None)
    tubelet = getattr(encoder, "tubelet_embed", None)
    if isinstance(t_grid, int) and isinstance(tubelet, nn.Conv3d):
        num_frames = t_grid * int(tubelet.stride[0])
    else:
        num_frames = int(enc_cfg.get("num_frames", default_num_frames))
    return int(img_size), int(num_frames)


def _select_encoder_state(payload: Mapping[str, Any], which: str) -> Mapping[str, torch.Tensor]:
    """Choose EMA target or online encoder state_dict according to `which`."""
    if which == "target":
        if "target" not in payload:
            raise ValueError("--which target requested, but checkpoint has no 'target' state_dict")
        return payload["target"]
    if which == "encoder":
        if "encoder" not in payload:
            raise ValueError(
                "--which encoder requested, but checkpoint has no 'encoder' state_dict"
            )
        return payload["encoder"]
    if "target" in payload and payload["target"] is not None:
        return payload["target"]
    return payload["encoder"]


def load_encoder_checkpoint(
    ckpt: str,
    device: torch.device,
    which: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load an encoder and its resolved config dict from a CleanJepa checkpoint, dir, or Hub repo.

    Args:
        ckpt: Local `.pt` checkpoint file, `cleanjepa/v2` directory, or Hugging Face Hub repo ID.
        device: Target compute device.
        which: Which weights to prefer when both online and EMA exist: `"auto"` (prefers `"target"`
            when present, else `"encoder"`), `"target"`, or `"encoder"`.

    Returns:
        Tuple `(encoder_in_eval_mode, encoder_config_dict)`.
    """
    path = Path(ckpt)
    if not path.is_file():  # A bundle directory or a Hub repo ID.
        from cleanjepa.hub import from_pretrained

        model, cfg = from_pretrained(ckpt, device=device, return_config=True)
        encoder = _extract_encoder_module(model, which=which).to(device).eval()
        if isinstance(cfg, Mapping):
            inner_cfg = cfg["config"] if isinstance(cfg.get("config"), Mapping) else cfg
            enc_sub = inner_cfg.get("encoder")
            enc_cfg = dict(enc_sub) if isinstance(enc_sub, Mapping) else dict(inner_cfg)
        else:
            enc_cfg = {}
        extra = enc_cfg.pop("extra", None)
        if isinstance(extra, Mapping):
            enc_cfg = {**extra, **enc_cfg}
        return encoder, enc_cfg

    payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt}")

    fmt = payload.get("format")
    if fmt in ("cleanjepa.pretrain_image/v1", "cleanjepa.pretrain_video/v1") or (
        "config" in payload and ("encoder" in payload or "target" in payload)
    ):
        raw_cfg = payload["config"]
        enc_sub = raw_cfg.get("encoder") if isinstance(raw_cfg, Mapping) else None
        enc_cfg = dict(enc_sub) if isinstance(enc_sub, Mapping) else dict(raw_cfg)
        extra = enc_cfg.pop("extra", None)
        if isinstance(extra, Mapping):
            enc_cfg = {**extra, **enc_cfg}
        state = strip_compile_prefix(_select_encoder_state(payload, which))
        if fmt == "cleanjepa.pretrain_video/v1" or "tubelet_embed.weight" in state:
            enc_cfg.setdefault("encoder", "video_vit")
        enc_name = str(enc_cfg.get("encoder", enc_cfg.get("name", "vit")))
        if "cls_token" not in state and enc_name == "vit":
            enc_cfg.setdefault("use_cls_token", False)
        encoder = build_encoder(enc_cfg).to(device)
        encoder.load_state_dict(state)
        encoder.eval()
        return encoder, enc_cfg

    if "model" in payload and "args" in payload:
        wm, wm_cfg, _ = load_world_model(path, device=device)
        encoder = _extract_encoder_module(wm, which=which).to(device).eval()
        return encoder, dict(wm_cfg)

    raise ValueError(
        f"Unrecognized checkpoint structure in {ckpt}; expected pretrain_image, pretrain_video, "
        f"or train_wm checkpoint keys, got {sorted(payload)}"
    )


def make_random_baseline_encoder(
    encoder: nn.Module,
    enc_cfg: Mapping[str, object],
    device: torch.device,
    seed: int,
) -> nn.Module:
    """Construct an untrained random-initialized encoder matching `encoder`'s architecture."""
    fork_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        if enc_cfg and any(k in enc_cfg for k in ("embed_dim", "encoder", "name")):
            try:
                rand_enc = build_encoder(enc_cfg).to(device)
                rand_enc.eval()
                return rand_enc
            except (KeyError, ValueError, TypeError):
                pass

        rand_enc = copy.deepcopy(encoder).to(device)
        for mod in rand_enc.modules():
            reset = getattr(mod, "reset_parameters", None)
            if callable(reset):
                reset()
        for name in ("cls_token", "pos_embed"):
            param = getattr(rand_enc, name, None)
            if isinstance(param, nn.Parameter):
                nn.init.trunc_normal_(param, std=0.02)
        rand_enc.eval()
        return rand_enc
