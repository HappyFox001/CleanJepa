"""Frozen linear, kNN, V-JEPA attentive, and dense patch-level probes for CleanJepa encoders.

Loads a frozen image or video encoder from any CleanJepa checkpoint format:
  - `recipes/pretrain_image.py` (`cleanjepa.pretrain_image/v1`, preferring EMA `target` if present)
  - `recipes/pretrain_video.py` (`cleanjepa.pretrain_video/v1`, preferring EMA `target` if present)
  - `recipes/train_ijepa.py` / `recipes/train_vjepa.py` (preferring EMA `target` if present)
  - `recipes/train_wm.py` / `recipes/train_lewam.py` (`cleanjepa.wm/v1`, extracting `.encoder`)
  - `cleanjepa/v2` local directory or Hugging Face Hub repo ID (via `cleanjepa.hub.from_pretrained`)

Evaluates frozen representations on labeled image (`imagefolder`, `hf`, `webdataset`, `--synthetic`)
or video (`video_folder`, `hdf5`, `--synthetic-video`) datasets via `--probe` (`linear`, `knn`,
`attentive`, or `all`), computes latent health diagnostics (`effective_rank`, `emb_std`,
`emb_min_std`), and always reports a matched random-init baseline (`random/*`) on the same splits.

`--probe dense` trains a `DenseLinearProbe` (DINOv2 linear segmentation head) on frozen patch grids
and reports pixel accuracy and mIoU (`dense_pixel_acc`, `dense_miou`). It needs per-pixel masks,
which only `--synthetic` / `--synthetic-video` provide here (`SyntheticDenseDataset`); the real
dataset loaders yield clip-level labels.

Results are written in standard `cleanjepa.result/v1` JSON format when `--out` is provided.

Differences from official evaluation scripts (I-JEPA / V-JEPA / DINO):
  - Features / token sequences are extracted once over a single deterministic pass (no multi-crop or
    random-crop augmentation during probe training, matching fast frozen-feature probing).
  - Linear probing trains one `BatchNorm1d(affine=False) + Linear` head with SGD + cosine LR and
    attentive probing trains one `AttentiveProbe` head with AdamW + cosine LR rather than sweeping
    a grid of learning rates in parallel.
  - Dense probing trains one `DenseLinearProbe` with AdamW + cosine LR on single-scale frozen patch
    grids (no sliding-window or multi-scale inference) and averages video tubelet tokens over time.

Example:
  python recipes/eval_probe.py --synthetic --probe all --out runs/probe_synthetic.json
  python recipes/eval_probe.py --synthetic-video --probe all --out runs/probe_video.json
  python recipes/eval_probe.py --ckpt runs/ijepa/epoch_10.pt --data /path/to/imagenet \\
      --out runs/ijepa/probe.json
  python recipes/eval_probe.py --ckpt runs/vjepa/epoch_10.pt --data /path/to/videos \\
      --data-source video_folder --probe attentive --out runs/vjepa/probe.json
  python recipes/eval_probe.py --synthetic --probe dense --img-size 32 --patch-size 4 \\
      --out runs/probe_dense.json
"""

from __future__ import annotations

import argparse
import copy
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cleanjepa import (
    VideoViTEncoder,
    ViTEncoder,
    build_encoder,
    import_encoder_modules,
    latent_diagnostics,
    pick_device,
)
from cleanjepa.checkpoint import load_world_model
from cleanjepa.probes import (
    attentive_probe_evaluate,
    eval_dense_probe,
    extract_features,
    extract_patch_grids,
    extract_token_features,
    knn_evaluate,
    linear_probe_evaluate,
    train_dense_probe,
)
from cleanjepa.results import make_result, write_result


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

        # Shared class prototypes determined solely by (img_size, num_classes) so train and val
        # splits generated with different `seed` values share the same class distributions.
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

    Each class corresponds to a distinct spatiotemporal trajectory and color signature across `T`
    frames. Yields `(clip, label)` where `clip` is `(T, 3, img_size, img_size)` uint8 in `[0, 255]`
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

    Class 0 is a noisy background; each sample holds one square of side `img_size // 2` with a
    random foreground class in `[1, num_classes)` at a random position. Every class has its own
    color, so a per-patch probe on spatially faithful patch tokens can segment it, while a probe
    on spatially pooled features cannot. Yields `(image, mask)` where `image` is
    `(3, img_size, img_size)` uint8 (or `(num_frames, 3, img_size, img_size)`, the same frame
    repeated, when `num_frames` is set) and `mask` is `(img_size, img_size)` int64.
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

        # Class colors depend only on (img_size, num_classes), so train and val splits share them.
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


def _strip_compile_prefix(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `torch.compile` `_orig_mod.` prefixes from state dict keys."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in state.items()
    }


def _json_safe(value: Any) -> Any:
    """Recursively convert Path/Tensor/tuple values into JSON-serializable Python types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _build_encoder_from_cfg(cfg: Mapping[str, object]) -> nn.Module:
    """Build a `ViTEncoder`, `VideoViTEncoder`, or registered encoder from a config mapping."""
    enc_name = str(cfg.get("encoder", cfg.get("name", "vit")))
    if enc_name == "video_vit":
        kwargs: dict[str, Any] = {
            "num_frames": int(cfg["num_frames"]),
            "img_size": int(cfg["img_size"]),
            "patch_size": int(cfg["patch_size"]),
            "tubelet_size": int(cfg.get("tubelet_size", 2)),
            "in_chans": int(cfg.get("in_chans", 3)),
            "embed_dim": int(cfg["embed_dim"]),
            "depth": int(cfg["enc_depth"] if "enc_depth" in cfg else cfg["depth"]),
            "heads": int(cfg["enc_heads"] if "enc_heads" in cfg else cfg["heads"]),
            "mlp_ratio": float(cfg.get("mlp_ratio", 4.0)),
            "dropout": float(cfg.get("dropout", 0.0)),
        }
        sig_params = inspect.signature(VideoViTEncoder.__init__).parameters
        for opt_key in ("pos_embed_type", "norm_eps", "uniform_power"):
            if opt_key in cfg and opt_key in sig_params:
                kwargs[opt_key] = cfg[opt_key]
        return VideoViTEncoder(**kwargs)

    if enc_name != "vit":
        return build_encoder(cfg)

    kwargs = {
        "img_size": int(cfg["img_size"]),
        "patch_size": int(cfg["patch_size"]),
        "in_chans": int(cfg.get("in_chans", 3)),
        "embed_dim": int(cfg["embed_dim"]),
        "depth": int(cfg["enc_depth"] if "enc_depth" in cfg else cfg["depth"]),
        "heads": int(cfg["enc_heads"] if "enc_heads" in cfg else cfg["heads"]),
        "mlp_ratio": float(cfg.get("mlp_ratio", 4.0)),
        "dropout": float(cfg.get("dropout", 0.0)),
    }
    if "use_cls_token" in cfg:
        kwargs["use_cls_token"] = bool(cfg["use_cls_token"])
    # Forward optional official I-JEPA architecture flags if supported by this ViTEncoder version.
    sig_params = inspect.signature(ViTEncoder.__init__).parameters
    for opt_key in ("pos_embed_type", "norm_eps"):
        if opt_key in cfg and opt_key in sig_params:
            kwargs[opt_key] = cfg[opt_key]
    return ViTEncoder(**kwargs)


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


def _is_video_encoder(encoder: nn.Module, enc_cfg: Mapping[str, object]) -> bool:
    """Return True if `encoder` or its config describes a 3D spatiotemporal video encoder."""
    if isinstance(getattr(encoder, "tubelet_embed", None), nn.Conv3d):
        return True
    name = str(enc_cfg.get("encoder", enc_cfg.get("name", "")))
    return name == "video_vit"


def _infer_encoder_spatial_and_temporal(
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
    is_local_file = path.is_file()
    is_local_dir = path.is_dir()

    # Directory (cleanjepa/v2 bundle) or remote Hub repo ID -> cleanjepa.hub.from_pretrained.
    if is_local_dir or not is_local_file:
        try:
            from cleanjepa.hub import from_pretrained
        except ImportError as error:
            if not is_local_dir:
                raise FileNotFoundError(
                    f"Checkpoint file {ckpt!r} does not exist and cleanjepa.hub.from_pretrained "
                    "is unavailable."
                ) from error
            raise ImportError(
                f"Loading directory bundle {ckpt!r} requires cleanjepa.hub.from_pretrained."
            ) from error
        loaded = from_pretrained(ckpt, device=device, return_config=True)
        if isinstance(loaded, tuple):
            model, cfg = loaded
        else:
            model, cfg = loaded, {}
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

    # 1. pretrain_image.py / pretrain_video.py checkpoints (cleanjepa.pretrain_{image,video}/v1).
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
        state = _strip_compile_prefix(_select_encoder_state(payload, which))
        if fmt == "cleanjepa.pretrain_video/v1" or "tubelet_embed.weight" in state:
            enc_cfg.setdefault("encoder", "video_vit")
        enc_name = str(enc_cfg.get("encoder", enc_cfg.get("name", "vit")))
        if "cls_token" not in state and enc_name == "vit":
            enc_cfg.setdefault("use_cls_token", False)
        encoder = _build_encoder_from_cfg(enc_cfg).to(device)
        encoder.load_state_dict(state)
        encoder.eval()
        return encoder, enc_cfg

    # 2. train_ijepa.py / train_vjepa.py checkpoints: {"encoder": ..., "target": ..., "args": {...}}
    if "encoder" in payload and "args" in payload:
        args_cfg = dict(payload["args"])
        state = _strip_compile_prefix(_select_encoder_state(payload, which))
        if "tubelet_embed.weight" in state or "tubelet_size" in args_cfg:
            args_cfg.setdefault("encoder", "video_vit")
        else:
            args_cfg.setdefault("encoder", "vit")
            args_cfg.setdefault("use_cls_token", "cls_token" in state)
        encoder = _build_encoder_from_cfg(args_cfg).to(device)
        encoder.load_state_dict(state)
        encoder.eval()
        return encoder, args_cfg

    # 3. train_wm.py / train_lewam.py checkpoint (cleanjepa.wm/v1): {"model": ..., "args": ...}
    if "model" in payload and "args" in payload:
        wm, wm_cfg, _ = load_world_model(path, device=device)
        encoder = _extract_encoder_module(wm, which=which).to(device).eval()
        return encoder, dict(wm_cfg)

    raise ValueError(
        f"Unrecognized checkpoint structure in {ckpt}; expected pretrain_image, pretrain_video, "
        f"train_ijepa, train_vjepa, or train_wm checkpoint keys, got {sorted(payload)}"
    )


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
                rand_enc = _build_encoder_from_cfg(enc_cfg).to(device)
                rand_enc.eval()
                return rand_enc
            except (KeyError, ValueError, TypeError):
                pass

        # Fallback for custom/hub encoders whose config cannot rebuild from scratch: deepcopy and
        # re-initialize every parameter in place.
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


def _resolve_attentive_heads(embed_dim: int, requested: int | None) -> int:
    """Resolve `num_heads` for `AttentiveProbe`, defaulting to 6 or a clean divisor of `D`."""
    if requested is not None:
        return requested
    if embed_dim % 6 == 0:
        return 6
    for candidate in (8, 4, 3, 2, 1):
        if embed_dim % candidate == 0:
            return candidate
    return 1


def _build_datasets(
    args: argparse.Namespace,
    img_size: int,
    num_frames: int,
    is_video: bool,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Build `(train_dataset, val_dataset, data_metadata)` from CLI flags."""
    if args.probe == "dense":
        if not (args.synthetic or args.synthetic_video):
            raise SystemExit(
                "--probe dense needs per-pixel masks; pass --synthetic or --synthetic-video "
                "(the real dataset loaders yield clip-level labels)."
            )
        dense_frames = num_frames if args.synthetic_video else None
        train_ds = SyntheticDenseDataset(
            num_samples=args.synthetic_train_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed,
            num_frames=dense_frames,
        )
        val_ds = SyntheticDenseDataset(
            num_samples=args.synthetic_val_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed + 1000,
            num_frames=dense_frames,
        )
        data_meta = {
            "source": "synthetic_dense_video" if args.synthetic_video else "synthetic_dense",
            "img_size": img_size,
            "num_classes": args.synthetic_classes,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
        if dense_frames is not None:
            data_meta["num_frames"] = dense_frames
        return train_ds, val_ds, data_meta

    if args.synthetic_video:
        train_ds: Dataset = SyntheticVideoClusterDataset(
            num_samples=args.synthetic_train_samples,
            num_frames=num_frames,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed,
        )
        val_ds: Dataset = SyntheticVideoClusterDataset(
            num_samples=args.synthetic_val_samples,
            num_frames=num_frames,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed + 1000,
        )
        data_meta: dict[str, Any] = {
            "source": "synthetic_video",
            "img_size": img_size,
            "num_frames": num_frames,
            "num_classes": args.synthetic_classes,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
        return train_ds, val_ds, data_meta

    if args.synthetic:
        train_ds = SyntheticClusterDataset(
            num_samples=args.synthetic_train_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed,
        )
        val_ds = SyntheticClusterDataset(
            num_samples=args.synthetic_val_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed + 1000,
        )
        data_meta = {
            "source": "synthetic",
            "img_size": img_size,
            "num_classes": args.synthetic_classes,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
        return train_ds, val_ds, data_meta

    if not args.data:
        raise SystemExit(
            "Pass --data <path_or_repo>, --synthetic, or --synthetic-video for a smoke run."
        )

    use_video_loader = is_video or args.data_source in ("video_folder", "hdf5")
    if use_video_loader:
        try:
            from cleanjepa.data.video import build_video_dataset
        except ImportError as error:
            raise SystemExit(
                "Real video datasets require cleanjepa.data.video.build_video_dataset "
                "(or pass --synthetic-video for a zero-download smoke run)."
            ) from error
        video_source = (
            args.data_source if args.data_source in ("video_folder", "hdf5") else "video_folder"
        )
        train_cfg: dict[str, Any] = {
            "source": video_source,
            "path": args.data,
            "split": args.train_split,
            "num_frames": num_frames,
            "frameskip": args.frameskip,
            "img_size": img_size,
        }
        val_cfg: dict[str, Any] = {
            "source": video_source,
            "path": args.val_data or args.data,
            "split": args.val_split,
            "num_frames": num_frames,
            "frameskip": args.frameskip,
            "img_size": img_size,
        }
        train_ds = build_video_dataset(train_cfg)
        val_ds = build_video_dataset(val_cfg)
        data_meta = {
            "source": video_source,
            "path": args.data,
            "val_path": args.val_data or args.data,
            "train_split": args.train_split,
            "val_split": args.val_split,
            "img_size": img_size,
            "num_frames": num_frames,
            "frameskip": args.frameskip,
        }
        return train_ds, val_ds, data_meta

    try:
        from cleanjepa.data.vision import build_image_dataset
    except ImportError as error:
        raise SystemExit(
            "Real image datasets require cleanjepa.data.vision.build_image_dataset "
            "(or pass --synthetic for a zero-download smoke run)."
        ) from error

    common_train: dict[str, Any] = {
        "source": args.data_source,
        "path": args.data,
        "split": args.train_split,
        "img_size": img_size,
    }
    common_val: dict[str, Any] = {
        "source": args.data_source,
        "path": args.val_data or args.data,
        "split": args.val_split,
        "img_size": img_size,
    }
    if args.data_source == "hf":
        if args.hf_name:
            common_train["name"] = args.hf_name
            common_val["name"] = args.hf_name
        common_train["image_key"] = args.image_key
        common_val["image_key"] = args.image_key
        common_train["label_key"] = args.label_key
        common_val["label_key"] = args.label_key

    train_ds = build_image_dataset(common_train)
    val_ds = build_image_dataset(common_val)
    data_meta = {
        "source": args.data_source,
        "path": args.data,
        "val_path": args.val_data or args.data,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "img_size": img_size,
    }
    return train_ds, val_ds, data_meta


def _evaluate_one_encoder(
    encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    num_classes: int | None = None,
) -> tuple[dict[str, float], int]:
    """Run the selected probes (`knn`, `linear`, `attentive`, `all`, or `dense`) on one encoder."""
    if args.probe == "dense":
        return _evaluate_dense(encoder, train_loader, val_loader, device, args, num_classes)

    run_knn = args.probe in ("knn", "all")
    run_linear = args.probe in ("linear", "all")
    run_attentive = args.probe in ("attentive", "all")

    train_tokens: torch.Tensor | None = None
    val_tokens: torch.Tensor | None = None
    train_feats: torch.Tensor | None = None
    val_feats: torch.Tensor | None = None

    if run_attentive:
        train_tokens, train_labels = extract_token_features(
            encoder, train_loader, device=device, amp=args.amp
        )
        val_tokens, val_labels = extract_token_features(
            encoder, val_loader, device=device, amp=args.amp
        )
        if args.pool == "mean":
            # Reuse the single frozen encoder pass for mean-pooled kNN, linear probe, and rank.
            train_feats = train_tokens.mean(dim=1)
            val_feats = val_tokens.mean(dim=1)

    if (run_knn or run_linear) and (train_feats is None or val_feats is None):
        train_feats, train_labels = extract_features(
            encoder, train_loader, device=device, pool=args.pool, amp=args.amp
        )
        val_feats, val_labels = extract_features(
            encoder, val_loader, device=device, pool=args.pool, amp=args.amp
        )

    assert val_labels is not None and train_labels is not None
    inferred_classes = int(max(int(train_labels.max().item()), int(val_labels.max().item()))) + 1
    n_classes = num_classes if num_classes is not None else inferred_classes

    metrics: dict[str, float] = {}
    if run_knn:
        assert train_feats is not None and val_feats is not None
        knn = knn_evaluate(
            train_feats,
            train_labels,
            val_feats,
            val_labels,
            k=args.knn_k,
            temperature=args.knn_temp,
            chunk_size=args.knn_chunk_size,
            device=device,
        )
        metrics["knn_top1"] = float(knn["top1"])
        metrics["knn_top5"] = float(knn["top5"])

    if run_linear:
        assert train_feats is not None and val_feats is not None
        lin = linear_probe_evaluate(
            train_feats,
            train_labels,
            val_feats,
            val_labels,
            num_classes=n_classes,
            epochs=args.probe_epochs,
            lr=args.probe_lr,
            weight_decay=args.probe_wd,
            batch_size=args.probe_batch_size,
            seed=args.seed,
            device=device,
        )
        metrics["linear_top1"] = float(lin["top1"])
        metrics["linear_top5"] = float(lin["top5"])
        metrics["linear_val_loss"] = float(lin["val_loss"])

    if run_attentive:
        assert train_tokens is not None and val_tokens is not None
        att_heads = _resolve_attentive_heads(train_tokens.size(-1), args.attentive_heads)
        att = attentive_probe_evaluate(
            train_tokens,
            train_labels,
            val_tokens,
            val_labels,
            num_classes=n_classes,
            num_heads=att_heads,
            depth=args.attentive_depth,
            epochs=args.attentive_epochs,
            lr=args.attentive_lr,
            weight_decay=args.attentive_wd,
            batch_size=args.attentive_batch_size,
            seed=args.seed,
            device=device,
        )
        metrics["attentive_top1"] = float(att["top1"])
        metrics["attentive_top5"] = float(att["top5"])
        metrics["attentive_val_loss"] = float(att["val_loss"])

    diag_src = val_feats if val_feats is not None else val_tokens.mean(dim=1)  # type: ignore[union-attr]
    diag = latent_diagnostics(diag_src)
    metrics["effective_rank"] = float(diag["eff_rank"].item())
    metrics["emb_std"] = float(diag["emb_std"].item())
    metrics["emb_min_std"] = float(diag["emb_min_std"].item())
    return metrics, n_classes


def _evaluate_dense(
    encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    num_classes: int | None = None,
) -> tuple[dict[str, float], int]:
    """Train and score a `DenseLinearProbe` on frozen patch grids against per-pixel masks."""
    train_grids, train_masks = extract_patch_grids(
        encoder, train_loader, device=device, amp=args.amp
    )
    val_grids, val_masks = extract_patch_grids(encoder, val_loader, device=device, amp=args.amp)
    if num_classes is None:
        labeled = torch.cat([train_masks.flatten(), val_masks.flatten()])
        labeled = labeled[labeled != args.dense_ignore_index]
        num_classes = int(labeled.max().item()) + 1

    probe = train_dense_probe(
        train_grids,
        train_masks,
        num_outputs=num_classes,
        task="classification",
        norm=args.dense_norm,
        epochs=args.dense_epochs,
        lr=args.dense_lr,
        weight_decay=args.dense_wd,
        batch_size=args.dense_batch_size,
        ignore_index=args.dense_ignore_index,
        seed=args.seed,
        device=device,
    )
    dense = eval_dense_probe(
        probe,
        val_grids,
        val_masks,
        task="classification",
        ignore_index=args.dense_ignore_index,
        batch_size=args.dense_batch_size,
        device=device,
    )
    metrics = {
        "dense_pixel_acc": float(dense["pixel_acc"]),
        "dense_miou": float(dense["miou"]),
        "dense_val_loss": float(dense["val_loss"]),
    }
    diag = latent_diagnostics(val_grids.mean(dim=(1, 2)))  # (N, D) pooled patch grids
    metrics["effective_rank"] = float(diag["eff_rank"].item())
    metrics["emb_std"] = float(diag["emb_std"].item())
    metrics["emb_min_std"] = float(diag["emb_min_std"].item())
    return metrics, num_classes


def _format_summary_line(label: str, metrics: Mapping[str, float], prefix: str = "") -> str:
    """Format a concise one-line metric summary for stdout."""
    parts: list[str] = []
    if f"{prefix}knn_top1" in metrics:
        parts.append(
            f"knn_top1={metrics[f'{prefix}knn_top1']:.2f}% "
            f"knn_top5={metrics[f'{prefix}knn_top5']:.2f}%"
        )
    if f"{prefix}linear_top1" in metrics:
        parts.append(
            f"linear_top1={metrics[f'{prefix}linear_top1']:.2f}% "
            f"linear_top5={metrics[f'{prefix}linear_top5']:.2f}% "
            f"linear_loss={metrics[f'{prefix}linear_val_loss']:.4f}"
        )
    if f"{prefix}attentive_top1" in metrics:
        parts.append(
            f"attentive_top1={metrics[f'{prefix}attentive_top1']:.2f}% "
            f"attentive_top5={metrics[f'{prefix}attentive_top5']:.2f}% "
            f"attentive_loss={metrics[f'{prefix}attentive_val_loss']:.4f}"
        )
    if f"{prefix}dense_miou" in metrics:
        parts.append(
            f"dense_pixel_acc={metrics[f'{prefix}dense_pixel_acc']:.2f}% "
            f"dense_miou={metrics[f'{prefix}dense_miou']:.2f}% "
            f"dense_loss={metrics[f'{prefix}dense_val_loss']:.4f}"
        )
    parts.append(f"eff_rank={metrics[f'{prefix}effective_rank']:.2f}")
    return f"{label:6s} | " + " ".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate frozen image/video encoders with kNN, linear, attentive, and dense "
        "probes."
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to a CleanJepa .pt checkpoint, cleanjepa/v2 directory, or HF Hub repo ID "
        "(optional with --synthetic or --synthetic-video).",
    )
    p.add_argument(
        "--which",
        choices=["auto", "target", "encoder"],
        default="auto",
        help="Weight branch to load from EMA checkpoints (default: auto -> target if present).",
    )
    p.add_argument(
        "--encoder-module",
        action="append",
        default=[],
        help="Python module to import before loading a custom registered encoder (repeatable).",
    )
    p.add_argument(
        "--probe",
        choices=["linear", "knn", "attentive", "all", "dense"],
        default="all",
        help="Which frozen evaluation probe(s) to run (default: all). `dense` runs the patch-level "
        "DenseLinearProbe on per-pixel masks and needs --synthetic or --synthetic-video.",
    )
    p.add_argument("--data", type=str, default=None, help="Dataset path or HF dataset repo ID.")
    p.add_argument("--val-data", type=str, default=None, help="Optional separate validation path.")
    p.add_argument(
        "--data-source",
        choices=["imagefolder", "hf", "webdataset", "video_folder", "hdf5"],
        default="imagefolder",
        help="Dataset backend when --data is passed (default: imagefolder).",
    )
    p.add_argument("--train-split", type=str, default="train")
    p.add_argument("--val-split", type=str, default="val")
    p.add_argument("--frameskip", type=int, default=1)
    p.add_argument("--hf-name", type=str, default=None, help="Optional HF dataset config name.")
    p.add_argument("--image-key", type=str, default="image")
    p.add_argument("--label-key", type=str, default="label")

    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a zero-download synthetic clustered image dataset.",
    )
    p.add_argument(
        "--synthetic-video",
        action="store_true",
        help="Run on a zero-download synthetic moving-square video dataset.",
    )
    p.add_argument("--synthetic-classes", type=int, default=4)
    p.add_argument("--synthetic-train-samples", type=int, default=128)
    p.add_argument("--synthetic-val-samples", type=int, default=64)

    # Fallback tiny ViT / VideoViT sizes used when --synthetic / --synthetic-video has no --ckpt.
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--tubelet-size", type=int, default=2)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)

    p.add_argument("--pool", choices=["mean", "cls", "concat"], default="mean")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument("--knn-temp", type=float, default=0.07)
    p.add_argument("--knn-chunk-size", type=int, default=1024)

    p.add_argument("--probe-epochs", type=int, default=50)
    p.add_argument("--probe-lr", type=float, default=0.1)
    p.add_argument("--probe-wd", type=float, default=0.0)
    p.add_argument("--probe-batch-size", type=int, default=256)

    p.add_argument("--attentive-heads", type=int, default=None)
    p.add_argument("--attentive-depth", type=int, default=1)
    p.add_argument("--attentive-epochs", type=int, default=30)
    p.add_argument("--attentive-lr", type=float, default=1e-3)
    p.add_argument("--attentive-wd", type=float, default=1e-2)
    p.add_argument("--attentive-batch-size", type=int, default=128)

    p.add_argument("--dense-norm", choices=["batchnorm", "layernorm"], default="batchnorm")
    p.add_argument("--dense-epochs", type=int, default=20)
    p.add_argument("--dense-lr", type=float, default=1e-3)
    p.add_argument("--dense-wd", type=float, default=1e-4)
    p.add_argument("--dense-batch-size", type=int, default=32)
    p.add_argument("--dense-ignore-index", type=int, default=255)

    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="Output cleanjepa.result/v1 JSON path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    if args.encoder_module:
        import_encoder_modules(args.encoder_module)

    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    if args.ckpt:
        encoder, enc_cfg = load_encoder_checkpoint(args.ckpt, device=device, which=args.which)
    elif args.synthetic_video:
        enc_cfg = {
            "encoder": "video_vit",
            "num_frames": args.num_frames,
            "img_size": args.img_size,
            "patch_size": args.patch_size,
            "tubelet_size": args.tubelet_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
        }
        encoder = _build_encoder_from_cfg(enc_cfg).to(device).eval()
    elif args.synthetic:
        enc_cfg = {
            "encoder": "vit",
            "img_size": args.img_size,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
            "use_cls_token": True,
        }
        encoder = _build_encoder_from_cfg(enc_cfg).to(device).eval()
    else:
        raise SystemExit("--ckpt is required unless --synthetic or --synthetic-video is passed.")

    is_video = args.synthetic_video or _is_video_encoder(encoder, enc_cfg)
    img_size, num_frames = _infer_encoder_spatial_and_temporal(
        encoder, enc_cfg, args.img_size, args.num_frames
    )
    train_ds, val_ds, data_meta = _build_datasets(
        args, img_size=img_size, num_frames=num_frames, is_video=is_video
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model_metrics, num_classes = _evaluate_one_encoder(
        encoder, train_loader, val_loader, device, args, num_classes=args.num_classes
    )

    rand_encoder = make_random_baseline_encoder(
        encoder, enc_cfg, device=device, seed=args.seed + 1
    )
    rand_metrics, _ = _evaluate_one_encoder(
        rand_encoder, train_loader, val_loader, device, args, num_classes=num_classes
    )

    metrics: dict[str, float] = {
        **model_metrics,
        **{f"random/{k}": v for k, v in rand_metrics.items()},
    }

    config: dict[str, object] = {
        "ckpt": args.ckpt,
        "which": args.which,
        "probe": args.probe,
        "pool": args.pool,
        "amp": args.amp,
        "knn_k": args.knn_k,
        "knn_temp": args.knn_temp,
        "probe_epochs": args.probe_epochs,
        "probe_lr": args.probe_lr,
        "probe_wd": args.probe_wd,
        "probe_batch_size": args.probe_batch_size,
        "attentive_heads": args.attentive_heads,
        "attentive_depth": args.attentive_depth,
        "attentive_epochs": args.attentive_epochs,
        "attentive_lr": args.attentive_lr,
        "attentive_wd": args.attentive_wd,
        "attentive_batch_size": args.attentive_batch_size,
        "dense_norm": args.dense_norm,
        "dense_epochs": args.dense_epochs,
        "dense_lr": args.dense_lr,
        "dense_wd": args.dense_wd,
        "dense_batch_size": args.dense_batch_size,
        "dense_ignore_index": args.dense_ignore_index,
        "seed": args.seed,
        "encoder": _json_safe(enc_cfg),
    }
    data_meta["num_classes"] = num_classes
    result = make_result(
        kind="eval_probe",
        metrics=metrics,
        config=config,
        data=data_meta,
        device=device,
    )

    print(_format_summary_line("model", metrics))
    print(_format_summary_line("random", metrics, prefix="random/"))

    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
