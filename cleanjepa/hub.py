"""Hub-native `cleanjepa/v2` checkpoints, `from_pretrained`, `push_to_hub`, and official loaders.

A `cleanjepa/v2` bundle is a directory containing two files:

- ``model.safetensors``: model weights stored in safetensors format with compile/DDP prefixes
  stripped.
- ``config.json``: JSON metadata with ``"format": "cleanjepa/v2"``, ``"kind"`` (``"encoder"``,
  ``"predictor"``, ``"jepa"``, or ``"world_model"``), the resolved model ``"config"``,
  ``"provenance"`` (`cleanjepa.provenance.run_metadata()`), and optional ``"metadata"``.

`from_pretrained` loads `cleanjepa/v2` bundles from a local directory or a Hugging Face Hub
repository ID, and falls back transparently to legacy `cleanjepa.wm/v1` `.pt` checkpoints (via
`cleanjepa.checkpoint.load_world_model`) or `cleanjepa.wm/v1` safetensors exports. `push_to_hub`
exports a `cleanjepa/v2` bundle with a concise `README.md` model card and uploads it via
`huggingface_hub.HfApi`.

Official weight loaders implement 1-to-1 key conversion from:

- ``facebookresearch/ijepa`` ("Self-Supervised Learning from Images with a Joint-Embedding
  Predictive Architecture", Assran et al., 2023) into CleanJepa's `ViTEncoder`.
- ``facebookresearch/jepa`` ("Revisiting Feature Prediction for Learning Visual Representations
  from Video", V-JEPA, Bardes et al., 2024) and ``facebookresearch/vjepa2`` ("V-JEPA 2:
  Self-Supervised Video Models Enable Understanding, Prediction and Planning", Assran et al.,
  2025) into CleanJepa's `VideoViTEncoder` (3D tubelet checkpoints) or `ViTEncoder` (2D image
  checkpoints).
- ``facebookresearch/vjepa2`` action-conditioned predictor (`VisionTransformerPredictorAC`,
  V-JEPA 2-AC) into CleanJepa's `ACPredictor` with `rope_layout="block"`.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn

from cleanjepa.checkpoint import (
    _ACTION_KEY,
    CHECKPOINT_FORMAT,
    arch_of,
    build_world_model,
    load_world_model,
)
from cleanjepa.configs import EncoderConfig, PredictorConfig, TrainConfig, to_dict
from cleanjepa.models import (
    ACPredictor,
    ARPredictor,
    FrozenDINOv2Encoder,
    JEPAWorldModel,
    LeWAM,
    MaskedPredictor,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    build_encoder,
    build_predictor,
)
from cleanjepa.provenance import run_metadata

HUB_FORMAT = "cleanjepa/v2"
WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"
VALID_KINDS = ("encoder", "predictor", "jepa", "world_model")

_KNOWN_HUB_FORMATS = {HUB_FORMAT, CHECKPOINT_FORMAT}
_LEGACY_PT_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin"}

# Canonical head counts for official Meta I-JEPA ViT architectures (ViT-Tiny through ViT-g).
_STANDARD_VIT_HEADS: dict[int, int] = {
    192: 3,
    384: 6,
    768: 12,
    1024: 16,
    1280: 16,
    1408: 16,
    1664: 16,
}

# Verified official Meta pretrained encoder checkpoints loadable via `from_pretrained(alias)`.
PRETRAINED_MODELS: dict[str, dict[str, Any]] = {
    # Official Meta I-JEPA (facebookresearch/ijepa)
    "ijepa-vith14-in1k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vith16-448-in1k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16-448px-300e.pth.tar",
        "heads": 16,
        "img_size": 448,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vith14-in22k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vitg16-in22k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    # Official Meta V-JEPA 1 (facebookresearch/jepa)
    "vjepa-vitl16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    "vjepa-vith16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    "vjepa-vith16-384": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 384,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    # Official Meta V-JEPA 2 (facebookresearch/vjepa2)
    "vjepa2-vitl16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt",
        "heads": 16,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vith16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vith.pt",
        "heads": 16,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vitg16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitg.pt",
        "heads": 22,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vitg16-384": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitg-384.pt",
        "heads": 22,
        "num_frames": 64,
        "img_size": 384,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    # Official Meta V-JEPA 2-AC predictor (facebookresearch/vjepa2)
    "vjepa2-ac-vitg": {
        "loader": "vjepa2_ac",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt",
        "grid_size": (16, 16),
        "heads": 16,
        "rope_layout": "block",
    },
}


def list_pretrained_models() -> list[str]:
    """Return the sorted names of all built-in official pretrained model aliases."""
    return sorted(PRETRAINED_MODELS)


def _download_pretrained_url(
    alias: str,
    url: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download an official pretrained checkpoint URL into a local cache directory atomically."""
    if cache_dir is not None:
        cache_root = Path(cache_dir).expanduser()
    elif os.environ.get("CLEANJEPA_CACHE_DIR"):
        cache_root = Path(os.environ["CLEANJEPA_CACHE_DIR"]).expanduser()
    else:
        cache_root = Path(torch.hub.get_dir()) / "cleanjepa"

    url_name = Path(urlparse(url).path).name or f"{alias}.pt"
    dst = cache_root / f"{alias}_{url_name}"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst

    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    try:
        torch.hub.download_url_to_file(url, str(tmp), progress=True)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def _load_official_checkpoint_file(path: str | Path) -> Mapping[str, Any]:
    """Load an official Meta `.pt`/`.pth.tar` checkpoint across PyTorch 2.1–2.x."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise
    except Exception:
        # Official Meta checkpoints can contain non-tensor optimizer/scaler metadata rejected by
        # PyTorch >= 2.6 under `weights_only=True`.
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Expected a mapping in checkpoint {path!r}, got {type(payload).__name__}."
        )
    return payload

_IJEPA_TOP_KEY_MAP: dict[str, str] = {
    "patch_embed.proj.weight": "patch_embed.weight",
    "patch_embed.proj.bias": "patch_embed.bias",
    "pos_embed": "pos_embed",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}

_IJEPA_BLOCK_KEY_MAP: dict[str, str] = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "attn.qkv.weight": "qkv.weight",
    "attn.qkv.bias": "qkv.bias",
    "attn.proj.weight": "proj.weight",
    "attn.proj.bias": "proj.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "mlp.fc1.weight": "mlp.0.weight",
    "mlp.fc1.bias": "mlp.0.bias",
    "mlp.fc2.weight": "mlp.3.weight",
    "mlp.fc2.bias": "mlp.3.bias",
}

_BLOCK_KEY_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")

_VJEPA2_AC_TOP_KEY_MAP: dict[str, str] = {
    "predictor_embed.weight": "predictor_embed.weight",
    "predictor_embed.bias": "predictor_embed.bias",
    "action_encoder.weight": "action_encoder.weight",
    "action_encoder.bias": "action_encoder.bias",
    "state_encoder.weight": "state_encoder.weight",
    "state_encoder.bias": "state_encoder.bias",
    "predictor_norm.weight": "norm.weight",
    "predictor_norm.bias": "norm.bias",
    "predictor_proj.weight": "proj.weight",
    "predictor_proj.bias": "proj.bias",
}

# Official VisionTransformerPredictorAC always allocates `extrinsics_encoder`, even when
# `use_extrinsics=False` (the released `vjepa2-ac-vitg.pt` configuration).
_VJEPA2_AC_IGNORED_KEYS: frozenset[str] = frozenset(
    {"extrinsics_encoder.weight", "extrinsics_encoder.bias"}
)

_VJEPA2_AC_BLOCK_KEY_MAP: dict[str, str] = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "attn.qkv.weight": "qkv.weight",
    "attn.qkv.bias": "qkv.bias",
    "attn.proj.weight": "proj.weight",
    "attn.proj.bias": "proj.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "mlp.fc1.weight": "fc1.weight",
    "mlp.fc1.bias": "fc1.bias",
    "mlp.fc2.weight": "fc2.weight",
    "mlp.fc2.bias": "fc2.bias",
}

_VJEPA2_AC_BLOCK_KEY_RE = re.compile(r"^predictor_blocks\.(\d+)\.(.+)$")


def _strip_wrapper_prefixes(
    key: str, *, strip_backbone: bool = False, strip_predictor: bool = False
) -> str:
    """Remove DDP (`module.`), `torch.compile` (`_orig_mod.`), and optional module prefixes."""
    cleaned = key.replace("._orig_mod.", ".")
    prefix_list = ["module.", "_orig_mod."]
    if strip_backbone:
        prefix_list.append("backbone.")
    if strip_predictor:
        prefix_list.append("predictor.")
    prefixes = tuple(prefix_list)
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def _plain_json(value: Any) -> Any:
    """Recursively convert dataclasses, tensors, paths, and tuples to JSON-safe Python values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_dict(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _prepare_safetensors_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract a clean CPU contiguous state_dict safe for `safetensors.torch.save_file`."""
    state: dict[str, torch.Tensor] = {}
    seen_storage: set[int] = set()
    for raw_key, tensor in model.state_dict().items():
        key = _strip_wrapper_prefixes(raw_key)
        cpu_tensor = tensor.detach().cpu().contiguous()
        # safetensors rejects aliased tensors sharing underlying storage; clone duplicates safely.
        ptr = cpu_tensor.untyped_storage().data_ptr()
        if ptr in seen_storage:
            cpu_tensor = cpu_tensor.clone()
            ptr = cpu_tensor.untyped_storage().data_ptr()
        seen_storage.add(ptr)
        state[key] = cpu_tensor
    return state


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _infer_kind(model: nn.Module, config: Any, kind: str | None) -> str:
    """Infer or validate the `cleanjepa/v2` bundle kind."""
    if kind is not None:
        if kind not in VALID_KINDS:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {VALID_KINDS}.")
        return kind
    if isinstance(model, (JEPAWorldModel, LeWAM)):
        return "world_model"
    if isinstance(model, (ViTEncoder, VideoViTEncoder, FrozenDINOv2Encoder)):
        return "encoder"
    if isinstance(model, (MaskedPredictor, ARPredictor, TokenPredictor, ACPredictor)):
        return "predictor"
    if isinstance(config, EncoderConfig):
        return "encoder"
    if isinstance(config, PredictorConfig):
        return "predictor"
    if isinstance(config, TrainConfig):
        return "jepa"
    if isinstance(config, Mapping):
        if "kind" in config and str(config["kind"]) in VALID_KINDS:
            return str(config["kind"])
        if "encoder" in config and isinstance(config["encoder"], Mapping):
            return "jepa"
        if "arch" in config or ("rep" in config and "head" in config):
            return "world_model"
        if "encoder" in config:
            return "encoder"
        if "predictor" in config:
            return "predictor"
    if isinstance(model, nn.ModuleDict) and "encoder" in model:
        return "jepa"
    if hasattr(model, "encoder") and hasattr(model, "predictor"):
        return "jepa"
    raise ValueError(
        f"Cannot infer model kind for {type(model).__name__}; pass kind explicitly ({VALID_KINDS})."
    )


def _flatten_extra(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Merge an optional nested `extra` dict into top-level keys without overwriting explicit keys."""
    out = dict(cfg)
    extra = out.get("extra")
    if isinstance(extra, Mapping):
        merged = dict(extra)
        merged.update({k: v for k, v in out.items() if k != "extra"})
        return merged
    return out


def _record_nondefault_model_attrs(model: nn.Module, cfg: dict[str, Any]) -> None:
    """Persist non-default architecture flags from `model` if missing from `cfg`."""
    flat = _flatten_extra(cfg)
    if isinstance(model, (ViTEncoder, VideoViTEncoder)):
        num_regs = getattr(model, "num_register_tokens", 0)
        if num_regs and "num_register_tokens" not in flat:
            cfg["num_register_tokens"] = int(num_regs)
    if isinstance(model, ViTEncoder):
        if not model.use_cls_token and "use_cls_token" not in flat:
            cfg["use_cls_token"] = False
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
    elif isinstance(model, VideoViTEncoder):
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
        uniform_power = getattr(model, "uniform_power", False)
        if uniform_power and "uniform_power" not in flat:
            cfg["uniform_power"] = True
        rope_theta = getattr(model, "rope_theta", 10000.0)
        if rope_theta != 10000.0 and "rope_theta" not in flat:
            cfg["rope_theta"] = float(rope_theta)
    elif isinstance(model, MaskedPredictor):
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
        grid_size = getattr(model, "grid_size", None)
        if grid_size is not None and "grid_size" not in flat:
            cfg["grid_size"] = list(grid_size) if isinstance(grid_size, tuple) else grid_size
        uniform_power = getattr(model, "uniform_power", False)
        if uniform_power and "uniform_power" not in flat:
            cfg["uniform_power"] = True
        indep = getattr(model, "independent_targets", None)
        if indep and "independent_targets" not in flat:
            cfg["independent_targets"] = bool(indep)
    elif isinstance(model, ACPredictor):
        rope_layout = getattr(model, "rope_layout", "interleaved")
        if rope_layout != "interleaved" and "rope_layout" not in flat:
            cfg["rope_layout"] = str(rope_layout)


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap `torch.compile` (`_orig_mod`) and DDP (`module`) wrappers for config inspection."""
    cur: Any = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        else:
            break
    return cur


def _infer_model_config(model: nn.Module) -> dict[str, Any]:
    """Infer a `cleanjepa/v2` config dict directly from a built-in CleanJepa module."""
    inner = _unwrap_model(model)
    if isinstance(inner, ViTEncoder):
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        mlp_ratio = (
            float(inner.blocks[0].mlp[0].out_features) / float(inner.embed_dim)
            if inner.blocks
            else 4.0
        )
        cfg: dict[str, Any] = {
            "name": "vit",
            "img_size": int(inner.img_size),
            "patch_size": int(inner.patch_size),
            "in_chans": int(inner.patch_embed.in_channels),
            "embed_dim": int(inner.embed_dim),
            "depth": len(inner.blocks),
            "heads": heads,
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, VideoViTEncoder):
        mlp_ratio = (
            float(inner.blocks[0].mlp[0].out_features) / float(inner.embed_dim)
            if inner.blocks
            else 4.0
        )
        cfg = {
            "name": "video_vit",
            "num_frames": int(inner.t_grid * inner.tubelet_size),
            "img_size": int(inner.h_grid * inner.patch_size),
            "patch_size": int(inner.patch_size),
            "tubelet_size": int(inner.tubelet_size),
            "in_chans": int(inner.tubelet_embed.in_channels),
            "embed_dim": int(inner.embed_dim),
            "depth": len(inner.blocks),
            "heads": int(inner.heads),
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, MaskedPredictor):
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        cfg = {
            "name": "masked",
            "num_tokens": int(inner.num_tokens),
            "enc_dim": int(inner.enc_dim),
            "pred_dim": int(inner.pred_dim),
            "depth": len(inner.blocks),
            "heads": heads,
            "num_mask_tokens": int(inner.mask_token.shape[0]),
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, ACPredictor):
        pred_dim = int(inner.predictor_embed.out_features)
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        mlp_ratio = (
            float(inner.blocks[0].fc1.out_features) / float(pred_dim)
            if inner.blocks
            else 4.0
        )
        cfg = {
            "name": "ac",
            "embed_dim": int(inner.predictor_embed.in_features),
            "action_dim": int(inner.action_encoder.in_features),
            "grid_size": list(inner.grid),
            "state_dim": int(inner.state_dim),
            "pred_dim": pred_dim,
            "depth": len(inner.blocks),
            "heads": heads,
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, ARPredictor):
        first = inner.layers[0] if inner.layers else None
        return {
            "name": "ar",
            "num_frames": int(inner.frame_pos.shape[1]),
            "embed_dim": int(inner.frame_pos.shape[2]),
            "depth": len(inner.layers),
            "heads": int(first.heads) if first is not None else 16,
            "dim_head": int(first.dim_head) if first is not None else 64,
            "mlp_dim": int(first.mlp[1].out_features) if first is not None else 2048,
            "dropout": float(first.dropout) if first is not None else 0.1,
        }
    if isinstance(inner, TokenPredictor):
        first = inner.layers[0] if inner.layers else None
        return {
            "name": "token",
            "num_frames": int(inner.frame_pos.shape[1]),
            "num_tokens": int(inner.token_pos.shape[2]),
            "embed_dim": int(inner.frame_pos.shape[3]),
            "depth": len(inner.layers),
            "heads": int(first.heads) if first is not None else 16,
            "dim_head": int(first.dim_head) if first is not None else 64,
            "mlp_dim": int(first.mlp[1].out_features) if first is not None else 2048,
            "dropout": float(first.dropout) if first is not None else 0.1,
            "factorized": bool(inner.factorized),
        }
    if isinstance(inner, nn.ModuleDict) and "encoder" in inner:
        out: dict[str, Any] = {"encoder": _infer_model_config(inner["encoder"])}
        if "target_encoder" in inner:
            out["target_encoder"] = _infer_model_config(inner["target_encoder"])
        if "predictor" in inner:
            out["predictor"] = _infer_model_config(inner["predictor"])
        return out
    raise ValueError(
        f"Cannot infer config for {type(inner).__name__}; pass config= explicitly."
    )


def _resolve_config_for_save(model: nn.Module, config: Any, kind: str) -> dict[str, Any]:
    """Normalize a dataclass or mapping config into a JSON-serializable dict for `config.json`."""
    raw = _plain_json(config)
    if not isinstance(raw, dict):
        raise TypeError(f"config must be a mapping or dataclass instance, got {type(config).__name__}")
    if kind == "encoder" and isinstance(config, TrainConfig):
        raw = dict(raw["encoder"])
    elif kind == "predictor" and isinstance(config, TrainConfig):
        raw = dict(raw["predictor"])
    else:
        raw = dict(raw)

    if kind == "encoder":
        if "encoder" not in raw and "name" not in raw:
            if isinstance(model, VideoViTEncoder):
                raw["name"] = "video_vit"
            elif isinstance(model, FrozenDINOv2Encoder):
                raw["name"] = "dinov2"
            elif isinstance(model, ViTEncoder):
                raw["name"] = "vit"
        _record_nondefault_model_attrs(model, raw)
    elif kind == "predictor":
        if "predictor" not in raw and "name" not in raw:
            if isinstance(model, MaskedPredictor):
                raw["name"] = "masked"
            elif isinstance(model, ARPredictor):
                raw["name"] = "ar"
            elif isinstance(model, TokenPredictor):
                raw["name"] = "token"
            elif isinstance(model, ACPredictor):
                raw["name"] = "ac"
        _record_nondefault_model_attrs(model, raw)
    elif kind == "world_model":
        encoder = getattr(model, "encoder", None)
        if hasattr(encoder, "img_size"):
            raw["img_size"] = int(encoder.img_size)
        if hasattr(encoder, "patch_size"):
            raw["patch_size"] = int(encoder.patch_size)
    elif kind == "jepa":
        enc = model["encoder"] if isinstance(model, nn.ModuleDict) and "encoder" in model else getattr(model, "encoder", None)
        pred = model["predictor"] if isinstance(model, nn.ModuleDict) and "predictor" in model else getattr(model, "predictor", None)
        if isinstance(enc, nn.Module) and isinstance(raw.get("encoder"), dict):
            _record_nondefault_model_attrs(enc, raw["encoder"])
        if isinstance(pred, nn.Module) and isinstance(raw.get("predictor"), dict):
            _record_nondefault_model_attrs(pred, raw["predictor"])
    return raw


def _set_layernorm_eps(module: nn.Module, eps: float) -> None:
    """Update `eps` on every `nn.LayerNorm` inside `module`."""
    for sub in module.modules():
        if isinstance(sub, nn.LayerNorm):
            sub.eps = eps


def _build_encoder_from_config(cfg: Mapping[str, Any]) -> nn.Module:
    """Build an encoder via the registry, forwarding optional ViT/VideoViT fidelity flags."""
    flat = _flatten_extra(cfg)
    name = str(flat.get("encoder", flat.get("name", "vit")))
    model = build_encoder(flat)

    # Forward extra architecture flags that older registry builders may not pass through yet.
    if name == "vit" and isinstance(model, ViTEncoder):
        needs_rebuild = False
        desired_cls = bool(flat["use_cls_token"]) if "use_cls_token" in flat else model.use_cls_token
        if desired_cls != model.use_cls_token:
            needs_rebuild = True
        desired_pos = str(flat["pos_embed_type"]) if "pos_embed_type" in flat else getattr(model, "pos_embed_type", "learned")
        if desired_pos != getattr(model, "pos_embed_type", "learned"):
            needs_rebuild = True
        desired_eps = float(flat["norm_eps"]) if "norm_eps" in flat else getattr(model, "norm_eps", model.norm.eps)
        if desired_eps != getattr(model, "norm_eps", model.norm.eps):
            needs_rebuild = True
        if needs_rebuild:
            depth = int(flat["enc_depth"] if "enc_depth" in flat else flat["depth"])
            heads = int(flat["enc_heads"] if "enc_heads" in flat else flat["heads"])
            vit_params = inspect.signature(ViTEncoder.__init__).parameters
            kwargs: dict[str, Any] = {
                "img_size": int(flat["img_size"]),
                "patch_size": int(flat["patch_size"]),
                "in_chans": int(flat.get("in_chans", 3)),
                "embed_dim": int(flat["embed_dim"]),
                "depth": depth,
                "heads": heads,
                "mlp_ratio": float(flat.get("mlp_ratio", 4.0)),
                "dropout": float(flat.get("dropout", 0.0)),
                "use_cls_token": desired_cls,
            }
            if "pos_embed_type" in vit_params:
                kwargs["pos_embed_type"] = desired_pos
            if "norm_eps" in vit_params:
                kwargs["norm_eps"] = desired_eps
            model = ViTEncoder(**kwargs)
            if "norm_eps" not in vit_params:
                _set_layernorm_eps(model, desired_eps)
            if "pos_embed_type" not in vit_params and desired_pos == "sincos":
                model.pos_embed.requires_grad_(False)
    elif name == "video_vit" and isinstance(model, VideoViTEncoder):
        desired_pos = str(flat["pos_embed_type"]) if "pos_embed_type" in flat else getattr(model, "pos_embed_type", "learned")
        desired_eps = float(flat["norm_eps"]) if "norm_eps" in flat else getattr(model, "norm_eps", model.norm.eps)
        desired_up = bool(flat["uniform_power"]) if "uniform_power" in flat else getattr(model, "uniform_power", False)
        desired_theta = float(flat["rope_theta"]) if "rope_theta" in flat else getattr(model, "rope_theta", 10000.0)
        if (
            desired_pos != getattr(model, "pos_embed_type", "learned")
            or desired_eps != getattr(model, "norm_eps", model.norm.eps)
            or desired_up != getattr(model, "uniform_power", False)
            or desired_theta != getattr(model, "rope_theta", 10000.0)
        ):
            depth = int(flat["enc_depth"] if "enc_depth" in flat else flat["depth"])
            heads = int(flat["enc_heads"] if "enc_heads" in flat else flat["heads"])
            vid_params = inspect.signature(VideoViTEncoder.__init__).parameters
            kwargs = {
                "num_frames": int(flat["num_frames"]),
                "img_size": int(flat["img_size"]),
                "patch_size": int(flat["patch_size"]),
                "tubelet_size": int(flat.get("tubelet_size", 2)),
                "in_chans": int(flat.get("in_chans", 3)),
                "embed_dim": int(flat["embed_dim"]),
                "depth": depth,
                "heads": heads,
                "mlp_ratio": float(flat.get("mlp_ratio", 4.0)),
                "dropout": float(flat.get("dropout", 0.0)),
            }
            if "pos_embed_type" in vid_params:
                kwargs["pos_embed_type"] = desired_pos
            if "norm_eps" in vid_params:
                kwargs["norm_eps"] = desired_eps
            if "uniform_power" in vid_params:
                kwargs["uniform_power"] = desired_up
            if "rope_theta" in vid_params:
                kwargs["rope_theta"] = desired_theta
            model = VideoViTEncoder(**kwargs)
            if "norm_eps" not in vid_params:
                _set_layernorm_eps(model, desired_eps)
            if "pos_embed_type" not in vid_params and desired_pos == "sincos":
                model.pos_embed.requires_grad_(False)
    return model


def _build_predictor_from_config(cfg: Mapping[str, Any]) -> nn.Module:
    """Build a predictor via the registry, forwarding optional `MaskedPredictor` fidelity flags."""
    flat = _flatten_extra(cfg)
    if isinstance(flat.get("grid_size"), list):
        flat["grid_size"] = tuple(int(v) for v in flat["grid_size"])
    name = str(flat.get("predictor", flat.get("name", "masked")))
    model = build_predictor(flat)

    if name == "masked" and isinstance(model, MaskedPredictor):
        pred_params = inspect.signature(MaskedPredictor.__init__).parameters
        desired_pos = str(flat["pos_embed_type"]) if "pos_embed_type" in flat else getattr(model, "pos_embed_type", "learned")
        desired_eps = float(flat["norm_eps"]) if "norm_eps" in flat else getattr(model, "norm_eps", model.norm.eps)
        desired_up = bool(flat["uniform_power"]) if "uniform_power" in flat else getattr(model, "uniform_power", False)
        desired_indep = (
            bool(flat["independent_targets"])
            if "independent_targets" in flat
            else getattr(model, "independent_targets", False)
        )
        needs_rebuild = (
            desired_pos != getattr(model, "pos_embed_type", "learned")
            or desired_eps != getattr(model, "norm_eps", model.norm.eps)
            or desired_up != getattr(model, "uniform_power", False)
            or desired_indep != getattr(model, "independent_targets", False)
        )
        if needs_rebuild:
            enc_dim = int(flat["enc_dim"] if "enc_dim" in flat else flat["embed_dim"])
            kwargs: dict[str, Any] = {
                "num_tokens": int(flat["num_tokens"]),
                "enc_dim": enc_dim,
                "pred_dim": int(flat.get("pred_dim", 192)),
                "depth": int(flat.get("depth", 4)),
                "heads": int(flat.get("heads", 3)),
                "num_mask_tokens": int(flat.get("num_mask_tokens", 1)),
                "zero_init_mask_tokens": bool(flat.get("zero_init_mask_tokens", False)),
            }
            for key, val in (
                ("pos_embed_type", desired_pos),
                ("norm_eps", desired_eps),
                ("grid_size", flat.get("grid_size")),
                ("uniform_power", desired_up),
                ("independent_targets", desired_indep),
            ):
                if val is not None and key in pred_params:
                    kwargs[key] = val
            model = MaskedPredictor(**kwargs)
            if "norm_eps" not in pred_params:
                _set_layernorm_eps(model, desired_eps)
            if "pos_embed_type" not in pred_params and desired_pos == "sincos":
                model.pos_embed.requires_grad_(False)
    elif name == "ac" and isinstance(model, ACPredictor):
        ac_params = inspect.signature(ACPredictor.__init__).parameters
        desired_layout = (
            str(flat["rope_layout"])
            if "rope_layout" in flat
            else getattr(model, "rope_layout", "interleaved")
        )
        if desired_layout != getattr(model, "rope_layout", "interleaved"):
            grid = flat["grid_size"]
            grid_size: int | tuple[int, int] = (
                tuple(int(v) for v in grid) if isinstance(grid, (list, tuple)) else int(grid)
            )
            ac_kwargs: dict[str, Any] = {
                "embed_dim": int(flat["embed_dim"]),
                "action_dim": int(flat["action_dim"]),
                "grid_size": grid_size,
                "state_dim": int(flat.get("state_dim", 0)),
                "pred_dim": int(flat.get("pred_dim", 1024)),
                "depth": int(flat.get("depth", 24)),
                "heads": int(flat.get("heads", 16)),
                "mlp_ratio": float(flat.get("mlp_ratio", 4.0)),
            }
            if "rope_layout" in ac_params:
                ac_kwargs["rope_layout"] = desired_layout
            model = ACPredictor(**ac_kwargs)
    return model


def save_pretrained(
    model: nn.Module,
    save_dir: str | Path,
    config: Mapping[str, Any] | Any | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    kind: str | None = None,
) -> Path:
    """Save a model in the `cleanjepa/v2` Hub format (`model.safetensors` + `config.json`).

    Args:
        model: Trained or untrained PyTorch module (encoder, predictor, composite JEPA module,
            or world model).
        save_dir: Target directory. Created if it does not exist.
        config: Model configuration (typed dataclass such as `EncoderConfig`, `PredictorConfig`,
            `TrainConfig`, or a plain mapping). Inferred automatically for built-in CleanJepa
            encoders and predictors when `None`.
        metadata: Optional extra JSON-serializable metadata to store alongside provenance.
        kind: Explicit bundle kind (`"encoder"`, `"predictor"`, `"jepa"`, or `"world_model"`).
            Inferred automatically from `model` and `config` when omitted.

    Returns:
        Path to `save_dir`.

    Raises:
        ValueError: `kind` or `config` is invalid or cannot be inferred.
        TypeError: `config` is not `None`, a mapping, or a dataclass instance.
    """
    from safetensors.torch import save_file

    resolved_input_cfg = _infer_model_config(model) if config is None else config
    resolved_kind = _infer_kind(_unwrap_model(model), resolved_input_cfg, kind)
    resolved_cfg = _resolve_config_for_save(_unwrap_model(model), resolved_input_cfg, resolved_kind)
    state = _prepare_safetensors_state(model)

    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / WEIGHTS_FILENAME
    tmp_weights = weights_path.with_name(weights_path.name + ".tmp")
    try:
        save_file(state, tmp_weights, metadata={"format": HUB_FORMAT, "kind": resolved_kind})
        os.replace(tmp_weights, weights_path)
    except BaseException:
        tmp_weights.unlink(missing_ok=True)
        raise

    bundle: dict[str, Any] = {
        "format": HUB_FORMAT,
        "kind": resolved_kind,
        "config": resolved_cfg,
        "provenance": run_metadata(),
        "metadata": _plain_json(metadata) if metadata is not None else {},
    }
    if resolved_kind == "world_model":
        action_key = _ACTION_KEY[arch_of(resolved_cfg)]
        if action_key in state:
            bundle["action_dim"] = int(state[action_key].shape[1])

    _atomic_write_text(
        directory / CONFIG_FILENAME,
        json.dumps(bundle, indent=2, sort_keys=True) + "\n",
    )
    return directory


def _render_model_card(repo_id: str, bundle: Mapping[str, Any]) -> str:
    """Generate a concise Hugging Face Hub `README.md` model card for a `cleanjepa/v2` bundle."""
    kind = str(bundle.get("kind", "model"))
    fmt = str(bundle.get("format", HUB_FORMAT))
    return (
        "---\n"
        "library_name: cleanjepa\n"
        "tags: [cleanjepa, jepa, pytorch]\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        f"CleanJepa `{kind}` checkpoint saved in the `{fmt}` format "
        f"(`{WEIGHTS_FILENAME}` + `{CONFIG_FILENAME}`).\n\n"
        "## Usage\n\n"
        "```python\n"
        "from cleanjepa import from_pretrained\n\n"
        f'model = from_pretrained("{repo_id}")\n'
        "```\n"
    )


def push_to_hub(
    model: nn.Module,
    repo_id: str,
    *,
    config: Mapping[str, Any] | Any | None = None,
    kind: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    commit_message: str = "Upload CleanJepa model",
    private: bool = False,
    token: str | None = None,
    exist_ok: bool = True,
) -> str:
    """Save a `cleanjepa/v2` bundle with a model card and upload it to Hugging Face Hub.

    Writes `model.safetensors`, `config.json`, and a concise `README.md` model card into a
    temporary directory, creates the model repository on Hugging Face Hub if needed, and uploads
    the directory via `huggingface_hub.HfApi.upload_folder`.

    Args:
        model: PyTorch module to publish (encoder, predictor, composite JEPA module, or world
            model).
        repo_id: Target Hugging Face Hub repository ID (`"<owner>/<repo>"` or `"<repo>"`).
        config: Optional model config (dataclass or mapping). Inferred automatically for built-in
            CleanJepa encoders and predictors when omitted.
        kind: Explicit bundle kind (`"encoder"`, `"predictor"`, `"jepa"`, or `"world_model"`).
            Inferred automatically when omitted.
        metadata: Optional extra JSON-serializable metadata stored in `config.json`.
        commit_message: Git commit message for the Hub upload.
        private: Whether to create a private repository when creating a new repo.
        token: Optional Hugging Face authentication token (defaults to cached login / env var).
        exist_ok: If `False`, raise when `repo_id` already exists on the Hub.

    Returns:
        URL of the Hugging Face Hub model repository.

    Raises:
        ValueError: `repo_id` is empty, or `kind`/`config` cannot be inferred or validated.
    """
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError(f"repo_id must be a non-empty string, got {repo_id!r}.")
    clean_repo_id = repo_id.strip()

    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory(prefix="cleanjepa_hub_") as tmp_dir:
        bundle_dir = save_pretrained(
            model,
            tmp_dir,
            config,
            metadata=metadata,
            kind=kind,
        )
        bundle = json.loads((bundle_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
        _atomic_write_text(
            bundle_dir / "README.md",
            _render_model_card(clean_repo_id, bundle),
        )
        api = HfApi(token=token)
        repo_url = api.create_repo(
            repo_id=clean_repo_id,
            repo_type="model",
            private=private,
            exist_ok=exist_ok,
        )
        api.upload_folder(
            folder_path=str(bundle_dir),
            repo_id=clean_repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
    return str(repo_url) if repo_url else f"https://huggingface.co/{clean_repo_id}"


def _resolve_source(source: str | Path, *, revision: str | None = None) -> Path:
    """Resolve a local path or Hugging Face Hub repo ID into a local file or directory."""
    path = Path(source).expanduser()
    if path.exists():
        return path
    text = str(source)
    if text.startswith(("/", "./", "../", "~")) or "\\" in text or "/" not in text:
        if "/" not in text and not text.startswith((".", "~")) and "\\" not in text:
            raise FileNotFoundError(
                f"Local checkpoint path does not exist and {source!r} is not a built-in "
                f"pretrained alias (available: {list_pretrained_models()})."
            )
        raise FileNotFoundError(f"Local checkpoint path does not exist: {source!r}")
    parts = text.split("/")
    if not all(parts):
        raise FileNotFoundError(f"Invalid checkpoint path or Hub repo ID: {source!r}")
    if len(parts) >= 3 and path.suffix.lower() in _LEGACY_PT_SUFFIXES:
        from huggingface_hub import hf_hub_download

        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
    if len(parts) != 2:
        raise FileNotFoundError(
            f"Path {source!r} does not exist locally and is not a valid '<owner>/<repo>' Hub repo ID."
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=text,
            revision=revision,
            allow_patterns=[CONFIG_FILENAME, WEIGHTS_FILENAME],
        )
    )


def _check_hub_format(bundle: Mapping[str, Any]) -> str:
    """Validate and return the format declared in `config.json`."""
    if "format" not in bundle:
        raise ValueError("config.json is missing required 'format' field.")
    fmt = str(bundle["format"])
    if fmt not in _KNOWN_HUB_FORMATS:
        raise ValueError(
            f"Unsupported hub format {fmt!r}; this version of CleanJepa reads "
            f"{sorted(_KNOWN_HUB_FORMATS)}. Upgrade CleanJepa to load it."
        )
    return fmt


def _build_jepa_from_config(
    cfg: Mapping[str, Any], state_dict: Mapping[str, torch.Tensor]
) -> nn.ModuleDict:
    """Rebuild a composite JEPA `nn.ModuleDict` from a `cleanjepa/v2` config and state_dict."""
    modules: dict[str, nn.Module] = {}
    if "encoder" not in cfg or not isinstance(cfg["encoder"], Mapping):
        raise ValueError("kind='jepa' bundle requires an 'encoder' config mapping.")
    modules["encoder"] = _build_encoder_from_config(cfg["encoder"])
    if any(k.startswith("target_encoder.") for k in state_dict):
        target_cfg = cfg.get("target_encoder", cfg["encoder"])
        if not isinstance(target_cfg, Mapping):
            raise ValueError("kind='jepa' bundle 'target_encoder' config must be a mapping.")
        modules["target_encoder"] = _build_encoder_from_config(target_cfg)
    if "predictor" in cfg and isinstance(cfg["predictor"], Mapping):
        if any(k.startswith("predictor.") for k in state_dict):
            modules["predictor"] = _build_predictor_from_config(cfg["predictor"])
    return nn.ModuleDict(modules)


def from_pretrained(
    source: str | Path,
    *,
    device: torch.device | str = "cpu",
    revision: str | None = None,
    strict: bool = True,
    return_config: bool = False,
    cache_dir: str | Path | None = None,
    which: str | None = None,
) -> nn.Module | tuple[nn.Module, dict[str, Any]]:
    """Load a pretrained CleanJepa model from an official alias, local path, or Hub repo ID.

    Supports:
    - Built-in official Meta aliases in `PRETRAINED_MODELS` (see `list_pretrained_models()`, e.g.
      `"ijepa-vith14-in1k"`, `"vjepa-vitl16"`, `"vjepa2-vitl16"`, `"vjepa2-ac-vitg"`), downloaded
      and cached locally.
    - `cleanjepa/v2` directories (local or Hugging Face Hub `<owner>/<repo>`) containing
      `config.json` and `model.safetensors`.
    - Legacy `cleanjepa.wm/v1` `.pt` world-model checkpoints (local or Hub
      `<owner>/<repo>/<file>.pt`), loaded via `cleanjepa.checkpoint.load_world_model`.
    - Legacy `cleanjepa.wm/v1` safetensors bundles written by `export_world_model_safetensors`.

    Args:
        source: Built-in alias in `PRETRAINED_MODELS`, local directory, local `.pt` checkpoint
            path, or Hugging Face Hub repo ID.
        device: Target device for the loaded module.
        revision: Optional git revision (branch, tag, or commit hash) for Hub downloads.
        strict: Forwarded to `nn.Module.load_state_dict` for safetensors bundles and official
            checkpoints.
        return_config: When True, return `(model, bundle_config)` instead of just `model`.
        cache_dir: Optional local cache directory for official alias downloads (defaults to
            `$CLEANJEPA_CACHE_DIR` or `<torch.hub.get_dir()>/cleanjepa`).
        which: Checkpoint sub-dict for official Meta aliases (defaults to `"target_encoder"` for
            encoder aliases and `"predictor"` for V-JEPA 2-AC predictor aliases).

    Returns:
        Loaded `nn.Module` in `eval()` mode on `device`, or `(model, bundle_config)` when
        `return_config=True`.

    Raises:
        FileNotFoundError: Local path does not exist or bundle files are missing.
        ValueError: Unknown format version, unknown model kind, or invalid config.
    """
    if (
        isinstance(source, str)
        and source in PRETRAINED_MODELS
        and not Path(source).expanduser().exists()
    ):
        spec = PRETRAINED_MODELS[source]
        ckpt_path = _download_pretrained_url(source, str(spec["url"]), cache_dir=cache_dir)
        loader = spec["loader"]
        if loader == "ijepa":
            bundle_kind = "encoder"
            model: nn.Module = load_official_ijepa_encoder(
                ckpt_path,
                which="target_encoder" if which is None else which,
                heads=spec.get("heads"),
                device=device,
                strict=strict,
                norm_eps=float(spec.get("norm_eps", 1e-6)),
                pos_embed_type=str(spec.get("pos_embed_type", "sincos")),
            )
        elif loader == "vjepa":
            bundle_kind = "encoder"
            model = load_official_vjepa_encoder(
                ckpt_path,
                which="target_encoder" if which is None else which,
                num_frames=spec.get("num_frames"),
                img_size=spec.get("img_size"),
                heads=spec.get("heads"),
                device=device,
                strict=strict,
                norm_eps=float(spec.get("norm_eps", 1e-6)),
                pos_embed_type=spec.get("pos_embed_type"),
                uniform_power=bool(spec.get("uniform_power", False)),
                rope_theta=float(spec.get("rope_theta", 10000.0)),
            )
        elif loader == "vjepa2_ac":
            bundle_kind = "predictor"
            model = load_official_vjepa2_ac_predictor(
                ckpt_path,
                which="predictor" if which is None else which,
                grid_size=spec.get("grid_size", (16, 16)),
                heads=spec.get("heads"),
                device=device,
                strict=strict,
                rope_layout=str(spec.get("rope_layout", "block")),
            )
        else:
            raise ValueError(f"Unknown pretrained loader {loader!r} for alias {source!r}.")
        if return_config:
            bundle = {
                "format": "official",
                "kind": bundle_kind,
                "alias": source,
                "config": dict(spec),
                "checkpoint_path": str(ckpt_path),
            }
            return model, bundle
        return model

    local = _resolve_source(source, revision=revision)

    # Legacy `.pt` checkpoint fallback via `cleanjepa.checkpoint.load_world_model`.
    if local.is_file():
        model, cfg, action_stats = load_world_model(local, device=device)
        if return_config:
            bundle: dict[str, Any] = {
                "format": CHECKPOINT_FORMAT,
                "kind": "world_model",
                "config": cfg,
                "action_stats": action_stats,
            }
            return model, bundle
        return model

    config_path = local / CONFIG_FILENAME
    weights_path = local / WEIGHTS_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {CONFIG_FILENAME!r} in pretrained directory {local!r}.")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {WEIGHTS_FILENAME!r} in pretrained directory {local!r}.")

    bundle = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError(f"{CONFIG_FILENAME} must contain a JSON object.")
    fmt = _check_hub_format(bundle)

    from safetensors.torch import load_file

    # Load on CPU first for cross-backend safety (CPU/CUDA/MPS on PyTorch >= 2.1), then move.
    state_dict = load_file(str(weights_path), device="cpu")

    if fmt == CHECKPOINT_FORMAT:
        cfg = bundle["args"]
        action_dim = int(state_dict[_ACTION_KEY[arch_of(cfg)]].shape[1])
        model = build_world_model(cfg, action_dim, device="cpu")
    else:
        kind = str(bundle.get("kind", ""))
        if kind not in VALID_KINDS:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {VALID_KINDS}.")
        cfg = bundle.get("config")
        if not isinstance(cfg, Mapping):
            raise ValueError("config.json 'config' field must be a JSON object.")
        if kind == "encoder":
            model = _build_encoder_from_config(cfg)
        elif kind == "predictor":
            model = _build_predictor_from_config(cfg)
        elif kind == "world_model":
            action_dim = bundle.get("action_dim")
            if action_dim is None:
                action_key = _ACTION_KEY[arch_of(cfg)]
                if action_key not in state_dict:
                    raise ValueError(
                        f"Cannot infer action_dim: {action_key!r} missing from {WEIGHTS_FILENAME}."
                    )
                action_dim = int(state_dict[action_key].shape[1])
            model = build_world_model(dict(cfg), int(action_dim), device="cpu")
        else:
            model = _build_jepa_from_config(cfg, state_dict)

    model.load_state_dict(state_dict, strict=strict)
    model = model.to(device)
    model.eval()
    return (model, bundle) if return_config else model


def _extract_official_subdict(
    state_dict: Mapping[str, Any], *, which: str, label: str
) -> Mapping[str, Any]:
    """Select `which` from a multi-component official checkpoint or return a flat state_dict."""
    if which in state_dict and isinstance(state_dict[which], Mapping):
        raw: Mapping[str, Any] = state_dict[which]
    elif any(
        isinstance(state_dict.get(k), Mapping) for k in ("target_encoder", "encoder", "predictor")
    ):
        available = sorted(k for k, v in state_dict.items() if isinstance(v, Mapping))
        raise KeyError(
            f"Requested sub-checkpoint {which!r} not found; available mappings: {available}."
        )
    else:
        raw = state_dict

    if not raw:
        raise ValueError(f"Official {label} state_dict is empty.")
    return raw


def _infer_transformer_depth_and_mlp(
    converted: Mapping[str, torch.Tensor],
    embed_dim: int,
    label: str,
    *,
    fc1_key: str = "blocks.0.mlp.0.weight",
) -> tuple[int, float]:
    """Infer Transformer depth and MLP expansion ratio from converted CleanJepa block weights."""
    block_indices = {
        int(match.group(1))
        for key in converted
        if (match := _BLOCK_KEY_RE.match(key)) is not None
    }
    if not block_indices:
        raise ValueError(f"Converted {label} state_dict contains no transformer blocks.")
    depth = max(block_indices) + 1
    if fc1_key in converted:
        hidden = int(converted[fc1_key].shape[0])
        mlp_ratio = float(hidden) / float(embed_dim)
        if int(embed_dim * mlp_ratio) < hidden:
            mlp_ratio = math.nextafter(mlp_ratio, math.inf)
    else:
        mlp_ratio = 4.0
    return depth, mlp_ratio


def convert_official_ijepa_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "target_encoder",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/ijepa`` encoder checkpoint to CleanJepa `ViTEncoder` keys.

    Maps official Meta I-JEPA Vision Transformer keys 1-to-1 into CleanJepa's `ViTEncoder`
    (`use_cls_token=False`):

    - ``patch_embed.proj.{weight,bias}`` -> ``patch_embed.{weight,bias}``
    - ``pos_embed`` -> ``pos_embed``
    - ``blocks.{i}.norm1.{weight,bias}`` -> ``blocks.{i}.norm1.{weight,bias}``
    - ``blocks.{i}.attn.qkv.{weight,bias}`` -> ``blocks.{i}.qkv.{weight,bias}``
    - ``blocks.{i}.attn.proj.{weight,bias}`` -> ``blocks.{i}.proj.{weight,bias}``
    - ``blocks.{i}.norm2.{weight,bias}`` -> ``blocks.{i}.norm2.{weight,bias}``
    - ``blocks.{i}.mlp.fc1.{weight,bias}`` -> ``blocks.{i}.mlp.0.{weight,bias}``
    - ``blocks.{i}.mlp.fc2.{weight,bias}`` -> ``blocks.{i}.mlp.3.{weight,bias}``
    - ``norm.{weight,bias}`` -> ``norm.{weight,bias}``

    DDP (`module.`) and `torch.compile` (`_orig_mod.`) key prefixes are stripped automatically.

    Args:
        state_dict: Either a full official I-JEPA checkpoint dict (containing `"target_encoder"`
            and/or `"encoder"`) or a raw ViT encoder state_dict.
        which: Sub-dict to extract when `state_dict` is a full checkpoint (`"target_encoder"` or
            `"encoder"`). Ignored when `state_dict` is already a flat parameter mapping.

    Returns:
        Converted state_dict matching `ViTEncoder(use_cls_token=False)` keys 1-to-1.

    Raises:
        KeyError: `state_dict` is a multi-component checkpoint that lacks `which`.
        ValueError: `state_dict` is empty or contains unrecognized official keys.
    """
    raw = _extract_official_subdict(state_dict, which=which, label="I-JEPA")

    converted: dict[str, torch.Tensor] = {}
    for raw_key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Expected Tensor for key {raw_key!r}, got {type(value).__name__}."
            )
        key = _strip_wrapper_prefixes(str(raw_key))
        if key in _IJEPA_TOP_KEY_MAP:
            dst_key = _IJEPA_TOP_KEY_MAP[key]
        else:
            match = _BLOCK_KEY_RE.match(key)
            if match is None:
                raise ValueError(f"Unrecognized official I-JEPA key: {raw_key!r}")
            block_idx, suffix = match.group(1), match.group(2)
            mapped_suffix = _IJEPA_BLOCK_KEY_MAP.get(suffix)
            if mapped_suffix is None:
                raise ValueError(f"Unrecognized official I-JEPA block key: {raw_key!r}")
            dst_key = f"blocks.{block_idx}.{mapped_suffix}"
        if dst_key in converted:
            raise ValueError(f"Duplicate target key {dst_key!r} while converting {raw_key!r}.")
        converted[dst_key] = value
    return converted


def load_official_ijepa_encoder(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "target_encoder",
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    norm_eps: float = 1e-6,
    pos_embed_type: str = "sincos",
) -> ViTEncoder:
    """Load an official ``facebookresearch/ijepa`` checkpoint into a CleanJepa `ViTEncoder`.

    Infers `img_size`, `patch_size`, `in_chans`, `embed_dim`, `depth`, and `mlp_ratio` directly
    from the checkpoint tensor shapes, and sets official I-JEPA defaults (`use_cls_token=False`,
    `pos_embed_type="sincos"`, `norm_eps=1e-6`).

    Args:
        checkpoint_path_or_dict: Local path to an official `.pth.tar` / `.pt` checkpoint, or an
            already-loaded checkpoint dict / encoder state_dict.
        which: Checkpoint sub-dict to load (`"target_encoder"` or `"encoder"`).
        heads: Attention head count. Inferred automatically for standard ViT widths (192, 384,
            768, 1024, 1280, 1408, 1664); pass explicitly for custom widths.
        device: Target device for the returned encoder.
        strict: Forwarded to `ViTEncoder.load_state_dict`.
        norm_eps: LayerNorm epsilon (official Meta I-JEPA uses `1e-6`).
        pos_embed_type: Position embedding mode (official Meta I-JEPA uses `"sincos"`).

    Returns:
        `ViTEncoder` in `eval()` mode on `device` with loaded weights.

    Raises:
        ValueError: Required weights are missing, shapes are inconsistent, or `heads` cannot be
            inferred for a non-standard `embed_dim`.
    """
    if isinstance(checkpoint_path_or_dict, (str, Path)):
        payload: Mapping[str, Any] = _load_official_checkpoint_file(checkpoint_path_or_dict)
    elif isinstance(checkpoint_path_or_dict, Mapping):
        payload = checkpoint_path_or_dict
    else:
        raise TypeError(
            "checkpoint_path_or_dict must be a path or mapping, "
            f"got {type(checkpoint_path_or_dict).__name__}."
        )

    converted = convert_official_ijepa_state_dict(payload, which=which)
    return _build_and_load_vit_from_official(
        converted,
        label="I-JEPA",
        heads=heads,
        img_size=None,
        device=device,
        strict=strict,
        norm_eps=norm_eps,
        pos_embed_type=pos_embed_type,
    )


def _build_and_load_vit_from_official(
    converted: Mapping[str, torch.Tensor],
    *,
    label: str,
    heads: int | None,
    img_size: int | None,
    device: torch.device | str,
    strict: bool,
    norm_eps: float,
    pos_embed_type: str,
) -> ViTEncoder:
    """Instantiate a `ViTEncoder` matching converted 2D official weights and load them."""
    if "patch_embed.weight" not in converted:
        raise ValueError(
            f"Converted {label} state_dict is missing required tensor 'patch_embed.weight'."
        )
    patch_w = converted["patch_embed.weight"]  # (D, C, P, P)
    if patch_w.ndim != 4 or patch_w.shape[2] != patch_w.shape[3]:
        raise ValueError(
            f"Expected square 4D patch_embed.weight, got shape {tuple(patch_w.shape)}."
        )
    embed_dim = int(patch_w.shape[0])
    in_chans = int(patch_w.shape[1])
    patch_size = int(patch_w.shape[2])

    if "pos_embed" in converted:
        pos_embed = converted["pos_embed"]  # (1, N, D)
        if pos_embed.ndim != 3 or pos_embed.shape[0] != 1 or pos_embed.shape[2] != embed_dim:
            raise ValueError(
                f"Unexpected pos_embed shape {tuple(pos_embed.shape)} for embed_dim={embed_dim}."
            )
        num_patches = int(pos_embed.shape[1])
        grid_size = math.isqrt(num_patches)
        if grid_size * grid_size != num_patches:
            raise ValueError(f"pos_embed token count {num_patches} is not a perfect square.")
        inferred_img_size = grid_size * patch_size
        if img_size is not None and int(img_size) != inferred_img_size:
            raise ValueError(
                f"img_size={img_size} conflicts with pos_embed token count {num_patches} "
                f"(expected img_size={inferred_img_size} for patch_size={patch_size})."
            )
        resolved_img_size = inferred_img_size
    else:
        if img_size is None:
            raise ValueError(
                f"Converted {label} state_dict has no 'pos_embed'; pass img_size= explicitly."
            )
        resolved_img_size = int(img_size)

    depth, mlp_ratio = _infer_transformer_depth_and_mlp(converted, embed_dim, label)

    resolved_heads = heads if heads is not None else _STANDARD_VIT_HEADS.get(embed_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for embed_dim={embed_dim}; pass heads= explicitly."
        )

    vit_params = inspect.signature(ViTEncoder.__init__).parameters
    kwargs: dict[str, Any] = {
        "img_size": resolved_img_size,
        "patch_size": patch_size,
        "in_chans": in_chans,
        "embed_dim": embed_dim,
        "depth": depth,
        "heads": int(resolved_heads),
        "mlp_ratio": mlp_ratio,
        "dropout": 0.0,
        "use_cls_token": False,
    }
    if "pos_embed_type" in vit_params:
        kwargs["pos_embed_type"] = pos_embed_type
    if "norm_eps" in vit_params:
        kwargs["norm_eps"] = norm_eps

    encoder = ViTEncoder(**kwargs)
    if "norm_eps" not in vit_params:
        _set_layernorm_eps(encoder, norm_eps)
    if "pos_embed_type" not in vit_params and pos_embed_type == "sincos":
        encoder.pos_embed.requires_grad_(False)

    encoder.load_state_dict(converted, strict=strict)
    encoder = encoder.to(device)
    encoder.eval()
    return encoder


def convert_official_vjepa_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "target_encoder",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/jepa`` or ``facebookresearch/vjepa2`` checkpoint.

    Strips DDP (`module.`), `torch.compile` (`_orig_mod.`), and `MultiSeqWrapper` (`backbone.`)
    prefixes and maps keys 1-to-1 into CleanJepa's `VideoViTEncoder` (for 5D 3D-tubelet
    `patch_embed.proj.weight`) or `ViTEncoder(use_cls_token=False)` (for 4D 2D-patch
    `patch_embed.proj.weight`):

    - ``patch_embed.proj.{weight,bias}`` -> ``tubelet_embed.{weight,bias}`` (5D) or
      ``patch_embed.{weight,bias}`` (4D)
    - ``pos_embed`` -> ``pos_embed`` (when present; omitted in RoPE-only checkpoints)
    - ``blocks.{i}.norm1.{weight,bias}`` -> ``blocks.{i}.norm1.{weight,bias}``
    - ``blocks.{i}.attn.qkv.{weight,bias}`` -> ``blocks.{i}.qkv.{weight,bias}``
    - ``blocks.{i}.attn.proj.{weight,bias}`` -> ``blocks.{i}.proj.{weight,bias}``
    - ``blocks.{i}.norm2.{weight,bias}`` -> ``blocks.{i}.norm2.{weight,bias}``
    - ``blocks.{i}.mlp.fc1.{weight,bias}`` -> ``blocks.{i}.mlp.0.{weight,bias}``
    - ``blocks.{i}.mlp.fc2.{weight,bias}`` -> ``blocks.{i}.mlp.3.{weight,bias}``
    - ``norm.{weight,bias}`` -> ``norm.{weight,bias}``

    Args:
        state_dict: Either a full official V-JEPA / V-JEPA 2 checkpoint dict (containing
            `"target_encoder"` and/or `"encoder"`) or a raw encoder state_dict.
        which: Sub-dict to extract when `state_dict` is a full checkpoint (`"target_encoder"` or
            `"encoder"`). Ignored when `state_dict` is already a flat parameter mapping.

    Returns:
        Converted state_dict matching CleanJepa `VideoViTEncoder` (3D) or `ViTEncoder` (2D) keys
        1-to-1.

    Raises:
        KeyError: `state_dict` is a multi-component checkpoint that lacks `which`.
        ValueError: `state_dict` is empty, has non-tensor values, or contains unrecognized keys.
    """
    raw = _extract_official_subdict(state_dict, which=which, label="V-JEPA")

    # Determine 3D video (`tubelet_embed`) vs 2D image (`patch_embed`) before mapping keys so
    # `patch_embed.proj.bias` maps consistently regardless of dict iteration order.
    stripped_items: list[tuple[str, str, torch.Tensor]] = []
    patch_prefix = "tubelet_embed"
    for raw_key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Expected Tensor for key {raw_key!r}, got {type(value).__name__}."
            )
        key = _strip_wrapper_prefixes(str(raw_key), strip_backbone=True)
        if key == "patch_embed.proj.weight":
            if value.ndim == 5:
                patch_prefix = "tubelet_embed"
            elif value.ndim == 4:
                patch_prefix = "patch_embed"
            else:
                raise ValueError(
                    f"Expected 4D or 5D patch_embed.proj.weight, got shape {tuple(value.shape)}."
                )
        stripped_items.append((str(raw_key), key, value))

    top_map = {
        "patch_embed.proj.weight": f"{patch_prefix}.weight",
        "patch_embed.proj.bias": f"{patch_prefix}.bias",
        "pos_embed": "pos_embed",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }

    converted: dict[str, torch.Tensor] = {}
    for raw_key, key, value in stripped_items:
        if key in top_map:
            dst_key = top_map[key]
        else:
            match = _BLOCK_KEY_RE.match(key)
            if match is None:
                raise ValueError(f"Unrecognized official V-JEPA key: {raw_key!r}")
            block_idx, suffix = match.group(1), match.group(2)
            mapped_suffix = _IJEPA_BLOCK_KEY_MAP.get(suffix)
            if mapped_suffix is None:
                raise ValueError(f"Unrecognized official V-JEPA block key: {raw_key!r}")
            dst_key = f"blocks.{block_idx}.{mapped_suffix}"
        if dst_key in converted:
            raise ValueError(f"Duplicate target key {dst_key!r} while converting {raw_key!r}.")
        converted[dst_key] = value
    return converted


def _resolve_vjepa_video_grid(
    num_tokens: int | None,
    tubelet_size: int,
    patch_size: int,
    num_frames: int | None,
    img_size: int | None,
) -> tuple[int, int]:
    """Resolve and validate `(num_frames, img_size)` for a 3D V-JEPA checkpoint."""
    if num_tokens is None:
        if num_frames is None or img_size is None:
            raise ValueError(
                "V-JEPA checkpoint has no 'pos_embed'; pass num_frames= and img_size= explicitly."
            )
        return int(num_frames), int(img_size)

    if num_frames is not None and img_size is not None:
        nf, isz = int(num_frames), int(img_size)
        if nf % tubelet_size != 0 or isz % patch_size != 0:
            raise ValueError(
                f"num_frames={nf} must be divisible by tubelet_size={tubelet_size} and "
                f"img_size={isz} must be divisible by patch_size={patch_size}."
            )
        expected = (nf // tubelet_size) * (isz // patch_size) ** 2
        if expected != num_tokens:
            raise ValueError(
                f"(num_frames={nf}, img_size={isz}) implies {expected} tokens, "
                f"but pos_embed has {num_tokens}."
            )
        return nf, isz

    if num_frames is not None:
        nf = int(num_frames)
        if nf % tubelet_size != 0:
            raise ValueError(f"num_frames={nf} must be divisible by tubelet_size={tubelet_size}.")
        t_grid = nf // tubelet_size
        if t_grid <= 0 or num_tokens % t_grid != 0:
            raise ValueError(
                f"pos_embed token count {num_tokens} is not divisible by temporal grid {t_grid}."
            )
        n_spatial = num_tokens // t_grid
        g = math.isqrt(n_spatial)
        if g * g != n_spatial:
            raise ValueError(
                f"Spatial token count {n_spatial} (from num_tokens={num_tokens}, num_frames={nf}) "
                "is not a perfect square."
            )
        return nf, g * patch_size

    if img_size is not None:
        isz = int(img_size)
        if isz % patch_size != 0:
            raise ValueError(f"img_size={isz} must be divisible by patch_size={patch_size}.")
        g = isz // patch_size
        n_spatial = g * g
        if n_spatial <= 0 or num_tokens % n_spatial != 0:
            raise ValueError(
                f"pos_embed token count {num_tokens} is not divisible by spatial grid {g}x{g}."
            )
        t_grid = num_tokens // n_spatial
        return t_grid * tubelet_size, isz

    # Neither num_frames nor img_size provided: infer using the standard 224x224 crop when exact.
    if 224 % patch_size == 0:
        g = 224 // patch_size
        n_spatial = g * g
        if num_tokens >= n_spatial and num_tokens % n_spatial == 0:
            return (num_tokens // n_spatial) * tubelet_size, 224
    raise ValueError(
        f"Cannot uniquely infer (num_frames, img_size) from pos_embed token count {num_tokens} "
        f"(tubelet_size={tubelet_size}, patch_size={patch_size}); pass num_frames=/img_size=."
    )


def load_official_vjepa_encoder(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "target_encoder",
    num_frames: int | None = None,
    img_size: int | None = None,
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    norm_eps: float = 1e-6,
    pos_embed_type: str | None = None,
    uniform_power: bool = False,
    rope_theta: float = 10000.0,
) -> VideoViTEncoder | ViTEncoder:
    """Load an official ``facebookresearch/jepa`` (V-JEPA) or ``facebookresearch/vjepa2`` encoder.

    Supports 3D V-JEPA 1 checkpoints (loading into `VideoViTEncoder` with 3D sin-cos `pos_embed`),
    3D V-JEPA 2 RoPE checkpoints without `pos_embed` (automatically instantiated with
    `pos_embed_type="rope"` and loaded with `strict=True`), and 2D image ViT checkpoints (loading
    into `ViTEncoder` with `use_cls_token=False`, 2D sin-cos `pos_embed`, and `norm_eps=1e-6`).
    Handles `module.`, `_orig_mod.`, and `backbone.` key prefixes automatically.

    Args:
        checkpoint_path_or_dict: Local path to an official `.pth.tar` / `.pt` checkpoint, or an
            already-loaded checkpoint dict / encoder state_dict.
        which: Checkpoint sub-dict to load (`"target_encoder"` or `"encoder"`).
        num_frames: Input clip length `T` for 3D video encoders. Inferred from `pos_embed` when
            `img_size` is given or when the standard 224x224 spatial grid divides `num_tokens`.
            Optional for RoPE checkpoints (defaults to 16; `forward` accepts variable clip lengths).
        img_size: Square spatial resolution `H == W`. Inferred from `pos_embed` when `num_frames`
            is given, for standard 224x224 video checkpoints, or always for 2D image checkpoints.
            Optional for RoPE checkpoints (defaults to 256; `forward` accepts variable resolutions).
        heads: Attention head count. Inferred automatically for standard ViT widths (192, 384,
            768, 1024, 1280, 1408, 1664); pass explicitly for custom widths (e.g. `heads=22` for
            V-JEPA 2 ViT-g).
        device: Target device for the returned encoder.
        strict: Forwarded to `nn.Module.load_state_dict`.
        norm_eps: LayerNorm epsilon (official Meta V-JEPA / V-JEPA 2 uses `1e-6`).
        pos_embed_type: Position embedding mode. When `None` (default), selects `"sincos"` if
            `pos_embed` is present in the checkpoint and `"rope"` for 3D checkpoints without
            `pos_embed`.
        uniform_power: Forwarded to `VideoViTEncoder` for 3D sin-cos power allocation.
        rope_theta: RoPE frequency base when `pos_embed_type="rope"` (default `10000.0`).

    Returns:
        `VideoViTEncoder` (for 3D video checkpoints) or `ViTEncoder` (for 2D image checkpoints)
        in `eval()` mode on `device` with loaded weights.

    Raises:
        TypeError: `checkpoint_path_or_dict` is not a path or mapping.
        ValueError: Required weights are missing, shapes are inconsistent, or `heads` /
            `(num_frames, img_size)` cannot be inferred.
    """
    if isinstance(checkpoint_path_or_dict, (str, Path)):
        payload: Mapping[str, Any] = _load_official_checkpoint_file(checkpoint_path_or_dict)
    elif isinstance(checkpoint_path_or_dict, Mapping):
        payload = checkpoint_path_or_dict
    else:
        raise TypeError(
            "checkpoint_path_or_dict must be a path or mapping, "
            f"got {type(checkpoint_path_or_dict).__name__}."
        )

    converted = convert_official_vjepa_state_dict(payload, which=which)
    if "patch_embed.weight" in converted and "tubelet_embed.weight" not in converted:
        return _build_and_load_vit_from_official(
            converted,
            label="V-JEPA",
            heads=heads,
            img_size=img_size,
            device=device,
            strict=strict,
            norm_eps=norm_eps,
            pos_embed_type="sincos" if pos_embed_type is None else pos_embed_type,
        )

    if "tubelet_embed.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA state_dict is missing 'tubelet_embed.weight' / 'patch_embed.weight'."
        )
    tube_w = converted["tubelet_embed.weight"]  # (D, C, T_tube, P, P)
    if tube_w.ndim != 5 or tube_w.shape[3] != tube_w.shape[4]:
        raise ValueError(
            f"Expected 5D square-spatial tubelet_embed.weight, got shape {tuple(tube_w.shape)}."
        )
    embed_dim = int(tube_w.shape[0])
    in_chans = int(tube_w.shape[1])
    tubelet_size = int(tube_w.shape[2])
    patch_size = int(tube_w.shape[3])

    num_tokens: int | None = None
    if "pos_embed" in converted:
        pos_embed = converted["pos_embed"]  # (1, N, D)
        if pos_embed.ndim != 3 or pos_embed.shape[0] != 1 or pos_embed.shape[2] != embed_dim:
            raise ValueError(
                f"Unexpected pos_embed shape {tuple(pos_embed.shape)} for embed_dim={embed_dim}."
            )
        num_tokens = int(pos_embed.shape[1])

    resolved_pos_embed_type = (
        ("sincos" if num_tokens is not None else "rope")
        if pos_embed_type is None
        else pos_embed_type
    )
    if resolved_pos_embed_type == "rope" and num_tokens is None:
        resolved_frames = (
            int(num_frames)
            if num_frames is not None
            else (16 if 16 % tubelet_size == 0 else tubelet_size)
        )
        resolved_img_size = (
            int(img_size)
            if img_size is not None
            else (256 if 256 % patch_size == 0 else patch_size * 16)
        )
    else:
        resolved_frames, resolved_img_size = _resolve_vjepa_video_grid(
            num_tokens=num_tokens,
            tubelet_size=tubelet_size,
            patch_size=patch_size,
            num_frames=num_frames,
            img_size=img_size,
        )
    depth, mlp_ratio = _infer_transformer_depth_and_mlp(converted, embed_dim, "V-JEPA")

    resolved_heads = heads if heads is not None else _STANDARD_VIT_HEADS.get(embed_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for embed_dim={embed_dim}; pass heads= explicitly."
        )

    vid_params = inspect.signature(VideoViTEncoder.__init__).parameters
    kwargs: dict[str, Any] = {
        "num_frames": resolved_frames,
        "img_size": resolved_img_size,
        "patch_size": patch_size,
        "tubelet_size": tubelet_size,
        "in_chans": in_chans,
        "embed_dim": embed_dim,
        "depth": depth,
        "heads": int(resolved_heads),
        "mlp_ratio": mlp_ratio,
        "dropout": 0.0,
    }
    if "pos_embed_type" in vid_params:
        kwargs["pos_embed_type"] = resolved_pos_embed_type
    if "norm_eps" in vid_params:
        kwargs["norm_eps"] = norm_eps
    if "uniform_power" in vid_params:
        kwargs["uniform_power"] = uniform_power
    if "rope_theta" in vid_params:
        kwargs["rope_theta"] = rope_theta

    encoder = VideoViTEncoder(**kwargs)
    if "norm_eps" not in vid_params:
        _set_layernorm_eps(encoder, norm_eps)
    if "pos_embed_type" not in vid_params and resolved_pos_embed_type == "sincos":
        encoder.pos_embed.requires_grad_(False)

    encoder.load_state_dict(converted, strict=strict)
    encoder = encoder.to(device)
    encoder.eval()
    return encoder


def convert_official_vjepa2_ac_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "predictor",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/vjepa2`` `VisionTransformerPredictorAC` checkpoint.

    Strips DDP (`module.`), `torch.compile` (`_orig_mod.`), `backbone.`, and `predictor.`
    prefixes and maps official V-JEPA 2-AC predictor keys 1-to-1 into CleanJepa's `ACPredictor`:

    - ``predictor_embed.{weight,bias}`` -> ``predictor_embed.{weight,bias}``
    - ``action_encoder.{weight,bias}`` -> ``action_encoder.{weight,bias}``
    - ``state_encoder.{weight,bias}`` -> ``state_encoder.{weight,bias}`` (when present)
    - ``predictor_blocks.{i}.norm1.{weight,bias}`` -> ``blocks.{i}.norm1.{weight,bias}``
    - ``predictor_blocks.{i}.attn.qkv.{weight,bias}`` -> ``blocks.{i}.qkv.{weight,bias}``
    - ``predictor_blocks.{i}.attn.proj.{weight,bias}`` -> ``blocks.{i}.proj.{weight,bias}``
    - ``predictor_blocks.{i}.norm2.{weight,bias}`` -> ``blocks.{i}.norm2.{weight,bias}``
    - ``predictor_blocks.{i}.mlp.fc1.{weight,bias}`` -> ``blocks.{i}.fc1.{weight,bias}``
    - ``predictor_blocks.{i}.mlp.fc2.{weight,bias}`` -> ``blocks.{i}.fc2.{weight,bias}``
    - ``predictor_norm.{weight,bias}`` -> ``norm.{weight,bias}``
    - ``predictor_proj.{weight,bias}`` -> ``proj.{weight,bias}``

    Unused ``extrinsics_encoder.{weight,bias}`` tensors (always allocated by official
    `VisionTransformerPredictorAC` even when `use_extrinsics=False`) are ignored.

    Args:
        state_dict: Either a full official V-JEPA 2-AC checkpoint dict (containing `"predictor"`
            and `"encoder"`) or a flat `VisionTransformerPredictorAC` state_dict.
        which: Sub-dict to extract when `state_dict` is a full checkpoint (default `"predictor"`).
            Ignored when `state_dict` is already a flat parameter mapping.

    Returns:
        Converted state_dict matching CleanJepa `ACPredictor` keys 1-to-1.

    Raises:
        KeyError: `state_dict` is a multi-component checkpoint that lacks `which`.
        ValueError: `state_dict` is empty, has non-tensor values, or contains unrecognized keys.
    """
    raw = _extract_official_subdict(state_dict, which=which, label="V-JEPA 2-AC")

    converted: dict[str, torch.Tensor] = {}
    for raw_key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Expected Tensor for key {raw_key!r}, got {type(value).__name__}."
            )
        key = _strip_wrapper_prefixes(
            str(raw_key), strip_backbone=True, strip_predictor=True
        )
        if key in _VJEPA2_AC_IGNORED_KEYS:
            continue
        if key in _VJEPA2_AC_TOP_KEY_MAP:
            dst_key = _VJEPA2_AC_TOP_KEY_MAP[key]
        else:
            match = _VJEPA2_AC_BLOCK_KEY_RE.match(key)
            if match is None:
                raise ValueError(f"Unrecognized official V-JEPA 2-AC key: {raw_key!r}")
            block_idx, suffix = match.group(1), match.group(2)
            mapped_suffix = _VJEPA2_AC_BLOCK_KEY_MAP.get(suffix)
            if mapped_suffix is None:
                raise ValueError(
                    f"Unrecognized official V-JEPA 2-AC block key: {raw_key!r}"
                )
            dst_key = f"blocks.{block_idx}.{mapped_suffix}"
        if dst_key in converted:
            raise ValueError(
                f"Duplicate target key {dst_key!r} while converting {raw_key!r}."
            )
        converted[dst_key] = value
    if not converted:
        raise ValueError("Official V-JEPA 2-AC state_dict contains no predictor weights.")
    return converted


def load_official_vjepa2_ac_predictor(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "predictor",
    grid_size: int | tuple[int, int] = (16, 16),
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    rope_layout: str = "block",
) -> ACPredictor:
    """Load an official ``facebookresearch/vjepa2`` V-JEPA 2-AC checkpoint into `ACPredictor`.

    Infers `embed_dim`, `pred_dim`, `action_dim`, `state_dim` (0 if `state_encoder` is absent),
    `depth`, `mlp_ratio`, and standard `heads` directly from checkpoint tensor shapes, and sets
    `rope_layout="block"` by default to match Meta's released V-JEPA 2-AC weights.

    Args:
        checkpoint_path_or_dict: Local path to an official `.pt` / `.pth.tar` checkpoint, or an
            already-loaded checkpoint dict / predictor state_dict.
        which: Checkpoint sub-dict to load (default `"predictor"`).
        grid_size: Spatial patch grid `(rows, cols)` or square int `G` per frame (default
            `(16, 16)` for official 256x256 patch-16 V-JEPA 2-AC).
        heads: Attention head count. Inferred automatically for standard widths (e.g. `16` for
            official `pred_dim=1024`); pass explicitly for custom widths.
        device: Target device for the returned predictor.
        strict: Forwarded to `ACPredictor.load_state_dict`.
        rope_layout: 3D RoPE frequency layout (`"block"` for released official Meta weights, or
            `"interleaved"`).

    Returns:
        `ACPredictor` in `eval()` mode on `device` with loaded weights.

    Raises:
        TypeError: `checkpoint_path_or_dict` is not a path or mapping.
        ValueError: Required weights are missing, shapes are inconsistent, `rope_layout` is
            invalid, or `heads` cannot be inferred for a non-standard `pred_dim`.
    """
    if rope_layout not in ("interleaved", "block"):
        raise ValueError(
            f"Unknown rope_layout={rope_layout!r}; expected 'interleaved' or 'block'."
        )
    if isinstance(checkpoint_path_or_dict, (str, Path)):
        payload: Mapping[str, Any] = _load_official_checkpoint_file(checkpoint_path_or_dict)
    elif isinstance(checkpoint_path_or_dict, Mapping):
        payload = checkpoint_path_or_dict
    else:
        raise TypeError(
            "checkpoint_path_or_dict must be a path or mapping, "
            f"got {type(checkpoint_path_or_dict).__name__}."
        )

    converted = convert_official_vjepa2_ac_state_dict(payload, which=which)

    if "predictor_embed.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA 2-AC state_dict is missing required tensor 'predictor_embed.weight'."
        )
    pe_w = converted["predictor_embed.weight"]  # (pred_dim, embed_dim)
    if pe_w.ndim != 2:
        raise ValueError(
            f"Expected 2D predictor_embed.weight, got shape {tuple(pe_w.shape)}."
        )
    pred_dim, embed_dim = int(pe_w.shape[0]), int(pe_w.shape[1])

    if "action_encoder.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA 2-AC state_dict is missing required tensor 'action_encoder.weight'."
        )
    act_w = converted["action_encoder.weight"]  # (pred_dim, action_dim)
    if act_w.ndim != 2 or int(act_w.shape[0]) != pred_dim:
        raise ValueError(
            f"Expected action_encoder.weight of shape ({pred_dim}, action_dim), "
            f"got {tuple(act_w.shape)}."
        )
    action_dim = int(act_w.shape[1])

    if "state_encoder.weight" in converted:
        state_w = converted["state_encoder.weight"]  # (pred_dim, state_dim)
        if state_w.ndim != 2 or int(state_w.shape[0]) != pred_dim:
            raise ValueError(
                f"Expected state_encoder.weight of shape ({pred_dim}, state_dim), "
                f"got {tuple(state_w.shape)}."
            )
        state_dim = int(state_w.shape[1])
    else:
        state_dim = 0

    depth, mlp_ratio = _infer_transformer_depth_and_mlp(
        converted, pred_dim, "V-JEPA 2-AC", fc1_key="blocks.0.fc1.weight"
    )

    resolved_heads = heads if heads is not None else _STANDARD_VIT_HEADS.get(pred_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for pred_dim={pred_dim}; pass heads= explicitly."
        )

    ac_params = inspect.signature(ACPredictor.__init__).parameters
    kwargs: dict[str, Any] = {
        "embed_dim": embed_dim,
        "action_dim": action_dim,
        "grid_size": grid_size,
        "state_dim": state_dim,
        "pred_dim": pred_dim,
        "depth": depth,
        "heads": int(resolved_heads),
        "mlp_ratio": mlp_ratio,
    }
    if "rope_layout" in ac_params:
        kwargs["rope_layout"] = rope_layout

    predictor = ACPredictor(**kwargs)
    predictor.load_state_dict(converted, strict=strict)
    predictor = predictor.to(device)
    predictor.eval()
    return predictor
