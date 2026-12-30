"""Encoder registry: build the modality encoder a training config describes.

`JEPAWorldModel` accepts any encoder with the `ViTEncoder` interface (`embed_dim`, `grid_size`,
`forward(pixels, return_tokens, pool)`). This registry makes that promise work for checkpoints and
typed configs too: recipes build encoders through `build_encoder`, and `cleanjepa.checkpoint`
rebuilds them from the saved `args["encoder"]`, so a third-party encoder can train, save, and be
evaluated without a hard-coded branch.

A module registers its encoder at import time:

    # my_encoders.py
    from cleanjepa.models import register_encoder

    register_encoder("my-encoder", lambda cfg: MyEncoder(img_size=cfg["img_size"]))

A registration lives only in the process that made it, and training and evaluation run in
separate processes, so every process that builds the model imports that module first: a script
with `import my_encoders`, a recipe with `--encoder-module my_encoders` (`import_encoder_modules`).
`train_wm.py` records the flag in the checkpoint so an unknown name can say which module it needs.

A checkpoint names its encoder but never chooses code to import: loading one imports nothing the
caller did not name, which keeps `torch.load`'s weights-only protection meaningful.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from torch import nn

from cleanjepa.configs.io import flat_section, reject_extra, typed_section
from cleanjepa.configs.schema import EncoderConfig
from cleanjepa.models.dinov2 import FrozenDINOv2Encoder
from cleanjepa.models.video_vit import VideoViTEncoder
from cleanjepa.models.vit import ViTEncoder

EncoderBuilder = Callable[[Mapping[str, object]], nn.Module]

ENCODERS: dict[str, EncoderBuilder] = {}


def encoder_settings(cfg: Mapping[str, object] | EncoderConfig) -> dict[str, Any]:
    """Flatten an encoder config, or the encoder section of a saved one, for its builder."""
    if isinstance(cfg, Mapping):
        if "extra" not in cfg:
            return dict(cfg)
        if cfg.get("encoder", cfg.get("name", "vit")) in _BUILTIN_ENCODERS:
            cfg = typed_section(cfg, EncoderConfig)
        return flat_section(cfg)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        mapped = flat_section({f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)})
        mapped["encoder"] = cfg.name
        mapped.setdefault("enc_depth", mapped.get("depth"))
        mapped.setdefault("enc_heads", mapped.get("heads"))
        mapped.setdefault("encoder_module", mapped.get("modules", []))
        return mapped
    raise TypeError(f"Expected Mapping or EncoderConfig, got {type(cfg).__name__}")


def register_encoder(name: str, builder: EncoderBuilder) -> None:
    """Register an encoder builder under `name`.

    Re-registering a name raises, so a typo cannot silently replace a built-in encoder.

    Args:
        name: Value stored in `args["encoder"]` / `EncoderConfig.name` and read back from checkpoints.
        builder: Callable that maps the resolved config (a mapping) to an `nn.Module`.
    """
    if not name:
        raise ValueError("encoder name must not be empty")
    if name in ENCODERS:
        raise ValueError(f"encoder {name!r} is already registered")
    ENCODERS[name] = builder


def list_encoders() -> list[str]:
    """Return the sorted names of all registered encoders."""
    return sorted(ENCODERS)


def import_encoder_modules(modules: Iterable[str]) -> None:
    """Import modules that call `register_encoder` at import time.

    Args:
        modules: Dotted module names importable from `sys.path`, e.g. `["my_pkg.encoders"]`.
    """
    for module in modules:
        importlib.import_module(module)


def build_encoder(cfg: Mapping[str, object] | EncoderConfig) -> nn.Module:
    """Build the encoder named by `cfg["encoder"]` or `EncoderConfig.name` (default "vit").

    Args:
        cfg: Resolved training config mapping or `EncoderConfig`.

    Returns:
        The encoder module, not yet moved to a device or wrapped in DDP.

    Raises:
        ValueError: the name is not registered, the builder's config keys are missing, or
            `EncoderConfig.extra` keys are given to a built-in encoder.
    """
    mapping = encoder_settings(cfg)
    name = str(mapping.get("encoder", mapping.get("name", "vit")))
    builder = ENCODERS.get(name)
    if builder is None:
        hint = "import the module that calls register_encoder first (recipes: --encoder-module MODULE)"
        modules = mapping.get("encoder_module") or []
        if modules:
            flags = " ".join(f"--encoder-module {module}" for module in modules)
            hint = f"it was trained with {flags}; pass the same flag or import that module first"
        raise ValueError(f"Unknown encoder {name!r}; registered encoders are {sorted(ENCODERS)}: {hint}.")
    if name in _BUILTIN_ENCODERS and isinstance(cfg, EncoderConfig):
        reject_extra("encoder", cfg)
    try:
        return builder(mapping)
    except KeyError as error:
        raise ValueError(f"encoder {name!r} needs config key {error.args[0]!r}") from error


def _build_vit(cfg: Mapping[str, object]) -> nn.Module:
    img_size = int(cfg["img_size"])
    patch_size = int(cfg["patch_size"])
    embed_dim = int(cfg["embed_dim"])
    depth = int(cfg["enc_depth"] if "enc_depth" in cfg else cfg["depth"])
    heads = int(cfg["enc_heads"] if "enc_heads" in cfg else cfg["heads"])
    return ViTEncoder(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=int(cfg.get("in_chans", 3)),
        embed_dim=embed_dim,
        depth=depth,
        heads=heads,
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        use_cls_token=bool(cfg.get("use_cls_token", True)),
        pos_embed_type=str(cfg.get("pos_embed_type", "learned")),
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        num_register_tokens=int(cfg.get("num_register_tokens", 0)),
    )


def _build_video_vit(cfg: Mapping[str, object]) -> nn.Module:
    num_frames = int(cfg["num_frames"])
    img_size = int(cfg["img_size"])
    patch_size = int(cfg["patch_size"])
    embed_dim = int(cfg["embed_dim"])
    depth = int(cfg["enc_depth"] if "enc_depth" in cfg else cfg["depth"])
    heads = int(cfg["enc_heads"] if "enc_heads" in cfg else cfg["heads"])
    return VideoViTEncoder(
        num_frames=num_frames,
        img_size=img_size,
        patch_size=patch_size,
        tubelet_size=int(cfg.get("tubelet_size", 2)),
        in_chans=int(cfg.get("in_chans", 3)),
        embed_dim=embed_dim,
        depth=depth,
        heads=heads,
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        pos_embed_type=str(cfg.get("pos_embed_type", "learned")),
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        uniform_power=bool(cfg.get("uniform_power", False)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        num_register_tokens=int(cfg.get("num_register_tokens", 0)),
        use_triton_rope=bool(cfg.get("use_triton_rope", False)),
    )


def _build_dinov2(cfg: Mapping[str, object]) -> nn.Module:
    return FrozenDINOv2Encoder(
        model_name=str(cfg.get("dinov2_model", "dinov2_vits14")),
        img_size=int(cfg["img_size"]),
    )


register_encoder("vit", _build_vit)
register_encoder("video_vit", _build_video_vit)
register_encoder("dinov2", _build_dinov2)
_BUILTIN_ENCODERS = frozenset(ENCODERS)
