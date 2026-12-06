"""Encoder registry: build the image encoder a training config describes.

`JEPAWorldModel` accepts any encoder with the `ViTEncoder` interface (`embed_dim`, `grid_size`,
`forward(pixels, return_tokens, pool)`). This registry makes that promise work for checkpoints too:
`recipes/train_wm.py` builds the encoder through `build_encoder`, and `cleanjepa.checkpoint`
rebuilds it from the saved `args["encoder"]`, so a third-party encoder can train, save, and be
evaluated without a hard-coded branch.

Register an encoder at import time before loading or training with it:

    from cleanjepa.models import register_encoder

    register_encoder("my-encoder", lambda cfg: MyEncoder(img_size=cfg["img_size"]))
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from torch import nn

from cleanjepa.models.dinov2 import FrozenDINOv2Encoder
from cleanjepa.models.vit import ViTEncoder

EncoderBuilder = Callable[[Mapping[str, object]], nn.Module]

ENCODERS: dict[str, EncoderBuilder] = {}


def register_encoder(name: str, builder: EncoderBuilder) -> None:
    """Register an encoder builder under `name`.

    Re-registering a name raises, so a typo cannot silently replace a built-in encoder.

    Args:
        name: Value stored in `args["encoder"]` and read back from checkpoints.
        builder: Callable that maps the resolved config (a mapping) to an `nn.Module` exposing
            `embed_dim`, `grid_size`, and `forward(pixels, return_tokens, pool)`.
    """
    if not name:
        raise ValueError("encoder name must not be empty")
    if name in ENCODERS:
        raise ValueError(f"encoder {name!r} is already registered")
    ENCODERS[name] = builder


def build_encoder(cfg: Mapping[str, object]) -> nn.Module:
    """Build the encoder named by `cfg["encoder"]` (default "vit").

    Args:
        cfg: Resolved training config with `img_size`, `patch_size`, and the keys the registered
            builder reads.

    Returns:
        The encoder module, not yet moved to a device or wrapped in DDP.

    Raises:
        ValueError: the name is not registered, or the builder's config keys are missing.
    """
    name = str(cfg.get("encoder", "vit"))
    builder = ENCODERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown encoder {name!r}; registered encoders are {sorted(ENCODERS)}.")
    try:
        return builder(cfg)
    except KeyError as error:
        raise ValueError(f"encoder {name!r} needs config key {error.args[0]!r}") from error


def _build_vit(cfg: Mapping[str, object]) -> nn.Module:
    return ViTEncoder(
        img_size=int(cfg["img_size"]),
        patch_size=int(cfg["patch_size"]),
        embed_dim=int(cfg["embed_dim"]),
        depth=int(cfg["enc_depth"]),
        heads=int(cfg["enc_heads"]),
    )


def _build_dinov2(cfg: Mapping[str, object]) -> nn.Module:
    return FrozenDINOv2Encoder(
        model_name=str(cfg.get("dinov2_model", "dinov2_vits14")),
        img_size=int(cfg["img_size"]),
    )


register_encoder("vit", _build_vit)
register_encoder("dinov2", _build_dinov2)
