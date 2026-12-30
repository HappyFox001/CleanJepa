"""Predictor registry: build latent predictors from a config mapping or `PredictorConfig`.

Built-in predictors:
  - `masked`: `MaskedPredictor` (I-JEPA / V-JEPA masked token prediction)
  - `ar`: `ARPredictor` (causal autoregressive CLS predictor with AdaLN-zero conditioning)
  - `token`: `TokenPredictor` (joint or factorized spatiotemporal patch-token predictor)
  - `ac`: `ACPredictor` (V-JEPA 2-AC block-causal 3D RoPE action-conditioned predictor)
  - `cross_modal`: `CrossModalPredictor` (VL-JEPA context-to-target modality predictor)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from cleanjepa.configs.io import flat_section, reject_extra, typed_section
from cleanjepa.configs.schema import PredictorConfig
from cleanjepa.models.ac_predictor import ACPredictor
from cleanjepa.models.masked_predictor import MaskedPredictor
from cleanjepa.models.multimodal import CrossModalPredictor
from cleanjepa.models.predictor import ARPredictor, TokenPredictor

PredictorBuilder = Callable[[Mapping[str, object]], nn.Module]

PREDICTORS: dict[str, PredictorBuilder] = {}


def predictor_settings(cfg: Mapping[str, object] | PredictorConfig) -> dict[str, Any]:
    """Flatten a predictor config, or the predictor section of a saved one, for its builder."""
    if isinstance(cfg, Mapping):
        if "extra" not in cfg:
            return dict(cfg)
        if cfg.get("predictor", cfg.get("name", "masked")) in _BUILTIN_PREDICTORS:
            cfg = typed_section(cfg, PredictorConfig)
        return flat_section(cfg)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        mapped = flat_section({f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)})
        mapped["predictor"] = cfg.name
        return mapped
    raise TypeError(f"Expected Mapping or PredictorConfig, got {type(cfg).__name__}")


def register_predictor(name: str, builder: PredictorBuilder) -> None:
    """Register a latent predictor builder under `name`.

    Re-registering a name raises `ValueError` so a typo cannot silently overwrite a built-in.
    """
    if not name:
        raise ValueError("predictor name must not be empty")
    if name in PREDICTORS:
        raise ValueError(f"predictor {name!r} is already registered")
    PREDICTORS[name] = builder


def list_predictors() -> list[str]:
    """Return the sorted names of all registered predictors."""
    return sorted(PREDICTORS)


def build_predictor(cfg: Mapping[str, object] | PredictorConfig) -> nn.Module:
    """Build the predictor named by `cfg["predictor"]` / `PredictorConfig.name` (default "masked").

    Raises:
        ValueError: the name is not registered, the builder's config keys are missing, or
            `PredictorConfig.extra` keys are given to a built-in predictor.
    """
    mapping = predictor_settings(cfg)
    name = str(mapping.get("predictor", mapping.get("name", "masked")))
    builder = PREDICTORS.get(name)
    if builder is None:
        raise ValueError(f"Unknown predictor {name!r}; registered predictors are {sorted(PREDICTORS)}.")
    if name in _BUILTIN_PREDICTORS and isinstance(cfg, PredictorConfig):
        reject_extra("predictor", cfg)
    try:
        return builder(mapping)
    except KeyError as error:
        raise ValueError(f"predictor {name!r} needs config key {error.args[0]!r}") from error


def _build_masked(cfg: Mapping[str, object]) -> nn.Module:
    enc_dim = cfg["enc_dim"] if "enc_dim" in cfg else cfg["embed_dim"]
    raw_grid = cfg.get("grid_size")
    grid_size: int | tuple[int, int] | tuple[int, int, int] | None
    if raw_grid is None:
        grid_size = None
    elif isinstance(raw_grid, (list, tuple)):
        grid_size = tuple(int(v) for v in raw_grid)
    else:
        grid_size = int(raw_grid)
    return MaskedPredictor(
        num_tokens=int(cfg["num_tokens"]),
        enc_dim=int(enc_dim),
        pred_dim=int(cfg.get("pred_dim", 192)),
        depth=int(cfg.get("depth", 4)),
        heads=int(cfg.get("heads", 3)),
        num_mask_tokens=int(cfg.get("num_mask_tokens", 1)),
        zero_init_mask_tokens=bool(cfg.get("zero_init_mask_tokens", False)),
        pos_embed_type=str(cfg.get("pos_embed_type", "learned")),
        grid_size=grid_size,
        norm_eps=float(cfg.get("norm_eps", 1e-5)),
        uniform_power=bool(cfg.get("uniform_power", False)),
        independent_targets=bool(cfg.get("independent_targets", False)),
        context_reads_target=bool(cfg.get("context_reads_target", True)),
    )


def _build_ar(cfg: Mapping[str, object]) -> nn.Module:
    num_frames = cfg["num_frames"] if "num_frames" in cfg else cfg.get("history_size", 3)
    return ARPredictor(
        num_frames=int(num_frames),
        embed_dim=int(cfg["embed_dim"]),
        depth=int(cfg.get("depth", 6)),
        heads=int(cfg.get("heads", 16)),
        dim_head=int(cfg.get("dim_head", 64)),
        mlp_dim=int(cfg.get("mlp_dim", 2048)),
        dropout=float(cfg.get("dropout", 0.1)),
    )


def _build_token(cfg: Mapping[str, object]) -> nn.Module:
    num_frames = cfg["num_frames"] if "num_frames" in cfg else cfg.get("history_size", 3)
    return TokenPredictor(
        num_frames=int(num_frames),
        num_tokens=int(cfg["num_tokens"]),
        embed_dim=int(cfg["embed_dim"]),
        depth=int(cfg.get("depth", 6)),
        heads=int(cfg.get("heads", 16)),
        dim_head=int(cfg.get("dim_head", 64)),
        mlp_dim=int(cfg.get("mlp_dim", 2048)),
        dropout=float(cfg.get("dropout", 0.1)),
        factorized=bool(cfg.get("factorized", False)),
    )


def _build_ac(cfg: Mapping[str, object]) -> nn.Module:
    grid = cfg["grid_size"]
    grid_size: int | tuple[int, int] = tuple(grid) if isinstance(grid, (list, tuple)) else int(grid)
    return ACPredictor(
        embed_dim=int(cfg["embed_dim"]),
        action_dim=int(cfg["action_dim"]),
        grid_size=grid_size,
        state_dim=int(cfg.get("state_dim", 0)),
        pred_dim=int(cfg.get("pred_dim", 1024)),
        depth=int(cfg.get("depth", 24)),
        heads=int(cfg.get("heads", 16)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        rope_layout=str(cfg.get("rope_layout", "interleaved")),
    )


def _build_cross_modal(cfg: Mapping[str, object]) -> nn.Module:
    raw_ctx = cfg.get("context_dim")
    if raw_ctx is None:
        raw_ctx = cfg.get("enc_dim")
    if raw_ctx is None:
        raw_ctx = cfg["embed_dim"]
    context_dim = int(raw_ctx)
    target_dim = int(cfg.get("target_dim", cfg.get("latent_dim", context_dim)))
    return CrossModalPredictor(
        context_dim=context_dim,
        target_dim=target_dim,
        pred_dim=int(cfg.get("pred_dim", 256)),
        depth=int(cfg.get("depth", 4)),
        heads=int(cfg.get("heads", 4)),
        num_query_tokens=int(cfg.get("num_query_tokens", 1)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        norm_eps=float(cfg.get("norm_eps", 1e-6)),
    )


register_predictor("masked", _build_masked)
register_predictor("ar", _build_ar)
register_predictor("token", _build_token)
register_predictor("ac", _build_ac)
register_predictor("cross_modal", _build_cross_modal)
_BUILTIN_PREDICTORS = frozenset(PREDICTORS)
