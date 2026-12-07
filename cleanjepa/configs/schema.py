"""Typed dataclass configuration schemas for CleanJepa recipes.

Configs are flat, explicit dataclasses (no multi-level inheritance) that round-trip cleanly
through YAML/JSON presets, CLI overrides, and training checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EncoderConfig:
    """Configuration for a modality encoder registered in `cleanjepa.models.ENCODERS`."""

    name: str = "vit"
    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 192
    depth: int = 12
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    in_chans: int = 3
    num_frames: int = 16
    tubelet_size: int = 2
    dinov2_model: str = "dinov2_vits14"
    modules: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictorConfig:
    """Configuration for a latent predictor registered in `cleanjepa.models.PREDICTORS`."""

    name: str = "masked"
    embed_dim: int = 192
    pred_dim: int = 192
    depth: int = 4
    heads: int = 3
    num_tokens: int = 196
    num_mask_tokens: int = 1
    zero_init_mask_tokens: bool = False
    history_size: int = 3
    action_dim: int = 0
    state_dim: int = 0
    grid_size: int = 14
    factorized: bool = False
    mlp_dim: int = 2048
    dim_head: int = 64
    dropout: float = 0.1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MaskingConfig:
    """Configuration for masking or multi-view generation in representation JEPA."""

    name: str = "multiblock_2d"
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.15, 0.2)
    context_scale: tuple[float, float] = (0.85, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    min_keep: int = 10
    num_global_views: int = 2
    num_local_views: int = 6
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectiveConfig:
    """Configuration for a target or anti-collapse objective in `cleanjepa.regularizers.OBJECTIVES`."""

    name: str = "ema"
    weight: float = 1.0
    ema_start: float = 0.996
    ema_end: float = 1.0
    num_proj: int = 1024
    knots: int | None = None
    token_mode: str = "framemean"
    quadrature: str = "trapezoid"
    p: float = 1.0
    mu: float = 0.0
    sigma: float | None = None
    std_weight: float = 25.0
    cov_weight: float = 1.0
    target_std: float = 1.0
    dim: int = 192
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimConfig:
    """Optimizer and learning-rate / weight-decay schedule configuration."""

    optimizer: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.04
    weight_decay_end: float = 0.4
    warmup_epochs: int = 10
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    schedule: str = "cosine"


@dataclass
class DataConfig:
    """Dataset source and loader configuration."""

    source: str = "hdf5"
    path: str = ""
    batch_size: int = 64
    num_workers: int = 4
    frameskip: int = 1
    split: str = "train"


@dataclass
class SystemConfig:
    """Hardware, precision, compilation, and seeding configuration."""

    amp: str = "none"
    compile: bool = False
    seed: int = 0
    device: str = "auto"


@dataclass
class TrainConfig:
    """Top-level configuration composing orthogonal JEPA training components."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    epochs: int = 100
    save_dir: str = "runs/default"
    resume: str | None = None
    log_every: int = 50
    eval_every: int = 1
    keep_last: int = 0
