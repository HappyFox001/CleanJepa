"""Typed dataclass configs, YAML/JSON presets, and dot-notation CLI overrides."""

from __future__ import annotations

from cleanjepa.configs.io import (
    apply_overrides,
    config_mismatches,
    format_config_help,
    from_dict,
    load_config,
    parse_config_cli,
    save_config,
    to_dict,
)
from cleanjepa.configs.schema import (
    DataConfig,
    EncoderConfig,
    MaskingConfig,
    ObjectiveConfig,
    OptimConfig,
    PredictorConfig,
    SystemConfig,
    TrainConfig,
)

__all__ = [
    "DataConfig",
    "EncoderConfig",
    "MaskingConfig",
    "ObjectiveConfig",
    "OptimConfig",
    "PredictorConfig",
    "SystemConfig",
    "TrainConfig",
    "apply_overrides",
    "config_mismatches",
    "format_config_help",
    "from_dict",
    "load_config",
    "parse_config_cli",
    "save_config",
    "to_dict",
]
