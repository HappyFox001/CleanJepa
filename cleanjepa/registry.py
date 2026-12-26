"""Shared builder-registry and config-mapping helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

Builder = Callable[[Mapping[str, object]], Any]


def config_mapping(
    cfg: Any,
    expected: str,
    *,
    flatten_mapping_extra: bool = False,
    name_key: str | None = None,
    default_name: str | None = None,
) -> dict[str, Any]:
    """Convert a mapping or dataclass config to a mutable mapping, flattening `extra`."""
    if isinstance(cfg, Mapping):
        mapped = dict(cfg)
        extra = mapped.get("extra")
        if flatten_mapping_extra and isinstance(extra, Mapping):
            mapped = {**extra, **{k: v for k, v in mapped.items() if k != "extra"}}
        return mapped
    if not (dataclasses.is_dataclass(cfg) and not isinstance(cfg, type)):
        raise TypeError(f"Expected Mapping or {expected}, got {type(cfg).__name__}")
    mapped = {field.name: getattr(cfg, field.name) for field in dataclasses.fields(cfg)}
    extra = mapped.pop("extra", {}) or {}
    if not isinstance(extra, Mapping):
        raise TypeError(f"{expected}.extra must be a mapping, got {type(extra).__name__}")
    mapped = {**extra, **mapped}
    if name_key is not None:
        mapped[name_key] = mapped.get("name", default_name)
    return mapped


def register_builder(registry: dict[str, Builder], kind: str, name: str, builder: Builder) -> None:
    """Register `builder` under `name`, rejecting empty and duplicate names."""
    if not name:
        raise ValueError(f"{kind} name must not be empty")
    if name in registry:
        raise ValueError(f"{kind} {name!r} is already registered")
    registry[name] = builder


def build_registered(
    registry: Mapping[str, Builder],
    kind: str,
    name: str,
    mapping: Mapping[str, object],
    *,
    hint: str = "",
) -> Any:
    """Build `name`, wrapping unknown names and missing-key errors."""
    builder = registry.get(name)
    if builder is None:
        suffix = f": {hint}" if hint else ""
        raise ValueError(f"Unknown {kind} {name!r}; registered {kind}s are {sorted(registry)}{suffix}.")
    try:
        return builder(mapping)
    except KeyError as error:
        raise ValueError(f"{kind} {name!r} needs config key {error.args[0]!r}") from error
