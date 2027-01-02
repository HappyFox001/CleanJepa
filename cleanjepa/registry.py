"""Add and build the named components of a registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

Builder = Callable[[Mapping[str, object]], Any]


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
