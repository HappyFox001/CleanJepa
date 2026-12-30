"""Serialization, YAML/JSON loading, CLI overrides, and diffing for typed configs.

Core serialization uses only the Python standard library; YAML files import `pyyaml` lazily so
`import cleanjepa` keeps its minimal `torch`-only dependency.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
import types
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

from cleanjepa.configs.schema import PredictorConfig

T = TypeVar("T")


def _import_yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Loading or saving YAML configs requires PyYAML (`pip install pyyaml`), "
            "or use a .json config file."
        ) from exc
    return yaml


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _unwrap_optional(tp: Any) -> tuple[Any, bool]:
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        non_none = [arg for arg in args if arg is not type(None)]
        # Several alternatives, such as `int | list[int]`, are parsed like a free-form value.
        return non_none[0] if len(non_none) == 1 else Any, len(non_none) < len(args)
    return tp, False


def _parse_bool(value: Any, path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"Expected boolean for {path!r}, got {value!r}")


def _parse_scalar(value: str) -> Any:
    """Parse a free-form string value (e.g. for dict `extra` fields) using JSON rules."""
    stripped = value.strip()
    lowered = stripped.lower()
    if lowered in ("null", "none"):
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _parse_items(value: str) -> list[Any]:
    """Parse a sequence given as a JSON list (`[0.1, 0.2]`) or as comma-separated items."""
    parsed = _parse_scalar(value)
    if isinstance(parsed, list):
        return parsed
    return [item.strip() for item in value.split(",") if item.strip()]


def _coerce_value(value: Any, tp: Any, path: str) -> Any:
    inner_tp, is_optional = _unwrap_optional(tp)
    if value is None or (isinstance(value, str) and value.strip().lower() in ("null", "none") and is_optional):
        if is_optional or inner_tp is Any:
            return None
        raise ValueError(f"Config key {path!r} does not accept None")

    if inner_tp is Any:
        return _parse_scalar(value) if isinstance(value, str) else copy.deepcopy(value)

    if _is_dataclass_type(inner_tp):
        if isinstance(value, inner_tp):
            return copy.deepcopy(value)
        if not isinstance(value, Mapping):
            raise ValueError(f"Expected mapping for {path!r}, got {type(value).__name__}")
        return _from_mapping(inner_tp, value, prefix=path)

    origin = get_origin(inner_tp)
    args = get_args(inner_tp)

    if origin is tuple:
        if isinstance(value, str):
            raw_items: Sequence[Any] = _parse_items(value)
        elif isinstance(value, (list, tuple)):
            raw_items = value
        else:
            raise ValueError(f"Expected sequence for tuple {path!r}, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_value(item, args[0], f"{path}[{i}]") for i, item in enumerate(raw_items))
        if args and len(raw_items) != len(args):
            raise ValueError(f"Expected {len(args)} elements for {path!r}, got {len(raw_items)}: {value!r}")
        return tuple(
            _coerce_value(item, arg_tp, f"{path}[{i}]")
            for i, (item, arg_tp) in enumerate(zip(raw_items, args, strict=True))
        )

    if origin is list:
        elem_tp = args[0] if args else Any
        if isinstance(value, str):
            raw_items = _parse_items(value)
        elif isinstance(value, (list, tuple)):
            raw_items = value
        else:
            raise ValueError(f"Expected list for {path!r}, got {value!r}")
        return [_coerce_value(item, elem_tp, f"{path}[{i}]") for i, item in enumerate(raw_items)]

    if origin is dict:
        if isinstance(value, str):
            value = _parse_scalar(value)
        if not isinstance(value, Mapping):
            raise ValueError(f"Expected dict for {path!r}, got {type(value).__name__}")
        val_tp = args[1] if len(args) == 2 else Any
        return {str(k): _coerce_value(v, val_tp, f"{path}.{k}") for k, v in value.items()}

    if inner_tp is bool:
        return _parse_bool(value, path)
    if inner_tp is int:
        if isinstance(value, bool):
            raise ValueError(f"Expected int for {path!r}, got bool {value!r}")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Expected int for {path!r}, got {value!r}") from exc
    if inner_tp is float:
        if isinstance(value, bool):
            raise ValueError(f"Expected float for {path!r}, got bool {value!r}")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Expected float for {path!r}, got {value!r}") from exc
    if inner_tp is str:
        return str(value)

    return value


def _from_mapping(cls: type[T], data: Mapping[str, Any], prefix: str = "") -> T:
    if not _is_dataclass_type(cls):
        raise TypeError(f"Expected a dataclass type, got {cls!r}")
    hints = get_type_hints(cls)
    valid_fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data.keys()) - set(valid_fields.keys()))
    if unknown:
        qualified = [f"{prefix}.{k}" if prefix else str(k) for k in unknown]
        raise ValueError(
            f"Unknown config key(s) for {cls.__name__}: {', '.join(qualified)}. "
            f"Valid keys: {', '.join(sorted(valid_fields))}."
        )
    kwargs: dict[str, Any] = {}
    for name, raw_val in data.items():
        path = f"{prefix}.{name}" if prefix else name
        kwargs[name] = _coerce_value(raw_val, hints[name], path)
    return cls(**kwargs)


def to_dict(cfg: Any) -> dict[str, Any]:
    """Convert a dataclass config to a plain JSON/YAML-serializable nested dict.

    Tuples are converted to lists so YAML/JSON round-trips cleanly without Python-specific tags.
    """
    if not dataclasses.is_dataclass(cfg) or isinstance(cfg, type):
        raise TypeError(f"Expected a dataclass instance, got {type(cfg).__name__}")

    def _serialize(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {f.name: _serialize(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        if isinstance(obj, (list, tuple)):
            return [_serialize(item) for item in obj]
        if isinstance(obj, dict):
            return {str(k): _serialize(v) for k, v in obj.items()}
        if isinstance(obj, Path):
            return str(obj)
        return obj

    return _serialize(cfg)


def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build a typed dataclass `cls` from a nested mapping, rejecting any unknown key."""
    if not isinstance(data, Mapping):
        raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
    return _from_mapping(cls, data)


def reject_extra(section: str, cfg: Any) -> None:
    """Refuse `extra` keys on a built-in component, which reads only the typed fields of its config."""
    if cfg.extra:
        given = ", ".join(f"{section}.extra.{key}" for key in sorted(cfg.extra))
        valid = ", ".join(sorted(f.name for f in dataclasses.fields(cfg) if f.name != "extra"))
        raise ValueError(
            f"{section}.name={cfg.name!r} is built in and takes no extra settings, got {given}. "
            f"Valid {section} keys: {valid}. --help lists the settings of every section."
        )


def flat_section(section: Mapping[str, Any]) -> dict[str, Any]:
    """Merge `extra` into the typed fields, as a registry builder reads them.

    An unset (None) field is left out, so the component's own default applies. A registered
    component may name its own setting like a typed field, so `extra` wins.
    """
    typed = {k: v for k, v in section.items() if k != "extra" and v is not None}
    return {**typed, **(section.get("extra") or {})}


def typed_section(saved: Mapping[str, Any], cls: type) -> dict[str, Any]:
    """Bring a saved section of a built-in component to today's layout.

    Older versions kept settings in `extra` that have typed fields now. Where a file holds both, the
    typed value was the one in use.
    """
    section = dict(saved)
    extra = dict(section.get("extra") or {})
    predates_typed = cls is PredictorConfig and "latent_dim" not in section
    if predates_typed and section.get("predictor", section.get("name", "masked")) == "masked":
        # A masked predictor read `extra.grid_size`; the typed default of 14 was meant for `ac`.
        typed = section.get("grid_size")
        section["grid_size"] = extra.get("grid_size", None if typed == 14 else typed)
    for f in dataclasses.fields(cls):
        if f.name != "extra" and f.name in extra:
            section.setdefault(f.name, extra.pop(f.name))
    section["extra"] = extra
    return section


def _set_dotted(cfg: Any, dotted_key: str, raw_value: Any) -> None:
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty override key {dotted_key!r}")

    target = cfg
    for depth, part in enumerate(parts[:-1]):
        prefix = ".".join(parts[: depth + 1])
        if dataclasses.is_dataclass(target):
            field_names = {f.name for f in dataclasses.fields(target)}
            if part not in field_names:
                raise ValueError(
                    f"Unknown config key {prefix!r} on {type(target).__name__}. "
                    f"Valid keys: {', '.join(sorted(field_names))}."
                )
            target = getattr(target, part)
        elif isinstance(target, dict):
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        else:
            raise ValueError(f"Cannot descend into non-container field {prefix!r}")

    leaf = parts[-1]
    if dataclasses.is_dataclass(target):
        hints = get_type_hints(type(target))
        if leaf not in hints:
            raise ValueError(
                f"Unknown config key {dotted_key!r} on {type(target).__name__}. "
                f"Valid keys: {', '.join(sorted(hints))}."
            )
        coerced = _coerce_value(raw_value, hints[leaf], dotted_key)
        setattr(target, leaf, coerced)
    elif isinstance(target, dict):
        target[leaf] = _parse_scalar(raw_value) if isinstance(raw_value, str) else raw_value
    else:
        raise ValueError(f"Cannot set {dotted_key!r} on {type(target).__name__}")


def apply_overrides(cfg: T, overrides: Iterable[str]) -> T:
    """Return a copy of `cfg` with dotted `key=value` overrides applied.

    Example: `apply_overrides(TrainConfig(), ["optim.lr=3e-4", "system.compile=true"])`.
    """
    updated = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must have form 'key=value', got {item!r}")
        key, value = item.split("=", 1)
        _set_dotted(updated, key.strip(), value.strip())
    return updated


def set_values(cfg: T, values: Mapping[str, Any]) -> T:
    """Return a copy of `cfg` with dotted keys set to already-typed values.

    Unlike `apply_overrides`, values are not parsed from strings, so `{"system.compile": True}`
    keeps its boolean type.
    """
    updated = copy.deepcopy(cfg)
    for key, value in values.items():
        _set_dotted(updated, key, value)
    return updated


def load_config_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML (`.yaml`/`.yml`) or JSON (`.json`) config file as a plain mapping.

    A mapping is the right shape for composing presets before validating the merged result with
    `from_dict`: an empty file loads as `{}`, and unknown keys are checked by `from_dict`.
    """
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        yaml = _import_yaml()
        raw = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported config extension {suffix!r}; use .yaml, .yml, or .json")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return dict(raw)


def load_config(cls: type[T], path: str | Path, overrides: Iterable[str] = ()) -> T:
    """Load a YAML (`.yaml`/`.yml`) or JSON (`.json`) config file into dataclass `cls`."""
    cfg = from_dict(cls, load_config_mapping(path))
    return apply_overrides(cfg, overrides) if overrides else cfg


def save_config(cfg: Any, path: str | Path) -> Path:
    """Save a dataclass config to a `.json` or `.yaml`/`.yml` file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_dict(cfg)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        file_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    elif suffix in (".yaml", ".yml"):
        yaml = _import_yaml()
        file_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported config extension {suffix!r}; use .yaml, .yml, or .json")
    return file_path


def _flatten_config(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            if not value:
                flat[path] = {}
            else:
                flat.update(_flatten_config(value, prefix=path))
        else:
            flat[path] = value
    return flat


def _collect_mismatches(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
    ignored: set[str],
    prefix: str,
    mismatches: dict[str, tuple[Any, Any]],
) -> None:
    for key in sorted(set(saved) | set(current)):
        path = f"{prefix}.{key}" if prefix else str(key)
        if path in ignored:
            continue
        in_saved, in_current = key in saved, key in current
        s_val = saved.get(key)
        c_val = current.get(key)
        if isinstance(s_val, Mapping) and isinstance(c_val, Mapping):
            _collect_mismatches(s_val, c_val, ignored, path, mismatches)
        elif in_saved and isinstance(s_val, Mapping) and not in_current:
            _collect_mismatches(s_val, {}, ignored, path, mismatches)
        elif in_current and isinstance(c_val, Mapping) and not in_saved:
            _collect_mismatches({}, c_val, ignored, path, mismatches)
        elif s_val != c_val:
            mismatches[path] = (s_val, c_val)


def config_mismatches(
    saved: Mapping[str, Any], current: Any, ignore: Iterable[str] = ()
) -> dict[str, tuple[Any, Any]]:
    """Return dotted keys whose values differ between a saved config dict and the current config.

    Args:
        saved: Dict loaded from a checkpoint (e.g. `payload["config"]`).
        current: Dataclass config instance or nested mapping for the current run.
        ignore: Dotted keys allowed to differ across resume (e.g. `{"resume", "save_dir", "system.compile"}`).

    Returns:
        Mapping `{dotted_key: (saved_value, current_value)}` for every mismatch.
    """
    current_dict = to_dict(current) if dataclasses.is_dataclass(current) else dict(current)
    mismatches: dict[str, tuple[Any, Any]] = {}
    _collect_mismatches(saved, current_dict, set(ignore), "", mismatches)
    return mismatches


def format_config_help(cls: type[Any]) -> str:
    """Format a concise CLI help summary listing all dotted fields and defaults for `cls`."""
    defaults = _flatten_config(to_dict(cls()))
    lines = [
        "Usage: [--config PATH] [--key VALUE | --key=VALUE] [--set key=value]",
        "",
        f"Configuration fields for {cls.__name__} (dot-notation overrides):",
    ]
    for key, val in defaults.items():
        lines.append(f"  --{key:<30} (default: {val!r})")
    return "\n".join(lines)


def _lookup_field_type(cls: type[Any], dotted_key: str) -> Any | None:
    parts = [p for p in dotted_key.split(".") if p]
    cur: Any = cls
    for part in parts:
        if not _is_dataclass_type(cur):
            return None
        hints = get_type_hints(cur)
        if part not in hints:
            return None
        cur, _ = _unwrap_optional(hints[part])
    return cur


def parse_config_cli(cls: type[T], argv: Sequence[str] | None = None) -> T:
    """Parse `--config PATH` plus dotted CLI overrides into a typed dataclass `cls`.

    Supported forms:
      - `--config configs/ijepa_vit_b.yaml`
      - `--optim.lr 3e-4` or `--optim.lr=3e-4`
      - `--system.compile` / `--no-system.compile` (for boolean fields)
      - `--set encoder.extra.custom=42`
      - `-h` / `--help`
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    config_path: str | None = None
    overrides: list[str] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-h", "--help"):
            print(format_config_help(cls))
            raise SystemExit(0)
        if tok == "--config":
            if i + 1 >= len(tokens):
                raise ValueError("--config requires a file path")
            config_path = tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--config="):
            config_path = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--set":
            if i + 1 >= len(tokens):
                raise ValueError("--set requires a key=value argument")
            overrides.append(tokens[i + 1])
            i += 2
            continue
        if tok.startswith("--no-"):
            key = tok[5:].replace("-", "_")
            overrides.append(f"{key}=false")
            i += 1
            continue
        if tok.startswith("--"):
            body = tok[2:]
            if "=" in body:
                key, value = body.split("=", 1)
                overrides.append(f"{key.replace('-', '_')}={value}")
                i += 1
            else:
                key = body.replace("-", "_")
                field_tp = _lookup_field_type(cls, key)
                if field_tp is bool and (i + 1 >= len(tokens) or tokens[i + 1].startswith("--")):
                    overrides.append(f"{key}=true")
                    i += 1
                else:
                    if i + 1 >= len(tokens):
                        raise ValueError(f"Flag {tok!r} requires a value")
                    overrides.append(f"{key}={tokens[i + 1]}")
                    i += 2
            continue
        raise ValueError(f"Unexpected positional argument {tok!r}; use --config or --key value")

    if config_path is not None:
        return load_config(cls, config_path, overrides=overrides)
    return apply_overrides(cls(), overrides)
