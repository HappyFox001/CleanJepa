"""Pure-Python/PyTorch learning-rate, weight-decay, and EMA momentum schedules.

References:
- Cosine warmup-decay & weight decay / linear EMA schedules: I-JEPA (Assran et al., 2023) and
  V-JEPA (Bardes et al., 2024).
- Linear loss-weight warmup: regularizer-weight ramps in large-batch multi-view SSL recipes.
- Warmup-Stable-Decay (WSD) with stage-2 cooldown: MiniCPM (Hu et al., 2024), Scaling Laws and
  Compute-Optimal Training Beyond Fixed Training Durations (Hagele et al., 2024), and V-JEPA 2
  (Assran et al., 2025).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from cleanjepa.configs.schema import OptimConfig


def _warmup_lr(step: int, warmup_steps: int, base_lr: float, warmup_start_lr: float) -> float:
    frac = (step + 1) / warmup_steps
    return warmup_start_lr + (base_lr - warmup_start_lr) * frac


def cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    min_lr: float = 0.0,
    warmup_steps: int = 0,
    warmup_start_lr: float = 0.0,
) -> float:
    """Linear warmup followed by cosine decay from `base_lr` down to `min_lr`.

    Args:
        step: 0-based update step.
        total_steps: Total number of training updates.
        base_lr: Peak learning rate reached at the end of warmup.
        min_lr: Terminal learning rate floor.
        warmup_steps: Number of linear warmup updates (0 disables warmup).
        warmup_start_lr: Starting LR before the first warmup increment (default 0.0, so step 0
            uses `base_lr / warmup_steps`).

    Returns:
        Scalar learning rate for `step`.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if warmup_steps > 0 and step < warmup_steps:
        return _warmup_lr(step, warmup_steps, base_lr, warmup_start_lr)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def constant_lr(
    step: int,
    base_lr: float,
    *,
    warmup_steps: int = 0,
    warmup_start_lr: float = 0.0,
) -> float:
    """Linear warmup followed by constant `base_lr`."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if warmup_steps > 0 and step < warmup_steps:
        return _warmup_lr(step, warmup_steps, base_lr, warmup_start_lr)
    return base_lr


def wsd_lr(
    step: int,
    *,
    base_lr: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr: float = 0.0,
    warmup_start_lr: float = 0.0,
    decay_type: str = "cosine",
) -> float:
    """Warmup-Stable-Decay (WSD) learning-rate schedule supporting stage-2 cooldown resume.

    Phases (0-based `step`):
      1. **Warmup** (`0 <= step < warmup_steps`): linear ramp from `warmup_start_lr` to `base_lr`,
         reaching exact `base_lr` at `step == warmup_steps - 1`.
      2. **Stable** (`warmup_steps <= step < warmup_steps + stable_steps`): constant `base_lr`.
      3. **Decay / Cooldown** (`step >= warmup_steps + stable_steps`):
         - If `decay_steps == 0` (stage-1 plateau run before cooldown), stays at `base_lr`.
         - Otherwise decays over `decay_steps` updates with
           ``progress = min(1.0, (step - warmup_steps - stable_steps + 1) / decay_steps)``,
           reaching exact `min_lr` on the final update
           `step == warmup_steps + stable_steps + decay_steps - 1`.

    Args:
        step: 0-based global update step (preserved across stage-2 cooldown resume).
        base_lr: Plateau learning rate.
        warmup_steps: Number of warmup updates (>= 0).
        stable_steps: Number of constant-LR plateau updates (>= 0).
        decay_steps: Number of cooldown updates (>= 0; 0 keeps the plateau for stage-1 runs).
        min_lr: Final learning rate at the end of cooldown.
        warmup_start_lr: Starting LR before the first warmup increment.
        decay_type: Decay curve shape: `"cosine"`, `"linear"`, or `"sqrt"` (`1 - sqrt(progress)`).

    Returns:
        Scalar learning rate for `step`.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if warmup_steps < 0 or stable_steps < 0 or decay_steps < 0:
        raise ValueError(
            f"warmup_steps ({warmup_steps}), stable_steps ({stable_steps}), and "
            f"decay_steps ({decay_steps}) must be >= 0"
        )
    if decay_type not in ("cosine", "linear", "sqrt"):
        raise ValueError(
            f"Unknown decay_type={decay_type!r}; expected 'cosine', 'linear', or 'sqrt'."
        )

    if warmup_steps > 0 and step < warmup_steps:
        return _warmup_lr(step, warmup_steps, base_lr, warmup_start_lr)

    decay_start = warmup_steps + stable_steps
    if step < decay_start or decay_steps == 0:
        return base_lr

    progress = min(max((step - decay_start + 1) / decay_steps, 0.0), 1.0)
    if decay_type == "cosine":
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    if decay_type == "linear":
        return base_lr + (min_lr - base_lr) * progress
    # "sqrt": 1 - sqrt(progress) cooldown curve from Hagele et al. (2024).
    return min_lr + (base_lr - min_lr) * (1.0 - math.sqrt(progress))


def cosine_weight_decay(
    step: int,
    total_steps: int,
    start_wd: float,
    end_wd: float,
) -> float:
    """Cosine-scheduled weight decay from `start_wd` to `end_wd` over `total_steps`."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if start_wd == end_wd:
        return start_wd
    progress = min(max((step + 1) / max(1, total_steps), 0.0), 1.0)
    return end_wd + 0.5 * (start_wd - end_wd) * (1.0 + math.cos(math.pi * progress))


def linear_ema_momentum(
    step: int,
    total_steps: int,
    start: float = 0.996,
    end: float = 1.0,
) -> float:
    """Linear EMA target-encoder momentum schedule from `start` to `end` over `total_steps`."""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    progress = min(max(step / max(1, total_steps), 0.0), 1.0)
    return start + (end - start) * progress


def linear_warmup_weight(
    step: int,
    warmup_steps: int,
    target_weight: float,
    start_weight: float = 0.0,
) -> float:
    """Linear warmup of a loss weight (e.g. a SIGReg / RDMReg / VICReg term) to `target_weight`.

    Returns `start_weight` at `step == 0`, rises linearly, and holds `target_weight` for every
    `step >= warmup_steps`. `warmup_steps == 0` returns `target_weight` from the first step.

    Args:
        step: 0-based update step.
        warmup_steps: Number of warmup updates (>= 0).
        target_weight: Weight reached at `step == warmup_steps`.
        start_weight: Weight at `step == 0` (default 0.0).

    Returns:
        Scalar loss weight for `step`.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if step >= warmup_steps:
        return target_weight
    return start_weight + (target_weight - start_weight) * (step / warmup_steps)

def _extract_schedule_dict(cfg: OptimConfig | Mapping[str, object]) -> dict[str, Any]:
    if isinstance(cfg, OptimConfig):
        return {
            "schedule": cfg.schedule,
            "lr": cfg.lr,
            "min_lr": cfg.min_lr,
            "warmup_epochs": cfg.warmup_epochs,
        }
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError(f"Expected OptimConfig or Mapping, got {type(cfg).__name__}")


def build_lr_schedule(
    cfg: OptimConfig | Mapping[str, object],
    total_steps: int,
    *,
    steps_per_epoch: int | None = None,
    warmup_steps: int | None = None,
    stable_steps: int | None = None,
    decay_steps: int | None = None,
    decay_frac: float = 0.2,
    decay_type: str = "cosine",
) -> Callable[[int], float]:
    """Build a `step -> lr` callable from an `OptimConfig` or mapping.

    Supports `schedule` in `("cosine", "wsd", "constant")`.

    For `"wsd"`:
      - `warmup_steps` resolves from explicit arg -> `cfg["warmup_steps"]` ->
        `cfg["warmup_epochs"] * steps_per_epoch` -> `0`.
      - `decay_steps` resolves from explicit arg -> `cfg["decay_steps"]` ->
        `cfg["cooldown_epochs"] * steps_per_epoch` -> `round(decay_frac * total_steps)`.
      - `stable_steps` resolves from explicit arg -> `cfg["stable_steps"]` ->
        `max(0, total_steps - warmup_steps - decay_steps)`.

    Args:
        cfg: `OptimConfig` dataclass or plain mapping.
        total_steps: Total number of optimization steps across the run.
        steps_per_epoch: Steps per epoch used to convert `warmup_epochs` / `cooldown_epochs`.
        warmup_steps: Optional explicit warmup step count overriding `cfg`.
        stable_steps: Optional explicit WSD stable-plateau step count overriding `cfg`.
        decay_steps: Optional explicit WSD cooldown step count overriding `cfg`.
        decay_frac: Default fraction of `total_steps` allocated to WSD decay when neither
            `decay_steps` nor `cooldown_epochs` is specified (default 0.2).
        decay_type: WSD decay shape (`"cosine"`, `"linear"`, or `"sqrt"`).

    Returns:
        Pure function mapping a 0-based integer `step` to its learning rate.
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    raw = _extract_schedule_dict(cfg)
    schedule = str(raw.get("schedule", "cosine")).lower()
    base_lr = float(raw.get("lr", 1e-3))
    min_lr = float(raw.get("min_lr", 0.0))
    warmup_start_lr = float(raw.get("warmup_start_lr", 0.0))

    if warmup_steps is not None:
        w_steps = int(warmup_steps)
    elif raw.get("warmup_steps") is not None:
        w_steps = int(raw["warmup_steps"])
    elif steps_per_epoch is not None and raw.get("warmup_epochs") is not None:
        w_steps = max(0, int(raw["warmup_epochs"]) * int(steps_per_epoch))
    else:
        w_steps = 0

    if schedule == "cosine":
        return lambda step: cosine_lr(
            step,
            total_steps,
            base_lr,
            min_lr=min_lr,
            warmup_steps=w_steps,
            warmup_start_lr=warmup_start_lr,
        )

    if schedule == "constant":
        return lambda step: constant_lr(
            step,
            base_lr,
            warmup_steps=w_steps,
            warmup_start_lr=warmup_start_lr,
        )

    if schedule == "wsd":
        d_type = str(raw.get("decay_type", decay_type))
        if d_type not in ("cosine", "linear", "sqrt"):
            raise ValueError(
                f"Unknown decay_type={d_type!r}; expected 'cosine', 'linear', or 'sqrt'."
            )
        if decay_steps is not None:
            d_steps = int(decay_steps)
        elif raw.get("decay_steps") is not None:
            d_steps = int(raw["decay_steps"])
        elif steps_per_epoch is not None and raw.get("cooldown_epochs") is not None:
            d_steps = max(0, int(raw["cooldown_epochs"]) * int(steps_per_epoch))
        else:
            eff_frac = float(raw.get("decay_frac", decay_frac))
            if not 0.0 <= eff_frac <= 1.0:
                raise ValueError(f"decay_frac must be in [0, 1], got {eff_frac}")
            d_steps = int(round(eff_frac * total_steps))

        if stable_steps is not None:
            s_steps = int(stable_steps)
        elif raw.get("stable_steps") is not None:
            s_steps = int(raw["stable_steps"])
        else:
            s_steps = max(0, total_steps - w_steps - d_steps)

        return lambda step: wsd_lr(
            step,
            base_lr=base_lr,
            warmup_steps=w_steps,
            stable_steps=s_steps,
            decay_steps=d_steps,
            min_lr=min_lr,
            warmup_start_lr=warmup_start_lr,
            decay_type=d_type,
        )

    raise ValueError(
        f"Unknown schedule {schedule!r}; expected 'cosine', 'wsd', or 'constant'."
    )
