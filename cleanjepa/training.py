"""Plain helper functions for training recipes: resume checks, run directories, seeding, schedules.

These are the pieces every training recipe repeats around its loop. They are free functions, not a
trainer: each recipe still writes its own loop (`loss.backward()`, `optimizer.step()`), checkpoint
dict, and validation, and calls these where it needs them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import torch

NOT_RECORDED = "<not recorded>"


def resume_mismatches(
    saved: Mapping[str, object],
    current: Mapping[str, object],
    free: Iterable[str] = (),
    legacy: Mapping[str, object] | None = None,
    scoped: Mapping[str, str] | None = None,
    scope: str | None = None,
) -> list[tuple[str, object, object]]:
    """Settings whose resumed value differs from the checkpoint's.

    Most of these mismatches would not crash: the optimizer state silently overrides a new learning
    rate, and a new epoch count reshapes an LR schedule that is already in progress. So a resume
    must compare every setting that defines the experiment.

    Args:
        saved: Arguments stored in the checkpoint (e.g. `ckpt["args"]`).
        current: Arguments of this run (e.g. `vars(args)`).
        free: Keys that may change on resume because they do not change the experiment (paths,
            worker counts, logging).
        legacy: Values that checkpoints saved before a key existed were trained with. A key missing
            from `saved` and from `legacy` compares as `NOT_RECORDED`.
        scoped: Keys that only matter for one variant, mapped to that variant (e.g.
            `{"rdm_p": "rdmreg"}`). They are compared only when the variant equals `scope`.
        scope: The variant of this run (e.g. `args.reg`).

    Returns:
        `(key, saved_value, current_value)` for each mismatch, in the order of `current`.
    """
    free, legacy, scoped = set(free), legacy or {}, scoped or {}
    mismatches = []
    for key, value in current.items():
        if key in free or scoped.get(key, scope) != scope:
            continue
        old = saved.get(key, legacy.get(key, NOT_RECORDED))
        if old != value:
            mismatches.append((key, old, value))
    return mismatches


def prepare_save_dir(save_dir: Path, resume: str | None, global_step: int) -> None:
    """Keep each run's outputs separate, and drop metric rows that a resumed run will log again.

    Resuming from a checkpoint inside `save_dir` truncates `metrics.jsonl` to rows with
    `step <= global_step`; any other run refuses a directory that already holds metrics or
    `epoch_*.pt` checkpoints.

    Args:
        save_dir: Run directory.
        resume: Checkpoint path this run resumes from, or None.
        global_step: Optimizer steps already taken by the resumed checkpoint.

    Raises:
        SystemExit: `save_dir` already contains another run.
    """
    metrics = save_dir / "metrics.jsonl"
    if resume is not None and Path(resume).resolve().parent == save_dir.resolve():
        if metrics.exists():
            rows = [line for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept = [line for line in rows if json.loads(line)["step"] <= global_step]
            metrics.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    elif metrics.exists() or any(save_dir.glob("epoch_*.pt")):
        raise SystemExit(f"--save-dir {save_dir} already contains another run. Use a new directory.")


def prune_epoch_checkpoints(save_dir: Path, keep_last: int) -> list[Path]:
    """Delete older `epoch_*.pt` checkpoints, keeping the newest `keep_last`.

    Only files named `epoch_<number>.pt` are considered, sorted by their number (not
    lexicographically, so 9 comes before 10). `keep_last <= 0` keeps every epoch, the current
    behavior. Returns the removed paths.
    """
    if keep_last <= 0:
        return []

    def number(path: Path) -> int | None:
        try:
            return int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            return None

    # Drop unnumbered names (e.g. epoch_best.pt) before sorting: None does not compare with int.
    numbered = [(n, path) for path in save_dir.glob("epoch_*.pt") if (n := number(path)) is not None]
    checkpoints = [path for _, path in sorted(numbered, key=lambda item: item[0])]
    removed = []
    for path in checkpoints[:-keep_last]:
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed


def append_jsonl(path: Path, record: Mapping[str, object]) -> None:
    """Append one JSON record as a line to `path`, creating its directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def seed_epoch(seed: int, epoch: int, *generators: torch.Generator) -> int:
    """Seed the global RNG and `generators` for one epoch, and return the epoch seed.

    Seeding each epoch from `(seed, epoch)` makes a resumed run repeat the same shuffling, dropout,
    and random projections as an uninterrupted one. The large stride keeps the epoch seeds of nearby
    run seeds apart.

    Args:
        seed: Run seed.
        epoch: Epoch number.
        *generators: Extra generators to reseed (e.g. a sampler's shuffle generator).

    Returns:
        The epoch seed `seed * 100_003 + epoch` (e.g. for `DistributedSampler.set_epoch`).
    """
    epoch_seed = seed * 100_003 + epoch
    torch.manual_seed(epoch_seed)
    for generator in generators:
        generator.manual_seed(epoch_seed)
    return epoch_seed


def warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """LR multiplier for `LambdaLR`: linear warmup to 1, then cosine decay to 0.

    Args:
        total_steps: Steps in the whole run.
        warmup_steps: Warmup steps (at least 1); step `s < warmup_steps` uses `(s + 1) / warmup_steps`.

    Returns:
        Function from the step index to the LR multiplier.
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def resolve_amp(amp: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Map an `--amp` choice to `(use_amp, amp_dtype, use_grad_scaler)` for `device`.

    Args:
        amp: "none", "bf16", or "fp16". fp16 needs CUDA (for GradScaler) and falls back to bf16
            elsewhere, with a printed note.
        device: Training device.

    Returns:
        Whether autocast is enabled, its dtype, and whether a GradScaler is needed.

    Raises:
        ValueError: `amp` is not one of "none", "bf16", "fp16". An unknown value must not silently
            change the training numerics, so it is refused like an unknown checkpoint format.
    """
    if amp == "none":
        # The dtype is unused while autocast is disabled, but PyTorch 2.1 rejects anything other than
        # bfloat16 for CPU autocast even then.
        return False, torch.bfloat16, False
    if amp == "bf16":
        return True, torch.bfloat16, False
    if amp == "fp16":
        if device.type != "cuda":
            print(f"[CleanJepa] --amp fp16 is only supported on CUDA; falling back to bf16 on {device.type}.")
            return True, torch.bfloat16, False
        return True, torch.float16, True
    raise ValueError(f"Unsupported --amp {amp!r}; expected one of 'none', 'bf16', 'fp16'.")
