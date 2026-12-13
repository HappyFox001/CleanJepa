"""A small, uniform format for result files, seed aggregation with confidence intervals, and the
uncertainty that a finite set of tasks leaves in a success rate.

Every result is one JSON object:

    {"schema": "cleanjepa.result/v1", "kind": ..., "metrics": {name: number}, "config": {...},
     "data": {...}, "provenance": {...}}

so different recipes can be compared and summarized with the same tools.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from cleanjepa.provenance import run_metadata

SCHEMA = "cleanjepa.result/v1"

# Two-sided 95% Student-t critical values by degrees of freedom (df >= 30 uses the df = 30 value).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}  # fmt: skip
_Z95 = 1.959964  # Two-sided 95% critical value of the standard normal distribution.


def make_result(
    kind: str,
    metrics: dict[str, float],
    config: dict[str, object],
    data: dict[str, object] | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Wrap metrics with their configuration, dataset description, and run provenance.

    `device` is the device the run used; it is recorded in the provenance (see `run_metadata`).
    """
    bad = [k for k, v in metrics.items() if not isinstance(v, (int, float)) or isinstance(v, bool)]
    if bad:
        raise TypeError(f"Metrics must be plain numbers; convert these first: {bad}")
    return {"schema": SCHEMA, "kind": kind, "metrics": metrics, "config": config, "data": data or {},
            "provenance": run_metadata(device)}  # fmt: skip


def write_result(path: str | Path, result: dict[str, object]) -> None:
    """Serialize a `cleanjepa.result/v1` dictionary to a JSON file, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


def load_results(paths: Sequence[str | Path]) -> list[dict[str, object]]:
    """Read result files, skipping JSON that does not use this schema."""
    results = []
    for path in paths:
        obj = json.loads(Path(path).read_text())
        if isinstance(obj, dict) and obj.get("schema") == SCHEMA:
            results.append(obj)
    return results


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Mean, sample standard deviation, and 95% confidence half-width of the mean across seeds.

    With n = 1 the spread is unknown, so std and ci95 are NaN rather than 0.
    """
    n = len(values)
    if n == 0:
        raise ValueError("No values to summarize")
    mean = sum(values) / n
    if n == 1:
        return {"n": 1, "mean": mean, "std": math.nan, "ci95": math.nan}
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    # Use the nearest tabulated df at or below n - 1, so the interval errs on the wide side.
    t = _T95[max(k for k in _T95 if k <= n - 1)]
    return {"n": n, "mean": mean, "std": std, "ci95": t * std / math.sqrt(n)}


def wilson(successes: int, tasks: int) -> tuple[float, float]:
    """95% Wilson score interval of a success rate, from the number of tasks it was measured on.

    The tasks are a sample, so a rate over them is uncertain for a single model too: 44 of 50 leave
    any true rate from 0.76 to 0.94 open. The tasks count as independent draws.

    Args:
        successes: Tasks solved.
        tasks: Tasks attempted.

    Returns:
        (low, high), within [0, 1]; (0, 1) when there are no tasks.
    """
    if not 0 <= successes <= tasks:
        raise ValueError(f"{successes} successes in {tasks} tasks is not a success rate")
    if tasks == 0:
        return 0.0, 1.0
    z2 = _Z95 * _Z95

    def low(k: int) -> float:
        spread = _Z95 * math.sqrt(k * (tasks - k) / tasks + z2 / 4)
        return max(0.0, (k + z2 / 2 - spread) / (tasks + z2))

    # The upper end mirrors the lower end for the failures, so no and all successes give exactly 0 and 1.
    return low(successes), 1.0 - low(tasks - successes)


def paired_p(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided p-value of McNemar's test that two policies are equally good.

    Only the tasks that exactly one policy solves count: between equally good policies, each of them
    is as likely to be solved by one as by the other. The p-value is the chance of a split at least
    as uneven as the observed one. Pairing the outcomes removes the differences between tasks, which
    a comparison of two success rates leaves in.

    Args:
        a: (B,) whether the first policy solved each task.
        b: (B,) whether the second policy solved the same tasks, in the same order.

    Returns:
        The p-value; 1.0 when no task is solved by exactly one policy.
    """
    pairs = list(zip(a, b, strict=True))
    only_a, only_b = sum(bool(x) and not y for x, y in pairs), sum(bool(y) and not x for x, y in pairs)
    split, fewer = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(split, k) for k in range(fewer + 1)) / 2**split)
