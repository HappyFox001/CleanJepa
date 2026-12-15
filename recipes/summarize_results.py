"""Summarize `cleanjepa.result/v1` files across seeds as a Markdown table.

Results are grouped by the given config keys (dotted paths into each file, e.g. `config.model.reg`),
and every metric is reported as mean +/- 95% confidence half-width with the number of seeds n.
For a single seed, --show-task-ci adds the stored Wilson interval across tasks in brackets.
Grouped tables also show paired p-values against each baseline for single runs.

With `--pivot-row`, `--pivot-col` and `--pivot-metric`, one metric is pivoted into a table with
one row per row-key value and one column per column-key value (in `--pivot-order` when given),
reported as mean +/- 95% confidence half-width to two decimals, without the seed count.

Example:
  python recipes/summarize_results.py results/*.json --group config.model.reg --metrics success_rate,random/success_rate
  python recipes/summarize_results.py results/*.json \
      --pivot-row config.env --pivot-col config.model.preset \
      --pivot-metric success_rate --pivot-order lewm,lpwm
"""

from __future__ import annotations

import argparse
import glob
import math

from cleanjepa.results import load_results, summarize


def lookup(obj: object, dotted: str) -> object:
    for key in dotted.split("."):
        obj = obj.get(key) if isinstance(obj, dict) else None
    return obj


def metric_cell(rows: list[dict], metric: str, show_task_ci: bool, *, pivot: bool) -> str:
    runs = [r for r in rows if metric in r["metrics"]]
    if not runs:
        return "–"
    s = summarize([r["metrics"][metric] for r in runs])
    digits = 2 if pivot else 3
    text = f"{s['mean']:.{digits}f}"
    if not math.isnan(s["ci95"]):
        text += f" ± {s['ci95']:.{digits}f}"
    elif show_task_ci and len(runs) == 1:
        interval = runs[0].get("uncertainty", {}).get("ci95", {}).get(metric)
        if interval:
            low, high = interval
            text += f" [{low:.{digits}f}, {high:.{digits}f}]"
    return text if pivot else f"{text} (n={s['n']})"


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize result files across seeds.")
    p.add_argument("paths", nargs="+", help="Result files or glob patterns.")
    p.add_argument("--group", type=str, default="kind", help="Comma-separated dotted keys to group by.")
    p.add_argument("--metrics", type=str, default=None, help="Comma-separated metrics (default: all).")
    p.add_argument("--pivot-row", type=str, default=None, help="Dotted key for table rows (pivot mode).")
    p.add_argument("--pivot-col", type=str, default=None, help="Dotted key for table columns (pivot mode).")
    p.add_argument(
        "--pivot-metric", type=str, default=None, help="The one metric to pivot (pivot mode)."
    )
    p.add_argument(
        "--pivot-order", type=str, default=None, help="Comma-separated column order (pivot mode)."
    )
    p.add_argument(
        "--show-task-ci", action="store_true",
        help="Show single-run Wilson intervals and, in grouped tables, paired p-values.",
    )
    args = p.parse_args()

    files = sorted({f for pattern in args.paths for f in (glob.glob(pattern) or [pattern])})
    results = load_results(files)
    if not results:
        raise SystemExit("No cleanjepa.result/v1 files found.")
    if args.pivot_row or args.pivot_col or args.pivot_metric or args.pivot_order:
        if not (args.pivot_row and args.pivot_col and args.pivot_metric):
            p.error("--pivot-row, --pivot-col and --pivot-metric must be given together.")
        cells: dict[tuple[str, str], list[dict]] = {}
        seen: set[str] = set()
        rows_seen: set[str] = set()
        for r in results:
            row, col = str(lookup(r, args.pivot_row)), str(lookup(r, args.pivot_col))
            rows_seen.add(row)
            seen.add(col)
            cells.setdefault((row, col), []).append(r)
        ordered = [c.strip() for c in args.pivot_order.split(",")] if args.pivot_order else []
        columns = [c for c in ordered if c in seen] + sorted(seen - set(ordered))
        print("| " + args.pivot_row + " | " + " | ".join(columns) + " |")
        print("|" + "---|" * (len(columns) + 1))
        for row in sorted(rows_seen):
            texts = [row]
            for col in columns:
                runs = cells.get((row, col), [])
                texts.append(metric_cell(runs, args.pivot_metric, args.show_task_ci, pivot=True))
            print("| " + " | ".join(texts) + " |")
        return
    keys = [k.strip() for k in args.group.split(",")]
    metrics = args.metrics.split(",") if args.metrics else sorted({m for r in results for m in r["metrics"]})

    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault(tuple(str(lookup(r, k)) for k in keys), []).append(r)

    paired = {}
    if args.show_task_ci:
        for group, rows in groups.items():
            if len(rows) == 1:
                paired[group] = rows[0].get("uncertainty", {}).get("paired_p", {})
    baselines = sorted({name for values in paired.values() for name in values})
    headers = keys + metrics + [f"p vs {name}" for name in baselines]
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for group, rows in sorted(groups.items()):
        cells = list(group)
        cells.extend(metric_cell(rows, m, args.show_task_ci, pivot=False) for m in metrics)
        for name in baselines:
            value = paired.get(group, {}).get(name)
            cells.append(f"{value:.2g}" if value is not None else "–")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
