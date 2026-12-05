"""Summarize `cleanjepa.result/v1` files across seeds as a Markdown table.

Results are grouped by the given config keys (dotted paths into each file, e.g. `config.model.reg`),
and every metric is reported as mean +/- 95% confidence half-width with the number of seeds n.
A single seed is shown without an interval: one run says nothing about the spread.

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
    args = p.parse_args()

    files = sorted({f for pattern in args.paths for f in (glob.glob(pattern) or [pattern])})
    results = load_results(files)
    if not results:
        raise SystemExit("No cleanjepa.result/v1 files found.")
    if args.pivot_row or args.pivot_col or args.pivot_metric or args.pivot_order:
        if not (args.pivot_row and args.pivot_col and args.pivot_metric):
            p.error("--pivot-row, --pivot-col and --pivot-metric must be given together.")
        cells: dict[tuple[str, str], list[float]] = {}
        seen: set[str] = set()
        rows_seen: set[str] = set()
        for r in results:
            row, col = str(lookup(r, args.pivot_row)), str(lookup(r, args.pivot_col))
            rows_seen.add(row)
            seen.add(col)
            if args.pivot_metric in r["metrics"]:
                cells.setdefault((row, col), []).append(r["metrics"][args.pivot_metric])
        ordered = [c.strip() for c in args.pivot_order.split(",")] if args.pivot_order else []
        columns = [c for c in ordered if c in seen] + sorted(seen - set(ordered))
        print("| " + args.pivot_row + " | " + " | ".join(columns) + " |")
        print("|" + "---|" * (len(columns) + 1))
        for row in sorted(rows_seen):
            texts = [row]
            for col in columns:
                values = cells.get((row, col), [])
                if not values:
                    texts.append("–")
                    continue
                s = summarize(values)
                spread = "" if math.isnan(s["ci95"]) else f" ± {s['ci95']:.2f}"
                texts.append(f"{s['mean']:.2f}{spread}")
            print("| " + " | ".join(texts) + " |")
        return
    keys = [k.strip() for k in args.group.split(",")]
    metrics = args.metrics.split(",") if args.metrics else sorted({m for r in results for m in r["metrics"]})

    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault(tuple(str(lookup(r, k)) for k in keys), []).append(r)

    print("| " + " | ".join(keys + metrics) + " |")
    print("|" + "---|" * (len(keys) + len(metrics)))
    for group, rows in sorted(groups.items()):
        cells = list(group)
        for m in metrics:
            values = [r["metrics"][m] for r in rows if m in r["metrics"]]
            if not values:
                cells.append("–")
                continue
            s = summarize(values)
            spread = "" if math.isnan(s["ci95"]) else f" ± {s['ci95']:.3f}"
            cells.append(f"{s['mean']:.3f}{spread} (n={s['n']})")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
