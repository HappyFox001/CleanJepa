"""One command for the toy-world reference table: data, training, probes, planning, and a summary.

For every method preset and seed this runs three plain recipe commands, each writing its own output:
  1. `train_wm.py --preset toy,<method> --seed <seed>` on one shared toy dataset (`toy_data.py`).
  2. `probe_wm.py --targets pos`: state probe, prediction probe, and surprise AUC on the checkpoint's
     held-out episodes, written as a `cleanjepa.result/v1` file.
  3. `eval_toy.py`: closed-loop planning success, the random-action chance level, and planning
     latency in the exact toy dynamics, also `cleanjepa.result/v1`.
Then `summarize_results.py` prints one table per evaluation, grouped by preset, with mean and 95%
confidence interval across seeds.

Every stage is an ordinary command (`--dry-run` prints them all), so any cell of the table can be
re-run alone. A stage whose output already exists is skipped, so an interrupted benchmark resumes
where it stopped; a training run resumes from its newest checkpoint. Once a run finishes training,
its checkpoints before the final one are deleted (`--keep-checkpoints` keeps all). Runs execute in
parallel, `--jobs-per-gpu` at a time on each GPU in `--gpus`.

The dataset seed is fixed (`--data-seed`) so all methods and training seeds see the same data; the
training seed also sets the probe and planning seeds. This protocol is CleanJepa's own: the toy world
has no official counterpart.

Example:
  python recipes/toy_benchmark.py --out runs/toy_bench --methods lewm,lpwm,vicreg,dino-wm --seeds 0,1,2 --gpus 0,1
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

RECIPES = Path(__file__).resolve().parent
PROBE_METRICS = "probe_r2_mean,pred_probe_r2_mean,surprise_auc"
PLAN_METRICS = "success_rate,random/success_rate,plan_ms"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train, probe, and plan every method on the toy world.")
    p.add_argument("--out", type=str, required=True, help="Directory for data, runs, results, and tables.")
    p.add_argument("--methods", type=str, default="lewm,lpwm,vicreg", help="Comma-separated train_wm.py presets.")
    p.add_argument("--seeds", type=str, default="0", help="Comma-separated training seeds.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--episodes", type=int, default=2000, help="Toy episodes generated for the shared dataset.")
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--num-eval", type=int, default=100, help="Planning tasks per run.")
    p.add_argument("--gpus", type=str, default="", help="Comma-separated GPU ids; empty runs on the default device.")
    p.add_argument("--jobs-per-gpu", type=int, default=1)
    p.add_argument("--train-args", type=str, default="", help="Extra train_wm.py flags, e.g. '--amp bf16'.")
    p.add_argument("--probe-args", type=str, default="", help="Extra probe_wm.py flags.")
    p.add_argument("--plan-args", type=str, default="", help="Extra eval_toy.py flags.")
    p.add_argument("--keep-checkpoints", action="store_true", help="Keep every epoch's checkpoint, not just the last.")
    p.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    return p.parse_args(argv)


def split(names: str) -> list[str]:
    return [n.strip() for n in names.split(",") if n.strip()]


def data_command(args: argparse.Namespace, data: Path) -> list[str]:
    return [sys.executable, str(RECIPES / "toy_data.py"), "--out", str(data), "--episodes", str(args.episodes),
            "--seed", str(args.data_seed), "--no-card"]  # fmt: skip


def run_commands(args: argparse.Namespace, data: Path, method: str, seed: int) -> list[tuple[Path, list[str]]]:
    """The (output, command) stages of one method and seed, in the order they must run."""
    out = Path(args.out)
    run_dir = out / "runs" / f"{method}_s{seed}"
    ckpt = run_dir / f"epoch_{args.epochs:02d}.pt"
    probe = out / "results" / f"probe_{method}_s{seed}.json"
    plan = out / "results" / f"plan_{method}_s{seed}.json"
    py = sys.executable
    # An interrupted training run continues from its newest checkpoint (exact resume in train_wm.py).
    partial = sorted(run_dir.glob("epoch_*.pt"), key=checkpoint_epoch)
    resume = ["--resume", str(partial[-1])] if partial and not ckpt.exists() else []
    return [
        (ckpt, [py, str(RECIPES / "train_wm.py"), "--data", str(data), "--preset", f"toy,{method}",
                "--seed", str(seed), "--epochs", str(args.epochs), "--save-dir", str(run_dir), *resume,
                *shlex.split(args.train_args)]),
        (probe, [py, str(RECIPES / "probe_wm.py"), "--ckpt", str(ckpt), "--data", str(data), "--targets", "pos",
                 "--seed", str(seed), "--out", str(probe), *shlex.split(args.probe_args)]),
        (plan, [py, str(RECIPES / "eval_toy.py"), "--ckpt", str(ckpt), "--planner", args.planner,
                "--num-eval", str(args.num_eval), "--seed", str(seed), "--out", str(plan),
                *shlex.split(args.plan_args)]),
    ]  # fmt: skip


def summary_commands(args: argparse.Namespace) -> list[tuple[Path, list[str]]]:
    results = Path(args.out) / "results"
    py, summarize = sys.executable, str(RECIPES / "summarize_results.py")
    return [
        (Path(args.out) / f"table_{kind}.md",
         [py, summarize, str(results / f"{kind}_*.json"), "--group", "config.model.preset", "--metrics", metrics])
        for kind, metrics in (("probe", PROBE_METRICS), ("plan", PLAN_METRICS))
    ]  # fmt: skip


def checkpoint_epoch(path: Path) -> int:
    """The epoch of an `epoch_<n>.pt` checkpoint; by name, `epoch_100.pt` would sort before `epoch_99.pt`."""
    return int(path.stem.rpartition("_")[2])


def prune_checkpoints(final: Path) -> None:
    """Delete the per-epoch checkpoints before `final`; train_wm.py saves one per epoch.

    Later checkpoints are kept: a rerun with a smaller --epochs finds `final` already there and trains
    nothing, so deleting a later checkpoint would throw away training this command did not repeat.
    """
    for ckpt in final.parent.glob("epoch_*.pt"):
        if checkpoint_epoch(ckpt) < checkpoint_epoch(final):
            ckpt.unlink()


def execute(output: Path, cmd: list[str], log: Path, env: dict[str, str] | None = None) -> None:
    """Run one stage unless its output exists; append its output to `log`."""
    if output.exists():
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write("$ " + shlex.join(cmd) + "\n")
        f.flush()
        done = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"Stage failed (exit {done.returncode}); see {log}: {shlex.join(cmd)}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    data = out / "data" / "toy.h5"
    runs = [(m, int(s)) for m in split(args.methods) for s in split(args.seeds)]
    if args.dry_run:
        stages = [(data, data_command(args, data))]
        stages += [stage for m, s in runs for stage in run_commands(args, data, m, s)]
        for _, cmd in stages + summary_commands(args):
            print(shlex.join(cmd))
        return

    execute(data, data_command(args, data), out / "data" / "log.txt")

    # One slot per concurrent job; a job takes a slot, pins its GPU, and gives the slot back.
    slots: Queue[str | None] = Queue()
    for gpu in split(args.gpus) or [None]:
        for _ in range(args.jobs_per_gpu):
            slots.put(gpu)

    def run_one(method: str, seed: int) -> None:
        gpu = slots.get()
        try:
            env = dict(os.environ) if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
            log = out / "runs" / f"{method}_s{seed}" / "log.txt"
            for output, cmd in run_commands(args, data, method, seed):
                execute(output, cmd, log, env)
                if output.suffix == ".pt" and not args.keep_checkpoints:
                    prune_checkpoints(output)
            print(f"done {method} seed={seed}", flush=True)
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
        failures = []
        for (method, seed), future in [((m, s), pool.submit(run_one, m, s)) for m, s in runs]:
            try:
                future.result()
            except RuntimeError as e:
                failures.append(f"{method} seed={seed}: {e}")
    for table, cmd in summary_commands(args):
        done = subprocess.run(cmd, capture_output=True, text=True)
        table.write_text(done.stdout)
        print(f"\n{table.name}\n{done.stdout}{done.stderr}", end="")
    if failures:
        raise SystemExit("Failed runs:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
