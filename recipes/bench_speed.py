"""Measure world-model training-step or planner-call speed with a fixed, documented protocol.

Training mode (`--mode train`, the default): build the model from the flags below, feed fixed random
tensors (no data loading, so this measures the model and optimizer only), run --warmup untimed steps
(which also absorbs torch.compile), then time --steps steps, each bracketed by CUDA synchronization.

Planning mode (`--mode plan`): build the model and one planner (`cem`, `mppi`, or `grad`) with the
same flags, give it fixed random frames and a goal, warm up, then time --steps synchronized
`plan()` calls. `--amp bf16` measures the planner's bf16 rollout, and the result records the setting.

Both modes report the median and the 10th and 90th percentiles in milliseconds and peak GPU memory,
together with the run provenance. Results are only comparable on the same GPU with the same
software versions.

Examples:
  python recipes/bench_speed.py --amp fp16 --compile default --out bench_lewm.json
  python recipes/bench_speed.py --mode plan --planner cem --amp bf16 --img-size 16 --patch-size 4 \\
      --embed-dim 64 --enc-depth 4 --enc-heads 4 --pred-depth 2 --batch-size 8 \\
      --history-size 3 --horizon 3 --num-samples 300 --plan-iters 30 --out bench_plan.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cleanjepa import (
    JEPAWorldModel,
    SIGReg,
    ViTEncoder,
    build_planner,
    enable_fast_math,
    make_adamw,
    maybe_compile,
    run_metadata,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark world-model training steps or one planner call.")
    p.add_argument("--mode", choices=["train", "plan"], default="train", help="What to time (default: train).")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=16)
    p.add_argument("--pred-dim-head", type=int, default=64)
    p.add_argument("--pred-mlp-dim", type=int, default=2048)
    p.add_argument("--projector-hidden-dim", type=int, default=2048)
    p.add_argument("--rep", choices=["cls", "patches"], default="cls")
    p.add_argument("--batch-size", type=int, default=32, help="Training trajectories, or tasks in planning.")
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--action-dim", type=int, default=10)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=30, help="Timed steps or planner calls.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem", help="plan mode only.")
    p.add_argument("--horizon", type=int, default=5, help="plan mode: planned action steps.")
    p.add_argument("--num-samples", type=int, default=300, help="plan mode: CEM/MPPI candidates per iteration.")
    p.add_argument("--plan-iters", type=int, default=30, help="plan mode: planner optimization iterations.")
    p.add_argument("--max-batch", type=int, default=None, help="plan mode: candidate rollouts at once.")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    if args.mode == "plan" and args.amp == "fp16":
        raise SystemExit("--mode plan supports --amp none or bf16; fp16 is a training-only option here.")
    torch.manual_seed(0)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    if args.amp == "fp16" and not cuda:
        raise SystemExit("--amp fp16 needs CUDA.")
    # "none" disables autocast; its placeholder dtype is bfloat16 because PyTorch 2.1 rejects any other
    # CPU autocast dtype even when autocast is disabled.
    dtype = {"none": torch.bfloat16, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    encoder = ViTEncoder(args.img_size, args.patch_size, embed_dim=args.embed_dim, depth=args.enc_depth, heads=args.enc_heads)
    model = JEPAWorldModel(
        encoder, args.action_dim, embed_dim=args.embed_dim, history_size=args.history_size,
        representation=args.rep, predictor_depth=args.pred_depth, predictor_heads=args.pred_heads,
        predictor_dim_head=args.pred_dim_head, predictor_mlp_dim=args.pred_mlp_dim,
        projector_hidden_dim=args.projector_hidden_dim,
    ).to(device)  # fmt: skip
    model.encoder = maybe_compile(model.encoder, args.compile)
    model.predictor = maybe_compile(model.predictor, args.compile)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def measure(fn) -> list[float]:
        for _ in range(args.warmup):
            fn()
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.steps):
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        return times

    if args.mode == "train":
        sigreg = SIGReg().to(device)
        optimizer = make_adamw(model.parameters(), lr=5e-5, weight_decay=1e-3, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16") if cuda else None

        T = args.history_size + 1
        pixels = torch.randn(args.batch_size, T, 3, args.img_size, args.img_size, device=device)
        actions = torch.randn(args.batch_size, T, args.action_dim, device=device)

        def train_step() -> None:
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=args.amp != "none"):
                emb = model.encode_pixels(pixels)
                pred = model.predict(emb[:, : args.history_size], model.encode_actions(actions)[:, : args.history_size])
                loss = (pred.float() - emb[:, 1:].float()).pow(2).mean() + 0.09 * sigreg(emb)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        times = measure(train_step)
        times_t = torch.tensor(times)
        result = {
            "mode": "train",
            "config": vars(args),
            "median_ms": round(times_t.median().item(), 2),
            "p10_ms": round(times_t.quantile(0.1).item(), 2),
            "p90_ms": round(times_t.quantile(0.9).item(), 2),
            "trajectories_per_s": round(args.batch_size / (times_t.median().item() / 1000), 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "provenance": run_metadata(),
        }
    else:
        model.eval()
        planner = build_planner(
            args.planner, model, args.horizon, args.num_samples, args.plan_iters, args.max_batch, amp=args.amp
        )
        init_pixels = torch.randn(args.batch_size, args.history_size, 3, args.img_size, args.img_size, device=device)
        goal_pixels = torch.randn(args.batch_size, 1, 3, args.img_size, args.img_size, device=device)

        def plan_step() -> None:
            planner.plan(init_pixels, goal_pixels, args.action_dim)

        times = measure(plan_step)
        times_t = torch.tensor(times)
        result = {
            "mode": "plan",
            "config": vars(args),
            "planner": args.planner,
            "median_ms": round(times_t.median().item(), 2),
            "p10_ms": round(times_t.quantile(0.1).item(), 2),
            "p90_ms": round(times_t.quantile(0.9).item(), 2),
            "plans_per_s": round(1000 / times_t.median().item(), 2),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "provenance": run_metadata(),
        }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
