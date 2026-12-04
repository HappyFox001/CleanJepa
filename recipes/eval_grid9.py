"""Closed-loop planning in the Grid9 worlds (`cleanjepa.worlds.grid9`, levels L0-L5).

Train on a Grid9 dataset from the Hugging Face Hub (downloaded by --data), then plan in the matching world:

  python recipes/train_wm.py --preset lewm --data CleanJepa/grid9-l1-maze/grid_l1.h5 --frameskip 1 --amp bf16 \
      --save-dir runs/grid9_l1
  python recipes/eval_grid9.py --ckpt runs/grid9_l1/epoch_10.pt --level l1 --out runs/grid9_l1/plan.json

Tasks: each start is a uniform start state of the level (`Grid9World.reset`). Its goal is the state
after a 12-move random walk (uniform over the 4 non-stay moves, under the level's own dynamics:
slips, wind, distractors). A task whose goal is less than 4 cells (L1 distance) from its start is
redrawn, start and walk, up to 1000 times; in L3 the goal is about the block, which must move at
least 2 cells, so the accepted starts favor an agent near the block. The goal frame
is the rendered goal state, so in L2 its distractors are wherever they drifted to and in L5 the wind
is the episode's own.

Planning: model predictive control. The planner plans `--horizon` steps from the frame history to the
goal frame, the first planned action is mapped back from normalized actions with the checkpoint's
`action_stats`, clipped to [-1, 1], and turned into a discrete move (`to_discrete`), which runs in
the true world; then it replans, for at most `--budget` steps. The history before the first step is
the start frame repeated `history_size` times with the normalized stay action between copies; later
it records the executed discrete move. A task succeeds when the agent (L3: the block) reaches the
goal cell at any step; the episode then stops.

Metrics: `success_rate`; `random/success_rate`, uniform random moves on the same tasks (the chance
level); `final_l1`, the mean L1 distance to the goal cell when the episode stops; and `plan_ms`, the
mean wall time of one planner call for the whole batch of tasks.

Grid9 has no official evaluation code. The protocol follows LeWM's MPC evaluation (plan towards a
goal frame, execute, replan) on worlds whose dynamics are known exactly. Planners come from
`build_planner` (CEM keeps the best tenth of `--num-samples` for `--n-steps` iterations). Only
`--frameskip 1` checkpoints with 2-D actions are supported: one model step is one move. Results use
the `cleanjepa.result/v1` format.

LeWAM checkpoints (`recipes/train_lewam.py`) plan with `--planner lewam` (`LeWAMPlanner`, LeWAM's
default: `--num-proposals` samples of its own goal-conditioned policy, refined by `--n-steps` Adam
steps through its dynamics), or with `cem` / `mppi` through `LeWAM.rollout`. For `lewam`, the
history frames repeated before the first move are masked as padding, as in LeWAM training, and the
goal horizon is the walk length minus the moves executed (at least 1), the analogue of the official
evaluation's known goal offset; `cem` and `mppi` see the repeated frames as observed.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import torch

from cleanjepa import gpu_normalize_pixels, pick_device, synchronize
from cleanjepa.checkpoint import load_world_model
from cleanjepa.models import LeWAM
from cleanjepa.planners import LeWAMPlanner, build_planner
from cleanjepa.results import make_result, write_result
from cleanjepa.worlds.grid9 import ACTIONS, LEVELS, Grid9World, to_discrete

Policy = Callable[[Grid9World], torch.Tensor]  # Worlds -> (B,) discrete moves.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop planning in the Grid9 worlds.")
    p.add_argument("--level", choices=LEVELS, required=True)
    p.add_argument("--ckpt", type=str, default=None, help="train_wm.py checkpoint; omit to run only the baseline.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad", "lewam"], default="cem",
                   help="lewam: LeWAM's policy-proposal gradient planner (LeWAM checkpoints only).")
    p.add_argument("--num-eval", type=int, default=50, help="Number of start/goal tasks.")
    p.add_argument("--walk", type=int, default=12, help="Random moves from the start to the goal.")
    p.add_argument("--min-dist", type=int, default=None, help="Least goal distance in cells (default: 4, L3: 2).")
    p.add_argument("--horizon", type=int, default=8, help="Planning horizon.")
    p.add_argument("--budget", type=int, default=25, help="Executed steps per task.")
    p.add_argument("--num-samples", type=int, default=200, help="CEM/MPPI candidates per iteration.")
    p.add_argument("--n-steps", type=int, default=5, help="Planner iterations per replanning step.")
    p.add_argument("--max-batch", type=int, default=None, help="Candidate rollouts at once (bounds memory).")
    p.add_argument("--num-proposals", type=int, default=32, help="lewam: policy samples per replanning step.")
    p.add_argument("--grad-tr", type=float, default=0.0, help="lewam: trust-region weight to the policy sample.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    if args.min_dist is None:
        args.min_dist = 2 if args.level == "l3" else 4
    return args


def sample_tasks(
    level: str, n: int, walk: int, min_dist: int, generator: torch.Generator, tries: int = 1000
) -> tuple[Grid9World, Grid9World]:
    """Start and goal worlds, B = n each; the goal's `target()` is at least `min_dist` cells (L1)
    from the start's, unless `tries` draws all fell short (then the last draw is kept)."""
    start = Grid9World(level, n, generator)
    goal = start.clone()
    todo = torch.ones(n, dtype=torch.bool)
    for attempt in range(tries):
        drawn = Grid9World(level, n, generator).reset()
        walked = drawn.clone()
        for _ in range(walk):
            walked.step(torch.randint(1, 5, (n,), generator=generator))
        far = (walked.target() - drawn.target()).abs().sum(dim=1) >= min_dist
        take = todo & (far | (attempt == tries - 1))
        start.assign(take, drawn)
        goal.assign(take, walked)
        todo &= ~take
        if not todo.any():
            break
    return start, goal


@torch.no_grad()
def run_tasks(policy: Policy, world: Grid9World, goal: torch.Tensor, budget: int) -> dict[str, torch.Tensor]:
    """Execute `policy` in `world` (changed in place) until each target reaches its goal cell.

    Args:
        goal: (B, 2) goal cells of `world.target()`.

    Returns:
        success (B,) bool, final_l1 (B,) cell distance when the task stopped, steps (B,) executed.
    """
    done = (world.target() == goal).all(dim=1)
    steps = torch.zeros(world.batch_size, dtype=torch.long)
    for _ in range(budget):
        if done.all():
            break
        world.step(policy(world), active=~done)
        steps += (~done).long()
        done |= (world.target() == goal).all(dim=1)
    return {"success": done, "final_l1": (world.target() - goal).abs().sum(dim=1).float(), "steps": steps}


class PlannerPolicy:
    """MPC with a world model: plan from the frame history to the goal frame, return the first move.

    Args:
        model: Trained JEPAWorldModel.
        planner: CEMSolver, MPPISolver, or GradientPlanner built on `model`.
        goal_frames: (B, 3, 72, 72) uint8 goal frames.
        act_mean, act_std: (2,) training action statistics (planners work in normalized actions).
        img_size: The model's input size; frames are resized to it.
        goal_steps: Moves from the start to the goal; a `LeWAMPlanner` gets the steps left and the
            history padding (None: neither).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        planner: object,
        goal_frames: torch.Tensor,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        img_size: int,
        goal_steps: int | None = None,
    ):
        self.model, self.planner = model, planner
        self.goal_steps = goal_steps
        self.moves = 0  # Moves executed so far.
        self.device = next(model.parameters()).device
        self.mean, self.std = act_mean.to(self.device), act_std.to(self.device)
        self.img_size = img_size
        self.goal_px = self._frames(goal_frames)  # (B, 1, 3, H, W)
        self.frames: torch.Tensor | None = None  # (B, history, 3, H, W)
        self.past: torch.Tensor | None = None  # (B, history - 1, 2) normalized actions between frames
        self.last: torch.Tensor | None = None  # (B, 2) normalized move that led to the newest frame
        self.plan_seconds: list[float] = []  # Wall time of each planner call.

    def _frames(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 3, 72, 72) uint8 -> (B, 1, 3, H, W) normalized model inputs."""
        return gpu_normalize_pixels(frames.to(self.device)[:, None], img_size=self.img_size)

    def _normalize(self, moves: torch.Tensor) -> torch.Tensor:
        """(B,) discrete moves -> (B, 2) normalized `(d_row, d_col)` actions, as in the datasets."""
        return (ACTIONS[moves].float().to(self.device) - self.mean) / self.std

    def __call__(self, world: Grid9World) -> torch.Tensor:
        frame = self._frames(world.render())
        H, B = self.model.history_size, world.batch_size
        if self.frames is None:
            stay = self._normalize(torch.zeros(B, dtype=torch.long))
            self.frames = frame.expand(-1, H, -1, -1, -1).contiguous()
            self.past = stay[:, None].expand(B, max(H - 1, 0), 2).contiguous()
        else:
            self.frames = torch.cat([self.frames[:, 1:], frame], dim=1)
            if H > 1:
                self.past = torch.cat([self.past[:, 1:], self.last[:, None]], dim=1)
        extra = {}
        if isinstance(self.planner, LeWAMPlanner):
            # Frames before the first move are copies of the start frame: padding, as in LeWAM training.
            real = min(self.moves + 1, H)
            extra["history_pad"] = (torch.arange(H, device=self.device) < H - real).expand(B, H)
            if self.goal_steps is not None:
                extra["steps_to_goal"] = torch.full((B,), float(max(self.goal_steps - self.moves, 1)), device=self.device)
        synchronize(self.device)
        t0 = time.perf_counter()
        plan = self.planner.plan(self.frames, self.goal_px, action_dim=2, past_actions=self.past, **extra)  # (B, T, 2)
        synchronize(self.device)
        self.plan_seconds.append(time.perf_counter() - t0)
        moves = to_discrete((plan[:, 0] * self.std + self.mean).clamp(-1.0, 1.0)).cpu()
        self.last = self._normalize(moves)  # The history records the move that was executed.
        self.moves += 1
        return moves


def main() -> None:
    args = parse_args()
    gen = torch.Generator().manual_seed(args.seed)
    start, goal = sample_tasks(args.level, args.num_eval, args.walk, args.min_dist, gen)
    goal_cell, goal_frames = goal.target().clone(), goal.render()

    def run(policy: Policy, seed: int) -> dict[str, torch.Tensor]:
        world = start.clone()
        world.gen = torch.Generator().manual_seed(seed)  # Same dynamics draws for every policy.
        return run_tasks(policy, world, goal_cell, args.budget)

    random_gen = torch.Generator().manual_seed(args.seed + 2)
    chance = run(lambda w: torch.randint(0, 5, (w.batch_size,), generator=random_gen), args.seed + 1)
    metrics = {"random/success_rate": chance["success"].float().mean().item()}

    config: dict[str, object] = {k: getattr(args, k) for k in (
        "level", "ckpt", "planner", "num_eval", "walk", "min_dist", "horizon", "budget", "num_samples", "n_steps",
        "seed",
    )}  # fmt: skip
    if args.planner == "lewam":
        config.update(num_proposals=args.num_proposals, grad_tr=args.grad_tr)
    device = None  # Without --ckpt only the random baseline runs, on the default device.
    if args.ckpt is None:
        config["planner"] = None
    else:
        device = pick_device(args.device)
        torch.manual_seed(args.seed)
        model, cfg, action_stats = load_world_model(args.ckpt, device)
        lewam = isinstance(model, LeWAM)
        action_dim = model.frameskip * model.action_raw_dim if lewam else model.action_encoder.net[0].in_features
        if action_stats is None:
            raise SystemExit("The checkpoint has no action_stats; train it on a Grid9 HDF5 dataset.")
        if cfg.get("frameskip") != 1 or action_dim != 2:
            raise SystemExit(f"Need a --frameskip 1 checkpoint with 2-D actions, got frameskip={cfg.get('frameskip')} "
                             f"and action_dim={action_dim}.")  # fmt: skip
        if args.planner == "lewam" and not lewam:
            raise SystemExit("--planner lewam needs a train_lewam.py checkpoint.")
        if args.planner == "grad" and lewam:
            raise SystemExit("--planner grad differentiates JEPAWorldModel.predict; use lewam, cem, or mppi for LeWAM.")
        if args.planner == "lewam":
            flow_rng = torch.Generator(device=device).manual_seed(args.seed)
            planner = LeWAMPlanner(model, horizon=args.horizon, num_proposals=args.num_proposals, grad_steps=args.n_steps,
                                   trust_region=args.grad_tr, h_max=cfg["h_max"], generator=flow_rng)  # fmt: skip
        else:
            planner = build_planner(args.planner, model, args.horizon, args.num_samples, args.n_steps, args.max_batch)
        policy = PlannerPolicy(model, planner, goal_frames, action_stats["mean"], action_stats["std"], cfg["img_size"],
                               goal_steps=args.walk)  # fmt: skip
        out = run(policy, args.seed + 1)
        metrics["success_rate"] = out["success"].float().mean().item()
        metrics["final_l1"] = out["final_l1"].mean().item()
        metrics["plan_ms"] = 1000 * sum(policy.plan_seconds) / len(policy.plan_seconds)
        config["model"] = {k: cfg.get(k) for k in (
            "arch", "preset", "encoder", "rep", "head", "reg", "embed_dim", "history_size", "img_size", "patch_size",
            "epochs", "seed",
        )}  # fmt: skip
        config["train_data"] = cfg.get("data")
        config["device"] = device.type  # plan_ms depends on it.

    result = make_result("plan_grid9", metrics, config, data={"world": f"cleanjepa.grid9.{args.level}"}, device=device)
    for k, v in metrics.items():
        print(f"{k:28s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
