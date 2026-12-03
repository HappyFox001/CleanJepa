"""Closed-loop planning in the exact toy square world (`cleanjepa.data.toy`).

Each task pairs a start with a goal that is reachable within `--reach-steps` K actions: the goal is
uniform over the positions within K * step_size of the start on every axis (clipped to [0, 1]^2),
redrawn while it is already within the success threshold. The planner sees only frames: the current
history and the rendered goal frame. Model predictive control plans `--horizon` actions, executes
the first in the true dynamics, and replans, for at most `--budget` steps. A task succeeds when the
square comes within `--threshold` of the goal (Euclidean, in position units) at any step; the episode
then stops, so the final distance is the distance at success or at the end of the budget.

Metrics: `success_rate` of the model's planner; `random/success_rate`, uniform random actions on the
same tasks (the chance level); and `plan_ms`, the mean wall time of one planner call for the whole
batch of tasks (the control-loop latency). Without `--ckpt` only the random baseline runs. Every
goal is reachable: the exact `oracle_action` reaches each within K steps.

Success threshold (default 0.1): a frame determines the position only up to the rendering grid,
half a pixel cell (1/24 at 16x16) per axis, so a planner that matches the goal frame exactly can
still be up to sqrt(2)/24 ~= 0.059 away. 0.1 is just above one pixel cell (1/12 ~= 0.083) and below
one full step (0.15), so stopping one step short fails. Rescale it when changing --size or --step-size.

Planning details:
  - The model plans in normalized actions (train_wm.py normalizes with the dataset's mean and std);
    planned actions are mapped back with the checkpoint's `action_stats` and clipped to [-1, 1] by
    the environment.
  - The history before the first step is the start frame repeated `history_size` times with the
    normalized zero action between copies, which is an exact trajectory of this world (a zero action
    does not move the square).
  - Only `--frameskip 1` checkpoints trained on toy data are supported: one model step is one
    environment step.

This toy task has no official counterpart. The protocol follows LeWM's MPC evaluation (plan towards
a goal frame, execute, replan) on a world whose dynamics are known exactly. Results use the
`cleanjepa.result/v1` format.

Full pipeline (small models suit 16x16 frames):
  python recipes/toy_data.py --out data/toy/toy.h5 --episodes 2000 --seed 0
  python recipes/train_wm.py --data data/toy/toy.h5 --frameskip 1 --history-size 3 \
      --img-size 16 --patch-size 4 --embed-dim 64 --enc-depth 4 --enc-heads 4 \
      --pred-depth 2 --pred-heads 4 --batch-size 128 --lr 3e-4 --epochs 30 --save-dir runs/toy
  python recipes/probe_wm.py --ckpt runs/toy/epoch_30.pt --data data/toy/toy.h5 --targets pos \
      --out runs/toy/probe.json
  python recipes/eval_toy.py --ckpt runs/toy/epoch_30.pt --planner cem --out runs/toy/plan.json
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import torch

from cleanjepa import gpu_normalize_pixels, pick_device, synchronize
from cleanjepa.checkpoint import load_world_model
from cleanjepa.data.toy import IMG_SIZE, STEP_SIZE, render, step
from cleanjepa.planners import build_planner
from cleanjepa.results import make_result, write_result

Policy = Callable[[torch.Tensor], torch.Tensor]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop planning in the toy square world.")
    p.add_argument("--ckpt", type=str, default=None, help="train_wm.py checkpoint; omit to run only the baselines.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--num-eval", type=int, default=100, help="Number of start/goal tasks.")
    p.add_argument("--reach-steps", type=int, default=3, help="K: every goal is reachable within K actions.")
    p.add_argument("--horizon", type=int, default=None, help="Planning horizon (default: --reach-steps).")
    p.add_argument("--budget", type=int, default=None, help="Executed steps per task (default: 2 * --reach-steps).")
    p.add_argument("--threshold", type=float, default=0.1, help="Success distance in position units.")
    p.add_argument("--num-samples", type=int, default=300, help="CEM/MPPI candidates per iteration.")
    p.add_argument("--n-steps", type=int, default=30, help="Planner iterations per replanning step.")
    p.add_argument("--max-batch", type=int, default=None, help="Candidate rollouts at once (bounds memory).")
    p.add_argument("--size", type=int, default=IMG_SIZE, help="Rendered frame size (resized to the model's).")
    p.add_argument("--step-size", type=float, default=STEP_SIZE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    args.horizon = args.reach_steps if args.horizon is None else args.horizon
    args.budget = 2 * args.reach_steps if args.budget is None else args.budget
    return args


def sample_tasks(
    n: int, reach_steps: int, step_size: float, threshold: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Start and goal positions, each (n, 2), with threshold < |goal - start| and
    max_axis |goal - start| <= reach_steps * step_size."""
    if threshold >= reach_steps * step_size:
        raise ValueError(f"threshold={threshold} leaves no goal within {reach_steps} steps of size {step_size}")
    start = torch.rand(n, 2, generator=generator)
    goal = torch.empty_like(start)
    todo = torch.ones(n, dtype=torch.bool)
    while todo.any():
        offset = (torch.rand(int(todo.sum()), 2, generator=generator) * 2 - 1) * reach_steps * step_size
        goal[todo] = (start[todo] + offset).clamp(0.0, 1.0)
        todo = (goal - start).norm(dim=-1) <= threshold
    return start, goal


@torch.no_grad()
def run_tasks(
    policy: Policy, start: torch.Tensor, goal: torch.Tensor, budget: int, threshold: float, step_size: float
) -> dict[str, torch.Tensor]:
    """Execute `policy` (pos (B, 2) -> raw action (B, 2)) in the exact dynamics.

    A task stops at its first step within `threshold` of the goal.

    Returns:
        success (B,) bool, final_dist (B,), and steps (B,) executed until success or the budget.
    """
    pos = start.clone()
    done = (pos - goal).norm(dim=-1) < threshold
    steps = torch.zeros(len(pos), dtype=torch.long)
    for _ in range(budget):
        if done.all():
            break
        action = policy(pos)
        pos = torch.where(done[:, None], pos, step(pos, action.to(pos.device), step_size))
        steps += (~done).long()
        done |= (pos - goal).norm(dim=-1) < threshold
    return {"success": done, "final_dist": (pos - goal).norm(dim=-1), "steps": steps}


class PlannerPolicy:
    """MPC with a world model: plan from the frame history to the goal frame, return the first action.

    Args:
        model: Trained JEPAWorldModel.
        planner: CEMSolver, MPPISolver, or GradientPlanner built on `model`.
        goal: (B, 2) goal positions, rendered once into the goal frame.
        act_mean, act_std: (2,) training action statistics (planners work in normalized actions).
        img_size: The model's input size; rendered frames are resized to it.
        size: Rendered frame size.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        planner: object,
        goal: torch.Tensor,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        img_size: int,
        size: int,
    ):
        self.model, self.planner = model, planner
        self.device = next(model.parameters()).device
        self.mean, self.std = act_mean.to(self.device), act_std.to(self.device)
        self.img_size, self.size = img_size, size
        self.goal_px = self._frames(goal)  # (B, 1, 3, H, W)
        self.frames: torch.Tensor | None = None  # (B, history, 3, H, W)
        self.past: torch.Tensor | None = None  # (B, history - 1, 2) normalized actions between frames
        self.last: torch.Tensor | None = None  # (B, 2) normalized action that led to the newest frame
        self.plan_seconds: list[float] = []  # Wall time of each planner call.

    def _frames(self, pos: torch.Tensor) -> torch.Tensor:
        """(B, 2) positions -> (B, 1, 3, H, W) normalized model inputs."""
        px = render(pos.to(self.device), self.size)[:, None]
        return gpu_normalize_pixels(px, img_size=self.img_size)

    def __call__(self, pos: torch.Tensor) -> torch.Tensor:
        frame = self._frames(pos)
        H = self.model.history_size
        if self.frames is None:
            B = pos.size(0)
            zero = ((torch.zeros(2, device=self.device) - self.mean) / self.std).expand(B, max(H - 1, 0), 2)
            self.frames, self.past = frame.expand(-1, H, -1, -1, -1).contiguous(), zero.contiguous()
        else:
            self.frames = torch.cat([self.frames[:, 1:], frame], dim=1)
            if H > 1:
                self.past = torch.cat([self.past[:, 1:], self.last[:, None]], dim=1)
        synchronize(self.device)
        t0 = time.perf_counter()
        plan = self.planner.plan(self.frames, self.goal_px, action_dim=2, past_actions=self.past)  # (B, horizon, 2)
        synchronize(self.device)
        self.plan_seconds.append(time.perf_counter() - t0)
        raw = (plan[:, 0] * self.std + self.mean).clamp(-1.0, 1.0)
        # The history records the action that was actually executed, i.e. after clipping.
        self.last = (raw - self.mean) / self.std
        return raw.cpu()


def main() -> None:
    args = parse_args()
    gen = torch.Generator().manual_seed(args.seed)
    start, goal = sample_tasks(args.num_eval, args.reach_steps, args.step_size, args.threshold, gen)

    def run(policy: Policy) -> dict[str, torch.Tensor]:
        return run_tasks(policy, start, goal, args.budget, args.threshold, args.step_size)

    random_gen = torch.Generator().manual_seed(args.seed + 1)
    chance = run(lambda pos: torch.rand(pos.shape, generator=random_gen) * 2 - 1)
    metrics = {"random/success_rate": chance["success"].float().mean().item()}

    config: dict[str, object] = {k: getattr(args, k) for k in (
        "ckpt", "planner", "num_eval", "reach_steps", "horizon", "budget", "threshold", "num_samples", "n_steps",
        "seed",
    )}  # fmt: skip
    device = None  # Without --ckpt only the random baseline runs, on the default device.
    if args.ckpt is None:
        config["planner"] = None
    else:
        device = pick_device(args.device)
        torch.manual_seed(args.seed)
        model, cfg, action_stats = load_world_model(args.ckpt, device)
        action_dim = model.action_encoder.net[0].in_features
        if cfg.get("synthetic") or action_stats is None:
            raise SystemExit("The checkpoint has no action_stats; train it on toy HDF5 data (recipes/toy_data.py).")
        if cfg.get("frameskip") != 1 or action_dim != 2:
            raise SystemExit(f"Need a --frameskip 1 checkpoint with 2-D actions, got frameskip={cfg.get('frameskip')} "
                             f"and action_dim={action_dim}.")  # fmt: skip
        planner = build_planner(args.planner, model, args.horizon, args.num_samples, args.n_steps, args.max_batch)
        policy = PlannerPolicy(model, planner, goal, action_stats["mean"], action_stats["std"], cfg["img_size"], args.size)
        metrics["success_rate"] = run(policy)["success"].float().mean().item()
        metrics["plan_ms"] = 1000 * sum(policy.plan_seconds) / len(policy.plan_seconds)
        config["model"] = {k: cfg.get(k) for k in (
            "preset", "encoder", "rep", "head", "reg", "embed_dim", "history_size", "img_size", "patch_size", "epochs",
            "seed",
        )}  # fmt: skip
        config["train_data"] = cfg.get("data")
        config["device"] = device.type  # plan_ms depends on it.

    result = make_result(
        "plan_toy", metrics, config, data={"world": "cleanjepa.toy", "size": args.size, "step_size": args.step_size},
        device=device,
    )
    for k, v in metrics.items():
        print(f"{k:28s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
