"""Closed-loop goal-reaching evaluation of CleanJepa world models with stable-worldmodel (swm).

Follows the protocol of LeWM's `eval.py` (LeJEPA / LeWM, "LeWorldModel"), so a `train_wm.py`
checkpoint gets a success rate comparable in protocol to the paper's planning results:

  1. Start states. Each episode of the HDF5 file has length L = max(step_idx) + 1, and a row is a
     valid start if its goal row, `--goal-offset` steps later, is in the same episode
     (step_idx <= L - goal_offset - 1). With `rng = np.random.default_rng(--seed)`, the starts are
     `valid[rng.choice(len(valid) - 1, size=num_eval, replace=False)]`, sorted. The "- 1" means the
     last valid row is never chosen; it is kept on purpose so the same seed picks the same tasks as
     LeWM (see `select_starts`).
  2. Environments. `swm.World(env_name, num_envs=num_eval, image_shape=(img, img),
     max_episode_steps=2 * eval_budget)` runs all tasks in parallel. `world.evaluate` resets each
     env to the start row's `state` and sets the goal state from the row `goal_offset` steps later
     (the PushT callables `_set_state` / `_set_goal_state`), then steps for `--eval-budget` steps.
     Success is the environment's own termination, not a latent or pixel threshold.
  3. Policy (`PlanningPolicy`, the counterpart of swm's WorldModelPolicy). Each env keeps a buffer
     of raw actions. When it is empty, the planner sees the current frame (history of 1 frame, no
     past actions) and the goal frame, both ImageNet-normalized at the checkpoint's image size,
     plans `--horizon` action blocks in normalized units, keeps the first `--receding-horizon`
     blocks, splits each block into `--action-block` raw actions, maps them back to environment
     units with the checkpoint's `action_stats`, and the env executes one buffered action per step.
     Envs that already terminated get NaN actions, as in the official policy.
  4. Planner. CEM with LeWM's settings (300 samples, 30 iterations, top 30, initial std 1.0) by
     default; `--planner mppi | grad` are CleanJepa extras with no LeWM counterpart.

The checkpoint must match the environment: frameskip == action_block, and the model's action
dimension == raw action dim x action_block (checked before any environment is built).

Requirements: `pip install -e '.[wm]' 'stable-worldmodel[env]'` on Python 3.12 (on 3.13, swm's
`labmaze` dependency has to be built from source with Bazel). MuJoCo-based envs need a GL backend;
this script sets `MUJOCO_GL=egl` unless it is already set. swm 0.1.1 cannot read HDF5, so
`HDF5EvalDataset` serves the rows `world.evaluate` asks for. `--dry-run` runs only the checks and
start selection, and needs neither swm nor an environment.

Remaining differences from LeWM's eval.py:
  - Dataset access: rows come from the HDF5 file through `HDF5EvalDataset` instead of swm's own
    dataset formats; the served columns and values are the same rows of the same file.
  - Action statistics: LeWM fits a StandardScaler on the dataset's `action` column at evaluation
    time; CleanJepa uses the mean and std saved in the checkpoint, fitted on the same non-NaN rows
    at training time. The std carries a 1e-6 offset, so de-normalized actions differ by ~1e-6.
  - Planner internals: CleanJepa's `CEMSolver` (fixed initial mean 0, std floor 1e-3, no warm start
    from the previous plan) and the torch RNG stream differ from LeWM's solver, so individual plans
    differ even with the same seed.
  - Actions are not clipped by the policy; the environment applies its own action bounds.

Example (Python 3.12 environment with swm):
  MUJOCO_GL=egl python recipes/eval_wm.py --ckpt runs/pusht_lewm/epoch_10.pt --env pusht \
      --data /path/to/pusht_expert_train.h5 --out runs/pusht_lewm/eval_seed42.json
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from typing import TYPE_CHECKING

import torch

from cleanjepa import file_fingerprint, gpu_normalize_pixels, pick_device, synchronize
from cleanjepa.checkpoint import load_world_model
from cleanjepa.data import resolve_data
from cleanjepa.planners import CEMSolver, build_planner
from cleanjepa.results import make_result, write_result

if TYPE_CHECKING:
    import numpy as np

# Protocol settings of LeWM's eval configs. horizon and receding_horizon count action blocks.
ENV_PRESETS: dict[str, dict] = {
    "tworoom": {"env_name": "swm/TwoRoom-v1", "horizon": 5, "receding_horizon": 5, "action_block": 5,
                "eval_budget": 50, "goal_offset": 25},
    "reacher": {"env_name": "swm/ReacherDMControl-v0", "horizon": 5, "receding_horizon": 5, "action_block": 5,
                "eval_budget": 50, "goal_offset": 25},
    "pusht": {"env_name": "swm/PushT-v1", "horizon": 5, "receding_horizon": 5, "action_block": 5,
              "eval_budget": 50, "goal_offset": 25},
    "cube": {"env_name": "swm/OGBCube-v0", "horizon": 5, "receding_horizon": 5, "action_block": 5,
             "eval_budget": 50, "goal_offset": 25},
}  # fmt: skip

# world.evaluate calls these env methods with columns of the start row (state) and goal row
# (goal_state); this is the PushT configuration of LeWM, which only needs the `state` column.
STATE_CALLABLES: list[dict] = [
    {"method": "_set_state", "args": {"state": {"value": "state"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
]

# Columns served to world.evaluate when the file has them; pixels and state are required.
EVAL_COLUMNS = ("pixels", "state", "proprio", "action")


def check_compatible(cfg: dict, action_dim: int, raw_action_dim: int, action_block: int) -> None:
    """Reject checkpoints whose actions cannot drive the chosen environment."""
    if cfg.get("synthetic"):
        raise SystemExit("This checkpoint was trained on synthetic data (the removed --synthetic flag), so it cannot be evaluated in an environment.")
    if cfg["frameskip"] != action_block:
        raise SystemExit(f"Checkpoint frameskip={cfg['frameskip']} does not match the environment's action_block={action_block}.")
    if action_dim != raw_action_dim * action_block:
        raise SystemExit(
            f"Checkpoint action_dim={action_dim} does not match the dataset: {raw_action_dim} x {action_block}."
        )


def select_starts(
    episode_idx: np.ndarray, step_idx: np.ndarray, goal_offset: int, num_eval: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick evaluation start rows exactly as LeWM's eval.py does.

    A row is valid if step_idx <= L - goal_offset - 1, with L = max(step_idx) + 1 of its episode, so
    its goal row is still inside the episode. LeWM samples `rng.choice(len(valid) - 1, ...)`, which
    never picks the last valid row; this is kept so a seed selects the same tasks as LeWM.

    Args:
        episode_idx: (R,) episode id of every row.
        step_idx: (R,) step of every row within its episode.
        goal_offset: Steps between start and goal.
        num_eval: Number of tasks.
        seed: Seed of `np.random.default_rng`.

    Returns:
        (rows, episodes, start_steps): (num_eval,) int arrays, sorted by row.
    """
    import numpy as np

    episode_idx, step_idx = np.asarray(episode_idx), np.asarray(step_idx)
    _, ep_index = np.unique(episode_idx, return_inverse=True)
    max_step = np.zeros(ep_index.max() + 1, dtype=step_idx.dtype)
    np.maximum.at(max_step, ep_index, step_idx)
    valid = np.nonzero(step_idx <= max_step[ep_index] - goal_offset)[0]  # L - goal_offset - 1 = max_step - goal_offset
    if len(valid) - 1 < num_eval:
        raise SystemExit(
            f"Only {max(len(valid) - 1, 0)} selectable start states ({len(valid)} valid; LeWM's sampler never "
            f"picks the last one), but --num-eval is {num_eval}."
        )
    rng = np.random.default_rng(seed)
    rows = np.sort(valid[rng.choice(len(valid) - 1, size=num_eval, replace=False)])
    return rows, episode_idx[rows], step_idx[rows]


class HDF5EvalDataset:
    """The dataset interface `swm.World.evaluate` reads, served from a LeWM-format HDF5 file.

    swm 0.1.1 cannot open HDF5 files, so this adapter answers its two queries: `column_names` and
    `load_chunk`. Episodes are addressed by their `episode_idx` value and steps by `step_idx`; the
    rows of one episode must be contiguous and ordered by step (checked on open).

    Args:
        path: HDF5 file with `episode_idx` (or `ep_idx`), `step_idx`, `pixels` (R, H, W, C) uint8,
            `state`, and optionally `proprio` and `action`.
        columns: Columns to serve; those missing from the file are skipped, except pixels and state.
    """

    def __init__(self, path: str, columns: tuple[str, ...] = EVAL_COLUMNS):
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np

        self.path = path
        self._file = None
        with h5py.File(path, "r") as f:
            ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
            episodes, steps = f[ep_key][:], f["step_idx"][:]
            self.column_names = [c for c in columns if c in f]
        missing = {"pixels", "state"} - set(self.column_names)
        if missing:
            raise ValueError(f"{path} lacks the column(s) {sorted(missing)} needed for evaluation")
        ids, first, inverse, counts = np.unique(episodes, return_index=True, return_inverse=True, return_counts=True)
        # (episode, step) lives at row offset + step only if each episode is one run of rows with
        # steps 0, 1, 2, ... in order.
        if not np.array_equal(first[inverse] + steps, np.arange(len(episodes))):
            raise ValueError(f"{path}: every episode must be contiguous rows ordered by step_idx from 0")
        self.offsets = {int(e): int(r) for e, r in zip(ids, first, strict=True)}
        self.lengths = {int(e): int(n) for e, n in zip(ids, counts, strict=True)}

    def _open(self):
        if self._file is None:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
        return self._file

    def load_chunk(self, episodes: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> list[dict[str, torch.Tensor]]:
        """Rows start..end-1 of each requested episode.

        Args:
            episodes: (E,) episode ids.
            starts: (E,) first step of each chunk.
            ends: (E,) one past the last step of each chunk.

        Returns:
            One dict per episode, {column: tensor over the chunk's steps}; `pixels` is (T, C, H, W)
            uint8 (swm permutes it back to (T, H, W, C)), other columns keep their stored shape.
        """
        f = self._open()
        chunks = []
        for ep, start, end in zip(episodes, starts, ends, strict=True):
            ep, start, end = int(ep), int(start), int(end)
            if not 0 <= start < end <= self.lengths[ep]:
                raise IndexError(f"Episode {ep} has {self.lengths[ep]} steps; requested steps {start}..{end - 1}")
            lo, hi = self.offsets[ep] + start, self.offsets[ep] + end
            chunk = {c: torch.from_numpy(f[c][lo:hi]) for c in self.column_names}
            chunk["pixels"] = chunk["pixels"].permute(0, 3, 1, 2)  # (T, H, W, C) -> (T, C, H, W)
            chunks.append(chunk)
        return chunks


class PlanningPolicy:
    """Receding-horizon MPC policy for swm environments (counterpart of swm's WorldModelPolicy).

    Args:
        planner: Planner with `plan(init_pixels, goal_pixels, action_dim)` returning
            (B, horizon, action_block * A_raw) normalized actions (CEMSolver, MPPISolver, ...).
        action_mean: (A_raw,) training action mean.
        action_std: (A_raw,) training action std.
        img_size: The model's input size; frames are resized to it.
        action_block: Raw environment actions per planned action (the checkpoint's frameskip).
        receding_horizon: Planned blocks executed before replanning.
        device: Device of the planner's model.
    """

    def __init__(
        self,
        planner: object,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        img_size: int,
        action_block: int,
        receding_horizon: int,
        device: torch.device | str = "cpu",
    ):
        self.planner = planner
        self.device = torch.device(device)
        self.mean = action_mean.detach().float().cpu()
        self.std = action_std.detach().float().cpu()
        self.img_size, self.action_block, self.receding_horizon = img_size, action_block, receding_horizon
        self.env = None
        self.buffers: list[deque] = []
        self.plan_seconds: list[float] = []  # Wall time of each planner call.

    def set_env(self, env: object) -> None:
        """Attach the vectorized env (`num_envs`, `action_space` (num_envs, A_raw), `single_action_space`)."""
        raw_dim = int(env.single_action_space.shape[-1])
        if raw_dim != self.mean.numel():
            raise ValueError(f"Environment actions have {raw_dim} dims, but the checkpoint's action_stats have {self.mean.numel()}")
        self.env = env
        self.buffers = [deque() for _ in range(env.num_envs)]

    def _frames(self, frames: np.ndarray | torch.Tensor, envs: list[int]) -> torch.Tensor:
        """(num_envs, T_hist, H, W, C) uint8 -> (len(envs), 1, C, img, img) normalized newest frames."""
        import numpy as np

        x = frames if isinstance(frames, torch.Tensor) else torch.from_numpy(np.asarray(frames))
        x = x[envs, -1:].to(self.device).permute(0, 1, 4, 2, 3)  # (B, 1, H, W, C) -> (B, 1, C, H, W)
        return gpu_normalize_pixels(x, img_size=self.img_size)

    def get_action(self, info_dict: dict) -> np.ndarray:
        """One raw action per env, shape `env.action_space.shape`; NaN rows for terminated envs."""
        import numpy as np

        n = self.env.num_envs
        terminated = info_dict.get("terminated")
        # A per-history flag array (num_envs, T_hist) reports the newest step last.
        done = np.zeros(n, dtype=bool) if terminated is None else np.asarray(terminated).reshape(n, -1)[:, -1].astype(bool)
        for i in np.nonzero(done)[0]:
            self.buffers[i].clear()

        need = [i for i in range(n) if not done[i] and not self.buffers[i]]
        if need:
            raw_dim = self.mean.numel()
            synchronize(self.device)
            t0 = time.perf_counter()
            plan = self.planner.plan(
                self._frames(info_dict["pixels"], need),
                self._frames(info_dict["goal"], need),
                action_dim=self.action_block * raw_dim,
            )  # (B, horizon, action_block * A_raw), normalized
            synchronize(self.device)
            self.plan_seconds.append(time.perf_counter() - t0)
            keep = plan[:, : self.receding_horizon].detach().float().cpu()
            # Row-major split, as in training: block t holds raw steps t * action_block .. (t + 1) * action_block - 1.
            steps = keep.reshape(len(need), -1, raw_dim) * self.std + self.mean  # (B, rh * action_block, A_raw)
            for b, i in enumerate(need):
                self.buffers[i].extend(steps[b].numpy())

        out = np.full(self.env.action_space.shape, np.nan, dtype=np.float32)
        for i in range(n):
            if not done[i]:
                out[i] = self.buffers[i].popleft()
        return out


def make_planner(args: argparse.Namespace, model: torch.nn.Module) -> object:
    """CEM with LeWM's explicit settings, or a CleanJepa planner through `build_planner`."""
    if args.planner == "cem":
        return CEMSolver(model, horizon=args.horizon, num_samples=args.num_samples, topk=args.topk,
                         n_steps=args.n_steps, var_scale=args.var_scale)  # fmt: skip
    return build_planner(args.planner, model, args.horizon, args.num_samples, args.n_steps)


def run_world(
    args: argparse.Namespace, dataset: HDF5EvalDataset, policy: PlanningPolicy, episodes: np.ndarray, starts: np.ndarray
) -> dict:
    """Build the swm World and run `world.evaluate` on the selected tasks."""
    os.environ.setdefault("MUJOCO_GL", "egl")  # Must be set before MuJoCo is imported.
    try:
        import stable_worldmodel as swm
    except ImportError as exc:
        raise SystemExit(
            f"Install `stable-worldmodel[env]` (Python 3.12) to run environment rollouts, or pass --dry-run ({exc})."
        ) from exc

    world = swm.World(
        args.env_name, num_envs=args.num_eval, image_shape=(args.img_size, args.img_size),
        max_episode_steps=2 * args.eval_budget,
    )  # fmt: skip
    world.set_policy(policy)
    return world.evaluate(
        dataset=dataset, episodes_idx=[int(e) for e in episodes], start_steps=[int(s) for s in starts],
        goal_offset=args.goal_offset, eval_budget=args.eval_budget, callables=STATE_CALLABLES, video=None,
    )  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop planning evaluation in stable-worldmodel environments.")
    p.add_argument("--ckpt", type=str, required=True, help="Checkpoint saved by recipes/train_wm.py.")
    p.add_argument("--env", choices=list(ENV_PRESETS), required=True)
    p.add_argument("--data", type=str, required=True, help="HDF5 file the start and goal states come from: a local path or <owner>/<repo>/<file> on the Hub.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--num-eval", type=int, default=50, help="Tasks (= parallel envs).")
    p.add_argument("--goal-offset", type=int, default=None, help="Steps from start to goal (preset: 25).")
    p.add_argument("--eval-budget", type=int, default=None, help="Env steps per task (preset: 50).")
    p.add_argument("--horizon", type=int, default=None, help="Planned action blocks (preset: 5).")
    p.add_argument("--receding-horizon", type=int, default=None, help="Blocks executed per plan (preset: 5).")
    p.add_argument("--action-block", type=int, default=None, help="Env steps per block (preset: 5).")
    p.add_argument("--img-size", type=int, default=224, help="Env render size (frames are resized to the model's).")
    p.add_argument("--num-samples", type=int, default=300)
    p.add_argument("--n-steps", type=int, default=30)
    p.add_argument("--topk", type=int, default=30, help="CEM elites.")
    p.add_argument("--var-scale", type=float, default=1.0, help="CEM initial std (normalized action units).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--dry-run", action="store_true", help="Run the checks and start selection only (no swm needed).")
    p.add_argument("--out", type=str, default=None, help="Optional cleanjepa.result/v1 JSON output path.")
    args = p.parse_args(argv)
    preset = ENV_PRESETS[args.env]
    args.env_name = preset["env_name"]
    for key in ("goal_offset", "eval_budget", "horizon", "receding_horizon", "action_block"):
        if getattr(args, key) is None:
            setattr(args, key, preset[key])
    if not 1 <= args.receding_horizon <= args.horizon:
        raise SystemExit(f"--receding-horizon={args.receding_horizon} must be in [1, --horizon={args.horizon}]")
    return args


def main() -> None:
    args = parse_args()
    try:
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Install the HDF5 extras (`pip install -e '.[wm]'`) to run eval_wm.py ({exc}).") from exc

    data_path, data_source = resolve_data(args.data)
    device = pick_device(args.device)
    model, cfg, action_stats = load_world_model(args.ckpt, device)

    with h5py.File(data_path, "r") as f:
        ep_ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        steps = f["step_idx"][:]
        raw_action_dim = int(f["action"].shape[-1])
    check_compatible(cfg, model.action_encoder.net[0].in_features, raw_action_dim, args.action_block)
    rows, episodes, starts = select_starts(ep_ids, steps, args.goal_offset, args.num_eval, args.seed)

    protocol = {k: getattr(args, k) for k in (
        "env", "env_name", "planner", "num_eval", "goal_offset", "eval_budget", "horizon", "receding_horizon",
        "action_block", "img_size", "num_samples", "n_steps", "topk", "var_scale", "seed",
    )}  # fmt: skip
    protocol.update(history_len=1, max_episode_steps=2 * args.eval_budget)
    config = {
        # plan_ms depends on the device, so it is part of the config the result reports.
        "ckpt": args.ckpt, "protocol": protocol, "device": device.type,
        "model": {k: cfg.get(k) for k in ("encoder", "rep", "head", "reg", "embed_dim", "history_size", "img_size",
                                          "frameskip", "epochs", "seed")},
        "train_data": cfg.get("data"),
        "tasks": {"rows": rows.tolist(), "episodes": episodes.tolist(), "start_steps": starts.tolist()},
    }  # fmt: skip
    data = {"path": args.data, "fingerprint": file_fingerprint(data_path), "source": data_source}
    print(f"[CleanJepa Eval] env={args.env} ({args.env_name}) tasks={len(rows)} planner={args.planner} seed={args.seed}")
    print(f"[CleanJepa Eval] model rep={cfg['rep']} head={cfg['head']} reg={cfg['reg']} on {device}")

    if args.dry_run:
        result = make_result("plan_swm_preflight", {}, config, data, device=device)
        result.update(status="preflight_only", has_action_stats=action_stats is not None)
        if action_stats is None:
            print("[CleanJepa Eval] WARNING: checkpoint has no action_stats; a full evaluation will refuse it.")
        if args.out:
            write_result(args.out, result)
        print("[CleanJepa Eval] dry run done. No environment rollouts were run; this is not a benchmark result.")
        return

    if action_stats is None:
        raise SystemExit("The checkpoint has no action_stats, so planned actions cannot be mapped to environment units.")
    torch.manual_seed(args.seed)
    policy = PlanningPolicy(
        make_planner(args, model), action_stats["mean"], action_stats["std"], cfg["img_size"],
        args.action_block, args.receding_horizon, device,
    )  # fmt: skip
    out = run_world(args, HDF5EvalDataset(data_path), policy, episodes, starts)

    successes = [bool(s) for s in out["episode_successes"]]
    metrics = {
        "success_rate": sum(successes) / len(successes),
        "plan_ms": 1000 * sum(policy.plan_seconds) / max(len(policy.plan_seconds), 1),  # Control-loop latency.
    }
    result = make_result("plan_swm", metrics, config, data, device=device)
    result["episode_successes"] = successes
    result["planner_calls"] = len(policy.plan_seconds)
    if out.get("seeds") is not None:
        result["env_seeds"] = [int(s) for s in out["seeds"]]
    # swm reports a percentage; it should agree with our fraction.
    print(f"[CleanJepa Eval] swm success_rate={float(out['success_rate']):.2f}%")
    for k, v in metrics.items():
        print(f"{k:16s} {v:.4f}" if isinstance(v, float) else f"{k:16s} {v}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
