"""stable-worldmodel (swm) environments as planning tasks, with LeWM's evaluation protocol.

Follows LeWM's `eval.py` (LeJEPA / LeWM, "LeWorldModel"), so a `train_wm.py` checkpoint gets a
success rate comparable in protocol to the paper's planning results:

  1. Start states. Each episode of the HDF5 file has length L = max(step_idx) + 1, and a row is a
     valid start if its goal row, `goal_offset` steps later, is in the same episode
     (step_idx <= L - goal_offset - 1). With `rng = np.random.default_rng(seed)`, the starts are
     `valid[rng.choice(len(valid) - 1, size=num_tasks, replace=False)]`, sorted. The "- 1" means the
     last valid row is never chosen; it is kept on purpose so the same seed picks the same tasks as
     LeWM (see `select_starts`). With `episodes` (`eval_plan.py --held-out`), only rows of those
     episodes are valid; LeWM draws from every episode of the file, those trained on included.
  2. Environments. `swm.World(env_name, num_envs=num_tasks, image_shape=(img, img),
     max_episode_steps=2 * budget)` runs all tasks in parallel. `world.evaluate` resets each env to
     the start row's `state` and sets the goal state from the row `goal_offset` steps later (the
     PushT callables `_set_state` / `_set_goal_state`), then steps for `budget` steps. Success is
     the environment's own termination, not a latent or pixel threshold. swm runs the episodes, so
     `SwmPlanningWorld` overrides `rollout` and hands swm an adapter around the policy.
  3. Policy. `MPCPolicy` with a history of 1 frame and no past actions; it plans `horizon` action
     blocks, keeps `receding_horizon` of them, and splits each into `action_block` raw actions.
     Terminated envs get NaN actions, as in swm's WorldModelPolicy.

The checkpoint must match the environment: frameskip == action_block, and the model's action
dimension == raw action dim x action_block.

Requirements: `pip install -e '.[wm]' 'stable-worldmodel[env]'` on Python 3.12 (on 3.13, swm's
`labmaze` dependency has to be built from source with Bazel). MuJoCo-based envs need a GL backend;
`rollout` sets `MUJOCO_GL=egl` unless it is already set. swm 0.1.1 cannot read HDF5, so
`HDF5EvalDataset` serves the rows `world.evaluate` asks for.

Remaining differences from LeWM's eval.py:
  - Dataset access: rows come from the HDF5 file through `HDF5EvalDataset` instead of swm's own
    dataset formats; the served columns and values are the same rows of the same file.
  - Action statistics: LeWM fits a StandardScaler on the dataset's `action` column at evaluation
    time; CleanJepa uses the mean and std saved in the checkpoint, fitted on the same non-NaN rows
    at training time. The std carries a 1e-6 offset, so de-normalized actions differ by ~1e-6.
  - Planner internals: CleanJepa's `CEMSolver` starts from mean 0 with a 1e-3 std floor; with
    `eval_plan.py --warm-start` it carries the previous plan's unexecuted tail as LeWM does, but
    the default is off. CleanJepa also uses unbiased elite std and does not force a candidate to
    equal the mean, and the torch RNG stream differs, so individual plans differ even with the
    same seed.
  - Actions are not clipped by the policy; the environment applies its own action bounds.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from typing import TYPE_CHECKING

import torch

from cleanjepa.worlds.planning import PlanningWorld, Policy

if TYPE_CHECKING:
    import numpy as np

# Protocol settings of LeWM's eval configs. horizon and receding_horizon count action blocks.
ENV_PRESETS: dict[str, dict] = {
    "tworoom": {"env_name": "swm/TwoRoom-v1", "horizon": 5, "receding_horizon": 5, "action_block": 5,
                "budget": 50, "goal_offset": 25},
    "reacher": {"env_name": "swm/ReacherDMControl-v0", "horizon": 5, "receding_horizon": 5, "action_block": 5,
                "budget": 50, "goal_offset": 25},
    "pusht": {"env_name": "swm/PushT-v1", "horizon": 5, "receding_horizon": 5, "action_block": 5,
              "budget": 50, "goal_offset": 25},
    "cube": {"env_name": "swm/OGBCube-v0", "horizon": 5, "receding_horizon": 5, "action_block": 5,
             "budget": 50, "goal_offset": 25},
}  # fmt: skip

# world.evaluate calls these env methods with columns of the start row (state) and goal row
# (goal_state); this is the PushT configuration of LeWM, which only needs the `state` column.
STATE_CALLABLES: list[dict] = [
    {"method": "_set_state", "args": {"state": {"value": "state"}}},
    {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
]

# Columns served to world.evaluate when the file has them; pixels and state are required.
EVAL_COLUMNS = ("pixels", "state", "proprio", "action")


def select_starts(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
    goal_offset: int,
    num_eval: int,
    seed: int,
    episodes: Collection[int] | None = None,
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
        episodes: Optional episode ids to draw from (e.g. those held out from training).

    Returns:
        (rows, episodes, start_steps): (num_eval,) int arrays, sorted by row.
    """
    import numpy as np

    episode_idx, step_idx = np.asarray(episode_idx), np.asarray(step_idx)
    _, ep_index = np.unique(episode_idx, return_inverse=True)
    max_step = np.zeros(ep_index.max() + 1, dtype=step_idx.dtype)
    np.maximum.at(max_step, ep_index, step_idx)
    valid = step_idx <= max_step[ep_index] - goal_offset  # L - goal_offset - 1 = max_step - goal_offset
    if episodes is not None:
        valid &= np.isin(episode_idx, np.asarray(list(episodes)))
    valid = np.nonzero(valid)[0]
    if len(valid) - 1 < num_eval:
        raise ValueError(
            f"Only {max(len(valid) - 1, 0)} selectable start states ({len(valid)} valid; LeWM's sampler never "
            f"picks the last one), but {num_eval} tasks were requested."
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
        self._pid: int | None = None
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
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
            self._pid = pid
        return self._file

    def __getstate__(self) -> dict[str, object]:
        # An open h5py handle cannot be pickled; a copy sent to a spawned worker reopens the file.
        return {**self.__dict__, "_file": None, "_pid": None}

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


class SwmPolicyAdapter:
    """The policy interface `swm.World` drives (`set_env`, `get_action`) around a `Policy`.

    Args:
        policy: An `MPCPolicy` (or any `Policy` with `set_goal`).
        action_dim: A, raw action dimension the checkpoint was trained on.
    """

    def __init__(self, policy: Policy, action_dim: int):
        self.policy, self.action_dim = policy, action_dim
        self.env = None
        self.started = False

    def set_env(self, env: object) -> None:
        """Attach the vectorized env (`num_envs`, `action_space` (num_envs, A), `single_action_space`)."""
        raw_dim = int(env.single_action_space.shape[-1])
        if raw_dim != self.action_dim:
            raise ValueError(f"Environment actions have {raw_dim} dims, but the checkpoint's actions have {self.action_dim}")
        self.env = env
        self.started = False

    @staticmethod
    def _newest(frames: np.ndarray | torch.Tensor) -> torch.Tensor:
        """(num_envs, T_hist, H, W, C) uint8 -> (num_envs, C, H, W) newest frames."""
        import numpy as np

        x = frames if isinstance(frames, torch.Tensor) else torch.from_numpy(np.asarray(frames))
        return x[:, -1].permute(0, 3, 1, 2).contiguous()

    def get_action(self, info_dict: dict) -> np.ndarray:
        """One raw action per env, shape `env.action_space.shape`; NaN rows for terminated envs."""
        import numpy as np

        n = self.env.num_envs
        terminated = info_dict.get("terminated")
        # A per-history flag array (num_envs, T_hist) reports the newest step last.
        done = np.zeros(n, dtype=bool) if terminated is None else np.asarray(terminated).reshape(n, -1)[:, -1].astype(bool)
        if not self.started:
            self.policy.set_goal(self._newest(info_dict["goal"]))
            self.started = True
        action = self.policy.act(self._newest(info_dict["pixels"]), torch.from_numpy(~done))
        out = action.numpy().astype(np.float32).reshape(self.env.action_space.shape)
        if done.any():
            out = out.copy()
            out[done] = np.nan
        return out


class SwmPlanningWorld(PlanningWorld):
    """A stable-worldmodel environment with LeWM's start and goal states (see the module docstring).

    Args:
        env: A key of `ENV_PRESETS`.
        data_path: Local HDF5 file the start and goal states come from.
        num_tasks: B (= parallel envs).
        goal_offset: Steps from start to goal.
        action_block: Raw actions per planned block.
        receding_horizon: Blocks executed per plan.
        img_size: Env render size (frames are resized to the model's).
        seed: Seeds the start selection.
        episodes: Optional episode ids the tasks are drawn from (default: all).
    """

    kind = "plan_swm"
    use_history = False

    def __init__(
        self,
        env: str,
        data_path: str,
        num_tasks: int,
        goal_offset: int = 25,
        action_block: int = 5,
        receding_horizon: int = 5,
        img_size: int = 224,
        seed: int = 42,
        episodes: Collection[int] | None = None,
    ):
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np

        super().__init__()
        self.env, self.env_name, self.data_path = env, ENV_PRESETS[env]["env_name"], data_path
        self.goal_offset, self.img_size = goal_offset, img_size
        self.action_block, self.receding_horizon = action_block, receding_horizon
        self.goal_steps = max(goal_offset // action_block, 1)
        with h5py.File(data_path, "r") as f:
            ep_ids = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
            steps = f["step_idx"][:]
            actions = f["action"][:]
            self.action_dim = int(actions.shape[-1])
            # LeWM / swm HDF5 files store NaN on episode-terminal steps; compute bounds over finite rows only.
            valid = actions[np.isfinite(actions).all(axis=-1)]
            if len(valid) == 0:
                raise ValueError(f"{data_path} has no finite actions to infer random_actions bounds.")
            self.action_low = torch.from_numpy(valid.min(axis=0).astype("float32"))
            self.action_high = torch.from_numpy(valid.max(axis=0).astype("float32"))
        self.rows, self.episodes, self.starts = select_starts(ep_ids, steps, goal_offset, num_tasks, seed, episodes)
        self.protocol = {
            "env_name": self.env_name, "goal_offset": goal_offset, "receding_horizon": receding_horizon,
            "action_block": action_block, "img_size": img_size, "history_len": 1,
            "tasks": {"rows": self.rows.tolist(), "episodes": self.episodes.tolist(), "start_steps": self.starts.tolist()},
        }  # fmt: skip

    @property
    def num_tasks(self) -> int:
        return len(self.rows)

    def random_actions(self, generator: torch.Generator) -> torch.Tensor:
        """(B, A) uniform random raw actions within the dataset's per-dimension [min, max] bounds."""
        u = torch.rand(self.num_tasks, self.action_dim, generator=generator, dtype=torch.float32)
        return self.action_low + u * (self.action_high - self.action_low)

    def goal_frames(self) -> None:
        return None  # swm renders the goal state during `world.evaluate`.

    def rollout(self, policy: Policy, budget: int) -> dict[str, torch.Tensor]:
        """Build the swm World and run `world.evaluate` on the selected tasks.

        Returns:
            success (B,) bool from the environments' termination, and `env_seeds` when swm reports them.
        """
        os.environ.setdefault("MUJOCO_GL", "egl")  # Must be set before MuJoCo is imported.
        try:
            import stable_worldmodel as swm
        except ImportError as exc:
            raise ImportError(f"Install `stable-worldmodel[env]` (Python 3.12) to run {self.env_name} ({exc})") from exc

        world = swm.World(
            self.env_name, num_envs=self.num_tasks, image_shape=(self.img_size, self.img_size),
            max_episode_steps=2 * budget,
        )  # fmt: skip
        world.set_policy(SwmPolicyAdapter(policy, self.action_dim))
        out = world.evaluate(
            dataset=HDF5EvalDataset(self.data_path), episodes_idx=[int(e) for e in self.episodes],
            start_steps=[int(s) for s in self.starts], goal_offset=self.goal_offset, eval_budget=budget,
            callables=STATE_CALLABLES, video=None,
        )  # fmt: skip
        result = {"success": torch.tensor([bool(s) for s in out["episode_successes"]])}
        if out.get("seeds") is not None:
            result["env_seeds"] = torch.tensor([int(s) for s in out["seeds"]])
        return result
