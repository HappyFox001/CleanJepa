"""Planning tasks: one interface for closed-loop goal-reaching evaluation in every world.

The protocol follows LeWM's MPC evaluation (LeJEPA / LeWM, "LeWorldModel"): each task pairs a start
state with a goal frame, a policy acts from the rendered frames, and a task succeeds when the world
reaches its goal at any step, after which it stops. A world defines its tasks, dynamics, action
mapping, and success test; `rollout` runs any policy on them, so `recipes/eval_plan.py` evaluates
every world with the same loop. Worlds whose own library runs the episodes (`SwmPlanningWorld`)
override `rollout`.

A new world implements `reset`, `render`, `step`, `success`, `distance`, and `random_actions` (or
overrides `rollout`), sets the class attributes below, and registers itself in
`recipes/eval_plan.py`.
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F

from cleanjepa.worlds.grid9 import ACTIONS, to_discrete
from cleanjepa.worlds.grid9 import sample_tasks as grid9_tasks
from cleanjepa.worlds.toy import IMG_SIZE, STEP_SIZE, render
from cleanjepa.worlds.toy import sample_tasks as toy_tasks
from cleanjepa.worlds.toy import step as toy_step


class Policy(Protocol):
    """What `rollout` drives: `MPCPolicy`, `RandomPolicy`, `LookupPolicy`, or any object with these methods."""

    def set_goal(self, goal_frames: torch.Tensor) -> None: ...

    def act(self, frames: torch.Tensor, active: torch.Tensor) -> torch.Tensor: ...

    def record(self, executed: torch.Tensor) -> None: ...


class PlanningWorld:
    """A batch of B planning tasks in one world.

    Attributes:
        kind: Result kind written by `recipes/eval_plan.py` (e.g. `plan_grid9`).
        action_dim: A, raw action dimension the world takes.
        action_block: Raw actions per model step; a checkpoint's frameskip must equal it.
        receding_horizon: Model steps executed per plan.
        use_history: Whether planners see the model's frame history (False: only the newest frame).
        goal_steps: Model steps from the start to the goal, if the task defines it.
        rest_action: (A,) raw action that leaves the world unchanged (pads the history).
        protocol: Task settings recorded in the result's config.
        data: The result's `data` entry (what the tasks come from).
    """

    kind = "plan"
    action_dim = 2
    action_block = 1
    receding_horizon = 1
    use_history = True
    goal_steps: int | None = None
    rest_action: torch.Tensor | None = None

    def __init__(self) -> None:
        self.protocol: dict = {}
        self.data: dict = {}

    @property
    def num_tasks(self) -> int:
        raise NotImplementedError

    def goal_frames(self) -> torch.Tensor | None:
        """(B, 3, H, W) uint8 goal frames, or None if they are known only during `rollout`."""
        raise NotImplementedError

    def reset(self) -> None:
        """Put every task back at its start state, with the same dynamics draws each time."""
        raise NotImplementedError

    def render(self) -> torch.Tensor:
        """(B, 3, H, W) uint8 current frames."""
        raise NotImplementedError

    def step(self, action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Execute raw actions (B, A) in the active tasks; return the raw actions actually executed."""
        raise NotImplementedError

    def success(self) -> torch.Tensor:
        """(B,) bool, tasks whose goal is reached."""
        raise NotImplementedError

    def distance(self) -> torch.Tensor:
        """(B,) distance from the current state to the goal."""
        raise NotImplementedError

    def final_metrics(self) -> dict[str, torch.Tensor]:
        """Per-task (B,) metrics when the episode stops, averaged into the result."""
        return {}

    def random_actions(self, generator: torch.Generator) -> torch.Tensor | None:
        """(B, A) uniform random raw actions for the chance baseline (None: no baseline)."""
        return None

    @torch.no_grad()
    def rollout(self, policy: Policy, budget: int) -> dict[str, torch.Tensor]:
        """Run `policy` from the start states for at most `budget` steps.

        Returns:
            success (B,) bool, steps (B,) executed until success or the budget, and `final_metrics`.
        """
        self.reset()
        policy.set_goal(self.goal_frames())
        done = self.success()
        steps = torch.zeros(self.num_tasks, dtype=torch.long)
        for _ in range(budget):
            if done.all():
                break
            active = ~done
            action = policy.act(self.render(), active)
            action = torch.where(active[:, None], action, torch.zeros_like(action))  # NaN rows are inactive.
            policy.record(self.step(action, active))
            steps += active.long()
            done |= self.success()
        return {"success": done, "steps": steps, **self.final_metrics()}

    @torch.no_grad()
    def execute(self, plans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute S open-loop plans per task, each from the start state with the same dynamics draws.

        Args:
            plans: (B, S, K, A) raw actions.

        Returns:
            Final frames (B, S, 3, H, W) uint8 and final distances to the goal (B, S).
        """
        active = torch.ones(self.num_tasks, dtype=torch.bool)
        frames, distances = [], []
        for plan in plans.unbind(dim=1):  # (B, K, A)
            self.reset()
            for action in plan.unbind(dim=1):
                self.step(action, active)
            frames.append(self.render())
            distances.append(self.distance())
        return torch.stack(frames, dim=1), torch.stack(distances, dim=1)


class RandomPolicy:
    """Uniform random actions from `world.random_actions`: the chance level of a planning task."""

    def __init__(self, world: PlanningWorld, generator: torch.Generator):
        self.world, self.generator = world, generator

    def set_goal(self, goal_frames: torch.Tensor) -> None:
        pass

    def act(self, frames: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        return self.world.random_actions(self.generator)

    def record(self, executed: torch.Tensor) -> None:
        pass


def thumbnails(frames: torch.Tensor, pool: int = 8) -> torch.Tensor:
    """Shrink frames to the mean color of each `pool` x `pool` pixel square.

    Args:
        frames: (N, 3, H, W) uint8.
        pool: Side of the squares in pixels (Grid9: 8, one cell).

    Returns:
        (N, 3 * (H // pool) * (W // pool)) float64 in [0, 1]. In float32, `torch.cdist` can put identical
        frames further apart than `LookupPolicy.STEP_COST`.
    """
    return F.avg_pool2d(frames.double() / 255, pool).flatten(1)


class LookupPolicy:
    """Copy recorded actions: the memory level of a planning task. It has no model.

    At each step it searches the recorded episodes for the stretch that fits in the steps left, starts
    most like the current frame, and ends most like the goal frame (Euclidean distances between
    `thumbnails`), and plays the action recorded at the start of that stretch. Then it searches again
    from the frame that action leads to. Of equally good stretches the shortest wins, and stretches
    that are still tied are drawn at random.

    Args:
        frames: (E, T, D) `thumbnails` of E recorded episodes, padded to T frames.
        actions: (E, T, A) raw action recorded at each frame.
        lengths: (E,) frames per episode; the frames after them are padding and are never used.
        budget: Steps per task, the `budget` that `rollout` is called with.
        generator: Draws among tied stretches.
        pool: The `pool` that `frames` were shrunk with.
    """

    STEP_COST = 0.003  # Distance per step of a stretch: enough to order stretches that match equally well.
    TIE = 1e-4  # Stretches whose costs differ by less are tied (below one step's cost).

    def __init__(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        lengths: torch.Tensor,
        budget: int,
        generator: torch.Generator,
        pool: int = 8,
    ):
        self.shape = frames.shape[:2]  # (E, T)
        self.frames, self.actions = frames.double().flatten(0, 1), actions.float()
        self.padding = torch.arange(self.shape[1]) >= lengths[:, None]  # (E, T)
        self.time = self.STEP_COST * torch.arange(self.shape[1], dtype=torch.float64)
        self.budget, self.generator, self.pool = budget, generator, pool

    def _distance(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) uint8 -> (B, E, T) distance to every recorded frame."""
        return torch.cdist(thumbnails(frames, self.pool), self.frames).reshape(-1, *self.shape)

    def set_goal(self, goal_frames: torch.Tensor) -> None:
        # Adding each frame's time here lets one sliding minimum in `act` cover stretches of every length.
        self.to_goal = self._distance(goal_frames).masked_fill(self.padding, float("inf")) + self.time
        self.left = self.budget

    def act(self, frames: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        left = max(self.left, 1)
        ends = F.pad(self.to_goal[active][..., 1:], (0, left), value=float("inf"))
        ends = -F.max_pool1d(-ends, left, stride=1)[..., :-1]  # (b, E, T - 1) best end in the `left` frames after each start.
        cost = self._distance(frames[active])[..., :-1] + ends - self.time[:-1]
        cost = cost + self.TIE * torch.rand(cost.shape, generator=self.generator, dtype=cost.dtype)
        action = torch.zeros(len(active), self.actions.size(-1))
        action[active] = self.actions[:, :-1].flatten(0, 1)[cost.flatten(1).argmin(dim=1)]
        self.left -= 1
        return action

    def record(self, executed: torch.Tensor) -> None:
        pass


class ToyPlanningWorld(PlanningWorld):
    """Reach a goal position in the toy square world (`cleanjepa.worlds.toy`).

    Each goal is reachable within `reach_steps` actions (`toy.sample_tasks`). A task succeeds when the
    square comes within `threshold` of the goal (Euclidean, in position units). A frame pins the
    position down only to half a pixel cell (1/24 per axis at 16x16), so a planner that matches the
    goal frame exactly can still be sqrt(2)/24 ~= 0.059 away; the default 0.1 is just above one pixel
    cell (1/12) and below one full step (0.15), so stopping one step short fails. Rescale it with
    `size` or `step_size`. Actions are clipped to [-1, 1].

    Args:
        num_tasks: B.
        reach_steps: K, steps within which every goal is reachable.
        threshold: Success distance.
        step_size: Distance moved per axis by a full action.
        size: Rendered frame size.
        seed: Seeds the task draws.
    """

    kind = "plan_toy"

    def __init__(
        self,
        num_tasks: int,
        reach_steps: int = 3,
        threshold: float = 0.1,
        step_size: float = STEP_SIZE,
        size: int = IMG_SIZE,
        seed: int = 0,
    ):
        super().__init__()
        self.threshold, self.step_size, self.size = threshold, step_size, size
        self.start, self.goal = toy_tasks(num_tasks, reach_steps, step_size, threshold, torch.Generator().manual_seed(seed))
        self.goal_steps = reach_steps
        self.rest_action = torch.zeros(2)  # A zero action does not move the square.
        self.pos = self.start.clone()
        self.protocol = {"reach_steps": reach_steps, "threshold": threshold}
        self.data = {"world": "cleanjepa.toy", "size": size, "step_size": step_size}

    @property
    def num_tasks(self) -> int:
        return len(self.start)

    def goal_frames(self) -> torch.Tensor:
        return render(self.goal, self.size, dtype=torch.uint8)

    def reset(self) -> None:
        self.pos = self.start.clone()

    def render(self) -> torch.Tensor:
        return render(self.pos, self.size, dtype=torch.uint8)

    def step(self, action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        action = action.float().clamp(-1.0, 1.0)
        self.pos = torch.where(active[:, None], toy_step(self.pos, action, self.step_size), self.pos)
        return action

    def success(self) -> torch.Tensor:
        return self.distance() < self.threshold

    def distance(self) -> torch.Tensor:
        return (self.pos - self.goal).norm(dim=-1)

    def final_metrics(self) -> dict[str, torch.Tensor]:
        return {"final_dist": self.distance()}

    def random_actions(self, generator: torch.Generator) -> torch.Tensor:
        return torch.rand(self.num_tasks, 2, generator=generator) * 2 - 1


class Grid9PlanningWorld(PlanningWorld):
    """Reach a goal cell in a Grid9 level (`cleanjepa.worlds.grid9`).

    Each goal is the state after a `walk`-move random walk from the start (`grid9.sample_tasks`), at
    least `min_dist` cells away; the goal frame is the rendered goal state, so in L2 its distractors
    are wherever they drifted to and in L5 the wind is the episode's own. A task succeeds when the
    agent (L3: the block) reaches the goal cell. A raw action is clipped to [-1, 1] and becomes a
    discrete move (`to_discrete`); the executed move is recorded as its `(d_row, d_col)` vector.
    The dynamics draws (slips, wind, distractors) restart from `seed + 1` on every `reset`, so every
    policy meets the same draws.

    Args:
        level: One of `LEVELS`.
        num_tasks: B.
        walk: Random moves from the start to the goal.
        min_dist: Least goal distance in cells (default: 4, L3: 2).
        seed: Seeds the task draws.
    """

    kind = "plan_grid9"

    def __init__(self, level: str, num_tasks: int, walk: int = 12, min_dist: int | None = None, seed: int = 0):
        super().__init__()
        min_dist = (2 if level == "l3" else 4) if min_dist is None else min_dist
        self.start, goal = grid9_tasks(level, num_tasks, walk, min_dist, torch.Generator().manual_seed(seed))
        self.goal_cell, self._goal_frames = goal.target().clone(), goal.render()
        self.goal_steps, self.dynamics_seed = walk, seed + 1
        self.rest_action = torch.zeros(2)  # The stay move.
        self.world = self.start.clone()
        self.protocol = {"level": level, "walk": walk, "min_dist": min_dist}
        self.data = {"world": f"cleanjepa.grid9.{level}"}

    @property
    def num_tasks(self) -> int:
        return self.start.batch_size

    def goal_frames(self) -> torch.Tensor:
        return self._goal_frames

    def reset(self) -> None:
        self.world = self.start.clone()
        self.world.gen = torch.Generator().manual_seed(self.dynamics_seed)

    def render(self) -> torch.Tensor:
        return self.world.render()

    def step(self, action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        moves = to_discrete(action.float().clamp(-1.0, 1.0))
        self.world.step(moves, active=active)
        return ACTIONS[moves].float()

    def success(self) -> torch.Tensor:
        return (self.world.target() == self.goal_cell).all(dim=1)

    def distance(self) -> torch.Tensor:
        return (self.world.target() - self.goal_cell).abs().sum(dim=1).float()

    def final_metrics(self) -> dict[str, torch.Tensor]:
        return {"final_l1": self.distance()}

    def random_actions(self, generator: torch.Generator) -> torch.Tensor:
        return ACTIONS[torch.randint(0, 5, (self.num_tasks,), generator=generator)].float()
