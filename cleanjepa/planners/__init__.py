from __future__ import annotations

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.direct import DirectPlanner
from cleanjepa.planners.grad import GradientPlanner
from cleanjepa.planners.lewam import LeWAMPlanner
from cleanjepa.planners.mpc import MPCPolicy
from cleanjepa.planners.mppi import MPPISolver

__all__ = ["CEMSolver", "DirectPlanner", "GradientPlanner", "LeWAMPlanner", "MPCPolicy", "MPPISolver", "build_planner"]


def build_planner(
    name: str,
    model: JEPAWorldModel,
    horizon: int,
    num_samples: int,
    n_steps: int,
    max_batch: int | None = None,
    intent_mode: str = "goal_displacement",
    noise_std: float = 1.0,
) -> CEMSolver | MPPISolver | GradientPlanner | DirectPlanner:
    """Build a planner by name (`cem` | `mppi` | `grad` | `direct`) with the evaluation recipes' settings.

    Args:
        name: Planner name.
        model: Trained world model.
        horizon: Planned action steps.
        num_samples: Candidate plans per iteration (CEM keeps the best tenth; unused by `grad`).
        n_steps: Optimization iterations.
        max_batch: Candidate rollouts evaluated at once by CEM and MPPI (None: all at once).
        intent_mode: `direct` only: the INTACT goal intent mode the actor was trained with.
        noise_std: `mppi` only: fixed sampling standard deviation for the action perturbations.
    """
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps,
                         max_batch=max_batch)
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps, max_batch=max_batch,
                          noise_std=noise_std)
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps)
    if name == "direct":
        return DirectPlanner(model, horizon=horizon, intent_mode=intent_mode)
    raise ValueError(f"Unknown planner={name!r}")
