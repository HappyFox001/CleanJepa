from __future__ import annotations

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.grad import GradientPlanner
from cleanjepa.planners.lewam import LeWAMPlanner
from cleanjepa.planners.mpc import MPCPolicy
from cleanjepa.planners.mppi import MPPISolver

__all__ = ["CEMSolver", "GradientPlanner", "LeWAMPlanner", "MPCPolicy", "MPPISolver", "build_planner"]


def build_planner(
    name: str,
    model: JEPAWorldModel,
    horizon: int,
    num_samples: int,
    n_steps: int,
    max_batch: int | None = None,
) -> CEMSolver | MPPISolver | GradientPlanner:
    """Build a planner by name (`cem` | `mppi` | `grad`) with the evaluation recipes' settings.

    Args:
        name: Planner name.
        model: Trained world model.
        horizon: Planned action steps.
        num_samples: Candidate plans per iteration (CEM keeps the best tenth; unused by `grad`).
        n_steps: Optimization iterations.
        max_batch: Candidate rollouts evaluated at once by CEM and MPPI (None: all at once).
    """
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps,
                         max_batch=max_batch)
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps, max_batch=max_batch)
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps)
    raise ValueError(f"Unknown planner={name!r}")
