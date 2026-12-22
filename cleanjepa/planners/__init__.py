from __future__ import annotations

from cleanjepa.models.hjepa import HJEPAWorldModel
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.direct import DirectPlanner
from cleanjepa.planners.grad import GradientPlanner
from cleanjepa.planners.hjepa import (
    HierarchicalPlanner,
    decreasing_horizon_schedule,
    hierarchical_horizon_schedules,
)
from cleanjepa.planners.lewam import LeWAMPlanner
from cleanjepa.planners.mpc import MPCPolicy
from cleanjepa.planners.mppi import MPPISolver
from cleanjepa.planners.playwm import PlayWMPlanner
from cleanjepa.planners.sphere_wm import (
    CausalSubspace,
    FisherRaoSphereMap,
    RolloutProcrustesRefiner,
    SphereWMPlanner,
    first_hitting_cost,
)

__all__ = [
    "CEMSolver",
    "CausalSubspace",
    "DirectPlanner",
    "FisherRaoSphereMap",
    "GradientPlanner",
    "HierarchicalPlanner",
    "LeWAMPlanner",
    "MPCPolicy",
    "MPPISolver",
    "PlayWMPlanner",
    "RolloutProcrustesRefiner",
    "SphereWMPlanner",
    "build_planner",
    "decreasing_horizon_schedule",
    "first_hitting_cost",
    "hierarchical_horizon_schedules",
]


def build_planner(
    name: str,
    model: JEPAWorldModel | HJEPAWorldModel,
    horizon: int,
    num_samples: int,
    n_steps: int,
    max_batch: int | None = None,
    intent_mode: str = "goal_displacement",
    noise_std: float = 1.0,
    amp: str = "none",
    compile_rollout: bool = False,
    playwm_sigma: float = 0.5,
    playwm_hold: int = 1,
    playwm_score: str = "final",
    seed: int = 0,
    upper_horizon: int | None = None,
    cost_level: int | None = None,
    action_cost_weight: float = 0.0,
    sphere_eps: float = 5e-3,
    sphere_u_done: float = 0.20,
) -> CEMSolver | MPPISolver | GradientPlanner | DirectPlanner | PlayWMPlanner | HierarchicalPlanner | SphereWMPlanner:
    """Build a planner by name (`cem` | `mppi` | `grad` | `direct` | `playwm` | `hjepa` | `sphere_wm`) with the evaluation recipes' settings.

    Args:
        name: Planner name.
        model: Trained world model.
        horizon: Planned action steps.
        num_samples: Candidate plans per iteration (CEM keeps the best tenth; unused by `grad`).
        n_steps: Optimization iterations.
        max_batch: Candidate rollouts evaluated at once by CEM, MPPI, PlayWM, H-JEPA, and Sphere-WM
            (None: all at once).
        intent_mode: `direct` and `sphere_wm`: the INTACT goal intent mode the actor was trained with.
        noise_std: `mppi` only: fixed sampling standard deviation for the action perturbations.
        amp: `cem`, `mppi`, `grad`, `playwm`, `hjepa`, and `sphere_wm`: `none` (default) or `bf16`
            autocast for the model forward, with costs and planner updates in FP32.
        compile_rollout: `cem`, `mppi`, `playwm`, `hjepa`, and `sphere_wm`: compile the batched
            rollout on CUDA. Eager on CPU and unsupported devices.
        playwm_sigma: `playwm` only: noise scale on proposer actions.
        playwm_hold: `playwm` only: steps each noise draw is held.
        playwm_score: `playwm` only: `"final"` or `"min"` critic scoring over the imagined horizon.
        seed: `playwm`, `hjepa`, and `sphere_wm`: RNG seed for candidate initialization/noise.
        upper_horizon: `hjepa` only: planning horizon for levels 2..N (default: `horizon`).
        cost_level: `hjepa` only: Level-1 cost-ladder projection target level.
        action_cost_weight: `hjepa` only: cross-level macro-action MSE weight.
        sphere_eps: `sphere_wm` only: per-step time penalty `eps0` in first-hitting cost `J_reach`.
        sphere_u_done: `sphere_wm` only: per-episode residual-ratio anytime stopping threshold (`0`: off).
    """
    if compile_rollout and name not in ("cem", "mppi", "playwm", "hjepa", "sphere_wm"):
        raise ValueError("compile_rollout applies to the cem, mppi, playwm, hjepa, and sphere_wm planners only")
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps,
                         max_batch=max_batch, amp=amp, compile_rollout=compile_rollout)  # fmt: skip
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps, max_batch=max_batch,
                          noise_std=noise_std, amp=amp, compile_rollout=compile_rollout)  # fmt: skip
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps, amp=amp)
    if name == "direct":
        if amp != "none":
            raise ValueError("amp does not apply to the direct planner, which does not roll out candidates")
        return DirectPlanner(model, horizon=horizon, intent_mode=intent_mode)
    if name == "playwm":
        return PlayWMPlanner(
            model, horizon=horizon, num_samples=num_samples, sigma=playwm_sigma, hold=playwm_hold,
            score=playwm_score, max_batch=max_batch, amp=amp, compile_rollout=compile_rollout, seed=seed,
        )  # fmt: skip
    if name == "hjepa":
        return HierarchicalPlanner(
            model, horizon=horizon, upper_horizon=upper_horizon, num_samples=num_samples, n_steps=n_steps,
            cost_level=cost_level, action_cost_weight=action_cost_weight, max_batch=max_batch, amp=amp,
            compile_rollout=compile_rollout, seed=seed,
        )  # fmt: skip
    if name == "sphere_wm":
        return SphereWMPlanner(
            model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps,
            first_hitting_eps=sphere_eps, u_done=sphere_u_done, intent_mode=intent_mode,
            max_batch=max_batch, amp=amp, compile_rollout=compile_rollout, seed=seed,
        )  # fmt: skip
    raise ValueError(f"Unknown planner={name!r}")
