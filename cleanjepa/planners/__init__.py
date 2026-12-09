from __future__ import annotations

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.direct import DirectPlanner
from cleanjepa.planners.grad import GradientPlanner
from cleanjepa.planners.lewam import LeWAMPlanner
from cleanjepa.planners.mpc import MPCPolicy
from cleanjepa.planners.mppi import MPPISolver
from cleanjepa.planners.playwm import PlayWMPlanner

__all__ = [
    "CEMSolver",
    "DirectPlanner",
    "GradientPlanner",
    "LeWAMPlanner",
    "MPCPolicy",
    "MPPISolver",
    "PlayWMPlanner",
    "build_planner",
]


def build_planner(
    name: str,
    model: JEPAWorldModel,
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
) -> CEMSolver | MPPISolver | GradientPlanner | DirectPlanner | PlayWMPlanner:
    """Build a planner by name (`cem` | `mppi` | `grad` | `direct` | `playwm`) with the evaluation recipes' settings.

    Args:
        name: Planner name.
        model: Trained world model.
        horizon: Planned action steps.
        num_samples: Candidate plans per iteration (CEM keeps the best tenth; unused by `grad`).
        n_steps: Optimization iterations.
        max_batch: Candidate rollouts evaluated at once by CEM, MPPI, and PlayWM (None: all at once).
        intent_mode: `direct` only: the INTACT goal intent mode the actor was trained with.
        noise_std: `mppi` only: fixed sampling standard deviation for the action perturbations.
        amp: `cem`, `mppi`, `grad`, and `playwm` only: `none` (default) or `bf16` autocast for the
            model forward, with costs and planner updates in FP32.
        compile_rollout: `cem` and `mppi` only: compile the batched rollout on CUDA. Eager on CPU
            and unsupported devices.
        playwm_sigma: `playwm` only: noise scale on proposer actions.
        playwm_hold: `playwm` only: steps each noise draw is held.
        playwm_score: `playwm` only: `"final"` or `"min"` critic scoring over the imagined horizon.
        seed: `playwm` only: RNG seed for candidate noise.
    """
    if compile_rollout and name not in ("cem", "mppi"):
        raise ValueError("compile_rollout applies to the cem and mppi planners only")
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
            score=playwm_score, max_batch=max_batch, amp=amp, seed=seed,
        )  # fmt: skip
    raise ValueError(f"Unknown planner={name!r}")
