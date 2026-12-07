"""Runtime environments with exact dynamics, for closed-loop planning evaluation (reset, step, render).

`planning` wraps each world as a batch of planning tasks with one interface (`PlanningWorld`), so
`recipes/eval_plan.py` evaluates every world with the same loop; `swm` does the same for
stable-worldmodel environments. Datasets are not generated here: they are downloaded from the Hugging
Face Hub (`cleanjepa.data`).
"""

from __future__ import annotations

from cleanjepa.worlds.grid9 import Grid9World
from cleanjepa.worlds.planning import (
    Grid9PlanningWorld,
    LookupPolicy,
    PlanningWorld,
    RandomPolicy,
    ToyPlanningWorld,
    thumbnails,
)
from cleanjepa.worlds.swm import SwmPlanningWorld
from cleanjepa.worlds.toy import oracle_action, render, step

__all__ = [
    "Grid9PlanningWorld",
    "Grid9World",
    "LookupPolicy",
    "PlanningWorld",
    "RandomPolicy",
    "SwmPlanningWorld",
    "ToyPlanningWorld",
    "oracle_action",
    "render",
    "step",
    "thumbnails",
]
