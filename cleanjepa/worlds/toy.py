"""Toy square world: the smallest action-conditioned world model task.

The world is a 16x16 RGB image with a black background and one white 4x4 square. Its whole state
is the square's position `pos = (x, y)` in [0, 1]^2, and one frame shows the whole state (no
velocity, obstacles, or distractors). An action `a` in [-1, 1]^2 moves the square directly:

    pos_{t+1} = clamp(pos_t + step_size * clamp(a, -1, 1), 0, 1)

Position convention: `x` is the column (left to right) and `y` the row (top to bottom). The square's
top-left pixel is `round((size - square) * pos)`, so `pos = (0, 0)` puts the square in the top-left
corner, `pos = (1, 1)` in the bottom-right corner, and every position keeps the whole square inside
the image. In pixel units the square's centre is `square / 2 + (size - square) * pos`, before the
rounding to whole pixels. Rounding means a frame pins `pos` down to within half a pixel cell,
`0.5 / (size - square)` per axis (1/24 at the defaults).

Its dataset, random-action episodes in the LeWM HDF5 layout, is on the Hugging Face Hub as
`CleanJepa/toy-square` (`--data CleanJepa/toy-square/toy.h5`); this module is the runtime
environment that `recipes/eval_plan.py --env toy` plans in (`ToyPlanningWorld`).
"""

from __future__ import annotations

import torch

STEP_SIZE = 0.15
IMG_SIZE = 16
SQUARE = 4


def step(pos: torch.Tensor, action: torch.Tensor, step_size: float = STEP_SIZE) -> torch.Tensor:
    """Advance the world by one action.

    Args:
        pos: (..., 2) positions (x, y) in [0, 1].
        action: (..., 2) actions; values outside [-1, 1] are clipped, as an environment would.
        step_size: Distance moved per axis by a full action.

    Returns:
        (..., 2) next positions, clamped to [0, 1].
    """
    return (pos + step_size * action.clamp(-1.0, 1.0)).clamp(0.0, 1.0)


def square_corner(pos: torch.Tensor, size: int = IMG_SIZE, square: int = SQUARE) -> torch.Tensor:
    """Top-left pixel (column, row) of the square: (..., 2) positions -> (..., 2) int64."""
    # floor(v + 0.5) rounds halves up; torch.round rounds them to even, which is less predictable.
    return torch.floor(pos.clamp(0.0, 1.0) * (size - square) + 0.5).long()


def render(
    pos: torch.Tensor, size: int = IMG_SIZE, square: int = SQUARE, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Draw the square at each position.

    Args:
        pos: (..., 2) positions (x, y) in [0, 1].
        size: Image height and width H = W.
        square: Side of the white square in pixels.
        dtype: `torch.uint8` gives values {0, 255}; a float dtype gives {0.0, 1.0}.

    Returns:
        (..., 3, H, W) images, channels first, with all three channels equal.
    """
    corner = square_corner(pos, size, square)  # (..., 2)
    grid = torch.arange(size, device=pos.device)  # (H,)
    x0, y0 = corner[..., 0:1], corner[..., 1:2]  # (..., 1) each
    cols = (grid >= x0) & (grid < x0 + square)  # (..., W)
    rows = (grid >= y0) & (grid < y0 + square)  # (..., H)
    mask = rows.unsqueeze(-1) & cols.unsqueeze(-2)  # (..., H, W)
    mask = mask.unsqueeze(-3).expand(*mask.shape[:-2], 3, size, size)  # (..., 3, H, W)
    white = 255 if dtype == torch.uint8 else 1.0
    return mask.to(dtype) * white


def oracle_action(pos: torch.Tensor, goal: torch.Tensor, step_size: float = STEP_SIZE) -> torch.Tensor:
    """Exact one-step move towards the goal, clipped to the action bounds.

    The move reaches `goal` in one step when every axis is within `step_size`, and otherwise in
    `ceil(max_axis |goal - pos| / step_size)` steps, the fewest possible.

    Args:
        pos: (..., 2) current positions.
        goal: (..., 2) goal positions in [0, 1].
        step_size: Distance moved per axis by a full action.

    Returns:
        (..., 2) actions in [-1, 1].
    """
    return ((goal - pos) / step_size).clamp(-1.0, 1.0)


def sample_tasks(
    n: int, reach_steps: int, step_size: float, threshold: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Start and goal positions for planning, each (n, 2).

    The goal is uniform over the positions within `reach_steps * step_size` of the start on every axis
    (clipped to [0, 1]^2), redrawn while it is within `threshold` of the start, so every goal is
    reachable within `reach_steps` actions (`oracle_action` reaches it) and none is already reached.
    """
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
