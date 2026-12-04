"""Grid9: six 9x9 grid worlds (L0-L5) for action-conditioned world models.

Each level adds one difficulty to the same small world, so a model trains in minutes and a failure
points to one cause:

    L0 empty        plain movement
    L1 maze         two full-height walls (column 3, doorway at row 1; column 5, doorway at row 7)
    L2 distractor   the L1 maze plus exogenous motion: every background cell gets a random RGB
                    offset in [-45, 45] each step, and a 2x2-cell red square drifts at 0.22 cells
                    per step, its heading jittered by N(0, 0.12) rad, bouncing off the borders
    L3 push         one green block; moving into it pushes it one cell if the cell behind it is free,
                    otherwise neither moves (a block pushed against an edge cannot be pulled back)
    L4 stochastic   every non-stay move slips with probability 0.5 to its clockwise rotation
                    (up -> right -> down -> left -> up), so each move has two outcomes
    L5 wind         a hidden wind, one of the 4 directions per episode; after every move it pushes
                    the agent one more cell with probability 0.3, if that cell is free

Frames are 72x72 RGB, 8x8 pixels per cell. Actions are 5 discrete moves (stay, up, down, left,
right), stored in the datasets as `(d_row, d_col)` vectors; `to_discrete` maps a continuous action
in [-1, 1]^2 to the dominant axis, or to stay when both components are below 0.25. Positions are
`(row, col)` from the top-left cell.

The datasets are on the Hugging Face Hub as `CleanJepa/grid9-l0-empty`, `-l1-maze`,
`-l2-distractor`, `-l3-push`, `-l4-stochastic` and `-l5-wind` (1000 episodes x 60 frames each, in
the LeWM HDF5 layout), each with the NumPy generator that wrote it. This module implements the same
worlds in PyTorch, batched, for planning evaluation (`recipes/eval_plan.py --env grid9-<level>`):
`Grid9World.render` draws the same pixels as the generator for the same state, but the random draws
(slips, wind, distractors) come from a torch generator, so it does not replay the datasets' episodes.
"""

from __future__ import annotations

from collections import deque

import torch

LEVELS = ("l0", "l1", "l2", "l3", "l4", "l5")
GRID = 9
CELL = 8
IMG_SIZE = GRID * CELL  # 72

# Discrete actions 0..4: stay, up, down, left, right, as (d_row, d_col).
ACTIONS = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long)
CLOCKWISE = torch.tensor([0, 4, 3, 1, 2], dtype=torch.long)  # up->right, down->left, left->up, right->down

BACKGROUND, GRID_LINE = 235, 210
WALL_RGB = (45, 52, 64)
AGENT_RGB = (38, 110, 235)
BLOCK_RGB = (46, 175, 92)
DISTRACTOR_RGB = (230, 75, 55)


def walls(level: str) -> torch.Tensor:
    """(9, 9) bool wall mask of a level: the S-maze for L1 and L2, empty otherwise."""
    w = torch.zeros(GRID, GRID, dtype=torch.bool)
    if level in ("l1", "l2"):
        w[:, 3] = True
        w[1, 3] = False
        w[:, 5] = True
        w[7, 5] = False
    return w


def to_discrete(action: torch.Tensor, deadzone: float = 0.25) -> torch.Tensor:
    """Map continuous `(d_row, d_col)` actions to discrete moves: (..., 2) float -> (...,) long.

    The dominant axis wins (rows on a tie); both components below `deadzone` in magnitude is stay.
    """
    dr, dc = action[..., 0], action[..., 1]
    rows = torch.where(dr < 0, 1, 2)
    cols = torch.where(dc < 0, 3, 4)
    move = torch.where(dr.abs() >= dc.abs(), rows, cols)
    return torch.where(torch.maximum(dr.abs(), dc.abs()) < deadzone, 0, move).long()


def shortest_paths(level: str) -> torch.Tensor:
    """Exact shortest-path lengths between cells, by breadth-first search over the walls.

    Returns:
        (81, 81) float distances indexed by `row * 9 + col`; inf to or from a wall cell. The block
        (L3), slips (L4) and wind (L5) are ignored: this is the number of unobstructed moves.
    """
    w = walls(level).tolist()
    dist = torch.full((GRID * GRID, GRID * GRID), float("inf"))
    for start in range(GRID * GRID):
        if w[start // GRID][start % GRID]:
            continue
        dist[start, start] = 0
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            r, c = divmod(cur, GRID)
            for dr, dc in ACTIONS[1:].tolist():
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID and 0 <= nc < GRID and not w[nr][nc] and dist[start, nr * GRID + nc] == float("inf"):
                    dist[start, nr * GRID + nc] = dist[start, cur] + 1
                    queue.append(nr * GRID + nc)
    return dist


def _circle() -> torch.Tensor:
    """(8, 8) bool agent disc inside a cell."""
    yy, xx = torch.meshgrid(torch.arange(CELL, dtype=torch.float64), torch.arange(CELL, dtype=torch.float64), indexing="ij")
    return (yy - 3.5) ** 2 + (xx - 3.5) ** 2 <= 3.1**2


class Grid9World:
    """A batch of B independent Grid9 worlds of one level.

    State (all on the CPU): `agent` (B, 2) long, `block` (B, 2) long (L3), `wind` (B,) long action
    index 1..4 (L5), and the L2 distractors `slow` (B, 2) float top-left position in cells, `vel`
    (B, 2) float cells per step, `flicker` (B, 9, 9, 3) long RGB offsets.

    Args:
        level: One of `LEVELS`.
        batch_size: B.
        generator: Source of every random draw (start states, slips, wind, distractors).
        slip_prob: L4 slip probability.
        wind_prob: L5 probability that the wind acts after a move.
    """

    def __init__(
        self,
        level: str,
        batch_size: int,
        generator: torch.Generator | None = None,
        slip_prob: float = 0.5,
        wind_prob: float = 0.3,
    ):
        if level not in LEVELS:
            raise ValueError(f"Unknown level {level!r}; expected one of {LEVELS}")
        self.level, self.batch_size = level, batch_size
        self.gen = generator if generator is not None else torch.Generator().manual_seed(0)
        self.slip_prob, self.wind_prob = slip_prob, wind_prob
        self.walls = walls(level)
        self.free = (~self.walls).flatten().nonzero().squeeze(1)  # Free cell indices row * 9 + col.
        B = batch_size
        self.agent = torch.full((B, 2), 4, dtype=torch.long)
        self.block = torch.tensor([4, 5]).repeat(B, 1)
        self.wind = torch.ones(B, dtype=torch.long)
        self.slow = torch.ones(B, 2)
        self.vel = torch.zeros(B, 2)
        self.flicker = torch.zeros(B, GRID, GRID, 3, dtype=torch.long)

    def _cells(self, n: int, choices: torch.Tensor) -> torch.Tensor:
        """n uniform cells from `choices` (cell indices) -> (n, 2) (row, col)."""
        idx = choices[torch.randint(len(choices), (n,), generator=self.gen)]
        return torch.stack([idx // GRID, idx % GRID], dim=1)

    def reset(self) -> Grid9World:
        """Draw uniform start states: the agent on a free cell (in L3 not on the block, which starts
        on an interior cell, rows and columns 1-7), a uniform wind (L5), and the distractors (L2)."""
        B = self.batch_size
        if self.level == "l3":
            self.block = torch.randint(1, GRID - 1, (B, 2), generator=self.gen)
            self.agent = self._cells(B, self.free)
            clash = (self.agent == self.block).all(dim=1)
            while clash.any():
                self.agent[clash] = self._cells(int(clash.sum()), self.free)
                clash = (self.agent == self.block).all(dim=1)
        else:
            self.agent = self._cells(B, self.free)
        self.wind = torch.randint(1, 5, (B,), generator=self.gen)
        self.slow = 0.5 + (GRID - 2) * torch.rand(B, 2, generator=self.gen)  # Uniform in [0.5, 7.5).
        angle = 2 * torch.pi * torch.rand(B, generator=self.gen)
        self.vel = 0.22 * torch.stack([angle.cos(), angle.sin()], dim=1)
        self.flicker = torch.randint(-45, 46, (B, GRID, GRID, 3), generator=self.gen)
        return self

    def clone(self) -> Grid9World:
        """A copy with its own state that shares the random generator."""
        out = Grid9World(self.level, self.batch_size, self.gen, self.slip_prob, self.wind_prob)
        for k in ("agent", "block", "wind", "slow", "vel", "flicker"):
            setattr(out, k, getattr(self, k).clone())
        return out

    def assign(self, mask: torch.Tensor, other: Grid9World) -> None:
        """Copy the state of `other` into the worlds where `mask` (B,) is true."""
        for k in ("agent", "block", "wind", "slow", "vel", "flicker"):
            getattr(self, k)[mask] = getattr(other, k)[mask]

    def target(self) -> torch.Tensor:
        """(B, 2) the cell a planning goal is about: the block in L3, the agent otherwise."""
        return self.block if self.level == "l3" else self.agent

    def _free(self, cell: torch.Tensor) -> torch.Tensor:
        """(B, 2) cells -> (B,) bool: on the board and not a wall."""
        inside = ((cell >= 0) & (cell < GRID)).all(dim=1)
        r, c = cell[:, 0].clamp(0, GRID - 1), cell[:, 1].clamp(0, GRID - 1)
        return inside & ~self.walls[r, c]

    def step(self, action: torch.Tensor, active: torch.Tensor | None = None) -> None:
        """Advance the worlds by one discrete action each.

        Args:
            action: (B,) long moves 0..4 (see `to_discrete` for continuous actions).
            active: (B,) bool; inactive worlds keep their state (default: all active).
        """
        B = self.batch_size
        action = action.long().cpu()
        # Every draw is made for the whole batch, so a world's randomness does not depend on others.
        slip = torch.rand(B, generator=self.gen) < self.slip_prob
        gust = torch.rand(B, generator=self.gen) < self.wind_prob
        jitter = 0.12 * torch.randn(B, generator=self.gen)
        flicker = torch.randint(-45, 46, (B, GRID, GRID, 3), generator=self.gen)
        before = self.clone()

        if self.level == "l4":
            action = torch.where(slip & (action != 0), CLOCKWISE[action], action)
        delta = ACTIONS[action]
        nxt = self.agent + delta
        if self.level == "l3":
            hits = (nxt == self.block).all(dim=1)
            pushed = self.block + delta
            push = hits & self._free(pushed)
            self.block = torch.where(push[:, None], pushed, self.block)
            moves = torch.where(hits, push, self._free(nxt))
        else:
            moves = self._free(nxt)
        self.agent = torch.where(moves[:, None], nxt, self.agent)
        if self.level == "l5":
            blown = self.agent + ACTIONS[self.wind]
            self.agent = torch.where((gust & self._free(blown))[:, None], blown, self.agent)
        if self.level == "l2":
            cos, sin = jitter.cos(), jitter.sin()
            vel = torch.stack([cos * self.vel[:, 0] - sin * self.vel[:, 1], sin * self.vel[:, 0] + cos * self.vel[:, 1]], 1)
            slow = self.slow + vel
            out = (slow < 0) | (slow > GRID - 2)
            self.vel = torch.where(out, -vel, vel)
            self.slow = slow.clamp(0, GRID - 2)
            self.flicker = flicker
        if active is not None:
            self.assign(~active.cpu(), before)

    def render(self) -> torch.Tensor:
        """Draw the worlds: (B, 3, 72, 72) uint8."""
        B = self.batch_size
        img = torch.full((B, IMG_SIZE, IMG_SIZE, 3), BACKGROUND, dtype=torch.long)
        img[:, ::CELL] = GRID_LINE
        img[:, :, ::CELL] = GRID_LINE
        if self.level == "l2":
            img = (img + self.flicker.repeat_interleave(CELL, 1).repeat_interleave(CELL, 2)).clamp(0, 255)
        wall_px = self.walls.repeat_interleave(CELL, 0).repeat_interleave(CELL, 1)  # (72, 72)
        img[:, wall_px] = torch.tensor(WALL_RGB)
        px = torch.arange(IMG_SIZE)
        if self.level == "l2":
            # Drawn over the walls and under the agent; round() rounds halves to even, as Python does.
            top = (self.slow * CELL).round().long().clamp(0, IMG_SIZE - 2 * CELL)  # (B, 2) pixels
            rows = (px >= top[:, :1]) & (px < top[:, :1] + 2 * CELL)  # (B, 72)
            cols = (px >= top[:, 1:]) & (px < top[:, 1:] + 2 * CELL)
            img[rows[:, :, None] & cols[:, None, :]] = torch.tensor(DISTRACTOR_RGB)
        if self.level == "l3":
            top = self.block * CELL
            rows = (px > top[:, :1]) & (px < top[:, :1] + CELL - 1)  # Inset by one pixel per side.
            cols = (px > top[:, 1:]) & (px < top[:, 1:] + CELL - 1)
            img[rows[:, :, None] & cols[:, None, :]] = torch.tensor(BLOCK_RGB)
        dy = px - self.agent[:, :1] * CELL  # (B, 72) pixel offsets inside the agent's cell
        dx = px - self.agent[:, 1:] * CELL
        inside = ((dy >= 0) & (dy < CELL))[:, :, None] & ((dx >= 0) & (dx < CELL))[:, None, :]
        disc = _circle()[dy.clamp(0, CELL - 1)[:, :, None], dx.clamp(0, CELL - 1)[:, None, :]]  # (B, 72, 72)
        img[inside & disc] = torch.tensor(AGENT_RGB)
        return img.to(torch.uint8).permute(0, 3, 1, 2).contiguous()  # (B, H, W, 3) -> (B, 3, H, W)


def sample_tasks(
    level: str, n: int, walk: int, min_dist: int, generator: torch.Generator, tries: int = 1000
) -> tuple[Grid9World, Grid9World]:
    """Start and goal worlds for planning, B = n each.

    Each start is a uniform start state (`Grid9World.reset`); its goal is the state after `walk`
    uniform non-stay moves under the level's own dynamics. A task whose goal `target()` is less than
    `min_dist` cells (L1) from the start's is redrawn, start and walk, up to `tries` times (then the
    last draw is kept).
    """
    start = Grid9World(level, n, generator)
    goal = start.clone()
    todo = torch.ones(n, dtype=torch.bool)
    for attempt in range(tries):
        drawn = Grid9World(level, n, generator).reset()
        walked = drawn.clone()
        for _ in range(walk):
            walked.step(torch.randint(1, 5, (n,), generator=generator))
        far = (walked.target() - drawn.target()).abs().sum(dim=1) >= min_dist
        take = todo & (far | (attempt == tries - 1))
        start.assign(take, drawn)
        goal.assign(take, walked)
        todo &= ~take
        if not todo.any():
            break
    return start, goal
