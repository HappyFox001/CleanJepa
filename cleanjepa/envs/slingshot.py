"""Slingshot Courier: a small 2D space-delivery game for testing action-conditioned world models.

The player steers a courier ship with continuous thrust and must come to rest inside a target ring.
Each episode draws a new layout, and four levels add one difficulty each:

    1 drift      no friction; the ship starts drifting, so one frame cannot show its velocity
    2 gravity    1-2 planets bend the trajectory and crash the ship on contact
    3 asteroids  static asteroids block straight paths, so the ship must plan around them
    4 starfield  background stars flicker at random every frame (a visual distractor)

Everything is batched pure PyTorch, so data can be generated and rendered on the GPU. The same
constants drive the playable web version (`web/slingshot/physics.js`), so keep them in sync with
that page.

Randomness: every random draw uses the given `torch.Generator` on that generator's own device and
is then moved to the game's device, so a CPU generator with a fixed seed gives the same layouts,
starts, and flicker on any device.

World-model evaluation follows the LeWM protocol (plan towards a goal frame with model predictive
control, and surprise on physically impossible transitions); see `recipes/eval_slingshot.py`. The
game has no official counterpart.

Shapes: B = batch of games, P = planets, K = asteroids, S = stars, H x W = image size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

LEVELS = {1: "drift", 2: "gravity", 3: "asteroids", 4: "starfield"}

# Physics, in world units (the play field is [0, 1]^2) per physics step.
THRUST = 0.0015  # Velocity change per step at full thrust.
MAX_SPEED = 0.04
WALL = 0.03  # The ship stops at this margin instead of leaving the field.
SHIP_RADIUS = 0.025
GRAVITY = 0.6  # Planet strength: gravity at distance d is GRAVITY * THRUST * R^2 / (d^2 + R^2)^(3/2) * d.
START_SPEED = 0.008  # The initial drift is drawn uniformly up to this speed.
TARGET_RADIUS = 0.05
SUCCESS_DISTANCE = 0.04
SUCCESS_SPEED = 0.004
FRAMESKIP = 5  # Physics steps per observed frame (one "macro step").
MAX_PLANETS, MAX_ASTEROIDS, NUM_STARS = 2, 5, 28

# Palette (RGB in [0, 1]): a cyanotype star chart.
SPACE = (0.059, 0.137, 0.251)  # Prussian blue
SPACE_EDGE = (0.031, 0.086, 0.176)
PLANET_COLORS = ((0.941, 0.651, 0.369), (0.725, 0.639, 0.890))  # apricot, lilac
ASTEROID = (0.420, 0.478, 0.600)  # slate
TARGET = (0.498, 0.878, 0.761)  # mint
SHIP = (1.000, 0.957, 0.863)  # cream
FLAME = (1.000, 0.702, 0.278)  # amber
STAR = (0.812, 0.890, 1.000)


def _rand(gen: torch.Generator | None, device: torch.device, *shape: int) -> torch.Tensor:
    """Uniform [0, 1) draws on the generator's device, moved to `device` (see the module docstring)."""
    source = gen.device if gen is not None else device
    return torch.rand(*shape, generator=gen, device=source).to(device)


def _randn(gen: torch.Generator | None, device: torch.device, *shape: int) -> torch.Tensor:
    """Standard normal draws on the generator's device, moved to `device`."""
    source = gen.device if gen is not None else device
    return torch.randn(*shape, generator=gen, device=source).to(device)


@dataclass(frozen=True)
class Layout:
    """Static part of a batch of games. Unused planets and asteroids have radius 0.

    Attributes:
        level: (B,) level number in 1..4.
        planets: (B, P, 3) as (x, y, radius).
        asteroids: (B, K, 3) as (x, y, radius).
        target: (B, 2) target ring centre.
        stars: (B, S, 2) background star positions.
    """

    level: torch.Tensor
    planets: torch.Tensor
    asteroids: torch.Tensor
    target: torch.Tensor
    stars: torch.Tensor

    def index(self, idx: torch.Tensor) -> Layout:
        """Select or repeat games along the batch axis."""
        return Layout(*(getattr(self, f)[idx] for f in ("level", "planets", "asteroids", "target", "stars")))


@dataclass(frozen=True)
class State:
    """Dynamic part of a batch of games: pos and vel are (B, 2); crashed is a (B,) bool."""

    pos: torch.Tensor
    vel: torch.Tensor
    crashed: torch.Tensor


def _place(
    B: int,
    clearance: list[tuple[torch.Tensor, torch.Tensor]],
    radius: torch.Tensor,
    margin: float,
    gen: torch.Generator,
    device: torch.device,
    tries: int = 64,
) -> torch.Tensor:
    """Sample one centre per game that keeps `radius + margin` clear of earlier objects.

    Args:
        clearance: (centres (B, M, 2), radii (B, M)) pairs of objects already placed.
        radius: (B,) radius of the new object.

    Returns:
        (B, 2) centres. Games where every try failed keep their last candidate; callers only use
        this for layouts with enough free space that this is vanishingly rare.
    """
    lo = WALL + radius[:, None, None]
    cand = lo + _rand(gen, device, B, tries, 2) * (1 - 2 * lo)
    ok = torch.ones(B, tries, dtype=torch.bool, device=device)
    for centres, radii in clearance:
        dist = (cand[:, :, None] - centres[:, None]).norm(dim=-1)  # (B, tries, M)
        need = radii[:, None] + radius[:, None, None] + margin
        ok &= ((dist >= need) | (radii[:, None] <= 0)).all(dim=-1)
    first = torch.where(ok.any(dim=1), ok.float().argmax(dim=1), torch.full((B,), tries - 1, device=device))
    return cand[torch.arange(B, device=device), first]


def sample_layouts(
    level: torch.Tensor, gen: torch.Generator | None = None, device: torch.device | str = "cpu"
) -> Layout:
    """Draw random layouts for (B,) levels.

    Args:
        level: (B,) level numbers in 1..4.
        gen: Random generator (default: a CPU generator seeded with 0). The same generator state
            gives the same layouts.
        device: Device of the returned tensors.

    Returns:
        A Layout of B games on `device`.
    """
    device = torch.device(device)
    level = level.to(device)
    B = level.size(0)
    gen = gen if gen is not None else torch.Generator().manual_seed(0)

    def uniform(lo: float, hi: float, *shape: int) -> torch.Tensor:
        return lo + (hi - lo) * _rand(gen, device, B, *shape)

    target = _place(B, [], torch.full((B,), TARGET_RADIUS, device=device), 0.0, gen, device)
    placed = [(target[:, None], torch.full((B, 1), TARGET_RADIUS, device=device))]

    n_planets = torch.where(level >= 2, 1 + (uniform(0, 1) < 0.5).long(), 0)
    planets = torch.zeros(B, MAX_PLANETS, 3, device=device)
    for i in range(MAX_PLANETS):
        r = uniform(0.06, 0.10) * (n_planets > i)
        planets[:, i, :2] = _place(B, placed, r, 0.08, gen, device)
        planets[:, i, 2] = r
        placed.append((planets[:, i : i + 1, :2], planets[:, i : i + 1, 2]))

    drawn = torch.randint(3, MAX_ASTEROIDS + 1, (B,), generator=gen, device=gen.device).to(device)
    n_asteroids = torch.where(level >= 3, drawn, 0)
    asteroids = torch.zeros(B, MAX_ASTEROIDS, 3, device=device)
    for i in range(MAX_ASTEROIDS):
        r = uniform(0.03, 0.05) * (n_asteroids > i)
        asteroids[:, i, :2] = _place(B, placed, r, 0.06, gen, device)
        asteroids[:, i, 2] = r
        placed.append((asteroids[:, i : i + 1, :2], asteroids[:, i : i + 1, 2]))

    stars = _rand(gen, device, B, NUM_STARS, 2)
    return Layout(level, planets, asteroids, target, stars)


def sample_starts(layout: Layout, gen: torch.Generator, min_target_distance: float = 0.3) -> State:
    """Draw clear starts at least `min_target_distance` from the target, with a random drift.

    Returns:
        A State with pos and vel (B, 2) on the layout's device; the drift speed is uniform in
        [0, START_SPEED) and its direction uniform.
    """
    B, device = layout.level.size(0), layout.level.device
    obstacles = [
        (layout.planets[..., :2], layout.planets[..., 2]),
        (layout.asteroids[..., :2], layout.asteroids[..., 2]),
        (layout.target[:, None], torch.full((B, 1), min_target_distance - SHIP_RADIUS, device=device)),
    ]
    pos = _place(B, obstacles, torch.full((B,), SHIP_RADIUS, device=device), 0.05, gen, device)
    angle = _rand(gen, device, B) * 2 * math.pi
    speed = _rand(gen, device, B) * START_SPEED
    vel = speed[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
    return State(pos, vel, torch.zeros(B, dtype=torch.bool, device=device))


def gravity(pos: torch.Tensor, planets: torch.Tensor) -> torch.Tensor:
    """Softened gravity at (B, 2) positions from (B, P, 3) planets; radius-0 planets add nothing.

    Returns:
        (B, 2) velocity change per physics step.
    """
    delta = planets[..., :2] - pos[:, None]  # (B, P, 2)
    radius = planets[..., 2]
    # Mass grows with R^2, so every planet pulls with the same strength at its surface (below full thrust).
    gm = GRAVITY * THRUST * radius.square()
    # Softening by the radius keeps the force finite; the ship crashes before reaching the centre.
    denom = (delta.square().sum(-1) + radius.square()).clamp_min(1e-8).pow(1.5)
    return (gm / denom)[..., None].mul(delta).sum(dim=1)


def step(state: State, layout: Layout, action: torch.Tensor) -> State:
    """Advance one physics step (semi-implicit Euler: velocity first, then position).

    Args:
        state: Current state of B games.
        layout: Their layouts.
        action: (B, 2) thrust; thrust outside the unit disc is scaled back onto it.

    Returns:
        The next State. Walls zero the velocity component that hits them; touching a planet or
        an asteroid crashes the ship, which then never moves again.
    """
    action = action / action.norm(dim=-1, keepdim=True).clamp_min(1.0)
    vel = state.vel + THRUST * action + gravity(state.pos, layout.planets)
    vel = vel * (MAX_SPEED / vel.norm(dim=-1, keepdim=True).clamp_min(MAX_SPEED))
    pos = state.pos + vel

    # Walls stop the ship instead of ending the game.
    hit_wall = (pos < WALL) | (pos > 1 - WALL)
    pos = pos.clamp(WALL, 1 - WALL)
    vel = torch.where(hit_wall, torch.zeros_like(vel), vel)

    def touches(objects: torch.Tensor) -> torch.Tensor:
        dist = (pos[:, None] - objects[..., :2]).norm(dim=-1)
        return ((dist < objects[..., 2] + 0.5 * SHIP_RADIUS) & (objects[..., 2] > 0)).any(dim=1)

    crashed = state.crashed | touches(layout.planets) | touches(layout.asteroids)
    # A crashed ship stays where it was hit and never moves again.
    pos = torch.where(state.crashed[:, None], state.pos, pos)
    vel = torch.where(crashed[:, None], torch.zeros_like(vel), vel)
    return State(pos, vel, crashed)


def macro_step(state: State, layout: Layout, actions: torch.Tensor) -> State:
    """Apply FRAMESKIP physics steps. actions: (B, FRAMESKIP, 2), one thrust per physics step."""
    for i in range(actions.size(1)):
        state = step(state, layout, actions[:, i])
    return state


def is_success(state: State, layout: Layout) -> torch.Tensor:
    """(B,) True when the ship rests inside the target ring and has not crashed."""
    near = (state.pos - layout.target).norm(dim=-1) < SUCCESS_DISTANCE
    slow = state.vel.norm(dim=-1) < SUCCESS_SPEED
    return near & slow & ~state.crashed


def goal_state(layout: Layout) -> State:
    """The ship at rest in the centre of the target ring, used to render goal images."""
    zeros = torch.zeros_like(layout.target)
    return State(layout.target.clone(), zeros, torch.zeros_like(layout.level, dtype=torch.bool))


def render(
    state: State,
    layout: Layout,
    size: int = 64,
    thrust: torch.Tensor | None = None,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw RGB frames with anti-aliased edges.

    Args:
        state: State of B games.
        layout: Their layouts.
        size: Image height and width (H = W = size).
        thrust: Optional (B, 2) last thrust, drawn as an exhaust flame behind the ship.
        gen: Generator for level-4 star flicker. The flicker is redrawn on every call.

    Returns:
        (B, 3, H, W) float frames in [0, 1]; image row 0 is the top of the field (y = 1).
    """
    B, device = state.pos.size(0), state.pos.device
    px = 1.0 / size
    coords = (torch.arange(size, device=device) + 0.5) * px
    # (1, 1, H, W) grids; image row 0 is the top of the field (y = 1).
    gx = coords.view(1, 1, 1, size)
    gy = (1 - coords).view(1, 1, size, 1)

    def dist(centres: torch.Tensor) -> torch.Tensor:  # (B, M, 2) -> (B, M, H, W)
        return ((gx - centres[..., 0, None, None]).square() + (gy - centres[..., 1, None, None]).square()).sqrt()

    def disc(d: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return ((r[..., None, None] - d) / px + 0.5).clamp(0, 1) * (r[..., None, None] > 0)

    def paint(img: torch.Tensor, alpha: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
        return img * (1 - alpha[:, None]) + alpha[:, None] * color

    def rgb(c: tuple[float, float, float]) -> torch.Tensor:
        return torch.tensor(c, device=device).view(1, 3, 1, 1)

    # Background: a soft vignette from the centre to the edges.
    edge = ((gx - 0.5).square() + (gy - 0.5).square()).sqrt().clamp(max=0.71) / 0.71
    img = rgb(SPACE) + (rgb(SPACE_EDGE) - rgb(SPACE)) * edge.square()
    img = img.expand(B, 3, size, size).clone()

    # Stars: faint and steady, except on level 4, where each star's brightness flickers every frame.
    flicker = (layout.level == 4).float()[:, None]
    noise = _rand(gen, device, B, NUM_STARS)
    brightness = 0.22 * (1 - flicker) + flicker * noise
    star = disc(dist(layout.stars), torch.full((B, NUM_STARS), 0.6 * px, device=device))
    img = paint(img, (star * brightness[..., None, None]).amax(dim=1), rgb(STAR))

    # Target ring.
    d_target = dist(layout.target[:, None])[:, 0]
    ring = (1.25 - (d_target - TARGET_RADIUS).abs() / px).clamp(0, 1)
    img = paint(img, 0.9 * ring, rgb(TARGET))

    # Planets and asteroids, shaded with light from the upper left.
    def shaded(objects: torch.Tensor, colors: list[torch.Tensor]) -> None:
        nonlocal img
        d = dist(objects[..., :2])
        alpha = disc(d, objects[..., 2])
        r = objects[..., 2, None, None].clamp_min(1e-6)
        nx = (gx - objects[..., 0, None, None]) / r
        ny = (gy - objects[..., 1, None, None]) / r
        light = (0.85 + 0.35 * (-0.6 * nx + 0.8 * ny).clamp(-1, 1)).clamp(0.45, 1.2)
        for i, color in enumerate(colors):
            img = paint(img, alpha[:, i], (color * light[:, i, None]).clamp(0, 1))

    shaded(layout.planets, [rgb(c) for c in PLANET_COLORS])
    shaded(layout.asteroids, [rgb(ASTEROID)] * MAX_ASTEROIDS)

    # Exhaust flame opposite to the thrust, then the ship on top.
    if thrust is not None:
        strength = thrust.norm(dim=-1).clamp(max=1)
        direction = thrust / thrust.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        flame_pos = state.pos - direction * SHIP_RADIUS * 1.35
        flame = disc(dist(flame_pos[:, None]), (0.6 * SHIP_RADIUS * strength)[:, None])[:, 0]
        img = paint(img, flame * (strength[:, None, None] > 0.05), rgb(FLAME))
    ship_color = torch.where(state.crashed[:, None, None, None], rgb(ASTEROID), rgb(SHIP))
    ship = disc(dist(state.pos[:, None]), torch.full((B, 1), SHIP_RADIUS, device=device))[:, 0]
    return paint(img, ship, ship_color).clamp(0, 1)


def rollout_cost(state: State, layout: Layout, plans: torch.Tensor) -> torch.Tensor:
    """Simulate (B, horizon, 2) plans of one thrust per macro step and score them (lower is better).

    The score is the best distance-plus-speed reached at any macro step, so a plan that arrives and
    stops early is not punished for later steps, plus a large penalty for crashing.
    """
    best = torch.full((plans.size(0),), float("inf"), device=plans.device)
    for t in range(plans.size(1)):
        state = macro_step(state, layout, plans[:, t, None].expand(-1, FRAMESKIP, -1))
        dist = (state.pos - layout.target).norm(dim=-1)
        best = torch.minimum(best, dist + 10.0 * state.vel.norm(dim=-1))
    return best + 5.0 * state.crashed.float()


@torch.no_grad()
def oracle_action(
    state: State,
    layout: Layout,
    gen: torch.Generator,
    horizon: int = 8,
    samples: int = 256,
    elites: int = 24,
    iters: int = 6,
) -> torch.Tensor:
    """Plan with the true simulator (CEM over constant-per-macro-step thrust) and return (B, 2).

    This is the reference "oracle" for evaluation: a strong planner with exact dynamics, so a
    layout it cannot solve is a hard layout rather than a model failure. It is not guaranteed to be
    optimal.

    Args:
        state: Current state of B games.
        layout: Their layouts.
        gen: Generator for the CEM noise.
        horizon: Planned macro steps.
        samples: Candidate plans per game per iteration (S).
        elites: Plans kept per iteration (at most `samples`).
        iters: CEM iterations.

    Returns:
        (B, 2) thrust to hold for the next macro step.
    """
    B, device = state.pos.size(0), state.pos.device
    elites = min(elites, samples)
    idx = torch.arange(B, device=device).repeat_interleave(samples)
    sub_state = State(state.pos[idx], state.vel[idx], state.crashed[idx])
    sub_layout = layout.index(idx)
    mean = torch.zeros(B, horizon, 2, device=device)
    std = torch.full((B, horizon, 2), 0.8, device=device)
    for _ in range(iters):
        noise = _randn(gen, device, B, samples, horizon, 2)
        plans = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
        cost = rollout_cost(sub_state, sub_layout, plans.reshape(B * samples, horizon, 2)).view(B, samples)
        top = cost.topk(elites, dim=1, largest=False).indices
        chosen = plans[torch.arange(B, device=device)[:, None], top]  # (B, elites, horizon, 2)
        mean, std = chosen.mean(dim=1), chosen.std(dim=1).clamp_min(0.05)
    return chosen[:, 0, 0]  # First thrust of the best plan from the last iteration.


def with_teleport(state: State, offset: torch.Tensor) -> State:
    """Move the ship by a (B, 2) offset, clamped to the walls, keeping its velocity.

    This is a physically impossible transition, used to test whether a world model is surprised.
    """
    return replace(state, pos=(state.pos + offset).clamp(WALL, 1 - WALL))
