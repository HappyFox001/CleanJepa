"""PlayWM goal-conditioned steps-to-goal critic and action proposer for JEPA world models.

PlayWM (Alchaer, 2026, https://github.com/halcdev/playwm) replaces L2 latent distance during
planning with a learned steps-to-goal critic trained by Goal-Conditioned Implicit V-Learning
(GCIVL, OGBench) and amortizes candidate generation with an advantage-weighted regression (AWR)
action proposer:

    V_1, V_2 = GoalValueCritic.twins(z_s, z_g)          twin MLP values, reward -1 per step
    d(s, g)  = log(clamp(1 + (1 - gamma) V, 1e-6, 1)) / log(gamma)
    a_hat    = ActionProposer(z_prev, z_cur, z_goal)    goal-conditioned policy (AWR)

These modules attach directly to CleanJepa's `JEPAWorldModel` (`goal_critic`, `action_proposer`)
and are planned with `cleanjepa.planners.PlayWMPlanner` on the same world model that CEM, MPPI,
GradientPlanner, and DirectPlanner use.

Differences from the standalone PlayWM repository (commit 21da4a8), which targets 128 px Push-T Pro
frames with its own Impala CNN encoder, spatial-map conv dynamics, and 5-stage offline trainer:
  - operates on CleanJepa's CLS latents `(B, D)` and normalized actions `(B, A)` instead of a
    separate Impala CNN + spatial conv world model, so it composes with any CLS `JEPAWorldModel`;
  - uses twin MLP value networks (matching PlayWM's `phi` value head) directly on `[z_s, z_g]`;
  - trains online on detached world-model latents inside `recipes/train_wm.py` (no separate
    5-stage script or online simulator practice loop);
  - hindsight trajectory goals are drawn within each training window (`T = history_size + 1`),
    combined with cross-window random goals from the batch.

Tensor axes: B batch, T window frames, D embedding dim, A action dim, K discrete action count.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


def steps_from_value(v: torch.Tensor, gamma: float) -> torch.Tensor:
    """Invert discounted step value V = -(1 - gamma^d) / (1 - gamma) into steps d >= 0.

    Args:
        v: (...) goal-conditioned value estimates (reward -1 per step, 0 at goal).
        gamma: Discount factor in (0, 1).

    Returns:
        (...) FP32 non-negative step counts (0.0 when V >= 0).
    """
    if not 0.0 < gamma < 1.0:
        raise ValueError(f"gamma must be in (0, 1), got {gamma}")
    x = (1.0 + (1.0 - gamma) * v.float()).clamp(1e-6, 1.0)
    return torch.log(x) / math.log(gamma) + 0.0  # + 0.0 turns -0.0 into 0.0


def snap_actions(action: torch.Tensor, action_set: torch.Tensor) -> torch.Tensor:
    """Snap actions to the nearest Euclidean row of a discrete action table.

    Args:
        action: (..., A) continuous action proposals.
        action_set: (K, A) allowed discrete actions in the same units as `action`.

    Returns:
        (..., A) snapped actions from `action_set`.
    """
    if action_set.ndim != 2 or action_set.size(0) < 1 or action_set.size(1) != action.size(-1):
        raise ValueError(
            f"action_set must have shape (K, A) with A={action.size(-1)}, got {tuple(action_set.shape)}"
        )
    table = action_set.to(device=action.device, dtype=action.dtype)
    dist = (action.unsqueeze(-2) - table).square().sum(dim=-1)  # (..., K)
    return table[dist.argmin(dim=-1)]


def _value_mlp(in_dim: int, hidden_dim: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim, eps=1e-6)]
        d = hidden_dim
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class GoalValueCritic(nn.Module):
    """Twin MLP goal-conditioned value head estimating steps from latent `z_s` to `z_g`.

    Args:
        embed_dim: D, latent width of the world model.
        hidden_dim: Hidden width of each twin MLP.
        depth: Number of Linear-GELU-LayerNorm hidden layers per twin.
        gamma: Discount factor in (0, 1) converting value V to step count.
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 512, depth: int = 3, gamma: float = 0.99):
        super().__init__()
        if depth < 1 or hidden_dim < 1:
            raise ValueError(f"depth and hidden_dim must be positive, got depth={depth}, hidden_dim={hidden_dim}")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        self.embed_dim = embed_dim
        self.gamma = float(gamma)
        self.v1 = _value_mlp(2 * embed_dim, hidden_dim, depth)
        self.v2 = _value_mlp(2 * embed_dim, hidden_dim, depth)

    def twins(self, z_s: torch.Tensor, z_g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return twin discounted values `(V_1, V_2)` for state and goal latents.

        Args:
            z_s: (..., D) state latents.
            z_g: (..., D) goal latents, matching `z_s` shape.

        Returns:
            Two tensors of shape `(...)`.
        """
        if z_s.shape != z_g.shape:
            raise ValueError(f"z_s and z_g must have the same shape, got {tuple(z_s.shape)} and {tuple(z_g.shape)}")
        x = torch.cat([z_s, z_g], dim=-1)
        return self.v1(x).squeeze(-1), self.v2(x).squeeze(-1)

    def forward(self, z_s: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """Predicted steps from `z_s` to `z_g`, computed in FP32: (..., D), (..., D) -> (...)."""
        with disable_autocast(z_s.device):
            v1, v2 = self.twins(z_s.float(), z_g.float())
            return steps_from_value(0.5 * (v1 + v2), self.gamma)


class ActionProposer(nn.Module):
    """Goal-conditioned action proposer on CLS latents: `[z_prev, z_cur, z_goal] -> (..., A)`.

    Predicts actions in the world model's normalized action units.

    Args:
        embed_dim: D, latent width of the world model.
        action_dim: A, model action dimension.
        hidden_dim: Hidden width of the MLP.
        depth: Number of Linear-GELU hidden layers.
    """

    def __init__(self, embed_dim: int, action_dim: int, hidden_dim: int = 512, depth: int = 3):
        super().__init__()
        if depth < 1 or hidden_dim < 1:
            raise ValueError(f"depth and hidden_dim must be positive, got depth={depth}, hidden_dim={hidden_dim}")
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        layers: list[nn.Module] = []
        d = 3 * embed_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        layers.append(nn.Linear(d, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_prev: torch.Tensor, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Suggest a normalized action from previous, current, and goal latents: 3 x (..., D) -> (..., A)."""
        if not (z_prev.shape == z_cur.shape == z_goal.shape):
            raise ValueError(
                f"z_prev, z_cur, and z_goal must share shape, got {tuple(z_prev.shape)}, "
                f"{tuple(z_cur.shape)}, {tuple(z_goal.shape)}"
            )
        return self.net(torch.cat([z_prev, z_cur, z_goal], dim=-1))


def sample_hindsight_goals(
    emb: torch.Tensor,
    *,
    gamma: float = 0.99,
    p_cur: float = 0.2,
    p_traj: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(z_s, z_sp, z_g, reached)` transitions with PlayWM's hindsight goal mix.

    Goal distribution: `p_cur` current frame (`reached=True`), `p_traj` geometric future frame from
    the same window, and `1 - p_cur - p_traj` uniform random frame from the batch.

    Args:
        emb: (B, T, D) window latents with T >= 2.
        gamma: Geometric horizon parameter in (0, 1).
        p_cur: Probability of choosing the current frame as the goal.
        p_traj: Probability of choosing a future frame in the same window.
        generator: Optional RNG for reproducible sampling.

    Returns:
        `z_s` (B, D), `z_sp` (B, D), `z_g` (B, D), and boolean `reached` (B,).
    """
    if emb.ndim != 3 or emb.size(1) < 2:
        raise ValueError(f"emb must have shape (B, T, D) with T >= 2, got {tuple(emb.shape)}")
    if not (0.0 < gamma < 1.0) or p_cur < 0.0 or p_traj < 0.0 or p_cur + p_traj > 1.0:
        raise ValueError(f"Invalid hindsight parameters: gamma={gamma}, p_cur={p_cur}, p_traj={p_traj}")
    B, T, _ = emb.shape
    dev = emb.device
    rng_dev = generator.device if generator is not None else dev

    b_s = torch.arange(B, device=dev)
    t_s = torch.randint(0, T - 1, (B,), generator=generator, device=rng_dev).to(dev)
    u = torch.rand(B, generator=generator, device=rng_dev).to(dev)
    kind = torch.where(u < p_cur, 0, torch.where(u < p_cur + p_traj, 1, 2))
    k = (
        torch.log(torch.rand(B, generator=generator, device=rng_dev).to(dev).clamp_min(1e-12)) / math.log(gamma)
    ).floor().long() + 1
    t_traj = (t_s + k).clamp(max=T - 1)
    b_r = torch.randint(0, B, (B,), generator=generator, device=rng_dev).to(dev)
    t_r = torch.randint(0, T, (B,), generator=generator, device=rng_dev).to(dev)

    b_g = torch.where(kind == 2, b_r, b_s)
    t_g = torch.where(kind == 0, t_s, torch.where(kind == 1, t_traj, t_r))
    reached = (b_g == b_s) & (t_g == t_s)
    return emb[b_s, t_s], emb[b_s, t_s + 1], emb[b_g, t_g], reached


def gcivl_loss(
    critic: GoalValueCritic,
    target_critic: GoalValueCritic,
    z_s: torch.Tensor,
    z_sp: torch.Tensor,
    z_g: torch.Tensor,
    reached: torch.Tensor,
    *,
    tau: float = 0.5,
) -> torch.Tensor:
    """OGBench / PlayWM double-V expectile TD loss (computed in FP32 under AMP).

    Args:
        critic: Online `GoalValueCritic`.
        target_critic: EMA target `GoalValueCritic` (no gradients).
        z_s: (B, D) state latents.
        z_sp: (B, D) next-state latents.
        z_g: (B, D) goal latents.
        reached: (B,) bool mask, True when `z_s` is already at the goal.
        tau: Expectile parameter in (0, 1) (0.5 = symmetric MSE TD).

    Returns:
        Scalar FP32 expectile TD loss summed across both twins.
    """
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    with disable_autocast(z_s.device):
        s, sp, g = z_s.float(), z_sp.float(), z_g.float()
        reached_b = reached.bool()
        r = torch.where(reached_b, 0.0, -1.0)
        m = (~reached_b).float()
        gamma = critic.gamma
        lo = -1.0 / (1.0 - gamma)

        v1, v2 = critic.twins(s, g)
        with torch.no_grad():
            t1_s, t2_s = target_critic.twins(s, g)
            t1_sp, t2_sp = target_critic.twins(sp, g)
            nv1, nv2 = t1_sp.clamp(lo, 0.0), t2_sp.clamp(lo, 0.0)
            q1, q2 = r + gamma * m * nv1, r + gamma * m * nv2
            adv = r + gamma * m * torch.minimum(nv1, nv2) - 0.5 * (t1_s + t2_s)
            w = torch.where(adv >= 0.0, float(tau), 1.0 - float(tau))
        return (w * (q1 - v1).square()).mean() + (w * (q2 - v2).square()).mean()


def awr_proposer_loss(
    proposer: ActionProposer,
    critic: GoalValueCritic,
    z_prev: torch.Tensor,
    z_cur: torch.Tensor,
    z_next: torch.Tensor,
    z_goal: torch.Tensor,
    actions: torch.Tensor,
    *,
    beta: float = 10.0,
    weight_clip: float = 100.0,
) -> torch.Tensor:
    """Advantage-weighted regression loss for `ActionProposer` (computed in FP32 under AMP).

    Advantage is the critic's predicted step progress `d(z_cur, z_goal) - d(z_next, z_goal)`.

    Args:
        proposer: `ActionProposer` predicting normalized actions.
        critic: `GoalValueCritic` scoring step progress (detached).
        z_prev: (B, D) previous state latents.
        z_cur: (B, D) current state latents.
        z_next: (B, D) next state latents.
        z_goal: (B, D) hindsight goal latents.
        actions: (B, A) demonstrated normalized actions for `z_cur -> z_next`.
        beta: Positive AWR inverse-temperature scaling the advantage.
        weight_clip: Upper clip on unnormalized exponential weights (>= 1.0).

    Returns:
        Scalar FP32 weighted action regression loss.
    """
    if beta <= 0.0 or weight_clip < 1.0:
        raise ValueError(f"beta must be > 0 and weight_clip >= 1, got beta={beta}, weight_clip={weight_clip}")
    with disable_autocast(z_cur.device):
        prev, cur, nxt, goal, act = z_prev.float(), z_cur.float(), z_next.float(), z_goal.float(), actions.float()
        with torch.no_grad():
            d_cur = critic(cur, goal)
            d_next = critic(nxt, goal)
            w = torch.exp((beta * (d_cur - d_next)).clamp(max=math.log(weight_clip)))
            w = w / w.mean().clamp_min(1e-8)
        pred = proposer(prev, cur, goal)
        return (w * (pred - act).square().mean(dim=-1)).mean()


def playwm_heads_loss(
    critic: GoalValueCritic,
    target_critic: GoalValueCritic,
    proposer: ActionProposer,
    emb: torch.Tensor,
    actions: torch.Tensor,
    *,
    tau: float = 0.5,
    beta: float = 10.0,
    weight_clip: float = 100.0,
    p_cur: float = 0.2,
    p_traj: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combined GCIVL critic loss and AWR proposer loss on detached world-model windows.

    Args:
        critic: Online `GoalValueCritic`.
        target_critic: EMA target `GoalValueCritic`.
        proposer: `ActionProposer`.
        emb: (B, T, D) window latents (detached internally so world-model gradients are unaffected).
        actions: (B, T - 1, A) normalized actions transitioning `emb[:, t] -> emb[:, t + 1]`.
        tau: GCIVL expectile parameter.
        beta: AWR inverse temperature.
        weight_clip: Upper clip on AWR exponential weights.
        p_cur: Hindsight probability of choosing the current state as goal.
        p_traj: Hindsight probability of choosing a future state in the same window as goal.
        generator: Optional RNG for reproducible hindsight sampling.

    Returns:
        Total scalar loss (`critic_loss + proposer_loss`) and detached logging stats.
    """
    if emb.ndim != 3 or emb.size(1) < 2:
        raise ValueError(f"emb must have shape (B, T, D) with T >= 2, got {tuple(emb.shape)}")
    B, T, D = emb.shape
    if actions.shape[:2] != (B, T - 1):
        raise ValueError(f"actions must have shape (B, T - 1, A) = {(B, T - 1, actions.size(-1))}, got {tuple(actions.shape)}")
    z = emb.detach()
    z_s, z_sp, z_g, reached = sample_hindsight_goals(
        z, gamma=critic.gamma, p_cur=p_cur, p_traj=p_traj, generator=generator
    )
    critic_loss = gcivl_loss(critic, target_critic, z_s, z_sp, z_g, reached, tau=tau)

    # Proposer AWR over every transition (b, t) in the window with a uniform future hindsight goal.
    dev = z.device
    rng_dev = generator.device if generator is not None else dev
    t_idx = torch.arange(T - 1, device=dev)  # (T - 1,)
    prev_idx = (t_idx - 1).clamp(min=0)
    kmax = (T - 1 - t_idx)[None, :].expand(B, T - 1)  # (B, T - 1), values in [1, T - 1]
    u = torch.rand(B, T - 1, generator=generator, device=rng_dev).to(dev)
    k = (u * kmax).long().clamp(max=kmax - 1) + 1
    goal_idx = t_idx[None, :] + k  # (B, T - 1) in [t + 1, T - 1]
    b_idx = torch.arange(B, device=dev)[:, None].expand(B, T - 1)

    z_prev = z[:, prev_idx].reshape(-1, D)
    z_cur = z[:, :-1].reshape(-1, D)
    z_next = z[:, 1:].reshape(-1, D)
    z_goal = z[b_idx, goal_idx].reshape(-1, D)
    act_flat = actions.detach().reshape(-1, actions.size(-1))
    proposer_loss = awr_proposer_loss(
        proposer, critic, z_prev, z_cur, z_next, z_goal, act_flat, beta=beta, weight_clip=weight_clip
    )
    with torch.no_grad():
        pred_steps = critic(z_s, z_g).mean()
    total = critic_loss + proposer_loss
    stats = {
        "playwm_critic_loss": critic_loss.detach(),
        "playwm_proposer_loss": proposer_loss.detach(),
        "playwm_pred_steps": pred_steps.detach(),
    }
    return total, stats
