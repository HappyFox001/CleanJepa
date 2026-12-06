"""INTACT intent-to-action actor: one action law for observed and goal-directed latent intents.

INTACT ("Isomorphic Intent-to-Action Learning for Search-Free World Models", arXiv:2607.26056)
trains, next to a JEPA world model, an actor that maps a latent state `z_t` and a latent intent
`m_t` to a Gaussian over the action. Both intents feed the same four-slot input
`[z_t, m_t, z_t * m_t, A(a_{t-1})]`, where `A` is the world model's action encoder:

- the local (physical) intent `m_t = z_{t+1} - z_t`, the observed change, with gradients into the
  encoder;
- the goal (deployment) intent `m_t = sg(z_goal) - z_t` (`goal_displacement`), or that difference
  divided by the steps left (`waypoint`), where `z_goal` is the window's last frame. It is the
  intent available before acting, so at test time the actor's mean action replaces planning
  (`cleanjepa.planners.DirectPlanner`).

The loss is the per-dimension Gaussian NLL of the demonstrated action under each intent,
`local_weight * NLL_local + goal_weight * NLL_goal` (0.1 and 0.05 in the official runs).

Follows the official code (github.com/zju3dv/INTACT-JEPA at commit f090746: `module.py`
`IntentActionActor`, `train.py` `construct_intents` and `paired_intent_action_loss`, `jepa.py`
`action_nll`).
"""

from __future__ import annotations

import torch
from torch import nn

INTENT_MODES = ("goal_displacement", "waypoint")


class IntentActionActor(nn.Module):
    """Gaussian action law over the four-slot input `[z, m, z * m, A(a_prev)]`.

    Args:
        embed_dim: D, width of latents and intents.
        action_emb_dim: Width of the embedded previous action.
        action_dim: A, the model action dimension.
        hidden_dim: Width of the MLP.
        depth: Number of hidden Linear-LayerNorm-GELU layers.
        dropout: Dropout before every hidden layer after the first.
        min_log_std: Lower clamp of the predicted log standard deviation.
        max_log_std: Upper clamp of the predicted log standard deviation.
    """

    def __init__(
        self,
        embed_dim: int,
        action_emb_dim: int,
        action_dim: int,
        hidden_dim: int = 1024,
        depth: int = 3,
        dropout: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be positive, got {depth}")
        self.embed_dim, self.action_dim = embed_dim, action_dim
        self.min_log_std, self.max_log_std = min_log_std, max_log_std
        layers: list[nn.Module] = [nn.Linear(3 * embed_dim + action_emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, 2 * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Action distribution for each state and intent.

        Args:
            z: (..., D) latent states.
            intent: (..., D) latent intents, the same shape as `z`.
            prev_act_emb: (..., action_emb_dim) embedded previous actions.

        Returns:
            mean (..., A) and clamped log_std (..., A).
        """
        if z.shape != intent.shape:
            raise ValueError(f"z and intent must have the same shape, got {tuple(z.shape)} and {tuple(intent.shape)}")
        params = self.net(torch.cat([z, intent, z * intent, prev_act_emb], dim=-1))
        mean, log_std = params.chunk(2, dim=-1)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)


def goal_intent(current: torch.Tensor, goal: torch.Tensor, mode: str, steps_left: torch.Tensor | float) -> torch.Tensor:
    """Deployment intent from `current` toward `goal`, both (..., D).

    `goal_displacement` returns `goal - current`; `waypoint` divides it by `steps_left` (a positive
    float, or a tensor broadcastable to (..., 1)).
    """
    if mode not in INTENT_MODES:
        raise ValueError(f"intent mode must be one of {INTENT_MODES}, got {mode!r}")
    displacement = goal - current
    return displacement / steps_left if mode == "waypoint" else displacement


def construct_intents(emb: torch.Tensor, mode: str = "goal_displacement") -> tuple[torch.Tensor, torch.Tensor]:
    """Local and goal intents for every transition of a window.

    Args:
        emb: (B, T, D) latents of a window; frame T - 1 is the goal.
        mode: "goal_displacement" or "waypoint".

    Returns:
        local (B, T - 1, D) = z_{t+1} - z_t, attached; goal (B, T - 1, D) toward the detached last
        frame, which for `waypoint` is divided by the T - 1 - t steps left.
    """
    current = emb[:, :-1]
    local = emb[:, 1:] - current
    goal = emb[:, -1:].detach().expand_as(current)
    steps_left = torch.arange(current.size(1), 0, -1, device=emb.device, dtype=emb.dtype).view(1, -1, 1)
    return local, goal_intent(current, goal, mode, steps_left)


def gaussian_action_nll(mean: torch.Tensor, log_std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL without its constant, averaged over the action dimension: (..., A) -> (...)."""
    return 0.5 * ((target - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean(dim=-1)


def intent_action_loss(
    actor: IntentActionActor,
    action_encoder: nn.Module,
    emb: torch.Tensor,
    prev_actions: torch.Tensor,
    actions: torch.Tensor,
    local_weight: float = 0.1,
    goal_weight: float = 0.05,
    mode: str = "goal_displacement",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """INTACT's paired local and goal NLL over every transition of a window.

    Args:
        actor: The intent-action actor.
        action_encoder: The world model's action encoder, (..., A) -> (..., action_emb_dim).
        emb: (B, T, D) window latents.
        prev_actions: (B, T - 1, A) the action before each transition's first frame.
        actions: (B, T - 1, A) the demonstrated action of each transition.
        local_weight: Weight of the local-intent NLL.
        goal_weight: Weight of the goal-intent NLL.
        mode: Goal intent mode.

    Returns:
        The weighted loss (FP32 scalar) and detached per-family NLL and mean absolute error.
    """
    expected = (emb.size(0), emb.size(1) - 1)
    if prev_actions.shape[:2] != expected or actions.shape != prev_actions.shape:
        raise ValueError(
            f"prev_actions and actions must be (B, T - 1, A) with (B, T - 1) = {expected}, got "
            f"{tuple(prev_actions.shape)} and {tuple(actions.shape)}"
        )
    local, goal = construct_intents(emb, mode)
    current = emb[:, :-1]
    # One actor call for both families: rows (2, B, T - 1, ...) -> (2 * B * (T - 1), ...).
    z = torch.cat([current, current]).reshape(-1, emb.size(-1))
    intent = torch.cat([local, goal]).reshape(-1, emb.size(-1))
    prev_emb = action_encoder(torch.cat([prev_actions, prev_actions]).reshape(-1, prev_actions.size(-1)))
    mean, log_std = actor(z, intent, prev_emb)
    target = torch.cat([actions, actions]).reshape(-1, actions.size(-1))
    nll = gaussian_action_nll(mean.float(), log_std.float(), target.float()).reshape(2, -1)
    mae = (mean.float() - target.float()).abs().mean(dim=-1).reshape(2, -1)
    local_nll, goal_nll = nll.mean(dim=1)
    loss = local_weight * local_nll + goal_weight * goal_nll
    stats = {
        "intact_local_nll": local_nll.detach(),
        "intact_goal_nll": goal_nll.detach(),
        "intact_local_mae": mae[0].mean().detach(),
        "intact_goal_mae": mae[1].mean().detach(),
    }
    return loss, stats
