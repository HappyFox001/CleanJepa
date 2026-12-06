"""Search-free INTACT planner: the actor's mean action for the goal intent, rolled out step by step.

INTACT ("Isomorphic Intent-to-Action Learning for Search-Free World Models", arXiv:2607.26056)
replaces CEM/MPPI search with its trained actor (`cleanjepa.models.intact`): at each planned step
the goal intent from the current latent to the goal latent goes through the actor, its mean action
is kept, and the world model predicts the next latent under that action. There are no candidate
samples and no cost calls. Follows the official `JEPA.get_action` and `DirectSolver`
(github.com/zju3dv/INTACT-JEPA at commit f090746).
"""

from __future__ import annotations

import torch

from cleanjepa.models.intact import goal_intent
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.utils import eval_mode


class DirectPlanner:
    """Plan with a world model's `intent_actor`, without search.

    Args:
        model: A cls JEPAWorldModel trained with an INTACT actor (`model.intent_actor`).
        horizon: Number of planned action steps.
        intent_mode: "goal_displacement" (goal - z) or "waypoint" (divided by the steps left),
            the mode the actor was trained with.
    """

    def __init__(self, model: JEPAWorldModel, horizon: int = 5, intent_mode: str = "goal_displacement"):
        if getattr(model, "intent_actor", None) is None:
            raise ValueError("DirectPlanner needs a world model trained with an INTACT actor (train_wm.py --intact).")
        if model.representation != "cls":
            raise ValueError("DirectPlanner needs a cls world model; the actor acts on one latent per frame.")
        if horizon < 1:
            raise ValueError(f"horizon must be positive, got {horizon}")
        goal_intent(torch.zeros(1), torch.zeros(1), intent_mode, 1.0)  # Validates the mode.
        self.model, self.horizon, self.intent_mode = model, horizon, intent_mode

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean actions of the actor along its own predicted rollout.

        Args:
            init_pixels: (B, H, C, H_img, W_img) history frames, oldest first.
            goal_pixels: (B, 1, C, H_img, W_img) goal frame.
            action_dim: A, the model action dimension.
            past_actions: Optional (B, H - 1, A) normalized actions between the history frames; the
                last one is the previous action the actor sees (zeros if omitted or H = 1).

        Returns:
            (B, horizon, A) normalized actions.
        """
        model, (B, H) = self.model, init_pixels.shape[:2]
        if past_actions is None:
            past_actions = torch.zeros(B, H - 1, action_dim, device=init_pixels.device)
        if tuple(past_actions.shape) != (B, H - 1, action_dim):
            raise ValueError(f"past_actions must have shape {(B, H - 1, action_dim)}, got {tuple(past_actions.shape)}")
        with eval_mode(model):
            emb = model.encode_pixels(init_pixels)  # (B, H, D)
            goal = model.encode_pixels(goal_pixels)[:, -1]  # (B, D)
            # actions[:, i] is the action taken from frame i; the newest frame's slot is filled per step.
            actions = torch.cat([past_actions, past_actions.new_zeros(B, 1, action_dim)], dim=1)  # (B, H, A)
            prev = past_actions[:, -1] if H > 1 else past_actions.new_zeros(B, action_dim)
            plan = []
            for step in range(self.horizon):
                current = emb[:, -1]
                intent = goal_intent(current, goal, self.intent_mode, float(self.horizon - step))
                action = model.intent_actor(current, intent, model.encode_actions(prev))[0]  # (B, A)
                plan.append(action)
                if step == self.horizon - 1:
                    break
                actions = torch.cat([actions[:, :-1], action[:, None]], dim=1)
                ctx = model.history_size
                nxt = model.predict(emb[:, -ctx:], model.encode_actions(actions[:, -ctx:]))[:, -1:]  # (B, 1, D)
                emb = torch.cat([emb, nxt], dim=1)
                actions = torch.cat([actions, actions.new_zeros(B, 1, action_dim)], dim=1)
                prev = action
        return torch.stack(plan, dim=1)
