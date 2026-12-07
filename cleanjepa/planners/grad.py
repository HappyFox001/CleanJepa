"""Differentiable gradient-based latent planner (backprop through world-model rollout)."""

from __future__ import annotations

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.models.jepa import JEPAWorldModel, autoregressive_rollout
from cleanjepa.planners._common import _autocast, check_amp, prepare_context
from cleanjepa.utils import eval_mode


class GradientPlanner:
    """Optimizes continuous action sequences directly via gradient descent through latent rollout.

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        n_steps: Number of Adam optimization steps.
        lr: Learning rate for action optimization.
        num_restarts: Number of parallel random initializations per batch item (best is returned).
        action_clip: Optional symmetric bound [-action_clip, action_clip].
        amp: Run the differentiable rollout under bf16 autocast (`none` or `bf16`); the loss and
            the optimized actions stay FP32.
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        n_steps: int = 40,
        lr: float = 0.1,
        num_restarts: int = 8,
        action_clip: float | None = None,
        amp: str = "none",
    ):
        self.model = model
        self.horizon = horizon
        self.n_steps = n_steps
        self.lr = lr
        self.num_restarts = num_restarts
        self.action_clip = action_clip
        self.amp = check_amp(amp)

    @torch.no_grad()
    def _project(self, actions: torch.Tensor) -> None:
        """Clamp actions of any shape to the action bounds in place."""
        if self.action_clip is not None:
            actions.clamp_(-self.action_clip, self.action_clip)

    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels."""
        # Planning needs autograd even when the caller is inside torch.no_grad() or torch.inference_mode().
        with torch.inference_mode(False), torch.enable_grad(), eval_mode(self.model):
            return self._plan(init_pixels, goal_pixels, action_dim, past_actions)

    def _plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None,
    ) -> torch.Tensor:
        B, S = init_pixels.size(0), self.num_restarts
        device = init_pixels.device

        # Freeze model params during action optimization
        prev_flags = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            init_flat, past_flat, goal_emb = prepare_context(
                self.model, init_pixels, goal_pixels, action_dim, past_actions, S, amp=self.amp
            )

            def plan_costs(actions: torch.Tensor) -> torch.Tensor:
                """(B, S, horizon, A) candidate plans -> (B, S) goal costs, differentiable in actions."""
                act_seq = torch.cat([past_flat, actions.reshape(B * S, self.horizon, action_dim)], dim=1)
                # bf16 has FP32's exponent range, so no GradScaler is needed; the actions and the
                # loss stay FP32, and only the model forward runs autocast.
                with _autocast(self.amp, actions.device):
                    rollout_emb = autoregressive_rollout(self.model, init_flat, act_seq)
                with disable_autocast(actions.device):
                    return self.model.goal_cost(rollout_emb.reshape(B, S, *rollout_emb.shape[1:]).float(), goal_emb)

            actions = torch.randn(B, S, self.horizon, action_dim, device=device) * 0.1
            # Project the actions themselves: clamping inside the loss has zero gradient outside the
            # bounds, so an action that overshot would stay stuck at the bound.
            self._project(actions)
            actions.requires_grad_(True)
            opt = torch.optim.Adam([actions], lr=self.lr)

            for _ in range(self.n_steps):
                opt.zero_grad(set_to_none=True)
                plan_costs(actions).sum().backward()
                opt.step()
                self._project(actions)

            with torch.no_grad():
                costs = plan_costs(actions)
        finally:
            for p, flag in zip(self.model.parameters(), prev_flags, strict=True):
                p.requires_grad_(flag)

        best_idx = costs.argmin(dim=1)
        return actions[torch.arange(B, device=device), best_idx].detach()
