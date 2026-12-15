"""PlayWM planner: proposer-guided candidates rolled out in a JEPA world model and priced by a critic.

PlayWM (Alchaer, 2026, https://github.com/halcdev/playwm, `playwm/planner.py`). At every replan,
for each task in the batch:
  1. Generate `num_samples` candidate plans of length `horizon`. At each imagined step,
     `model.action_proposer` suggests a normalized action from `(z_prev, z_cur, z_goal)` (or zeros
     if no proposer is attached); candidate k adds `sigma * eps_k` (one draw held for `hold` steps),
     while candidate 0 adds zero noise. Optional `action_clip` bounds actions and optional
     `action_set` snaps each imagined action to the nearest discrete training action.
  2. Roll the world model forward one latent step with `model.predict`.
  3. Price the final imagined latent against the goal latent using `model.goal_critic` (predicted
     steps to goal), or the minimum predicted steps across all imagined steps when `score="min"`.
  4. Return the lowest-cost candidate `(B, horizon, A)` in normalized action units for `MPCPolicy`.
"""

from __future__ import annotations

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.models.playwm import snap_actions
from cleanjepa.planners._common import _autocast, check_amp, prepare_context
from cleanjepa.utils import eval_mode


class PlayWMPlanner:
    """Proposer-guided, critic-scored shooting planner for a CLS `JEPAWorldModel`.

    Args:
        model: CLS `JEPAWorldModel` with `model.goal_critic` (and optional `model.action_proposer`).
        horizon: Number of imagined steps per candidate plan.
        num_samples: Number of candidate plans N per batch item.
        sigma: Noise standard deviation added to proposer actions (normalized action units).
        hold: Number of consecutive steps each noise draw is held.
        score: `"final"` (critic on final imagined latent) or `"min"` (fewest steps over all steps).
        action_clip: Optional symmetric bound `[-action_clip, action_clip]` on imagined actions.
        action_set: Optional `(K, A)` discrete action table in normalized units for Euclidean snapping.
        max_batch: Maximum candidate rollouts evaluated at once (`None`: all `B * num_samples`);
            bounds peak memory without changing the chosen plan.
        amp: Autocast dtype for encoder, proposer, and world-model forward (`"none"` or `"bf16"`);
            critic step scoring always runs in FP32.
        compile_rollout: Compile the batched chunk rollout with
            `torch.compile(mode="reduce-overhead")` on CUDA. CPU and unsupported devices stay eager.
        seed: RNG seed for candidate action noise.
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 8,
        num_samples: int = 200,
        sigma: float = 0.5,
        hold: int = 1,
        score: str = "final",
        action_clip: float | None = None,
        action_set: torch.Tensor | None = None,
        max_batch: int | None = None,
        amp: str = "none",
        compile_rollout: bool = False,
        seed: int = 0,
    ):
        if getattr(model, "goal_critic", None) is None:
            raise ValueError("PlayWMPlanner needs a world model with a goal_critic (train_wm.py --playwm).")
        if model.representation != "cls":
            raise ValueError("PlayWMPlanner needs a cls world model; the critic acts on one latent per frame.")
        if score not in ("final", "min"):
            raise ValueError(f"score must be 'final' or 'min', got {score!r}")
        if horizon < 1 or num_samples < 1 or hold < 1:
            raise ValueError(f"horizon, num_samples, and hold must be positive, got {(horizon, num_samples, hold)}")
        if max_batch is not None and max_batch < 1:
            raise ValueError(f"max_batch must be positive when set, got {max_batch}")
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.sigma = float(sigma)
        self.hold = hold
        self.score = score
        self.action_clip = action_clip
        self.action_set = action_set
        self.max_batch = max_batch
        self.amp = check_amp(amp)
        self.compile_rollout = bool(compile_rollout)
        self._compiled_rollout = None
        self.gen = torch.Generator().manual_seed(seed)
        self.last: dict[str, torch.Tensor] | None = None

    def _rollout_chunk(
        self,
        emb: torch.Tensor,
        act_hist: torch.Tensor,
        g: torch.Tensor,
        noise: torch.Tensor,
        action_set: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out one chunk of candidate plans and return `(acts, cost)`."""
        model = self.model
        critic = model.goal_critic
        proposer = getattr(model, "action_proposer", None)
        rows = emb.size(0)
        action_dim = noise.size(-1)
        device = emb.device
        ctx = model.history_size
        best = emb.new_full((rows,), float("inf")) if self.score == "min" else None
        seq: list[torch.Tensor] = []

        for t in range(self.horizon):
            z_cur = emb[:, -1]
            z_prev = emb[:, -2] if emb.size(1) > 1 else z_cur
            if proposer is not None:
                with _autocast(self.amp, device):
                    base = proposer(z_prev, z_cur, g).float()
            else:
                base = z_cur.new_zeros(rows, action_dim)
            a = base + noise[:, t // self.hold]
            if self.action_clip is not None:
                a = a.clamp(-self.action_clip, self.action_clip)
            if action_set is not None:
                a = snap_actions(a, action_set)
            seq.append(a)

            act_hist = torch.cat([act_hist, a.unsqueeze(1)], dim=1)
            with _autocast(self.amp, device):
                nxt = model.predict(emb[:, -ctx:], model.encode_actions(act_hist[:, -ctx:]))[:, -1:].float()
            emb = torch.cat([emb, nxt], dim=1)
            if best is not None:
                with disable_autocast(device):
                    best = torch.minimum(best, critic(emb[:, -1], g))

        acts = torch.stack(seq, dim=1)
        if best is None:
            with disable_autocast(device):
                cost = critic(emb[:, -1], g)
        else:
            cost = best
        return acts, cost

    def _rollout_for(self, device: torch.device):
        """Return the eager or compiled batched chunk rollout callable for `device`."""
        if not self.compile_rollout or device.type != "cuda" or not hasattr(torch, "compile"):
            return self._rollout_chunk
        if self._compiled_rollout is None:
            def rollout(
                emb: torch.Tensor,
                act_hist: torch.Tensor,
                g: torch.Tensor,
                noise: torch.Tensor,
                action_set: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return self._rollout_chunk(emb, act_hist, g, noise, action_set)

            try:
                self._compiled_rollout = torch.compile(rollout, mode="reduce-overhead")
            except Exception:  # pragma: no cover - unsupported compiler/backend
                self._compiled_rollout = self._rollout_chunk
        return self._compiled_rollout

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Choose the candidate plan with the fewest critic-predicted steps to the goal.

        Args:
            init_pixels: (B, H, C, H_img, W_img) history frames, oldest first.
            goal_pixels: (B, 1, C, H_img, W_img) goal frame.
            action_dim: A, the model action dimension.
            past_actions: Optional (B, H - 1, A) normalized actions between the history frames.

        Returns:
            (B, horizon, A) normalized actions of the chosen candidates.
        """
        model = self.model
        B = init_pixels.size(0)
        N, h = self.num_samples, self.horizon
        device = init_pixels.device

        with eval_mode(model):
            init_emb, past, goal_emb = prepare_context(
                model, init_pixels, goal_pixels, action_dim, past_actions, 1, amp=self.amp
            )
            n_draw = -(-h // self.hold)
            eps = torch.randn(B, N, n_draw, action_dim, generator=self.gen).to(device)
            eps[:, 0] = 0.0  # Candidate 0 follows the proposer without exploration noise.
            eps_flat = eps.reshape(B * N, n_draw, action_dim)
            action_set = None if self.action_set is None else self.action_set.to(device=device, dtype=init_emb.dtype)
            rollout_fn = self._rollout_for(device)

            total = B * N
            step = total if self.max_batch is None else self.max_batch
            acts_chunks: list[torch.Tensor] = []
            cost_chunks: list[torch.Tensor] = []

            for c0 in range(0, total, step):
                c1 = min(total, c0 + step)
                item = torch.arange(c0, c1, device=device) // N
                emb = init_emb[item]  # (rows, H, D)
                act_hist = past[item]  # (rows, H - 1, A)
                g = goal_emb[item, 0]  # (rows, D)
                noise = self.sigma * eps_flat[c0:c1]  # (rows, n_draw, A)
                # CUDA-graph outputs are reused buffers across calls; clone before the next chunk runs.
                acts_chunk, cost_chunk = rollout_fn(emb, act_hist, g, noise, action_set)
                acts_chunks.append(acts_chunk.clone())
                cost_chunks.append(cost_chunk.clone())
                del acts_chunk, cost_chunk

            acts = torch.cat(acts_chunks, dim=0).reshape(B, N, h, action_dim)
            cost = torch.cat(cost_chunks, dim=0).reshape(B, N)
            pick = cost.argmin(dim=1)
            chosen = acts[torch.arange(B, device=device), pick]  # (B, horizon, A)
            self.last = {"acts": acts, "cost": cost, "pick": pick}
            return chosen
