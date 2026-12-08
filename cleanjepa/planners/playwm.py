"""PlayWM's planner: proposer-guided candidates, imagined in the world model and priced by the critic.

PlayWM (github.com/halcdev/playwm, `playwm/planner.py`). At every replan, for each task:
  1. N candidates of `horizon` actions. At each imagined step the proposer suggests an action from
     (phi_prev, phi_cur, phi_goal); candidate k adds sigma * noise_k (one draw held for `hold` steps), candidate 0
     adds none. With `snap`, each action is replaced by the nearest distinct training action (`model.action_set`),
     so a world with discrete moves is planned in its own moves.
  2. The world model steps the maps on that action; phi of the new map feeds the next proposal.
  3. The critic prices the last imagined map against the goal map (predicted steps to the goal); with
     `score="min"`, the fewest steps over all imagined maps of the candidate.
  4. The candidate with the fewest steps is returned, as normalized actions (the units `MPCPolicy` expects).

Differences from the PlayWM repository: candidates are noised per `hold` steps (PlayWM: 5) with a torch generator
seeded once per planner; `snap` and `score="min"` are additions for discrete worlds and are off by default.
"""

from __future__ import annotations

import torch

from cleanjepa.models.playwm import PlayWM


class PlayWMPlanner:
    """Plan with a `PlayWM` model.

    Args:
        model: Trained PlayWM.
        act_mean, act_std: (A,) raw action statistics of the training data (`action_stats`); plans are returned
            normalized with them.
        horizon: Imagined steps per candidate.
        num_samples: N, candidates per task.
        sigma: Noise scale on the proposer's raw actions.
        hold: Steps each noise draw is held for.
        snap: Snap every imagined action to the nearest row of `model.action_set`.
        score: "final" (the critic on the last imagined map) or "min" (the fewest steps over the imagined maps).
        seed: Seeds the candidate noise.
        max_rows: Candidate rollouts evaluated at once (bounds memory; the plan does not depend on it).
    """

    def __init__(
        self,
        model: PlayWM,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        horizon: int = 8,
        num_samples: int = 1000,
        sigma: float = 0.5,
        hold: int = 1,
        snap: bool = True,
        score: str = "final",
        seed: int = 0,
        max_rows: int = 32768,
    ):
        if score not in ("final", "min"):
            raise ValueError(f"score must be 'final' or 'min', got {score!r}")
        if horizon < 1 or num_samples < 1 or hold < 1:
            raise ValueError("horizon, num_samples and hold must be positive")
        self.model, self.horizon, self.N, self.sigma, self.hold = model, horizon, num_samples, sigma, hold
        self.snap, self.score, self.max_rows = snap, score, max_rows
        dev = model.action_set.device
        self.mean, self.std = act_mean.float().to(dev), act_std.float().to(dev)
        self.gen = torch.Generator().manual_seed(seed)
        self.last: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def plan(self, init_pixels: torch.Tensor, goal_pixels: torch.Tensor, action_dim: int, **_: object) -> torch.Tensor:
        """Plan from the newest frames to the goal.

        Args:
            init_pixels: (B, H, 3, S, S) normalized frames, oldest first (H >= 1; the last two are used).
            goal_pixels: (B, 1, 3, S, S) normalized goal frames.
            action_dim: A (one model step is one raw action).

        Returns:
            (B, horizon, A) normalized actions of the chosen candidates.
        """
        m = self.model
        enc, world, critic, prop = m.encoder, m.world, m.critic, m.proposer
        if action_dim != m.action_dim:
            raise ValueError(f"action_dim {action_dim} != the model's {m.action_dim}")
        dev = m.action_set.device
        B, H, N, h, A = init_pixels.shape[0], init_pixels.shape[1], self.N, self.horizon, action_dim
        cur_map = enc.map(init_pixels[:, -1].to(dev))
        prev_map = enc.map(init_pixels[:, -2].to(dev)) if H > 1 else cur_map
        goal_map = enc.map(goal_pixels[:, -1].to(dev))
        prev_phi, cur_phi, goal_phi = enc.phi(prev_map), enc.phi(cur_map), enc.phi(goal_map)

        n_draw = -(-h // self.hold)
        eps = torch.randn(B, N, n_draw, A, generator=self.gen).to(dev)
        eps[:, 0] = 0
        acts = torch.empty(B, N, h, A, device=dev)
        cost = torch.empty(B, N, device=dev)
        tc = max(1, self.max_rows // N)
        for c0 in range(0, B, tc):
            c1 = min(B, c0 + tc)
            b, nb = c1 - c0, (c1 - c0) * N

            def rep(x: torch.Tensor) -> torch.Tensor:
                return x[c0:c1, None].expand(b, N, *x.shape[1:]).reshape(nb, *x.shape[1:])  # noqa: B023

            mp, mc, pp, pc, pg, mg = rep(prev_map), rep(cur_map), rep(prev_phi), rep(cur_phi), rep(goal_phi), rep(goal_map)
            noise = self.sigma * eps[c0:c1].reshape(nb, n_draw, A)
            Ac = acts[c0:c1].view(nb, h, A)
            best = torch.full((nb,), float("inf"), device=dev)
            for t in range(h):
                a = (prop(pp, pc, pg) + noise[:, t // self.hold]).clamp(-1, 1)
                if self.snap:
                    a = m.snap(a)
                Ac[:, t] = a
                mn = world(mp, mc, a)
                mp, mc = mc, mn
                pp, pc = pc, enc.phi(mn)
                if self.score == "min":
                    best = torch.minimum(best, critic(mc, mg))
            cost[c0:c1] = (critic(mc, mg) if self.score == "final" else best).view(b, N)
        pick = cost.argmin(1)
        chosen = acts[torch.arange(B, device=dev), pick]  # (B, h, A) raw
        self.last = {"acts": acts, "cost": cost, "pick": pick}
        return (chosen - self.mean) / self.std
