"""Sphere-WM System-2 planner: per-episode anytime first-hitting CEM guided by LP2 causal
subspace, radius-2 Fisher-Rao Bellman geodesics, and self-gated Procrustes rollout refinement.

Reference:
    Muskus (2026), "Sphere-WM: Curved World Models with Riemannian Latent Planning and
    Zero-Gradient Surgery", Zenodo DOI: 10.5281/zenodo.25522652.

Fidelity note vs. full Sphere-WM paper (github.com/William-muskus/sphere-wm):
    This module implements the composable System-2 planner and first-hitting anytime search over
    CleanJepa's existing `JEPAWorldModel` backbones. The paper's full Grid9 benchmark numbers
    (89.0% macro) additionally pair this System-2 planner with Stage-1 `M=4` Gaussian Mixture
    `CausalMultimodalActor`, `0.5 * CLS + 0.5 * mean(patches)` pooling on native 72x72 ViT-Tiny/8,
    and a learned `FiberQuasimetricHead`.
"""

from __future__ import annotations

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.models.intact import goal_intent
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners._common import _autocast, check_amp, compile_rollout_fn, prepare_context
from cleanjepa.planners.sphere_geometry import (
    CausalSubspace,
    FisherRaoSphereMap,
    RolloutProcrustesRefiner,
    first_hitting_cost,
)
from cleanjepa.utils import eval_mode

__all__ = [
    "CausalSubspace",
    "FisherRaoSphereMap",
    "RolloutProcrustesRefiner",
    "SphereWMPlanner",
    "first_hitting_cost",
]

class SphereWMPlanner:
    """Composable Sphere-WM System-2 planner for any frozen `JEPAWorldModel`.

    Works out-of-the-box in zero-fit mode (first-hitting stopping-time objective `J_reach`,
    per-episode dimensionless residual-ratio anytime stopping `u < u_done`, and optional
    `model.intent_actor` warm-start) and upgrades automatically when `fit()` is called on offline
    trajectories (attaching `CausalSubspace`, `FisherRaoSphereMap` Bellman waypoints self-gated by
    held-out `geo_trust`, and self-gated `RolloutProcrustesRefiner`).

    Args:
        model: Frozen `JEPAWorldModel` (supports both `cls` and `patches` representations).
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per CEM round.
        topk: Number of elites used to update the sampling distribution.
        n_steps: Maximum number of CEM refinement rounds.
        var_scale: Initial sampling standard deviation in normalized action units.
        min_std: Lower bound on sampling standard deviation.
        action_clip: Optional symmetric bound `[-action_clip, action_clip]`.
        first_hitting_eps: Time-preference weight `eps0` in `J_reach = min_t (d_t + eps0 * t)`.
        u_done: Per-episode dimensionless residual ratio `u = sqrt(d_min / d_0)` stopping
            threshold (`0.0` disables early stopping; paper default `0.20`).
        wp_weight: Blend weight for Bellman geodesic waypoints when `geo_trust >= wp_trust_min`.
        intent_mode: INTACT goal intent mode when warm-starting from `model.intent_actor`.
        max_batch: Optional chunk size capping simultaneous rollouts.
        amp: Autocast dtype for encoder/rollout (`"none"` or `"bf16"`). Costs stay FP32.
        compile_rollout: Compile batched rollout on CUDA (`torch.compile(mode="reduce-overhead")`).
        seed: RNG seed for reproducible candidate sampling.
    """

    supports_warm_start = True

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 8,
        num_samples: int = 200,
        topk: int = 20,
        n_steps: int = 5,
        var_scale: float = 1.0,
        min_std: float = 1e-3,
        action_clip: float | None = None,
        first_hitting_eps: float = 5e-3,
        u_done: float = 0.0,
        wp_weight: float = 0.35,
        intent_mode: str = "goal_displacement",
        max_batch: int | None = None,
        amp: str = "none",
        compile_rollout: bool = False,
        seed: int = 0,
    ):
        if horizon < 1 or num_samples < 1 or n_steps < 1:
            raise ValueError(f"horizon, num_samples, and n_steps must be positive, got {(horizon, num_samples, n_steps)}")
        if not 1 <= topk <= num_samples:
            raise ValueError(f"topk={topk} must be in [1, num_samples={num_samples}]")
        if max_batch is not None and max_batch < 1:
            raise ValueError(f"max_batch must be positive when set, got {max_batch}")
        self.model = model
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.topk = int(topk)
        self.n_steps = int(n_steps)
        self.var_scale = float(var_scale)
        self.min_std = float(min_std)
        self.action_clip = action_clip
        self.first_hitting_eps = float(first_hitting_eps)
        self.u_done = float(u_done)
        self.wp_weight = float(wp_weight)
        self.intent_mode = intent_mode
        self.max_batch = max_batch
        self.amp = check_amp(amp)
        self.compile_rollout = bool(compile_rollout)
        self._compiled_rollout = None
        self.seed = int(seed)
        self.gen = torch.Generator().manual_seed(self.seed)

        # Optional post-hoc System-2 geometry attached via `fit(...)` with zero backbone drift.
        self.subspace: CausalSubspace | None = None
        self.sphere: FisherRaoSphereMap | None = None
        self.refiner: RolloutProcrustesRefiner | None = None
        self.last_rounds_used: torch.Tensor | None = None  # (B,) rounds used per task

    @torch.no_grad()
    def fit(
        self,
        episodes_latents: list[torch.Tensor],
        episodes_actions: list[torch.Tensor],
        *,
        k_dyn: int = 32,
        n_states: int = 96,
        rank_k: int = 16,
        rollout_horizon: int = 8,
    ) -> dict[str, float]:
        """Fit System-2 causal subspace, radius-2 sphere map, and self-gated Procrustes refiner.

        Leaves `self.model` parameters untouched. Operates on CLS latents `(T_e, D)` and
        normalized actions `(T_e - 1, A)` per trajectory.
        """
        z0_list, a_list, z1_list, valid_eps = [], [], [], []
        for z_ep, a_ep in zip(episodes_latents, episodes_actions, strict=True):
            if z_ep.ndim != 2 or z_ep.size(0) < 2:
                continue
            steps = min(z_ep.size(0) - 1, a_ep.size(0))
            if steps < 1:
                continue
            zf = z_ep.detach().float()
            af = a_ep.detach().float()
            z0_list.append(zf[:steps])
            a_list.append(af[:steps])
            z1_list.append(zf[1 : steps + 1])
            valid_eps.append((zf, af))
        if not z0_list:
            raise ValueError("No valid trajectories supplied to SphereWMPlanner.fit().")

        z_t = torch.cat(z0_list, dim=0)
        acts = torch.cat(a_list, dim=0)
        z_next = torch.cat(z1_list, dim=0)

        self.subspace = CausalSubspace(k_dyn=min(k_dyn, z_t.size(1))).fit(z_t, acts, z_next)
        eps_sub = [self.subspace.project(ep) for ep, _ in valid_eps]
        eps_amb = [ep for ep, _ in valid_eps]
        self.sphere = FisherRaoSphereMap(n_states=n_states, seed=self.seed).fit(eps_sub, eps_amb)

        # Fit self-gated multi-step Procrustes refiner on open-loop model rollouts (when CLS).
        ref_ratio = 1.0
        if getattr(self.model, "representation", "cls") == "cls":
            pred_rows, true_rows = [], []
            h_win = int(getattr(self.model, "history_size", 1))
            with eval_mode(self.model):
                dev = next(self.model.parameters()).device if any(True for _ in self.model.parameters()) else z_t.device
                for z_ep, a_ep in valid_eps[:64]:
                    h_r = min(rollout_horizon, z_ep.size(0) - h_win, a_ep.size(0) - (h_win - 1))
                    if h_r < 1:
                        continue
                    init = z_ep[:h_win].unsqueeze(0).to(dev)
                    act_seq = a_ep[: h_win - 1 + h_r].unsqueeze(0).to(dev)
                    roll = self.model.rollout(init, act_seq)[0, h_win:].detach().cpu().float()
                    tgt = z_ep[h_win : h_win + h_r].detach().cpu().float()
                    pred_rows.append(roll)
                    true_rows.append(tgt)
            if pred_rows:
                self.refiner = RolloutProcrustesRefiner(rank_k=rank_k).fit(
                    torch.cat(pred_rows, dim=0), torch.cat(true_rows, dim=0)
                )
                ref_ratio = self.refiner.mse_ratio

        return {
            "geo_trust": float(self.sphere.geo_trust),
            "lp2_exog_ratio": float(self.subspace.exog_ratio),
            "lp2_active": float(self.subspace.lp2_active),
            "procrustes_mse_ratio": float(ref_ratio),
            "procrustes_active": float(self.refiner.active) if self.refiner is not None else 0.0,
        }

    def _rollout_for(self, device: torch.device):
        if not self.compile_rollout or device.type != "cuda":
            return self.model.rollout
        if self._compiled_rollout is None:
            self._compiled_rollout = compile_rollout_fn(self.model.rollout)
        return self._compiled_rollout

    def _rollout_trajectories(
        self,
        init_emb: torch.Tensor,
        past_actions: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Roll out candidate plans in memory-bounded chunks, returning `(B, S, K, ...)`."""
        b, s, k, a = candidates.shape
        h = init_emb.size(1)
        flat = candidates.reshape(b * s, k, a)
        step = b * s if self.max_batch is None else max(1, self.max_batch)
        rollout = self._rollout_for(candidates.device)
        chunks = []
        for i in range(0, b * s, step):
            item = torch.arange(i, min(i + step, b * s), device=candidates.device) // s
            act_seq = torch.cat([past_actions[item], flat[i : i + step]], dim=1)
            with _autocast(self.amp, candidates.device):
                chunks.append(rollout(init_emb[item], act_seq)[:, h:].clone())
        full = torch.cat(chunks, dim=0)
        return full.reshape(b, s, k, *full.shape[2:])

    def _actor_rollout(
        self, init_emb: torch.Tensor, past_actions: torch.Tensor, target_vec: torch.Tensor, action_dim: int
    ) -> torch.Tensor | None:
        """Roll out `model.intent_actor` toward `target_vec (B, D)` when attached."""
        actor = getattr(self.model, "intent_actor", None)
        if actor is None or init_emb.ndim != 3:
            return None
        b, h = init_emb.shape[:2]
        emb = init_emb
        actions = torch.cat([past_actions, past_actions.new_zeros(b, 1, action_dim)], dim=1)
        prev = past_actions[:, -1] if h > 1 else past_actions.new_zeros(b, action_dim)
        seq = []
        for step in range(self.horizon):
            cur = emb[:, -1]
            intent = goal_intent(cur, target_vec, self.intent_mode, float(self.horizon - step))
            act = actor(cur, intent, self.model.encode_actions(prev))[0].float()
            seq.append(act)
            if step == self.horizon - 1:
                break
            actions = torch.cat([actions[:, :-1], act[:, None]], dim=1)
            ctx = self.model.history_size
            nxt = self.model.predict(emb[:, -ctx:], self.model.encode_actions(actions[:, -ctx:]))[:, -1:].float()
            emb = torch.cat([emb, nxt], dim=1)
            actions = torch.cat([actions, actions.new_zeros(b, 1, action_dim)], dim=1)
            prev = act
        return torch.stack(seq, dim=1)

    def _initial_mean(
        self, init_mean: torch.Tensor | None, batch: int, action_dim: int, device: torch.device
    ) -> torch.Tensor:
        if init_mean is None:
            return torch.zeros(batch, self.horizon, action_dim, device=device)
        if init_mean.ndim != 3 or init_mean.size(0) != batch or init_mean.size(2) != action_dim:
            raise ValueError(
                f"init_mean must have shape (B, h, A) = ({batch}, h, {action_dim}), got {tuple(init_mean.shape)}"
            )
        if init_mean.size(1) > self.horizon:
            raise ValueError(f"init_mean has {init_mean.size(1)} steps, but horizon={self.horizon}")
        mean = init_mean.detach().to(device=device, dtype=torch.float32)
        if mean.size(1) < self.horizon:
            mean = torch.cat(
                [mean, torch.zeros(batch, self.horizon - mean.size(1), action_dim, device=device)], dim=1
            )
        return mean

    def _eval_metric_space(self, z: torch.Tensor) -> torch.Tensor:
        """Return latent in LP2 causal subspace if `lp2_active`, else ambient FP32."""
        if self.subspace is not None and self.subspace.fitted and self.subspace.lp2_active and z.ndim >= 2:
            if z.size(-1) == self.subspace.basis.size(0):
                return self.subspace.project(z)
        return z.float()

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
        init_mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize a `(B, horizon, action_dim)` action plan minimizing first-hitting cost `J_reach`."""
        with eval_mode(self.model):
            b = init_pixels.size(0)
            s = self.num_samples
            device = init_pixels.device

            init_emb, past, goal_emb = prepare_context(
                self.model, init_pixels, goal_pixels, action_dim, past_actions, 1, amp=self.amp
            )

            # Optional Bellman geodesic waypoint when System 2 is fitted and self-gated ON.
            wp_sub = wp_amb = wp_mask = None
            if (
                self.sphere is not None
                and self.sphere.fitted
                and init_emb.ndim == 3
                and self.sphere.geo_trust >= self.sphere.wp_trust_min
            ):
                cur_sub = self.subspace.project(init_emb[:, -1]) if self.subspace is not None else init_emb[:, -1]
                goal_sub = self.subspace.project(goal_emb[:, -1]) if self.subspace is not None else goal_emb[:, -1]
                wp_sub, wp_amb, wp_mask = self.sphere.propose_waypoint(cur_sub, goal_sub)

            # Proposition 2 dual-proposal warm-start (direct goal + Bellman waypoint if INTACT actor attached).
            actor_direct = self._actor_rollout(init_emb, past, goal_emb[:, -1], action_dim)
            actor_wp = (
                self._actor_rollout(init_emb, past, wp_amb, action_dim)
                if (actor_direct is not None and wp_amb is not None)
                else None
            )

            if init_mean is not None:
                mean = self._initial_mean(init_mean, b, action_dim, device)
            elif actor_direct is not None:
                mean = actor_direct
            else:
                mean = torch.zeros(b, self.horizon, action_dim, device=device)

            # Baseline distance d_0 for scale-invariant residual ratio u = sqrt(d_min / d_0).
            z_cur_m = self._eval_metric_space(init_emb[:, -1])
            z_goal_m = self._eval_metric_space(goal_emb[:, -1])
            d0 = (z_cur_m - z_goal_m).pow(2).flatten(1).mean(dim=-1).clamp_min(1e-6)

            std = torch.full((b, self.horizon, action_dim), self.var_scale, device=device)
            best_plan = mean.clone()
            best_cost = torch.full((b,), float("inf"), device=device)
            best_u = torch.ones((b,), device=device)
            open_mask = torch.ones((b,), dtype=torch.bool, device=device)
            rounds_used = torch.zeros((b,), device=device)
            stale_rounds = torch.zeros((b,), dtype=torch.long, device=device)

            for r_idx in range(self.n_steps):
                idx = torch.nonzero(open_mask, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    break
                n_open = int(idx.numel())
                noise = torch.randn(n_open, s, self.horizon, action_dim, generator=self.gen).to(device=device)
                noise[:, 0].zero_()  # Pin mean / elite proposal in slot 0.
                candidates = mean[idx].unsqueeze(1) + std[idx].unsqueeze(1) * noise
                candidates[:, 0] = best_plan[idx] if r_idx > 0 else mean[idx]
                if r_idx == 0 and s >= 2:
                    if actor_direct is not None:
                        candidates[:, 1] = actor_direct[idx]
                    if actor_wp is not None and s >= 3:
                        candidates[:, 2] = actor_wp[idx]
                if self.action_clip is not None:
                    candidates = candidates.clamp(-self.action_clip, self.action_clip)

                traj = self._rollout_trajectories(init_emb[idx], past[idx], candidates)
                wp_sub_i = wp_sub[idx] if wp_sub is not None else None
                wp_mask_i = wp_mask[idx] if wp_mask is not None else None
                with disable_autocast(device):
                    costs = first_hitting_cost(
                        traj,
                        goal_emb[idx],
                        eps0=self.first_hitting_eps,
                        refiner=self.refiner,
                        subspace=self.subspace,
                        waypoint_sub=wp_sub_i,
                        waypoint_mask=wp_mask_i,
                        wp_weight=self.wp_weight if wp_sub_i is not None else 0.0,
                    )

                prev_c = best_cost[idx].clone()
                min_cost, min_idx = costs.min(dim=1)
                ar = torch.arange(n_open, device=device)
                improved = min_cost < prev_c
                if improved.any():
                    cand_best = candidates[ar, min_idx]
                    best_plan[idx] = torch.where(improved[:, None, None], cand_best, best_plan[idx])
                    best_cost[idx] = torch.where(improved, min_cost, prev_c)
                    # Dimensionless residual ratio u = sqrt(d_min / d_0) of winning trajectory.
                    best_traj = self._eval_metric_space(traj[ar, min_idx])  # (n_open, K, ...)
                    g_i = z_goal_m[idx].unsqueeze(1)
                    d_min = (best_traj - g_i).pow(2).flatten(2).mean(dim=-1).amin(dim=-1)
                    u_new = torch.sqrt((d_min / d0[idx]).clamp_min(0.0)).clamp(0.0, 1.0)
                    best_u[idx] = torch.where(improved, torch.minimum(best_u[idx], u_new), best_u[idx])

                elite_idx = costs.topk(self.topk, dim=1, largest=False).indices
                gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.horizon, action_dim)
                elites = torch.gather(candidates, dim=1, index=gather_idx)
                mean[idx] = elites.mean(dim=1)
                std[idx] = elites.std(dim=1, correction=min(1, self.topk - 1)).clamp_min(self.min_std)

                rounds_used[idx] += 1.0
                if self.u_done > 0.0:
                    rel_imp = torch.where(
                        torch.isfinite(prev_c),
                        (prev_c - best_cost[idx]) / prev_c.clamp_min(1e-6),
                        torch.ones_like(prev_c),
                    )
                    stale_rounds[idx] = torch.where(
                        rel_imp < 0.01, stale_rounds[idx] + 1, torch.zeros_like(stale_rounds[idx])
                    )
                    done_i = (
                        (best_u[idx] < self.u_done)
                        | ((best_u[idx] < 0.35) & (rel_imp < 0.01))
                        | (stale_rounds[idx] >= 2)
                    )
                    open_mask[idx] = ~done_i

            self.last_rounds_used = rounds_used
            return best_plan
