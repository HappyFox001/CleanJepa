"""Geometric building blocks for Sphere-WM System-2 planning: LP2 causal subspace,
radius-2 Fisher-Rao spherical state map, self-gated orthogonal Procrustes rollout refiner,
and first-hitting stopping-time cost.

Reference:
    Muskus (2026), "Sphere-WM: Curved World Models with Riemannian Latent Planning and
    Zero-Gradient Surgery", Zenodo DOI: 10.5281/zenodo.25522652.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _ridge_predict(x: torch.Tensor, y: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Closed-form ridge regression prediction X @ (X^T X + ridge I)^{-1} X^T Y in FP32."""
    x32 = x.float()
    y32 = y.float()
    ones = torch.ones(x32.size(0), 1, device=x32.device, dtype=torch.float32)
    xa = torch.cat([x32, ones], dim=1)
    gram = xa.T @ xa
    eye = torch.eye(gram.size(0), device=gram.device, dtype=torch.float32)
    eye[-1, -1] = 0.0  # Do not regularize intercept.
    w = torch.linalg.solve(gram + ridge * eye, xa.T @ y32)
    return xa @ w


class CausalSubspace:
    """Closed-form LP2 causal dynamics subspace isolating action-controllable directions.

    Given transitions `(z_t, a_t, z_{t+1})`, estimates the action-effect residual
    `delta_act = E[dz | z, a] - E[dz | z]` by ridge regression and keeps the top-`k_dyn`
    eigenvectors of `Cov(delta_act)`. Action-invariant background directions lie in the
    nullspace of `Cov(delta_act)` and are projected out. Sets `lp2_active = True` when the
    orthogonal exogenous variance fraction `exog_ratio` exceeds `exog_thresh` (default 0.50).
    """

    def __init__(self, k_dyn: int = 32, ridge: float = 1e-2, exog_thresh: float = 0.50):
        if k_dyn < 1:
            raise ValueError(f"k_dyn must be positive, got {k_dyn}")
        self.k_dyn = int(k_dyn)
        self.ridge = float(ridge)
        self.exog_thresh = float(exog_thresh)
        self.mu_z: torch.Tensor | None = None
        self.inv_scale: torch.Tensor | None = None
        self.basis: torch.Tensor | None = None  # (D, k) orthonormal columns
        self.exog_ratio: float = 0.0
        self.lp2_active: bool = False

    @property
    def fitted(self) -> bool:
        return self.basis is not None

    @torch.no_grad()
    def fit(self, z_t: torch.Tensor, actions: torch.Tensor, z_next: torch.Tensor) -> CausalSubspace:
        """Fit causal subspace from transition triples: z_t (N, D), actions (N, A), z_next (N, D)."""
        z0 = z_t.detach().float()
        z1 = z_next.detach().float()
        act = actions.detach().float()
        if z0.ndim != 2 or z1.shape != z0.shape or act.ndim != 2 or act.size(0) != z0.size(0):
            raise ValueError("Expected z_t (N, D), actions (N, A), z_next (N, D) with matching N and D.")
        if z0.size(0) < 4:
            raise ValueError(f"Need at least 4 transitions to fit CausalSubspace, got {z0.size(0)}")

        mu = z0.mean(dim=0)
        std = z0.std(dim=0, correction=0).clamp_min(1e-4)
        inv = 1.0 / std
        z0_n = (z0 - mu) * inv
        dz_n = (z1 - z0) * inv
        act_n = (act - act.mean(dim=0)) / act.std(dim=0, correction=0).clamp_min(1e-4)

        pred_state = _ridge_predict(z0_n, dz_n, ridge=self.ridge)
        pred_joint = _ridge_predict(torch.cat([z0_n, act_n], dim=1), dz_n, ridge=self.ridge)
        delta_act = pred_joint - pred_state
        delta_c = delta_act - delta_act.mean(dim=0, keepdim=True)
        cov = (delta_c.T @ delta_c) / max(1, delta_c.size(0) - 1)
        cov = 0.5 * (cov + cov.T)

        eigvals, eigvecs = torch.linalg.eigh(cov)
        k = min(self.k_dyn, z0.size(1))
        top_idx = torch.argsort(eigvals, descending=True)[:k]
        basis, _ = torch.linalg.qr(eigvecs[:, top_idx].contiguous())  # (D, k) orthonormal

        # Measure exogenous transition variance orthogonal to the controllable subspace.
        dz_raw = z1 - z0
        dz_proj = dz_raw @ basis
        raw_var = float(dz_raw.var(dim=0).sum().item()) + 1e-8
        sub_var = float(dz_proj.var(dim=0).sum().item()) + 1e-8
        self.exog_ratio = max(0.0, 1.0 - min(1.0, sub_var / raw_var))
        self.lp2_active = self.exog_ratio > self.exog_thresh

        self.mu_z = mu
        self.inv_scale = inv
        self.basis = basis
        return self

    @torch.no_grad()
    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Project latents `(..., D)` onto the standardized causal subspace `(..., k)`."""
        if not self.fitted:
            return z.float()
        mu = self.mu_z.to(device=z.device, dtype=torch.float32)
        inv = self.inv_scale.to(device=z.device, dtype=torch.float32)
        basis = self.basis.to(device=z.device, dtype=torch.float32)
        return ((z.float() - mu) * inv) @ basis


class RolloutProcrustesRefiner:
    """Self-gated closed-form rank-k orthogonal Procrustes rollout drift refiner.

    Fits an orthogonal rotation `R in SO(k)` inside the top-`rank_k` PCA subspace of predicted
    rollout states to align drifted multi-step rollouts back onto the encoder manifold. Self-gates
    `active = True` only when held-out MSE strictly improves below `min_mse_ratio` and cosine
    similarity does not regress by more than 0.01.
    """

    def __init__(self, rank_k: int = 16, min_mse_ratio: float = 0.85):
        if rank_k < 1:
            raise ValueError(f"rank_k must be positive, got {rank_k}")
        self.rank_k = int(rank_k)
        self.min_mse_ratio = float(min_mse_ratio)
        self.active = False
        self.mse_ratio = 1.0
        self.mu_pred: torch.Tensor | None = None
        self.mu_true: torch.Tensor | None = None
        self.basis: torch.Tensor | None = None  # (D, k)
        self.rot: torch.Tensor | None = None  # (k, k) in SO(k)

    def _fit_params(self, zp: torch.Tensor, zt: torch.Tensor) -> None:
        mu_p = zp.mean(dim=0)
        mu_t = zt.mean(dim=0)
        xp = zp - mu_p
        xt = zt - mu_t

        k = min(self.rank_k, zp.size(1), zp.size(0))
        _, _, vh = torch.linalg.svd(xp, full_matrices=False)
        basis = vh[:k].T.contiguous()
        up = xp @ basis
        ut = xt @ basis

        u_svd, _, vt_svd = torch.linalg.svd(up.T @ ut, full_matrices=False)
        rot = u_svd @ vt_svd
        if torch.det(rot) < 0:
            u_svd = u_svd.clone()
            u_svd[:, -1] = -u_svd[:, -1]
            rot = u_svd @ vt_svd

        self.mu_pred = mu_p
        self.mu_true = mu_t
        self.basis = basis
        self.rot = rot

    @torch.no_grad()
    def fit(self, z_pred: torch.Tensor, z_true: torch.Tensor, val_frac: float = 0.2) -> RolloutProcrustesRefiner:
        """Fit and self-gate Procrustes refiner on paired `(z_pred, z_true)` of shape `(N, D)`."""
        zp = z_pred.detach().cpu().float()
        zt = z_true.detach().cpu().float()
        if zp.ndim != 2 or zt.shape != zp.shape:
            raise ValueError("Expected z_pred and z_true of shape (N, D).")
        n = zp.size(0)
        if n < 8:
            self.active = False
            return self

        n_val = max(2, int(round(n * val_frac)))
        n_tr = n - n_val
        self._fit_params(zp[:n_tr], zt[:n_tr])

        ref_va = self._apply(zp[n_tr:])
        raw_mse = (zp[n_tr:] - zt[n_tr:]).pow(2).mean().item()
        ref_mse = (ref_va - zt[n_tr:]).pow(2).mean().item()
        raw_cos = F.cosine_similarity(zp[n_tr:], zt[n_tr:], dim=-1).mean().item()
        ref_cos = F.cosine_similarity(ref_va, zt[n_tr:], dim=-1).mean().item()

        self.mse_ratio = ref_mse / max(raw_mse, 1e-12)
        self.active = bool((self.mse_ratio < self.min_mse_ratio) and (ref_cos >= raw_cos - 0.01))
        if self.active:
            self._fit_params(zp, zt)
        return self

    def _apply(self, z: torch.Tensor) -> torch.Tensor:
        mu_p = self.mu_pred.to(device=z.device, dtype=torch.float32)
        mu_t = self.mu_true.to(device=z.device, dtype=torch.float32)
        basis = self.basis.to(device=z.device, dtype=torch.float32)
        rot = self.rot.to(device=z.device, dtype=torch.float32)
        delta = z.float() - mu_p
        coords = delta @ basis
        orth = delta - coords @ basis.T
        return mu_t + (coords @ rot) @ basis.T + orth

    @torch.no_grad()
    def refine(self, z: torch.Tensor) -> torch.Tensor:
        """Apply orthogonal refinement when self-gated ON; exact identity otherwise."""
        if not self.active or self.rot is None:
            return z
        return self._apply(z).to(dtype=z.dtype)


class FisherRaoSphereMap:
    """Radius-2 Fisher-Rao spherical state map with Bellman geodesics and zero-gradient surgery.

    Each row `u[i]` of the transition amplitude matrix lives on the radius-2 sphere
    `||u[i]||_2 = 2` (`S^{S-1}(2)`), giving valid stochastic transition probabilities
    `T[i, j] = u[i, j]^2 / 4` (sum_j T[i, j] = 1). Emissions use self-normalized vMF density
    ratios so constant or collapsed latents produce uniform `r_s = 1` (zero reward).
    """

    def __init__(
        self,
        n_states: int = 96,
        kappa: float = 12.0,
        gamma: float = 0.95,
        vi_iters: int = 60,
        wp_trust_min: float = 0.45,
        k_steps: int = 3,
        v_far: float = 0.72,
        v_basin: float = 0.90,
        seed: int = 0,
    ):
        if n_states < 2:
            raise ValueError(f"n_states must be >= 2, got {n_states}")
        self.n_states = int(n_states)
        self.kappa = float(kappa)
        self.gamma = float(gamma)
        self.vi_iters = int(vi_iters)
        self.wp_trust_min = float(wp_trust_min)
        self.k_steps = int(k_steps)
        self.v_far = float(v_far)
        self.v_basin = float(v_basin)
        self.seed = int(seed)
        self.prototypes: torch.Tensor | None = None  # (S, k) unit vectors in subspace
        self.ambient_centroids: torch.Tensor | None = None  # (S, D) optional ambient centroids
        self.u_trans: torch.Tensor | None = None  # (S, S) on radius-2 sphere ||u_i||_2 = 2
        self.geo_trust: float = 0.0

    @property
    def fitted(self) -> bool:
        return self.prototypes is not None and self.u_trans is not None

    @property
    def transition_matrix(self) -> torch.Tensor:
        """Row-stochastic transition matrix `T[i, j] = u[i, j]^2 / 4`."""
        if self.u_trans is None:
            raise RuntimeError("FisherRaoSphereMap has not been fitted yet.")
        return self.u_trans.pow(2) * 0.25

    @torch.no_grad()
    def log_density_ratio(self, z_sub: torch.Tensor) -> torch.Tensor:
        """Self-normalized vMF log density ratios `(..., S)`: zero for constant/collapsed inputs."""
        if self.prototypes is None:
            raise RuntimeError("FisherRaoSphereMap has not been fitted yet.")
        proto = self.prototypes.to(device=z_sub.device, dtype=torch.float32)
        z_norm = F.normalize(z_sub.float(), dim=-1, eps=1e-8)
        logits = self.kappa * (z_norm @ proto.T)
        log_mean = torch.logsumexp(logits, dim=-1, keepdim=True) - math.log(proto.size(0))
        return logits - log_mean

    @torch.no_grad()
    def posterior(self, z_sub: torch.Tensor) -> torch.Tensor:
        """Normalized state belief `(..., S)` from self-normalized density ratios."""
        return F.softmax(self.log_density_ratio(z_sub), dim=-1)

    @torch.no_grad()
    def _init_prototypes(self, z_unit: torch.Tensor) -> torch.Tensor:
        """Deterministic farthest-point (k-means++) initialization on the unit sphere."""
        n = z_unit.size(0)
        s = min(self.n_states, n)
        gen = torch.Generator(device=z_unit.device).manual_seed(self.seed)
        first = int(torch.randint(0, n, (1,), generator=gen, device=z_unit.device).item())
        chosen = [first]
        min_dist = (1.0 - (z_unit @ z_unit[first])).clamp_min(0.0)
        for _ in range(1, s):
            nxt = int(torch.argmax(min_dist).item())
            chosen.append(nxt)
            dist = (1.0 - (z_unit @ z_unit[nxt])).clamp_min(0.0)
            min_dist = torch.minimum(min_dist, dist)
        proto = z_unit[chosen].clone()
        for _ in range(5):
            assign = torch.argmax(z_unit @ proto.T, dim=-1)
            for idx in range(s):
                mask = assign == idx
                if mask.any():
                    proto[idx] = F.normalize(z_unit[mask].mean(dim=0, keepdim=True), dim=-1, eps=1e-8)[0]
        return F.normalize(proto, dim=-1, eps=1e-8)

    @torch.no_grad()
    def fit(
        self,
        episodes_sub: list[torch.Tensor],
        episodes_ambient: list[torch.Tensor] | None = None,
    ) -> FisherRaoSphereMap:
        """Fit prototypes, radius-2 sphere transitions `u`, ambient centroids, and held-out `geo_trust`.

        Args:
            episodes_sub: List of trajectory tensors `(T_e, k)` in the causal subspace.
            episodes_ambient: Optional list of matching ambient latents `(T_e, D)` for waypoint centroids.
        """
        pairs = []
        for idx, ep in enumerate(episodes_sub):
            if ep.ndim == 2 and ep.size(0) >= 2:
                amb = episodes_ambient[idx].detach().float() if episodes_ambient is not None else None
                pairs.append((ep.detach().float(), amb))
        if not pairs:
            raise ValueError("Need at least one trajectory with >= 2 timesteps to fit FisherRaoSphereMap.")

        # 80/20 episode split so `geo_trust` is calibrated strictly on held-out episodes when available.
        n_ep = len(pairs)
        n_val = max(1, int(round(0.2 * n_ep))) if n_ep >= 5 else 0
        tr_pairs = pairs[: n_ep - n_val] if n_val > 0 else pairs
        va_pairs = pairs[n_ep - n_val :] if n_val > 0 else pairs

        all_z = torch.cat([p[0] for p in tr_pairs], dim=0)
        z_unit = F.normalize(all_z, dim=-1, eps=1e-8)
        self.prototypes = self._init_prototypes(z_unit)
        s = self.prototypes.size(0)

        # Estimate soft empirical transition counts and lift onto the radius-2 sphere ||u_i||_2 = 2.
        counts = torch.full((s, s), 1e-4, device=all_z.device, dtype=torch.float32)
        for ep, _ in tr_pairs:
            q = self.posterior(ep)
            counts += q[:-1].T @ q[1:]
        trans = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        self.u_trans = 2.0 * torch.sqrt(trans.clamp_min(0.0))

        # Calibrate unsupervised `geo_trust` on held-out trajectories.
        self.geo_trust = self._estimate_geo_trust([p[0] for p in va_pairs])

        # Refit transition counts and optional ambient centroids on all supplied episodes.
        if n_val > 0:
            counts = torch.full((s, s), 1e-4, device=all_z.device, dtype=torch.float32)
            for ep, _ in pairs:
                q = self.posterior(ep)
                counts += q[:-1].T @ q[1:]
            trans = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            self.u_trans = 2.0 * torch.sqrt(trans.clamp_min(0.0))

        if all(p[1] is not None for p in pairs):
            all_sub = torch.cat([p[0] for p in pairs], dim=0)
            all_amb = torch.cat([p[1] for p in pairs], dim=0)
            q_all = self.posterior(all_sub)  # (N, S)
            weights = q_all.sum(dim=0, keepdim=True).T.clamp_min(1e-6)  # (S, 1)
            self.ambient_centroids = (q_all.T @ all_amb) / weights  # (S, D)
        else:
            self.ambient_centroids = None
        return self

    @torch.no_grad()
    def _estimate_geo_trust(self, episodes_sub: list[torch.Tensor]) -> float:
        """Unsupervised held-out monotonicity score in [0, 1] for Bellman geodesic reliability."""
        geo_dists: list[float] = []
        step_dists: list[float] = []
        for ep in episodes_sub[:32]:
            t_len = ep.size(0)
            if t_len < 3:
                continue
            q = self.posterior(ep)
            v = self.bellman_value(q[-1])
            vals = (q[:-1] @ v).clamp_min(1e-8)
            g_d = -torch.log(vals)
            for idx in range(t_len - 1):
                geo_dists.append(float(g_d[idx].item()))
                step_dists.append(float(t_len - 1 - idx))
        if len(geo_dists) < 4:
            return 0.0
        x = torch.tensor(geo_dists, dtype=torch.float32)
        y = torch.tensor(step_dists, dtype=torch.float32)
        xc = x - x.mean()
        yc = y - y.mean()
        denom = xc.norm() * yc.norm()
        if denom <= 1e-8:
            return 0.0
        corr = float((xc @ yc / denom).item())
        return max(0.0, min(1.0, corr))

    def _edge_support(self, trans: torch.Tensor) -> torch.Tensor:
        """Binary reachable-edge adjacency mask from stochastic transition matrix `T`."""
        s = trans.size(0)
        support = (trans > (0.5 / s)).float()
        max_j = trans.argmax(dim=-1)
        support[torch.arange(s, device=trans.device), max_j] = 1.0
        return support

    @torch.no_grad()
    def bellman_value(self, goal_probs: torch.Tensor) -> torch.Tensor:
        """Exact discounted Bellman value iteration on the sphere graph: `(..., S) -> (..., S)`."""
        trans = self.transition_matrix.to(device=goal_probs.device, dtype=torch.float32)
        support = self._edge_support(trans)
        g = goal_probs.float()
        single = g.ndim == 1
        if single:
            g = g.unsqueeze(0)
        v = g.clone()
        for _ in range(self.vi_iters):
            cand = self.gamma * (v.unsqueeze(1) * support.unsqueeze(0))
            v_next = torch.maximum(g, cand.max(dim=-1).values)
            if (v_next - v).abs().max().item() < 1e-6:
                v = v_next
                break
            v = v_next
        return v[0] if single else v

    @torch.no_grad()
    def edge_surgery(self, src_state: int, dst_state: int, damp: float = 0.0) -> None:
        """Zero-gradient closed-form Fisher-Rao edge edit preserving exact `||u_i||_2 = 2`."""
        if self.u_trans is None:
            raise RuntimeError("FisherRaoSphereMap has not been fitted yet.")
        if not (0.0 <= damp <= 1.0):
            raise ValueError(f"damp must be in [0, 1], got {damp}")
        u = self.u_trans
        u[src_state, dst_state] = u[src_state, dst_state] * damp
        norm = u[src_state].norm(p=2)
        if norm > 1e-12:
            u[src_state] = u[src_state] * (2.0 / norm)
        else:
            u[src_state].zero_()
            u[src_state, src_state] = 2.0

    @torch.no_grad()
    def propose_waypoint(
        self,
        z_cur_sub: torch.Tensor,
        z_goal_sub: torch.Tensor,
        *,
        k_steps: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute `k_steps`-hop non-self-loop Bellman geodesic waypoint with `v_far`/`v_basin` gating.

        Returns:
            `(wp_sub, wp_ambient, active_mask)`:
            - `wp_sub`: `(B, k)` subspace waypoint prototype (or `None` if gated OFF / all in basin).
            - `wp_ambient`: `(B, D)` ambient centroid if ambient centroids were fitted, else `None`.
            - `active_mask`: `(B,)` bool mask indicating which batch items are outside the goal basin.
        """
        if not self.fitted or self.geo_trust < self.wp_trust_min:
            return None, None, None
        proto = self.prototypes.to(device=z_cur_sub.device, dtype=torch.float32)
        trans = self.transition_matrix.to(device=z_cur_sub.device, dtype=torch.float32)
        support = self._edge_support(trans)
        s = proto.size(0)

        q_cur = self.posterior(z_cur_sub)  # (B, S)
        q_goal = self.posterior(z_goal_sub)  # (B, S)
        val = self.bellman_value(q_goal)  # (B, S)
        cur_val = (q_cur * val).sum(dim=-1)  # (B,)
        active = cur_val < self.v_basin
        if not bool(active.any().item()):
            return None, None, None

        # Walk `k_steps` non-self-loop hops up the Bellman value gradient; stop early on goal arrival.
        steps = self.k_steps if k_steps is None else max(1, int(k_steps))
        b = z_cur_sub.size(0)
        state = q_cur.argmax(dim=-1)  # (B,)
        goal_idx = q_goal.argmax(dim=-1)
        ar = torch.arange(b, device=z_cur_sub.device)
        eye = torch.eye(s, device=z_cur_sub.device, dtype=torch.bool)

        for _ in range(steps):
            at_goal = state == goal_idx
            if bool(at_goal.all().item()):
                break
            reach = (support[state] > 0.5) & ~eye[state]  # exclude self-loops
            # Fallback to allowing self if a node has no non-self outgoing edge.
            has_nbr = reach.any(dim=-1, keepdim=True)
            reach = torch.where(has_nbr, reach, eye[state])
            scores = torch.where(reach, val, torch.full_like(val, -1.0))
            nxt = scores.argmax(dim=-1)
            # Only advance when moving strictly improves Bellman value.
            better = val[ar, nxt] > val[ar, state] + 1e-6
            state = torch.where((~at_goal) & better, nxt, state)

        wp_sub = proto[state]
        wp_amb = None
        if self.ambient_centroids is not None:
            amb_c = self.ambient_centroids.to(device=z_cur_sub.device, dtype=torch.float32)
            wp_amb = amb_c[state]
        return wp_sub, wp_amb, active


def first_hitting_cost(
    pred_traj: torch.Tensor,
    goal_emb: torch.Tensor,
    eps0: float = 5e-3,
    refiner: RolloutProcrustesRefiner | None = None,
    subspace: CausalSubspace | None = None,
    waypoint_sub: torch.Tensor | None = None,
    waypoint_mask: torch.Tensor | None = None,
    wp_weight: float = 0.0,
) -> torch.Tensor:
    """First-hitting stopping-time cost J_reach = min_{t=1..K} (d_t + eps0 * t).

    Scoring all `K` imagined steps instead of only `t = K` prevents receding-horizon planners
    from penalizing trajectories that reach the goal early and drift afterward. When `subspace`
    has `lp2_active=True` (high exogenous distractor variance), distances are computed in the
    distractor-stripped LP2 causal subspace.

    Args:
        pred_traj: `(B, S, K, ...)` imagined future latents (excluding history frames).
        goal_emb: `(B, 1, ...)` target goal latent.
        eps0: Small per-step time penalty favoring earlier arrival.
        refiner: Optional self-gated `RolloutProcrustesRefiner` (applied to CLS latents only).
        subspace: Optional `CausalSubspace` (used for LP2 distractor-stripped distance & waypoints).
        waypoint_sub: Optional `(B, k)` Bellman geodesic waypoint in the causal subspace.
        waypoint_mask: Optional `(B,)` bool mask activating waypoint shaping only outside goal basin.
        wp_weight: Blend weight for waypoint shaping when `waypoint_sub` is active.

    Returns:
        `(B, S)` first-hitting plan costs in FP32.
    """
    k = pred_traj.size(2)
    traj = pred_traj.float()
    goal = goal_emb.float()
    if refiner is not None and refiner.active and traj.ndim == 4:
        traj = refiner.refine(traj.reshape(-1, traj.size(-1))).reshape(traj.shape)

    # Switch to LP2 distractor-stripped causal subspace when exogenous variance > threshold.
    use_lp2 = subspace is not None and subspace.fitted and subspace.lp2_active and traj.ndim == 4
    if use_lp2:
        traj_eval = subspace.project(traj)
        goal_eval = subspace.project(goal)
    else:
        traj_eval = traj
        goal_eval = goal

    goal_exp = goal_eval.unsqueeze(1)  # (B, 1, 1, ...)
    reduce_dims = tuple(range(3, traj_eval.ndim))
    step_mse = (traj_eval - goal_exp).pow(2).mean(dim=reduce_dims)  # (B, S, K)
    step_idx = torch.arange(1, k + 1, device=traj.device, dtype=torch.float32)
    j_goal = (step_mse + eps0 * step_idx).min(dim=-1).values  # (B, S)

    if waypoint_sub is not None and wp_weight > 0.0 and traj.ndim == 4:
        traj_sub = subspace.project(traj) if (subspace is not None and subspace.fitted) else traj
        wp_unit = F.normalize(waypoint_sub.float(), dim=-1, eps=1e-8)[:, None, None, :]
        traj_unit = F.normalize(traj_sub, dim=-1, eps=1e-8)
        wp_dist = (1.0 - (traj_unit * wp_unit).sum(dim=-1)).min(dim=-1).values  # (B, S)
        blended = (1.0 - wp_weight) * j_goal + wp_weight * wp_dist
        if waypoint_mask is not None:
            return torch.where(waypoint_mask[:, None], blended, j_goal)
        return blended
    return j_goal
