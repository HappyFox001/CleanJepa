"""Known-answer mathematical invariant and end-to-end CPU tests for SphereWMPlanner."""

from __future__ import annotations

import json

import pytest
import torch
from helpers import TINY_MODEL, _load_recipe, _tiny_encoder

from cleanjepa import (
    CausalSubspace,
    FisherRaoSphereMap,
    IntentActionActor,
    JEPAWorldModel,
    MPCPolicy,
    RolloutProcrustesRefiner,
    SphereWMPlanner,
    build_planner,
    first_hitting_cost,
)
from cleanjepa.checkpoint import build_world_model, save_world_model
from cleanjepa.worlds import Grid9PlanningWorld


def test_causal_subspace_annihilates_background_and_gates_lp2_cost():
    """Known-answer test (Prop 5(ii)): LP2 isolates controllable coords, sets lp2_active, strips cost noise."""
    torch.manual_seed(0)
    n, d_ctrl, d_bg = 300, 2, 4
    y_t = torch.randn(n, d_ctrl)
    a_t = torch.randn(n, d_ctrl)
    y_next = y_t + 0.5 * a_t
    # High-variance exogenous background independent of actions.
    b_t = 3.0 * torch.randn(n, d_bg)
    b_next = 0.9 * b_t + 0.5 * torch.randn(n, d_bg)

    z_t = torch.cat([y_t, b_t], dim=1)
    z_next = torch.cat([y_next, b_next], dim=1)

    sub = CausalSubspace(k_dyn=d_ctrl, ridge=1e-3).fit(z_t, a_t, z_next)
    assert sub.fitted and sub.basis is not None and sub.basis.shape == (d_ctrl + d_bg, d_ctrl)
    assert sub.basis[:d_ctrl].pow(2).sum().item() > 1.98
    assert sub.basis[d_ctrl:].pow(2).sum().item() < 0.02
    assert sub.exog_ratio > 0.50 and sub.lp2_active is True

    # Under LP2 scoring, a candidate matching controllable coords but with huge background distractor
    # noise must still beat a candidate that misses controllable coords with zero background noise.
    goal = torch.zeros(1, 1, d_ctrl + d_bg)
    cand_good_noisy_bg = torch.tensor([[0.0, 0.0, 10.0, -10.0, 8.0, -8.0]]).unsqueeze(0)  # (1, K=1, D)
    cand_bad_clean_bg = torch.tensor([[2.0, 2.0, 0.0, 0.0, 0.0, 0.0]]).unsqueeze(0)
    traj = torch.stack([cand_good_noisy_bg, cand_bad_clean_bg], dim=1)  # (B=1, S=2, K=1, D)
    costs_lp2 = first_hitting_cost(traj, goal, eps0=0.0, subspace=sub)
    assert costs_lp2[0, 0] < costs_lp2[0, 1]


def test_procrustes_refiner_recovers_known_rotation_and_self_gates():
    """Known-answer test: SVD Procrustes recovers an exact SO(k) drift and self-gates OFF on clean data."""
    torch.manual_seed(0)
    n, d = 80, 6
    z_true = torch.randn(n, d)

    rot_true = torch.eye(d)
    rot_true[0, 0], rot_true[0, 1] = 0.0, -1.0
    rot_true[1, 0], rot_true[1, 1] = 1.0, 0.0
    z_drifted = z_true @ rot_true

    ref = RolloutProcrustesRefiner(rank_k=d, min_mse_ratio=0.85).fit(z_drifted, z_true)
    assert ref.active is True
    assert ref.mse_ratio < 1e-4
    assert torch.allclose(ref.refine(z_drifted), z_true, atol=1e-4)

    z_clean = z_true + 1e-3 * torch.randn_like(z_true)
    ref_off = RolloutProcrustesRefiner(rank_k=d, min_mse_ratio=0.85).fit(z_clean, z_true)
    assert ref_off.active is False
    assert torch.equal(ref_off.refine(z_clean), z_clean)


def test_fisher_rao_sphere_radius2_collapse_immunity_basin_gate_and_surgery():
    """Known-answer test (Prop 1 & Surgery): ||u_i||_2 = 2, collapse -> 0, basin gate, exact surgery reroute."""
    dirs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # state 0 (start)
            [0.0, 1.0, 0.0, 0.0],  # state 1 (top door)
            [0.0, 0.0, 1.0, 0.0],  # state 2 (south tunnel)
            [0.0, 0.0, 0.0, 1.0],  # state 3 (goal)
        ]
    )
    ep_top = dirs[[0, 1, 3]]
    ep_bot = dirs[[0, 2, 3]]
    sphere = FisherRaoSphereMap(
        n_states=4, kappa=20.0, gamma=0.9, vi_iters=32, wp_trust_min=0.0, k_steps=1, v_basin=0.95, seed=0
    )
    sphere.fit([ep_top, ep_top, ep_bot], [ep_top, ep_top, ep_bot])

    # 1. Exact radius-2 norm on every row of u_trans and row-stochastic T = u^2 / 4.
    row_norms = sphere.u_trans.norm(p=2, dim=-1)
    assert torch.allclose(row_norms, torch.full_like(row_norms, 2.0), atol=1e-5)
    assert torch.allclose(sphere.transition_matrix.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert sphere.ambient_centroids is not None and sphere.ambient_centroids.shape == (4, 4)

    # 2. Collapse immunity: identical/constant latents yield zero log-density-ratio (uniform belief).
    log_r = sphere.log_density_ratio(torch.zeros(3, 4))
    assert torch.allclose(log_r, torch.zeros_like(log_r), atol=1e-6)

    # 3. Basin hysteresis gate: when already at the goal state (V >= v_basin), returns None.
    wp_in_basin, _, _ = sphere.propose_waypoint(dirs[3:4], dirs[3:4])
    assert wp_in_basin is None

    # 4. Closed-form zero-gradient edge surgery severing start -> top_door preserves ||u_i||_2 = 2 and reroutes.
    s0 = int(sphere.posterior(dirs[0:1]).argmax(dim=-1).item())
    s_top = int(sphere.posterior(dirs[1:2]).argmax(dim=-1).item())
    s_bot = int(sphere.posterior(dirs[2:3]).argmax(dim=-1).item())
    assert s0 != s_top and s_top != s_bot

    sphere.edge_surgery(s0, s_top, damp=0.0)
    assert torch.allclose(sphere.u_trans.norm(p=2, dim=-1), torch.full((4,), 2.0), atol=1e-5)
    assert sphere.transition_matrix[s0, s_top].item() == 0.0

    wp_sub, wp_amb, active_mask = sphere.propose_waypoint(dirs[0:1], dirs[3:4], k_steps=1)
    assert wp_sub is not None and wp_amb is not None and active_mask is not None
    assert bool(active_mask[0].item()) is True
    assert int(sphere.posterior(wp_sub).argmax(dim=-1).item()) == s_bot


def test_first_hitting_cost_prefers_early_goal_arrival_over_terminal_drift():
    """Known-answer test: J_reach prefers reaching the goal at t=1 and drifting vs. never reaching it."""
    goal = torch.zeros(1, 1, 2)
    c0 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    c1 = torch.tensor([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0]])
    traj = torch.stack([c0, c1], dim=0).unsqueeze(0)

    costs = first_hitting_cost(traj, goal, eps0=5e-3)
    assert costs.shape == (1, 2)
    assert torch.isclose(costs[0, 0], torch.tensor(5e-3), atol=1e-6)
    assert torch.isclose(costs[0, 1], torch.tensor(0.125 + 5e-3), atol=1e-6)
    assert costs[0, 0] < costs[0, 1]


@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_sphere_wm_planner_shapes_invariants_and_zero_backbone_drift(representation):
    """SphereWMPlanner works on both cls and patch JEPAWorldModel without mutating weights or modes."""
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).train()
    model.projector.eval()
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}

    planner = build_planner("sphere_wm", model, horizon=3, num_samples=12, n_steps=2, max_batch=5, seed=0)
    assert isinstance(planner, SphereWMPlanner)
    init_px = torch.randn(2, 2, 3, 28, 28)
    goal_px = torch.randn(2, 1, 3, 28, 28)
    past = torch.randn(2, 1, 2)

    if representation == "cls":
        eps_z = [torch.randn(10, 32) for _ in range(8)]
        eps_a = [torch.randn(9, 2) for _ in range(8)]
        stats = planner.fit(eps_z, eps_a, k_dyn=8, n_states=8, rank_k=4, rollout_horizon=2)
        assert 0.0 <= stats["geo_trust"] <= 1.0
        assert 0.0 <= stats["lp2_exog_ratio"] <= 1.0

    plan = planner.plan(init_px, goal_px, action_dim=2, past_actions=past)
    assert plan.shape == (2, 3, 2) and torch.isfinite(plan).all()
    assert [m.training for m in model.modules()] == modes
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())

    plan_ws = planner.plan(init_px, goal_px, action_dim=2, past_actions=past, init_mean=plan[:, 1:])
    assert plan_ws.shape == (2, 3, 2) and torch.isfinite(plan_ws).all()


class _ExactRolloutModel(torch.nn.Module):
    """Exact additive dynamics s_{t+1} = s_t + a_t for deterministic known-answer planner tests."""

    history_size = 1

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        return pixels.flatten(2)

    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        steps = init_emb[:, -1:] + action_seq.cumsum(dim=1)
        return torch.cat([init_emb, steps], dim=1)


def test_sphere_wm_per_episode_anytime_stopping_and_intact_dual_proposals():
    """Per-episode residual-ratio anytime stopping halts solved task at round 1 while unsolved continues."""
    torch.manual_seed(0)
    model = _ExactRolloutModel()
    planner = SphereWMPlanner(
        model, horizon=2, num_samples=16, topk=4, n_steps=4, var_scale=0.05, action_clip=0.1, u_done=0.20, seed=0
    )
    # Task 0 starts at goal (u = 0 -> halts at round 1); Task 1 is unreachable within action_clip (keeps refining).
    start = torch.zeros(2, 1, 1, 1, 2)
    goal = torch.tensor([[[[[0.0, 0.0]]]], [[[[10.0, 10.0]]]]])
    plan = planner.plan(start, goal, action_dim=2)
    assert plan.shape == (2, 2, 2)
    assert planner.last_rounds_used is not None
    assert planner.last_rounds_used[0].item() == 1.0
    assert planner.last_rounds_used[1].item() > 1.0

    # Also verify optional INTACT actor dual-proposal warm-start on a real cls JEPAWorldModel.
    actor = IntentActionActor(embed_dim=32, action_emb_dim=32, action_dim=2, hidden_dim=32)
    intact_model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation="cls", intent_actor=actor, **TINY_MODEL
    ).eval()
    p_intact = SphereWMPlanner(intact_model, horizon=3, num_samples=8, topk=2, n_steps=2, seed=0)
    out = p_intact.plan(torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), action_dim=2)
    assert out.shape == (2, 3, 2) and torch.isfinite(out).all()


def test_eval_plan_recipe_auto_fits_sphere_wm_from_hdf5(tmp_path):
    """End-to-end check: recipes/eval_plan.py --env grid9-l0 --planner sphere_wm --data <h5> fits System 2."""
    import h5py
    import numpy as np

    torch.manual_seed(0)
    cfg = {
        "embed_dim": 32,
        "enc_depth": 1,
        "enc_heads": 4,
        "history_size": 2,
        "rep": "cls",
        "head": "direct",
        "pred_depth": 1,
        "pred_heads": 2,
        "reg": "sigreg",
        "img_size": 28,
        "patch_size": 7,
        "frameskip": 1,
    }
    model = build_world_model(cfg, action_dim=2).eval()
    ckpt = tmp_path / "wm.pt"
    save_world_model(str(ckpt), model, cfg, action_stats={"mean": torch.zeros(2), "std": torch.ones(2)})

    # Write a compact Grid9-layout HDF5 (ep_len / ep_offset) with 8 episodes of 10 frames.
    h5_path = tmp_path / "grid_l0.h5"
    n_eps, ep_len = 8, 10
    rng = np.random.default_rng(0)
    with h5py.File(h5_path, "w") as hf:
        hf["pixels"] = rng.integers(0, 255, size=(n_eps * ep_len, 72, 72, 3), dtype=np.uint8)
        hf["action"] = rng.normal(size=(n_eps * ep_len, 2)).astype(np.float32)
        hf["ep_len"] = np.full((n_eps,), ep_len, dtype=np.int64)
        hf["ep_offset"] = np.arange(0, n_eps * ep_len, ep_len, dtype=np.int64)

    out_json = tmp_path / "sphere_wm_grid9.json"
    eval_plan = _load_recipe("eval_plan")
    eval_plan.main(
        [
            "--env",
            "grid9-l0",
            "--ckpt",
            str(ckpt),
            "--data",
            str(h5_path),
            "--planner",
            "sphere_wm",
            "--num-eval",
            "2",
            "--horizon",
            "3",
            "--budget",
            "4",
            "--num-samples",
            "8",
            "--n-steps",
            "2",
            "--warm-start",
            "--sphere-eps",
            "0.005",
            "--sphere-u-done",
            "0.20",
            "--sphere-fit-episodes",
            "8",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["config"]["planner"] == "sphere_wm"
    assert payload["config"]["sphere_wm"]["u_done"] == pytest.approx(0.20)
    assert "sphere_wm_fit" in payload
    assert 0.0 <= payload["sphere_wm_fit"]["geo_trust"] <= 1.0
    assert "lp2_exog_ratio" in payload["sphere_wm_fit"]
    assert "procrustes_mse_ratio" in payload["sphere_wm_fit"]
    assert "success_rate" in payload["metrics"]

    # Also verify MPCPolicy direct integration on Grid9PlanningWorld.
    world = Grid9PlanningWorld("l0", 2, walk=4, min_dist=1, seed=0)
    policy = MPCPolicy(
        SphereWMPlanner(model, horizon=3, num_samples=8, topk=2, n_steps=2, seed=0),
        torch.zeros(2),
        torch.ones(2),
        img_size=28,
        device="cpu",
        history_size=2,
        warm_start=True,
    )
    res = world.rollout(policy, budget=4)
    assert res["success"].shape == (2,)
