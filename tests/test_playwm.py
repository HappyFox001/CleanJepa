"""PlayWM critic, proposer, planner, checkpoint/v2 bundle, and train_wm -> eval_plan integration tests."""

import json
import math
import sys

import pytest
import torch
from helpers import (
    TINY_TRAIN_ARGS,
    _load_recipe,
    _NormalizedDataset,
    _placeholder_data,
    _tiny_encoder,
)
from torch import nn

from cleanjepa import (
    ActionProposer,
    GoalValueCritic,
    JEPAWorldModel,
    PlayWMPlanner,
    build_planner,
    build_world_model,
    from_pretrained,
    save_pretrained,
)
from cleanjepa.checkpoint import load_world_model, save_world_model
from cleanjepa.models.playwm import (
    awr_proposer_loss,
    gcivl_loss,
    playwm_heads_loss,
    sample_hindsight_goals,
    snap_actions,
    steps_from_value,
)
from cleanjepa.worlds.grid9 import ACTIONS

MOVES = ACTIONS.float()  # (5, 2): stay, up, down, left, right


def _playwm_model(with_proposer: bool = True, embed_dim: int = 16, action_dim: int = 2) -> JEPAWorldModel:
    torch.manual_seed(0)
    return JEPAWorldModel(
        encoder=_tiny_encoder(),
        action_dim=action_dim,
        embed_dim=embed_dim,
        history_size=2,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=32,
        projector_hidden_dim=32,
        goal_critic=GoalValueCritic(embed_dim, hidden_dim=16, depth=2, gamma=0.99),
        action_proposer=ActionProposer(embed_dim, action_dim, hidden_dim=16, depth=2) if with_proposer else None,
    ).eval()


@pytest.mark.parametrize("gamma", [0.9, 0.99])
def test_steps_from_value_inverts_discounted_step_count(gamma):
    d = torch.tensor([0.0, 1.0, 3.0, 17.0, 60.0])
    v = -(1.0 - gamma**d) / (1.0 - gamma)
    assert torch.allclose(steps_from_value(v, gamma), d, atol=1e-3)
    assert steps_from_value(torch.tensor([0.5]), gamma).item() == 0.0


def test_snap_actions_returns_nearest_row():
    a = torch.tensor([[0.1, -0.2], [-0.9, 0.3], [0.2, 0.7], [0.6, 0.55]])
    assert snap_actions(a, MOVES).tolist() == [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]


class _ConstTwinCritic(nn.Module):
    """Deterministic twin critic returning fixed values for known-answer GCIVL checks."""

    def __init__(self, v1: torch.Tensor, v2: torch.Tensor, gamma: float = 0.9):
        super().__init__()
        self.gamma = gamma
        self.v1 = nn.Parameter(v1.clone())
        self.v2 = nn.Parameter(v2.clone())

    def twins(self, z_s: torch.Tensor, z_g: torch.Tensor):
        # Differentiate by sign of z_s[:, 0]: positive selects slot 0..B-1, negative selects sp values.
        return self.v1[: z_s.size(0)] + 0.0 * z_s[:, 0], self.v2[: z_s.size(0)] + 0.0 * z_g[:, 0]


class _TargetSplitCritic(nn.Module):
    def __init__(self, s_vals: tuple[torch.Tensor, torch.Tensor], sp_vals: tuple[torch.Tensor, torch.Tensor], gamma=0.9):
        super().__init__()
        self.gamma = gamma
        self.s_vals, self.sp_vals = s_vals, sp_vals

    def twins(self, z_s: torch.Tensor, z_g: torch.Tensor):
        return self.s_vals if (z_s[:, 0] >= 0).all() else self.sp_vals


def test_gcivl_loss_known_expectile_weights_and_clamping():
    gamma, tau = 0.9, 0.7
    # Row 0: reached (r=0, m=0 -> q=0); Row 1: unreached with sp below -1/(1-gamma)=-10 (clamped to -10);
    # Row 2: unreached with positive advantage (w = tau).
    v1 = torch.tensor([-1.0, -5.0, -3.0])
    v2 = torch.tensor([-2.0, -6.0, -4.0])
    critic = _ConstTwinCritic(v1, v2, gamma=gamma)
    t_s = (torch.tensor([-0.5, -2.0, -8.0]), torch.tensor([-0.5, -2.0, -8.0]))
    t_sp = (torch.tensor([-3.0, -50.0, -1.0]), torch.tensor([-4.0, 2.0, -2.0]))
    target = _TargetSplitCritic(t_s, t_sp, gamma=gamma)

    z_s = torch.ones(3, 4)
    z_sp = -torch.ones(3, 4)
    z_g = torch.zeros(3, 4)
    reached = torch.tensor([True, False, False])

    loss = gcivl_loss(critic, target, z_s, z_sp, z_g, reached, tau=tau)
    # Manual calculation:
    # nv1 = [-3, -10, -1], nv2 = [-4, 0, -2]; r = [0, -1, -1], m = [0, 1, 1]
    # q1 = [0, -1 - 9, -1 - 0.9] = [0, -10, -1.9]
    # q2 = [0, -1 + 0, -1 - 1.8] = [0, -1, -2.8]
    # adv = [0 - (-0.5), (-1 + 0.9*(-10)) - (-2), (-1 + 0.9*(-2)) - (-8)] = [+0.5, -8.0, +5.2]
    # w = [0.7, 0.3, 0.7]
    w = torch.tensor([0.7, 0.3, 0.7])
    q1 = torch.tensor([0.0, -10.0, -1.9])
    q2 = torch.tensor([0.0, -1.0, -2.8])
    expected = (w * (q1 - v1).square()).mean() + (w * (q2 - v2).square()).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    assert critic.v1.grad is not None and critic.v2.grad is not None


class _LinearStepCritic(nn.Module):
    """Steps = z_s[:, 0], so moving along -x gives positive progress."""

    def forward(self, z_s: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return z_s[:, 0]


class _ZeroProposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, z_prev, z_cur, z_goal):
        return self.bias.expand(z_cur.size(0), 2)


def test_awr_proposer_loss_known_weights_and_clip():
    critic = _LinearStepCritic()
    proposer = _ZeroProposer()
    # Row 0: progress = 10 - 0 = +10 -> beta * adv = 20 > log(10), clipped to weight 10.
    # Row 1: progress = 0 - 1 = -1 -> weight exp(-2).
    z_cur = torch.tensor([[10.0, 0.0], [0.0, 0.0]])
    z_next = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    z_goal = torch.zeros(2, 2)
    actions = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    loss = awr_proposer_loss(proposer, critic, z_cur, z_cur, z_next, z_goal, actions, beta=2.0, weight_clip=10.0)
    raw_w = torch.tensor([10.0, math.exp(-2.0)])
    w = raw_w / raw_w.mean()
    expected = (w * torch.tensor([1.0, 4.0])).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_sample_hindsight_goals_and_heads_loss_detach_world_model():
    torch.manual_seed(0)
    emb = torch.randn(6, 4, 16, requires_grad=True)
    actions = torch.randn(6, 3, 2)
    critic = GoalValueCritic(16, hidden_dim=16, depth=2)
    target = GoalValueCritic(16, hidden_dim=16, depth=2)
    proposer = ActionProposer(16, 2, hidden_dim=16, depth=2)

    z_s, z_sp, z_g, reached = sample_hindsight_goals(emb.detach(), p_cur=1.0, p_traj=0.0)
    assert reached.all() and torch.equal(z_s, z_g)

    loss, stats = playwm_heads_loss(critic, target, proposer, emb, actions, generator=torch.Generator().manual_seed(1))
    loss.backward()
    assert emb.grad is None  # World-model embeddings stay detached.
    assert math.isfinite(loss.item()) and {"playwm_critic_loss", "playwm_proposer_loss", "playwm_pred_steps"} <= set(stats)


class _ShiftWorldModel(JEPAWorldModel):
    """Minimal JEPAWorldModel whose dynamics shift every latent dimension by a[:, 0]."""

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return actions

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return emb + act_emb[..., :1]


class _MeanCritic(nn.Module):
    """Steps = latent mean, so choosing a[:, 0] = -1 every step minimizes predicted steps."""

    def forward(self, z_s: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return z_s.mean(dim=-1)


@pytest.mark.parametrize("score", ["final", "min"])
def test_playwm_planner_picks_cheapest_candidate_and_matches_max_batch(score):
    torch.manual_seed(0)
    m = _ShiftWorldModel(
        encoder=_tiny_encoder(), action_dim=2, embed_dim=16, history_size=2,
        predictor_depth=1, predictor_heads=2, predictor_dim_head=8, predictor_mlp_dim=32, projector_hidden_dim=32,
        goal_critic=_MeanCritic(), action_proposer=ActionProposer(16, 2, hidden_dim=16, depth=1),
    ).eval()
    px = torch.randn(2, 2, 3, 28, 28)
    goal = torch.randn(2, 1, 3, 28, 28)

    p_full = PlayWMPlanner(m, horizon=3, num_samples=400, sigma=3.0, score=score, action_set=MOVES, seed=0)
    p_chunk = PlayWMPlanner(
        m, horizon=3, num_samples=400, sigma=3.0, score=score, action_set=MOVES, max_batch=19, seed=0
    )
    plan_full = p_full.plan(px, goal, action_dim=2)
    plan_chunk = p_chunk.plan(px, goal, action_dim=2)
    assert plan_full.shape == (2, 3, 2)
    assert torch.allclose(plan_full, plan_chunk, atol=1e-6)
    expected_up = torch.tensor([-1.0, 0.0]).expand(2, 3, 2)
    assert torch.allclose(plan_full, expected_up)
    assert torch.equal(p_full.last["pick"], p_full.last["cost"].argmin(dim=1))
    assert torch.isin(p_full.last["acts"].reshape(-1, 2), MOVES).all()


def test_playwm_planner_candidate_zero_amp_and_critic_only():
    m = _playwm_model(with_proposer=True)
    px, goal = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    planner = build_planner("playwm", m, horizon=2, num_samples=8, n_steps=1, playwm_sigma=1.0, seed=0)
    planner.plan(px, goal, action_dim=2)
    with torch.no_grad():
        emb = m.encode_pixels(px)
        g = m.encode_pixels(goal)[:, -1]
        expected = m.action_proposer(emb[:, 0], emb[:, 1], g)[0]
    acts = planner.last["acts"][0, :, 0]
    assert torch.allclose(acts[0], expected, atol=1e-6)
    assert not torch.allclose(acts[1], expected)

    # bf16 autocast on CPU and standalone critic without proposer both run cleanly.
    bf16_plan = PlayWMPlanner(m, horizon=2, num_samples=4, amp="bf16", seed=0).plan(px, goal, action_dim=2)
    assert bf16_plan.shape == (1, 2, 2) and torch.isfinite(bf16_plan).all()
    m_critic_only = _playwm_model(with_proposer=False)
    only_plan = PlayWMPlanner(m_critic_only, horizon=2, num_samples=4, max_batch=2, seed=0).plan(px, goal, action_dim=2)
    assert only_plan.shape == (1, 2, 2) and torch.isfinite(only_plan).all()


def test_playwm_checkpoint_and_v2_bundle_round_trip(tmp_path):
    args = {
        "embed_dim": 32, "history_size": 2, "rep": "cls", "head": "direct", "pred_depth": 1, "pred_heads": 2,
        "enc_depth": 1, "enc_heads": 4, "img_size": 28, "patch_size": 7, "projector_act": "gelu",
        "playwm": True, "playwm_hidden": 16, "playwm_depth": 2, "playwm_gamma": 0.99,
    }  # fmt: skip
    torch.manual_seed(0)
    m = build_world_model(args, action_dim=2).eval()
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    save_world_model(tmp_path / "m.pt", m, args, stats)
    loaded, cfg, _ = load_world_model(tmp_path / "m.pt")
    assert cfg["playwm"] and loaded.goal_critic is not None and loaded.action_proposer is not None

    bundle = tmp_path / "bundle"
    save_pretrained(m, bundle, config=args, kind="world_model")
    loaded_v2 = from_pretrained(bundle)
    z = torch.randn(3, 32)
    with torch.no_grad():
        assert torch.equal(loaded.goal_critic(z, z.flip(0)), m.goal_critic(z, z.flip(0)))
        assert torch.equal(loaded_v2.goal_critic(z, z.flip(0)), m.goal_critic(z, z.flip(0)))
        assert torch.equal(loaded_v2.action_proposer(z, z, z.flip(0)), m.action_proposer(z, z, z.flip(0)))


def test_train_wm_playwm_resume_and_eval_plan_end_to_end(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    eval_plan = _load_recipe("eval_plan")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    data = _placeholder_data(tmp_path)
    base = [
        *TINY_TRAIN_ARGS, "--data", data, "--frameskip", "1",
        "--preset", "playwm", "--playwm-hidden", "16", "--playwm-depth", "1",
        "--history-size", "2", "--val-fraction", "0.2", "--log-every", "1",
    ]  # fmt: skip

    def run_train(extra):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", *base, *extra])
        train_wm.main()

    full_dir, res_dir = tmp_path / "full", tmp_path / "resumed"
    run_train(["--epochs", "2", "--save-dir", str(full_dir)])
    run_train(["--epochs", "2", "--save-dir", str(res_dir), "--resume", str(full_dir / "epoch_01.pt")])

    full_ckpt = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    res_ckpt = torch.load(res_dir / "epoch_02.pt", map_location="cpu")
    for key in full_ckpt["model"]:
        assert torch.allclose(full_ckpt["model"][key], res_ckpt["model"][key], atol=1e-6), key
    for key in full_ckpt["playwm_critic_target"]:
        assert torch.allclose(full_ckpt["playwm_critic_target"][key], res_ckpt["playwm_critic_target"][key], atol=1e-6)
    with pytest.raises(SystemExit, match="mismatch.*playwm_beta"):
        run_train(["--epochs", "2", "--playwm-beta", "5.0", "--save-dir", str(tmp_path / "bad"), "--resume", str(full_dir / "epoch_01.pt")])

    # Evaluate the exact same checkpoint with both --planner playwm (with --max-batch & --amp bf16) and --planner cem.
    out_pw = tmp_path / "plan_playwm.json"
    eval_plan.main([
        "--env", "toy", "--ckpt", str(full_dir / "epoch_02.pt"), "--planner", "playwm",
        "--num-eval", "3", "--reach-steps", "2", "--num-samples", "6", "--max-batch", "2",
        "--playwm-sigma", "0.3", "--playwm-hold", "2", "--playwm-score", "min", "--amp", "bf16",
        "--device", "cpu", "--out", str(out_pw),
    ])  # fmt: skip
    res_pw = json.loads(out_pw.read_text())
    assert res_pw["config"]["playwm"] == {"sigma": 0.3, "hold": 2, "score": "min"}
    assert math.isfinite(res_pw["metrics"]["success_rate"])

    out_cem = tmp_path / "plan_cem.json"
    eval_plan.main([
        "--env", "toy", "--ckpt", str(full_dir / "epoch_02.pt"), "--planner", "cem",
        "--num-eval", "3", "--reach-steps", "2", "--num-samples", "6", "--n-steps", "2",
        "--device", "cpu", "--out", str(out_cem),
    ])  # fmt: skip
    assert math.isfinite(json.loads(out_cem.read_text())["metrics"]["success_rate"])

    # Invalid combinations fail with clear errors.
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", *TINY_TRAIN_ARGS, "--data", data, "--playwm", "--rep", "patches"])
        train_wm.main()
