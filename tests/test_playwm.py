"""PlayWM: the critic's step formula, the world model's start, action snapping, the planner's choice, checkpoints,
and recipes/train_playwm.py end to end into a Grid9 evaluation."""

import json
import math

import pytest
import torch
from helpers import _load_recipe
from torch import nn

from cleanjepa import PlayWM, PlayWMPlanner
from cleanjepa.checkpoint import load_world_model, save_world_model
from cleanjepa.models.playwm import steps_from_value
from cleanjepa.worlds.grid9 import ACTIONS, Grid9World

MOVES = ACTIONS.float()  # (5, 2): stay, up, down, left, right as (d_row, d_col)


def _model(**kw):
    torch.manual_seed(0)
    m = PlayWM(2, 5, img_size=72, phi_dim=32, wm_channels=8, wm_blocks=1, critic_channels=8, critic_hidden=16,
               prop_hidden=16, prop_layers=1, **kw)  # fmt: skip
    m.action_set.copy_(MOVES)
    return m.eval()


@pytest.mark.parametrize("gamma", [0.9, 0.99])
def test_steps_invert_the_discounted_step_count(gamma):
    d = torch.tensor([0.0, 1.0, 3.0, 17.0, 60.0])
    v = -(1 - gamma**d) / (1 - gamma)  # The value of being d steps away with reward -1 per step.
    assert torch.allclose(steps_from_value(v, gamma), d, atol=1e-3)
    assert steps_from_value(torch.tensor([0.5]), gamma).item() == 0.0  # A value above 0 is 0 steps, not negative.


def test_untrained_world_model_copies_the_current_map():
    m = _model()
    prev, cur = torch.rand(3, 32, 9, 9), torch.rand(3, 32, 9, 9)
    assert torch.equal(m.world(prev, cur, torch.randn(3, 2)), cur)


def test_snap_returns_the_nearest_training_action():
    m = _model()
    a = torch.tensor([[0.1, -0.2], [-0.9, 0.3], [0.2, 0.7], [0.6, 0.55]])
    assert m.snap(a).tolist() == [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]


class _ShiftWorld(nn.Module):
    """Adds the action's row component to every map entry: M_next = M + a_row."""

    def forward(self, prev, cur, action):
        return cur + action[:, :1, None, None]


class _SumCritic(nn.Module):
    """Steps = the map's mean, so moving up (a_row = -1) every step is the cheapest plan."""

    def forward(self, s, g):
        return s.mean((1, 2, 3))


@pytest.mark.parametrize("score", ["final", "min"])
def test_planner_returns_the_cheapest_candidate_normalized(score):
    m = _model()
    m.world, m.critic = _ShiftWorld(), _SumCritic()
    mean, std = torch.tensor([0.1, -0.2]), torch.tensor([0.5, 2.0])
    planner = PlayWMPlanner(m, mean, std, horizon=3, num_samples=400, sigma=3.0, score=score, seed=0)
    px = torch.randn(2, 2, 3, 72, 72)
    plan = planner.plan(px, torch.randn(2, 1, 3, 72, 72), action_dim=2)
    up = (torch.tensor([-1.0, 0.0]) - mean) / std
    assert plan.shape == (2, 3, 2)
    assert torch.allclose(plan, up.expand(2, 3, 2))
    # The chosen candidate is the argmin of the recorded costs, and every imagined action is a training action.
    last = planner.last
    assert torch.equal(last["pick"], last["cost"].argmin(1))
    assert torch.isin(last["acts"].reshape(-1, 2), MOVES).all()


def test_planner_candidate_zero_follows_the_proposer():
    m = _model()
    planner = PlayWMPlanner(m, torch.zeros(2), torch.ones(2), horizon=2, num_samples=8, sigma=1.0, snap=False)
    px, goal = torch.randn(1, 2, 3, 72, 72), torch.randn(1, 1, 3, 72, 72)
    planner.plan(px, goal, action_dim=2)
    with torch.no_grad():
        phi = [m.encoder(x) for x in (px[:, 0], px[:, 1], goal[:, 0])]
        expected = m.proposer(*phi)[0]
    acts = planner.last["acts"][0, :, 0]  # (N, A) first actions
    assert torch.allclose(acts[0], expected, atol=1e-6)  # Candidate 0 adds no noise.
    assert not torch.allclose(acts[1], expected)  # The others do.


def test_checkpoint_round_trip(tmp_path):
    m = _model()
    for p in m.parameters():
        nn.init.normal_(p, std=0.1)
    args = {"arch": "playwm", "frameskip": 1, "n_actions": 5, "enc_channels": [16, 32, 32], "enc_blocks": 2,
            "phi_dim": 32, "wm_channels": 8, "wm_blocks": 1, "critic_channels": 8, "critic_hidden": 16,
            "critic_pool": 4, "gamma": 0.99, "prop_hidden": 16, "prop_layers": 1}  # fmt: skip
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    save_world_model(tmp_path / "m.pt", m, args, stats)
    loaded, cfg, saved = load_world_model(tmp_path / "m.pt")
    assert isinstance(loaded, PlayWM) and cfg["img_size"] == 72 and torch.equal(saved["std"], stats["std"])
    x = torch.randn(2, 3, 72, 72)
    with torch.no_grad():
        assert torch.equal(loaded.encoder(x), m.encoder(x))
        M = m.encoder.map(x)
        assert torch.equal(loaded.critic(M, M.flip(0)), m.critic(M, M.flip(0)))
        assert torch.equal(loaded.action_set, MOVES)


def _grid9_h5(path, level="l1", episodes=6, frames=12, seed=0):
    """Episodes of uniform random moves in a real Grid9 world, in the dataset layout."""
    import h5py
    import numpy as np

    g = torch.Generator().manual_seed(seed)
    world = Grid9World(level, episodes, g).reset()
    px, act = [], []
    for _ in range(frames):
        a = torch.randint(0, 5, (episodes,), generator=g)
        px.append(world.render().permute(0, 2, 3, 1))
        act.append(ACTIONS[a].float())
        world.step(a)
    pixels = torch.stack(px, 1).reshape(-1, 72, 72, 3).numpy()
    with h5py.File(path, "w") as f:
        f["pixels"] = pixels
        f["action"] = torch.stack(act, 1).reshape(-1, 2).numpy()
        f["ep_len"] = np.full(episodes, frames, dtype=np.int32)
        f["ep_offset"] = np.arange(episodes, dtype=np.int64) * frames
    return str(path)


def test_recipe_trains_resumes_and_plans_in_grid9(tmp_path, capsys):
    train, eval_plan = _load_recipe("train_playwm"), _load_recipe("eval_plan")
    data = _grid9_h5(tmp_path / "grid.h5")
    run = tmp_path / "run"
    tiny = ["--data", data, "--save-dir", str(run), "--device", "cpu", "--val-episodes", "2", "--phi-dim", "32",
            "--enc-batch", "4", "--phi-batch", "8", "--prop-batch", "8", "--wm-batch", "4", "--wm-unroll", "3",
            "--critic-batch", "8", "--wm-channels", "8", "--wm-blocks", "1", "--critic-channels", "8",
            "--critic-hidden", "16", "--prop-hidden", "16", "--prop-layers", "1", "--log-every", "2",
            "--phi-steps", "2", "--prop-steps", "2", "--wm-steps", "2", "--critic-steps", "2"]  # fmt: skip
    # Stop after 2 of 4 encoder steps (its resume file is written every --log-every steps), then rerun to the end.
    train.main([*tiny, "--enc-steps", "2"])
    assert (run / "encoder.pt").exists()
    resumed = torch.load(run / "encoder_resume.pt", weights_only=False)["step"]
    assert resumed == 2
    (run / "encoder.pt").unlink()
    train.main([*tiny, "--enc-steps", "4"])
    assert torch.load(run / "encoder_resume.pt", weights_only=False)["step"] == 4
    model, cfg, stats = load_world_model(run / "playwm.pt")
    assert cfg["arch"] == "playwm" and cfg["plan_defaults"]["snap"] is True
    assert sorted(model.action_set.tolist()) == sorted(MOVES.tolist())
    assert "critic/val_steps_k0" in cfg["validation"]

    out = tmp_path / "plan.json"
    eval_plan.main(["--env", "grid9-l1", "--ckpt", str(run / "playwm.pt"), "--planner", "playwm", "--num-eval", "2",
                    "--budget", "2", "--num-samples", "4", "--n-steps", "2", "--device", "cpu",
                    "--playwm-sigma", "0.3", "--max-batch", "4", "--out", str(out)])  # fmt: skip
    result = json.loads(out.read_text())
    assert result["config"]["playwm"] == {"num_samples": 8, "sigma": 0.3, "hold": 1, "score": "final", "snap": True}
    assert math.isfinite(result["metrics"]["success_rate"])
    with pytest.raises(SystemExit):
        eval_plan.main(["--env", "grid9-l1", "--ckpt", str(run / "playwm.pt"), "--planner", "cem", "--num-eval", "2"])


def test_fit_steps_scales_every_stage_by_one_factor():
    train = _load_recipe("train_playwm")
    a = train.parse_args(["--data", "x", "--save-dir", "y"])
    speed = {"encoder": 10.0, "phi_value": 1.0, "proposer": 1.0, "world": 5.0, "critic": 2.0, "encode_all_s": 10.0}
    before = {v: getattr(a, v) for v in train.STEP_KEYS.values()}
    total = sum(speed[k] * before[v] for k, v in train.STEP_KEYS.items()) / 1000 + 10.0
    factor = train.fit_steps(a, speed, total / 4)
    assert 0.2 < factor < 0.25
    for v, n in before.items():
        assert getattr(a, v) == max(100, int(n * factor) // 100 * 100)
    assert train.fit_steps(a, speed, 1e9) == 1.0  # Never scales up.


def test_fitted_steps_are_kept_for_a_resumed_run(tmp_path):
    train = _load_recipe("train_playwm")
    data = _grid9_h5(tmp_path / "grid.h5")
    run = tmp_path / "run"
    tiny = ["--data", data, "--save-dir", str(run), "--device", "cpu", "--val-episodes", "2", "--phi-dim", "32",
            "--enc-batch", "4", "--phi-batch", "8", "--prop-batch", "8", "--wm-batch", "4", "--wm-unroll", "3",
            "--critic-batch", "8", "--wm-channels", "8", "--wm-blocks", "1", "--critic-channels", "8",
            "--critic-hidden", "16", "--prop-hidden", "16", "--prop-layers", "1", "--log-every", "100",
            "--enc-steps", "5000", "--phi-steps", "5000", "--prop-steps", "5000", "--wm-steps", "5000",
            "--critic-steps", "5000"]  # fmt: skip
    with pytest.raises(SystemExit):  # A budget nothing fits: scaled to the floor of 100, still over --max-minutes.
        train.main([*tiny, "--fit-minutes", "1e-6", "--max-minutes", "1e-6"])
    assert not (run / "steps.json").exists()  # A stopped run settles nothing.
    train.main([*tiny, "--fit-minutes", "1e-6"])
    saved = json.loads((run / "steps.json").read_text())
    assert saved == {"enc_steps": 100, "phi_steps": 100, "prop_steps": 100, "wm_steps": 100, "critic_steps": 100}
    _, cfg, _ = load_world_model(run / "playwm.pt")
    assert cfg["enc_steps"] == 100 and cfg["critic_steps"] == 100


def test_map_stats_match_the_full_size_formulas():
    train = _load_recipe("train_playwm")
    torch.manual_seed(0)
    maps = torch.rand(7, 5, 3, 2, 2)  # (E, F, C, h, w)
    mean, sd, dsd = train.map_stats(maps, n_train=6, chunk=4)  # Chunks of 4 and 2 episodes; episode 7 left out.
    x = maps[:6].double()
    flat = x.transpose(0, 2).reshape(3, -1)
    assert torch.allclose(mean.flatten().double(), flat.mean(1), atol=1e-6)
    assert torch.allclose(sd.flatten().double() - 1e-6, flat.std(1), atol=1e-6)
    d = (x[:, 1:] - x[:, :-1]).transpose(0, 2).reshape(3, -1)
    assert torch.allclose(dsd.flatten().double() - 1e-6, d.pow(2).mean(1).sqrt(), atol=1e-6)


def test_encoder_stops_when_phi_collapses(tmp_path, monkeypatch):
    train = _load_recipe("train_playwm")
    monkeypatch.setattr(train, "COLLAPSE_AFTER", 2)
    monkeypatch.setattr(train, "COLLAPSE_SPREAD", 1e9)  # Any spread counts as collapsed.
    data = _grid9_h5(tmp_path / "grid.h5")
    with pytest.raises(SystemExit, match="collapsed"):
        train.main(["--data", data, "--save-dir", str(tmp_path / "run"), "--device", "cpu", "--val-episodes", "2",
                    "--phi-dim", "32", "--enc-batch", "4", "--enc-steps", "4", "--log-every", "2"])  # fmt: skip
    assert not (tmp_path / "run" / "encoder.pt").exists()


def test_a_truncated_resume_file_restarts_the_stage(tmp_path):
    train = _load_recipe("train_playwm")
    good = tmp_path / "critic_resume.pt"
    torch.save({"step": 3}, good)
    assert train.load_resume(good, "cpu")["step"] == 3
    good.write_bytes(good.read_bytes()[:20])  # Cut mid-write.
    assert train.load_resume(good, "cpu") is None
    assert not good.exists() and (tmp_path / "critic_resume.pt.corrupt").exists()
    assert train.load_resume(tmp_path / "missing.pt", "cpu") is None
