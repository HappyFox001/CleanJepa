"""Slingshot Courier game: layouts, physics, rendering, data, evaluation, and web parity."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _train


def _game(levels=(1, 2, 3, 4), seed=0):
    from cleanjepa.envs import slingshot as sling

    gen = torch.Generator().manual_seed(seed)
    layout = sling.sample_layouts(torch.tensor(levels), gen)
    return sling, layout, sling.sample_starts(layout, gen), gen


def test_slingshot_layouts_follow_level_rules():
    sling, layout, state, _ = _game(levels=(1, 2, 3, 4) * 50)
    planets, asteroids = (layout.planets[..., 2] > 0).sum(1), (layout.asteroids[..., 2] > 0).sum(1)
    for lv in (1, 2, 3, 4):
        m = layout.level == lv
        assert ((planets[m] > 0) == (lv >= 2)).all() and ((asteroids[m] >= 3) == (lv >= 3)).all()
    assert ((state.pos - layout.target).norm(dim=-1) >= 0.3 - 1e-6).all()
    assert (state.vel.norm(dim=-1) <= sling.START_SPEED + 1e-7).all()
    # Same seed, same games.
    _, again, again_state, _ = _game(levels=(1, 2, 3, 4) * 50)
    assert torch.equal(layout.planets, again.planets) and torch.equal(state.pos, again_state.pos)


def test_slingshot_physics():
    sling, layout, state, _ = _game(levels=(1,))
    # Drift: no thrust, no planets, so velocity is constant until a wall.
    still = sling.State(torch.tensor([[0.5, 0.5]]), torch.tensor([[0.01, 0.0]]), torch.tensor([False]))
    moved = sling.step(still, layout, torch.zeros(1, 2))
    assert torch.allclose(moved.pos, torch.tensor([[0.51, 0.5]])) and torch.equal(moved.vel, still.vel)
    # Thrust outside the unit disc is clipped, and speed is capped.
    pushed = sling.step(still, layout, torch.tensor([[3.0, 4.0]]))
    assert torch.allclose(pushed.vel - still.vel, sling.THRUST * torch.tensor([[0.6, 0.8]]))
    fast = sling.State(still.pos, torch.tensor([[1.0, 0.0]]), still.crashed)
    assert sling.step(fast, layout, torch.zeros(1, 2)).vel.norm() <= sling.MAX_SPEED + 1e-7
    # Walls stop the ship.
    wall = sling.State(torch.tensor([[0.97, 0.5]]), torch.tensor([[0.02, 0.0]]), still.crashed)
    stopped = sling.step(wall, layout, torch.zeros(1, 2))
    assert stopped.pos[0, 0] == pytest.approx(1 - sling.WALL) and stopped.vel[0, 0] == 0


def test_slingshot_gravity_and_crash():
    sling, layout, _, _ = _game(levels=(2,))
    planet = layout.planets[0, 0]
    start = planet[:2] + torch.tensor([planet[2] + 0.15, 0.0])
    state = sling.State(start[None], torch.zeros(1, 2), torch.tensor([False]))
    g = sling.gravity(state.pos, layout.planets)
    assert g[0, 0] < 0 and g.norm() < sling.THRUST  # Pulls towards the planet, weaker than full thrust.
    for _ in range(400):
        state = sling.step(state, layout, torch.zeros(1, 2))
    assert state.crashed.item() and state.vel.abs().sum() == 0
    frozen = sling.step(state, layout, torch.ones(1, 2))
    assert torch.equal(frozen.pos, state.pos)  # A crashed ship never moves again.


def test_slingshot_success_and_render():
    sling, layout, state, gen = _game()
    goal = sling.goal_state(layout)
    assert sling.is_success(goal, layout).all() and not sling.is_success(state, layout).any()
    moving = sling.State(goal.pos, torch.full_like(goal.vel, 0.01), goal.crashed)
    assert not sling.is_success(moving, layout).any()
    img = sling.render(state, layout, size=32, thrust=torch.ones(4, 2), gen=gen)
    assert img.shape == (4, 3, 32, 32) and img.min() >= 0 and img.max() <= 1
    # Only level 4 flickers between renders of the same state.
    other = sling.render(state, layout, size=32, thrust=torch.ones(4, 2), gen=gen)
    changed = (img - other).abs().flatten(1).amax(1) > 0
    assert changed.tolist() == [False, False, False, True]


def test_slingshot_gravity_matches_the_closed_form():
    from cleanjepa.envs import slingshot as sling

    planets = torch.zeros(1, 2, 3)
    planets[0, 0] = torch.tensor([0.5, 0.5, 0.1])
    g = sling.gravity(torch.tensor([[0.7, 0.5]]), planets)
    # g = GRAVITY * THRUST * R^2 * d / (|d|^2 + R^2)^(3/2), pointing at the planet; radius-0 slots add nothing.
    expected = sling.GRAVITY * sling.THRUST * 0.1**2 * 0.2 / (0.2**2 + 0.1**2) ** 1.5
    assert torch.allclose(g, torch.tensor([[-expected, 0.0]]), atol=1e-12, rtol=1e-5)


def _write_data(monkeypatch, tmp_path, name="slingshot.h5", episodes=8, steps=30, size=32, seed=0):
    out = tmp_path / name
    argv = ["slingshot_data.py", "--out", str(out), "--episodes", str(episodes), "--steps", str(steps),
            "--size", str(size), "--batch", "4", "--seed", str(seed)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("slingshot_data").main()
    return out


def test_slingshot_data_follows_the_physics_and_the_seed(monkeypatch, tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa.data import HDF5TrajectoryDataset
    from cleanjepa.envs import slingshot as sling

    path = _write_data(monkeypatch, tmp_path)
    again = _write_data(monkeypatch, tmp_path, name="again.h5")
    with h5py.File(path, "r") as f, h5py.File(again, "r") as g:
        cols = {k: torch.from_numpy(f[k][:]) for k in ("pos", "vel", "crashed", "action", "level", "episode_idx", "step_idx")}
        assert torch.equal(torch.from_numpy(f["pixels"][:]), torch.from_numpy(g["pixels"][:]))
        assert f["pixels"].shape == (240, 32, 32, 3) and f.attrs["frameskip_hint"] == sling.FRAMESKIP
    assert cols["episode_idx"].tolist() == [e for e in range(8) for _ in range(30)]
    assert cols["step_idx"].tolist() == list(range(30)) * 8
    assert cols["level"].tolist() == [1 + e % 4 for e in range(8) for _ in range(30)]

    # Level 1 has no planets or asteroids, so the empty layout gives its exact next states.
    rows = (cols["level"] == 1) & (cols["step_idx"] < 29)
    empty = sling.Layout(cols["level"][rows], torch.zeros(int(rows.sum()), 2, 3),
                         torch.zeros(int(rows.sum()), 5, 3), torch.zeros(int(rows.sum()), 2), torch.zeros(1))  # fmt: skip
    state = sling.State(cols["pos"][rows], cols["vel"][rows], cols["crashed"][rows])
    nxt = sling.step(state, empty, cols["action"][rows])
    idx = rows.nonzero().squeeze(1) + 1
    assert torch.allclose(nxt.pos, cols["pos"][idx], atol=1e-6) and torch.allclose(nxt.vel, cols["vel"][idx], atol=1e-6)

    data = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=sling.FRAMESKIP, img_size=32)
    assert data.action_dim == 2 * sling.FRAMESKIP and len(data) == 8 * (30 - 19)


def test_slingshot_teleport_pairs_differ_only_in_the_last_frame():
    eval_slingshot = _load_recipe("eval_slingshot")
    sling, layout, state, _ = _game()
    true, jumped, thrust = eval_slingshot.teleport_pairs(layout, state, history=3, size=32, offset=0.2, seed=0)
    assert true.shape == jumped.shape == (4, 4, 32, 32, 3) and thrust.shape == (4, 3, sling.FRAMESKIP, 2)
    assert torch.equal(true[:, :3], jumped[:, :3])
    assert ((true[:, 3].int() - jumped[:, 3].int()).abs().flatten(1).amax(1) > 0).all()
    # The true clip follows the physics: its last frame is the rendered state after three macro steps.
    s = state
    for t in range(3):
        s = sling.macro_step(s, layout, thrust[:, t])
    gen = torch.Generator().manual_seed(1)
    for _ in range(3):  # Replay the flicker draws of the earlier frames.
        sling.render(s, layout, 32, gen=gen)
    expected = eval_slingshot.to_uint8(sling.render(s, layout, 32, thrust=thrust[:, 2, -1], gen=gen))
    assert torch.equal(true[:, 3], expected)


def test_slingshot_play_stops_finished_games_and_counts_steps():
    eval_slingshot = _load_recipe("eval_slingshot")
    sling, layout, state, _ = _game(levels=(1, 1))
    # Game 0 starts at rest on the target, so it succeeds before acting; game 1 keeps thrusting.
    start = sling.State(torch.stack([layout.target[0], state.pos[1]]), torch.stack([torch.zeros(2), state.vel[1]]),
                        state.crashed)  # fmt: skip

    def push(s, frames, blocks, active):
        return torch.ones(len(active), sling.FRAMESKIP, 2)

    out = eval_slingshot.play(push, layout, start, budget=3, size=16, render_seed=0)
    assert out["success"].tolist() == [True, False] and out["steps"].tolist() == [0, 3]
    assert out["delta_v"][0] == 0 and out["delta_v"][1] == pytest.approx(3 * sling.FRAMESKIP * sling.THRUST)


def test_slingshot_pipeline_train_and_evaluate(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = _write_data(monkeypatch, tmp_path)
    train_args = ["--data", str(data), "--img-size", "32", "--patch-size", "8", "--frameskip", "5", "--epochs", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *train_args, "--save-dir", str(tmp_path / "run"))

    eval_slingshot = _load_recipe("eval_slingshot")
    common = ["--episodes", "1", "--budget", "2", "--horizon", "2", "--samples", "8", "--iters", "2", "--size", "32",
              "--oracle-samples", "8", "--oracle-iters", "1", "--oracle-horizon", "2", "--surprise-episodes", "2"]  # fmt: skip
    out = tmp_path / "eval.json"
    monkeypatch.setattr(sys, "argv", ["eval_slingshot.py", "--ckpt", str(tmp_path / "run" / "epoch_01.pt"), *common,
                                      "--baselines", "oracle,random,coast", "--out", str(out)])  # fmt: skip
    eval_slingshot.main()
    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "eval_slingshot"
    metrics = result["metrics"]
    levels = ("drift", "gravity", "asteroids", "starfield")
    for policy in ("model", "oracle", "random", "coast"):
        per_level = [metrics[f"{policy}/{level}/success_rate"] for level in levels]
        assert metrics[f"{policy}/success_rate"] == pytest.approx(sum(per_level) / len(levels))  # One game per level.
        assert 0 <= metrics[f"{policy}/crash_rate"] <= 1
    assert metrics["success_rate"] == metrics["model/success_rate"] and metrics["crash_rate"] == metrics["model/crash_rate"]
    assert 0 <= metrics["surprise_auc"] <= 1
    assert set(metrics) == {"success_rate", "crash_rate", "surprise_auc"} | {
        f"{p}/{k}" for p in ("model", "oracle", "random", "coast")
        for k in ("success_rate", "crash_rate", *(f"{level}/success_rate" for level in levels))
    }
    assert result["config"]["model"]["frameskip"] == 5

    # Without a checkpoint only the baselines run, on the same games.
    monkeypatch.setattr(sys, "argv", ["eval_slingshot.py", *common, "--baselines", "coast", "--out", str(out)])
    eval_slingshot.main()
    again = json.loads(out.read_text())["metrics"]
    assert set(again) == {k for k in metrics if k.startswith("coast/")}
    assert all(again[k] == metrics[k] for k in again)


PARITY_JS = """
const P = require(process.argv[2]);
const cases = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const out = cases.map((c) => {
  let s = c.state;
  for (const a of c.actions) s = P.step(s, c.layout, a[0], a[1]);
  return [s.x, s.y, s.vx, s.vy, s.crashed];
});
console.log(JSON.stringify(out));
"""


def test_slingshot_web_physics_matches_pytorch(tmp_path):
    import shutil

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    sling, layout, state, gen = _game(levels=(1, 2, 3, 4) * 8, seed=3)
    actions = torch.rand(32, 80, 2, generator=gen, dtype=torch.float64) * 2.4 - 1.2
    double = sling.Layout(layout.level, layout.planets.double(), layout.asteroids.double(), layout.target.double(), layout.stars.double())
    s = sling.State(state.pos.double(), state.vel.double(), state.crashed)
    cases = []
    for b in range(32):
        cases.append({
            "layout": {
                "planets": [{"x": p[0], "y": p[1], "r": p[2]} for p in double.planets[b].tolist() if p[2] > 0],
                "asteroids": [{"x": p[0], "y": p[1], "r": p[2]} for p in double.asteroids[b].tolist() if p[2] > 0],
            },
            "state": {"x": s.pos[b, 0].item(), "y": s.pos[b, 1].item(), "vx": s.vel[b, 0].item(), "vy": s.vel[b, 1].item(), "crashed": False},
            "actions": actions[b].tolist(),
        })
    for t in range(80):
        s = sling.step(s, double, actions[:, t])
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "run.js").write_text(PARITY_JS)
    physics = Path(__file__).resolve().parents[1] / "web" / "slingshot" / "physics.js"
    result = subprocess.run([node, str(tmp_path / "run.js"), str(physics), str(tmp_path / "cases.json")], capture_output=True, text=True, check=True)
    js = json.loads(result.stdout)
    js_state = torch.tensor([row[:4] for row in js], dtype=torch.float64)
    assert [row[4] for row in js] == s.crashed.tolist()
    assert torch.allclose(js_state, torch.cat([s.pos, s.vel], dim=1), atol=1e-9)
    assert 0 < s.crashed.sum() < 32  # The cases cover both crashes and free flight.
