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


def test_slingshot_data_and_eval_scripts(monkeypatch, tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = tmp_path / "slingshot.h5"
    argv = ["slingshot_data.py", "--out", str(data), "--episodes", "8", "--steps", "30", "--size", "32", "--batch", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("slingshot_data").main()
    train_args = ["--data", str(data), "--img-size", "32", "--patch-size", "8", "--frameskip", "5", "--epochs", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *train_args, "--save-dir", str(tmp_path / "run"))

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "recipes"))
    eval_slingshot = _load_recipe("eval_slingshot")
    common = ["--episodes", "2", "--budget", "3", "--horizon", "2", "--samples", "8", "--iters", "2"]
    for policy in (["--policy", "random"], ["--policy", "model", "--ckpt", str(tmp_path / "run" / "epoch_01.pt")]):
        out = tmp_path / f"{policy[1]}.json"
        monkeypatch.setattr(sys, "argv", ["eval_slingshot.py", *policy, *common, "--out", str(out)])
        eval_slingshot.main()
        result = json.loads(out.read_text())
        assert set(result["levels"]) == {"drift", "gravity", "asteroids", "starfield"}
        assert 0 <= result["success_rate"] <= 1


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
