"""Toy square world: dynamics, rendering, HDF5 export, and the train -> probe -> plan pipeline."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _train

from cleanjepa.checkpoint import export_world_model
from cleanjepa.data import ToyTrajectoryDataset, generate_episodes, oracle_action, render, step

TOY_MODEL_ARGS = ["--img-size", "16", "--patch-size", "4", "--frameskip", "1"]


def test_step_moves_clips_actions_and_clamps_positions():
    pos = torch.tensor([[0.5, 0.5], [0.95, 0.05], [0.5, 0.5], [0.2, 0.9]])
    action = torch.tensor([[1.0, -1.0], [1.0, -1.0], [3.0, -0.5], [0.0, 0.0]])
    expected = torch.tensor([[0.65, 0.35], [1.0, 0.0], [0.65, 0.425], [0.2, 0.9]])
    assert torch.allclose(step(pos, action), expected)
    assert torch.allclose(step(pos[:1], action[:1], step_size=0.5), torch.tensor([[1.0, 0.0]]))


def test_render_draws_one_white_square_at_pos():
    # Known corners: x is the column, y the row, and the square stays inside the frame.
    corners = {(0.0, 0.0): (0, 0), (1.0, 0.0): (12, 0), (0.0, 1.0): (0, 12), (1.0, 1.0): (12, 12), (0.5, 0.25): (6, 3)}
    pos = torch.cat([torch.tensor(list(corners)), torch.rand(200, 2, generator=torch.Generator().manual_seed(0))])
    img = render(pos, dtype=torch.uint8)
    assert img.shape == (len(pos), 3, 16, 16) and img.dtype == torch.uint8
    assert set(img.unique().tolist()) == {0, 255}
    assert torch.equal(img[:, 0], img[:, 1]) and torch.equal(img[:, 0], img[:, 2])
    assert torch.equal(render(pos), img.float() / 255)

    for i, p in enumerate(pos):
        white = img[i, 0].nonzero()  # (16, 2) as (row, col)
        assert len(white) == 16
        r0, c0 = white.min(dim=0).values.tolist()
        assert white.max(dim=0).values.tolist() == [r0 + 3, c0 + 3]  # One solid 4x4 block.
        # Square centre in pixels is 2 + 12 * pos, up to rounding to whole pixels.
        assert abs(c0 + 2 - (2 + 12 * p[0].item())) <= 0.5 + 1e-6
        assert abs(r0 + 2 - (2 + 12 * p[1].item())) <= 0.5 + 1e-6
        if i < len(corners):
            assert (c0, r0) == list(corners.values())[i]

    # Batched leading dimensions.
    assert render(pos[:6].reshape(2, 3, 2)).shape == (2, 3, 3, 16, 16)


def test_episodes_follow_the_dynamics_and_depend_only_on_seed():
    data = ToyTrajectoryDataset(num_episodes=5, episode_len=16, seed=3)
    item = data[2]
    assert item["pixels"].shape == (16, 3, 16, 16) and item["action"].shape == (16, 2) and item["pos"].shape == (16, 2)
    assert torch.equal(item["pixels"], render(item["pos"]))
    assert torch.allclose(step(data.pos[:, :-1], data.action[:, :-1]), data.pos[:, 1:])
    assert data.action.abs().max() <= 1 and data.pos.min() >= 0 and data.pos.max() <= 1

    again = ToyTrajectoryDataset(num_episodes=5, episode_len=16, seed=3)
    assert torch.equal(again.pos, data.pos) and torch.equal(again.action, data.action)
    other, _ = generate_episodes(5, 16, seed=4)
    assert not torch.equal(other, data.pos)


def test_oracle_reaches_reachable_goals_in_the_fewest_steps():
    eval_toy = _load_recipe("eval_toy")
    gen = torch.Generator().manual_seed(0)
    start, goal = eval_toy.sample_tasks(500, 3, 0.15, 0.1, gen)
    gap = goal - start
    assert gap.abs().amax(dim=-1).max() <= 3 * 0.15 + 1e-6 and gap.norm(dim=-1).min() > 0.1
    assert goal.min() >= 0 and goal.max() <= 1

    pos = start.clone()
    for _ in range(3):
        pos = step(pos, oracle_action(pos, goal))
    assert torch.allclose(pos, goal, atol=1e-6)

    # A tiny threshold makes the episode end only at the goal itself, after ceil(max gap / step) steps.
    out = eval_toy.run_tasks(lambda p: oracle_action(p, goal), start, goal, budget=3, threshold=1e-5, step_size=0.15)
    assert out["success"].all() and out["final_dist"].max() < 1e-5
    fewest = torch.ceil(gap.abs().amax(dim=-1) / 0.15 - 1e-5).long()
    assert torch.equal(out["steps"], fewest)

    # Doing nothing never succeeds, since every goal starts beyond the threshold.
    still = eval_toy.run_tasks(torch.zeros_like, start, goal, budget=3, threshold=0.1, step_size=0.15)
    assert not still["success"].any() and torch.allclose(still["final_dist"], gap.norm(dim=-1))


def _write_toy(monkeypatch, tmp_path, episodes=12, seed=0):
    out = tmp_path / "toy" / "toy.h5"
    argv = ["toy_data.py", "--out", str(out), "--episodes", str(episodes), "--seed", str(seed)]
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("toy_data").main()
    return out


def test_toy_hdf5_round_trips_through_the_trajectory_dataset(monkeypatch, tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa import gpu_normalize_pixels
    from cleanjepa.data import HDF5TrajectoryDataset

    path = _write_toy(monkeypatch, tmp_path)
    pos, action = generate_episodes(12, 16, seed=0)
    with h5py.File(path, "r") as f:
        assert f["pixels"].dtype.name == "uint8" and f["pixels"].shape == (192, 16, 16, 3)
        assert torch.equal(torch.from_numpy(f["pos"][:]), pos.reshape(192, 2))
        assert torch.equal(torch.from_numpy(f["action"][:]), action.reshape(192, 2))
        pixels = torch.from_numpy(f["pixels"][:]).permute(0, 3, 1, 2)  # (N, H, W, 3) -> (N, 3, H, W)
        assert torch.equal(pixels, render(pos.reshape(192, 2), dtype=torch.uint8))
        assert f["episode_idx"][:].tolist() == [e for e in range(12) for _ in range(16)]
        assert f["step_idx"][:].tolist() == list(range(16)) * 12
        assert f.attrs["step_size"] == pytest.approx(0.15) and f.attrs["seed"] == 0

    card = (path.parent / "README.md").read_text()
    assert card.startswith("---\nlicense: mit\n") and "--seed 0" in card and "`pos`" in card
    _write_toy(monkeypatch, tmp_path)  # Re-running replaces its own card.
    (path.parent / "README.md").write_text("someone else's readme")
    with pytest.raises(SystemExit, match="not written by toy_data.py"):
        _write_toy(monkeypatch, tmp_path)

    data = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=16)
    raw = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=16, return_uint8=True)
    assert len(data) == 12 * (16 - 3)  # Windows never cross episodes.
    i = 13 + 5  # Episode 1, frames 5..8.
    assert int(data.indices[i]) == 16 + 5
    expected = (action[1, 5:9] - data.act_mean) / data.act_std
    assert torch.allclose(data[i]["action"], expected, atol=1e-6)
    assert torch.equal(raw[i]["pixels"], render(pos[1, 5:9], dtype=torch.uint8))
    assert torch.allclose(data[i]["pixels"], gpu_normalize_pixels(raw[i]["pixels"]), atol=1e-5)


def test_toy_pipeline_train_probe_plan(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = _write_toy(monkeypatch, tmp_path)
    run = tmp_path / "run"
    _train(monkeypatch, _load_recipe("train_wm"), *TOY_MODEL_ARGS, "--data", str(data), "--epochs", "1", "--save-dir", str(run))
    ckpt = run / "epoch_01.pt"
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["args"]["frameskip"] == 1 and saved["model"]["action_encoder.net.0.weight"].shape[1] == 2
    assert saved["action_stats"]["mean"].shape == (2,)

    probe_out = tmp_path / "probe.json"
    argv = ["probe_wm.py", "--ckpt", str(ckpt), "--data", str(data), "--targets", "pos", "--batch-size", "16"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(probe_out)])
    _load_recipe("probe_wm").main()
    probe = json.loads(probe_out.read_text())["metrics"]
    assert set(probe) == {"probe_r2_mean", "pred_probe_r2_mean", "surprise_auc"}
    assert all(math.isfinite(v) for v in probe.values())

    # Planning runs from the inference-only export, as a downloaded checkpoint would.
    exported = tmp_path / "toy_wm.pt"
    export_world_model(ckpt, exported)
    assert {"optimizer", "scheduler"} & set(saved) and not {"optimizer", "scheduler"} & set(torch.load(exported))

    eval_toy = _load_recipe("eval_toy")
    for planner in ("cem", "mppi", "grad"):
        out = tmp_path / f"plan_{planner}.json"
        argv = ["eval_toy.py", "--ckpt", str(exported), "--planner", planner, "--num-eval", "4", "--num-samples", "8",
                "--n-steps", "2", "--budget", "3", "--device", "cpu", "--out", str(out)]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        eval_toy.main()
        result = json.loads(out.read_text())
        metrics = result["metrics"]
        assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "plan_toy"
        assert result["config"]["planner"] == planner and result["config"]["model"]["img_size"] == 16
        assert result["config"]["device"] == "cpu"
        assert set(metrics) == {"success_rate", "random/success_rate", "plan_ms"}
        assert metrics["success_rate"] in {0.0, 0.25, 0.5, 0.75, 1.0} and metrics["plan_ms"] > 0
        assert all(math.isfinite(v) for v in metrics.values())


def test_planner_policy_maps_normalized_plans_back_to_actions():
    """A fixed normalized plan is mapped back to raw actions, clipped, and recorded in the history."""
    eval_toy = _load_recipe("eval_toy")

    class Model(torch.nn.Module):
        history_size = 2

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

    class Planner:
        def __init__(self):
            self.calls = []

        def plan(self, init_pixels, goal_pixels, action_dim, past_actions):
            self.calls.append((init_pixels.clone(), past_actions.clone()))
            return torch.full((init_pixels.size(0), 3, action_dim), 0.5)

    mean, std = torch.tensor([0.1, -0.2]), torch.tensor([2.0, 4.0])
    planner = Planner()
    goal = torch.tensor([[0.9, 0.9]])
    policy = eval_toy.PlannerPolicy(Model(), planner, goal, mean, std, img_size=16, size=16)
    start = torch.tensor([[0.1, 0.1]])
    out = eval_toy.run_tasks(policy, start, goal, budget=2, threshold=0.01, step_size=0.15)
    raw = (0.5 * std + mean).clamp(-1, 1)  # [1.0 (clipped from 1.1), 1.8 -> 1.0]
    assert torch.allclose(raw, torch.tensor([1.0, 1.0]))
    assert torch.allclose(out["final_dist"], (step(step(start, raw), raw) - goal).norm(dim=-1))

    (frames0, past0), (frames1, past1) = planner.calls
    assert torch.equal(frames0[:, 0], frames0[:, 1])  # The start frame, repeated.
    assert torch.allclose(past0, ((torch.zeros(2) - mean) / std).reshape(1, 1, 2))  # The zero action.
    assert torch.equal(frames1[:, 0], frames0[:, 1]) and not torch.equal(frames1[:, 1], frames1[:, 0])
    assert torch.allclose(past1, ((raw - mean) / std).reshape(1, 1, 2))  # The executed (clipped) action.


def test_toy_benchmark_commands_and_resume(tmp_path, capsys):
    bench = _load_recipe("toy_benchmark")
    out = tmp_path / "bench"
    bench.main(["--out", str(out), "--methods", "lewm,lpwm", "--seeds", "0,1", "--epochs", "3", "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    # Data once, three stages per method and seed, then one table per evaluation.
    assert len(lines) == 1 + 3 * 4 + 2
    assert sum("--preset toy,lpwm" in line and "--seed 1" in line for line in lines) == 1
    assert all("--resume" not in line for line in lines)
    # A run interrupted after epoch 2 continues from that checkpoint.
    args = bench.parse_args(["--out", str(out), "--epochs", "3"])
    run_dir = out / "runs" / "lewm_s0"
    run_dir.mkdir(parents=True)
    for epoch in (1, 2):
        (run_dir / f"epoch_{epoch:02d}.pt").touch()
    train = bench.run_commands(args, out / "data" / "toy.h5", "lewm", 0)[0][1]
    assert train[train.index("--resume") + 1] == str(run_dir / "epoch_02.pt")


def test_toy_benchmark_resumes_from_the_largest_epoch_number(tmp_path):
    bench = _load_recipe("toy_benchmark")
    out = tmp_path / "bench"
    args = bench.parse_args(["--out", str(out), "--epochs", "120"])
    run_dir = out / "runs" / "lewm_s0"
    run_dir.mkdir(parents=True)
    for epoch in (9, 99, 100):
        (run_dir / f"epoch_{epoch:02d}.pt").touch()
    train = bench.run_commands(args, out / "data" / "toy.h5", "lewm", 0)[0][1]
    assert train[train.index("--resume") + 1] == str(run_dir / "epoch_100.pt")


def test_toy_benchmark_reuses_a_result_only_for_the_same_command(monkeypatch, tmp_path):
    bench = _load_recipe("toy_benchmark")
    out = tmp_path / "bench"
    calls = []

    def fake_run(cmd, **kwargs):
        # The stage writes a result recording its command line, as make_result's provenance does.
        calls.append(cmd)
        result = Path(cmd[cmd.index("--out") + 1])
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps({"provenance": {"argv": cmd[1:]}}))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)

    def plan(*flags):
        args = bench.parse_args(["--out", str(out), *flags])
        output, cmd = bench.run_commands(args, out / "data" / "toy.h5", "lewm", 0)[2]
        bench.execute(output, cmd, out / "log.txt")
        argv = json.loads(output.read_text())["provenance"]["argv"]
        return output, {flag: argv[argv.index(flag) + 1] for flag in ("--planner", "--num-eval")}

    output, used = plan()
    assert len(calls) == 1 and used == {"--planner": "cem", "--num-eval": "100"}
    assert plan() == (output, used) and len(calls) == 1  # Unchanged request: reused.
    assert plan("--planner", "mppi")[1] == {"--planner": "mppi", "--num-eval": "100"} and len(calls) == 2
    assert plan("--planner", "mppi", "--num-eval", "10")[1]["--num-eval"] == "10" and len(calls) == 3
    output.write_text("{}")  # A result without provenance cannot show which command wrote it.
    plan("--planner", "mppi", "--num-eval", "10")
    assert len(calls) == 4

    # The tables cover this command's runs only, and the planning table names the planner.
    (out / "results" / "plan_vicreg_s9.json").write_text("{}")
    args = bench.parse_args(["--out", str(out), "--methods", "lewm", "--seeds", "0"])
    probe_cmd, plan_cmd = (cmd for _, cmd in bench.summary_commands(args, [("lewm", 0)], existing_only=True))
    files = [arg for arg in plan_cmd if arg.endswith(".json")]
    assert files == [str(out / "results" / "plan_lewm_s0.json")]
    assert plan_cmd[plan_cmd.index("--group") + 1] == "config.model.preset,config.planner"
    assert not [arg for arg in probe_cmd if arg.endswith(".json")]  # No probe result exists yet.


def _bench_with_fake_stages(monkeypatch, bench):
    """Run toy_benchmark.main without subprocesses: a stage that would run writes its output file."""
    ran = []

    def fake_execute(output, cmd, log, env=None):
        if not output.exists():
            ran.append(output.name)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"new")

    monkeypatch.setattr(bench, "execute", fake_execute)
    monkeypatch.setattr(bench, "summary_commands", lambda *a, **k: [])
    return ran


@pytest.mark.parametrize(
    "existing, epochs, trained, kept",
    [
        # A rerun asking for fewer epochs trains nothing and must not delete the later checkpoint.
        ((10, 30), 10, [], ["epoch_10.pt", "epoch_30.pt"]),
        # A run that finishes training keeps only its final checkpoint.
        ((1, 2), 3, ["epoch_03.pt"], ["epoch_03.pt"]),
    ],
)
def test_toy_benchmark_prunes_only_checkpoints_before_the_final_one(
    monkeypatch, tmp_path, existing, epochs, trained, kept
):
    bench = _load_recipe("toy_benchmark")
    ran = _bench_with_fake_stages(monkeypatch, bench)
    out = tmp_path / "bench"
    run_dir = out / "runs" / "lewm_s0"
    run_dir.mkdir(parents=True)
    for epoch in existing:
        (run_dir / f"epoch_{epoch:02d}.pt").write_bytes(f"state {epoch}".encode())
    bench.main(["--out", str(out), "--methods", "lewm", "--seeds", "0", "--epochs", str(epochs)])
    assert [name for name in ran if name.endswith(".pt")] == trained
    assert sorted(p.name for p in run_dir.glob("*.pt")) == kept
    for epoch in existing:
        if f"epoch_{epoch:02d}.pt" in kept:
            assert (run_dir / f"epoch_{epoch:02d}.pt").read_bytes() == f"state {epoch}".encode()


def test_toy_benchmark_end_to_end(tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    bench = _load_recipe("toy_benchmark")
    out = tmp_path / "bench"
    argv = ["--out", str(out), "--methods", "lewm", "--seeds", "0", "--epochs", "2", "--episodes", "12",
            "--num-eval", "2",
            "--train-args", "--embed-dim 32 --enc-depth 1 --pred-depth 1 --batch-size 8 --num-workers 0",
            "--probe-args", "--batch-size 16 --max-frames 64 --surprise-windows 16",
            "--plan-args", "--num-samples 8 --n-steps 2 --budget 3"]  # fmt: skip
    bench.main(argv)
    probe = json.loads((out / "results" / "probe_lewm_s0.json").read_text())
    plan = json.loads((out / "results" / "plan_lewm_s0.json").read_text())
    assert probe["config"]["model"]["preset"] == "toy,lewm" and plan["config"]["model"]["preset"] == "toy,lewm"
    assert set(plan["metrics"]) == {"success_rate", "random/success_rate", "plan_ms"}
    assert [p.name for p in (out / "runs" / "lewm_s0").glob("*.pt")] == ["epoch_02.pt"]
    table = (out / "table_probe.md").read_text().splitlines()
    assert table[0].startswith("| config.model.preset | probe_r2_mean") and "toy,lewm" in table[2]
    plan_table = (out / "table_plan.md").read_text().splitlines()
    assert plan_table[0].startswith("| config.model.preset | config.planner | success_rate") and "cem" in plan_table[2]
    # A second call finds every output and runs nothing again.
    logs = sorted(out.rglob("log.txt"))
    before = [log.read_text() for log in logs]
    bench.main(argv)
    assert [log.read_text() for log in logs] == before


class _ExactToyModel(torch.nn.Module):
    """World model with the toy world's exact state and dynamics: the latent is the square's position.

    `copy=True` ignores the actions and predicts no motion, the baseline the probes must separate.
    """

    def __init__(self, act_mean, act_std, copy=False):
        super().__init__()
        from cleanjepa.data.toy import SQUARE

        self.history_size, self.copy, self.square = 3, copy, SQUARE
        self.act_mean, self.act_std = act_mean, act_std
        self.anchor = torch.nn.Parameter(torch.zeros(()))  # Gives the recipes a device to read.

    def encode_pixels(self, pixels):
        """Normalized (B, T, 3, S, S) frames -> (B, T, 2) positions read from the square's left/top edge."""
        bright = (pixels[:, :, 0] > 0).float()  # White is positive after ImageNet normalization.
        size = bright.size(-1)
        cols = torch.arange(size, dtype=torch.float32, device=pixels.device)
        x = (bright.sum(dim=-2) * cols).sum(-1) / bright.sum(dim=(-2, -1)) - (self.square - 1) / 2
        y = (bright.sum(dim=-1) * cols).sum(-1) / bright.sum(dim=(-2, -1)) - (self.square - 1) / 2
        return torch.stack([x, y], dim=-1) / (size - self.square)

    def encode_actions(self, actions):
        return actions * self.act_std + self.act_mean  # Back to raw actions.

    def predict(self, emb, act_emb):
        return emb if self.copy else step(emb, act_emb)

    def rollout(self, init_emb, action_seq):
        from cleanjepa.models.jepa import autoregressive_rollout

        return autoregressive_rollout(self, init_emb, action_seq)


def test_probe_wm_prediction_probe_and_skip_surprise_known_answers(monkeypatch, tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = _write_toy(monkeypatch, tmp_path, episodes=16)
    with h5py.File(data, "r") as f:
        actions = torch.from_numpy(f["action"][:])
    stats = (actions.mean(0), actions.std(0, unbiased=False) + 1e-6)  # As HDF5TrajectoryDataset normalizes.
    cfg = {"img_size": 16, "history_size": 3, "frameskip": 1, "val_fraction": 0.0}
    probe_wm = _load_recipe("probe_wm")

    def run(copy=False, *extra):
        monkeypatch.setattr(probe_wm, "load_world_model", lambda *a: (_ExactToyModel(*stats, copy=copy), cfg, None))
        out = tmp_path / f"probe_{copy}_{len(extra)}.json"
        argv = ["probe_wm.py", "--ckpt", "unused", "--data", str(data), "--targets", "pos", "--batch-size", "16",
                "--max-frames", "128", "--surprise-windows", "96", "--out", str(out), *extra]  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        probe_wm.main()
        return json.loads(out.read_text())

    exact, copy = run(), run(True)
    m = exact["metrics"]
    # Exact latents and dynamics: the 3-step prediction decodes to the true state, up to the pixel grid.
    # A target taken one frame off would lose about a tenth of the variance (one step of 0.15).
    assert m["probe_r2_mean"] > 0.97 and m["pred_probe_r2_mean"] > m["probe_r2_mean"] - 0.02
    assert m["surprise_auc"] > 0.9
    assert exact["config"]["pred_steps"] == 3 and exact["config"]["skip"] == 1
    # Ignoring the actions keeps the state probe but loses the prediction.
    assert copy["metrics"]["probe_r2_mean"] == m["probe_r2_mean"]
    assert copy["metrics"]["pred_probe_r2_mean"] < m["pred_probe_r2_mean"] - 0.1
    # A skip of 0 swaps in the true next frame itself: identical scores, no evidence either way.
    assert run(False, "--skip", "0")["metrics"]["surprise_auc"] == 0.5
