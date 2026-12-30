"""Toy square world: dynamics, rendering, its HDF5 data, and the train -> plan pipeline."""

import json
import math
import subprocess
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _toy_episodes, _toy_h5, _train

from cleanjepa.checkpoint import export_world_model, load_world_model
from cleanjepa.planners import MPCPolicy
from cleanjepa.results import paired_p, wilson
from cleanjepa.worlds import ToyPlanningWorld
from cleanjepa.worlds.toy import oracle_action, render, step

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


class _WorldPolicy:
    """A policy that reads the world's state through `fn(world) -> (B, A)` raw actions."""

    def __init__(self, world, fn):
        self.world, self.fn = world, fn

    def set_goal(self, goal_frames):
        pass

    def act(self, frames, active):
        return self.fn(self.world)

    def record(self, executed):
        pass


def test_oracle_reaches_reachable_goals_in_the_fewest_steps():
    tasks = ToyPlanningWorld(500, reach_steps=3, threshold=0.1, seed=0)
    start, goal = tasks.start, tasks.goal
    gap = goal - start
    assert gap.abs().amax(dim=-1).max() <= 3 * 0.15 + 1e-6 and gap.norm(dim=-1).min() > 0.1
    assert goal.min() >= 0 and goal.max() <= 1

    pos = start.clone()
    for _ in range(3):
        pos = step(pos, oracle_action(pos, goal))
    assert torch.allclose(pos, goal, atol=1e-6)

    # A tiny threshold makes the episode end only at the goal itself, after ceil(max gap / step) steps.
    tasks.threshold = 1e-5
    out = tasks.rollout(_WorldPolicy(tasks, lambda t: oracle_action(t.pos, goal)), budget=3)
    assert out["success"].all() and out["final_dist"].max() < 1e-5
    fewest = torch.ceil(gap.abs().amax(dim=-1) / 0.15 - 1e-5).long()
    assert torch.equal(out["steps"], fewest)

    # Doing nothing never succeeds, since every goal starts beyond the threshold.
    tasks.threshold = 0.1
    still = tasks.rollout(_WorldPolicy(tasks, lambda t: torch.zeros(500, 2)), budget=3)
    assert not still["success"].any() and torch.allclose(still["final_dist"], gap.norm(dim=-1))


def _write_toy(tmp_path, episodes=12, seed=0):
    """16-frame toy-world episodes at 16x16, the layout of the CleanJepa/toy-square dataset."""
    return _toy_h5(tmp_path / "toy.h5", episodes=episodes, steps=16, size=16, seed=seed)


def test_toy_hdf5_round_trips_through_the_trajectory_dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa import gpu_normalize_pixels
    from cleanjepa.data import HDF5TrajectoryDataset

    path = _write_toy(tmp_path)
    pos, action, _ = _toy_episodes(12, 16, 16, seed=0)
    with h5py.File(path, "r") as f:
        assert f["pixels"].dtype.name == "uint8" and f["pixels"].shape == (192, 16, 16, 3)
        assert torch.equal(torch.from_numpy(f["pos"][:]), pos.reshape(192, 2))
        assert torch.equal(torch.from_numpy(f["action"][:]), action.reshape(192, 2))
        pixels = torch.from_numpy(f["pixels"][:]).permute(0, 3, 1, 2)  # (N, H, W, 3) -> (N, 3, H, W)
        assert torch.equal(pixels, render(pos.reshape(192, 2), dtype=torch.uint8))
        assert f["episode_idx"][:].tolist() == [e for e in range(12) for _ in range(16)]
        assert f["step_idx"][:].tolist() == list(range(16)) * 12
        assert f.attrs["world"] == "cleanjepa.toy" and f.attrs["step_size"] == pytest.approx(0.15)

    data = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=16)
    raw = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=16, return_uint8=True)
    assert len(data) == 12 * (16 - 3)  # Windows never cross episodes.
    i = 13 + 5  # Episode 1, frames 5..8.
    assert int(data.indices[i]) == 16 + 5
    expected = (action[1, 5:9] - data.act_mean) / data.act_std
    assert torch.allclose(data[i]["action"], expected, atol=1e-6)
    assert torch.equal(raw[i]["pixels"], render(pos[1, 5:9], dtype=torch.uint8))
    assert torch.allclose(data[i]["pixels"], gpu_normalize_pixels(raw[i]["pixels"]), atol=1e-5)


def test_toy_pipeline_train_plan(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = _write_toy(tmp_path)
    run = tmp_path / "run"
    _train(monkeypatch, _load_recipe("train_wm"), *TOY_MODEL_ARGS, "--data", str(data), "--epochs", "1", "--save-dir", str(run))
    ckpt = run / "epoch_01.pt"
    saved = torch.load(ckpt, map_location="cpu")
    assert saved["args"]["frameskip"] == 1 and saved["model"]["action_encoder.net.0.weight"].shape[1] == 2
    assert saved["action_stats"]["mean"].shape == (2,)

    # Planning runs from the inference-only export, as a downloaded checkpoint would.
    exported = tmp_path / "toy_wm.pt"
    export_world_model(ckpt, exported)
    assert {"optimizer", "scheduler"} & set(saved) and not {"optimizer", "scheduler"} & set(torch.load(exported))

    eval_plan = _load_recipe("eval_plan")
    for planner in ("cem", "mppi", "grad"):
        out = tmp_path / f"plan_{planner}.json"
        eval_plan.main(["--env", "toy", "--ckpt", str(exported), "--planner", planner, "--num-eval", "4", "--num-samples",
                        "8", "--n-steps", "2", "--budget", "3", "--device", "cpu", "--out", str(out),
                        "--rank-candidates", "4"])  # fmt: skip
        result = json.loads(out.read_text())
        metrics = result["metrics"]
        assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "plan_toy"
        assert result["config"]["planner"] == planner and result["config"]["model"]["img_size"] == 16
        assert result["config"]["device"] == "cpu"
        ranks = {"rank/predicted", "rank/realized"}
        assert set(metrics) == {"success_rate", "random/success_rate", "final_dist", "plan_ms"} | ranks
        assert all(0.0 <= metrics[k] <= 1.0 for k in ranks)
        assert metrics["success_rate"] in {0.0, 0.25, 0.5, 0.75, 1.0} and metrics["plan_ms"] > 0
        assert all(math.isfinite(v) for v in metrics.values())
        # What the 4 tasks leave open: each rate comes with its outcomes per task and their interval.
        names = ("random/success_rate", "success_rate")
        solved = {name: result[name.replace("success_rate", "episode_successes")] for name in names}
        assert all(len(solved[name]) == 4 and metrics[name] == sum(solved[name]) / 4 for name in names)
        assert result["uncertainty"] == {
            "ci95": {name: list(wilson(sum(solved[name]), 4)) for name in names},
            "paired_p": {"random/success_rate": paired_p(solved["success_rate"], solved["random/success_rate"])},
        }


def test_execute_runs_every_plan_from_the_start_state():
    world = ToyPlanningWorld(num_tasks=5, reach_steps=2, seed=1)
    pos, oracle = world.start, []
    for _ in range(2):
        oracle.append(oracle_action(pos, world.goal))
        pos = step(pos, oracle[-1])
    plans = torch.stack([torch.zeros(5, 2, 2), torch.stack(oracle, dim=1), torch.zeros(5, 2, 2)], dim=1)
    world.pos = torch.rand(5, 2)  # Where an earlier rollout left the world does not matter.
    frames, distance = world.execute(plans)
    away = (world.start - world.goal).norm(dim=-1)
    assert torch.allclose(distance, torch.stack([away, torch.zeros(5), away], dim=1), atol=1e-6)
    assert torch.equal(frames[:, 0], render(world.start, dtype=torch.uint8))
    assert torch.equal(frames[:, 1], render(pos, dtype=torch.uint8)) and torch.equal(frames[:, 2], frames[:, 0])


class _PositionModel(torch.nn.Module):
    """A world model whose latent is the square's true position, with optional faults."""

    history_size = 3

    def __init__(self, mean, std, blind_encoder=False, reversed_actions=False):
        super().__init__()
        self.mean, self.std = mean, std
        self.blind_encoder, self.reversed_actions = blind_encoder, reversed_actions

    def encode_pixels(self, pixels):  # (B, T, 3, H, W) -> (B, T, 2)
        square = pixels.mean(dim=2) > 0
        axis = torch.arange(square.size(-1)) - 1.5  # The square is 4 pixels wide.
        count = square.sum(dim=(-2, -1))
        pos = torch.stack([(square.sum(-2) * axis).sum(-1), (square.sum(-1) * axis).sum(-1)], dim=-1)
        pos = pos / count[..., None] / (square.size(-1) - 4)
        return torch.zeros_like(pos) if self.blind_encoder else pos

    def rollout(self, init_emb, action_seq):
        states, raw = list(init_emb.unbind(dim=1)), action_seq * self.std + self.mean
        assert raw[:, : self.history_size - 1].abs().max() < 1e-6  # At rest between the history's copies.
        for action in raw[:, self.history_size - 1 :].unbind(dim=1):
            action = -action if self.reversed_actions else action
            states.append(states[-1] if self.blind_encoder else step(states[-1], action))
        return torch.stack(states, dim=1)

    def goal_cost(self, pred_emb, goal_emb):
        return (pred_emb[:, :, -1] - goal_emb).square().sum(dim=-1)


def test_rank_candidates_tells_an_encoder_fault_from_a_predictor_fault():
    eval_plan = _load_recipe("eval_plan")
    args = eval_plan.parse_args(["--env", "toy", "--ckpt", "x", "--rank-candidates", "16", "--size", "64"])
    stats = {"mean": torch.tensor([0.3, -0.2]), "std": torch.tensor([0.5, 2.0])}

    def rank(**fault):
        world = ToyPlanningWorld(num_tasks=20, size=64, seed=0)
        model = _PositionModel(stats["mean"], stats["std"], **fault)
        out = eval_plan.rank_candidates(args, model, 64, stats, world, torch.device("cpu"))
        return out["rank/predicted"], out["rank/realized"]

    predicted, realized = rank()
    assert predicted > 0.95 and realized > 0.95  # A frame shows the position to within half a pixel.
    wrong, unchanged = rank(reversed_actions=True)
    assert wrong < 0.4 and unchanged == realized
    assert rank(blind_encoder=True) == (0.5, 0.5)


def test_mpc_policy_maps_normalized_plans_back_to_actions():
    """A fixed normalized plan is mapped back to raw actions, clipped, and recorded in the history."""

    class Planner:
        def __init__(self):
            self.calls = []

        def plan(self, init_pixels, goal_pixels, action_dim, past_actions):
            self.calls.append((init_pixels.clone(), past_actions.clone()))
            return torch.full((init_pixels.size(0), 3, action_dim), 0.5)

    mean, std = torch.tensor([0.1, -0.2]), torch.tensor([2.0, 4.0])
    planner = Planner()
    tasks = ToyPlanningWorld(1, threshold=0.01)
    start, goal = torch.tensor([[0.1, 0.1]]), torch.tensor([[0.9, 0.9]])
    tasks.start, tasks.goal = start, goal
    policy = MPCPolicy(planner, mean, std, img_size=16, history_size=2, rest_action=tasks.rest_action)
    out = tasks.rollout(policy, budget=2)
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
    # Training and planning per method and seed, then the planning table.
    assert len(lines) == 2 * 4 + 1
    assert sum("--preset toy,lpwm" in line and "--seed 1" in line for line in lines) == 1
    assert all("--resume" not in line for line in lines)
    # A run interrupted after epoch 2 continues from that checkpoint.
    args = bench.parse_args(["--out", str(out), "--epochs", "3"])
    run_dir = out / "runs" / "lewm_s0"
    run_dir.mkdir(parents=True)
    for epoch in (1, 2):
        (run_dir / f"epoch_{epoch:02d}.pt").touch()
    train = bench.run_commands(args, "lewm", 0)[0][1]
    assert train[train.index("--resume") + 1] == str(run_dir / "epoch_02.pt")


def test_toy_benchmark_resumes_from_the_largest_epoch_number(tmp_path):
    bench = _load_recipe("toy_benchmark")
    out = tmp_path / "bench"
    args = bench.parse_args(["--out", str(out), "--epochs", "120"])
    run_dir = out / "runs" / "lewm_s0"
    run_dir.mkdir(parents=True)
    for epoch in (9, 99, 100):
        (run_dir / f"epoch_{epoch:02d}.pt").touch()
    train = bench.run_commands(args, "lewm", 0)[0][1]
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
        output, cmd = bench.run_commands(args, "lewm", 0)[1]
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

    # The table covers this command's runs only, and names the planner.
    (out / "results" / "plan_vicreg_s9.json").write_text("{}")
    args = bench.parse_args(["--out", str(out), "--methods", "lewm", "--seeds", "0"])
    ((_, plan_cmd),) = bench.summary_commands(args, [("lewm", 0)], existing_only=True)
    files = [arg for arg in plan_cmd if arg.endswith(".json")]
    assert files == [str(out / "results" / "plan_lewm_s0.json")]
    assert plan_cmd[plan_cmd.index("--group") + 1] == "config.model.preset,config.planner"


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
    data = _write_toy(tmp_path)
    argv = ["--out", str(out), "--data", str(data), "--methods", "lewm", "--seeds", "0", "--epochs", "2",
            "--num-eval", "2",
            "--train-args", "--embed-dim 32 --enc-depth 1 --pred-depth 1 --batch-size 8 --num-workers 0",
            "--plan-args", "--num-samples 8 --n-steps 2 --budget 3"]  # fmt: skip
    bench.main(argv)
    plan = json.loads((out / "results" / "plan_lewm_s0.json").read_text())
    assert plan["config"]["model"]["preset"] == "toy,lewm" and plan["config"]["train_data"] == str(data)
    assert set(plan["metrics"]) == {"success_rate", "random/success_rate", "final_dist", "plan_ms"}
    assert [p.name for p in (out / "runs" / "lewm_s0").glob("*.pt")] == ["epoch_02.pt"]
    plan_table = (out / "table_plan.md").read_text().splitlines()
    assert plan_table[0].startswith("| config.model.preset | config.planner | success_rate") and "cem" in plan_table[2]
    # A second call finds every output and runs nothing again.
    logs = sorted(out.rglob("log.txt"))
    before = [log.read_text() for log in logs]
    bench.main(argv)
    assert [log.read_text() for log in logs] == before


def test_toy_intact_trains_an_actor_and_plans_without_search(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = _write_toy(tmp_path)
    run = tmp_path / "run"
    args = [*TOY_MODEL_ARGS, "--data", str(data), "--preset", "intact", "--intact-hidden", "32", "--log-every", "1"]
    _train(monkeypatch, _load_recipe("train_wm"), *args, "--epochs", "1", "--save-dir", str(run))
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    rows = [row for row in rows if "intact_loss" in row]
    assert rows and all(math.isfinite(row["intact_local_nll"]) and math.isfinite(row["intact_goal_nll"]) for row in rows)
    for row in rows:  # The INTACT term is added on top of the LeWM loss.
        lewm = row["pred_loss"] + 0.09 * row["reg_loss"]
        assert row["loss"] == pytest.approx(lewm + row["intact_loss"], rel=1e-4, abs=1e-6)
        intact = 0.1 * row["intact_local_nll"] + 0.05 * row["intact_goal_nll"]
        assert row["intact_loss"] == pytest.approx(intact, rel=1e-4, abs=1e-6)

    # The actor is part of the checkpoint and survives the inference-only export.
    exported = tmp_path / "toy_intact.pt"
    export_world_model(run / "epoch_01.pt", exported)
    model, cfg, _ = load_world_model(str(exported), torch.device("cpu"))
    assert cfg["intact"] and model.intent_actor is not None

    eval_plan = _load_recipe("eval_plan")
    out = tmp_path / "plan_direct.json"
    eval_plan.main(["--env", "toy", "--ckpt", str(exported), "--planner", "direct", "--num-eval", "4", "--budget", "3",
                    "--device", "cpu", "--out", str(out)])  # fmt: skip
    result = json.loads(out.read_text())
    assert result["config"]["planner"] == "direct" and math.isfinite(result["metrics"]["final_dist"])

    # A checkpoint without an actor cannot plan with it.
    _train(monkeypatch, _load_recipe("train_wm"), *TOY_MODEL_ARGS, "--data", str(data), "--epochs", "1",
           "--save-dir", str(tmp_path / "plain"))  # fmt: skip
    with pytest.raises(SystemExit, match="--intact"):
        eval_plan.main(["--env", "toy", "--ckpt", str(tmp_path / "plain" / "epoch_01.pt"), "--planner", "direct",
                        "--num-eval", "2", "--device", "cpu"])  # fmt: skip
