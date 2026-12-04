"""cleanjepa.checkpoint (world-model checkpoint loading), recipes/eval_wm.py (swm planning evaluation), and
recipes/eval_grid9.py (planning in the Grid9 worlds)."""

import json
import sys
import types

import pytest
import torch
from helpers import _load_recipe, _NormalizedDataset, _placeholder_data, _toy_args, _train

from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    check_format,
    export_world_model,
    load_world_model,
    resolve_config,
    save_world_model,
)

TINY_CFG = {
    "embed_dim": 32, "enc_depth": 1, "enc_heads": 4, "history_size": 3, "rep": "cls", "head": "direct",
    "pred_depth": 1, "pred_heads": 2, "reg": "sigreg",
}  # fmt: skip


@pytest.mark.parametrize("factorized", [False, True])
def test_eval_restores_predictor_topology(monkeypatch, tmp_path, factorized):
    extra = [*_toy_args(tmp_path), "--rep", "patches", "--epochs", "1", "--save-dir", str(tmp_path)]
    _train(monkeypatch, _load_recipe("train_wm"), *extra, *(["--factorized"] if factorized else []))

    path = tmp_path / "epoch_01.pt"
    model, _, stats = load_world_model(str(path), torch.device("cpu"))
    assert model.predictor.factorized is factorized
    assert set(stats) == {"mean", "std"}

    # Checkpoints written before these fields (and the format version) existed must still load.
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["action_stats"], ckpt["args"]["factorized"], ckpt["args_resolved"], ckpt["format"]
    torch.save(ckpt, path)
    model, _, stats = load_world_model(str(path), torch.device("cpu"))
    assert model.predictor.factorized is False
    assert stats is None


def test_checkpoint_format_versions():
    check_format({"format": CHECKPOINT_FORMAT})
    check_format({})  # Saved before the format version existed: read as v1.
    with pytest.raises(ValueError, match="Unsupported checkpoint format 'cleanjepa.wm/v2'"):
        check_format({"format": "cleanjepa.wm/v2"})


def test_load_world_model_applies_legacy_defaults(tmp_path):
    # An old --synthetic checkpoint: unresolved image sizes (224, 14) that trained at (56, 7), and
    # no projector_act, factorized, or no_projector flags.
    # A patch model, because the factorized default only exists for the token predictor.
    torch.manual_seed(0)
    old = {**TINY_CFG, "rep": "patches"}
    trained = build_world_model({**old, "img_size": 56, "patch_size": 7, "projector_act": "silu"}, 2)
    args = {**old, "synthetic": True, "img_size": 224, "patch_size": 14}
    path = tmp_path / "old.pt"
    torch.save({"model": trained.state_dict(), "args": args}, path)

    model, cfg, stats = load_world_model(str(path))
    assert (cfg["img_size"], cfg["patch_size"]) == (56, 7) and stats is None
    assert isinstance(model.projector.net[2], torch.nn.SiLU) and model.predictor.factorized is False
    assert not model.training and model.action_encoder.net[0].in_features == 2
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in trained.state_dict().items())

    # Resolved or non-synthetic configs keep their recorded sizes, even the old defaults; explicit
    # sizes in an old synthetic run were used as given.
    assert resolve_config({"args": args, "args_resolved": True}) == {**args, "img_size": 224, "patch_size": 14}
    assert resolve_config({"args": {**args, "synthetic": False}})["img_size"] == 224
    assert resolve_config({"args": {**args, "img_size": 28}})["img_size"] == 28
    assert resolve_config({"args": {**TINY_CFG, "synthetic": True}})["patch_size"] == 7  # Missing = default.


def _write_eval_h5(path, lengths=(28, 10), episode_ids=(7, 3), size=8):
    """Episodes as contiguous rows; pixel values and states encode the row index."""
    import h5py
    import numpy as np

    rows = sum(lengths)
    with h5py.File(path, "w") as f:
        f["episode_idx"] = np.repeat(episode_ids, lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])
        f["action"] = np.zeros((rows, 2), dtype=np.float32)
        f["pixels"] = np.arange(rows, dtype=np.uint8)[:, None, None, None] * np.ones((1, size, size, 3), np.uint8)
        f["state"] = np.arange(rows * 7, dtype=np.float32).reshape(rows, 7)
        f["proprio"] = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
    return str(path)


def test_select_starts_matches_lewm_sampler():
    np = pytest.importorskip("numpy")
    eval_wm = _load_recipe("eval_wm")
    # Episode 5 has steps 0..3 (valid starts 0..2 for goal_offset 1), episode 9 steps 0..2 (valid 0..1).
    episodes = np.array([5, 5, 5, 5, 9, 9, 9])
    steps = np.array([0, 1, 2, 3, 0, 1, 2])
    # Valid rows are [0, 1, 2, 4, 5]. LeWM samples from range(len(valid) - 1), so asking for 4 of them
    # returns the first four for every seed and never the last valid row 5.
    for seed in range(5):
        rows, eps, starts = eval_wm.select_starts(episodes, steps, goal_offset=1, num_eval=4, seed=seed)
        assert rows.tolist() == [0, 1, 2, 4]
        assert eps.tolist() == [5, 5, 5, 9] and starts.tolist() == [0, 1, 2, 0]

    rows, _, _ = eval_wm.select_starts(episodes, steps, goal_offset=1, num_eval=2, seed=42)
    valid = np.array([0, 1, 2, 4, 5])
    assert rows.tolist() == np.sort(valid[np.random.default_rng(42).choice(4, size=2, replace=False)]).tolist()
    with pytest.raises(SystemExit, match="Only 4 selectable start states"):
        eval_wm.select_starts(episodes, steps, goal_offset=1, num_eval=5, seed=0)


def test_hdf5_eval_dataset_serves_exact_rows(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    eval_wm = _load_recipe("eval_wm")
    # Episode 7 occupies rows 0..5, episode 3 rows 6..9.
    ds = eval_wm.HDF5EvalDataset(_write_eval_h5(tmp_path / "eval.h5", lengths=(6, 4)))
    assert ds.column_names == ["pixels", "state", "proprio", "action"]

    # world.evaluate asks for steps start .. start + goal_offset of each episode.
    chunks = ds.load_chunk(np.array([3, 7]), np.array([1, 2]), np.array([4, 4]))
    assert len(chunks) == 2
    for chunk, want in zip(chunks, [[7, 8, 9], [2, 3]], strict=True):
        px = chunk["pixels"]
        assert isinstance(px, torch.Tensor) and px.dtype == torch.uint8 and px.shape == (len(want), 3, 8, 8)
        assert px[:, 0, 0, 0].tolist() == want and px[:, 2, 7, 7].tolist() == want
        assert torch.equal(chunk["state"], torch.tensor(want, dtype=torch.float32)[:, None] * 7 + torch.arange(7.0))
        assert chunk["proprio"].shape == (len(want), 4) and chunk["action"].shape == (len(want), 2)
    with pytest.raises(IndexError, match="Episode 3 has 4 steps"):
        ds.load_chunk(np.array([3]), np.array([2]), np.array([5]))

    # The row of (episode, step) is computed as offset + step, so shuffled rows must be refused.
    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as f:
        f["episode_idx"] = np.array([0, 0, 1])
        f["step_idx"] = np.array([1, 0, 0])
        f["pixels"] = np.zeros((3, 8, 8, 3), np.uint8)
        f["state"] = np.zeros((3, 7), np.float32)
    with pytest.raises(ValueError, match="contiguous"):
        eval_wm.HDF5EvalDataset(str(bad))


class _StubPlanner:
    """Returns plan[b, t, k] = 100 * call + 10 * t + k for every batch item and records its inputs."""

    def __init__(self, horizon):
        self.horizon, self.calls = horizon, []

    def plan(self, init_pixels, goal_pixels, action_dim):
        self.calls.append((init_pixels, goal_pixels))
        t = torch.arange(self.horizon, dtype=torch.float32)[:, None]
        k = torch.arange(action_dim, dtype=torch.float32)
        return (100.0 * len(self.calls) + 10.0 * t + k).expand(init_pixels.size(0), -1, -1)


def _fake_env(num_envs, raw_dim):
    return types.SimpleNamespace(
        num_envs=num_envs,
        action_space=types.SimpleNamespace(shape=(num_envs, raw_dim)),
        single_action_space=types.SimpleNamespace(shape=(raw_dim,)),
    )


def test_planning_policy_buffers_denormalizes_and_skips_finished_envs():
    np = pytest.importorskip("numpy")
    eval_wm = _load_recipe("eval_wm")
    mean, std = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
    planner = _StubPlanner(horizon=3)
    # Blocks of 2 raw 2-D actions; 2 of the 3 planned blocks are kept, so 4 env steps per plan.
    policy = eval_wm.PlanningPolicy(planner, mean, std, img_size=8, action_block=2, receding_horizon=2)
    with pytest.raises(ValueError, match="3 dims"):
        policy.set_env(_fake_env(3, 3))
    policy.set_env(_fake_env(3, 2))

    pixels = np.zeros((3, 2, 8, 8, 3), np.uint8)
    pixels[0, -1] = 255  # Env 0's newest frame is white; its older frame stays black.
    info = {"pixels": pixels, "goal": np.zeros((3, 1, 8, 8, 3), np.uint8)}

    def expected(call):
        # Raw step 2t + j is (k = 2j, 2j + 1) of block t, de-normalized with the checkpoint's stats.
        steps = [[100.0 * call + 10 * t + 2 * j + d for d in range(2)] for t in range(2) for j in range(2)]
        return np.array(steps) * std.numpy() + mean.numpy()  # (4, 2)

    first = expected(1)
    for step in range(4):
        out = policy.get_action(info)
        assert out.shape == (3, 2) and out.dtype == np.float32
        np.testing.assert_allclose(out, np.repeat(first[step][None], 3, axis=0), rtol=1e-6)
    assert len(planner.calls) == 1
    init, goal = planner.calls[0]
    assert init.shape == (3, 1, 3, 8, 8) and goal.shape == (3, 1, 3, 8, 8)
    imagenet_mean, imagenet_std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
    white = (1 - imagenet_mean) / imagenet_std
    assert torch.allclose(init[0, 0, :, 0, 0], white) and torch.allclose(init[1, 0, :, 0, 0], -imagenet_mean / imagenet_std)
    assert torch.allclose(goal[:, 0, :, 3, 3], (-imagenet_mean / imagenet_std).expand(3, 3))

    # The buffers are empty: envs 0 and 2 replan together, env 1 has terminated and gets NaN.
    info["terminated"] = np.array([False, True, False])
    second = expected(2)
    for step in range(4):
        out = policy.get_action(info)
        assert np.isnan(out[1]).all()
        np.testing.assert_allclose(out[[0, 2]], np.repeat(second[step][None], 2, axis=0), rtol=1e-6)
    assert len(planner.calls) == 2 and planner.calls[1][0].shape[0] == 2
    assert torch.allclose(planner.calls[1][0][0, 0, :, 0, 0], white)  # Env 0 is still the first row.

    info["terminated"] = np.array([True, True, True])
    assert np.isnan(policy.get_action(info)).all() and len(planner.calls) == 2


def _fake_swm(record):
    """A stand-in for stable_worldmodel that drives the policy the way World.evaluate does."""
    import numpy as np

    class World:
        def __init__(self, env_name, num_envs, image_shape, max_episode_steps):
            record.update(env_name=env_name, num_envs=num_envs, image_shape=image_shape, max_steps=max_episode_steps)
            self.envs = _fake_env(num_envs, 2)

        def set_policy(self, policy):
            self.policy = policy
            policy.set_env(self.envs)

        def evaluate(self, dataset, episodes_idx, start_steps, goal_offset, eval_budget, callables, video):
            assert self.envs.num_envs == len(episodes_idx) and video is None
            record.update(episodes=list(episodes_idx), starts=list(start_steps), callables=callables)
            starts = np.asarray(start_steps)
            chunks = dataset.load_chunk(np.asarray(episodes_idx), starts, starts + goal_offset + 1)
            assert all("state" in c and len(c["state"]) == goal_offset + 1 for c in chunks)
            pixels = np.stack([c["pixels"][:1].permute(0, 2, 3, 1).numpy() for c in chunks])  # (E, 1, H, W, C)
            goal = np.stack([c["pixels"][-1:].permute(0, 2, 3, 1).numpy() for c in chunks])
            terminated = np.zeros(len(chunks), dtype=bool)
            for t in range(eval_budget):
                action = self.policy.get_action({"pixels": pixels, "goal": goal, "terminated": terminated.copy()})
                assert action.shape == (len(chunks), 2)
                assert np.isfinite(action[~terminated]).all() and np.isnan(action[terminated]).all()
                terminated[0] |= t == 1  # Task 0 reaches its goal at step 1.
            return {"success_rate": 100.0 * terminated.mean(), "episode_successes": terminated, "seeds": None}

    return types.SimpleNamespace(World=World)


def test_eval_wm_dry_run_and_closed_loop(monkeypatch, tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path / "real"))
    # A checkpoint of the removed --synthetic flag (in-memory toy data, no action statistics).
    (tmp_path / "synthetic").mkdir()
    legacy = torch.load(tmp_path / "real" / "epoch_01.pt", map_location="cpu")
    legacy["args"]["synthetic"], legacy["action_stats"] = True, None
    torch.save(legacy, tmp_path / "synthetic" / "epoch_01.pt")

    # Steps 0..2 of the 28-step episode have a goal 25 steps later, and LeWM's sampler can pick two of
    # them; the 10-step episode is too short.
    data = _write_eval_h5(tmp_path / "data.h5")
    eval_wm, out = _load_recipe("eval_wm"), tmp_path / "result.json"

    def run(run_name, num_eval, *extra):
        argv = ["eval_wm.py", "--ckpt", str(tmp_path / run_name / "epoch_01.pt"), "--env", "pusht", "--data", data]
        monkeypatch.setattr(sys, "argv", [*argv, "--num-eval", num_eval, "--out", str(out), *extra])
        eval_wm.main()

    capsys.readouterr()
    run("real", "2", "--dry-run")
    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["status"] == "preflight_only"
    assert result["has_action_stats"] is True and result["metrics"] == {}
    assert result["config"]["tasks"] == {"rows": [0, 1], "episodes": [7, 7], "start_steps": [0, 1]}
    assert result["config"]["protocol"]["goal_offset"] == 25 and result["data"]["fingerprint"]
    stdout = capsys.readouterr().out
    assert "No environment rollouts were run" in stdout and "%" not in stdout

    with pytest.raises(SystemExit, match="Only 2 selectable start states"):
        run("real", "3", "--dry-run")
    with pytest.raises(SystemExit, match="synthetic"):
        run("synthetic", "2", "--dry-run")
    with pytest.raises(SystemExit, match="frameskip"):
        eval_wm.check_compatible({"frameskip": 1}, action_dim=10, raw_action_dim=2, action_block=5)
    with pytest.raises(SystemExit, match="action_dim"):
        eval_wm.check_compatible({"frameskip": 5}, action_dim=10, raw_action_dim=3, action_block=5)

    # Without --dry-run the swm World runs the tasks; a fake module checks the wiring end to end.
    record = {}
    monkeypatch.setitem(sys.modules, "stable_worldmodel", _fake_swm(record))
    run("real", "2", "--num-samples", "4", "--topk", "2", "--n-steps", "1", "--eval-budget", "6")
    assert record["env_name"] == "swm/PushT-v1" and record["num_envs"] == 2 and record["max_steps"] == 12
    assert record["image_shape"] == (224, 224) and record["episodes"] == [7, 7] and record["starts"] == [0, 1]
    assert record["callables"] == eval_wm.STATE_CALLABLES
    result = json.loads(out.read_text())
    assert result["kind"] == "plan_swm" and result["episode_successes"] == [True, False]
    assert result["metrics"]["success_rate"] == 0.5 and result["metrics"]["plan_ms"] > 0
    # Each plan covers 5 blocks x 5 steps = 25 env steps, so 6 steps need a single planner call.
    assert result["planner_calls"] == 1


def _small_cfg(**overrides):
    """Smallest config `build_world_model` accepts for a ViT-encoder CLS world model."""
    cfg = {
        "img_size": 56,
        "patch_size": 7,
        "embed_dim": 32,
        "enc_depth": 2,
        "enc_heads": 2,
        "history_size": 2,
        "rep": "cls",
        "head": "direct",
        "pred_depth": 1,
        "pred_heads": 2,
    }
    cfg.update(overrides)
    return cfg


def test_save_world_model_round_trip(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=6)
    stats = {"mean": torch.randn(3), "std": torch.rand(3) + 0.5}
    path = tmp_path / "epoch_3.pt"
    # `args` still holds the unresolved 224/14 defaults that `resolve_config`'s legacy branch
    # compensates for; the writer must record the encoder's true 56/7 instead.
    save_world_model(path, model, {**cfg, "img_size": 224, "patch_size": 14}, stats, epoch=3, global_step=42)

    payload = torch.load(path)
    assert payload["format"] == CHECKPOINT_FORMAT
    check_format(payload)
    assert payload["args_resolved"] is True
    assert payload["pixel_norm"] == "imagenet"
    assert payload["epoch"] == 3 and payload["global_step"] == 42
    assert "optimizer" not in payload

    loaded, out_cfg, out_stats = load_world_model(path)
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    assert (out_cfg["img_size"], out_cfg["patch_size"]) == (56, 7)
    assert torch.equal(out_stats["mean"], stats["mean"])
    assert torch.equal(out_stats["std"], stats["std"])


def test_save_world_model_preserves_topology_and_activation_flags(tmp_path):
    cfg = _small_cfg(rep="patches", pool=2, factorized=True, projector_act="gelu")
    model = build_world_model(cfg, action_dim=2)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg)
    loaded, out_cfg, _ = load_world_model(tmp_path / "epoch_0.pt")
    # Joint and factorized predictors share state_dict keys and shapes; only the saved flag keeps
    # the reload from silently running the wrong attention topology.
    assert loaded.predictor.factorized is True
    assert out_cfg["factorized"] is True
    # The projector activation has no parameters to detect; only the saved flag records it.
    assert isinstance(loaded.projector.net[2], torch.nn.GELU)
    assert out_cfg["projector_act"] == "gelu"


def test_save_world_model_rejects_incomplete_args(tmp_path):
    model = build_world_model(_small_cfg(), action_dim=2)
    incomplete = {k: v for k, v in _small_cfg().items() if k not in ("pred_depth", "enc_heads")}
    with pytest.raises(ValueError) as err:
        save_world_model(tmp_path / "epoch_0.pt", model, incomplete)
    message = str(err.value)
    assert "pred_depth" in message and "enc_heads" in message
    assert not (tmp_path / "epoch_0.pt").exists()


def test_save_world_model_rejects_model_without_action_encoder(tmp_path):
    with pytest.raises(ValueError, match="action_encoder"):
        save_world_model(tmp_path / "epoch_0.pt", torch.nn.Linear(4, 4), _small_cfg())


def test_save_world_model_records_optimizer_state(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg, optimizer=optimizer)
    payload = torch.load(tmp_path / "epoch_0.pt")
    assert payload["optimizer"] == optimizer.state_dict()


def test_failed_save_world_model_keeps_previous_checkpoint(tmp_path, monkeypatch):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    path = tmp_path / "epoch_1.pt"
    save_world_model(path, model, cfg, epoch=1)

    def disk_full(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", disk_full)
    with pytest.raises(RuntimeError, match="disk full"):
        save_world_model(path, model, cfg, epoch=2)

    # The previous checkpoint is intact and no temp file is left behind (its name also never
    # matches the `epoch_*.pt` glob `prepare_save_dir` uses to detect another run).
    assert torch.load(path)["epoch"] == 1
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["epoch_1.pt"]


def test_save_world_model_overwrite_leaves_single_checkpoint(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    path = tmp_path / "epoch_0.pt"
    save_world_model(path, model, cfg)
    save_world_model(path, model, cfg, epoch=1)
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["epoch_0.pt"]
    assert torch.load(path)["epoch"] == 1


def test_save_world_model_strips_compile_prefixes(tmp_path):
    # torch.compile renames a submodule's parameters to `<name>._orig_mod.*`; a checkpoint must still
    # load into the plain modules load_world_model builds.
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    reference = {k: v.clone() for k, v in model.state_dict().items()}

    class Compiled(torch.nn.Module):
        """Names parameters as torch.compile's wrapper does. A real torch.compile would import
        dynamo, which on PyTorch 2.1 patches Optimizer.step and silences step hooks in later tests."""

        def __init__(self, module):
            super().__init__()
            self._orig_mod = module

    model.encoder = Compiled(model.encoder)
    model.action_encoder = Compiled(model.action_encoder)
    assert any("._orig_mod." in k for k in model.state_dict())
    save_world_model(tmp_path / "epoch_0.pt", model, cfg)
    loaded, _, _ = load_world_model(tmp_path / "epoch_0.pt")
    assert loaded.state_dict().keys() == reference.keys()
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in reference.items())


def test_save_world_model_adds_recipe_state_without_replacing_keys(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg, extra={"steps_per_epoch": 7})
    assert torch.load(tmp_path / "epoch_0.pt")["steps_per_epoch"] == 7
    with pytest.raises(ValueError, match="model"):
        save_world_model(tmp_path / "epoch_1.pt", model, cfg, extra={"model": {}})


def test_export_world_model_keeps_inference_state_only(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2).eval()
    stats = {"mean": torch.randn(1), "std": torch.rand(1) + 0.5}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.encode_pixels(torch.rand(1, 1, 3, 56, 56)).sum().backward()
    optimizer.step()  # Non-empty optimizer state, as in a real training checkpoint.
    src, dst = tmp_path / "epoch_5.pt", tmp_path / "export" / "wm.pt"
    save_world_model(src, model, cfg, stats, optimizer=optimizer, epoch=5, global_step=50,
                     provenance={"git_commit": "abc"}, extra={"scheduler": {"last_epoch": 50}, "steps_per_epoch": 10})
    export_world_model(src, dst)

    payload = torch.load(dst)
    assert set(payload) == {
        "format", "model", "args", "action_stats", "data_fingerprint", "provenance", "args_resolved",
        "pixel_norm", "epoch", "global_step",
    }
    assert payload["provenance"] == {"git_commit": "abc"} and payload["epoch"] == 5
    assert dst.stat().st_size < src.stat().st_size

    # Same weights and the same latent predictions as the training checkpoint.
    a, _, _ = load_world_model(src)
    b, out_cfg, out_stats = load_world_model(dst)
    assert out_cfg == load_world_model(src)[1]
    assert torch.equal(out_stats["mean"], stats["mean"])
    pixels = torch.rand(2, 2, 3, 56, 56)
    assert torch.equal(a.encode_pixels(pixels), b.encode_pixels(pixels))


def test_export_world_model_strips_compile_prefixes_and_resolves_legacy_sizes(tmp_path):
    # A pre-versioning synthetic checkpoint: compiled-module key names, no format key, and the
    # unresolved 224/14 defaults for a run that trained at 56/7.
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    state = {f"encoder._orig_mod.{k[len('encoder.'):]}" if k.startswith("encoder.") else k: v
             for k, v in model.state_dict().items()}  # fmt: skip
    legacy = {"model": state, "args": {**cfg, "img_size": 224, "patch_size": 14, "synthetic": True}}
    torch.save(legacy, tmp_path / "old.pt")

    export_world_model(tmp_path / "old.pt", tmp_path / "new.pt")
    payload = torch.load(tmp_path / "new.pt")
    assert payload["format"] == CHECKPOINT_FORMAT and payload["args_resolved"] is True
    assert (payload["args"]["img_size"], payload["args"]["patch_size"]) == (56, 7)
    loaded, _, _ = load_world_model(tmp_path / "new.pt")
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_export_world_model_refuses_unknown_format(tmp_path):
    torch.save({"format": "cleanjepa.wm/v99", "model": {}, "args": {}}, tmp_path / "future.pt")
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        export_world_model(tmp_path / "future.pt", tmp_path / "out.pt")
    assert not (tmp_path / "out.pt").exists()


def _grid9_oracle(level):
    """Greedy shortest-path moves (exact in the deterministic L0 and L1 worlds)."""
    from cleanjepa.worlds.grid9 import ACTIONS, shortest_paths

    dist = shortest_paths(level)

    def policy(world, goal):
        nxt = world.agent[:, None] + ACTIONS[1:]  # (B, 4, 2)
        inside = ((nxt >= 0) & (nxt < 9)).all(-1)
        idx = nxt.clamp(0, 8)[..., 0] * 9 + nxt.clamp(0, 8)[..., 1]
        to_goal = dist[idx, (goal[:, 0] * 9 + goal[:, 1])[:, None]].masked_fill(~inside, float("inf"))
        return to_goal.argmin(dim=1) + 1

    return policy, dist


@pytest.mark.parametrize("level", ["l0", "l1"])
def test_grid9_oracle_reaches_every_goal_in_the_fewest_moves(level):
    eval_grid9 = _load_recipe("eval_grid9")
    start, goal = eval_grid9.sample_tasks(level, 200, walk=12, min_dist=4, generator=torch.Generator().manual_seed(0))
    gap = (goal.agent - start.agent).abs().sum(1)
    assert gap.min() >= 4 and gap.max() <= 12

    oracle, dist = _grid9_oracle(level)
    cell = goal.agent[:, 0] * 9 + goal.agent[:, 1]
    fewest = dist[start.agent[:, 0] * 9 + start.agent[:, 1], cell].long()
    out = eval_grid9.run_tasks(lambda w: oracle(w, goal.agent), start.clone(), goal.agent, budget=40)
    assert out["success"].all() and torch.equal(out["steps"], fewest) and out["final_l1"].max() == 0

    # Staying never succeeds: every goal starts at least 4 cells away.
    still = eval_grid9.run_tasks(lambda w: torch.zeros(w.batch_size, dtype=torch.long), start.clone(), goal.agent, 5)
    assert not still["success"].any() and torch.equal(still["final_l1"], gap.float())


def test_grid9_push_tasks_move_the_block():
    eval_grid9 = _load_recipe("eval_grid9")
    start, goal = eval_grid9.sample_tasks("l3", 100, walk=12, min_dist=2, generator=torch.Generator().manual_seed(0))
    assert (goal.block - start.block).abs().sum(1).min() >= 2
    assert torch.equal(goal.target(), goal.block)


def test_grid9_planner_policy_maps_plans_to_moves():
    """A fixed normalized plan becomes a discrete move, and the history records the executed move."""
    from cleanjepa.worlds.grid9 import Grid9World

    eval_grid9 = _load_recipe("eval_grid9")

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
            return torch.tensor([[[0.1, 0.4]]]).expand(init_pixels.size(0), 3, action_dim)

    mean, std = torch.tensor([0.0, 0.1]), torch.tensor([1.0, 2.0])
    world = Grid9World("l0", 1)
    world.agent = torch.tensor([[4, 4]])
    planner = Planner()
    policy = eval_grid9.PlannerPolicy(Model(), planner, world.render(), mean, std, img_size=72)
    out = eval_grid9.run_tasks(policy, world, torch.tensor([[0, 8]]), budget=2)
    # Raw action (0.1, 0.9): columns dominate, so every step moves right.
    assert world.agent.tolist() == [[4, 6]] and torch.equal(out["steps"], torch.tensor([2]))

    (frames0, past0), (frames1, past1) = planner.calls
    assert torch.equal(frames0[:, 0], frames0[:, 1])  # The start frame, repeated.
    assert torch.allclose(past0, ((torch.zeros(2) - mean) / std).reshape(1, 1, 2))  # The stay move.
    assert torch.equal(frames1[:, 0], frames0[:, 1]) and not torch.equal(frames1[:, 1], frames1[:, 0])
    assert torch.allclose(past1, ((torch.tensor([0.0, 1.0]) - mean) / std).reshape(1, 1, 2))  # Executed: right.


def test_eval_grid9_writes_a_result(monkeypatch, tmp_path):
    eval_grid9 = _load_recipe("eval_grid9")
    torch.manual_seed(0)
    args = {**TINY_CFG, "img_size": 24, "patch_size": 8, "frameskip": 1, "data": "grid_l1.h5"}
    path = tmp_path / "grid9.pt"
    stats = {"mean": torch.zeros(2), "std": torch.full((2,), 0.5)}
    save_world_model(path, build_world_model(args, 2), args, stats)

    for ckpt in (None, path):
        out = tmp_path / "plan.json"
        argv = ["eval_grid9.py", "--level", "l1", "--num-eval", "4", "--num-samples", "8", "--n-steps", "2",
                "--budget", "3", "--device", "cpu", "--out", str(out)] + (["--ckpt", str(ckpt)] if ckpt else [])  # fmt: skip
        monkeypatch.setattr(sys, "argv", argv)
        eval_grid9.main()
        result = json.loads(out.read_text())
        assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "plan_grid9"
        assert result["data"]["world"] == "cleanjepa.grid9.l1" and result["config"]["min_dist"] == 4
        metrics = result["metrics"]
        if ckpt is None:
            assert set(metrics) == {"random/success_rate"} and result["config"]["planner"] is None
        else:
            assert set(metrics) == {"success_rate", "random/success_rate", "final_l1", "plan_ms"}
            assert metrics["success_rate"] in {0.0, 0.25, 0.5, 0.75, 1.0} and metrics["plan_ms"] > 0
            assert result["config"]["model"]["img_size"] == 24 and result["config"]["train_data"] == "grid_l1.h5"


def test_eval_grid9_default_planner_budget(monkeypatch):
    eval_grid9 = _load_recipe("eval_grid9")
    monkeypatch.setattr(sys, "argv", ["eval_grid9.py", "--level", "l1"])
    args = eval_grid9.parse_args()
    assert (args.num_samples, args.n_steps) == (200, 5)


def test_grid9_policy_gives_lewam_the_history_padding_and_goal_steps():
    """Before the first move the repeated start frames are padding; the goal horizon counts down per move."""
    from cleanjepa.planners import LeWAMPlanner
    from cleanjepa.worlds.grid9 import Grid9World

    eval_grid9 = _load_recipe("eval_grid9")

    class Model(torch.nn.Module):
        history_size = 3

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

    class Recorder(LeWAMPlanner):
        def __init__(self):
            self.calls = []

        def plan(self, init_pixels, goal_pixels, action_dim=None, past_actions=None, history_pad=None, steps_to_goal=None):
            self.calls.append((history_pad.tolist(), steps_to_goal.tolist()))
            return torch.zeros(init_pixels.size(0), 1, 2)

    world = Grid9World("l0", 2)
    planner = Recorder()
    policy = eval_grid9.PlannerPolicy(Model(), planner, world.render(), torch.zeros(2), torch.ones(2), img_size=72,
                                      goal_steps=2)  # fmt: skip
    eval_grid9.run_tasks(policy, world, torch.full((2, 2), -1), budget=3)
    assert planner.calls == [
        ([[True, True, False]] * 2, [2.0, 2.0]),
        ([[True, False, False]] * 2, [1.0, 1.0]),
        ([[False, False, False]] * 2, [1.0, 1.0]),  # never below one step
    ]


def test_lewam_checkpoint_round_trip(tmp_path):
    """A LeWAM checkpoint rebuilds the same model; train_wm checkpoints without `arch` stay JEPAWorldModels."""
    from cleanjepa import LeWAM

    args = {
        "arch": "lewam", "embed_dim": 32, "enc_depth": 1, "enc_heads": 4, "img_size": 28, "patch_size": 7,
        "frameskip": 2, "z_dim": 16, "proj_hidden": 32, "d_model": 16, "n_heads": 2, "depth": 1, "dropout": 0.0,
        "n_flow_steps": 2, "num_actions_pred": 4, "num_states_pred": 1, "history_size": 2, "goal_type": "sampled",
        "action_head": "flow", "state_head": "mse", "flow_alpha_act": 1.0, "flow_alpha_state": 1.0, "h_max": 10,
    }  # fmt: skip
    model = build_world_model(args, 3)
    path = tmp_path / "lewam.pt"
    save_world_model(path, model, args, {"mean": torch.zeros(3), "std": torch.ones(3)})
    loaded, cfg, _ = load_world_model(path)
    assert isinstance(loaded, LeWAM) and loaded.action_raw_dim == 3 and loaded.frameskip == 2
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="z_dim"):
        save_world_model(path, model, {k: v for k, v in args.items() if k != "z_dim"})
    with pytest.raises(ValueError, match="arch"):
        build_world_model({**args, "arch": "other"}, 3)
    assert not isinstance(build_world_model(TINY_CFG, 2), LeWAM)
