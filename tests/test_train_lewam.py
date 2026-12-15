"""recipes/train_lewam.py: LeWAM samples, end-to-end training, exact resume, and Grid9 planning."""

import json
import math

import pytest
import torch
from helpers import _held_out_group, _load_recipe, _replay_toy_data, _toy_data

from cleanjepa import LeWAM, from_pretrained
from cleanjepa.checkpoint import load_world_model

TINY = [
    "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1", "--enc-heads", "4",
    "--z-dim", "16", "--proj-hidden", "32", "--d-model", "16", "--n-heads", "2", "--depth", "1",
    "--num-actions-pred", "2", "--n-flow-steps", "2", "--frameskip", "1", "--h-max", "3", "--batch-size", "8",
    "--num-workers", "0", "--steps-per-epoch", "3", "--val-batches", "2", "--warmup-epochs", "1",
]  # fmt: skip


def _indexed_h5(path):
    """Two episodes (rows 0-5 and 6-9) whose 4x4 frames hold their row index; action row r is (r, 1),
    and row 9's action is missing (NaN)."""
    import h5py
    import numpy as np

    rows = np.arange(10)
    with h5py.File(path, "w") as f:
        f["pixels"] = np.broadcast_to(rows[:, None, None, None], (10, 4, 4, 3)).astype(np.uint8)
        action = np.stack([rows, np.ones(10)], 1).astype(np.float32)
        action[9] = np.nan
        f["action"] = action
        f["episode_idx"] = np.array([0] * 6 + [1] * 4)
        f["step_idx"] = np.array(list(range(6)) + list(range(4)))
    return str(path)


def _windows(train_lewam, path, goal_type="sampled", episodes=None):
    return train_lewam.LeWAMWindows(path, history_len=3, history_stride=2, num_actions=4, num_states=2, frameskip=2,
                                    goal_type=goal_type, h_max=3, episodes=episodes)  # fmt: skip


def _rows(frames):
    return frames[..., 0, 0, 0].tolist()  # every pixel of a frame holds its row index


def test_lewam_windows_serve_the_official_samples(tmp_path):
    train_lewam = _load_recipe("train_lewam")
    path = _indexed_h5(tmp_path / "rows.h5")
    data = _windows(train_lewam, path)
    # Starts are at least one model step (2 rows) before each episode's last frame.
    assert data.frame_start.tolist() == [0, 1, 2, 3, 6, 7] and data.to_terminal.tolist() == [5, 4, 3, 2, 3, 2]

    # Action statistics over the rows without NaN, unbiased std, std 1 for the constant dimension.
    assert torch.allclose(data.act_mean, torch.tensor([4.0, 1.0])) and data.act_std[1] == 1.0
    assert math.isclose(data.act_std[0].item(), math.sqrt(60 / 8), rel_tol=1e-6)

    item = data[1]  # start 1: history rows (-3, -1, 1) -> the first frame repeats before the episode start
    assert _rows(item["history"]) == [1, 1, 1] and item["history_pad"].tolist() == [True, True, False]
    assert torch.allclose(item["action"][:, 0], (torch.tensor([1.0, 2, 3, 4]) - 4) / math.sqrt(7.5))
    assert item["action_valid"].tolist() == [1, 1, 1, 1]
    assert _rows(item["next"]) == [3, 5] and item["next_valid"].tolist() == [1, 1]

    item = data[3]  # start 3, 2 rows left: the chunk and the second state run past the episode
    assert _rows(item["history"]) == [1, 1, 3] and item["history_pad"].tolist() == [True, False, False]
    assert item["action_valid"].tolist() == [1, 1, 0, 0] and item["action"][2:].abs().sum() == 0
    assert _rows(item["next"]) == [5, 5] and item["next_valid"].tolist() == [1, 0]
    # One model step left: the goal horizon is clamped to 1 whatever is drawn.
    assert _rows(item["goal"][None]) == [5] and math.isclose(item["h_norm"].item(), 1 / 3, rel_tol=1e-6)

    item = data[4]  # episode 1 starts at row 6: its history never reaches into episode 0
    assert _rows(item["history"]) == [6, 6, 6] and _rows(item["next"]) == [8, 9] and item["next_valid"].tolist() == [1, 0]
    assert item["action_valid"].tolist() == [1, 1, 1, 0]
    assert item["action"][3].abs().sum() == 0 and data.actions[9].abs().sum() == 0  # the NaN action becomes 0

    # Start 0 has two model steps left, so h is 1 or 2 and the goal is h model steps ahead; the draws are
    # fixed by the epoch seed and differ between epochs.
    seen = set()
    for epoch in range(20):
        data.set_epoch(epoch)
        item = data[0]
        h = round(item["h_norm"].item() * 3)
        assert h in (1, 2) and _rows(item["goal"][None]) == [2 * h]
        assert torch.equal(data[0]["goal"], item["goal"])
        seen.add(h)
    assert seen == {1, 2}

    terminal = _windows(train_lewam, path, goal_type="terminal")
    assert [_rows(terminal[i]["goal"][None])[0] for i in range(6)] == [5, 5, 5, 5, 9, 9]
    assert len(_windows(train_lewam, path, goal_type="none", episodes=[1])) == 2
    assert _windows(train_lewam, path, goal_type="none")[0]["goal"].numel() == 0


def test_lewam_presets_and_lr_schedule():
    train_lewam = _load_recipe("train_lewam")
    gr = train_lewam.parse_args(["--data", "x.h5", "--preset", "gr"])
    assert (gr.goal_type, gr.history_stride, gr.epochs, gr.batch_size, gr.lr) == ("sampled", 5, 50, 128, 1.5e-4)
    tc = train_lewam.parse_args(["--data", "x.h5", "--preset", "tc", "--lr", "3e-4"])
    assert (tc.goal_type, tc.history_stride, tc.epochs, tc.lr, tc.arch) == ("none", 1, 120, 3e-4, "lewam")
    with pytest.raises(SystemExit):
        train_lewam.parse_args(["--data", "x.h5", "--frameskip", "2", "--history-stride", "3"])
    scales = [train_lewam.lr_scale(e, warmup_epochs=2, epochs=4) for e in range(4)]
    assert scales == pytest.approx([0.5, 1.0, 1.0, 0.5])


def test_train_lewam_end_to_end_and_exact_resume(tmp_path):
    train_lewam = _load_recipe("train_lewam")
    data = _toy_data(tmp_path)
    save = tmp_path / "run"
    common = ["--data", data, *TINY, "--epochs", "2", "--save-dir", str(save)]
    train_lewam.main(common)
    full = torch.load(save / "epoch_02.pt", map_location="cpu")
    rows = [json.loads(line) for line in (save / "metrics.jsonl").read_text().splitlines()]
    assert {"val_act", "val_state", "val_reg", "val_zstd"} <= set(rows[-1])
    assert all(math.isfinite(v) for row in rows for k, v in row.items() if k not in ("epoch", "step"))

    model, cfg, stats = load_world_model(save / "epoch_02.pt")
    assert isinstance(model, LeWAM) and cfg["arch"] == "lewam" and cfg["history_stride"] == 1
    assert model.action_raw_dim == 2 and set(stats) == {"mean", "std"}

    bundle = save / "pretrained"
    bundle_cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    assert bundle_cfg["kind"] == "world_model"
    assert set(bundle_cfg["metadata"]["action_stats"]) == {"mean", "std"}
    reloaded, _ = from_pretrained(bundle, return_config=True)
    assert isinstance(reloaded, LeWAM)
    assert all(torch.equal(value, full["model"][key]) for key, value in reloaded.state_dict().items())

    # Resuming from epoch 1 repeats epoch 2 bit for bit: shuffling, goals, flow draws, SIGReg projections.
    train_lewam.main([*common, "--resume", str(save / "epoch_01.pt")])
    resumed = torch.load(save / "epoch_02.pt", map_location="cpu")
    assert all(torch.equal(full["model"][k], resumed["model"][k]) for k in full["model"])

    with pytest.raises(SystemExit, match="lr"):
        train_lewam.main([*common, "--lr", "1e-3", "--resume", str(save / "epoch_01.pt")])


def test_train_lewam_holds_out_whole_groups_and_resumes_older_checkpoints(monkeypatch, tmp_path):
    pytest.importorskip("hdf5plugin")
    train_lewam, splits = _load_recipe("train_lewam"), []

    class Recorded(train_lewam.LeWAMWindows):
        def __init__(self, path, episodes=None, **kwargs):
            splits.append(None if episodes is None else [int(e) for e in episodes])
            super().__init__(path, episodes=episodes, **kwargs)

    monkeypatch.setattr(train_lewam, "LeWAMWindows", Recorded)
    data, episodes = _replay_toy_data(tmp_path)
    common = ["--data", data, *TINY, "--epochs", "2", "--val-fraction", "0.25"]

    # Every replay of a held-out demonstration is held out with it.
    train_lewam.main([*common, "--val-group-key", "pos", "--save-dir", str(tmp_path / "grouped")])
    _, train, val = splits[:3]
    assert val == _held_out_group(episodes) and train == sorted(set(range(episodes)) - set(val))
    grouped = tmp_path / "grouped" / "epoch_01.pt"
    assert torch.load(grouped, map_location="cpu")["args"]["val_group_key"] == "pos"
    with pytest.raises(SystemExit, match="val_group_key"):
        train_lewam.main([*common, "--save-dir", str(tmp_path / "grouped"), "--resume", str(grouped)])

    # A checkpoint saved before --val-group-key existed was split episode by episode: it resumes as
    # such, and refuses a grouped split.
    train_lewam.main([*common, "--save-dir", str(tmp_path / "old")])
    old = torch.load(tmp_path / "old" / "epoch_01.pt", map_location="cpu")
    del old["args"]["val_group_key"]
    torch.save(old, tmp_path / "old" / "before.pt")
    resume = [*common, "--save-dir", str(tmp_path / "old"), "--resume", str(tmp_path / "old" / "before.pt")]
    train_lewam.main(resume)
    assert (tmp_path / "old" / "epoch_02.pt").exists()
    with pytest.raises(SystemExit, match="val_group_key"):
        train_lewam.main([*resume, "--val-group-key", "pos"])


def test_eval_plan_plans_with_a_lewam_checkpoint(tmp_path):
    train_lewam, eval_plan = _load_recipe("train_lewam"), _load_recipe("eval_plan")
    save = tmp_path / "run"
    train_lewam.main(["--data", _toy_data(tmp_path), *TINY, "--epochs", "1", "--save-dir", str(save)])
    ckpt = str(save / "epoch_01.pt")
    for planner in ("lewam", "cem"):
        out = tmp_path / f"{planner}.json"
        argv = ["--env", "grid9-l1", "--ckpt", ckpt, "--planner", planner, "--num-eval", "2",
                "--budget", "2", "--horizon", "2", "--num-proposals", "3", "--num-samples", "8", "--n-steps", "1",
                "--device", "cpu", "--out", str(out)]  # fmt: skip
        eval_plan.main(argv)
        result = json.loads(out.read_text())
        assert result["config"]["model"]["arch"] == "lewam" and result["config"]["planner"] == planner
        assert result["metrics"]["success_rate"] in {0.0, 0.5, 1.0}
    with pytest.raises(SystemExit, match="grad"):
        eval_plan.main(["--env", "grid9-l1", "--ckpt", ckpt, "--planner", "grad"])


def test_lewam_windows_reopens_h5_handle_on_pid_change_and_validates_preset_choices(monkeypatch, tmp_path):
    import os

    train_lewam = _load_recipe("train_lewam")
    path = _toy_data(tmp_path)
    ds = train_lewam.LeWAMWindows(
        path, history_len=2, history_stride=1, num_actions=2, num_states=1, frameskip=1, goal_type="sampled", h_max=2
    )
    first = ds[0]
    first_handle = ds._file
    assert first_handle is not None and ds._file_pid == os.getpid()

    # Simulate a forked DataLoader worker: new PID must reopen its own HDF5 handle.
    fake_pid = os.getpid() + 10_000
    monkeypatch.setattr(os, "getpid", lambda: fake_pid)
    second = ds[0]
    assert ds._file is not first_handle and ds._file_pid == fake_pid
    assert torch.equal(first["history"], second["history"])
    first_handle.close()
    ds._file.close()

    # Preset injection must still honor argparse choices via validate_parser_choices.
    bad_presets = {**train_lewam.PRESETS, "gr": {**train_lewam.PRESETS["gr"], "amp": "fp16"}}
    monkeypatch.setattr(train_lewam, "PRESETS", bad_presets)
    with pytest.raises(SystemExit):
        train_lewam.parse_args(["--data", path, "--preset", "gr"])
