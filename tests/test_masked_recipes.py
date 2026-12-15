"""recipes/train_vjepa2_ac.py: losses, WSD schedule, training/resume, and encoder loading."""

import json
import math
import types

import pytest
import torch
from helpers import _held_out_group, _load_recipe, _replay_toy_data, _toy_args

from cleanjepa import ACPredictor, VideoViTEncoder, VJEPA2ACWorldModel, from_pretrained
from cleanjepa.checkpoint import load_world_model
from cleanjepa.configs import EncoderConfig, TrainConfig, to_dict

TINY_AC_ARGS = [
    "--img-size", "16", "--patch-size", "4", "--enc-dim", "16", "--enc-depth", "1", "--enc-heads", "2", "--pred-dim", "24",
    "--pred-depth", "1", "--pred-heads", "2", "--batch-size", "32", "--val-batches", "1", "--log-every", "4",
]  # fmt: skip


def test_vjepa2_ac_losses_and_schedule_known_answers():
    ac = _load_recipe("train_vjepa2_ac")

    class Copy:
        """Predicts that every frame repeats: z_{t+1} = z_t."""

        def predict(self, emb, act):
            return emb

    gen = torch.Generator().manual_seed(0)
    h, actions = torch.randn(2, 4, 3, 5, generator=gen), torch.randn(2, 4, 2, generator=gen)
    tf, ar = ac.ac_losses(Copy(), h, actions, auto_steps=3, loss_exp=1.0)
    assert torch.allclose(tf, (h[:, 1:] - h[:, :-1]).abs().mean())
    # Copying keeps the rollout at frame 0: frames 1..3 are all compared with h_0.
    assert torch.allclose(ar, (h[:, 1:4] - h[:, :1]).abs().mean())
    tf2, _ = ac.ac_losses(Copy(), h, actions, auto_steps=1, loss_exp=2.0)
    assert torch.allclose(tf2, (h[:, 1:] - h[:, :-1]).pow(2).mean() / 2)

    # Warmup-stable-decay: linear from start to 1 over 10 steps, flat, linear to 0 over the last 20.
    f = ac.wsd_lambda(total_steps=100, warmup_steps=10, anneal_steps=20, start=0.2, final=0.0)
    assert f(0) == pytest.approx(0.2 + 0.8 * 0.1) and f(8) == pytest.approx(0.2 + 0.8 * 0.9)
    assert f(9) == f(79) == 1.0
    assert f(89) == pytest.approx(0.5) and f(99) == pytest.approx(0.0)


def test_vjepa2_ac_recipe_trains_resumes_exactly_and_plans(tmp_path):
    ac = _load_recipe("train_vjepa2_ac")

    data = _toy_args(tmp_path)

    def run(*extra):
        ac.main([*data, *TINY_AC_ARGS, "--epochs", "2", *extra])

    run("--save-dir", str(tmp_path / "full"), "--plan-episodes", "4", "--plan-samples", "8", "--plan-iters", "2")
    run("--save-dir", str(tmp_path / "resumed"), "--resume", str(tmp_path / "full" / "epoch_01.pt"))
    full, resumed = (torch.load(tmp_path / d / "epoch_02.pt", map_location="cpu") for d in ("full", "resumed"))
    assert full["format"] == "cleanjepa.vjepa2_ac/v1" and full["global_step"] == 16
    assert all(torch.equal(full["model"][k], resumed["model"][k]) for k in full["model"])

    epoch = tmp_path / "full" / "epoch_02.pt"
    loaded, loaded_cfg, loaded_stats = load_world_model(epoch, device="cpu")
    assert isinstance(loaded, VJEPA2ACWorldModel) and loaded_cfg["arch"] == "vjepa2_ac"
    assert loaded_stats is not None and set(loaded_stats) == {"mean", "std"}
    assert all(torch.equal(value, loaded.state_dict()[key]) for key, value in full["model"].items())
    reloaded = from_pretrained(epoch)
    assert isinstance(reloaded, VJEPA2ACWorldModel)
    assert _load_recipe("eval_plan").model_action_dim(reloaded) == 2  # frameskip 1 x 2-D toy actions
    pixels = torch.randn(2, 4, 3, 16, 16)
    actions = torch.randn(2, 4, 2)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.predict(loaded.encode_pixels(pixels), actions),
            reloaded.predict(reloaded.encode_pixels(pixels), actions),
            atol=1e-6,
            rtol=0,
        )
    health_out = tmp_path / "ac_health.json"
    _load_recipe("eval_health").main(
        ["--ckpt", str(epoch), "--synthetic-video", "--num-samples", "2", "--frames", "4",
         "--img-size", "16", "--batch-size", "2", "--device", "cpu", "--out", str(health_out)]
    )  # fmt: skip
    health = json.loads(health_out.read_text())
    assert health["kind"] == "health_world_model" and "rollout/mse_step_1" in health["metrics"]

    bundle = tmp_path / "full" / "pretrained"
    bundle_cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    assert bundle_cfg["kind"] == "predictor" and bundle_cfg["config"]["name"] == "ac"
    predictor, _ = from_pretrained(bundle, return_config=True)
    assert isinstance(predictor, ACPredictor)
    assert all(
        torch.equal(value, full["model"][f"predictor.{key}"]) for key, value in predictor.state_dict().items()
    )
    first = torch.load(tmp_path / "full" / "epoch_01.pt", map_location="cpu")
    # Only the predictor trains; the frozen encoder is saved unchanged.
    assert all(torch.equal(first["model"][k], full["model"][k]) for k in full["model"] if k.startswith("encoder."))
    assert not all(torch.equal(first["model"][k], full["model"][k]) for k in full["model"] if k.startswith("predictor."))

    rows = [json.loads(line) for line in (tmp_path / "full" / "metrics.jsonl").read_text().splitlines()]
    assert {"val_tf_loss", "val_rollout_loss", "val_copy_loss"} <= set().union(*rows)
    plan = rows[-1]
    assert plan["planner"] == "cem" and 0 <= plan["plan_error"] <= 1 and 0 <= plan["noop_error"] <= 1

    with pytest.raises(SystemExit, match="mismatch"):
        run("--lr", "1e-3", "--resume", str(tmp_path / "full" / "epoch_01.pt"))
    with pytest.raises(SystemExit, match="auto-steps"):
        ac.main([*data, *TINY_AC_ARGS, "--num-frames", "2", "--auto-steps", "2"])


def test_vjepa2_ac_recipe_holds_out_whole_groups_and_resumes_older_checkpoints(monkeypatch, tmp_path):
    pytest.importorskip("hdf5plugin")
    ac, splits = _load_recipe("train_vjepa2_ac"), []

    class Recorded(ac.HDF5TrajectoryDataset):
        def __init__(self, path, episodes=None, **kwargs):
            splits.append(None if episodes is None else [int(e) for e in episodes])
            super().__init__(path, episodes=episodes, **kwargs)

    monkeypatch.setattr(ac, "HDF5TrajectoryDataset", Recorded)
    data, episodes = _replay_toy_data(tmp_path)
    # One process: the recording dataset class is local to this test, so workers could not unpickle it.
    common = ["--data", data, "--frameskip", "1", *TINY_AC_ARGS, "--num-workers", "0", "--epochs", "2", "--val-fraction", "0.25"]

    # Every replay of a held-out demonstration is held out with it.
    ac.main([*common, "--val-group-key", "pos", "--save-dir", str(tmp_path / "grouped")])
    _, train, val = splits[:3]
    assert val == _held_out_group(episodes) and train == sorted(set(range(episodes)) - set(val))
    grouped = tmp_path / "grouped" / "epoch_01.pt"
    assert torch.load(grouped, map_location="cpu")["args"]["val_group_key"] == "pos"
    with pytest.raises(SystemExit, match="val_group_key"):
        ac.main([*common, "--save-dir", str(tmp_path / "grouped"), "--resume", str(grouped)])

    # A checkpoint saved before --val-group-key existed was split episode by episode: it resumes as
    # such, and refuses a grouped split.
    ac.main([*common, "--save-dir", str(tmp_path / "old")])
    old = torch.load(tmp_path / "old" / "epoch_01.pt", map_location="cpu")
    del old["args"]["val_group_key"]
    torch.save(old, tmp_path / "old" / "before.pt")
    resume = [*common, "--save-dir", str(tmp_path / "old"), "--resume", str(tmp_path / "old" / "before.pt")]
    ac.main(resume)
    assert (tmp_path / "old" / "epoch_02.pt").exists()
    with pytest.raises(SystemExit, match="val_group_key"):
        ac.main([*resume, "--val-group-key", "pos"])


def test_vjepa2_ac_recipe_loads_a_vjepa_encoder_checkpoint(tmp_path):
    torch.manual_seed(7)
    vjepa_enc = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=4, tubelet_size=2, embed_dim=16, depth=1, heads=2
    )
    enc_ckpt = tmp_path / "vjepa_epoch_01.pt"
    torch.save(
        {
            # The checkpoint layout of recipes/pretrain_video.py: the resolved TrainConfig and both encoders.
            "format": "cleanjepa.pretrain_video/v1",
            "config": to_dict(
                TrainConfig(
                    encoder=EncoderConfig(
                        name="video_vit", num_frames=4, tubelet_size=2, img_size=16, patch_size=4,
                        embed_dim=16, depth=1, heads=2,
                    )
                )
            ),
            "encoder": {k: torch.zeros_like(v) for k, v in vjepa_enc.state_dict().items()},
            "target": vjepa_enc.state_dict(),
        },
        enc_ckpt,
    )

    data = _toy_args(tmp_path)
    ac = _load_recipe("train_vjepa2_ac")
    ac.main([*data, *TINY_AC_ARGS, "--epochs", "1", "--encoder-ckpt", str(enc_ckpt), "--save-dir", str(tmp_path / "ac")])
    saved = torch.load(tmp_path / "ac" / "epoch_01.pt", map_location="cpu")
    target = vjepa_enc.state_dict()
    assert torch.equal(saved["model"]["encoder.blocks.0.qkv.weight"], target["blocks.0.qkv.weight"])
    # One frame fills one tubelet slot, so the first 16 of the 2 * 16 positional embeddings are kept.
    assert torch.equal(saved["model"]["encoder.pos_embed"], target["pos_embed"][:, :16])


class _MarkerCopyTokens(torch.nn.Module):
    """Tokens of frame t are m * t, with the clip's marker m read from its pixels; predicts no motion."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def encode_pixels(self, pixels):
        """(B, T, 1, 1, 1) marker frames -> (B, T, N=1, D=1) tokens m * t."""
        T = pixels.size(1)
        return pixels.reshape(pixels.size(0), T, 1, 1) * torch.arange(T, dtype=pixels.dtype).reshape(1, T, 1, 1)

    def predict(self, z, actions):
        return z


@pytest.mark.parametrize("batch_size", [65, 64])
def test_vjepa2_ac_validate_averages_over_clips_not_batches(batch_size):
    ac = _load_recipe("train_vjepa2_ac")
    clips = [{"pixels": torch.full((4, 1, 1, 1), float(i == 64)), "action": torch.zeros(4, 2)} for i in range(65)]
    loader = torch.utils.data.DataLoader(clips, batch_size=batch_size)
    args = types.SimpleNamespace(val_batches=10, encoder="vjepa", auto_steps=2, loss_exp=1.0)
    val = ac.validate(_MarkerCopyTokens(), loader, args, torch.device("cpu"), (False, torch.bfloat16))
    # One clip of 65 has |error| m = 1 per teacher-forced or copied frame, and 1 and 2 over a
    # two-step rollout from frame 0; batches of 64 + 1 used to average to 0.5.
    expected = {"val_tf_loss": 1 / 65, "val_rollout_loss": 1.5 / 65, "val_copy_loss": 1 / 65}
    assert val.keys() == expected.keys()
    assert all(math.isclose(val[k], expected[k], rel_tol=1e-6) for k in expected)
