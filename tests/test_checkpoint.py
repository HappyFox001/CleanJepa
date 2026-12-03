"""Round-trip, validation, and crash-safety tests for the `cleanjepa.wm/v1` checkpoint writer."""

from __future__ import annotations

import pytest
import torch

from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    check_format,
    load_world_model,
    save_world_model,
)


def small_cfg(**overrides) -> dict:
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


def test_save_round_trip(tmp_path):
    cfg = small_cfg()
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


def test_save_preserves_topology_and_activation_flags(tmp_path):
    cfg = small_cfg(rep="patches", pool=2, factorized=True, projector_act="gelu")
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


def test_save_rejects_incomplete_args(tmp_path):
    model = build_world_model(small_cfg(), action_dim=2)
    incomplete = {k: v for k, v in small_cfg().items() if k not in ("pred_depth", "enc_heads")}
    with pytest.raises(ValueError) as err:
        save_world_model(tmp_path / "epoch_0.pt", model, incomplete)
    message = str(err.value)
    assert "pred_depth" in message and "enc_heads" in message
    assert not (tmp_path / "epoch_0.pt").exists()


def test_save_rejects_model_without_action_encoder(tmp_path):
    with pytest.raises(ValueError, match="action_encoder"):
        save_world_model(tmp_path / "epoch_0.pt", torch.nn.Linear(4, 4), small_cfg())


def test_save_records_optimizer_state(tmp_path):
    cfg = small_cfg()
    model = build_world_model(cfg, action_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg, optimizer=optimizer)
    payload = torch.load(tmp_path / "epoch_0.pt")
    assert payload["optimizer"] == optimizer.state_dict()


def test_failed_save_keeps_previous_checkpoint(tmp_path, monkeypatch):
    cfg = small_cfg()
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


def test_overwrite_leaves_single_checkpoint(tmp_path):
    cfg = small_cfg()
    model = build_world_model(cfg, action_dim=2)
    path = tmp_path / "epoch_0.pt"
    save_world_model(path, model, cfg)
    save_world_model(path, model, cfg, epoch=1)
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["epoch_0.pt"]
    assert torch.load(path)["epoch"] == 1
