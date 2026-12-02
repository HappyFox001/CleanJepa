"""Latent diagnostics, probes, surprise scores, and result files."""

import json
import math
import sys

import pytest
import torch
from helpers import (
    TINY_MODEL,
    _AdditiveModel,
    _load_recipe,
    _tiny_encoder,
    _train,
    _write_square_h5,
)

from cleanjepa import JEPAWorldModel, effective_rank, latent_diagnostics, rollout_mse


def test_latent_diagnostics_and_rollout_mse():
    # Rank-1 collapsed representation should have effective_rank ~ 1.0
    base = torch.randn(32, 1)
    collapsed = base @ torch.ones(1, 16)
    assert torch.isclose(effective_rank(collapsed), torch.tensor(1.0), atol=1e-3)

    # Full-rank centered orthogonal representation should have effective_rank == D
    ortho = torch.cat([torch.eye(16), -torch.eye(16)], dim=0)
    assert torch.isclose(effective_rank(ortho), torch.tensor(16.0), atol=1e-2)

    diag_2d = latent_diagnostics(torch.randn(32, 16))
    assert set(diag_2d.keys()) == {"emb_std", "emb_min_std", "eff_rank"}
    assert diag_2d["eff_rank"].item() > 8.0

    diag_4d = latent_diagnostics(torch.randn(8, 4, 9, 16))
    assert {"emb_std", "emb_min_std", "eff_rank", "delta_norm"} == set(diag_4d.keys())
    assert diag_4d["delta_norm"].item() > 0.0

    # Open-loop rollout MSE preserves model.training mode
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=3,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    model.train()
    pixels = torch.randn(4, 4, 3, 28, 28)
    actions = torch.randn(4, 4, 2)
    roll = rollout_mse(model, pixels, actions, init_steps=1)
    assert model.training is True
    assert set(roll.keys()) == {"rollout_mse_1", "rollout_mse_2", "rollout_mse_3", "rollout_mse_mean"}
    assert all(torch.isfinite(v) and v.item() >= 0.0 for v in roll.values())


def test_rollout_mse_restores_mixed_modes():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL).train()
    model.projector.eval()
    modes = [m.training for m in model.modules()]
    rollout_mse(model, torch.randn(2, 3, 3, 28, 28), torch.randn(2, 3, 2))
    assert [m.training for m in model.modules()] == modes


def test_ridge_probe_recovers_linear_state():
    from cleanjepa.evaluation import ridge_probe

    torch.manual_seed(0)
    z = torch.randn(3000, 16)
    weight = torch.randn(16, 3)
    y = z @ weight + 0.01 * torch.randn(3000, 3)
    fit = ridge_probe(z[:2000], y[:2000], z[2000:], y[2000:])
    assert fit["r2"].shape == (3,) and fit["r2"].min() > 0.99
    unrelated = ridge_probe(z[:2000], torch.randn(2000, 2), z[2000:], torch.randn(1000, 2))
    assert unrelated["r2_mean"] < 0.05


def _class_blobs(per_class: int, dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Three linearly separable Gaussian blobs with means on separate axes."""
    g = torch.Generator().manual_seed(seed)
    centers = 3.0 * torch.eye(3, dim)
    y = torch.arange(3).repeat_interleave(per_class)
    return centers[y] + 0.5 * torch.randn(y.numel(), dim, generator=g), y


def test_logistic_probe_separates_classes():
    from cleanjepa import logistic_probe

    train_z, train_y = _class_blobs(60, 8, seed=0)
    test_z, test_y = _class_blobs(40, 8, seed=1)
    out = logistic_probe(train_z, train_y, test_z, test_y)
    assert set(out) == {"acc", "train_acc"}
    assert out["acc"].ndim == 0 and not out["acc"].requires_grad
    assert out["acc"] > 0.9 and out["train_acc"] > 0.9
    # Deterministic, and (M, 1) labels give the same result as (M,) labels.
    again = logistic_probe(train_z, train_y.unsqueeze(1), test_z, test_y.unsqueeze(1))
    assert torch.equal(out["acc"], again["acc"])
    assert torch.equal(out["train_acc"], again["train_acc"])


def test_logistic_probe_known_answers():
    from cleanjepa import logistic_probe

    # With no steps the weights stay zero, every logit ties, and argmax picks class 0, so the
    # accuracy is exactly the fraction of class-0 labels.
    z = torch.randn(8, 4)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 1, 1])
    out = logistic_probe(z, y, z[:4], y[:4], steps=0)
    assert out["train_acc"].item() == 2 / 8 and out["acc"].item() == 2 / 4
    # A held-out class never seen in training must not index out of bounds; it is never predicted.
    train_z, train_y = _class_blobs(30, 8, seed=0)
    keep = train_y < 2
    test_z, test_y = _class_blobs(20, 8, seed=1)
    unseen = logistic_probe(train_z[keep], train_y[keep], test_z, test_y)
    assert unseen["acc"] <= 2 / 3


def test_roc_auc_known_values():
    from cleanjepa.evaluation import roc_auc

    assert roc_auc(torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])) == 1.0
    assert roc_auc(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0])) == 0.0
    assert roc_auc(torch.ones(5), torch.ones(7)) == 0.5
    # Pairs: 2 vs (1, 2, 3) = 1 + 0.5 + 0; 4 vs (1, 2, 3) = 3; total 4.5 of 6.
    assert roc_auc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0])) == pytest.approx(0.75)


def test_surprise_scores_flag_impossible_transitions():
    from cleanjepa.evaluation import roc_auc, surprise_scores

    torch.manual_seed(0)
    model = _AdditiveModel()
    actions = torch.randn(16, 5, 2)
    states = torch.cat([torch.zeros(16, 1, 2), actions[:, :-1].cumsum(dim=1)], dim=1)  # s_{t+1} = s_t + a_t
    pixels = states[:, :, None, None, :]  # (B, T, 1, 1, 2), so encode_pixels returns the state
    real = surprise_scores(model, pixels, actions)
    assert real.shape == (16, 4) and real.abs().max() < 1e-10
    fake = pixels.clone()
    fake[:, -1] = pixels.roll(1, dims=0)[:, -1]
    assert roc_auc(real[:, -1], surprise_scores(model, fake, actions)[:, -1]) == 1.0
    with pytest.raises(ValueError, match="history_size"):
        surprise_scores(model, pixels[:, :1], actions[:, :1])


def test_results_format_and_summary(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import load_results, make_result, summarize, write_result

    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert summarize([float(i) for i in range(12)])["ci95"] == pytest.approx(2.228 * summarize([float(i) for i in range(12)])["std"] / math.sqrt(12))
    single = summarize([5.0])
    assert single["n"] == 1 and math.isnan(single["ci95"])
    with pytest.raises(TypeError):
        make_result("probe", {"r2": torch.tensor(1.0)}, {})

    for seed, value in ((0, 0.5), (1, 0.7)):
        write_result(tmp_path / f"r{seed}.json", make_result("probe", {"r2": value}, {"model": {"reg": "sigreg"}}))
    (tmp_path / "other.json").write_text("{\"unrelated\": true}")
    assert len(load_results(sorted(tmp_path.glob("*.json")))) == 2
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(tmp_path / "*.json"), "--group", "config.model.reg"])
    _load_recipe("summarize_results").main()
    table = capsys.readouterr().out
    assert "| sigreg | 0.600 ±" in table and "(n=2)" in table


def test_probe_wm_end_to_end(monkeypatch, tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    data = tmp_path / "square.h5"
    _write_square_h5(data)
    train_args = ["--data", str(data), "--frameskip", "1", "--epochs", "1", "--save-dir", str(tmp_path / "run")]
    _train(monkeypatch, _load_recipe("train_wm"), *train_args)
    out = tmp_path / "probe.json"
    argv = ["probe_wm.py", "--ckpt", str(tmp_path / "run" / "epoch_01.pt"), "--data", str(data), "--targets", "pos"]
    monkeypatch.setattr(sys, "argv", [*argv, "--batch-size", "16", "--out", str(out)])
    _load_recipe("probe_wm").main()
    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["config"]["split"] == "checkpoint"
    metrics = result["metrics"]
    assert set(metrics) == {"probe_r2_mean", "pred_probe_r2_mean", "surprise_auc"}
    assert 0 <= metrics["surprise_auc"] <= 1 and all(math.isfinite(v) for v in metrics.values())

