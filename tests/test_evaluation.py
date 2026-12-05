"""Latent diagnostics, rollout error, and result files."""

import math
import sys

import pytest
import torch
from helpers import (
    TINY_MODEL,
    _load_recipe,
    _tiny_encoder,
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


def test_results_format_and_summary(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import load_results, make_result, summarize, write_result

    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["ci95"] == pytest.approx(4.303 / math.sqrt(3))
    assert summarize([float(i) for i in range(12)])["ci95"] == pytest.approx(2.228 * summarize([float(i) for i in range(12)])["std"] / math.sqrt(12))
    single = summarize([5.0])
    assert single["n"] == 1 and math.isnan(single["ci95"])
    with pytest.raises(TypeError):
        make_result("plan", {"r2": torch.tensor(1.0)}, {})

    for seed, value in ((0, 0.5), (1, 0.7)):
        write_result(tmp_path / f"r{seed}.json", make_result("plan", {"r2": value}, {"model": {"reg": "sigreg"}}))
    (tmp_path / "other.json").write_text("{\"unrelated\": true}")
    assert len(load_results(sorted(tmp_path.glob("*.json")))) == 2
    monkeypatch.setattr(sys, "argv", ["summarize_results.py", str(tmp_path / "*.json"), "--group", "config.model.reg"])
    _load_recipe("summarize_results").main()
    table = capsys.readouterr().out
    assert "| sigreg | 0.600 ±" in table and "(n=2)" in table


def test_summarize_results_planning_table(tmp_path, monkeypatch, capsys):
    from cleanjepa.results import make_result, write_result

    rows = [
        ("square", "lewm", 0.40),
        ("square", "lewm", 0.60),
        ("square", "lpwm", 0.80),
        ("grid", "lpwm", 0.20),
        ("grid", "lpwm", 0.40),
    ]
    for i, (env, preset, value) in enumerate(rows):
        config = {"env": env, "model": {"preset": preset}}
        write_result(tmp_path / f"r{i}.json", make_result("plan", {"success_rate": value}, config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_results.py",
            str(tmp_path / "*.json"),
            "--pivot-row",
            "config.env",
            "--pivot-col",
            "config.model.preset",
            "--pivot-metric",
            "success_rate",
            "--pivot-order",
            "lewm,lpwm",
        ],
    )
    _load_recipe("summarize_results").main()
    assert capsys.readouterr().out == (
        "| config.env | lewm | lpwm |\n"
        "|---|---|---|\n"
        "| grid | – | 0.30 ± 1.27 |\n"
        "| square | 0.50 ± 1.27 | 0.80 |\n"
    )
