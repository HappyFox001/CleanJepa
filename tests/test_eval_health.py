"""Known-answer latent geometry/drift and end-to-end tests for recipes/eval_health.py."""

from __future__ import annotations

import json

import pytest
import torch
from helpers import _load_recipe, _tiny_encoder

from cleanjepa import JEPAWorldModel, ViTEncoder, latent_geometry, noise_invariance, rollout_drift
from cleanjepa.checkpoint import save_world_model
from cleanjepa.hub import save_pretrained
from cleanjepa.training import export_pretrained_bundle


def test_latent_geometry_known_answers():
    torch.manual_seed(0)
    collapsed = torch.randn(128, 1) @ torch.ones(1, 8)
    ranked = latent_geometry(collapsed)
    assert ranked["effective_rank"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["top1_energy"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["top10_energy"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["isotropy"].item() < 0.1

    torch.manual_seed(0)
    isotropic = latent_geometry(torch.randn(2048, 8))
    assert isotropic["effective_rank"].item() > 5.0
    assert isotropic["top1_energy"].item() < 0.3
    assert isotropic["isotropy"].item() > 0.5


def test_noise_invariance_known_answers():
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    same = noise_invariance(x, x.clone())
    assert same["cosine"].item() == pytest.approx(1.0, abs=1e-6)
    assert same["mse"].item() == pytest.approx(0.0, abs=1e-7)
    different = noise_invariance(x, x + 1.0)
    assert different["cosine"].item() < 1.0 and different["mse"].item() > 0.0


def test_rollout_drift_known_answers():
    gt = torch.zeros(1, 4, 2)
    gt[0, :, 0] = torch.arange(4.0)
    same = rollout_drift(gt.clone(), gt, init_steps=1)
    assert same["mse_mean"].item() == pytest.approx(0.0, abs=1e-7)
    assert same["cosine_step_1"].item() == pytest.approx(1.0, abs=1e-6)
    assert same["identity_mse_mean"].item() > 0.0
    assert "identity_mse_step_3" in same


def test_random_baseline_is_a_fresh_init():
    # The random baseline must look like a newly built model: norms at the identity, no trained
    # parameter left, and embeddings on the scale of a fresh encoder (not shrunk by N(0, 0.02) norms).
    random_copy = _load_recipe("eval_health")._random_copy
    torch.manual_seed(0)
    fresh = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4).eval()
    trained = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4)
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(torch.randn_like(p))
    baseline = random_copy(trained)

    assert not any(torch.equal(p, q) for p, q in zip(trained.parameters(), baseline.parameters(), strict=True))
    norms = [m for m in baseline.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert norms and all(bool((m.weight == 1).all() and (m.bias == 0).all()) for m in norms)

    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        ratio = (baseline(x).std() / fresh(x).std()).item()
    assert 0.5 < ratio < 2.0


def _recipe_run(tmp_path, ckpt, *extra):
    out = tmp_path / "health.json"
    _load_recipe("eval_health").main(["--ckpt", str(ckpt), "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_eval_health_encoder_bundle_end_to_end(tmp_path):
    encoder = ViTEncoder(img_size=32, patch_size=8, embed_dim=16, depth=1, heads=2)
    cfg = {"encoder": "vit", "img_size": 32, "patch_size": 8, "embed_dim": 16, "depth": 1,
           "heads": 2, "use_cls_token": True}  # fmt: skip
    bundle = save_pretrained(encoder, tmp_path / "encoder", cfg, kind="encoder")
    result = _recipe_run(
        tmp_path, bundle, "--synthetic", "--num-samples", "8", "--img-size", "32", "--batch-size", "4"
    )
    assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "health_encoder"
    assert "geometry/effective_rank" in result["metrics"]
    assert "noise/cosine" in result["metrics"]
    assert "random/geometry/effective_rank" in result["metrics"]

    pt = tmp_path / "encoder.pt"
    torch.save(
        {"format": "cleanjepa.pretrain_image/v1", "config": {"encoder": cfg}, "encoder": encoder.state_dict()},
        pt,
    )
    pt_result = _recipe_run(
        tmp_path, pt, "--synthetic", "--num-samples", "8", "--img-size", "32", "--batch-size", "4"
    )
    assert pt_result["kind"] == "health_encoder"
    for key, value in result["metrics"].items():
        assert pt_result["metrics"][key] == pytest.approx(value, abs=1e-6), key


def test_eval_health_world_model_end_to_end(tmp_path):
    # build_world_model (used by load_world_model) keeps the architecture's default MLP widths.
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=2,
                           predictor_depth=1, predictor_heads=4).eval()  # fmt: skip
    args = {"arch": "jepa", "embed_dim": 32, "history_size": 2, "rep": "cls", "head": "direct",
            "pred_depth": 1, "pred_heads": 4, "img_size": 28, "patch_size": 7, "enc_depth": 2,
            "enc_heads": 4, "frameskip": 1}  # fmt: skip
    path = tmp_path / "wm.pt"
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    save_world_model(path, model, args, stats)
    result = _recipe_run(
        tmp_path, path, "--synthetic-video", "--num-samples", "4", "--frames", "4", "--img-size", "28", "--batch-size", "2"
    )
    assert result["kind"] == "health_world_model"
    assert "rollout/mse_step_1" in result["metrics"]
    assert "rollout/identity_mse_step_1" in result["metrics"]
    assert "random/rollout/mse_step_1" in result["metrics"]

    bundle = export_pretrained_bundle(
        model, tmp_path / "v2_run", args, kind="world_model", metadata={"action_stats": stats}
    )
    v2_result = _recipe_run(
        tmp_path, bundle, "--synthetic-video", "--num-samples", "4", "--frames", "4", "--img-size", "28", "--batch-size", "2"
    )
    assert v2_result["kind"] == "health_world_model"
    for key, value in result["metrics"].items():
        assert v2_result["metrics"][key] == pytest.approx(value, abs=1e-6), key
