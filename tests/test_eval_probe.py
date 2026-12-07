"""Known-answer tests for `cleanjepa.probes` and end-to-end tests for `recipes/eval_probe.py`."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import ViTEncoder
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.probes import extract_features, knn_evaluate, linear_probe_evaluate
from cleanjepa.results import SCHEMA, load_results


def test_knn_evaluate_perfect_unit_norm_clusters_and_chunk_invariance():
    # Six orthogonal unit-norm class centers in R^12 with tiny isotropic perturbations.
    gen = torch.Generator().manual_seed(0)
    num_classes, dim = 6, 12
    centers = torch.eye(dim)[:num_classes]  # (6, 12), mutually orthogonal unit vectors

    train_feats, train_labels = [], []
    val_feats, val_labels = [], []
    for cls in range(num_classes):
        noise_tr = 0.05 * torch.randn(10, dim, generator=gen)
        noise_va = 0.05 * torch.randn(5, dim, generator=gen)
        train_feats.append(torch.nn.functional.normalize(centers[cls] + noise_tr, dim=-1))
        train_labels.append(torch.full((10,), cls, dtype=torch.long))
        val_feats.append(torch.nn.functional.normalize(centers[cls] + noise_va, dim=-1))
        val_labels.append(torch.full((5,), cls, dtype=torch.long))

    tr_x, tr_y = torch.cat(train_feats), torch.cat(train_labels)
    va_x, va_y = torch.cat(val_feats), torch.cat(val_labels)

    for chunk_size in (1, 7, 1024):
        out = knn_evaluate(tr_x, tr_y, va_x, va_y, k=5, temperature=0.07, chunk_size=chunk_size)
        assert out["top1"] == 100.0
        assert out["top5"] == 100.0

    # Cosine similarity is invariant to arbitrary positive scaling of feature norms.
    scaled = knn_evaluate(tr_x * 37.0, tr_y, va_x * 0.01, va_y, k=5, temperature=0.07)
    assert scaled == {"top1": 100.0, "top5": 100.0}


def test_knn_evaluate_matches_hand_computed_temperature_weighted_voting():
    # Query is e_0 = (1, 0). Three unit-norm training points:
    #   - class 1 at cos = 0.99
    #   - two class 0 points at cos = 0.70
    # Class 1 vote: exp(0.99 / T); class 0 vote: 2 * exp(0.70 / T).
    # Threshold where votes tie: exp(0.29 / T) = 2 => T* = 0.29 / ln(2) ~= 0.4184.
    def unit_at_cos(c: float, sign: float = 1.0) -> list[float]:
        return [c, sign * math.sqrt(1.0 - c * c)]

    train_feats = torch.tensor(
        [
            unit_at_cos(0.99, +1.0),
            unit_at_cos(0.70, +1.0),
            unit_at_cos(0.70, -1.0),
        ],
        dtype=torch.float32,
    )
    train_labels = torch.tensor([1, 0, 0], dtype=torch.long)
    val_feats = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    # Below T*: single close neighbor (class 1) outweighs two farther neighbors (class 0).
    sharp = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([1]), k=3, temperature=0.05
    )
    assert sharp["top1"] == 100.0

    # Above T*: two class-0 neighbors outweigh the single closer class-1 neighbor.
    flat = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([0]), k=3, temperature=10.0
    )
    assert flat["top1"] == 100.0
    flat_wrong = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([1]), k=3, temperature=10.0
    )
    assert flat_wrong["top1"] == 0.0

    # Hand-computed top-1 vs top-5 ranking across 6 distinct classes:
    # Query e_0 has similarities to classes 0..5 of [0.95, 0.90, 0.85, 0.80, 0.75, 0.50].
    # Ranking is strictly 0 > 1 > 2 > 3 > 4 > 5.
    sims = [0.95, 0.90, 0.85, 0.80, 0.75, 0.50]
    six_train = torch.tensor([unit_at_cos(s) for s in sims], dtype=torch.float32)
    six_labels = torch.arange(6, dtype=torch.long)
    # Three queries with ground-truth labels: 0 (rank 1), 1 (rank 2), 5 (rank 6).
    three_val = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    three_labels = torch.tensor([0, 1, 5], dtype=torch.long)
    res = knn_evaluate(six_train, six_labels, three_val, three_labels, k=6, temperature=0.07)
    assert res["top1"] == pytest.approx(100.0 / 3.0)
    assert res["top5"] == pytest.approx(200.0 / 3.0)


def test_linear_probe_evaluate_separable_deterministic_and_odd_batch():
    gen = torch.Generator().manual_seed(7)
    num_classes, dim = 6, 12
    centers = torch.eye(dim)[:num_classes] * 5.0

    train_feats, train_labels = [], []
    val_feats, val_labels = [], []
    for cls in range(num_classes):
        train_feats.append(centers[cls] + 0.1 * torch.randn(16, dim, generator=gen))
        train_labels.append(torch.full((16,), cls, dtype=torch.long))
        val_feats.append(centers[cls] + 0.1 * torch.randn(6, dim, generator=gen))
        val_labels.append(torch.full((6,), cls, dtype=torch.long))

    tr_x, tr_y = torch.cat(train_feats), torch.cat(train_labels)
    va_x, va_y = torch.cat(val_feats), torch.cat(val_labels)

    # Global RNG state must remain untouched by linear_probe_evaluate.
    torch.manual_seed(1234)
    before_state = torch.get_rng_state().clone()
    out1 = linear_probe_evaluate(
        tr_x, tr_y, va_x, va_y, num_classes=num_classes, epochs=30, lr=0.1, batch_size=32, seed=42
    )
    after_state = torch.get_rng_state().clone()
    assert torch.equal(before_state, after_state)

    out2 = linear_probe_evaluate(
        tr_x, tr_y, va_x, va_y, num_classes=num_classes, epochs=30, lr=0.1, batch_size=32, seed=42
    )
    assert out1 == out2
    assert out1["top1"] == 100.0
    assert out1["top5"] == 100.0
    assert math.isfinite(out1["val_loss"]) and out1["val_loss"] < 0.05

    # Trailing 1-sample batch (N_train % batch_size == 1) must not crash BatchNorm1d.
    odd = linear_probe_evaluate(
        tr_x[:17],
        tr_y[:17],
        va_x,
        va_y,
        num_classes=num_classes,
        epochs=5,
        lr=0.1,
        batch_size=8,
        seed=0,
    )
    assert math.isfinite(odd["val_loss"]) and 0.0 <= odd["top1"] <= 100.0


def test_extract_features_pools_eval_mode_uint8_and_bf16():
    torch.manual_seed(0)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, dropout=0.5)
    enc.train()

    imgs_u8 = torch.randint(0, 256, (10, 3, 16, 16), dtype=torch.uint8)
    labels = torch.arange(10, dtype=torch.long) % 3
    loader = DataLoader(TensorDataset(imgs_u8, labels), batch_size=4, shuffle=False)

    mean_feats, out_labels = extract_features(enc, loader, device="cpu", pool="mean", amp="none")
    # eval_mode must restore the encoder back to train mode.
    assert enc.training is True
    assert mean_feats.shape == (10, 16) and mean_feats.dtype == torch.float32
    assert torch.equal(out_labels, labels)

    # Exact numerical match against manual eval forward pass on normalized pixels.
    norm_px = gpu_normalize_pixels(imgs_u8, img_size=16)
    with torch.no_grad():
        enc.eval()
        ref_mean = enc(norm_px, return_tokens="patches").mean(dim=1)
        ref_cls = enc(norm_px, return_tokens="cls")
        ref_all = enc(norm_px, return_tokens="all")
        ref_concat = torch.cat([ref_all[:, 0], ref_all[:, 1:].mean(dim=1)], dim=-1)
        enc.train()

    assert torch.allclose(mean_feats, ref_mean, atol=1e-5)

    cls_feats, _ = extract_features(enc, loader, device="cpu", pool="cls", amp="none")
    assert torch.allclose(cls_feats, ref_cls, atol=1e-5)

    concat_feats, _ = extract_features(enc, loader, device="cpu", pool="concat", amp="none")
    assert concat_feats.shape == (10, 32)
    assert torch.allclose(concat_feats, ref_concat, atol=1e-5)

    # Mapping batches with channel-last (B, H, W, C) uint8 tensors also work identically.
    hwc_batches = [
        {"pixels": imgs_u8[i : i + 4].permute(0, 2, 3, 1), "label": labels[i : i + 4]}
        for i in range(0, 10, 4)
    ]
    hwc_feats, hwc_labels = extract_features(enc, hwc_batches, device="cpu", pool="mean")
    assert torch.allclose(hwc_feats, ref_mean, atol=1e-5)
    assert torch.equal(hwc_labels, labels)

    # CPU bf16 autocast returns FP32 features close to FP32 reference.
    bf16_feats, _ = extract_features(enc, loader, device="cpu", pool="mean", amp="bf16")
    assert bf16_feats.dtype == torch.float32
    assert torch.allclose(bf16_feats, ref_mean, atol=5e-2, rtol=5e-2)

    # ViTEncoder(use_cls_token=False) supports pool="mean" and rejects pool="cls".
    no_cls = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, use_cls_token=False
    )
    feats_no_cls, _ = extract_features(no_cls, loader, device="cpu", pool="mean")
    assert feats_no_cls.shape == (10, 16)
    with pytest.raises(ValueError, match="use_cls_token"):
        extract_features(no_cls, loader, device="cpu", pool="cls")


def test_eval_probe_recipe_synthetic_end_to_end(tmp_path):
    out_file = tmp_path / "probe_result.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_probe.py"),
        "--synthetic",
        "--synthetic-classes",
        "4",
        "--synthetic-train-samples",
        "48",
        "--synthetic-val-samples",
        "24",
        "--img-size",
        "16",
        "--patch-size",
        "8",
        "--embed-dim",
        "32",
        "--depth",
        "1",
        "--heads",
        "2",
        "--probe-epochs",
        "10",
        "--device",
        "cpu",
        "--seed",
        "0",
        "--out",
        str(out_file),
    ]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert out_file.is_file()

    loaded = load_results([out_file])
    assert len(loaded) == 1
    res = loaded[0]
    assert res["schema"] == SCHEMA
    assert res["kind"] == "eval_probe"
    assert res["data"]["source"] == "synthetic"
    assert res["data"]["num_classes"] == 4

    metrics = res["metrics"]
    for prefix in ("", "random/"):
        for key in (
            "knn_top1",
            "knn_top5",
            "linear_top1",
            "linear_top5",
            "linear_val_loss",
            "effective_rank",
            "emb_std",
            "emb_min_std",
        ):
            full_key = f"{prefix}{key}"
            assert full_key in metrics, f"missing metric {full_key}"
            assert math.isfinite(metrics[full_key])
    assert 0.0 <= metrics["knn_top1"] <= 100.0
    assert 0.0 <= metrics["random/knn_top1"] <= 100.0
    assert 0.0 <= metrics["linear_top1"] <= 100.0
    assert 0.0 <= metrics["random/linear_top1"] <= 100.0


def test_eval_probe_loads_pretrain_image_ijepa_and_hub_checkpoints(monkeypatch, tmp_path):
    eval_probe = _load_recipe("eval_probe")
    device = torch.device("cpu")

    # 1. pretrain_image.py checkpoint with distinct online encoder vs EMA target weights.
    torch.manual_seed(1)
    online_enc = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=24, depth=1, heads=2, use_cls_token=False
    )
    torch.manual_seed(2)
    target_enc = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=24, depth=1, heads=2, use_cls_token=False
    )
    pretrain_ckpt = tmp_path / "pretrain_epoch_01.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_image/v1",
            "config": {
                "encoder": {
                    "name": "vit",
                    "img_size": 16,
                    "patch_size": 8,
                    "embed_dim": 24,
                    "depth": 1,
                    "heads": 2,
                }
            },
            "encoder": online_enc.state_dict(),
            "target": target_enc.state_dict(),
        },
        pretrain_ckpt,
    )

    auto_enc, _ = eval_probe.load_encoder_checkpoint(str(pretrain_ckpt), device, which="auto")
    assert all(
        torch.equal(auto_enc.state_dict()[k], target_enc.state_dict()[k])
        for k in target_enc.state_dict()
    )
    enc_only, _ = eval_probe.load_encoder_checkpoint(str(pretrain_ckpt), device, which="encoder")
    assert all(
        torch.equal(enc_only.state_dict()[k], online_enc.state_dict()[k])
        for k in online_enc.state_dict()
    )

    # End-to-end eval_probe.main on that checkpoint with --synthetic.
    out_json = tmp_path / "pretrain_probe.json"
    eval_probe.main(
        [
            "--ckpt",
            str(pretrain_ckpt),
            "--synthetic",
            "--synthetic-train-samples",
            "32",
            "--synthetic-val-samples",
            "16",
            "--probe-epochs",
            "5",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    parsed = json.loads(out_json.read_text())
    assert parsed["schema"] == SCHEMA
    assert "knn_top1" in parsed["metrics"] and "random/knn_top1" in parsed["metrics"]

    # 2. train_ijepa.py checkpoint (flat args dict, no CLS token).
    ijepa_ckpt = tmp_path / "ijepa_epoch_01.pt"
    torch.save(
        {
            "encoder": online_enc.state_dict(),
            "target": target_enc.state_dict(),
            "args": {
                "img_size": 16,
                "patch_size": 8,
                "embed_dim": 24,
                "depth": 1,
                "heads": 2,
            },
        },
        ijepa_ckpt,
    )
    loaded_ijepa, _ = eval_probe.load_encoder_checkpoint(str(ijepa_ckpt), device)
    assert loaded_ijepa.use_cls_token is False
    assert all(
        torch.equal(loaded_ijepa.state_dict()[k], target_enc.state_dict()[k])
        for k in target_enc.state_dict()
    )

    # 3. cleanjepa/v2 directory via cleanjepa.hub.from_pretrained contract:
    #    both single-encoder bundle and kind="jepa" ModuleDict bundle with nested bundle["config"].
    bundle_dir = tmp_path / "v2_bundle"
    bundle_dir.mkdir()
    jepa_bundle_dir = tmp_path / "v2_jepa_bundle"
    jepa_bundle_dir.mkdir()
    calls: list[tuple[str, torch.device, bool]] = []
    enc_spec = {
        "name": "vit",
        "img_size": 16,
        "patch_size": 8,
        "embed_dim": 24,
        "depth": 1,
        "heads": 2,
        "extra": {"use_cls_token": False},
    }

    def fake_from_pretrained(
        source, *, device="cpu", revision=None, strict=True, return_config=False
    ):
        calls.append((source, torch.device(device), return_config))
        if source == str(jepa_bundle_dir):
            bundle = {
                "format": "cleanjepa/v2",
                "kind": "jepa",
                "config": {"encoder": enc_spec, "predictor": {"name": "masked"}},
            }
            mod = torch.nn.ModuleDict({"encoder": online_enc, "target_encoder": target_enc})
            return (mod, bundle) if return_config else mod
        bundle = {
            "format": "cleanjepa/v2",
            "kind": "encoder",
            "config": enc_spec,
        }
        return (target_enc, bundle) if return_config else target_enc

    fake_hub = types.ModuleType("cleanjepa.hub")
    fake_hub.from_pretrained = fake_from_pretrained
    monkeypatch.setitem(sys.modules, "cleanjepa.hub", fake_hub)

    loaded_v2, cfg_v2 = eval_probe.load_encoder_checkpoint(str(bundle_dir), device)
    assert calls[-1] == (str(bundle_dir), device, True)
    assert loaded_v2 is target_enc
    assert cfg_v2["embed_dim"] == 24 and cfg_v2["use_cls_token"] is False

    # kind="jepa" ModuleDict: auto & target prefer target_encoder, encoder selects online encoder.
    jepa_auto, jepa_cfg = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="auto"
    )
    assert jepa_auto is target_enc
    assert jepa_cfg["embed_dim"] == 24 and jepa_cfg["use_cls_token"] is False

    jepa_target, _ = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="target"
    )
    assert jepa_target is target_enc

    jepa_online, _ = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="encoder"
    )
    assert jepa_online is online_enc

    # make_random_baseline_encoder rebuilds a matching architecture from unwrapped v2 config.
    rand_enc = eval_probe.make_random_baseline_encoder(jepa_auto, jepa_cfg, device, seed=99)
    assert isinstance(rand_enc, ViTEncoder)
    assert rand_enc.embed_dim == 24 and rand_enc.use_cls_token is False


def test_eval_probe_dispatches_to_build_image_dataset(monkeypatch, tmp_path):
    eval_probe = _load_recipe("eval_probe")
    seen_cfgs: list[dict[str, object]] = []

    def fake_build_image_dataset(cfg):
        seen_cfgs.append(dict(cfg))
        seed = 0 if cfg["split"] == "train" else 100
        return eval_probe.SyntheticClusterDataset(
            num_samples=24, img_size=int(cfg["img_size"]), num_classes=3, seed=seed
        )

    fake_vision = types.ModuleType("cleanjepa.data.vision")
    fake_vision.build_image_dataset = fake_build_image_dataset
    monkeypatch.setitem(sys.modules, "cleanjepa.data.vision", fake_vision)

    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    ckpt = tmp_path / "ckpt.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_image/v1",
            "config": {
                "encoder": {
                    "name": "vit",
                    "img_size": 16,
                    "patch_size": 8,
                    "embed_dim": 16,
                    "depth": 1,
                    "heads": 2,
                    "extra": {"use_cls_token": True},
                }
            },
            "encoder": enc.state_dict(),
        },
        ckpt,
    )
    out_json = tmp_path / "imagefolder_probe.json"
    eval_probe.main(
        [
            "--ckpt",
            str(ckpt),
            "--data",
            str(tmp_path / "dataset"),
            "--data-source",
            "imagefolder",
            "--probe-epochs",
            "5",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    assert len(seen_cfgs) == 2
    assert seen_cfgs[0] == {
        "source": "imagefolder",
        "path": str(tmp_path / "dataset"),
        "split": "train",
        "img_size": 16,
    }
    assert seen_cfgs[1] == {
        "source": "imagefolder",
        "path": str(tmp_path / "dataset"),
        "split": "val",
        "img_size": 16,
    }
    res = json.loads(out_json.read_text())
    assert res["schema"] == SCHEMA and res["data"]["num_classes"] == 3
