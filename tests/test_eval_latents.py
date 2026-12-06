"""recipes/eval_latents.py: state recovery from a frozen encoder, before and after DSReg."""

import json

import pytest
import torch
from helpers import _load_recipe

from cleanjepa.checkpoint import build_world_model, save_world_model

TOY_CFG = {
    "img_size": 16, "patch_size": 4, "embed_dim": 32, "enc_depth": 1, "enc_heads": 2, "history_size": 1,
    "rep": "cls", "head": "direct", "pred_depth": 1, "pred_heads": 2, "frameskip": 1,
}  # fmt: skip

FAST = ["--num-fit", "128", "--num-test", "256", "--k", "16", "--steps", "20", "--restarts", "2", "--device", "cpu"]


def _toy_checkpoint(tmp_path, **overrides):
    torch.manual_seed(0)
    cfg = {**TOY_CFG, **overrides}
    path = tmp_path / "toy.pt"
    save_world_model(path, build_world_model(cfg, action_dim=2), cfg, {"mean": torch.zeros(2), "std": torch.ones(2)})
    return str(path)


@pytest.mark.parametrize("rep", ["cls", "patches"])
def test_eval_latents_writes_a_result(tmp_path, rep):
    out = tmp_path / "latents.json"
    _load_recipe("eval_latents").main(["--ckpt", _toy_checkpoint(tmp_path, rep=rep), *FAST, "--out", str(out)])

    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "latents_toy"
    assert result["config"]["dims"] == 2 and result["config"]["model"]["rep"] == rep
    assert result["data"] == {"world": "cleanjepa.toy", "size": 16, "num_latents": 2}
    m = result["metrics"]
    assert set(m) == {"lejepa/mcc", "dsreg/mcc", "state_r2", "state_r2_kept", "dsreg/criterion_before",
                      "dsreg/criterion_after"}  # fmt: skip
    assert all(0.0 <= m[k] <= 1.0 for k in ("lejepa/mcc", "dsreg/mcc"))
    assert m["dsreg/criterion_after"] <= m["dsreg/criterion_before"]
    rotation = torch.tensor(result["rotation"])
    assert rotation.shape == (2, 2)
    assert torch.allclose(rotation @ rotation.T, torch.eye(2), atol=1e-5)


def test_eval_latents_keeps_every_direction_with_dims_zero(tmp_path):
    out = tmp_path / "latents.json"
    _load_recipe("eval_latents").main(["--ckpt", _toy_checkpoint(tmp_path), *FAST, "--dims", "0", "--out", str(out)])
    result = json.loads(out.read_text())
    assert torch.tensor(result["rotation"]).shape == (32, 32)
    # All 32 whitened directions span the full representation, so they predict the state as well
    # (up to float32 rounding of an ill-conditioned whitening of a random encoder).
    assert result["metrics"]["state_r2_kept"] == pytest.approx(result["metrics"]["state_r2"], abs=1e-3)


def test_eval_latents_rejects_too_many_dims(tmp_path):
    with pytest.raises(SystemExit, match="exceeds the representation's 32 dimensions"):
        _load_recipe("eval_latents").main(["--ckpt", _toy_checkpoint(tmp_path), *FAST, "--dims", "33"])


def test_eval_latents_rejects_invalid_fit_settings(tmp_path):
    for flag, value in (("--k", "0"), ("--restarts", "0"), ("--steps", "-1")):
        with pytest.raises(SystemExit):
            _load_recipe("eval_latents").parse_args(["--ckpt", "x.pt", flag, value])
