"""recipes/eval_latents.py: state recovery from a frozen encoder with DSReg and SplitJEPA."""

import json

import pytest
import torch
from helpers import _load_recipe

from cleanjepa.checkpoint import build_world_model, save_world_model
from cleanjepa.hub import load_world_model_for_eval
from cleanjepa.worlds.grid9 import AGENT_RGB, BLOCK_RGB, DISTRACTOR_RGB

TOY_CFG = {
    "img_size": 16, "patch_size": 4, "embed_dim": 32, "enc_depth": 1, "enc_heads": 2, "history_size": 1,
    "rep": "cls", "head": "direct", "pred_depth": 1, "pred_heads": 2, "frameskip": 1,
}  # fmt: skip

FAST = ["--num-fit", "128", "--num-pairs", "128", "--num-test", "256", "--k", "16", "--steps", "20", "--restarts", "2", "--device", "cpu"]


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
    assert result["data"] == {"world": "cleanjepa.toy", "size": 16, "num_latents": 2, "latents": ["x", "y"]}
    m = result["metrics"]
    blocks = ("global_r2", "invariant_r2", "variant_r2", "a12_fro", "a21_fro", "block_purity")
    assert set(m) == {"lejepa/mcc", "dsreg/mcc", "state_r2", "state_r2_kept", "dsreg/criterion_before",
                      "dsreg/criterion_after", *(f"{p}/{k}" for p in ("lejepa", "splitjepa") for k in blocks)}  # fmt: skip
    assert 0.0 <= m["splitjepa/block_purity"] <= 1.0
    assert all(0.0 <= m[k] <= 1.0 for k in ("lejepa/mcc", "dsreg/mcc"))
    assert m["dsreg/criterion_after"] <= m["dsreg/criterion_before"]
    rotation = torch.tensor(result["rotation"])
    assert rotation.shape == (2, 2)
    assert torch.allclose(rotation @ rotation.T, torch.eye(2), atol=1e-5)
    block = torch.tensor(result["block_rotation"])
    assert torch.allclose(block @ block.T, torch.eye(2), atol=1e-5)
    assert result["config"]["invariant"] == "x"


def test_eval_latents_v2_bundle_matches_pt(tmp_path):
    from cleanjepa.training import export_pretrained_bundle

    pt = _toy_checkpoint(tmp_path)
    model, cfg, stats = load_world_model_for_eval(pt)
    bundle = export_pretrained_bundle(
        model, tmp_path / "run", cfg, kind="world_model", metadata={"action_stats": stats}
    )
    recipe, outputs = _load_recipe("eval_latents"), []
    for name, ckpt in (("pt", pt), ("v2", bundle)):
        out = tmp_path / f"{name}.json"
        recipe.main(["--ckpt", str(ckpt), *FAST, "--out", str(out)])
        outputs.append(json.loads(out.read_text()))

    a, b = outputs
    assert a["metrics"].keys() == b["metrics"].keys()
    for key, value in a["metrics"].items():
        assert value == pytest.approx(b["metrics"][key], abs=1e-6), key
    for key in ("rotation", "block_rotation"):
        torch.testing.assert_close(torch.tensor(a[key]), torch.tensor(b[key]), atol=1e-6, rtol=0)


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


def test_eval_latents_pairs_share_the_invariant_axis():
    recipe = _load_recipe("eval_latents")
    for axis, reduce in (("x", -2), ("y", -1)):
        frames_a, frames_b = recipe.sample_pairs("toy", 64, 16, axis, torch.Generator().manual_seed(0))
        # The lit columns (x shared: reduce over rows) or lit rows (y shared: reduce over columns)
        # of the square agree within every pair, while the other axis is redrawn.
        lit_a, lit_b = frames_a[:, 0].amax(dim=reduce), frames_b[:, 0].amax(dim=reduce)
        other_a, other_b = frames_a[:, 0].amax(dim=-3 - reduce), frames_b[:, 0].amax(dim=-3 - reduce)
        assert torch.equal(lit_a, lit_b)
        assert not torch.equal(other_a, other_b)


def test_eval_latents_splitjepa_does_not_depend_on_dsreg_settings(tmp_path):
    # The rotation starts have their own generator, so the matched pairs (and the block rotation)
    # are the same whatever the number of DSReg restarts.
    ckpt, rotations = _toy_checkpoint(tmp_path), []
    for restarts in ("1", "3"):
        out = tmp_path / f"latents_{restarts}.json"
        _load_recipe("eval_latents").main(["--ckpt", ckpt, *FAST, "--restarts", restarts, "--out", str(out)])
        rotations.append(json.loads(out.read_text())["block_rotation"])
    assert rotations[0] == rotations[1]


def _grid9_checkpoint(tmp_path):
    torch.manual_seed(0)
    cfg = {**TOY_CFG, "img_size": 24, "patch_size": 8}
    path = tmp_path / "grid9.pt"
    save_world_model(path, build_world_model(cfg, action_dim=2), cfg, {"mean": torch.zeros(2), "std": torch.ones(2)})
    return str(path)


def _agent_mask(frames):
    """(n, 3, 72, 72) uint8 -> (n, 72, 72) bool pixels of the agent's colour."""
    return (frames == torch.tensor(AGENT_RGB, dtype=torch.uint8)[:, None, None]).all(dim=1)


@pytest.mark.parametrize(("level", "latents"), [
    ("l0", 2), ("l2", 4), ("l3", 4),
])  # fmt: skip
def test_eval_latents_grid9_writes_a_result(tmp_path, level, latents):
    out = tmp_path / "latents.json"
    _load_recipe("eval_latents").main(["--env", f"grid9-{level}", "--ckpt", _grid9_checkpoint(tmp_path), *FAST, "--out", str(out)])

    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "latents_grid9"
    assert result["data"]["world"] == f"cleanjepa.grid9.{level}"
    assert result["data"]["size"] == 72 and result["data"]["num_latents"] == latents
    assert result["config"]["dims"] == latents
    assert result["config"]["invariant"] == ("agent" if level == "l2" else "row")
    m = result["metrics"]
    assert 0.0 <= m["splitjepa/block_purity"] <= 1.0 and 0.0 <= m["dsreg/mcc"] <= 1.0
    rotation = torch.tensor(result["rotation"])
    assert rotation.shape == (latents, latents)
    assert torch.allclose(rotation @ rotation.T, torch.eye(latents), atol=1e-5)


def test_eval_latents_grid9_invariant_choices():
    recipe = _load_recipe("eval_latents")
    assert recipe.parse_args(["--ckpt", "x.pt", "--env", "grid9-l1"]).invariant == "row"
    assert recipe.parse_args(["--ckpt", "x.pt", "--env", "grid9-l2"]).invariant == "agent"
    assert recipe.invariant_latents("grid9-l3", "col") == [1, 3]
    assert recipe.invariant_latents("grid9-l2", "agent") == [0, 1]
    for env, invariant in (("grid9-l2", "row"), ("grid9-l0", "agent"), ("toy", "row")):
        with pytest.raises(SystemExit):
            recipe.parse_args(["--ckpt", "x.pt", "--env", env, "--invariant", invariant])


def test_eval_latents_grid9_l2_pairs_share_the_agent_and_redraw_the_distractors():
    recipe = _load_recipe("eval_latents")
    a, b = recipe.grid9_pairs("l2", 64, "agent", torch.Generator().manual_seed(0))
    frames_a, frames_b = a.render(), b.render()
    # The agent's disc covers the same pixels in both frames of every pair...
    assert _agent_mask(frames_a).flatten(1).any(dim=1).all()
    assert torch.equal(_agent_mask(frames_a), _agent_mask(frames_b))
    # ...while the red square and the background offsets differ in every pair.
    red = torch.tensor(DISTRACTOR_RGB, dtype=torch.uint8)[:, None, None]
    square_a, square_b = (frames_a == red).all(dim=1), (frames_b == red).all(dim=1)
    assert (square_a != square_b).flatten(1).any(dim=1).all()
    background = ~(_agent_mask(frames_a) | square_a | square_b)[:, None]
    assert ((frames_a != frames_b) & background).flatten(1).any(dim=1).all()


@pytest.mark.parametrize(("level", "invariant"), [("l1", "row"), ("l1", "col"), ("l3", "row"), ("l3", "col")])
def test_eval_latents_grid9_pairs_share_the_invariant_axis(level, invariant):
    recipe = _load_recipe("eval_latents")
    a, b = recipe.grid9_pairs(level, 256, invariant, torch.Generator().manual_seed(0))
    ax = ("row", "col").index(invariant)
    assert torch.equal(a.agent[:, ax], b.agent[:, ax])
    assert not torch.equal(a.agent[:, 1 - ax], b.agent[:, 1 - ax])
    assert not b.walls[b.agent[:, 0], b.agent[:, 1]].any()
    if level == "l3":
        assert torch.equal(a.block[:, ax], b.block[:, ax])
        assert not (b.agent == b.block).all(dim=1).any()
        assert ((b.block >= 1) & (b.block <= 7)).all()


def test_eval_latents_grid9_l3_states_render_the_block_at_the_sampled_cell():
    recipe = _load_recipe("eval_latents")
    z, frames, x = recipe.sample_world("grid9-l3", 64, 16, torch.Generator().manual_seed(0))
    assert z.shape == (64, 4) and x.shape == (64, 3 * 72 * 72)
    green = (frames == torch.tensor(BLOCK_RGB, dtype=torch.uint8)[:, None, None]).all(dim=1)  # (n, 72, 72)
    for i in range(64):
        row, col = z[i, 2:].long().tolist()
        expected = torch.zeros(72, 72, dtype=torch.bool)
        expected[8 * row + 1 : 8 * row + 7, 8 * col + 1 : 8 * col + 7] = True  # Inset by one pixel.
        assert torch.equal(green[i], expected)
        # The agent is drawn in its own sampled cell.
        ys, xs = _agent_mask(frames[i : i + 1])[0].nonzero().unbind(1)
        assert (ys // 8 == z[i, 0]).all() and (xs // 8 == z[i, 1]).all()


def _recording(monkeypatch, recipe):
    """Record what eval_latents.py encodes and samples, so tests can recompute its metrics."""
    record = {"encode": [], "world": []}
    encode, sample_world = recipe.encode, recipe.sample_world

    def encode_and_record(*args, **kwargs):
        record["encode"].append(encode(*args, **kwargs))
        return record["encode"][-1]

    def sample_and_record(*args, **kwargs):
        record["world"].append(sample_world(*args, **kwargs))
        return record["world"][-1]

    monkeypatch.setattr(recipe, "encode", encode_and_record)
    monkeypatch.setattr(recipe, "sample_world", sample_and_record)
    return record


def test_eval_latents_scores_a_trained_dsreg_head(monkeypatch, tmp_path):
    from cleanjepa import latent_mcc

    torch.manual_seed(0)
    dsreg = {"dsreg": True, "dsreg_k": 8, "dsreg_ridge": 1e-3, "dsreg_anchors": 0, "dsreg_momentum": 0.99}
    cfg = {**TOY_CFG, **dsreg}
    model = build_world_model(cfg, action_dim=2)
    # A head with nontrivial whitening and rotation, as training would leave it.
    model.dsreg_head.update_whitening(torch.randn(256, 32) * torch.linspace(0.5, 2.0, 32) + 1.0)
    with torch.no_grad():
        model.dsreg_head.start.copy_(torch.linalg.qr(torch.randn(32, 32))[0])
    path = tmp_path / "dsreg.pt"
    save_world_model(path, model, cfg, {"mean": torch.zeros(2), "std": torch.ones(2)})

    recipe = _load_recipe("eval_latents")
    record = _recording(monkeypatch, recipe)
    out = tmp_path / "latents.json"
    recipe.main(["--ckpt", str(path), *FAST, "--out", str(out)])
    result = json.loads(out.read_text())
    head = model.dsreg_head
    z_test, h_test = record["world"][1][0], record["encode"][1]
    with torch.no_grad():
        expected = latent_mcc(z_test, head.whiten(h_test) @ head.rotation().T)
    assert result["metrics"]["dsreg_trained/mcc"] == pytest.approx(expected, abs=1e-6)
    assert result["config"]["model"]["dsreg"] is True


def test_eval_latents_scores_trained_splitjepa_heads_on_their_training_axis(monkeypatch, tmp_path):
    from cleanjepa import block_recovery

    split = {"splitjepa": True, "split_invariant": 12, "split_pair_axis": 1}
    recipe = _load_recipe("eval_latents")
    record = _recording(monkeypatch, recipe)
    out = tmp_path / "latents.json"
    recipe.main(["--ckpt", _toy_checkpoint(tmp_path, **split), *FAST, "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["config"]["invariant"] == "y" and result["config"]["model"]["split_invariant"] == 12
    (z_fit, *_), (z_test, *_) = record["world"][:2]
    h_fit, h_test = record["encode"][:2]
    order = [1, 0]  # Training matched the row (y), so y is the invariant latent.
    expected = block_recovery(z_fit[:, order], h_fit, z_test[:, order], h_test, num_invariant=1, h_invariant=12)
    for key, value in expected.items():
        assert result["metrics"][f"splitjepa_trained/{key}"] == pytest.approx(value, abs=1e-6), key
