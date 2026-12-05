"""recipes/train_ijepa.py, recipes/train_vjepa.py, and recipes/train_vjepa2_ac.py."""

import json
import math
import sys
import types

import pytest
import torch
from helpers import _load_recipe, _toy_args, _toy_data

from cleanjepa import make_adamw

# No DataLoader workers: starting them (by spawn on macOS and Windows) would take most of each test.
TINY_MASKED_ARGS = [
    "--embed-dim", "32", "--heads", "4", "--depth", "1", "--pred-depth", "1", "--batch-size", "8", "--num-workers", "0",
]  # fmt: skip


def _masked_data(directory, recipe):
    """Toy-world data for the I-JEPA (frames) and V-JEPA (clips, one environment step apart) recipes."""
    data = ["--data", _toy_data(directory, episodes=64, steps=8)]  # 8 frames: V-JEPA's default clip.
    return data if recipe == "train_ijepa" else [*data, "--frameskip", "1"]


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_reject_oversized_batches(monkeypatch, tmp_path, recipe):
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *_masked_data(tmp_path, recipe), "--batch-size", "5000"])
    with pytest.raises(SystemExit, match="larger than the dataset"):
        _load_recipe(recipe).main()


def test_ijepa_masks_follow_official_layout():
    ijepa = _load_recipe("train_ijepa")
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        ctx, tgt = ijepa.sample_masks(8, 14, gen)
        assert tgt.shape[1] % 4 == 0 and ctx.shape[1] >= 10
        block = tgt.shape[1] // 4
        assert 0.1 * 196 <= block <= 0.25 * 196  # 15-20% of the patches, up to rounding.
        for c, t in zip(ctx, tgt, strict=True):
            assert not set(c.tolist()) & set(t.tolist())  # The context never sees a target patch.


def test_ijepa_block_sizes_match_official():
    # (target, context) sizes from the official MaskCollator._sample_block_size on a 14 x 14 grid,
    # with a torch.Generator seeded 0..7 (facebookresearch/ijepa at commit 52c1ae9).
    official = [(6, 6), (7, 5), (7, 5), (5, 6), (6, 5), (7, 5), (6, 5), (6, 5)]
    ijepa = _load_recipe("train_ijepa")
    for seed, size in enumerate(official):
        gen = torch.Generator().manual_seed(seed)
        assert ijepa.block_size(14, (0.15, 0.2), (0.75, 1.5), gen) == size
        assert ijepa.block_size(14, (0.85, 1.0), (1.0, 1.0), gen) == (13, 13)


def test_vjepa_block_sizes_match_official():
    # Spatial sizes from the official _MaskGenerator._sample_block_size on a 14 x 14 grid, with a
    # torch.Generator seeded 0..7 (facebookresearch/jepa at commit 51c59d5).
    official = {
        0.15: [(5, 6), (6, 5), (6, 5), (5, 5), (5, 6), (6, 5), (7, 4), (6, 5)],
        0.7: [(11, 13), (12, 11), (13, 11), (11, 12), (11, 13), (14, 10), (14, 10), (13, 10)],
    }
    vjepa = _load_recipe("train_vjepa")
    for scale, sizes in official.items():
        for seed, size in enumerate(sizes):
            assert vjepa.block_size(14, 14, scale, torch.Generator().manual_seed(seed)) == size


@pytest.mark.parametrize(
    "recipe,lr,official",
    [
        # (lr, weight decay, momentum) at updates 0, 1, 48, 185, 369 of 370 (37 iterations x 10
        # epochs, warmup 40 / 300 of them), from the official WarmupCosineSchedule, CosineWDSchedule
        # and momentum generator stepped as in the official training loops.
        ("train_ijepa", 1e-3, [
            (0.0002163265, 0.0400064884, 0.996), (0.0002326531, 0.040025953, 0.9960108108),
            (0.001, 0.0553552656, 0.9965189189), (0.0006143709, 0.221528324, 0.998), (1e-06, 0.4, 0.9999891892),
        ]),
        ("train_vjepa", 6.25e-4, [
            (0.0002086735, 0.0400041616, 0.998), (0.0002173469, 0.0400166461, 0.9980043243),
            (0.000625, 0.0498998526, 0.9982075676), (0.0004703682, 0.1657756859, 0.9988),
            (7.43335e-05, 0.3659102989, 0.9995956757),
        ]),
    ],
)  # fmt: skip
def test_masked_recipe_schedules_match_official(recipe, lr, official):
    module = _load_recipe(recipe)
    args = types.SimpleNamespace(lr=lr, warmup_frac=40 / 300)
    for step, expected in zip((0, 1, 48, 185, 369), official, strict=True):
        assert module.schedules(step, 370, args) == pytest.approx(expected, rel=0, abs=1e-10)  # 10 decimals.


def test_vjepa_masks_are_spatiotemporal_tubes():
    vjepa = _load_recipe("train_vjepa")
    gen = torch.Generator().manual_seed(0)
    for blocks, scale in vjepa.MASK_GROUPS:
        ctx, tgt = vjepa.sample_group_masks(4, 2, 8, 8, blocks, scale, gen)
        for c, t in zip(ctx, tgt, strict=True):
            assert not set(c.tolist()) & set(t.tolist()) and len(c) > 0
        full_ctx, full_tgt = vjepa.sample_group_masks(1, 2, 8, 8, blocks, scale, torch.Generator().manual_seed(1))
        # Untrimmed single-sample masks: every target position appears at both time steps.
        spatial = full_tgt[0] % 64
        assert (spatial[: len(spatial) // 2] == spatial[len(spatial) // 2 :]).all()


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_schedules_and_exact_resume(monkeypatch, tmp_path, recipe):
    module = _load_recipe(recipe)
    args = types.SimpleNamespace(lr=1.0, warmup_frac=0.25)
    lr0, wd0, m0 = module.schedules(0, 100, args)
    lr_end, wd_end, m_end = module.schedules(99, 100, args)
    assert 0.1 < lr0 < 0.5 and lr_end < 0.2 and wd0 == pytest.approx(0.04, abs=1e-4) and wd_end > 0.35
    assert m0 < m_end <= 1.0

    tiny = list(TINY_MASKED_ARGS)
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    name = "ijepa" if recipe == "train_ijepa" else "vjepa"

    data = _masked_data(tmp_path, recipe)

    def run(*extra):
        monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *data, *tiny, "--epochs", "2", *extra])
        _load_recipe(recipe).main()

    run("--save-dir", str(tmp_path / "full"))
    run("--save-dir", str(tmp_path / "resumed"), "--resume", str(tmp_path / "full" / f"{name}_epoch_01.pt"))
    full, resumed = (torch.load(tmp_path / d / f"{name}_epoch_02.pt", map_location="cpu") for d in ("full", "resumed"))
    for part in ("encoder", "target", "predictor"):
        assert all(torch.equal(full[part][k], resumed[part][k]) for k in full[part])
    with pytest.raises(SystemExit, match="mismatch"):
        run("--lr", "0.5", "--resume", str(tmp_path / "full" / f"{name}_epoch_01.pt"))


class _StopTraining(Exception):
    pass


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_train_online_networks_but_not_the_ema_target(monkeypatch, tmp_path, recipe):
    module = _load_recipe(recipe)
    made, checked = {}, []

    class RecordedEMA(module.EMAEncoder):
        def __init__(self, online):
            super().__init__(online)
            made["online"], made["ema"] = online, self

    class RecordedPredictor(module.MaskedPredictor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made["predictor"] = self

    def recorded_adamw(groups, **kwargs):
        optimizer = make_adamw(groups, **kwargs)

        def before_first_step(opt, *_):
            stepped = {id(p) for group in opt.param_groups for p in group["params"]}
            online = [*made["online"].parameters(), *made["predictor"].parameters()]
            target = list(made["ema"].target.parameters())
            # The optimizer holds exactly the online encoder and the predictor, never the target.
            assert stepped == {id(p) for p in online} and not stepped & {id(p) for p in target}
            # One backward reaches every online parameter (no gate starts at zero here) and no target one.
            checked.append(([p.grad is not None and bool(p.grad.any()) for p in online], [p.grad for p in target]))
            raise _StopTraining

        optimizer.register_step_pre_hook(before_first_step)
        return optimizer

    monkeypatch.setattr(module, "EMAEncoder", RecordedEMA)
    monkeypatch.setattr(module, "MaskedPredictor", RecordedPredictor)
    monkeypatch.setattr(module, "make_adamw", recorded_adamw)
    tiny = list(TINY_MASKED_ARGS)
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *_masked_data(tmp_path, recipe), *tiny, "--epochs", "1"])
    with pytest.raises(_StopTraining):
        module.main()
    (online_has_grad, target_grads), = checked
    assert all(online_has_grad) and all(g is None for g in target_grads)
    token = made["predictor"].mask_token
    assert token.shape == ((2, 1, 32) if recipe == "train_vjepa" else (1, 1, 32))
    if recipe == "train_vjepa":
        assert not token.any()


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_refuse_checkpoints_without_protocol(monkeypatch, tmp_path, recipe):
    # Checkpoints saved before the official mask sampling and schedules have no `protocol` arg, and
    # V-JEPA official-v1 checkpoints share one mask token between the groups; resuming either must
    # fail instead of switching masks, schedules or mask tokens mid-run.
    tiny = list(TINY_MASKED_ARGS)
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    name = "ijepa" if recipe == "train_ijepa" else "vjepa"
    data = _masked_data(tmp_path, recipe)
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *data, *tiny, "--epochs", "1", "--save-dir", str(tmp_path)])
    _load_recipe(recipe).main()
    path = tmp_path / f"{name}_epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["protocol"] == ("official-v1" if recipe == "train_ijepa" else "official-v2")
    older = [None] if recipe == "train_ijepa" else [None, "official-v1"]
    for protocol in older:  # Only the protocol differs from this run's args.
        if protocol is None:
            ckpt["args"].pop("protocol", None)
        else:
            ckpt["args"]["protocol"] = protocol
        torch.save(ckpt, path)
        monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *data, *tiny, "--epochs", "1", "--resume", str(path)])
        with pytest.raises(SystemExit, match="protocol mismatch"):
            _load_recipe(recipe).main()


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


def test_vjepa2_ac_recipe_loads_a_train_vjepa_encoder(monkeypatch, tmp_path):
    vjepa_args = ["--epochs", "1", "--batch-size", "8", "--num-frames", "4", "--img-size", "16", "--patch-size", "4",
                  "--embed-dim", "16", "--heads", "2", "--depth", "1", "--pred-depth", "1", "--num-workers", "0",
                  "--save-dir", str(tmp_path / "vjepa")]  # fmt: skip
    data = _toy_args(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_vjepa.py", *data, *vjepa_args])
    _load_recipe("train_vjepa").main()
    enc_ckpt = tmp_path / "vjepa" / "vjepa_epoch_01.pt"

    ac = _load_recipe("train_vjepa2_ac")
    ac.main([*data, *TINY_AC_ARGS, "--epochs", "1", "--encoder-ckpt", str(enc_ckpt), "--save-dir", str(tmp_path / "ac")])
    saved = torch.load(tmp_path / "ac" / "epoch_01.pt", map_location="cpu")
    target = torch.load(enc_ckpt, map_location="cpu")["target"]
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
