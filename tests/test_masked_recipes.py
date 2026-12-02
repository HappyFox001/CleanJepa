"""recipes/train_ijepa.py and recipes/train_vjepa.py."""

import sys
import types

import pytest
import torch
from helpers import _load_recipe

from cleanjepa import make_adamw


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_reject_oversized_batches(monkeypatch, recipe):
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", "--batch-size", "5000"])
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

    tiny = ["--embed-dim", "32", "--heads", "4", "--depth", "1", "--pred-depth", "1", "--batch-size", "8"]
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    name = "ijepa" if recipe == "train_ijepa" else "vjepa"

    def run(*extra):
        monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *tiny, "--epochs", "2", *extra])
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
def test_masked_recipes_train_online_networks_but_not_the_ema_target(monkeypatch, recipe):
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
    tiny = ["--embed-dim", "32", "--heads", "4", "--depth", "1", "--pred-depth", "1", "--batch-size", "8"]
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *tiny, "--epochs", "1"])
    with pytest.raises(_StopTraining):
        module.main()
    (online_has_grad, target_grads), = checked
    assert all(online_has_grad) and all(g is None for g in target_grads)


@pytest.mark.parametrize("recipe", ["train_ijepa", "train_vjepa"])
def test_masked_recipes_refuse_checkpoints_without_protocol(monkeypatch, tmp_path, recipe):
    # Checkpoints saved before the official mask sampling and schedules have no `protocol` arg;
    # resuming them must fail instead of switching masks and schedules mid-run.
    tiny = ["--embed-dim", "32", "--heads", "4", "--depth", "1", "--pred-depth", "1", "--batch-size", "8"]
    if recipe == "train_vjepa":
        tiny += ["--num-frames", "4", "--img-size", "28", "--patch-size", "7"]
    name = "ijepa" if recipe == "train_ijepa" else "vjepa"
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *tiny, "--epochs", "1", "--save-dir", str(tmp_path)])
    _load_recipe(recipe).main()
    path = tmp_path / f"{name}_epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["protocol"] == "official-v1"
    del ckpt["args"]["protocol"]
    torch.save(ckpt, path)
    monkeypatch.setattr(sys, "argv", [f"{recipe}.py", *tiny, "--epochs", "1", "--resume", str(path)])  # Only the protocol differs.
    with pytest.raises(SystemExit, match="protocol mismatch"):
        _load_recipe(recipe).main()
