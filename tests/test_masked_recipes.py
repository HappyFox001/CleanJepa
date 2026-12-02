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
    lr_end, wd_end, m_end = module.schedules(100, 100, args)
    assert 0.1 < lr0 < 0.5 and lr_end < 1e-6 and wd0 == pytest.approx(0.04) and wd_end == pytest.approx(0.4)
    assert m0 < m_end == pytest.approx(1.0)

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
