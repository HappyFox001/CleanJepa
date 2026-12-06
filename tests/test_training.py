"""cleanjepa.training: resume checks, run directories, seeding, the LR schedule, and AMP modes."""

import json
import math

import pytest
import torch

from cleanjepa.training import (
    NOT_RECORDED,
    append_jsonl,
    prepare_save_dir,
    prune_epoch_checkpoints,
    resolve_amp,
    resume_mismatches,
    seed_epoch,
    warmup_cosine,
)


def test_resume_mismatches_free_legacy_and_scoped_keys():
    saved = {"lr": 1e-3, "epochs": 2, "save_dir": "a", "rdm_p": 1.0, "reg": "sigreg"}
    current = {"lr": 1e-3, "epochs": 3, "save_dir": "b", "rdm_p": 2.0, "quad": "trapezoid", "new": 1, "reg": "sigreg"}
    found = resume_mismatches(
        saved, current, free={"save_dir"}, legacy={"quad": "hermite"}, scoped={"rdm_p": "rdmreg"}, scope="sigreg"
    )
    # In the order of `current`: rdm_p is skipped (another regularizer's key), quad falls back to its
    # legacy value, and a key that is neither saved nor legacy is reported as not recorded.
    assert found == [("epochs", 2, 3), ("quad", "hermite", "trapezoid"), ("new", NOT_RECORDED, 1)]
    assert resume_mismatches(saved, current, free=current) == []
    # With its own regularizer the scoped key is compared.
    assert ("rdm_p", 1.0, 2.0) in resume_mismatches(saved, current, scoped={"rdm_p": "rdmreg"}, scope="rdmreg")


def test_prepare_save_dir_truncates_on_resume_and_refuses_other_runs(tmp_path):
    prepare_save_dir(tmp_path, None, 0)  # An empty directory is accepted.
    for step in (5, 10, 15):
        append_jsonl(tmp_path / "metrics.jsonl", {"step": step})
    with pytest.raises(SystemExit, match="another run"):
        prepare_save_dir(tmp_path, None, 0)
    prepare_save_dir(tmp_path, str(tmp_path / "epoch_01.pt"), 10)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"step": 5}, {"step": 10}]

    # Resuming from a checkpoint in another directory starts a new run there.
    other = tmp_path / "other"
    other.mkdir()
    (other / "epoch_02.pt").write_bytes(b"")
    with pytest.raises(SystemExit, match="another run"):
        prepare_save_dir(other, str(tmp_path / "epoch_01.pt"), 10)


def test_prune_epoch_checkpoints_orders_by_epoch_number(tmp_path):
    for epoch in (1, 2, 9, 10):
        (tmp_path / f"epoch_{epoch:02d}.pt").write_text("", encoding="utf-8")
    (tmp_path / "epoch_best.pt").write_text("", encoding="utf-8")  # Not an epoch number: never pruned.
    assert prune_epoch_checkpoints(tmp_path, 0) == []
    removed = prune_epoch_checkpoints(tmp_path, 2)
    assert sorted(path.name for path in removed) == ["epoch_01.pt", "epoch_02.pt"]
    assert sorted(path.name for path in tmp_path.glob("epoch_*.pt")) == ["epoch_09.pt", "epoch_10.pt", "epoch_best.pt"]


def test_append_jsonl_creates_parent_and_appends(tmp_path):
    path = tmp_path / "a" / "b.jsonl"
    append_jsonl(path, {"x": 1})
    append_jsonl(path, {"y": [2, 3]})
    assert path.read_text() == '{"x": 1}\n{"y": [2, 3]}\n'


def test_seed_epoch_seeds_global_and_extra_generators():
    gen = torch.Generator()
    assert seed_epoch(3, 2, gen) == 3 * 100_003 + 2
    first = (torch.rand(3), torch.rand(3, generator=gen))
    seed_epoch(3, 2, gen)
    second = (torch.rand(3), torch.rand(3, generator=gen))
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert torch.equal(first[0], first[1])  # Both start from the same epoch seed.


def test_warmup_cosine_known_values():
    f = warmup_cosine(total_steps=10, warmup_steps=2)
    assert [f(0), f(1)] == [0.5, 1.0]
    assert f(2) == 1.0 and f(10) == pytest.approx(0.0, abs=1e-12)
    assert f(6) == pytest.approx(0.5 * (1 + math.cos(math.pi * 4 / 8)))


def test_resolve_amp_documented_modes_on_cpu_and_cuda():
    # `resolve_amp` branches only on the device-type string, so plain `torch.device` objects (no CUDA
    # context) exercise every branch on CPU-only machines.
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    assert resolve_amp("none", cpu) == (False, torch.bfloat16, False)
    assert resolve_amp("none", cuda) == (False, torch.bfloat16, False)
    assert resolve_amp("bf16", cpu) == (True, torch.bfloat16, False)
    assert resolve_amp("bf16", cuda) == (True, torch.bfloat16, False)
    assert resolve_amp("fp16", cuda) == (True, torch.float16, True)


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_resolve_amp_fp16_falls_back_to_bf16_off_cuda(device_type, capsys):
    assert resolve_amp("fp16", torch.device(device_type)) == (True, torch.bfloat16, False)
    note = capsys.readouterr().out
    assert "--amp fp16 is only supported on CUDA" in note
    # The note names the run's actual device type, not a hard-coded "CPU".
    assert f"falling back to bf16 on {device_type}" in note


@pytest.mark.parametrize("amp", ["auto", "float16", "fp8", ""])
def test_resolve_amp_rejects_unknown_modes(amp):
    for device in (torch.device("cpu"), torch.device("cuda")):
        with pytest.raises(ValueError, match="none.*bf16.*fp16"):
            resolve_amp(amp, device)
