"""--keep-last bounds the disk that epoch checkpoints use."""

from helpers import _load_recipe, _NormalizedDataset, _placeholder_data, _train

from cleanjepa.training import prune_epoch_checkpoints


def test_keep_last_prunes_older_epochs(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    run = tmp_path / "run"
    _train(
        monkeypatch,
        train_wm,
        "--data",
        _placeholder_data(tmp_path),
        "--epochs",
        "4",
        "--keep-last",
        "2",
        "--save-dir",
        str(run),
    )
    kept = sorted(path.name for path in run.glob("epoch_*.pt"))
    assert kept == ["epoch_03.pt", "epoch_04.pt"]
    assert (run / "metrics.jsonl").exists()


def test_prune_orders_by_epoch_number(tmp_path):
    for epoch in (1, 2, 9, 10):
        (tmp_path / f"epoch_{epoch:02d}.pt").write_text("", encoding="utf-8")
    removed = prune_epoch_checkpoints(tmp_path, 2)
    assert sorted(path.name for path in removed) == ["epoch_01.pt", "epoch_02.pt"]
    assert sorted(path.name for path in tmp_path.glob("epoch_*.pt")) == ["epoch_09.pt", "epoch_10.pt"]
    assert prune_epoch_checkpoints(tmp_path, 0) == []
