"""Shared lazy HDF5 file access for dataset adapters."""

from __future__ import annotations

import os
from typing import Any


def open_hdf5(dataset: Any) -> Any:
    """Open `dataset.path` on first use and after a fork; reuse the handle within a process."""
    pid = os.getpid()
    if getattr(dataset, "_file", None) is None or getattr(dataset, "_pid", None) != pid:
        import h5py
        import hdf5plugin  # noqa: F401

        dataset._file = h5py.File(dataset.path, "r")
        dataset._pid = pid
    return dataset._file


def hdf5_state(dataset: Any) -> dict[str, Any]:
    """Pickle state that drops the open handle so a spawned worker reopens its own."""
    return {**dataset.__dict__, "_file": None, "_pid": None}
