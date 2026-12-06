"""Dataset loading: LeWM-layout HDF5 trajectories and frames, matched pairs, episode splits, and Hub downloads (`--data`)."""

from __future__ import annotations

from cleanjepa.data.frames import HDF5FrameDataset
from cleanjepa.data.hub import resolve_data
from cleanjepa.data.pairs import HDF5PairDataset, PairEpochSampler
from cleanjepa.data.trajectory import (
    HDF5TrajectoryDataset,
    split_episodes,
)

__all__ = [
    "HDF5FrameDataset",
    "HDF5PairDataset",
    "HDF5TrajectoryDataset",
    "PairEpochSampler",
    "resolve_data",
    "split_episodes",
]
