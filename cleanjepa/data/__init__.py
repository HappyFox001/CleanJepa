"""Dataset loading: LeWM-layout HDF5 trajectories, episode splits, and Hub downloads (`--data`)."""

from __future__ import annotations

from cleanjepa.data.hub import resolve_data
from cleanjepa.data.trajectory import (
    HDF5TrajectoryDataset,
    split_episodes,
)

__all__ = [
    "HDF5TrajectoryDataset",
    "resolve_data",
    "split_episodes",
]
