"""Dataset loading: HDF5 trajectories/frames, standard image datasets, episode splits, and Hub downloads."""

from __future__ import annotations

from cleanjepa.data.frames import HDF5FrameDataset
from cleanjepa.data.hub import resolve_data
from cleanjepa.data.pairs import HDF5PairDataset, PairEpochSampler
from cleanjepa.data.trajectory import (
    HDF5TrajectoryDataset,
    split_episodes,
)
from cleanjepa.data.vision import (
    HFImageDataset,
    HFStreamingImageDataset,
    ImageFolderDataset,
    SyntheticImageDataset,
    WebDatasetImageDataset,
    WebDatasetImageLoader,
    build_image_dataset,
    gpu_color_jitter,
    gpu_multiview_crop,
    gpu_random_resized_crop,
)

__all__ = [
    "HDF5FrameDataset",
    "HDF5PairDataset",
    "HDF5TrajectoryDataset",
    "HFImageDataset",
    "HFStreamingImageDataset",
    "ImageFolderDataset",
    "PairEpochSampler",
    "SyntheticImageDataset",
    "WebDatasetImageDataset",
    "WebDatasetImageLoader",
    "build_image_dataset",
    "gpu_color_jitter",
    "gpu_multiview_crop",
    "gpu_random_resized_crop",
    "resolve_data",
    "split_episodes",
]
