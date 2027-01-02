"""HDF5 frame dataset: single frames from a `pixels` column, for image JEPAs (I-JEPA).

Files come from `resolve_data` (`cleanjepa.data.hub`): a local path or a dataset on the Hugging Face Hub.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from cleanjepa.data.hdf5 import hdf5_state, open_hdf5


class HDF5FrameDataset(Dataset):
    """Every row of an HDF5 `pixels` column as one uint8 frame, ignoring episodes and actions.

    The file is opened lazily in the process that reads it and never pickled, so DataLoader
    workers started with spawn (the default on macOS and Windows) open their own handle.

    Args:
        path: HDF5 file with a `pixels` dataset of shape (L, H, W, C), uint8.

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`).
    """

    def __init__(self, path: str):
        super().__init__()
        import h5py
        import hdf5plugin  # noqa: F401

        self.path = path
        with h5py.File(path, "r") as f:
            self.length = len(f["pixels"])

    def __len__(self) -> int:
        return self.length

    def _open(self):
        return open_hdf5(self)

    def __getstate__(self) -> dict[str, object]:
        return hdf5_state(self)

    def __getitem__(self, i: int) -> torch.Tensor:
        """Row i -> frame (H, W, C), uint8."""
        return torch.from_numpy(self._open()["pixels"][i])
