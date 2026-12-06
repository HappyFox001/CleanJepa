"""Matched pairs for SplitJEPA training, mined from a stored per-frame label of an HDF5 trajectory file.

SplitJEPA (arXiv:2610.12349) trains on matched observations that share the invariant factors and
differ in the variant ones. `HDF5PairDataset` serves the usual training windows of
`HDF5TrajectoryDataset` and, with each, a matched frame: a frame from another episode of the same
episode set whose stored label (column `pair_axis` of `pair_key`, binned) equals the label of the
window's first frame. Nothing is rendered or generated; the pairs index frames already in the file.

In the toy square world (`CleanJepa/toy-square`, which stores `pos`), the bins of a position axis
are the square's pixel columns (or rows), so a pair shares the square's column and the other axis
varies: the column is the invariant factor and the row the variant one.

The partner of window `i` in epoch `e` is drawn from a generator seeded with `(pair_seed, e, i)`,
so a resumed run sees the same pairs. `PairEpochSampler` passes the epoch to the dataset by
offsetting the indices it yields by `e * len(dataset)`; the sampler lives in the main process, so
this reaches persistent worker processes too.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler

from cleanjepa.data.trajectory import HDF5TrajectoryDataset


class HDF5PairDataset(HDF5TrajectoryDataset):
    """Training windows, each with a matched frame from another episode (see the module docstring).

    Args:
        pair_key: Per-frame label dataset in the file, shape (N,) or (N, K).
        pair_axis: Column of `pair_key` that the pairs share.
        pair_bins: Number of bins of the label over [0, 1]; a label `v` falls in bin
            `floor(clip(v, 0, 1) * (bins - 1) + 0.5)`. By default it is read from the file attributes
            `size` and `square` as `size - square + 1`, the toy world's pixel positions per axis.
        pair_seed: Seeds the partner draws.
        **kwargs: As in `HDF5TrajectoryDataset`.

    `__getitem__(j)` returns the window `j % len(self)` with an extra `pair_pixels` (C, H, W), the
    matched frame in the same format as `pixels`, drawn for epoch `j // len(self)`.
    """

    def __init__(
        self,
        path: str,
        pair_key: str = "pos",
        pair_axis: int = 0,
        pair_bins: int | None = None,
        pair_seed: int = 0,
        **kwargs,
    ):
        super().__init__(path, **kwargs)
        import h5py
        import numpy as np

        with h5py.File(path, "r") as f:
            if pair_key not in f:
                raise ValueError(f"{path} has no per-frame '{pair_key}' to mine matched pairs from")
            label = f[pair_key][:]
            label = label[:, pair_axis] if label.ndim == 2 else label
            if pair_bins is None:
                if "size" not in f.attrs or "square" not in f.attrs:
                    raise ValueError(f"{path} has no 'size'/'square' attributes; pass pair_bins")
                pair_bins = int(f.attrs["size"]) - int(f.attrs["square"]) + 1
            ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        if pair_bins < 1:
            raise ValueError(f"pair_bins={pair_bins} must be >= 1")
        self.pair_bins, self.pair_seed = pair_bins, pair_seed
        self.group = np.floor(np.clip(label, 0.0, 1.0) * (pair_bins - 1) + 0.5).astype(np.int64)  # (N,)
        self.episode = ep
        # Candidate partners: every frame of the kept episodes, grouped by label bin.
        rows = np.nonzero(np.isin(ep, np.unique(ep[self.indices])))[0]
        self.group_rows = {int(g): rows[self.group[rows] == g] for g in np.unique(self.group[rows])}

    def partner_row(self, i: int, epoch: int) -> int:
        """File row of the frame matched with window i in `epoch`: same label bin, another episode."""
        import numpy as np

        anchor = int(self.indices[i])
        rows = self.group_rows[int(self.group[anchor])]
        rng = np.random.default_rng([self.pair_seed, epoch, i])
        for _ in range(64):
            row = int(rows[rng.integers(len(rows))])
            if self.episode[row] != self.episode[anchor]:
                return row
        others = rows[self.episode[rows] != self.episode[anchor]]
        if len(others) == 0:
            raise ValueError(f"No frame of another episode shares bin {int(self.group[anchor])} with window {i}")
        return int(others[rng.integers(len(others))])

    def __getitem__(self, j: int) -> dict[str, torch.Tensor]:
        n = len(self)
        i, epoch = j % n, j // n
        out = super().__getitem__(i)
        frame = torch.from_numpy(self._open()["pixels"][self.partner_row(i, epoch)]).permute(2, 0, 1)[None]  # (1, C, H, W)
        if not self.return_uint8:
            frame = frame.float() / 255.0
            if frame.shape[-1] != self.img_size or frame.shape[-2] != self.img_size:
                frame = torch.nn.functional.interpolate(
                    frame, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
                )
            frame = (frame - self.mean) / self.std
        out["pair_pixels"] = frame[0]
        return out


class PairEpochSampler(Sampler[int]):
    """Wraps a sampler and offsets its indices by `epoch * n`, so `HDF5PairDataset` knows the epoch.

    Args:
        sampler: The window sampler (e.g. `RandomSampler` or `DistributedSampler`).
        n: Number of windows in the dataset.
    """

    def __init__(self, sampler: Sampler[int], n: int):
        self.sampler, self.n, self.epoch = sampler, n, 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch the next pass offsets its indices by (the epoch number, not a seed)."""
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        offset = self.epoch * self.n
        return (int(i) + offset for i in self.sampler)

    def __len__(self) -> int:
        return len(self.sampler)
