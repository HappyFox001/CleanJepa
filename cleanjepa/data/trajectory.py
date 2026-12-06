"""HDF5 trajectory dataset for JEPA world models (LeWM format) and episode splits.

Files come from `resolve_data` (`cleanjepa.data.hub`): a local path or a dataset on the Hugging Face Hub.
"""

from __future__ import annotations

from collections.abc import Collection

import torch
from torch.utils.data import Dataset

# Re-exported from here for older imports; one definition keeps CPU and GPU normalization identical.
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD


def split_episodes(episode_ids: Collection[int], val_fraction: float, seed: int = 0) -> tuple[list[int], list[int]]:
    """Split episode ids into (train, val) at random, keeping at least one episode on each side.

    Splitting by episode rather than by window keeps overlapping windows of one trajectory from
    landing on both sides, so validation measures generalization to unseen trajectories.
    """
    ids = sorted(int(i) for i in episode_ids)
    if not 0 < val_fraction < 1 or len(ids) < 2:
        raise ValueError(f"Need 0 < val_fraction < 1 and at least 2 episodes, got {val_fraction} and {len(ids)}")
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = min(len(ids) - 1, max(1, round(val_fraction * len(ids))))
    val = sorted(ids[i] for i in order[:n_val])
    return sorted(set(ids) - set(val)), val


class HDF5TrajectoryDataset(Dataset):
    """Standard HDF5 trajectory dataset compatible with LeWM / stable-worldmodel `*_c1.h5` files.

    Args:
        episodes: Optional episode ids to keep (e.g. one side of `split_episodes`). Action statistics
            are always computed over the whole file, so train and validation sets normalize alike.
        prev_action: Also return `prev_action`, (frameskip * A,) the normalized action block before
            the window (raw zeros at an episode start), for INTACT's actor.

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`, `numpy`).
    """

    def __init__(
        self,
        path: str,
        num_steps: int = 4,
        frameskip: int = 5,
        img_size: int = 224,
        return_uint8: bool = False,
        episodes: Collection[int] | None = None,
        prev_action: bool = False,
    ):
        super().__init__()
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np

        self.path = path
        self.num_steps = num_steps
        self.frameskip = frameskip
        self.img_size = img_size
        self.return_uint8 = return_uint8
        self.prev_action = prev_action
        self._file = None

        with h5py.File(path, "r") as f:
            ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
            ep = f[ep_key][:]
            self.all_episodes = np.unique(ep)
            step = f["step_idx"][:]
            actions = f["action"][:]
            valid = actions[~np.isnan(actions).any(axis=-1)]
            self.act_mean = torch.from_numpy(valid.mean(axis=0).astype("float32"))
            self.act_std = torch.from_numpy((valid.std(axis=0) + 1e-6).astype("float32"))
            self.raw_action_dim = int(actions.shape[-1])
            self.action_dim = self.raw_action_dim * frameskip

            # Ensure all num_steps action blocks [start + t*frameskip : start + (t+1)*frameskip] stay within the episode.
            span = num_steps * frameskip - 1
            idx = np.arange(max(0, len(ep) - span))
            ok = (ep[idx + span] == ep[idx]) & (step[idx + span] == step[idx] + span)
            if episodes is not None:
                ok &= np.isin(ep[idx], np.asarray(list(episodes)))
            self.indices = idx[ok]
            if len(self.indices) == 0:
                raise ValueError(f"{path} has no episode with {num_steps * frameskip} consecutive steps")
            # A window has a previous action block when the frameskip steps before it are in its episode.
            before = self.indices - frameskip
            self.has_prev = (before >= 0) & (ep[before.clip(0)] == ep[self.indices])
            self.has_prev &= step[before.clip(0)] == step[self.indices] - frameskip

        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def _open(self):
        if self._file is None:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
        return self._file

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Window i -> pixels (T, C, H, W) (uint8 or normalized float) and actions (T, frameskip * A)."""
        f = self._open()
        start = int(self.indices[i])
        T, fs = self.num_steps, self.frameskip
        # One strided read for the frames and one slice for the actions. Pixels are stored in compressed
        # chunks of many frames that do not fit the default 1 MB HDF5 chunk cache, so a separate read
        # per frame decompressed the same chunk again for every frame of the window.
        px = torch.from_numpy(f["pixels"][start : start + (T - 1) * fs + 1 : fs])  # (T, H, W, C)
        px = px.permute(0, 3, 1, 2)  # (T, C, H, W)
        if not self.return_uint8:
            px = px.float() / 255.0
            if px.shape[-1] != self.img_size or px.shape[-2] != self.img_size:
                px = torch.nn.functional.interpolate(
                    px, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
                )
            px = (px - self.mean) / self.std

        act = torch.from_numpy(f["action"][start : start + T * fs]).float()  # (T * frameskip, A)
        # Normalize first (as LeWM does), so a missing action becomes the mean action.
        act = torch.nan_to_num((act - self.act_mean) / self.act_std, nan=0.0)
        # Row-major reshape: step t holds the frameskip raw actions start + t * fs .. start + (t + 1) * fs - 1.
        out = {"pixels": px, "action": act.reshape(T, fs * act.size(-1))}
        if self.prev_action:
            # The action block before the window (INTACT's previous action); at an episode start the raw
            # action is zero, as the official INTACT loader pads, then normalized like every action.
            if self.has_prev[i]:
                prev = torch.from_numpy(f["action"][start - fs : start]).float()
            else:
                prev = torch.zeros(fs, act.size(-1))
            prev = torch.nan_to_num((prev - self.act_mean) / self.act_std, nan=0.0)
            out["prev_action"] = prev.reshape(fs * act.size(-1))
        return out
