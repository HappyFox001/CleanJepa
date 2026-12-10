"""Disk-backed cache of fixed Frozen Eyes readouts for repeated adapter/predictor training.

Frozen Eyes (arXiv:2612.06637) keeps the visual encoder fixed, so its readout for a frame never
changes during a run. `build_frozen_feature_cache` encodes the training windows once with
`JEPAWorldModel.frozen_encoder_readout` and stores the float32 readouts in a memory-mapped `.npy`
file; `FrozenFeatureDataset` adds each window's cached readout under `"features"`.

The cache is keyed by the dataset fingerprint, training split, and encoder/readout settings, so a
stale cache is refused instead of silently training on different features. Evaluation still
encodes raw frames online (`eval_plan.py` never uses this cache).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cleanjepa.accel import gpu_normalize_pixels

CACHE_FORMAT = "cleanjepa.frozen_features/v1"
FEATURES_FILENAME = "features.npy"
METADATA_FILENAME = "metadata.json"


def _features_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / FEATURES_FILENAME


def _metadata_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / METADATA_FILENAME


def _read_metadata(cache_dir: str | Path) -> dict[str, Any] | None:
    metadata_path, features_path = _metadata_path(cache_dir), _features_path(cache_dir)
    if not metadata_path.is_file() or not features_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("format") != CACHE_FORMAT:
        raise ValueError(f"{cache_dir!r} is not a {CACHE_FORMAT} cache.")
    return metadata


def _write_metadata(cache_dir: Path, metadata: Mapping[str, Any]) -> None:
    path = cache_dir / METADATA_FILENAME
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _normalize(pixels: torch.Tensor, model: torch.nn.Module, device: torch.device) -> torch.Tensor:
    pixels = pixels.to(device)
    if pixels.dtype == torch.uint8:
        pixels = gpu_normalize_pixels(pixels, img_size=getattr(model.encoder, "img_size", None))
    return pixels


def _encoder_weights_digest(encoder: torch.nn.Module) -> str:
    """SHA-256 digest of frozen encoder parameters and buffers.

    Pretrained encoders (such as DINOv2) produce the same digest across training seeds so caches
    are reused, while randomly initialized or modified encoders get a distinct digest.
    """
    digest = hashlib.sha256()
    for name, tensor in (*encoder.named_parameters(), *encoder.named_buffers()):
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}:{tuple(arr.shape)}:{arr.dtype.str}\n".encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def frozen_cache_key(
    model: torch.nn.Module,
    data_fingerprint: Mapping[str, Any],
    episodes: Iterable[int] | None,
    num_windows: int,
    num_steps: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a JSON-serializable fingerprint for a Frozen Eyes readout cache."""
    encoder = getattr(model, "encoder", model)
    return {
        "data": dict(data_fingerprint),
        "episodes": None if episodes is None else sorted(int(i) for i in episodes),
        "windows": int(num_windows),
        "num_steps": int(num_steps),
        "frameskip": int(config["frameskip"]),
        "img_size": int(config["img_size"]),
        "patch_size": int(config["patch_size"]),
        "encoder": str(config["encoder"]),
        "encoder_modules": list(config.get("encoder_module", ())),
        "dinov2_model": str(config["dinov2_model"]),
        "enc_depth": int(config["enc_depth"]),
        "enc_heads": int(config["enc_heads"]),
        "embed_dim": int(config["embed_dim"]),
        "frozen_readout": str(config["frozen_readout"]),
        "frozen_grid": int(config["frozen_grid"]),
        "encoder_weights": _encoder_weights_digest(encoder),
    }


def build_frozen_feature_cache(
    model: torch.nn.Module,
    dataset: Dataset,
    cache_dir: str | Path,
    key: Mapping[str, Any],
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    device: torch.device | str = "cpu",
    log_every: int = 0,
) -> Path:
    """Encode and store the training windows' fixed Frozen Eyes readouts.

    Args:
        model: A `JEPAWorldModel` with `frozen_eyes=True`, on `device`.
        dataset: The training dataset whose item order defines the cache rows.
        cache_dir: Directory for `features.npy` and `metadata.json`.
        key: JSON-serializable fingerprint of the dataset, split, encoder, and readout.
        batch_size: Windows encoded per forward pass.
        num_workers: DataLoader workers while encoding.
        device: Device for the encoder forward passes.
        log_every: Print progress every N cached windows (0 disables).

    Returns:
        Path to `features.npy`.

    Raises:
        ValueError: The cache exists for a different key.
    """
    cache_dir = Path(cache_dir)
    metadata = _read_metadata(cache_dir)
    if metadata is not None:
        if metadata.get("key") != key:
            raise ValueError(
                f"Frozen-feature cache {cache_dir} belongs to a different dataset, split, encoder, "
                "or readout; use a new --frozen-cache-dir or delete it."
            )
        return _features_path(cache_dir)

    if not getattr(model, "frozen_eyes", False) or not hasattr(model, "frozen_encoder_readout"):
        raise TypeError("frozen-feature caching needs a JEPAWorldModel with frozen_eyes=True.")
    if len(dataset) == 0:
        raise ValueError("cannot cache frozen features for an empty dataset.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_path = cache_dir / (FEATURES_FILENAME + ".tmp")
    device = torch.device(device)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )  # fmt: skip
    was_training = model.training
    model.eval()
    try:
        batches = iter(loader)
        first = _normalize(next(batches)["pixels"], model, device)
        with torch.no_grad():
            features = model.frozen_encoder_readout(first)
        count, steps, dim = len(dataset), features.size(1), features.size(-1)
        cache = np.lib.format.open_memmap(temp_path, mode="w+", dtype="float32", shape=(count, steps, dim))
        offset = 0
        while True:
            end = offset + features.size(0)
            cache[offset:end] = features.detach().cpu().float().numpy()
            offset = end
            if log_every and offset % log_every == 0:
                print(f"[CleanJepa] cached frozen features {offset}/{count}")
            try:
                batch = _normalize(next(batches)["pixels"], model, device)
            except StopIteration:
                break
            with torch.no_grad():
                features = model.frozen_encoder_readout(batch)
        if offset != count:
            raise RuntimeError(f"cached {offset} windows but the dataset has {count}.")
        cache.flush()
        del cache  # flush and close the memmap before the atomic rename
        os.replace(temp_path, _features_path(cache_dir))
        _write_metadata(
            cache_dir,
            {
                "format": CACHE_FORMAT,
                "key": dict(key),
                "shape": [count, steps, dim],
                "dtype": "float32",
            },
        )
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        model.train(was_training)
    return _features_path(cache_dir)


class FrozenFeatureDataset(Dataset):
    """Wrap a trajectory dataset and add its cached Frozen Eyes readout under `"features"`.

    Args:
        dataset: The same dataset (and item order) the cache was built from.
        cache_dir: Directory written by `build_frozen_feature_cache`.
        key: The fingerprint used to build the cache.
    """

    def __init__(self, dataset: Dataset, cache_dir: str | Path, key: Mapping[str, Any]):
        self.dataset = dataset
        metadata = _read_metadata(cache_dir)
        if metadata is None:
            raise ValueError(f"no frozen-feature cache in {cache_dir}; build it first.")
        if metadata.get("key") != key:
            raise ValueError(
                f"frozen-feature cache {cache_dir} belongs to a different dataset, split, encoder, "
                "or readout; use a new --frozen-cache-dir or delete it."
            )
        shape = tuple(metadata["shape"])
        self.features = np.load(_features_path(cache_dir), mmap_mode="r")
        if tuple(self.features.shape) != shape or shape[0] != len(dataset):
            raise ValueError(f"frozen-feature cache {cache_dir} has shape {self.features.shape}, not {shape}.")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = dict(self.dataset[index])
        item["features"] = torch.from_numpy(np.array(self.features[index], dtype="float32"))
        return item
