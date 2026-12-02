"""Evaluate a trained world model's representation: state probes and surprise detection.

1. State probe: encode single frames, fit a ridge regression from latents to ground-truth state
   columns of the HDF5 file (e.g. positions, velocities) on training episodes, and report the
   per-dimension R^2 on held-out episodes. The same probe on an untrained model of identical
   architecture is reported as a baseline, so architecture-only decodability is not mistaken for
   learning. (For a frozen DINOv2 encoder only the predictor and head are untrained in the baseline.)
2. Surprise: on held-out windows, compare the one-step prediction error of real next frames with
   frames swapped in from another trajectory, and report the ROC AUC (0.5 = blind to the swap).

The train/held-out split reuses the checkpoint's own episode split when it has one. Results use the
`cleanjepa.result/v1` format. Requires the `[wm]` extras.

Example:
  python recipes/probe_wm.py --ckpt runs/lewm/epoch_10.pt --data data/train.h5 --targets pos,vel --out probe.json
"""

from __future__ import annotations

import argparse

import torch

from cleanjepa import file_fingerprint, gpu_normalize_pixels
from cleanjepa.checkpoint import build_world_model, load_world_model
from cleanjepa.data import HDF5TrajectoryDataset, split_episodes
from cleanjepa.evaluation import ridge_probe, roc_auc, surprise_scores
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.results import make_result, write_result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe a world model's latents and test its surprise.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data", type=str, required=True, help="HDF5 file with pixels and the target columns.")
    p.add_argument("--targets", type=str, required=True, help="Comma-separated HDF5 columns to decode, e.g. pos,vel.")
    p.add_argument("--max-frames", type=int, default=20000, help="Frames sampled per split for the probe.")
    p.add_argument("--surprise-windows", type=int, default=2000, help="Held-out windows for the surprise test.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-baseline", action="store_true", help="Skip the untrained-model baseline.")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def encode_frames(model: JEPAWorldModel, frames: torch.Tensor, img_size: int, batch_size: int) -> torch.Tensor:
    """uint8 (M, H, W, 3) frames -> (M, D) latents; patch tokens are averaged over positions."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(frames), batch_size):
        px = frames[i : i + batch_size].to(device).permute(0, 3, 1, 2)[:, None]  # (B, 1, 3, H, W)
        emb = model.encode_pixels(gpu_normalize_pixels(px, img_size=img_size))[:, 0]
        out.append((emb.mean(dim=1) if emb.ndim == 3 else emb).float().cpu())
    return torch.cat(out)


def main() -> None:
    args = parse_args()
    try:
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install the HDF5 extras (`pip install -e '.[wm]'`) to run probe_wm.py.") from exc
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_world_model(args.ckpt, device)
    gen = torch.Generator().manual_seed(args.seed)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    with h5py.File(args.data, "r") as f:
        missing = [t for t in targets if t not in f]
        if missing:
            raise SystemExit(f"{args.data} has no column(s) {missing}; available: {sorted(f.keys())}")
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        if cfg.get("val_fraction", 0) > 0:
            train_eps, test_eps = split_episodes(np.unique(ep), cfg["val_fraction"], cfg.get("val_split_seed", 0))
            split_source = "checkpoint"
        else:
            train_eps, test_eps = split_episodes(np.unique(ep), 0.2, args.seed)
            split_source = "probe (the checkpoint trained on all episodes)"

        def sample_rows(episodes: list[int]) -> np.ndarray:
            rows = np.nonzero(np.isin(ep, episodes))[0]
            pick = torch.randperm(len(rows), generator=gen)[: args.max_frames].sort().values.numpy()
            return rows[pick]

        def read(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            frames = torch.from_numpy(f["pixels"][rows])  # h5py needs increasing indices
            ys = [torch.from_numpy(np.asarray(f[t][rows], dtype=np.float32)).reshape(len(rows), -1) for t in targets]
            return frames, torch.cat(ys, dim=1)

        train_frames, train_y = read(sample_rows(train_eps))
        test_frames, test_y = read(sample_rows(test_eps))
        names = [f"{t}[{i}]" if np.prod(f[t].shape[1:]) > 1 else t for t in targets for i in range(int(np.prod(f[t].shape[1:])))]

    def probe(m: JEPAWorldModel) -> dict[str, torch.Tensor]:
        z_train = encode_frames(m, train_frames, cfg["img_size"], args.batch_size)
        z_test = encode_frames(m, test_frames, cfg["img_size"], args.batch_size)
        return ridge_probe(z_train, train_y, z_test, test_y, l2=args.l2)

    trained = probe(model)
    metrics: dict[str, float] = {"probe_r2_mean": trained["r2_mean"].item(), "probe_train_r2_mean": trained["train_r2_mean"].item()}
    metrics.update({f"probe_r2/{n}": v for n, v in zip(names, trained["r2"].tolist(), strict=True)})
    if not args.no_baseline:
        torch.manual_seed(args.seed)
        baseline = build_world_model(cfg, model.action_encoder.net[0].in_features, device).eval()
        metrics["baseline_probe_r2_mean"] = probe(baseline)["r2_mean"].item()

    # Surprise: real next frame vs. a frame from another held-out window, at the same position.
    windows = HDF5TrajectoryDataset(
        args.data, num_steps=cfg["history_size"] + 1, frameskip=cfg["frameskip"], img_size=cfg["img_size"],
        episodes=test_eps,
    )  # fmt: skip
    pick = torch.randperm(len(windows), generator=gen)[: args.surprise_windows].tolist()
    normal, swapped = [], []
    for i in range(0, len(pick), args.batch_size):
        chunk = pick[i : i + args.batch_size]
        if len(chunk) < 2:  # Swapping within a batch of one would swap a window with itself.
            continue
        batch = [windows[j] for j in chunk]
        pixels = torch.stack([b["pixels"] for b in batch]).to(device)
        actions = torch.stack([b["action"] for b in batch]).to(device)
        normal.append(surprise_scores(model, pixels, actions)[:, -1].cpu())
        fake = pixels.clone()
        fake[:, -1] = pixels.roll(1, dims=0)[:, -1]  # Each window's last frame comes from another window.
        swapped.append(surprise_scores(model, fake, actions)[:, -1].cpu())
    metrics["surprise_auc"] = roc_auc(torch.cat(normal), torch.cat(swapped))
    metrics["surprise_normal_mean"] = torch.cat(normal).mean().item()
    metrics["surprise_swapped_mean"] = torch.cat(swapped).mean().item()

    result = make_result(
        "probe",
        metrics,
        config={"ckpt": args.ckpt, "targets": targets, "l2": args.l2, "seed": args.seed, "split": split_source,
                "n_train_frames": len(train_y), "n_test_frames": len(test_y), "n_surprise_windows": len(pick),
                "model": {k: cfg.get(k) for k in ("preset", "encoder", "rep", "head", "reg", "embed_dim", "history_size", "seed")}},
        data={"path": args.data, "fingerprint": file_fingerprint(args.data)},
    )  # fmt: skip
    for k, v in metrics.items():
        print(f"{k:32s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
