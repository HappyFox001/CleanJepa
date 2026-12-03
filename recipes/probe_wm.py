"""Evaluate a trained world model's representation: three core metrics on held-out episodes.

1. `probe_r2_mean` (state probe): encode single frames, fit a ridge regression from latents to
   ground-truth state columns of the HDF5 file (e.g. positions, velocities) on training episodes,
   and report R^2 on held-out episodes, averaged over state dimensions.
2. `pred_probe_r2_mean` (prediction probe): roll the model out `--pred-steps` steps open-loop from
   its history with the true actions, decode the predicted latent with the same probe, and report
   R^2 against the true state of that frame. The state probe shows that the latents hold the state;
   this shows that the predictions get it right, on a scale that does not depend on the method's
   latent geometry (unlike latent MSE).
3. `surprise_auc` (violation of expectation): the ROC AUC of the one-step prediction error on
   impossible next frames against real ones (0.5 = blind). The impossible frame comes from the same
   trajectory `--skip` steps too far ahead: the scene is unchanged and only the motion contradicts
   the action, so detecting it takes action-conditioned dynamics (a frame from another trajectory
   is detectable from the scene alone).

The train/held-out split reuses the checkpoint's own episode split when it has one. Results use the
`cleanjepa.result/v1` format. Requires the `[wm]` extras.

Example:
  python recipes/probe_wm.py --ckpt runs/lewm/epoch_10.pt --data data/train.h5 --targets pos,vel --out probe.json
"""

from __future__ import annotations

import argparse

import torch

from cleanjepa import eval_mode, file_fingerprint, gpu_normalize_pixels, pick_device
from cleanjepa.checkpoint import load_world_model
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
    p.add_argument("--surprise-windows", type=int, default=2000, help="Held-out windows for prediction and surprise.")
    p.add_argument("--pred-steps", type=int, default=3, help="Open-loop steps before the prediction probe.")
    p.add_argument("--skip", type=int, default=1, help="Steps the impossible frame lies ahead of the true next frame.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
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
    device = pick_device(args.device)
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

    z_train = encode_frames(model, train_frames, cfg["img_size"], args.batch_size)
    z_test = encode_frames(model, test_frames, cfg["img_size"], args.batch_size)
    metrics = {"probe_r2_mean": ridge_probe(z_train, train_y, z_test, test_y, l2=args.l2)["r2_mean"].item()}

    # Held-out windows of H history frames and enough future frames for both tests:
    # frames 0..H-1 are the history, frame H the true next frame, frame H + skip the impossible one,
    # and frame H - 1 + pred_steps the target of the prediction probe.
    H, fs = cfg["history_size"], cfg["frameskip"]
    windows = HDF5TrajectoryDataset(
        args.data, num_steps=H + max(args.pred_steps, args.skip + 1), frameskip=fs, img_size=cfg["img_size"],
        episodes=test_eps,
    )  # fmt: skip
    pick = torch.randperm(len(windows), generator=gen)[: args.surprise_windows].tolist()
    rows = windows.indices[pick] + (H - 1 + args.pred_steps) * fs  # File row of each prediction target.
    order = np.argsort(rows)  # h5py reads increasing indices.
    with h5py.File(args.data, "r") as f:
        cols = [np.asarray(f[t][rows[order]], dtype=np.float32).reshape(len(rows), -1) for t in targets]
    pred_y = torch.from_numpy(np.concatenate(cols, axis=1)[np.argsort(order)])  # Back in `pick` order.
    real_scores, skip_scores = [], []
    pred_z = []
    for i in range(0, len(pick), args.batch_size):
        batch = [windows[j] for j in pick[i : i + args.batch_size]]
        pixels = torch.stack([b["pixels"] for b in batch]).to(device)  # (B, L, C, H_img, W_img)
        actions = torch.stack([b["action"] for b in batch]).to(device)  # (B, L, A)
        real = pixels[:, : H + 1]
        real_scores.append(surprise_scores(model, real, actions[:, : H + 1])[:, -1].cpu())
        skip = real.clone()
        skip[:, -1] = pixels[:, H + args.skip]  # Same trajectory, args.skip steps too far ahead.
        skip_scores.append(surprise_scores(model, skip, actions[:, : H + 1])[:, -1].cpu())
        with eval_mode(model):
            history = model.encode_pixels(pixels[:, :H])
            rollout = model.rollout(history, actions[:, : H - 1 + args.pred_steps])  # (B, H + pred_steps, ...)
        z = rollout[:, -1].float()
        pred_z.append((z.mean(dim=1) if z.ndim == 3 else z).cpu())  # Pool patches as encode_frames does.
    fit = ridge_probe(z_train, train_y, torch.cat(pred_z), pred_y, l2=args.l2)  # Probe fitted on real frames.
    metrics["pred_probe_r2_mean"] = fit["r2_mean"].item()
    metrics["surprise_auc"] = roc_auc(torch.cat(real_scores), torch.cat(skip_scores))

    result = make_result(
        "probe",
        metrics,
        config={"ckpt": args.ckpt, "targets": targets, "l2": args.l2, "seed": args.seed, "split": split_source,
                "n_train_frames": len(train_y), "n_test_frames": len(test_y), "n_surprise_windows": len(pick),
                "pred_steps": args.pred_steps, "skip": args.skip,
                "model": {k: cfg.get(k) for k in ("preset", "encoder", "rep", "head", "reg", "embed_dim", "history_size", "seed")}},
        data={"path": args.data, "fingerprint": file_fingerprint(args.data)},
        device=device,
    )  # fmt: skip
    for k, v in metrics.items():
        print(f"{k:32s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
