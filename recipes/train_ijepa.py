"""Single-file Image-JEPA (I-JEPA) training recipe with multi-block masking and an EMA target encoder.

Follows the official I-JEPA setup (facebookresearch/ijepa, configs/in1k_vith14_ep300.yaml):
  - Masks: per image, 4 target blocks of 15-20% of the patches (aspect ratio 0.75-1.5) and one
    context block of 85-100% (aspect ratio 1) with every target patch removed. Block sizes are shared
    within a batch, positions are not.
  - Encoder without a CLS token; targets are the EMA encoder's layer-normed patch features.
  - Smooth-L1 loss, EMA momentum linear from 0.996 to 1.0.
  - AdamW with linear LR warmup (from 20% of the peak, over the first 13% of steps, as 40 of 300
    epochs) then cosine decay to 0.1% of the peak, and weight decay cosine-increased from 0.04 to
    0.4, stepped as in the official schedulers.

Differences from the official code:
  - A smaller default model and image size.
  - Learned position embeddings (official: fixed 2D sin-cos) and LayerNorm eps 1e-5 (official 1e-6).
  - Blocks may touch the bottom and right edges of the patch grid. The official
    `torch.randint(0, height - h)` excludes the last row and column from every block, so those
    patches are never in the context or a target.
  - Target blocks are not redrawn when they hold min_keep patches or fewer (official: redrawn,
    which never ends on grids where a 15-20% block is that small).
  - Context blocks are trimmed to a common length by a random subset (official: the first k
    indices).
  - One predictor pass covers all 4 target blocks at once (official: one pass per block, so mask
    tokens of different blocks do not attend to each other).

Data: --data reads frames from an HDF5 `pixels` column (e.g. a world-model dataset); without it the
recipe trains on frames of the toy square world (`cleanjepa.data.toy`).

Example:
  python recipes/train_ijepa.py --epochs 10 --save-dir runs/ijepa
  python recipes/train_ijepa.py --data /path/to/pusht_c1.h5 --img-size 224 --patch-size 14 --save-dir runs/ijepa_pusht
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from cleanjepa import (
    EMAEncoder,
    ViTEncoder,
    enable_fast_math,
    gpu_normalize_pixels,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    run_metadata,
)
from cleanjepa.data import ToyTrajectoryDataset
from cleanjepa.models import MaskedPredictor
from cleanjepa.training import resume_mismatches, seed_epoch

RESUME_FREE_ARGS = {"resume", "save_dir", "compile", "num_workers"}
# Saved with the resolved args, so resuming a checkpoint trained with other mask sampling or
# schedules (older checkpoints lack the key) is refused instead of switching them mid-run.
PROTOCOL = "official-v1"


def block_size(grid: int, scale: tuple[float, float], aspect: tuple[float, float], gen: torch.Generator) -> tuple[int, int]:
    """Sample a (height, width) block covering `scale` of a grid x grid patch map.

    As in the official `_sample_block_size`, one uniform draw sets both the scale and the aspect
    ratio (both linear in it), the patch count is floored, and each side stays below `grid`.
    """
    r = torch.rand(1, generator=gen).item()
    keep = int(grid * grid * (scale[0] + r * (scale[1] - scale[0])))
    ratio = aspect[0] + r * (aspect[1] - aspect[0])
    # max(1, ...) only guards grids too small for the official sizes; it never changes them otherwise.
    h = min(grid - 1, max(1, round(math.sqrt(keep * ratio))))
    w = min(grid - 1, max(1, round(math.sqrt(keep / ratio))))
    return h, w


def sample_masks(
    batch: int, grid: int, gen: torch.Generator, num_targets: int = 4, min_keep: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return context indices (B, Mc) and concatenated target-block indices (B, num_targets * h * w)."""
    th, tw = block_size(grid, (0.15, 0.2), (0.75, 1.5), gen)
    ch, cw = block_size(grid, (0.85, 1.0), (1.0, 1.0), gen)

    def place(h: int, w: int) -> torch.Tensor:
        top = torch.randint(0, grid - h + 1, (1,), generator=gen).item()
        left = torch.randint(0, grid - w + 1, (1,), generator=gen).item()
        rows = torch.arange(top, top + h).view(-1, 1)
        cols = torch.arange(left, left + w).view(1, -1)
        return (rows * grid + cols).flatten()

    contexts, targets = [], []
    for _ in range(batch):
        tgt = [place(th, tw) for _ in range(num_targets)]
        # As in the official sampler: redraw the context block until it keeps more than min_keep
        # patches outside the targets, and after every 20 failures stop excluding one more target.
        tries, timeout = 0, 20
        while True:
            ctx_mask = torch.zeros(grid * grid, dtype=torch.bool)
            ctx_mask[place(ch, cw)] = True
            for block in tgt[: max(num_targets - tries, 0)]:
                ctx_mask[block] = False
            ctx = ctx_mask.nonzero().squeeze(1)
            if len(ctx) > min_keep or tries > num_targets:
                break
            timeout -= 1
            if timeout == 0:
                tries, timeout = tries + 1, 20
        contexts.append(ctx)
        targets.append(torch.cat(tgt))
    # Context sizes differ per image; keep a random subset of the smallest size so they stack.
    keep = min(len(c) for c in contexts)
    contexts = [c[torch.randperm(len(c), generator=gen)[:keep]].sort().values for c in contexts]
    return torch.stack(contexts), torch.stack(targets)


class FrameDataset(Dataset):
    """Single uint8 frames (H, W, 3) from an HDF5 `pixels` column."""

    def __init__(self, path: str):
        import h5py
        import hdf5plugin  # noqa: F401

        self.path, self._file = path, None
        with h5py.File(path, "r") as f:
            self.length = len(f["pixels"])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> torch.Tensor:
        if self._file is None:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
        return torch.from_numpy(self._file["pixels"][i])


class SquareFrames(Dataset):
    """First frames of toy square-world episodes (`cleanjepa.data.toy`), as uint8 (H, W, 3)."""

    def __init__(self, n: int, img_size: int, seed: int):
        self.data = ToyTrajectoryDataset(num_episodes=n, episode_len=1, size=img_size, seed=seed)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> torch.Tensor:
        return (self.data[i]["pixels"][0] * 255).byte().permute(1, 2, 0)


def schedules(step: int, total: int, args: argparse.Namespace) -> tuple[float, float, float]:
    """(learning rate, weight decay, EMA momentum) for update `step` (0-based) of `total`.

    Matches the official `WarmupCosineSchedule` and `CosineWDSchedule` (stepped once before each
    update, so update k uses schedule step k + 1) and the official momentum generator (update k uses
    index k). LR rises linearly from 0.2 * lr over the warmup, then follows a cosine down to
    1e-3 * lr (official start_lr 2e-4 and final_lr 1e-6 at lr 1e-3).
    """
    warm, s = int(args.warmup_frac * total), step + 1
    start, final = 0.2 * args.lr, 1e-3 * args.lr
    if s < warm:
        lr = start + (args.lr - start) * s / max(1, warm)
    else:
        progress = (s - warm) / max(1, total - warm)
        lr = max(final, final + (args.lr - final) * 0.5 * (1 + math.cos(math.pi * progress)))
    wd = min(0.4, 0.4 + (0.04 - 0.4) * 0.5 * (1 + math.cos(math.pi * s / max(1, total))))
    return lr, wd, EMAEncoder.linear_momentum(step, total, base=0.996)


def main() -> None:
    p = argparse.ArgumentParser(description="I-JEPA with multi-block masking and an EMA target encoder.")
    p.add_argument("--data", type=str, default=None, help="HDF5 file with a `pixels` column (default: synthetic squares).")
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup-frac", type=float, default=40 / 300)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.protocol = PROTOCOL  # Not a flag: it names the mask sampling and schedules of this code.

    torch.manual_seed(args.seed)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if (args.amp == "bf16" or device.type != "cuda") else torch.float16
    use_scaler = args.amp == "fp16" and device.type == "cuda"

    dataset = FrameDataset(args.data) if args.data else SquareFrames(2048, args.img_size, args.seed)
    workers = args.num_workers if args.data else 0
    # Reseeded every epoch (below), so a resumed run sees the same batches as an uninterrupted one.
    shuffle_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=RandomSampler(dataset, generator=shuffle_rng),
                        drop_last=True, num_workers=workers, generator=torch.Generator())  # fmt: skip
    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(dataset)} samples).")

    encoder = ViTEncoder(args.img_size, args.patch_size, embed_dim=args.embed_dim, depth=args.depth,
                         heads=args.heads, use_cls_token=False).to(device)  # fmt: skip
    ema = EMAEncoder(encoder).to(device)
    predictor = MaskedPredictor(encoder.num_patches, args.embed_dim, args.embed_dim, args.pred_depth, args.heads).to(device)
    # As in the official code, biases and normalization weights get no weight decay.
    params = [p for m in (encoder, predictor) for p in m.parameters()]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "decay": True},
        {"params": [p for p in params if p.ndim <= 1], "decay": False, "weight_decay": 0.0},
    ]
    opt = make_adamw(groups, lr=args.lr, weight_decay=0.04, device=device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    total = args.epochs * len(loader)
    mask_gen = torch.Generator().manual_seed(args.seed + 1)

    start_epoch, step = 1, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        changed = resume_mismatches(ckpt["args"], vars(args), free=RESUME_FREE_ARGS)
        if any(k == "protocol" for k, _, _ in changed):
            raise SystemExit(f"--resume checkpoint protocol mismatch ({ckpt['args'].get('protocol', 'none recorded')} vs "
                             f"{PROTOCOL}): it was trained with other mask sampling or schedules; start a new run.")
        if changed:
            raise SystemExit(f"--resume mismatch in {sorted(k for k, _, _ in changed)}: start a new run to change these.")
        encoder.load_state_dict(ckpt["encoder"])
        ema.target.load_state_dict(ckpt["target"])
        predictor.load_state_dict(ckpt["predictor"])
        opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        mask_gen.set_state(ckpt["mask_rng"].cpu())  # map_location may have moved it to the GPU.
    enc_run, pred_run = maybe_compile(encoder, args.compile), maybe_compile(predictor, args.compile)
    provenance = run_metadata()

    for epoch in range(start_epoch, args.epochs + 1):
        seed_epoch(args.seed, epoch, shuffle_rng)
        for frames in loader:
            px = gpu_normalize_pixels(frames.to(device).permute(0, 3, 1, 2), img_size=args.img_size)
            ctx_idx, tgt_idx = (m.to(device) for m in sample_masks(px.size(0), encoder.grid_size, mask_gen))
            lr, wd, momentum = schedules(step, total, args)
            for group in opt.param_groups:
                group["lr"] = lr
                if group["decay"]:
                    group["weight_decay"] = wd

            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h = ema(px, return_tokens="patches")
                h = F.layer_norm(h.float(), (h.size(-1),))
                tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ctx = enc_run(px, mask_indices=ctx_idx, return_tokens="patches")
                loss = F.smooth_l1_loss(pred_run(ctx, ctx_idx, tgt_idx).float(), tgt)

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            ema.update(encoder, momentum=momentum)
            step += 1

        diag = latent_diagnostics(h.mean(dim=1))
        print(f"epoch {epoch:02d}/{args.epochs} | loss={loss.item():.4f} lr={lr:.2e} wd={wd:.3f} momentum={momentum:.5f} "
              f"emb_std={diag['emb_std'].item():.3f} eff_rank={diag['eff_rank'].item():.2f}")  # fmt: skip
        if args.save_dir:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            payload = {
                "encoder": encoder.state_dict(), "target": ema.target.state_dict(), "predictor": predictor.state_dict(),
                "optimizer": opt.state_dict(), "args": vars(args), "epoch": epoch, "step": step,
                "mask_rng": mask_gen.get_state(), "provenance": provenance,
            }  # fmt: skip
            if scaler is not None:
                payload["scaler"] = scaler.state_dict()
            torch.save(payload, out / f"ijepa_epoch_{epoch:02d}.pt")


if __name__ == "__main__":
    main()
