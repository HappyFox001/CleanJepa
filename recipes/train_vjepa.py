"""Single-file Video-JEPA (V-JEPA) training recipe with multi-block spatiotemporal masking.

Follows the official V-JEPA setup (facebookresearch/jepa, configs/pretrain/vitl16.yaml):
  - 3D tubelet patchification (`VideoViTEncoder`); targets are the EMA encoder's layer-normed tokens.
  - Two mask groups per clip, each a union of spatial blocks spanning every time step:
    8 blocks of 15% of the frame and 2 blocks of 70% (aspect ratio 0.75-1.5). For each group the
    context is everything outside its union, and the losses of the two groups are averaged.
  - L1 loss (loss_exp = 1), EMA momentum linear from 0.998 to 1.0.
  - AdamW with linear LR warmup (from ~32% of the peak, over the first 13% of steps) then cosine
    decay, and weight decay cosine-increased from 0.04 to 0.4 (none on biases and norms). As in the
    official code (ipe_scale = 1.25), the cosine and momentum schedules span 1.25x the training
    steps, so they end at about 15% of the peak LR, weight decay 0.37, and momentum 0.9996.

Differences from the official code:
  - A much smaller default model and clip.
  - Learned position embeddings (official: fixed 3D sin-cos) and LayerNorm eps 1e-5 (official 1e-6).
  - Masks of different sizes within a batch are trimmed to the smallest by a random subset
    (official: the first k indices).

Data: --data reads clips from an HDF5 trajectory file: a local file or <owner>/<repo>/<file> of a
Hugging Face dataset (`resolve_data`).

Example:
  python recipes/train_vjepa.py --data CleanJepa/toy-square/toy.h5 --frameskip 1 --epochs 10 --save-dir runs/vjepa
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from cleanjepa import (
    EMAEncoder,
    VideoViTEncoder,
    enable_fast_math,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    run_metadata,
)
from cleanjepa.data import HDF5TrajectoryDataset, resolve_data
from cleanjepa.models import MaskedPredictor
from cleanjepa.training import resume_mismatches, seed_epoch

RESUME_FREE_ARGS = {"resume", "save_dir", "compile", "num_workers"}
# Saved with the resolved args, so resuming a checkpoint trained with other mask sampling,
# schedules or mask tokens (older checkpoints lack the key) is refused instead of switching them
# mid-run. official-v2: one zero-initialized mask token per mask group (official-v1: one shared).
PROTOCOL = "official-v2"
MASK_GROUPS = ((8, 0.15), (2, 0.7))  # (number of blocks, spatial scale of each block)
IPE_SCALE = 1.25  # Official ipe_scale: schedules are laid out for 1.25x the actual training steps.


def block_size(h_grid: int, w_grid: int, scale: float, gen: torch.Generator) -> tuple[int, int]:
    """Sample the (height, width) of a spatial block covering `scale` of an h_grid x w_grid frame.

    Makes the same three draws as the official `_sample_block_size` (temporal scale, spatial scale,
    aspect ratio). Both scales are fixed here, so only the aspect ratio, linear in 0.75-1.5, varies.
    """
    _, _, r = (torch.rand(1, generator=gen).item() for _ in range(3))
    ratio = 0.75 + r * (1.5 - 0.75)
    keep = int(h_grid * w_grid * scale)
    # max(1, ...) only guards grids too small for the official sizes; it never changes them otherwise.
    return min(h_grid, max(1, round(math.sqrt(keep * ratio)))), min(w_grid, max(1, round(math.sqrt(keep / ratio))))


def sample_group_masks(
    batch: int, t_grid: int, h_grid: int, w_grid: int, num_blocks: int, scale: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """One mask group: (context (B, Mc), target (B, Mt)) token indices over a (t, h, w) grid."""
    bh, bw = block_size(h_grid, w_grid, scale, gen)
    contexts, targets = [], []
    for _ in range(batch):
        # As in the official sampler, redraw all block positions until some token stays visible.
        for _attempt in range(1000):
            spatial = torch.zeros(h_grid, w_grid, dtype=torch.bool)
            for _ in range(num_blocks):
                top = torch.randint(0, h_grid - bh + 1, (1,), generator=gen).item()
                left = torch.randint(0, w_grid - bw + 1, (1,), generator=gen).item()
                spatial[top : top + bh, left : left + bw] = True
            if not spatial.all():
                break
        else:
            raise ValueError(f"{num_blocks} blocks of {bh}x{bw} keep covering the {h_grid}x{w_grid} grid.")
        tube = spatial.expand(t_grid, -1, -1).flatten()  # The same blocks at every time step.
        targets.append(tube.nonzero().squeeze(1))
        contexts.append((~tube).nonzero().squeeze(1))

    def trim(idx: list[torch.Tensor]) -> torch.Tensor:
        k = min(len(i) for i in idx)
        return torch.stack([i[torch.randperm(len(i), generator=gen)[:k]].sort().values for i in idx])

    return trim(contexts), trim(targets)


def schedules(step: int, total: int, args: argparse.Namespace) -> tuple[float, float, float]:
    """(learning rate, weight decay, EMA momentum) for update `step` (0-based) of `total`.

    Matches the official `WarmupCosineSchedule`, `CosineWDSchedule` (stepped once before each update,
    so update k uses schedule step k + 1) and momentum generator (update k uses index k). As there,
    the cosine and momentum horizons are IPE_SCALE * total, so training ends before the LR reaches
    its floor and before the momentum reaches 1; the warmup is not stretched.
    """
    horizon = int(IPE_SCALE * total)
    warm, s = int(args.warmup_frac * total), step + 1
    start, final = args.lr * 2e-4 / 6.25e-4, args.lr * 1e-6 / 6.25e-4  # Official start_lr, final_lr / lr.
    if s < warm:
        lr = start + (args.lr - start) * s / max(1, warm)
    else:
        progress = (s - warm) / max(1, horizon - warm)
        lr = max(final, final + (args.lr - final) * 0.5 * (1 + math.cos(math.pi * progress)))
    wd = min(0.4, 0.4 + (0.04 - 0.4) * 0.5 * (1 + math.cos(math.pi * s / max(1, horizon))))
    return lr, wd, EMAEncoder.linear_momentum(step, IPE_SCALE * total, base=0.998)


def main() -> None:
    p = argparse.ArgumentParser(description="V-JEPA with multi-block spatiotemporal masking.")
    p.add_argument("--data", type=str, required=True,
                   help="HDF5 trajectory file: a local path or <owner>/<repo>/<file> of a Hugging Face dataset.")
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--tubelet-size", type=int, default=2)
    p.add_argument("--img-size", type=int, default=56)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--pred-depth", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=6.25e-4)
    p.add_argument("--warmup-frac", type=float, default=40 / 300)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.protocol = PROTOCOL  # Not a flag: it names the mask sampling, schedules and mask tokens of this code.

    torch.manual_seed(args.seed)
    enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if (args.amp == "bf16" or device.type != "cuda") else torch.float16
    use_scaler = args.amp == "fp16" and device.type == "cuda"

    data_path, data_source = resolve_data(args.data)
    dataset = HDF5TrajectoryDataset(data_path, num_steps=args.num_frames, frameskip=args.frameskip, img_size=args.img_size)
    shuffle_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=RandomSampler(dataset, generator=shuffle_rng),
                        drop_last=True, num_workers=args.num_workers, generator=torch.Generator())  # fmt: skip
    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(dataset)} samples).")

    encoder = VideoViTEncoder(args.num_frames, args.img_size, args.patch_size, args.tubelet_size,
                              embed_dim=args.embed_dim, depth=args.depth, heads=args.heads).to(device)  # fmt: skip
    ema = EMAEncoder(encoder).to(device)
    predictor = MaskedPredictor(encoder.num_tokens, args.embed_dim, args.embed_dim, args.pred_depth, args.heads,
                                num_mask_tokens=len(MASK_GROUPS), zero_init_mask_tokens=True).to(device)  # fmt: skip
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
                             f"{PROTOCOL}): it was trained with other mask sampling, schedules or mask tokens; start a new run.")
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
    provenance = {**run_metadata(), "data_source": data_source}

    for epoch in range(start_epoch, args.epochs + 1):
        seed_epoch(args.seed, epoch, shuffle_rng)
        for batch in loader:
            # Both datasets yield (B, T, C, H, W); the encoder expects (B, C, T, H, W).
            vid = batch["pixels"].permute(0, 2, 1, 3, 4).to(device, non_blocking=True)
            lr, wd, momentum = schedules(step, total, args)
            for group in opt.param_groups:
                group["lr"] = lr
                if group["decay"]:
                    group["weight_decay"] = wd

            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h = ema(vid)
                h = F.layer_norm(h.float(), (h.size(-1),))
            losses = []
            for mask_group, (num_blocks, scale) in enumerate(MASK_GROUPS):
                ctx_idx, tgt_idx = (m.to(device) for m in sample_group_masks(
                    vid.size(0), encoder.t_grid, encoder.h_grid, encoder.w_grid, num_blocks, scale, mask_gen))  # fmt: skip
                tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, h.size(-1)))
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = pred_run(enc_run(vid, mask_indices=ctx_idx), ctx_idx, tgt_idx, mask_group=mask_group)
                losses.append(F.l1_loss(pred.float(), tgt))  # loss_exp = 1 in the official config.
            loss = torch.stack(losses).mean()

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
            torch.save(payload, out / f"vjepa_epoch_{epoch:02d}.pt")


if __name__ == "__main__":
    main()
