"""Standalone latent-health, geometry, and rollout-drift report for encoders and world models.

Loads a `cleanjepa/v2` bundle, an official alias, or a legacy `.pt` encoder / `cleanjepa.wm/v1`
world-model checkpoint, then evaluates it on a deterministic synthetic image or video batch:

  - `geometry/*`: effective rank, mean/min per-dimension std, top-1/top-10 spectral energy, and
    isotropy (`min_std / mean_std`).
  - `noise/*`: cosine similarity and MSE between clean and Gaussian-perturbed inputs.
  - `rollout/*` (world models only): per-step latent MSE and cosine similarity over an open-loop
    rollout, next to a copy-last-state (`identity`) baseline.
  - `random/*`: the same metrics for a reinitialized copy of the loaded model, so a trained model
    can be compared with its matched random-init baseline.

The synthetic data makes the recipe a zero-download smoke test; it uses the same input pipeline as
the probe recipes (ImageNet normalization and resizing for real encoders).

Example:
  python recipes/eval_health.py --ckpt runs/lewm/epoch_10.pt --synthetic --out runs/lewm_health.json
  python recipes/eval_health.py --ckpt runs/wm/epoch_10.pt --synthetic-video --out runs/wm_health.json
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import (
    VideoViTEncoder,
    gpu_normalize_pixels,
    latent_geometry,
    noise_invariance,
    pick_device,
    rollout_drift,
)
from cleanjepa.data import SyntheticImageDataset, SyntheticVideoDataset
from cleanjepa.hub import from_pretrained
from cleanjepa.probes import extract_features, load_encoder_checkpoint
from cleanjepa.results import make_result, write_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latent health, geometry, and rollout-drift report.")
    p.add_argument("--ckpt", required=True,
                   help="v2 bundle, official alias, or legacy encoder/world-model .pt checkpoint.")  # fmt: skip
    p.add_argument("--which", choices=["target_encoder", "encoder"], default="target_encoder",
                   help="Weight branch for official/EMA aliases (default: target_encoder).")  # fmt: skip
    p.add_argument("--synthetic", action="store_true", help="Use a synthetic image batch.")
    p.add_argument("--synthetic-video", action="store_true", help="Use a synthetic video batch.")
    p.add_argument("--num-samples", type=int, default=32)
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--noise-std", type=float, default=0.1, help="Pixel noise std in [0, 1] units.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="Output cleanjepa.result/v1 JSON path.")
    args = p.parse_args(argv)
    if args.synthetic and args.synthetic_video:
        p.error("choose --synthetic or --synthetic-video, not both")
    if not args.synthetic and not args.synthetic_video:
        p.error("one of --synthetic or --synthetic-video is required")
    if min(args.num_samples, args.batch_size) < 1:
        p.error("--num-samples and --batch-size must be >= 1")
    if not 0.0 <= args.noise_std <= 1.0:
        p.error("--noise-std must be in [0, 1]")
    return args


def _is_video_encoder(encoder: torch.nn.Module) -> bool:
    return isinstance(encoder, VideoViTEncoder) or hasattr(encoder, "tubelet_embed")


def _is_world_model(model: torch.nn.Module) -> bool:
    return hasattr(model, "encode_pixels") and hasattr(model, "rollout")


def _encoder_of(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "encoder", model)


def _history_size(model: torch.nn.Module) -> int:
    """History frames of a flat, hierarchical, or LeWAM world model."""
    return int(getattr(model, "history_size", getattr(model, "history_len", 1)))


def _action_dim(model: torch.nn.Module) -> int:
    for owner in (model, getattr(model, "level1", None), getattr(model, "predictor", None)):
        enc = getattr(owner, "action_encoder", None)
        if enc is None:
            continue
        net = getattr(enc, "net", None)
        if net is not None and hasattr(net[0], "in_features"):
            return int(net[0].in_features)
        if hasattr(enc, "in_features"):
            return int(enc.in_features)
    raw, frameskip = getattr(model, "action_raw_dim", None), getattr(model, "frameskip", None)
    if raw is not None and frameskip is not None:
        return int(raw) * int(frameskip)
    raise SystemExit("Could not infer the model's action dimension.")


def _load_health_model(ckpt: str, device: torch.device, which: str) -> tuple[torch.nn.Module, dict]:
    """Load an encoder or world model from a `.pt` checkpoint, v2 bundle, or Hub repo."""
    path = Path(ckpt)
    if path.is_file():
        payload = torch.load(str(path), map_location="cpu", mmap=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt}")
        fmt = payload.get("format")
        is_encoder = fmt in ("cleanjepa.pretrain_image/v1", "cleanjepa.pretrain_video/v1") or (
            "config" in payload and ("encoder" in payload or "target" in payload)
        ) or ("encoder" in payload and "args" in payload)
        if is_encoder:
            # `.pt` encoder checkpoints may have only an online or only an EMA branch; `auto`
            # prefers the target branch when present, matching the official alias default.
            encoder_which = "encoder" if which == "encoder" else "auto"
            return load_encoder_checkpoint(str(path), device, which=encoder_which)
    model, cfg = from_pretrained(ckpt, device=device, return_config=True, which=which)
    return model, cfg


def _random_copy(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """A matched-architecture copy at a fresh random init, for the random baseline.

    Modules with their own init (linear, conv, norm, embedding layers) are reset with
    `reset_parameters`, so norms start at the identity as in a newly built model. Parameters no
    module resets (learned tokens and position / frame embeddings) are drawn from N(0, 0.02), the
    scale the encoders use for them. Fixed sin-cos position embeddings are buffers and stay as they are.
    """
    clone = copy.deepcopy(module)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        reset_ids = set()
        for sub in clone.modules():
            reset = getattr(sub, "reset_parameters", None)
            if callable(reset):
                reset()
                reset_ids.update(id(p) for p in sub.parameters(recurse=False))
        for p in clone.parameters():
            if id(p) not in reset_ids:
                p.normal_(0.0, 0.02)
    return clone.eval()


def _synthetic_batch(args: argparse.Namespace, video: bool, img_size: int, frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    if video:
        ds = SyntheticVideoDataset(args.num_samples, frames, img_size, seed=args.seed)
    else:
        ds = SyntheticImageDataset(args.num_samples, img_size, seed=args.seed)
    clips = torch.stack([ds[i][0] for i in range(len(ds))])
    labels = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
    return clips, labels


def _noisy_dataset(clips: torch.Tensor, labels: torch.Tensor, noise_std: float) -> DataLoader:
    noise = torch.randn(clips.shape) * (255.0 * noise_std)
    noisy = (clips.float() + noise).round().clamp(0.0, 255.0).to(torch.uint8)
    return DataLoader(TensorDataset(noisy, labels), batch_size=len(noisy))


def _encoder_metrics(model: torch.nn.Module, clips: torch.Tensor, labels: torch.Tensor, args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    encoder = _encoder_of(model)
    clean = DataLoader(TensorDataset(clips, labels), batch_size=args.batch_size)
    noisy = _noisy_dataset(clips, labels, args.noise_std)
    clean_feat, _ = extract_features(encoder, clean, device=device)
    noisy_feat, _ = extract_features(encoder, noisy, device=device)
    out = {f"geometry/{k}": float(v) for k, v in latent_geometry(clean_feat).items()}
    out.update({f"noise/{k}": float(v) for k, v in noise_invariance(clean_feat, noisy_feat).items()})
    return out


def _world_metrics(model: torch.nn.Module, clips: torch.Tensor, args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    T = clips.size(1)
    init = _history_size(model)
    if T <= init:
        raise SystemExit(f"--frames={T} must exceed the model history_size={init}")
    pixels = gpu_normalize_pixels(clips.to(device), img_size=getattr(model.encoder, "img_size", args.img_size))
    noisy_pixels = gpu_normalize_pixels(
        (clips.float() + torch.randn(clips.shape) * (255.0 * args.noise_std)).round().clamp(0.0, 255.0).to(torch.uint8).to(device),
        img_size=getattr(model.encoder, "img_size", args.img_size),
    )
    with torch.no_grad():
        gt = model.encode_pixels(pixels)
        noisy = model.encode_pixels(noisy_pixels)
        actions = torch.randn(clips.size(0), T - 1, _action_dim(model), device=device)
        pred = model.rollout(gt[:, :init], actions)
    out = {f"geometry/{k}": float(v) for k, v in latent_geometry(gt).items()}
    out.update({f"noise/{k}": float(v) for k, v in noise_invariance(gt, noisy).items()})
    out.update({f"rollout/{k}": float(v) for k, v in rollout_drift(pred, gt, init).items()})
    return out


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    model, cfg = _load_health_model(args.ckpt, device, args.which)
    model = model.eval()
    world = _is_world_model(model)
    encoder = _encoder_of(model)
    video = args.synthetic_video or world or _is_video_encoder(encoder)
    if world and not args.synthetic_video:
        raise SystemExit("world-model health needs --synthetic-video")
    if video and not args.synthetic_video:
        raise SystemExit("this checkpoint is a video encoder; use --synthetic-video")
    if not video and args.synthetic_video:
        raise SystemExit("this checkpoint is an image encoder; use --synthetic")

    img_size = int(getattr(encoder, "img_size", args.img_size))
    frames = max(args.frames, _history_size(model) + 1) if world else args.frames
    clips, labels = _synthetic_batch(args, video, img_size, frames)
    metrics = _world_metrics(model, clips, args, device) if world else _encoder_metrics(model, clips, labels, args, device)
    random_metrics = (
        _world_metrics(_random_copy(model, args.seed), clips, args, device)
        if world
        else _encoder_metrics(_random_copy(encoder, args.seed), clips, labels, args, device)
    )
    metrics.update({f"random/{k}": v for k, v in random_metrics.items()})

    inner = cfg.get("config", cfg) if isinstance(cfg, dict) else {}
    config: dict[str, object] = {
        "ckpt": args.ckpt,
        "which": args.which,
        "synthetic": True,
        "modality": "video" if video else "image",
        "num_samples": args.num_samples,
        "img_size": img_size,
        "frames": frames,
        "noise_std": args.noise_std,
        "seed": args.seed,
    }
    config["model"] = {k: inner.get(k) for k in ("arch", "kind", "encoder", "embed_dim", "history_size", "img_size") if inner.get(k) is not None}
    result = make_result(
        "health_world_model" if world else "health_encoder",
        metrics,
        config,
        {"source": "synthetic", "modality": "video" if video else "image", "num_samples": args.num_samples},
        device=device,
    )
    for k, v in metrics.items():
        print(f"{k:32s} {v:.4f}")
    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
