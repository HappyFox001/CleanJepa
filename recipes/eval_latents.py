"""Recovery of a world's true state from a frozen world-model encoder, before and after DSReg.

Loads a `train_wm.py` checkpoint, renders frames of a planning world at random known states, and
encodes them. On one set of samples it whitens the representation and fits the DSReg rotation
(`cleanjepa.disentangle`: local Jacobians of the frames with respect to the representation, then
the rotation that makes them sparsest). On held-out samples it reports how well the coordinates
recover the true state before the rotation (the whitened LeJEPA representation) and after it.

Worlds (`--env`):
  toy   The toy square world (`cleanjepa.worlds.toy`): state `pos = (x, y)`, uniform on [0, 1]^2;
        the observations are the rendered frames, one channel (all three are equal), flattened.

Scoring when `dim(h)` exceeds the number of latents `m` (`--dims`):
  By default (`--dims` unset) the representation is whitened onto its top-`m` principal
  directions (`whiten(..., dims=m)`), DSReg fits an `m x m` rotation there, and MCC compares the
  `m` true latents with these `m` coordinates. The LeJEPA premise `h = Q z` makes only `m`
  directions carry state; whitening all `d` would scale the rest up to unit variance, where they
  would dominate the nearest-neighbour search of the local Jacobians. `state_r2_kept` against
  `state_r2` shows how much state the kept directions hold. With `--dims 0` all `d` directions
  are kept (ZCA whitening, as the official code does), and MCC matches each latent to a distinct
  coordinate out of `d`, ignoring the unmatched ones.

Metrics, on the held-out samples:
  `lejepa/mcc`, `dsreg/mcc`   mean |correlation| after matching latents to coordinates
                              (`latent_mcc`), before and after the rotation.
  `state_r2`                  R^2 of the best affine map from the full representation to the state.
  `state_r2_kept`             the same from the whitened (kept) coordinates; the rotation leaves it
                              unchanged.
  `dsreg/criterion_before`, `dsreg/criterion_after`
                              the l1 criterion at the identity and at the fitted rotation, on the
                              fitting samples.

Differences from the official DSReg code (kunwuz/dsreg, commit b7cecd1):
  - The encoder is a `train_wm.py` world model (SIGReg on an action-conditioned predictor) rather
    than the paper's synthetic LeJEPA encoder, and the observations are rendered frames rather
    than vector observations.
  - `--dims` (default: the number of latents) whitens onto the top principal directions; the
    official code whitens all `d` directions (`--dims 0` here). The paper's benchmark has
    `d` equal to the number of latents, where both coincide up to the basis the rotation search
    starts from (principal axes here, ZCA there).
  - The restarts run as one batch, with the random starts drawn from their own generator, seeded
    with `--seed + 1`, rather than the global RNG; each restart takes the same Adam steps it would alone.
  - Patch-token checkpoints (`--rep patches`) are scored on the mean over tokens of each frame.
  - MCC matches coordinates with a pure-Python Hungarian algorithm instead of SciPy's.

Example:
  python recipes/eval_latents.py --env toy --ckpt runs/toy/epoch_30.pt --out runs/toy/latents.json
"""

from __future__ import annotations

import argparse

import torch

from cleanjepa import pick_device
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.checkpoint import load_world_model
from cleanjepa.disentangle import fit_rotation, latent_mcc, linear_r2, local_jacobians, whiten
from cleanjepa.models import LeWAM
from cleanjepa.results import make_result, write_result
from cleanjepa.utils import eval_mode
from cleanjepa.worlds.toy import render

NUM_LATENTS = {"toy": 2}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="State recovery from a frozen encoder, before and after DSReg.")
    p.add_argument("--env", choices=sorted(NUM_LATENTS), default="toy")
    p.add_argument("--ckpt", type=str, required=True, help="train_wm.py world-model checkpoint.")
    p.add_argument("--num-fit", type=int, default=1024, help="Samples the whitening and the rotation are fitted on.")
    p.add_argument("--num-test", type=int, default=4096, help="Held-out samples the metrics are computed on.")
    p.add_argument("--dims", type=int, default=None, help="Whitened directions kept (default: the number of latents; 0: all).")
    p.add_argument("--zca-eps", type=float, default=1e-6, help="Floor for the covariance eigenvalues.")
    p.add_argument("--k", type=int, default=32, help="Nearest neighbours per local Jacobian.")
    p.add_argument("--ridge", type=float, default=1e-3, help="Ridge penalty of the local regressions.")
    p.add_argument("--steps", type=int, default=3000, help="Adam steps per restart.")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--restarts", type=int, default=12, help="Rotation starts, the identity included.")
    p.add_argument("--size", type=int, default=16, help="toy: rendered frame size (resized to the model's).")
    p.add_argument("--batch-size", type=int, default=256, help="Frames encoded at once.")
    p.add_argument("--seed", type=int, default=0, help="Seeds the states (and, as seed + 1, the rotation starts).")
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--out", type=str, default=None, help="Optional cleanjepa.result/v1 JSON output path.")
    args = p.parse_args(argv)
    if args.dims is None:
        args.dims = NUM_LATENTS[args.env]
    if args.dims < 0:
        p.error(f"--dims={args.dims} must be >= 0")
    if args.num_fit < 2 or args.num_test < 2:
        p.error("--num-fit and --num-test must be >= 2")
    if min(args.k, args.batch_size, args.restarts) < 1:
        p.error("--k, --batch-size, and --restarts must be >= 1")
    if args.steps < 0:
        p.error(f"--steps={args.steps} must be >= 0")
    return args


def sample_world(env: str, n: int, size: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """States (n, m), uint8 frames (n, 3, H, W), and observations (n, p) of `env`."""
    if env == "toy":
        pos = torch.rand(n, 2, generator=generator)
        frames = render(pos, size, dtype=torch.uint8)
        return pos, frames, frames[:, 0].flatten(1).float() / 255  # Channels are equal: keep one.
    raise ValueError(f"Unknown env {env!r}")


@torch.no_grad()
def encode(model: torch.nn.Module, frames: torch.Tensor, img_size: int, batch_size: int, device: torch.device) -> torch.Tensor:
    """uint8 frames (n, 3, H, W) -> (n, D) projected embeddings, one frame at a time step."""
    out = []
    with eval_mode(model):
        for chunk in frames.split(batch_size):
            pixels = gpu_normalize_pixels(chunk.to(device)[:, None], img_size=img_size)  # (B, 1, 3, S, S)
            emb = model.encode_pixels(pixels)[:, 0]  # (B, D) or (B, N, D)
            if emb.ndim == 3:
                emb = emb.mean(dim=1)
            out.append(emb.float().cpu())
    return torch.cat(out)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = pick_device(args.device)
    model, cfg, _ = load_world_model(args.ckpt, device)
    if isinstance(model, LeWAM):
        raise SystemExit("eval_latents.py needs a train_wm.py checkpoint; LeWAM checkpoints are not supported.")

    g = torch.Generator().manual_seed(args.seed)
    z_fit, frames_fit, x_fit = sample_world(args.env, args.num_fit, args.size, g)
    z_test, frames_test, _ = sample_world(args.env, args.num_test, args.size, g)
    h_fit = encode(model, frames_fit, cfg["img_size"], args.batch_size, device)
    h_test = encode(model, frames_test, cfg["img_size"], args.batch_size, device)
    m, d = z_fit.size(1), h_fit.size(1)
    if args.dims > d:
        raise SystemExit(f"--dims={args.dims} exceeds the representation's {d} dimensions.")
    dims = None if args.dims == 0 else args.dims
    if (dims or d) < m:
        raise SystemExit(f"{dims or d} kept dimensions cannot match {m} latents.")
    print(f"[CleanJepa Latents] env={args.env} d={d} latents={m} dims={dims or d} fit={args.num_fit} test={args.num_test}")

    hw_fit, mean, W = whiten(h_fit, eps=args.zca_eps, dims=dims)
    hw_test = (h_test - mean) @ W
    jac = local_jacobians(hw_fit, x_fit, k=args.k, ridge=args.ridge)  # (n, p, dims)
    rotation, info = fit_rotation(jac, steps=args.steps, lr=args.lr, restarts=args.restarts, generator=torch.Generator().manual_seed(args.seed + 1))

    metrics = {
        "lejepa/mcc": latent_mcc(z_test, hw_test),
        "dsreg/mcc": latent_mcc(z_test, hw_test @ rotation.T),
        "state_r2": linear_r2(h_fit, z_fit, h_test, z_test),
        "state_r2_kept": linear_r2(hw_fit, z_fit, hw_test, z_test),
        "dsreg/criterion_before": info["criterion_before"],
        "dsreg/criterion_after": info["criterion_after"],
    }
    config: dict[str, object] = {k: getattr(args, k) for k in (
        "env", "ckpt", "num_fit", "num_test", "dims", "zca_eps", "k", "ridge", "steps", "lr", "restarts", "seed",
    )}  # fmt: skip
    config["model"] = {k: cfg.get(k) for k in (
        "arch", "preset", "encoder", "rep", "head", "reg", "embed_dim", "img_size", "patch_size", "epochs", "seed",
    )}  # fmt: skip
    config["train_data"] = cfg.get("data")
    data = {"world": f"cleanjepa.{args.env}", "size": args.size, "num_latents": m}
    result = make_result(f"latents_{args.env}", metrics, config, data, device=device)
    result["rotation"] = rotation.tolist()
    for k, v in metrics.items():
        print(f"{k:28s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
