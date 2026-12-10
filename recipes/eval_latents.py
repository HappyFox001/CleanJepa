"""Recovery of a world's true state from a frozen world-model encoder: DSReg and SplitJEPA.

Loads a `train_wm.py` checkpoint or `cleanjepa/v2` bundle, renders frames of a planning world at random known states, and
encodes them. On one set of samples it whitens the representation and fits two rotations of it
(`cleanjepa.disentangle`), each without labels:
  DSReg      local Jacobians of the frames with respect to the representation, then the rotation
             that makes them sparsest; it targets one coordinate per latent.
  SplitJEPA  matched pairs of frames that share the invariant part of the state and redraw the
             variant part; the eigenvectors of the covariance of their differences split the
             representation into an invariant and a variant block.
On held-out samples it reports how well the coordinates recover the true state before the rotations
(the whitened LeJEPA representation) and after each.

Worlds (`--env`):
  toy   The toy square world (`cleanjepa.worlds.toy`): state `pos = (x, y)`, uniform on [0, 1]^2;
        the observations are the rendered frames, one channel (all three are equal), flattened.
        SplitJEPA's split treats one axis as invariant (`--invariant`, default `x`) and the other
        as variant: a matched pair shares the square's column and redraws its row (or the reverse).
  grid9-<level>
        A Grid9 level (`cleanjepa.worlds.grid9`), L0-L5. The states are uniform start states
        (`Grid9World.reset`): the agent on a free cell and, on L3, the block on an interior cell
        (rows and columns 1-7) other than the agent's. The observations are the rendered 72x72 RGB
        frames, flattened. The latents and matched pairs per level:
          L0, L1, L4, L5  `(agent_row, agent_col)`. L4's slips and L5's hidden wind are not part of
                          the rendered state. A pair shares the agent's row (`--invariant row`, the
                          default) or column (`col`) and redraws the other uniformly over the cells
                          that keep the agent off a wall (L1's maze).
          L2              `(agent_row, agent_col, square_row, square_col)`: the agent and the drifting
                          red square's top-left corner, in cells. A pair shares the agent's cell and
                          redraws the distractors (the square and the background colour offsets), so
                          the invariant block is the agent (`--invariant agent`, the only choice);
                          the colour offsets are a nuisance outside the latents.
          L3              `(agent_row, agent_col, block_row, block_col)`. A pair shares the rows of
                          both the agent and the block (`--invariant row`) or their columns (`col`)
                          and redraws the other two uniformly until the agent is off the block.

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
  `dsreg_trained/mcc`         only for checkpoints trained with `train_wm.py --dsreg`: MCC of the
                              coordinates of the trained DSReg head (its running ZCA whitening of all
                              D dimensions, then its rotation), matching each latent to a distinct
                              coordinate out of D, as with `--dims 0`.
  `splitjepa_trained/<metric>` only for checkpoints trained with `train_wm.py --splitjepa`: the same
                              block metrics on the embedding, with the trained `z_H` head (its first
                              `split_invariant` dimensions) as the invariant block and the matched
                              axis of training as the default `--invariant`.
  `splitjepa/<metric>`, `lejepa/<metric>`
                              SplitJEPA's block recovery (`block_recovery`) after and before its
                              rotation, with the first coordinate(s) as the invariant block:
                              `invariant_r2`, `variant_r2`, `a12_fro` and `a21_fro` (cross-block
                              leakage), `block_purity`, `global_r2`. The invariant block holds as
                              many coordinates as there are invariant latents.

Differences from the official DSReg code (kunwuz/dsreg, commit 7e82379):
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

Differences from the official SplitJEPA code (splitjepa/splitjepa.github.io, commit de705fc):
  - This recipe is the post-hoc block recovery (`simulation/splitjepa.py`). The two-head training
    objective (`robot/hl_maniskill`) is `train_wm.py --splitjepa`, whose trained heads this recipe
    scores as `splitjepa_trained/*`.
  - The encoder is a `train_wm.py` world model rather than the paper's synthetic LeJEPA encoder,
    and the invariant/variant split is one of the world's position axes (or, on Grid9 L2, the
    agent against the distractors), not Gaussian latents observed through a coupling flow.
  - The whitening is shared with DSReg and fitted on `--num-fit` samples (the official code uses
    separate draws of 30,000 for whitening and for pairs); `--dims` applies to it as above. The
    official `zca_eps` is 1e-5, the default `--zca-eps` here 1e-6.
  - The affine probe of `block_recovery` is fitted on the `--num-fit` whitening samples and scored
    on `--num-test` held-out samples; the official `evaluate` fits it on a separate draw of 15,000
    (`num_probe_train`) and scores it on 15,000 (`num_probe_test`).

Example:
  python recipes/eval_latents.py --env toy --ckpt runs/toy/epoch_30.pt --out runs/toy/latents.json
  python recipes/eval_latents.py --env grid9-l2 --ckpt runs/grid9_l2/epoch_10.pt --out runs/grid9_l2/latents.json
"""

from __future__ import annotations

import argparse

import torch

from cleanjepa import import_encoder_modules, pick_device
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.disentangle import (
    block_recovery,
    fit_block_rotation,
    fit_rotation,
    latent_mcc,
    linear_r2,
    local_jacobians,
    whiten,
)
from cleanjepa.hub import load_world_model_for_eval
from cleanjepa.models import LeWAM
from cleanjepa.results import make_result, write_result
from cleanjepa.utils import eval_mode
from cleanjepa.worlds.grid9 import GRID, LEVELS, Grid9World
from cleanjepa.worlds.toy import render

AXES = ("x", "y")
GRID9_ENVS = tuple(f"grid9-{level}" for level in LEVELS)


def latent_names(env: str) -> tuple[str, ...]:
    """The true latents of `env`, in the column order of `sample_world`'s states."""
    if env == "toy":
        return AXES
    level = env.removeprefix("grid9-")
    extra = {"l2": ("square_row", "square_col"), "l3": ("block_row", "block_col")}.get(level, ())
    return ("agent_row", "agent_col", *extra)


def invariant_choices(env: str) -> tuple[str, ...]:
    """The `--invariant` values of `env`; the first is the default."""
    return AXES if env == "toy" else ("agent",) if env == "grid9-l2" else ("row", "col")


def invariant_latents(env: str, invariant: str) -> list[int]:
    """Indices of the latents a matched pair shares."""
    names = latent_names(env)
    if invariant == "agent":
        return [names.index("agent_row"), names.index("agent_col")]
    if env == "toy":
        return [names.index(invariant)]
    return [i for i, name in enumerate(names) if name.endswith(f"_{invariant}")]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="State recovery from a frozen encoder: DSReg and SplitJEPA.")
    p.add_argument("--env", choices=("toy", *GRID9_ENVS), default="toy")
    p.add_argument("--ckpt", type=str, required=True,
                   help="train_wm.py `.pt` checkpoint, cleanjepa/v2 bundle, or Hub repo ID.")  # fmt: skip
    p.add_argument(
        "--encoder-module", action="append", default=[], metavar="MODULE",
        help="Import MODULE before building the model, for an encoder it registers with register_encoder (repeatable).",
    )  # fmt: skip
    p.add_argument("--num-fit", type=int, default=1024, help="Samples the whitening and the rotation are fitted on.")
    p.add_argument("--num-test", type=int, default=4096, help="Held-out samples the metrics are computed on.")
    p.add_argument("--dims", type=int, default=None, help="Whitened directions kept (default: the number of latents; 0: all).")
    p.add_argument("--zca-eps", type=float, default=1e-6, help="Floor for the covariance eigenvalues.")
    p.add_argument("--k", type=int, default=32, help="Nearest neighbours per local Jacobian.")
    p.add_argument("--ridge", type=float, default=1e-3, help="Ridge penalty of the local regressions.")
    p.add_argument("--steps", type=int, default=3000, help="Adam steps per restart.")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--restarts", type=int, default=12, help="Rotation starts, the identity included.")
    p.add_argument("--num-pairs", type=int, default=1024, help="SplitJEPA: matched pairs the block rotation is fitted on.")
    p.add_argument("--invariant", type=str, default=None,
                   help="The part of the state a matched pair shares (SplitJEPA): toy x|y (default: the "
                        "checkpoint's training axis, else x); grid9 row|col (default row); grid9-l2 agent.")  # fmt: skip
    p.add_argument("--size", type=int, default=16, help="toy: rendered frame size (resized to the model's).")
    p.add_argument("--batch-size", type=int, default=256, help="Frames encoded at once.")
    p.add_argument("--seed", type=int, default=0, help="Seeds the states (and, as seed + 1, the rotation starts).")
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--out", type=str, default=None, help="Optional cleanjepa.result/v1 JSON output path.")
    args = p.parse_args(argv)
    choices = invariant_choices(args.env)
    if args.invariant is None and args.env != "toy":  # toy's default comes from the checkpoint (main).
        args.invariant = choices[0]
    if args.invariant is not None and args.invariant not in choices:
        p.error(f"--invariant={args.invariant} must be one of {'|'.join(choices)} for --env {args.env}")
    if args.dims is None:
        args.dims = len(latent_names(args.env))
    if args.dims < 0:
        p.error(f"--dims={args.dims} must be >= 0")
    if min(args.num_fit, args.num_test, args.num_pairs) < 2:
        p.error("--num-fit, --num-test, and --num-pairs must be >= 2")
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
    if env in GRID9_ENVS:
        world = Grid9World(env.removeprefix("grid9-"), n, generator).reset()
        state = [world.agent.float()]
        if world.level == "l2":
            state.append(world.slow)
        if world.level == "l3":
            state.append(world.block.float())
        frames = world.render()
        return torch.cat(state, dim=1), frames, frames.flatten(1).float() / 255
    raise ValueError(f"Unknown env {env!r}")


def sample_pairs(env: str, n: int, size: int, invariant: str, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Matched uint8 frames (n, 3, H, W) x 2 that share the invariant part of the state."""
    if env == "toy":
        pos_a = torch.rand(n, 2, generator=generator)
        pos_b = torch.rand(n, 2, generator=generator)
        axis = AXES.index(invariant)
        pos_b[:, axis] = pos_a[:, axis]
        return render(pos_a, size, dtype=torch.uint8), render(pos_b, size, dtype=torch.uint8)
    if env in GRID9_ENVS:
        a, b = grid9_pairs(env.removeprefix("grid9-"), n, invariant, generator)
        return a.render(), b.render()
    raise ValueError(f"Unknown env {env!r}")


def grid9_pairs(level: str, n: int, invariant: str, generator: torch.Generator) -> tuple[Grid9World, Grid9World]:
    """Matched Grid9 worlds, B = n each (the protocol of each level is in the module docstring)."""
    a = Grid9World(level, n, generator).reset()
    if level == "l2":  # Same agent cell, fresh distractors.
        b = Grid9World(level, n, generator).reset()
        b.agent = a.agent.clone()
        return a, b
    b = a.clone()
    other = 1 - ("row", "col").index(invariant)
    redraw = torch.ones(n, dtype=torch.bool)
    while redraw.any():  # Uniform over the valid variant coordinates, by rejection.
        k = int(redraw.sum())
        b.agent[redraw, other] = torch.randint(0, GRID, (k,), generator=generator)
        if level == "l3":
            b.block[redraw, other] = torch.randint(1, GRID - 1, (k,), generator=generator)
        redraw = b.walls[b.agent[:, 0], b.agent[:, 1]]
        if level == "l3":
            redraw = redraw | (b.agent == b.block).all(dim=1)
    return a, b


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
    import_encoder_modules(args.encoder_module)
    model, cfg, _ = load_world_model_for_eval(args.ckpt, device)
    if isinstance(model, LeWAM):
        raise SystemExit("eval_latents.py needs a train_wm.py checkpoint; LeWAM checkpoints are not supported.")
    if args.invariant is None:
        # A SplitJEPA checkpoint is scored on the axis its matched pairs shared in training.
        args.invariant = AXES[cfg.get("split_pair_axis", 0)] if cfg.get("splitjepa") else "x"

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
    # The Jacobians and the rotation fit run on `device`: with pixel observations (p = 15552 on
    # Grid9) every Adam step touches a (restarts, n, p, dims) tensor.
    jac = local_jacobians(hw_fit.to(device), x_fit.to(device), k=args.k, ridge=args.ridge)  # (n, p, dims)
    rotation, info = fit_rotation(jac, steps=args.steps, lr=args.lr, restarts=args.restarts, generator=torch.Generator().manual_seed(args.seed + 1))
    rotation = rotation.cpu()

    # SplitJEPA: the pair differences of the same whitened representation give the block rotation.
    frames_a, frames_b = sample_pairs(args.env, args.num_pairs, args.size, args.invariant, g)
    ha = (encode(model, frames_a, cfg["img_size"], args.batch_size, device) - mean) @ W
    hb = (encode(model, frames_b, cfg["img_size"], args.batch_size, device) - mean) @ W
    block_rotation = fit_block_rotation(ha, hb)
    inv = invariant_latents(args.env, args.invariant)
    order = [*inv, *(i for i in range(m) if i not in inv)]  # Invariant latents first.
    zo_fit, zo_test = z_fit[:, order], z_test[:, order]

    metrics = {
        "lejepa/mcc": latent_mcc(z_test, hw_test),
        "dsreg/mcc": latent_mcc(z_test, hw_test @ rotation.T),
        "state_r2": linear_r2(h_fit, z_fit, h_test, z_test),
        "state_r2_kept": linear_r2(hw_fit, z_fit, hw_test, z_test),
        "dsreg/criterion_before": info["criterion_before"],
        "dsreg/criterion_after": info["criterion_after"],
    }
    head = getattr(model, "dsreg_head", None)
    if head is not None:
        with torch.no_grad():
            trained = head.whiten(h_test.to(head.mean.device)) @ head.rotation().T
        metrics["dsreg_trained/mcc"] = latent_mcc(z_test, trained.cpu())
    d_h = getattr(model, "split_invariant", 0)
    if d_h:
        for k, v in block_recovery(zo_fit, h_fit, zo_test, h_test, num_invariant=len(inv), h_invariant=d_h).items():
            metrics[f"splitjepa_trained/{k}"] = v
    for name, rot in (("lejepa", None), ("splitjepa", block_rotation)):
        fit, test = (hw_fit, hw_test) if rot is None else (hw_fit @ rot, hw_test @ rot)
        for k, v in block_recovery(zo_fit, fit, zo_test, test, num_invariant=len(inv)).items():
            metrics[f"{name}/{k}"] = v
    config: dict[str, object] = {k: getattr(args, k) for k in (
        "env", "ckpt", "num_fit", "num_test", "dims", "zca_eps", "k", "ridge", "steps", "lr", "restarts", "num_pairs",
        "invariant", "seed",
    )}  # fmt: skip
    config["model"] = {k: cfg.get(k) for k in (
        "arch", "preset", "encoder", "rep", "head", "reg", "embed_dim", "img_size", "patch_size", "epochs", "seed",
        "dsreg", "splitjepa", "split_invariant", "split_pair_axis",
    )}  # fmt: skip
    config["train_data"] = cfg.get("data")
    if args.env == "toy":
        kind, world, size = "latents_toy", "cleanjepa.toy", args.size
    else:
        kind, world, size = "latents_grid9", f"cleanjepa.grid9.{args.env.removeprefix('grid9-')}", frames_fit.size(-1)
    data = {"world": world, "size": size, "num_latents": m, "latents": list(latent_names(args.env))}
    result = make_result(kind, metrics, config, data, device=device)
    result["rotation"] = rotation.tolist()
    result["block_rotation"] = block_rotation.tolist()
    for k, v in metrics.items():
        print(f"{k:28s} {v:.4f}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
