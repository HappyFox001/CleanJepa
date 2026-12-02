"""Generate a Slingshot Courier dataset in the LeWM HDF5 layout used by `recipes/train_wm.py`.

Games are simulated and rendered in batches on the GPU when available. Each game is driven by one
of three scripted pilots, so the data covers arriving and stopping, wandering, and coasting:

    pilot   (50%)  PD control towards the target or a random waypoint, with noisy gains
    wander  (35%)  smooth random thrust (an Ornstein-Uhlenbeck process)
    coast   (15%)  mostly no thrust, with occasional bursts

Row t of the file holds frame t and the thrust applied between frames t and t + 1. Each frame shows
the exhaust flame of the previous thrust. Extra columns (level, ship state, target) are stored for
analysis and are ignored by training.

Requires the `[wm]` extras (`h5py`, `hdf5plugin`, `numpy`).

Example:
  python recipes/slingshot_data.py --out data/slingshot_train.h5 --episodes 2000 --seed 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from cleanjepa.envs import slingshot as sling


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a Slingshot Courier HDF5 dataset.")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--steps", type=int, default=100, help="Physics steps per episode.")
    p.add_argument("--levels", type=str, default="1,2,3,4", help="Comma-separated levels, used in equal shares.")
    p.add_argument("--size", type=int, default=64, help="Frame height and width in pixels.")
    p.add_argument("--batch", type=int, default=500, help="Games simulated in parallel.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def scripted_actions(
    state: sling.State,
    layout: sling.Layout,
    mode: torch.Tensor,
    params: dict[str, torch.Tensor],
    gen: torch.Generator,
) -> torch.Tensor:
    """(B, 2) thrust for each game's pilot. `params` holds per-game state and is updated in place."""
    B, device = state.pos.size(0), state.pos.device
    # Pilot: PD control towards a waypoint, cancelling part of the gravity.
    reached = (state.pos - params["waypoint"]).norm(dim=-1) < 0.05
    new_waypoint = sling.WALL + 0.1 + torch.rand(B, 2, generator=gen, device=device) * (1 - 2 * sling.WALL - 0.2)
    to_target = torch.rand(B, generator=gen, device=device) < 0.6
    new_waypoint = torch.where(to_target[:, None], layout.target, new_waypoint)
    params["waypoint"] = torch.where((reached & ~to_target)[:, None], new_waypoint, params["waypoint"])
    error = params["waypoint"] - state.pos
    pd = params["kp"][:, None] * error - params["kd"][:, None] * state.vel
    pd = pd - params["gcomp"][:, None] * sling.gravity(state.pos, layout.planets) / sling.THRUST

    # Wander: a smooth random walk of the thrust.
    params["ou"] = 0.9 * params["ou"] + 0.35 * torch.randn(B, 2, generator=gen, device=device)
    # Coast: rare short bursts.
    burst = torch.rand(B, 1, generator=gen, device=device) < 0.05
    coast = torch.where(burst, torch.randn(B, 2, generator=gen, device=device), torch.zeros(B, 2, device=device))

    noise = 0.15 * torch.randn(B, 2, generator=gen, device=device)
    action = torch.where((mode == 0)[:, None], pd + noise, torch.where((mode == 1)[:, None], params["ou"], coast))
    return action.clamp(-1, 1)


@torch.no_grad()
def simulate(level: torch.Tensor, steps: int, size: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """Play one batch of (B,) games for `steps` physics steps and return per-step tensors."""
    device = level.device
    B = level.size(0)
    layout = sling.sample_layouts(level, gen, device)
    state = sling.sample_starts(layout, gen)
    mode = torch.multinomial(torch.tensor([0.5, 0.35, 0.15], device=device), B, replacement=True, generator=gen)

    def uniform(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(B, generator=gen, device=device)

    params = {
        "waypoint": layout.target.clone(),
        "kp": uniform(4.0, 12.0),
        "kd": uniform(40.0, 120.0),
        "gcomp": uniform(0.0, 1.0),
        "ou": torch.zeros(B, 2, device=device),
    }
    frames, actions, positions, velocities, crashed = [], [], [], [], []
    last_action = torch.zeros(B, 2, device=device)
    for _ in range(steps):
        frame = sling.render(state, layout, size=size, thrust=last_action, gen=gen)
        frames.append((frame * 255).round().to(torch.uint8).permute(0, 2, 3, 1))  # (B, H, W, 3)
        action = scripted_actions(state, layout, mode, params, gen)
        positions.append(state.pos)
        velocities.append(state.vel)
        crashed.append(state.crashed)
        actions.append(action)
        state = sling.step(state, layout, action)
        last_action = action
    return {
        "pixels": torch.stack(frames, dim=1),  # (B, steps, H, W, 3)
        "action": torch.stack(actions, dim=1),  # (B, steps, 2)
        "pos": torch.stack(positions, dim=1),
        "vel": torch.stack(velocities, dim=1),
        "crashed": torch.stack(crashed, dim=1),
        "target": layout.target[:, None].expand(B, steps, 2),
        "level": level[:, None].expand(B, steps),
        "mode": mode[:, None].expand(B, steps),
    }


def main() -> None:
    args = parse_args()
    try:
        import h5py
        import hdf5plugin
    except ImportError as exc:
        raise SystemExit("Install the HDF5 extras (`pip install -e '.[wm]'`) to write datasets.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(args.seed)
    levels = torch.tensor([int(x) for x in args.levels.split(",")], device=device)
    if not set(levels.tolist()) <= set(sling.LEVELS):
        raise SystemExit(f"--levels must be a subset of {sorted(sling.LEVELS)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new path.")
    n_rows = args.episodes * args.steps
    s = args.size
    t0 = time.time()
    with h5py.File(out, "w") as f:
        f.attrs["game"] = "slingshot"
        f.attrs["frameskip_hint"] = sling.FRAMESKIP
        f.attrs["seed"] = args.seed
        f.attrs["levels"] = args.levels
        cols = {
            "pixels": f.create_dataset(
                "pixels", (n_rows, s, s, 3), dtype="uint8", chunks=(1, s, s, 3), **hdf5plugin.Blosc(cname="lz4")
            ),
            "action": f.create_dataset("action", (n_rows, 2), dtype="float32"),
            "pos": f.create_dataset("pos", (n_rows, 2), dtype="float32"),
            "vel": f.create_dataset("vel", (n_rows, 2), dtype="float32"),
            "crashed": f.create_dataset("crashed", (n_rows,), dtype="bool"),
            "target": f.create_dataset("target", (n_rows, 2), dtype="float32"),
            "level": f.create_dataset("level", (n_rows,), dtype="int8"),
            "mode": f.create_dataset("mode", (n_rows,), dtype="int8"),
            "episode_idx": f.create_dataset("episode_idx", (n_rows,), dtype="int32"),
            "step_idx": f.create_dataset("step_idx", (n_rows,), dtype="int32"),
        }
        for start in range(0, args.episodes, args.batch):
            B = min(args.batch, args.episodes - start)
            # Cycle through the levels so every level gets an equal share of episodes.
            level = levels[torch.arange(start, start + B, device=device) % len(levels)]
            batch = simulate(level, args.steps, s, gen)
            rows = slice(start * args.steps, (start + B) * args.steps)
            for name, value in batch.items():
                cols[name][rows] = value.reshape(B * args.steps, *value.shape[2:]).cpu().numpy()
            episode = torch.arange(start, start + B).repeat_interleave(args.steps)
            cols["episode_idx"][rows] = episode.numpy()
            cols["step_idx"][rows] = torch.arange(args.steps).repeat(B).numpy()
            done = start + B
            print(f"[Slingshot] {done}/{args.episodes} episodes ({time.time() - t0:.1f}s)", flush=True)
    print(f"[Slingshot] wrote {n_rows} frames to {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
