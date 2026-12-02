"""Closed-loop evaluation in Slingshot Courier: plan with a world model, act in the real game.

Every policy plays the same layouts (fixed by --seed), so results are directly comparable:

    model    a recipes/train_wm.py checkpoint plans in latent space towards a goal image
    oracle   CEM with the true simulator; this is the reachable upper bound
    random   uniform random thrust
    coast    no thrust at all

At every macro step the model policy encodes the last `history_size` frames, plans with CEM, MPPI
or gradient descent, de-normalizes the first planned action block with the checkpoint's action
statistics, and applies its FRAMESKIP thrusts. An episode succeeds when the ship rests in the target
ring before the step budget runs out. Results are written as JSON; --gif also saves an animation.

Planning is the expensive part, so only unfinished games are planned for, planning runs under fp16
autocast on CUDA, and the defaults (128 samples, 10 iterations) are smaller than LeWM's 300 x 30.
Every policy uses the same settings, which the JSON output records.

Example:
  python recipes/eval_slingshot.py --policy model --ckpt runs/lewm/epoch_10.pt --planner cem --out lewm.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cleanjepa import CEMSolver, GradientPlanner, MPPISolver, gpu_normalize_pixels
from cleanjepa.envs import slingshot as sling


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop evaluation in Slingshot Courier.")
    p.add_argument("--policy", choices=["model", "oracle", "random", "coast"], required=True)
    p.add_argument("--ckpt", type=str, default=None, help="Checkpoint for --policy model.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--levels", type=str, default="1,2,3,4")
    p.add_argument("--episodes", type=int, default=50, help="Games per level.")
    p.add_argument("--budget", type=int, default=40, help="Macro steps per game.")
    p.add_argument("--horizon", type=int, default=5, help="Planning horizon in macro steps.")
    p.add_argument("--samples", type=int, default=128, help="CEM/MPPI samples per game (LeWM uses 300).")
    p.add_argument("--iters", type=int, default=10, help="Planner iterations per macro step (LeWM uses 30).")
    p.add_argument("--seed", type=int, default=1000, help="Layout seed; keep it fixed to compare policies.")
    p.add_argument("--out", type=str, default=None, help="JSON results path.")
    p.add_argument("--gif", type=str, default=None, help="Save an animation of the first games of each level.")
    return p.parse_args()


class ModelPolicy:
    """Plans in a world model's latent space and returns raw thrusts for one macro step."""

    def __init__(self, ckpt: str, planner: str, horizon: int, samples: int, iters: int, device: torch.device):
        from eval_wm import load_model_from_ckpt  # recipes/ is on sys.path when run as a script

        self.model, cfg, stats = load_model_from_ckpt(ckpt, device)
        if cfg["frameskip"] != sling.FRAMESKIP:
            raise SystemExit(f"Checkpoint frameskip={cfg['frameskip']} must equal the game's {sling.FRAMESKIP}.")
        if stats is None:
            raise SystemExit("The checkpoint has no action statistics; retrain it with the current train_wm.py.")
        self.mean, self.std = stats["mean"].to(device), stats["std"].to(device)
        self.img_size = cfg["img_size"]
        self.history = self.model.history_size
        self.action_dim = 2 * sling.FRAMESKIP
        if planner == "cem":
            self.planner = CEMSolver(self.model, horizon=horizon, num_samples=samples, topk=max(1, samples // 10), n_steps=iters)
        elif planner == "mppi":
            self.planner = MPPISolver(self.model, horizon=horizon, num_samples=samples, n_steps=iters)
        else:
            self.planner = GradientPlanner(self.model, horizon=horizon, n_steps=iters)

    def normalize_actions(self, raw: torch.Tensor) -> torch.Tensor:
        """(B, T, FRAMESKIP, 2) raw thrusts -> (B, T, 2 * FRAMESKIP) normalized blocks."""
        return ((raw - self.mean) / self.std).flatten(2)

    @torch.no_grad()
    def act(self, frames: list[torch.Tensor], blocks: list[torch.Tensor], goal: torch.Tensor) -> torch.Tensor:
        """frames: uint8 (B, H, W, 3) history; blocks: raw (B, FRAMESKIP, 2) thrusts between frames."""
        H = min(len(frames), self.history)
        pixels = torch.stack(frames[-H:], dim=1).permute(0, 1, 4, 2, 3)  # (B, H, 3, h, w)
        pixels = gpu_normalize_pixels(pixels, img_size=self.img_size)
        past = None
        if H > 1:
            past = self.normalize_actions(torch.stack(blocks[-(H - 1) :], dim=1))
        with torch.autocast(device_type=pixels.device.type, dtype=torch.float16, enabled=pixels.is_cuda):
            plan = self.planner.plan(pixels, goal, self.action_dim, past_actions=past)  # (B, horizon, A)
        plan = plan.float()
        first = plan[:, 0].view(-1, sling.FRAMESKIP, 2)
        return (first * self.std + self.mean).clamp(-1, 1)


def draw_trails(frames: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Overlay fading mint dots of past ship positions on (T, 3, S, S) frames; positions: (T, 2)."""
    T, _, S, _ = frames.shape
    out = frames.clone()
    coords = (torch.arange(S, device=frames.device) + 0.5) / S
    color = torch.tensor(sling.TARGET, device=frames.device).view(3, 1, 1)
    for t in range(1, T):
        past = positions[max(0, t - 24) : t]
        age = torch.arange(len(past), 0, -1, device=frames.device).float()
        d = ((coords.view(1, 1, S) - past[:, 0, None, None]).square() + ((1 - coords).view(1, S, 1) - past[:, 1, None, None]).square()).sqrt()
        alpha = ((0.006 - d) * S + 0.5).clamp(0, 1) * (0.55 * (1 - age / 25))[:, None, None]
        alpha = alpha.amax(dim=0)
        out[t] = out[t] * (1 - alpha) + alpha * color
    return out


def save_gif(path: str, videos: list[torch.Tensor], fps: int = 12) -> None:
    """Tile (T, 3, S, S) videos side by side into an animated GIF (needs Pillow, from the [viz] extra)."""
    from PIL import Image

    T = max(v.size(0) for v in videos)
    padded = [torch.cat([v, v[-1:].expand(T - v.size(0), -1, -1, -1)]) for v in videos]
    strip = torch.cat(padded, dim=3)  # (T, 3, S, n * S)
    images = [Image.fromarray((f.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()) for f in strip]
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    levels = [int(x) for x in args.levels.split(",")]
    # Layouts and starts use their own generator, so every policy sees exactly the same games.
    world_gen = torch.Generator(device=device).manual_seed(args.seed)
    level = torch.tensor(levels, device=device).repeat_interleave(args.episodes)
    layout = sling.sample_layouts(level, world_gen, device)
    state = sling.sample_starts(layout, world_gen)
    B = level.size(0)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 1)

    policy = None
    if args.policy == "model":
        if not args.ckpt:
            raise SystemExit("--policy model needs --ckpt.")
        policy = ModelPolicy(args.ckpt, args.planner, args.horizon, args.samples, args.iters, device)
        goal_frame = sling.render(sling.goal_state(layout), layout, size=64)
        goal = gpu_normalize_pixels(goal_frame[:, None], img_size=policy.img_size)

    def observe(s: sling.State, thrust: torch.Tensor) -> torch.Tensor:
        return (sling.render(s, layout, size=64, thrust=thrust, gen=noise_gen) * 255).round().byte().permute(0, 2, 3, 1)

    last = torch.zeros(B, 2, device=device)
    frames, blocks = [observe(state, last)], []
    success = torch.zeros(B, dtype=torch.bool, device=device)
    steps_to_success = torch.full((B,), -1, device=device)
    fuel = torch.zeros(B, device=device)
    record = args.gif is not None
    gif_idx = torch.tensor([levels.index(lv) * args.episodes for lv in levels], device=device)
    video_states, video_thrusts = [], []
    t0 = time.time()
    for t in range(args.budget):
        active = ~(success | state.crashed)
        if args.policy == "model":
            # Plan only for games that are still running; finished games do not act anyway.
            idx = active.nonzero().squeeze(1)
            block = torch.zeros(B, sling.FRAMESKIP, 2, device=device)
            block[idx] = policy.act([f[idx] for f in frames], [b[idx] for b in blocks], goal[idx])
        elif args.policy == "oracle":
            block = sling.oracle_action(state, layout, noise_gen)[:, None].expand(-1, sling.FRAMESKIP, -1)
        elif args.policy == "random":
            block = torch.rand(B, sling.FRAMESKIP, 2, generator=noise_gen, device=device) * 2 - 1
        else:
            block = torch.zeros(B, sling.FRAMESKIP, 2, device=device)
        # Finished games stop acting, so a success is never undone by later thrust.
        block = block * active[:, None, None]
        for i in range(sling.FRAMESKIP):
            state = sling.step(state, layout, block[:, i])
            if record:
                video_states.append(sling.State(state.pos[gif_idx], state.vel[gif_idx], state.crashed[gif_idx]))
                video_thrusts.append(block[gif_idx, i])
        fuel += block.norm(dim=-1).clamp(max=1).sum(dim=1) * sling.THRUST
        newly = sling.is_success(state, layout) & ~success
        steps_to_success = torch.where(newly, torch.full_like(steps_to_success, t + 1), steps_to_success)
        success |= newly
        last = block[:, -1]
        frames.append(observe(state, last))
        blocks.append(block)
        frames, blocks = frames[-8:], blocks[-8:]
        if not (~(success | state.crashed)).any():
            break

    results = {
        "policy": args.policy,
        "planner": args.planner if args.policy == "model" else None,
        "ckpt": args.ckpt,
        "seed": args.seed,
        "episodes_per_level": args.episodes,
        "budget": args.budget,
        "horizon": args.horizon,
        "samples": args.samples,
        "iters": args.iters,
        "seconds": round(time.time() - t0, 1),
        "levels": {},
    }
    for lv in levels:
        m = level == lv
        solved = steps_to_success[m & success].float()
        results["levels"][sling.LEVELS[lv]] = {
            "success_rate": round(success[m].float().mean().item(), 4),
            "crash_rate": round(state.crashed[m].float().mean().item(), 4),
            "mean_steps_when_solved": round(solved.mean().item(), 2) if len(solved) else None,
            "mean_delta_v": round(fuel[m].mean().item(), 4),
        }
    results["success_rate"] = round(success.float().mean().item(), 4)
    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")

    if record:
        sub = layout.index(gif_idx)
        frames_hd = torch.stack(
            [sling.render(s, sub, size=192, thrust=th) for s, th in zip(video_states[::2], video_thrusts[::2], strict=True)]
        )  # (T, n, 3, S, S)
        positions = torch.stack([s.pos for s in video_states[::2]])  # (T, n, 2)
        videos = [draw_trails(frames_hd[:, i], positions[:, i]) for i in range(len(levels))]
        save_gif(args.gif, videos)
        print(f"[Slingshot] saved {args.gif}")


if __name__ == "__main__":
    main()
