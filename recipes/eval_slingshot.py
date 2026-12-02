"""World-model evaluation in Slingshot Courier (`cleanjepa.envs.slingshot`).

Two protocols, both on games fixed by `--seed` (layouts and starts come from a CPU generator, so
they do not depend on the device):

1. Closed-loop planning (LeWM-style MPC). Every policy plays the same `--episodes` games per level:

       model    a `recipes/train_wm.py` checkpoint plans in latent space towards a goal frame
       oracle   CEM with the true simulator (`slingshot.oracle_action`), a strong reference
       random   uniform random thrust
       coast    no thrust at all

   At every macro step the model policy encodes the last `history_size` frames, plans `--horizon`
   macro steps with CEM, MPPI, or gradient descent, maps the first planned action block back to raw
   thrust with the checkpoint's action statistics, and applies its FRAMESKIP thrusts in the game.
   A game succeeds when the ship rests in the target ring (`slingshot.is_success`) before the
   `--budget` macro steps run out; a finished or crashed game stops acting.

   Metrics per policy and level: `success_rate`, `crash_rate`, `reached_rate` (the ship came
   within the success distance at some macro step, at any speed), `final_dist_mean`, `steps_mean`
   (macro steps until success, a crash, or the budget), and `delta_v_mean` (total thrust used).
   `reached_rate` well above `success_rate` means the policy finds the target but does not stop:
   the goal frame shows the ship at rest, but one frame cannot show velocity, so the goal cost
   alone does not ask the model to stop.

2. Surprise on impossible transitions (violation of expectation, as in LeWM). For
   `--surprise-episodes` games per level, the ship flies `history_size` macro steps under random
   thrust; the next frame is either the true one or the same game with the ship teleported by
   `--surprise-offset` (`slingshot.with_teleport`). Both versions share the frames before the
   jump, the actions, and the star flicker. The surprise of the next frame is the model's one-step
   latent prediction error (`cleanjepa.evaluation.surprise_scores`); `surprise/auc` is the ROC AUC
   of teleported against true frames (0.5 is chance).

Results use the `cleanjepa.result/v1` format. Without `--ckpt` only the baselines run, and the
surprise test is skipped. Planning runs under fp16 autocast on CUDA. The model and the planner use
the global PyTorch RNG, seeded with `--seed`.

The game has no official counterpart. Differences from LeWM's evaluation: smaller default planner
budgets (128 samples x 10 iterations instead of 300 x 30), and the game is rendered by this module
instead of loaded from a benchmark.

Pipeline:
  python recipes/slingshot_data.py --out data/slingshot/train.h5 --episodes 2000 --size 64 --seed 0
  python recipes/train_wm.py --data data/slingshot/train.h5 --frameskip 5 --img-size 64 \\
      --patch-size 8 --epochs 10 --save-dir runs/slingshot
  python recipes/eval_slingshot.py --ckpt runs/slingshot/epoch_10.pt --size 64 \\
      --out runs/slingshot/eval.json
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable

import torch

from cleanjepa import gpu_normalize_pixels
from cleanjepa.checkpoint import load_world_model
from cleanjepa.envs import slingshot as sling
from cleanjepa.evaluation import roc_auc, surprise_scores
from cleanjepa.planners import build_planner
from cleanjepa.results import make_result, write_result

# policy(state, frames, blocks, active) -> (B, FRAMESKIP, 2) raw thrusts for the next macro step.
Policy = Callable[[sling.State, list[torch.Tensor], list[torch.Tensor], torch.Tensor], torch.Tensor]
BASELINES = ("oracle", "random", "coast")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="World-model evaluation in Slingshot Courier.")
    p.add_argument("--ckpt", type=str, default=None, help="train_wm.py checkpoint; omit to run only the baselines.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    p.add_argument("--baselines", type=str, default=",".join(BASELINES), help="Comma-separated, or 'none'.")
    p.add_argument("--levels", type=str, default="1,2,3,4")
    p.add_argument("--episodes", type=int, default=50, help="Planning games per level.")
    p.add_argument("--budget", type=int, default=40, help="Macro steps per game.")
    p.add_argument("--horizon", type=int, default=5, help="Planning horizon in macro steps.")
    p.add_argument("--samples", type=int, default=128, help="CEM/MPPI samples per game (LeWM uses 300).")
    p.add_argument("--iters", type=int, default=10, help="Planner iterations per macro step (LeWM uses 30).")
    p.add_argument("--oracle-horizon", type=int, default=8, help="Oracle CEM horizon in macro steps.")
    p.add_argument("--oracle-samples", type=int, default=256, help="Oracle CEM samples per game.")
    p.add_argument("--oracle-iters", type=int, default=6, help="Oracle CEM iterations per macro step.")
    p.add_argument("--surprise-episodes", type=int, default=50, help="Surprise games per level (0 skips).")
    p.add_argument("--surprise-offset", type=float, default=0.15, help="Teleport distance in field units.")
    p.add_argument("--size", type=int, default=64, help="Rendered frame size; use the training data's size.")
    p.add_argument("--seed", type=int, default=1000, help="Game seed; keep it fixed to compare policies.")
    p.add_argument("--out", type=str, default=None, help="cleanjepa.result/v1 JSON path.")
    p.add_argument("--gif", type=str, default=None, help="Animate the first game of each level (needs Pillow).")
    args = p.parse_args()
    args.levels = [int(x) for x in args.levels.split(",")]
    if not set(args.levels) <= set(sling.LEVELS):
        p.error(f"--levels must be a subset of {sorted(sling.LEVELS)}")
    args.baselines = [] if args.baselines == "none" else args.baselines.split(",")
    if not set(args.baselines) <= set(BASELINES):
        p.error(f"--baselines must be a subset of {BASELINES} or 'none'")
    return args


def to_uint8(frames: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) float frames in [0, 1] -> (B, H, W, 3) uint8, as stored by slingshot_data.py."""
    return (frames * 255).round().to(torch.uint8).permute(0, 2, 3, 1)


def model_inputs(frames: torch.Tensor, img_size: int) -> torch.Tensor:
    """(B, T, H, W, 3) uint8 frames -> (B, T, 3, img_size, img_size) normalized model inputs."""
    return gpu_normalize_pixels(frames.permute(0, 1, 4, 2, 3), img_size=img_size)


class ModelPolicy:
    """MPC with a world model: plan from the frame history to the goal frame, act the first block.

    Args:
        model: Trained JEPAWorldModel with `frameskip = slingshot.FRAMESKIP` actions (A = 10).
        planner: CEMSolver, MPPISolver, or GradientPlanner built on `model`.
        goal: (B, 1, 3, img_size, img_size) normalized goal frames.
        act_mean, act_std: (2,) training statistics of the raw thrust (planners use normalized actions).
        img_size: The model's input size; rendered frames are resized to it.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        planner: object,
        goal: torch.Tensor,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        img_size: int,
    ):
        self.model, self.planner, self.goal = model, planner, goal
        self.mean, self.std = act_mean.to(goal.device), act_std.to(goal.device)
        self.img_size = img_size

    def normalize(self, raw: torch.Tensor) -> torch.Tensor:
        """(B, T, FRAMESKIP, 2) raw thrusts -> (B, T, 2 * FRAMESKIP) normalized blocks.

        Row-major flattening matches `HDF5TrajectoryDataset`, which reshapes (T * frameskip, 2)
        rows to (T, frameskip * 2).
        """
        return ((raw - self.mean) / self.std).flatten(2)

    @torch.no_grad()
    def __call__(
        self, state: sling.State, frames: list[torch.Tensor], blocks: list[torch.Tensor], active: torch.Tensor
    ) -> torch.Tensor:
        B, device = active.size(0), active.device
        out = torch.zeros(B, sling.FRAMESKIP, 2, device=device)
        idx = active.nonzero().squeeze(1)  # Plan only for games that are still running.
        if len(idx) == 0:
            return out
        # Before `history_size` frames exist, plan from the frames seen so far (the model takes any
        # context length up to its history size).
        H = min(len(frames), self.model.history_size)
        pixels = model_inputs(torch.stack(frames[-H:], dim=1)[idx], self.img_size)  # (b, H, 3, h, w)
        past = self.normalize(torch.stack(blocks[-(H - 1) :], dim=1)[idx]) if H > 1 else None  # (b, H - 1, A)
        action_dim = 2 * sling.FRAMESKIP
        # PyTorch 2.1 rejects float16 for CPU autocast even when it is disabled, so CPU names bfloat16.
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            plan = self.planner.plan(pixels, self.goal[idx], action_dim, past_actions=past)  # (b, horizon, A)
        first = plan[:, 0].float().view(-1, sling.FRAMESKIP, 2)
        out[idx] = (first * self.std + self.mean).clamp(-1, 1)
        return out


@torch.no_grad()
def play(
    policy: Policy,
    layout: sling.Layout,
    start: sling.State,
    budget: int,
    size: int,
    render_seed: int,
    record: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run `policy` in the true game for at most `budget` macro steps.

    Args:
        layout, start: B games.
        render_seed: Seed of the star flicker, so every policy sees the same flicker sequence.
        record: Optional game indices whose physics steps are kept for an animation.

    Returns:
        success, crashed, reached (B,) bool; final_dist, delta_v (B,) float; steps (B,) long; and,
        with `record`, `video` as a list of (State, thrust) pairs per physics step.
    """
    device = start.pos.device
    B = start.pos.size(0)
    render_gen = torch.Generator().manual_seed(render_seed)
    state = start
    last = torch.zeros(B, 2, device=device)
    frames = [to_uint8(sling.render(state, layout, size, thrust=last, gen=render_gen))]
    blocks: list[torch.Tensor] = []
    success = sling.is_success(state, layout)
    reached = (state.pos - layout.target).norm(dim=-1) < sling.SUCCESS_DISTANCE
    steps = torch.zeros(B, dtype=torch.long, device=device)
    delta_v = torch.zeros(B, device=device)
    video = []
    for _ in range(budget):
        active = ~(success | state.crashed)
        if not active.any():
            break
        block = policy(state, frames, blocks, active) * active[:, None, None]  # (B, FRAMESKIP, 2)
        for i in range(sling.FRAMESKIP):
            state = sling.step(state, layout, block[:, i])
            if record is not None:
                video.append((sling.State(state.pos[record], state.vel[record], state.crashed[record]), block[record, i]))
        delta_v += block.norm(dim=-1).clamp(max=1).sum(dim=1) * sling.THRUST
        steps += active.long()
        success |= sling.is_success(state, layout)
        reached |= (state.pos - layout.target).norm(dim=-1) < sling.SUCCESS_DISTANCE
        last = block[:, -1]
        frames = (frames + [to_uint8(sling.render(state, layout, size, thrust=last, gen=render_gen))])[-8:]
        blocks = (blocks + [block])[-8:]
    final_dist = (state.pos - layout.target).norm(dim=-1)
    out = {"success": success, "crashed": state.crashed, "reached": reached, "final_dist": final_dist,
           "delta_v": delta_v, "steps": steps}  # fmt: skip
    if record is not None:
        out["video"] = video
    return out


def summarize(name: str, out: dict[str, torch.Tensor], level: torch.Tensor, levels: list[int]) -> dict[str, float]:
    """Per-level and overall metrics named `{name}/{level}/{metric}` and `{name}/{metric}`."""
    metrics = {}
    for tag, mask in [(sling.LEVELS[lv], level == lv) for lv in levels] + [(None, torch.ones_like(level, dtype=torch.bool))]:
        prefix = f"{name}/{tag}" if tag else name
        metrics.update({
            f"{prefix}/success_rate": out["success"][mask].float().mean().item(),
            f"{prefix}/crash_rate": out["crashed"][mask].float().mean().item(),
            f"{prefix}/reached_rate": out["reached"][mask].float().mean().item(),
            f"{prefix}/final_dist_mean": out["final_dist"][mask].mean().item(),
            f"{prefix}/steps_mean": out["steps"][mask].float().mean().item(),
            f"{prefix}/delta_v_mean": out["delta_v"][mask].mean().item(),
        })  # fmt: skip
    return metrics


@torch.no_grad()
def teleport_pairs(
    layout: sling.Layout, start: sling.State, history: int, size: int, offset: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True and teleported clips of `history + 1` frames that differ only in the last frame.

    The ship flies `history` macro steps under uniform random thrust; in the teleported clip it is
    moved by `offset` in a random direction right before the last frame is rendered.

    Returns:
        true and teleported frames, each (B, history + 1, H, W, 3) uint8, and the raw thrusts
        (B, history, FRAMESKIP, 2), where thrusts[:, t] moves frame t to frame t + 1.
    """
    B, device = start.pos.size(0), start.pos.device
    gen = torch.Generator().manual_seed(seed)
    thrust = (torch.rand(B, history, sling.FRAMESKIP, 2, generator=gen) * 2 - 1).to(device)
    angle = (torch.rand(B, generator=gen) * 2 * math.pi).to(device)
    jump = offset * torch.stack([angle.cos(), angle.sin()], dim=-1)  # (B, 2)

    states = [start]
    for t in range(history):
        states.append(sling.macro_step(states[-1], layout, thrust[:, t]))
    jumped = sling.with_teleport(states[-1], jump)

    def clip(final: sling.State) -> torch.Tensor:
        # The same seed gives both clips the same star flicker.
        render_gen = torch.Generator().manual_seed(seed + 1)
        frames = []
        for t, s in enumerate(states[:-1] + [final]):
            last = thrust[:, t - 1, -1] if t > 0 else torch.zeros(B, 2, device=device)
            frames.append(to_uint8(sling.render(s, layout, size, thrust=last, gen=render_gen)))
        return torch.stack(frames, dim=1)

    return clip(states[-1]), clip(jumped), thrust


def draw_trails(frames: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Overlay fading mint dots of past ship positions on (T, 3, S, S) frames; positions: (T, 2)."""
    T, _, S, _ = frames.shape
    out = frames.clone()
    coords = (torch.arange(S, device=frames.device) + 0.5) / S
    color = torch.tensor(sling.TARGET, device=frames.device).view(3, 1, 1)
    for t in range(1, T):
        past = positions[max(0, t - 24) : t]
        age = torch.arange(len(past), 0, -1, device=frames.device).float()
        dx = coords.view(1, 1, S) - past[:, 0, None, None]
        dy = (1 - coords).view(1, S, 1) - past[:, 1, None, None]
        d = (dx.square() + dy.square()).sqrt()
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
    levels = args.levels
    world_gen = torch.Generator().manual_seed(args.seed)
    level = torch.tensor(levels).repeat_interleave(args.episodes).to(device)  # (B,)
    layout = sling.sample_layouts(level, world_gen, device)
    start = sling.sample_starts(layout, world_gen)
    record = torch.arange(len(levels), device=device) * args.episodes if args.gif else None

    config: dict[str, object] = {k: getattr(args, k) for k in (
        "ckpt", "planner", "baselines", "levels", "episodes", "budget", "horizon", "samples", "iters", "oracle_horizon",
        "oracle_samples", "oracle_iters", "surprise_episodes", "surprise_offset", "size", "seed",
    )}  # fmt: skip
    policies: dict[str, Policy] = {}
    model = None
    if args.ckpt is not None:
        model, cfg, action_stats = load_world_model(args.ckpt, device)
        action_dim = model.action_encoder.net[0].in_features
        if cfg.get("synthetic") or action_stats is None:
            raise SystemExit("The checkpoint has no action_stats; train it on Slingshot HDF5 data (slingshot_data.py).")
        if cfg.get("frameskip") != sling.FRAMESKIP or action_dim != 2 * sling.FRAMESKIP:
            raise SystemExit(f"Need a --frameskip {sling.FRAMESKIP} checkpoint with {2 * sling.FRAMESKIP}-D actions, got "
                             f"frameskip={cfg.get('frameskip')} and action_dim={action_dim}.")  # fmt: skip
        goal_gen = torch.Generator().manual_seed(args.seed + 2)
        goal = sling.render(sling.goal_state(layout), layout, args.size, gen=goal_gen)  # (B, 3, H, W)
        goal = model_inputs(to_uint8(goal)[:, None], cfg["img_size"])  # (B, 1, 3, h, w)
        planner = build_planner(args.planner, model, args.horizon, args.samples, args.iters)
        policies["model"] = ModelPolicy(model, planner, goal, action_stats["mean"], action_stats["std"], cfg["img_size"])
        config["model"] = {k: cfg.get(k) for k in (
            "encoder", "rep", "head", "reg", "embed_dim", "history_size", "img_size", "patch_size", "frameskip",
            "epochs", "seed",
        )}  # fmt: skip
        config["train_data"] = cfg.get("data")
    else:
        config["planner"] = None
    oracle_gen = torch.Generator().manual_seed(args.seed + 3)
    random_gen = torch.Generator().manual_seed(args.seed + 4)
    baselines: dict[str, Policy] = {
        "oracle": lambda s, f, b, a: sling.oracle_action(
            s, layout, oracle_gen, horizon=args.oracle_horizon, samples=args.oracle_samples, iters=args.oracle_iters
        )[:, None].expand(-1, sling.FRAMESKIP, -1),
        "random": lambda s, f, b, a: (torch.rand(len(a), sling.FRAMESKIP, 2, generator=random_gen) * 2 - 1).to(a.device),
        "coast": lambda s, f, b, a: torch.zeros(len(a), sling.FRAMESKIP, 2, device=a.device),
    }  # fmt: skip
    policies.update({name: baselines[name] for name in args.baselines})

    metrics: dict[str, float] = {}
    video = None
    for name, policy in policies.items():
        out = play(policy, layout, start, args.budget, args.size, args.seed + 1, record if video is None else None)
        video = out.get("video", video)
        metrics.update(summarize(name, out, level, levels))
    if "model" in policies:
        metrics["success_rate"] = metrics["model/success_rate"]

    if model is not None and args.surprise_episodes > 0:
        s_gen = torch.Generator().manual_seed(args.seed + 5)
        s_level = torch.tensor(levels).repeat_interleave(args.surprise_episodes).to(device)
        s_layout = sling.sample_layouts(s_level, s_gen, device)
        s_start = sling.sample_starts(s_layout, s_gen)
        H = model.history_size
        true, jumped, thrust = teleport_pairs(s_layout, s_start, H, args.size, args.surprise_offset, args.seed + 6)
        # One action per frame; the action after the last frame is never used, so it is a zero block.
        blocks = torch.cat([thrust, torch.zeros_like(thrust[:, :1])], dim=1)  # (B, H + 1, FRAMESKIP, 2)
        actions = policies["model"].normalize(blocks)  # (B, H + 1, A)
        img_size = policies["model"].img_size
        normal = surprise_scores(model, model_inputs(true, img_size), actions)[:, -1]  # (B,)
        anomalous = surprise_scores(model, model_inputs(jumped, img_size), actions)[:, -1]  # (B,)
        metrics["surprise/auc"] = roc_auc(normal, anomalous)
        metrics["surprise/true_mean"] = normal.mean().item()
        metrics["surprise/teleport_mean"] = anomalous.mean().item()
        for lv in levels:
            m = s_level == lv
            metrics[f"surprise/{sling.LEVELS[lv]}/auc"] = roc_auc(normal[m], anomalous[m])

    data = {"world": "cleanjepa.slingshot", "size": args.size, "frameskip": sling.FRAMESKIP}
    result = make_result("eval_slingshot", metrics, config, data=data)
    for k, v in metrics.items():
        print(f"{k:40s} {v:.4f}")
    if args.out:
        write_result(args.out, result)

    if args.gif and video:
        sub = layout.index(record)
        frames_hd = torch.stack([sling.render(s, sub, size=192, thrust=th) for s, th in video[::2]])  # (T, n, 3, S, S)
        positions = torch.stack([s.pos for s, _ in video[::2]])  # (T, n, 2)
        save_gif(args.gif, [draw_trails(frames_hd[:, i], positions[:, i]) for i in range(len(levels))])
        print(f"[Slingshot] saved {args.gif}")


if __name__ == "__main__":
    main()
