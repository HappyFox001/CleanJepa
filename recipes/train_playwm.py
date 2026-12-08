"""Train PlayWM on an HDF5 dataset of image trajectories with actions, from goal-free data only.

PlayWM (Alchaer, 2026, github.com/halcdev/playwm) plans with a learned steps-to-goal critic instead of an
embedding distance (`cleanjepa.models.playwm`, `cleanjepa.planners.PlayWMPlanner`). This recipe runs its offline
stages in order, each on the outputs of the earlier ones:

  1. encoder    The image encoder, trained end to end by a goal-conditioned value on phi (GCIVL, below); only the
                encoder is kept.
  2. phi_value  A value on the frozen encoder's phi, used only to weight the proposer's regression.
  3. proposer   A goal-conditioned policy on [phi_prev, phi_cur, phi_goal], trained by advantage-weighted regression
                on the dataset's actions, with hindsight goals k ~ U{1..50} steps ahead and the stage-2 value's
                progress d(s_t, g) - d(s_{t+1}, g) as the advantage (beta 10, weights clipped at 100).
  4. world      The world model on the frozen encoder's maps: (M_{t-1}, M_t, a_t) -> M_{t+1}, unrolled `--wm-unroll`
                steps on the dataset's actions; loss = map error + w * phi error (w equalizes them on the first batch).
  5. critic     The steps-to-goal critic on [M_s, M_g], GCIVL.

GCIVL (OGBench's goal-conditioned implicit V-learning, as PlayWM uses it): reward -1 per step, 0 when the goal is
reached, gamma 0.99, twin values trained with expectile TD (tau 0.5) against an EMA target (rate 0.005), targets
clipped to [-1 / (1 - gamma), 0]. Goals are hindsight only: 20% the state itself, 50% a geometric future frame of
the same episode, 30% a uniform frame of a training episode. No reward, goal label, or state column is read.

The last `--val-episodes` episodes are held out of every stage; the recipe reports the world model's and the
critic's errors on them. Each stage writes `<save-dir>/<stage>.pt` when done and is skipped on a rerun; the long
stages also resume from `<stage>_resume.pt`. `--max-minutes` stops the run (exit 2) as soon as a stage's measured
speed says the run would not finish in time, and `--fit-minutes` first times every stage and scales all step counts
down by one factor to fit (the counts used are kept in `<save-dir>/steps.json`, reused on a rerun, and saved in the
checkpoint's args). The model is written to `<save-dir>/playwm.pt` (`cleanjepa.wm/v1`).

Example (Grid9 L1):
  python recipes/train_playwm.py --data CleanJepa/grid9-l1-maze/grid_l1.h5 --save-dir runs/playwm_l1
  python recipes/eval_plan.py --env grid9-l1 --ckpt runs/playwm_l1/playwm.pt --planner playwm

Differences from the PlayWM repository (commit 21da4a8): its practice stage (rounds of the system's own attempts
in the simulator) is left out, so every stage trains on the offline dataset alone, as the other world models here
do; step counts are scaled to the dataset (PlayWM: 375k / 1M / 100k / 54k / 300k for Push-T Pro); frames use
CleanJepa's ImageNet normalization before the mean frame; no bf16, CUDA graphs, uint8 map grid, or torch.compile.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from cleanjepa import file_fingerprint, gpu_normalize_pixels, pick_device, resolve_data
from cleanjepa.checkpoint import save_world_model
from cleanjepa.models.playwm import PlayWM, steps_from_value
from cleanjepa.provenance import run_metadata

GAMMA, TAU, EMA, LR = 0.99, 0.5, 0.005, 3e-4
P_CUR, P_TRAJ = 0.2, 0.5  # Goal mix: 20% the state itself, 50% a future frame, 30% a random frame.
K_MAX, W_CLIP, BETA = 50, 100.0, 10.0  # Proposer: hindsight horizon, AWR weight clip, AWR temperature.
STAGES = ("encoder", "phi_value", "proposer", "world", "critic")
# A phi that no longer varies across states cannot carry a value: stop instead of training on (seen once on a GPU,
# without the mean frame: spread ~0.0005 by step 5000; healthy CPU runs keep ~0.85).
COLLAPSE_AFTER, COLLAPSE_SPREAD = 2000, 0.01


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Local HDF5 file or <owner>/<repo>/<file> on the Hugging Face Hub.")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-episodes", type=int, default=50, help="Last episodes held out of training.")
    p.add_argument("--n-episodes", type=int, default=0, help="Use only the first n episodes (tests, smoke runs).")
    p.add_argument("--max-minutes", type=float, default=0, help="Stop (exit 2) if the run is projected to exceed it.")
    p.add_argument("--fit-minutes", type=float, default=0,
                   help="Measure every stage's speed first and scale all step counts down by one factor to fit this.")
    p.add_argument("--log-every", type=int, default=1000)
    s = p.add_argument_group("steps and batches")
    s.add_argument("--enc-steps", type=int, default=15_000)
    s.add_argument("--enc-batch", type=int, default=128)
    s.add_argument("--phi-steps", type=int, default=15_000)
    s.add_argument("--phi-batch", type=int, default=1024)
    s.add_argument("--prop-steps", type=int, default=10_000)
    s.add_argument("--prop-batch", type=int, default=1024)
    s.add_argument("--wm-steps", type=int, default=5_000)
    s.add_argument("--wm-batch", type=int, default=256)
    s.add_argument("--wm-unroll", type=int, default=8)
    s.add_argument("--critic-steps", type=int, default=15_000)
    s.add_argument("--critic-batch", type=int, default=512)
    m = p.add_argument_group("model")
    m.add_argument("--enc-channels", type=int, nargs=3, default=[16, 32, 32])
    m.add_argument("--enc-blocks", type=int, default=2)
    m.add_argument("--phi-dim", type=int, default=512)
    m.add_argument("--wm-channels", type=int, default=48)
    m.add_argument("--wm-blocks", type=int, default=4)
    m.add_argument("--critic-channels", type=int, default=64)
    m.add_argument("--critic-hidden", type=int, default=512)
    m.add_argument("--critic-pool", type=int, default=4)
    m.add_argument("--prop-hidden", type=int, default=512)
    m.add_argument("--prop-layers", type=int, default=3)
    pl = p.add_argument_group("planner defaults stored in the checkpoint (eval_plan.py --playwm-* overrides them)")
    pl.add_argument("--plan-sigma", type=float, default=0.5)
    pl.add_argument("--plan-hold", type=int, default=1)
    pl.add_argument("--plan-score", choices=["final", "min"], default="final")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------- data


def load_episodes(path: str, n_episodes: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> pixels (E, F, H, W, 3) uint8, actions (E, F - 1, A) float32 (action t leads from frame t to t + 1),
    and the distinct actions (K, A). Every episode must have the same length F."""
    with h5py.File(path, "r") as f:
        lens, offs = f["ep_len"][:], f["ep_offset"][:]
        if n_episodes:
            lens, offs = lens[:n_episodes], offs[:n_episodes]
        if len(set(lens.tolist())) != 1:
            raise SystemExit("train_playwm.py needs episodes of one length.")
        F = int(lens[0])
        end = int(offs[-1]) + F
        if not np.array_equal(offs, np.arange(len(offs)) * F):
            raise SystemExit("train_playwm.py needs contiguous episodes (ep_offset = i * ep_len).")
        px = f["pixels"][:end]
        act = f["action"][:end].astype(np.float32)
    E = len(lens)
    pixels = torch.from_numpy(px).view(E, F, *px.shape[1:])
    actions = torch.from_numpy(act).view(E, F, -1)[:, :-1].contiguous()
    return pixels, actions, torch.unique(actions.reshape(-1, actions.shape[-1]), dim=0)


class Frames:
    """Normalized frames by (episode, frame) index, from uint8 pixels kept on the device."""

    def __init__(self, pixels: torch.Tensor, device: torch.device):
        self.px = pixels.to(device)
        self.E, self.F = pixels.shape[:2]

    def __call__(self, e: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return gpu_normalize_pixels(self.px[e, f].permute(0, 3, 1, 2))  # (B, 3, H, W)


class GoalSampler:
    """(s, s', g) index batches from episodes 0..n_train-1 of F frames: hindsight goals only (20 / 50 / 30)."""

    def __init__(self, n_train: int, F: int, device: torch.device, seed: int):
        self.n_train, self.F, self.device = n_train, F, device
        ep = torch.arange(n_train).repeat_interleave(F - 1)
        fs = torch.arange(F - 1).repeat(n_train)
        self.ep, self.fs = ep.to(device), fs.to(device)
        self.g = torch.Generator(device=device).manual_seed(seed)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        dev, g = self.device, self.g
        i = torch.randint(0, self.ep.numel(), (batch,), generator=g, device=dev)
        ep_s, f_s = self.ep[i], self.fs[i]
        u = torch.rand(batch, generator=g, device=dev)
        kind = torch.where(u < P_CUR, 0, torch.where(u < P_CUR + P_TRAJ, 1, 2))
        k = (torch.log(torch.rand(batch, generator=g, device=dev).clamp_min(1e-12)) / math.log(GAMMA)).floor().long() + 1
        f_traj = (f_s + k).clamp(max=self.F - 1)
        ep_r = torch.randint(0, self.n_train, (batch,), generator=g, device=dev)
        f_r = torch.randint(0, self.F, (batch,), generator=g, device=dev)
        ep_g = torch.where(kind == 2, ep_r, ep_s)
        f_g = torch.where(kind == 0, f_s, torch.where(kind == 1, f_traj, f_r))
        reached = (ep_g == ep_s) & (f_g == f_s)
        return {"ep_s": ep_s, "f_s": f_s, "f_sp": f_s + 1, "ep_g": ep_g, "f_g": f_g,
                "r": torch.where(reached, 0.0, -1.0), "m": (~reached).float()}  # fmt: skip


# ---------------------------------------------------------------------------------------------- GCIVL


def make_mlp(in_dim: int, hidden: int = 512) -> nn.Sequential:
    layers, d = [], in_dim
    for _ in range(3):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden, eps=1e-6)]
        d = hidden
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class MLPValue(nn.Module):
    """Twin MLP values on [phi_s, phi_g]."""

    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.v1, self.v2 = make_mlp(2 * dim, hidden), make_mlp(2 * dim, hidden)

    def twins(self, s: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, g], -1)
        return self.v1(x).squeeze(-1), self.v2(x).squeeze(-1)

    def distance(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        v1, v2 = self.twins(s, g)
        return steps_from_value(0.5 * (v1 + v2), GAMMA)


def value_loss(v1, v2, nv1, nv2, v1_t, v2_t, r, m):  # noqa: ANN001
    """Double-V expectile TD: q_i = r + gamma m V_i'(s', g), adv = r + gamma m min_i V_i'(s', g) - mean_i V_i'(s, g),
    loss = sum_i mean[w (q_i - V_i(s, g))^2], w = tau if adv >= 0 else 1 - tau (V' = the EMA target)."""
    q1, q2 = r + GAMMA * m * nv1, r + GAMMA * m * nv2
    adv = r + GAMMA * m * torch.min(nv1, nv2) - 0.5 * (v1_t + v2_t)
    w = torch.where(adv >= 0, TAU, 1.0 - TAU)
    return (w * (q1 - v1).pow(2)).mean() + (w * (q2 - v2).pow(2)).mean()


def ema_copy(net: nn.Module) -> nn.Module:
    target = copy.deepcopy(net).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    return target


@torch.no_grad()
def ema_update(net: nn.Module, target: nn.Module) -> None:
    for p, t in zip(net.parameters(), target.parameters(), strict=True):
        t.lerp_(p, EMA)


# ---------------------------------------------------------------------------------------------- run helpers


class Clock:
    """Wall-clock guard: `probe` steps into a stage, stop the run (exit 2) if the stage's projected end passes the
    deadline. The whole run is projected before training starts (`probe_speed`)."""

    def __init__(self, max_minutes: float, probe: int = 200):
        self.t0, self.max_s, self.probe = time.time(), 60 * max_minutes, probe

    def check(self, stage: str, step: int, start_step: int, steps: int, t_stage: float) -> None:
        if step - start_step != self.probe:
            return
        per = (time.time() - t_stage) / self.probe
        left = per * (steps - step)
        print(f"[PlayWM] {stage}: {1000 * per:.1f} ms/step, {left / 60:.1f} min left in this stage", flush=True)
        if self.max_s and time.time() - self.t0 + left > self.max_s:
            print(f"[PlayWM] stopping: {stage} projects the run past --max-minutes {self.max_s / 60:.0f}", flush=True)
            raise SystemExit(2)


def save_resume(path: Path, **state: object) -> None:
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_resume(path: Path, dev) -> dict | None:  # noqa: ANN001
    """A stage's resume file, or None if there is none. An unreadable one (a copy cut mid-write) is renamed to
    `<name>.corrupt` and the stage starts over, instead of failing the run."""
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location=dev, weights_only=False)
    except Exception as e:  # noqa: BLE001
        bad = path.with_name(path.name + ".corrupt")
        os.replace(path, bad)
        print(f"[PlayWM] unreadable {path.name} ({type(e).__name__}: {e}); moved to {bad.name}, starting the stage over",
              flush=True)  # fmt: skip
        return None


def check_loss(stage: str, step: int, loss: torch.Tensor) -> float:
    value = float(loss.detach())
    if not math.isfinite(value):
        raise SystemExit(f"{stage}: non-finite loss at step {step}")
    return value


# ---------------------------------------------------------------------------------------------- stages


@torch.no_grad()
def set_mean_frame(model: PlayWM, frames: Frames, n_train: int, n: int = 4096, seed: int = 123) -> None:
    """The encoder's mean frame: the mean of `n` random training frames (normalized), as PlayWM sets it."""
    g = torch.Generator().manual_seed(seed)
    e = torch.randint(0, n_train, (n,), generator=g).to(frames.px.device)
    f = torch.randint(0, frames.F, (n,), generator=g).to(frames.px.device)
    total = sum(frames(e[i : i + 512], f[i : i + 512]).sum(0, keepdim=True) for i in range(0, n, 512))
    model.encoder.mean_frame.copy_(total / n)


def train_encoder(model: PlayWM, frames: Frames, n_train: int, a: argparse.Namespace, out: Path, dev, clock) -> None:  # noqa: ANN001
    """Stage 1: encoder + twin MLP value on phi, trained end to end by GCIVL. Only the encoder is kept."""
    set_mean_frame(model, frames, n_train)
    torch.manual_seed(a.seed + 1)
    net = nn.ModuleDict({"enc": model.encoder, "val": MLPValue(a.phi_dim)}).to(dev)
    target = ema_copy(net)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sampler = GoalSampler(n_train, frames.F, dev, a.seed + 1)
    rpath, step = out / "encoder_resume.pt", 0
    rb = load_resume(rpath, dev)
    if rb is not None:
        net.load_state_dict(rb["net"]), target.load_state_dict(rb["target"]), opt.load_state_dict(rb["opt"])
        sampler.g.set_state(rb["gen"].cpu())
        step = int(rb["step"])
    start, t_stage, B = step, time.time(), a.enc_batch
    net.train()
    while step < a.enc_steps:
        b = sampler.sample(B)
        img = frames(torch.cat([b["ep_s"], b["ep_s"], b["ep_g"]]), torch.cat([b["f_s"], b["f_sp"], b["f_g"]]))
        phi = net["enc"](torch.cat([img[:B], img[2 * B :]]))
        v1, v2 = net["val"].twins(phi[:B], phi[B:])
        with torch.no_grad():
            tp = target["enc"](img)
            t1, t2 = target["val"].twins(tp[: 2 * B], torch.cat([tp[2 * B :], tp[2 * B :]]))
            lo = -1.0 / (1.0 - GAMMA)
        loss = value_loss(v1, v2, t1[B:].clamp(lo, 0.0), t2[B:].clamp(lo, 0.0), t1[:B], t2[:B], b["r"], b["m"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(net, target)
        step += 1
        clock.check("encoder", step, start, a.enc_steps, t_stage)
        if step % a.log_every == 0 or step == a.enc_steps:
            spread = float(phi[:B].detach().std(0).mean())  # How much phi varies across the batch's states.
            print(f"[PlayWM] encoder step {step} loss {check_loss('encoder', step, loss):.5f} phi spread {spread:.4f}",
                  flush=True)  # fmt: skip
            if step >= COLLAPSE_AFTER and spread < COLLAPSE_SPREAD:
                raise SystemExit(f"encoder: phi collapsed (spread {spread:.5f} < {COLLAPSE_SPREAD} at step {step})")
            save_resume(rpath, net=net.state_dict(), target=target.state_dict(), opt=opt.state_dict(),
                        gen=sampler.g.get_state(), step=step)  # fmt: skip
    torch.save(model.encoder.state_dict(), out / "encoder.pt")


@torch.no_grad()
def encode_all(model: PlayWM, frames: Frames) -> tuple[torch.Tensor, torch.Tensor]:
    """-> maps (E, F, C, s, s) and phi (E, F, D) of every frame, written into preallocated tensors (no second copy)."""
    model.encoder.eval()
    dev, enc = frames.px.device, model.encoder
    f = torch.arange(frames.F, device=dev)
    maps = torch.empty(frames.E, frames.F, enc.map_channels, enc.map_size, enc.map_size, device=dev)
    phis = torch.empty(frames.E, frames.F, enc.ln.normalized_shape[0], device=dev)
    for e in range(frames.E):
        M = enc.map(frames(torch.full((frames.F,), e, device=dev), f))
        maps[e], phis[e] = M, enc.phi(M)
    return maps, phis


def train_td_table(name, net, twins, table, n_train, steps, batch, seed, a, out, dev, clock):  # noqa: ANN001
    """GCIVL on precomputed features table (E, F, ...); resumable. Returns the EMA target."""
    torch.manual_seed(seed)
    net = net.to(dev)
    target = ema_copy(net)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sampler = GoalSampler(n_train, table.shape[1], dev, seed)
    rpath, step = out / f"{name}_resume.pt", 0
    rb = load_resume(rpath, dev)
    if rb is not None:
        net.load_state_dict(rb["net"]), target.load_state_dict(rb["target"]), opt.load_state_dict(rb["opt"])
        sampler.g.set_state(rb["gen"].cpu())
        step = int(rb["step"])
    start, t_stage, lo = step, time.time(), -1.0 / (1.0 - GAMMA)
    net.train()
    while step < steps:
        b = sampler.sample(batch)
        s, sp, g = table[b["ep_s"], b["f_s"]], table[b["ep_s"], b["f_sp"]], table[b["ep_g"], b["f_g"]]
        v1, v2 = twins(net, s, g)
        with torch.no_grad():
            t1, t2 = twins(target, torch.cat([s, sp]), torch.cat([g, g]))
        loss = value_loss(v1, v2, t1[batch:].clamp(lo, 0.0), t2[batch:].clamp(lo, 0.0), t1[:batch], t2[:batch],
                          b["r"], b["m"])  # fmt: skip
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(net, target)
        step += 1
        clock.check(name, step, start, steps, t_stage)
        if step % a.log_every == 0 or step == steps:
            print(f"[PlayWM] {name} step {step} loss {check_loss(name, step, loss):.5f}", flush=True)
            save_resume(rpath, net=net.state_dict(), target=target.state_dict(), opt=opt.state_dict(),
                        gen=sampler.g.get_state(), step=step)  # fmt: skip
    return net


def train_proposer(model: PlayWM, phi, actions, value: MLPValue, n_train, a, dev, clock) -> None:  # noqa: ANN001
    """Stage 3: advantage-weighted regression of the dataset's actions on [phi_{t-1}, phi_t, phi_{t+k}]."""
    torch.manual_seed(a.seed + 3)
    net = model.proposer.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    g = torch.Generator(device=dev).manual_seed(a.seed + 3)
    A = actions.to(dev)
    L, B, t_stage = A.shape[1], a.prop_batch, time.time()
    value.eval()
    for step in range(1, a.prop_steps + 1):
        e = torch.randint(0, n_train, (B,), generator=g, device=dev)
        t = torch.randint(0, L, (B,), generator=g, device=dev)
        kmax = torch.clamp(L - t, max=K_MAX)
        k = (torch.rand(B, generator=g, device=dev) * kmax).long().clamp(max=kmax - 1) + 1
        prev, cur, nxt, goal = phi[e, (t - 1).clamp(min=0)], phi[e, t], phi[e, t + 1], phi[e, t + k]
        with torch.no_grad():
            d = value.distance(torch.cat([cur, nxt]), torch.cat([goal, goal]))
            w = torch.exp((BETA * (d[:B] - d[B:])).clamp(max=math.log(W_CLIP)))
            w = w / w.mean()
        loss = (w * (net(prev, cur, goal) - A[e, t]).pow(2).mean(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        clock.check("proposer", step, 0, a.prop_steps, t_stage)
        if step % a.log_every == 0 or step == a.prop_steps:
            print(f"[PlayWM] proposer step {step} loss {check_loss('proposer', step, loss):.5f}", flush=True)


@torch.no_grad()
def map_stats(maps: torch.Tensor, n_train: int, chunk: int = 50) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel mean, sd (unbiased), and root-mean-square of one-step changes of the training episodes' maps
    -> (1, C, 1, 1) each. Sums run over `chunk` episodes at a time, so no full-size temporary is made."""
    C = maps.shape[2]
    s1 = torch.zeros(C, dtype=torch.float64, device=maps.device)
    s2, d2 = s1.clone(), s1.clone()
    n = nd = 0
    for e0 in range(0, n_train, chunk):
        x = maps[e0 : min(n_train, e0 + chunk)].float()  # (b, F, C, h, w)
        s1 += x.sum((0, 1, 3, 4)).double()
        s2 += x.pow(2).sum((0, 1, 3, 4)).double()
        d2 += (x[:, 1:] - x[:, :-1]).pow(2).sum((0, 1, 3, 4)).double()
        n += x.numel() // C
        nd += (x.shape[1] - 1) * x.shape[0] * x.shape[3] * x.shape[4]
    mean = s1 / n
    sd = ((s2 - n * mean**2) / (n - 1)).clamp_min(0).sqrt()
    dsd = (d2 / nd).sqrt()
    return tuple(v.float().view(1, C, 1, 1) + (1e-6 if i else 0) for i, v in enumerate((mean, sd, dsd)))


def world_batch(maps, A, e, t, K):  # noqa: ANN001
    """Windows from (e, t): M_{t-1}, M_t (M_{-1} = M_0), actions a_t..a_{t+K-1}, frame indices t+1..t+K."""
    idx = t[:, None] + torch.arange(K, device=maps.device)[None]
    return maps[e, (t - 1).clamp(min=0)], maps[e, t], A[e[:, None], idx], idx + 1


def world_unroll(world, prev, cur, acts):  # noqa: ANN001
    out = []
    for k in range(acts.shape[1]):
        nxt = world(prev, cur, acts[:, k])
        out.append(nxt)
        prev, cur = cur, nxt
    return torch.stack(out, 1)


def train_world(model: PlayWM, maps, phi, actions, n_train, a, out: Path, dev, clock) -> None:  # noqa: ANN001
    """Stage 4: the world model, unrolled `--wm-unroll` steps on the dataset's actions."""
    torch.manual_seed(a.seed + 4)
    wm, enc = model.world.to(dev), model.encoder
    mean, sd, dsd = map_stats(maps, n_train)
    wm.mean.copy_(mean), wm.sd.copy_(sd), wm.dsd.copy_(dsd)
    sd_phi = (phi[:n_train, 1:] - phi[:n_train, :-1]).reshape(-1, phi.shape[-1]).std(0) + 1e-6
    A, K, B = actions.to(dev), a.wm_unroll, a.wm_batch
    opt = torch.optim.Adam(wm.parameters(), lr=LR)
    g = torch.Generator(device=dev).manual_seed(a.seed + 4)
    rpath, step, w = out / "world_resume.pt", 0, None
    rb = load_resume(rpath, dev)
    if rb is not None:
        wm.load_state_dict(rb["model"]), opt.load_state_dict(rb["opt"])
        g.set_state(rb["gen"].cpu())
        step, w = int(rb["step"]), float(rb["w"])
    for p in enc.parameters():
        p.requires_grad_(False)
    start, t_stage = step, time.time()
    wm.train()
    while step < a.wm_steps:
        e = torch.randint(0, n_train, (B,), generator=g, device=dev)
        t = torch.randint(0, A.shape[1] - K + 1, (B,), generator=g, device=dev)
        prev, cur, ac, nxt = world_batch(maps, A, e, t, K)
        Mt, pt = maps[e[:, None], nxt], phi[e[:, None], nxt]
        pr = world_unroll(wm, prev, cur, ac)
        l_map = ((pr - Mt) / wm.sd[:, None]).pow(2).mean()
        l_phi = ((enc.phi(pr.flatten(0, 1)).view(*pr.shape[:2], -1) - pt) / sd_phi).pow(2).mean()
        if w is None:  # Both terms start equal.
            w = float(l_map.detach() / l_phi.detach().clamp_min(1e-12))
        loss = l_map + w * l_phi
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        clock.check("world", step, start, a.wm_steps, t_stage)
        if step % a.log_every == 0 or step == a.wm_steps:
            print(f"[PlayWM] world step {step} l_map {check_loss('world', step, l_map):.5f} "
                  f"l_phi {check_loss('world', step, l_phi):.5f}", flush=True)  # fmt: skip
            save_resume(rpath, model=wm.state_dict(), opt=opt.state_dict(), gen=g.get_state(), step=step, w=w)
    torch.save(wm.state_dict(), out / "world.pt")


@torch.no_grad()
def validate(model: PlayWM, maps, actions, n_train, a, dev) -> dict[str, float]:  # noqa: ANN001
    """Held-out errors: the world model's map error per unrolled step (in map sd units) next to a copy-the-current-
    map baseline, and the critic's predicted steps between frames k apart in one episode (k = 0, 1, 2, 4, 8, 16)."""
    model.eval()
    E, out = maps.shape[0], {}
    if E <= n_train:
        return out
    A, K = actions.to(dev), a.wm_unroll
    ev = torch.arange(n_train, E, device=dev).repeat_interleave(4)
    tv = torch.linspace(0, A.shape[1] - K, 4, device=dev).long().repeat(E - n_train)
    prev, cur, ac, nxt = world_batch(maps, A, ev, tv, K)
    Mt = maps[ev[:, None], nxt]
    pr = world_unroll(model.world, prev, cur, ac)
    sd = model.world.sd[:, None]
    err = ((pr - Mt) / sd).pow(2).mean((0, 2, 3, 4))
    copy_err = ((cur[:, None] - Mt) / sd).pow(2).mean((0, 2, 3, 4))
    out["world/val_err_step1"], out[f"world/val_err_step{K}"] = float(err[0]), float(err[-1])
    out["world/copy_err_step1"], out[f"world/copy_err_step{K}"] = float(copy_err[0]), float(copy_err[-1])
    F = maps.shape[1]
    for k in (0, 1, 2, 4, 8, 16):
        if k >= F:
            break
        e = torch.arange(n_train, E, device=dev).repeat_interleave(F - k)
        t = torch.arange(F - k, device=dev).repeat(E - n_train)
        out[f"critic/val_steps_k{k}"] = float(model.critic(maps[e, t], maps[e, t + k]).mean())
    return out


def probe_speed(model: PlayWM, frames: Frames, actions, n_train, a, dev, steps: int = 30,
                warmup: int = 10) -> dict[str, float]:  # noqa: ANN001
    """Time `steps` steps of every stage, after `warmup` untimed ones (kernel autotuning), on throwaway copies (real
    data, untrained weights) -> ms per step.

    The copies and a scratch directory keep the real run untouched; each stage reseeds torch itself, so the probe
    does not change the trained model."""
    import tempfile

    out: dict[str, float] = {}
    off = Clock(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        m = copy.deepcopy(model)

        def ns(n: int) -> argparse.Namespace:
            return argparse.Namespace(**{**vars(a), "enc_steps": n, "phi_steps": n, "prop_steps": n, "wm_steps": n,
                                         "critic_steps": n, "log_every": 10 * n})  # fmt: skip

        def timed(name: str, fn) -> None:  # noqa: ANN001
            fn(warmup, Path(tempfile.mkdtemp(dir=tmp)))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            fn(steps, Path(tempfile.mkdtemp(dir=tmp)))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            out[name] = 1000 * (time.time() - t) / steps

        timed("encoder", lambda n, d: train_encoder(m, frames, n_train, ns(n), d, dev, off))
        t = time.time()
        maps, phi = encode_all(m, frames)
        out["encode_all_s"] = time.time() - t
        value = MLPValue(a.phi_dim).to(dev)
        timed("phi_value", lambda n, d: train_td_table("phi_value", value, lambda v, s_, g: v.twins(s_, g), phi,
                                                       n_train, n, a.phi_batch, 0, ns(n), d, dev, off))  # fmt: skip
        timed("proposer", lambda n, d: train_proposer(m, phi, actions, value, n_train, ns(n), dev, off))
        timed("world", lambda n, d: train_world(m, maps, phi, actions, n_train, ns(n), d, dev, off))
        timed("critic", lambda n, d: train_td_table("critic", m.critic, lambda v, s_, g: v.twins(s_, g), maps, n_train,
                                                    n, a.critic_batch, 0, ns(n), d, dev, off))  # fmt: skip
        if dev.type == "cuda":
            out["peak_gb"] = torch.cuda.max_memory_allocated(dev) / 2**30
    if dev.type == "cuda":
        torch.cuda.empty_cache()  # The copies are gone; give their memory back before the real run.
    return out


STEP_KEYS = {"encoder": "enc_steps", "phi_value": "phi_steps", "proposer": "prop_steps", "world": "wm_steps",
             "critic": "critic_steps"}  # fmt: skip


def fit_steps(a: argparse.Namespace, speed: dict[str, float], fit_s: float) -> float:
    """Scale every stage's step count by one factor so the projected training fits `fit_s` seconds (never up).

    Returns the factor. Counts are rounded down to hundreds, at least 100."""
    total = sum(speed[k] * getattr(a, v) for k, v in STEP_KEYS.items()) / 1000 + speed["encode_all_s"]
    factor = min(1.0, max(fit_s - speed["encode_all_s"], 1.0) / max(total - speed["encode_all_s"], 1e-9))
    if factor < 1.0:
        for v in STEP_KEYS.values():
            setattr(a, v, max(100, int(getattr(a, v) * factor) // 100 * 100))
    return factor


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    dev = pick_device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out = Path(a.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock = Clock(a.max_minutes)
    path, source = resolve_data(a.data)
    pixels, actions, action_set = load_episodes(path, a.n_episodes)
    E, F = pixels.shape[:2]
    n_train = E - a.val_episodes
    if n_train < 2:
        raise SystemExit(f"{E} episodes leave {n_train} for training after --val-episodes {a.val_episodes}.")
    discrete = len(action_set) <= 64
    if not discrete:  # Continuous actions: nothing to snap to.
        action_set = action_set[:1]
    flat = actions.reshape(-1, actions.shape[-1])
    action_stats = {"mean": flat.mean(0), "std": flat.std(0, unbiased=False) + 1e-6}
    print(f"[PlayWM] {path}: {E} episodes x {F} frames, {n_train} train / {E - n_train} held out, "
          f"{len(action_set)} {'distinct' if discrete else 'continuous'} actions, device {dev}", flush=True)  # fmt: skip

    torch.manual_seed(a.seed)
    model = PlayWM(
        actions.shape[-1], len(action_set), img_size=pixels.shape[2], enc_channels=tuple(a.enc_channels),
        enc_blocks=a.enc_blocks, phi_dim=a.phi_dim, wm_channels=a.wm_channels, wm_blocks=a.wm_blocks,
        critic_channels=a.critic_channels, critic_hidden=a.critic_hidden, critic_pool=a.critic_pool, gamma=GAMMA,
        prop_hidden=a.prop_hidden, prop_layers=a.prop_layers,
    ).to(dev)  # fmt: skip
    model.action_set.copy_(action_set)
    frames = Frames(pixels, dev)

    steps_file = out / "steps.json"
    if steps_file.exists():  # A resumed run keeps the step counts its first start settled on.
        for k, v in json.loads(steps_file.read_text()).items():
            setattr(a, k, v)
        print(f"[PlayWM] step counts from {steps_file}: {json.loads(steps_file.read_text())}", flush=True)
    elif a.max_minutes or a.fit_minutes:
        speed = probe_speed(model, frames, actions, n_train, a, dev)
        if a.fit_minutes:
            factor = fit_steps(a, speed, 60 * a.fit_minutes)
            if factor < 1.0:
                print(f"[PlayWM] scaled every stage's steps by {factor:.3f} to fit --fit-minutes {a.fit_minutes:g}",
                      flush=True)  # fmt: skip
        total = sum(speed[k] * getattr(a, v) for k, v in STEP_KEYS.items()) / 1000 + speed["encode_all_s"]
        print("[PlayWM] probe ms/step " + " ".join(f"{k} {v:.1f}" for k, v in speed.items())
              + f"; steps {', '.join(f'{v} {getattr(a, v)}' for v in STEP_KEYS.values())}"
              + f"; projected training {total / 60:.1f} min", flush=True)  # fmt: skip
        if a.max_minutes and time.time() - clock.t0 + total > 60 * a.max_minutes:
            print(f"[PlayWM] stopping: the projected run passes --max-minutes {a.max_minutes:g}", flush=True)
            raise SystemExit(2)
        steps_file.write_text(json.dumps({v: getattr(a, v) for v in STEP_KEYS.values()}))
    if not (out / "encoder.pt").exists():
        train_encoder(model, frames, n_train, a, out, dev, clock)
    model.encoder.load_state_dict(torch.load(out / "encoder.pt", map_location=dev))
    maps, phi = encode_all(model, frames)
    del frames

    def mlp_twins(net, s, g):  # noqa: ANN001, ANN202
        return net.twins(s, g)

    value = MLPValue(a.phi_dim).to(dev)
    if not (out / "phi_value.pt").exists():
        train_td_table("phi_value", value, mlp_twins, phi, n_train, a.phi_steps, a.phi_batch, a.seed + 2, a, out, dev,
                       clock)  # fmt: skip
        torch.save(value.state_dict(), out / "phi_value.pt")
    value.load_state_dict(torch.load(out / "phi_value.pt", map_location=dev))
    if not (out / "proposer.pt").exists():
        train_proposer(model, phi, actions, value, n_train, a, dev, clock)
        torch.save(model.proposer.state_dict(), out / "proposer.pt")
    model.proposer.load_state_dict(torch.load(out / "proposer.pt", map_location=dev))
    if not (out / "world.pt").exists():
        train_world(model, maps, phi, actions, n_train, a, out, dev, clock)
    model.world.load_state_dict(torch.load(out / "world.pt", map_location=dev))

    mean, sd, _ = map_stats(maps, n_train)
    model.critic.mean.copy_(mean), model.critic.sd.copy_(sd)

    def critic_twins(net, s, g):  # noqa: ANN001, ANN202
        return net.twins(s, g)

    if not (out / "critic.pt").exists():
        train_td_table("critic", model.critic, critic_twins, maps, n_train, a.critic_steps, a.critic_batch, a.seed + 5,
                       a, out, dev, clock)  # fmt: skip
        torch.save(model.critic.state_dict(), out / "critic.pt")
    model.critic.load_state_dict(torch.load(out / "critic.pt", map_location=dev))

    val = validate(model, maps, actions, n_train, a, dev)
    for k, v in val.items():
        print(f"[PlayWM] {k:28s} {v:.4f}", flush=True)
    args = {
        **{k: v for k, v in vars(a).items() if k not in ("device",)},
        "arch": "playwm", "frameskip": 1, "n_actions": len(action_set), "gamma": GAMMA, "img_size": pixels.shape[2],
        "history_size": PlayWM.history_size,
        "plan_defaults": {"sigma": a.plan_sigma, "hold": a.plan_hold, "score": a.plan_score, "snap": discrete},
        "validation": val,
    }  # fmt: skip
    save_world_model(out / "playwm.pt", model, args, action_stats, provenance={**run_metadata(dev), "data_source": source},
                     data_fingerprint=file_fingerprint(path))  # fmt: skip
    print(f"[PlayWM] wrote {out / 'playwm.pt'} in {(time.time() - clock.t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
