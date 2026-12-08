"""PlayWM: a JEPA world model that plans with a learned steps-to-goal critic.

PlayWM (Alchaer, 2026, github.com/halcdev/playwm) learns from goal-free play. Its encoder is shaped by a
goal-conditioned value instead of a prediction loss, a world model predicts the next feature map, a critic
estimates the number of steps between two feature maps, and a proposer (a goal-conditioned policy) suggests
actions. The planner (`cleanjepa.planners.PlayWMPlanner`) rolls proposer-guided candidates forward in the world
model and executes the candidate whose last imagined map the critic puts fewest steps from the goal.

    M       = relu(Impala CNN(x - mean_frame))               (B, 32, h, w) spatial feature map
    phi     = LayerNorm(Linear(flatten(M)))                  (B, phi_dim)
    M_next  = relu(M + WorldModel(M_prev, M, a) * dsd)       residual conv net, no decoder
    steps   = Critic(M_s, M_g)                               twin conv values, GCIVL (OGBench), gamma 0.99
    a       = Proposer(phi_prev, phi, phi_goal)              MLP, trained by advantage-weighted regression

The critic's value V counts steps with a reward of -1 per step: V = -(1 - gamma^d) / (1 - gamma), so
d = log(1 + (1 - gamma) V) / log(gamma).

The models work on raw actions (B, A), the units the dataset stores; `action_set` (K, A) holds the distinct
actions of the training data, which the planner snaps its proposals to when the data's actions are discrete.

Differences from the PlayWM repository (commit 21da4a8), which targets 128 px Push-T Pro frames:
  - frames are the dataset's own size (Grid9: 72 px, so the map is 32 x 9 x 9) and go through CleanJepa's ImageNet pixel
    normalization before the mean training frame is subtracted (PlayWM: pixels / 255 minus the mean frame). The mean
    frame matters: without it the static scene dominates the map, and on Grid9 the encoder collapsed to a constant;
  - no bf16 autocast, no uint8 map grid in the critic, no CUDA graphs (all were memory or speed devices);
  - the critic's pooling adapts to the smaller map (`AdaptiveAvgPool2d(critic_pool)`);
  - action planes in the world model carry `action_dim` channels instead of 2.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def steps_from_value(v: torch.Tensor, gamma: float) -> torch.Tensor:
    """Goal-conditioned value V (reward -1 per step) -> steps to the goal, 0 when V >= 0."""
    x = (1.0 + (1.0 - gamma) * v).clamp(1e-6, 1.0)
    return torch.log(x) / math.log(gamma) + 0.0  # + 0.0 turns -0.0 into 0.0


def _coords(h: int, w: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    return torch.stack([xs, ys])[None]  # (1, 2, h, w)


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(torch.relu(self.c1(torch.relu(x))))


class PlayWMEncoder(nn.Module):
    """Impala CNN: normalized frames (B, 3, S, S) -> map M (B, C, S/8, S/8) -> phi (B, phi_dim).

    Args:
        img_size: S, the frame size.
        channels: Channels of the three stages (each halves the resolution with a stride-2 max pool).
        blocks: Residual blocks per stage.
        phi_dim: Size of phi.
    """

    def __init__(self, img_size: int = 72, channels: tuple[int, ...] = (16, 32, 32), blocks: int = 2, phi_dim: int = 512):
        super().__init__()
        layers, c = [], 3
        for ch in channels:
            layers += [nn.Conv2d(c, ch, 3, padding=1), nn.MaxPool2d(3, 2, padding=1)]
            layers += [_ResBlock(ch) for _ in range(blocks)]
            c = ch
        self.stages = nn.Sequential(*layers)
        # The mean training frame (in the encoder's input units), subtracted first so the map follows what moves.
        self.register_buffer("mean_frame", torch.zeros(1, 3, img_size, img_size))
        s = img_size
        for _ in channels:
            s = (s + 1) // 2
        self.img_size, self.map_channels, self.map_size = img_size, c, s
        self.fc = nn.Linear(c * s * s, phi_dim)
        self.ln = nn.LayerNorm(phi_dim)

    def map(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized frames (B, 3, S, S) -> M (B, C, s, s)."""
        return torch.relu(self.stages(x - self.mean_frame))

    def phi(self, m: torch.Tensor) -> torch.Tensor:
        """M (B, C, s, s) -> phi (B, phi_dim)."""
        return self.ln(self.fc(m.flatten(1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.phi(self.map(x))


class PlayWMWorld(nn.Module):
    """Next map from the last two maps and an action: M_next = relu(M + dM * dsd).

    `mean`/`sd` are the per-channel moments of the maps on training data and `dsd` the per-channel sd of one-step
    map changes, so the network predicts changes in units of a typical step. The last conv starts at zero, so an
    untrained model copies the current map.
    """

    def __init__(self, map_channels: int, map_size: int, action_dim: int, channels: int = 48, blocks: int = 4):
        super().__init__()
        C = map_channels
        self.inp = nn.Conv2d(2 * C + action_dim + 2, channels, 1)
        self.c1 = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(blocks)])
        self.c2 = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(blocks)])
        self.out = nn.Conv2d(channels, C, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("mean", torch.zeros(1, C, 1, 1))
        self.register_buffer("sd", torch.ones(1, C, 1, 1))
        self.register_buffer("dsd", torch.ones(1, C, 1, 1))
        self.register_buffer("coords", _coords(map_size, map_size))

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """prev, cur (B, C, s, s); action (B, A) raw -> M_next (B, C, s, s)."""
        B, _, h, w = cur.shape
        z = torch.cat([(prev - self.mean) / self.sd, (cur - self.mean) / self.sd,
                       action[:, :, None, None].expand(B, action.shape[1], h, w), self.coords.expand(B, 2, h, w)], 1)
        x = self.inp(z)
        for a, b in zip(self.c1, self.c2, strict=True):
            x = x + b(F.gelu(a(F.gelu(x))))
        return torch.relu(cur + self.out(F.gelu(x)) * self.dsd)


class _Twin(nn.Module):
    def __init__(self, in_ch: int, channels: int, hidden: int, pool: int):
        super().__init__()
        c2 = 2 * channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, c2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(c2, c2, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(pool),
        )  # fmt: skip
        layers, d = [], c2 * pool * pool
        for _ in range(2):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden, eps=1e-6)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.conv(z).flatten(1)).squeeze(-1)


class PlayWMCritic(nn.Module):
    """Steps from a state map to a goal map: twin conv values on [M_s, M_g, x, y] (early fusion).

    Maps are standardized per channel (`mean`, `sd` from training data) before the twins read them.
    """

    def __init__(self, map_channels: int, map_size: int, channels: int = 64, hidden: int = 512, pool: int = 4,
                 gamma: float = 0.99):  # fmt: skip
        super().__init__()
        C = map_channels
        self.gamma = float(gamma)
        self.register_buffer("mean", torch.zeros(1, C, 1, 1))
        self.register_buffer("sd", torch.ones(1, C, 1, 1))
        self.register_buffer("coords", _coords(map_size, map_size))
        self.t1 = _Twin(2 * C + 2, channels, hidden, pool)
        self.t2 = _Twin(2 * C + 2, channels, hidden, pool)

    def twins(self, s: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """s, g (B, C, s, s) -> (V_1, V_2), each (B,)."""
        B = s.shape[0]
        z = torch.cat([(s - self.mean) / self.sd, (g - self.mean) / self.sd, self.coords.expand(B, 2, *s.shape[2:])], 1)
        return self.t1(z), self.t2(z)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """-> predicted steps from s to g, (B,)."""
        v1, v2 = self.twins(s, g)
        return steps_from_value(0.5 * (v1 + v2), self.gamma)


class PlayWMProposer(nn.Module):
    """Goal-conditioned policy on phi: tanh(MLP([phi_prev, phi_cur, phi_goal])) -> (B, A) raw action in [-1, 1]."""

    def __init__(self, phi_dim: int, action_dim: int, hidden: int = 512, layers: int = 3):
        super().__init__()
        mods, x = [], 3 * phi_dim
        for _ in range(layers):
            mods += [nn.Linear(x, hidden), nn.GELU()]
            x = hidden
        mods.append(nn.Linear(x, action_dim))
        self.net = nn.Sequential(*mods)

    def forward(self, prev: torch.Tensor, cur: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([prev, cur, goal], -1)))


class PlayWM(nn.Module):
    """Encoder, world model, critic and proposer, with the settings a checkpoint stores.

    Args:
        action_dim: A, raw action dimension.
        n_actions: K, rows of `action_set` (the distinct training actions; filled by the recipe).
        img_size: Frame size.
        enc_channels, enc_blocks, phi_dim: Encoder settings.
        wm_channels, wm_blocks: World model settings.
        critic_channels, critic_hidden, critic_pool, gamma: Critic settings.
        prop_hidden, prop_layers: Proposer settings.
    """

    history_size = 2  # The world model reads the last two maps.

    def __init__(
        self,
        action_dim: int,
        n_actions: int,
        img_size: int = 72,
        enc_channels: tuple[int, ...] = (16, 32, 32),
        enc_blocks: int = 2,
        phi_dim: int = 512,
        wm_channels: int = 48,
        wm_blocks: int = 4,
        critic_channels: int = 64,
        critic_hidden: int = 512,
        critic_pool: int = 4,
        gamma: float = 0.99,
        prop_hidden: int = 512,
        prop_layers: int = 3,
    ):
        super().__init__()
        self.encoder = PlayWMEncoder(img_size, tuple(enc_channels), enc_blocks, phi_dim)
        C, s = self.encoder.map_channels, self.encoder.map_size
        self.world = PlayWMWorld(C, s, action_dim, wm_channels, wm_blocks)
        self.critic = PlayWMCritic(C, s, critic_channels, critic_hidden, critic_pool, gamma)
        self.proposer = PlayWMProposer(phi_dim, action_dim, prop_hidden, prop_layers)
        self.register_buffer("action_set", torch.zeros(n_actions, action_dim))
        self.action_dim = action_dim

    def snap(self, action: torch.Tensor) -> torch.Tensor:
        """(..., A) raw actions -> the nearest row of `action_set` (Euclidean)."""
        d = (action[..., None, :] - self.action_set).pow(2).sum(-1)  # (..., K)
        return self.action_set[d.argmin(-1)]
