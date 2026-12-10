"""Frozen Eyes compact adapter for planning with frozen visual encoders.

Frozen Eyes (Fang et al., "Efficient Latent Planning with Pretrained Encoders",
arXiv:2612.06637, §3.1-3.2) replaces dense patch rollouts with one compact state per frame:
a fixed readout of the frozen encoder (CLS, patch mean, or a g x g spatial grid) is standardized
and mapped to a 192-dimensional state by a learned adapter. The adapter and the causal predictor
are trained while the visual backbone stays frozen; planning then propagates only compact states.

Differences from the paper: the fixed training-set feature standardization is approximated by a
LayerNorm on the readout, and the affine output rescaling is left to the first optimizer steps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class FrozenEyesAdapter(nn.Module):
    """Map a fixed encoder readout to a compact planning state (Frozen Eyes Eq. 2).

    Args:
        encoder_dim: Channel width `c` of the frozen encoder features.
        embed_dim: Compact state width `d` (paper default: 192).
        readout: `"cls"` (one global vector), `"mean"` (average patch tokens), or `"grid"`
            (average patches into a `grid x grid` spatial grid and concatenate).
        grid: `g` for the `"grid"` readout.
        mode: `"linear"` for the affine adapter or `"mlp"` for the affine map plus a residual
            MLP branch (LayerNorm, three GELU hidden layers, zero-initialized linear output).
        hidden: Width of the residual MLP hidden layers.
        input_grid: Spatial side of the encoder's patch grid when known (the encoder's
            `grid_size`). Supplying it keeps the readout compile-safe; otherwise it is inferred
            from the token count.
    """

    def __init__(
        self,
        encoder_dim: int,
        embed_dim: int = 192,
        readout: str = "grid",
        grid: int = 2,
        mode: str = "mlp",
        hidden: int = 2048,
        input_grid: int | None = None,
    ):
        super().__init__()
        if readout not in ("cls", "mean", "grid"):
            raise ValueError(f"Unsupported readout={readout!r}; use 'cls', 'mean', or 'grid'.")
        if mode not in ("linear", "mlp"):
            raise ValueError(f"Unsupported adapter mode={mode!r}; use 'linear' or 'mlp'.")
        if grid < 1:
            raise ValueError(f"grid must be >= 1, got {grid}.")
        if input_grid is not None and input_grid < 1:
            raise ValueError(f"input_grid must be >= 1, got {input_grid}.")
        if embed_dim < 1 or encoder_dim < 1:
            raise ValueError("encoder_dim and embed_dim must be positive.")
        self.encoder_dim = int(encoder_dim)
        self.embed_dim = int(embed_dim)
        self.readout = readout
        self.grid = int(grid)
        self.input_grid = None if input_grid is None else int(input_grid)
        self.mode = mode
        self.feature_dim = self.encoder_dim * (self.grid**2 if readout == "grid" else 1)
        self.norm = nn.LayerNorm(self.feature_dim)
        self.linear = nn.Linear(self.feature_dim, self.embed_dim)
        if mode == "mlp":
            layers: list[nn.Module] = []
            width = self.feature_dim
            for _ in range(3):
                layers.extend([nn.Linear(width, hidden), nn.GELU()])
                width = hidden
            layers.append(nn.Linear(width, self.embed_dim))
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
            self.mlp: nn.Module | None = nn.Sequential(*layers)
        else:
            self.mlp = None

    def read(self, features: torch.Tensor) -> torch.Tensor:
        """Encoder output -> `(B, m)` readout.

        Args:
            features: `(B, c)` for a CLS readout or `(B, N, c)` patch tokens for mean/grid.
        """
        if self.readout == "cls":
            if features.ndim != 2:
                raise ValueError(f"cls readout expects (B, c) features, got {tuple(features.shape)}.")
            return features
        if features.ndim != 3:
            raise ValueError(
                f"{self.readout} readout expects (B, N, c) patch features, got {tuple(features.shape)}."
            )
        if self.readout == "mean":
            return features.mean(dim=1)
        n = features.size(1)
        side = self.input_grid if self.input_grid is not None else math.isqrt(n)
        if side * side != n:
            raise ValueError(f"grid readout needs a square patch grid, got N={n} tokens.")
        b, _, c = features.shape
        x = features.transpose(1, 2).reshape(b, c, side, side)
        x = F.adaptive_avg_pool2d(x, (self.grid, self.grid))
        return x.flatten(1)

    def forward_readout(self, readout: torch.Tensor) -> torch.Tensor:
        """A precomputed readout `(..., feature_dim)` -> compact state `(..., embed_dim)`.

        `forward` is `forward_readout(read(features))`; cached Frozen Eyes features use this
        entry point directly.
        """
        x = self.norm(readout)
        out = self.linear(x)
        if self.mlp is not None:
            out = out + self.mlp(x)
        return out

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Encoder features -> compact state `(B, embed_dim)`."""
        return self.forward_readout(self.read(features))
