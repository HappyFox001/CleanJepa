"""Exponential Moving Average (EMA) target encoder for I-JEPA / V-JEPA."""

from __future__ import annotations

import copy

import torch
from torch import nn


class EMAEncoder(nn.Module):
    """Frozen momentum copy of an online encoder, updated by EMA.

    The target always stays in eval mode, so dropout never adds noise to the prediction targets.
    """

    def __init__(self, online_encoder: nn.Module):
        super().__init__()
        self.target = copy.deepcopy(online_encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.target.eval()

    def train(self, mode: bool = True) -> EMAEncoder:
        """Set the wrapper's mode but keep the target in eval mode."""
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def update(self, online_encoder: nn.Module, momentum: float) -> None:
        for p_t, p_o in zip(self.target.parameters(), online_encoder.parameters(), strict=True):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)
        # Buffers (e.g. BatchNorm statistics) are already running values, so copy them directly.
        for b_t, b_o in zip(self.target.buffers(), online_encoder.buffers(), strict=True):
            b_t.copy_(b_o)

    @staticmethod
    def linear_momentum(step: int, total_steps: float, base: float = 0.996, final: float = 1.0) -> float:
        """Linear schedule used by the official I-JEPA (base 0.996) and V-JEPA (base 0.998) code."""
        progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
        return base + (final - base) * progress

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.target(*args, **kwargs)
