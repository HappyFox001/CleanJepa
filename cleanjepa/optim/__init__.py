"""Pure-PyTorch optimizers and training schedules for CleanJepa.

Provides:
- `Muon` / `MuonWithAuxAdam` (Newton-Schulz orthogonalized momentum for 2D hidden weights
  paired with auxiliary AdamW for 1D/embedding/head parameters), `LARS` (layer-wise trust-ratio
  momentum SGD), and `build_optimizer`.
- `cosine_lr`, `wsd_lr` (Warmup-Stable-Decay with stage-2 cooldown support), `constant_lr`,
  `cosine_weight_decay`, `linear_ema_momentum`, `linear_warmup_weight`, and `build_lr_schedule`.
"""

from __future__ import annotations

from cleanjepa.optim.lars import LARS, split_lars_params
from cleanjepa.optim.muon import (
    Muon,
    MuonWithAuxAdam,
    apply_lr_wd,
    build_optimizer,
    split_muon_params,
    zeropower_via_newtonschulz5,
)
from cleanjepa.optim.schedules import (
    build_lr_schedule,
    constant_lr,
    cosine_lr,
    cosine_weight_decay,
    linear_ema_momentum,
    linear_warmup_weight,
    wsd_lr,
)

__all__ = [
    "LARS",
    "Muon",
    "MuonWithAuxAdam",
    "apply_lr_wd",
    "build_lr_schedule",
    "build_optimizer",
    "constant_lr",
    "cosine_lr",
    "cosine_weight_decay",
    "linear_ema_momentum",
    "linear_warmup_weight",
    "split_lars_params",
    "split_muon_params",
    "wsd_lr",
    "zeropower_via_newtonschulz5",
]
