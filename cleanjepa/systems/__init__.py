"""Systems scaling helpers (activation checkpointing, FSDP2) and optional Triton kernels."""

from __future__ import annotations

from cleanjepa.systems.kernels import (
    HAS_TRITON,
    fused_apply_rope,
    fused_apply_rope_qk,
    fused_sigreg_epps_pulley,
)
from cleanjepa.systems.rdmreg_kernel import fused_rdmreg_loss
from cleanjepa.systems.scaling import (
    apply_activation_checkpointing,
    apply_fsdp2,
    count_checkpointed_blocks,
    remove_activation_checkpointing,
)

__all__ = [
    "HAS_TRITON",
    "apply_activation_checkpointing",
    "apply_fsdp2",
    "count_checkpointed_blocks",
    "fused_apply_rope",
    "fused_apply_rope_qk",
    "fused_rdmreg_loss",
    "fused_sigreg_epps_pulley",
    "remove_activation_checkpointing",
]
