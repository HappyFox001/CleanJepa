"""Facade re-exporting optional Triton kernels (`sigreg_kernel` and `rope_kernel`)."""

from __future__ import annotations

from cleanjepa.systems.rope_kernel import fused_apply_rope, fused_apply_rope_qk
from cleanjepa.systems.sigreg_kernel import (
    HAS_TRITON,
    _sigreg_epps_pulley_analytic_backward,  # noqa: F401
    fused_sigreg_epps_pulley,
)

__all__ = [
    "HAS_TRITON",
    "fused_apply_rope",
    "fused_apply_rope_qk",
    "fused_sigreg_epps_pulley",
]
