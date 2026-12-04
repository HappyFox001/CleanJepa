"""Run the whole suite on the CPU, also on a machine with a GPU.

The recipes pick CUDA (or MPS) when it is available, where TF32, autotuned kernels and
nondeterministic reductions break the suite's bitwise resume checks and known answers. CI is
CPU-only, so the suite is pinned to the CPU everywhere; GPU paths are checked by manual smoke runs.
"""

from __future__ import annotations

import os

import pytest
import torch

# Hidden before CUDA initializes, and inherited by recipes the tests start as subprocesses.
os.environ["CUDA_VISIBLE_DEVICES"] = ""


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report no accelerator; tests that fake one patch these again on top."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
