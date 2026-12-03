"""Momentum schedules of `EMAEncoder`: endpoints, shape, dispatch, and the EMA recurrence."""

import math

import pytest
import torch
from torch import nn

from cleanjepa.regularizers import EMAEncoder

BASE, FINAL, TOTAL = 0.996, 1.0, 100


def test_linear_momentum_is_pinned():
    """The shipped linear schedule keeps its exact formula, so existing recipes cannot drift."""
    for step in (0, TOTAL // 2, TOTAL):
        progress = min(max(step / max(TOTAL, 1), 0.0), 1.0)
        assert EMAEncoder.linear_momentum(step, TOTAL) == BASE + (FINAL - BASE) * progress


def test_cosine_momentum_endpoints_and_clamping():
    assert EMAEncoder.cosine_momentum(0, TOTAL) == BASE
    assert EMAEncoder.cosine_momentum(TOTAL, TOTAL) == FINAL
    assert EMAEncoder.cosine_momentum(TOTAL // 2, TOTAL) == pytest.approx((BASE + FINAL) / 2)
    # Progress is clamped to [0, 1] exactly as in linear_momentum.
    assert EMAEncoder.cosine_momentum(-5, TOTAL) == BASE
    assert EMAEncoder.cosine_momentum(TOTAL + 5, TOTAL) == FINAL
    assert EMAEncoder.cosine_momentum(3, 0) == FINAL  # max(total_steps, 1) clamps progress to 1


def test_cosine_momentum_shape():
    values = [EMAEncoder.cosine_momentum(s, TOTAL) for s in range(TOTAL + 1)]
    assert all(a <= b for a, b in zip(values, values[1:]))  # monotonically non-decreasing
    assert all(BASE <= v <= FINAL for v in values)
    # At intermediate steps the cosine matches the official formulation and sits below the ramp.
    for step in (TOTAL // 4, TOTAL // 3):
        progress = step / TOTAL
        official = FINAL + 0.5 * (BASE - FINAL) * (1.0 + math.cos(math.pi * progress))
        assert EMAEncoder.cosine_momentum(step, TOTAL) == pytest.approx(official)
        assert EMAEncoder.cosine_momentum(step, TOTAL) < EMAEncoder.linear_momentum(step, TOTAL)
    # Both schedules agree at the start, midpoint, and end.
    for step in (0, TOTAL // 2, TOTAL):
        assert EMAEncoder.cosine_momentum(step, TOTAL) == pytest.approx(EMAEncoder.linear_momentum(step, TOTAL))


def test_momentum_schedule_dispatch():
    step = TOTAL // 4
    assert EMAEncoder.momentum_schedule("constant", step, TOTAL) == BASE
    assert EMAEncoder.momentum_schedule("linear", step, TOTAL) == EMAEncoder.linear_momentum(step, TOTAL)
    assert EMAEncoder.momentum_schedule("cosine", step, TOTAL) == EMAEncoder.cosine_momentum(step, TOTAL)
    with pytest.raises(ValueError):
        EMAEncoder.momentum_schedule("sine", step, TOTAL)


def test_update_with_cosine_schedule_matches_closed_form():
    """`update` with schedule-derived momenta reproduces m * target + (1 - m) * online exactly."""
    torch.manual_seed(0)
    online = nn.Linear(4, 4)
    ema = EMAEncoder(online)
    target_weight = next(ema.target.parameters())
    online_weight = next(online.parameters())
    for step in range(5):
        with torch.no_grad():
            for p in online.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        momentum = EMAEncoder.momentum_schedule("cosine", step, 10)
        expected = momentum * target_weight + (1.0 - momentum) * online_weight
        ema.update(online, momentum)
        assert torch.allclose(next(ema.target.parameters()), expected, atol=1e-6)
