"""Pure-PyTorch LARS (Layer-wise Adaptive Rate Scaling) optimizer.

Paper: "Large Batch Training of Convolutional Networks" (You et al., 2017). Used for large-batch
self-supervised pretraining in SimCLR, BYOL, Barlow Twins, and VICReg. Each adapted parameter
tensor `w` with gradient `g` gets a local trust ratio

    trust = eta * ||w|| / (||g|| + weight_decay * ||w||)

and the update ``trust * (g + weight_decay * w)`` feeds heavy-ball momentum
(``buf = momentum * buf + update``, ``w -= lr * buf``). The trust ratio falls back to 1 when
``||w||`` or the denominator is 0. 1D parameters (biases, LayerNorm / BatchNorm affine weights)
are excluded from both weight decay and trust-ratio adaptation and take plain momentum SGD steps.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn


def split_lars_params(
    params: Iterable[nn.Parameter],
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable parameters into LARS-adapted weights and excluded 1D parameters.

    Args:
        params: Iterable of parameters.

    Returns:
        `(adapted_params, excluded_params)`: tensors with `ndim > 1` get weight decay and the trust
        ratio; 1D tensors (biases, norm weights) get neither. Frozen parameters and duplicates are
        skipped.
    """
    adapted: list[nn.Parameter] = []
    excluded: list[nn.Parameter] = []
    seen: set[int] = set()
    for param in params:
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        (adapted if param.ndim > 1 else excluded).append(param)
    return adapted, excluded


class LARS(torch.optim.Optimizer):
    """LARS optimizer with automatic exclusion of 1D parameters.

    When passed a flat iterable of parameters, tensors with `ndim > 1` form a decayed, adapted group
    (`decay=True, lars_adaptation=True`) and 1D tensors form an excluded group (`decay=False,
    lars_adaptation=False, weight_decay=0.0`). Explicit parameter groups may set `lr`, `momentum`,
    `weight_decay`, `eta`, `lars_adaptation`, `decay`, and `lr_scale`.

    Args:
        params: Parameter iterable or list of parameter group dicts.
        lr: Base learning rate.
        momentum: Heavy-ball momentum factor (default 0.9).
        weight_decay: L2 weight decay added to the gradient of adapted groups (default 1e-6).
        eta: Trust coefficient (default 1e-3).
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 1e-6,
        eta: float = 1e-3,
    ):
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if eta <= 0.0:
            raise ValueError(f"eta must be > 0, got {eta}")

        param_list = list(params)
        if not param_list:
            raise ValueError("LARS received an empty parameter list.")

        if isinstance(param_list[0], dict):
            groups: list[dict[str, Any]] = param_list  # type: ignore[assignment]
        else:
            adapted, excluded = split_lars_params(param_list)  # type: ignore[arg-type]
            groups = []
            if adapted:
                groups.append({"params": adapted, "decay": True, "lars_adaptation": True})
            if excluded:
                groups.append(
                    {
                        "params": excluded,
                        "decay": False,
                        "lars_adaptation": False,
                        "weight_decay": 0.0,
                    }
                )
            if not groups:
                # All passed parameters were frozen; keep one group so Optimizer init succeeds.
                groups.append({"params": param_list, "decay": False, "lars_adaptation": False})

        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "eta": float(eta),
            "lars_adaptation": True,
            "decay": True,
            "lr_scale": 1.0,
        }
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        """Perform one LARS optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            wd = float(group["weight_decay"])
            eta = float(group["eta"])
            adapt = bool(group["lars_adaptation"])
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("LARS does not support sparse gradients.")

                update = grad.add(param, alpha=wd) if wd != 0.0 else grad.clone()
                if adapt:
                    w_norm = torch.linalg.vector_norm(param)
                    g_norm = torch.linalg.vector_norm(grad)
                    denom = g_norm + wd * w_norm
                    ok = (w_norm > 0) & (denom > 0)
                    # Divide by 1 where the ratio is undefined so `where` never sees inf / nan.
                    trust = torch.where(
                        ok, eta * w_norm / torch.where(ok, denom, torch.ones_like(denom)),
                        torch.ones_like(denom),
                    )
                    update.mul_(trust)

                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buf: torch.Tensor = state["momentum_buffer"]
                buf.mul_(momentum).add_(update)
                param.add_(buf, alpha=-lr)

        return loss
