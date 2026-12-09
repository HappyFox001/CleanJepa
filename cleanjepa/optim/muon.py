"""Pure-PyTorch Muon optimizer with auxiliary AdamW and optimizer builder.

Papers: "Muon is an optimizer for hidden layers in neural networks" (Jordan et al., 2024) and
"Muon is Scalable for LLM Training" (Liu et al., 2025, Moonlight). Muon applies Nesterov momentum
and a 5-step quintic Newton-Schulz orthogonalization to 2D hidden weight matrices, while 1D
parameters (biases, norms), input convolutions/embeddings, and output heads use decoupled AdamW
within the same `torch.optim.Optimizer` state dict.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from cleanjepa.configs.schema import OptimConfig
from cleanjepa.optim.lars import LARS, split_lars_params

_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_DEFAULT_EXCLUDE_NAMES: tuple[str, ...] = (
    "embed",
    "pos_embed",
    "cls_token",
    "mask_token",
    "head",
    "classifier",
)
_NO_DECAY_TOKENS: tuple[str, ...] = ("bias", "pos_embed", "cls_token", "mask_token")


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Approximate the polar orthogonal factor `U V^T` of a 2D matrix via quintic Newton-Schulz.

    Iterates ``X <- a X + b (X X^T) X + c (X X^T)^2 X`` with coefficients
    ``(3.4445, -4.7750, 2.0315)`` after Frobenius-norm normalization so every singular value
    starts in ``(0, 1]``. Leaves the singular vectors invariant and compresses singular values
    into a narrow band around 1 without needing SVD.

    Args:
        grad: 2D tensor of shape `(M, N)`.
        steps: Number of Newton-Schulz iterations (default 5).
        eps: Lower bound guarding division by the Frobenius norm.
        compute_dtype: Dtype used inside the iteration. Defaults to `torch.bfloat16` on CUDA
            devices that support BF16, and `torch.float32` on CPU/MPS.

    Returns:
        `(M, N)` tensor in `grad.dtype` with nearly orthogonal rows (if `M <= N`) or columns
        (if `M > N`).
    """
    if grad.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got {grad.ndim}D")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    if compute_dtype is None:
        if grad.is_cuda and torch.cuda.is_bf16_supported():
            work_dtype = torch.bfloat16
        else:
            work_dtype = torch.float32
    else:
        work_dtype = compute_dtype

    a, b, c = _NS_COEFFS
    x = grad.to(dtype=work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT  # (N, M) with rows <= cols so A = X @ X^T has shape (min, min).

    x = x / x.norm().clamp_min(eps)
    for _ in range(steps):
        gram = x @ x.mT  # (R, R)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


def _muon_lr_scale(rows: int, cols: int, adjust_lr: str) -> float:
    """Aspect-ratio / RMS scaling factor for a `(rows, cols)` orthogonalized update."""
    if adjust_lr == "match_rms":
        # Moonlight (2025): orthogonalized (M, N) has entry RMS 1/sqrt(max(M, N));
        # scaling by 0.2 * sqrt(max(M, N)) matches AdamW's ~0.2 update RMS at the same LR.
        return 0.2 * math.sqrt(max(rows, cols))
    if adjust_lr == "spectral":
        return math.sqrt(max(1.0, rows / cols))
    if adjust_lr == "none":
        return 1.0
    raise ValueError(
        f"Unknown adjust_lr={adjust_lr!r}; expected 'match_rms', 'spectral', or 'none'."
    )


def _is_excluded_name(name: str, exclude_names: Sequence[str]) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in exclude_names)


def _is_no_decay_param(name: str, param: nn.Parameter) -> bool:
    if param.ndim <= 1:
        return True
    lower = name.lower()
    return any(lower.endswith(tok) or f".{tok}" in lower for tok in _NO_DECAY_TOKENS)


def split_muon_params(
    modules: nn.Module | Iterable[nn.Module] | Iterable[nn.Parameter],
    *,
    exclude_names: Sequence[str] = _DEFAULT_EXCLUDE_NAMES,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable parameters into Muon 2D hidden weights and auxiliary AdamW groups.

    2D weights of hidden `nn.Linear` layers go to Muon (`use_muon=True, decay=True`). Parameters of
    `nn.Embedding` modules, parameters whose names match `exclude_names` (embeddings, patch/tubelet
    embeddings, classifier heads), and non-2D tensors go to auxiliary AdamW, further split into
    decayed multi-dimensional weights and non-decayed 1D/bias/norm/token parameters.

    Args:
        modules: A single `nn.Module`, an iterable of `nn.Module`s, or an iterable of
            `nn.Parameter`s.
        exclude_names: Case-insensitive name substrings kept on auxiliary AdamW even when 2D.

    Returns:
        `(muon_2d_params, adam_decay_params, adam_nodecay_params)` with duplicates removed and
        frozen parameters skipped.
    """
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_nodecay: list[nn.Parameter] = []
    seen: set[int] = set()

    if isinstance(modules, nn.Module):
        module_list: list[nn.Module] = [modules]
        raw_params: list[nn.Parameter] | None = None
    else:
        items = list(modules)
        if not items:
            return muon_params, adam_decay, adam_nodecay
        if all(isinstance(item, nn.Module) for item in items):
            module_list = items  # type: ignore[assignment]
            raw_params = None
        elif all(isinstance(item, nn.Parameter) for item in items):
            module_list = []
            raw_params = items  # type: ignore[assignment]
        else:
            raise TypeError(
                "split_muon_params expects an nn.Module, an iterable of nn.Modules, "
                "or an iterable of nn.Parameters."
            )

    if raw_params is not None:
        for param in raw_params:
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim == 2:
                muon_params.append(param)
            elif param.ndim > 1:
                adam_decay.append(param)
            else:
                adam_nodecay.append(param)
        return muon_params, adam_decay, adam_nodecay

    embedding_param_ids: set[int] = set()
    for mod in module_list:
        for sub in mod.modules():
            if isinstance(sub, nn.Embedding):
                for p in sub.parameters(recurse=False):
                    embedding_param_ids.add(id(p))

    for mod in module_list:
        for name, param in mod.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            is_emb = id(param) in embedding_param_ids
            if param.ndim == 2 and not is_emb and not _is_excluded_name(name, exclude_names):
                muon_params.append(param)
            elif _is_no_decay_param(name, param):
                adam_nodecay.append(param)
            else:
                adam_decay.append(param)

    return muon_params, adam_decay, adam_nodecay


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden weights with built-in auxiliary AdamW for other parameters.

    When passed a flat iterable of parameters, 2D tensors automatically receive Muon updates
    (`use_muon=True, decay=True`), higher-rank tensors receive decayed AdamW (`use_muon=False,
    decay=True`), and 1D tensors receive non-decayed AdamW (`use_muon=False, decay=False,
    weight_decay=0.0`). Explicit parameter groups may set `use_muon`, `decay`, `lr_scale`,
    `momentum`, `nesterov`, `ns_steps`, `betas`, `eps`, `weight_decay`, and `adjust_lr`.

    Args:
        params: Parameter iterable or list of parameter group dicts.
        lr: Base learning rate.
        momentum: Momentum factor for Muon groups (default 0.95).
        nesterov: Use Nesterov lookahead momentum in Muon groups (default True).
        ns_steps: Number of Newton-Schulz iterations (default 5).
        weight_decay: Decoupled weight decay for decayed groups (default 0.04).
        betas: `(beta1, beta2)` coefficients for auxiliary AdamW groups.
        eps: Numerical epsilon for auxiliary AdamW groups.
        adjust_lr: Aspect-ratio/RMS scaling for Muon updates (`"match_rms"`, `"spectral"`,
            or `"none"`).
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.04,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        adjust_lr: str = "match_rms",
    ):
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if adjust_lr not in ("match_rms", "spectral", "none"):
            raise ValueError(
                f"Unknown adjust_lr={adjust_lr!r}; expected 'match_rms', 'spectral', or 'none'."
            )

        param_list = list(params)
        if not param_list:
            raise ValueError("Muon received an empty parameter list.")

        if isinstance(param_list[0], dict):
            groups: list[dict[str, Any]] = param_list  # type: ignore[assignment]
        else:
            muon_p, adam_decay_p, adam_nodecay_p = split_muon_params(
                param_list  # type: ignore[arg-type]
            )
            groups = []
            if muon_p:
                groups.append({"params": muon_p, "use_muon": True, "decay": True})
            if adam_decay_p:
                groups.append({"params": adam_decay_p, "use_muon": False, "decay": True})
            if adam_nodecay_p:
                groups.append(
                    {
                        "params": adam_nodecay_p,
                        "use_muon": False,
                        "decay": False,
                        "weight_decay": 0.0,
                    }
                )
            if not groups:
                # All passed parameters were frozen; keep one group so Optimizer init succeeds.
                groups.append({"params": param_list, "use_muon": False, "decay": False})

        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "weight_decay": float(weight_decay),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "adjust_lr": adjust_lr,
            "use_muon": True,
            "decay": True,
            "lr_scale": 1.0,
        }
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        """Perform one Muon / auxiliary AdamW optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group["use_muon"])

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                adjust_lr = str(group["adjust_lr"])
                for param in group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError("Muon does not support sparse gradients.")

                    state = self.state[param]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(param)
                    buf: torch.Tensor = state["momentum_buffer"]
                    buf.lerp_(grad, 1.0 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf

                    if update.ndim < 2:
                        raise ValueError(
                            f"Muon group received a {update.ndim}D parameter; "
                            "place 1D parameters in a group with use_muon=False."
                        )
                    orig_shape = update.shape
                    if update.ndim > 2:
                        update_2d = update.reshape(orig_shape[0], -1)
                    else:
                        update_2d = update

                    ortho = zeropower_via_newtonschulz5(update_2d, steps=ns_steps)
                    scale = _muon_lr_scale(ortho.size(0), ortho.size(1), adjust_lr)
                    if wd != 0.0:
                        param.mul_(1.0 - lr * wd)
                    param.add_(ortho.reshape(orig_shape), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for param in group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError(
                            "Muon auxiliary AdamW does not support sparse gradients."
                        )

                    state = self.state[param]
                    if "step" not in state:
                        state["step"] = torch.zeros((), dtype=torch.int64)
                        state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)

                    step_t: torch.Tensor = state["step"]
                    step_t += 1
                    step_int = int(step_t.item())
                    exp_avg: torch.Tensor = state["exp_avg"]
                    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                    grad_fp32 = grad.float()
                    exp_avg.lerp_(grad_fp32, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1**step_int
                    bias_c2 = 1.0 - beta2**step_int
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)

                    if wd != 0.0:
                        param.mul_(1.0 - lr * wd)
                    param.add_((exp_avg / denom).to(dtype=param.dtype), alpha=-step_size)

        return loss


MuonWithAuxAdam = Muon


def _extract_optim_dict(cfg: OptimConfig | Mapping[str, object]) -> dict[str, Any]:
    if isinstance(cfg, OptimConfig):
        return {
            "optimizer": cfg.optimizer,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "betas": cfg.betas,
        }
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError(f"Expected OptimConfig or Mapping, got {type(cfg).__name__}")


def _collect_trainable_params(
    model: nn.Module | Sequence[nn.Module] | Iterable[nn.Parameter],
) -> list[nn.Parameter]:
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    if isinstance(model, nn.Module):
        source: Iterable[nn.Parameter] = model.parameters()
    else:
        items = list(model)
        if items and all(isinstance(item, nn.Module) for item in items):
            source = [p for m in items for p in m.parameters()]  # type: ignore[union-attr]
        else:
            source = items  # type: ignore[assignment]
    for p in source:
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            params.append(p)
    return params


def build_optimizer(
    model: nn.Module | Sequence[nn.Module] | Iterable[nn.Parameter],
    cfg: OptimConfig | Mapping[str, object],
    *,
    device: torch.device | None = None,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adjust_lr: str = "match_rms",
    aux_lr: float | None = None,
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    """Build an optimizer (`"adamw"`, `"muon"`, or `"lars"`) from an `OptimConfig` or mapping.

    Args:
        model: Single `nn.Module`, sequence of `nn.Module`s (e.g. `[encoder, predictor]`), or
            iterable of `nn.Parameter`s.
        cfg: `OptimConfig` dataclass or plain mapping containing `optimizer`, `lr`,
            `weight_decay`, and optional `betas` / Muon kwargs.
        device: Optional device hint used to enable CUDA fused AdamW when `optimizer="adamw"`.
            Inferred from the first trainable parameter when omitted.
        momentum: Muon momentum factor (overridden by `cfg["momentum"]` if present). LARS uses
            `cfg["momentum"]` when present and 0.9 otherwise.
        nesterov: Use Nesterov momentum in Muon (overridden by `cfg["nesterov"]` if present).
        ns_steps: Newton-Schulz iteration count (overridden by `cfg["ns_steps"]` if present).
        adjust_lr: Muon update RMS/aspect scaling mode (`"match_rms"`, `"spectral"`, `"none"`).
        aux_lr: Optional distinct base LR for Muon's auxiliary AdamW parameter groups; when set,
            auxiliary groups record `lr_scale = aux_lr / lr` so `apply_lr_wd` keeps the ratio.
        eps: AdamW numerical epsilon.

    LARS reads `cfg["eta"]` (trust coefficient, default 1e-3) and excludes 1D parameters from
    weight decay and trust-ratio adaptation.

    Returns:
        Configured `torch.optim.AdamW`, `Muon`, or `LARS` optimizer whose parameter groups expose
        `"decay"` and `"lr_scale"` metadata.
    """
    raw = _extract_optim_dict(cfg)
    name = str(raw.get("optimizer", "adamw")).lower()
    lr = float(raw.get("lr", 1e-3))
    weight_decay = float(raw.get("weight_decay", 0.04))
    raw_betas = raw.get("betas", (0.9, 0.95))
    betas = (float(raw_betas[0]), float(raw_betas[1]))
    opt_eps = float(raw.get("eps", eps))

    if name == "adamw":
        trainable = _collect_trainable_params(model)
        if not trainable:
            raise ValueError("build_optimizer received no trainable parameters.")
        if device is None:
            device = trainable[0].device
        decay_params = [p for p in trainable if p.ndim > 1]
        nodecay_params = [p for p in trainable if p.ndim <= 1]
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "decay": True, "lr_scale": 1.0})
        if nodecay_params:
            groups.append(
                {
                    "params": nodecay_params,
                    "decay": False,
                    "weight_decay": 0.0,
                    "lr_scale": 1.0,
                }
            )
        if device.type == "cuda":
            try:
                return torch.optim.AdamW(
                    groups,
                    lr=lr,
                    weight_decay=weight_decay,
                    betas=betas,
                    eps=opt_eps,
                    fused=True,
                )
            except (TypeError, RuntimeError):
                pass
        return torch.optim.AdamW(
            groups, lr=lr, weight_decay=weight_decay, betas=betas, eps=opt_eps
        )

    if name == "muon":
        muon_p, adam_decay_p, adam_nodecay_p = split_muon_params(model)
        if not (muon_p or adam_decay_p or adam_nodecay_p):
            raise ValueError("build_optimizer received no trainable parameters.")
        muon_momentum = float(raw.get("momentum", momentum))
        muon_nesterov = bool(raw.get("nesterov", nesterov))
        muon_ns_steps = int(raw.get("ns_steps", ns_steps))
        muon_adjust_lr = str(raw.get("adjust_lr", adjust_lr))
        eff_aux_lr = raw.get("aux_lr", aux_lr)
        aux_scale = (
            float(eff_aux_lr) / lr
            if eff_aux_lr is not None and lr > 0.0
            else 1.0
        )
        aux_group_lr = float(eff_aux_lr) if eff_aux_lr is not None else lr

        muon_groups: list[dict[str, Any]] = []
        if muon_p:
            muon_groups.append(
                {
                    "params": muon_p,
                    "use_muon": True,
                    "decay": True,
                    "lr": lr,
                    "lr_scale": 1.0,
                }
            )
        if adam_decay_p:
            muon_groups.append(
                {
                    "params": adam_decay_p,
                    "use_muon": False,
                    "decay": True,
                    "lr": aux_group_lr,
                    "lr_scale": aux_scale,
                }
            )
        if adam_nodecay_p:
            muon_groups.append(
                {
                    "params": adam_nodecay_p,
                    "use_muon": False,
                    "decay": False,
                    "weight_decay": 0.0,
                    "lr": aux_group_lr,
                    "lr_scale": aux_scale,
                }
            )
        return Muon(
            muon_groups,
            lr=lr,
            momentum=muon_momentum,
            nesterov=muon_nesterov,
            ns_steps=muon_ns_steps,
            weight_decay=weight_decay,
            betas=betas,
            eps=opt_eps,
            adjust_lr=muon_adjust_lr,
        )

    if name == "lars":
        adapted, excluded = split_lars_params(_collect_trainable_params(model))
        if not (adapted or excluded):
            raise ValueError("build_optimizer received no trainable parameters.")
        lars_groups: list[dict[str, Any]] = []
        if adapted:
            lars_groups.append(
                {"params": adapted, "decay": True, "lars_adaptation": True, "lr_scale": 1.0}
            )
        if excluded:
            lars_groups.append(
                {
                    "params": excluded,
                    "decay": False,
                    "lars_adaptation": False,
                    "weight_decay": 0.0,
                    "lr_scale": 1.0,
                }
            )
        return LARS(
            lars_groups,
            lr=lr,
            momentum=float(raw.get("momentum", 0.9)),
            weight_decay=weight_decay,
            eta=float(raw.get("eta", 1e-3)),
        )

    raise ValueError(f"Unknown optimizer {name!r}; expected 'adamw', 'muon', or 'lars'.")


def apply_lr_wd(
    optimizer: torch.optim.Optimizer,
    lr: float,
    weight_decay: float | None = None,
) -> None:
    """Apply scheduled learning rate (respecting `lr_scale`) and optional weight decay in place.

    Args:
        optimizer: Optimizer built by `build_optimizer` (or any PyTorch optimizer).
        lr: Scheduled base learning rate for the current step.
        weight_decay: If provided, applied to every param group with `group.get("decay", True)`.
    """
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("lr_scale", 1.0))
        if weight_decay is not None and group.get("decay", True):
            group["weight_decay"] = weight_decay
