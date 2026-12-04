"""Evaluation tools for JEPA world models: collapse diagnostics and rollout error.

- `latent_diagnostics` / `effective_rank`: representation health during training. Low std or low
  effective rank signals collapse; a vanishing temporal delta signals slow-feature collapse.
- `rollout_mse`: open-loop autoregressive latent rollout error per step.

Planning success, in the runtime environments of `cleanjepa.worlds`, is measured by the `eval_*`
recipes.
"""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.utils import eval_mode


def _flatten_samples(emb: torch.Tensor) -> torch.Tensor:
    """Convert (B, D), (B, T, D), or (B, T, N, D) -> (M, D) in FP32 without pooling spatial N."""
    x = emb.detach().float()
    if x.ndim == 4:
        # Pool spatial tokens per frame first so static spatial textures cannot inflate rank/std.
        x = x.mean(dim=2)
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    elif x.ndim != 2:
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
    return x


@torch.no_grad()
def effective_rank(emb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Roy & Vetterli spectral effective rank of centered embeddings in [1, min(M, D)].

    This is scale-invariant, so it cannot detect collapse on its own: embeddings that have shrunk
    to near-zero noise can still score high. Always check it together with `emb_std`.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for eigenvalues and logarithm.

    Returns:
        Scalar FP32 tensor representing effective dimensionality (1.0 = complete rank collapse).
    """
    x = _flatten_samples(emb)
    x = x - x.mean(dim=0, keepdim=True)
    # Eigenvalues of sample covariance are proportional to squared singular values.
    svals = torch.linalg.svdvals(x)
    eigs = svals.square()
    total = eigs.sum()
    if total <= eps:
        return torch.tensor(1.0, device=x.device, dtype=torch.float32)
    p = (eigs / total).clamp_min(eps)
    entropy = -(p * p.log()).sum()
    return entropy.exp()


@torch.no_grad()
def latent_diagnostics(emb: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """Compute representation collapse and temporal dynamics diagnostics in FP32.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for variance square root.

    Returns:
        Dictionary of detached scalar tensors:
            - `emb_std`: Mean per-dimension standard deviation across samples.
            - `emb_min_std`: Minimum per-dimension std (catches dead dimensions).
            - `eff_rank`: Spectral effective rank in [1, min(M, D)].
            - `delta_norm`: Mean L2 norm of single-step temporal changes (only when T >= 2).
    """
    flat = _flatten_samples(emb)
    std = (flat.var(dim=0, unbiased=False) + eps).sqrt()
    stats: dict[str, torch.Tensor] = {
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "eff_rank": effective_rank(emb),
    }

    if emb.ndim >= 3 and emb.size(1) >= 2:
        x = emb.detach().float()
        delta = x[:, 1:] - x[:, :-1]
        stats["delta_norm"] = delta.norm(p=2, dim=-1).mean()

    return stats


@torch.no_grad()
def rollout_mse(
    model: JEPAWorldModel,
    pixels: torch.Tensor,
    actions: torch.Tensor,
    init_steps: int = 1,
) -> dict[str, torch.Tensor]:
    """Measure open-loop autoregressive latent rollout MSE over a trajectory batch.

    Args:
        model: JEPAWorldModel instance.
        pixels: (B, T, C, H, W) trajectory frames with T > init_steps.
        actions: (B, T, A) aligned action sequence.
        init_steps: Number of initial ground-truth frames provided as context (default 1).

    Returns:
        Dictionary with `rollout_mse_1` .. `rollout_mse_{T-init_steps}` and `rollout_mse_mean`.
    """
    T = pixels.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must be in [1, T - 1] for T={T}")

    with eval_mode(model):
        gt_emb = model.encode_pixels(pixels)
        pred_emb = model.rollout(gt_emb[:, :init_steps], actions[:, : T - 1])

    err = (pred_emb[:, init_steps:].float() - gt_emb[:, init_steps:].float()).square()
    reduce_dims = (0,) + tuple(range(2, err.ndim))
    per_step = err.mean(dim=reduce_dims)  # (T - init_steps,)

    out: dict[str, torch.Tensor] = {
        f"rollout_mse_{k + 1}": per_step[k] for k in range(per_step.size(0))
    }
    out["rollout_mse_mean"] = per_step.mean()
    return out
