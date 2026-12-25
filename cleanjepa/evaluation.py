"""Evaluation tools for JEPA world models: collapse diagnostics and rollout error.

- `latent_diagnostics` / `effective_rank`: representation health during training. Low std or low
  effective rank signals collapse; a vanishing temporal delta signals slow-feature collapse.
- `rollout_mse`: open-loop autoregressive latent rollout error per step.

Planning success, in the runtime environments of `cleanjepa.worlds`, is measured by the `eval_*`
recipes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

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


def _effective_rank_from_svals(svals: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Effective rank of centered samples from their singular values."""
    # Eigenvalues of sample covariance are proportional to squared singular values.
    eigs = svals.square()
    total = eigs.sum()
    if total <= eps:
        return torch.tensor(1.0, device=svals.device, dtype=torch.float32)
    p = (eigs / total).clamp_min(eps)
    entropy = -(p * p.log()).sum()
    return entropy.exp()


def _feature_std(flat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-dimension population standard deviation of `(M, D)` samples with a variance floor."""
    return (flat.var(dim=0, unbiased=False) + eps).sqrt()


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
    return _effective_rank_from_svals(torch.linalg.svdvals(x), eps)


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
    std = _feature_std(flat, eps)
    centered = flat - flat.mean(dim=0, keepdim=True)
    stats: dict[str, torch.Tensor] = {
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "eff_rank": _effective_rank_from_svals(torch.linalg.svdvals(centered)),
    }

    if emb.ndim >= 3 and emb.size(1) >= 2:
        x = emb.detach().float()
        delta = x[:, 1:] - x[:, :-1]
        stats["delta_norm"] = delta.norm(p=2, dim=-1).mean()

    return stats


@torch.no_grad()
def latent_geometry(emb: torch.Tensor, eps: float = 1e-12) -> dict[str, torch.Tensor]:
    """Summarize the geometry of a frozen representation.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for the total spectral energy.

    Returns:
        Detached scalar tensors:
            - `effective_rank`: spectral effective rank, as in `effective_rank`.
            - `emb_std` / `emb_min_std`: mean and minimum per-dimension standard deviation.
            - `top1_energy` / `top10_energy`: share of centered squared singular-value energy in
              the largest one or ten directions.
            - `isotropy`: smallest covariance eigenvalue divided by the largest (1 is isotropic,
              0 collapsed or rank-deficient). Per-dimension std alone cannot detect a rank-1
              representation whose columns all have equal variance.
    """
    flat = _flatten_samples(emb)
    centered = flat - flat.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(centered)
    energy = svals.square()
    total = energy.sum()
    if total <= eps:
        top1 = top10 = torch.zeros((), device=flat.device, dtype=torch.float32)
        isotropy = torch.zeros((), device=flat.device, dtype=torch.float32)
    else:
        share = energy / total
        top1 = share[0]
        top10 = share[:10].sum()
        spectrum = energy / max(flat.size(0) - 1, 1)
        isotropy = spectrum.min() / spectrum.max().clamp_min(eps)
    std = _feature_std(flat)
    return {
        "effective_rank": _effective_rank_from_svals(svals),
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "top1_energy": top1,
        "top10_energy": top10,
        "isotropy": isotropy,
    }


@torch.no_grad()
def noise_invariance(clean_emb: torch.Tensor, noisy_emb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compare clean and perturbed embeddings after flattening to samples.

    Args:
        clean_emb: Clean embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        noisy_emb: Perturbed embeddings with the same shape.

    Returns:
        `cosine` (mean cosine similarity) and `mse` (mean squared feature difference).
    """
    clean, noisy = _flatten_samples(clean_emb), _flatten_samples(noisy_emb)
    if clean.shape != noisy.shape:
        raise ValueError(f"clean and noisy embeddings differ in shape: {tuple(clean.shape)} vs {tuple(noisy.shape)}")
    return {
        "cosine": F.cosine_similarity(clean, noisy, dim=-1).mean(),
        "mse": (clean - noisy).square().mean(),
    }


@torch.no_grad()
def rollout_drift(
    pred_emb: torch.Tensor, gt_emb: torch.Tensor, init_steps: int
) -> dict[str, torch.Tensor]:
    """Per-step open-loop rollout error next to a copy-last-state (`identity`) baseline.

    Args:
        pred_emb: Predicted trajectory (B, T, ...) from `model.rollout`, including the first
            `init_steps` ground-truth states.
        gt_emb: Ground-truth trajectory (B, T, ...), same shape as `pred_emb`.
        init_steps: Number of initial ground-truth states; errors are reported for steps after them.

    Returns:
        Per-step `mse_step_k` / `cosine_step_k` and `identity_mse_step_k` /
        `identity_cosine_step_k`, plus `mse_mean` and `identity_mse_mean`.
    """
    if pred_emb.shape != gt_emb.shape:
        raise ValueError(f"pred and gt trajectories differ in shape: {tuple(pred_emb.shape)} vs {tuple(gt_emb.shape)}")
    T = gt_emb.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must be in [1, T - 1] for T={T}")
    pred, gt = pred_emb[:, init_steps:].float(), gt_emb[:, init_steps:].float()
    p, g = pred.flatten(2), gt.flatten(2)
    identity = gt_emb[:, init_steps - 1 : init_steps].expand_as(gt_emb[:, init_steps:]).float()
    i = identity.flatten(2)

    mse = (p - g).square().mean(dim=(0, 2))
    cosine = F.cosine_similarity(p, g, dim=-1).mean(dim=0)
    identity_mse = (i - g).square().mean(dim=(0, 2))
    identity_cosine = F.cosine_similarity(i, g, dim=-1).mean(dim=0)
    out: dict[str, torch.Tensor] = {}
    for k in range(mse.size(0)):
        out[f"mse_step_{k + 1}"] = mse[k]
        out[f"cosine_step_{k + 1}"] = cosine[k]
        out[f"identity_mse_step_{k + 1}"] = identity_mse[k]
        out[f"identity_cosine_step_{k + 1}"] = identity_cosine[k]
    out["mse_mean"] = mse.mean()
    out["identity_mse_mean"] = identity_mse.mean()
    return out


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
