"""Variance-Invariance-Sketching Regularization (VISReg) from Wu, Balestriero & Levine, 2026.

Paper: "VISReg: Variance-Invariance-Sketching Regularization for JEPA training",
https://arxiv.org/abs/2606.02572. VISReg pushes embeddings toward N(0, I) with three terms computed
across the batch, for an embedding batch Z of N rows and D columns, batch mean mu, and per-dimension
standard deviation sigma:

    (1) L_scale  = 1/D sum_j (1 - sigma_j)^2
    (2) Z~       = (Z - mu) / (sg(sigma) + eps)                     (sg = stop-gradient)
    (5) L_shape  = 1/K sum_k || sort(Z~ w_k) - q_N ||^2             (w_k random unit directions)
    (6) L_center = || mu ||^2
    (7) L_Reg    = lambda_scale L_scale + lambda_shape L_shape + lambda_center L_center

L_shape is the sliced 2-Wasserstein distance (Lemmas 3.1 and 3.2) between the standardized batch and
the fixed standard Gaussian quantiles q_i = Phi^-1(i / (N + 1)). Because the shape term only sees the
standardized batch, scale and location are left to L_scale and L_center.

The paper trains with (9) L = (1 - lambda) L_pred + lambda L_Reg. CleanJepa recipes use
`pred_loss + weight * reg_loss`, which is the same objective up to a constant when
`weight = lambda / (1 - lambda)`. The paper uses lambda = 0.9 for ViT-B on ImageNet-1K and about 0.6
on small datasets, with lambda_scale = lambda_shape = lambda_center = 1.

Follows the paper's Algorithm 1 where it is more specific than the equations:
  - sigma is the biased standard deviation (divide by N).
  - L_shape and L_center average over N, K, and D instead of summing as (5) and (6) are written.
  - Directions are i.i.d. Gaussian columns normalized to unit length, drawn fresh on every call.
Differences:
  - `eps` sits inside the square root, sigma = sqrt(var + eps) as in `VICReg`, so a collapsed batch
    gives finite values and gradients. The paper gives no value for eps in (2) and Algorithm 1 uses
    none; `eps=0` recovers Algorithm 1 exactly.
  - (B, T, D) inputs are regularized per time step and (B, T, N, D) per time step and token, always
    across B, and averaged, as in `RDMReg`. Pooling B * N would let static backgrounds hide collapse
    across images. Multi-view embeddings (B, V, D) are therefore regularized per view.
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


class VISReg(nn.Module):
    """Scale + sliced-Wasserstein shape + center regularizer toward N(0, I).

    Args:
        num_proj: Number K of random unit directions per step (the paper uses 2048 for ViT-B and
            4096 for ViT-L, and recommends K of one to two times the embedding dimension or more).
        scale_weight: lambda_scale in (7).
        shape_weight: lambda_shape in (7).
        center_weight: lambda_center in (7).
        eps: Added to the variance before the square root; 0 matches Algorithm 1 but gives NaN on a
            fully collapsed batch.
    """

    def __init__(
        self,
        num_proj: int = 2048,
        scale_weight: float = 1.0,
        shape_weight: float = 1.0,
        center_weight: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if num_proj < 1:
            raise ValueError(f"num_proj must be positive, got {num_proj}")
        if eps < 0:
            raise ValueError(f"eps must be non-negative, got {eps}")
        self.num_proj = num_proj
        self.scale_weight = scale_weight
        self.shape_weight = shape_weight
        self.center_weight = center_weight
        self.eps = eps
        self._quantile_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    @staticmethod
    def gaussian_quantiles(n: int, device: torch.device | None = None) -> torch.Tensor:
        """FP32 (n,) standard Gaussian quantiles Phi^-1(i / (n + 1)) for i = 1..n (Algorithm 1)."""
        # Compute in FP64 on CPU before moving to `device`, because MPS does not support float64.
        levels = torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)
        return torch.special.ndtri(levels).to(device=device, dtype=torch.float32)

    def _get_quantiles(self, n: int, device: torch.device) -> torch.Tensor:
        key = (n, device)
        quantiles = self._quantile_cache.get(key)
        if quantiles is None:
            quantiles = self.gaussian_quantiles(n, device)
            self._quantile_cache[key] = quantiles
        return quantiles

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Accepts (B, D), (B, T, D), or (B, T, N, D). Computes FP32 stats across B, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """emb: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss and stats."""
        if not 2 <= emb.ndim <= 4:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
        B, D = emb.size(0), emb.size(-1)
        z = emb.reshape(B, -1, D).transpose(0, 1)  # (G, B, D), where G = 1, T, or T * N

        mu = z.mean(dim=1, keepdim=True)  # (G, 1, D)
        centered = z - mu
        std = torch.sqrt(centered.square().mean(dim=1, keepdim=True) + self.eps)  # biased, (G, 1, D)
        center_loss = mu.square().mean()  # (6)
        scale_loss = (1.0 - std).square().mean()  # (1)

        normalized = centered / std.detach()  # (2)
        proj = torch.randn(D, self.num_proj, device=z.device)
        proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        target_q = self._get_quantiles(B, z.device)
        if z.device.type == "mps":
            from cleanjepa.systems.mps_kernels import HAS_MPS_SHADERS, mps_visreg_shape_loss

            if HAS_MPS_SHADERS:
                shape_loss = mps_visreg_shape_loss(normalized, proj, target_q)
            else:
                projected = (normalized @ proj).sort(dim=1).values
                shape_loss = (projected - target_q.view(1, B, 1)).square().mean()
        else:
            projected = (normalized @ proj).sort(dim=1).values  # (G, B, K), sorted along B
            shape_loss = (projected - target_q.view(1, B, 1)).square().mean()  # (5)

        loss = self.scale_weight * scale_loss + self.shape_weight * shape_loss + self.center_weight * center_loss
        stats = {
            "visreg_scale": scale_loss.detach(),
            "visreg_shape": shape_loss.detach(),
            "visreg_center": center_loss.detach(),
        }
        return loss, stats
