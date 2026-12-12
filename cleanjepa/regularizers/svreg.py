"""Sliced Variance Regularization (SVReg) from Ren, Wang, Hoang, Kuang & LeCun, 2026.

Paper: "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps",
https://arxiv.org/abs/2611.35007. SVReg puts a squared hinge floor on the standard deviation of the
latents along random directions, for latents z of dimension D (Eq. 1):

    R_SVReg(z) = E_u [ max(0, 1 - std(z . u))^2 ],    u ~ Unif(S^{D-1})

Restricting u to the coordinate axes gives the element-wise variance floor of VICReg. Unlike VICReg,
SVReg has no covariance term and no projector: the paper applies it to the encoder output directly
and adds it with weight lambda to the JEPA prediction loss without stop-gradient, which is
CleanJepa's `pred_loss + weight * reg_loss`. The paper sweeps lambda from 0.3 to 1000 and selects
1 to 100 per task.

The paper gives no algorithm box or code, so these choices are CleanJepa's:
  - The expectation over u is a Monte Carlo average over `num_proj` directions, drawn fresh on every
    call as i.i.d. Gaussian vectors normalized to unit length (uniform on the sphere).
  - std uses the unbiased variance (divide by B - 1) like `VICReg`, and `eps` sits inside the square
    root, std = sqrt(var + eps), so a collapsed batch gives finite gradients. `correction=0` and
    `eps=0` give the plain biased standard deviation.
  - (B, T, D) inputs are regularized per time step and (B, T, N, D) per time step and token, always
    across B, and averaged, as in `VISReg`. `pool_time=True` instead takes std over B * T, the
    paper's std_t over all frames of the batch.
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


class SVReg(nn.Module):
    """Squared hinge floor on the batch standard deviation along random unit directions.

    Args:
        num_proj: Number of random unit directions u per step for the Monte Carlo estimate of E_u.
        target_std: The floor on std(z . u); the paper uses 1.
        eps: Added to the variance before the square root.
        correction: Variance correction: 1 divides by B - 1 (unbiased), 0 by B.
        pool_time: Take std over B * T for (B, T, D) and (B, T, N, D) inputs instead of per time step.
    """

    def __init__(
        self,
        num_proj: int = 1024,
        target_std: float = 1.0,
        eps: float = 1e-4,
        correction: int = 1,
        pool_time: bool = False,
    ):
        super().__init__()
        if num_proj < 1:
            raise ValueError(f"num_proj must be positive, got {num_proj}")
        if eps < 0:
            raise ValueError(f"eps must be non-negative, got {eps}")
        if correction not in (0, 1):
            raise ValueError(f"correction must be 0 or 1, got {correction}")
        self.num_proj = num_proj
        self.target_std = target_std
        self.eps = eps
        self.correction = correction
        self.pool_time = pool_time

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Accepts (B, D), (B, T, D), or (B, T, N, D). Computes FP32 stats across B, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """emb: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss and stats."""
        if not 2 <= emb.ndim <= 4:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
        if self.pool_time and emb.ndim > 2:
            emb = emb.flatten(0, 1)  # (B * T, D) or (B * T, N, D)
        B, D = emb.size(0), emb.size(-1)
        z = emb.reshape(B, -1, D).transpose(0, 1)  # (G, B, D), where G = 1, T, N, or T * N

        proj = torch.randn(D, self.num_proj, device=z.device)
        proj = proj / proj.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        projected = (z - z.mean(dim=1, keepdim=True)) @ proj  # (G, B, K), already centered
        # A single sample has no unbiased variance; fall back to dividing by B, as `VICReg` does.
        var = projected.square().sum(dim=1) / max(B - min(self.correction, B - 1), 1)  # (G, K)
        std = torch.sqrt(var + self.eps)
        loss = torch.relu(self.target_std - std).square().mean()

        return loss, {"svreg_floor": loss.detach(), "svreg_proj_std": std.detach().mean()}
