"""DSReg (Dependency-Sparsity Regularization) rotation head, trained with the world model.

DSReg ("DSReg: Provably Recovering Individual World Latents without Reconstruction", Zheng,
Klindt, Balestriero, Schoelkopf, arXiv:2610.09457) starts from a representation that SIGReg
identifies up to a rotation, `h = Q z`, and selects the rotation `R` under which the observations
depend on the fewest coordinates of `R h`. With local Jacobians `B_a ~= dx/dh` at anchors `a` of
the whitened representation, the criterion is

    L_DSReg(R) = mean_a |B_a R^T|,    R in O(d),

and under Structural Diversity its minimizer recovers each latent up to sign and permutation. A
rotation leaves the prediction loss and SIGReg's Gaussian target unchanged, so DSReg needs no
weight against them.

This module is the paper's joint schedule (Algorithm 1): the rotation is a head trained alongside
the encoder, on each training batch, and it never feeds back into the encoder (its inputs are
detached), followed by a final refit on the frozen encoder (`refit`). The head keeps a running
ZCA whitening of the embeddings, so the rotation lives in a basis that changes smoothly during
training, and parametrizes `R = exp(A - A^T) R_0`. `cleanjepa.disentangle` holds the post-hoc
(decoupled) fit; both share `local_jacobians` and `l1_criterion`.

The official code (github.com/kunwuz/dsreg, commit 7e82379) implements the decoupled schedule
only. Differences from the paper's joint schedule as described there: the whitening statistics are
running averages over training batches rather than the frozen representation's, and the local
Jacobians of each step are estimated within the training batch (its anchors and neighbours).
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.accel import disable_autocast
from cleanjepa.disentangle import fit_rotation, l1_criterion, local_jacobians


class DSReg(nn.Module):
    """Orthogonal DSReg rotation head with running whitening statistics.

    Args:
        dim: Embedding dimension D.
        k: Nearest neighbours per local Jacobian.
        ridge: Ridge penalty of the local regressions.
        anchors: Most anchors per batch (evenly spaced rows of the batch); 0 uses every row.
        momentum: Running-average momentum of the whitening mean and covariance.
        eps: Floor for the covariance eigenvalues.
    """

    def __init__(
        self, dim: int, k: int = 32, ridge: float = 1e-3, anchors: int = 256, momentum: float = 0.99, eps: float = 1e-6
    ):
        super().__init__()
        if dim < 1 or k < 1 or anchors < 0 or not 0.0 <= momentum < 1.0 or eps <= 0:
            raise ValueError(f"Invalid DSReg settings: dim={dim}, k={k}, anchors={anchors}, momentum={momentum}, eps={eps}")
        self.dim, self.k, self.ridge, self.anchors, self.momentum, self.eps = dim, k, ridge, anchors, momentum, eps
        self.raw = nn.Parameter(torch.zeros(dim, dim))  # A; the generator of R is A - A^T.
        self.register_buffer("start", torch.eye(dim))  # R_0
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("cov", torch.eye(dim))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    def rotation(self) -> torch.Tensor:
        """(D, D) orthogonal `R = exp(A - A^T) R_0`; the DSReg coordinates are `whiten(h) @ R.T`."""
        return torch.linalg.matrix_exp(self.raw - self.raw.T) @ self.start

    @torch.no_grad()
    def update_whitening(self, h: torch.Tensor) -> None:
        """Fold a batch (M, D) into the running mean and covariance (the first batch sets them)."""
        h = h.detach().float()
        mean = h.mean(dim=0)
        centered = h - mean
        cov = centered.T @ centered / max(h.size(0) - 1, 1)
        if int(self.num_updates) == 0:
            self.mean.copy_(mean)
            self.cov.copy_(cov)
        else:
            self.mean.lerp_(mean, 1 - self.momentum)
            self.cov.lerp_(cov, 1 - self.momentum)
        self.num_updates += 1

    def whitening(self) -> torch.Tensor:
        """(D, D) ZCA whitening `W = Cov^{-1/2}` of the running covariance (float32)."""
        evals, evecs = torch.linalg.eigh(self.cov.float())
        return (evecs * evals.clamp_min(self.eps).rsqrt()) @ evecs.T

    def whiten(self, h: torch.Tensor) -> torch.Tensor:
        """(M, D) embeddings -> (M, D) whitened with the running statistics (no gradient)."""
        return (h.detach().float() - self.mean) @ self.whitening()

    def _anchor_rows(self, n: int, device: torch.device) -> torch.Tensor | None:
        if self.anchors == 0 or self.anchors >= n:
            return None
        return torch.linspace(0, n - 1, self.anchors, device=device).round().long()

    def forward(self, emb: torch.Tensor, obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """DSReg criterion of the current rotation on one batch.

        In train mode the batch first updates the running whitening. The returned loss has a
        gradient only through the head's `raw`: the embeddings and observations are detached, so
        the encoder receives nothing from it.

        Args:
            emb: (B, T, D) or (M, D) embeddings.
            obs: (B, T, ...) or (M, ...) observations the embeddings were computed from.

        Returns:
            loss: FP32 scalar, the criterion at `rotation()`.
            stats: Detached scalars `dsreg_criterion` and `dsreg_identity` (the criterion of the
                whitened embeddings without rotation).
        """
        if emb.size(-1) != self.dim:
            raise ValueError(f"Expected embeddings with D={self.dim}, got {tuple(emb.shape)}")
        with disable_autocast(emb.device):
            h = emb.detach().float().reshape(-1, self.dim)  # (M, D)
            x = obs.detach().float().reshape(h.size(0), -1)  # (M, p)
            if self.training:
                self.update_whitening(h)
            hw = self.whiten(h)
            jac = local_jacobians(hw, x, k=self.k, ridge=self.ridge, anchors=self._anchor_rows(h.size(0), h.device))
            loss = l1_criterion(jac, self.rotation().float())
            identity = l1_criterion(jac, torch.eye(self.dim, device=jac.device))
        return loss, {"dsreg_criterion": loss.detach(), "dsreg_identity": identity.detach()}

    def refit(
        self,
        emb: torch.Tensor,
        obs: torch.Tensor,
        steps: int = 3000,
        lr: float = 1e-2,
        restarts: int = 12,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Final decoupled fit on a frozen encoder's embeddings, starting from the trained rotation.

        The post-hoc fit (`cleanjepa.disentangle.fit_rotation`) runs in the trained head's
        coordinates, so its identity start is the trained rotation, which is kept unless a restart
        improves on it. The result becomes the new `R_0`, with `A` reset to zero.

        Args:
            emb: (M, D) embeddings of the frozen encoder.
            obs: (M, ...) observations they were computed from.
            steps, lr, restarts, generator: As in `fit_rotation`.

        Returns:
            `criterion_before` (at the trained rotation) and `criterion_after`.
        """
        h = emb.detach().float().reshape(-1, self.dim)
        x = obs.detach().float().reshape(h.size(0), -1)
        with disable_autocast(h.device):
            jac = local_jacobians(self.whiten(h), x, k=self.k, ridge=self.ridge)  # (M, p, D)
            trained = self.rotation().detach().float()
            refined, info = fit_rotation(jac @ trained.T, steps=steps, lr=lr, restarts=restarts, generator=generator)
        with torch.no_grad():
            self.start.copy_(refined @ trained)
            self.raw.zero_()
        return info
