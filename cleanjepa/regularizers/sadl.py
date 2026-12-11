"""Supply And Demand Loss (SADL) bridge between encoder features and projected embeddings.

SADL ("On the Demand-Supply Geometry of Representation Collapse", arXiv:2611.21596) targets a
failure of SIGReg world models with a BatchNorm projector: SIGReg on the projected embeddings `z`
can look healthy while the encoder features `h` before the projector have collapsed. SADL adds a
one-sided bridge that is active only when the encoder/projector channel supplies less capacity
than the projected marginal demands:

    supply = min(C_exc(h), C_cca(h, sg(z)))
    demand = clamp(1 - D(z) / D(0), 0, 1) ** (1 - alpha) * C_exc(sg(z)) ** alpha
    bridge = relu(log(demand + eps) - log(supply + eps)) ** 2

`D` is the output regularizer (SIGReg) and `D(0)` its value at complete collapse, `z == 0`.
`C_exc(x) = logdet(I + snr * Cov(x) / E[x^2]) / (d * log(1 + snr))` is the relative-excitation
capacity, which also falls when a shared mean swallows the feature energy, and `C_cca` is the
finite-SNR canonical-correlation capacity of the `h -> z` channel with a relative ridge. Both
lie in [0, 1]. Only `h` receives gradients: `z`, `D(z)`, and the demand are detached, so the
bridge cannot pull the projector or SIGReg's endpoint toward the encoder.

This is the official code's `CanonicalCapacityMatching` in the mode its world-model training
uses (`mode="reference_excitation_free_energy"`, `demand_alpha=0.5`, `ridge=1e-3`, `snr=9.0`;
github.com/zju3dv/SADL at commit 45dc31a, `src/engine.py`). Differences from the official code:
only that mode is implemented, the regularizer returns the unweighted bridge (the recipe adds
the weighted SIGReg term itself), and spectral diagnostics that need an eigendecomposition are
not computed.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


def _covariance(x: torch.Tensor) -> torch.Tensor:
    """(M, D) samples -> (D, D) population covariance (divided by M, as the official code does)."""
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.T @ centered / x.size(0)


def excitation_capacity(x: torch.Tensor, snr: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """Relative-excitation capacity of samples, in [0, 1].

    `C = logdet(I + snr * Cov(x) / E[x^2]) / (D * log(1 + snr))`. Dividing by the uncentered energy
    makes it scale invariant and lets a large shared mean lower it, so tiny noise around a constant
    cannot pass for a healthy high-rank representation.

    Args:
        x: (M, D) samples, FP32.
        snr: Signal-to-noise ratio of the log-det capacity.
        eps: Floor of the total energy.

    Returns:
        Scalar capacity.
    """
    relative = _covariance(x) / x.square().mean().clamp_min(eps)
    eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    logdet = torch.linalg.slogdet(eye + snr * relative)[1]
    return (logdet / (x.size(1) * math.log1p(snr))).clamp(0.0, 1.0)


def canonical_capacity(
    h: torch.Tensor, z: torch.Tensor, ridge: float = 1e-3, snr: float = 9.0, eps: float = 1e-6
) -> torch.Tensor:
    """Finite-SNR canonical-correlation capacity of the aligned `h -> z` channel, in [0, 1].

    Whitens the cross-covariance with ridge-regularized Cholesky factors, so global scale and
    rotations of either side do not change it, and measures `logdet(I + snr * R R^T)` over the
    `r = min(Dh, Dz)` canonical modes, divided by `r * log(1 + snr)`.

    Args:
        h: (M, Dh) samples, FP32.
        z: (M, Dz) samples aligned row by row with `h`, FP32.
        ridge: Ridge relative to each side's mean variance. It stays in the graph on purpose: a
            detached scale would leave a false radial gradient that rewards inflating `h`.
        snr: Signal-to-noise ratio of the log-det capacity.
        eps: Floor of each side's mean variance.

    Returns:
        Scalar capacity.
    """
    h = h - h.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    n = h.size(0)
    cov_h, cov_z, cov_hz = h.T @ h / n, z.T @ z / n, h.T @ z / n
    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = torch.linalg.cholesky(cov_h + ridge * scale_h * eye_h)
    chol_z = torch.linalg.cholesky(cov_z + ridge * scale_z * eye_z)
    left = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)  # L_h^-1 C_hz: (Dh, Dz)
    canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T  # L_h^-1 C_hz L_z^-T
    if canonical.size(0) <= canonical.size(1):
        gram = canonical @ canonical.T
    else:
        gram = canonical.T @ canonical
    rank = gram.size(0)
    eye = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    logdet = torch.linalg.slogdet(eye + snr * gram)[1]
    return (logdet / (rank * math.log1p(snr))).clamp(0.0, 1.0)


class SADL(nn.Module):
    """SADL bridge: penalize an encoder channel that supplies less capacity than `z` demands.

    Args:
        output_regularizer: The regularizer `D` applied to the projected embeddings (SIGReg). It
            is called once per input shape on zeros to get the collapse energy `D(0)`, with the
            global RNG state restored afterwards so training randomness is unchanged.
        ridge: Relative ridge of the canonical capacity.
        snr: Signal-to-noise ratio of both capacities.
        demand_alpha: Weight of the realized output excitation in the demand, in [0, 1].
        eps: Numerical floor.
    """

    def __init__(
        self,
        output_regularizer: nn.Module,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0.0 < ridge < 1.0 or snr <= 0 or eps <= 0:
            raise ValueError(f"Invalid SADL parameters: ridge={ridge}, snr={snr}, eps={eps}")
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError(f"demand_alpha must lie in [0, 1], got {demand_alpha}")
        self.output_regularizer = output_regularizer
        self.ridge, self.snr, self.demand_alpha, self.eps = ridge, snr, demand_alpha, eps
        self._collapse_energy: dict[tuple, torch.Tensor] = {}

    def collapse_energy(self, z: torch.Tensor) -> torch.Tensor:
        """`D(0)` for embeddings shaped like `z`, cached per shape and device."""
        key = (tuple(z.shape), z.device)
        if key not in self._collapse_energy:
            devices = [z.device.index] if z.device.type == "cuda" and z.device.index is not None else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                zeros = torch.zeros(z.shape, device=z.device)
                out = self.output_regularizer(zeros)
                # VICReg, VISReg and RDMReg return (loss, stats), like `call_regularizer` handles.
                value = (out[0] if isinstance(out, tuple) else out).float().reshape(())
            if not torch.isfinite(value) or value <= self.eps:
                raise ValueError(f"SADL needs a finite positive D(0), got {value.item():.6g}")
            self._collapse_energy[key] = value
        return self._collapse_energy[key]

    def forward(
        self, h: torch.Tensor, z: torch.Tensor, output_loss: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Bridge loss for one batch.

        Args:
            h: (B, T, Dh) encoder features before the projector (gradients flow here).
            z: (B, T, D) projected embeddings, aligned with `h` (detached inside).
            output_loss: Scalar `D(z)` already computed by the caller on the same `z`.

        Returns:
            The unweighted bridge loss (FP32 scalar, exactly zero when inactive) and detached
            diagnostics.
        """
        if h.ndim != 3 or z.ndim != 3 or h.shape[:2] != z.shape[:2]:
            raise ValueError(
                f"SADL needs aligned (B, T, Dh) and (B, T, D), got {tuple(h.shape)}, {tuple(z.shape)}"
            )
        z = z.detach()
        d0 = self.collapse_energy(z)
        with disable_autocast(h.device):
            h_flat = h.float().reshape(-1, h.size(-1))  # (B * T, Dh)
            z_flat = z.float().reshape(-1, z.size(-1))  # (B * T, D)
            channel = canonical_capacity(h_flat, z_flat, self.ridge, self.snr, self.eps)
            source = excitation_capacity(h_flat, self.snr, self.eps)
            with torch.no_grad():
                attainable = excitation_capacity(z_flat, self.snr, self.eps)
                external = (1.0 - output_loss.detach().float() / d0).clamp(0.0, 1.0)
                # eps on both sides makes the bridge exactly zero at complete output collapse.
                demand = external.pow(1.0 - self.demand_alpha) * attainable.pow(self.demand_alpha)
            supply = torch.minimum(source, channel)
            gap = torch.relu(torch.log(demand + self.eps) - torch.log(supply + self.eps))
            loss = gap.square()
        stats = {
            "sadl_channel": channel.detach(),
            "sadl_source": source.detach(),
            "sadl_demand": demand,
            "sadl_gap": gap.detach(),
        }
        return loss, stats
