"""Autoregressive latent predictors (CLS & patch-token) with AdaLN-zero action conditioning."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def rep_relu(x: torch.Tensor) -> torch.Tensor:
    """RepReLU (LpWM): ReLU in the forward pass, GELU gradient in the backward pass."""
    # Flatten so GELU backward receives a contiguous gradient when RDMReg groups
    # samples by time (required by the PyTorch 2.1 CPU kernel).
    surrogate = F.gelu(x.reshape(-1)).reshape_as(x)
    # `surrogate - surrogate.detach()` is exactly 0, so inactive units stay exactly 0.
    return F.relu(x).detach() + (surrogate - surrogate.detach())


def _temporal_batch_norm(x: torch.Tensor, norm: nn.BatchNorm1d | nn.SyncBatchNorm) -> torch.Tensor:
    """Normalize (B, T, ..., H) over examples and patches at each time step."""
    flat = x.flatten(0, -2)
    steps = x.size(1)
    if flat.size(0) == steps and isinstance(norm, nn.BatchNorm1d):
        # A single sample per step has no within-step variance.
        return F.batch_norm(
            flat, norm.running_mean, norm.running_var, norm.weight, norm.bias, eps=norm.eps
        ).reshape_as(x)

    # Keep one pooled update of the inference buffers per window.
    with torch.no_grad():
        norm(flat)
    # Treat (time, feature) as channels. Reuse the module so SyncBatchNorm still
    # synchronizes each time step across ranks, with shared affine parameters.
    grouped = x.movedim(1, -2)
    state = {
        "weight": norm.weight.repeat(steps),
        "bias": norm.bias.repeat(steps),
        "running_mean": None,
        "running_var": None,
        "num_batches_tracked": norm.num_batches_tracked.clone(),
    }
    y = torch.func.functional_call(norm, state, (grouped.reshape(-1, steps * x.size(-1)),))
    return y.reshape_as(grouped).movedim(-2, 1)


class MLPProjector(nn.Module):
    """Two-layer MLP projector with BatchNorm1d (prevents LayerNorm from blocking SIGReg).

    Args:
        act: Hidden activation, "gelu" (as in LeWM) or "silu" (the CleanJepa default before v0.2).
        per_timestep: Normalize each time step of (B, T, ..., D) separately during training.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 2048,
        relu_out: bool = False,
        act: str = "gelu",
        *,
        per_timestep: bool = False,
    ):
        super().__init__()
        if act not in ("gelu", "silu"):
            raise ValueError(f"Unsupported act={act!r}")
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU() if act == "gelu" else nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.relu_out = relu_out
        self.per_timestep = per_timestep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.per_timestep and x.ndim >= 3 and self.net[1].training:
            linear, norm, act, out = self.net
            y = out(act(_temporal_batch_norm(linear(x), norm)))
        else:
            y = self.net(x.reshape(-1, x.size(-1))).reshape(*x.shape[:-1], -1)
        return rep_relu(y) if self.relu_out else y


class SplitProjector(nn.Module):
    """SplitJEPA's two projection heads on shared encoder features (arXiv:2610.12349).

    An invariant head and a variant head, each an `MLPProjector`, map the same features to the
    invariant block `z_H` and the variant block `z_L`; the output is their concatenation
    `[z_H, z_L]`, so the predictor and planners see one embedding. Each head is an `MLPProjector`
    (Linear, BatchNorm, activation, Linear); the official heads are Linear-ReLU-Linear MLPs of width
    512 without normalization.

    Args:
        input_dim: Encoder feature width.
        invariant_dim: d_H, width of the invariant block (the first d_H output dimensions).
        variant_dim: d_L, width of the variant block.
        hidden_dim, act: As in `MLPProjector`, for each head.
    """

    def __init__(self, input_dim: int, invariant_dim: int, variant_dim: int, hidden_dim: int = 2048, act: str = "gelu"):
        super().__init__()
        if invariant_dim < 1 or variant_dim < 1:
            raise ValueError(f"Both blocks need at least one dimension, got {invariant_dim} and {variant_dim}")
        self.invariant_dim = invariant_dim
        self.invariant_head = MLPProjector(input_dim, invariant_dim, hidden_dim, act=act)
        self.variant_head = MLPProjector(input_dim, variant_dim, hidden_dim, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., input_dim) -> (..., d_H + d_L) = [z_H, z_L]."""
        return torch.cat([self.invariant_head(x), self.variant_head(x)], dim=-1)


class ActionEmbedder(nn.Module):
    """Maps continuous action vectors to predictor conditioning embeddings."""

    def __init__(self, action_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.net(action)


class AdaLNBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning and optional custom attention mask."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, mlp_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        tokens_per_frame: int = 1,
    ) -> torch.Tensor:
        """x: (B, L, D) with L = T * tokens_per_frame, frame-major; cond: (B, T, D) -> (B, L, D)."""
        B, L, D = x.shape
        # AdaLN modulation is computed once per frame, six (B, T, 1, D) tensors, and broadcast over
        # the tokens of each frame. Repeating it N times instead would cost N-fold linear projections
        # or, with repeat_interleave, N-fold copies of (B, T, 6D) per block, some kept for backward.
        sm, cm, gm, sf, cf, gf = self.ada(cond).unsqueeze(2).chunk(6, dim=-1)

        def per_frame(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(B, -1, tokens_per_frame, D)  # (B, L, D) -> (B, T, N, D), a view

        h = self.attn_norm(_modulate(per_frame(self.norm1(x)), sm, cm).reshape(B, L, D))
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = q.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        k = k.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        v = v.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop, is_causal=is_causal)
        x = x + (gm * per_frame(self.to_out(out.transpose(1, 2).reshape(B, L, -1)))).reshape(B, L, D)

        h = _modulate(per_frame(self.norm2(x)), sf, cf).reshape(B, L, D)
        return x + (gf * per_frame(self.mlp(h))).reshape(B, L, D)


class ARPredictor(nn.Module):
    """Causal autoregressive predictor for CLS embeddings: (B, T, D), (B, T, D) -> (B, T, D)."""

    def __init__(
        self,
        num_frames: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frame_pos = nn.Parameter(torch.randn(1, num_frames, embed_dim) * 0.02)
        self.layers = nn.ModuleList(
            [AdaLNBlock(embed_dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        h = x + self.frame_pos[:, :T]
        for blk in self.layers:
            h = blk(h, cond, is_causal=True)
        return self.norm(h)


class TokenPredictor(nn.Module):
    """Autoregressive predictor for patch tokens: (B, T, N, D), (B, T, D) -> (B, T, N, D).

    Supports two attention topologies:
      - `factorized=False` (default): joint block-causal spatiotemporal attention O(T^2 N^2).
      - `factorized=True`: alternating within-frame spatial attention O(T N^2) and per-slot
        causal temporal attention O(N T^2), reducing attention FLOPs for large N and T.
    """

    def __init__(
        self,
        num_frames: int = 3,
        num_tokens: int = 64,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        factorized: bool = False,
    ):
        super().__init__()
        self.factorized = factorized
        self.frame_pos = nn.Parameter(torch.randn(1, num_frames, 1, embed_dim) * 0.02)
        self.token_pos = nn.Parameter(torch.randn(1, 1, num_tokens, embed_dim) * 0.02)
        self.layers = nn.ModuleList(
            [AdaLNBlock(embed_dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        h = x + self.frame_pos[:, :T] + self.token_pos

        if not self.factorized:
            h_flat = h.reshape(B, T * N, D)
            frame_ids = torch.arange(T, device=x.device).repeat_interleave(N)
            mask = frame_ids[:, None] >= frame_ids[None, :]
            for blk in self.layers:
                h_flat = blk(h_flat, cond, attn_mask=mask, is_causal=False, tokens_per_frame=N)
            return self.norm(h_flat).reshape(B, T, N, D)

        # Factorized space-time: even layers attend spatially per frame; odd layers attend causally over time.
        cond_spatial = cond.reshape(B * T, 1, D)
        cond_temporal = cond.unsqueeze(1).expand(B, N, T, D).reshape(B * N, T, D)
        for idx, blk in enumerate(self.layers):
            if idx % 2 == 0:
                h = blk(h.reshape(B * T, N, D), cond_spatial, is_causal=False, tokens_per_frame=N).reshape(B, T, N, D)
            else:
                h_t = h.transpose(1, 2).reshape(B * N, T, D)
                h = blk(h_t, cond_temporal, is_causal=True).reshape(B, N, T, D).transpose(1, 2)
        return self.norm(h)
