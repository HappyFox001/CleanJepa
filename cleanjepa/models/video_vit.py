"""Minimal 3D tubelet Vision Transformer encoder for Video-JEPA (V-JEPA).

Paper: "Revisiting Feature Prediction for Learning Visual Representations from Video"
(V-JEPA, Bardes et al., 2024).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from cleanjepa.models.vit import TransformerBlock, sincos_pos_embed_1d


def sincos_pos_embed_3d(
    embed_dim: int,
    grid_size: tuple[int, int, int],
    *,
    cls_token: bool = False,
    uniform_power: bool = False,
) -> torch.Tensor:
    """Compute fixed 3D sinusoidal position embeddings matching official V-JEPA.

    Tokens follow `Conv3d(...).flatten(2)` order `(t, h, w)` (`t * H * W + h * W + w`), and the
    channels are concatenated as `[emb_t, emb_h, emb_w]` matching `facebookresearch/jepa`'s
    `get_3d_sincos_pos_embed`.

    Args:
        embed_dim: Output embedding dimension `D`. Must be divisible by 8 when `uniform_power` is
            False (`D // 2` for time, `D // 4` for height, `D // 4` for width), or divisible by 2
            when `uniform_power` is True (`ceil(D / 6) * 2` per axis, sliced to `D`).
        grid_size: `(T, H, W)` tubelet grid dimensions.
        cls_token: If True, prepend a zero vector for a CLS token position.
        uniform_power: Split dimensions equally across `(T, H, W)` instead of `(1/2, 1/4, 1/4)`.

    Returns:
        `(num_prefix + T * H * W, D)` float32 tensor (`num_prefix = 1` if `cls_token` else `0`).
    """
    if len(grid_size) != 3:
        raise ValueError(f"3D grid_size must be a (T, H, W) triple, got {grid_size!r}")
    t_grid, h_grid, w_grid = (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
    if t_grid <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"grid_size entries must be positive, got {(t_grid, h_grid, w_grid)}")

    if not uniform_power:
        if embed_dim <= 0 or embed_dim % 8 != 0:
            raise ValueError(
                "3D sin-cos embed_dim must be positive and divisible by 8 when "
                f"uniform_power=False, got {embed_dim}"
            )
        t_dim = embed_dim // 2
        h_dim = embed_dim // 4
        w_dim = embed_dim // 4
    else:
        if embed_dim <= 0 or embed_dim % 2 != 0:
            raise ValueError(
                f"3D sin-cos embed_dim must be a positive even integer, got {embed_dim}"
            )
        part = math.ceil(embed_dim / 6) * 2
        t_dim = h_dim = w_dim = part

    grid_t = torch.arange(t_grid, dtype=torch.float64)
    grid_h = torch.arange(h_grid, dtype=torch.float64)
    grid_w = torch.arange(w_grid, dtype=torch.float64)
    tt, hh, ww = torch.meshgrid(grid_t, grid_h, grid_w, indexing="ij")  # (T, H, W) each
    emb_t = sincos_pos_embed_1d(t_dim, tt)  # (T * H * W, t_dim)
    emb_h = sincos_pos_embed_1d(h_dim, hh)  # (T * H * W, h_dim)
    emb_w = sincos_pos_embed_1d(w_dim, ww)  # (T * H * W, w_dim)
    emb = torch.cat([emb_t, emb_h, emb_w], dim=1)[:, :embed_dim]  # (T * H * W, D)
    if cls_token:
        cls_pos = torch.zeros(1, embed_dim, dtype=torch.float32)
        emb = torch.cat([cls_pos, emb], dim=0)  # (1 + T * H * W, D)
    return emb


class VideoViTEncoder(nn.Module):
    """Spatiotemporal ViT encoder using 3D tubelet patchification (V-JEPA style).

    Args:
        num_frames: Input video clip length T (must be divisible by tubelet_size).
        img_size: Spatial height/width (square, divisible by patch_size).
        patch_size: Spatial patch size.
        tubelet_size: Temporal patch (tubelet) size.
        in_chans: Input channels (default 3).
        embed_dim: Token embedding dimension.
        depth: Number of Transformer blocks.
        heads: Number of attention heads.
        mlp_ratio: FFN expansion ratio.
        dropout: Attention & MLP dropout.
        pos_embed_type: `"learned"` (trainable parameter, default) or `"sincos"` (fixed 3D
            sinusoidal non-trainable buffer matching official V-JEPA).
        norm_eps: Epsilon for all LayerNorm layers (`1e-5` default; `1e-6` in official V-JEPA).
        uniform_power: Passed to `sincos_pos_embed_3d` when `pos_embed_type="sincos"`.
    """

    def __init__(
        self,
        num_frames: int = 8,
        img_size: int = 56,
        patch_size: int = 7,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        pos_embed_type: str = "learned",
        norm_eps: float = 1e-5,
        uniform_power: bool = False,
    ):
        super().__init__()
        if num_frames % tubelet_size != 0:
            raise ValueError(
                f"num_frames {num_frames} must be divisible by tubelet_size {tubelet_size}"
            )
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")
        if pos_embed_type not in ("learned", "sincos"):
            raise ValueError(
                f"Unknown pos_embed_type={pos_embed_type!r}; expected 'learned' or 'sincos'"
            )

        self.t_grid = num_frames // tubelet_size
        self.h_grid = img_size // patch_size
        self.w_grid = img_size // patch_size
        self.num_tokens = self.t_grid * self.h_grid * self.w_grid
        self.embed_dim = embed_dim
        self.pos_embed_type = pos_embed_type
        self.norm_eps = norm_eps
        self.uniform_power = uniform_power

        self.tubelet_embed = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        if pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        else:
            pos = sincos_pos_embed_3d(
                embed_dim,
                (self.t_grid, self.h_grid, self.w_grid),
                uniform_power=uniform_power,
            ).unsqueeze(0)  # (1, T * H * W, D)
            self.register_buffer("pos_embed", pos)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, heads, mlp_ratio, dropout, norm_eps=norm_eps)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        # Keep RNG init order identical to v0.4: learned pos_embed after blocks/norm.
        if pos_embed_type == "learned":
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        video: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode video clips of shape (B, C, T, H, W) -> (B, M, D).

        Args:
            video: (B, C, T, H, W) tensor.
            mask_indices: Optional (B, M) indices of visible 3D tubelet tokens to keep.
        """
        x = self.tubelet_embed(video).flatten(2).transpose(1, 2)  # (B, N, D)
        x = x + self.pos_embed

        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            x = torch.gather(x, dim=1, index=idx)

        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)
