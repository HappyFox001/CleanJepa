"""V-JEPA 2-AC: a block-causal, action-conditioned predictor over frozen patch tokens.

Paper: "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
(Assran et al., 2025). Official code: facebookresearch/vjepa2, `src/models/ac_predictor.py` and
`app/vjepa_droid/train.py`.

A frozen encoder maps every frame t to N patch tokens z_t (B, T, N, D), layer-normed. The predictor
projects them to its own width and gives every frame a block of K + N tokens

    [a_t, s_t, z_t^1, ..., z_t^N]          (K = 2 conditioning tokens, or K = 1 without states)

where a_t is the action that moves frame t to frame t + 1 and s_t the optional end-effector state
of frame t. Attention is block-causal over frames: every token of frame t sees every token of frames
0..t and nothing later, so the outputs at frame t's patch positions are the prediction of z_{t+1}
from frames <= t and actions <= t. Training on a clip therefore predicts all T - 1 next frames in one
pass (teacher forcing), and planning rolls the same predictor out one frame at a time.

Positions are 3D rotary embeddings (RoPE): each attention head splits into a time, a row, and a
column part of `2 * ((head_dim // 3) // 2)` dimensions each (the rest is not rotated). Patch tokens
rotate all three parts; conditioning tokens rotate only the time part, which equals rotating the row
and column parts by position 0.

`VJEPA2ACWorldModel` wraps a frozen encoder and an `ACPredictor` in the world-model interface of
`JEPAWorldModel` (`encode_pixels`, `encode_actions`, `predict`, `rollout`, `goal_cost`,
`history_size`), so `CEMSolver`, `MPPISolver`, `GradientPlanner`, and `build_planner` plan with it
unchanged. Its goal energy is the official one: the mean absolute difference between the final
predicted tokens and the goal tokens.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.models.jepa import autoregressive_rollout
from cleanjepa.models.video_vit import VideoViTEncoder
from cleanjepa.models.vit import apply_rope


def block_causal_mask(num_frames: int, tokens_per_frame: int, device: torch.device | None = None) -> torch.Tensor:
    """Frame-level causal attention mask for `scaled_dot_product_attention`.

    Args:
        num_frames: Frames T.
        tokens_per_frame: Tokens per frame K + N, laid out frame-major.

    Returns:
        (L, L) bool mask with L = T * tokens_per_frame; entry [i, j] is True when token i may attend
        to token j, i.e. when frame(j) <= frame(i).
    """
    frame = torch.arange(num_frames, device=device).repeat_interleave(tokens_per_frame)  # (L,)
    return frame[:, None] >= frame[None, :]


def rope_rotate(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding along the last axis.

    Adjacent pairs (2i, 2i + 1) rotate by the angle `pos * 10000^(-2i / d)`. Position 0 is the
    identity.

    Args:
        x: (..., L, d) queries or keys, d even.
        pos: (L,) positions (any real values).

    Returns:
        (..., L, d) rotated tensor, same dtype as x.
    """
    d = x.size(-1)
    omega = 1.0 / 10000 ** (torch.arange(d // 2, device=x.device, dtype=torch.float32) / (d / 2))
    angle = pos.float()[:, None] * omega  # (L, d / 2)
    # Each pair shares one frequency. The official code tiles the frequencies instead
    # (`repeat(..., 2)`), which its comments call a bug kept for compatibility with released weights.
    cos = angle.cos().repeat_interleave(2, dim=-1).to(x.dtype)  # (L, d)
    sin = angle.sin().repeat_interleave(2, dim=-1).to(x.dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)  # (..., L, d / 2) each
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)  # (..., L, d)
    return x * cos + rotated * sin


def ac_rope_cos_sin_3d(
    head_dim: int,
    pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    layout: str = "interleaved",
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute 3D RoPE `(cos, sin)` tables for `ACPredictor` once per forward pass.

    Args:
        head_dim: Attention head dimension `pred_dim // heads` (must be `>= 6`).
        pos: `(time, row, column)` 1D position tensors of shape `(L,)`.
        layout: `"interleaved"` (`repeat_interleave(2)`, CleanJepa default) or `"block"`
            (`repeat(1, 2)`, matching released official Meta V-JEPA 2-AC checkpoints).
        theta: RoPE frequency base (default `10000.0`).

    Returns:
        `(cos, sin)` float32 tensors of shape `(1, 1, L, 3 * rope_dim)`.
    """
    if layout not in ("interleaved", "block"):
        raise ValueError(f"Unknown rope_layout={layout!r}; expected 'interleaved' or 'block'")
    rope_dim = 2 * ((head_dim // 3) // 2)
    if rope_dim == 0:
        raise ValueError(f"head_dim {head_dim} is too small for 3D RoPE (need at least 6)")
    device = pos[0].device
    half = rope_dim // 2
    omega = 1.0 / (theta ** (torch.arange(half, device=device, dtype=torch.float32) / float(half)))
    angles = [p.float()[:, None] * omega for p in pos]  # 3 x (L, half)
    if layout == "interleaved":
        cos = torch.cat([a.cos().repeat_interleave(2, dim=-1) for a in angles], dim=-1)
        sin = torch.cat([a.sin().repeat_interleave(2, dim=-1) for a in angles], dim=-1)
    else:
        cos = torch.cat([a.cos().repeat(1, 2) for a in angles], dim=-1)
        sin = torch.cat([a.sin().repeat(1, 2) for a in angles], dim=-1)
    return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


class ACBlock(nn.Module):
    """Pre-norm transformer block with a custom attention mask and 3D RoPE.

    Args:
        dim: Token width.
        heads: Attention heads (dim must divide evenly).
        mlp_ratio: FFN expansion ratio.
        rope_layout: `"interleaved"` (default) or `"block"` (official V-JEPA 2-AC layout).
        use_triton_rope: Fuse Q/K 3D RoPE via Triton on CUDA (pure-PyTorch fallback on CPU).
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        *,
        rope_layout: str = "interleaved",
        use_triton_rope: bool = False,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        if rope_layout not in ("interleaved", "block"):
            raise ValueError(
                f"Unknown rope_layout={rope_layout!r}; expected 'interleaved' or 'block'"
            )
        self.heads = heads
        self.head_dim = dim // heads
        self.rope_dim = 2 * ((self.head_dim // 3) // 2)  # Per axis (time, row, column).
        if self.rope_dim == 0:
            raise ValueError(f"head_dim {self.head_dim} is too small for 3D RoPE (need at least 6)")
        self.rope_layout = rope_layout
        self.use_triton_rope = bool(use_triton_rope)
        self._fused_rope_qk = None
        if self.use_triton_rope:
            from cleanjepa.systems.kernels import fused_apply_rope_qk

            self._fused_rope_qk = fused_apply_rope_qk
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def _rope(self, x: torch.Tensor, pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """(B, heads, L, head_dim) -> same, with time/row/column parts rotated by `pos` (3 x (L,))."""
        cos, sin = ac_rope_cos_sin_3d(self.head_dim, pos, layout=self.rope_layout)
        return apply_rope(x, cos, sin)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """x: (B, L, D), attn_mask: (L, L) bool, pos: (time, row, column) positions (L,) -> (B, L, D)."""
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, L, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, heads, L, head_dim) each
        cos, sin = (
            rope
            if rope is not None
            else ac_rope_cos_sin_3d(self.head_dim, pos, layout=self.rope_layout)
        )
        if self._fused_rope_qk is not None:
            q, k = self._fused_rope_qk(q, k, cos, sin, use_triton=True)
        else:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ACPredictor(nn.Module):
    """V-JEPA 2-AC predictor: (B, T, N, D) tokens, (B, T, A) actions -> (B, T, N, D) next tokens.

    Args:
        embed_dim: Encoder token width D.
        action_dim: Action dimension A.
        grid_size: Patch grid (rows, columns) of one frame, with N = rows * columns.
        state_dim: End-effector state dimension S; 0 drops the state token (K = 1).
        pred_dim: Predictor width (official: 1024).
        depth: Transformer blocks (official: 24).
        heads: Attention heads (official: 16).
        mlp_ratio: FFN expansion ratio.
        init_std: Std of the truncated-normal init of every Linear weight.
        rope_layout: `"interleaved"` (default) or `"block"` (matching official V-JEPA 2-AC weights).
        use_triton_rope: Fuse Q/K 3D RoPE via Triton on CUDA (pure-PyTorch fallback on CPU).
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        grid_size: int | tuple[int, int],
        state_dim: int = 0,
        pred_dim: int = 1024,
        depth: int = 24,
        heads: int = 16,
        mlp_ratio: float = 4.0,
        init_std: float = 0.02,
        rope_layout: str = "interleaved",
        use_triton_rope: bool = False,
    ):
        super().__init__()
        if rope_layout not in ("interleaved", "block"):
            raise ValueError(
                f"Unknown rope_layout={rope_layout!r}; expected 'interleaved' or 'block'"
            )
        self.grid = (grid_size, grid_size) if isinstance(grid_size, int) else tuple(grid_size)
        self.num_tokens = self.grid[0] * self.grid[1]
        self.state_dim = state_dim
        self.num_cond = 2 if state_dim > 0 else 1
        self.rope_layout = rope_layout
        self.use_triton_rope = bool(use_triton_rope)
        self.predictor_embed = nn.Linear(embed_dim, pred_dim)
        self.action_encoder = nn.Linear(action_dim, pred_dim)
        self.state_encoder = nn.Linear(state_dim, pred_dim) if state_dim > 0 else None
        self.blocks = nn.ModuleList(
            [
                ACBlock(
                    pred_dim,
                    heads,
                    mlp_ratio,
                    rope_layout=self.rope_layout,
                    use_triton_rope=self.use_triton_rope,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(pred_dim, eps=1e-6)
        self.proj = nn.Linear(pred_dim, embed_dim)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=init_std)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            # Shrink the residual branches with depth, as the official `_rescale_blocks`.
            for layer_id, blk in enumerate(self.blocks, start=1):
                blk.proj.weight.div_(math.sqrt(2.0 * layer_id))
                blk.fc2.weight.div_(math.sqrt(2.0 * layer_id))

    def positions(self, num_frames: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(time, row, column) RoPE positions of the frame-major token layout, each (T * (K + N),)."""
        rows, cols = self.grid
        row = torch.arange(rows, device=device).repeat_interleave(cols)  # (N,)
        col = torch.arange(cols, device=device).repeat(rows)  # (N,)
        zeros = torch.zeros(self.num_cond, dtype=torch.long, device=device)
        # Conditioning tokens sit at row/column 0, which leaves those parts unrotated.
        row = torch.cat([zeros, row]).repeat(num_frames)
        col = torch.cat([zeros, col]).repeat(num_frames)
        time = torch.arange(num_frames, device=device).repeat_interleave(self.num_cond + self.num_tokens)
        return time, row, col

    def forward(
        self, z: torch.Tensor, actions: torch.Tensor, states: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict the next frame's tokens at every frame.

        Args:
            z: (B, T, N, D) encoder tokens of frames 0..T-1.
            actions: (B, T, A) actions, actions[:, t] moving frame t to t + 1.
            states: (B, T, S) end-effector states of frames 0..T-1; required iff state_dim > 0.

        Returns:
            (B, T, N, D) predictions, [:, t] predicting the tokens of frame t + 1.
        """
        B, T, N, _ = z.shape
        if N != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} tokens per frame, got {N}")
        if (states is None) != (self.state_encoder is None):
            raise ValueError(f"states must be given exactly when state_dim > 0 (state_dim={self.state_dim})")
        x = self.predictor_embed(z)  # (B, T, N, P)
        cond = [self.action_encoder(actions).unsqueeze(2)]  # (B, T, 1, P)
        if self.state_encoder is not None:
            cond.append(self.state_encoder(states).unsqueeze(2))
        x = torch.cat([*cond, x], dim=2)  # (B, T, K + N, P)
        P = x.size(-1)
        x = x.reshape(B, T * (self.num_cond + N), P)  # Frame-major sequence.

        if self.blocks:
            mask = block_causal_mask(T, self.num_cond + N, device=z.device)
            pos = self.positions(T, z.device)
            rope = ac_rope_cos_sin_3d(self.blocks[0].head_dim, pos, layout=self.rope_layout)
            for blk in self.blocks:
                x = blk(x, mask, pos, rope=rope)

        x = x.reshape(B, T, self.num_cond + N, P)[:, :, self.num_cond :]  # Drop the conditioning tokens.
        return self.proj(self.norm(x))


def encode_frames(encoder: nn.Module, frames: torch.Tensor) -> torch.Tensor:
    """Patch tokens of single frames: (M, C, H, W) -> (M, N, D).

    A `VideoViTEncoder` sees each frame repeated over one tubelet, as the official code encodes
    single frames with the V-JEPA 2 video encoder; it must be built with num_frames == tubelet_size.
    Image encoders (`ViTEncoder`, `FrozenDINOv2Encoder`) return their patch tokens.
    """
    if isinstance(encoder, VideoViTEncoder):
        tubelet = encoder.tubelet_embed.kernel_size[0]
        return encoder(frames.unsqueeze(2).expand(-1, -1, tubelet, -1, -1))  # (M, C, tubelet, H, W)
    return encoder(frames, return_tokens="patches")


class VJEPA2ACWorldModel(nn.Module):
    """Frozen encoder plus `ACPredictor`, with the `JEPAWorldModel` planning interface.

    Args:
        encoder: Frozen frame encoder (see `encode_frames`). Its parameters are frozen here, and it
            stays in eval mode whatever mode the world model is put in.
        predictor: ACPredictor without state tokens (planners pass only actions).
        history_size: Context frames the rollout keeps (the training clip length minus one).
        normalize_reps: Layer-norm encoder tokens and predictions over D (official default).
    """

    def __init__(self, encoder: nn.Module, predictor: ACPredictor, history_size: int, normalize_reps: bool = True):
        super().__init__()
        if predictor.state_encoder is not None:
            raise ValueError("VJEPA2ACWorldModel needs a predictor without state tokens (state_dim=0)")
        self.encoder = encoder.requires_grad_(False).eval()
        self.predictor = predictor
        self.history_size = history_size
        self.normalize_reps = normalize_reps

    def train(self, mode: bool = True) -> VJEPA2ACWorldModel:
        super().train(mode)
        self.encoder.eval()
        return self

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.size(-1),)) if self.normalize_reps else x

    @torch.no_grad()
    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, C, H, W) frames -> (B, T, N, D) frozen tokens."""
        B, T = pixels.shape[:2]
        tokens = encode_frames(self.encoder, pixels.reshape(B * T, *pixels.shape[2:]))  # (B * T, N, D)
        return self._norm(tokens.reshape(B, T, *tokens.shape[1:]))

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """(..., A) raw actions -> the same actions with NaN set to 0 (the predictor embeds them)."""
        return torch.nan_to_num(actions, nan=0.0)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """(B, T, N, D) tokens, (B, T, A) actions -> (B, T, N, D) next-frame predictions."""
        return self._norm(self.predictor(emb, act_emb))

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """(B, H, N, D) history, (B, H - 1 + K, A) actions -> (B, H + K, N, D), as in JEPAWorldModel."""
        return autoregressive_rollout(self, init_emb, action_seq)

    def goal_cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        """L1 goal energy: (B, S, T, N, D) rollouts, (B, 1, N, D) goal -> (B, S) mean |z_T - z_goal|."""
        return (pred_emb[:, :, -1] - goal_emb).abs().mean(dim=(-2, -1))
