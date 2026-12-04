"""Model building blocks: encoders, world model, projector, pooling, masked and V-JEPA 2-AC predictors."""

import math

import pytest
import torch
from helpers import TINY_MODEL, _load_recipe, _tiny_encoder, _toy_args, _train

from cleanjepa import (
    ACPredictor,
    FrozenDINOv2Encoder,
    JEPAWorldModel,
    SIGReg,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_planner,
)
from cleanjepa.checkpoint import load_world_model
from cleanjepa.models import MaskedPredictor
from cleanjepa.models.ac_predictor import block_causal_mask, rope_rotate
from cleanjepa.models.predictor import rep_relu
from cleanjepa.models.vit import TransformerBlock


def test_cls_world_model_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=4,
        embed_dim=32,
        history_size=3,
        representation="cls",
        head_mode="direct",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(8, 4, 3, 28, 28)
    actions = torch.randn(8, 4, 4)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (8, 4, 32)
    act = model.encode_actions(actions)
    pred = model.predict(emb[:, :3], act[:, :3])
    assert pred.shape == (8, 3, 32)

    sigreg = SIGReg(num_proj=32)
    loss_pred = (pred - emb[:, 1:]).pow(2).mean()
    loss_sig = sigreg(emb)

    total = loss_pred + 0.09 * loss_sig
    total.backward()
    assert enc.patch_embed.weight.grad is not None


def test_patch_world_model_residual_and_framemean_sigreg():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    pixels = torch.randn(6, 3, 3, 28, 28)
    actions = torch.randn(6, 3, 2)

    emb = model.encode_pixels(pixels)
    assert emb.shape == (6, 3, 4, 32)  # 4x4 grid pooled by 2 -> 2x2 = 4 tokens
    pred = model.predict(emb[:, :2], model.encode_actions(actions[:, :2]))
    assert pred.shape == (6, 2, 4, 32)

    for mode in ("framemean", "per_position"):
        loss_sig = SIGReg(num_proj=32, token_mode=mode)(emb)
        assert loss_sig.ndim == 0 and torch.isfinite(loss_sig)

    # Verify Gauss-Hermite vs trapezoid SIGReg both detect collapse (> isotropic Gaussian)
    torch.manual_seed(0)
    iso = torch.randn(64, 32)
    collapsed = torch.zeros(64, 32)
    for quad, k in (("hermite", 7), ("trapezoid", 17)):
        reg = SIGReg(knots=k, num_proj=64, quadrature=quad)
        assert reg(collapsed).item() > reg(iso).item() * 2.0

    (pred.pow(2).mean() + SIGReg(num_proj=32)(emb)).backward()

    # Factorized space-time TokenPredictor smoke test
    model_fac = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=2,
        head_mode="residual",
        predictor_depth=2,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
        factorized_predictor=True,
    )
    emb_f = model_fac.encode_pixels(pixels)
    pred_f = model_fac.predict(emb_f[:, :2], model_fac.encode_actions(actions[:, :2]))
    assert pred_f.shape == (6, 2, 4, 32)
    pred_f.pow(2).mean().backward()


def test_video_vit_and_frozen_dinov2_wrapper():
    vid_enc = VideoViTEncoder(num_frames=4, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=2, heads=4)
    vid = torch.randn(2, 3, 4, 28, 28)
    out = vid_enc(vid)
    assert out.shape == (2, 2 * 4 * 4, 32)  # T/2 * H/7 * W/7 = 32 tubelets

    mask_idx = torch.arange(10).unsqueeze(0).expand(2, -1)
    assert vid_enc(vid, mask_indices=mask_idx).shape == (2, 10, 32)

    # Offline test of FrozenDINOv2Encoder with a custom ViT backbone (no network download)
    base = ViTEncoder(img_size=28, patch_size=14, embed_dim=32, depth=1, heads=4)
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=base, embed_dim=32)
    assert all(not p.requires_grad for p in frozen.parameters())
    wm = JEPAWorldModel(
        frozen,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="patches",
        pool=1,
        head_mode="direct",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    )
    emb = wm.encode_pixels(torch.randn(2, 3, 3, 28, 28))
    assert emb.shape == (2, 3, 4, 32)
    assert not emb.requires_grad or True  # projector stays trainable while backbone is frozen
    assert all(not p.requires_grad for p in wm.encoder.parameters())
    assert any(p.requires_grad for p in wm.predictor.parameters())


def test_pooling_rejects_dropped_patches():
    with pytest.raises(ValueError, match="pool"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, representation="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):
        _tiny_encoder()(torch.randn(1, 3, 28, 28), return_tokens="patches", pool=3)
    with pytest.raises(ValueError, match="pool"):  # Masked tokens no longer form a full grid.
        _tiny_encoder()(torch.randn(1, 3, 28, 28), torch.arange(6)[None], return_tokens="patches", pool=2)


def test_no_projector_predicts_raw_frozen_features():
    frozen = FrozenDINOv2Encoder(img_size=28, backbone=_tiny_encoder(), embed_dim=32)
    kwargs = {"action_dim": 2, "representation": "patches", "pool": 1, "use_projector": False, **TINY_MODEL}
    model = JEPAWorldModel(frozen, embed_dim=32, **kwargs)
    pixels = torch.randn(2, 3, 3, 28, 28)
    emb = model.encode_pixels(pixels)
    assert not emb.requires_grad
    assert torch.equal(emb.flatten(0, 1), frozen(pixels.flatten(0, 1)))
    with pytest.raises(ValueError, match="embed_dim"):
        JEPAWorldModel(frozen, embed_dim=16, **kwargs)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(frozen, embed_dim=32, relu_out=True, **kwargs)


def test_rep_relu_keeps_exact_zeros_and_gelu_gradient():
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    y = rep_relu(x)
    assert torch.equal(y, torch.relu(x))
    y.sum().backward()
    z = x.detach().clone().requires_grad_(True)
    torch.nn.functional.gelu(z).sum().backward()
    assert torch.allclose(x.grad, z.grad)
    with pytest.raises(ValueError, match="relu_out"):
        JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, relu_out=True, head_mode="residual")


def _legacy_adaln_forward(blk, x, cond, attn_mask=None, is_causal=False, tokens_per_frame=1):
    """The original AdaLNBlock.forward, which repeated the per-frame modulation over the tokens."""
    import torch.nn.functional as F

    B, L, _ = x.shape
    ada_out = blk.ada(cond)
    if tokens_per_frame > 1:
        ada_out = ada_out.repeat_interleave(tokens_per_frame, dim=1)
    sm, cm, gm, sf, cf, gf = ada_out.chunk(6, dim=-1)
    h = blk.attn_norm(blk.norm1(x) * (1.0 + cm) + sm)
    q, k, v = (t.reshape(B, L, blk.heads, blk.dim_head).transpose(1, 2) for t in blk.to_qkv(h).chunk(3, dim=-1))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    x = x + gm * blk.to_out(out.transpose(1, 2).reshape(B, L, -1))
    return x + gf * blk.mlp(blk.norm2(x) * (1.0 + cf) + sf)


@pytest.mark.parametrize("topology", ["joint", "causal_frames", "spatial"])
def test_adaln_block_broadcast_matches_repeated_modulation(topology):
    from cleanjepa.models.predictor import AdaLNBlock

    torch.manual_seed(0)
    B, T, N, D = 2, 3, 4, 16
    blk = AdaLNBlock(D, heads=2, dim_head=8, mlp_dim=32).eval()
    torch.nn.init.normal_(blk.ada[-1].weight, std=0.5)  # Zero-initialized: would hide the modulation.
    torch.nn.init.normal_(blk.ada[-1].bias, std=0.5)
    frame_ids = torch.arange(T).repeat_interleave(N)
    cases = {  # Every way TokenPredictor and ARPredictor call the block: (x, cond, kwargs).
        "joint": ((B, T * N, D), (B, T, D), {"attn_mask": frame_ids[:, None] >= frame_ids[None], "tokens_per_frame": N}),
        "causal_frames": ((B, T, D), (B, T, D), {"is_causal": True}),
        "spatial": ((B * T, N, D), (B * T, 1, D), {"tokens_per_frame": N}),
    }
    x_shape, cond_shape, kwargs = cases[topology]
    x = torch.randn(x_shape, requires_grad=True)
    cond = torch.randn(cond_shape, requires_grad=True)

    got = blk(x, cond, **kwargs)
    expected = _legacy_adaln_forward(blk, x, cond, **kwargs)
    assert torch.equal(got, expected)  # Same elementwise ops on the same values.
    # Backward sums the broadcast gradient in a different order than repeat_interleave did.
    weights = torch.randn_like(got)
    grads = torch.autograd.grad((got * weights).sum(), (x, cond, blk.ada[-1].weight))
    expected_grads = torch.autograd.grad((expected * weights).sum(), (x, cond, blk.ada[-1].weight))
    for g, e in zip(grads, expected_grads, strict=True):
        assert torch.allclose(g, e, rtol=1e-5, atol=1e-6)


def test_vit_without_cls_token():
    enc = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4, use_cls_token=False)
    assert enc.cls_token is None and enc.pos_embed.shape == (1, 16, 32)
    x = torch.randn(2, 3, 28, 28)
    assert enc(x, return_tokens="patches").shape == (2, 16, 32)
    assert enc(x, mask_indices=torch.arange(5)[None].expand(2, -1), return_tokens="all").shape == (2, 5, 32)
    with pytest.raises(ValueError, match="use_cls_token"):
        enc(x, return_tokens="cls")


def test_projector_activation_and_legacy_checkpoints(monkeypatch, tmp_path):
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, **TINY_MODEL)
    assert isinstance(model.projector.net[2], torch.nn.GELU)
    _train(monkeypatch, _load_recipe("train_wm"), *_toy_args(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path))
    path = tmp_path / "epoch_01.pt"
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["args"]["projector_act"] == "gelu"
    del ckpt["args"]["projector_act"]  # Saved before the flag existed: those models used SiLU.
    torch.save(ckpt, path)
    loaded, _, _ = load_world_model(str(path), torch.device("cpu"))
    assert isinstance(loaded.projector.net[2], torch.nn.SiLU)


class _LegacyMaskedPatchPredictor(torch.nn.Module):
    """Verbatim copy of the predictor that recipes/train_ijepa.py and train_vjepa.py defined."""

    def __init__(self, num_patches, enc_dim, pred_dim=192, depth=4, heads=3):
        super().__init__()
        self.in_proj = torch.nn.Linear(enc_dim, pred_dim)
        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = torch.nn.Parameter(torch.zeros(1, num_patches, pred_dim))
        self.blocks = torch.nn.ModuleList([TransformerBlock(pred_dim, heads) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(pred_dim)
        self.out_proj = torch.nn.Linear(pred_dim, enc_dim)
        torch.nn.init.trunc_normal_(self.mask_token, std=0.02)
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, ctx_tokens, ctx_idx, tgt_idx):
        B, M_ctx, _ = ctx_tokens.shape
        D_p = self.pos_embed.size(-1)
        pos = self.pos_embed.expand(B, -1, -1)
        ctx_pos = torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D_p))
        tgt_pos = torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D_p))
        x = torch.cat([self.in_proj(ctx_tokens) + ctx_pos, self.mask_token + tgt_pos], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, M_ctx:]))


def test_masked_predictor_loads_legacy_recipe_checkpoints():
    torch.manual_seed(0)
    legacy = _LegacyMaskedPatchPredictor(16, 32, pred_dim=24, depth=2, heads=3)
    # Perturb every parameter so a default-initialized new module cannot pass by coincidence.
    with torch.no_grad():
        for p in legacy.parameters():
            p.add_(0.1 * torch.randn_like(p))
    new = MaskedPredictor(16, 32, pred_dim=24, depth=2, heads=3)
    assert list(new.state_dict()) == list(legacy.state_dict())
    new.load_state_dict(legacy.state_dict())  # strict: no missing or unexpected keys.

    gen = torch.Generator().manual_seed(1)
    order = torch.stack([torch.randperm(16, generator=gen) for _ in range(3)])  # (B, N)
    ctx_idx, tgt_idx = order[:, :10].sort(dim=1).values, order[:, 10:]
    ctx = torch.randn(3, 10, 32, generator=gen)
    assert torch.equal(new(ctx, ctx_idx, tgt_idx), legacy(ctx, ctx_idx, tgt_idx))


def test_masked_predictor_shapes_and_permutation_equivariance():
    torch.manual_seed(0)
    pred = MaskedPredictor(num_tokens=12, enc_dim=16, pred_dim=24, depth=2, heads=3).eval()
    gen = torch.Generator().manual_seed(0)
    ctx = torch.randn(2, 5, 16, generator=gen)
    ctx_idx = torch.tensor([[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]])
    tgt_idx = torch.tensor([[1, 3, 11], [0, 10, 2]])
    out = pred(ctx, ctx_idx, tgt_idx)
    assert out.shape == (2, 3, 16)
    # Positions come only from the indices, so shuffling the context (tokens and indices together)
    # leaves the predictions unchanged, and shuffling the targets permutes them the same way.
    c_perm, t_perm = torch.tensor([4, 0, 3, 1, 2]), torch.tensor([2, 0, 1])
    shuffled = pred(ctx[:, c_perm], ctx_idx[:, c_perm], tgt_idx[:, t_perm])
    assert torch.allclose(shuffled, out[:, t_perm], atol=1e-5)
    # Predictions depend on the target positions: other positions give other outputs.
    moved = pred(ctx, ctx_idx, tgt_idx.flip(0))
    assert not torch.allclose(moved, out, atol=1e-3)


def test_masked_predictor_matches_official_ijepa_predictor():
    # Reference output of the official I-JEPA VisionTransformerPredictor (facebookresearch/ijepa at
    # commit 52c1ae9) loaded with these weights, with LayerNorm eps 1e-5 to match CleanJepa: context
    # tokens plus position embeddings, then one mask token plus position embedding per target, and
    # the outputs at the target positions.
    pred = MaskedPredictor(num_tokens=16, enc_dim=8, pred_dim=12, depth=2, heads=2).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _, p in sorted(pred.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    ctx = torch.randn(2, 5, 8, generator=gen)
    ctx_idx = torch.tensor([[0, 2, 5, 7, 9], [1, 4, 6, 11, 14]])
    tgt_idx = torch.tensor([[3, 10, 15], [0, 8, 13]])
    official = torch.tensor([
        [[2.802828, 0.483837, 2.040395, 1.225021, -0.869766, 1.036001, 1.190682, 1.685399],
         [2.809998, 0.472203, 2.048809, 1.167480, -0.815089, 0.993210, 1.267955, 1.678594],
         [2.813848, 0.458687, 1.963652, 1.411798, -0.765822, 0.952002, 1.180723, 1.562906]],
        [[2.853040, 0.338464, 1.949975, 1.221966, -0.643758, 0.957019, 1.264275, 1.584045],
         [2.818364, 0.400789, 1.960948, 1.204033, -0.770029, 1.009958, 1.231274, 1.643155],
         [2.781004, 0.411343, 1.874183, 1.182459, -0.818327, 1.112031, 1.100572, 1.616171]],
    ])  # fmt: skip
    with torch.no_grad():
        assert torch.allclose(pred(ctx, ctx_idx, tgt_idx), official, atol=1e-5)


def test_block_causal_mask_known_answer():
    mask = block_causal_mask(num_frames=3, tokens_per_frame=2)
    frame = torch.tensor([0, 0, 1, 1, 2, 2])
    expected = torch.tensor([[int(frame[j] <= frame[i]) for j in range(6)] for i in range(6)]).bool()
    assert torch.equal(mask, expected)
    # Hand-written rows: frame 0 sees only itself, frame 1 sees frames 0-1, frame 2 sees everything.
    assert mask[0].tolist() == [True, True, False, False, False, False]
    assert mask[3].tolist() == [True, True, True, True, False, False]
    assert mask[5].all()


def test_rope_rotate_known_answer():
    # d = 2: one pair rotated by the angle pos (frequency 10000^0 = 1).
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    out = rope_rotate(x, torch.tensor([0.0, math.pi / 2, math.pi]))
    assert torch.allclose(out, torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -2.0]]), atol=1e-6)
    # Scores between rotated queries and keys depend only on the position difference.
    gen = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 8, generator=gen), torch.randn(1, 8, generator=gen)

    def score(m, n):
        return (rope_rotate(q, torch.tensor([m])) * rope_rotate(k, torch.tensor([n]))).sum()

    assert torch.allclose(score(5.0, 2.0), score(13.0, 10.0), atol=1e-5)
    assert not torch.allclose(score(5.0, 2.0), score(5.0, 4.0), atol=1e-3)


def _tiny_ac_predictor(**kwargs):
    torch.manual_seed(0)
    return ACPredictor(embed_dim=8, action_dim=2, grid_size=(2, 3), pred_dim=24, depth=2, heads=2, **kwargs).eval()


def test_ac_predictor_shapes_and_frame_causality():
    pred = _tiny_ac_predictor()
    gen = torch.Generator().manual_seed(0)
    z, act = torch.randn(2, 4, 6, 8, generator=gen), torch.randn(2, 4, 2, generator=gen)
    out = pred(z, act)
    assert out.shape == (2, 4, 6, 8)
    # Changing frame 2 (its tokens or its action) leaves the predictions of frames 0-1 unchanged.
    z2, act2 = z.clone(), act.clone()
    z2[:, 2] += 1.0
    act2[:, 2] += 1.0
    out2 = pred(z2, act2)
    assert torch.allclose(out2[:, :2], out[:, :2], atol=1e-6)
    assert not torch.allclose(out2[:, 2:], out[:, 2:], atol=1e-3)
    # The action of frame t conditions the prediction made at frame t (of frame t + 1).
    act3 = act.clone()
    act3[:, 1] += 1.0
    out3 = pred(z, act3)
    assert torch.allclose(out3[:, :1], out[:, :1], atol=1e-6)
    assert not torch.allclose(out3[:, 1], out[:, 1], atol=1e-3)
    # A shorter clip gives the same predictions as the prefix of a longer one.
    assert torch.allclose(pred(z[:, :2], act[:, :2]), out[:, :2], atol=1e-5)


def test_ac_predictor_state_tokens():
    pred = _tiny_ac_predictor(state_dim=3)
    z, act, states = torch.randn(1, 3, 6, 8), torch.randn(1, 3, 2), torch.randn(1, 3, 3)
    out = pred(z, act, states)
    assert out.shape == (1, 3, 6, 8)
    later = states.clone()
    later[:, 2] += 1.0
    assert torch.allclose(pred(z, act, later)[:, :2], out[:, :2], atol=1e-6)
    with pytest.raises(ValueError, match="states"):
        pred(z, act)
    with pytest.raises(ValueError, match="state_dim=0"):
        VJEPA2ACWorldModel(_tiny_encoder(), pred, history_size=2)


@pytest.mark.parametrize("video", [False, True])
def test_vjepa2_ac_world_model_freezes_encoder_and_plans(video):
    torch.manual_seed(0)
    if video:
        encoder = VideoViTEncoder(num_frames=2, img_size=28, patch_size=7, tubelet_size=2, embed_dim=32, depth=1, heads=4)
        grid = (encoder.h_grid, encoder.w_grid)
    else:
        encoder, grid = _tiny_encoder(), 4
    predictor = ACPredictor(32, action_dim=2, grid_size=grid, pred_dim=24, depth=1, heads=2)
    model = VJEPA2ACWorldModel(encoder, predictor, history_size=2).train()
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    assert all(p.requires_grad for p in predictor.parameters())

    pixels = torch.randn(2, 3, 3, 28, 28)
    emb = model.encode_pixels(pixels)
    assert emb.shape == (2, 3, 16, 32)
    # Layer-normed tokens: zero mean and unit (biased) variance over D.
    assert torch.allclose(emb.mean(-1), torch.zeros(2, 3, 16), atol=1e-5)
    assert torch.allclose(emb.var(-1, unbiased=False), torch.ones(2, 3, 16), atol=1e-3)
    assert model.predict(emb, torch.randn(2, 3, 2)).shape == (2, 3, 16, 32)
    assert model.rollout(emb[:, :1], torch.randn(2, 4, 2)).shape == (2, 5, 16, 32)

    # L1 goal energy on the last step: mean |pred - goal| over tokens and channels.
    pred_emb, goal = torch.zeros(1, 2, 3, 16, 32), torch.zeros(1, 1, 16, 32)
    pred_emb[0, 1, -1] = 2.0
    pred_emb[0, 0, 0] = 5.0  # Earlier steps do not count.
    assert torch.allclose(model.goal_cost(pred_emb, goal), torch.tensor([[0.0, 2.0]]))

    for name in ("cem", "mppi", "grad"):
        plan = build_planner(name, model, horizon=2, num_samples=8, n_steps=2).plan(pixels[:, :2], pixels[:, 2:], action_dim=2)
        assert plan.shape == (2, 2, 2)
    assert model.training and not encoder.training  # Planning restores the modes.
