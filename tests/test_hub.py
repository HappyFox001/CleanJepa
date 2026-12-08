"""Tests for `cleanjepa/v2` Hub format, `from_pretrained`, and official Meta I-JEPA weight loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

import cleanjepa
from cleanjepa import (
    HUB_FORMAT,
    PRETRAINED_MODELS,
    EncoderConfig,
    JEPAWorldModel,
    PredictorConfig,
    TrainConfig,
    VideoViTEncoder,
    ViTEncoder,
    convert_official_ijepa_state_dict,
    export_world_model_safetensors,
    from_pretrained,
    list_pretrained_models,
    load_official_ijepa_encoder,
    save_pretrained,
)
from cleanjepa.checkpoint import CHECKPOINT_FORMAT, save_world_model
from cleanjepa.hub import convert_official_vjepa_state_dict, load_official_vjepa_encoder
from cleanjepa.models import MaskedPredictor


class _OfficialIJEPAPatchEmbed(nn.Module):
    """Exact `facebookresearch/ijepa` PatchEmbed module hierarchy (`patch_embed.proj`)."""

    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int) -> None:
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _OfficialIJEPAAttention(nn.Module):
    """Exact `facebookresearch/ijepa` Attention module hierarchy (`attn.qkv`, `attn.proj`)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _OfficialIJEPAMLP(nn.Module):
    """Exact `facebookresearch/ijepa` MLP module hierarchy (`mlp.fc1`, `mlp.fc2`)."""

    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _OfficialIJEPABlock(nn.Module):
    """Exact `facebookresearch/ijepa` Transformer block (`eps=1e-6`)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _OfficialIJEPAAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _OfficialIJEPAMLP(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _OfficialIJEPAEncoder(nn.Module):
    """Reference implementation matching `facebookresearch/ijepa` VisionTransformer keys & math."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 8,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 2,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = _OfficialIJEPAPatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.patch_embed.num_patches, embed_dim) * 0.02, requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [_OfficialIJEPABlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self, x: torch.Tensor, mask_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
            x = torch.gather(x, dim=1, index=idx)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def _assert_state_dicts_equal(lhs: nn.Module, rhs: nn.Module) -> None:
    lhs_sd = lhs.state_dict()
    rhs_sd = rhs.state_dict()
    assert set(lhs_sd.keys()) == set(rhs_sd.keys())
    for key in lhs_sd:
        assert torch.equal(lhs_sd[key], rhs_sd[key]), f"Mismatch at key {key!r}"


def test_hub_public_exports():
    for name in (
        "HUB_FORMAT",
        "PRETRAINED_MODELS",
        "from_pretrained",
        "list_pretrained_models",
        "save_pretrained",
        "convert_official_ijepa_state_dict",
        "load_official_ijepa_encoder",
    ):
        assert hasattr(cleanjepa, name)
        assert name in cleanjepa.__all__
    assert HUB_FORMAT == "cleanjepa/v2"
    aliases = list_pretrained_models()
    assert aliases == sorted(PRETRAINED_MODELS)
    for expected in ("ijepa-vith14-in1k", "vjepa-vitl16", "vjepa2-vitl16", "vjepa2-vitg16"):
        assert expected in aliases
    for spec in PRETRAINED_MODELS.values():
        assert spec["loader"] in ("ijepa", "vjepa")
        assert str(spec["url"]).startswith("https://")
    assert PRETRAINED_MODELS["vjepa2-vitg16"]["heads"] == 22
    assert PRETRAINED_MODELS["vjepa2-vitg16-384"]["heads"] == 22


def test_round_trip_vit_encoder(tmp_path: Path):
    torch.manual_seed(0)
    cfg = EncoderConfig(name="vit", img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4)
    model = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4).eval()

    out_dir = save_pretrained(model, tmp_path / "vit_bundle", cfg, metadata={"tag": "unit-test"})
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()

    loaded, bundle = from_pretrained(out_dir, return_config=True)
    assert isinstance(loaded, ViTEncoder)
    assert not loaded.training
    assert bundle["format"] == HUB_FORMAT
    assert bundle["kind"] == "encoder"
    assert bundle["config"]["name"] == "vit"
    assert bundle["config"]["img_size"] == 32
    assert bundle["config"]["embed_dim"] == 32
    assert bundle["metadata"] == {"tag": "unit-test"}
    assert "provenance" in bundle and "torch" in bundle["provenance"]
    _assert_state_dicts_equal(model, loaded)

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))


def test_round_trip_vit_encoder_no_cls_token(tmp_path: Path):
    torch.manual_seed(1)
    model = ViTEncoder(
        img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4, use_cls_token=False
    ).eval()
    cfg = {"encoder": "vit", "img_size": 32, "patch_size": 8, "embed_dim": 32, "depth": 2, "heads": 4}

    out_dir = save_pretrained(model, tmp_path / "vit_nocls", cfg)
    loaded, bundle = from_pretrained(out_dir, return_config=True)
    assert isinstance(loaded, ViTEncoder)
    assert loaded.use_cls_token is False
    assert bundle["config"]["use_cls_token"] is False
    _assert_state_dicts_equal(model, loaded)

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(model(x, return_tokens="patches"), loaded(x, return_tokens="patches"))


def test_round_trip_video_vit_encoder(tmp_path: Path):
    torch.manual_seed(2)
    cfg = EncoderConfig(
        name="video_vit",
        num_frames=4,
        tubelet_size=2,
        img_size=16,
        patch_size=8,
        embed_dim=32,
        depth=2,
        heads=4,
    )
    model = VideoViTEncoder(
        num_frames=4, tubelet_size=2, img_size=16, patch_size=8, embed_dim=32, depth=2, heads=4
    ).eval()

    out_dir = save_pretrained(model, tmp_path / "video_vit_bundle", cfg)
    loaded, bundle = from_pretrained(out_dir, return_config=True)
    assert isinstance(loaded, VideoViTEncoder)
    assert bundle["format"] == HUB_FORMAT
    assert bundle["kind"] == "encoder"
    assert bundle["config"]["name"] == "video_vit"
    assert bundle["config"]["num_frames"] == 4
    _assert_state_dicts_equal(model, loaded)

    video = torch.randn(2, 3, 4, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(video), loaded(video))


def test_round_trip_masked_predictor(tmp_path: Path):
    torch.manual_seed(3)
    cfg = PredictorConfig(
        name="masked",
        num_tokens=16,
        embed_dim=32,
        pred_dim=24,
        depth=2,
        heads=3,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
    )
    model = MaskedPredictor(
        num_tokens=16,
        enc_dim=32,
        pred_dim=24,
        depth=2,
        heads=3,
        num_mask_tokens=2,
        zero_init_mask_tokens=True,
    ).eval()

    out_dir = save_pretrained(model, tmp_path / "masked_pred_bundle", cfg)
    loaded, bundle = from_pretrained(out_dir, return_config=True)
    assert isinstance(loaded, MaskedPredictor)
    assert bundle["format"] == HUB_FORMAT
    assert bundle["kind"] == "predictor"
    assert bundle["config"]["pred_dim"] == 24
    assert bundle["config"]["num_mask_tokens"] == 2
    _assert_state_dicts_equal(model, loaded)

    ctx_tokens = torch.randn(2, 6, 32)
    ctx_idx = torch.tensor([[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]])
    tgt_idx = torch.tensor([[6, 7, 8, 9], [0, 1, 2, 3]])
    with torch.no_grad():
        assert torch.equal(
            model(ctx_tokens, ctx_idx, tgt_idx, mask_group=1),
            loaded(ctx_tokens, ctx_idx, tgt_idx, mask_group=1),
        )


def test_round_trip_composite_jepa_bundle(tmp_path: Path):
    torch.manual_seed(4)
    train_cfg = TrainConfig(
        encoder=EncoderConfig(name="vit", img_size=16, patch_size=8, embed_dim=24, depth=1, heads=3),
        predictor=PredictorConfig(name="masked", num_tokens=4, embed_dim=24, pred_dim=16, depth=1, heads=2),
    )
    bundle_mod = nn.ModuleDict(
        {
            "encoder": ViTEncoder(img_size=16, patch_size=8, embed_dim=24, depth=1, heads=3),
            "predictor": MaskedPredictor(num_tokens=4, enc_dim=24, pred_dim=16, depth=1, heads=2),
        }
    ).eval()

    out_dir = save_pretrained(bundle_mod, tmp_path / "jepa_bundle", train_cfg)
    loaded, meta = from_pretrained(out_dir, return_config=True)
    assert isinstance(loaded, nn.ModuleDict)
    assert meta["kind"] == "jepa"
    assert set(loaded.keys()) == {"encoder", "predictor"}
    _assert_state_dicts_equal(bundle_mod, loaded)


def test_legacy_v1_world_model_fallback_pt_and_safetensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import huggingface_hub

    torch.manual_seed(5)
    enc = ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4)
    wm = JEPAWorldModel(
        encoder=enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        head_mode="direct",
        predictor_depth=1,
        predictor_heads=4,
    ).eval()
    wm_args = {
        "arch": "jepa",
        "encoder": "vit",
        "img_size": 28,
        "patch_size": 7,
        "embed_dim": 32,
        "enc_depth": 1,
        "enc_heads": 4,
        "history_size": 2,
        "rep": "cls",
        "head": "direct",
        "pred_depth": 1,
        "pred_heads": 4,
        "projector_act": "gelu",
    }
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}

    # Legacy `.pt` fallback (local path)
    pt_path = tmp_path / "legacy_wm.pt"
    save_world_model(pt_path, wm, wm_args, action_stats=stats)
    loaded_pt, meta_pt = from_pretrained(pt_path, return_config=True)
    assert isinstance(loaded_pt, JEPAWorldModel)
    assert meta_pt["format"] == CHECKPOINT_FORMAT
    assert meta_pt["kind"] == "world_model"
    assert torch.equal(meta_pt["action_stats"]["std"], stats["std"])
    _assert_state_dicts_equal(wm, loaded_pt)

    # Legacy `.pt` fallback via Hub `<owner>/<repo>/<file>.pt`
    hub_calls: list[dict[str, object]] = []

    def fake_hf_hub_download(repo_id: str, filename: str, revision: str | None = None):
        hub_calls.append({"repo_id": repo_id, "filename": filename, "revision": revision})
        return str(pt_path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    loaded_hub_pt = from_pretrained("CleanJepa/toy-wm/legacy_wm.pt", revision="v0.4")
    assert isinstance(loaded_hub_pt, JEPAWorldModel)
    _assert_state_dicts_equal(wm, loaded_hub_pt)
    assert hub_calls == [{"repo_id": "CleanJepa/toy-wm", "filename": "legacy_wm.pt", "revision": "v0.4"}]

    # Legacy `export_world_model_safetensors` directory fallback
    export_dir = tmp_path / "legacy_export"
    export_world_model_safetensors(pt_path, export_dir)
    loaded_exp = from_pretrained(export_dir)
    assert isinstance(loaded_exp, JEPAWorldModel)
    _assert_state_dicts_equal(wm, loaded_exp)

    # New `cleanjepa/v2` world_model bundle
    v2_dir = save_pretrained(wm, tmp_path / "v2_wm", wm_args)
    loaded_v2, meta_v2 = from_pretrained(v2_dir, return_config=True)
    assert isinstance(loaded_v2, JEPAWorldModel)
    assert meta_v2["format"] == HUB_FORMAT
    assert meta_v2["kind"] == "world_model"
    assert meta_v2["action_dim"] == 2
    _assert_state_dicts_equal(wm, loaded_v2)


def test_rejects_unknown_future_format_and_invalid_bundles(tmp_path: Path):
    cfg = EncoderConfig(name="vit", img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    model = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    bundle_dir = save_pretrained(model, tmp_path / "future_bundle", cfg)

    config_path = bundle_dir / "config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw["format"] = "cleanjepa/v99"
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported hub format 'cleanjepa/v99'"):
        from_pretrained(bundle_dir)

    raw.pop("format")
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required 'format'"):
        from_pretrained(bundle_dir)

    raw["format"] = HUB_FORMAT
    raw["kind"] = "bogus_kind"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown model kind 'bogus_kind'"):
        from_pretrained(bundle_dir)

    with pytest.raises(FileNotFoundError):
        from_pretrained(tmp_path / "does_not_exist")


def test_from_pretrained_hub_repo_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import huggingface_hub

    cfg = EncoderConfig(name="vit", img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    model = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2).eval()
    local_snapshot = save_pretrained(model, tmp_path / "snapshot", cfg)

    calls: list[dict[str, object]] = []

    def fake_snapshot_download(repo_id: str, revision: str | None = None, allow_patterns=None):
        calls.append({"repo_id": repo_id, "revision": revision, "allow_patterns": allow_patterns})
        return str(local_snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    loaded = from_pretrained("CleanJepa/ijepa-vit-tiny", revision="main")
    assert isinstance(loaded, ViTEncoder)
    _assert_state_dicts_equal(model, loaded)
    assert calls == [
        {
            "repo_id": "CleanJepa/ijepa-vit-tiny",
            "revision": "main",
            "allow_patterns": ["config.json", "model.safetensors"],
        }
    ]


def test_official_ijepa_state_dict_conversion_and_forward_equivalence(tmp_path: Path):
    torch.manual_seed(42)
    ref_target = _OfficialIJEPAEncoder(
        img_size=32, patch_size=8, in_chans=3, embed_dim=192, depth=2, num_heads=3, mlp_ratio=4.0
    ).eval()
    ref_online = _OfficialIJEPAEncoder(
        img_size=32, patch_size=8, in_chans=3, embed_dim=192, depth=2, num_heads=3, mlp_ratio=4.0
    ).eval()

    # Official Meta I-JEPA checkpoints wrap DDP modules (`module.` prefix) inside a dict.
    ddp_target_sd = {f"module.{k}": v.clone() for k, v in ref_target.state_dict().items()}
    ddp_online_sd = {f"module.{k}": v.clone() for k, v in ref_online.state_dict().items()}
    full_ckpt = {
        "target_encoder": ddp_target_sd,
        "encoder": ddp_online_sd,
        "predictor": {"dummy": torch.zeros(1)},
        "epoch": 300,
    }

    # 1. Exact 1-to-1 key coverage (zero missing, zero unexpected).
    converted = convert_official_ijepa_state_dict(full_ckpt, which="target_encoder")
    expected_template = ViTEncoder(
        img_size=32, patch_size=8, embed_dim=192, depth=2, heads=3, use_cls_token=False
    )
    expected_keys = set(expected_template.state_dict().keys())
    assert set(converted.keys()) == expected_keys
    assert len(converted) == 12 * 2 + 5  # 12 params/block * 2 blocks + patch_embed(2) + pos(1) + norm(2)

    # Also accepts a flat unprefixed state_dict directly.
    converted_flat = convert_official_ijepa_state_dict(ref_target.state_dict())
    assert set(converted_flat.keys()) == expected_keys
    for key in expected_keys:
        assert torch.equal(converted[key], converted_flat[key])

    # 2. Load from disk checkpoint (target_encoder default) and check LayerNorm eps + forward match.
    ckpt_path = tmp_path / "ijepa_official.pth.tar"
    torch.save(full_ckpt, ckpt_path)
    loaded_target = load_official_ijepa_encoder(ckpt_path)
    assert isinstance(loaded_target, ViTEncoder)
    assert loaded_target.use_cls_token is False
    assert loaded_target.img_size == 32 and loaded_target.patch_size == 8
    assert loaded_target.embed_dim == 192 and len(loaded_target.blocks) == 2
    assert not loaded_target.pos_embed.requires_grad
    assert all(m.eps == 1e-6 for m in loaded_target.modules() if isinstance(m, nn.LayerNorm))

    x = torch.randn(2, 3, 32, 32)
    mask_idx = torch.tensor([[0, 2, 5, 7, 10, 15], [1, 3, 4, 8, 12, 14]])
    with torch.no_grad():
        ref_full = ref_target(x)
        cj_full = loaded_target(x, return_tokens="patches")
        assert torch.allclose(ref_full, cj_full, atol=1e-5, rtol=1e-5)

        ref_masked = ref_target(x, mask_indices=mask_idx)
        cj_masked = loaded_target(x, mask_indices=mask_idx, return_tokens="patches")
        assert torch.allclose(ref_masked, cj_masked, atol=1e-5, rtol=1e-5)

    # 3. Loading `which="encoder"` loads the online encoder weights instead of target_encoder.
    loaded_online = load_official_ijepa_encoder(full_ckpt, which="encoder")
    with torch.no_grad():
        assert torch.allclose(
            ref_online(x), loaded_online(x, return_tokens="patches"), atol=1e-5, rtol=1e-5
        )
        assert not torch.allclose(
            loaded_target(x, return_tokens="patches"), loaded_online(x, return_tokens="patches")
        )


def test_official_ijepa_converter_error_handling():
    with pytest.raises(ValueError, match="empty"):
        convert_official_ijepa_state_dict({})

    with pytest.raises(KeyError, match="missing_branch"):
        convert_official_ijepa_state_dict(
            {"target_encoder": {"pos_embed": torch.zeros(1, 4, 8)}}, which="missing_branch"
        )

    with pytest.raises(ValueError, match="Unrecognized official I-JEPA key"):
        convert_official_ijepa_state_dict({"cls_token": torch.zeros(1, 1, 8)})

    with pytest.raises(ValueError, match="Unrecognized official I-JEPA block key"):
        convert_official_ijepa_state_dict({"blocks.0.attn.unknown.weight": torch.zeros(8, 8)})

    # Non-standard embed_dim without explicit heads raises clearly.
    ref_custom = _OfficialIJEPAEncoder(
        img_size=16, patch_size=8, embed_dim=40, depth=1, num_heads=4
    ).eval()
    with pytest.raises(ValueError, match="pass heads= explicitly"):
        load_official_ijepa_encoder(ref_custom.state_dict())

    loaded_custom = load_official_ijepa_encoder(ref_custom.state_dict(), heads=4)
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(
            ref_custom(x), loaded_custom(x, return_tokens="patches"), atol=1e-5, rtol=1e-5
        )


def test_official_ijepa_encoder_round_trips_through_save_and_from_pretrained(tmp_path: Path):
    torch.manual_seed(7)
    ref = _OfficialIJEPAEncoder(
        img_size=32, patch_size=8, in_chans=3, embed_dim=192, depth=2, num_heads=3
    ).eval()
    loaded = load_official_ijepa_encoder(ref.state_dict())

    cfg = {
        "encoder": "vit",
        "img_size": 32,
        "patch_size": 8,
        "embed_dim": 192,
        "depth": 2,
        "heads": 3,
    }
    out_dir = save_pretrained(loaded, tmp_path / "ijepa_v2", cfg)
    reloaded, bundle = from_pretrained(out_dir, return_config=True)
    assert isinstance(reloaded, ViTEncoder)
    assert reloaded.use_cls_token is False
    assert bundle["config"]["norm_eps"] == pytest.approx(1e-6)
    assert all(m.eps == 1e-6 for m in reloaded.modules() if isinstance(m, nn.LayerNorm))
    _assert_state_dicts_equal(loaded, reloaded)

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(
            ref(x), reloaded(x, return_tokens="patches"), atol=1e-5, rtol=1e-5
        )


def test_save_pretrained_strips_compile_prefixes(tmp_path: Path):
    class _CompiledLikeWrapper(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self._orig_mod = mod

    torch.manual_seed(8)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2).eval()
    wrapped = _CompiledLikeWrapper(enc)
    cfg = EncoderConfig(name="vit", img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    out_dir = save_pretrained(wrapped, tmp_path / "compiled_vit", cfg, kind="encoder")
    reloaded = from_pretrained(out_dir)
    assert isinstance(reloaded, ViTEncoder)
    _assert_state_dicts_equal(enc, reloaded)


class _OfficialVJEPAPatchEmbed3D(nn.Module):
    """Exact `facebookresearch/jepa` & `vjepa2` PatchEmbed3D (`patch_embed.proj`)."""

    def __init__(
        self,
        num_frames: int,
        img_size: int,
        patch_size: int,
        tubelet_size: int,
        in_chans: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.num_tokens = (num_frames // tubelet_size) * (img_size // patch_size) ** 2
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.proj(video).flatten(2).transpose(1, 2)


class _OfficialVJEPAEncoder(nn.Module):
    """Reference implementation matching `facebookresearch/jepa` & `vjepa2` 3D ViT keys & math."""

    def __init__(
        self,
        num_frames: int = 4,
        img_size: int = 16,
        patch_size: int = 8,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 2,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = _OfficialVJEPAPatchEmbed3D(
            num_frames, img_size, patch_size, tubelet_size, in_chans, embed_dim
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.patch_embed.num_tokens, embed_dim) * 0.02, requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [_OfficialIJEPABlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self, video: torch.Tensor, mask_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.patch_embed(video) + self.pos_embed
        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
            x = torch.gather(x, dim=1, index=idx)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def test_official_vjepa_state_dict_conversion_and_forward_equivalence(tmp_path: Path):
    torch.manual_seed(101)
    ref_target = _OfficialVJEPAEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=2, num_heads=3
    ).eval()
    ref_online = _OfficialVJEPAEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=2, num_heads=3
    ).eval()

    # Official V-JEPA / V-JEPA 2 checkpoints wrap DDP + MultiSeqWrapper (`module.backbone.`).
    wrapped_target = {f"module.backbone.{k}": v.clone() for k, v in ref_target.state_dict().items()}
    wrapped_online = {f"backbone.{k}": v.clone() for k, v in ref_online.state_dict().items()}
    full_ckpt = {
        "target_encoder": wrapped_target,
        "encoder": wrapped_online,
        "predictor": {"dummy": torch.zeros(1)},
        "epoch": 100,
    }

    # 1. Exact 1-to-1 key coverage against CleanJepa's VideoViTEncoder.
    converted = convert_official_vjepa_state_dict(full_ckpt, which="target_encoder")
    expected_template = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=2, heads=3
    )
    expected_keys = set(expected_template.state_dict().keys())
    assert set(converted.keys()) == expected_keys
    assert len(converted) == 12 * 2 + 5

    # Dict iteration order independence: bias appearing before weight still maps to tubelet_embed.
    reversed_sd = dict(reversed(list(wrapped_target.items())))
    converted_rev = convert_official_vjepa_state_dict(reversed_sd)
    assert set(converted_rev.keys()) == expected_keys
    for key in expected_keys:
        assert torch.equal(converted[key], converted_rev[key])

    # 2. Load from disk checkpoint with either num_frames= or img_size= inferred.
    ckpt_path = tmp_path / "vjepa_official.pth.tar"
    torch.save(full_ckpt, ckpt_path)
    loaded_by_frames = load_official_vjepa_encoder(ckpt_path, num_frames=4)
    loaded_by_size = load_official_vjepa_encoder(ckpt_path, img_size=16)

    for loaded in (loaded_by_frames, loaded_by_size):
        assert isinstance(loaded, VideoViTEncoder)
        assert (loaded.t_grid, loaded.h_grid, loaded.w_grid) == (2, 2, 2)
        assert loaded.embed_dim == 192 and len(loaded.blocks) == 2
        assert not loaded.pos_embed.requires_grad
        assert all(m.eps == 1e-6 for m in loaded.modules() if isinstance(m, nn.LayerNorm))

    video = torch.randn(2, 3, 4, 16, 16)
    mask_idx = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    with torch.no_grad():
        ref_full = ref_target(video)
        cj_full = loaded_by_frames(video)
        assert torch.allclose(ref_full, cj_full, atol=1e-5, rtol=1e-5)
        assert torch.equal(cj_full, loaded_by_size(video))

        ref_masked = ref_target(video, mask_indices=mask_idx)
        cj_masked = loaded_by_frames(video, mask_indices=mask_idx)
        assert torch.allclose(ref_masked, cj_masked, atol=1e-5, rtol=1e-5)

    # 3. Loading `which="encoder"` loads the online encoder weights instead of target_encoder.
    loaded_online = load_official_vjepa_encoder(full_ckpt, which="encoder", num_frames=4)
    with torch.no_grad():
        assert torch.allclose(ref_online(video), loaded_online(video), atol=1e-5, rtol=1e-5)
        assert not torch.allclose(loaded_by_frames(video), loaded_online(video))


def test_official_vjepa_224_auto_infer_and_2d_vit_and_round_trip(tmp_path: Path):
    torch.manual_seed(102)
    # Standard 224x224 V-JEPA grid (patch_size=16, tubelet_size=2, 4 frames -> 2*14*14=392 tokens)
    # infers both num_frames and img_size automatically without extra kwargs.
    ref_224 = _OfficialVJEPAEncoder(
        num_frames=4,
        img_size=224,
        patch_size=16,
        tubelet_size=2,
        embed_dim=192,
        depth=1,
        num_heads=3,
    ).eval()
    loaded_224 = load_official_vjepa_encoder(ref_224.state_dict())
    assert isinstance(loaded_224, VideoViTEncoder)
    assert (loaded_224.t_grid, loaded_224.h_grid, loaded_224.w_grid) == (2, 14, 14)

    # Round-trip a loaded official V-JEPA encoder via cleanjepa/v2 save_pretrained/from_pretrained.
    ref_small = _OfficialVJEPAEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=1, num_heads=3
    ).eval()
    loaded_small = load_official_vjepa_encoder(ref_small.state_dict(), num_frames=4)
    cfg = {
        "encoder": "video_vit",
        "num_frames": 4,
        "img_size": 16,
        "patch_size": 8,
        "tubelet_size": 2,
        "embed_dim": 192,
        "depth": 1,
        "heads": 3,
    }
    bundle_dir = save_pretrained(loaded_small, tmp_path / "vjepa_v2", cfg)
    reloaded, bundle = from_pretrained(bundle_dir, return_config=True)
    assert isinstance(reloaded, VideoViTEncoder)
    assert bundle["config"]["norm_eps"] == pytest.approx(1e-6)
    assert all(m.eps == 1e-6 for m in reloaded.modules() if isinstance(m, nn.LayerNorm))
    _assert_state_dicts_equal(loaded_small, reloaded)
    vid = torch.randn(1, 3, 4, 16, 16)
    with torch.no_grad():
        assert torch.allclose(ref_small(vid), reloaded(vid), atol=1e-5, rtol=1e-5)

    # Official 2D image ViT with `module.backbone.` prefix loads cleanly into ViTEncoder.
    ref_2d = _OfficialIJEPAEncoder(
        img_size=32, patch_size=8, embed_dim=192, depth=1, num_heads=3
    ).eval()
    wrapped_2d = {f"module.backbone.{k}": v.clone() for k, v in ref_2d.state_dict().items()}
    loaded_2d = load_official_vjepa_encoder(wrapped_2d)
    assert isinstance(loaded_2d, ViTEncoder)
    assert loaded_2d.use_cls_token is False
    img = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(
            ref_2d(img), loaded_2d(img, return_tokens="patches"), atol=1e-5, rtol=1e-5
        )


def _official_vjepa2_rotate(x: torch.Tensor, pos: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Verbatim `facebookresearch/vjepa2` `rotate_queries_or_keys` reference (repeat tiling)."""
    d = x.size(-1)
    omega = torch.arange(d // 2, dtype=torch.float32, device=x.device) / (d / 2.0)
    omega = 1.0 / (theta**omega)
    freq = pos.to(torch.float32).unsqueeze(-1) * omega
    emb_sin = freq.sin().repeat(*([1] * (freq.ndim - 1)), 2).to(x.dtype)
    emb_cos = freq.cos().repeat(*([1] * (freq.ndim - 1)), 2).to(x.dtype)
    y1, y2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class _OfficialVJEPA2RoPEAttention(nn.Module):
    """Reference `facebookresearch/vjepa2` `RoPEAttention` matching official weights & math."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.d_dim = 2 * ((self.head_dim // 3) // 2)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def _apply_3d_rope(
        self, x: torch.Tensor, d_pos: torch.Tensor, h_pos: torch.Tensor, w_pos: torch.Tensor
    ) -> torch.Tensor:
        r = self.d_dim
        xd = _official_vjepa2_rotate(x[..., :r], d_pos)
        xh = _official_vjepa2_rotate(x[..., r : 2 * r], h_pos)
        xw = _official_vjepa2_rotate(x[..., 2 * r : 3 * r], w_pos)
        if 3 * r < self.head_dim:
            return torch.cat([xd, xh, xw, x[..., 3 * r :]], dim=-1)
        return torch.cat([xd, xh, xw], dim=-1)

    def forward(
        self, x: torch.Tensor, d_pos: torch.Tensor, h_pos: torch.Tensor, w_pos: torch.Tensor
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self._apply_3d_rope(q, d_pos, h_pos, w_pos)
        k = self._apply_3d_rope(k, d_pos, h_pos, w_pos)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class _OfficialVJEPA2RoPEBlock(nn.Module):
    """Reference `facebookresearch/vjepa2` RoPE Transformer block (`eps=1e-6`)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _OfficialVJEPA2RoPEAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _OfficialIJEPAMLP(dim, int(dim * mlp_ratio))

    def forward(
        self, x: torch.Tensor, d_pos: torch.Tensor, h_pos: torch.Tensor, w_pos: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), d_pos, h_pos, w_pos)
        x = x + self.mlp(self.norm2(x))
        return x


class _OfficialVJEPA2RoPEEncoder(nn.Module):
    """Reference implementation matching `facebookresearch/vjepa2` 3D RoPE ViT keys & math."""

    def __init__(
        self,
        num_frames: int = 4,
        img_size: int = 16,
        patch_size: int = 8,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 2,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = _OfficialVJEPAPatchEmbed3D(
            num_frames, img_size, patch_size, tubelet_size, in_chans, embed_dim
        )
        self.blocks = nn.ModuleList(
            [_OfficialVJEPA2RoPEBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(
        self, video: torch.Tensor, mask_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self.patch_embed.proj(video)
        _, _, t_p, h_p, w_p = tokens.shape
        x = tokens.flatten(2).transpose(1, 2)
        hw = h_p * w_p
        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
            x = torch.gather(x, dim=1, index=idx)
            ids = mask_indices.unsqueeze(1)
        else:
            ids = torch.arange(t_p * hw, device=video.device).unsqueeze(0).unsqueeze(0)
        d_pos = ids // hw
        h_pos = (ids % hw) // w_p
        w_pos = ids % w_p
        for blk in self.blocks:
            x = blk(x, d_pos, h_pos, w_pos)
        return self.norm(x)


def test_official_vjepa_rope_strict_parity_and_error_handling(tmp_path: Path):
    torch.manual_seed(103)
    ref_sincos = _OfficialVJEPAEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=1, num_heads=3
    ).eval()

    # Ambiguous grid without num_frames or img_size (224 does not divide num_tokens=8).
    with pytest.raises(ValueError, match="Cannot uniquely infer"):
        load_official_vjepa_encoder(ref_sincos.state_dict())

    # Conflicting (num_frames, img_size) vs pos_embed token count.
    with pytest.raises(ValueError, match="implies"):
        load_official_vjepa_encoder(ref_sincos.state_dict(), num_frames=8, img_size=16)

    # Explicit pos_embed_type="sincos" on a checkpoint without pos_embed still requires grid sizes.
    no_pos = {k: v for k, v in ref_sincos.state_dict().items() if k != "pos_embed"}
    with pytest.raises(ValueError, match="no 'pos_embed'"):
        load_official_vjepa_encoder(no_pos, num_frames=4, pos_embed_type="sincos", strict=False)

    # V-JEPA 2 RoPE checkpoint (no pos_embed, head_dim=64 -> 20+20+20+4 matching ViT-L):
    # auto-selects pos_embed_type="rope" and loads with strict=True without extra kwargs!
    ref_rope = _OfficialVJEPA2RoPEEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=2, num_heads=3
    ).eval()
    ckpt = {
        "target_encoder": {f"module.backbone.{k}": v.clone() for k, v in ref_rope.state_dict().items()},
        "opt": {"lr": 1e-4},
    }
    ckpt_path = tmp_path / "vjepa2_vitl_tiny.pt"
    torch.save(ckpt, ckpt_path)

    loaded_rope = load_official_vjepa_encoder(ckpt_path)
    assert isinstance(loaded_rope, VideoViTEncoder)
    assert loaded_rope.pos_embed_type == "rope"
    assert loaded_rope.pos_embed is None
    assert "pos_embed" not in loaded_rope.state_dict()
    assert all(m.eps == 1e-6 for m in loaded_rope.modules() if isinstance(m, nn.LayerNorm))

    video = torch.randn(2, 3, 4, 16, 16)
    video_var = torch.randn(1, 3, 6, 24, 16)
    mask_idx = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    with torch.no_grad():
        assert torch.allclose(ref_rope(video), loaded_rope(video), atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_rope(video_var), loaded_rope(video_var), atol=1e-5, rtol=1e-5)
        assert torch.allclose(
            ref_rope(video, mask_indices=mask_idx),
            loaded_rope(video, mask_indices=mask_idx),
            atol=1e-5,
            rtol=1e-5,
        )

    # Round-trip a RoPE VideoViTEncoder through cleanjepa/v2 save_pretrained / from_pretrained.
    cfg = {
        "encoder": "video_vit",
        "num_frames": 4,
        "img_size": 16,
        "patch_size": 8,
        "tubelet_size": 2,
        "embed_dim": 192,
        "depth": 2,
        "heads": 3,
    }
    bundle_dir = save_pretrained(loaded_rope, tmp_path / "vjepa2_v2", cfg)
    reloaded, bundle = from_pretrained(bundle_dir, return_config=True)
    assert isinstance(reloaded, VideoViTEncoder)
    assert reloaded.pos_embed_type == "rope" and reloaded.pos_embed is None
    assert bundle["config"]["pos_embed_type"] == "rope"
    assert bundle["config"]["norm_eps"] == pytest.approx(1e-6)
    with torch.no_grad():
        assert torch.allclose(ref_rope(video_var), reloaded(video_var), atol=1e-5, rtol=1e-5)

    # Error handling for invalid keys / empty dicts / missing sub-dicts.
    with pytest.raises(ValueError, match="empty"):
        convert_official_vjepa_state_dict({})
    with pytest.raises(KeyError, match="missing_branch"):
        convert_official_vjepa_state_dict(
            {"target_encoder": {"norm.weight": torch.ones(8)}}, which="missing_branch"
        )
    with pytest.raises(ValueError, match="Unrecognized official V-JEPA key"):
        convert_official_vjepa_state_dict({"backbone.cls_token": torch.zeros(1, 1, 8)})
    with pytest.raises(ValueError, match="Unrecognized official V-JEPA block key"):
        convert_official_vjepa_state_dict(
            {"backbone.blocks.0.attn.bogus.weight": torch.zeros(8, 8)}
        )


def test_from_pretrained_official_aliases_mocked_download_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(104)
    # Tiny checkpoints matching each alias's configured head count / grid so tests run fast on CPU.
    ref_vjepa2 = _OfficialVJEPA2RoPEEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=192, depth=1, num_heads=16
    ).eval()
    ref_ijepa = _OfficialIJEPAEncoder(
        img_size=32, patch_size=8, embed_dim=192, depth=1, num_heads=16
    ).eval()
    ref_vjepa1 = _OfficialVJEPAEncoder(
        num_frames=16, img_size=224, patch_size=112, tubelet_size=8, embed_dim=192, depth=1, num_heads=16
    ).eval()

    payloads = {
        PRETRAINED_MODELS["vjepa2-vitl16"]["url"]: {
            "target_encoder": {f"module.backbone.{k}": v for k, v in ref_vjepa2.state_dict().items()}
        },
        PRETRAINED_MODELS["ijepa-vith14-in1k"]["url"]: {
            "target_encoder": {f"module.{k}": v for k, v in ref_ijepa.state_dict().items()}
        },
        PRETRAINED_MODELS["vjepa-vitl16"]["url"]: {
            "target_encoder": {f"module.backbone.{k}": v for k, v in ref_vjepa1.state_dict().items()}
        },
    }
    downloads: list[str] = []

    def fake_download(url: str, dst: str, progress: bool = True) -> None:
        downloads.append(url)
        torch.save(payloads[url], dst)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    cache_dir = tmp_path / "cache"

    # 1. V-JEPA 2 alias: downloads once, loads strict=True RoPE encoder, and caches on second call.
    enc_v2, meta_v2 = from_pretrained("vjepa2-vitl16", cache_dir=cache_dir, return_config=True)
    assert isinstance(enc_v2, VideoViTEncoder) and enc_v2.pos_embed_type == "rope"
    assert enc_v2.pos_embed is None
    assert meta_v2["alias"] == "vjepa2-vitl16" and meta_v2["kind"] == "encoder"
    assert Path(meta_v2["checkpoint_path"]).is_file()
    assert len(downloads) == 1

    enc_v2_cached = from_pretrained("vjepa2-vitl16", cache_dir=cache_dir)
    assert len(downloads) == 1  # Cache hit: no second download!
    vid = torch.randn(1, 3, 4, 16, 16)
    with torch.no_grad():
        assert torch.allclose(ref_vjepa2(vid), enc_v2(vid), atol=1e-5, rtol=1e-5)
        assert torch.equal(enc_v2(vid), enc_v2_cached(vid))

    # 2. I-JEPA alias loads ViTEncoder with exact forward match.
    enc_ij = from_pretrained("ijepa-vith14-in1k", cache_dir=cache_dir)
    assert isinstance(enc_ij, ViTEncoder) and not enc_ij.use_cls_token
    img = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(
            ref_ijepa(img), enc_ij(img, return_tokens="patches"), atol=1e-5, rtol=1e-5
        )

    # 3. V-JEPA 1 alias loads VideoViTEncoder with sincos + uniform_power=True.
    enc_v1 = from_pretrained("vjepa-vitl16", cache_dir=cache_dir)
    assert isinstance(enc_v1, VideoViTEncoder)
    assert enc_v1.pos_embed_type == "sincos" and enc_v1.uniform_power is True
    vid_224 = torch.randn(1, 3, 16, 224, 224)
    with torch.no_grad():
        assert torch.allclose(ref_vjepa1(vid_224), enc_v1(vid_224), atol=1e-5, rtol=1e-5)

    # 4. Unknown bare alias raises FileNotFoundError listing built-in aliases.
    with pytest.raises(FileNotFoundError, match="vjepa2-vitl16"):
        from_pretrained("vjepa2-does-not-exist", cache_dir=cache_dir)


def test_round_trip_encoders_with_register_tokens(tmp_path: Path):
    torch.manual_seed(3)
    model = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=32, depth=1, heads=4, num_register_tokens=2
    ).eval()
    cfg = {"encoder": "vit", "img_size": 16, "patch_size": 8, "embed_dim": 32, "depth": 1, "heads": 4}
    loaded, bundle = from_pretrained(save_pretrained(model, tmp_path / "vit_reg", cfg), return_config=True)
    assert bundle["config"]["num_register_tokens"] == 2
    _assert_state_dicts_equal(model, loaded)
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x, return_tokens="all"), loaded(x, return_tokens="all"))

    video = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=48, depth=1, heads=4,
        pos_embed_type="rope", num_register_tokens=3,
    ).eval()
    vcfg = {
        "encoder": "video_vit", "num_frames": 4, "tubelet_size": 2, "img_size": 16,
        "patch_size": 8, "embed_dim": 48, "depth": 1, "heads": 4,
    }
    vloaded = from_pretrained(save_pretrained(video, tmp_path / "video_reg", vcfg))
    _assert_state_dicts_equal(video, vloaded)
    clip = torch.randn(1, 3, 4, 16, 16)
    with torch.no_grad():
        assert torch.equal(video(clip), vloaded(clip))
