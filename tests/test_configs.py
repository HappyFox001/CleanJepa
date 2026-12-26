"""Tests for typed dataclass configs, YAML/JSON/CLI overrides, and component registries."""

from __future__ import annotations

import dataclasses
import importlib
import re
from pathlib import Path

import pytest
import torch
from torch import nn

from cleanjepa.configs import (
    EncoderConfig,
    ObjectiveConfig,
    PredictorConfig,
    TrainConfig,
    WorldModelConfig,
    apply_overrides,
    config_mismatches,
    from_dict,
    load_config,
    parse_config_cli,
    save_config,
    to_dict,
    typed_section,
)
from cleanjepa.models import (
    ENCODERS,
    PREDICTORS,
    ACPredictor,
    ARPredictor,
    MaskedPredictor,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    build_encoder,
    build_predictor,
    list_encoders,
    list_predictors,
    register_encoder,
    register_predictor,
)
from cleanjepa.regularizers import (
    OBJECTIVES,
    SADL,
    DINOLoss,
    DSReg,
    EMAEncoder,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    build_objective,
    list_objectives,
    register_objective,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_dict_round_trip():
    cfg = TrainConfig(epochs=25, save_dir="runs/custom", resume="runs/custom/epoch_5.pt")
    cfg.encoder.embed_dim = 384
    cfg.encoder.extra = {"rope": True, "registers": 4}
    cfg.masking.target_scale = (0.1, 0.25)
    cfg.optim.betas = (0.9, 0.98)

    raw = to_dict(cfg)
    assert isinstance(raw["masking"]["target_scale"], list)
    rebuilt = from_dict(TrainConfig, raw)
    assert rebuilt == cfg
    assert isinstance(rebuilt.masking.target_scale, tuple)
    assert isinstance(rebuilt.optim.betas, tuple)


def test_config_json_and_yaml_round_trip(tmp_path: Path):
    cfg = TrainConfig(epochs=12, keep_last=3)
    cfg.objective.name = "sigreg"
    cfg.objective.knots = 17
    cfg.system.amp = "bf16"
    cfg.system.compile = True

    for ext in (".json", ".yaml"):
        path = save_config(cfg, tmp_path / f"run{ext}")
        loaded = load_config(TrainConfig, path)
        assert loaded == cfg


def test_starter_yaml_presets_load_and_build():
    # World-model presets (wm_*, hjepa_*) use dedicated world-model schemas and tests.
    preset_paths = sorted(
        p for p in (REPO_ROOT / "configs").glob("*.yaml") if not p.name.startswith(("wm_", "hjepa_"))
    )
    assert len(preset_paths) >= 3

    for path in preset_paths:
        cfg = load_config(TrainConfig, path)
        # Shrink depth/dims only for fast CPU instantiation check while exercising the real preset names.
        cfg.encoder.img_size = 16
        cfg.encoder.patch_size = 8
        cfg.encoder.embed_dim = 16
        cfg.encoder.depth = 1
        cfg.encoder.heads = 2
        cfg.encoder.num_frames = 4
        cfg.encoder.tubelet_size = 2
        enc = build_encoder(cfg.encoder)

        cfg.predictor.embed_dim = 16
        cfg.predictor.pred_dim = 16
        cfg.predictor.depth = 1
        cfg.predictor.heads = 2
        cfg.predictor.num_tokens = 8 if cfg.encoder.name == "video_vit" else 4
        pred = build_predictor(cfg.predictor)
        assert isinstance(pred, nn.Module)

        obj = build_objective(cfg.objective, online_encoder=enc)
        assert isinstance(obj, nn.Module)


def test_config_rejects_unknown_keys(tmp_path: Path):
    with pytest.raises(ValueError, match="optim.lrr"):
        from_dict(TrainConfig, {"optim": {"lrr": 1e-3}})

    with pytest.raises(ValueError, match="bogus_root"):
        from_dict(TrainConfig, {"bogus_root": 1})

    with pytest.raises(ValueError, match="encoder.unknown_knob"):
        apply_overrides(TrainConfig(), ["encoder.unknown_knob=5"])

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"system": {"ampx": "bf16"}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="system.ampx"):
        load_config(TrainConfig, bad_json)


def test_data_options_from_cli_and_yaml(tmp_path: Path):
    from cleanjepa.configs import format_config_help

    cfg = parse_config_cli(TrainConfig, [
        "--data.source", "synthetic",
        "--data.num_samples", "7",
        "--set", "data.num_classes=3",
        "--data.episodes", "1,4",
        "--data.return_labels", "false",
        "--data.label_key", "null",
    ])
    assert (cfg.data.num_samples, cfg.data.num_classes) == (7, 3)
    assert cfg.data.episodes == [1, 4]
    assert cfg.data.return_labels is False
    assert cfg.data.label_key is None
    path = tmp_path / "data.yaml"
    save_config(cfg, path)
    assert load_config(TrainConfig, path) == cfg
    help_text = format_config_help(TrainConfig)
    for key in ("num_samples", "streaming", "shuffle_buffer", "video_key", "sampling"):
        assert f"--data.{key} " in help_text
    with pytest.raises(ValueError, match=r"data\.num_sampels"):
        parse_config_cli(TrainConfig, ["--data.num_sampels", "7"])

    custom = parse_config_cli(TrainConfig, ["--data.source", "custom", "--data.extra.window", "7"])
    assert custom.data.extra == {"window": 7}


def test_parse_config_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    base = save_config(TrainConfig(epochs=50), tmp_path / "base.json")
    cfg = parse_config_cli(
        TrainConfig,
        [
            "--config",
            str(base),
            "--optim.lr",
            "3e-4",
            "--optim.weight-decay=0.02",
            "--system.compile",
            "--masking.target_scale",
            "0.1,0.25",
            "--resume",
            "null",
            "--set",
            "encoder.extra.custom=42",
        ],
    )
    assert cfg.epochs == 50
    assert cfg.optim.lr == pytest.approx(3e-4)
    assert cfg.optim.weight_decay == pytest.approx(0.02)
    assert cfg.system.compile is True
    assert cfg.masking.target_scale == (0.1, 0.25)
    assert cfg.resume is None
    assert cfg.encoder.extra == {"custom": 42}

    cfg_off = parse_config_cli(TrainConfig, ["--config", str(base), "--no-system.compile"])
    assert cfg_off.system.compile is False

    with pytest.raises(SystemExit) as exc_info:
        parse_config_cli(TrainConfig, ["--help"])
    assert exc_info.value.code == 0
    assert "--optim.lr" in capsys.readouterr().out


def test_masking_settings_from_cli(capsys: pytest.CaptureFixture[str]):
    groups = '[{"num_blocks": 2, "spatial_scale": [0.15, 0.2]}]'
    cfg = parse_config_cli(
        TrainConfig,
        ["--masking.groups", groups, "--masking.local_size=96", "--masking.random_crop",
         "--masking.global_scale", "[0.3, 0.9]", "--masking.local_scale", "0.1,0.2"],
    )  # fmt: skip
    assert cfg.masking.groups == [{"num_blocks": 2, "spatial_scale": [0.15, 0.2]}]
    assert cfg.masking.local_size == 96 and cfg.masking.random_crop is True
    assert (cfg.masking.global_scale, cfg.masking.local_scale) == ((0.3, 0.9), (0.1, 0.2))
    assert from_dict(TrainConfig, to_dict(cfg)) == cfg

    with pytest.raises(ValueError, match="masking.global_scal"):
        parse_config_cli(TrainConfig, ["--masking.global_scal", "0.3,0.9"])
    with pytest.raises(ValueError, match="masking.groups"):
        parse_config_cli(TrainConfig, ["--masking.groups", "invalid"])

    with pytest.raises(SystemExit):
        parse_config_cli(TrainConfig, ["--help"])
    help_text = capsys.readouterr().out
    for line in ("local_scale .*0.05, 0.4", "color_jitter .*0.0", "groups .*None"):
        assert re.search(rf"--masking\.{line}", help_text)


def test_objective_settings_from_cli(capsys: pytest.CaptureFixture[str]):
    inner = '{"objective": "vicreg", "std_weight": 2.0}'
    cfg = parse_config_cli(
        TrainConfig,
        ["--objective.proj_dim", "64", "--objective.use_bn=false", "--objective.eps", "1e-5",
         "--objective.output_regularizer", inner, "--set", "objective.teacher_temp=0.07",
         "--optim.wsd_decay_frac", "0.0", "--optim.wsd_cooldown", "--steps_per_epoch", "50"],
    )  # fmt: skip
    assert (cfg.objective.proj_dim, cfg.objective.use_bn, cfg.objective.eps) == (64, False, 1e-5)
    assert cfg.objective.output_regularizer == {"objective": "vicreg", "std_weight": 2.0}
    dotted = ["objective.output_regularizer.objective=vicreg", "objective.output_regularizer.std_weight=2.0"]
    assert apply_overrides(TrainConfig(), dotted).objective.output_regularizer == cfg.objective.output_regularizer
    with pytest.raises(ValueError, match="objective.output_regularizer"):
        parse_config_cli(TrainConfig, ["--objective.output_regularizer", "vicreg"])
    assert cfg.objective.teacher_temp == 0.07
    assert (cfg.optim.wsd_decay_frac, cfg.optim.wsd_cooldown) == (0.0, True)
    assert cfg.steps_per_epoch == 50 and cfg.objective.extra == {}
    assert from_dict(TrainConfig, to_dict(cfg)) == cfg

    with pytest.raises(ValueError, match="objective.teacher_tmp"):
        parse_config_cli(TrainConfig, ["--set", "objective.teacher_tmp=0.07"])

    with pytest.raises(SystemExit):
        parse_config_cli(TrainConfig, ["--help"])
    help_text = capsys.readouterr().out
    for line in ("objective.teacher_temp .*0.04", "objective.eps .*None", "optim.wsd_decay_type .*cosine"):
        assert re.search(rf"--{line}", help_text)


def test_model_settings_from_cli(capsys: pytest.CaptureFixture[str]):
    cfg = parse_config_cli(
        TrainConfig,
        ["--encoder.pos_embed_type", "rope", "--encoder.use_cls_token=false",
         "--predictor.norm_eps", "1e-6", "--predictor.grid_size", "[4, 2, 2]",
         "--system.grad_checkpointing", "--system.dist_strategy", "fsdp2"],
    )  # fmt: skip
    assert (cfg.encoder.pos_embed_type, cfg.encoder.use_cls_token) == ("rope", False)
    assert (cfg.predictor.norm_eps, cfg.predictor.grid_size) == (1e-6, [4, 2, 2])
    assert (cfg.system.grad_checkpointing, cfg.system.dist_strategy) == (True, "fsdp2")
    assert from_dict(TrainConfig, to_dict(cfg)) == cfg
    for text, value in (("8", 8), ("none", None)):
        assert apply_overrides(cfg, [f"predictor.grid_size={text}"]).predictor.grid_size == value

    with pytest.raises(ValueError, match="encoder.pos_embed_typ"):
        parse_config_cli(TrainConfig, ["--encoder.pos_embed_typ", "rope"])

    with pytest.raises(SystemExit):
        parse_config_cli(TrainConfig, ["--help"])
    help_text = capsys.readouterr().out
    for key, default in (
        ("encoder.rope_theta", "10000.0"),
        ("predictor.text_depth", "4"),
        ("system.dist_strategy", "ddp"),
    ):
        assert re.search(rf"--{key} .*{default}", help_text)


def test_config_mismatches():
    saved = to_dict(TrainConfig(epochs=20, save_dir="runs/a"))
    current = TrainConfig(epochs=20, save_dir="runs/b", resume="runs/a/epoch_5.pt")
    current.system.compile = True

    assert config_mismatches(saved, current, ignore={"save_dir", "resume", "system.compile"}) == {}

    current.optim.lr = 5e-4
    diffs = config_mismatches(saved, current, ignore={"save_dir", "resume", "system.compile"})
    assert diffs == {"optim.lr": (1e-3, 5e-4)}


def test_config_mismatches_empty_mapping_with_ignored_keys():
    base = TrainConfig(epochs=20)
    with_extra = apply_overrides(base, ["encoder.extra.own_flag=true"])
    ignore = {"encoder.extra.own_flag"}

    assert config_mismatches(to_dict(base), with_extra, ignore=ignore) == {}
    assert config_mismatches(to_dict(with_extra), base, ignore=ignore) == {}

    changed = apply_overrides(base, ["encoder.extra.own_mode=rope"])
    assert config_mismatches(to_dict(base), changed, ignore=ignore) == {
        "encoder.extra.own_mode": (None, "rope")
    }
    assert config_mismatches({"encoder": {"extra": {}}}, {"encoder": {"extra": None}}) == {
        "encoder.extra": ({}, None)
    }


def test_shared_registry_helpers():
    from cleanjepa.registry import build_registered, register_builder

    registry: dict[str, object] = {}
    register_builder(registry, "widget", "w", lambda cfg: dict(cfg))
    assert build_registered(registry, "widget", "w", {"a": 1}) == {"a": 1}
    with pytest.raises(ValueError, match="widget name must not be empty"):
        register_builder(registry, "widget", "", lambda cfg: cfg)
    with pytest.raises(ValueError, match="already registered"):
        register_builder(registry, "widget", "w", lambda cfg: cfg)
    with pytest.raises(ValueError, match=r"Unknown widget 'missing'; registered widgets are \['w'\]\."):
        build_registered(registry, "widget", "missing", {})
    with pytest.raises(ValueError, match=r": use --widget\."):
        build_registered(registry, "widget", "missing", {}, hint="use --widget")

    register_builder(registry, "widget", "needs-key", lambda cfg: cfg["missing"])
    with pytest.raises(ValueError, match="widget 'needs-key' needs config key 'missing'"):
        build_registered(registry, "widget", "needs-key", {})


def test_encoder_registry_typed_and_legacy(monkeypatch: pytest.MonkeyPatch):
    assert {"vit", "video_vit", "dinov2"}.issubset(set(list_encoders()))

    vit_from_cfg = build_encoder(EncoderConfig(name="vit", img_size=16, patch_size=4, embed_dim=16, depth=1, heads=2))
    assert isinstance(vit_from_cfg, ViTEncoder)

    vit_from_legacy = build_encoder({"encoder": "vit", "img_size": 16, "patch_size": 4, "embed_dim": 16, "enc_depth": 1, "enc_heads": 2})
    assert isinstance(vit_from_legacy, ViTEncoder)

    vid = build_encoder(
        EncoderConfig(name="video_vit", num_frames=4, tubelet_size=2, img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    )
    assert isinstance(vid, VideoViTEncoder)
    assert vid.num_tokens == 8

    monkeypatch.setattr("cleanjepa.models.encoders.ENCODERS", dict(ENCODERS))
    register_encoder("dummy-enc", lambda cfg: nn.Linear(int(cfg["embed_dim"]), int(cfg["embed_dim"])))
    assert isinstance(build_encoder(EncoderConfig(name="dummy-enc", embed_dim=8)), nn.Linear)
    with pytest.raises(ValueError, match="already registered"):
        register_encoder("dummy-enc", lambda cfg: nn.Identity())


def test_predictor_registry(monkeypatch: pytest.MonkeyPatch):
    assert {"masked", "ar", "token", "ac"}.issubset(set(list_predictors()))

    p_masked = build_predictor(PredictorConfig(name="masked", num_tokens=16, embed_dim=16, pred_dim=16, depth=1, heads=2))
    assert isinstance(p_masked, MaskedPredictor)

    p_ar = build_predictor(PredictorConfig(name="ar", history_size=3, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=32))
    assert isinstance(p_ar, ARPredictor)

    p_tok = build_predictor(
        PredictorConfig(name="token", history_size=3, num_tokens=4, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=32, factorized=True)
    )
    assert isinstance(p_tok, TokenPredictor)
    assert p_tok.factorized is True

    p_ac = build_predictor(
        PredictorConfig(name="ac", embed_dim=16, action_dim=4, grid_size=2, state_dim=2, pred_dim=12, depth=1, heads=2)
    )
    assert isinstance(p_ac, ACPredictor)
    assert p_ac.state_dim == 2

    with pytest.raises(ValueError, match="Unknown predictor"):
        build_predictor({"predictor": "nonexistent"})

    monkeypatch.setattr("cleanjepa.models.predictors.PREDICTORS", dict(PREDICTORS))
    register_predictor("dummy-pred", lambda cfg: nn.Identity())
    assert isinstance(build_predictor({"predictor": "dummy-pred"}), nn.Identity)
    with pytest.raises(ValueError, match="already registered"):
        register_predictor("dummy-pred", lambda cfg: nn.Identity())


def test_objective_registry(monkeypatch: pytest.MonkeyPatch):
    assert {"sigreg", "rdmreg", "vicreg", "visreg", "svreg", "dsreg", "sadl", "ema"}.issubset(set(list_objectives()))

    assert isinstance(build_objective(ObjectiveConfig(name="sigreg", num_proj=32)), SIGReg)
    assert isinstance(build_objective(ObjectiveConfig(name="rdmreg", p=2.0, num_proj=32)), RDMReg)
    assert isinstance(build_objective(ObjectiveConfig(name="vicreg", std_weight=10.0)), VICReg)
    assert isinstance(build_objective(ObjectiveConfig(name="dsreg", dim=8)), DSReg)
    visreg = build_objective(ObjectiveConfig(name="visreg", num_proj=64, shape_weight=2.0, eps=0.0))
    assert isinstance(visreg, VISReg)
    assert (visreg.num_proj, visreg.shape_weight, visreg.scale_weight, visreg.eps) == (64, 2.0, 1.0, 0.0)
    assert build_objective({"objective": "visreg"}).num_proj == 2048
    svreg = build_objective(ObjectiveConfig(name="svreg", num_proj=64, correction=0, pool_time=True))
    assert isinstance(svreg, SVReg)
    assert (svreg.num_proj, svreg.correction, svreg.pool_time, svreg.eps, svreg.target_std) == (64, 0, True, 1e-4, 1.0)
    assert build_objective({"objective": "svreg"}).num_proj == 1024
    assert isinstance(build_objective({"objective": "sadl", "output_regularizer": {"objective": "sigreg", "num_proj": 16}}), SADL)

    with pytest.raises(ValueError, match="online_encoder"):
        build_objective(ObjectiveConfig(name="ema"))

    tiny_enc = nn.Linear(4, 4)
    ema = build_objective(ObjectiveConfig(name="ema"), online_encoder=tiny_enc)
    assert isinstance(ema, EMAEncoder)
    assert torch.equal(next(ema.target.parameters()), next(tiny_enc.parameters()))

    monkeypatch.setattr("cleanjepa.regularizers.registry.OBJECTIVES", dict(OBJECTIVES))
    register_objective("dummy-obj", lambda cfg: nn.Identity())
    assert isinstance(build_objective({"objective": "dummy-obj"}), nn.Identity)
    with pytest.raises(ValueError, match="already registered"):
        register_objective("dummy-obj", lambda cfg: nn.Identity())


@pytest.mark.parametrize(
    "build, config, settings",
    [
        (build_encoder, EncoderConfig(name="vit", img_size=16, patch_size=8),
         {"use_cls_token": False, "pos_embed_type": "sincos", "norm_eps": 1e-3,
          "num_register_tokens": 2}),
        (build_encoder, EncoderConfig(name="video_vit", num_frames=4, img_size=16, patch_size=8),
         {"pos_embed_type": "rope", "norm_eps": 1e-3, "num_register_tokens": 2,
          "uniform_power": True, "rope_theta": 500.0, "use_triton_rope": True}),
        (build_predictor, PredictorConfig(name="masked", num_tokens=16),
         {"pos_embed_type": "sincos", "norm_eps": 1e-3, "grid_size": (4, 2, 2),
          "uniform_power": True, "independent_targets": True, "context_reads_target": False}),
        (build_predictor, PredictorConfig(name="ac", action_dim=2, grid_size=2),
         {"rope_layout": "block"}),
        (build_predictor, PredictorConfig(name="cross_modal"),
         {"target_dim": 16, "num_query_tokens": 2}),
    ],
    ids=["vit", "video_vit", "masked", "ac", "cross_modal"],
)  # fmt: skip
def test_typed_model_settings_reach_built_in_models(build, config, settings: dict[str, object]):
    # Without the settings, a config builds what the model's own defaults do.
    small = dataclasses.replace(config, embed_dim=48, depth=1, heads=4)
    if isinstance(small, PredictorConfig):
        small.pred_dim = 24
    untouched = build(small)
    for key, value in settings.items():
        assert getattr(untouched, key) != value
        assert getattr(build(dataclasses.replace(small, **{key: value})), key) == value


def test_unset_model_settings_keep_each_models_default():
    vit = build_encoder(EncoderConfig(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2))
    assert vit.use_cls_token is True and vit.pos_embed_type == "learned"
    small = PredictorConfig(embed_dim=16, pred_dim=16, depth=1, heads=2, action_dim=2, num_tokens=4)
    masked = build_predictor(small)
    assert masked.norm_eps == 1e-5
    assert masked.pos_embed_type == "learned" and masked.uniform_power is False
    cross = build_predictor(dataclasses.replace(small, name="cross_modal"))
    assert {m.eps for m in cross.modules() if isinstance(m, nn.LayerNorm)} == {1e-6}
    assert cross.target_dim == 16
    wide = build_predictor(dataclasses.replace(small, name="ac", grid_size=2, mlp_ratio=2.0))
    assert wide.blocks[0].fc1.out_features == 32
    with pytest.raises(ValueError, match="'ac' needs config key 'grid_size'"):
        build_predictor(dataclasses.replace(small, name="ac"))


def test_model_extra_is_only_for_registered_components(monkeypatch: pytest.MonkeyPatch):
    for name in ("vit", "video_vit", "dinov2"):
        with pytest.raises(ValueError, match=r"encoder\.extra\.norm_ep\b.*norm_eps"):
            build_encoder(EncoderConfig(name=name, extra={"norm_ep": 1e-6}))
    for name in ("masked", "ar", "token", "ac", "cross_modal"):
        with pytest.raises(ValueError, match=r"predictor\.extra\.norm_ep\b.*norm_eps"):
            build_predictor(PredictorConfig(name=name, extra={"norm_ep": 1e-6}))

    # A registered component gets its own keys, also where a typed field has the same name, and
    # reads the same values from a saved config.
    monkeypatch.setitem(ENCODERS, "custom_test_encoder", dict)
    monkeypatch.setitem(PREDICTORS, "custom_test_predictor", dict)
    extra = {"norm_eps": 1e-3, "own": None}
    for build, cfg in (
        (build_encoder, EncoderConfig(name="custom_test_encoder", depth=3, extra=extra)),
        (build_predictor, PredictorConfig(name="custom_test_predictor", depth=3, extra=extra)),
    ):
        for built in (build(cfg), build(to_dict(cfg))):
            assert (built["norm_eps"], built["own"], built["depth"]) == (1e-3, None, 3)


def test_saved_model_sections_in_the_older_layout():
    # Files saved before these settings had typed fields keep them in `extra`.
    vit = {"name": "vit", "heads": 4, "extra": {"heads": 8, "norm_eps": 1e-6, "typo": 1}}
    typed = typed_section(vit, EncoderConfig)
    assert typed == {"name": "vit", "heads": 4, "norm_eps": 1e-6, "extra": {"typo": 1}}
    assert vit["extra"] == {"heads": 8, "norm_eps": 1e-6, "typo": 1}

    # 14 was the default grid of the `ac` predictor. A masked one read `extra.grid_size`.
    for name, grid, extra, expected in (
        ("masked", 14, {}, None),
        ("masked", 14, {"grid_size": [8, 14, 14]}, [8, 14, 14]),
        ("masked", 6, {}, 6),
        ("ac", 14, {}, 14),
    ):
        saved = {"name": name, "grid_size": grid, "extra": extra}
        assert typed_section(saved, PredictorConfig)["grid_size"] == expected
    flat_name = {"predictor": "ac", "grid_size": 14, "extra": {}}
    assert typed_section(flat_name, PredictorConfig)["grid_size"] == 14
    # The builders read such a section too: the typed `heads` wins, and 16 tokens are a 4x4 grid.
    small = {"embed_dim": 16, "depth": 1}
    built = build_encoder({**vit, **small, "img_size": 16, "patch_size": 8})
    assert built.blocks[0].heads == 4 and built.norm_eps == 1e-6
    masked = {"name": "masked", **small, "pred_dim": 16, "heads": 2, "num_tokens": 16}
    built = build_predictor({**masked, "grid_size": 14, "extra": {"pos_embed_type": "sincos"}})
    assert built.pos_embed_type == "sincos" and built.grid_size is None

    today = to_dict(PredictorConfig(name="masked", grid_size=14))
    assert typed_section(today, PredictorConfig) == today


@pytest.mark.parametrize(
    "name, settings",
    [
        ("sigreg", {"use_triton": True}),
        ("rdmreg", {"use_triton": True, "proj_chunk_size": 8}),
        ("vicreg", {"eps": 1e-3, "std_correction": 0}),
        ("visreg", {"eps": 1e-3, "scale_weight": 2.0, "shape_weight": 3.0, "center_weight": 4.0}),
        ("svreg", {"eps": 1e-3, "correction": 0, "pool_time": True}),
        ("dsreg", {"eps": 1e-3, "k": 4, "ridge": 0.1, "anchors": 8, "momentum": 0.5}),
        ("sadl", {"eps": 1e-3, "ridge": 0.1, "snr": 2.0, "demand_alpha": 0.25}),
        ("dino", {"teacher_temp": 0.07, "student_temp": 0.2, "center_momentum": 0.5}),
    ],
)
def test_typed_objective_settings_reach_built_in_objectives(name: str, settings: dict[str, object]):
    # DINO has no default prototype count; a recipe fills `proj_dim`.
    built = build_objective(ObjectiveConfig(name=name, proj_dim=16, **settings))
    assert {k: getattr(built, k) for k in settings} == settings

    # An untouched config trains like the objective's own defaults.
    untouched = build_objective(ObjectiveConfig(name=name, proj_dim=16))
    own = {"dsreg": lambda: DSReg(192), "sadl": lambda: SADL(SIGReg()), "dino": lambda: DINOLoss(16)}
    default = own.get(name, type(built))()
    assert {k: getattr(untouched, k) for k in settings} == {k: getattr(default, k) for k in settings}


def test_sadl_output_regularizer_from_config():
    inner = {"objective": "vicreg", "std_weight": 2.0}
    built = build_objective(ObjectiveConfig(name="sadl", output_regularizer=inner))
    assert isinstance(built.output_regularizer, VICReg)
    assert built.output_regularizer.std_weight == 2.0
    # Without one, SIGReg takes the settings of the same section.
    built = build_objective(ObjectiveConfig(name="sadl", num_proj=16))
    assert isinstance(built.output_regularizer, SIGReg) and built.output_regularizer.num_proj == 16


def test_objective_extra_is_only_for_registered_objectives(monkeypatch: pytest.MonkeyPatch):
    for name in list_objectives():
        cfg = ObjectiveConfig(name=name, proj_dim=16, extra={"teacher_tmp": 0.07})
        with pytest.raises(ValueError, match=r"objective\.extra\.teacher_tmp\b.*teacher_temp"):
            build_objective(cfg, online_encoder=nn.Linear(4, 4))

    # A registered objective gets its own keys, also where a typed field has the same name.
    monkeypatch.setitem(OBJECTIVES, "custom_test_objective", dict)
    built = build_objective(
        ObjectiveConfig(name="custom_test_objective", num_proj=8, extra={"momentum": 0.5, "own": 1})
    )
    assert (built["momentum"], built["own"], built["num_proj"]) == (0.5, 1, 8)


def test_configs_package_does_not_import_torch():
    mod = importlib.import_module("cleanjepa.configs.io")
    assert "torch" not in mod.__dict__


def test_wm_config_round_trip(tmp_path: Path):
    cfg = WorldModelConfig(epochs=3, save_dir="runs/wm")
    cfg.encoder.embed_dim = 64
    cfg.encoder.modules = ["plugin"]
    cfg.objective.name = "rdmreg"
    cfg.objective.weight = 0.5
    cfg.data.path = "toy.h5"
    cfg.intact.enabled = True
    cfg.splitjepa.enabled = True
    cfg.splitjepa.invariant = 16

    raw = to_dict(cfg)
    assert raw["objective"]["weight"] == 0.5
    assert from_dict(WorldModelConfig, raw) == cfg
    for ext in (".json", ".yaml"):
        path = save_config(cfg, tmp_path / f"wm{ext}")
        assert load_config(WorldModelConfig, path) == cfg


def test_wm_yaml_presets():
    paths = sorted((REPO_ROOT / "configs").glob("wm_*.yaml"))
    assert {path.name for path in paths} == {
        "wm_dinowm.yaml", "wm_frozen_eyes.yaml", "wm_lewm.yaml", "wm_lpwm.yaml",
        "wm_splitjepa.yaml", "wm_vicreg.yaml",
    }  # fmt: skip
    cfg = {path.name: load_config(WorldModelConfig, path) for path in paths}
    for preset in cfg.values():
        assert preset.data.path == ""  # The dataset is machine-specific and stays a CLI override.
        assert preset.epochs > 0 and preset.save_dir.startswith("runs/")

    lewm = cfg["wm_lewm.yaml"]
    assert (lewm.model.rep, lewm.model.head, lewm.objective.name) == ("cls", "direct", "sigreg")
    assert lewm.objective.weight == 0.09
    lpwm = cfg["wm_lpwm.yaml"]
    assert (lpwm.objective.name, lpwm.objective.weight, lpwm.objective.rdm_p, lpwm.objective.rdm_mu) == (
        "rdmreg", 0.5, 1.0, 0.0,
    )  # fmt: skip
    dinowm = cfg["wm_dinowm.yaml"]
    assert (dinowm.encoder.name, dinowm.encoder.embed_dim, dinowm.model.rep) == ("dinov2", 384, "patches")
    assert dinowm.model.pool == 1 and dinowm.model.no_projector
    assert (dinowm.objective.name, dinowm.objective.weight) == ("none", 0.0)
    vicreg = cfg["wm_vicreg.yaml"]
    assert (vicreg.objective.name, vicreg.objective.weight) == ("vicreg", 0.09)
    assert vicreg.objective.vicreg_std_correction == 1
    splitjepa = cfg["wm_splitjepa.yaml"]
    assert (splitjepa.objective.name, splitjepa.objective.weight) == ("vicreg", 0.04)
    assert splitjepa.splitjepa.enabled and splitjepa.splitjepa.invariant is None
    frozen = cfg["wm_frozen_eyes.yaml"]
    assert frozen.encoder.name == "dinov2" and frozen.model.state_dim == 192
    assert frozen.model.frozen_eyes and frozen.model.frozen_readout == "grid"
    assert frozen.model.frozen_grid == 2 and frozen.model.predictor_head == "linear"
    assert frozen.model.rollout_steps == 5


def test_wm_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="model.bogus"):
        from_dict(WorldModelConfig, {"model": {"bogus": 1}})
    with pytest.raises(ValueError, match="bogus_root"):
        from_dict(WorldModelConfig, {"bogus_root": 1})


def test_set_values_is_typed_and_does_not_mutate(tmp_path: Path):
    from cleanjepa.configs import load_config_mapping, set_values

    cfg = WorldModelConfig()
    updated = set_values(cfg, {"model.no_projector": True, "objective.weight": 0.25})
    assert updated.model.no_projector and updated.objective.weight == 0.25
    assert not cfg.model.no_projector and cfg.objective.weight is None

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_config_mapping(empty) == {}
    invalid = tmp_path / "list.yaml"
    invalid.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_config_mapping(invalid)


def test_splitjepa_validates_split_invariant_against_state_dim():
    from cleanjepa.configs import parse_wm_args

    # When state_dim < embed_dim, split_invariant must default to and validate against state_dim.
    args = parse_wm_args(
        ["--data", "x.h5", "--splitjepa", "--embed-dim", "32", "--state-dim", "16"]
    )
    assert args.state_dim == 16 and args.split_invariant == 8
    with pytest.raises(SystemExit):
        parse_wm_args(
            ["--data", "x.h5", "--splitjepa", "--embed-dim", "32", "--state-dim", "16", "--split-invariant", "16"]
        )
