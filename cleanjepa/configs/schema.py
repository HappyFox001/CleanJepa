"""Typed dataclass configuration schemas for CleanJepa recipes.

Configs are flat, explicit dataclasses (no multi-level inheritance) that round-trip cleanly
through YAML/JSON presets, CLI overrides, and training checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EncoderConfig:
    """Configuration for a modality encoder registered in `cleanjepa.models.ENCODERS`.

    Built-in encoders read the typed fields. `extra` holds the settings of an encoder added with
    `register_encoder`, and `build_encoder` rejects it for a built-in one.
    """

    name: str = "vit"
    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 192
    depth: int = 12
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    in_chans: int = 3
    num_frames: int = 16
    tubelet_size: int = 2
    dinov2_model: str = "dinov2_vits14"
    # vit, video_vit
    pos_embed_type: str = "learned"
    norm_eps: float = 1e-5
    num_register_tokens: int = 0
    use_cls_token: bool | None = None  # vit (None = chosen by the image recipe, else True)
    # video_vit
    uniform_power: bool = False
    rope_theta: float = 10000.0
    use_triton_rope: bool = False
    modules: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictorConfig:
    """Configuration for a latent predictor registered in `cleanjepa.models.PREDICTORS`.

    Built-in predictors read the typed fields. `extra` holds the settings of a predictor added with
    `register_predictor`, and `build_predictor` rejects it for a built-in one.
    """

    name: str = "masked"
    embed_dim: int = 192
    pred_dim: int = 192
    depth: int = 4
    heads: int = 3
    num_tokens: int = 196
    num_mask_tokens: int = 1
    zero_init_mask_tokens: bool = False
    history_size: int = 3
    action_dim: int = 0
    state_dim: int = 0
    grid_size: int | list[int] | None = None  # masked (None = square), ac: G, [H, W], or [T, H, W]
    factorized: bool = False
    mlp_dim: int = 2048
    dim_head: int = 64
    dropout: float = 0.1
    norm_eps: float | None = None  # masked, cross_modal (None = the predictor's default)
    # masked: the video recipe replaces None with the encoder's sincos settings, else it is off.
    pos_embed_type: str | None = None
    uniform_power: bool | None = None
    independent_targets: bool = False
    context_reads_target: bool = True
    mlp_ratio: float = 4.0  # ac, cross_modal
    rope_layout: str = "interleaved"  # ac
    # cross_modal (target_dim None = the context width)
    target_dim: int | None = None
    num_query_tokens: int = 1
    # Text encoder and shared latent of the multimodal recipe (None = chosen from the model sizes).
    latent_dim: int | None = None
    text_embed_dim: int | None = None
    text_vocab_size: int = 8192
    text_max_seq_len: int = 32
    text_depth: int = 4
    text_heads: int = 4
    text_pad_token_id: int = 0
    bidirectional: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MaskingConfig:
    """Configuration for masking or multi-view generation in representation JEPA.

    Built-in maskers read the typed fields. `extra` holds the settings of a masker added with
    `register_masker`, and `build_masker` rejects it for a built-in one.
    """

    name: str = "multiblock_2d"
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.15, 0.2)
    context_scale: tuple[float, float] = (0.85, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    min_keep: int = 10
    num_global_views: int = 2
    num_local_views: int = 6
    # Multi-block: constant mask lengths (None = variable, or chosen by the recipe under compile).
    fixed_context_len: int | None = None
    fixed_target_len: int | None = None
    context_aspect_ratio: tuple[float, float] = (1.0, 1.0)  # multiblock_2d
    # multiblock_3d: `groups` lists one mapping per mask group and replaces the block settings.
    temporal_scale: tuple[float, float] = (1.0, 1.0)
    groups: list[dict[str, Any]] | None = None
    random_crop: bool = False  # Crop and flip training clips before masking (video recipe).
    # multiview
    local_size: int | None = None  # None = the global view size.
    global_scale: tuple[float, float] = (0.4, 1.0)
    local_scale: tuple[float, float] = (0.05, 0.4)
    hflip_prob: float = 0.5
    color_jitter: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectiveConfig:
    """Configuration for a target or anti-collapse objective in `cleanjepa.regularizers.OBJECTIVES`.

    Built-in objectives read the typed fields. `extra` holds the settings of an objective added with
    `register_objective`, and `build_objective` rejects it for a built-in one.
    """

    name: str = "ema"
    weight: float = 1.0
    ema_start: float = 0.996
    ema_end: float = 1.0
    num_proj: int = 1024
    knots: int | None = None
    token_mode: str = "framemean"
    quadrature: str = "trapezoid"
    p: float = 1.0
    mu: float = 0.0
    sigma: float | None = None
    std_weight: float = 25.0
    cov_weight: float = 1.0
    target_std: float = 1.0
    dim: int = 192
    # Projector of the image and video recipes (None = chosen from the model sizes and objective).
    use_projector: bool = True
    proj_dim: int | None = None
    proj_hidden_dim: int | None = None
    use_bn: bool | None = None
    cosine_out: bool | None = None
    use_triton: bool = False  # sigreg, rdmreg
    proj_chunk_size: int | None = None  # rdmreg
    eps: float | None = None  # vicreg, visreg, svreg, dsreg, sadl (None = the objective's default)
    std_correction: int = 1  # vicreg
    # visreg
    scale_weight: float = 1.0
    shape_weight: float = 1.0
    center_weight: float = 1.0
    # svreg
    correction: int = 1
    pool_time: bool = False
    # dsreg (`ridge` also in sadl)
    k: int = 32
    ridge: float = 1e-3
    anchors: int = 256
    momentum: float = 0.99
    # sadl: `output_regularizer` is an objective mapping (empty = sigreg with this section's settings).
    snr: float = 9.0
    demand_alpha: float = 0.5
    output_regularizer: dict[str, Any] = field(default_factory=dict)
    # dino
    teacher_temp: float = 0.04
    student_temp: float = 0.1
    center_momentum: float = 0.9
    # Global vision-text alignment of the multimodal recipe (weight 0 = off).
    align_weight: float = 0.0
    align_temp: float = 0.07
    align_learnable_temp: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimConfig:
    """Optimizer and learning-rate / weight-decay schedule configuration."""

    optimizer: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.04
    weight_decay_end: float = 0.4
    warmup_epochs: int = 10
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    schedule: str = "cosine"
    # schedule="wsd": the final decay, and whether this run resumes a plateau to start it.
    wsd_decay_frac: float = 0.2
    wsd_decay_type: str = "cosine"
    wsd_cooldown: bool = False


@dataclass
class DataConfig:
    """Dataset source and loader configuration.

    Synthetic counts default to the selected modality's values. An empty label
    key selects the source default ("cls" for WebDataset, "label" otherwise),
    while null disables label lookup. Only custom loaders may consume extra.
    """

    source: str = "hdf5"
    path: str = ""
    batch_size: int = 64
    num_workers: int = 4
    frameskip: int = 1
    split: str = "train"
    extra: dict[str, Any] = field(default_factory=dict)

    # Synthetic datasets
    num_samples: int | None = None
    num_classes: int | None = None
    seed: int = 0

    # Columns and media paths
    image_key: str | None = None
    label_key: str | None = ""
    text_key: str = "text"
    video_key: str = "video"
    image_root: str | None = None
    video_root: str | None = None
    return_labels: bool = True

    # Hugging Face and WebDataset
    name: str | None = None
    streaming: bool = False
    urls: list[str] | None = None
    shuffle_buffer: int = 0
    resampled: bool = False

    # Video decoding and sampling
    backend: str = "auto"
    sampling: str = "uniform"
    episodes: list[int] | None = None


@dataclass
class SystemConfig:
    """Hardware, precision, compilation, distribution, and seeding configuration."""

    amp: str = "none"
    fp8_recipe: str = "tensorwise"
    compile: bool = False
    grad_checkpointing: bool = False
    grad_checkpointing_every_n: int = 1
    dist_strategy: str = "ddp"  # ddp or fsdp2, under torchrun
    seed: int = 0
    device: str = "auto"


@dataclass
class TrainConfig:
    """Top-level configuration composing orthogonal JEPA training components."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    epochs: int = 100
    steps_per_epoch: int = 1000  # Streaming datasets only; others use their own length.
    save_dir: str = "runs/default"
    resume: str | None = None
    log_every: int = 50
    eval_every: int = 1
    keep_last: int = 0
    log_diagnostics: bool = False  # Profile logged image/video steps on the main rank.


@dataclass
class WMEncoderConfig:
    """Encoder choices of a world-model run (`recipes/train_wm.py`)."""

    name: str = "vit"
    img_size: int = 224
    patch_size: int = 14
    embed_dim: int = 192
    depth: int = 12
    heads: int = 3
    dinov2_model: str = "dinov2_vits14"
    modules: list[str] = field(default_factory=list)


@dataclass
class WMPredictorConfig:
    """Action-conditioned predictor choices of a world-model run."""

    depth: int = 6
    heads: int = 16
    factorized: bool = False


@dataclass
class WMModelConfig:
    """Representation, pooling, and prediction-head choices of a world-model run."""

    rep: str = "cls"
    state_dim: int | None = None  # Compact state width; None = encoder embed_dim.
    pool: int = 2
    head: str = "direct"
    projector_act: str = "gelu"
    no_projector: bool = False
    frozen_eyes: bool = False
    frozen_readout: str = "grid"
    frozen_grid: int = 2
    frozen_adapter: str = "mlp"
    frozen_adapter_hidden: int = 2048
    frozen_cache_dir: str = ""
    predictor_head: str = "mlp"
    rollout_steps: int = 0
    rollout_weight: float = 1.0


@dataclass
class WMObjectiveConfig:
    """Anti-collapse regularizer of a world-model run and its per-regularizer settings."""

    name: str = "sigreg"
    weight: float | None = None
    sigreg_token_mode: str = "framemean"
    sigreg_quadrature: str = "trapezoid"
    rdm_p: float = 1.0
    rdm_mu: float = 0.0
    vicreg_std_correction: int = 1


@dataclass
class WMOptimConfig:
    """Optimizer settings of a world-model run (`warmup_cosine` is computed from the step count)."""

    lr: float = 5e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0


@dataclass
class WMDataConfig:
    """HDF5 trajectory source and window/validation settings of a world-model run."""

    path: str = ""
    batch_size: int = 128
    num_workers: int = 4
    frameskip: int = 5
    history_size: int = 3
    val_fraction: float = 0.1
    val_split_seed: int = 0
    val_group_key: str = ""
    val_batches: int = 20


@dataclass
class WMSystemConfig:
    """Precision, compilation, seeding, and determinism of a world-model run."""

    amp: str = "none"
    compile: str = "none"
    seed: int = 3072
    deterministic: bool = False


@dataclass
class IntactConfig:
    """INTACT intent-to-action actor trained next to the world model."""

    enabled: bool = False
    local_weight: float = 0.1
    goal_weight: float = 0.05
    mode: str = "goal_displacement"
    hidden: int = 1024
    depth: int = 3


@dataclass
class DSRegConfig:
    """DSReg rotation head trained on detached embeddings, plus its final post-hoc refit."""

    enabled: bool = False
    lr: float = 1e-2
    k: int = 32
    ridge: float = 1e-3
    anchors: int = 256
    obs_size: int = 16
    momentum: float = 0.99
    refit: int = 512
    refit_steps: int = 1000
    refit_restarts: int = 4


@dataclass
class SplitJEPAConfig:
    """SplitJEPA invariant/variant heads and the stored label that mines matched pairs."""

    enabled: bool = False
    invariant: int | None = None  # None = half of the embedding dimension.
    inv_weight: float = 1.0
    pair_key: str = "pos"
    pair_axis: int = 0
    pair_bins: int = 0


@dataclass
class PlayWMConfig:
    """PlayWM steps-to-goal critic (GCIVL) and action proposer (AWR) on detached latents."""

    enabled: bool = False
    gamma: float = 0.99
    tau: float = 0.5
    ema: float = 0.005
    beta: float = 10.0
    hidden: int = 512
    depth: int = 3
    lr: float = 3e-4


@dataclass
class WorldModelConfig:
    """Top-level configuration of `recipes/train_wm.py`.

    Separate from `TrainConfig`: a world model is action-conditioned and has no masking or EMA
    target sections. The flat legacy flag dict (the `cleanjepa.wm/v1` checkpoint `args`) is derived
    from these sections by the recipe, so a YAML config and the equivalent flags train the same
    model.
    """

    encoder: WMEncoderConfig = field(default_factory=WMEncoderConfig)
    predictor: WMPredictorConfig = field(default_factory=WMPredictorConfig)
    model: WMModelConfig = field(default_factory=WMModelConfig)
    objective: WMObjectiveConfig = field(default_factory=WMObjectiveConfig)
    optim: WMOptimConfig = field(default_factory=WMOptimConfig)
    data: WMDataConfig = field(default_factory=WMDataConfig)
    system: WMSystemConfig = field(default_factory=WMSystemConfig)
    intact: IntactConfig = field(default_factory=IntactConfig)
    dsreg: DSRegConfig = field(default_factory=DSRegConfig)
    splitjepa: SplitJEPAConfig = field(default_factory=SplitJEPAConfig)
    playwm: PlayWMConfig = field(default_factory=PlayWMConfig)
    sadl_weight: float = 0.0
    epochs: int = 10
    save_dir: str | None = None
    resume: str | None = None
    log_every: int = 50
    keep_last: int = 0
    wandb: bool = False
    wandb_project: str = "cleanjepa"
    run_name: str | None = None
