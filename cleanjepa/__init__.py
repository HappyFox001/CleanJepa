"""CleanJepa: minimal, composable PyTorch implementations of JEPA and latent world models."""

from __future__ import annotations

# Acceleration
from cleanjepa.accel import (
    enable_determinism,
    enable_fast_math,
    gpu_normalize_pixels,
    make_adamw,
    maybe_compile,
    pick_device,
    synchronize,
)

# Checkpoints
from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    export_world_model,
    export_world_model_safetensors,
    load_world_model,
)

# Configs
from cleanjepa.configs import (
    DataConfig,
    EncoderConfig,
    MaskingConfig,
    ObjectiveConfig,
    OptimConfig,
    PredictorConfig,
    SystemConfig,
    TrainConfig,
    apply_overrides,
    config_mismatches,
    from_dict,
    load_config,
    parse_config_cli,
    save_config,
    to_dict,
)

# Data
from cleanjepa.data import HDF5TrajectoryDataset, resolve_data, split_episodes

# Disentanglement
from cleanjepa.disentangle import (
    block_recovery,
    fit_block_rotation,
    fit_rotation,
    l1_criterion,
    latent_mcc,
    linear_r2,
    local_jacobians,
    whiten,
)

# Distributed training
from cleanjepa.distributed import all_gather_with_grad, cleanup_distributed, init_distributed

# Evaluation
from cleanjepa.evaluation import (
    effective_rank,
    latent_diagnostics,
    rollout_mse,
)

# Hub & pretrained weights
from cleanjepa.hub import (
    HUB_FORMAT,
    convert_official_ijepa_state_dict,
    from_pretrained,
    load_official_ijepa_encoder,
    save_pretrained,
)

# Masking
from cleanjepa.masking import (
    MultiBlock2DMasker,
    MultiBlock3DMasker,
    MultiViewGenerator,
    build_masker,
    list_maskers,
    register_masker,
)

# Models
from cleanjepa.models import (
    ACPredictor,
    ActionEmbedder,
    ARPredictor,
    FrozenDINOv2Encoder,
    IntentActionActor,
    JEPAWorldModel,
    LeWAM,
    MLPProjector,
    SplitProjector,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_encoder,
    build_predictor,
    import_encoder_modules,
    list_encoders,
    list_predictors,
    register_encoder,
    register_predictor,
)

# Planners
from cleanjepa.planners import (
    CEMSolver,
    DirectPlanner,
    GradientPlanner,
    LeWAMPlanner,
    MPCPolicy,
    MPPISolver,
    build_planner,
)

# Probes
from cleanjepa.probes import (
    extract_features,
    knn_evaluate,
    linear_probe_evaluate,
)

# Provenance
from cleanjepa.provenance import file_fingerprint, run_metadata

# Regularizers
from cleanjepa.regularizers import (
    SADL,
    DSReg,
    EMAEncoder,
    RDMReg,
    SIGReg,
    VICReg,
    build_objective,
    list_objectives,
    register_objective,
)

# Result files
from cleanjepa.results import load_results, make_result, summarize, write_result

# Utilities
from cleanjepa.utils import eval_mode

# Worlds
from cleanjepa.worlds import Grid9World

__version__ = "0.4.0"

__all__ = [
    # Acceleration
    "enable_determinism",
    "enable_fast_math",
    "gpu_normalize_pixels",
    "make_adamw",
    "maybe_compile",
    "pick_device",
    "synchronize",
    # Checkpoints
    "CHECKPOINT_FORMAT",
    "build_world_model",
    "export_world_model",
    "export_world_model_safetensors",
    "load_world_model",
    # Configs
    "DataConfig",
    "EncoderConfig",
    "MaskingConfig",
    "ObjectiveConfig",
    "OptimConfig",
    "PredictorConfig",
    "SystemConfig",
    "TrainConfig",
    "apply_overrides",
    "config_mismatches",
    "from_dict",
    "load_config",
    "parse_config_cli",
    "save_config",
    "to_dict",
    # Data
    "HDF5TrajectoryDataset",
    "resolve_data",
    "split_episodes",
    # Disentanglement
    "block_recovery",
    "fit_block_rotation",
    "fit_rotation",
    "l1_criterion",
    "latent_mcc",
    "linear_r2",
    "local_jacobians",
    "whiten",
    # Distributed training
    "all_gather_with_grad",
    "cleanup_distributed",
    "init_distributed",
    # Evaluation
    "effective_rank",
    "latent_diagnostics",
    "rollout_mse",
    # Hub & pretrained weights
    "HUB_FORMAT",
    "convert_official_ijepa_state_dict",
    "from_pretrained",
    "load_official_ijepa_encoder",
    "save_pretrained",
    # Masking
    "MultiBlock2DMasker",
    "MultiBlock3DMasker",
    "MultiViewGenerator",
    "build_masker",
    "list_maskers",
    "register_masker",
    # Models
    "ACPredictor",
    "ActionEmbedder",
    "ARPredictor",
    "FrozenDINOv2Encoder",
    "IntentActionActor",
    "JEPAWorldModel",
    "LeWAM",
    "MLPProjector",
    "SplitProjector",
    "TokenPredictor",
    "VideoViTEncoder",
    "ViTEncoder",
    "VJEPA2ACWorldModel",
    "build_encoder",
    "build_predictor",
    "import_encoder_modules",
    "list_encoders",
    "list_predictors",
    "register_encoder",
    "register_predictor",
    # Planners
    "CEMSolver",
    "DirectPlanner",
    "GradientPlanner",
    "LeWAMPlanner",
    "MPCPolicy",
    "MPPISolver",
    "build_planner",
    # Probes
    "extract_features",
    "knn_evaluate",
    "linear_probe_evaluate",
    # Provenance
    "file_fingerprint",
    "run_metadata",
    # Regularizers
    "DSReg",
    "EMAEncoder",
    "RDMReg",
    "SADL",
    "SIGReg",
    "VICReg",
    "build_objective",
    "list_objectives",
    "register_objective",
    # Result files
    "load_results",
    "make_result",
    "summarize",
    "write_result",
    # Utilities
    "eval_mode",
    # Worlds
    "Grid9World",
]
