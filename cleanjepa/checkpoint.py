"""Rebuild world models (LeWM, DINO-WM, LpWM, token world models, INTACT, LeWAM, PlayWM) from
training checkpoints.

A `recipes/train_wm.py` or `recipes/train_lewam.py` checkpoint is a dict saved with `torch.save`:

    {"format": "cleanjepa.wm/v1", "model": state_dict, "args": {flag: value},
     "action_stats": {"mean": (A_raw,), "std": (A_raw,)} or None, "data_fingerprint": ...,
     "provenance": ..., "args_resolved": True, "pixel_norm": "imagenet", "epoch": ...,
     "global_step": ..., optimizer state}

`args["arch"]` names the model: "jepa" (`JEPAWorldModel`, train_wm.py), "lewam" (`LeWAM`,
train_lewam.py) or "playwm" (`PlayWM`, train_playwm.py; its action dim is the width of
`action_set`). Checkpoints written before the key existed are "jepa".

Checkpoints written before the format version existed have no "format" key and load as v1. A
checkpoint from a newer, unknown format is refused instead of being misread.

Settings that change computation without changing parameter shapes cannot be recovered from the
weights, so a missing setting falls back to the behavior of the code that wrote the checkpoint:
SiLU projector activation, joint (not factorized) predictor attention, and a projector. Synthetic
runs saved before `args_resolved` existed stored the unresolved image-size defaults (224, 14) but
trained at (56, 7).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch

from cleanjepa.models import (
    IntentActionActor,
    JEPAWorldModel,
    LeWAM,
    PlayWM,
    ViTEncoder,
    build_encoder,
)
from cleanjepa.regularizers import DSReg

CHECKPOINT_FORMAT = "cleanjepa.wm/v1"
_KNOWN_FORMATS = {CHECKPOINT_FORMAT}
# The state_dict key whose input width is the action dimension, per architecture.
_ACTION_KEY = {"jepa": "action_encoder.net.0.weight", "lewam": "action_proj.weight", "playwm": "action_set"}
# Arguments build_world_model indexes, per architecture.
_REQUIRED_ARGS = {
    "jepa": ("embed_dim", "history_size", "rep", "head", "pred_depth", "pred_heads"),
    "lewam": (
        "embed_dim", "enc_depth", "enc_heads", "frameskip", "z_dim", "proj_hidden", "d_model", "n_heads", "depth",
        "dropout", "n_flow_steps", "num_actions_pred", "num_states_pred", "history_size", "goal_type",
        "action_head", "state_head", "flow_alpha_act", "flow_alpha_state",
    ),
    "playwm": (
        "n_actions", "enc_channels", "enc_blocks", "phi_dim", "wm_channels", "wm_blocks", "critic_channels",
        "critic_hidden", "critic_pool", "gamma", "prop_hidden", "prop_layers", "frameskip",
    ),
}  # fmt: skip


def arch_of(cfg: Mapping[str, object]) -> str:
    """The architecture a checkpoint's args describe; checkpoints from before `arch` existed are "jepa"."""
    arch = str(cfg.get("arch", "jepa"))
    if arch not in _ACTION_KEY:
        raise ValueError(f"Unknown arch={arch!r}; this version of CleanJepa builds {sorted(_ACTION_KEY)}.")
    return arch


def check_format(payload: dict) -> None:
    """Raise ValueError if `payload` declares a checkpoint format this version cannot read.

    A payload without a "format" key predates versioning and is read as `cleanjepa.wm/v1`.
    """
    fmt = payload.get("format", CHECKPOINT_FORMAT)
    if fmt not in _KNOWN_FORMATS:
        raise ValueError(
            f"Unsupported checkpoint format {fmt!r}; this version of CleanJepa reads {sorted(_KNOWN_FORMATS)}. "
            "Upgrade CleanJepa to load it."
        )


def build_world_model(
    cfg: dict, action_dim: int, device: torch.device | str = "cpu"
) -> JEPAWorldModel | LeWAM:
    """Build an untrained world model with the architecture that a training config describes.

    Args:
        cfg: Training arguments (`payload["args"]`), with resolved `img_size` and `patch_size`.
        action_dim: For "jepa", the model action dimension (raw action dim times frameskip); for
            "lewam", the raw action dimension of one environment step.
        device: Device for the parameters.

    Returns:
        JEPAWorldModel or LeWAM (per `cfg["arch"]`) in train mode.
    """
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if arch_of(cfg) == "playwm":
        keys = ("enc_blocks", "phi_dim", "wm_channels", "wm_blocks", "critic_channels", "critic_hidden",
                "critic_pool", "gamma", "prop_hidden", "prop_layers")  # fmt: skip
        return PlayWM(
            action_dim, cfg["n_actions"], img_size=img_size, enc_channels=tuple(cfg["enc_channels"]),
            **{k: cfg[k] for k in keys},
        ).to(device)  # fmt: skip
    if arch_of(cfg) == "lewam":
        encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, embed_dim=cfg["embed_dim"], depth=cfg["enc_depth"],
            heads=cfg["enc_heads"],
        )  # fmt: skip
        return LeWAM(
            encoder, action_dim, frameskip=cfg["frameskip"], z_dim=cfg["z_dim"], proj_hidden=cfg["proj_hidden"],
            d_model=cfg["d_model"], n_heads=cfg["n_heads"], depth=cfg["depth"], dropout=cfg["dropout"],
            n_flow_steps=cfg["n_flow_steps"], num_actions_pred=cfg["num_actions_pred"],
            num_states_pred=cfg["num_states_pred"], history_len=cfg["history_size"], goal_type=cfg["goal_type"],
            action_head=cfg["action_head"], state_head=cfg["state_head"], flow_alpha_act=cfg["flow_alpha_act"],
            flow_alpha_state=cfg["flow_alpha_state"],
        ).to(device)  # fmt: skip
    encoder = build_encoder({**cfg, "img_size": img_size, "patch_size": patch_size})
    intent_actor = None
    if cfg.get("intact", False):  # Checkpoints from before INTACT have no actor.
        intent_actor = IntentActionActor(
            cfg["embed_dim"], cfg["embed_dim"], action_dim, hidden_dim=cfg["intact_hidden"], depth=cfg["intact_depth"]
        )
    dsreg_head = None
    if cfg.get("dsreg", False):  # Checkpoints from before DSReg training have no head.
        dsreg_head = DSReg(
            cfg["embed_dim"], k=cfg["dsreg_k"], ridge=cfg["dsreg_ridge"], anchors=cfg["dsreg_anchors"],
            momentum=cfg["dsreg_momentum"],
        )  # fmt: skip
    return JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=cfg["embed_dim"],
        history_size=cfg["history_size"],
        representation=cfg["rep"],
        pool=cfg.get("pool", 2),
        head_mode=cfg["head"],
        relu_out=(cfg.get("reg") == "rdmreg"),
        predictor_depth=cfg["pred_depth"],
        predictor_heads=cfg["pred_heads"],
        # Joint and factorized predictors share identical state_dict keys and shapes, so a mismatch
        # here would load without error but run the wrong attention topology.
        factorized_predictor=cfg.get("factorized", False),
        use_projector=not cfg.get("no_projector", False),
        # Checkpoints from before this flag used SiLU; activations have no parameters to detect it.
        projector_act=cfg.get("projector_act", "silu"),
        intent_actor=intent_actor,
        dsreg_head=dsreg_head,
        # Checkpoints from before SplitJEPA training have one projector.
        split_invariant=cfg.get("split_invariant", 0),
    ).to(device)


def resolve_config(payload: dict) -> dict:
    """Training arguments of a checkpoint, with the image sizes the run actually used."""
    cfg = dict(payload["args"])
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if cfg.get("synthetic") and not payload.get("args_resolved", False):
        # Older synthetic runs replaced these two default values without recording it.
        img_size = 56 if img_size == 224 else img_size
        patch_size = 7 if patch_size == 14 else patch_size
    cfg["img_size"], cfg["patch_size"] = img_size, patch_size
    return cfg


def load_world_model(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[JEPAWorldModel | LeWAM, dict, dict[str, torch.Tensor] | None]:
    """Rebuild a trained model from a `recipes/train_wm.py` or `recipes/train_lewam.py` checkpoint.

    Args:
        path: Checkpoint file.
        device: Device for the model and the loaded tensors.

    Returns:
        (model in eval mode, training args with resolved image sizes, action_stats). `action_stats`
        holds the `mean` and `std` (A_raw,) used to normalize training actions, or None for runs of the removed --synthetic flag
        runs and older checkpoints.
    """
    payload = torch.load(path, map_location=device)
    check_format(payload)
    cfg = resolve_config(payload)
    # The action encoder's first layer maps (A,) actions, so its input width is the action dim.
    action_dim = int(payload["model"][_ACTION_KEY[arch_of(cfg)]].shape[1])
    model = build_world_model(cfg, action_dim, device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg, payload.get("action_stats")


def save_world_model(
    path: str | Path,
    model: torch.nn.Module,
    args: Mapping[str, object],
    action_stats: Mapping[str, torch.Tensor] | None = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    global_step: int = 0,
    provenance: dict[str, object] | None = None,
    data_fingerprint: dict[str, object] | None = None,
    pixel_norm: str = "imagenet",
    extra: Mapping[str, object] | None = None,
) -> None:
    """Write a `cleanjepa.wm/v1` checkpoint that `load_world_model` can rebuild.

    `img_size`/`patch_size` are copied from the model's encoder (both `ViTEncoder` and
    `FrozenDINOv2Encoder` expose them), so the saved config records the sizes the run actually
    trained at even when `args` still holds unresolved defaults; `args_resolved` is set so
    `resolve_config` keeps them. The write is atomic (sibling temp file plus `os.replace`), so an
    interrupted save cannot truncate a previous `epoch_*.pt` resume point. Parameter names of
    `torch.compile`d submodules lose their `_orig_mod.` prefix, so the checkpoint loads into an
    uncompiled model. `extra` adds recipe state to the payload (e.g. `scheduler`, `scaler`,
    `steps_per_epoch`) and may not replace the keys above.

    Raises:
        ValueError: `args` lacks a key `build_world_model` indexes, or the state_dict has no
            `action_encoder.net.0.weight` ("lewam": `action_proj.weight`), where `load_world_model`
            reads the action dim from.
    """
    cfg = dict(args)
    encoder = getattr(model, "encoder", None)
    if hasattr(encoder, "img_size"):
        cfg["img_size"] = encoder.img_size
    if hasattr(encoder, "patch_size"):
        cfg["patch_size"] = encoder.patch_size
    arch = arch_of(cfg)
    required = _REQUIRED_ARGS[arch]
    if arch == "jepa" and cfg.get("encoder", "vit") == "vit":
        required += ("enc_depth", "enc_heads")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"args is missing the keys build_world_model indexes: {missing}.")
    # torch.compile wraps a submodule as `<name>._orig_mod`; load_world_model builds plain modules.
    state = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in model.state_dict().items()}
    if _ACTION_KEY[arch] not in state:
        raise ValueError(
            f"model state_dict has no {_ACTION_KEY[arch]!r}; load_world_model reads the action dimension from that key."
        )
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model": state,
        "args": cfg,
        "action_stats": action_stats,
        "data_fingerprint": data_fingerprint,
        "provenance": provenance,
        "args_resolved": True,
        "pixel_norm": pixel_norm,
        "epoch": epoch,
        "global_step": global_step,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    clash = sorted(set(extra or {}) & set(payload))
    if clash:
        raise ValueError(f"extra may not replace checkpoint keys {clash}.")
    payload.update(extra or {})
    _atomic_save(payload, Path(path))


# Everything load_world_model and the result provenance need; optimizer, scheduler, and scaler
# state exist only to resume training.
_INFERENCE_KEYS = (
    "format", "model", "args", "action_stats", "data_fingerprint", "provenance", "args_resolved",
    "pixel_norm", "epoch", "global_step",
)  # fmt: skip


def export_world_model(src: str | Path, dst: str | Path) -> None:
    """Write an inference-only copy of a `cleanjepa.wm/v1` checkpoint.

    Keeps the weights, training args, action statistics, provenance, and dataset fingerprint, and
    drops the optimizer, scheduler, and scaler state, which is most of a training checkpoint's size.
    The copy loads with `load_world_model` on any device; it cannot resume training, and
    `train_wm.py --resume` refuses it.
    Tensors are moved to CPU and `_orig_mod.` prefixes from `torch.compile` are stripped, as in
    `save_world_model`.

    Args:
        src: Training checkpoint.
        dst: Output path; written atomically.

    Raises:
        ValueError: `src` is in an unknown checkpoint format.
    """
    _atomic_save(_inference_payload(src), Path(dst))


def _inference_payload(src: str | Path) -> dict:
    """The inference-only part of a checkpoint, with compile prefixes stripped and args resolved."""
    payload = torch.load(src, map_location="cpu")
    check_format(payload)
    out = {k: payload[k] for k in _INFERENCE_KEYS if k in payload}
    out["format"] = CHECKPOINT_FORMAT
    out["model"] = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in payload["model"].items()}
    # Older checkpoints stored the unresolved synthetic image sizes; record the resolved ones.
    out["args"], out["args_resolved"] = resolve_config(payload), True
    return out


def export_world_model_safetensors(src: str | Path, dst: str | Path) -> None:
    """Write an inference bundle other runtimes can read: safetensors weights plus JSON config.

    The tensors are the same inference-only state as `export_world_model` (compiled prefixes
    stripped, optimizer and scaler dropped). `dst` is a directory that receives:

    - ``model.safetensors``: one tensor per parameter, standard safetensors;
    - ``config.json``: format, training args, resolved sizes, action statistics, provenance and
      the tensor names, so a non-PyTorch loader can rebuild the model without torch.

    ``safetensors`` is an optional dependency; install ``cleanjepa[export]`` or ``pip install
    safetensors``.

    Raises:
        ValueError: `src` is not a known checkpoint format.
        ImportError: `safetensors` is not installed.
    """
    try:
        from safetensors.torch import save_file
    except ImportError as error:  # pragma: no cover - exercised by the optional-deps path
        raise ImportError(
            "export_world_model_safetensors needs the optional 'safetensors' package; "
            "install cleanjepa[export] or pip install safetensors"
        ) from error

    out = _inference_payload(src)
    state = {key: value.detach().contiguous() for key, value in out["model"].items()}
    directory = Path(dst)
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "model.safetensors"
    temp = weights.with_name(weights.name + ".tmp")
    try:
        save_file(state, temp, metadata={"format": CHECKPOINT_FORMAT})
        os.replace(temp, weights)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise

    def plain(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value

    config = {key: plain(value) for key, value in out.items() if key != "model"}
    config["tensors"] = {key: list(value.shape) for key, value in state.items()}
    (directory / "config.json").write_text(
        json.dumps(config, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def _atomic_save(payload: dict, path: Path) -> None:
    """torch.save to a sibling temp file, then rename, so a crash never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name ends in ".tmp", so it never matches the `epoch_*.pt` glob prepare_save_dir uses.
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
