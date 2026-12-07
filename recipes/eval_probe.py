"""Frozen linear-probe and weighted-kNN representation evaluation for CleanJepa encoders.

Loads a frozen visual encoder from any CleanJepa checkpoint format:
  - `recipes/pretrain_image.py` (`cleanjepa.pretrain_image/v1`, preferring EMA `target` if present)
  - `recipes/train_ijepa.py` (preferring EMA `target` if present)
  - `recipes/train_wm.py` / `recipes/train_lewam.py` (`cleanjepa.wm/v1`, extracting `.encoder`)
  - `cleanjepa/v2` local directory or Hugging Face Hub repo ID (via `cleanjepa.hub.from_pretrained`)

Extracts frozen features on a labeled image dataset (`imagefolder`, `hf`, `webdataset`, or the
zero-download `--synthetic` clustered benchmark), scores cosine-similarity weighted kNN and a
standardized frozen linear probe (`BatchNorm1d(affine=False) + Linear`), computes latent health
diagnostics (`effective_rank`, `emb_std`, `emb_min_std`), and always evaluates a matched
random-initialized encoder baseline (`random/*`) on the same splits.

Results are written in standard `cleanjepa.result/v1` JSON format when `--out` is provided.

Differences from official evaluation scripts (I-JEPA / DINO):
  - Features are extracted once over a single deterministic pass (no multi-crop or random-crop
    augmentation during linear-probe training, matching fast frozen-feature probing).
  - Linear probing trains one `BatchNorm1d(affine=False) + Linear` head with SGD + cosine LR
    rather than sweeping a grid of learning rates in parallel.

Example:
  python recipes/eval_probe.py --synthetic --out runs/probe_synthetic.json
  python recipes/eval_probe.py --ckpt runs/ijepa/epoch_10.pt --data /path/to/imagenet \\
      --out runs/ijepa/probe.json
  python recipes/eval_probe.py --ckpt CleanJepa/ijepa-vit-b --data /path/to/cifar10 \\
      --data-source imagefolder
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cleanjepa import (
    ViTEncoder,
    build_encoder,
    import_encoder_modules,
    latent_diagnostics,
    pick_device,
)
from cleanjepa.checkpoint import load_world_model
from cleanjepa.probes import extract_features, knn_evaluate, linear_probe_evaluate
from cleanjepa.results import make_result, write_result


class SyntheticClusterDataset(Dataset):
    """Deterministic pure-PyTorch synthetic clustered RGB image dataset for smoke runs.

    Each class has a distinct spatial color pattern across quadrants plus per-sample Gaussian noise.
    Yields `(image, label)` where `image` is `(3, img_size, img_size)` uint8 in `[0, 255]` and
    `label` is an integer in `[0, num_classes)`.
    """

    def __init__(
        self,
        num_samples: int = 128,
        img_size: int = 32,
        num_classes: int = 4,
        seed: int = 0,
        noise_std: float = 20.0,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes

        # Shared class prototypes determined solely by (img_size, num_classes) so train and val
        # splits generated with different `seed` values share the same class distributions.
        proto_gen = torch.Generator().manual_seed(10_000 + num_classes * 31 + img_size)
        grid = max(2, min(4, img_size // 4))
        coarse = torch.rand(num_classes, 3, grid, grid, generator=proto_gen) * 190.0 + 32.0
        prototypes = torch.nn.functional.interpolate(
            coarse, size=(img_size, img_size), mode="nearest"
        )  # (C, 3, H, W)

        gen = torch.Generator().manual_seed(seed)
        labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        perm = torch.randperm(num_samples, generator=gen)
        self.labels = labels[perm]
        noise = torch.randn(num_samples, 3, img_size, img_size, generator=gen) * noise_std
        imgs = (prototypes[self.labels] + noise).clamp(0.0, 255.0).to(torch.uint8)
        self.images = imgs

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.labels[index].item())


def _strip_compile_prefix(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `torch.compile` `_orig_mod.` prefixes from state dict keys."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in state.items()
    }


def _json_safe(value: Any) -> Any:
    """Recursively convert Path/Tensor/tuple values into JSON-serializable Python types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _build_vit_from_cfg(cfg: Mapping[str, object]) -> nn.Module:
    """Build a ViTEncoder from a flat or nested encoder config mapping."""
    enc_name = str(cfg.get("encoder", cfg.get("name", "vit")))
    if enc_name != "vit":
        return build_encoder(cfg)
    kwargs: dict[str, Any] = {
        "img_size": int(cfg["img_size"]),
        "patch_size": int(cfg["patch_size"]),
        "in_chans": int(cfg.get("in_chans", 3)),
        "embed_dim": int(cfg["embed_dim"]),
        "depth": int(cfg["enc_depth"] if "enc_depth" in cfg else cfg["depth"]),
        "heads": int(cfg["enc_heads"] if "enc_heads" in cfg else cfg["heads"]),
        "mlp_ratio": float(cfg.get("mlp_ratio", 4.0)),
        "dropout": float(cfg.get("dropout", 0.0)),
    }
    if "use_cls_token" in cfg:
        kwargs["use_cls_token"] = bool(cfg["use_cls_token"])
    # Forward optional official I-JEPA architecture flags if supported by this ViTEncoder version.
    import inspect

    sig_params = inspect.signature(ViTEncoder.__init__).parameters
    for opt_key in ("pos_embed_type", "norm_eps"):
        if opt_key in cfg and opt_key in sig_params:
            kwargs[opt_key] = cfg[opt_key]
    return ViTEncoder(**kwargs)


def _extract_encoder_module(model: nn.Module, which: str = "auto") -> nn.Module:
    """Unwrap a world model or JEPA container (`nn.ModuleDict`) to its visual encoder."""
    if isinstance(model, nn.ModuleDict):
        target_key = next((k for k in ("target_encoder", "target") if k in model), None)
        if which == "target":
            if target_key is None:
                raise ValueError(
                    "--which target requested, but bundle ModuleDict has no target encoder"
                )
            return model[target_key]
        if which == "encoder":
            if "encoder" not in model:
                raise ValueError(
                    "--which encoder requested, but bundle ModuleDict has no 'encoder'"
                )
            return model["encoder"]
        if target_key is not None:
            return model[target_key]
        if "encoder" in model:
            return model["encoder"]
        raise ValueError(f"ModuleDict bundle has no encoder key; got {sorted(model)}")
    inner = getattr(model, "encoder", None)
    if isinstance(inner, nn.Module):
        return inner
    return model


def load_encoder_checkpoint(
    ckpt: str,
    device: torch.device,
    which: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load an encoder and its resolved config dict from a CleanJepa checkpoint, dir, or Hub repo.

    Args:
        ckpt: Local `.pt` checkpoint file, `cleanjepa/v2` directory, or Hugging Face Hub repo ID.
        device: Target compute device.
        which: Which weights to prefer when both online and EMA exist: `"auto"` (prefers `"target"`
            when present, else `"encoder"`), `"target"`, or `"encoder"`.

    Returns:
        Tuple `(encoder_in_eval_mode, encoder_config_dict)`.
    """
    path = Path(ckpt)
    is_local_file = path.is_file()
    is_local_dir = path.is_dir()

    # Directory (cleanjepa/v2 bundle) or remote Hub repo ID -> cleanjepa.hub.from_pretrained.
    if is_local_dir or not is_local_file:
        try:
            from cleanjepa.hub import from_pretrained
        except ImportError as error:
            if not is_local_dir:
                raise FileNotFoundError(
                    f"Checkpoint file {ckpt!r} does not exist and cleanjepa.hub.from_pretrained "
                    "is unavailable."
                ) from error
            raise ImportError(
                f"Loading directory bundle {ckpt!r} requires cleanjepa.hub.from_pretrained."
            ) from error
        loaded = from_pretrained(ckpt, device=device, return_config=True)
        if isinstance(loaded, tuple):
            model, cfg = loaded
        else:
            model, cfg = loaded, {}
        encoder = _extract_encoder_module(model, which=which).to(device).eval()
        if isinstance(cfg, Mapping):
            inner_cfg = cfg["config"] if isinstance(cfg.get("config"), Mapping) else cfg
            enc_cfg = dict(inner_cfg.get("encoder", inner_cfg))
        else:
            enc_cfg = {}
        extra = enc_cfg.pop("extra", None)
        if isinstance(extra, Mapping):
            enc_cfg = {**extra, **enc_cfg}
        return encoder, enc_cfg

    payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt}")

    # 1. pretrain_image.py checkpoint (cleanjepa.pretrain_image/v1):
    #    {"format": ..., "config": {...}, "encoder": ..., "target"?: ...}
    if payload.get("format") == "cleanjepa.pretrain_image/v1" or (
        "config" in payload and ("encoder" in payload or "target" in payload)
    ):
        raw_cfg = payload["config"]
        if isinstance(raw_cfg, Mapping) and "encoder" in raw_cfg:
            enc_cfg = dict(raw_cfg["encoder"])
        else:
            enc_cfg = dict(raw_cfg)
        extra = enc_cfg.pop("extra", None)
        if isinstance(extra, Mapping):
            enc_cfg = {**extra, **enc_cfg}
        state = _select_encoder_state(payload, which)
        enc_name = str(enc_cfg.get("encoder", enc_cfg.get("name", "vit")))
        if "cls_token" not in state and enc_name == "vit":
            enc_cfg.setdefault("use_cls_token", False)
        encoder = _build_vit_from_cfg(enc_cfg).to(device)
        encoder.load_state_dict(_strip_compile_prefix(state))
        encoder.eval()
        return encoder, enc_cfg

    # 2. train_ijepa.py checkpoint: {"encoder": ..., "target": ..., "args": {...}}
    if "encoder" in payload and "args" in payload:
        args_cfg = dict(payload["args"])
        state = _select_encoder_state(payload, which)
        args_cfg.setdefault("encoder", "vit")
        args_cfg.setdefault("use_cls_token", "cls_token" in state)
        encoder = _build_vit_from_cfg(args_cfg).to(device)
        encoder.load_state_dict(_strip_compile_prefix(state))
        encoder.eval()
        return encoder, args_cfg

    # 3. train_wm.py / train_lewam.py checkpoint (cleanjepa.wm/v1): {"model": ..., "args": ...}
    if "model" in payload and "args" in payload:
        wm, wm_cfg, _ = load_world_model(path, device=device)
        encoder = _extract_encoder_module(wm).to(device).eval()
        return encoder, dict(wm_cfg)

    raise ValueError(
        f"Unrecognized checkpoint structure in {ckpt}; expected pretrain_image, train_ijepa, "
        f"or train_wm checkpoint keys, got {sorted(payload)}"
    )


def _select_encoder_state(payload: Mapping[str, Any], which: str) -> Mapping[str, torch.Tensor]:
    """Choose EMA target or online encoder state_dict according to `which`."""
    if which == "target":
        if "target" not in payload:
            raise ValueError("--which target requested, but checkpoint has no 'target' state_dict")
        return payload["target"]
    if which == "encoder":
        if "encoder" not in payload:
            raise ValueError(
                "--which encoder requested, but checkpoint has no 'encoder' state_dict"
            )
        return payload["encoder"]
    if "target" in payload and payload["target"] is not None:
        return payload["target"]
    return payload["encoder"]


def make_random_baseline_encoder(
    encoder: nn.Module,
    enc_cfg: Mapping[str, object],
    device: torch.device,
    seed: int,
) -> nn.Module:
    """Construct an untrained random-initialized encoder matching `encoder`'s architecture."""
    fork_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        if enc_cfg and any(k in enc_cfg for k in ("embed_dim", "encoder", "name")):
            try:
                rand_enc = _build_vit_from_cfg(enc_cfg).to(device)
                rand_enc.eval()
                return rand_enc
            except (KeyError, ValueError, TypeError):
                pass

        # Fallback for custom/hub encoders whose config cannot rebuild from scratch: deepcopy and
        # re-initialize every parameter in place.
        rand_enc = copy.deepcopy(encoder).to(device)
        for mod in rand_enc.modules():
            reset = getattr(mod, "reset_parameters", None)
            if callable(reset):
                reset()
        for name in ("cls_token", "pos_embed"):
            param = getattr(rand_enc, name, None)
            if isinstance(param, nn.Parameter):
                nn.init.trunc_normal_(param, std=0.02)
        rand_enc.eval()
        return rand_enc


def _build_datasets(
    args: argparse.Namespace, img_size: int
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Build `(train_dataset, val_dataset, data_metadata)` from CLI flags."""
    if args.synthetic:
        train_ds: Dataset = SyntheticClusterDataset(
            num_samples=args.synthetic_train_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed,
        )
        val_ds: Dataset = SyntheticClusterDataset(
            num_samples=args.synthetic_val_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            seed=args.seed + 1000,
        )
        data_meta = {
            "source": "synthetic",
            "img_size": img_size,
            "num_classes": args.synthetic_classes,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        }
        return train_ds, val_ds, data_meta

    if not args.data:
        raise SystemExit("Pass --data <path_or_repo> or --synthetic for a zero-download smoke run.")

    try:
        from cleanjepa.data.vision import build_image_dataset
    except ImportError as error:
        raise SystemExit(
            "Real image datasets require cleanjepa.data.vision.build_image_dataset "
            "(or pass --synthetic for a zero-download smoke run)."
        ) from error

    common_train: dict[str, Any] = {
        "source": args.data_source,
        "path": args.data,
        "split": args.train_split,
        "img_size": img_size,
    }
    common_val: dict[str, Any] = {
        "source": args.data_source,
        "path": args.val_data or args.data,
        "split": args.val_split,
        "img_size": img_size,
    }
    if args.data_source == "hf":
        if args.hf_name:
            common_train["name"] = args.hf_name
            common_val["name"] = args.hf_name
        common_train["image_key"] = args.image_key
        common_val["image_key"] = args.image_key
        common_train["label_key"] = args.label_key
        common_val["label_key"] = args.label_key

    train_ds = build_image_dataset(common_train)
    val_ds = build_image_dataset(common_val)
    data_meta = {
        "source": args.data_source,
        "path": args.data,
        "val_path": args.val_data or args.data,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "img_size": img_size,
    }
    return train_ds, val_ds, data_meta


def _evaluate_one_encoder(
    encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    num_classes: int | None = None,
) -> tuple[dict[str, float], int]:
    """Extract features and run kNN, linear probe, and latent health diagnostics."""
    train_feats, train_labels = extract_features(
        encoder, train_loader, device=device, pool=args.pool, amp=args.amp
    )
    val_feats, val_labels = extract_features(
        encoder, val_loader, device=device, pool=args.pool, amp=args.amp
    )

    inferred_classes = int(max(int(train_labels.max().item()), int(val_labels.max().item()))) + 1
    n_classes = num_classes if num_classes is not None else inferred_classes

    knn = knn_evaluate(
        train_feats,
        train_labels,
        val_feats,
        val_labels,
        k=args.knn_k,
        temperature=args.knn_temp,
        chunk_size=args.knn_chunk_size,
        device=device,
    )
    lin = linear_probe_evaluate(
        train_feats,
        train_labels,
        val_feats,
        val_labels,
        num_classes=n_classes,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        weight_decay=args.probe_wd,
        batch_size=args.probe_batch_size,
        seed=args.seed,
        device=device,
    )
    diag = latent_diagnostics(val_feats)

    metrics = {
        "knn_top1": float(knn["top1"]),
        "knn_top5": float(knn["top5"]),
        "linear_top1": float(lin["top1"]),
        "linear_top5": float(lin["top5"]),
        "linear_val_loss": float(lin["val_loss"]),
        "effective_rank": float(diag["eff_rank"].item()),
        "emb_std": float(diag["emb_std"].item()),
        "emb_min_std": float(diag["emb_min_std"].item()),
    }
    return metrics, n_classes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate frozen encoder representations with kNN and linear probing."
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to a CleanJepa .pt checkpoint, cleanjepa/v2 directory, or HF Hub repo ID "
        "(optional with --synthetic).",
    )
    p.add_argument(
        "--which",
        choices=["auto", "target", "encoder"],
        default="auto",
        help="Weight branch to load from EMA checkpoints (default: auto -> target if present).",
    )
    p.add_argument(
        "--encoder-module",
        action="append",
        default=[],
        help="Python module to import before loading a custom registered encoder (repeatable).",
    )
    p.add_argument("--data", type=str, default=None, help="Dataset path or HF dataset repo ID.")
    p.add_argument("--val-data", type=str, default=None, help="Optional separate validation path.")
    p.add_argument(
        "--data-source",
        choices=["imagefolder", "hf", "webdataset"],
        default="imagefolder",
        help="Dataset backend when --data is passed (default: imagefolder).",
    )
    p.add_argument("--train-split", type=str, default="train")
    p.add_argument("--val-split", type=str, default="val")
    p.add_argument("--hf-name", type=str, default=None, help="Optional HF dataset config name.")
    p.add_argument("--image-key", type=str, default="image")
    p.add_argument("--label-key", type=str, default="label")

    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a zero-download synthetic clustered image dataset.",
    )
    p.add_argument("--synthetic-classes", type=int, default=4)
    p.add_argument("--synthetic-train-samples", type=int, default=128)
    p.add_argument("--synthetic-val-samples", type=int, default=64)

    # Fallback tiny ViT dimensions used only when --synthetic is run without --ckpt.
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)

    p.add_argument("--pool", choices=["mean", "cls", "concat"], default="mean")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--knn-k", type=int, default=20)
    p.add_argument("--knn-temp", type=float, default=0.07)
    p.add_argument("--knn-chunk-size", type=int, default=1024)

    p.add_argument("--probe-epochs", type=int, default=50)
    p.add_argument("--probe-lr", type=float, default=0.1)
    p.add_argument("--probe-wd", type=float, default=0.0)
    p.add_argument("--probe-batch-size", type=int, default=256)

    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="Output cleanjepa.result/v1 JSON path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    if args.encoder_module:
        import_encoder_modules(args.encoder_module)

    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    if args.ckpt:
        encoder, enc_cfg = load_encoder_checkpoint(args.ckpt, device=device, which=args.which)
    elif args.synthetic:
        enc_cfg = {
            "encoder": "vit",
            "img_size": args.img_size,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
            "use_cls_token": True,
        }
        encoder = _build_vit_from_cfg(enc_cfg).to(device).eval()
    else:
        raise SystemExit("--ckpt is required unless --synthetic is specified.")

    img_size = int(getattr(encoder, "img_size", enc_cfg.get("img_size", args.img_size)))
    train_ds, val_ds, data_meta = _build_datasets(args, img_size=img_size)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model_metrics, num_classes = _evaluate_one_encoder(
        encoder, train_loader, val_loader, device, args, num_classes=args.num_classes
    )

    rand_encoder = make_random_baseline_encoder(
        encoder, enc_cfg, device=device, seed=args.seed + 1
    )
    rand_metrics, _ = _evaluate_one_encoder(
        rand_encoder, train_loader, val_loader, device, args, num_classes=num_classes
    )

    metrics: dict[str, float] = {
        **model_metrics,
        **{f"random/{k}": v for k, v in rand_metrics.items()},
    }

    config: dict[str, object] = {
        "ckpt": args.ckpt,
        "which": args.which,
        "pool": args.pool,
        "amp": args.amp,
        "knn_k": args.knn_k,
        "knn_temp": args.knn_temp,
        "probe_epochs": args.probe_epochs,
        "probe_lr": args.probe_lr,
        "probe_wd": args.probe_wd,
        "probe_batch_size": args.probe_batch_size,
        "seed": args.seed,
        "encoder": _json_safe(enc_cfg),
    }
    data_meta["num_classes"] = num_classes
    result = make_result(
        kind="eval_probe",
        metrics=metrics,
        config=config,
        data=data_meta,
        device=device,
    )

    print(
        f"model  | knn_top1={metrics['knn_top1']:.2f}% knn_top5={metrics['knn_top5']:.2f}% "
        f"linear_top1={metrics['linear_top1']:.2f}% linear_top5={metrics['linear_top5']:.2f}% "
        f"val_loss={metrics['linear_val_loss']:.4f} eff_rank={metrics['effective_rank']:.2f}"
    )
    print(
        f"random | knn_top1={metrics['random/knn_top1']:.2f}% "
        f"knn_top5={metrics['random/knn_top5']:.2f}% "
        f"linear_top1={metrics['random/linear_top1']:.2f}% "
        f"linear_top5={metrics['random/linear_top5']:.2f}% "
        f"val_loss={metrics['random/linear_val_loss']:.4f} "
        f"eff_rank={metrics['random/effective_rank']:.2f}"
    )

    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
