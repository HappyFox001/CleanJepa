"""Multimodal retrieval and zero-shot classification evaluation for CleanJepa models.

Loads a frozen `MultimodalJEPA` checkpoint (`cleanjepa.pretrain_multimodal/v1`) or builds a tiny
model under `--synthetic` for zero-download smoke runs, extracts vision embeddings (mapped through
`predict_text_from_vision` by default) and text embeddings on paired data (`jsonl`, `hf`, or
`--synthetic`), and computes:
  - Bidirectional cosine retrieval (`i2t_r1`, `i2t_r5`, `i2t_r10`, `t2i_r1`, `t2i_r5`, `t2i_r10`,
    `i2t_medr`, `t2i_medr`) via `cleanjepa.retrieval.retrieval_evaluate`.
  - Zero-shot classification (`zeroshot_top1`, `zeroshot_top5`) against encoded class text prompts
    via `cleanjepa.retrieval.zeroshot_evaluate` when class prompts and labels are available.
  - Latent health diagnostics (`vis_effective_rank`, `txt_effective_rank`).
  - A matched random-initialized model baseline (`random/*`) on the exact same split.

Results are written in standard `cleanjepa.result/v1` JSON format when `--out` is provided.

Video-text checkpoints (`encoder.name=video_vit`) use `--data-source video_jsonl` with
`{"video": ..., "text": ...}` records, or `--synthetic-video` for a zero-download moving-shape
benchmark; the model's clip length is inferred from the checkpoint.

Differences from official evaluation scripts (VL-JEPA / CLIP):
  - Zero-shot evaluation encodes a single prompt per class (from dataset `class_prompts` or
    `--class-prompts`) rather than ensembling 80 ImageNet prompt templates.
  - Retrieval evaluates all pairs in the loaded split with exact pessimistic tie-safe ranking.

Example:
  python recipes/eval_retrieval.py --synthetic --out runs/retrieval_synthetic.json
  python recipes/eval_retrieval.py --synthetic-video --out runs/retrieval_video.json
  python recipes/eval_retrieval.py --ckpt runs/vljepa/epoch_10.pt --data data/val.jsonl \\
      --data-source jsonl --out runs/vljepa/retrieval.json
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cleanjepa import (
    VideoViTEncoder,
    ViTEncoder,
    build_encoder,
    import_encoder_modules,
    latent_diagnostics,
    pick_device,
)
from cleanjepa.results import make_result, write_result
from cleanjepa.retrieval import (
    encode_text_features,
    extract_multimodal_features,
    retrieval_evaluate,
    zeroshot_evaluate,
)
from cleanjepa.training import json_safe, strip_compile_prefix


def _build_multimodal_from_config(
    cfg: Mapping[str, Any], tok_cfg: Mapping[str, Any] | None = None
) -> nn.Module:
    """Rebuild `MultimodalJEPA` from a `cleanjepa.pretrain_multimodal/v1` config dict."""
    from cleanjepa.models.multimodal import MultimodalJEPA, TextTransformerEncoder

    enc_cfg = dict(cfg.get("encoder", {}))
    pred_cfg = dict(cfg.get("predictor", {}))
    pred_extra = dict(pred_cfg.get("extra", {}) or {})
    obj_cfg = dict(cfg.get("objective", {}))
    tok_meta = dict(tok_cfg or {})

    vision_encoder = build_encoder(enc_cfg)
    vocab_size = int(
        pred_extra.get("text_vocab_size", tok_meta.get("vocab_size", 8192))
    )
    max_seq_len = int(
        pred_extra.get("text_max_seq_len", tok_meta.get("max_length", 32))
    )
    text_embed_dim = int(pred_extra.get("text_embed_dim", pred_cfg.get("embed_dim", 256)))
    text_depth = int(pred_extra.get("text_depth", 4))
    text_heads = int(pred_extra.get("text_heads", 4))
    pad_token_id = int(pred_extra.get("text_pad_token_id", tok_meta.get("pad_token_id", 0)))
    norm_eps = float(pred_extra.get("norm_eps", 1e-6))

    text_encoder = TextTransformerEncoder(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        embed_dim=text_embed_dim,
        depth=text_depth,
        heads=text_heads,
        norm_eps=norm_eps,
        pad_token_id=pad_token_id,
    )

    latent_dim = int(pred_extra.get("latent_dim", pred_cfg.get("embed_dim", text_embed_dim)))
    pred_dim = int(pred_cfg.get("pred_dim", latent_dim))
    pred_depth = int(pred_cfg.get("depth", 4))
    pred_heads = int(pred_cfg.get("heads", 4))
    projector_hidden = int(pred_extra.get("projector_hidden", pred_cfg.get("mlp_dim", 1024)))
    relu_out = bool(pred_extra.get("relu_out", str(obj_cfg.get("name", "")) == "rdmreg"))

    return MultimodalJEPA(
        vision_encoder=vision_encoder,
        text_encoder=text_encoder,
        latent_dim=latent_dim,
        pred_dim=pred_dim,
        pred_depth=pred_depth,
        pred_heads=pred_heads,
        projector_hidden=projector_hidden,
        relu_out=relu_out,
        norm_eps=norm_eps,
    )


def _build_tokenizer(tok_cfg: Mapping[str, Any] | None, vocab_size: int, max_length: int) -> Any:
    """Build a tokenizer matching checkpoint metadata or hash-tokenizer defaults."""
    from cleanjepa.data.multimodal import HFTokenizerAdapter, SimpleHashTokenizer

    meta = dict(tok_cfg or {})
    v_size = int(meta.get("vocab_size", vocab_size))
    m_len = int(meta.get("max_length", max_length))
    pad_id = int(meta.get("pad_token_id", 0))
    tok_type = str(meta.get("type", "simple_hash"))

    if tok_type == "hf" and meta.get("pretrained_name_or_path"):
        return HFTokenizerAdapter(str(meta["pretrained_name_or_path"]), max_length=m_len)
    return SimpleHashTokenizer(vocab_size=v_size, max_length=m_len, pad_token_id=pad_id)


def load_multimodal_checkpoint(
    ckpt: str,
    device: torch.device,
    which: str = "auto",
) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Load a `cleanjepa.pretrain_multimodal/v1` checkpoint into eval mode.

    Args:
        ckpt: Path to a `.pt` checkpoint saved by `recipes/pretrain_multimodal.py`.
        device: Target compute device.
        which: State branch to load: `"auto"` (prefers `"model"`), `"model"`, or `"target"`.

    Returns:
        Tuple `(model, config_dict, tokenizer_config_dict)`.
    """
    payload = torch.load(Path(ckpt), map_location=device)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt}")
    fmt = payload.get("format")
    if fmt is not None and fmt != "cleanjepa.pretrain_multimodal/v1":
        raise ValueError(
            f"Unsupported multimodal checkpoint format {fmt!r}; "
            "expected 'cleanjepa.pretrain_multimodal/v1'"
        )
    if "config" not in payload:
        raise ValueError(f"Checkpoint {ckpt} is missing 'config'")

    cfg = dict(payload["config"])
    tok_cfg = dict(payload.get("tokenizer") or {})
    if which == "target":
        if "target" not in payload or payload["target"] is None:
            raise ValueError("--which target requested, but checkpoint has no 'target' state_dict")
        state = payload["target"]
    elif which == "model":
        if "model" not in payload:
            raise ValueError("--which model requested, but checkpoint has no 'model' state_dict")
        state = payload["model"]
    else:
        state = payload["model"] if "model" in payload else payload["target"]

    model = _build_multimodal_from_config(cfg, tok_cfg).to(device)
    model.load_state_dict(strip_compile_prefix(state))
    model.eval()
    return model, cfg, tok_cfg


def make_random_baseline_model(
    model: nn.Module,
    model_cfg: Mapping[str, Any] | None,
    tok_cfg: Mapping[str, Any] | None,
    device: torch.device,
    seed: int,
) -> nn.Module:
    """Construct an untrained random-initialized model matching `model`'s architecture."""
    fork_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        if model_cfg and "encoder" in model_cfg:
            try:
                rand_model = _build_multimodal_from_config(model_cfg, tok_cfg).to(device)
                rand_model.eval()
                return rand_model
            except (ImportError, KeyError, ValueError, TypeError):
                pass

        rand_model = copy.deepcopy(model).to(device)
        for mod in rand_model.modules():
            reset = getattr(mod, "reset_parameters", None)
            if callable(reset):
                reset()
        for mod in rand_model.modules():
            for name in ("cls_token", "pos_embed", "query_tokens"):
                param = getattr(mod, name, None)
                if isinstance(param, nn.Parameter):
                    nn.init.trunc_normal_(param, std=0.02)
        rand_model.eval()
        return rand_model


def _build_synthetic_model(
    args: argparse.Namespace, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a tiny `MultimodalJEPA` for `--synthetic` runs without `--ckpt`."""
    from cleanjepa.models.multimodal import MultimodalJEPA, TextTransformerEncoder

    if args.synthetic_video:
        vis_enc = VideoViTEncoder(
            num_frames=args.num_frames,
            img_size=args.img_size,
            patch_size=args.patch_size,
            tubelet_size=args.tubelet_size,
            embed_dim=args.embed_dim,
            depth=args.depth,
            heads=args.heads,
        )
        enc_cfg: dict[str, Any] = {
            "name": "video_vit",
            "num_frames": args.num_frames,
            "tubelet_size": args.tubelet_size,
            "img_size": args.img_size,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
        }
    else:
        vis_enc = ViTEncoder(
            img_size=args.img_size,
            patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            depth=args.depth,
            heads=args.heads,
            use_cls_token=True,
        )
        enc_cfg = {
            "name": "vit",
            "img_size": args.img_size,
            "patch_size": args.patch_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
            "use_cls_token": True,
        }
    txt_enc = TextTransformerEncoder(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_length,
        embed_dim=args.embed_dim,
        depth=args.depth,
        heads=args.heads,
    )
    model: nn.Module = MultimodalJEPA(
        vision_encoder=vis_enc,
        text_encoder=txt_enc,
        latent_dim=args.embed_dim,
        pred_dim=args.embed_dim,
        pred_depth=args.depth,
        pred_heads=args.heads,
        projector_hidden=args.embed_dim * 2,
    ).to(device)
    cfg: dict[str, Any] = {
        "encoder": enc_cfg,
        "predictor": {
            "pred_dim": args.embed_dim,
            "depth": args.depth,
            "heads": args.heads,
            "mlp_dim": args.embed_dim * 2,
            "extra": {
                "latent_dim": args.embed_dim,
                "text_vocab_size": args.vocab_size,
                "text_max_seq_len": args.max_length,
                "text_embed_dim": args.embed_dim,
                "text_depth": args.depth,
                "text_heads": args.heads,
            },
        },
    }
    model.eval()
    return model, cfg


def _build_eval_dataset(
    args: argparse.Namespace,
    img_size: int,
    num_frames: int,
    tokenizer: Any,
) -> tuple[Dataset, dict[str, Any], list[str] | None]:
    """Build `(dataset, data_metadata, class_prompts)` from CLI flags."""
    if args.synthetic:
        if args.synthetic_video:
            from cleanjepa.data.multimodal import SyntheticVideoTextDataset

            ds: Dataset = SyntheticVideoTextDataset(
                num_samples=args.synthetic_samples,
                num_frames=num_frames,
                img_size=img_size,
                num_classes=args.synthetic_classes,
                max_length=getattr(tokenizer, "max_length", args.max_length),
                vocab_size=getattr(tokenizer, "vocab_size", args.vocab_size),
                tokenizer=tokenizer,
                seed=args.seed,
            )
            prompts = list(getattr(ds, "class_prompts", [])) or None
            data_meta: dict[str, Any] = {
                "source": "synthetic_video",
                "video": True,
                "num_frames": num_frames,
                "img_size": img_size,
                "num_samples": len(ds),
                "num_classes": args.synthetic_classes,
            }
            return ds, data_meta, prompts

        from cleanjepa.data.multimodal import SyntheticMultimodalDataset

        ds = SyntheticMultimodalDataset(
            num_samples=args.synthetic_samples,
            img_size=img_size,
            num_classes=args.synthetic_classes,
            max_length=getattr(tokenizer, "max_length", args.max_length),
            vocab_size=getattr(tokenizer, "vocab_size", args.vocab_size),
            tokenizer=tokenizer,
            seed=args.seed,
        )
        prompts = list(getattr(ds, "class_prompts", [])) or None
        data_meta = {
            "source": "synthetic",
            "img_size": img_size,
            "num_samples": len(ds),
            "num_classes": args.synthetic_classes,
        }
        return ds, data_meta, prompts

    if not args.data:
        raise SystemExit("Pass --data <path_or_repo> or --synthetic for a zero-download smoke run.")

    from cleanjepa.data.multimodal import build_multimodal_dataset

    ds_cfg: dict[str, Any] = {
        "source": args.data_source,
        "path": args.data,
        "split": args.split,
        "img_size": img_size,
        "tokenizer": tokenizer,
    }
    if args.data_source == "video_jsonl":
        ds_cfg.update(
            {
                "num_frames": num_frames,
                "frame_stride": args.frame_stride,
                "video_key": args.video_key,
            }
        )
        if args.video_root:
            ds_cfg["video_root"] = args.video_root
    if args.image_root:
        ds_cfg["image_root"] = args.image_root
    if args.data_source == "hf":
        if args.hf_name:
            ds_cfg["name"] = args.hf_name
        ds_cfg["image_key"] = args.image_key
        ds_cfg["text_key"] = args.text_key
        ds_cfg["label_key"] = args.label_key
    if args.data_source == "video_jsonl":
        ds_cfg["text_key"] = args.text_key
        ds_cfg["label_key"] = args.label_key

    ds = build_multimodal_dataset(ds_cfg)
    prompts = list(getattr(ds, "class_prompts", [])) or None
    data_meta = {
        "source": args.data_source,
        "path": args.data,
        "split": args.split,
        "img_size": img_size,
    }
    if args.data_source == "video_jsonl":
        data_meta.update({"video": True, "num_frames": num_frames})
    return ds, data_meta, prompts


def _resolve_class_prompts(
    cli_prompts: str | None, ds_prompts: list[str] | None
) -> list[str] | None:
    """Resolve zero-shot class prompts from `--class-prompts` (file or comma list) or dataset."""
    if cli_prompts:
        path = Path(cli_prompts)
        if path.is_file():
            lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
            return [line for line in lines if line]
        parts = [part.strip() for part in cli_prompts.split(",")]
        return [part for part in parts if part]
    return ds_prompts


def _is_video_model(model: nn.Module) -> bool:
    """Whether the model's vision encoder consumes 5D video clips."""
    vis_enc = getattr(model, "vision_encoder", model)
    return isinstance(getattr(vis_enc, "tubelet_embed", None), nn.Conv3d)


def _infer_vision_img_size(model: nn.Module, default: int) -> int:
    """Infer spatial input size `img_size` from `model.vision_encoder` or `model`."""
    vis_enc = getattr(model, "vision_encoder", model)
    img_size = getattr(vis_enc, "img_size", None)
    if isinstance(img_size, int):
        return img_size
    h_grid = getattr(vis_enc, "h_grid", None)
    tubelet = getattr(vis_enc, "tubelet_embed", None)
    if isinstance(h_grid, int) and isinstance(tubelet, nn.Conv3d):
        return h_grid * int(tubelet.stride[1])
    return default


def _infer_vision_num_frames(model: nn.Module, default: int) -> int:
    """Infer video clip length from `t_grid * tubelet_size` (or `num_frames`) when available."""
    vis_enc = getattr(model, "vision_encoder", model)
    t_grid = getattr(vis_enc, "t_grid", None)
    tubelet_size = getattr(vis_enc, "tubelet_size", None)
    if isinstance(t_grid, int) and isinstance(tubelet_size, int):
        return t_grid * tubelet_size
    num_frames = getattr(vis_enc, "num_frames", None)
    return int(num_frames) if isinstance(num_frames, int) else default


@torch.no_grad()
def _encode_class_prompts(
    model: nn.Module,
    prompts: Sequence[str],
    tokenizer: Any,
    device: torch.device,
    amp: str = "none",
) -> torch.Tensor:
    """Encode a list of class text prompts into `(C, D)` FP32 prototype embeddings."""
    if hasattr(tokenizer, "encode_batch"):
        prompt_ids, prompt_mask = tokenizer.encode_batch(prompts)
    else:
        pairs = [tokenizer.encode(p) for p in prompts]
        prompt_ids = torch.stack([p[0] for p in pairs])
        prompt_mask = torch.stack([p[1] for p in pairs])
    return encode_text_features(model, prompt_ids, prompt_mask, device=device, amp=amp)


def _evaluate_one_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    prompts: Sequence[str] | None,
    tokenizer: Any,
) -> dict[str, float]:
    """Extract features and compute retrieval, zero-shot (if available), and rank diagnostics."""
    vis_feats, txt_feats, labels = extract_multimodal_features(
        model,
        loader,
        device=device,
        amp=args.amp,
        use_predictor=not args.no_predictor,
    )
    ks = tuple(int(k) for k in args.ks.split(",") if k.strip())
    metrics = retrieval_evaluate(
        vis_feats, txt_feats, ks=ks, chunk_size=args.chunk_size, device=device
    )

    if prompts and len(prompts) >= 2 and int(labels.min().item()) >= 0:
        if int(labels.max().item()) < len(prompts):
            class_feats = _encode_class_prompts(model, prompts, tokenizer, device, amp=args.amp)
            zs = zeroshot_evaluate(
                vis_feats, labels, class_feats, chunk_size=args.chunk_size, device=device
            )
            metrics.update(zs)

    vis_diag = latent_diagnostics(vis_feats)
    txt_diag = latent_diagnostics(txt_feats)
    metrics["vis_effective_rank"] = float(vis_diag["eff_rank"].item())
    metrics["txt_effective_rank"] = float(txt_diag["eff_rank"].item())
    return metrics


def _format_summary(label: str, metrics: Mapping[str, float], k: int, prefix: str = "") -> str:
    """Format a concise one-line retrieval/zero-shot summary at Recall@`k`."""
    parts = [
        f"i2t_r{k}={metrics[f'{prefix}i2t_r{k}']:.2f}%",
        f"t2i_r{k}={metrics[f'{prefix}t2i_r{k}']:.2f}%",
        f"i2t_medr={metrics[f'{prefix}i2t_medr']:.1f}",
        f"t2i_medr={metrics[f'{prefix}t2i_medr']:.1f}",
    ]
    if f"{prefix}zeroshot_top1" in metrics:
        parts.append(f"zs_top1={metrics[f'{prefix}zeroshot_top1']:.2f}%")
    parts.append(f"vis_rank={metrics[f'{prefix}vis_effective_rank']:.2f}")
    return f"{label:6s} | " + " ".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate multimodal JEPA retrieval and zero-shot classification."
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to a cleanjepa.pretrain_multimodal/v1 checkpoint (optional with --synthetic).",
    )
    p.add_argument("--which", choices=["auto", "model", "target"], default="auto")
    p.add_argument("--encoder-module", action="append", default=[])
    p.add_argument(
        "--no-predictor",
        action="store_true",
        help="Compare encode_vision directly to encode_text instead of predict_text_from_vision.",
    )
    p.add_argument("--data", type=str, default=None, help="JSONL/JSON manifest or HF dataset ID.")
    p.add_argument("--image-root", type=str, default=None)
    p.add_argument("--video-root", type=str, default=None,
                   help="Base directory for relative video paths (default: the manifest's directory).")  # fmt: skip
    p.add_argument("--video-key", type=str, default="video", help="Video field in a video_jsonl manifest.")
    p.add_argument("--frame-stride", type=int, default=1, help="Frame stride when sampling video clips.")
    p.add_argument("--data-source", choices=["jsonl", "hf", "video_jsonl"], default="jsonl")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--hf-name", type=str, default=None)
    p.add_argument("--image-key", type=str, default="image")
    p.add_argument("--text-key", type=str, default="text")
    p.add_argument("--label-key", type=str, default="label")
    p.add_argument(
        "--class-prompts",
        type=str,
        default=None,
        help="Optional comma-separated prompts or path to a newline-delimited prompt file.",
    )

    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a zero-download synthetic paired dataset (video with --synthetic-video).",
    )
    p.add_argument("--synthetic-video", action="store_true",
                   help="Use synthetic moving-shape video clips instead of images.")  # fmt: skip
    p.add_argument("--synthetic-classes", type=int, default=8)
    p.add_argument("--synthetic-samples", type=int, default=64)

    # Fallback tiny model dimensions used when --synthetic runs without --ckpt.
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--tubelet-size", type=int, default=2)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--max-length", type=int, default=16)

    p.add_argument("--ks", type=str, default="1,5,10", help="Comma-separated Recall@k cutoffs.")
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="Output cleanjepa.result/v1 JSON path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    if args.synthetic_video:
        args.synthetic = True
    if args.encoder_module:
        import_encoder_modules(args.encoder_module)

    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    if args.ckpt:
        model, model_cfg, tok_cfg = load_multimodal_checkpoint(
            args.ckpt, device=device, which=args.which
        )
    elif args.synthetic:
        model, model_cfg = _build_synthetic_model(args, device=device)
        tok_cfg = {
            "type": "simple_hash",
            "vocab_size": args.vocab_size,
            "max_length": args.max_length,
            "pad_token_id": 0,
        }
    else:
        raise SystemExit("--ckpt is required unless --synthetic is specified.")

    is_video = _is_video_model(model)
    if args.synthetic_video and not is_video:
        raise SystemExit("--synthetic-video needs a video checkpoint or no --ckpt.")
    if args.synthetic and is_video:
        args.synthetic_video = True
    if args.data_source == "video_jsonl" and not is_video:
        raise SystemExit("--data-source video_jsonl needs a video checkpoint.")
    if not args.synthetic and is_video and args.data_source != "video_jsonl":
        raise SystemExit("A video checkpoint needs --synthetic-video or --data-source video_jsonl.")

    img_size = _infer_vision_img_size(model, args.img_size)
    num_frames = _infer_vision_num_frames(model, args.num_frames)
    tokenizer = _build_tokenizer(tok_cfg, vocab_size=args.vocab_size, max_length=args.max_length)
    ds, data_meta, ds_prompts = _build_eval_dataset(
        args, img_size=img_size, num_frames=num_frames, tokenizer=tokenizer
    )
    prompts = _resolve_class_prompts(args.class_prompts, ds_prompts)

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model_metrics = _evaluate_one_model(model, loader, device, args, prompts, tokenizer)
    rand_model = make_random_baseline_model(
        model, model_cfg, tok_cfg, device=device, seed=args.seed + 1
    )
    rand_metrics = _evaluate_one_model(rand_model, loader, device, args, prompts, tokenizer)

    metrics: dict[str, float] = {
        **model_metrics,
        **{f"random/{k}": v for k, v in rand_metrics.items()},
    }
    config: dict[str, object] = {
        "ckpt": args.ckpt,
        "which": args.which,
        "use_predictor": not args.no_predictor,
        "ks": args.ks,
        "amp": args.amp,
        "seed": args.seed,
        "video": is_video,
        "model": json_safe(model_cfg),
        "tokenizer": json_safe(tok_cfg),
    }
    if is_video:
        config["num_frames"] = num_frames
    if prompts:
        data_meta["num_classes"] = len(prompts)

    result = make_result(
        kind="eval_retrieval",
        metrics=metrics,
        config=config,
        data=data_meta,
        device=device,
    )

    k = min(int(k) for k in args.ks.split(",") if k.strip())
    print(_format_summary("model", metrics, k))
    print(_format_summary("random", metrics, k, prefix="random/"))

    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
