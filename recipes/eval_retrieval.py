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

Differences from official evaluation scripts (VL-JEPA / CLIP):
  - Zero-shot evaluation encodes a single prompt per class (from dataset `class_prompts` or
    `--class-prompts`) rather than ensembling 80 ImageNet prompt templates.
  - Retrieval evaluates all pairs in the loaded split with exact pessimistic tie-safe ranking.

Example:
  python recipes/eval_retrieval.py --synthetic --out runs/retrieval_synthetic.json
  python recipes/eval_retrieval.py --ckpt runs/vljepa/epoch_10.pt --data data/val.jsonl \\
      --data-source jsonl --out runs/vljepa/retrieval.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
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


class _FallbackHashTokenizer:
    """Minimal pure-Python deterministic hash tokenizer used only if data.multimodal is absent."""

    def __init__(
        self,
        vocab_size: int = 8192,
        max_length: int = 16,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids = [self.bos_token_id]
        reserved = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        avail = max(1, self.vocab_size - len(reserved))
        for word in text.lower().split():
            if len(ids) >= self.max_length - 1:
                break
            digest = int.from_bytes(
                hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(),
                byteorder="big",
            )
            tok = (digest % avail) + 3
            ids.append(tok)
        if len(ids) < self.max_length:
            ids.append(self.eos_token_id)
        n_valid = len(ids)
        pad_len = self.max_length - n_valid
        ids.extend([self.pad_token_id] * pad_len)
        mask = [1] * n_valid + [0] * pad_len
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

    def encode_batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [self.encode(t) for t in texts]
        return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


class _FallbackSyntheticMultimodalDataset(Dataset):
    """Pure-PyTorch paired image-text dataset used when cleanjepa.data.multimodal is absent."""

    def __init__(
        self,
        num_samples: int = 64,
        img_size: int = 16,
        num_classes: int = 4,
        max_length: int = 16,
        vocab_size: int = 1024,
        tokenizer: Any | None = None,
        seed: int = 0,
    ) -> None:
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.tokenizer = tokenizer or _FallbackHashTokenizer(
            vocab_size=vocab_size, max_length=max_length
        )
        self.classes = [f"class_{c}" for c in range(num_classes)]
        self.class_prompts = [
            f"a synthetic image of visual pattern class_{c}" for c in range(num_classes)
        ]

        proto_gen = torch.Generator().manual_seed(30_000 + num_classes * 31 + img_size)
        grid = max(2, min(4, img_size // 4))
        coarse = torch.rand(num_classes, 3, grid, grid, generator=proto_gen) * 190.0 + 32.0
        prototypes = torch.nn.functional.interpolate(
            coarse, size=(img_size, img_size), mode="nearest"
        )

        gen = torch.Generator().manual_seed(seed)
        labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        perm = torch.randperm(num_samples, generator=gen)
        self.labels = labels[perm]
        noise = torch.randn(num_samples, 3, img_size, img_size, generator=gen) * 15.0
        self.images = (prototypes[self.labels] + noise).clamp(0.0, 255.0).to(torch.uint8)
        prompt_ids, prompt_masks = self.tokenizer.encode_batch(self.class_prompts)
        self.input_ids = prompt_ids[self.labels]
        self.attention_mask = prompt_masks[self.labels]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return (
            self.images[index],
            self.input_ids[index],
            self.attention_mask[index],
            int(self.labels[index].item()),
        )


class _FallbackMultimodalModel(nn.Module):
    """Lightweight pure-PyTorch multimodal model used only if models.multimodal is absent."""

    def __init__(
        self,
        vision_encoder: ViTEncoder,
        vocab_size: int = 1024,
        text_dim: int = 32,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_embed = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.text_proj = nn.Linear(text_dim, latent_dim)
        self.vis_proj = nn.Linear(vision_encoder.embed_dim, latent_dim)
        self.latent_dim = latent_dim

    def encode_vision_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(x, return_tokens="patches")

    def encode_vision(self, x: torch.Tensor) -> torch.Tensor:
        return self.vis_proj(self.encode_vision_tokens(x).mean(dim=1))

    def predict_text_from_vision(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        return self.vis_proj(vis_tokens.mean(dim=1))

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        emb = self.text_embed(input_ids)
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()
        w = attention_mask.to(dtype=emb.dtype).unsqueeze(-1)
        pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return self.text_proj(pooled)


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


def _build_vision_encoder_from_cfg(cfg: Mapping[str, object]) -> nn.Module:
    """Build a vision encoder (`ViTEncoder`, `VideoViTEncoder`, or registered encoder)."""
    enc_cfg = dict(cfg)
    extra = enc_cfg.pop("extra", None)
    if isinstance(extra, Mapping):
        enc_cfg = {**extra, **enc_cfg}
    enc_name = str(enc_cfg.get("encoder", enc_cfg.get("name", "vit")))

    if enc_name == "video_vit":
        kwargs: dict[str, Any] = {
            "num_frames": int(enc_cfg["num_frames"]),
            "img_size": int(enc_cfg["img_size"]),
            "patch_size": int(enc_cfg["patch_size"]),
            "tubelet_size": int(enc_cfg.get("tubelet_size", 2)),
            "in_chans": int(enc_cfg.get("in_chans", 3)),
            "embed_dim": int(enc_cfg["embed_dim"]),
            "depth": int(enc_cfg["enc_depth"] if "enc_depth" in enc_cfg else enc_cfg["depth"]),
            "heads": int(enc_cfg["enc_heads"] if "enc_heads" in enc_cfg else enc_cfg["heads"]),
            "mlp_ratio": float(enc_cfg.get("mlp_ratio", 4.0)),
            "dropout": float(enc_cfg.get("dropout", 0.0)),
        }
        sig_params = inspect.signature(VideoViTEncoder.__init__).parameters
        for opt_key in ("pos_embed_type", "norm_eps", "uniform_power"):
            if opt_key in enc_cfg and opt_key in sig_params:
                kwargs[opt_key] = enc_cfg[opt_key]
        return VideoViTEncoder(**kwargs)

    if enc_name != "vit":
        return build_encoder(enc_cfg)

    kwargs = {
        "img_size": int(enc_cfg["img_size"]),
        "patch_size": int(enc_cfg["patch_size"]),
        "in_chans": int(enc_cfg.get("in_chans", 3)),
        "embed_dim": int(enc_cfg["embed_dim"]),
        "depth": int(enc_cfg["enc_depth"] if "enc_depth" in enc_cfg else enc_cfg["depth"]),
        "heads": int(enc_cfg["enc_heads"] if "enc_heads" in enc_cfg else enc_cfg["heads"]),
        "mlp_ratio": float(enc_cfg.get("mlp_ratio", 4.0)),
        "dropout": float(enc_cfg.get("dropout", 0.0)),
    }
    if "use_cls_token" in enc_cfg:
        kwargs["use_cls_token"] = bool(enc_cfg["use_cls_token"])
    sig_params = inspect.signature(ViTEncoder.__init__).parameters
    for opt_key in ("pos_embed_type", "norm_eps"):
        if opt_key in enc_cfg and opt_key in sig_params:
            kwargs[opt_key] = enc_cfg[opt_key]
    return ViTEncoder(**kwargs)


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

    vision_encoder = _build_vision_encoder_from_cfg(enc_cfg)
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
    """Build a tokenizer matching checkpoint metadata or fallback defaults."""
    meta = dict(tok_cfg or {})
    v_size = int(meta.get("vocab_size", vocab_size))
    m_len = int(meta.get("max_length", max_length))
    pad_id = int(meta.get("pad_token_id", 0))
    tok_type = str(meta.get("type", "simple_hash"))

    try:
        from cleanjepa.data.multimodal import HFTokenizerAdapter, SimpleHashTokenizer

        if tok_type == "hf" and meta.get("pretrained_name_or_path"):
            return HFTokenizerAdapter(
                str(meta["pretrained_name_or_path"]), max_length=m_len
            )
        return SimpleHashTokenizer(vocab_size=v_size, max_length=m_len, pad_token_id=pad_id)
    except ImportError:
        return _FallbackHashTokenizer(vocab_size=v_size, max_length=m_len, pad_token_id=pad_id)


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
    model.load_state_dict(_strip_compile_prefix(state))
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
    """Build a tiny multimodal model for `--synthetic` runs without `--ckpt`."""
    try:
        from cleanjepa.models.multimodal import MultimodalJEPA, TextTransformerEncoder

        vis_enc = ViTEncoder(
            img_size=args.img_size,
            patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            depth=args.depth,
            heads=args.heads,
            use_cls_token=True,
        )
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
            "encoder": {
                "name": "vit",
                "img_size": args.img_size,
                "patch_size": args.patch_size,
                "embed_dim": args.embed_dim,
                "depth": args.depth,
                "heads": args.heads,
                "use_cls_token": True,
            },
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
    except ImportError:
        vis_enc = ViTEncoder(
            img_size=args.img_size,
            patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            depth=args.depth,
            heads=args.heads,
        )
        model = _FallbackMultimodalModel(
            vis_enc,
            vocab_size=args.vocab_size,
            text_dim=args.embed_dim,
            latent_dim=args.embed_dim,
        ).to(device)
        cfg = {}
    model.eval()
    return model, cfg


def _build_eval_dataset(
    args: argparse.Namespace,
    img_size: int,
    tokenizer: Any,
) -> tuple[Dataset, dict[str, Any], list[str] | None]:
    """Build `(dataset, data_metadata, class_prompts)` from CLI flags."""
    if args.synthetic:
        try:
            from cleanjepa.data.multimodal import SyntheticMultimodalDataset

            ds: Dataset = SyntheticMultimodalDataset(
                num_samples=args.synthetic_samples,
                img_size=img_size,
                num_classes=args.synthetic_classes,
                max_length=getattr(tokenizer, "max_length", args.max_length),
                vocab_size=getattr(tokenizer, "vocab_size", args.vocab_size),
                tokenizer=tokenizer,
                seed=args.seed,
            )
        except ImportError:
            ds = _FallbackSyntheticMultimodalDataset(
                num_samples=args.synthetic_samples,
                img_size=img_size,
                num_classes=args.synthetic_classes,
                max_length=getattr(tokenizer, "max_length", args.max_length),
                vocab_size=getattr(tokenizer, "vocab_size", args.vocab_size),
                seed=args.seed,
            )
        prompts = list(getattr(ds, "class_prompts", [])) or None
        data_meta: dict[str, Any] = {
            "source": "synthetic",
            "img_size": img_size,
            "num_samples": len(ds),
            "num_classes": args.synthetic_classes,
        }
        return ds, data_meta, prompts

    if not args.data:
        raise SystemExit("Pass --data <path_or_repo> or --synthetic for a zero-download smoke run.")

    try:
        from cleanjepa.data.multimodal import build_multimodal_dataset
    except ImportError as error:
        raise SystemExit(
            "Real multimodal datasets require cleanjepa.data.multimodal.build_multimodal_dataset "
            "(or pass --synthetic for a zero-download smoke run)."
        ) from error

    ds_cfg: dict[str, Any] = {
        "source": args.data_source,
        "path": args.data,
        "split": args.split,
        "img_size": img_size,
        "tokenizer": tokenizer,
    }
    if args.image_root:
        ds_cfg["image_root"] = args.image_root
    if args.data_source == "hf":
        if args.hf_name:
            ds_cfg["name"] = args.hf_name
        ds_cfg["image_key"] = args.image_key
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


def _format_summary(label: str, metrics: Mapping[str, float], prefix: str = "") -> str:
    """Format a concise one-line retrieval/zero-shot summary."""
    parts = [
        f"i2t_r1={metrics[f'{prefix}i2t_r1']:.2f}%",
        f"t2i_r1={metrics[f'{prefix}t2i_r1']:.2f}%",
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
    p.add_argument("--data-source", choices=["jsonl", "hf"], default="jsonl")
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
        help="Run on a zero-download synthetic paired image-text dataset.",
    )
    p.add_argument("--synthetic-classes", type=int, default=8)
    p.add_argument("--synthetic-samples", type=int, default=64)

    # Fallback tiny model dimensions used when --synthetic runs without --ckpt.
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=8)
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

    img_size = _infer_vision_img_size(model, args.img_size)
    tokenizer = _build_tokenizer(tok_cfg, vocab_size=args.vocab_size, max_length=args.max_length)
    ds, data_meta, ds_prompts = _build_eval_dataset(args, img_size=img_size, tokenizer=tokenizer)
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
        "model": _json_safe(model_cfg),
        "tokenizer": _json_safe(tok_cfg),
    }
    if prompts:
        data_meta["num_classes"] = len(prompts)

    result = make_result(
        kind="eval_retrieval",
        metrics=metrics,
        config=config,
        data=data_meta,
        device=device,
    )

    print(_format_summary("model", metrics))
    print(_format_summary("random", metrics, prefix="random/"))

    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
