# CleanJepa Roadmap

## Vision

CleanJepa is a PyTorch research framework for **general representation JEPA** — spanning **image,
video, and multimodal** self-supervised learning — built to combine **diverse architectures,
training optimization, engineering optimization, and standardized evaluation** in one clean
codebase. Action-conditioned latent world models and planning live as a specialized extension on top
of the same JEPA foundation.

The developer experience aims for the sweet spot of `timm` and `LeRobot`: fast 1–8 GPU iteration,
Hub-native pretrained weights (including official I-JEPA, V-JEPA, and V-JEPA 2 checkpoints), and
apples-to-apples benchmarks — with a clean upgrade path to multi-GPU scaling and custom kernels.

## Principles

1. **Clean, not black-box**: flat modules, explicit PyTorch training loops (`loss.backward()`,
   `optimizer.step()`), and typed configs with no hidden Trainer classes or multi-level config
   inheritance.
2. **Orthogonal JEPA primitives**: decouple `Modality Encoder` × `Masking / Conditioning` ×
   `Latent Predictor` × `Target / Anti-Collapse Objective` via lightweight registries so new
   combinations take one config change, not a new codebase.
3. **Two-layer dependency policy**: modeling code (`models/`, `masking/`, `regularizers/`,
   `planners/`) stays strictly pure PyTorch (`torch` only, no `einops` or black-box wrappers),
   while `pip install cleanjepa` ships lightweight universal infrastructure (`torch`, `safetensors`,
   `huggingface_hub`, `pyyaml`, `numpy`) so `from_pretrained` and YAML configs work out of the box.
   Heavy, platform-sensitive, or modality-specific dependencies (`[vision]`, `[video]`,
   `[multimodal]`, `[wm]`, `[kernels]`, `[logging]`) remain optional extras imported lazily.
4. **Fair, reproducible evaluation**: every architecture and optimization is judged on unified
   benchmarks, strong non-trivial baselines (including retrieval/lookup baselines where appropriate),
   and measured speed and memory numbers.

## Directions

The roadmap is organized into continuously iterated directions, tracked in GitHub issues:

| Direction | Tracking | Covers | A change is done when |
|---|---|---|---|
| Architectures & Modalities | #131 | Unified image (I-JEPA, LeJEPA), video (V-JEPA, V-JEPA 2), multimodal (image/video-text, VL-JEPA style), world-model extensions, and official `from_pretrained` weight loading | Paper cited in module docstring, composable with registry/config interfaces, and covered by an end-to-end test |
| Training Optimization & DX | #131 | Typed dataclass/YAML/CLI configs, modular explicit recipes, optimizers and schedules (AdamW, Muon, WSD cooldown, EMA/WD schedules), multi-stage training, collapse diagnostics, Hub UX | Recipes keep explicit training loops and every reported run reproduces from one config/command |
| Engineering & Systems | #131 | Scalable modality data pipelines (ImageFolder, HF Datasets, WebDataset, video clips, HDF5), compile-friendly masking, BF16/FP8, activation checkpointing, DDP/FSDP2, optional Triton kernels, compiled/CUDA-graph rollouts | Pure-PyTorch fallback + numerical equivalence test + before/after measurements from `recipes/bench_speed.py` |
| Evaluation Suite | #131 | Track A: representation probes (Linear, Attentive, kNN, Dense, Retrieval, disentanglement); Track B: latent geometry & health; Track C: world models & planning (Grid9 with non-trivial baselines like `LookupPolicy`, `swm`); Track D: systems speed/memory | Protocol defined in code, strong baseline included, and results written in `cleanjepa.result/v1` |
| Fidelity & Correctness | #131 | Targeted numerical agreement with official implementations (prioritizing official pretrained weight loading), training/resume exactness, checkpoint compatibility | Known-answer or reference-output test, or a regression test that fails on the bug it guards against |

## Phased Milestones (v0.5 → v1.0)

| Milestone | Focus | Key Deliverables |
|---|---|---|
| **v0.5** | Foundation + Image JEPA loop | Typed dataclass/YAML/CLI config layer; orthogonal component registries; image dataset adapters (ImageFolder / HF Datasets / WebDataset); official I-JEPA compatibility (#31, #32) + `from_pretrained`; unified `pretrain_image.py` (I-JEPA, LeJEPA #29, VICReg/RDMReg); Track A Linear & kNN probes; Grid9 `LookupPolicy` baseline (#107) |
| **v0.6** | Video JEPA + Training Optimization | Video data pipeline + 3D sin-cos/RoPE `VideoViTEncoder`; unified `pretrain_video.py` (V-JEPA / V-JEPA 2) with official weight loading; `optim/` module (Muon, WSD cooldown, EMA/WD schedules, real-time collapse diagnostics); Track A Attentive Probe |
| **v0.7** | Multimodal JEPA + Systems Acceleration | Image-Text / Video-Text multimodal JEPA (`MultimodalEncoder`, `CrossModalPredictor`, `pretrain_multimodal.py`) + Retrieval / Zero-Shot eval; FSDP2, selective activation checkpointing, optional FP8; `cleanjepa[kernels]` (fused SIGReg/RDMReg, fused RoPE); compiled/CUDA-graph batched world-model rollouts |
| **v1.0** | Unified Hub Ecosystem + Benchmark Matrix | `cleanjepa/v2` safetensors + `config.json` Hub format (`from_pretrained` / `push_to_hub`, backward-compatible with `v1`); refactored config-driven `train_wm.py`; cross-modality, cross-architecture reference benchmark suite |

## Out of Scope

- Opaque Trainer frameworks or multi-level config inheritance that hide the training loop.
- General serving infrastructure (HTTP servers, request schedulers, paged-cache multi-tenant engines)
  or C++/CUDA extensions requiring a local build step.
- Collecting paper implementations that cannot be compared on a shared benchmark or offer no
  architectural, training, or systems value.
