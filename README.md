<p align="center">
  <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" width="108" height="108" alt="CleanJepa logo" />
</p>

<h1 align="center">CleanJepa</h1>

<p align="center">
  <strong>Readable, hackable PyTorch framework for general representation JEPAs and latent world models.</strong>
</p>

<p align="center">
  <a href="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml"><img src="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+" />
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#world-models-first-exam">First exam</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#methods">Methods</a> ·
  <a href="#use-it-as-a-library">Library</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md">Roadmap</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md">Contributing</a>
</p>

---

A JEPA learns by predicting the representation of what it cannot see, instead of reconstructing
pixels — across **images** (I-JEPA, LeJEPA, Rectified LpJEPA), **video** (V-JEPA), and
**multimodal vision-language** (VL-JEPA). Action-conditioned JEPA world models extend the same
latent-prediction objective with actions, then plan by searching for actions whose predicted future
matches a goal. CleanJepa builds both on one orthogonal foundation:

- **Pure-PyTorch modeling core.** Models, maskers, optimizers (`Muon` + WSD), regularizers,
  planners, probes, and retrieval depend only on `torch`. Lightweight core deps (`safetensors`,
  `huggingface_hub`, `pyyaml`, `numpy`) make `from_pretrained` (including official Meta I-JEPA and
  V-JEPA checkpoints) and YAML presets work out of the box.
- **Explicit recipes, no hidden Trainer.** Every recipe in `recipes/` keeps the full PyTorch loop
  in view from data to `optimizer.step()`, configured with flat YAML presets (`configs/`).
- **Composable building blocks & Track A evaluation.** Orthogonal registries for encoders, maskers,
  predictors, objectives, optimizers, and planners, paired with frozen linear, kNN, V-JEPA
  attentive probes (`eval_probe.py`) and multimodal retrieval/zero-shot evaluation
  (`eval_retrieval.py`).
- **Fast.** SDPA flash attention, compile-friendly static masking (`torch.compile`), BF16/FP16 AMP,
  activation checkpointing, DDP/FSDP2 via `torchrun`, and an optional fused Triton SIGReg kernel.

## World model's first exam

📝 Blog post: [The First Exam For World Models](https://happyfox.dev/blog/the-first-exam-for-world-models/)

- **Trains on an RTX 3060.** One consumer GPU, minutes per level instead of days.
- **Six levels, six problems.** Movement, walls, distractors, contact, randomness, hidden state.

<p align="center">
  <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/grid9_results.svg?v=5" width="100%" alt="Grid9 planning success rate per level: LeWM, LpWM, DINO-WM, VICReg WM, Token WM, SADL, INTACT with CEM and with its direct planner, and random actions" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/grid9_exam.svg?v=3" width="100%" alt="Animation: in three Grid9 levels (L0 empty, L3 push, L5 wind) a world model imagines candidate rollouts, picks a plan, and acts in the real world until it reaches the goal" />
</p>

| Level | Dataset | World | What it tests |
|---|---|---|---|
| L0 | [grid9-l0-empty](https://huggingface.co/datasets/CleanJepa/grid9-l0-empty) | Empty board | Plain movement |
| L1 | [grid9-l1-maze](https://huggingface.co/datasets/CleanJepa/grid9-l1-maze) | S-maze | Walls that force detours |
| L2 | [grid9-l2-distractor](https://huggingface.co/datasets/CleanJepa/grid9-l2-distractor) | Maze with flicker and a drifting square | Ignoring motion the actions do not cause |
| L3 | [grid9-l3-push](https://huggingface.co/datasets/CleanJepa/grid9-l3-push) | One pushable block | Sparse contact, irreversible corners |
| L4 | [grid9-l4-stochastic](https://huggingface.co/datasets/CleanJepa/grid9-l4-stochastic) | Moves slip half the time | Two-outcome dynamics |
| L5 | [grid9-l5-wind](https://huggingface.co/datasets/CleanJepa/grid9-l5-wind) | Hidden per-episode wind | Partial observability |

## Quick start

Pretrain a representation JEPA on images (LeJEPA with Muon + WSD) and probe its frozen features:

```bash
git clone https://github.com/HappyFox001/CleanJepa.git && cd CleanJepa
pip install -e ".[vision]"

python recipes/pretrain_image.py --config configs/lejepa_muon_wsd.yaml \
    --data.path /path/to/imagenet --system.amp bf16 --save_dir runs/lejepa
python recipes/eval_probe.py --ckpt runs/lejepa/epoch_100.pt --data /path/to/imagenet --probe all
```

Or train a LeWM world model on Grid9 L1 (the maze) and plan with it:

```bash
pip install -e ".[wm]"

python recipes/train_wm.py --preset lewm --data CleanJepa/grid9-l1-maze/grid_l1.h5 --frameskip 1 \
    --amp bf16 --save-dir runs/grid9_l1
python recipes/eval_plan.py --env grid9-l1 --ckpt runs/grid9_l1/epoch_10.pt
```

## Methods

<table>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2301.08243">I-JEPA</a></b><br><code>pretrain_image.py --config configs/ijepa_vit_b.yaml</code><br><sub><code>ViTEncoder</code> (2D sin-cos) · <code>MultiBlock2DMasker</code> · <code>MaskedPredictor</code> · <code>EMAEncoder</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2511.08544">LeJEPA</a></b><br><code>pretrain_image.py --config configs/lejepa_vit_s.yaml</code><br><sub><code>MultiViewGenerator</code> · <code>SIGReg</code> (no EMA) · optional <code>Muon</code> + WSD</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2602.01456">Rectified LpJEPA</a></b><br><code>pretrain_image.py --config configs/rdmreg_vit_s.yaml</code><br><sub><code>MultiViewGenerator</code> · <code>RDMReg</code> (sparse ReLU latents, no EMA)</sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2404.08471">V-JEPA</a></b><br><code>pretrain_video.py --config configs/vjepa_vit_l.yaml</code><br><sub><code>VideoViTEncoder</code> (3D sin-cos) · <code>MultiBlock3DMasker</code> · <code>AttentiveProbe</code></sub></td>
<td width="33%" valign="top"><b>VL-JEPA (Multimodal)</b><br><code>pretrain_multimodal.py --config configs/vljepa_base.yaml</code><br><sub><code>MultimodalJEPA</code> · <code>TextTransformerEncoder</code> · <code>CrossModalPredictor</code> · <code>eval_retrieval.py</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2506.09985">V-JEPA 2-AC</a></b><br><code>train_vjepa2_ac.py</code><br><sub><code>ACPredictor</code> · <code>VJEPA2ACWorldModel</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2603.19312">LeWM</a></b><br><code>train_wm.py --preset lewm</code><br><sub><code>ViTEncoder</code> · <code>ARPredictor</code> · <code>SIGReg</code> (<a href="https://arxiv.org/abs/2511.08544">LeJEPA</a>)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2608.22764">LpWM</a></b><br><code>train_wm.py --preset lpwm</code><br><sub><code>RDMReg</code> (<a href="https://arxiv.org/abs/2602.01456">Rectified LpJEPA</a>)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2105.04906">VICReg</a> world model</b><br><code>train_wm.py --preset vicreg</code><br><sub><code>VICReg</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2411.04983">DINO-WM</a></b><br><code>train_wm.py --preset dino-wm</code><br><sub><code>FrozenDINOv2Encoder</code></sub></td>
<td width="33%" valign="top"><b>Token world model</b><br><code>train_wm.py --rep patches --head residual</code><br><sub><code>TokenPredictor</code> (joint or factorized)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.12818">LeWAM</a></b><br><code>train_lewam.py --preset gr</code><br><sub><code>LeWAM</code> (world model and policy) · <code>LeWAMPlanner</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2611.21596">SADL</a></b><br><code>train_wm.py --preset lewm --sadl-weight 0.01</code><br><sub><code>SADL</code> (encoder bridge on top of <code>SIGReg</code>)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2607.26056">INTACT</a></b><br><code>train_wm.py --preset intact</code><br><sub><code>IntentActionActor</code> · <code>DirectPlanner</code> (search-free)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.09457">DSReg</a></b><br><code>train_wm.py --preset lewm --dsreg</code><br><sub><code>DSReg</code> (rotation head trained with the encoder) · post hoc: <code>eval_latents.py</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.12349">SplitJEPA</a></b><br><code>train_wm.py --preset splitjepa</code><br><sub><code>SplitProjector</code> (invariant and variant heads) · <code>HDF5PairDataset</code> (matched pairs) · post hoc: <code>eval_latents.py</code></sub></td>
<td width="33%" valign="top"><b><a href="https://github.com/halcdev/playwm">PlayWM</a></b><br><code>train_playwm.py</code><br><sub><code>PlayWM</code> (value-trained encoder, steps-to-goal critic, proposer) · <code>PlayWMPlanner</code></sub></td>
</tr>
</table>

World models plan with `CEMSolver`, `MPPISolver`, or `GradientPlanner`; INTACT also with
`DirectPlanner`, which needs no search, and LeWAM with `LeWAMPlanner`, which refines samples of its
own policy, and PlayWM with `PlayWMPlanner`, which scores proposals with a learned steps-to-goal critic.
Each recipe lists its differences from the official code in its docstring.

## Use it as a library

The library is on PyPI; the recipes and YAML presets stay in the repository.

```bash
pip install cleanjepa
```

```python
import torch
from cleanjepa import (
    CEMSolver,
    EMAEncoder,
    JEPAWorldModel,
    MultiBlock2DMasker,
    SIGReg,
    ViTEncoder,
)
from cleanjepa.models import MaskedPredictor

# 1. Representation JEPA (I-JEPA style: 2D sin-cos ViT + multi-block masking + EMA)
enc = ViTEncoder(
    img_size=64, patch_size=8, embed_dim=192, depth=6, heads=3,
    use_cls_token=False, pos_embed_type="sincos", norm_eps=1e-6,
)
ema = EMAEncoder(enc)
pred = MaskedPredictor(enc.num_patches, enc_dim=192, pred_dim=192, depth=2, heads=3,
                       pos_embed_type="sincos", independent_targets=True)
masker = MultiBlock2DMasker(grid_size=enc.grid_size, num_targets=4)

images = torch.randn(4, 3, 64, 64)
ctx_idx, tgt_blocks = masker(images.size(0), return_blocks=True)
ctx = enc(images, mask_indices=ctx_idx, return_tokens="patches")
preds = pred(ctx, ctx_idx, tgt_blocks)
with torch.no_grad():
    full = ema(images, return_tokens="patches")
loss = sum((p - full.gather(1, b.unsqueeze(-1).expand(-1, -1, 192))).abs().mean()
           for p, b in zip(preds, tgt_blocks))
loss.backward()

# 2. Action-conditioned world model + CEM planning
wm_enc = ViTEncoder(img_size=64, patch_size=8, embed_dim=192, depth=4, heads=3)
wm = JEPAWorldModel(wm_enc, action_dim=4, embed_dim=192, history_size=3)
sigreg = SIGReg()
pixels = torch.randn(4, 4, 3, 64, 64)    # (B, T, C, H, W)
actions = torch.randn(4, 4, 4)           # (B, T, A)
emb = wm.encode_pixels(pixels)           # (B, T, D)
next_pred = wm.predict(emb[:, :3], wm.encode_actions(actions)[:, :3])
wm_loss = (next_pred - emb[:, 1:]).pow(2).mean() + 0.09 * sigreg(emb)
wm_loss.backward()

planner = CEMSolver(wm, horizon=3, num_samples=64, topk=8)
plan = planner.plan(pixels[:, :1], pixels[:, 3:], action_dim=4)  # (B, 3, A)
```

## Repository layout

```text
cleanjepa/     Library: models, masking, optim, regularizers, systems, planners, data, hub, probes, retrieval
configs/       Flat YAML presets for Image, Video, and Multimodal JEPA recipes
recipes/       Explicit scripts: pretraining, probing, retrieval, world models, planning, benchmarking
tests/         Fast CPU tests, one file per area
```

## Learn more

- [ROADMAP.md](https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md): goals and directions
- [CONTRIBUTING.md](https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md): adding a method and reporting results

## Citation

```bibtex
@software{cleanjepa,
  title  = {CleanJepa: Readable JEPAs and Latent World Models in PyTorch},
  author = {{CleanJepa contributors}},
  url    = {https://github.com/HappyFox001/CleanJepa},
  year   = {2026}
}
```

## Acknowledgements

CleanJepa builds on the papers and official code of I-JEPA, V-JEPA, V-JEPA 2, LeJEPA, Rectified
LpJEPA, VL-JEPA, Muon, LeWM, DINO-WM, LpWM, LeWAM, and VICReg, and on the design of nanoGPT and
CleanRL.

## License

[MIT](https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE)
