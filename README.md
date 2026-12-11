<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo-inverse.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" />
    <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" width="104" height="104" alt="CleanJepa logo" />
  </picture>
</p>

<h1 align="center">CleanJepa</h1>

<p align="center">
  <strong>Readable, modular PyTorch framework for general representation JEPAs and latent world models.</strong>
</p>

<p align="center">
  <a href="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml"><img src="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/cleanjepa/"><img src="https://img.shields.io/pypi/v/cleanjepa" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+" />
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#methods">Methods</a> ·
  <a href="#use-it-as-a-library">Library</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md">Roadmap</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md">Contributing</a>
</p>

---

CleanJepa builds **image, video, and multimodal JEPAs** alongside **action-conditioned latent world models**:

- **Clean PyTorch core.** Readable models, maskers, optimizers (`Muon`, WSD), regularizers, planners, probes, and retrieval — zero black-box wrappers.
- **Orthogonal & composable.** Mix encoders, maskers, predictors, objectives, and optimizers via registries and flat YAML presets (`configs/`).
- **Explicit loops.** Every recipe in `recipes/` reads top to bottom — no hidden `Trainer` classes.
- **Official weights & scale.** One-line `from_pretrained` (including Meta I-JEPA, V-JEPA, V-JEPA 2, and V-JEPA 2-AC), `torch.compile`, BF16/FP8, activation checkpointing, DDP/FSDP2, and optional Triton kernels (`SIGReg`, `RDMReg`, 3D RoPE).

## Quick start

Pretrain LeJEPA (Muon + WSD) on images and probe its frozen features:

```bash
git clone https://github.com/HappyFox001/CleanJepa.git && cd CleanJepa
pip install -e ".[vision]"

python recipes/pretrain_image.py --config configs/lejepa_muon_wsd.yaml \
    --data.path /path/to/imagenet --system.amp bf16 --save_dir runs/lejepa
python recipes/eval_probe.py --ckpt runs/lejepa/pretrained --data /path/to/imagenet --probe all
```

World models use the same config layer (`configs/wm_lewm.yaml`, `wm_lpwm`, `wm_dinowm`,
`wm_vicreg`, `wm_splitjepa`, `wm_frozen_eyes`) and also keep the legacy `--preset` commands:

```bash
python recipes/train_wm.py --config configs/wm_lewm.yaml \
    --data /path/to/pusht_c1.h5 --system.amp bf16 --save-dir runs/lewm
```

Optional extras: `[vision]`, `[video]`, `[multimodal]`, `[wm]`, `[kernels]`, `[fp8]`, `[logging]`. Multi-GPU runs use `torchrun`.

## Methods

**Representation JEPAs**

<table>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2301.08243">I-JEPA</a></b><br><code>configs/ijepa_vit_b.yaml</code><br><sub><code>ViTEncoder</code> · <code>MultiBlock2DMasker</code> · <code>MaskedPredictor</code> · <code>EMAEncoder</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2511.08544">LeJEPA</a> / <a href="https://arxiv.org/abs/2606.02572">VISReg</a></b><br><code>configs/lejepa_muon_wsd.yaml</code><br><sub><code>MultiViewGenerator</code> · <code>SIGReg</code> · <code>VISReg</code> (no EMA) · <code>Muon</code> + WSD</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2602.01456">Rectified LpJEPA</a></b><br><code>configs/rdmreg_vit_s.yaml</code><br><sub><code>MultiViewGenerator</code> · <code>RDMReg</code> (sparse ReLU, no EMA)</sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2404.08471">V-JEPA</a> / <a href="https://arxiv.org/abs/2506.09985">V-JEPA 2</a></b><br><code>configs/vjepa_vit_l.yaml</code><br><sub><code>VideoViTEncoder</code> · <code>MultiBlock3DMasker</code> · <code>AttentiveProbe</code></sub></td>
<td width="33%" valign="top"><b>VL-JEPA (Multimodal)</b><br><code>configs/vljepa_base.yaml</code> · <code>vljepa_video.yaml</code><br><sub><code>MultimodalJEPA</code> · <code>TextTransformerEncoder</code> · <code>CrossModalPredictor</code></sub></td>
<td width="33%" valign="top"><b>Evaluation & Systems</b><br><code>eval_probe.py</code> · <code>eval_retrieval.py</code> · <code>eval_health.py</code><br><sub>Linear, kNN, Attentive, Dense, Retrieval, FSDP2, FP8, Triton kernels</sub></td>
</tr>
</table>

**Action-conditioned world models & disentanglement**

<table>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2603.19312">LeWM</a></b><br><code>train_wm.py --preset lewm</code><br><sub><code>ARPredictor</code> · <code>SIGReg</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2608.22764">LpWM</a></b><br><code>train_wm.py --preset lpwm</code><br><sub><code>RDMReg</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2105.04906">VICReg WM</a></b><br><code>train_wm.py --preset vicreg</code><br><sub><code>VICReg</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2411.04983">DINO-WM</a></b><br><code>train_wm.py --preset dino-wm</code><br><sub><code>FrozenDINOv2Encoder</code></sub><br><br><b><a href="https://arxiv.org/abs/2612.06637">Frozen Eyes</a></b><br><code>configs/wm_frozen_eyes.yaml</code><br><sub><code>FrozenEyesAdapter</code> · compact 192-d states</sub></td>
<td width="33%" valign="top"><b>Token WM</b><br><code>train_wm.py --rep patches</code><br><sub><code>TokenPredictor</code> (joint / factorized)</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2506.09985">V-JEPA 2-AC</a></b><br><code>train_vjepa2_ac.py</code><br><sub><code>ACPredictor</code> · <code>VJEPA2ACWorldModel</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.12818">LeWAM</a> / <a href="https://github.com/halcdev/playwm">PlayWM</a></b><br><code>train_lewam.py</code> · <code>--preset playwm</code><br><sub><code>LeWAM</code> · <code>GoalValueCritic</code> · <code>PlayWMPlanner</code></sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2607.26056">INTACT</a> / <a href="https://arxiv.org/abs/2611.21596">SADL</a></b><br><code>--preset intact</code> · <code>--sadl-weight</code><br><sub><code>DirectPlanner</code> · <code>SADL</code> bridge</sub></td>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.09457">DSReg</a> / <a href="https://arxiv.org/abs/2610.12349">SplitJEPA</a></b><br><code>--dsreg</code> · <code>--preset splitjepa</code><br><sub>Rotation head · <code>SplitProjector</code> · <code>eval_latents.py</code></sub></td>
</tr>
<tr>
<td width="33%" valign="top"><b><a href="https://arxiv.org/abs/2610.06805">H-JEPA</a></b><br><code>train_hjepa.py</code> · <code>configs/hjepa_l2.yaml</code><br><sub><code>HJEPAWorldModel</code> · <code>HierarchicalPlanner</code></sub></td>
<td width="33%" valign="top"></td>
<td width="33%" valign="top"></td>
</tr>
</table>

Planners: `CEMSolver`, `MPPISolver`, `GradientPlanner`, `DirectPlanner`, `LeWAMPlanner`, `PlayWMPlanner`, and `HierarchicalPlanner`.

## Use it as a library

```bash
pip install cleanjepa
```

```python
import torch
from cleanjepa import (
    EMAEncoder,
    MaskedPredictor,
    MultiBlock2DMasker,
    ViTEncoder,
    apply_activation_checkpointing,
    build_optimizer,
)

enc = ViTEncoder(
    img_size=64, patch_size=8, embed_dim=192, depth=6, heads=3,
    use_cls_token=False, pos_embed_type="sincos", norm_eps=1e-6,
)
apply_activation_checkpointing(enc)
ema = EMAEncoder(enc)
pred = MaskedPredictor(
    enc.num_patches, enc_dim=192, pred_dim=192, depth=2, heads=3,
    pos_embed_type="sincos", independent_targets=True,
)
masker = MultiBlock2DMasker(grid_size=enc.grid_size, num_targets=4)
opt = build_optimizer([enc, pred], {"optimizer": "muon", "lr": 1e-3})

images = torch.randn(4, 3, 64, 64)
ctx_idx, tgt_blocks = masker(images.size(0), return_blocks=True)
preds = pred(enc(images, mask_indices=ctx_idx, return_tokens="patches"), ctx_idx, tgt_blocks)
with torch.no_grad():
    targets = ema(images, return_tokens="patches")
loss = sum(
    (p - targets.gather(1, b.unsqueeze(-1).expand(-1, -1, 192))).abs().mean()
    for p, b in zip(preds, tgt_blocks)
)
loss.backward()
opt.step()

# Load exported CleanJepa bundles or official Meta I-JEPA / V-JEPA / V-JEPA 2 weights:
# from cleanjepa import from_pretrained
# enc = from_pretrained("vjepa2-vitl16")  # or "ijepa-vith14-in1k", "vjepa-vitl16"
```

## Layout

```text
cleanjepa/   models, masking, optim, regularizers, systems, planners, data, hub, probes, retrieval
configs/     YAML presets for Image, Video, Multimodal, and World-Model JEPA
recipes/     Explicit training, probing, retrieval, world-model, planning, and benchmark scripts
tests/       Fast CPU tests, one file per area
```

## Learn more

- [ROADMAP.md](https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md) · [CONTRIBUTING.md](https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md) · [MIT License](https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE)

```bibtex
@software{cleanjepa,
  title  = {CleanJepa: Readable JEPAs and Latent World Models in PyTorch},
  author = {{CleanJepa contributors}},
  url    = {https://github.com/HappyFox001/CleanJepa},
  year   = {2026}
}
```
