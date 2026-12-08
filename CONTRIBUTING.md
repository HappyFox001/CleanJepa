# Contributing to CleanJepa

Thanks for your interest in contributing to **CleanJepa**!

## Development Setup

```bash
git clone https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa
pip install -e ".[dev,wm]"
```

Optional extras (`vision`, `video`, `multimodal`, `wm`, `kernels`, `logging`, `dev`) are defined
in `pyproject.toml`.

## Guidelines

1. **Two-layer dependency policy**: The modeling core (`models/`, `masking/`, `optim/`,
   `regularizers/`, `planners/`, `probes.py`, `retrieval.py`) must remain strictly pure PyTorch
   (`torch` only — no `einops`, no third-party ML frameworks). Lightweight universal infrastructure
   (`safetensors`, `huggingface_hub`, `pyyaml`, `numpy`) ships in core package dependencies; heavy
   or modality-specific dependencies belong in `pyproject.toml` optional extras and must be
   imported lazily.
2. **Minimal effective change & prompt pruning**: Make the minimal effective change for every task;
   do not add speculative abstractions or duplicate helpers. When a unified module or recipe
   supersedes an older script or code path, prune the redundant code and update tests and CI
   promptly.
3. **Keep recipes readable**: Files in `recipes/` should remain flat, explicit PyTorch scripts
   without hidden Trainer abstractions, using typed dataclass configs + YAML presets (`configs/`)
   for new recipes.
4. **Add tests**: Every new module or recipe should come with a fast CPU test in `tests/`, in the
   file for its area (`test_models.py`, `test_masking.py`, `test_optim.py`, `test_regularizers.py`,
   `test_eval_probe.py`, ...). Shared helpers live in `tests/helpers.py`. Prefer known-answer tests
   (closed forms, exact dynamics, hand-computed values) over shape checks.
5. **Lint & test before opening a PR**:
   ```bash
   ruff check .
   pytest -v
   git diff --check
   ```
6. **Commit messages**: Follow [Conventional Commits](https://www.conventionalcommits.org/)
   (`feat(reg): add ...`, `fix(models): ...`, `docs: ...`), imperative subject ≤ 72 chars.

## Adding a method

1. **Building blocks** go in `cleanjepa/` (models in `models/`, maskers in `masking/`, optimizers
   in `optim/`, losses in `regularizers/`, planners in `planners/`, evaluation in `probes.py` /
   `retrieval.py`). Document tensor shapes and cite the paper in the module docstring.
2. **Training** goes in a flat recipe in `recipes/` (or a YAML preset in `configs/` for an existing
   unified recipe like `pretrain_image.py`, `pretrain_video.py`, or `pretrain_multimodal.py`) with
   an explicit loop, exact resume (`config_mismatches` / `check_resume`), per-epoch seeding,
   provenance, and held-out validation.
3. **Fidelity**: compare every setting with the official code and config. List each remaining
   difference in the recipe or module docstring.
4. **Tests**: add a CPU test for the module and an end-to-end test for the recipe, including exact
   resume where the recipe supports it.

## Reporting results

Numbers in the README or a PR must be reproducible from the repository:

- Use the `cleanjepa.result/v1` format (`cleanjepa.results.make_result`), which records the config,
  the dataset fingerprint, and the commit.
- Evaluate on held-out data/episodes and include a baseline (for example `random/knn_top1` /
  `random/linear_top1` / `random/attentive_top1` from `eval_probe.py`, `random/i2t_r1` /
  `random/zeroshot_top1` from `eval_retrieval.py`, or `random/success_rate` from `eval_plan.py`).
  How many seeds to run is up to you; `recipes/summarize_results.py` reports mean ± 95% CI when
  there are several.
- State the dataset, epochs, seeds used, and evaluation protocol next to the number. Never commit
  placeholder results.
- Time speed with `recipes/bench_speed.py` and report the GPU and software versions it records.
