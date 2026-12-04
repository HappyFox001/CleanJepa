# Contributing to CleanJepa

Thanks for your interest in contributing to **CleanJepa**!

## Development Setup

```bash
git clone https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa
pip install -e ".[dev,wm]"
```

## Guidelines

1. **Keep core dependencies minimal**: `cleanjepa/` must stay pure PyTorch (`torch` only). Put dataset/logging extras in `pyproject.toml` optional dependencies.
2. **Keep recipes readable**: Files in `recipes/` should remain flat, explicit PyTorch training scripts without hidden Trainer abstractions.
3. **Add tests**: Every new module or regularizer should come with a fast CPU test in `tests/`, in the file for its area (`test_models.py`, `test_regularizers.py`, `test_planners.py`, ...). Shared helpers live in `tests/helpers.py`. Prefer known-answer tests (closed forms, exact dynamics, hand-computed values) over shape checks.
4. **Lint & test before opening a PR**:
   ```bash
   ruff check .
   pytest -v
   ```
5. **Commit messages**: Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat(reg): add ...`, `fix(models): ...`, `docs: ...`).

## Adding a method

1. **Building blocks** go in `cleanjepa/` (a model in `models/`, a loss in `regularizers/`, a planner in `planners/`). Document tensor shapes and cite the paper in the module docstring.
2. **Training** goes in a single recipe in `recipes/` with an explicit loop. Follow `train_wm.py` for resume (`check_resume`), per-epoch seeding, provenance, and held-out validation.
3. **Fidelity**: compare every setting with the official code and config. List each remaining difference in the recipe or module docstring.
4. **Tests**: add a CPU test for the module and an end-to-end test for the recipe, including exact resume where the recipe supports it.

## Reporting results

Numbers in the README or a PR must be reproducible from the repository:

- Use the `cleanjepa.result/v1` format (`cleanjepa.results.make_result`), which records the config, the dataset fingerprint, and the commit.
- Evaluate on held-out episodes and include a baseline (for example the random-action success rate `random/success_rate` that `eval_plan.py` reports on the same tasks). How many seeds to run is up to you; `recipes/summarize_results.py` reports mean ± 95% CI when there are several.
- State the dataset, epochs, seeds used, and evaluation protocol next to the number. Never commit placeholder results.
- Time speed with `recipes/bench_speed.py` and report the GPU and software versions it records.
