# CleanJepa Roadmap

## Goal

CleanJepa aims to be the nanoGPT of JEPAs: a small, readable, hackable base library that follows
the mainstream JEPA approaches and runs a published benchmark end to end.

It is built on three principles:

1. **Lightweight**: `pip install cleanjepa` needs only PyTorch, and each recipe reads top to bottom
   in one sitting.
2. **Reusable**: encoders, predictors, regularizers, planners, and evaluation tools work on their
   own, outside the recipes.
3. **Fast but readable**: speedups come from PyTorch-native techniques that a researcher can read
   and undo, not from serving-engine infrastructure.

The mainstream approaches it follows are action-conditioned latent world models (LeWM with SIGReg,
and related variants such as DINO-WM-style frozen features and LpWM) and representation JEPAs
(I-JEPA, V-JEPA).

## Directions

The roadmap is a set of directions that are all iterated continuously, not a sequence of stages.
Any direction can move at any time; each change is small and finished by the standard in its row.

| Direction | Covers | A change is done when |
|---|---|---|
| Methods | The mainstream JEPA approaches (LeWM, LpWM, DINO-WM-style features, I-JEPA, V-JEPA, token predictors) and new ones as they appear | Its paper is cited in the module docstring, its recipe docstring lists the differences from the official code, and it has an end-to-end test |
| Fidelity | Agreement with the papers and the official code | It has a known-answer test or a numerical comparison against the official implementation |
| Correctness | Training logic, resume, checkpoint compatibility | It has a regression test that fails on the bug it guards against |
| Performance | PyTorch-native speedups that a researcher can read and undo | It has an equivalence test and before/after timings from `recipes/bench_speed.py` |
| Evaluation and environments | Runtime environments (the toy square world, Grid9), planning protocols, and published benchmarks | Its protocol is defined in code and its results are written in the `cleanjepa.result/v1` format |
| Tooling | Paper presets, a light configuration layer, launch and sweep helpers, a results table | Recipes keep their explicit training loops, and every reported result re-runs from one command |

Serving or inference-engine infrastructure, in the style of vLLM or SGLang, is out of scope.
