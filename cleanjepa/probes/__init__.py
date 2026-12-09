"""Frozen-representation evaluation: feature extraction, kNN, linear, attentive, and dense probes."""

from __future__ import annotations

from cleanjepa.probes.classification import (
    AttentiveProbe,
    attentive_probe_evaluate,
    knn_evaluate,
    linear_probe_evaluate,
)
from cleanjepa.probes.dense import (
    DenseLinearProbe,
    eval_dense_probe,
    train_dense_probe,
)
from cleanjepa.probes.extract import (
    extract_features,
    extract_patch_grids,
    extract_token_features,
)

__all__ = [
    "AttentiveProbe",
    "DenseLinearProbe",
    "attentive_probe_evaluate",
    "eval_dense_probe",
    "extract_features",
    "extract_patch_grids",
    "extract_token_features",
    "knn_evaluate",
    "linear_probe_evaluate",
    "train_dense_probe",
]
