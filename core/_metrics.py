"""Backward-compatible shim re-exporting evoboost.core._metrics."""

from evoboost.core._metrics import (
    BaseFitnessEvaluator,
    BaseLoss,
    BinaryCrossEntropyLoss,
    CustomObjectiveLoss,
    RegularizedRMSE,
    SoftmaxCrossEntropyLoss,
    SquaredErrorLoss,
    optimize_population_leaves_jit,
    optimize_tree_leaves_jit,
)

__all__ = [
    "BaseLoss",
    "SquaredErrorLoss",
    "BinaryCrossEntropyLoss",
    "SoftmaxCrossEntropyLoss",
    "CustomObjectiveLoss",
    "optimize_tree_leaves_jit",
    "optimize_population_leaves_jit",
    "BaseFitnessEvaluator",
    "RegularizedRMSE",
]
