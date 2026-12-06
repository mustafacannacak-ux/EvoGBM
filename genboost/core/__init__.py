"""Core modules for the GenBoost gradient boosting framework."""

from ._encoder import GenTargetEncoder
from ._evolver import PopulationEvolver
from ._genetics import (
    NaNBitFlipMutation,
    NodeSplitMutation,
    ObliqueToggleMutation,
    SmoothingGaussianMutation,
    SoAMatrixCrossover,
    ThresholdGaussianMutation,
    WeightGaussianMutation,
)
from ._metrics import (
    BaseLoss,
    BinaryCrossEntropyLoss,
    CustomObjectiveLoss,
    SoftmaxCrossEntropyLoss,
    SquaredErrorLoss,
)

__all__ = [
    "GenTargetEncoder",
    "PopulationEvolver",
    "BaseLoss",
    "SquaredErrorLoss",
    "BinaryCrossEntropyLoss",
    "SoftmaxCrossEntropyLoss",
    "CustomObjectiveLoss",
    "SoAMatrixCrossover",
    "ThresholdGaussianMutation",
    "WeightGaussianMutation",
    "ObliqueToggleMutation",
    "NaNBitFlipMutation",
    "NodeSplitMutation",
    "SmoothingGaussianMutation",
]
