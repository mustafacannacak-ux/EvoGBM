"""Core modules for the EvoBoost gradient boosting framework."""

from ._encoder import EvoTargetEncoder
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
    "EvoTargetEncoder",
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
