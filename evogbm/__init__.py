"""
EvoGBM: gradient boosting with oblique (two-feature) splits.

Trees are grown by a genetic search over splits of the form
``w1 * x1 + w2 * x2 >= t``; leaf values use the usual second-order
closed-form solution. The estimators follow the scikit-learn API.
"""

from .core._encoder import EvoTargetEncoder
from .core._metrics import (
    BaseLoss,
    BinaryCrossEntropyLoss,
    CustomObjectiveLoss,
    SoftmaxCrossEntropyLoss,
    SquaredErrorLoss,
)
from .models import BaseEvoGBM, EvoGBMClassifier, EvoGBMRegressor

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BaseEvoGBM",
    "EvoGBMClassifier",
    "EvoGBMRegressor",
    "EvoTargetEncoder",
    "BaseLoss",
    "SquaredErrorLoss",
    "BinaryCrossEntropyLoss",
    "SoftmaxCrossEntropyLoss",
    "CustomObjectiveLoss",
]
