"""
EvoBoost: Evolutionary Gradient Boosted Oblique Decision Trees
==============================================================

Scikit-Learn compatible gradient boosting framework combining second-order
Taylor closed-form leaf optimization with global evolutionary search over
bivariate oblique split hyperplanes.
"""

from .core._encoder import EvoTargetEncoder
from .core._metrics import (
    BaseLoss,
    BinaryCrossEntropyLoss,
    CustomObjectiveLoss,
    SoftmaxCrossEntropyLoss,
    SquaredErrorLoss,
)
from .models import BaseEvoBoost, EvoBoostClassifier, EvoBoostRegressor

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BaseEvoBoost",
    "EvoBoostClassifier",
    "EvoBoostRegressor",
    "EvoTargetEncoder",
    "BaseLoss",
    "SquaredErrorLoss",
    "BinaryCrossEntropyLoss",
    "SoftmaxCrossEntropyLoss",
    "CustomObjectiveLoss",
]
