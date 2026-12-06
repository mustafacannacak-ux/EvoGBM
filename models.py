"""Backward-compatible root shim re-exporting GenBoost estimators."""

from genboost.models import BaseGenBoost, GenBoostClassifier, GenBoostRegressor

__all__ = ["BaseGenBoost", "GenBoostClassifier", "GenBoostRegressor"]
