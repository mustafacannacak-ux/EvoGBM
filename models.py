"""Backward-compatible root shim re-exporting EvoBoost estimators."""

from evoboost.models import BaseEvoBoost, EvoBoostClassifier, EvoBoostRegressor

__all__ = ["BaseEvoBoost", "EvoBoostClassifier", "EvoBoostRegressor"]
