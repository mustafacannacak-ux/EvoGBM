"""Backward-compatible root shim re-exporting EvoGBM estimators."""

from evogbm.models import BaseEvoGBM, EvoGBMClassifier, EvoGBMRegressor

__all__ = ["BaseEvoGBM", "EvoGBMClassifier", "EvoGBMRegressor"]
