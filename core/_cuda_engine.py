"""Backward-compatible shim re-exporting evoboost.core._cuda_engine."""

from evoboost.core._cuda_engine import CUDA_AVAILABLE, EvoCudaEngine

__all__ = ["CUDA_AVAILABLE", "EvoCudaEngine"]
