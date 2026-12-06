"""Backward-compatible shim re-exporting evogbm.core._cuda_engine."""

from evogbm.core._cuda_engine import CUDA_AVAILABLE, EvoCudaEngine

__all__ = ["CUDA_AVAILABLE", "EvoCudaEngine"]
