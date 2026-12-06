"""Backward-compatible shim re-exporting genboost.core._cuda_engine."""

from genboost.core._cuda_engine import CUDA_AVAILABLE, GenCudaEngine

__all__ = ["CUDA_AVAILABLE", "GenCudaEngine"]
