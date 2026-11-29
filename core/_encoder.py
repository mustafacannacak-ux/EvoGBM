"""Backward-compatible shim re-exporting evoboost.core._encoder."""

from evoboost.core._encoder import EvoTargetEncoder, _ordered_cumsum_jit

__all__ = ["EvoTargetEncoder", "_ordered_cumsum_jit"]
