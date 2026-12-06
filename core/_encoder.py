"""Backward-compatible shim re-exporting genboost.core._encoder."""

from genboost.core._encoder import GenTargetEncoder, _ordered_cumsum_jit

__all__ = ["GenTargetEncoder", "_ordered_cumsum_jit"]
