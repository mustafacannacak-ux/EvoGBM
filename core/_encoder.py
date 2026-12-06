"""Backward-compatible shim re-exporting evogbm.core._encoder."""

from evogbm.core._encoder import EvoTargetEncoder, _ordered_cumsum_jit

__all__ = ["EvoTargetEncoder", "_ordered_cumsum_jit"]
