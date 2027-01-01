"""Numba compilation helper shared by the kernel modules."""

from numba import njit


def cached_njit(**options):
    """``numba.njit`` with the on-disk cache, or without it if no cache dir is writable.

    Numba raises ``RuntimeError`` at decoration time when neither the package
    directory nor the user cache directory can be written (read-only containers,
    locked-down services). Importing the package must still work there.
    """

    def decorate(func):
        try:
            return njit(cache=True, **options)(func)
        except RuntimeError:
            return njit(**options)(func)

    return decorate
