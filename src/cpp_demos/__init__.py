from __future__ import annotations

from ._native import load_native

_native = load_native()

Matrix = _native.Matrix
cross_correlate2d = _native.cross_correlate2d

__all__ = ["Matrix", "cross_correlate2d"]
