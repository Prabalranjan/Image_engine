"""Tolerance-aware numeric predicates.

Floating-point geometry has no equality.  Every comparison in this engine goes
through one of these helpers with an explicit tolerance taken from
:class:`~geometry_engine.config.ToleranceConfig`, so that changing the tolerance
policy changes *every* comparison consistently.

The functions are deliberately tiny and free of hidden state; the value is in
having exactly one definition of "close enough" per concept.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "angle_between",
    "is_close",
    "is_zero",
    "normalise_angle",
    "points_close",
    "quantise",
    "signed_angle_difference",
]


def is_close(a: float, b: float, tol: float) -> bool:
    """``True`` when two scalars are within an absolute tolerance."""
    return abs(a - b) <= tol


def is_zero(value: float, tol: float) -> bool:
    """``True`` when a scalar is indistinguishable from zero at ``tol``."""
    return abs(value) <= tol


def points_close(
    a: tuple[float, float] | NDArray[np.float64],
    b: tuple[float, float] | NDArray[np.float64],
    tol: float,
) -> bool:
    """``True`` when two 2-D points are within ``tol`` Euclidean distance.

    Uses the squared distance to avoid a square root in the hot path; endpoint
    welding calls this for every entity pair in a bucket.
    """
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return (dx * dx + dy * dy) <= tol * tol


def quantise(values: NDArray[np.float64], grid: float) -> NDArray[np.int64]:
    """Snap coordinates onto an integer lattice of spacing ``grid``.

    This is the basis of every O(n) spatial bucketing operation in the engine
    (endpoint welding, duplicate hashing).  Rounding to integers rather than
    truncating keeps the mapping symmetric about zero, so a point at ``-0.004``
    and one at ``+0.004`` land in the same cell for ``grid = 0.01``.

    Args:
        values: Array of shape ``(..., 2)`` (or any shape) of coordinates in mm.
        grid: Cell size in mm; must be positive.

    Returns:
        Integer lattice indices with the same shape as ``values``.
    """
    if grid <= 0.0:
        raise ValueError(f"grid must be > 0 (got {grid})")
    return np.rint(np.asarray(values, dtype=np.float64) / grid).astype(np.int64)


def normalise_angle(angle: float) -> float:
    """Wrap an angle into ``[0, 2*pi)``."""
    two_pi = 2.0 * math.pi
    wrapped = math.fmod(angle, two_pi)
    return wrapped + two_pi if wrapped < 0.0 else wrapped


def signed_angle_difference(a: float, b: float) -> float:
    """Smallest signed rotation taking angle ``a`` to angle ``b``, in ``(-pi, pi]``."""
    diff = math.fmod(b - a + math.pi, 2.0 * math.pi)
    if diff <= 0.0:
        diff += 2.0 * math.pi
    return diff - math.pi


def angle_between(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
) -> float:
    """Unsigned angle in radians between two 2-D vectors, in ``[0, pi]``.

    Uses :func:`math.atan2` on the cross and dot products rather than
    ``arccos(dot / |u||v|)``: the arccos form loses catastrophic precision for
    nearly-parallel vectors, which is exactly the case the acute-angle analyzer
    cares about.
    """
    cross = float(u[0] * v[1] - u[1] * v[0])
    dot = float(u[0] * v[0] + u[1] * v[1])
    return abs(math.atan2(cross, dot))
