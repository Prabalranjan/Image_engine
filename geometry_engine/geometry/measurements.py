"""Vectorised measurement primitives operating on polylines.

Everything here takes an ``(N, 2)`` float64 array and returns a scalar or a
small array.  There are no Python-level loops over vertices: a traced bitmap
routinely produces 100,000+ points and per-vertex Python would dominate runtime.

These functions are intentionally free of any notion of *tolerance policy* — the
caller supplies thresholds.  That keeps them pure and trivially testable.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "centroid",
    "close_ring",
    "cumulative_length",
    "drop_consecutive_duplicates",
    "interior_angles",
    "is_counter_clockwise",
    "polygon_area",
    "polyline_length",
    "resample_by_arclength",
    "signed_area",
]


def drop_consecutive_duplicates(points: NDArray[np.float64], tol: float) -> NDArray[np.float64]:
    """Remove vertices that coincide with their predecessor.

    Repeated vertices arise constantly: from welding two entities that share an
    endpoint, from chained curve flattening, and from CAD exporters that emit a
    ``LWPOLYLINE`` closing vertex on top of the start vertex.  They break angle
    computations (zero-length edge -> undefined direction) and inflate memory.

    Args:
        points: ``(N, 2)`` array.
        tol: Points closer than this are considered the same vertex.

    Returns:
        A view or copy with consecutive duplicates removed; the first and last
        vertices are always preserved even when equal (a closed ring's wrap
        vertex is meaningful and is stripped explicitly elsewhere).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return pts
    deltas = np.diff(pts, axis=0)
    keep = np.ones(pts.shape[0], dtype=bool)
    keep[1:] = np.hypot(deltas[:, 0], deltas[:, 1]) > tol
    keep[-1] = True  # never drop the terminal vertex
    return pts[keep]


def close_ring(points: NDArray[np.float64], tol: float) -> NDArray[np.float64]:
    """Ensure a ring's first vertex is repeated at the end, as Shapely requires."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return pts
    if np.hypot(*(pts[0] - pts[-1])) > tol:
        return np.vstack([pts, pts[0]])
    pts = pts.copy()
    pts[-1] = pts[0]  # snap exactly; Shapely rejects "almost closed" rings
    return pts


def polyline_length(points: NDArray[np.float64]) -> float:
    """Total length of an open polyline, in millimetres."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    deltas = np.diff(pts, axis=0)
    return float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())


def cumulative_length(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Arc length at each vertex, starting from ``0.0``.

    Shape is ``(N,)`` for an ``(N, 2)`` input.  Used to resample a contour at
    uniform spacing for thin-region probing.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    step = np.hypot(deltas[:, 0], deltas[:, 1]) if deltas.size else np.zeros(0)
    return np.concatenate([[0.0], np.cumsum(step)])


def signed_area(points: NDArray[np.float64]) -> float:
    """Signed area of a closed ring via the shoelace formula.

    The **sign carries topological meaning** and must not be discarded:
    anticlockwise (positive) rings bound material, clockwise (negative) rings
    bound holes.  That convention is what lets the topology builder distinguish a
    part from a cut-out without any point-in-polygon tests.

    Args:
        points: ``(N, 2)`` ring vertices.  The closing vertex may be present or
            absent; both give the same answer.

    Returns:
        Signed area in square millimetres; positive when anticlockwise.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    # np.roll implements the wrap-around term without materialising a closed copy.
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_area(points: NDArray[np.float64]) -> float:
    """Unsigned area of a closed ring, in square millimetres."""
    return abs(signed_area(points))


def is_counter_clockwise(points: NDArray[np.float64]) -> bool:
    """``True`` when the ring winds anticlockwise (positive signed area)."""
    return signed_area(points) > 0.0


def centroid(points: NDArray[np.float64]) -> tuple[float, float]:
    """Area centroid of a closed ring.

    Falls back to the vertex mean for degenerate rings (zero area), so callers
    always receive a usable location for reporting where a defect lives.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return (0.0, 0.0)
    if pts.shape[0] < 3:
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))

    x, y = pts[:, 0], pts[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = 0.5 * float(cross.sum())
    if abs(area) < 1e-12:
        return (float(x.mean()), float(y.mean()))
    cx = float(((x + x_next) * cross).sum()) / (6.0 * area)
    cy = float(((y + y_next) * cross).sum()) / (6.0 * area)
    return (cx, cy)


def interior_angles(points: NDArray[np.float64], closed: bool) -> NDArray[np.float64]:
    """Turn angle at each vertex, in radians.

    The value returned is the angle *between the two incident edges* — ``pi``
    for a straight run, approaching ``0`` for a hairpin.  The acute-angle
    analyzer uses it to find corners that trap heat during cutting.

    Args:
        points: ``(N, 2)`` vertices with no consecutive duplicates.
        closed: When ``True`` the first and last vertices are treated as
            adjacent and every vertex gets an angle; otherwise the two endpoints
            are excluded and the result has length ``N - 2``.

    Returns:
        Array of angles in ``[0, pi]``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if closed and pts.shape[0] > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if pts.shape[0] < 3:
        return np.zeros(0, dtype=np.float64)

    if closed:
        previous = np.roll(pts, 1, axis=0)
        following = np.roll(pts, -1, axis=0)
        current = pts
    else:
        previous, current, following = pts[:-2], pts[1:-1], pts[2:]

    incoming = previous - current
    outgoing = following - current
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = incoming[:, 0] * outgoing[:, 0] + incoming[:, 1] * outgoing[:, 1]
    # atan2 rather than arccos(dot/|a||b|): arccos loses precision precisely for
    # the near-parallel vectors that produce the sharp corners we care about.
    return np.abs(np.arctan2(cross, dot))


def resample_by_arclength(
    points: NDArray[np.float64],
    spacing: float,
    max_samples: int = 20000,
) -> NDArray[np.float64]:
    """Resample a polyline at approximately uniform arc-length spacing.

    Thin-region probing casts rays from sample points along a contour.  Sampling
    the raw vertices would over-sample dense curve regions and under-sample long
    straight runs, biasing the reported minimum thickness towards wherever the
    exporter happened to place vertices.

    Args:
        points: ``(N, 2)`` polyline.
        spacing: Target distance between samples, in millimetres.
        max_samples: Hard ceiling, so a 2-metre contour at 0.1 mm spacing cannot
            allocate 20 million points.

    Returns:
        ``(M, 2)`` resampled points, including both endpoints.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 2 or spacing <= 0.0:
        return pts

    distances = cumulative_length(pts)
    total = float(distances[-1])
    if total <= 0.0:
        return pts[:1]

    count = min(max_samples, max(2, int(np.ceil(total / spacing)) + 1))
    targets = np.linspace(0.0, total, count)
    return np.column_stack(
        (
            np.interp(targets, distances, pts[:, 0]),
            np.interp(targets, distances, pts[:, 1]),
        )
    )
