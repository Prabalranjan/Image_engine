"""Fit a traced polyline to exact CAD primitives: lines, circular arcs, curves.

This is the stage that turns "noisy polyline" into "manufacturing accuracy."
Every primitive produced here is a
:class:`~geometry_engine.geometry.primitives.Segment` from the same module the
SVG/DXF readers use -- no parallel curve representation exists anywhere in this
package.

Continuity by construction
---------------------------
Consecutive fitted segments must share an exact endpoint, or a Path silently
develops a hairline notch at every join. Rather than fit each chunk freely and
hope the endpoints land close enough, every fit here is *anchored*: a ``Line``
trivially starts and ends at the given points; a circular arc is fit as a circle
constrained to pass through the two given endpoints exactly (one free
parameter: how far the centre sits off the chord, i.e. the bulge); a cubic
Bezier fixes its own start/end control points and only searches for the two
interior ones. In every case the join is exact, not merely close.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, minimize_scalar

from ..config import EngineConfig
from ..geometry.primitives import Arc, CubicBezier, Line, Point2, Segment

__all__ = ["fit_contour"]

#: Points closer together than this are treated as duplicates and dropped
#: before fitting; they carry no shape information and destabilise tangent
#: estimation for the Bezier fallback.
_DEDUPE_TOL = 1e-6

#: Minimum points for a whole-ring circle attempt to be worth making.
_MIN_CIRCLE_POINTS = 10


def fit_contour(points_mm: NDArray[np.float64], config: EngineConfig) -> tuple[Segment, ...]:
    """Fit a closed traced polyline to a sequence of exact segments.

    Args:
        points_mm: ``(N, 2)`` closed ring in millimetres (first point not
            repeated at the end). Must have at least three distinct vertices.
        config: Effective configuration; consults ``config.imaging`` only.

    Returns:
        A non-empty tuple of segments whose ``start``/``end`` chain exactly
        around a closed loop.
    """
    points = _dedupe_closed(points_mm, _DEDUPE_TOL)
    if points.shape[0] < 3:
        raise ValueError("fit_contour requires at least three distinct vertices")

    tol = config.imaging.fit_tolerance_mm
    angle_threshold = math.radians(config.imaging.corner_angle_threshold_deg)

    whole_circle = _fit_whole_ring_circle(points, tol)
    if whole_circle is not None:
        return (whole_circle,)

    corners = _dominant_points(points, angle_threshold)
    if len(corners) < 2:
        corners = _even_split(points, 4)

    segments: list[Segment] = []
    count = len(corners)
    for k in range(count):
        start_idx = corners[k]
        end_idx = corners[(k + 1) % count]
        chunk = _ring_slice(points, start_idx, end_idx)
        segments.extend(_fit_chunk(chunk, tol))
    return _merge_adjacent(segments, tol)


def _merge_adjacent(segments: list[Segment], tol: float) -> tuple[Segment, ...]:
    """Fuse consecutive Lines/Arcs that are really one primitive, split only
    because dominant-point detection over-segmented it.

    Corner detection works per-cluster and can legitimately flag two points a
    few vertices apart on what is, geometrically, a single straight run or a
    single circular arc. Left unmerged, a clean rectangle traces as a dozen
    collinear lines instead of four -- correct, but exactly the "noisy
    polyline" outcome the brief asks to avoid. Merging is conservative: it only
    fuses a pair when the *combined* run still fits within ``tol``, so it can
    never hide a real corner.
    """
    if len(segments) <= 1:
        return tuple(segments)

    current = list(segments)
    changed = True
    while changed and len(current) > 1:
        changed = False
        result: list[Segment] = []
        count = len(current)
        i = 0
        while i < count:
            segment = current[i]
            if i == count - 1 and result:
                # Wrap-around: try fusing the last segment into the first.
                fused = _try_fuse(segment, result[0], tol)
                if fused is not None:
                    result[0] = fused
                    changed = True
                    i += 1
                    continue
            elif i + 1 < count:
                fused = _try_fuse(segment, current[i + 1], tol)
                if fused is not None:
                    result.append(fused)
                    changed = True
                    i += 2
                    continue
            result.append(segment)
            i += 1
        current = result
    return tuple(current)


def _try_fuse(a: Segment, b: Segment, tol: float) -> Segment | None:
    """Fuse two adjacent segments into one, or return ``None`` if they aren't
    the same primitive (or the fused version would not fit within tol)."""
    if isinstance(a, Line) and isinstance(b, Line):
        chunk = np.array([[a.start.x, a.start.y], [a.end.x, a.end.y], [b.end.x, b.end.y]])
        if _max_perpendicular_deviation(chunk) <= tol:
            return Line(a.start, b.end)
        return None

    if isinstance(a, Arc) and isinstance(b, Arc) and a.is_circular and b.is_circular:
        if abs(a.rx - b.rx) > tol or a.center.distance_to(b.center) > tol:
            return None
        return Arc(
            center=a.center,
            rx=a.rx,
            ry=a.ry,
            rotation=a.rotation,
            start_angle=a.start_angle,
            sweep_angle=a.sweep_angle + b.sweep_angle,
        )

    return None


# --------------------------------------------------------------------------- #
# Whole-ring circle (the common "traced circle/hole" fast path)
# --------------------------------------------------------------------------- #
def _fit_whole_ring_circle(points: NDArray[np.float64], tol: float) -> Segment | None:
    if points.shape[0] < _MIN_CIRCLE_POINTS:
        return None

    center, radius = _fit_circle_unconstrained(points)
    if center is None or not math.isfinite(radius) or radius <= 0.0:
        return None

    residual = np.hypot(points[:, 0] - center[0], points[:, 1] - center[1]) - radius
    if float(np.max(np.abs(residual))) > tol:
        return None

    return Arc.full_circle(Point2(float(center[0]), float(center[1])), float(radius))


def _fit_circle_unconstrained(points: NDArray[np.float64]) -> tuple[NDArray[np.float64] | None, float]:
    """Algebraic (Kasa) circle fit refined to a geometric least-squares fit."""
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([x, y, np.ones_like(x)])
    rhs = x**2 + y**2
    try:
        solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None, math.nan

    cx, cy = solution[0] / 2.0, solution[1] / 2.0
    radius_sq = solution[2] + cx**2 + cy**2
    if radius_sq <= 0.0:
        return None, math.nan
    radius0 = math.sqrt(radius_sq)

    def residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.hypot(x - params[0], y - params[1]) - params[2]

    fit = least_squares(residuals, x0=[cx, cy, radius0])
    center = fit.x[:2]
    radius = float(fit.x[2])
    return center, radius


# --------------------------------------------------------------------------- #
# Dominant-point (corner) detection
# --------------------------------------------------------------------------- #
def _dominant_points(points: NDArray[np.float64], angle_threshold: float) -> list[int]:
    """Indices of high-curvature vertices, one per cluster of nearby candidates."""
    n = points.shape[0]
    step = max(1, min(8, n // 30))

    prev_pts = np.roll(points, step, axis=0)
    next_pts = np.roll(points, -step, axis=0)
    v1 = points - prev_pts
    v2 = next_pts - points
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    turning = np.abs(np.arctan2(cross, dot))

    candidates = np.flatnonzero(turning >= angle_threshold)
    if candidates.size == 0:
        return []

    groups = _cluster_circular_indices(candidates.tolist(), n, gap=step)
    chosen = [max(group, key=lambda idx: turning[idx]) for group in groups]
    return sorted(chosen)


def _cluster_circular_indices(candidates: list[int], n: int, gap: int) -> list[list[int]]:
    """Group indices into a mod-``n`` ring into runs no further apart than ``gap``."""
    groups: list[list[int]] = [[candidates[0]]]
    for idx in candidates[1:]:
        if idx - groups[-1][-1] <= gap:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    if len(groups) > 1 and (n - groups[-1][-1] + groups[0][0]) <= gap:
        groups[0] = groups[-1] + groups[0]
        groups.pop()
    return groups


def _even_split(points: NDArray[np.float64], count: int) -> list[int]:
    n = points.shape[0]
    count = min(count, n)
    return sorted({round(i * n / count) % n for i in range(count)})


def _ring_slice(points: NDArray[np.float64], start_idx: int, end_idx: int) -> NDArray[np.float64]:
    """Points from ``start_idx`` to ``end_idx`` inclusive, wrapping if needed."""
    if end_idx == start_idx:
        return np.vstack([points[start_idx:], points[: start_idx + 1]])
    if end_idx > start_idx:
        return points[start_idx : end_idx + 1]
    return np.vstack([points[start_idx:], points[: end_idx + 1]])


# --------------------------------------------------------------------------- #
# Per-chunk fitting: line -> constrained arc -> cubic Bezier fallback
# --------------------------------------------------------------------------- #
#: Bound on adaptive subdivision depth: a tangent-continuous line/arc join (a
#: rounded corner, most commonly) has no curvature spike for dominant-point
#: detection to find, so it is discovered here instead, by recursively
#: splitting wherever a single primitive does not fit within tolerance.
_MAX_SPLIT_DEPTH = 8


def _fit_chunk(chunk: NDArray[np.float64], tol: float, depth: int = 0) -> list[Segment]:
    start = Point2(float(chunk[0, 0]), float(chunk[0, 1]))
    end = Point2(float(chunk[-1, 0]), float(chunk[-1, 1]))

    if chunk.shape[0] <= 2:
        return [Line(start, end)]

    if _max_perpendicular_deviation(chunk) <= tol:
        return [Line(start, end)]

    arc = _fit_constrained_arc(chunk, start, end, tol)
    if arc is not None:
        return [arc]

    bezier = _fit_cubic_bezier(chunk, start, end)
    if _max_bezier_deviation(chunk, bezier) <= tol or chunk.shape[0] <= 4 or depth >= _MAX_SPLIT_DEPTH:
        return [bezier]

    split = _worst_deviation_index(chunk)
    if split <= 0 or split >= chunk.shape[0] - 1:
        return [bezier]

    # Share the split point between both halves so the two results still join
    # exactly; each half is refit from scratch rather than reusing the failed
    # whole-chunk fit.
    left = _fit_chunk(chunk[: split + 1], tol, depth + 1)
    right = _fit_chunk(chunk[split:], tol, depth + 1)
    return left + right


def _max_bezier_deviation(chunk: NDArray[np.float64], bezier: CubicBezier) -> float:
    """Max distance from each traced point to the nearest sampled curve point.

    A coarse but adequate proxy for true point-to-curve distance: the fitted
    Bezier is sampled far denser than the traced chunk, so the nearest sample is
    within a negligible fraction of ``tol`` of the true closest point.
    """
    samples = bezier.discretize(1e-3)
    deltas = chunk[:, None, :] - samples[None, :, :]
    dist = np.hypot(deltas[..., 0], deltas[..., 1])
    return float(np.max(np.min(dist, axis=1)))


def _worst_deviation_index(chunk: NDArray[np.float64]) -> int:
    """Index of the traced point furthest from the chord -- the natural place
    to split when a single primitive cannot represent the whole chunk."""
    start, end = chunk[0], chunk[-1]
    chord = end - start
    length = float(np.hypot(*chord))
    if length < 1e-9:
        return chunk.shape[0] // 2
    cross = chord[0] * (chunk[:, 1] - start[1]) - chord[1] * (chunk[:, 0] - start[0])
    return int(np.argmax(np.abs(cross)))


def _max_perpendicular_deviation(chunk: NDArray[np.float64]) -> float:
    """Max distance of interior points from the chord between the chunk's ends."""
    start, end = chunk[0], chunk[-1]
    chord = end - start
    length = float(np.hypot(*chord))
    if length < 1e-9:
        return float(np.max(np.hypot(*(chunk[1:-1] - start).T))) if chunk.shape[0] > 2 else 0.0

    interior = chunk[1:-1]
    if interior.shape[0] == 0:
        return 0.0
    # Perpendicular distance via the 2-D cross product magnitude over chord length.
    cross = chord[0] * (interior[:, 1] - start[1]) - chord[1] * (interior[:, 0] - start[0])
    return float(np.max(np.abs(cross)) / length)


def _fit_constrained_arc(
    chunk: NDArray[np.float64], start: Point2, end: Point2, tol: float
) -> Arc | None:
    """Fit a circular arc whose start/end are exactly the given anchor points.

    The circle's centre must lie on the perpendicular bisector of the chord, so
    the only free parameter is ``h``, the signed offset of the centre from the
    chord midpoint. That collapses what would otherwise be a 3-parameter circle
    fit to a 1-D search, and -- more importantly -- guarantees the fitted arc
    passes through ``start`` and ``end`` exactly rather than approximately.
    """
    p0 = np.array([start.x, start.y])
    p1 = np.array([end.x, end.y])
    chord = p1 - p0
    chord_len = float(np.hypot(*chord))
    if chord_len < 1e-9:
        return None

    midpoint = (p0 + p1) / 2.0
    normal = np.array([-chord[1], chord[0]]) / chord_len
    half_chord = chord_len / 2.0
    interior = chunk[1:-1]
    if interior.shape[0] == 0:
        return None

    def center_radius(h: float) -> tuple[NDArray[np.float64], float]:
        center = midpoint + h * normal
        radius = math.hypot(h, half_chord)
        return center, radius

    def objective(h: float) -> float:
        center, radius = center_radius(h)
        residual = np.hypot(interior[:, 0] - center[0], interior[:, 1] - center[1]) - radius
        return float(np.sum(residual**2))

    initial_h = _initial_bulge_guess(p0, p1, chunk[len(chunk) // 2], midpoint, normal)
    bracket_scale = max(chord_len, abs(initial_h) * 2.0, 1e-6)
    result = minimize_scalar(
        objective,
        bounds=(-10.0 * bracket_scale, 10.0 * bracket_scale),
        method="bounded",
    )
    if not result.success:
        return None

    center, radius = center_radius(float(result.x))
    if not math.isfinite(radius) or radius <= 0.0:
        return None

    residual = np.hypot(interior[:, 0] - center[0], interior[:, 1] - center[1]) - radius
    if float(np.max(np.abs(residual))) > tol:
        return None

    start_angle = math.atan2(p0[1] - center[1], p0[0] - center[0])
    end_angle = math.atan2(p1[1] - center[1], p1[0] - center[0])
    mid = chunk[len(chunk) // 2]
    mid_angle = math.atan2(mid[1] - center[1], mid[0] - center[0])
    sweep = _resolve_sweep(start_angle, end_angle, mid_angle)

    return Arc(
        center=Point2(float(center[0]), float(center[1])),
        rx=radius,
        ry=radius,
        rotation=0.0,
        start_angle=start_angle,
        sweep_angle=sweep,
    )


def _initial_bulge_guess(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    mid_point: NDArray[np.float64],
    midpoint: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> float:
    """Starting ``h`` for the bulge search, from the 3-point circle through the
    chunk's middle sample -- far cheaper than a blind search and accurate enough
    that the bounded optimiser converges in a handful of evaluations."""
    center = _circle_through_three_points(p0, mid_point, p1)
    if center is None:
        return float(np.dot(mid_point - midpoint, normal))
    return float(np.dot(center - midpoint, normal))


def _circle_through_three_points(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-9:
        return None
    a_sq, b_sq, c_sq = a[0] ** 2 + a[1] ** 2, b[0] ** 2 + b[1] ** 2, c[0] ** 2 + c[1] ** 2
    ux = (a_sq * (b[1] - c[1]) + b_sq * (c[1] - a[1]) + c_sq * (a[1] - b[1])) / d
    uy = (a_sq * (c[0] - b[0]) + b_sq * (a[0] - c[0]) + c_sq * (b[0] - a[0])) / d
    return np.array([ux, uy])


def _resolve_sweep(start_angle: float, end_angle: float, mid_angle: float) -> float:
    """Signed sweep from ``start_angle`` to ``end_angle`` that passes through
    ``mid_angle`` in between, matching the traced point order."""
    two_pi = 2.0 * math.pi
    delta_end = (end_angle - start_angle) % two_pi
    delta_mid = (mid_angle - start_angle) % two_pi
    if delta_mid <= delta_end:
        return delta_end if delta_end > 1e-9 else two_pi
    return delta_end - two_pi


# --------------------------------------------------------------------------- #
# Cubic Bezier fallback (Schneider-style, fixed endpoints, fit interior control points)
# --------------------------------------------------------------------------- #
def _fit_cubic_bezier(chunk: NDArray[np.float64], start: Point2, end: Point2) -> CubicBezier:
    p0 = np.array([start.x, start.y])
    p3 = np.array([end.x, end.y])

    deltas = np.diff(chunk, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = cumulative[-1]
    u = cumulative / total if total > 1e-9 else np.linspace(0.0, 1.0, chunk.shape[0])

    t1 = _estimate_tangent(chunk, from_start=True)
    t2 = _estimate_tangent(chunk, from_start=False)

    one_minus_u = 1.0 - u
    a1 = 3.0 * one_minus_u**2 * u
    a2 = 3.0 * one_minus_u * u**2
    baseline = (
        (one_minus_u**3 + 3.0 * one_minus_u**2 * u)[:, None] * p0
        + (3.0 * one_minus_u * u**2 + u**3)[:, None] * p3
    )
    residual = chunk - baseline

    a0_vec = a1[:, None] * t1
    a1_vec = a2[:, None] * t2
    c00 = float(np.sum(a0_vec * a0_vec))
    c01 = float(np.sum(a0_vec * a1_vec))
    c11 = float(np.sum(a1_vec * a1_vec))
    x0 = float(np.sum(a0_vec * residual))
    x1 = float(np.sum(a1_vec * residual))

    chord_len = float(np.hypot(*(p3 - p0)))
    fallback_alpha = max(chord_len / 3.0, 1e-6)

    determinant = c00 * c11 - c01 * c01
    if abs(determinant) < 1e-9:
        alpha1 = alpha2 = fallback_alpha
    else:
        alpha1 = (x0 * c11 - x1 * c01) / determinant
        alpha2 = (c00 * x1 - c01 * x0) / determinant
        if alpha1 <= 1e-6 or alpha2 <= 1e-6:
            alpha1 = alpha2 = fallback_alpha

    control1 = p0 + alpha1 * t1
    control2 = p3 + alpha2 * t2
    return CubicBezier(
        start,
        Point2(float(control1[0]), float(control1[1])),
        Point2(float(control2[0]), float(control2[1])),
        end,
    )


def _estimate_tangent(chunk: NDArray[np.float64], *, from_start: bool) -> NDArray[np.float64]:
    """Unit tangent pointing from the anchor endpoint into the curve's interior."""
    sample_count = min(3, chunk.shape[0] - 1)
    if from_start:
        direction = chunk[sample_count] - chunk[0]
    else:
        direction = chunk[-1 - sample_count] - chunk[-1]
    length = float(np.hypot(*direction))
    if length < 1e-9:
        return np.array([1.0, 0.0])
    return direction / length


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dedupe_closed(points: NDArray[np.float64], tol: float) -> NDArray[np.float64]:
    """Drop consecutive (circularly) duplicate points from a closed ring."""
    if points.shape[0] < 2:
        return points
    keep = [0]
    for i in range(1, points.shape[0]):
        if np.hypot(*(points[i] - points[keep[-1]])) > tol:
            keep.append(i)
    if len(keep) > 1 and np.hypot(*(points[keep[-1]] - points[keep[0]])) <= tol:
        keep.pop()
    return points[keep]
