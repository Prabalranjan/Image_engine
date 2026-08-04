"""Boundary extraction: binary mask -> closed polylines in millimetres.

Deliberately does not interpret the OpenCV hierarchy (which contour is a hole,
which is an outer boundary): :func:`geometry_engine.geometry.topology.build_topology`
already derives that from the *geometry* of the closed rings it is handed,
independently and more robustly than trusting a raster-tracing hierarchy field.
This module's only job is "every boundary in the mask becomes one closed
polyline in the internal frame" -- the same shape of contribution
``svg_reader.py`` makes when it splits an SVG path's ``M`` commands into
separate subpaths for the topology builder to sort out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ..geometry.primitives import Transform

__all__ = ["RawContour", "extract_contours"]

#: Minimum vertices for a polygon to have a well-defined interior.
_MIN_RING_POINTS = 3

#: Gaussian sigma, in pixels, for smoothing the raster staircase out of a traced
#: boundary before curvature-based corner detection sees it. Small enough not to
#: round a genuine sharp corner into a fillet at typical tracing resolutions.
_SMOOTH_SIGMA_PX = 0.8


@dataclass(frozen=True, slots=True)
class RawContour:
    """One traced boundary, already smoothed and expressed in millimetres.

    Attributes:
        points_mm: ``(N, 2)`` closed polyline (first point not repeated at the
            end); at least three distinct vertices.
        pixel_area: Unsigned area in pixel^2, used only to order contours before
            id allocation so output is deterministic and largest-first.
    """

    points_mm: NDArray[np.float64]
    pixel_area: float


def extract_contours(mask: NDArray[np.uint8], transform: Transform) -> list[RawContour]:
    """Trace every boundary in a binary mask into a closed millimetre polyline.

    Args:
        mask: ``(H, W)`` uint8 array, 255 = material, 0 = background.
        transform: Pixel-to-millimetre transform from
            :func:`geometry_engine.imaging.raster.load_and_threshold`.

    Returns:
        Contours ordered by descending pixel area, so the largest (almost always
        the part's own outline) gets the lowest-numbered id.
    """
    # CHAIN_APPROX_NONE, not _SIMPLE: the latter collapses a straight run down
    # to its two endpoints, which starves the smoothing + curvature-based
    # corner detection in fitting.py of the dense point sampling it needs --
    # smoothing a razor-thin 8-point rectangle blurs its corners away entirely.
    found, _hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    contours: list[RawContour] = []
    for raw in found:
        points_px = raw.reshape(-1, 2).astype(np.float64)
        if points_px.shape[0] < _MIN_RING_POINTS:
            continue

        area = abs(float(cv2.contourArea(raw)))
        if area <= 0.0:
            continue

        smoothed_px = _smooth_closed_polyline(points_px, _SMOOTH_SIGMA_PX)
        points_mm = transform.apply_array(smoothed_px)
        contours.append(RawContour(points_mm=points_mm, pixel_area=area))

    contours.sort(key=lambda c: c.pixel_area, reverse=True)
    return contours


def _smooth_closed_polyline(points: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """Circular Gaussian smoothing to remove pixel-grid staircase noise.

    Applied to a *closed* ring, so the convolution wraps around rather than
    distorting the seam where a linear filter would otherwise fade to nothing at
    the array boundary.

    Skipped entirely for very short contours (a handful of pixels): there is not
    enough ring to convolve meaningfully, and smoothing a near-degenerate speckle
    survivor risks collapsing it to zero rather than clarifying its shape.
    """
    count = points.shape[0]
    if count < 8 or sigma <= 0.0:
        return points

    radius = max(1, round(sigma * 3.0))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    padded = np.concatenate([points[-radius:], points, points[:radius]], axis=0)
    smoothed = np.column_stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in (0, 1)]
    )
    return smoothed
