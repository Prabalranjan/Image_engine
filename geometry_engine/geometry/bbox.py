"""Axis-aligned bounding boxes.

A small, boring value type — but it appears in the report as the headline
"Width x Height" figure and underpins every spatial short-circuit in the engine,
so it is worth having exactly one implementation with well-defined empty-set
semantics rather than tuples of four floats passed around by convention.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .primitives import Point2

__all__ = ["BoundingBox"]


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """An immutable axis-aligned bounding box in millimetres.

    The empty box is represented by inverted bounds (``min > max``) rather than
    by ``None``.  That makes :meth:`union` a proper monoid — ``empty`` is its
    identity — so accumulating boxes over a document needs no special-casing.
    """

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def empty(cls) -> BoundingBox:
        """The identity element for :meth:`union`; contains no points."""
        return cls(math.inf, math.inf, -math.inf, -math.inf)

    @classmethod
    def from_points(cls, points: NDArray[np.float64]) -> BoundingBox:
        """Build the tight box around an ``(N, 2)`` array of points."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.size == 0:
            return cls.empty()
        pts = pts.reshape(-1, 2)
        return cls(
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )

    @classmethod
    def union_all(cls, boxes: Iterable[BoundingBox]) -> BoundingBox:
        """Fold a sequence of boxes into their common bound."""
        result = cls.empty()
        for box in boxes:
            result = result.union(box)
        return result

    # -- predicates -------------------------------------------------------- #
    @property
    def is_empty(self) -> bool:
        """``True`` when the box contains no points."""
        return self.min_x > self.max_x or self.min_y > self.max_y

    # -- measurements ------------------------------------------------------ #
    @property
    def width(self) -> float:
        """Extent along X, or ``0.0`` when empty."""
        return 0.0 if self.is_empty else self.max_x - self.min_x

    @property
    def height(self) -> float:
        """Extent along Y, or ``0.0`` when empty."""
        return 0.0 if self.is_empty else self.max_y - self.min_y

    @property
    def area(self) -> float:
        """Rectangular area of the box."""
        return self.width * self.height

    @property
    def diagonal(self) -> float:
        """Length of the box diagonal; a useful scale-invariant reference."""
        return math.hypot(self.width, self.height)

    @property
    def center(self) -> Point2:
        """Centre point; the origin for an empty box."""
        if self.is_empty:
            return Point2(0.0, 0.0)
        return Point2((self.min_x + self.max_x) / 2.0, (self.min_y + self.max_y) / 2.0)

    # -- algebra ----------------------------------------------------------- #
    def union(self, other: BoundingBox) -> BoundingBox:
        """Smallest box containing both operands."""
        if self.is_empty:
            return other
        if other.is_empty:
            return self
        return BoundingBox(
            min(self.min_x, other.min_x),
            min(self.min_y, other.min_y),
            max(self.max_x, other.max_x),
            max(self.max_y, other.max_y),
        )

    def expanded(self, margin: float) -> BoundingBox:
        """Grow the box by ``margin`` on every side (negative shrinks)."""
        if self.is_empty:
            return self
        return BoundingBox(
            self.min_x - margin,
            self.min_y - margin,
            self.max_x + margin,
            self.max_y + margin,
        )

    def intersects(self, other: BoundingBox, tol: float = 0.0) -> bool:
        """``True`` when the boxes overlap, optionally with a tolerance slack."""
        if self.is_empty or other.is_empty:
            return False
        return not (
            self.max_x + tol < other.min_x
            or other.max_x + tol < self.min_x
            or self.max_y + tol < other.min_y
            or other.max_y + tol < self.min_y
        )

    def contains(self, other: BoundingBox, tol: float = 0.0) -> bool:
        """``True`` when ``other`` lies entirely inside this box.

        Used as a cheap rejection test before exact point-in-polygon work during
        containment analysis.
        """
        if self.is_empty or other.is_empty:
            return False
        return (
            self.min_x - tol <= other.min_x
            and self.min_y - tol <= other.min_y
            and self.max_x + tol >= other.max_x
            and self.max_y + tol >= other.max_y
        )

    def contains_point(self, point: Point2, tol: float = 0.0) -> bool:
        """``True`` when a point lies inside the box, within ``tol``."""
        if self.is_empty:
            return False
        return (
            self.min_x - tol <= point.x <= self.max_x + tol
            and self.min_y - tol <= point.y <= self.max_y + tol
        )

    # -- interop ----------------------------------------------------------- #
    def as_tuple(self) -> tuple[float, float, float, float]:
        """``(min_x, min_y, max_x, max_y)``, the Shapely ``bounds`` convention."""
        return (self.min_x, self.min_y, self.max_x, self.max_y)

    def to_dict(self) -> dict[str, float]:
        """JSON-friendly representation for the report."""
        return {
            "min_x": self.min_x,
            "min_y": self.min_y,
            "max_x": self.max_x,
            "max_y": self.max_y,
            "width": self.width,
            "height": self.height,
            "center_x": self.center.x,
            "center_y": self.center.y,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        if self.is_empty:
            return "BoundingBox(empty)"
        return (
            f"BoundingBox(x=[{self.min_x:.3f}, {self.max_x:.3f}], "
            f"y=[{self.min_y:.3f}, {self.max_y:.3f}])"
        )
