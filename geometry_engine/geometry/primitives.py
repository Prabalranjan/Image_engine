"""Exact analytic curve primitives and 2-D affine transforms.

Why keep exact curves at all?
-----------------------------
A naive engine flattens every arc and Bezier to line segments at parse time.
That is fatal for two reasons:

1. **Export quality.** Laser controllers cut native ``G2``/``G3`` arcs faster and
   with better surface finish than a 5,000-segment polyline approximation of the
   same circle.  If the exact form is discarded at parse time it can never be
   recovered, so a future DXF/G-code exporter would emit garbage.
2. **Measurement accuracy.** The circumference of a circle computed from its
   flattened polyline is always short.  Cut-length estimates would carry a
   systematic negative bias that varies with chord tolerance.

The opposite mistake — carrying curves through every analyzer — is also wrong:
each of nine analyzers would need a code path per curve type.

So the engine uses a **dual representation**.  Every :class:`Segment` knows both
how to describe itself exactly (:meth:`Segment.length`, :meth:`Segment.point_at`)
and how to produce a polyline at a caller-specified chord tolerance
(:meth:`Segment.discretize`).  Analyzers consume polylines; exporters and
measurement consume the exact form.

Coordinate convention
---------------------
All coordinates here are already in the internal frame: **millimetres, Y-up**.
Parsers are responsible for getting them there.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ..exceptions import DegenerateGeometryError

__all__ = [
    "Arc",
    "CubicBezier",
    "Line",
    "Point2",
    "QuadraticBezier",
    "Segment",
    "Transform",
]

#: Guard against pathological subdivision counts on degenerate control polygons.
MAX_DISCRETIZATION_POINTS: Final[int] = 4096

#: Nodes/weights for 24-point Gauss-Legendre quadrature on [-1, 1].
#: Used for arc length of curves with no closed form.  24 points integrates the
#: speed function of a cubic Bezier to well below any manufacturing tolerance.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)


# --------------------------------------------------------------------------- #
# Points and transforms
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Point2:
    """An immutable 2-D point in millimetres.

    Deliberately a value type: points are compared, hashed and stored in sets
    during endpoint welding, and a mutable point would corrupt those structures.
    """

    x: float
    y: float

    def as_array(self) -> NDArray[np.float64]:
        """Return the point as a ``(2,)`` float64 array."""
        return np.array([self.x, self.y], dtype=np.float64)

    def as_tuple(self) -> tuple[float, float]:
        """Return the point as a plain ``(x, y)`` tuple."""
        return (self.x, self.y)

    def distance_to(self, other: Point2) -> float:
        """Euclidean distance to another point, in millimetres."""
        return math.hypot(self.x - other.x, self.y - other.y)

    @classmethod
    def from_array(cls, array: NDArray[np.float64]) -> Point2:
        """Build a point from the first two components of an array."""
        return cls(float(array[0]), float(array[1]))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"({self.x:.4g}, {self.y:.4g})"


@dataclass(frozen=True, slots=True)
class Transform:
    """A 2-D affine transform stored as the six values of an SVG ``matrix``.

    The mapping is::

        x' = a*x + c*y + e
        y' = b*x + d*y + f

    Both parsers reduce their native nesting (SVG ``transform`` chains, DXF block
    ``INSERT`` placements) to a single flattened transform per entity, so the
    rest of the engine never sees a hierarchy.
    """

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def identity(cls) -> Transform:
        """The identity transform."""
        return cls()

    @classmethod
    def translation(cls, dx: float, dy: float) -> Transform:
        """Pure translation."""
        return cls(1.0, 0.0, 0.0, 1.0, dx, dy)

    @classmethod
    def scaling(cls, sx: float, sy: float | None = None) -> Transform:
        """Axis-aligned scaling about the origin. ``sy`` defaults to ``sx``."""
        return cls(sx, 0.0, 0.0, sx if sy is None else sy, 0.0, 0.0)

    @classmethod
    def rotation(cls, angle: float, cx: float = 0.0, cy: float = 0.0) -> Transform:
        """Rotation by ``angle`` radians about ``(cx, cy)``."""
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        return cls(
            cos_a,
            sin_a,
            -sin_a,
            cos_a,
            cx - cx * cos_a + cy * sin_a,
            cy - cx * sin_a - cy * cos_a,
        )

    @classmethod
    def flip_y(cls, height: float) -> Transform:
        """Convert a Y-down frame of the given height to the internal Y-up frame.

        This is applied exactly once, by the SVG parser, at the document root.
        """
        return cls(1.0, 0.0, 0.0, -1.0, 0.0, height)

    @classmethod
    def mirror_x(cls, axis_x: float = 0.0) -> Transform:
        """Reflect across the vertical line ``x = axis_x`` (a horizontal flip).

        Built the same way as :meth:`flip_y`'s frame conversion -- a reflection
        is a negative scale -- except the axis is a caller-supplied position
        rather than a fixed origin, so it can mirror a shape about its own
        centre rather than only about ``x = 0``.
        """
        return (
            cls.translation(axis_x, 0.0)
            .compose(cls.scaling(-1.0, 1.0))
            .compose(cls.translation(-axis_x, 0.0))
        )

    @classmethod
    def mirror_y(cls, axis_y: float = 0.0) -> Transform:
        """Reflect across the horizontal line ``y = axis_y`` (a vertical flip)."""
        return (
            cls.translation(0.0, axis_y)
            .compose(cls.scaling(1.0, -1.0))
            .compose(cls.translation(0.0, -axis_y))
        )

    # -- algebra ----------------------------------------------------------- #
    @property
    def linear(self) -> NDArray[np.float64]:
        """The 2x2 linear part, as a column-major-consistent numpy matrix."""
        return np.array([[self.a, self.c], [self.b, self.d]], dtype=np.float64)

    @property
    def determinant(self) -> float:
        """Determinant of the linear part; negative means the frame is mirrored."""
        return self.a * self.d - self.b * self.c

    @property
    def is_identity(self) -> bool:
        """``True`` when this transform leaves every point unchanged."""
        return (
            self.a == 1.0
            and self.b == 0.0
            and self.c == 0.0
            and self.d == 1.0
            and self.e == 0.0
            and self.f == 0.0
        )

    def uniform_scale_factor(self, tol: float = 1e-9) -> float | None:
        """Return the isotropic scale factor, or ``None`` if the map is anisotropic.

        Used as a fast path: a uniformly scaled circular arc stays a circular arc,
        so the general SVD re-parametrisation can be skipped.
        """
        singular = np.linalg.svd(self.linear, compute_uv=False)
        if abs(singular[0] - singular[1]) > tol * max(1.0, singular[0]):
            return None
        return float(singular[0])

    def compose(self, other: Transform) -> Transform:
        """Return ``self ∘ other``: apply ``other`` first, then ``self``."""
        return Transform(
            a=self.a * other.a + self.c * other.b,
            b=self.b * other.a + self.d * other.b,
            c=self.a * other.c + self.c * other.d,
            d=self.b * other.c + self.d * other.d,
            e=self.a * other.e + self.c * other.f + self.e,
            f=self.b * other.e + self.d * other.f + self.f,
        )

    def apply(self, point: Point2) -> Point2:
        """Transform a single point."""
        return Point2(
            self.a * point.x + self.c * point.y + self.e,
            self.b * point.x + self.d * point.y + self.f,
        )

    def apply_array(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform an ``(N, 2)`` array of points in one vectorised operation.

        The whole engine avoids Python-level loops over vertices; a traced bitmap
        can carry hundreds of thousands of them.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.size == 0:
            return pts.reshape(0, 2)
        return np.column_stack(
            (
                self.a * pts[:, 0] + self.c * pts[:, 1] + self.e,
                self.b * pts[:, 0] + self.d * pts[:, 1] + self.f,
            )
        )


IDENTITY: Final[Transform] = Transform.identity()


# --------------------------------------------------------------------------- #
# Segment base
# --------------------------------------------------------------------------- #
class Segment(ABC):
    """Abstract analytic curve segment parametrised over ``t`` in ``[0, 1]``.

    Subclasses must be immutable value objects.  Immutability is what lets the
    engine cache derived data (polylines, lengths, bounding boxes) against a
    document's content hash, which in turn is what makes the future
    ``analyze -> repair -> re-analyze`` loop affordable.

    Adding a new curve type (NURBS, spline) means implementing this interface
    and nothing else; no analyzer changes.
    """

    __slots__ = ()

    # -- required interface ------------------------------------------------ #
    @property
    @abstractmethod
    def start(self) -> Point2:
        """First point of the segment."""

    @property
    @abstractmethod
    def end(self) -> Point2:
        """Last point of the segment."""

    @abstractmethod
    def point_at(self, t: float) -> Point2:
        """Evaluate the curve at parameter ``t`` in ``[0, 1]``."""

    @abstractmethod
    def derivative_at(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate ``dP/dt`` at an array of parameters; returns ``(N, 2)``."""

    @abstractmethod
    def discretize(self, chord_tol: float) -> NDArray[np.float64]:
        """Flatten to an ``(N, 2)`` polyline whose deviation is within ``chord_tol``.

        The returned array **includes both endpoints**.  Callers chaining
        segments are responsible for dropping the duplicated joint.
        """

    @abstractmethod
    def reversed(self) -> Segment:
        """Return the same geometry traced in the opposite direction."""

    @abstractmethod
    def transformed(self, transform: Transform) -> Segment:
        """Return this segment mapped through an affine transform."""

    @abstractmethod
    def descriptor(self) -> tuple[object, ...]:
        """Hashable structural description, used for content hashing."""

    # -- shared implementations -------------------------------------------- #
    def length(self) -> float:
        """Arc length in millimetres.

        The default performs 24-point Gauss-Legendre quadrature of the speed
        ``|dP/dt|``.  Subclasses with a closed form (line, circular arc) override
        it, because an exact answer is both faster and free of quadrature error.
        """
        t = 0.5 * (_GL_NODES + 1.0)
        speeds = np.linalg.norm(self.derivative_at(t), axis=1)
        return float(0.5 * np.dot(_GL_WEIGHTS, speeds))

    def is_degenerate(self, tol: float) -> bool:
        """``True`` when the segment is shorter than ``tol`` and carries no shape."""
        return self.length() <= tol

    def bounds(self, chord_tol: float) -> tuple[float, float, float, float]:
        """Conservative ``(min_x, min_y, max_x, max_y)`` derived from the polyline.

        Exact analytic bounds would be tighter but the polyline bound is within
        ``chord_tol``, which is by construction below every manufacturing
        threshold in the engine.
        """
        pts = self.discretize(chord_tol)
        return (
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )


def _segment_count(value: float, chord_tol: float) -> int:
    """Clamp a computed subdivision count into a sane, bounded range."""
    if not math.isfinite(value) or value <= 1.0:
        return 1
    return int(min(MAX_DISCRETIZATION_POINTS, math.ceil(value)))


# --------------------------------------------------------------------------- #
# Line
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Line(Segment):
    """A straight segment between two points."""

    p0: Point2
    p1: Point2

    @property
    def start(self) -> Point2:
        return self.p0

    @property
    def end(self) -> Point2:
        return self.p1

    def point_at(self, t: float) -> Point2:
        return Point2(
            self.p0.x + (self.p1.x - self.p0.x) * t,
            self.p0.y + (self.p1.y - self.p0.y) * t,
        )

    def derivative_at(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        dx = self.p1.x - self.p0.x
        dy = self.p1.y - self.p0.y
        return np.tile(np.array([dx, dy], dtype=np.float64), (np.asarray(t).size, 1))

    def length(self) -> float:
        """Exact Euclidean length."""
        return self.p0.distance_to(self.p1)

    def discretize(self, chord_tol: float) -> NDArray[np.float64]:
        """A line is already flat: two points, regardless of tolerance."""
        return np.array([[self.p0.x, self.p0.y], [self.p1.x, self.p1.y]], dtype=np.float64)

    def reversed(self) -> Line:
        return Line(self.p1, self.p0)

    def transformed(self, transform: Transform) -> Line:
        return Line(transform.apply(self.p0), transform.apply(self.p1))

    def descriptor(self) -> tuple[object, ...]:
        return ("line", self.p0.x, self.p0.y, self.p1.x, self.p1.y)


# --------------------------------------------------------------------------- #
# Elliptical arc (circular arcs are the rx == ry special case)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Arc(Segment):
    """An elliptical arc in centre parametrisation.

    A single elliptical type covers every arc either format can express:

    * DXF ``ARC`` / ``CIRCLE``  -> ``rx == ry``, ``rotation == 0``
    * DXF ``ELLIPSE``           -> major axis vector and ratio, converted here
    * SVG ``A`` path command    -> endpoint parametrisation, converted here
    * SVG ``<circle>``/``<ellipse>`` -> full ``2*pi`` sweep

    Carrying one type instead of two keeps the transform algebra in one place:
    a general affine map turns a circle into an ellipse, so a dedicated circular
    type could not stay closed under transformation anyway.

    Attributes:
        center: Ellipse centre.
        rx: Semi-axis length along the ellipse's local X axis.
        ry: Semi-axis length along the ellipse's local Y axis.
        rotation: Rotation of the local axes from world X, in radians.
        start_angle: Eccentric anomaly of the start point, in radians.
        sweep_angle: Signed angular extent; positive is anticlockwise.
    """

    center: Point2
    rx: float
    ry: float
    rotation: float
    start_angle: float
    sweep_angle: float

    def __post_init__(self) -> None:
        if self.rx <= 0.0 or self.ry <= 0.0:
            raise DegenerateGeometryError(
                f"Arc radii must be positive (got rx={self.rx}, ry={self.ry})"
            )

    # -- properties -------------------------------------------------------- #
    @property
    def is_circular(self) -> bool:
        """``True`` when the two semi-axes are equal to within 1 part in 1e9."""
        return abs(self.rx - self.ry) <= 1e-9 * max(self.rx, self.ry)

    @property
    def is_full_turn(self) -> bool:
        """``True`` when the arc closes on itself (a full circle or ellipse)."""
        return abs(abs(self.sweep_angle) - 2.0 * math.pi) < 1e-12

    @property
    def start(self) -> Point2:
        return self.point_at(0.0)

    @property
    def end(self) -> Point2:
        return self.point_at(1.0)

    # -- evaluation -------------------------------------------------------- #
    def point_at(self, t: float) -> Point2:
        theta = self.start_angle + self.sweep_angle * t
        return Point2.from_array(self._evaluate(np.array([theta]))[0])

    def _evaluate(self, thetas: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vectorised evaluation at an array of eccentric anomalies."""
        cos_r, sin_r = math.cos(self.rotation), math.sin(self.rotation)
        local_x = self.rx * np.cos(thetas)
        local_y = self.ry * np.sin(thetas)
        return np.column_stack(
            (
                self.center.x + cos_r * local_x - sin_r * local_y,
                self.center.y + sin_r * local_x + cos_r * local_y,
            )
        )

    def derivative_at(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        t_arr = np.asarray(t, dtype=np.float64)
        thetas = self.start_angle + self.sweep_angle * t_arr
        cos_r, sin_r = math.cos(self.rotation), math.sin(self.rotation)
        d_local_x = -self.rx * np.sin(thetas) * self.sweep_angle
        d_local_y = self.ry * np.cos(thetas) * self.sweep_angle
        return np.column_stack(
            (
                cos_r * d_local_x - sin_r * d_local_y,
                sin_r * d_local_x + cos_r * d_local_y,
            )
        )

    def length(self) -> float:
        """Exact for circular arcs; Gauss-Legendre for genuine ellipses.

        There is no elementary closed form for elliptical arc length (it is an
        incomplete elliptic integral of the second kind), so the general case
        falls back to the base-class quadrature.

        The base method is called explicitly rather than through zero-argument
        ``super()``: ``@dataclass(slots=True)`` rebuilds the class object, which
        invalidates the implicit ``__class__`` cell that ``super()`` relies on.
        """
        if self.is_circular:
            return abs(self.sweep_angle) * self.rx
        return Segment.length(self)

    # -- flattening -------------------------------------------------------- #
    def discretize(self, chord_tol: float) -> NDArray[np.float64]:
        """Flatten with a uniform angular step derived from the chord tolerance.

        For a circle of radius ``r`` subdivided at angular step ``d``, the maximum
        deviation between the chord and the arc is ``r * (1 - cos(d / 2))``.
        Inverting gives ``d = 2 * acos(1 - tol / r)``.

        Extending this to an ellipse needs care, because the step is uniform in
        *eccentric anomaly*, not in arc length.  For a chord of arc length ``s``
        on a curve of curvature radius ``rho``, the sagitta is ``s^2 / (8 rho)``.
        Evaluating both at the axis ends, with semi-axes ``a >= b``:

        =====================  ==========  ==============  ==================
        Location               ``|dP/dt|``  ``rho``         sagitta
        =====================  ==========  ==============  ==================
        end of major axis      ``b``        ``b^2 / a``     ``a * d^2 / 8``
        end of minor axis      ``a``        ``a^2 / b``     ``b * d^2 / 8``
        =====================  ==========  ==============  ==================

        The two effects cancel: the tightest curvature also has the slowest
        parameter speed.  The worst case is therefore ``a * d^2 / 8``, so the
        circle formula applies unchanged with ``r = max(rx, ry)``.
        """
        radius = max(self.rx, self.ry)
        if chord_tol >= radius:
            step = math.pi / 2.0
        else:
            step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - chord_tol / radius)))
        count = _segment_count(abs(self.sweep_angle) / max(step, 1e-9), chord_tol)
        thetas = self.start_angle + self.sweep_angle * np.linspace(0.0, 1.0, count + 1)
        return self._evaluate(thetas)

    # -- algebra ----------------------------------------------------------- #
    def reversed(self) -> Arc:
        return Arc(
            center=self.center,
            rx=self.rx,
            ry=self.ry,
            rotation=self.rotation,
            start_angle=self.start_angle + self.sweep_angle,
            sweep_angle=-self.sweep_angle,
        )

    def transformed(self, transform: Transform) -> Arc:
        """Map the arc through an affine transform, staying exact.

        An affine image of an ellipse is another ellipse, so the arc type is
        closed under transformation -- but the new semi-axes, rotation and start
        angle must be recovered.

        The arc is ``c + M . (cos t, sin t)`` with ``M = R(rotation) . diag(rx, ry)``.
        Under linear part ``L`` it becomes ``L.c + (L.M) . (cos t, sin t)``.
        Taking the SVD ``L.M = U . S . V^T`` and noting that an orthogonal ``V^T``
        merely re-parametrises the circle, the transformed arc has semi-axes
        ``S``, rotation ``angle(U)`` and a shifted start angle.

        Reflections are handled explicitly: when ``det(U)`` or ``det(V)`` is
        negative the parametrisation runs backwards, so the sweep must be negated
        or the analyzer would compute the wrong winding direction -- and winding
        direction is what distinguishes a hole from a solid.
        """
        cos_r, sin_r = math.cos(self.rotation), math.sin(self.rotation)
        m = np.array(
            [[cos_r * self.rx, -sin_r * self.ry], [sin_r * self.rx, cos_r * self.ry]],
            dtype=np.float64,
        )
        transformed_m = transform.linear @ m

        u, singular, vt = np.linalg.svd(transformed_m)
        v = vt.T

        if singular[1] <= 1e-12 * max(singular[0], 1.0):
            raise DegenerateGeometryError(
                "Transform collapses the arc onto a line; the result is not an ellipse."
            )

        # Force det(V) = +1 by flipping the second column of both U and V, which
        # leaves the product U.S.V^T unchanged (S is diagonal).
        if np.linalg.det(v) < 0.0:
            v = v * np.array([1.0, -1.0])
            u = u * np.array([1.0, -1.0])

        beta = math.atan2(v[1, 0], v[0, 0])
        start = self.start_angle - beta
        sweep = self.sweep_angle

        if np.linalg.det(u) < 0.0:
            # U contains a reflection: fold it into the parametrisation by
            # running the eccentric anomaly backwards.
            u = u * np.array([1.0, -1.0])
            start = -start
            sweep = -sweep

        new_center = transform.apply(self.center)
        return Arc(
            center=new_center,
            rx=float(singular[0]),
            ry=float(singular[1]),
            rotation=math.atan2(u[1, 0], u[0, 0]),
            start_angle=start,
            sweep_angle=sweep,
        )

    def descriptor(self) -> tuple[object, ...]:
        return (
            "arc",
            self.center.x,
            self.center.y,
            self.rx,
            self.ry,
            self.rotation,
            self.start_angle,
            self.sweep_angle,
        )

    # -- construction helpers ---------------------------------------------- #
    @classmethod
    def circular(
        cls,
        center: Point2,
        radius: float,
        start_angle: float,
        sweep_angle: float,
    ) -> Arc:
        """Build a circular arc (the DXF ``ARC`` case)."""
        return cls(center, radius, radius, 0.0, start_angle, sweep_angle)

    @classmethod
    def full_circle(cls, center: Point2, radius: float) -> Arc:
        """Build a complete circle as a single anticlockwise arc."""
        return cls(center, radius, radius, 0.0, 0.0, 2.0 * math.pi)

    @classmethod
    def from_svg_endpoint(
        cls,
        start: Point2,
        end: Point2,
        rx: float,
        ry: float,
        x_axis_rotation: float,
        large_arc: bool,
        sweep: bool,
    ) -> Arc | Line:
        """Convert the SVG ``A`` command's endpoint parametrisation to centre form.

        Implements the conversion in SVG 1.1 appendix F.6.5, including the
        out-of-range radius correction of F.6.6: a radius too small to reach the
        endpoint is scaled up rather than rejected, because real files contain
        them and rejecting would drop geometry.

        Returns:
            An :class:`Arc`, or a :class:`Line` when the arc is degenerate
            (coincident endpoints or a zero radius), matching the behaviour the
            SVG specification mandates.
        """
        if rx == 0.0 or ry == 0.0:
            return Line(start, end)
        if start.x == end.x and start.y == end.y:
            return Line(start, end)

        rx, ry = abs(rx), abs(ry)
        phi = x_axis_rotation
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)

        # Step 1: translate the chord midpoint to the origin and de-rotate.
        dx2 = (start.x - end.x) / 2.0
        dy2 = (start.y - end.y) / 2.0
        x1p = cos_phi * dx2 + sin_phi * dy2
        y1p = -sin_phi * dx2 + cos_phi * dy2

        # Step 2 (F.6.6): grow radii that cannot span the chord.
        lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
        if lam > 1.0:
            scale = math.sqrt(lam)
            rx *= scale
            ry *= scale

        # Step 3: locate the centre in the de-rotated frame.
        numerator = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
        denominator = rx * rx * y1p * y1p + ry * ry * x1p * x1p
        factor = math.sqrt(max(0.0, numerator / denominator)) if denominator else 0.0
        if large_arc == sweep:
            factor = -factor
        cxp = factor * rx * y1p / ry
        cyp = -factor * ry * x1p / rx

        # Step 4: rotate the centre back into the original frame.
        cx = cos_phi * cxp - sin_phi * cyp + (start.x + end.x) / 2.0
        cy = sin_phi * cxp + cos_phi * cyp + (start.y + end.y) / 2.0

        # Step 5: recover the start angle and signed sweep.
        start_vec = np.array([(x1p - cxp) / rx, (y1p - cyp) / ry])
        end_vec = np.array([(-x1p - cxp) / rx, (-y1p - cyp) / ry])
        theta1 = math.atan2(start_vec[1], start_vec[0])
        delta = math.atan2(
            start_vec[0] * end_vec[1] - start_vec[1] * end_vec[0],
            start_vec[0] * end_vec[0] + start_vec[1] * end_vec[1],
        )
        if not sweep and delta > 0.0:
            delta -= 2.0 * math.pi
        elif sweep and delta < 0.0:
            delta += 2.0 * math.pi

        return cls(Point2(cx, cy), rx, ry, phi, theta1, delta)


# --------------------------------------------------------------------------- #
# Bezier curves
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class QuadraticBezier(Segment):
    """A quadratic Bezier segment with one control point."""

    p0: Point2
    p1: Point2
    p2: Point2

    @property
    def start(self) -> Point2:
        return self.p0

    @property
    def end(self) -> Point2:
        return self.p2

    def point_at(self, t: float) -> Point2:
        return Point2.from_array(self._evaluate(np.array([t]))[0])

    def _control_array(self) -> NDArray[np.float64]:
        return np.array(
            [[self.p0.x, self.p0.y], [self.p1.x, self.p1.y], [self.p2.x, self.p2.y]],
            dtype=np.float64,
        )

    def _evaluate(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        one_minus = 1.0 - t
        ctrl = self._control_array()
        return (
            one_minus * one_minus * ctrl[0]
            + 2.0 * one_minus * t * ctrl[1]
            + t * t * ctrl[2]
        )

    def derivative_at(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        ctrl = self._control_array()
        return 2.0 * ((1.0 - t) * (ctrl[1] - ctrl[0]) + t * (ctrl[2] - ctrl[1]))

    def discretize(self, chord_tol: float) -> NDArray[np.float64]:
        """Uniform subdivision sized from the (constant) second derivative.

        For a polynomial curve sampled uniformly at ``n`` intervals, the maximum
        deviation of the chord from the curve is bounded by
        ``max|P''| / (8 * n^2)``.  Solving for ``n`` gives an a-priori count with
        no adaptive recursion -- cheaper, and deterministic, which matters
        because cut length must be reproducible run to run.
        """
        ctrl = self._control_array()
        second_derivative = float(np.linalg.norm(2.0 * (ctrl[0] - 2.0 * ctrl[1] + ctrl[2])))
        count = _segment_count(math.sqrt(second_derivative / (8.0 * chord_tol)), chord_tol)
        return self._evaluate(np.linspace(0.0, 1.0, count + 1))

    def reversed(self) -> QuadraticBezier:
        return QuadraticBezier(self.p2, self.p1, self.p0)

    def transformed(self, transform: Transform) -> QuadraticBezier:
        """Bezier curves are affine-invariant: transform the control points."""
        return QuadraticBezier(
            transform.apply(self.p0), transform.apply(self.p1), transform.apply(self.p2)
        )

    def descriptor(self) -> tuple[object, ...]:
        return ("quad", self.p0.x, self.p0.y, self.p1.x, self.p1.y, self.p2.x, self.p2.y)


@dataclass(frozen=True, slots=True)
class CubicBezier(Segment):
    """A cubic Bezier segment with two control points.

    This is the workhorse of SVG path data and of DXF ``SPLINE`` entities after
    conversion, so its flattening path is the hottest code in the parser.
    """

    p0: Point2
    p1: Point2
    p2: Point2
    p3: Point2

    @property
    def start(self) -> Point2:
        return self.p0

    @property
    def end(self) -> Point2:
        return self.p3

    def point_at(self, t: float) -> Point2:
        return Point2.from_array(self._evaluate(np.array([t]))[0])

    def _control_array(self) -> NDArray[np.float64]:
        return np.array(
            [
                [self.p0.x, self.p0.y],
                [self.p1.x, self.p1.y],
                [self.p2.x, self.p2.y],
                [self.p3.x, self.p3.y],
            ],
            dtype=np.float64,
        )

    def _evaluate(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        one_minus = 1.0 - t
        ctrl = self._control_array()
        return (
            one_minus**3 * ctrl[0]
            + 3.0 * one_minus**2 * t * ctrl[1]
            + 3.0 * one_minus * t**2 * ctrl[2]
            + t**3 * ctrl[3]
        )

    def derivative_at(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        ctrl = self._control_array()
        one_minus = 1.0 - t
        return 3.0 * (
            one_minus**2 * (ctrl[1] - ctrl[0])
            + 2.0 * one_minus * t * (ctrl[2] - ctrl[1])
            + t**2 * (ctrl[3] - ctrl[2])
        )

    def discretize(self, chord_tol: float) -> NDArray[np.float64]:
        """Uniform subdivision sized from the maximum second derivative.

        A cubic's second derivative is linear in ``t``, so its maximum over
        ``[0, 1]`` is attained at an endpoint and equals
        ``6 * max(|P0 - 2*P1 + P2|, |P1 - 2*P2 + P3|)``.
        """
        ctrl = self._control_array()
        d0 = np.linalg.norm(ctrl[0] - 2.0 * ctrl[1] + ctrl[2])
        d1 = np.linalg.norm(ctrl[1] - 2.0 * ctrl[2] + ctrl[3])
        second_derivative = 6.0 * float(max(d0, d1))
        count = _segment_count(math.sqrt(second_derivative / (8.0 * chord_tol)), chord_tol)
        return self._evaluate(np.linspace(0.0, 1.0, count + 1))

    def reversed(self) -> CubicBezier:
        return CubicBezier(self.p3, self.p2, self.p1, self.p0)

    def transformed(self, transform: Transform) -> CubicBezier:
        return CubicBezier(
            transform.apply(self.p0),
            transform.apply(self.p1),
            transform.apply(self.p2),
            transform.apply(self.p3),
        )

    def descriptor(self) -> tuple[object, ...]:
        return (
            "cubic",
            self.p0.x,
            self.p0.y,
            self.p1.x,
            self.p1.y,
            self.p2.x,
            self.p2.y,
            self.p3.x,
            self.p3.y,
        )
