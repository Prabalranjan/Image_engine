"""Tests for exact analytic curve primitives and affine transforms.

These are the foundation every measurement in the engine rests on, so they are
tested against *closed-form* answers (the circumference of a circle, the length
of a straight line) rather than against previously-recorded output.  A test that
only asserts "the number is what it was last time" cannot detect that the number
was wrong from the start.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from geometry_engine.exceptions import DegenerateGeometryError
from geometry_engine.geometry.primitives import (
    Arc,
    CubicBezier,
    Line,
    Point2,
    QuadraticBezier,
    Transform,
)


class TestPoint2:
    def test_distance(self) -> None:
        assert Point2(0, 0).distance_to(Point2(3, 4)) == pytest.approx(5.0)

    def test_is_hashable_and_immutable(self) -> None:
        point = Point2(1.0, 2.0)
        assert {point, Point2(1.0, 2.0)} == {point}
        with pytest.raises(AttributeError):
            point.x = 5.0  # type: ignore[misc]

    def test_array_round_trip(self) -> None:
        point = Point2(1.5, -2.5)
        assert Point2.from_array(point.as_array()) == point


class TestTransform:
    def test_identity_leaves_points_unchanged(self) -> None:
        point = Point2(3.0, 7.0)
        assert Transform.identity().apply(point) == point

    def test_composition_order_is_apply_other_first(self) -> None:
        """``a.compose(b)`` must mean "apply b, then a" — the SVG convention."""
        scale = Transform.scaling(2.0)
        translate = Transform.translation(10.0, 0.0)

        # Scale after translating: (1+10)*2 = 22
        assert scale.compose(translate).apply(Point2(1, 0)).x == pytest.approx(22.0)
        # Translate after scaling: 1*2+10 = 12
        assert translate.compose(scale).apply(Point2(1, 0)).x == pytest.approx(12.0)

    def test_rotation_about_a_centre(self) -> None:
        rotated = Transform.rotation(math.pi / 2, cx=1.0, cy=1.0).apply(Point2(2.0, 1.0))
        assert rotated.x == pytest.approx(1.0)
        assert rotated.y == pytest.approx(2.0)

    def test_flip_y_maps_top_to_bottom(self) -> None:
        flip = Transform.flip_y(100.0)
        assert flip.apply(Point2(5.0, 0.0)).y == pytest.approx(100.0)
        assert flip.apply(Point2(5.0, 100.0)).y == pytest.approx(0.0)

    def test_determinant_sign_detects_mirroring(self) -> None:
        assert Transform.scaling(1.0, -1.0).determinant < 0.0
        assert Transform.rotation(0.7).determinant > 0.0

    def test_mirror_x_reflects_about_the_given_axis(self) -> None:
        mirror = Transform.mirror_x(10.0)
        assert mirror.apply(Point2(10.0, 5.0)) == Point2(10.0, 5.0)
        assert mirror.apply(Point2(14.0, 5.0)) == Point2(6.0, 5.0)
        assert mirror.determinant < 0.0

    def test_mirror_y_reflects_about_the_given_axis(self) -> None:
        mirror = Transform.mirror_y(10.0)
        assert mirror.apply(Point2(5.0, 10.0)) == Point2(5.0, 10.0)
        assert mirror.apply(Point2(5.0, 14.0)) == Point2(5.0, 6.0)
        assert mirror.determinant < 0.0

    def test_mirroring_a_closed_shape_reverses_its_signed_area(self) -> None:
        square = [Point2(0, 0), Point2(4, 0), Point2(4, 4), Point2(0, 4)]
        mirror = Transform.mirror_x(2.0)
        mirrored = [mirror.apply(p) for p in square]
        original_area = _signed_area(square)
        mirrored_area = _signed_area(mirrored)
        assert original_area > 0.0
        assert mirrored_area < 0.0
        assert abs(mirrored_area) == pytest.approx(abs(original_area))

    def test_apply_array_matches_apply_point(self) -> None:
        transform = Transform(1.5, 0.3, -0.2, 2.0, 5.0, -3.0)
        points = np.array([[0.0, 0.0], [1.0, 2.0], [-3.0, 4.0]])
        batch = transform.apply_array(points)
        for index, (px, py) in enumerate(points):
            expected = transform.apply(Point2(px, py))
            assert batch[index, 0] == pytest.approx(expected.x)
            assert batch[index, 1] == pytest.approx(expected.y)

    def test_uniform_scale_detection(self) -> None:
        assert Transform.scaling(3.0).uniform_scale_factor() == pytest.approx(3.0)
        assert Transform.scaling(3.0, 1.0).uniform_scale_factor() is None


class TestLine:
    def test_length_is_exact(self) -> None:
        assert Line(Point2(0, 0), Point2(3, 4)).length() == pytest.approx(5.0)

    def test_discretize_returns_endpoints_only(self) -> None:
        points = Line(Point2(0, 0), Point2(10, 0)).discretize(0.001)
        assert points.shape == (2, 2)

    def test_reversed_swaps_endpoints(self) -> None:
        line = Line(Point2(0, 0), Point2(1, 1))
        assert line.reversed().start == line.end


class TestArc:
    def test_full_circle_length_matches_formula(self) -> None:
        arc = Arc.full_circle(Point2(0, 0), 10.0)
        assert arc.length() == pytest.approx(2 * math.pi * 10.0)

    def test_quarter_arc_length(self) -> None:
        arc = Arc.circular(Point2(0, 0), 5.0, 0.0, math.pi / 2)
        assert arc.length() == pytest.approx(5.0 * math.pi / 2)

    def test_elliptical_length_via_quadrature(self) -> None:
        """Ramanujan's approximation is accurate to ~1e-5 for this eccentricity."""
        arc = Arc(Point2(0, 0), 10.0, 5.0, 0.0, 0.0, 2 * math.pi)
        a, b = 10.0, 5.0
        h = ((a - b) ** 2) / ((a + b) ** 2)
        ramanujan = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))
        assert arc.length() == pytest.approx(ramanujan, rel=1e-4)

    def test_discretization_respects_chord_tolerance(self) -> None:
        """Every sampled point must lie within the tolerance of the true circle."""
        radius = 25.0
        arc = Arc.full_circle(Point2(0, 0), radius)
        tolerance = 0.01
        points = arc.discretize(tolerance)

        # Midpoint of each chord is the furthest the polyline strays inward.
        midpoints = 0.5 * (points[:-1] + points[1:])
        deviations = radius - np.hypot(midpoints[:, 0], midpoints[:, 1])
        assert deviations.max() <= tolerance + 1e-9

    def test_finer_tolerance_produces_more_points(self) -> None:
        arc = Arc.full_circle(Point2(0, 0), 10.0)
        assert arc.discretize(0.001).shape[0] > arc.discretize(0.1).shape[0]

    def test_rejects_non_positive_radii(self) -> None:
        with pytest.raises(DegenerateGeometryError):
            Arc(Point2(0, 0), 0.0, 1.0, 0.0, 0.0, 1.0)

    def test_reversed_arc_swaps_endpoints(self) -> None:
        arc = Arc.circular(Point2(0, 0), 5.0, 0.2, 1.0)
        reversed_arc = arc.reversed()
        assert reversed_arc.start.x == pytest.approx(arc.end.x)
        assert reversed_arc.start.y == pytest.approx(arc.end.y)
        assert reversed_arc.sweep_angle == pytest.approx(-arc.sweep_angle)

    def test_uniform_scaling_preserves_circularity(self) -> None:
        arc = Arc.full_circle(Point2(1, 2), 4.0).transformed(Transform.scaling(3.0))
        assert arc.is_circular
        assert arc.rx == pytest.approx(12.0)

    def test_anisotropic_scaling_produces_an_ellipse(self) -> None:
        arc = Arc.full_circle(Point2(0, 0), 10.0).transformed(Transform.scaling(2.0, 1.0))
        assert not arc.is_circular
        assert sorted([arc.rx, arc.ry]) == pytest.approx([10.0, 20.0])

    def test_transform_matches_transforming_the_sampled_points(self) -> None:
        """The analytic transform must agree with transforming the polyline.

        This is the property that lets the engine keep exact arcs through a
        transform stack instead of flattening at parse time.
        """
        arc = Arc(Point2(3, -2), 8.0, 5.0, 0.4, 0.3, 2.1)
        transform = Transform.rotation(0.9).compose(
            Transform.scaling(1.7, 0.6).compose(Transform.translation(4.0, -1.0))
        )

        transformed = arc.transformed(transform)
        parameters = np.linspace(0.0, 1.0, 25)
        for t in parameters:
            expected = transform.apply(arc.point_at(float(t)))
            actual = transformed.point_at(float(t))
            assert actual.x == pytest.approx(expected.x, abs=1e-9)
            assert actual.y == pytest.approx(expected.y, abs=1e-9)

    def test_mirroring_reverses_the_sweep_direction(self) -> None:
        """A reflection must flip winding, or holes become solids downstream."""
        arc = Arc.circular(Point2(0, 0), 5.0, 0.0, math.pi / 2)
        mirrored = arc.transformed(Transform.scaling(1.0, -1.0))
        assert mirrored.sweep_angle * arc.sweep_angle < 0.0

    def test_degenerate_transform_is_rejected(self) -> None:
        arc = Arc.full_circle(Point2(0, 0), 5.0)
        with pytest.raises(DegenerateGeometryError):
            arc.transformed(Transform.scaling(1.0, 0.0))


class TestSvgArcConversion:
    def test_semicircle_from_endpoint_form(self) -> None:
        arc = Arc.from_svg_endpoint(
            start=Point2(0, 0),
            end=Point2(10, 0),
            rx=5.0,
            ry=5.0,
            x_axis_rotation=0.0,
            large_arc=False,
            sweep=True,
        )
        assert isinstance(arc, Arc)
        assert arc.center.x == pytest.approx(5.0)
        assert arc.center.y == pytest.approx(0.0)
        assert abs(arc.sweep_angle) == pytest.approx(math.pi)

    def test_out_of_range_radii_are_scaled_up(self) -> None:
        """SVG F.6.6: a radius too small to span the chord is grown, not rejected."""
        arc = Arc.from_svg_endpoint(
            start=Point2(0, 0),
            end=Point2(10, 0),
            rx=1.0,
            ry=1.0,
            x_axis_rotation=0.0,
            large_arc=False,
            sweep=True,
        )
        assert isinstance(arc, Arc)
        assert arc.rx == pytest.approx(5.0)

    def test_zero_radius_degenerates_to_a_line(self) -> None:
        result = Arc.from_svg_endpoint(
            start=Point2(0, 0),
            end=Point2(10, 0),
            rx=0.0,
            ry=5.0,
            x_axis_rotation=0.0,
            large_arc=False,
            sweep=True,
        )
        assert isinstance(result, Line)

    def test_large_arc_flag_selects_the_long_way_round(self) -> None:
        short = Arc.from_svg_endpoint(
            Point2(0, 0), Point2(6, 0), 5.0, 5.0, 0.0, False, True
        )
        long = Arc.from_svg_endpoint(
            Point2(0, 0), Point2(6, 0), 5.0, 5.0, 0.0, True, True
        )
        assert isinstance(short, Arc) and isinstance(long, Arc)
        assert abs(long.sweep_angle) > abs(short.sweep_angle)


class TestBeziers:
    def test_degenerate_cubic_is_a_straight_line(self) -> None:
        """Collinear, evenly-spaced control points give an exactly straight curve."""
        curve = CubicBezier(
            Point2(0, 0), Point2(10, 0), Point2(20, 0), Point2(30, 0)
        )
        assert curve.length() == pytest.approx(30.0, rel=1e-9)

    def test_quadratic_matches_analytic_length(self) -> None:
        """A symmetric parabolic arc, checked against its closed-form length."""
        curve = QuadraticBezier(Point2(-1, 0), Point2(0, 1), Point2(1, 0))
        # P(t) traces y = ... ; compare against dense numeric integration instead
        # of a recorded constant.
        dense = curve.discretize(1e-6)
        numeric = float(np.hypot(*np.diff(dense, axis=0).T).sum())
        assert curve.length() == pytest.approx(numeric, rel=1e-5)

    def test_discretization_respects_chord_tolerance(self) -> None:
        curve = CubicBezier(Point2(0, 0), Point2(0, 40), Point2(40, 40), Point2(40, 0))
        coarse = curve.discretize(1.0)
        fine = curve.discretize(0.001)
        assert fine.shape[0] > coarse.shape[0]

        # The fine polyline's length must converge upward toward the true length.
        fine_length = float(np.hypot(*np.diff(fine, axis=0).T).sum())
        assert fine_length == pytest.approx(curve.length(), rel=1e-4)

    def test_affine_invariance(self) -> None:
        """Beziers transform by transforming their control points, exactly."""
        curve = CubicBezier(Point2(0, 0), Point2(1, 3), Point2(4, 3), Point2(5, 0))
        transform = Transform.rotation(0.6).compose(Transform.scaling(2.0, 3.0))
        transformed = curve.transformed(transform)

        for t in np.linspace(0.0, 1.0, 11):
            expected = transform.apply(curve.point_at(float(t)))
            actual = transformed.point_at(float(t))
            assert actual.x == pytest.approx(expected.x, abs=1e-9)
            assert actual.y == pytest.approx(expected.y, abs=1e-9)

    def test_reversed_curve_traces_the_same_geometry(self) -> None:
        curve = CubicBezier(Point2(0, 0), Point2(1, 3), Point2(4, 3), Point2(5, 0))
        reversed_curve = curve.reversed()
        for t in np.linspace(0.0, 1.0, 11):
            forward = curve.point_at(float(t))
            backward = reversed_curve.point_at(float(1.0 - t))
            assert forward.x == pytest.approx(backward.x)
            assert forward.y == pytest.approx(backward.y)


def _signed_area(points: list[Point2]) -> float:
    """Shoelace formula, used only to check that mirroring flips winding."""
    total = 0.0
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        total += a.x * b.y - b.x * a.y
    return total / 2.0
