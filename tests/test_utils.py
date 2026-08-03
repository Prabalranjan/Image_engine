"""Tests for units, tolerance predicates and canonical geometric hashing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geometry_engine.exceptions import UnitResolutionError
from geometry_engine.utils.formatting import format_duration, format_length
from geometry_engine.utils.hashing import (
    canonical_polyline_key,
    content_digest,
    quantised_point_key,
)
from geometry_engine.utils.tolerance import (
    angle_between,
    is_close,
    is_zero,
    normalise_angle,
    points_close,
    quantise,
    signed_angle_difference,
)
from geometry_engine.utils.units import (
    DXF_INSUNITS,
    Unit,
    UnitResolution,
    parse_svg_length,
    to_millimetres,
)


class TestUnits:
    @pytest.mark.parametrize(
        ("unit", "expected"),
        [
            (Unit.MILLIMETRE, 1.0),
            (Unit.CENTIMETRE, 10.0),
            (Unit.METRE, 1000.0),
            (Unit.INCH, 25.4),
            (Unit.FOOT, 304.8),
            (Unit.MIL, 0.0254),
            (Unit.PIXEL, 25.4 / 96.0),
            (Unit.POINT, 25.4 / 72.0),
        ],
    )
    def test_conversion_factors(self, unit: Unit, expected: float) -> None:
        assert to_millimetres(1.0, unit) == pytest.approx(expected)

    def test_unitless_cannot_be_converted(self) -> None:
        """Converting a unitless value is a policy decision, not a table lookup."""
        with pytest.raises(UnitResolutionError):
            to_millimetres(1.0, Unit.UNITLESS)

    def test_dxf_insunits_covers_the_plausible_codes(self) -> None:
        assert DXF_INSUNITS[4] is Unit.MILLIMETRE
        assert DXF_INSUNITS[1] is Unit.INCH
        assert DXF_INSUNITS[0] is Unit.UNITLESS

    @pytest.mark.parametrize(
        ("text", "magnitude", "unit"),
        [
            ("210mm", 210.0, Unit.MILLIMETRE),
            ("8.5in", 8.5, Unit.INCH),
            ("1052.36", 1052.36, Unit.UNITLESS),
            ("  -3.5e2  ", -350.0, Unit.UNITLESS),
            ("12px", 12.0, Unit.PIXEL),
        ],
    )
    def test_parse_svg_length(self, text: str, magnitude: float, unit: Unit) -> None:
        parsed = parse_svg_length(text)
        assert parsed is not None
        assert parsed[0] == pytest.approx(magnitude)
        assert parsed[1] is unit

    @pytest.mark.parametrize("text", [None, "", "100%", "auto", "abc"])
    def test_unparseable_lengths_return_none(self, text: str | None) -> None:
        """Percentages carry no absolute size; guessing one would be dangerous."""
        assert parse_svg_length(text) is None

    def test_resolution_records_confidence(self) -> None:
        declared = UnitResolution.declared_unit(Unit.MILLIMETRE, method="dxf:insunits")
        assumed = UnitResolution.assumed(Unit.PIXEL, 0.2646, "svg:96dpi", "guessed")
        assert declared.declared and "declared" in declared.describe()
        assert not assumed.declared and "ASSUMED" in assumed.describe()


class TestTolerance:
    def test_scalar_predicates(self) -> None:
        assert is_close(1.0, 1.005, 0.01)
        assert not is_close(1.0, 1.05, 0.01)
        assert is_zero(1e-9, 1e-6)

    def test_points_close_uses_euclidean_distance(self) -> None:
        assert points_close((0, 0), (0.006, 0.006), 0.01)
        assert not points_close((0, 0), (0.008, 0.008), 0.01)

    def test_quantise_is_symmetric_about_zero(self) -> None:
        result = quantise(np.array([[-0.004, 0.004]]), 0.01)
        assert result[0, 0] == result[0, 1] == 0

    def test_quantise_rejects_non_positive_grid(self) -> None:
        with pytest.raises(ValueError):
            quantise(np.zeros((1, 2)), 0.0)

    def test_normalise_angle_wraps_into_first_turn(self) -> None:
        assert normalise_angle(-math.pi / 2) == pytest.approx(1.5 * math.pi)
        assert normalise_angle(3 * math.pi) == pytest.approx(math.pi)

    def test_signed_difference_takes_the_short_way(self) -> None:
        assert signed_angle_difference(0.1, 6.2) == pytest.approx(-0.1832, abs=1e-3)

    def test_angle_between_is_unsigned(self) -> None:
        u = np.array([1.0, 0.0])
        assert angle_between(u, np.array([0.0, 1.0])) == pytest.approx(math.pi / 2)
        assert angle_between(u, np.array([0.0, -1.0])) == pytest.approx(math.pi / 2)


class TestCanonicalHashing:
    """The four notions of "same geometry" must all collapse to one key."""

    SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    def _key(self, points: np.ndarray, closed: bool = True) -> str:
        return canonical_polyline_key(points, closed=closed, grid=0.01)

    def test_identical_geometry_matches(self) -> None:
        assert self._key(self.SQUARE) == self._key(self.SQUARE.copy())

    def test_reversed_winding_matches(self) -> None:
        assert self._key(self.SQUARE) == self._key(self.SQUARE[::-1])

    def test_rotated_start_vertex_matches(self) -> None:
        assert self._key(self.SQUARE) == self._key(np.roll(self.SQUARE, 2, axis=0))

    def test_within_tolerance_matches(self) -> None:
        jittered = self.SQUARE + 0.002
        assert self._key(self.SQUARE) == self._key(jittered)

    def test_explicit_closing_vertex_is_ignored(self) -> None:
        closed_form = np.vstack([self.SQUARE, self.SQUARE[:1]])
        assert self._key(self.SQUARE) == self._key(closed_form)

    def test_different_geometry_differs(self) -> None:
        other = self.SQUARE * 2.0
        assert self._key(self.SQUARE) != self._key(other)

    def test_translation_changes_the_key(self) -> None:
        """Position matters: two identical shapes 50 mm apart are not duplicates."""
        moved = self.SQUARE + np.array([50.0, 0.0])
        assert self._key(self.SQUARE) != self._key(moved)

    def test_open_and_closed_keys_differ(self) -> None:
        assert self._key(self.SQUARE, closed=True) != self._key(self.SQUARE, closed=False)

    def test_open_path_is_direction_invariant_but_not_rotation_invariant(self) -> None:
        line = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]])
        assert self._key(line, closed=False) == self._key(line[::-1], closed=False)
        assert self._key(line, closed=False) != self._key(
            np.roll(line, 1, axis=0), closed=False
        )

    def test_empty_input_is_handled(self) -> None:
        assert self._key(np.zeros((0, 2))) == self._key(np.zeros((0, 2)))

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError):
            canonical_polyline_key(np.zeros((4, 3)), closed=True, grid=0.01)

    def test_point_key_buckets_nearby_points(self) -> None:
        assert quantised_point_key((0.001, 0.001), 0.01) == quantised_point_key(
            (0.004, -0.004), 0.01
        )


class TestContentDigest:
    def test_is_stable_across_calls(self) -> None:
        payload = {"a": [1, 2, 3], "b": "text"}
        assert content_digest(payload) == content_digest(dict(payload))

    def test_distinguishes_structure(self) -> None:
        """Type framing must prevent ``["ab"]`` colliding with ``["a", "b"]``."""
        assert content_digest(["ab"]) != content_digest(["a", "b"])

    def test_handles_numpy_arrays(self) -> None:
        array = np.arange(6, dtype=np.float64).reshape(3, 2)
        assert content_digest(array) == content_digest(array.copy())
        assert content_digest(array) != content_digest(array * 2)

    def test_dict_ordering_is_irrelevant(self) -> None:
        assert content_digest({"a": 1, "b": 2}) == content_digest({"b": 2, "a": 1})


class TestFormatting:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(9.44, "9.4s"), (75, "1m 15s"), (3669, "1h 01m 09s"), (-1, "-")],
    )
    def test_format_duration(self, seconds: float, expected: str) -> None:
        assert format_duration(seconds) == expected

    def test_format_length_switches_to_metres(self) -> None:
        assert format_length(999.0) == "999.00 mm"
        assert format_length(41283.44) == "41.283 m"
