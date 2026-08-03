"""Tests for derived geometry: measurements, welding, topology and thickness.

These cover the modules where the engine's manufacturing intelligence actually
lives, so each test states the *physical* property being asserted rather than
just an expected number.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from geometry_engine.geometry.bbox import BoundingBox
from geometry_engine.geometry.graph import cluster_points, weld_open_paths
from geometry_engine.geometry.measurements import (
    centroid,
    drop_consecutive_duplicates,
    interior_angles,
    is_counter_clockwise,
    polygon_area,
    polyline_length,
    resample_by_arclength,
    signed_area,
)
from geometry_engine.geometry.primitives import Line, Point2
from geometry_engine.geometry.shape import Path
from geometry_engine.geometry.thickness import measure_minimum_thickness
from geometry_engine.geometry.topology import build_topology

from .conftest import document, polyline, rectangle


class TestBoundingBox:
    def test_empty_box_is_the_union_identity(self) -> None:
        empty = BoundingBox.empty()
        box_a = BoundingBox(0, 0, 10, 10)
        assert empty.is_empty
        assert empty.union(box_a) == box_a
        assert box_a.union(empty) == box_a

    def test_measurements(self) -> None:
        bbox = BoundingBox(10, 20, 40, 60)
        assert bbox.width == 30.0
        assert bbox.height == 40.0
        assert bbox.area == 1200.0
        assert bbox.diagonal == pytest.approx(50.0)
        assert bbox.center == Point2(25.0, 40.0)

    def test_from_points(self) -> None:
        bbox = BoundingBox.from_points(np.array([[1.0, 5.0], [-2.0, 3.0], [4.0, 9.0]]))
        assert bbox.as_tuple() == (-2.0, 3.0, 4.0, 9.0)

    def test_containment_and_intersection(self) -> None:
        outer = BoundingBox(0, 0, 100, 100)
        inner = BoundingBox(10, 10, 20, 20)
        far = BoundingBox(200, 200, 210, 210)
        assert outer.contains(inner)
        assert not inner.contains(outer)
        assert outer.intersects(inner)
        assert not outer.intersects(far)

    def test_expanded(self) -> None:
        assert BoundingBox(0, 0, 10, 10).expanded(1.0).as_tuple() == (-1, -1, 11, 11)


class TestMeasurements:
    SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    def test_signed_area_sign_encodes_winding(self) -> None:
        """The sign distinguishes material from hole; it must not be discarded."""
        assert signed_area(self.SQUARE) == pytest.approx(100.0)
        assert signed_area(self.SQUARE[::-1]) == pytest.approx(-100.0)
        assert is_counter_clockwise(self.SQUARE)
        assert not is_counter_clockwise(self.SQUARE[::-1])

    def test_area_ignores_the_closing_vertex(self) -> None:
        closed = np.vstack([self.SQUARE, self.SQUARE[:1]])
        assert polygon_area(closed) == pytest.approx(polygon_area(self.SQUARE))

    def test_degenerate_ring_has_zero_area(self) -> None:
        assert signed_area(np.array([[0.0, 0.0], [1.0, 1.0]])) == 0.0

    def test_polyline_length(self) -> None:
        assert polyline_length(self.SQUARE) == pytest.approx(30.0)

    def test_centroid_of_a_square(self) -> None:
        assert centroid(self.SQUARE) == pytest.approx((5.0, 5.0))

    def test_centroid_falls_back_for_degenerate_rings(self) -> None:
        line = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 0.0]])
        assert centroid(line) == pytest.approx((4.0, 0.0))

    def test_drop_consecutive_duplicates(self) -> None:
        points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        assert drop_consecutive_duplicates(points, 1e-9).shape[0] == 3

    def test_interior_angles_of_a_square_are_right_angles(self) -> None:
        angles = interior_angles(self.SQUARE, closed=True)
        assert angles.shape[0] == 4
        assert np.allclose(angles, math.pi / 2)

    def test_interior_angles_detect_a_hairpin(self) -> None:
        spike = np.array([[0.0, 0.0], [10.0, 0.2], [0.0, 0.4]])
        angles = interior_angles(spike, closed=False)
        assert angles.min() < math.radians(5.0)

    def test_open_polyline_excludes_endpoints(self) -> None:
        assert interior_angles(self.SQUARE, closed=False).shape[0] == 2

    def test_resample_produces_uniform_spacing(self) -> None:
        line = np.array([[0.0, 0.0], [100.0, 0.0]])
        resampled = resample_by_arclength(line, spacing=10.0)
        steps = np.diff(resampled[:, 0])
        assert resampled.shape[0] == 11
        assert np.allclose(steps, steps[0])

    def test_resample_respects_the_sample_ceiling(self) -> None:
        line = np.array([[0.0, 0.0], [10000.0, 0.0]])
        assert resample_by_arclength(line, spacing=0.001, max_samples=500).shape[0] == 500


class TestPointClustering:
    def test_nearby_points_merge(self) -> None:
        points = np.array([[0.0, 0.0], [0.005, 0.0], [10.0, 10.0]])
        labels = cluster_points(points, tol=0.01)
        assert labels[0] == labels[1]
        assert labels[2] != labels[0]

    def test_floor_bucketing_catches_the_rounding_edge_case(self) -> None:
        """Points straddling a lattice boundary must still merge.

        With ``round``-based bucketing these two land two cells apart and the
        weld is silently missed; ``floor`` bucketing is provably complete.
        """
        points = np.array([[0.0049, 0.0], [0.0149, 0.0]])
        labels = cluster_points(points, tol=0.01)
        assert labels[0] == labels[1]

    def test_clustering_is_transitive(self) -> None:
        chain = np.array([[0.0, 0.0], [0.009, 0.0], [0.018, 0.0]])
        labels = cluster_points(chain, tol=0.01)
        assert len(set(labels.tolist())) == 1

    def test_empty_input(self) -> None:
        assert cluster_points(np.zeros((0, 2)), tol=0.01).shape == (0,)


class TestWelding:
    def test_four_segments_become_one_closed_loop(self, fragmented_square) -> None:
        """The core reason welding exists, stated as a test."""
        result = weld_open_paths(fragmented_square.paths, tol=0.01)
        assert len(result.paths) == 1
        assert result.paths[0].closed
        assert result.loops_closed == 1
        assert result.merged_count == 4
        assert result.paths[0].exact_length == pytest.approx(200.0)

    def test_welded_loop_has_correct_enclosed_area(self, fragmented_square) -> None:
        """Segments must be re-oriented during merging, or the area is wrong."""
        result = weld_open_paths(fragmented_square.paths, tol=0.01)
        assert result.paths[0].area(0.02) == pytest.approx(2500.0)

    def test_reversed_segments_are_reoriented(self) -> None:
        """A chain containing a backwards segment must still close correctly."""
        paths = [
            Path(id="a", segments=(Line(Point2(0, 0), Point2(10, 0)),), closed=False),
            # Deliberately stored end-to-start relative to the chain direction.
            Path(id="b", segments=(Line(Point2(10, 10), Point2(10, 0)),), closed=False),
            Path(id="c", segments=(Line(Point2(10, 10), Point2(0, 10)),), closed=False),
            Path(id="d", segments=(Line(Point2(0, 10), Point2(0, 0)),), closed=False),
        ]
        result = weld_open_paths(tuple(paths), tol=0.01)
        assert len(result.paths) == 1
        assert result.paths[0].closed
        assert result.paths[0].area(0.02) == pytest.approx(100.0)

    def test_closed_paths_pass_through_untouched(self) -> None:
        square = rectangle(0, 0, 10, 10, path_id="square")
        result = weld_open_paths((square,), tol=0.01)
        assert result.paths == (square,)
        assert not result.changed

    def test_branch_points_are_left_alone(self) -> None:
        """Three contours meeting at a point is ambiguous; guessing is worse."""
        paths = [
            Path(id="a", segments=(Line(Point2(0, 0), Point2(10, 0)),), closed=False),
            Path(id="b", segments=(Line(Point2(10, 0), Point2(20, 0)),), closed=False),
            Path(id="c", segments=(Line(Point2(10, 0), Point2(10, 10)),), closed=False),
        ]
        result = weld_open_paths(tuple(paths), tol=0.01)
        assert result.branch_points
        assert len(result.paths) >= 2

    def test_auto_close_bridges_a_small_gap(self) -> None:
        almost = polyline(
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0.02)],
            path_id="almost",
            closed=False,
        )
        result = weld_open_paths((almost,), tol=0.001, auto_close_gap=0.05)
        assert result.auto_closed == 1
        assert result.paths[0].closed

    def test_auto_close_is_skipped_for_a_real_gap(self) -> None:
        gapped = polyline(
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 5)], path_id="gap", closed=False
        )
        result = weld_open_paths((gapped,), tol=0.001, auto_close_gap=0.05)
        assert result.auto_closed == 0
        assert not result.paths[0].closed


class TestTopology:
    def test_hole_is_placed_at_depth_one(self, simple_plate, config) -> None:
        topology = build_topology(
            simple_plate, chord_tol=config.tolerance.chord, area_tol=config.tolerance.area
        )
        assert len(topology.nodes) == 2
        outline = topology.by_path_id["outline"]
        hole = topology.by_path_id["hole"]
        assert outline.depth == 0 and outline.is_material
        assert hole.depth == 1 and hole.is_void
        assert hole.parent == outline.index

    def test_island_is_placed_at_depth_two(self, plate_with_island, config) -> None:
        """Depth-2 even parity is the exact definition of a floating island."""
        topology = build_topology(
            plate_with_island,
            chord_tol=config.tolerance.chord,
            area_tol=config.tolerance.area,
        )
        island = topology.by_path_id["island"]
        assert island.depth == 2
        assert island.is_material
        assert island.is_island
        assert len(topology.islands()) == 1

    def test_material_area_subtracts_holes_and_adds_islands_back(
        self, plate_with_island, config
    ) -> None:
        topology = build_topology(
            plate_with_island,
            chord_tol=config.tolerance.chord,
            area_tol=config.tolerance.area,
        )
        expected = 100 * 60 - math.pi * 20**2 + 10 * 10
        assert topology.material_area == pytest.approx(expected, rel=1e-3)

    def test_island_forms_its_own_component(self, plate_with_island, config) -> None:
        topology = build_topology(
            plate_with_island,
            chord_tol=config.tolerance.chord,
            area_tol=config.tolerance.area,
        )
        assert len(topology.components) == 2

    def test_separate_parts_are_both_roots(self, config) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"),
            rectangle(50, 0, 10, 10, path_id="b"),
        )
        topology = build_topology(doc, chord_tol=0.02, area_tol=1e-4)
        assert len(topology.roots) == 2
        assert topology.max_depth == 0

    def test_open_paths_are_excluded(self, config) -> None:
        doc = document(polyline([(0, 0), (10, 0), (10, 10)], path_id="open"))
        topology = build_topology(doc, chord_tol=0.02, area_tol=1e-4)
        assert topology.nodes == ()

    def test_duplicate_rings_do_not_create_a_containment_cycle(self, config) -> None:
        """Two coincident rings each "contain" the other; the build must not hang."""
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"),
            rectangle(0, 0, 10, 10, path_id="b"),
        )
        topology = build_topology(doc, chord_tol=0.02, area_tol=1e-4)
        assert topology.max_depth == 0
        assert len(topology.nodes) == 2

    def test_self_intersecting_ring_is_flagged_but_kept(self, config) -> None:
        bowtie = polyline(
            [(0, 0), (10, 10), (10, 0), (0, 10)], path_id="bowtie", closed=True
        )
        topology = build_topology(document(bowtie), chord_tol=0.02, area_tol=1e-6)
        assert "bowtie" in topology.invalid_path_ids

    def test_three_level_nesting(self, config) -> None:
        doc = document(
            rectangle(0, 0, 100, 100, path_id="l0"),
            rectangle(10, 10, 80, 80, path_id="l1"),
            rectangle(20, 20, 60, 60, path_id="l2"),
            rectangle(30, 30, 40, 40, path_id="l3"),
        )
        topology = build_topology(doc, chord_tol=0.02, area_tol=1e-4)
        assert [topology.by_path_id[f"l{i}"].depth for i in range(4)] == [0, 1, 2, 3]
        assert topology.max_depth == 3
        assert len(topology.islands()) == 1  # only l2


class TestThickness:
    """The thickness probe has exact answers available, so it is checked against them."""

    def test_a_solid_plate_passes(self) -> None:
        result = measure_minimum_thickness(
            MultiPolygon([box(0, 0, 40, 40)]),
            target=1.5,
            floor=0.05,
            iterations=14,
            area_tol=1e-4,
        )
        assert result.passes
        assert result.min_thickness is None
        assert result.region_count == 0

    def test_sharp_corners_do_not_produce_false_positives(self) -> None:
        """The reason mitre joins are used instead of the textbook round joins.

        With round joins, opening cannot reach into a convex corner, so a
        perfectly healthy plate reports thin regions at all four of its corners.
        """
        star = MultiPolygon(
            [box(0, 0, 40, 40).union(box(15, 40, 25, 55)).union(box(40, 15, 55, 25))]
        )
        result = measure_minimum_thickness(
            star, target=5.0, floor=0.05, iterations=14, area_tol=1e-4
        )
        assert result.passes

    def test_known_bridge_width_is_measured_exactly(self) -> None:
        bridge = (
            box(0, 0, 20, 20)
            .union(box(20.8, 0, 40, 20))
            .union(box(19.6, 9.6, 21.2, 10.4))
        )
        result = measure_minimum_thickness(
            bridge, target=3.0, floor=0.05, iterations=20, area_tol=1e-4
        )
        assert not result.passes
        assert result.min_thickness == pytest.approx(0.8, abs=0.01)
        assert result.region_count >= 1

    def test_thin_region_is_located_at_the_bridge(self) -> None:
        bridge = (
            box(0, 0, 20, 20)
            .union(box(20.8, 0, 40, 20))
            .union(box(19.6, 9.6, 21.2, 10.4))
        )
        result = measure_minimum_thickness(
            bridge, target=3.0, floor=0.05, iterations=20, area_tol=1e-4
        )
        region = result.thin_regions[0]
        assert 19.0 < region.location.x < 22.0
        assert 9.0 < region.location.y < 11.0

    def test_a_gap_is_not_reported_as_thin_material(self) -> None:
        """A thin *slot* leaves thick material; the two must not be confused."""
        slotted = box(0, 0, 40, 40).difference(box(5, 19.85, 35, 20.15))
        result = measure_minimum_thickness(
            slotted, target=1.5, floor=0.05, iterations=14, area_tol=1e-4
        )
        assert result.passes

    def test_below_floor_is_reported_as_unresolved(self) -> None:
        hairline = (
            box(0, 0, 20, 20)
            .union(box(20.02, 0, 40, 20))
            .union(box(19.9, 9.99, 20.12, 10.01))
        )
        result = measure_minimum_thickness(
            hairline, target=3.0, floor=0.5, iterations=10, area_tol=1e-5
        )
        assert not result.passes
        assert not result.resolved

    def test_empty_geometry_passes_trivially(self) -> None:
        result = measure_minimum_thickness(
            MultiPolygon(), target=1.5, floor=0.05, iterations=10, area_tol=1e-4
        )
        assert result.passes
