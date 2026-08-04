"""Tests for the image-to-Document pipeline.

Mirrors the parser test conventions in ``test_parsers.py``: synthetic inputs
built programmatically, assertions against the same
:mod:`geometry_engine.geometry.topology` /
:mod:`geometry_engine.geometry.thickness` machinery the DXF/SVG path already
relies on, so a regression here would also be a regression there.
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath

import numpy as np
import pytest

from geometry_engine.config import EngineConfig
from geometry_engine.geometry.primitives import Arc, Line
from geometry_engine.geometry.thickness import measure_minimum_thickness
from geometry_engine.geometry.topology import build_topology
from geometry_engine.imaging.build_document import build_document_from_image
from geometry_engine.imaging.fitting import fit_contour
from geometry_engine.parser import load_document, supported_extensions


class TestRegistry:
    def test_image_extensions_are_registered(self) -> None:
        extensions = supported_extensions()
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            assert ext in extensions


class TestFitContour:
    def test_rectangle_fits_to_lines(self, config: EngineConfig) -> None:
        points = _densify_polygon([(0, 0), (50, 0), (50, 30), (0, 30)])
        segments = fit_contour(points, config)
        assert all(isinstance(s, Line) for s in segments)
        _assert_closed_loop(segments)

    def test_circle_fits_to_single_arc(self, config: EngineConfig) -> None:
        theta = np.linspace(0, 2 * math.pi, 200, endpoint=False)
        points = np.column_stack([50 + 20 * np.cos(theta), 50 + 20 * np.sin(theta)])
        segments = fit_contour(points, config)
        assert len(segments) == 1
        assert isinstance(segments[0], Arc)
        assert segments[0].rx == pytest.approx(20.0, abs=0.05)
        assert segments[0].center.distance_to(segments[0].center.__class__(50, 50)) < 0.05


class TestBuildDocumentFromImage:
    def test_donut_produces_outline_and_hole(
        self, donut_image: FilePath, config: EngineConfig
    ) -> None:
        document = build_document_from_image(donut_image, config)
        assert len(document.paths) == 2
        assert all(path.closed for path in document.paths)

        topology = build_topology(
            document, chord_tol=config.tolerance.chord, area_tol=config.tolerance.area
        )
        assert len(topology.material_nodes) == 1
        assert len(topology.void_nodes) == 1
        assert topology.islands() == ()

    def test_thin_neck_is_repaired_to_pass(
        self, thin_neck_image: FilePath, config: EngineConfig
    ) -> None:
        target = 4.0
        repaired_config = config.merged_with({"imaging": {"repair_target_width": target}})

        document = build_document_from_image(thin_neck_image, repaired_config)
        topology = build_topology(
            document,
            chord_tol=repaired_config.tolerance.chord,
            area_tol=repaired_config.tolerance.area,
        )
        thickness = measure_minimum_thickness(
            topology.material,
            target=target,
            floor=repaired_config.analysis.thin_features.probe_floor,
            iterations=repaired_config.analysis.thin_features.probe_iterations,
            area_tol=repaired_config.tolerance.area,
        )
        assert thickness.passes

        codes = {note.code for note in document.notes}
        assert "IMAGE_WIDTH_REPAIRED" in codes or "IMAGE_REPAIR_APPLIED" in codes

    def test_island_is_resolved_not_left_untouched(
        self, island_image: FilePath, config: EngineConfig
    ) -> None:
        document = build_document_from_image(island_image, config)
        topology = build_topology(
            document, chord_tol=config.tolerance.chord, area_tol=config.tolerance.area
        )
        # The repair loop must have either dropped the island or connected it;
        # either way, none should remain disconnected in the final geometry.
        assert topology.islands() == ()
        assert any(note.code == "IMAGE_ISLAND_DROPPED" for note in document.notes)


class TestEndToEnd:
    def test_load_document_dispatches_to_image_reader(
        self, donut_image: FilePath, config: EngineConfig
    ) -> None:
        document = load_document(donut_image, config)
        assert document.paths
        assert document.unit_resolution.source_unit.value == "px"


def _densify_polygon(corners: list[tuple[float, float]], n: int = 20) -> np.ndarray:
    points = []
    for i in range(len(corners)):
        a = np.array(corners[i])
        b = np.array(corners[(i + 1) % len(corners)])
        for t in np.linspace(0, 1, n, endpoint=False):
            points.append(a + (b - a) * t)
    return np.array(points)


def _assert_closed_loop(segments: tuple) -> None:
    for i in range(len(segments)):
        end = segments[i].end
        start = segments[(i + 1) % len(segments)].start
        assert end.distance_to(start) < 1e-6
