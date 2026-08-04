"""Tests for the SVG and DXF readers.

The parser layer is where correctness for *manufacturing* diverges from
correctness for *display*, so these tests concentrate on the divergences: unit
resolution, the Y-axis flip, subpath splitting, bulge arcs and OCS handling.
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath

import ezdxf
import pytest

from geometry_engine.config import load_config
from geometry_engine.exceptions import (
    FileParseError,
    ParserError,
    UnitResolutionError,
    UnsupportedFormatError,
)
from geometry_engine.geometry.shape import PathIntent
from geometry_engine.parser import load_document, registry, supported_extensions
from geometry_engine.parser.base import PathIdAllocator


class TestRegistry:
    def test_both_formats_are_registered(self) -> None:
        assert ".svg" in supported_extensions()
        assert ".dxf" in supported_extensions()
        assert set(registry.formats()) == {"svg", "dxf", "image"}

    def test_unknown_extension_is_rejected(self, tmp_path: FilePath) -> None:
        target = tmp_path / "design.ai"
        target.write_text("x")
        with pytest.raises(UnsupportedFormatError):
            registry.for_path(target)

    def test_missing_file_is_rejected(self, config) -> None:
        with pytest.raises(ParserError):
            load_document("does_not_exist.svg", config)


class TestPathIdAllocator:
    def test_prefers_the_native_id(self) -> None:
        allocator = PathIdAllocator()
        assert allocator.allocate("outer_ring") == "outer_ring"

    def test_falls_back_to_a_counter(self) -> None:
        allocator = PathIdAllocator(prefix="p")
        assert allocator.allocate(None) == "p1"
        assert allocator.allocate(None) == "p2"

    def test_collisions_are_made_unique(self) -> None:
        allocator = PathIdAllocator()
        first = allocator.allocate("shape")
        second = allocator.allocate("shape")
        assert first != second

    def test_subpaths_are_suffixed(self) -> None:
        allocator = PathIdAllocator()
        assert allocator.allocate("compound", subpath=2) == "compound.2"

    def test_unsafe_characters_are_sanitised(self) -> None:
        assert "/" not in PathIdAllocator().allocate("a/b c")


class TestSvgReader:
    def test_declared_units_are_exact(self, svg_file: FilePath, config) -> None:
        doc = load_document(svg_file, config)
        assert doc.unit_resolution.declared
        assert doc.unit_resolution.scale_to_mm == pytest.approx(1.0)

    def test_physical_size_matches_the_declaration(self, svg_file: FilePath, config) -> None:
        bbox = load_document(svg_file, config).bbox(config.tolerance.chord)
        assert bbox.width == pytest.approx(100.0)
        assert bbox.height == pytest.approx(50.0)

    def test_y_axis_is_flipped_exactly_once(self, tmp_path: FilePath, config) -> None:
        """SVG grows Y downwards; a design cut without the flip comes out mirrored."""
        path = tmp_path / "flip.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="10" y="10" width="20" height="20"/></svg>',
            encoding="utf-8",
        )
        bbox = load_document(path, config).bbox(0.02)
        # The rect sits 10 below the top in SVG, so 70..90 from the bottom.
        assert bbox.min_y == pytest.approx(70.0)
        assert bbox.max_y == pytest.approx(90.0)

    def test_unitless_svg_assumes_96_dpi_and_says_so(
        self, unitless_svg_file: FilePath, config
    ) -> None:
        doc = load_document(unitless_svg_file, config)
        assert not doc.unit_resolution.declared
        assert doc.bbox(0.02).width == pytest.approx(25.4, rel=1e-6)
        assert any(note.code == "UNITS_ASSUMED" for note in doc.notes)

    def test_strict_mode_refuses_to_guess(self, unitless_svg_file: FilePath) -> None:
        strict = load_config(overrides={"units": {"mode": "strict"}})
        with pytest.raises(UnitResolutionError):
            load_document(unitless_svg_file, strict)

    def test_inch_units_convert(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "inches.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="2in" height="1in" '
            'viewBox="0 0 2 1"><rect x="0" y="0" width="2" height="1"/></svg>',
            encoding="utf-8",
        )
        assert load_document(path, config).bbox(0.02).width == pytest.approx(50.8)

    def test_compound_path_splits_into_subpaths(self, tmp_path: FilePath, config) -> None:
        """An outline and its hole must become separate contours."""
        path = tmp_path / "compound.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><path d="M 0 0 L 50 0 L 50 50 L 0 50 Z '
            'M 10 10 L 20 10 L 20 20 L 10 20 Z"/></svg>',
            encoding="utf-8",
        )
        doc = load_document(path, config)
        assert len(doc.paths) == 2
        assert all(p.closed for p in doc.paths)

    def test_transforms_compose_in_document_order(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "transform.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><g transform="translate(10,0)">'
            '<g transform="scale(2)"><rect x="0" y="0" width="10" height="10"/>'
            "</g></g></svg>",
            encoding="utf-8",
        )
        bbox = load_document(path, config).bbox(0.02)
        # scale first (0..20), then translate by 10 -> 10..30
        assert bbox.min_x == pytest.approx(10.0)
        assert bbox.max_x == pytest.approx(30.0)

    def test_rounded_rectangle_keeps_its_fillets(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "rounded.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="40" height="20" '
            'rx="5" ry="5"/></svg>',
            encoding="utf-8",
        )
        contour = load_document(path, config).paths[0]
        expected = 2 * (40 - 10) + 2 * (20 - 10) + 2 * math.pi * 5
        assert contour.exact_length == pytest.approx(expected, rel=1e-6)

    def test_circle_area_is_exact(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "circle.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><circle cx="50" cy="50" r="20"/></svg>',
            encoding="utf-8",
        )
        contour = load_document(path, config).paths[0]
        assert contour.exact_length == pytest.approx(2 * math.pi * 20)
        assert contour.area(0.001) == pytest.approx(math.pi * 400, rel=1e-4)

    def test_layer_names_drive_intent(self, svg_file: FilePath, config) -> None:
        doc = load_document(svg_file, config)
        engrave = [p for p in doc.paths if p.intent is PathIntent.ENGRAVE]
        assert len(engrave) == 1
        assert engrave[0].layer == "ENGRAVE"

    def test_hidden_elements_are_skipped(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "hidden.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="10" height="10"/>'
            '<rect x="20" y="20" width="10" height="10" style="display:none"/></svg>',
            encoding="utf-8",
        )
        assert len(load_document(path, config).paths) == 1

    def test_text_is_reported_as_unimported(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "text.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="10" height="10"/>'
            "<text x='5' y='5'>hello</text></svg>",
            encoding="utf-8",
        )
        doc = load_document(path, config)
        assert any(note.code == "UNSUPPORTED_ENTITY" for note in doc.notes)

    def test_empty_svg_is_flagged(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "empty.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="10mm" height="10mm" '
            'viewBox="0 0 10 10"></svg>',
            encoding="utf-8",
        )
        doc = load_document(path, config)
        assert len(doc.paths) == 0
        assert any(note.code == "EMPTY_DOCUMENT" for note in doc.notes)

    def test_malformed_xml_raises(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "broken.svg"
        path.write_text("<svg><rect", encoding="utf-8")
        with pytest.raises(FileParseError):
            load_document(path, config)

    def test_polygon_is_closed_and_polyline_is_not(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "polys.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100">'
            '<polygon points="0,0 10,0 10,10"/>'
            '<polyline points="20,20 30,20 30,30"/></svg>',
            encoding="utf-8",
        )
        doc = load_document(path, config)
        closed = {p.origin.entity_type: p.closed for p in doc.paths}
        assert closed["polygon"] is True
        assert closed["polyline"] is False


class TestDxfReader:
    def test_insunits_is_honoured(self, dxf_file: FilePath, config) -> None:
        doc = load_document(dxf_file, config)
        assert doc.unit_resolution.declared
        assert doc.unit_resolution.scale_to_mm == pytest.approx(1.0)

    def test_inch_drawings_are_converted(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "inches.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 1  # inches
        drawing.modelspace().add_circle((0, 0), 1.0)
        drawing.saveas(str(path))

        doc = load_document(path, config)
        assert doc.bbox(0.02).width == pytest.approx(50.8, rel=1e-3)

    def test_unitless_dxf_assumes_and_warns(
        self, unitless_dxf_file: FilePath, config
    ) -> None:
        doc = load_document(unitless_dxf_file, config)
        assert not doc.unit_resolution.declared
        assert any(note.code == "UNITS_ASSUMED" for note in doc.notes)

    def test_strict_mode_refuses_unitless_dxf(self, unitless_dxf_file: FilePath) -> None:
        strict = load_config(overrides={"units": {"mode": "strict"}})
        with pytest.raises(UnitResolutionError):
            load_document(unitless_dxf_file, strict)

    def test_bulge_becomes_a_true_arc(self, dxf_file: FilePath, config) -> None:
        """Ignoring bulges silently converts every fillet into a straight chord."""
        doc = load_document(dxf_file, config)
        slot = next(p for p in doc.paths if p.origin.entity_type == "LWPOLYLINE")
        # Two 10 mm straights plus two semicircular caps of radius 3.
        assert slot.exact_length == pytest.approx(2 * 10 + 2 * math.pi * 3, rel=1e-6)
        assert slot.closed

    def test_circle_is_closed(self, dxf_file: FilePath, config) -> None:
        doc = load_document(dxf_file, config)
        circle = next(p for p in doc.paths if p.origin.entity_type == "CIRCLE")
        assert circle.closed
        assert circle.exact_length == pytest.approx(2 * math.pi * 8)

    def test_lines_arrive_open_and_weld_later(self, dxf_file: FilePath, config) -> None:
        doc = load_document(dxf_file, config)
        lines = [p for p in doc.paths if p.origin.entity_type == "LINE"]
        assert len(lines) == 4
        assert all(not p.closed for p in lines)

    def test_ellipse_converts_to_an_exact_arc(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "ellipse.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        drawing.modelspace().add_ellipse((0, 0), major_axis=(10, 0), ratio=0.5)
        drawing.saveas(str(path))

        contour = load_document(path, config).paths[0]
        assert contour.closed
        # An inscribed polygon always under-reports area by roughly
        # (2/3) * perimeter * sagitta, so the tolerance here is tied to the
        # chord tolerance being requested rather than picked arbitrarily.
        assert contour.area(0.0001) == pytest.approx(math.pi * 10 * 5, rel=1e-4)

    def test_block_references_are_exploded(self, tmp_path: FilePath, config) -> None:
        """Geometry inside a block must be analysed, not silently dropped."""
        path = tmp_path / "blocks.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        block = drawing.blocks.new(name="HOLE")
        block.add_circle((0, 0), 2.0)
        msp = drawing.modelspace()
        msp.add_blockref("HOLE", (10, 10))
        msp.add_blockref("HOLE", (30, 10))
        drawing.saveas(str(path))

        doc = load_document(path, config)
        assert len(doc.paths) == 2
        assert doc.bbox(0.02).width == pytest.approx(24.0, rel=1e-3)

    def test_spline_is_imported(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "spline.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        drawing.modelspace().add_spline([(0, 0), (10, 10), (20, 0), (30, 10)])
        drawing.saveas(str(path))

        doc = load_document(path, config)
        assert len(doc.paths) == 1
        assert doc.paths[0].exact_length > 30.0

    def test_defpoints_layer_is_construction_geometry(
        self, tmp_path: FilePath, config
    ) -> None:
        path = tmp_path / "defpoints.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        drawing.modelspace().add_circle((0, 0), 5, dxfattribs={"layer": "DEFPOINTS"})
        drawing.saveas(str(path))

        contour = load_document(path, config).paths[0]
        assert contour.intent is PathIntent.GUIDE
        assert not contour.intent.is_manufactured

    def test_text_entities_are_skipped_with_a_note(self, tmp_path: FilePath, config) -> None:
        path = tmp_path / "text.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        msp = drawing.modelspace()
        msp.add_circle((0, 0), 5)
        msp.add_text("LABEL").set_placement((0, 10))
        drawing.saveas(str(path))

        doc = load_document(path, config)
        assert len(doc.paths) == 1
        assert any(note.code == "UNSUPPORTED_ENTITY" for note in doc.notes)

    def test_mirrored_extrusion_is_handled(self, tmp_path: FilePath, config) -> None:
        """Extrusion ``(0, 0, -1)`` mirrors the entity; ignoring it flips the part."""
        path = tmp_path / "ocs.dxf"
        drawing = ezdxf.new("R2010")
        drawing.header["$INSUNITS"] = 4
        drawing.modelspace().add_circle(
            (10, 0), 5, dxfattribs={"extrusion": (0, 0, -1)}
        )
        drawing.saveas(str(path))

        bbox = load_document(path, config).bbox(0.02)
        # In WCS the mirrored centre sits at x = -10, not +10.
        assert bbox.center.x == pytest.approx(-10.0, abs=1e-6)

    def test_provenance_is_recorded(self, dxf_file: FilePath, config) -> None:
        contour = load_document(dxf_file, config).paths[0]
        assert contour.origin is not None
        assert contour.origin.format == "dxf"
        assert contour.origin.native_id  # the DXF handle
        assert "DXF" in contour.origin.describe()
