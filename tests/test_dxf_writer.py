"""Round-trip tests for the DXF exporter.

The cheapest correctness check that doesn't require opening the file in CAD
software: write a document out, read it back with the engine's own
`dxf_reader.py`, and assert the geometry survived. If a future change to either
side breaks the round-trip, this fails immediately rather than only when
someone notices a warped part on the shop floor.
"""

from __future__ import annotations

from pathlib import Path as FilePath

import pytest

from geometry_engine.config import EngineConfig
from geometry_engine.exporter import write_dxf
from geometry_engine.geometry.primitives import Arc, Line, Point2
from geometry_engine.geometry.shape import Document, Path
from geometry_engine.parser import load_document
from geometry_engine.utils.units import Unit, UnitResolution


def _document_with_hole() -> Document:
    outline = Path(
        id="outline",
        segments=(
            Line(Point2(0, 0), Point2(100, 0)),
            Line(Point2(100, 0), Point2(100, 50)),
            Line(Point2(100, 50), Point2(0, 50)),
            Line(Point2(0, 50), Point2(0, 0)),
        ),
        closed=True,
        layer="CUT",
    )
    hole = Path(
        id="hole",
        segments=(Arc.full_circle(Point2(50, 25), 8.0),),
        closed=True,
        layer="CUT",
    )
    return Document(
        paths=(outline, hole),
        unit_resolution=UnitResolution.declared_unit(Unit.MILLIMETRE, method="test"),
    )


class TestDxfWriter:
    def test_round_trips_through_the_existing_reader(
        self, tmp_path: FilePath, config: EngineConfig
    ) -> None:
        document = _document_with_hole()
        destination = tmp_path / "out.dxf"
        write_dxf(document, destination)

        reread = load_document(destination, config)

        assert len(reread.paths) == len(document.paths)
        original_bbox = document.bbox(config.tolerance.chord)
        reread_bbox = reread.bbox(config.tolerance.chord)
        assert reread_bbox.width == pytest.approx(original_bbox.width, abs=1e-6)
        assert reread_bbox.height == pytest.approx(original_bbox.height, abs=1e-6)

    def test_full_circle_becomes_a_native_circle_entity(
        self, tmp_path: FilePath
    ) -> None:
        document = _document_with_hole()
        destination = tmp_path / "circle.dxf"
        write_dxf(document, destination)

        import ezdxf

        drawing = ezdxf.readfile(str(destination))
        circle_entities = list(drawing.modelspace().query("CIRCLE"))
        assert len(circle_entities) == 1
        assert circle_entities[0].dxf.radius == pytest.approx(8.0)

    def test_insunits_is_millimetres(self, tmp_path: FilePath) -> None:
        document = _document_with_hole()
        destination = tmp_path / "units.dxf"
        write_dxf(document, destination)

        import ezdxf

        drawing = ezdxf.readfile(str(destination))
        assert drawing.header["$INSUNITS"] == 4
