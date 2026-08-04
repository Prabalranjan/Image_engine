"""Shared pytest fixtures and geometry builders.

Fixtures here construct geometry *programmatically* wherever possible rather than
loading files.  A test that asserts "a 0.8 mm bridge is measured as 0.8 mm"
should fail when the thickness probe breaks — not when an unrelated change to the
DXF reader alters how a fixture file is imported.  File-based fixtures are
reserved for the parser and end-to-end tests, where the file *is* the thing under
test.
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath

import ezdxf
import pytest

from geometry_engine.config import EngineConfig, load_config
from geometry_engine.geometry.primitives import Arc, Line, Point2
from geometry_engine.geometry.shape import Document, Path, PathIntent
from geometry_engine.utils.units import Unit, UnitResolution


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@pytest.fixture
def config() -> EngineConfig:
    """The packaged default configuration."""
    return load_config()


@pytest.fixture
def mm_resolution() -> UnitResolution:
    """A declared millimetre unit resolution, for synthetic documents."""
    return UnitResolution.declared_unit(Unit.MILLIMETRE, method="test")


# --------------------------------------------------------------------------- #
# Geometry builders
# --------------------------------------------------------------------------- #
def rectangle(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    path_id: str = "rect",
    closed: bool = True,
    intent: PathIntent = PathIntent.CUT,
    layer: str = "CUT",
) -> Path:
    """Build an axis-aligned rectangle as four line segments.

    Wound anticlockwise, matching the engine's convention that positive signed
    area bounds material.
    """
    corners = [
        Point2(x, y),
        Point2(x + width, y),
        Point2(x + width, y + height),
        Point2(x, y + height),
    ]
    segments = tuple(Line(corners[i], corners[(i + 1) % 4]) for i in range(4))
    if not closed:
        segments = segments[:-1]
    return Path(
        id=path_id, segments=segments, closed=closed, layer=layer, intent=intent
    )


def circle(
    cx: float, cy: float, radius: float, *, path_id: str = "circle", layer: str = "CUT"
) -> Path:
    """Build a full circle as a single anticlockwise arc."""
    return Path(
        id=path_id,
        segments=(Arc.full_circle(Point2(cx, cy), radius),),
        closed=True,
        layer=layer,
    )


def polyline(
    points: list[tuple[float, float]],
    *,
    path_id: str = "poly",
    closed: bool = False,
    intent: PathIntent = PathIntent.CUT,
) -> Path:
    """Build an open or closed polyline through the given points."""
    vertices = [Point2(px, py) for px, py in points]
    segments = [Line(vertices[i], vertices[i + 1]) for i in range(len(vertices) - 1)]
    if closed and vertices[0] != vertices[-1]:
        segments.append(Line(vertices[-1], vertices[0]))
    return Path(
        id=path_id, segments=tuple(segments), closed=closed, intent=intent
    )


def document(*paths: Path, resolution: UnitResolution | None = None) -> Document:
    """Wrap paths into a document with a declared millimetre scale."""
    return Document(
        paths=tuple(paths),
        unit_resolution=resolution
        or UnitResolution.declared_unit(Unit.MILLIMETRE, method="test"),
        source_path="synthetic",
    )


# --------------------------------------------------------------------------- #
# Named scenario fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def simple_plate() -> Document:
    """A 100 x 60 plate with one 10 mm-diameter hole. Should analyse cleanly."""
    return document(
        rectangle(0, 0, 100, 60, path_id="outline"),
        circle(50, 30, 5, path_id="hole"),
    )


@pytest.fixture
def plate_with_island() -> Document:
    """A plate, a large hole, and a square of material floating inside the hole."""
    return document(
        rectangle(0, 0, 100, 60, path_id="outline"),
        circle(50, 30, 20, path_id="big_hole"),
        rectangle(45, 25, 10, 10, path_id="island"),
    )


@pytest.fixture
def fragmented_square() -> Document:
    """A square drawn as four *separate* open segments.

    This is what a traced or converted DXF actually looks like, and it is the
    case endpoint welding exists to handle.
    """
    corners = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
    paths = []
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        paths.append(
            Path(
                id=f"seg{index}",
                segments=(Line(Point2(*start), Point2(*end)),),
                closed=False,
            )
        )
    return document(*paths)


@pytest.fixture
def thin_web_design() -> Document:
    """Two 20 mm blocks joined by a 0.8 mm-wide bridge.

    The bridge width is exact, so the thickness probe has a known correct answer
    to be measured against.
    """
    return document(
        polyline(
            [
                (0.0, 0.0),
                (20.0, 0.0),
                (20.0, 9.6),
                (30.0, 9.6),
                (30.0, 0.0),
                (50.0, 0.0),
                (50.0, 20.0),
                (30.0, 20.0),
                (30.0, 10.4),
                (20.0, 10.4),
                (20.0, 20.0),
                (0.0, 20.0),
            ],
            path_id="dumbbell",
            closed=True,
        )
    )


# --------------------------------------------------------------------------- #
# File fixtures (parser and end-to-end tests only)
# --------------------------------------------------------------------------- #
@pytest.fixture
def svg_file(tmp_path: FilePath) -> FilePath:
    """A minimal SVG with a declared physical size, a hole and an engraving."""
    path = tmp_path / "part.svg"
    path.write_text(
        """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
     width="100mm" height="50mm" viewBox="0 0 100 50">
  <g inkscape:label="CUT">
    <rect x="0" y="0" width="100" height="50"/>
    <circle cx="50" cy="25" r="8"/>
  </g>
  <g inkscape:label="ENGRAVE">
    <path d="M 10 40 L 30 40"/>
  </g>
</svg>
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def unitless_svg_file(tmp_path: FilePath) -> FilePath:
    """An SVG with no physical size, forcing the 96-dpi assumption."""
    path = tmp_path / "unitless.svg"
    path.write_text(
        """<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96">
  <rect x="0" y="0" width="96" height="96"/>
</svg>
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def dxf_file(tmp_path: FilePath) -> FilePath:
    """A DXF declaring millimetres, with a welded outline and a bulge slot."""
    path = tmp_path / "part.dxf"
    drawing = ezdxf.new("R2010")
    drawing.header["$INSUNITS"] = 4  # millimetres
    msp = drawing.modelspace()

    corners = [(0, 0), (100, 0), (100, 50), (0, 50)]
    for index in range(4):
        msp.add_line(
            corners[index], corners[(index + 1) % 4], dxfattribs={"layer": "CUT"}
        )

    msp.add_circle((50, 25), 8, dxfattribs={"layer": "CUT"})
    # A rounded slot: bulge = 1 gives a semicircular cap.
    msp.add_lwpolyline(
        [(20, 12, 0, 0, 0.0), (30, 12, 0, 0, 1.0), (30, 18, 0, 0, 0.0), (20, 18, 0, 0, 1.0)],
        format="xyseb",
        close=True,
        dxfattribs={"layer": "CUT"},
    )
    drawing.saveas(str(path))
    return path


@pytest.fixture
def unitless_dxf_file(tmp_path: FilePath) -> FilePath:
    """A DXF with ``$INSUNITS = 0``, forcing the assumed-unit path."""
    path = tmp_path / "unitless.dxf"
    drawing = ezdxf.new("R2010")
    drawing.header["$INSUNITS"] = 0
    drawing.modelspace().add_circle((0, 0), 10)
    drawing.saveas(str(path))
    return path


# --------------------------------------------------------------------------- #
# Synthetic raster images (imaging pipeline tests)
# --------------------------------------------------------------------------- #
def _save_png(image, tmp_path: FilePath, name: str, dpi: tuple[int, int] = (96, 96)) -> FilePath:
    path = tmp_path / name
    image.save(path, dpi=dpi)
    return path


@pytest.fixture
def donut_image(tmp_path: FilePath) -> FilePath:
    """A filled square with a circular hole -- one outline, one void, no defects."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([40, 40, 360, 360], fill="black")
    draw.ellipse([150, 150, 250, 250], fill="white")
    return _save_png(image, tmp_path, "donut.png")


@pytest.fixture
def thin_neck_image(tmp_path: FilePath) -> FilePath:
    """Two blocks joined by a neck narrower than any plausible target width."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 20, 150, 180], fill="black")
    draw.rectangle([250, 20, 380, 180], fill="black")
    # At 96 DPI, 1 px = 25.4/96 = 0.2646 mm, so a 3 px neck is ~0.79 mm --
    # comfortably under a 4 mm target width.
    draw.rectangle([150, 95, 250, 98], fill="black")
    return _save_png(image, tmp_path, "thin_neck.png")


@pytest.fixture
def island_image(tmp_path: FilePath) -> FilePath:
    """An outer ring with a fully enclosed dot inside it -- a floating island."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse([40, 40, 360, 360], fill="black")
    draw.ellipse([120, 120, 280, 280], fill="white")
    draw.ellipse([170, 170, 230, 230], fill="black")
    return _save_png(image, tmp_path, "island.png")


# --------------------------------------------------------------------------- #
# Assertion helpers
# --------------------------------------------------------------------------- #
def approx_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    """Absolute-tolerance float comparison, for readable assertions."""
    return math.isclose(a, b, abs_tol=tol)
