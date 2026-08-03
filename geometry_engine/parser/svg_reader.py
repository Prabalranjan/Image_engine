"""SVG -> internal representation.

Scope and strategy
------------------
SVG is a document format for *rendering*, not for manufacturing, and most of it
is irrelevant here.  This reader extracts exactly what becomes a toolpath:
``<path>``, ``<rect>``, ``<circle>``, ``<ellipse>``, ``<line>``, ``<polyline>``
and ``<polygon>``, walked through arbitrarily nested ``<g>`` transforms.

Path data (the ``d`` attribute) is parsed with :mod:`svgpathtools`, which
correctly implements the genuinely fiddly parts of the grammar — implicit
``lineto`` after ``moveto``, smooth-curve reflection, relative/absolute pairing,
elliptical-arc flags packed without separators.  Everything else — the transform
stack, ``viewBox``, unit resolution, the Y-axis flip — is handled here, because
those are exactly the parts where correctness for *manufacturing* differs from
correctness for *display*.

Three things this reader gets right that naive importers do not
--------------------------------------------------------------

**1. Unit resolution is explicit and its confidence is reported.**  ``width="210mm"``
with a ``viewBox`` yields an exact millimetre scale.  A bare ``width="1052"`` does
not: the file is only meaningful under the CSS convention of 96 user units per
inch.  Both are supported; only the first is marked ``declared``, and the report
says which happened.  Cutting a design at the wrong scale is the most expensive
mistake in this whole pipeline.

**2. The Y axis is flipped exactly once, at the root.**  SVG's Y grows downward.
Skipping the flip mirrors every part; applying it per element corrupts nested
transforms.  It is folded into the single root transform.

**3. Subpaths become separate contours.**  One ``<path>`` with three ``M``
commands is three contours — typically an outline and two holes.  Treating it as
one object would make containment analysis, and therefore hole and island
detection, impossible.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path as FilePath
from typing import Any

from svgpathtools import parse_path
from svgpathtools.path import Arc as SvgArc
from svgpathtools.path import CubicBezier as SvgCubic
from svgpathtools.path import Line as SvgLine
from svgpathtools.path import QuadraticBezier as SvgQuad

from ..config import EngineConfig
from ..exceptions import FileParseError, UnitResolutionError
from ..geometry.primitives import (
    Arc,
    CubicBezier,
    Line,
    Point2,
    QuadraticBezier,
    Segment,
    Transform,
)
from ..geometry.shape import Document, Path, PathIntent, PathOrigin
from ..logging_setup import get_logger
from ..utils.units import Unit, UnitResolution, parse_svg_length, to_millimetres
from .base import DocumentParser, ParseAccumulator, PathIdAllocator, register_parser

__all__ = ["SvgReader"]

_log = get_logger(__name__)

_SVG_NS = "http://www.w3.org/2000/svg"

#: Elements that carry geometry we can cut.
_GEOMETRY_TAGS = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
)

#: Elements we knowingly ignore without warning: they carry no outline.
_IGNORED_TAGS = frozenset(
    {
        "defs", "metadata", "title", "desc", "style", "script", "filter",
        "linearGradient", "radialGradient", "pattern", "clipPath", "mask",
        "marker", "symbol", "namedview", "sodipodi:namedview", "animate",
        "animateTransform", "animateMotion", "set", "switch", "foreignObject",
    }
)

#: Layer-name conventions mapped to manufacturing intent.
_INTENT_KEYWORDS: tuple[tuple[str, PathIntent], ...] = (
    ("engrave", PathIntent.ENGRAVE),
    ("raster", PathIntent.ENGRAVE),
    ("etch", PathIntent.ENGRAVE),
    ("score", PathIntent.SCORE),
    ("crease", PathIntent.SCORE),
    ("guide", PathIntent.GUIDE),
    ("construction", PathIntent.GUIDE),
    ("annotation", PathIntent.ANNOTATION),
    ("dimension", PathIntent.ANNOTATION),
)

_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True, slots=True)
class _RootFrame:
    """Resolved mapping from SVG content coordinates to the internal frame."""

    transform: Transform
    resolution: UnitResolution
    canvas_width_mm: float | None
    canvas_height_mm: float | None


@register_parser
class SvgReader(DocumentParser):
    """Reads SVG files into the internal representation."""

    format_name = "svg"
    extensions = (".svg",)

    def parse(self, file_path: FilePath, config: EngineConfig) -> Document:
        """Read an SVG file and return a normalised document."""
        try:
            tree = ElementTree.parse(file_path)
        except ElementTree.ParseError as exc:
            raise FileParseError(f"{file_path.name} is not well-formed XML: {exc}") from exc
        except OSError as exc:
            raise FileParseError(f"Cannot read {file_path}: {exc}") from exc

        root = tree.getroot()
        if _local_name(root.tag) != "svg":
            raise FileParseError(
                f"{file_path.name} has root element <{_local_name(root.tag)}>, expected <svg>"
            )

        accumulator = ParseAccumulator()
        frame = self._resolve_root_frame(root, config, accumulator)
        allocator = PathIdAllocator(prefix="svg")

        # "default" rather than "root": SVG has no layer concept, so ungrouped
        # elements need a name, and this one reads sensibly in the report.
        for element, inherited, layer in self._walk(
            root, frame.transform, "default", accumulator
        ):
            self._convert_element(element, inherited, layer, allocator, accumulator, config)

        if not accumulator.paths:
            accumulator.note(
                code="EMPTY_DOCUMENT",
                severity="critical",
                message="No cuttable geometry was found in the SVG",
                detail=(
                    "The file may contain only raster images, text that has not been "
                    "converted to outlines, or elements referenced through <use>."
                ),
            )

        metadata: dict[str, Any] = {
            "canvas_width_mm": frame.canvas_width_mm,
            "canvas_height_mm": frame.canvas_height_mm,
            "element_count": sum(1 for _ in root.iter()),
        }
        title = root.find(f"{{{_SVG_NS}}}title")
        if title is not None and title.text:
            metadata["title"] = title.text.strip()

        return Document(
            paths=tuple(accumulator.paths),
            unit_resolution=frame.resolution,
            source_path=str(file_path),
            notes=tuple(accumulator.as_notes()),
            metadata=metadata,
        )

    # ------------------------------------------------------------------ #
    # Root frame: units and the Y flip
    # ------------------------------------------------------------------ #
    def _resolve_root_frame(
        self,
        root: ElementTree.Element,
        config: EngineConfig,
        accumulator: ParseAccumulator,
    ) -> _RootFrame:
        """Establish the content -> millimetre mapping and the Y-axis flip.

        The four cases, in the order they are tested:

        ==========================  =========================================
        Input                        Scale
        ==========================  =========================================
        ``viewBox`` + physical size  exact: ``width_mm / viewBox_width``
        ``viewBox`` + unitless size  viewport ratio x 96 dpi  (assumed)
        no ``viewBox`` + any size    content is CSS px -> 25.4/96 mm per unit
        nothing                      96 dpi over the content extent (assumed)
        ==========================  =========================================
        """
        view_box = _parse_view_box(root.get("viewBox"))
        width = parse_svg_length(root.get("width"))
        height = parse_svg_length(root.get("height"))
        px_to_mm = 25.4 / config.units.svg_user_units_per_inch

        if view_box is not None:
            min_x, min_y, box_width, box_height = view_box
            scale, resolution = self._scale_from_viewbox(
                box_width, box_height, width, height, px_to_mm, config
            )
            # Order matters: shift the viewBox origin to zero, flip about the
            # viewBox height (still in content units), then scale to mm.
            transform = (
                Transform.scaling(scale)
                .compose(Transform.flip_y(box_height))
                .compose(Transform.translation(-min_x, -min_y))
            )
            if not resolution.declared:
                accumulator.note(
                    code="UNITS_ASSUMED",
                    severity="warning",
                    message="SVG declares no physical size; assumed 96 dpi",
                    detail=resolution.detail,
                )
            return _RootFrame(
                transform=transform,
                resolution=resolution,
                canvas_width_mm=box_width * scale,
                canvas_height_mm=box_height * scale,
            )

        # No viewBox: content coordinates are CSS pixels by definition.
        scale = px_to_mm
        if width is not None and width[1].is_physical:
            resolution = UnitResolution.declared_unit(
                Unit.PIXEL,
                method="svg:no-viewbox-physical-size",
                detail=(
                    f"Root width={width[0]:g}{width[1].value} with no viewBox; "
                    f"content coordinates are CSS pixels (1 px = 1/96 in)."
                ),
            )
            canvas_height_mm = to_millimetres(height[0], height[1]) if height and height[1].is_physical else None
        else:
            self._require_permissive(config, "SVG has neither a viewBox nor a physical size")
            resolution = UnitResolution.assumed(
                Unit.PIXEL,
                scale_to_mm=px_to_mm,
                method="svg:assumed-96dpi",
                detail=(
                    "The file declares no physical size, so 96 user units per inch "
                    "was assumed. Verify the part size before cutting."
                ),
            )
            accumulator.note(
                code="UNITS_ASSUMED",
                severity="warning",
                message="SVG declares no physical size; assumed 96 dpi",
                detail=resolution.detail,
            )
            canvas_height_mm = None

        height_in_units = (
            to_millimetres(height[0], height[1]) / scale
            if height and height[1].is_physical
            else (height[0] if height else 0.0)
        )
        transform = Transform.scaling(scale).compose(Transform.flip_y(height_in_units))
        return _RootFrame(
            transform=transform,
            resolution=resolution,
            canvas_width_mm=(width[0] * scale if width and not width[1].is_physical else None),
            canvas_height_mm=canvas_height_mm,
        )

    def _scale_from_viewbox(
        self,
        box_width: float,
        box_height: float,
        width: tuple[float, Unit] | None,
        height: tuple[float, Unit] | None,
        px_to_mm: float,
        config: EngineConfig,
    ) -> tuple[float, UnitResolution]:
        """Content-units-to-millimetres factor for a document with a viewBox."""
        if width is not None and width[1].is_physical and box_width > 0.0:
            scale = to_millimetres(width[0], width[1]) / box_width
            return scale, UnitResolution.declared_unit(
                width[1],
                method="svg:viewbox-and-width",
                detail=(
                    f"Root width={width[0]:g}{width[1].value} over a viewBox "
                    f"{box_width:g} units wide gives {scale:.6g} mm per unit."
                ),
            )

        if height is not None and height[1].is_physical and box_height > 0.0:
            scale = to_millimetres(height[0], height[1]) / box_height
            return scale, UnitResolution.declared_unit(
                height[1],
                method="svg:viewbox-and-height",
                detail=(
                    f"Root height={height[0]:g}{height[1].value} over a viewBox "
                    f"{box_height:g} units tall gives {scale:.6g} mm per unit."
                ),
            )

        self._require_permissive(config, "SVG viewBox has no physical width or height")

        if width is not None and box_width > 0.0:
            scale = (width[0] / box_width) * px_to_mm
            detail = (
                f"Root width={width[0]:g} is unitless, so it was read as CSS pixels: "
                f"{scale:.6g} mm per viewBox unit at "
                f"{config.units.svg_user_units_per_inch:g} units/inch."
            )
        else:
            scale = px_to_mm
            detail = (
                f"No physical size given; viewBox units were read as CSS pixels at "
                f"{config.units.svg_user_units_per_inch:g} units/inch."
            )
        return scale, UnitResolution.assumed(
            Unit.PIXEL, scale_to_mm=scale, method="svg:assumed-96dpi", detail=detail
        )

    @staticmethod
    def _require_permissive(config: EngineConfig, reason: str) -> None:
        """Abort in strict unit mode; otherwise let the caller fall back."""
        if config.units.mode == "strict":
            raise UnitResolutionError(
                f"{reason}. Strict unit mode refuses to guess. "
                f"Set units.mode=permissive to analyse with an assumed scale."
            )

    # ------------------------------------------------------------------ #
    # Tree walking
    # ------------------------------------------------------------------ #
    def _walk(
        self,
        element: ElementTree.Element,
        transform: Transform,
        layer: str,
        accumulator: ParseAccumulator,
    ) -> Iterator[tuple[ElementTree.Element, Transform, str]]:
        """Depth-first walk yielding geometry elements with flattened transforms.

        Iterative rather than recursive: SVGs produced by tracing tools nest
        groups hundreds deep, and recursion would risk a ``RecursionError`` on a
        file that is otherwise perfectly valid.
        """
        stack: list[tuple[ElementTree.Element, Transform, str]] = [(element, transform, layer)]

        while stack:
            node, parent_transform, parent_layer = stack.pop()
            for child in reversed(list(node)):
                tag = _local_name(child.tag)
                if tag in _IGNORED_TAGS:
                    continue

                child_transform = parent_transform.compose(_parse_transform(child.get("transform")))
                child_layer = _layer_name(child, parent_layer)

                if tag in _GEOMETRY_TAGS:
                    if _is_hidden(child):
                        accumulator.skip(f"hidden <{tag}>")
                        continue
                    yield child, child_transform, child_layer
                elif tag in ("g", "a", "svg"):
                    stack.append((child, child_transform, child_layer))
                elif tag in ("text", "tspan", "image", "use"):
                    accumulator.skip(f"<{tag}>")
                else:
                    accumulator.skip(f"<{tag}>")

    # ------------------------------------------------------------------ #
    # Element conversion
    # ------------------------------------------------------------------ #
    def _convert_element(
        self,
        element: ElementTree.Element,
        transform: Transform,
        layer: str,
        allocator: PathIdAllocator,
        accumulator: ParseAccumulator,
        config: EngineConfig,
    ) -> None:
        """Convert one geometry element into zero or more contours."""
        tag = _local_name(element.tag)
        native_id = element.get("id")
        intent = _intent_for(layer, element)

        try:
            subpaths = list(self._element_subpaths(tag, element, config))
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            _log.warning("Skipping malformed <%s> (%s): %s", tag, native_id or "-", exc)
            accumulator.skip(f"malformed <{tag}>")
            return

        for subpath_index, (segments, closed) in enumerate(subpaths):
            if not segments:
                continue
            transformed = _transform_segments(segments, transform)
            if not transformed:
                accumulator.skip(f"degenerate <{tag}>")
                continue
            accumulator.add(
                Path(
                    id=allocator.allocate(native_id, subpath_index),
                    segments=tuple(transformed),
                    closed=closed,
                    layer=layer,
                    intent=intent,
                    origin=PathOrigin(
                        format="svg",
                        entity_type=tag,
                        native_id=native_id,
                        index=allocator.count,
                        subpath_index=subpath_index,
                    ),
                    attributes=_style_attributes(element),
                )
            )

    def _element_subpaths(
        self,
        tag: str,
        element: ElementTree.Element,
        config: EngineConfig,
    ) -> Iterator[tuple[list[Segment], bool]]:
        """Yield ``(segments, closed)`` for each subpath of an element."""
        if tag == "path":
            yield from self._path_subpaths(element.get("d", ""), config)
        elif tag == "rect":
            yield self._rect(element), True
        elif tag == "circle":
            yield self._circle(element), True
        elif tag == "ellipse":
            yield self._ellipse(element), True
        elif tag == "line":
            yield self._line(element), False
        elif tag in ("polyline", "polygon"):
            yield self._poly(element, closed=tag == "polygon"), tag == "polygon"

    def _path_subpaths(
        self, data: str, config: EngineConfig
    ) -> Iterator[tuple[list[Segment], bool]]:
        """Split ``d`` path data into subpaths and convert each to segments.

        Each ``M`` command starts a new contour.  Splitting here — rather than
        emitting one giant multi-part path — is what lets the topology builder
        see an outline and its holes as separate rings.
        """
        if not data.strip():
            return

        parsed = parse_path(data)
        current: list[Segment] = []
        last_end: complex | None = None

        for piece in parsed:
            # svgpathtools returns a flat segment list; a discontinuity between
            # one segment's end and the next one's start is exactly where an `M`
            # command started a new subpath.
            if last_end is not None and abs(piece.start - last_end) > 1e-9:
                if current:
                    yield current, _is_closed(current)
                current = []

            converted = _convert_svg_segment(piece)
            if converted is not None:
                current.append(converted)
            last_end = piece.end

        if current:
            yield current, _is_closed(current)

    # -- primitive shapes -------------------------------------------------- #
    @staticmethod
    def _rect(element: ElementTree.Element) -> list[Segment]:
        """Convert ``<rect>``, honouring ``rx``/``ry`` corner rounding."""
        x = _float_attr(element, "x", 0.0)
        y = _float_attr(element, "y", 0.0)
        width = _float_attr(element, "width", 0.0)
        height = _float_attr(element, "height", 0.0)
        if width <= 0.0 or height <= 0.0:
            return []

        rx = _float_attr(element, "rx", math.nan)
        ry = _float_attr(element, "ry", math.nan)
        if math.isnan(rx) and math.isnan(ry):
            rx = ry = 0.0
        elif math.isnan(rx):
            rx = ry
        elif math.isnan(ry):
            ry = rx
        rx = min(max(rx, 0.0), width / 2.0)
        ry = min(max(ry, 0.0), height / 2.0)

        if rx <= 0.0 or ry <= 0.0:
            corners = [
                Point2(x, y),
                Point2(x + width, y),
                Point2(x + width, y + height),
                Point2(x, y + height),
            ]
            return [Line(corners[i], corners[(i + 1) % 4]) for i in range(4)]

        # Rounded rectangle: four straight runs joined by four quarter arcs.
        # Angles are expressed in the SVG (Y-down) frame; the root flip handles
        # the conversion, so no sign juggling is needed here.
        return [
            Line(Point2(x + rx, y), Point2(x + width - rx, y)),
            Arc(Point2(x + width - rx, y + ry), rx, ry, 0.0, -math.pi / 2, math.pi / 2),
            Line(Point2(x + width, y + ry), Point2(x + width, y + height - ry)),
            Arc(Point2(x + width - rx, y + height - ry), rx, ry, 0.0, 0.0, math.pi / 2),
            Line(Point2(x + width - rx, y + height), Point2(x + rx, y + height)),
            Arc(Point2(x + rx, y + height - ry), rx, ry, 0.0, math.pi / 2, math.pi / 2),
            Line(Point2(x, y + height - ry), Point2(x, y + ry)),
            Arc(Point2(x + rx, y + ry), rx, ry, 0.0, math.pi, math.pi / 2),
        ]

    @staticmethod
    def _circle(element: ElementTree.Element) -> list[Segment]:
        """Convert ``<circle>`` to a single full-turn arc."""
        radius = _float_attr(element, "r", 0.0)
        if radius <= 0.0:
            return []
        center = Point2(_float_attr(element, "cx", 0.0), _float_attr(element, "cy", 0.0))
        return [Arc.full_circle(center, radius)]

    @staticmethod
    def _ellipse(element: ElementTree.Element) -> list[Segment]:
        """Convert ``<ellipse>`` to a single full-turn arc."""
        rx = _float_attr(element, "rx", 0.0)
        ry = _float_attr(element, "ry", 0.0)
        if rx <= 0.0 or ry <= 0.0:
            return []
        center = Point2(_float_attr(element, "cx", 0.0), _float_attr(element, "cy", 0.0))
        return [Arc(center, rx, ry, 0.0, 0.0, 2.0 * math.pi)]

    @staticmethod
    def _line(element: ElementTree.Element) -> list[Segment]:
        """Convert ``<line>``."""
        start = Point2(_float_attr(element, "x1", 0.0), _float_attr(element, "y1", 0.0))
        end = Point2(_float_attr(element, "x2", 0.0), _float_attr(element, "y2", 0.0))
        return [] if start == end else [Line(start, end)]

    @staticmethod
    def _poly(element: ElementTree.Element, closed: bool) -> list[Segment]:
        """Convert ``<polyline>`` / ``<polygon>``."""
        numbers = [float(match.group()) for match in _NUMBER_RE.finditer(element.get("points", ""))]
        if len(numbers) < 4:
            return []
        points = [Point2(numbers[i], numbers[i + 1]) for i in range(0, len(numbers) - 1, 2)]
        segments = [Line(points[i], points[i + 1]) for i in range(len(points) - 1)]
        if closed and points[0] != points[-1]:
            segments.append(Line(points[-1], points[0]))
        return segments


# --------------------------------------------------------------------------- #
# Conversion helpers
# --------------------------------------------------------------------------- #
def _convert_svg_segment(piece: Any) -> Segment | None:
    """Map one :mod:`svgpathtools` segment onto an engine primitive."""
    if isinstance(piece, SvgLine):
        start, end = _to_point(piece.start), _to_point(piece.end)
        return None if start == end else Line(start, end)

    if isinstance(piece, SvgCubic):
        return CubicBezier(
            _to_point(piece.start),
            _to_point(piece.control1),
            _to_point(piece.control2),
            _to_point(piece.end),
        )

    if isinstance(piece, SvgQuad):
        return QuadraticBezier(
            _to_point(piece.start), _to_point(piece.control), _to_point(piece.end)
        )

    if isinstance(piece, SvgArc):
        result = Arc.from_svg_endpoint(
            start=_to_point(piece.start),
            end=_to_point(piece.end),
            rx=float(piece.radius.real),
            ry=float(piece.radius.imag),
            x_axis_rotation=math.radians(float(piece.rotation)),
            large_arc=bool(piece.large_arc),
            sweep=bool(piece.sweep),
        )
        return result

    _log.debug("Unhandled svgpathtools segment type %s", type(piece).__name__)
    return None


def _transform_segments(segments: Sequence[Segment], transform: Transform) -> list[Segment]:
    """Apply a transform to every segment, dropping any that degenerate.

    A transform can legitimately collapse an arc onto a line (a zero scale on one
    axis).  That raises rather than producing a malformed arc, so it is caught
    here and the segment is replaced by the straight chord, which is what the
    collapsed geometry actually is.
    """
    result: list[Segment] = []
    for segment in segments:
        try:
            result.append(segment.transformed(transform))
        except Exception:  # DegenerateGeometryError and numeric edge cases
            start = transform.apply(segment.start)
            end = transform.apply(segment.end)
            if start != end:
                result.append(Line(start, end))
    return result


def _to_point(value: complex) -> Point2:
    """svgpathtools stores coordinates as complex numbers."""
    return Point2(float(value.real), float(value.imag))


def _is_closed(segments: list[Segment], tol: float = 1e-9) -> bool:
    """Whether a subpath's endpoints coincide.

    Endpoint coincidence is used rather than the presence of a ``Z`` command:
    exporters routinely omit ``Z`` while still writing a final ``L`` back to the
    start, and both mean a closed contour to a laser.
    """
    if len(segments) < 2:
        return False
    return segments[0].start.distance_to(segments[-1].end) <= tol


# --------------------------------------------------------------------------- #
# XML helpers
# --------------------------------------------------------------------------- #
def _local_name(tag: str) -> str:
    """Strip the XML namespace from a tag name."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _float_attr(element: ElementTree.Element, name: str, default: float) -> float:
    """Read a numeric attribute, tolerating a unit suffix such as ``px``."""
    raw = element.get(name)
    if raw is None:
        return default
    parsed = parse_svg_length(raw)
    return parsed[0] if parsed is not None else default


def _parse_view_box(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse a ``viewBox`` attribute into ``(min_x, min_y, width, height)``."""
    if not raw:
        return None
    values = [float(match.group()) for match in _NUMBER_RE.finditer(raw)]
    if len(values) != 4 or values[2] <= 0.0 or values[3] <= 0.0:
        return None
    return values[0], values[1], values[2], values[3]


def _parse_transform(raw: str | None) -> Transform:
    """Parse an SVG ``transform`` attribute into a single affine transform.

    SVG applies a transform list left to right, so ``translate(...) scale(...)``
    means "translate the already-scaled coordinates" — composition order that is
    easy to get backwards and produces subtly displaced geometry when you do.
    """
    if not raw:
        return Transform.identity()

    result = Transform.identity()
    for match in _TRANSFORM_RE.finditer(raw):
        name = match.group(1)
        args = [float(number.group()) for number in _NUMBER_RE.finditer(match.group(2))]
        result = result.compose(_transform_from(name, args))
    return result


def _transform_from(name: str, args: list[float]) -> Transform:
    """Build one transform primitive from a parsed SVG transform function."""
    if name == "matrix" and len(args) == 6:
        return Transform(*args)
    if name == "translate" and args:
        return Transform.translation(args[0], args[1] if len(args) > 1 else 0.0)
    if name == "scale" and args:
        return Transform.scaling(args[0], args[1] if len(args) > 1 else args[0])
    if name == "rotate" and args:
        angle = math.radians(args[0])
        if len(args) >= 3:
            return Transform.rotation(angle, args[1], args[2])
        return Transform.rotation(angle)
    if name == "skewX" and args:
        return Transform(1.0, 0.0, math.tan(math.radians(args[0])), 1.0, 0.0, 0.0)
    if name == "skewY" and args:
        return Transform(1.0, math.tan(math.radians(args[0])), 0.0, 1.0, 0.0, 0.0)
    return Transform.identity()


def _layer_name(element: ElementTree.Element, inherited: str) -> str:
    """Resolve a layer name, preferring Inkscape's label convention."""
    label = element.get("{http://www.inkscape.org/namespaces/inkscape}label")
    if label:
        return label
    if _local_name(element.tag) == "g":
        group_id = element.get("id")
        if group_id:
            return group_id
    return inherited


def _is_hidden(element: ElementTree.Element) -> bool:
    """Whether an element is invisible and therefore not manufactured."""
    style = element.get("style", "")
    if "display:none" in style.replace(" ", "") or element.get("display") == "none":
        return True
    return element.get("visibility") == "hidden"


def _intent_for(layer: str, element: ElementTree.Element) -> PathIntent:
    """Infer manufacturing intent from layer naming conventions.

    Conventions live here, in the parser, so that no analyzer ever has to reason
    about what a layer is called.
    """
    haystack = f"{layer} {element.get('id') or ''} {element.get('class') or ''}".lower()
    for keyword, intent in _INTENT_KEYWORDS:
        if keyword in haystack:
            return intent
    return PathIntent.CUT


def _style_attributes(element: ElementTree.Element) -> dict[str, str]:
    """Preserve presentation attributes for future exporters and AI modules."""
    keys = ("style", "fill", "stroke", "stroke-width", "class")
    return {key: value for key in keys if (value := element.get(key)) is not None}
