"""DXF -> internal representation.

Scope and strategy
------------------
DXF is the format real fabrication work arrives in, and it is far messier than
SVG.  This reader handles the entity types that carry cuttable outlines —
``LINE``, ``LWPOLYLINE``, ``POLYLINE``, ``ARC``, ``CIRCLE``, ``ELLIPSE``,
``SPLINE``, ``SOLID`` — and explodes ``INSERT`` block references so that
geometry nested inside blocks is analysed rather than silently dropped.

Four DXF-specific traps this reader handles
-------------------------------------------

**1. ``$INSUNITS`` is very often 0 (unitless).**  A unitless DXF cut at the
wrong scale is the most expensive error in this pipeline.  The reader falls back
to the configured assumption and records a ``UNITS_ASSUMED`` note so the report
states plainly that the size was guessed.

**2. Polyline bulges are arcs, not straight lines.**  An ``LWPOLYLINE`` vertex
carries a *bulge* value encoding a circular arc to the next vertex.  Importers
that ignore bulges turn every rounded slot into a polygon — changing part
geometry, cut length and, for a fillet, the very feature the fillet existed to
provide.  Bulges are converted to exact :class:`Arc` segments.

**3. Entities live in their own Object Coordinate System.**  A ``CIRCLE`` with
extrusion ``(0, 0, -1)`` is mirrored relative to world coordinates.  Reading its
centre verbatim silently mirrors the part.  OCS-to-WCS conversion is applied via
:mod:`ezdxf`'s own transform.

**4. Blocks nest.**  ``INSERT`` entities reference blocks that themselves contain
``INSERT`` entities, with scaling, rotation and arrays.  These are flattened
through :mod:`ezdxf`'s virtual-entity machinery, with a depth limit so a
self-referential block cannot hang the analysis.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path as FilePath
from typing import Any

import ezdxf
from ezdxf.document import Drawing
from ezdxf.entities import DXFEntity
from ezdxf.math import bulge_to_arc

from ..config import EngineConfig
from ..exceptions import FileParseError, UnitResolutionError
from ..geometry.primitives import Arc, CubicBezier, Line, Point2, Segment
from ..geometry.shape import Document, Path, PathIntent, PathOrigin
from ..logging_setup import get_logger
from ..utils.units import DXF_INSUNITS, Unit, UnitResolution, to_millimetres
from .base import DocumentParser, ParseAccumulator, PathIdAllocator, register_parser

__all__ = ["DxfReader"]

_log = get_logger(__name__)

#: Maximum block nesting depth to expand.  Deeper than this in a real design
#: means either generated geometry or a cyclic block reference; either way,
#: stopping and reporting beats an unbounded expansion.
_MAX_BLOCK_DEPTH = 12

#: AutoCAD's conventional non-plotting layer for construction points.
_NON_PLOTTING_LAYERS = frozenset({"defpoints"})

_INTENT_KEYWORDS: tuple[tuple[str, PathIntent], ...] = (
    ("engrave", PathIntent.ENGRAVE),
    ("etch", PathIntent.ENGRAVE),
    ("raster", PathIntent.ENGRAVE),
    ("mark", PathIntent.ENGRAVE),
    ("score", PathIntent.SCORE),
    ("crease", PathIntent.SCORE),
    ("fold", PathIntent.SCORE),
    ("construction", PathIntent.GUIDE),
    ("guide", PathIntent.GUIDE),
    ("centerline", PathIntent.GUIDE),
    ("dim", PathIntent.ANNOTATION),
    ("text", PathIntent.ANNOTATION),
    ("note", PathIntent.ANNOTATION),
    ("title", PathIntent.ANNOTATION),
)


@register_parser
class DxfReader(DocumentParser):
    """Reads DXF files into the internal representation."""

    format_name = "dxf"
    extensions = (".dxf",)

    def parse(self, file_path: FilePath, config: EngineConfig) -> Document:
        """Read a DXF file and return a normalised document."""
        try:
            drawing = ezdxf.readfile(str(file_path))
        except OSError as exc:
            raise FileParseError(f"Cannot read {file_path}: {exc}") from exc
        except ezdxf.DXFStructureError as exc:
            raise FileParseError(f"{file_path.name} is not a valid DXF: {exc}") from exc

        accumulator = ParseAccumulator()
        resolution = self._resolve_units(drawing, config, accumulator)
        scale = resolution.scale_to_mm
        allocator = PathIdAllocator(prefix="dxf")

        modelspace = drawing.modelspace()
        for entity in self._expand(modelspace, accumulator, depth=0):
            self._convert_entity(entity, scale, allocator, accumulator, config)

        if not accumulator.paths:
            accumulator.note(
                code="EMPTY_DOCUMENT",
                severity="critical",
                message="No cuttable geometry was found in the DXF model space",
                detail=(
                    "Geometry may live in a paper-space layout rather than model "
                    "space, or consist only of text and dimensions."
                ),
            )

        metadata = {
            "dxf_version": drawing.dxfversion,
            "acad_release": drawing.acad_release,
            "insunits_code": _header_value(drawing, "$INSUNITS", 0),
            "layer_count": len(drawing.layers),
        }

        return Document(
            paths=tuple(accumulator.paths),
            unit_resolution=resolution,
            source_path=str(file_path),
            notes=tuple(accumulator.as_notes()),
            metadata=metadata,
        )

    # ------------------------------------------------------------------ #
    # Units
    # ------------------------------------------------------------------ #
    def _resolve_units(
        self,
        drawing: Drawing,
        config: EngineConfig,
        accumulator: ParseAccumulator,
    ) -> UnitResolution:
        """Resolve drawing units from ``$INSUNITS``, or fall back with a warning."""
        code = int(_header_value(drawing, "$INSUNITS", 0) or 0)
        unit = DXF_INSUNITS.get(code)

        if unit is not None and unit.is_physical:
            return UnitResolution.declared_unit(
                unit,
                method="dxf:insunits",
                detail=f"Header $INSUNITS={code} declares {unit.value}.",
            )

        if config.units.mode == "strict":
            raise UnitResolutionError(
                f"DXF header $INSUNITS={code} does not declare a physical unit. "
                f"Strict unit mode refuses to guess; set units.mode=permissive "
                f"or fix the source file."
            )

        assumed = Unit(config.units.dxf_assumed_unit)
        detail = (
            f"Header $INSUNITS={code} carries no physical unit, so {assumed.value} "
            f"was assumed. Confirm the part size before cutting."
        )
        accumulator.note(
            code="UNITS_ASSUMED",
            severity="warning",
            message=f"DXF declares no units; assumed {assumed.value}",
            detail=detail,
        )
        return UnitResolution.assumed(
            assumed,
            scale_to_mm=to_millimetres(1.0, assumed),
            method="dxf:assumed",
            detail=detail,
        )

    # ------------------------------------------------------------------ #
    # Entity expansion
    # ------------------------------------------------------------------ #
    def _expand(
        self,
        entities: Any,
        accumulator: ParseAccumulator,
        depth: int,
    ) -> Iterator[DXFEntity]:
        """Yield drawable entities, recursively exploding block references."""
        for entity in entities:
            dxftype = entity.dxftype()

            if dxftype == "INSERT":
                if depth >= _MAX_BLOCK_DEPTH:
                    accumulator.skip(f"INSERT beyond depth {_MAX_BLOCK_DEPTH}")
                    continue
                try:
                    yield from self._expand(
                        entity.virtual_entities(), accumulator, depth + 1
                    )
                except Exception as exc:  # ezdxf raises varied errors on bad blocks
                    _log.warning("Cannot expand INSERT %s: %s", _handle(entity), exc)
                    accumulator.skip("unexpandable INSERT")
                continue

            yield entity

    # ------------------------------------------------------------------ #
    # Entity conversion
    # ------------------------------------------------------------------ #
    def _convert_entity(
        self,
        entity: DXFEntity,
        scale: float,
        allocator: PathIdAllocator,
        accumulator: ParseAccumulator,
        config: EngineConfig,
    ) -> None:
        """Convert one DXF entity into zero or more contours."""
        dxftype = entity.dxftype()
        layer = str(getattr(entity.dxf, "layer", "0"))

        try:
            converted = self._entity_subpaths(entity, dxftype, scale, config)
        except Exception as exc:
            _log.warning("Skipping malformed %s %s: %s", dxftype, _handle(entity), exc)
            accumulator.skip(f"malformed {dxftype}")
            return

        if converted is None:
            accumulator.skip(dxftype)
            return

        intent = _intent_for(layer, dxftype)
        for subpath_index, (segments, closed) in enumerate(converted):
            if not segments:
                continue
            accumulator.add(
                Path(
                    id=allocator.allocate(_handle(entity), subpath_index),
                    segments=tuple(segments),
                    closed=closed,
                    layer=layer,
                    intent=intent,
                    origin=PathOrigin(
                        format="dxf",
                        entity_type=dxftype,
                        native_id=_handle(entity),
                        index=allocator.count,
                        subpath_index=subpath_index,
                    ),
                    attributes=_entity_attributes(entity),
                )
            )

    def _entity_subpaths(
        self,
        entity: DXFEntity,
        dxftype: str,
        scale: float,
        config: EngineConfig,
    ) -> list[tuple[list[Segment], bool]] | None:
        """Dispatch on entity type. ``None`` means "not convertible"."""
        if dxftype == "LINE":
            return [(self._line(entity, scale), False)]
        if dxftype in ("LWPOLYLINE", "POLYLINE"):
            return [self._polyline(entity, dxftype, scale)]
        if dxftype == "ARC":
            return [(self._arc(entity, scale), False)]
        if dxftype == "CIRCLE":
            return [(self._circle(entity, scale), True)]
        if dxftype == "ELLIPSE":
            return [self._ellipse(entity, scale)]
        if dxftype == "SPLINE":
            return [self._spline(entity, scale, config)]
        if dxftype == "SOLID":
            return [(self._solid(entity, scale), True)]
        return None

    # -- individual entity types ------------------------------------------ #
    @staticmethod
    def _line(entity: DXFEntity, scale: float) -> list[Segment]:
        """``LINE`` -> one straight segment."""
        start = _point(entity.dxf.start, scale)
        end = _point(entity.dxf.end, scale)
        return [] if start == end else [Line(start, end)]

    @staticmethod
    def _arc(entity: DXFEntity, scale: float) -> list[Segment]:
        """``ARC`` -> one circular arc, honouring the OCS extrusion direction.

        DXF stores arc angles anticlockwise *in the entity's own coordinate
        system*.  When the extrusion points into the screen (``z = -1``) the
        entity is mirrored in world space, which reverses the apparent sweep. Not
        handling this produces an arc bulging the wrong way — a silent geometry
        change that no amount of downstream analysis can detect.
        """
        center = _ocs_point(entity, entity.dxf.center, scale)
        radius = float(entity.dxf.radius) * scale
        start_angle = math.radians(float(entity.dxf.start_angle))
        end_angle = math.radians(float(entity.dxf.end_angle))
        sweep = (end_angle - start_angle) % (2.0 * math.pi)
        if sweep <= 1e-12:
            sweep = 2.0 * math.pi

        if _is_mirrored(entity):
            start_angle = math.pi - start_angle
            sweep = -sweep

        return [Arc.circular(center, radius, start_angle, sweep)]

    @staticmethod
    def _circle(entity: DXFEntity, scale: float) -> list[Segment]:
        """``CIRCLE`` -> one full-turn arc; always a closed contour."""
        center = _ocs_point(entity, entity.dxf.center, scale)
        radius = float(entity.dxf.radius) * scale
        if radius <= 0.0:
            return []
        return [Arc.full_circle(center, radius)]

    @staticmethod
    def _ellipse(entity: DXFEntity, scale: float) -> tuple[list[Segment], bool]:
        """``ELLIPSE`` -> one elliptical arc.

        DXF describes an ellipse by its centre, a *major axis vector* and a minor
        axis ratio, with parameters measured as eccentric anomaly — which is
        exactly the internal :class:`Arc` parametrisation, so the conversion is
        direct rather than approximate.
        """
        center = _ocs_point(entity, entity.dxf.center, scale)
        major = entity.dxf.major_axis
        rx = math.hypot(float(major[0]), float(major[1])) * scale
        ry = rx * float(entity.dxf.ratio)
        if rx <= 0.0 or ry <= 0.0:
            return [], False

        rotation = math.atan2(float(major[1]), float(major[0]))
        start = float(entity.dxf.start_param)
        end = float(entity.dxf.end_param)
        sweep = end - start
        closed = abs(abs(sweep) - 2.0 * math.pi) < 1e-9
        if abs(sweep) < 1e-12:
            sweep = 2.0 * math.pi
            closed = True

        return [Arc(center, rx, ry, rotation, start, sweep)], closed

    @staticmethod
    def _polyline(
        entity: DXFEntity, dxftype: str, scale: float
    ) -> tuple[list[Segment], bool]:
        """``LWPOLYLINE`` / 2-D ``POLYLINE`` -> lines and bulge arcs."""
        vertices = _polyline_vertices(entity, dxftype)
        if len(vertices) < 2:
            return [], False

        closed = bool(getattr(entity, "closed", False) or entity.dxf.get("flags", 0) & 1)
        segments: list[Segment] = []
        count = len(vertices)
        last = count if closed else count - 1

        for index in range(last):
            x0, y0, bulge = vertices[index]
            x1, y1, _ = vertices[(index + 1) % count]
            start = Point2(x0 * scale, y0 * scale)
            end = Point2(x1 * scale, y1 * scale)
            if start == end:
                continue

            if abs(bulge) < 1e-12:
                segments.append(Line(start, end))
                continue

            arc = _arc_from_bulge((x0, y0), (x1, y1), bulge, scale)
            segments.append(arc if arc is not None else Line(start, end))

        return segments, closed

    @staticmethod
    def _spline(
        entity: DXFEntity, scale: float, config: EngineConfig
    ) -> tuple[list[Segment], bool]:
        """``SPLINE`` -> exact cubic Bezier segments where possible.

        A B-spline of degree <= 3 converts to cubic Beziers exactly, preserving
        the curve for a future exporter.  Higher-degree or rational splines fall
        back to flattening at the configured chord tolerance — a small, recorded
        loss of exactness, taken only where it is unavoidable.
        """
        construction = entity.construction_tool()
        try:
            beziers = construction.cubic_bezier_approximation(segments=None)
            segments: list[Segment] = []
            for bezier in beziers:
                points = [_vec_to_point(p, scale) for p in bezier.control_points]
                if len(points) == 4:
                    segments.append(CubicBezier(*points))
            if segments:
                return segments, bool(entity.closed)
        except Exception:
            _log.debug("Bezier conversion failed for SPLINE %s; flattening", _handle(entity))

        points = [
            _vec_to_point(vertex, scale)
            for vertex in entity.flattening(config.tolerance.chord / max(scale, 1e-9))
        ]
        segments = [
            Line(points[i], points[i + 1])
            for i in range(len(points) - 1)
            if points[i] != points[i + 1]
        ]
        return segments, bool(entity.closed)

    @staticmethod
    def _solid(entity: DXFEntity, scale: float) -> list[Segment]:
        """``SOLID`` / ``TRACE`` -> its filled outline.

        DXF stores the fourth corner in a swapped order (the quadrilateral is
        ``0, 1, 3, 2``), a quirk inherited from the original entity layout.
        Reading corners in the naive order produces a bow-tie.
        """
        corners = [
            _point(entity.dxf.vtx0, scale),
            _point(entity.dxf.vtx1, scale),
            _point(entity.dxf.vtx3, scale),
            _point(entity.dxf.vtx2, scale),
        ]
        unique = [
            corner
            for index, corner in enumerate(corners)
            if index == 0 or corner != corners[index - 1]
        ]
        if len(unique) < 3:
            return []
        return [
            Line(unique[i], unique[(i + 1) % len(unique)]) for i in range(len(unique))
        ]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _arc_from_bulge(
    start: tuple[float, float],
    end: tuple[float, float],
    bulge: float,
    scale: float,
) -> Arc | None:
    """Convert a DXF bulge value into a circular arc.

    The bulge is ``tan(theta / 4)`` where ``theta`` is the included angle, signed
    so that positive means anticlockwise.  :func:`ezdxf.math.bulge_to_arc` does
    the conversion; the result is rescaled into the internal frame here.
    """
    try:
        center, start_angle, end_angle, radius = bulge_to_arc(start, end, bulge)
    except Exception:  # pragma: no cover - degenerate bulge
        return None
    if radius <= 0.0:
        return None

    sweep = end_angle - start_angle
    if bulge > 0.0 and sweep < 0.0:
        sweep += 2.0 * math.pi
    elif bulge < 0.0 and sweep > 0.0:
        sweep -= 2.0 * math.pi

    return Arc.circular(
        Point2(float(center[0]) * scale, float(center[1]) * scale),
        radius * scale,
        start_angle,
        sweep,
    )


def _polyline_vertices(entity: DXFEntity, dxftype: str) -> list[tuple[float, float, float]]:
    """Extract ``(x, y, bulge)`` triples from either polyline flavour."""
    if dxftype == "LWPOLYLINE":
        return [
            (float(point[0]), float(point[1]), float(point[4]))
            for point in entity.get_points(format="xyseb")
        ]

    vertices: list[tuple[float, float, float]] = []
    for vertex in entity.vertices:
        location = vertex.dxf.location
        vertices.append(
            (float(location[0]), float(location[1]), float(vertex.dxf.get("bulge", 0.0)))
        )
    return vertices


def _point(value: Any, scale: float) -> Point2:
    """Scale a raw DXF coordinate into the internal frame, discarding Z.

    Z is dropped deliberately: this is a 2-D manufacturing engine, and a design
    with meaningful Z variation is not a flat cutting job.  A future 3-D
    subsystem would extend the internal representation rather than smuggle Z
    through here.
    """
    return Point2(float(value[0]) * scale, float(value[1]) * scale)


def _vec_to_point(value: Any, scale: float) -> Point2:
    """Convert an :mod:`ezdxf` vector to a scaled :class:`Point2`."""
    return Point2(float(value.x) * scale, float(value.y) * scale)


def _ocs_point(entity: DXFEntity, value: Any, scale: float) -> Point2:
    """Convert an OCS coordinate to world coordinates, then scale.

    Entities defined in an Object Coordinate System (arcs, circles, ellipses,
    polylines) store coordinates relative to their extrusion direction.  For the
    common extrusion ``(0, 0, 1)`` this is the identity; for ``(0, 0, -1)`` it
    mirrors X, which is why it cannot be skipped.
    """
    try:
        world = entity.ocs().to_wcs(value)
    except Exception:  # pragma: no cover - entity without an OCS
        world = value
    return _point(world, scale)


def _is_mirrored(entity: DXFEntity) -> bool:
    """Whether the entity's extrusion vector points away from the viewer."""
    extrusion = getattr(entity.dxf, "extrusion", None)
    if extrusion is None:
        return False
    try:
        return float(extrusion[2]) < 0.0
    except (IndexError, TypeError):  # pragma: no cover - malformed extrusion
        return False


def _handle(entity: DXFEntity) -> str | None:
    """The entity's DXF handle, which is how a CAD program identifies it."""
    handle = getattr(entity.dxf, "handle", None)
    return str(handle) if handle else None


def _header_value(drawing: Drawing, name: str, default: Any) -> Any:
    """Read a header variable, tolerating its absence."""
    try:
        return drawing.header.get(name, default)
    except Exception:  # pragma: no cover - defensive
        return default


def _intent_for(layer: str, dxftype: str) -> PathIntent:
    """Infer manufacturing intent from layer naming and entity type."""
    normalised = layer.strip().lower()
    if normalised in _NON_PLOTTING_LAYERS:
        return PathIntent.GUIDE
    for keyword, intent in _INTENT_KEYWORDS:
        if keyword in normalised:
            return intent
    return PathIntent.CUT


def _entity_attributes(entity: DXFEntity) -> dict[str, str]:
    """Preserve source styling for future exporters and AI modules."""
    attributes: dict[str, str] = {}
    for name in ("color", "linetype", "lineweight"):
        value = getattr(entity.dxf, name, None)
        if value is not None:
            attributes[name] = str(value)
    return attributes


def _flatten(items: Sequence[Sequence[Segment]]) -> list[Segment]:
    """Concatenate nested segment sequences."""
    return [segment for group in items for segment in group]
