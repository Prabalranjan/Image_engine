"""Document -> DXF.

The mirror image of :mod:`geometry_engine.parser.dxf_reader`: that module turns
``LWPOLYLINE`` bulges into exact :class:`~geometry_engine.geometry.primitives.Arc`
segments; this one turns them back. A closed path that is a single full-turn
circular arc becomes a native ``CIRCLE`` entity (the common case for a traced
hole or dot); any other closed or open path becomes one ``LWPOLYLINE``, with a
bulge on each vertex that leaves via a circular arc so rounded corners and
slots stay native arcs rather than becoming many short line segments.

DXF's ``LWPOLYLINE`` bulge can only represent a *circular* arc, not a true
ellipse, and has no cubic-Bezier vertex type at all. Non-circular arcs and
Bezier segments are therefore flattened to a fine polyline at ``chord_tol`` —
the same tolerance the rest of the engine already uses for this exact trade-off
(see :meth:`geometry_engine.geometry.primitives.Segment.discretize`).
"""

from __future__ import annotations

import math
from pathlib import Path as FilePath
from typing import Any

import ezdxf

from ..geometry.primitives import Arc, Segment
from ..geometry.shape import Document, Path
from ..utils.units import DXF_INSUNITS, Unit

__all__ = ["write_dxf"]

#: The $INSUNITS header code for millimetres, looked up rather than hardcoded
#: so it can never drift from the table `dxf_reader.py` reads it back through.
_INSUNITS_MILLIMETRES = next(
    code for code, unit in DXF_INSUNITS.items() if unit is Unit.MILLIMETRE
)

_DEFAULT_CHORD_TOL = 0.02


def write_dxf(
    document: Document,
    destination: FilePath,
    *,
    chord_tol: float = _DEFAULT_CHORD_TOL,
) -> None:
    """Write a document's manufactured geometry to a DXF file, in millimetres.

    Args:
        document: Geometry to export. Only
            :attr:`~geometry_engine.geometry.shape.Document.manufactured_paths`
            are written -- guide and annotation geometry is not cut.
        destination: Output ``.dxf`` path.
        chord_tol: Flattening tolerance for any segment that has no native DXF
            representation (a non-circular arc, or a Bezier curve).
    """
    drawing = ezdxf.new(setup=False)
    drawing.header["$INSUNITS"] = _INSUNITS_MILLIMETRES
    modelspace = drawing.modelspace()

    for path in document.manufactured_paths:
        _write_path(modelspace, path, chord_tol)

    drawing.saveas(str(destination))


def _write_path(modelspace: Any, path: Path, chord_tol: float) -> None:
    if _is_full_circle(path):
        arc = path.segments[0]
        assert isinstance(arc, Arc)  # narrowed by _is_full_circle
        modelspace.add_circle(
            center=(arc.center.x, arc.center.y),
            radius=arc.rx,
            dxfattribs={"layer": path.layer},
        )
        return

    vertices: list[tuple[float, float, float, float, float]] = []
    for segment in path.segments:
        if isinstance(segment, Arc) and segment.is_circular and not segment.is_full_turn:
            bulge = math.tan(segment.sweep_angle / 4.0)
            vertices.append((segment.start.x, segment.start.y, 0.0, 0.0, bulge))
        else:
            vertices.extend(_flatten_to_vertices(segment, chord_tol))

    if not path.closed:
        end = path.segments[-1].end
        vertices.append((end.x, end.y, 0.0, 0.0, 0.0))

    modelspace.add_lwpolyline(
        vertices,
        format="xyseb",
        close=path.closed,
        dxfattribs={"layer": path.layer},
    )


def _flatten_to_vertices(
    segment: Segment, chord_tol: float
) -> list[tuple[float, float, float, float, float]]:
    """Straight-line vertices approximating a segment with no bulge equivalent.

    Drops the segment's own final point: it is the next segment's start (or, for
    the path's last segment, appended separately by the caller), and including
    it here would duplicate a vertex.
    """
    points = segment.discretize(chord_tol)
    return [(float(x), float(y), 0.0, 0.0, 0.0) for x, y in points[:-1]]


def _is_full_circle(path: Path) -> bool:
    if not path.closed or len(path.segments) != 1:
        return False
    segment = path.segments[0]
    return isinstance(segment, Arc) and segment.is_circular and segment.is_full_turn
