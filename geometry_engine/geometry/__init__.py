"""Format-independent geometry: the engine's internal representation.

Layering rule
-------------
This subpackage may import from :mod:`geometry_engine.utils` and nothing else
inside the engine.  In particular it must never import from
:mod:`geometry_engine.parser` (which would invert the dependency that keeps SVG
and DXF specifics out of the core) or from :mod:`geometry_engine.analyzers`
(which would make the primitives depend on the things that measure them).

Contents
--------
``primitives``    exact analytic curves and 2-D affine transforms
``shape``         :class:`Path` and :class:`Document` -- the internal representation
``bbox``          axis-aligned bounding boxes
``measurements``  vectorised polyline measurement helpers
``graph``         endpoint welding and contour chaining
``topology``      containment forest and the derived material region
``thickness``     minimum material width by morphological opening
``spatial``       R-tree indexing helpers
"""

from __future__ import annotations

from .bbox import BoundingBox
from .graph import WeldResult, cluster_points, weld_open_paths
from .primitives import Arc, CubicBezier, Line, Point2, QuadraticBezier, Segment, Transform
from .shape import Document, DocumentNote, Path, PathIntent, PathOrigin
from .spatial import SpatialIndex
from .thickness import ThicknessResult, ThinRegion, measure_minimum_thickness
from .topology import TopologyModel, TopologyNode, build_topology

__all__ = [
    "Arc",
    "BoundingBox",
    "CubicBezier",
    "Document",
    "DocumentNote",
    "Line",
    "Path",
    "PathIntent",
    "PathOrigin",
    "Point2",
    "QuadraticBezier",
    "Segment",
    "SpatialIndex",
    "ThicknessResult",
    "ThinRegion",
    "TopologyModel",
    "TopologyNode",
    "Transform",
    "WeldResult",
    "build_topology",
    "cluster_points",
    "measure_minimum_thickness",
    "weld_open_paths",
]
