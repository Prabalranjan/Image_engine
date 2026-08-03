"""Derived topology: the containment forest and the material region.

This is the module that turns "a bag of closed curves" into "a part with holes",
and it is where most of the manufacturing intelligence in Phase 1 originates.

The key idea: nesting depth parity
----------------------------------
Order every closed contour by containment.  A contour's *depth* is how many
other contours enclose it.  Parity then determines what the contour bounds::

    depth 0  ->  material    the outline of a part
    depth 1  ->  void        a hole; the slug falls out (intended)
    depth 2  ->  material    an island inside a hole  <-- manufacturing defect
    depth 3  ->  void        a hole in that island
    ...

This single rule replaces a pile of special cases and is what makes floating
island detection precise rather than heuristic.  An island at depth 2 has no
connection to the surrounding sheet: when the depth-1 hole is cut, the island
drops through the machine bed and is lost.  Reporting that is one of the most
valuable things a DFM tool can do, and getting there needs only the forest.

Why derived rather than stored
------------------------------
Containment is recomputed from geometry, cached against the document's content
hash, and thrown away when the geometry changes.  Storing parent/child pointers
on the primitives instead — the obvious first design — creates reference cycles
and stale state the moment a repair operation moves a vertex.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from ..logging_setup import get_logger
from .bbox import BoundingBox
from .shape import Document, Path
from .spatial import SpatialIndex

__all__ = ["TopologyModel", "TopologyNode", "build_topology"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TopologyNode:
    """One closed contour, placed in the containment forest.

    Attributes:
        index: Position of this node within :attr:`TopologyModel.nodes`.
        path_id: Identifier of the source :class:`~geometry_engine.geometry.shape.Path`.
        ring: The contour as a Shapely polygon with **no** holes.  Holes are
            represented by child nodes, not by this geometry, so that every node
            can be reasoned about independently.
        depth: Number of enclosing contours.
        parent: Index of the immediately enclosing node, or ``None`` for a root.
        children: Indices of directly enclosed nodes.
        area: Unsigned area of the ring, in mm^2.
        is_valid: ``False`` when the source ring self-intersects; downstream
            metrics for such a node are reported as unreliable rather than
            silently wrong.
    """

    index: int
    path_id: str
    ring: Polygon
    depth: int
    parent: int | None
    children: tuple[int, ...]
    area: float
    is_valid: bool = True

    @property
    def is_material(self) -> bool:
        """``True`` when this contour bounds solid material (even depth)."""
        return self.depth % 2 == 0

    @property
    def is_void(self) -> bool:
        """``True`` when this contour bounds a hole (odd depth)."""
        return self.depth % 2 == 1

    @property
    def is_island(self) -> bool:
        """``True`` when this is material nested inside a hole (depth >= 2, even).

        Such a region has no structural connection to anything: it is cut free on
        all sides and falls out of the sheet.
        """
        return self.is_material and self.depth >= 2

    def bbox(self) -> BoundingBox:
        """Axis-aligned bounds of the ring."""
        min_x, min_y, max_x, max_y = self.ring.bounds
        return BoundingBox(min_x, min_y, max_x, max_y)


@dataclass(frozen=True)
class TopologyModel:
    """The containment forest plus the derived material region.

    Attributes:
        nodes: Every closed contour, in descending area order.
        roots: Indices of depth-0 nodes.
        skipped_path_ids: Closed paths that could not be turned into a valid
            polygon (fewer than three distinct vertices, or zero area).
        invalid_path_ids: Closed paths whose rings self-intersect. They are
            still placed in the forest — via a repaired copy — but flagged.
    """

    nodes: tuple[TopologyNode, ...]
    roots: tuple[int, ...]
    skipped_path_ids: tuple[str, ...] = ()
    invalid_path_ids: tuple[str, ...] = ()

    # -- lookup ------------------------------------------------------------ #
    @cached_property
    def by_path_id(self) -> dict[str, TopologyNode]:
        """Index from path identifier to node."""
        return {node.path_id: node for node in self.nodes}

    @property
    def max_depth(self) -> int:
        """Deepest nesting level present, or ``0`` for an empty model."""
        return max((node.depth for node in self.nodes), default=0)

    @property
    def material_nodes(self) -> tuple[TopologyNode, ...]:
        """Nodes bounding solid material."""
        return tuple(node for node in self.nodes if node.is_material)

    @property
    def void_nodes(self) -> tuple[TopologyNode, ...]:
        """Nodes bounding holes."""
        return tuple(node for node in self.nodes if node.is_void)

    def islands(self, min_depth: int = 2, min_area: float = 0.0) -> tuple[TopologyNode, ...]:
        """Material nodes nested at or beyond ``min_depth``.

        Args:
            min_depth: Depth at which material becomes unsupported. Configurable
                because a design may deliberately use a two-level nest with
                bridges added later.
            min_area: Ignore islands smaller than this; below the noise floor
                they are usually tracing artefacts, not real features.
        """
        return tuple(
            node
            for node in self.nodes
            if node.is_material and node.depth >= min_depth and node.area >= min_area
        )

    def children_of(self, index: int) -> tuple[TopologyNode, ...]:
        """Directly enclosed nodes of the node at ``index``."""
        return tuple(self.nodes[child] for child in self.nodes[index].children)

    # -- derived geometry -------------------------------------------------- #
    @cached_property
    def material(self) -> MultiPolygon:
        """The solid region: every material ring, minus its immediate holes.

        This is the geometry an operator would actually hold after cutting, and
        it is the input to thickness probing, gap checking and component counting.

        Only *direct* children are subtracted.  A grandchild at depth 2 is itself
        material and is added back by its own node, so subtracting it here would
        double-count.
        """
        parts: list[Polygon] = []
        for node in self.nodes:
            if not node.is_material:
                continue
            holes = [self.nodes[child].ring for child in node.children]
            region = node.ring
            if holes:
                region = region.difference(unary_union(holes))
            if not region.is_empty:
                parts.append(region)

        if not parts:
            return MultiPolygon()
        merged = unary_union(parts)
        if isinstance(merged, Polygon):
            return MultiPolygon([merged])
        if isinstance(merged, MultiPolygon):
            return merged
        # A GeometryCollection can appear when degenerate rings survive; keep
        # only the 2-D members, since lines carry no material.
        polygons = [geom for geom in getattr(merged, "geoms", []) if isinstance(geom, Polygon)]
        return MultiPolygon(polygons)

    @cached_property
    def material_area(self) -> float:
        """Total area of solid material, in mm^2."""
        return float(self.material.area)

    @cached_property
    def components(self) -> tuple[Polygon, ...]:
        """Connected pieces of material.

        Each element is a physically separate object after cutting.  More than
        one means the design will come off the machine in several pieces — which
        may be a nested layout (fine) or a design that fell apart (not fine).
        """
        return tuple(self.material.geoms)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TopologyModel({len(self.nodes)} nodes, {len(self.roots)} roots, "
            f"max_depth={self.max_depth})"
        )


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def build_topology(
    document: Document,
    *,
    chord_tol: float,
    area_tol: float,
) -> TopologyModel:
    """Build the containment forest for a document's closed contours.

    Args:
        document: Source document (already normalised to mm, Y-up).
        chord_tol: Flattening tolerance used to obtain ring vertices.
        area_tol: Rings with an area below this are discarded as degenerate.

    Returns:
        A :class:`TopologyModel`.

    Notes:
        **Complexity.** Rings are bulk-loaded into an R-tree, so finding the
        candidate parents of a ring is O(log n + k) rather than O(n).  The
        overall build is O(n log n) in the common case.

        **Cycle freedom.** Rings are processed in descending area order and a
        parent must be strictly larger than its child.  A containment cycle is
        therefore impossible by construction, which matters because two
        coincident duplicate rings each "contain" the other and would otherwise
        produce an infinite depth computation.
    """
    rings: list[tuple[Path, Polygon]] = []
    skipped: list[str] = []
    invalid: list[str] = []

    for path in document.paths:
        if not path.closed:
            continue
        polygon = _ring_polygon(path, chord_tol)
        if polygon is None:
            skipped.append(path.id)
            continue

        # Validity is tested *before* area, deliberately.  A self-intersecting
        # ring has no well-defined area -- a symmetric bow-tie shoelaces to
        # exactly zero because its two lobes cancel -- so an area test applied
        # first would silently discard it as degenerate instead of reporting the
        # self-intersection that is the actual defect.
        if not polygon.is_valid:
            invalid.append(path.id)
            repaired = _repair_ring(polygon)
            if repaired is None:
                skipped.append(path.id)
                continue
            polygon = repaired

        if polygon.area <= area_tol:
            skipped.append(path.id)
            continue
        rings.append((path, polygon))

    if not rings:
        return TopologyModel(
            nodes=(),
            roots=(),
            skipped_path_ids=tuple(skipped),
            invalid_path_ids=tuple(invalid),
        )

    # Descending area: a parent is always visited before its children.
    rings.sort(key=lambda item: item[1].area, reverse=True)
    polygons = [polygon for _, polygon in rings]
    index = SpatialIndex.build(polygons)

    parents = _resolve_parents(polygons, index)
    depths = _compute_depths(parents)

    children: list[list[int]] = [[] for _ in rings]
    for child, parent in enumerate(parents):
        if parent is not None:
            children[parent].append(child)

    invalid_set = set(invalid)
    nodes = tuple(
        TopologyNode(
            index=i,
            path_id=path.id,
            ring=polygon,
            depth=depths[i],
            parent=parents[i],
            children=tuple(children[i]),
            area=float(polygon.area),
            is_valid=path.id not in invalid_set,
        )
        for i, (path, polygon) in enumerate(rings)
    )
    roots = tuple(i for i, parent in enumerate(parents) if parent is None)

    _log.debug(
        "Topology: %d ring(s), %d root(s), max depth %d",
        len(nodes),
        len(roots),
        max((node.depth for node in nodes), default=0),
    )
    return TopologyModel(
        nodes=nodes,
        roots=roots,
        skipped_path_ids=tuple(skipped),
        invalid_path_ids=tuple(invalid),
    )


def _ring_polygon(path: Path, chord_tol: float) -> Polygon | None:
    """Convert a closed path to a hole-free Shapely polygon, or ``None``."""
    points: NDArray[np.float64] = path.polyline(chord_tol)
    if points.shape[0] < 4:  # a ring needs 3 distinct vertices plus the closure
        return None
    try:
        polygon = Polygon(points)
    except Exception:  # pragma: no cover - Shapely raises on pathological input
        return None
    return polygon if not polygon.is_empty else None


def _repair_ring(polygon: Polygon) -> Polygon | None:
    """Best-effort repair of a self-intersecting ring.

    A bow-tie ring has no well-defined interior.  Rather than discard it — which
    would remove real geometry from the report — the largest valid piece is
    kept, and the caller records that the original was invalid so the report can
    warn that containment-derived metrics for it are approximate.
    """
    try:
        repaired = make_valid(polygon)
    except Exception:  # pragma: no cover - defensive
        return None

    if isinstance(repaired, Polygon):
        return repaired if not repaired.is_empty else None

    candidates = [
        geom for geom in getattr(repaired, "geoms", []) if isinstance(geom, Polygon)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda geom: geom.area)


def _resolve_parents(polygons: list[Polygon], index: SpatialIndex) -> list[int | None]:
    """Find each ring's immediately enclosing ring.

    ``polygons`` must be sorted by descending area.  For each ring the R-tree
    supplies bounding-box candidates; the exact test then uses a *representative
    point* rather than full polygon containment.  Representative-point testing is
    both far cheaper and more robust: two rings sharing an edge (common after
    welding) confuse ``contains`` but not a point test, and a point guaranteed to
    lie strictly inside the ring is exactly what nesting depth needs.
    """
    count = len(polygons)
    parents: list[int | None] = [None] * count
    probes = [polygon.representative_point() for polygon in polygons]

    for child in range(count):
        probe: Point = probes[child]
        best: int | None = None
        best_area = float("inf")
        for candidate in index.query_bbox(polygons[child]):
            if candidate >= child:
                # Equal or smaller area (list is sorted): cannot be a parent.
                # This is the guard that makes cycles impossible.
                continue
            container = polygons[candidate]
            if container.area <= polygons[child].area:
                continue
            if container.contains(probe) and container.area < best_area:
                best = candidate
                best_area = container.area
        parents[child] = best

    return parents


def _compute_depths(parents: list[int | None]) -> list[int]:
    """Depth of each node, memoised over the parent chain.

    ``parents`` is guaranteed acyclic and every parent index is smaller than its
    child's, so a single forward pass suffices — no recursion, and no risk of
    hitting the interpreter's recursion limit on a deeply nested design.
    """
    depths = [0] * len(parents)
    for i, parent in enumerate(parents):
        depths[i] = 0 if parent is None else depths[parent] + 1
    return depths
