"""Endpoint welding and contour chaining.

Why this is pre-processing, not an analyzer
-------------------------------------------
This is the single highest-value normalisation step in the whole engine, and
skipping it makes every downstream result wrong.

Real files almost never store a contour as one entity.  A DXF exported from
Illustrator, CorelDRAW, or any raster-tracing tool represents a single circle as
dozens of separate ``LINE`` and ``ARC`` entities that merely happen to share
endpoints.  An engine that classifies open-vs-closed on raw entities reports
"4,213 open paths, 0 closed paths" for a file that is actually twelve clean
closed loops — and then every dependent metric (area, containment, floating
islands, hole detection) collapses, because none of them can run without closed
regions.

So welding runs before any analyzer sees the document.  What it does is
recorded as a :class:`~geometry_engine.geometry.shape.DocumentNote`, so the
report can state plainly that the input needed repair even though the analysis
succeeded.

Algorithm
---------
1. **Cluster endpoints** of all open paths onto a uniform grid of cell size
   equal to the weld tolerance, then union neighbouring cells.  This is O(n)
   with a small constant, rather than the O(n^2) of pairwise endpoint tests.
2. **Build a multigraph** whose nodes are endpoint clusters and whose edges are
   paths.
3. **Chain only through degree-2 nodes.**  A node where three or more contours
   meet is a genuine branch point: joining two of them arbitrarily would invent
   geometry the designer did not draw.  Those are left alone and reported.
4. **Close cycles.**  A chain returning to its starting cluster becomes a closed
   path — this is where the twelve real loops come back.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from ..logging_setup import get_logger
from .primitives import Line, Point2, Segment
from .shape import Path

__all__ = ["WeldResult", "cluster_points", "weld_open_paths"]

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Point clustering
# --------------------------------------------------------------------------- #
class _UnionFind:
    """Disjoint-set forest with path compression and union by size."""

    __slots__ = ("_parent", "_size")

    def __init__(self, count: int) -> None:
        self._parent = list(range(count))
        self._size = [1] * count

    def find(self, item: int) -> int:
        """Representative of ``item``'s set."""
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets containing ``a`` and ``b``."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]


def cluster_points(points: NDArray[np.float64], tol: float) -> NDArray[np.int64]:
    """Group points that lie within ``tol`` of one another.

    Args:
        points: ``(N, 2)`` array of coordinates in millimetres.
        tol: Cluster radius; points closer than this join the same cluster.

    Returns:
        ``(N,)`` array of dense cluster labels starting at ``0``.

    Notes:
        Bucketing uses :func:`numpy.floor`, not rounding.  With floor, two points
        no further apart than one cell width are guaranteed to land in the same
        or an adjacent cell, so a 3x3 neighbourhood search is provably complete.
        Rounding does *not* have that property (values straddling ``.5`` can land
        two cells apart), which would silently miss welds.

        Clustering is transitive by construction, so a chain of points each
        within ``tol`` of the next merges into one cluster even if its extremes
        are further apart.  That is the correct behaviour for welding: the
        alternative — refusing to merge — would leave a contour split at an
        arbitrary point.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    count = pts.shape[0]
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    if tol <= 0.0:
        return np.arange(count, dtype=np.int64)

    cells = np.floor(pts / tol).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index in range(count):
        buckets.setdefault((int(cells[index, 0]), int(cells[index, 1])), []).append(index)

    union_find = _UnionFind(count)
    tol_squared = tol * tol
    for (cell_x, cell_y), members in buckets.items():
        # Compare against this cell and the four "forward" neighbours only;
        # the reverse pairs are covered when the neighbour is visited.
        neighbourhood = [
            (cell_x, cell_y),
            (cell_x + 1, cell_y),
            (cell_x - 1, cell_y + 1),
            (cell_x, cell_y + 1),
            (cell_x + 1, cell_y + 1),
        ]
        for neighbour_key in neighbourhood:
            others = buckets.get(neighbour_key)
            if not others:
                continue
            same_cell = neighbour_key == (cell_x, cell_y)
            for i, index_a in enumerate(members):
                start = i + 1 if same_cell else 0
                for index_b in others[start:]:
                    delta = pts[index_a] - pts[index_b]
                    if float(delta[0] * delta[0] + delta[1] * delta[1]) <= tol_squared:
                        union_find.union(index_a, index_b)

    roots = np.array([union_find.find(i) for i in range(count)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64)


# --------------------------------------------------------------------------- #
# Welding
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class WeldResult:
    """Outcome of the welding pass.

    Attributes:
        paths: The normalised path list, replacing the input.
        merged_count: How many input paths were consumed by chaining.
        chains_formed: How many chains were produced from two or more paths.
        loops_closed: How many chains closed into loops.
        auto_closed: How many single paths were closed across a small gap.
        branch_points: Locations where three or more contours meet, which were
            left unwelded because joining them would be a guess.
    """

    paths: tuple[Path, ...]
    merged_count: int = 0
    chains_formed: int = 0
    loops_closed: int = 0
    auto_closed: int = 0
    branch_points: tuple[Point2, ...] = field(default=())

    @property
    def changed(self) -> bool:
        """``True`` when welding altered the document."""
        return bool(self.merged_count or self.auto_closed)


def weld_open_paths(
    paths: tuple[Path, ...],
    *,
    tol: float,
    auto_close_gap: float | None = None,
    id_prefix: str = "weld",
) -> WeldResult:
    """Chain open paths that share endpoints into continuous contours.

    Args:
        paths: All paths in the document. Closed paths pass through untouched.
        tol: Weld radius in millimetres — two endpoints this close are the same
            point.
        auto_close_gap: If set, a resulting open chain whose two ends are within
            this distance is closed by inserting an explicit line segment.  A
            gap this small is a rounding artefact, not a design decision.  Pass
            ``None`` to disable.
        id_prefix: Prefix for synthesised chain identifiers.

    Returns:
        A :class:`WeldResult`.  When nothing could be welded, ``paths`` is the
        input tuple unchanged and :attr:`WeldResult.changed` is ``False``.
    """
    closed_paths = [path for path in paths if path.closed]
    open_paths = [path for path in paths if not path.closed]

    if len(open_paths) < 1:
        return WeldResult(paths=paths)

    endpoints = np.empty((2 * len(open_paths), 2), dtype=np.float64)
    for index, path in enumerate(open_paths):
        endpoints[2 * index] = path.start_point.as_array()
        endpoints[2 * index + 1] = path.end_point.as_array()

    labels = cluster_points(endpoints, tol)

    graph = nx.MultiGraph()
    for index in range(len(open_paths)):
        start_node = int(labels[2 * index])
        end_node = int(labels[2 * index + 1])
        graph.add_edge(start_node, end_node, key=index, path_index=index)

    branch_nodes = [node for node, degree in graph.degree() if degree > 2]
    branch_points = tuple(
        Point2(float(endpoints[position, 0]), float(endpoints[position, 1]))
        for node in branch_nodes
        for position in [int(np.flatnonzero(labels == node)[0])]
    )
    if branch_nodes:
        _log.debug("Welding found %d branch point(s); those junctions are left intact", len(branch_nodes))

    chains = _extract_chains(graph)

    result_paths: list[Path] = list(closed_paths)
    merged_count = 0
    chains_formed = 0
    loops_closed = 0
    auto_closed = 0
    counter = 0

    for chain in chains:
        members = [open_paths[edge.path_index] for edge in chain.edges]

        if len(members) == 1 and not chain.is_loop:
            path = members[0]
            if auto_close_gap is not None and 0.0 < path.gap <= auto_close_gap:
                result_paths.append(_close_path(path, tol))
                auto_closed += 1
            else:
                result_paths.append(path)
            continue

        counter += 1
        merged = _merge_chain(chain, open_paths, f"{id_prefix}_{counter}", tol)
        result_paths.append(merged)

        if len(members) > 1:
            merged_count += len(members)
            chains_formed += 1
        if merged.closed:
            loops_closed += 1
        elif auto_close_gap is not None and 0.0 < merged.gap <= auto_close_gap:
            result_paths[-1] = _close_path(merged, tol)
            auto_closed += 1

    return WeldResult(
        paths=tuple(result_paths),
        merged_count=merged_count,
        chains_formed=chains_formed,
        loops_closed=loops_closed,
        auto_closed=auto_closed,
        branch_points=branch_points,
    )


# --------------------------------------------------------------------------- #
# Chain extraction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _ChainEdge:
    """One path traversed in a chain, with the node it enters and leaves by."""

    path_index: int
    from_node: int
    to_node: int


@dataclass(frozen=True, slots=True)
class _Chain:
    """An ordered run of paths joined end to end."""

    edges: tuple[_ChainEdge, ...]

    @property
    def is_loop(self) -> bool:
        """``True`` when the chain returns to the node it started from."""
        return bool(self.edges) and self.edges[0].from_node == self.edges[-1].to_node


def _extract_chains(graph: nx.MultiGraph) -> list[_Chain]:
    """Decompose the endpoint graph into maximal degree-2 runs and cycles.

    Two passes are required, and the order matters:

    1. Start from every node whose degree is *not* 2 (a free end, or a branch
       point) and walk forward through degree-2 nodes.  This captures all open
       chains and stops cleanly at junctions.
    2. Whatever edges remain lie in components where every node has degree 2 —
       i.e. pure cycles with no distinguished starting point.  Walk each from an
       arbitrary node.

    Doing pass 2 first would swallow open chains into arbitrary fragments.
    """
    visited: set[int] = set()
    chains: list[_Chain] = []

    for node in [n for n, degree in graph.degree() if degree != 2]:
        for _, neighbour, key in list(graph.edges(node, keys=True)):
            if key in visited:
                continue
            chains.append(_walk(graph, node, neighbour, key, visited))

    for _, _, key in graph.edges(keys=True):
        if key in visited:
            continue
        start, neighbour = _edge_nodes(graph, key)
        chains.append(_walk(graph, start, neighbour, key, visited))

    return chains


def _edge_nodes(graph: nx.MultiGraph, key: int) -> tuple[int, int]:
    """Recover the two endpoints of the edge identified by ``key``."""
    for u, v, edge_key in graph.edges(keys=True):
        if edge_key == key:
            return int(u), int(v)
    raise KeyError(f"edge {key} not present in graph")  # pragma: no cover


def _walk(
    graph: nx.MultiGraph,
    start_node: int,
    next_node: int,
    first_key: int,
    visited: set[int],
) -> _Chain:
    """Follow a run of degree-2 nodes from ``start_node``, consuming edges."""
    edges = [_ChainEdge(path_index=first_key, from_node=start_node, to_node=next_node)]
    visited.add(first_key)

    current = next_node
    while graph.degree(current) == 2:
        candidates = [
            (neighbour, key)
            for _, neighbour, key in graph.edges(current, keys=True)
            if key not in visited
        ]
        if not candidates:
            break
        neighbour, key = candidates[0]
        edges.append(_ChainEdge(path_index=key, from_node=current, to_node=neighbour))
        visited.add(key)
        current = neighbour
        if current == start_node:
            break

    return _Chain(edges=tuple(edges))


def _merge_chain(
    chain: _Chain,
    open_paths: list[Path],
    new_id: str,
    tol: float,
) -> Path:
    """Concatenate a chain's paths into one, reversing members as needed.

    A path stored as ``B -> A`` inside a chain traversed ``A -> B`` must be
    reversed so segment directions stay consistent; otherwise the merged
    polyline zig-zags and its signed area — and therefore its hole/solid
    classification — is meaningless.
    """
    segments: list[Segment] = []
    layers: list[str] = []
    template = open_paths[chain.edges[0].path_index]

    for edge in chain.edges:
        path = open_paths[edge.path_index]
        layers.append(path.layer)
        oriented = path
        if segments:
            # Orient by proximity to the running end point: robust even when the
            # cluster labels alone would be ambiguous (a self-loop path).
            tail = segments[-1].end
            if path.end_point.distance_to(tail) + tol < path.start_point.distance_to(tail):
                oriented = path.reversed()
        elif len(chain.edges) > 1:
            following = open_paths[chain.edges[1].path_index]
            joint_candidates = (following.start_point, following.end_point)
            start_gap = min(path.start_point.distance_to(p) for p in joint_candidates)
            end_gap = min(path.end_point.distance_to(p) for p in joint_candidates)
            if start_gap + tol < end_gap:
                oriented = path.reversed()
        segments.extend(oriented.segments)

    merged = Path(
        id=new_id,
        segments=tuple(segments),
        closed=False,
        # A chain can span layers when a contour was split across them. The most
        # frequent layer is the least surprising label for the merged contour,
        # and it is what an operator will search for in their CAD program.
        layer=Counter(layers).most_common(1)[0][0],
        intent=template.intent,
        origin=template.origin,
        attributes=dict(template.attributes),
    )

    if chain.is_loop or merged.gap <= tol:
        return merged.with_closed(True)
    return merged


def _close_path(path: Path, tol: float) -> Path:
    """Close an open path, inserting a bridging line when the gap is real.

    Setting the flag alone would be dishonest for a gap larger than the chord
    tolerance: the exact segment list would no longer describe a loop, and a
    future exporter would emit an open contour.  Adding the segment keeps the
    exact and flattened representations in agreement.
    """
    if path.gap <= tol:
        return path.with_closed(True)
    bridge = Line(path.end_point, path.start_point)
    return Path(
        id=path.id,
        segments=(*path.segments, bridge),
        closed=True,
        layer=path.layer,
        intent=path.intent,
        origin=path.origin,
        attributes=dict(path.attributes),
    )
