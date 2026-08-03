"""Spatial indexing helpers built on Shapely's packed R-tree.

Several analyzers need "which other contours are near this one?".  Answering
that by scanning all pairs is O(n^2): at 20,000 contours that is 200 million
tests, and the engine is expected to handle traced artwork of exactly that size.
An R-tree turns each query into O(log n + k).

Shapely 2's :class:`shapely.STRtree` is used rather than a hand-rolled index or
the optional ``rtree`` package: it is already a hard dependency, it is
implemented in C, and it is bulk-loaded (immutable), which suits the engine's
immutable-document design perfectly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

__all__ = ["SpatialIndex"]


@dataclass(frozen=True, slots=True)
class SpatialIndex:
    """An immutable R-tree over a fixed sequence of geometries.

    The index stores positional integers, so callers keep their own parallel
    arrays of identifiers.  That avoids duplicating path objects into the index
    and keeps memory proportional to the geometry, not to the metadata.
    """

    tree: STRtree
    geometries: tuple[BaseGeometry, ...]

    @classmethod
    def build(cls, geometries: Sequence[BaseGeometry]) -> SpatialIndex:
        """Bulk-load an index. An empty sequence yields a valid, empty index."""
        items = tuple(geometries)
        return cls(tree=STRtree(list(items)), geometries=items)

    def __len__(self) -> int:
        return len(self.geometries)

    def query_bbox(self, geometry: BaseGeometry) -> list[int]:
        """Indices whose bounding boxes intersect ``geometry``'s bounding box.

        This is a *candidate* set: R-tree filtering is approximate by design.
        Callers must apply an exact predicate to the result.
        """
        if not self.geometries:
            return []
        return [int(i) for i in np.atleast_1d(self.tree.query(geometry))]

    def query_predicate(self, geometry: BaseGeometry, predicate: str) -> list[int]:
        """Indices satisfying an exact spatial predicate, evaluated inside Shapely.

        Args:
            geometry: The probe geometry.
            predicate: One of Shapely's supported names — ``"intersects"``,
                ``"contains"``, ``"within"``, ``"touches"``, ``"crosses"``,
                ``"overlaps"``, ``"covers"``, ``"covered_by"``, ``"dwithin"``.

        Returns:
            Positional indices into :attr:`geometries`.
        """
        if not self.geometries:
            return []
        return [int(i) for i in np.atleast_1d(self.tree.query(geometry, predicate=predicate))]

    def query_within_distance(self, geometry: BaseGeometry, distance: float) -> list[int]:
        """Indices whose geometry lies within ``distance`` of the probe.

        Uses Shapely's ``dwithin`` predicate, which short-circuits internally and
        is substantially faster than computing full distances for every
        candidate — the minimum-gap analyzer runs one of these per contour.
        """
        if not self.geometries:
            return []
        return [
            int(i)
            for i in np.atleast_1d(self.tree.query(geometry, predicate="dwithin", distance=distance))
        ]

    def nearest(self, geometry: BaseGeometry) -> int | None:
        """Index of the single nearest geometry, or ``None`` when empty."""
        if not self.geometries:
            return None
        return int(self.tree.nearest(geometry))
