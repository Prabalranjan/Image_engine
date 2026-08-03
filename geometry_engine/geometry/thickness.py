"""Minimum material thickness via morphological opening.

The problem
-----------
"How thin is the thinnest part of this design?" is the hardest question in the
Phase 1 report and the one that most often decides whether a part survives
manufacturing.  A 0.8 mm web in 2 mm steel warps from heat during cutting, and
snaps during handling.

Three ways to answer it, and why this one
------------------------------------------
1. **Nearest-neighbour distance between contours.**  Cheap, and wrong: it
   measures the gap between two *curves*, which is the width of the material only
   when the curves happen to be locally parallel.  It reports nonsense on a
   tapering spike, and misses thinness entirely within a single self-approaching
   contour.
2. **Rasterise and take a distance transform.**  Robust, and the textbook
   answer, but the result is quantised to the pixel grid.  Choosing a resolution
   fine enough for a 0.1 mm feature across a 1 m sheet means a 10,000 x 10,000
   image per analysis — and it drags in an image dependency for a vector
   problem.
3. **Morphological opening** (used here).  Exact in the vector domain, no raster
   artefacts, and needs nothing beyond Shapely.

How opening answers it
----------------------
Erode the material by ``r`` then dilate it back by ``r``::

    opening(r) = material.buffer(-r).buffer(+r)

Opening removes exactly those regions that cannot contain a disc of radius ``r``
— that is, everything narrower than ``2r``.  So::

    residue(r) = material - opening(r)

is empty when the design has no feature thinner than ``2r``, and non-empty
otherwise.  ``residue`` is monotone in ``r``, so a binary search finds the
critical radius in a fixed number of steps, and the residue geometry at that
radius *is* the set of thin regions — giving the report a location, not just a
number.

Cost is ``2 * iterations`` buffer operations, independent of design complexity,
which is why large inputs are pre-simplified rather than sampled.
"""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from ..logging_setup import get_logger
from .primitives import Point2

__all__ = ["ThicknessResult", "ThinRegion", "measure_minimum_thickness", "simplify_for_buffering"]

_log = get_logger(__name__)

#: Buffer smoothness, in segments per quadrant, for the rounding of concave
#: offsets that mitre joins do not cover.
_QUAD_SEGMENTS = 16

#: Join style for the offset operations.  This choice is load-bearing.
#:
#: With the default *round* join, opening uses a disc as its structuring element.
#: That is the textbook definition -- and it is wrong for this purpose, because a
#: disc cannot reach into a sharp convex corner, so opening rounds every corner
#: of the part and the residue is *never* empty.  A perfectly healthy 40x40 plate
#: reports four thin regions at its own corners, and the binary search converges
#: on noise instead of on geometry.
#:
#: With a *mitre* join, offsetting moves each edge along its own normal and
#: re-intersects the edges.  Eroding then dilating a polygon that has no narrow
#: feature reproduces it exactly -- convex and reflex corners alike -- so the
#: residue is exactly empty.  It becomes non-empty only where opposing edges
#: cross during erosion, which happens precisely when the material is narrower
#: than twice the probe radius.  That is the property the whole measurement rests
#: on, and it is verified directly in the test suite.
_JOIN_STYLE = "mitre"

#: Mitre limit, deliberately far above Shapely's default of 5.  The limit bevels
#: a corner once the mitre point would extend beyond ``limit * distance``, which
#: at the default would re-introduce false residue on acute corners.
_MITRE_LIMIT = 100.0


@dataclass(frozen=True, slots=True)
class ThinRegion:
    """A connected patch of material narrower than the tested thickness."""

    location: Point2
    area: float
    approx_width: float

    def to_dict(self) -> dict[str, float]:
        """JSON-friendly form for the report."""
        return {
            "x": self.location.x,
            "y": self.location.y,
            "area": self.area,
            "approx_width": self.approx_width,
        }


@dataclass(frozen=True, slots=True)
class ThicknessResult:
    """Outcome of a thickness probe.

    Attributes:
        min_thickness: Estimated minimum material width in millimetres, or
            ``None`` when no feature thinner than the target was found.
        passes: ``True`` when the design meets the target thickness.
        target: The threshold that was tested against.
        resolved: ``True`` when the binary search converged inside the search
            range.  ``False`` means the true minimum is below ``probe_floor``
            and :attr:`min_thickness` is an upper bound only.
        thin_regions: Where the thin material is, most severe first.
        simplified: ``True`` when geometry was pre-simplified for speed, making
            the result accurate to roughly the simplification tolerance.
    """

    min_thickness: float | None
    passes: bool
    target: float
    resolved: bool = True
    thin_regions: tuple[ThinRegion, ...] = ()
    simplified: bool = False

    @property
    def region_count(self) -> int:
        """Number of distinct thin patches found."""
        return len(self.thin_regions)


def simplify_for_buffering(
    geometry: BaseGeometry,
    *,
    vertex_threshold: int,
    tolerance: float,
) -> tuple[BaseGeometry, bool]:
    """Reduce vertex count before expensive buffering, preserving topology.

    Shapely's buffer is roughly O(n log n) in vertex count with a large constant.
    A traced bitmap can carry 200,000 vertices, at which point a single buffer
    takes seconds and the fourteen-iteration probe becomes unusable.

    ``preserve_topology=True`` guarantees the simplification cannot collapse a
    ring or create a self-intersection, so the *sign* of every downstream test
    stays correct even though the magnitude shifts by up to ``tolerance``.  The
    caller records that this happened, and the report says so.

    Args:
        geometry: Any Shapely geometry.
        vertex_threshold: Leave geometry alone below this vertex count.
        tolerance: Douglas-Peucker distance tolerance, well below the smallest
            manufacturing threshold in the configuration.

    Returns:
        ``(geometry, was_simplified)``.
    """
    count = _vertex_count(geometry)
    if count <= vertex_threshold:
        return geometry, False
    _log.debug("Pre-simplifying %d vertices at tolerance %g", count, tolerance)
    return geometry.simplify(tolerance, preserve_topology=True), True


def measure_minimum_thickness(
    material: BaseGeometry,
    *,
    target: float,
    floor: float,
    iterations: int,
    area_tol: float,
    max_regions: int = 25,
) -> ThicknessResult:
    """Find the minimum material width by binary search on morphological opening.

    Args:
        material: The solid region, normally
            :attr:`~geometry_engine.geometry.topology.TopologyModel.material`.
        target: Required minimum thickness in millimetres.  The search stops
            early — with a pass — when nothing is thinner than this.
        floor: Lower bound of the search.  Features thinner than this are
            reported as "below ``floor``" rather than measured precisely; going
            further wastes iterations on geometry that is already unmanufacturable.
        iterations: Binary-search steps.  Each halves the interval, so 14 steps
            resolve a 0.05-1.5 mm range to about 0.1 micrometre — far past the
            point of physical meaning, but cheap.
        area_tol: Residue areas below this count as empty (numerical noise from
            buffer round-off).
        max_regions: Cap on reported thin regions.

    Returns:
        A :class:`ThicknessResult`.
    """
    if material.is_empty or target <= 0.0:
        return ThicknessResult(min_thickness=None, passes=True, target=target)

    # Fast path: if nothing is removed at the target radius, the design passes
    # and no search is needed. This is the common case for good designs, and it
    # costs two buffer operations instead of twenty-eight.
    target_radius = target / 2.0
    if _residue_area(material, target_radius) <= area_tol:
        return ThicknessResult(min_thickness=None, passes=True, target=target)

    floor_radius = max(floor / 2.0, 1e-6)
    if _residue_area(material, floor_radius) > area_tol:
        # Even the smallest probe finds thin material: the true minimum is below
        # the configured floor. Report the floor as an upper bound, honestly
        # flagged as unresolved.
        residue = _residue(material, floor_radius)
        return ThicknessResult(
            min_thickness=floor,
            passes=False,
            target=target,
            resolved=False,
            thin_regions=_extract_regions(residue, floor, area_tol, max_regions),
        )

    # Invariant: residue is empty at `low`, non-empty at `high`.
    low, high = floor_radius, target_radius
    for _ in range(max(1, iterations)):
        mid = 0.5 * (low + high)
        if _residue_area(material, mid) > area_tol:
            high = mid
        else:
            low = mid

    critical_radius = high
    residue = _residue(material, critical_radius)
    thickness = 2.0 * critical_radius

    return ThicknessResult(
        min_thickness=thickness,
        passes=False,
        target=target,
        resolved=True,
        thin_regions=_extract_regions(residue, thickness, area_tol, max_regions),
    )


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _offset(geometry: BaseGeometry, distance: float) -> BaseGeometry:
    """Offset a geometry with mitre joins. Negative distance erodes."""
    return geometry.buffer(
        distance,
        quad_segs=_QUAD_SEGMENTS,
        join_style=_JOIN_STYLE,
        mitre_limit=_MITRE_LIMIT,
    )


def _opening(geometry: BaseGeometry, radius: float) -> BaseGeometry:
    """Morphological opening: erode then dilate by the same radius."""
    eroded = _offset(geometry, -radius)
    return eroded if eroded.is_empty else _offset(eroded, radius)


def _residue(geometry: BaseGeometry, radius: float) -> BaseGeometry:
    """Material that opening at ``radius`` cannot preserve — i.e. thin material."""
    opened = _opening(geometry, radius)
    if opened.is_empty:
        return geometry
    return geometry.difference(opened)


def _residue_area(geometry: BaseGeometry, radius: float) -> float:
    """Area of the thin-material residue at a probe radius."""
    return float(_residue(geometry, radius).area)


def _extract_regions(
    residue: BaseGeometry,
    width: float,
    area_tol: float,
    max_regions: int,
) -> tuple[ThinRegion, ...]:
    """Convert residue geometry into reportable, located regions.

    Sorted by area descending so the report leads with the most substantial
    problem rather than with whichever patch Shapely emitted first.
    """
    if residue.is_empty:
        return ()

    parts: list[Polygon]
    if isinstance(residue, Polygon):
        parts = [residue]
    elif isinstance(residue, MultiPolygon):
        parts = list(residue.geoms)
    else:
        parts = [geom for geom in getattr(residue, "geoms", []) if isinstance(geom, Polygon)]

    regions: list[ThinRegion] = []
    for part in parts:
        if part.area <= area_tol:
            continue
        point = part.representative_point()
        regions.append(
            ThinRegion(
                location=Point2(float(point.x), float(point.y)),
                area=float(part.area),
                approx_width=width,
            )
        )

    regions.sort(key=lambda region: region.area, reverse=True)
    return tuple(regions[:max_regions])


def _vertex_count(geometry: BaseGeometry) -> int:
    """Total number of coordinates in a geometry, including interior rings."""
    if isinstance(geometry, Polygon):
        return len(geometry.exterior.coords) + sum(
            len(ring.coords) for ring in geometry.interiors
        )
    geoms = getattr(geometry, "geoms", None)
    if geoms is None:
        return len(getattr(geometry, "coords", ()))
    return sum(_vertex_count(geom) for geom in geoms)
