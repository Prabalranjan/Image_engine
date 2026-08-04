"""Bounded probe-repair-reprobe loop enforcing the minimum manufacturable width.

Reuses the exact algorithm the final validation gate will judge the result
against -- :func:`geometry_engine.geometry.thickness.measure_minimum_thickness`
-- so a pass here is guaranteed to be a pass there. Reuses
:func:`geometry_engine.geometry.topology.build_topology` for containment and
island detection rather than reimplementing either.

Repair strategies (MVP scope; see the design doc for the fuller set deferred to
a follow-up):

* **Thin region -> local pad.** A disc of radius ``target/2`` is exactly what
  survives the opening-based thickness probe at that radius (that is the
  algorithm's own definition of "thin"). Unioning in a disc of that radius,
  centred on the reported thin point, is therefore the minimal addition
  guaranteed to clear the check at that specific location -- nothing else in
  the design is touched.
* **Floating island -> drop.** An island has no structural connection by
  definition (it is cut free on every side); bridging it to its surroundings is
  a placement decision better made by a human, so the MVP default is to remove
  it and say so plainly, rather than guess where a bridge should go.
"""

from __future__ import annotations

import numpy as np
from shapely.coords import CoordinateSequence
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config import EngineConfig
from ..geometry.shape import Document, DocumentNote, Path, PathOrigin
from ..geometry.thickness import ThinRegion, measure_minimum_thickness
from ..geometry.topology import TopologyNode, build_topology
from ..parser.base import PathIdAllocator
from .fitting import fit_contour

__all__ = ["repair_document"]


def repair_document(document: Document, config: EngineConfig) -> tuple[Document, list[DocumentNote]]:
    """Widen thin material and drop floating islands until the design passes.

    Args:
        document: A provisional document of closed, fitted contours.
        config: Effective configuration.

    Returns:
        ``(final_document, notes)``. ``notes`` records every repair action and,
        if the iteration budget was exhausted with defects remaining, a warning
        saying so -- the normal validation pass then reports whatever is left,
        exactly as it would for a hand-drawn DXF.
    """
    target = config.imaging.repair_target_width or config.analysis.thin_features.min_thickness
    thin_cfg = config.analysis.thin_features
    island_cfg = config.analysis.floating_islands

    notes: list[DocumentNote] = []
    current = document
    widen_radius = (target * config.imaging.repair_safety_factor) / 2.0

    for iteration in range(config.imaging.repair_max_iterations):
        if not current.paths:
            return current, notes

        topology = build_topology(
            current, chord_tol=config.tolerance.chord, area_tol=config.tolerance.area
        )
        material = topology.material
        if material.is_empty:
            return current, notes

        islands = topology.islands(min_depth=island_cfg.island_depth, min_area=0.0)
        thickness = measure_minimum_thickness(
            material,
            target=target,
            floor=thin_cfg.probe_floor,
            iterations=thin_cfg.probe_iterations,
            area_tol=config.tolerance.area,
        )

        if thickness.passes and not islands:
            if iteration > 0:
                notes.append(
                    DocumentNote(
                        code="IMAGE_REPAIR_APPLIED",
                        severity="info",
                        message=f"Traced geometry was auto-repaired in {iteration} pass(es)",
                        detail=f"Target minimum width was {target:g} mm.",
                    )
                )
            return current, notes

        repaired = material
        if islands:
            repaired = _drop_islands(repaired, islands)
            notes.append(
                DocumentNote(
                    code="IMAGE_ISLAND_DROPPED",
                    severity="warning",
                    message=f"{len(islands)} floating island(s) were removed",
                    detail=(
                        "These regions had no connection to the rest of the design "
                        "and would fall out during cutting. Add them back manually "
                        "with a bridge if they should remain."
                    ),
                )
            )
        if not thickness.passes:
            repaired = _widen_thin_regions(repaired, thickness.thin_regions, widen_radius)
            notes.append(
                DocumentNote(
                    code="IMAGE_WIDTH_REPAIRED",
                    severity="info",
                    message=(
                        f"{thickness.region_count} thin region(s) below {target:g} mm "
                        "were reinforced"
                    ),
                    detail=f"Pass {iteration + 1} of at most {config.imaging.repair_max_iterations}.",
                )
            )

        current = _document_from_material(repaired, current, config)

    notes.append(
        DocumentNote(
            code="IMAGE_REPAIR_INCOMPLETE",
            severity="warning",
            message=(
                f"Automatic repair did not fully converge within "
                f"{config.imaging.repair_max_iterations} passes"
            ),
            detail=(
                "The normal manufacturing checks below report whatever defects "
                "remain; increase imaging.repair_max_iterations or repair by hand."
            ),
        )
    )
    return current, notes


def _drop_islands(material: MultiPolygon, islands: tuple[TopologyNode, ...]) -> MultiPolygon:
    """Remove floating-island polygons from the material union."""
    removal = unary_union([node.ring for node in islands])
    result = material.difference(removal)
    return _as_multipolygon(result)


def _widen_thin_regions(
    material: MultiPolygon, thin_regions: tuple[ThinRegion, ...], radius: float
) -> MultiPolygon:
    """Union in a disc of ``radius`` at each reported thin point."""
    if not thin_regions:
        return material
    patches = [
        Point(region.location.x, region.location.y).buffer(radius, quad_segs=16)
        for region in thin_regions
    ]
    return _as_multipolygon(unary_union([material, *patches]))


def _as_multipolygon(geometry: BaseGeometry) -> MultiPolygon:
    if isinstance(geometry, MultiPolygon):
        return geometry
    if isinstance(geometry, Polygon):
        return MultiPolygon([geometry]) if not geometry.is_empty else MultiPolygon()
    polygons = [geom for geom in getattr(geometry, "geoms", []) if isinstance(geom, Polygon)]
    return MultiPolygon(polygons)


def _document_from_material(
    material: MultiPolygon, template: Document, config: EngineConfig
) -> Document:
    """Rebuild closed Paths from repaired polygon boundaries, re-fitting primitives.

    Re-fitting (rather than emitting raw polyline rings) is what keeps "straight
    lines stay straight, circles stay circles" true even for geometry a buffer
    operation just created or altered.
    """
    allocator = PathIdAllocator(prefix="img")
    paths: list[Path] = []

    for polygon in material.geoms:
        simplified = polygon.simplify(config.tolerance.simplify, preserve_topology=True)
        if simplified.is_empty:
            continue
        paths.append(_ring_to_path(simplified.exterior.coords, allocator, config))
        for interior in simplified.interiors:
            paths.append(_ring_to_path(interior.coords, allocator, config))

    return template.with_paths(paths)


def _ring_to_path(
    coords: CoordinateSequence, allocator: PathIdAllocator, config: EngineConfig
) -> Path:
    points = np.asarray(coords, dtype=np.float64)
    if points.shape[0] > 1 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    segments = fit_contour(points, config)
    return Path(
        id=allocator.allocate(),
        segments=segments,
        closed=True,
        layer="repaired",
        origin=PathOrigin(format="image", entity_type="repaired-ring", index=allocator.count),
    )
