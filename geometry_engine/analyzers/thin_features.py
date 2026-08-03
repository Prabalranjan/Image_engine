"""Minimum material thickness and minimum gap between cuts.

Two different failures, often confused
--------------------------------------
============  =========================================  ===================
              Minimum thickness                          Minimum gap
============  =========================================  ===================
Measures      how narrow the *material* gets             how close two *cuts* run
Fails as      the web warps from heat, then snaps        the kerfs merge; the
                                                         feature between them
                                                         disappears
Fixed by      thickening the design                      moving contours apart
============  =========================================  ===================

They are related but not the same, and a tool that reports only one of them will
pass designs that fail on the shop floor.  A 5 mm-wide rib whose two edges are
5 mm apart is fine; two *separate* parts nested 0.2 mm apart are not, even though
both parts are thick.

Thickness is measured by morphological opening (see
:mod:`geometry_engine.geometry.thickness`), which reports both a value and the
locations of the offending regions.

Gap is measured with an R-tree ``dwithin`` sweep over contour pairs, which is
``O(n log n)`` rather than the ``O(n^2)`` of all-pairs distance.  Contours that
touch or nest — a hole inside its own part — are excluded, since their distance
is legitimately zero.
"""

from __future__ import annotations

from typing import Any

from ..geometry.shape import PathIntent
from ..geometry.spatial import SpatialIndex
from ..geometry.thickness import measure_minimum_thickness
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["MinGapAnalyzer", "ThinFeatureAnalyzer"]


@register_analyzer
class ThinFeatureAnalyzer(Analyzer):
    """Measures the narrowest material web in the design."""

    name = "thin_features"
    requires = ("validity",)
    description = "Narrowest material web, by morphological opening"
    expensive = True

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Probe the material region for features below the minimum thickness."""
        config = context.config.analysis.thin_features
        material = context.material

        if material.is_empty:
            return AnalyzerResult(
                metrics={
                    "thin_features.measured": False,
                    "thin_features.reason": "no closed material region",
                }
            )

        result = measure_minimum_thickness(
            material,
            target=config.min_thickness,
            floor=config.probe_floor,
            iterations=config.probe_iterations,
            area_tol=context.area_tol,
            max_regions=config.max_reported_regions,
        )

        findings = []
        for region in result.thin_regions:
            findings.append(
                self.finding(
                    code="THIN_FEATURE",
                    severity=Severity.ERROR,
                    message=(
                        f"Material is only ~{region.approx_width:.2f} mm thick here "
                        f"(minimum {config.min_thickness:g} mm)"
                    ),
                    detail=(
                        "A web this narrow absorbs heat faster than it can conduct it "
                        "away: it warps during cutting and is fragile in handling and "
                        f"shipping. The affected patch covers {region.area:.2f} mm^2."
                    ),
                    location=(region.location.x, region.location.y),
                    measured=region.approx_width,
                    threshold=config.min_thickness,
                    recommendation=(
                        f"Thicken the design so no web is below "
                        f"{config.min_thickness:g} mm."
                    ),
                )
            )

        if not result.resolved and result.min_thickness is not None:
            findings.append(
                self.finding(
                    code="THICKNESS_UNRESOLVED",
                    severity=Severity.INFO,
                    message=(
                        f"The thinnest material is below the "
                        f"{config.probe_floor:g} mm probe floor"
                    ),
                    detail=(
                        "The reported thickness is an upper bound. Lower "
                        "analysis.thin_features.probe_floor to measure it precisely."
                    ),
                    measured=result.min_thickness,
                    threshold=config.probe_floor,
                )
            )

        if context.material_was_simplified:
            findings.append(
                self.finding(
                    code="GEOMETRY_SIMPLIFIED",
                    severity=Severity.INFO,
                    message="Geometry was simplified before thickness probing",
                    detail=(
                        f"The design exceeded "
                        f"{context.config.performance.simplify_vertex_threshold} "
                        f"vertices, so it was simplified at "
                        f"{context.config.tolerance.simplify:g} mm to keep the "
                        "analysis tractable. Thickness values are accurate to about "
                        "that tolerance."
                    ),
                )
            )

        metrics: dict[str, Any] = {
            "thin_features.measured": True,
            "thin_features.min_thickness_mm": result.min_thickness,
            "thin_features.passes": result.passes,
            "thin_features.resolved": result.resolved,
            "thin_features.region_count": result.region_count,
            "thin_features.threshold_mm": config.min_thickness,
            "thin_features.geometry_simplified": context.material_was_simplified,
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))


@register_analyzer
class MinGapAnalyzer(Analyzer):
    """Measures the closest approach between separate cutting contours."""

    name = "min_gap"
    requires = ("validity",)
    description = "Closest approach between separate cuts, against the kerf"
    expensive = True

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Sweep contour pairs for gaps below the configured minimum."""
        config = context.config.analysis.min_gap
        kerf = context.config.machine.kerf
        threshold = config.min_distance

        # Only CUT contours participate. An engraved line legitimately runs
        # across, and even through, a cutting contour -- flagging that as a kerf
        # collision would be a false positive on every design that has both.
        cut_ids = {
            path.id for path in context.paths if path.intent is PathIntent.CUT
        }
        ids = tuple(i for i in context.linestring_ids if i in cut_ids)
        index = SpatialIndex.build([context.linestrings[i] for i in ids])
        topology = context.topology

        findings = []
        checked: set[tuple[str, str]] = set()
        smallest = float("inf")

        for path_id in ids:
            geometry = context.linestrings[path_id]
            for candidate in index.query_within_distance(geometry, threshold):
                other_id = ids[candidate]
                if other_id == path_id:
                    continue
                pair = (path_id, other_id) if path_id < other_id else (other_id, path_id)
                if pair in checked:
                    continue
                checked.add(pair)

                if _is_nested_pair(topology, pair):
                    # A hole and the part it sits in are legitimately close at
                    # their own boundary; only *independent* cuts matter here.
                    continue

                distance = geometry.distance(context.linestrings[other_id])
                smallest = min(smallest, distance)
                if distance >= threshold:
                    continue

                midpoint = _midpoint(geometry, context.linestrings[other_id])
                merges = distance <= kerf
                findings.append(
                    self.finding(
                        code="SMALL_GAP",
                        severity=Severity.ERROR if merges else Severity.WARNING,
                        message=(
                            f"Contours {pair[0]} and {pair[1]} pass within "
                            f"{distance:.3f} mm"
                        ),
                        detail=(
                            f"The kerf is {kerf:g} mm wide. "
                            + (
                                "The two cuts overlap, so the material between them "
                                "is removed entirely and the feature disappears."
                                if merges
                                else "The material between the cuts is a fragile "
                                "hairline that will discolour and may burn through."
                            )
                        ),
                        entity_ids=pair,
                        location=midpoint,
                        measured=distance,
                        threshold=threshold,
                        recommendation=(
                            f"Separate the contours by at least {threshold:g} mm."
                        ),
                    )
                )

        metrics: dict[str, Any] = {
            "min_gap.violations": len(findings),
            "min_gap.smallest_mm": None if smallest == float("inf") else smallest,
            "min_gap.threshold_mm": threshold,
            "min_gap.pairs_examined": len(checked),
            "min_gap.contours_considered": len(ids),
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))


def _is_nested_pair(topology: Any, pair: tuple[str, str]) -> bool:
    """Whether two contours are in a parent/child containment relationship."""
    nodes = topology.by_path_id
    first, second = nodes.get(pair[0]), nodes.get(pair[1])
    if first is None or second is None:
        return False
    return first.parent == second.index or second.parent == first.index


def _midpoint(a: Any, b: Any) -> tuple[float, float]:
    """A representative point between two geometries, for reporting."""
    from shapely.ops import nearest_points

    try:
        point_a, point_b = nearest_points(a, b)
        return ((point_a.x + point_b.x) / 2.0, (point_a.y + point_b.y) / 2.0)
    except Exception:  # pragma: no cover - defensive
        centre = a.centroid
        return (float(centre.x), float(centre.y))
