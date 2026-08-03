"""Geometric validity: self-intersections, degenerate entities, slivers, sharp corners.

Why this analyzer runs first
----------------------------
A self-intersecting contour has **no well-defined interior**.  Its signed area
is the difference of its lobes rather than the area it encloses; point-in-polygon
tests give contradictory answers depending on the fill rule; and containment —
which everything else in this engine derives from — is meaningless.

So validity is a *gate*.  Every analyzer that depends on containment declares a
dependency on it, and the report says explicitly when downstream numbers should
be treated as approximate.  Silently producing a confident hole count for a
bow-tie polygon would be worse than producing none.

Also checked here, because they share the same "the geometry itself is wrong"
category rather than "the design is hard to manufacture":

* **Degenerate entities** — zero-length lines and empty contours, which pad the
  entity count and confuse endpoint welding.
* **Sliver regions** — closed contours with an area vanishingly small relative to
  their perimeter.  They are almost always tracing artefacts, and each one costs
  a pierce.
* **Acute internal corners** — a corner sharper than the configured limit traps
  heat: the beam dwells while the machine decelerates through the direction
  change, and the material burns or blows out.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..geometry.measurements import centroid, interior_angles
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["ValidityAnalyzer"]


@register_analyzer
class ValidityAnalyzer(Analyzer):
    """Checks that the geometry is well-formed enough to reason about."""

    name = "validity"
    description = "Self-intersections, degenerate entities, slivers, acute corners"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Detect malformed geometry and corners that will burn."""
        findings = []
        config = context.config.analysis

        self_intersecting = self._self_intersections(context)
        findings.extend(self_intersecting)

        degenerate = self._degenerate_entities(context)
        findings.extend(degenerate)

        slivers = self._slivers(context)
        findings.extend(slivers)

        acute = self._acute_corners(context)
        findings.extend(acute)

        metrics: dict[str, Any] = {
            "validity.self_intersecting_paths": len(self_intersecting),
            "validity.degenerate_entities": len(degenerate),
            "validity.sliver_regions": len(slivers),
            "validity.acute_corners": len(acute),
            "validity.rings_skipped": len(context.topology.skipped_path_ids),
            "validity.geometry_reliable": not self_intersecting,
            "validity.acute_angle_threshold_deg": config.acute_angles.min_angle_deg,
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    # ------------------------------------------------------------------ #
    def _self_intersections(self, context: AnalysisContext) -> list[Any]:
        """Report closed contours whose ring crosses itself.

        Detection reuses the topology builder's own validity verdict rather than
        re-testing here, so the report can never disagree with the model the rest
        of the analysis was built on.
        """
        findings = []
        for path_id in context.topology.invalid_path_ids:
            path = context.document.get(path_id)
            location = None
            if path is not None:
                cx, cy = centroid(context.polylines[path_id])
                location = (cx, cy)
            findings.append(
                self.finding(
                    code="SELF_INTERSECTION",
                    severity=Severity.ERROR,
                    message=f"Contour {path_id} crosses itself",
                    detail=(
                        "A self-intersecting outline has no well-defined inside, so "
                        "hole detection, area and nesting depth for this contour are "
                        "approximate. The cutter's behaviour at the crossing is "
                        "undefined and machine-dependent."
                    ),
                    entity_ids=(path_id,),
                    location=location,
                    recommendation=(
                        "Repair the crossing contour in your CAD tool, or run a "
                        "boolean union on the design before export."
                    ),
                )
            )
        return findings

    def _degenerate_entities(self, context: AnalysisContext) -> list[Any]:
        """Report contours with no measurable length.

        Aggregated into a single finding: a traced file can contain thousands,
        and a report that lists them individually is unreadable.
        """
        tol = context.point_tol
        offenders = [
            path.id
            for path in context.paths
            if path.exact_length <= tol
        ]
        if not offenders:
            return []

        return [
            self.finding(
                code="DEGENERATE_ENTITY",
                severity=Severity.WARNING,
                message=f"{len(offenders)} zero-length entity/entities",
                detail=(
                    "These contours are shorter than the coincidence tolerance "
                    f"({tol} mm). They carry no cut but each may still trigger a "
                    "pierce on some controllers."
                ),
                entity_ids=tuple(offenders[:20]),
                measured=float(len(offenders)),
                threshold=0.0,
                unit="count",
                recommendation="Delete zero-length entities before export.",
            )
        ]

    def _slivers(self, context: AnalysisContext) -> list[Any]:
        """Report closed contours that enclose essentially no area.

        Uses the isoperimetric ratio ``4*pi*A / P^2`` — 1.0 for a circle, near 0
        for a hairline loop.  A raw area threshold cannot distinguish a small but
        legitimate 1 mm hole from a 50 mm long hairline, because both have tiny
        area; the ratio separates them cleanly.
        """
        findings = []
        threshold = context.config.analysis.sliver.min_compactness

        for path in context.paths:
            if not path.closed:
                continue
            points = context.polylines[path.id]
            area = path.area(context.chord_tol)
            perimeter = path.perimeter(context.chord_tol)
            if perimeter <= context.point_tol or area <= context.area_tol:
                continue

            compactness = (4.0 * math.pi * area) / (perimeter * perimeter)
            if compactness >= threshold:
                continue

            cx, cy = centroid(points)
            findings.append(
                self.finding(
                    code="SLIVER_REGION",
                    severity=Severity.WARNING,
                    message=f"Contour {path.id} is a sliver (compactness {compactness:.5f})",
                    detail=(
                        f"It encloses {area:.4f} mm^2 with a {perimeter:.2f} mm "
                        "perimeter. Slivers are usually tracing artefacts or "
                        "duplicated outlines offset by a rounding error."
                    ),
                    entity_ids=(path.id,),
                    location=(cx, cy),
                    measured=compactness,
                    threshold=threshold,
                    unit="ratio",
                    recommendation=(
                        "Remove sliver contours; they cost a pierce each and cut "
                        "nothing useful."
                    ),
                )
            )
        return findings

    def _acute_corners(self, context: AnalysisContext) -> list[Any]:
        """Report corners sharp enough to burn during cutting.

        Vectorised per contour: a traced design can hold 100,000 vertices, and
        per-vertex Python would dominate the whole analysis.
        """
        config = context.config.analysis.acute_angles
        limit = math.radians(config.min_angle_deg)
        findings = []
        total = 0

        for path in context.cut_paths:
            points = context.polylines[path.id]
            if points.shape[0] < 3:
                continue
            angles = interior_angles(points, closed=path.closed)
            if angles.size == 0:
                continue

            sharp = np.flatnonzero(angles < limit)
            if sharp.size == 0:
                continue
            total += int(sharp.size)

            if len(findings) >= config.max_reported:
                continue

            # Report the single sharpest corner of this contour; listing every
            # vertex of a jagged traced outline would bury everything else.
            worst = int(sharp[int(np.argmin(angles[sharp]))])
            offset = 0 if path.closed else 1
            vertex = points[min(worst + offset, points.shape[0] - 1)]
            findings.append(
                self.finding(
                    code="ACUTE_ANGLE",
                    severity=Severity.WARNING,
                    message=(
                        f"Contour {path.id} has {sharp.size} corner(s) sharper than "
                        f"{config.min_angle_deg:g} deg"
                    ),
                    detail=(
                        "The machine must decelerate to a stop through a sharp "
                        "direction change while the beam stays on. The extra dwell "
                        "overheats the corner, rounding it or blowing it out."
                    ),
                    entity_ids=(path.id,),
                    location=(float(vertex[0]), float(vertex[1])),
                    measured=math.degrees(float(angles[sharp].min())),
                    threshold=config.min_angle_deg,
                    unit="deg",
                    recommendation=(
                        "Add a small fillet or a dog-bone relief at sharp internal "
                        "corners."
                    ),
                )
            )

        return findings
