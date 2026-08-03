"""Open contour detection.

What "open" means for a laser
------------------------------
A closed contour cuts a piece out.  An open contour cuts a *slit*: the beam
enters the material, travels, and stops — leaving the part still attached and a
kerf-width slot where the designer probably expected an edge.  It is almost
never intentional in a wall-art panel, and it is the most common defect in files
that have been through a format conversion.

Precision matters here
----------------------
This check is only meaningful because endpoint welding has already run (see
:mod:`geometry_engine.geometry.graph`).  On raw entities, a DXF circle exported
as sixteen arcs reports as sixteen open paths.  After welding it is one closed
contour, and the numbers in this report describe the design rather than the
exporter.

Open contours are graded rather than lumped together, because the repair differs:

* **Nearly closed** — endpoints within a fraction of a millimetre.  A rounding
  artefact; snapping the endpoints fixes it and nothing about the design changes.
* **Genuinely open** — a real gap.  Either intentional (an engraved line, a
  score) or a missing segment, and only a human can tell which.

Engraving and scoring contours are exempt: an open engraved line is exactly what
an engraved line is.
"""

from __future__ import annotations

from typing import Any

from ..geometry.shape import PathIntent
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["OpenPathAnalyzer"]


@register_analyzer
class OpenPathAnalyzer(Analyzer):
    """Reports contours that do not close, graded by how far off they are."""

    name = "open_paths"
    description = "Contours that fail to close, split into near-misses and real gaps"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Classify every open cutting contour."""
        threshold = context.config.analysis.open_paths.nearly_closed_gap
        findings = []
        nearly_closed = 0
        genuinely_open = 0
        largest_gap = 0.0
        exempt = 0

        for path in context.document.open_paths:
            if path.intent in (PathIntent.ENGRAVE, PathIntent.SCORE):
                # An open engraving stroke is not a defect; it is the point.
                exempt += 1
                continue
            if path.intent in (PathIntent.GUIDE, PathIntent.ANNOTATION):
                continue

            gap = path.gap
            largest_gap = max(largest_gap, gap)
            start = path.start_point

            if gap <= threshold:
                nearly_closed += 1
                findings.append(
                    self.finding(
                        code="NEARLY_CLOSED_PATH",
                        severity=Severity.WARNING,
                        message=(
                            f"Contour {path.id} misses closure by {gap:.4f} mm"
                        ),
                        detail=(
                            "The two ends are close enough that this is a rounding "
                            "artefact from export rather than a design decision."
                        ),
                        entity_ids=(path.id,),
                        location=(start.x, start.y),
                        measured=gap,
                        threshold=threshold,
                        recommendation=(
                            "Snap coincident endpoints, or raise "
                            "preprocessing.auto_close_gap so the engine closes them "
                            "automatically."
                        ),
                    )
                )
            else:
                genuinely_open += 1
                findings.append(
                    self.finding(
                        code="OPEN_PATH",
                        severity=Severity.ERROR,
                        message=f"Contour {path.id} is open with a {gap:.2f} mm gap",
                        detail=(
                            "An open cutting contour produces a slit rather than a "
                            "separated edge, so the enclosed region is never released "
                            "from the sheet. It also has no interior, so it is "
                            "excluded from area, hole and island analysis."
                        ),
                        entity_ids=(path.id,),
                        location=(start.x, start.y),
                        measured=gap,
                        threshold=threshold,
                        recommendation=(
                            "Close the contour, or move it to an engraving layer if "
                            "the open stroke is intentional."
                        ),
                    )
                )

        metrics: dict[str, Any] = {
            "open_paths.count": nearly_closed + genuinely_open,
            "open_paths.nearly_closed": nearly_closed,
            "open_paths.genuinely_open": genuinely_open,
            "open_paths.exempt_engraving": exempt,
            "open_paths.largest_gap_mm": largest_gap,
            "open_paths.nearly_closed_threshold_mm": threshold,
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))
