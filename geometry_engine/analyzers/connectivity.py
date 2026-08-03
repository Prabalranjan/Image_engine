"""Disconnected component detection.

What counts as "connected"
--------------------------
Two regions are connected if their *material* touches — not if their outlines
happen to cross on screen.  The analyzer therefore works on
:attr:`~geometry_engine.geometry.topology.TopologyModel.material`, the solid
region after holes are subtracted, and counts its connected pieces.

Why this is a policy question, not a defect
-------------------------------------------
Multiple components can mean two entirely different things:

* **A nested layout.**  Six identical brackets tiled on one sheet.  Perfectly
  normal; flagging it would make the tool cry wolf on the most common production
  file there is.
* **A design that fell apart.**  A single wall-art panel whose lettering is not
  bridged to the frame — every letter comes off the machine as loose confetti.

The engine cannot tell these apart from geometry alone, so the distinction is a
configuration decision (``analysis.connectivity.single_piece``), and the report
states which assumption it used.  Guessing silently would be worse than either
answer.
"""

from __future__ import annotations

from typing import Any

from shapely.geometry import Polygon

from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["ConnectivityAnalyzer"]


@register_analyzer
class ConnectivityAnalyzer(Analyzer):
    """Counts physically separate pieces of material."""

    name = "connectivity"
    requires = ("validity",)
    description = "Separate pieces of material after cutting"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Count material components and judge them against the single-piece policy."""
        topology = context.topology
        components = topology.components
        single_piece = context.config.analysis.connectivity.single_piece

        areas = sorted((float(part.area) for part in components), reverse=True)
        metrics: dict[str, Any] = {
            "connectivity.components": len(components),
            "connectivity.largest_area_mm2": areas[0] if areas else 0.0,
            "connectivity.smallest_area_mm2": areas[-1] if areas else 0.0,
            "connectivity.total_material_mm2": topology.material_area,
            "connectivity.single_piece_expected": single_piece,
        }

        if len(components) <= 1:
            return AnalyzerResult(metrics=metrics)

        findings = []
        if single_piece:
            for part in self._smaller_components(components):
                point = part.representative_point()
                findings.append(
                    self.finding(
                        code="DISCONNECTED_COMPONENT",
                        severity=Severity.ERROR,
                        message=(
                            f"A separate piece of material "
                            f"({part.area:.1f} mm^2) is not joined to the main body"
                        ),
                        detail=(
                            "The design is configured as a single piece, so every "
                            "region must be connected. This one will come off the "
                            "machine loose."
                        ),
                        location=(float(point.x), float(point.y)),
                        measured=float(part.area),
                        unit="mm^2",
                        recommendation=(
                            "Add a bridge or tab joining this region to the main "
                            "body, or set analysis.connectivity.single_piece to "
                            "false if a multi-part layout is intended."
                        ),
                    )
                )
        else:
            findings.append(
                self.finding(
                    code="MULTIPLE_COMPONENTS",
                    severity=Severity.INFO,
                    message=f"The design will yield {len(components)} separate pieces",
                    detail=(
                        "This is expected for a nested layout. Set "
                        "analysis.connectivity.single_piece to true if the design is "
                        "meant to come off the machine as one object."
                    ),
                    measured=float(len(components)),
                    unit="count",
                )
            )

        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    @staticmethod
    def _smaller_components(components: tuple[Polygon, ...]) -> list[Polygon]:
        """Every component except the largest.

        The largest is treated as the main body, so the report says "these three
        pieces are detached from the frame" rather than "there are four pieces",
        which is what an operator needs in order to place bridges.
        """
        ordered = sorted(components, key=lambda part: part.area, reverse=True)
        return ordered[1:]
