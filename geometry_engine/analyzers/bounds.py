"""Bounding box, object counts and per-layer breakdown.

The cheapest analyzer, and the one whose output an operator reads first: a part
that will not fit the sheet is not worth analysing further.  It therefore runs
without dependencies and never fails, so the report always has a headline size
even when everything downstream is skipped.
"""

from __future__ import annotations

from typing import Any

from ..geometry.bbox import BoundingBox
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["BoundsAnalyzer"]


@register_analyzer
class BoundsAnalyzer(Analyzer):
    """Overall extents and a census of the document's contents."""

    name = "bounds"
    description = "Bounding box, object counts, layer breakdown"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Measure extents and count objects by kind, layer and intent."""
        document = context.document
        bbox = document.bbox(context.chord_tol)

        metrics: dict[str, Any] = {
            "bounds.width_mm": bbox.width,
            "bounds.height_mm": bbox.height,
            "bounds.min_x_mm": None if bbox.is_empty else bbox.min_x,
            "bounds.min_y_mm": None if bbox.is_empty else bbox.min_y,
            "bounds.max_x_mm": None if bbox.is_empty else bbox.max_x,
            "bounds.max_y_mm": None if bbox.is_empty else bbox.max_y,
            "bounds.center_x_mm": bbox.center.x,
            "bounds.center_y_mm": bbox.center.y,
            "bounds.envelope_area_mm2": bbox.area,
            "bounds.diagonal_mm": bbox.diagonal,
            "counts.objects": len(document.paths),
            "counts.closed_paths": len(document.closed_paths),
            "counts.open_paths": len(document.open_paths),
            "counts.manufactured_paths": len(context.cut_paths),
            "counts.segments": sum(path.segment_count for path in document.paths),
            "counts.vertices": sum(
                int(context.polylines[path.id].shape[0]) for path in document.paths
            ),
            "counts.layers": len(document.layers),
            "layers": self._layer_breakdown(context),
            "intents": self._intent_breakdown(context),
        }

        findings = []
        if not document.paths:
            findings.append(
                self.finding(
                    code="EMPTY_DOCUMENT",
                    severity=Severity.CRITICAL,
                    message="The document contains no geometry",
                    detail=(
                        "Nothing can be manufactured from this file. Check that the "
                        "geometry is in model space (DXF) and that text has been "
                        "converted to outlines."
                    ),
                    recommendation="Re-export the design with its geometry included.",
                )
            )
        elif self._is_degenerate(bbox, context):
            findings.append(
                self.finding(
                    code="DEGENERATE_EXTENT",
                    severity=Severity.ERROR,
                    message=(
                        f"The design has almost no extent "
                        f"({bbox.width:.4f} x {bbox.height:.4f} mm)"
                    ),
                    detail=(
                        "All geometry is collinear or coincident. This usually means "
                        "the file's units were misread, or the design collapsed during "
                        "export."
                    ),
                    measured=min(bbox.width, bbox.height),
                    threshold=context.point_tol,
                    recommendation="Verify the source units and re-export the design.",
                )
            )

        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    @staticmethod
    def _is_degenerate(bbox: BoundingBox, context: AnalysisContext) -> bool:
        """Whether the design collapses to a point or a line."""
        return min(bbox.width, bbox.height) <= context.point_tol

    @staticmethod
    def _layer_breakdown(context: AnalysisContext) -> dict[str, int]:
        """Path count per layer, so an operator can spot a mis-assigned layer."""
        counts: dict[str, int] = {}
        for path in context.paths:
            counts[path.layer] = counts.get(path.layer, 0) + 1
        return dict(sorted(counts.items()))

    @staticmethod
    def _intent_breakdown(context: AnalysisContext) -> dict[str, int]:
        """Path count per manufacturing intent (cut, engrave, guide, ...)."""
        counts: dict[str, int] = {}
        for path in context.paths:
            key = path.intent.value
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))
