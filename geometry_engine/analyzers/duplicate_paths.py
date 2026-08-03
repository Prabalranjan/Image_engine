"""Duplicate and near-duplicate geometry detection.

Why duplicates matter on a laser
--------------------------------
A duplicated contour is cut **twice**.  The second pass fires into an already
open kerf: it wastes machine time, adds a pierce, and — because the beam is no
longer cutting material — dumps its energy into the slat bed and back-reflects.
Duplicates are also the most common consequence of a copy-paste in CAD or of
converting a file twice, so nearly every real production file has some.

Four things count as "the same geometry"
----------------------------------------
========================  ================================================
Exact                     identical vertex sequence
Reversed                  the same contour traced the other way round
Rotated start             the same loop beginning at a different vertex
Within tolerance          vertices differing by less than the point tolerance
========================  ================================================

The first three are handled **exactly**, by canonicalising each contour into a
direction- and start-invariant key (see
:mod:`geometry_engine.utils.hashing`).  The fourth is handled approximately by
quantising to a grid before hashing.

Complexity
----------
Canonical hashing makes the exact-duplicate pass **O(n)**: bucket by key, and any
bucket with more than one member is a duplicate group.  That matters — a traced
bitmap yields tens of thousands of contours, and the obvious pairwise comparison
is quadratic.

The near-duplicate pass is inherently harder, so it is bounded twice over: it
runs only inside R-tree neighbourhoods, and it is disabled entirely above
``performance.near_duplicate_path_limit`` contours.  When it is skipped the
report says so rather than implying the design is clean.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..geometry.measurements import centroid
from ..logging_setup import get_logger
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["DuplicatePathAnalyzer"]

_log = get_logger(__name__)


@register_analyzer
class DuplicatePathAnalyzer(Analyzer):
    """Finds contours that will be cut more than once."""

    name = "duplicate_paths"
    description = "Contours duplicated exactly or within tolerance"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Group identical contours, then look for near-identical ones."""
        config = context.config.analysis.duplicates
        grid = max(config.quantisation, context.point_tol * 0.5)

        groups = self._exact_groups(context, grid)
        findings, wasted = self._report_groups(context, groups)

        near_findings, pairs_examined, scan_ran = self._near_duplicates(context, groups)
        findings.extend(near_findings)
        near_pairs = sum(1 for f in near_findings if f.code == "NEAR_DUPLICATE_PATH")

        metrics: dict[str, Any] = {
            "duplicates.exact_groups": len(groups),
            "duplicates.exact_extra_copies": sum(len(ids) - 1 for ids in groups.values()),
            "duplicates.near_pairs": near_pairs,
            "duplicates.near_pairs_examined": pairs_examined,
            "duplicates.wasted_cut_length_mm": wasted,
            "duplicates.near_scan_performed": scan_ran,
            "duplicates.quantisation_mm": grid,
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    # ------------------------------------------------------------------ #
    def _exact_groups(
        self, context: AnalysisContext, grid: float
    ) -> dict[str, list[str]]:
        """Bucket contours by canonical geometric key; keep buckets of size > 1."""
        buckets: dict[str, list[str]] = defaultdict(list)
        for path in context.cut_paths:
            key = path.geometric_key(context.chord_tol, grid)
            buckets[key].append(path.id)
        return {key: ids for key, ids in buckets.items() if len(ids) > 1}

    def _report_groups(
        self, context: AnalysisContext, groups: dict[str, list[str]]
    ) -> tuple[list[Any], float]:
        """Turn duplicate groups into findings and total the wasted cut length."""
        findings: list[Any] = []
        wasted = 0.0

        for ids in sorted(groups.values(), key=len, reverse=True):
            original = context.document.get(ids[0])
            if original is None:  # pragma: no cover - defensive
                continue
            extra_copies = len(ids) - 1
            wasted += original.exact_length * extra_copies
            cx, cy = centroid(context.polylines[ids[0]])

            findings.append(
                self.finding(
                    code="DUPLICATE_PATH",
                    severity=Severity.WARNING,
                    message=(
                        f"{len(ids)} identical copies of the same "
                        f"{original.exact_length:.1f} mm contour"
                    ),
                    detail=(
                        "Stacked contours are cut once per copy. The extra passes "
                        "fire into an open kerf, wasting time and risking "
                        "back-reflection into the machine."
                    ),
                    entity_ids=tuple(ids),
                    location=(cx, cy),
                    measured=float(extra_copies),
                    threshold=0.0,
                    unit="count",
                    recommendation=(
                        "Delete the duplicate contours; keep exactly one of each."
                    ),
                )
            )
        return findings, wasted

    def _near_duplicates(
        self, context: AnalysisContext, exact_groups: dict[str, list[str]]
    ) -> tuple[list[Any], int, bool]:
        """Find contours that are almost but not exactly coincident.

        These arise when a design is scaled by 0.9999, or when two CAD operations
        produce the same outline through different arithmetic.  They are worse
        than exact duplicates in one way: the two kerfs do not overlap cleanly,
        leaving a hairline sliver of material between them.

        Uses the **Hausdorff distance**, which is the right metric here because it
        is the largest deviation *anywhere* along the contours.  A simple
        centroid or length comparison would match two completely different shapes
        that happen to share a centre of mass.
        """
        config = context.config.analysis.duplicates
        limit = context.config.performance.near_duplicate_path_limit

        if not config.enable_near_duplicate_scan:
            return [], 0, False
        if len(context.cut_paths) > limit:
            _log.info(
                "Skipping near-duplicate scan: %d paths exceeds the limit of %d",
                len(context.cut_paths),
                limit,
            )
            return (
                [
                    self.finding(
                        code="ANALYSIS_DEGRADED",
                        severity=Severity.INFO,
                        message="Near-duplicate scan skipped: the design is too large",
                        detail=(
                            f"{len(context.cut_paths)} contours exceeds "
                            f"performance.near_duplicate_path_limit={limit}. Exact "
                            "duplicates were still detected."
                        ),
                        measured=float(len(context.cut_paths)),
                        threshold=float(limit),
                        unit="count",
                    )
                ],
                0,
                False,
            )

        already_reported = {path_id for ids in exact_groups.values() for path_id in ids}
        tolerance = config.near_duplicate_distance
        ids = context.linestring_ids
        index = context.line_index
        seen_pairs: set[tuple[str, str]] = set()
        findings: list[Any] = []

        for path_id in ids:
            if path_id in already_reported:
                continue
            geometry = context.linestrings[path_id]

            for candidate in index.query_within_distance(geometry, tolerance):
                other_id = ids[candidate]
                if other_id == path_id or other_id in already_reported:
                    continue
                pair = (path_id, other_id) if path_id < other_id else (other_id, path_id)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                other = context.linestrings[other_id]
                distance = geometry.hausdorff_distance(other)
                if distance > tolerance:
                    continue

                cx, cy = centroid(context.polylines[path_id])
                findings.append(
                    self.finding(
                        code="NEAR_DUPLICATE_PATH",
                        severity=Severity.WARNING,
                        message=(
                            f"Contours {pair[0]} and {pair[1]} are near-identical "
                            f"(max deviation {distance:.4f} mm)"
                        ),
                        detail=(
                            "Two contours this close will be cut as separate passes "
                            "with a hairline of material trapped between them, which "
                            "burns away and leaves a ragged edge."
                        ),
                        entity_ids=pair,
                        location=(cx, cy),
                        measured=distance,
                        threshold=tolerance,
                        recommendation=(
                            "Merge or delete one of the two near-coincident contours."
                        ),
                    )
                )

        return findings, len(seen_pairs), True
