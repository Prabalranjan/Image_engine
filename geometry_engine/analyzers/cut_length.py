"""Cut length, pierce count and machine time estimation.

Why the naive estimate is wrong by 3-10x
-----------------------------------------
The obvious calculation is ``total_path_length / feed_rate``.  On a design with
many small features it is wrong by most of a working day, for four reasons:

1. **Piercing.**  Every contour starts with a pierce — the beam dwells in one
   place until it punches through.  At 0.35 s each, a panel with 400 holes spends
   over two minutes piercing before it cuts anything.
2. **Rapid traverse.**  Between contours the head moves without cutting.  It is
   fast, but on a nested sheet the rapids add up.
3. **Acceleration.**  A machine only reaches its nominal feed on a long straight.
   Through the constant direction changes of decorative artwork it averages far
   less, which is what ``acceleration_efficiency`` captures.
4. **Where the length comes from.**  Measuring the *flattened* polyline instead of
   the analytic curve systematically under-reports every arc, because a chord is
   always shorter than the arc it spans.

This analyzer addresses all four.  Length is summed from the exact analytic
segments, never from the polyline.

The traverse model
------------------
Full toolpath ordering is a travelling-salesman problem and belongs to a future
nesting module.  What is used here is a **nearest-neighbour tour** over contour
start points: cheap, deterministic, and typically within 20-25% of optimal —
which is well inside the uncertainty of the feed-rate model it feeds into.
Reporting a rapid distance of zero, as tools that ignore traverse do, is far
less accurate than this.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry.shape import Path, PathIntent
from ..report.report import Severity
from ..utils.formatting import format_duration
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["CutLengthAnalyzer"]


@register_analyzer
class CutLengthAnalyzer(Analyzer):
    """Estimates toolpath length, pierce count and total machine time."""

    name = "cut_length"
    description = "Cut length, pierce count and estimated machine time"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Total the cut, estimate traverse, and convert to a time estimate."""
        machine = context.config.machine
        paths = context.cut_paths

        cut_length = 0.0
        engrave_length = 0.0
        for path in paths:
            if path.intent is PathIntent.CUT:
                cut_length += path.exact_length
            else:
                engrave_length += path.exact_length

        total_length = cut_length + engrave_length
        pierces = len(paths)
        rapid_length = self._traverse_length(paths)

        cutting_seconds = (
            (total_length / machine.effective_cut_speed) * 60.0
            if machine.effective_cut_speed > 0.0
            else 0.0
        )
        rapid_seconds = (
            (rapid_length / machine.rapid_speed) * 60.0 if machine.rapid_speed > 0.0 else 0.0
        )
        pierce_seconds = pierces * machine.pierce_time
        total_seconds = cutting_seconds + rapid_seconds + pierce_seconds + machine.setup_time

        # Kerf removes material along the whole toolpath; the resulting change in
        # part size is what a fabricator compensates for, so it is reported.
        kerf_area = total_length * machine.kerf

        metrics: dict[str, Any] = {
            "cut.length_mm": total_length,
            "cut.cutting_length_mm": cut_length,
            "cut.engraving_length_mm": engrave_length,
            "cut.rapid_length_mm": rapid_length,
            "cut.pierce_count": pierces,
            "cut.kerf_removed_area_mm2": kerf_area,
            "cut.chord_tolerance_mm": context.chord_tol,
            "time.cutting_s": cutting_seconds,
            "time.rapid_s": rapid_seconds,
            "time.pierce_s": pierce_seconds,
            "time.setup_s": machine.setup_time,
            "time.total_s": total_seconds,
            "time.total_formatted": format_duration(total_seconds),
            "machine.profile": machine.name,
            "machine.kerf_mm": machine.kerf,
            "machine.cut_speed_mm_min": machine.cut_speed,
            "machine.effective_cut_speed_mm_min": machine.effective_cut_speed,
        }

        findings = []
        if pierces and pierce_seconds > cutting_seconds:
            findings.append(
                self.finding(
                    code="PIERCE_DOMINATED",
                    severity=Severity.INFO,
                    message=(
                        f"Piercing accounts for more machine time than cutting "
                        f"({format_duration(pierce_seconds)} vs "
                        f"{format_duration(cutting_seconds)})"
                    ),
                    detail=(
                        f"The design has {pierces} separate contours. Merging "
                        "adjacent features or reducing the number of small cut-outs "
                        "would cut the job time substantially."
                    ),
                    measured=pierce_seconds,
                    threshold=cutting_seconds,
                    unit="s",
                    recommendation=(
                        "Reduce the contour count, or use a faster pierce mode if "
                        "the material allows it."
                    ),
                )
            )

        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    @staticmethod
    def _traverse_length(paths: tuple[Path, ...]) -> float:
        """Rapid distance for a nearest-neighbour tour of the contour start points.

        Starting from the origin (the machine's home position), repeatedly jump to
        the nearest unvisited contour.  Vectorised over the remaining candidates,
        so the cost is ``O(n^2)`` in numpy rather than in Python — fine to about
        20,000 contours, which is the same ceiling the rest of the engine uses.
        """
        if len(paths) < 2:
            return 0.0

        starts = np.array(
            [[path.start_point.x, path.start_point.y] for path in paths], dtype=np.float64
        )
        ends = np.array(
            [[path.end_point.x, path.end_point.y] for path in paths], dtype=np.float64
        )

        remaining = np.ones(len(paths), dtype=bool)
        position = np.zeros(2, dtype=np.float64)
        total = 0.0

        for _ in range(len(paths)):
            candidates = np.flatnonzero(remaining)
            distances = np.hypot(
                starts[candidates, 0] - position[0], starts[candidates, 1] - position[1]
            )
            nearest = int(candidates[int(np.argmin(distances))])
            total += float(distances.min())
            remaining[nearest] = False
            position = ends[nearest]

        return total
