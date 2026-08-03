"""Tiny hole detection.

The physics
-----------
A laser removes a kerf of finite width — typically 0.1-0.3 mm.  Cutting a hole
whose diameter approaches the kerf does not produce a small hole; it produces a
crater, because the beam's entry pierce alone is wider than the feature.  Even
well above kerf width, small holes in thicker material taper badly: the standard
shop rule is that a hole should be at least as wide as the material is thick.

So the check is two-sided, and both sides are configurable:

* **Minimum width** (``analysis.tiny_holes.min_diameter``) — the dominant test.
* **Minimum area** (``analysis.tiny_holes.min_area``) — catches long, narrow
  slots that pass a width test at their widest point but are unmanufacturable
  overall.

Measuring hole *width*, not hole *diameter*
-------------------------------------------
Real holes are not circles.  A slot 20 mm long and 0.4 mm wide has an
equivalent-circle diameter of 3.2 mm and would pass a naive area-derived
diameter check, while being entirely uncuttable.

The width used here is therefore **twice the maximum inscribed circle radius**,
obtained the same way as material thickness: by eroding the hole until it
vanishes.  That is the largest disc that fits inside the hole, which is exactly
the quantity that has to exceed the kerf.
"""

from __future__ import annotations

import math
from typing import Any

from shapely.geometry import Polygon

from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["TinyHoleAnalyzer"]

#: Erosion steps used to bracket a hole's inscribed radius.  Ten halvings resolve
#: a 0-5 mm range to 5 micrometres, far below any meaningful kerf.
_PROBE_STEPS = 10


@register_analyzer
class TinyHoleAnalyzer(Analyzer):
    """Finds cut-outs too small to produce cleanly."""

    name = "tiny_holes"
    requires = ("validity",)
    description = "Cut-outs narrower than the machine can produce cleanly"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Measure every hole's inscribed width and compare against thresholds."""
        config = context.config.analysis.tiny_holes
        kerf = context.config.machine.kerf
        topology = context.topology

        findings = []
        widths: list[float] = []
        below_kerf = 0

        for node in topology.void_nodes:
            width = _inscribed_width(node.ring)
            widths.append(width)
            area = node.area

            too_narrow = width < config.min_diameter
            too_small = area < config.min_area
            if not (too_narrow or too_small):
                continue

            point = node.ring.representative_point()
            impossible = width <= kerf * 2.0
            if impossible:
                below_kerf += 1

            findings.append(
                self.finding(
                    code="TINY_HOLE",
                    severity=Severity.ERROR if impossible else Severity.WARNING,
                    message=(
                        f"Cut-out {node.path_id} is only {width:.2f} mm across "
                        f"({area:.2f} mm^2)"
                    ),
                    detail=self._explain(width, area, config, kerf, impossible),
                    entity_ids=(node.path_id,),
                    location=(float(point.x), float(point.y)),
                    measured=width,
                    threshold=config.min_diameter,
                    recommendation=(
                        "Enlarge the cut-out to at least "
                        f"{config.min_diameter:g} mm across, or remove it."
                    ),
                )
            )

        metrics: dict[str, Any] = {
            "tiny_holes.count": len(findings),
            "tiny_holes.below_kerf": below_kerf,
            "tiny_holes.total_holes": len(topology.void_nodes),
            "tiny_holes.smallest_width_mm": min(widths) if widths else None,
            "tiny_holes.min_diameter_threshold_mm": config.min_diameter,
            "tiny_holes.min_area_threshold_mm2": config.min_area,
        }
        return AnalyzerResult(metrics=metrics, findings=tuple(findings))

    @staticmethod
    def _explain(
        width: float, area: float, config: Any, kerf: float, impossible: bool
    ) -> str:
        """Say which threshold was breached, and why it exists."""
        if impossible:
            return (
                f"At {width:.2f} mm across it is within twice the {kerf:g} mm kerf. "
                "The beam removes the entire feature: the result is a pierce crater, "
                "not a hole."
            )
        if width < config.min_diameter:
            return (
                f"Below the {config.min_diameter:g} mm minimum. Small holes taper "
                "through the material thickness and often close up on the exit side."
            )
        return (
            f"Its {area:.2f} mm^2 area is below the {config.min_area:g} mm^2 minimum, "
            "so it is a narrow slot rather than a hole even though its widest point "
            "passes."
        )


def _inscribed_width(ring: Polygon) -> float:
    """Twice the radius of the largest circle that fits inside ``ring``.

    Found by bisection on erosion: ``ring.buffer(-r)`` is non-empty exactly while
    ``r`` is below the inscribed radius.  Round joins are correct here — unlike
    in thickness probing — because the question genuinely is "what is the largest
    *disc* that fits", the disc being a stand-in for the beam.

    Args:
        ring: A hole boundary as a Shapely polygon.

    Returns:
        The inscribed width in millimetres.
    """
    if ring.is_empty or ring.area <= 0.0:
        return 0.0

    # Upper bound: a circle of the same area is the most compact shape possible,
    # so no inscribed radius can exceed its radius.
    high = math.sqrt(ring.area / math.pi)
    low = 0.0
    for _ in range(_PROBE_STEPS):
        mid = 0.5 * (low + high)
        if mid <= 0.0:
            break
        if ring.buffer(-mid).is_empty:
            high = mid
        else:
            low = mid
    return 2.0 * low
