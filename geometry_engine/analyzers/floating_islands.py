"""Floating island detection.

The defect
----------
An **island** is material that is cut free on every side and has no connection to
anything that holds it.  When the surrounding hole is cut, the island drops
through the machine bed.  In wall art this is what happens to the centre of an
"O", the dot of an "i", and the enclosed counters of most stencil-style
lettering — the feature the customer is paying for simply falls out and is lost.

Detecting it precisely
----------------------
The naive definition — "a closed region with no structural connection" — is
unusable: it flags every legitimately separate part in a nested layout.

The precise definition comes from **nesting depth parity** on the containment
forest built by :mod:`geometry_engine.geometry.topology`::

    depth 0   material   the part outline                      fine
    depth 1   void       a hole; the slug drops out            intended
    depth 2   material   an island inside a hole               DEFECT
    depth 3   void       a hole inside that island             fine, if the island is
    ...

Anything at even depth >= 2 is material with a cut on every side.  That single
rule replaces a pile of heuristics, and it is exact: no distance thresholds, no
tuning, no false positives on nested layouts.

The fix, which the report recommends, is a **bridge** (also called a tab): a
short unbroken strip of material joining the island to its surroundings.
Inserting bridges automatically is a Phase 2 feature — the finding produced here
already carries the island's location and area, which is what a bridge planner
will need.
"""

from __future__ import annotations

from typing import Any

from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["FloatingIslandAnalyzer"]


@register_analyzer
class FloatingIslandAnalyzer(Analyzer):
    """Finds material nested inside a hole, which will fall out when cut."""

    name = "floating_islands"
    requires = ("validity",)
    description = "Material nested inside a cut-out that will fall free"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Walk the containment forest and report even-depth material at depth >= 2."""
        config = context.config.analysis.floating_islands
        topology = context.topology

        islands = topology.islands(min_depth=config.island_depth, min_area=config.min_area)
        suppressed = [
            node
            for node in topology.nodes
            if node.is_material and node.depth >= config.island_depth
            and node.area < config.min_area
        ]

        findings = []
        for node in islands:
            point = node.ring.representative_point()
            parent_id = (
                topology.nodes[node.parent].path_id if node.parent is not None else None
            )
            findings.append(
                self.finding(
                    code="FLOATING_ISLAND",
                    severity=Severity.ERROR,
                    message=(
                        f"Contour {node.path_id} encloses {node.area:.1f} mm^2 of "
                        f"material floating inside a cut-out"
                    ),
                    detail=(
                        f"It sits at nesting depth {node.depth}"
                        + (f", inside cut-out {parent_id}" if parent_id else "")
                        + ". Nothing holds it: once the surrounding contour is cut, "
                        "this piece drops through the bed and is lost."
                    ),
                    entity_ids=(node.path_id,) + ((parent_id,) if parent_id else ()),
                    location=(float(point.x), float(point.y)),
                    measured=node.area,
                    unit="mm^2",
                    recommendation=(
                        "Add a bridge joining this island to the surrounding "
                        "material, or delete it if it is not part of the design."
                    ),
                )
            )

        metrics: dict[str, Any] = {
            "islands.count": len(islands),
            "islands.total_area_mm2": sum(node.area for node in islands),
            "islands.suppressed_below_min_area": len(suppressed),
            "islands.max_nesting_depth": topology.max_depth,
            "islands.min_area_threshold_mm2": config.min_area,
            "islands.depth_threshold": config.island_depth,
            "topology.nodes": len(topology.nodes),
            "topology.roots": len(topology.roots),
            "topology.holes": len(topology.void_nodes),
            "topology.material_area_mm2": topology.material_area,
        }

        if suppressed:
            findings.append(
                self.finding(
                    code="ISLANDS_SUPPRESSED",
                    severity=Severity.INFO,
                    message=(
                        f"{len(suppressed)} island(s) below the "
                        f"{config.min_area:g} mm^2 noise floor were not reported"
                    ),
                    detail=(
                        "Very small nested regions are usually tracing artefacts. "
                        "Lower analysis.floating_islands.min_area to see them."
                    ),
                    measured=float(len(suppressed)),
                    unit="count",
                )
            )

        return AnalyzerResult(metrics=metrics, findings=tuple(findings))
