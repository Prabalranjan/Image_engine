"""Optional debug visualisation.

Not part of the analysis pipeline, and deliberately isolated in its own module
with a lazy import: :mod:`matplotlib` is an *extra*, not a dependency, and the
engine must run headless on a build server without it.  Importing this module
without matplotlib installed raises a clear message rather than an
``ImportError`` deep inside a plotting call.

What it is for
--------------
Debugging a geometry engine by reading coordinate dumps does not work.  When the
topology builder puts a ring at the wrong nesting depth, or the thickness probe
finds a web that should not exist, the fastest way to see why is to draw it —
colour-coded by what the engine *believes* about each contour rather than by how
the file was styled.

::

    from geometry_engine.visualize import plot_analysis
    plot_analysis("bracket.dxf", output="debug.png")

Install with ``pip install geometry-engine[viz]``.
"""

from __future__ import annotations

from pathlib import Path as FilePath
from typing import Any

from .config import EngineConfig, load_config
from .engine import GeometryEngine
from .geometry.shape import Document, PathIntent
from .geometry.topology import TopologyModel, build_topology
from .logging_setup import get_logger
from .parser import load_document
from .report.report import AnalysisReport, Severity

__all__ = ["plot_analysis", "plot_document", "plot_topology"]

_log = get_logger(__name__)

#: Colour per nesting depth parity and role.  Chosen to be legible in greyscale
#: as well, since these end up pasted into tickets.
_MATERIAL_COLOUR = "#2f6f9f"
_VOID_COLOUR = "#c8c8c8"
_ISLAND_COLOUR = "#d1495b"
_OPEN_COLOUR = "#e8a33d"
_ENGRAVE_COLOUR = "#5f9e5f"
_GUIDE_COLOUR = "#bbbbbb"

_SEVERITY_MARKER = {
    Severity.CRITICAL: ("X", "#8b0000", 90),
    Severity.ERROR: ("o", "#d1495b", 70),
    Severity.WARNING: ("^", "#e8a33d", 50),
    Severity.INFO: (".", "#8899aa", 30),
}


def _require_matplotlib() -> Any:
    """Import matplotlib, with an actionable message when it is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless-safe; callers may override before importing
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Debug visualisation needs matplotlib, which is an optional extra.\n"
            "Install it with:  pip install geometry-engine[viz]"
        ) from exc
    return plt


def plot_document(
    document: Document,
    *,
    chord_tol: float = 0.02,
    ax: Any = None,
    show_ids: bool = False,
) -> Any:
    """Draw every contour, coloured by what the engine believes it to be.

    Args:
        document: A parsed document in the internal frame.
        chord_tol: Flattening tolerance for drawing.
        ax: Optional existing matplotlib axes.
        show_ids: Label each contour with its identifier — invaluable when a
            finding cites an id and you need to see which contour that is.

    Returns:
        The matplotlib axes.
    """
    plt = _require_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 8))

    for path in document.paths:
        points = path.polyline(chord_tol)
        if points.shape[0] < 2:
            continue

        if path.intent is PathIntent.ENGRAVE or path.intent is PathIntent.SCORE:
            colour, style, width = _ENGRAVE_COLOUR, "--", 1.0
        elif not path.intent.is_manufactured:
            colour, style, width = _GUIDE_COLOUR, ":", 0.8
        elif not path.closed:
            colour, style, width = _OPEN_COLOUR, "-", 1.8
        else:
            colour, style, width = _MATERIAL_COLOUR, "-", 1.2

        ax.plot(points[:, 0], points[:, 1], style, color=colour, linewidth=width)

        if show_ids:
            centre = path.centroid(chord_tol)
            ax.annotate(
                path.id,
                (centre.x, centre.y),
                fontsize=6,
                color="#444444",
                ha="center",
                va="center",
            )

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    return ax


def plot_topology(
    topology: TopologyModel,
    *,
    ax: Any = None,
) -> Any:
    """Draw the material region with holes and islands distinguished.

    This is the view that makes a topology bug obvious in one glance: islands
    show up in red because they are material at even depth >= 2, and a mis-nested
    ring is immediately the wrong colour.
    """
    plt = _require_matplotlib()
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 8))

    from matplotlib.patches import Polygon as MplPolygon

    for node in sorted(topology.nodes, key=lambda n: -n.area):
        coordinates = list(node.ring.exterior.coords)
        if node.is_island:
            colour, alpha = _ISLAND_COLOUR, 0.85
        elif node.is_material:
            colour, alpha = _MATERIAL_COLOUR, 0.55
        else:
            colour, alpha = _VOID_COLOUR, 1.0
        ax.add_patch(
            MplPolygon(
                coordinates,
                closed=True,
                facecolor=colour,
                edgecolor="#333333",
                linewidth=0.6,
                alpha=alpha,
            )
        )
        ax.annotate(
            f"d{node.depth}",
            node.ring.representative_point().coords[0],
            fontsize=6,
            color="#222222",
            ha="center",
        )

    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    return ax


def plot_analysis(
    file_path: FilePath | str,
    *,
    config: EngineConfig | None = None,
    output: FilePath | str | None = None,
    show_ids: bool = False,
    dpi: int = 150,
) -> tuple[AnalysisReport, Any]:
    """Analyse a file and render geometry, topology and finding locations.

    Produces a three-panel figure: the contours as parsed, the derived topology,
    and the findings plotted where they occur.

    Args:
        file_path: SVG or DXF file.
        config: Optional configuration.
        output: Where to save the figure. ``None`` returns it unsaved.
        show_ids: Label contours with their identifiers.
        dpi: Output resolution.

    Returns:
        ``(report, figure)``.
    """
    plt = _require_matplotlib()
    effective = config or load_config()

    document = load_document(file_path, effective)
    report = GeometryEngine(config=effective).analyze(file_path)
    topology = build_topology(
        document,
        chord_tol=effective.tolerance.chord,
        area_tol=effective.tolerance.area,
    )

    figure, axes = plt.subplots(1, 3, figsize=(22, 7))

    plot_document(document, chord_tol=effective.tolerance.chord, ax=axes[0], show_ids=show_ids)
    axes[0].set_title(f"Geometry as parsed ({len(document.paths)} contours)")

    plot_topology(topology, ax=axes[1])
    axes[1].set_title(
        f"Topology - depth {topology.max_depth}, "
        f"{len(topology.islands())} island(s)"
    )

    _plot_findings(axes[2], document, report, effective.tolerance.chord)
    axes[2].set_title(
        f"Findings - score {report.score.value:.1f}/100 ({report.score.grade})"
    )

    figure.suptitle(FilePath(str(file_path)).name, fontsize=13)
    figure.tight_layout()

    if output is not None:
        figure.savefig(str(output), dpi=dpi, bbox_inches="tight")
        _log.info("Debug figure written to %s", output)

    return report, figure


def _plot_findings(
    ax: Any,
    document: Document,
    report: AnalysisReport,
    chord_tol: float,
) -> None:
    """Overlay finding locations on a faded outline of the design."""
    for path in document.paths:
        points = path.polyline(chord_tol)
        if points.shape[0] >= 2:
            ax.plot(points[:, 0], points[:, 1], "-", color="#cccccc", linewidth=0.8)

    seen_labels: set[str] = set()
    for finding in report.findings:
        if finding.location is None:
            continue
        marker, colour, size = _SEVERITY_MARKER[finding.severity]
        label = finding.severity.value if finding.severity.value not in seen_labels else None
        seen_labels.add(finding.severity.value)
        ax.scatter(
            [finding.location[0]],
            [finding.location[1]],
            marker=marker,
            c=colour,
            s=size,
            zorder=5,
            label=label,
            edgecolors="white",
            linewidths=0.5,
        )

    if seen_labels:
        ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
