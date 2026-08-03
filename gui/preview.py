"""Single-panel drawing of a design with its findings marked.

``geometry_engine.visualize`` produces a three-panel debug figure aimed at
someone fixing the engine.  This produces the one panel a fabricator wants: the
part as the engine understood it, with a pin in every problem.  Rendering to
PNG bytes rather than to a file keeps the same image usable by both the window
and the PDF exporter without a temporary file between them.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI backend: the figure is only ever rasterised

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from geometry_engine.config import EngineConfig
from geometry_engine.geometry.shape import Document, PathIntent
from geometry_engine.parser import load_document
from geometry_engine.report.report import AnalysisReport, Severity

__all__ = ["render_preview"]

_MATERIAL = "#2f6f9f"
_OPEN = "#e8a33d"
_ENGRAVE = "#5f9e5f"
_GUIDE = "#c3ccd6"

#: marker, colour, size -- mirrors the engine's own debug plot.
_MARKERS = {
    Severity.CRITICAL: ("X", "#8b0000", 110),
    Severity.ERROR: ("o", "#d1495b", 80),
    Severity.WARNING: ("^", "#e8a33d", 60),
    Severity.INFO: (".", "#8899aa", 30),
}


def render_preview(
    file_path: Path | str,
    report: AnalysisReport,
    config: EngineConfig,
    *,
    dpi: int = 160,
) -> bytes:
    """Draw the design with finding locations and return PNG bytes.

    Args:
        file_path: The file that was analysed.
        report: Its report; only finding locations and severities are used.
        config: The configuration the analysis ran with, so the drawing is
            flattened at the same chord tolerance the measurements used.
        dpi: Raster resolution. The default is comfortable on screen and still
            sharp when scaled down into the PDF.

    Returns:
        A PNG image as bytes.
    """
    document = load_document(file_path, config)
    return _render(document, report, config.tolerance.chord, dpi)


def _render(
    document: Document,
    report: AnalysisReport,
    chord_tol: float,
    dpi: int,
) -> bytes:
    figure, ax = plt.subplots(figsize=(8.4, 6.2))
    figure.patch.set_facecolor("white")
    ax.set_facecolor("white")

    try:
        _draw_contours(ax, document, chord_tol)
        used = _draw_findings(ax, report)
        _finish_axes(ax, document, used)

        figure.tight_layout(pad=0.6)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=dpi, facecolor="white")
        return buffer.getvalue()
    finally:
        # Agg figures are not garbage collected on their own; leaking one per
        # analysis would grow without bound over a long session.
        plt.close(figure)


def _draw_contours(ax, document: Document, chord_tol: float) -> None:
    """Draw every contour, coloured by what the engine believes it to be."""
    for path in document.paths:
        points = path.polyline(chord_tol)
        if points.shape[0] < 2:
            continue

        if path.intent is PathIntent.ENGRAVE or path.intent is PathIntent.SCORE:
            colour, style, width = _ENGRAVE, "--", 1.0
        elif not path.intent.is_manufactured:
            colour, style, width = _GUIDE, ":", 0.8
        elif not path.closed:
            colour, style, width = _OPEN, "-", 2.0
        else:
            colour, style, width = _MATERIAL, "-", 1.3

        ax.plot(points[:, 0], points[:, 1], style, color=colour, linewidth=width)


def _draw_findings(ax, report: AnalysisReport) -> set[Severity]:
    """Pin every located finding. Returns the severities actually drawn."""
    used: set[Severity] = set()
    for finding in report.findings:
        if finding.location is None:
            continue
        marker, colour, size = _MARKERS.get(finding.severity, (".", "#8899aa", 30))
        ax.scatter(
            [finding.location[0]],
            [finding.location[1]],
            marker=marker,
            c=colour,
            s=size,
            zorder=5,
            edgecolors="white",
            linewidths=0.6,
        )
        used.add(finding.severity)
    return used


def _finish_axes(ax, document: Document, used: set[Severity]) -> None:
    """Apply framing, grid and a legend covering only what is on screen."""
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.3, alpha=0.35)
    ax.set_xlabel("x (mm)", fontsize=9)
    ax.set_ylabel("y (mm)", fontsize=9)
    ax.tick_params(labelsize=8, colors="#64748b")
    for spine in ax.spines.values():
        spine.set_color("#dbe2ea")

    handles = _contour_legend(document)
    handles += [
        Line2D(
            [], [],
            marker=_MARKERS[severity][0],
            color="none",
            markerfacecolor=_MARKERS[severity][1],
            markeredgecolor="white",
            markersize=8,
            label=severity.value.capitalize(),
        )
        for severity in sorted(used, key=lambda s: -s.rank)
    ]
    if handles:
        ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)


def _contour_legend(document: Document) -> list[Line2D]:
    """Legend entries for the contour kinds this document actually contains."""
    kinds: list[Line2D] = []
    manufactured = [p for p in document.paths if p.intent.is_manufactured]
    if any(p.closed for p in manufactured):
        kinds.append(Line2D([], [], color=_MATERIAL, linewidth=1.3, label="Closed cut"))
    if any(not p.closed for p in manufactured):
        kinds.append(Line2D([], [], color=_OPEN, linewidth=2.0, label="Open path"))
    if any(
        p.intent is PathIntent.ENGRAVE or p.intent is PathIntent.SCORE
        for p in document.paths
    ):
        kinds.append(
            Line2D([], [], color=_ENGRAVE, linewidth=1.0, linestyle="--", label="Engrave")
        )
    return kinds
