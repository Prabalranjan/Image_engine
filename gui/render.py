"""Turning a report into the things a person reads.

Both the window and the PDF are built from the helpers here so that the two can
never drift: the same metric list, the same finding wording, the same colours.
Qt's rich-text engine understands only a subset of HTML/CSS, so everything below
sticks to tables and inline styles rather than modern layout.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import Any

from geometry_engine.report.report import AnalysisReport, Finding
from geometry_engine.utils.formatting import format_duration

from . import theme

__all__ = [
    "FINDING_LINK",
    "SEVERITY_ORDER",
    "findings_html",
    "headline_metrics",
    "issue_counts",
    "pdf_html",
    "verdict",
]

#: Most severe first -- the order findings are listed and filtered in.
SEVERITY_ORDER = ("critical", "error", "warning", "info")

#: Scheme for "show me this one on the drawing" links in the issues list.  The
#: suffix is the finding's index in ``report.findings``, which is what the canvas
#: pins each marker under -- matching on message text would collapse the moment
#: two findings shared wording, and eight identical TINY_HOLE messages is the
#: normal case rather than the exotic one.
FINDING_LINK = "finding:"


# --------------------------------------------------------------------------- #
# Small formatters
# --------------------------------------------------------------------------- #
def _num(value: Any, digits: int = 2) -> str:
    """Format a number, or a dash when the analyzer that produced it was skipped."""
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _mm(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{_num(value, digits)} mm"


def _int(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def headline_metrics(report: AnalysisReport) -> list[tuple[str, str]]:
    """The handful of numbers worth reading before anything else."""
    width = report.metric("bounds.width_mm")
    height = report.metric("bounds.height_mm")
    # RUF001: the multiplication sign is deliberate -- this is display text.
    size = "—" if width is None or height is None else f"{_num(width)} × {_num(height)} mm"  # noqa: RUF001

    seconds = report.metric("time.total_s")
    area = report.metric("topology.material_area_mm2")

    return [
        ("Size", size),
        ("Objects", _int(report.metric("counts.objects"))),
        ("Cut length", _mm(report.metric("cut.length_mm"), 1)),
        ("Pierces", _int(report.metric("cut.pierce_count"))),
        ("Estimated time", "—" if seconds is None else format_duration(seconds)),
        ("Thinnest part", _thinnest(report)),
        ("Smallest gap", _smallest_gap(report)),
        ("Floating islands", _int(report.metric("islands.count"))),
        ("Material area", "—" if area is None else f"{_num(area, 1)} mm²"),
    ]


def _thinnest(report: AnalysisReport) -> str:
    """Minimum web thickness, distinguishing "passes" from "never measured"."""
    if not report.metric("thin_features.measured", False):
        return "not measured"
    value = report.metric("thin_features.min_thickness_mm")
    if value is None:
        return "above limit"
    return _mm(value, 3)


def _smallest_gap(report: AnalysisReport) -> str:
    """Smallest gap between separate cuts; ``None`` here means nothing was close."""
    if report.metric("min_gap.threshold_mm") is None:
        return "not measured"
    value = report.metric("min_gap.smallest_mm")
    if value is None:
        return "above limit"
    return _mm(value, 3)


def issue_counts(report: AnalysisReport) -> dict[str, int]:
    """How many findings sit at each severity."""
    counts = dict.fromkeys(SEVERITY_ORDER, 0)
    for finding in report.findings:
        key = finding.severity.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def verdict(report: AnalysisReport) -> tuple[str, str]:
    """A one-line judgement and its colour."""
    counts = issue_counts(report)
    blocking = counts.get("critical", 0) + counts.get("error", 0)
    warnings = counts.get("warning", 0)

    if blocking:
        word = "problem" if blocking == 1 else "problems"
        return f"Do not cut yet — {blocking} {word} to fix", theme.SEVERITY["error"]
    if warnings:
        word = "thing" if warnings == 1 else "things"
        return f"Cuttable, but check {warnings} {word} first", theme.SEVERITY["warning"]
    return "Ready to cut", theme.GOOD


def units_warning(report: AnalysisReport) -> str:
    """Warning text when the file never said what its units were, else ``""``."""
    if report.unit_resolution.get("declared", True):
        return ""
    return (
        "This file did not state its units, so millimetres were assumed. "
        "Check the part size before cutting — an inch file read as millimetres "
        "comes out 25× too small."  # noqa: RUF001 - display text
    )


# --------------------------------------------------------------------------- #
# Findings, on screen
# --------------------------------------------------------------------------- #
def _finding_meta(finding: Finding) -> str:
    """The measurement / location / entity line under a finding."""
    bits: list[str] = []
    if finding.measured is not None:
        measured = f"measured {_num(finding.measured, 3)} {finding.unit}"
        if finding.threshold is not None:
            measured += f" (limit {_num(finding.threshold, 3)} {finding.unit})"
        bits.append(measured)
    if finding.location is not None:
        bits.append(f"at ({_num(finding.location[0])}, {_num(finding.location[1])}) mm")
    if finding.entity_ids:
        bits.append("in " + ", ".join(finding.entity_ids[:6]))
    return " · ".join(bits)


def findings_html(report: AnalysisReport, severities: Sequence[str] | None = None) -> str:
    """The Issues tab: one card per finding, most severe first.

    Args:
        report: The report to render.
        severities: Restrict to these severity names. ``None`` shows everything
            except ``info``, which is provenance rather than a problem.
    """
    wanted = set(severities) if severities is not None else set(SEVERITY_ORDER) - {"info"}
    # Index against the full list, not the filtered one: the number has to
    # address the same finding the canvas pinned, whatever the filter is.
    findings = [
        (index, finding)
        for index, finding in enumerate(report.findings)
        if finding.severity.value in wanted
    ]

    if not findings:
        return _empty_state(report, bool(report.findings))

    cards = [_finding_card(finding, index) for index, finding in findings]
    recommendations = _recommendations_block(report.recommendations)
    return _page(f"{''.join(cards)}{recommendations}")


def _finding_card(finding: Finding, index: int) -> str:
    colour = theme.severity_colour(finding.severity.value)
    meta = _finding_meta(finding)

    rows = [
        f'<div style="font-size:15px; font-weight:600; color:{theme.TEXT};">'
        f"{escape(finding.message)}</div>"
    ]
    if finding.detail:
        rows.append(
            f'<div style="color:{theme.MUTED}; margin-top:4px;">'
            f"{escape(finding.detail)}</div>"
        )
    if meta:
        rows.append(
            f'<div style="color:{theme.FAINT}; font-size:12px; margin-top:5px;">'
            f"{escape(meta)}</div>"
        )
    if finding.recommendation:
        rows.append(
            f'<div style="margin-top:8px; color:{theme.ACCENT_DARK};">'
            f"<b>Fix:</b> {escape(finding.recommendation)}</div>"
        )
    if finding.location is not None:
        rows.append(
            f'<div style="margin-top:8px;">'
            f'<a href="{FINDING_LINK}{index}" '
            f'style="color:{theme.ACCENT}; text-decoration:none;">'
            f"Show me where →</a></div>"
        )

    return (
        '<table width="100%" cellspacing="0" cellpadding="0" '
        'style="margin-bottom:10px;"><tr>'
        f'<td width="5" style="background:{colour};"></td>'
        f'<td style="background:#f8fafc; padding:12px 14px;">'
        f'<div style="font-size:11px; font-weight:700; color:{colour}; '
        f'letter-spacing:1px;">{escape(finding.severity.value.upper())} · '
        f"{escape(finding.code)}</div>"
        f'{"".join(rows)}'
        "</td></tr></table>"
    )


def _recommendations_block(recommendations: Sequence[str]) -> str:
    if not recommendations:
        return ""
    items = "".join(f"<li style='margin-bottom:6px;'>{escape(r)}</li>" for r in recommendations)
    return (
        f'<div style="margin-top:18px; padding-top:14px;">'
        f'<div style="font-size:11px; font-weight:700; color:{theme.FAINT}; '
        f'letter-spacing:1px;">WHAT TO DO</div>'
        f'<ol style="margin-top:8px;">{items}</ol></div>'
    )


def _empty_state(report: AnalysisReport, filtered_out: bool) -> str:
    if filtered_out:
        message = "Nothing at this severity."
        detail = "Try another filter above."
    else:
        message = "No problems found."
        detail = "This design is ready to cut."
    return _page(
        f'<div style="padding:60px 20px; text-align:center;">'
        f'<div style="font-size:34px; color:{theme.GOOD};">✓</div>'
        f'<div style="font-size:17px; font-weight:600; margin-top:10px;">'
        f"{escape(message)}</div>"
        f'<div style="color:{theme.MUTED}; margin-top:4px;">{escape(detail)}</div>'
        "</div>"
    )


def _page(body: str) -> str:
    return (
        '<html><body style="font-family:\'Segoe UI\', sans-serif; '
        f'font-size:13px; color:{theme.TEXT};">{body}</body></html>'
    )


# --------------------------------------------------------------------------- #
# The PDF
# --------------------------------------------------------------------------- #
def pdf_html(
    report: AnalysisReport,
    source: Path,
    *,
    image_url: str | None = None,
    image_width: int = 620,
) -> str:
    """The printable report.

    Args:
        report: The report to print.
        source: Path of the analysed file, shown in the header.
        image_url: Resource URL of the preview image already registered on the
            ``QTextDocument``, or ``None`` to omit the drawing.
        image_width: Width in device pixels to draw the image at.
    """
    score = report.score
    colour = theme.score_colour(score.value)
    line, line_colour = verdict(report)
    counts = issue_counts(report)
    warn = units_warning(report)

    parts = [
        "<h1 style='font-size:22px; margin:0 0 2px 0;'>Design report</h1>",
        f"<div style='color:{theme.MUTED}; font-size:12px; margin-bottom:2px;'>"
        f"{escape(source.name)} · {escape((report.source_format or '').upper())} · "
        f"generated {escape(report.generated_at)}</div>",
        f"<div style='color:{theme.FAINT}; font-size:10px; margin-bottom:14px;'>"
        f"{escape(str(source))}</div>",
        _pdf_score_block(score.value, score.grade, colour, line, line_colour, counts),
    ]

    if warn:
        parts.append(
            f"<table width='100%' cellpadding='8' cellspacing='0' "
            f"style='margin-bottom:14px;'><tr>"
            f"<td style='background:#fdf4e3; color:#7a5a12;'>"
            f"<b>Check the size.</b> {escape(warn)}</td></tr></table>"
        )

    if image_url:
        parts.append(
            f"<h2 style='font-size:14px; margin:16px 0 6px 0;'>The design</h2>"
            f"<img src='{escape(image_url)}' width='{int(image_width)}'/>"
        )

    parts.append(_pdf_metrics_table(report))
    parts.append(_pdf_findings_table(report))
    parts.append(_pdf_recommendations(report.recommendations))
    parts.append(
        f"<div style='margin-top:18px; color:{theme.FAINT}; font-size:9px;'>"
        f"geometry-engine {escape(report.engine_version)} · "
        f"machine profile: {escape(str(report.metric('machine.profile', '—')))}</div>"
    )

    return (
        "<html><body style=\"font-family:'Segoe UI', sans-serif; "
        f'font-size:11px; color:{theme.TEXT};">{"".join(parts)}</body></html>'
    )


def _pdf_score_block(
    value: float,
    grade: str,
    colour: str,
    line: str,
    line_colour: str,
    counts: dict[str, int],
) -> str:
    tally = " · ".join(
        f"{counts[name]} {name}" for name in SEVERITY_ORDER if counts.get(name)
    ) or "no issues"
    return (
        "<table width='100%' cellpadding='12' cellspacing='0' "
        "style='margin-bottom:14px;'><tr>"
        f"<td width='130' style='background:{colour}; color:#ffffff;'>"
        f"<div style='font-size:34px; font-weight:700;'>{value:.1f}</div>"
        f"<div style='font-size:10px;'>out of 100 · {escape(grade)}</div></td>"
        f"<td style='background:#f4f6f8;'>"
        f"<div style='font-size:15px; font-weight:700; color:{line_colour};'>"
        f"{escape(line)}</div>"
        f"<div style='color:{theme.MUTED}; margin-top:4px;'>{escape(tally)}</div>"
        "</td></tr></table>"
    )


def _pdf_metrics_table(report: AnalysisReport) -> str:
    rows = "".join(
        f"<tr><td style='color:{theme.MUTED}; padding:3px 0;'>{escape(label)}</td>"
        f"<td align='right' style='font-weight:600; padding:3px 0;'>{escape(value)}</td></tr>"
        for label, value in headline_metrics(report)
    )
    return (
        "<h2 style='font-size:14px; margin:16px 0 6px 0;'>Numbers</h2>"
        f"<table width='100%' cellspacing='0'>{rows}</table>"
    )


def _pdf_findings_table(report: AnalysisReport) -> str:
    findings = [f for f in report.findings if f.severity.value != "info"]
    if not findings:
        return (
            "<h2 style='font-size:14px; margin:16px 0 6px 0;'>Issues</h2>"
            f"<div style='color:{theme.GOOD};'>None. This design is ready to cut.</div>"
        )

    rows = []
    for finding in findings:
        colour = theme.severity_colour(finding.severity.value)
        meta = _finding_meta(finding)
        detail = (
            f"<div style='color:{theme.MUTED};'>{escape(finding.detail)}</div>"
            if finding.detail
            else ""
        )
        meta_html = (
            f"<div style='color:{theme.FAINT}; font-size:10px;'>{escape(meta)}</div>"
            if meta
            else ""
        )
        rows.append(
            "<tr>"
            f"<td width='4' style='background:{colour};'></td>"
            f"<td width='118' valign='top' style='padding:6px 8px; color:{colour}; "
            f"font-size:9px; font-weight:700;'>{escape(finding.severity.value.upper())}<br/>"
            f"{escape(finding.code)}</td>"
            f"<td valign='top' style='padding:6px 0;'>"
            f"<div style='font-weight:600;'>{escape(finding.message)}</div>"
            f"{detail}{meta_html}</td>"
            "</tr>"
        )

    return (
        f"<h2 style='font-size:14px; margin:16px 0 6px 0;'>Issues ({len(findings)})</h2>"
        f"<table width='100%' cellspacing='0' cellpadding='0'>{''.join(rows)}</table>"
    )


def _pdf_recommendations(recommendations: Iterable[str]) -> str:
    items = list(recommendations)
    if not items:
        return ""
    body = "".join(f"<li style='margin-bottom:4px;'>{escape(r)}</li>" for r in items)
    return (
        "<h2 style='font-size:14px; margin:16px 0 6px 0;'>What to do</h2>"
        f"<ol>{body}</ol>"
    )
