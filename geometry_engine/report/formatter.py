"""Report formatters: presentation, and nothing else.

Formatters are pure functions of an
:class:`~geometry_engine.report.report.AnalysisReport`.  They never compute,
round-for-meaning, re-derive or filter anything the report does not already say.
That rule is what keeps the text output, the JSON output and any future HTML or
PDF output from drifting into disagreement about what the engine found — a
failure mode that is embarrassing in a manufacturing tool and surprisingly easy
to fall into once "just this one calculation" appears in a template.

Three formatters ship:

``TextFormatter``      the operator-facing console report
``JsonFormatter``      the machine-facing contract, consumed by future services
``MarkdownFormatter``  for pasting into a ticket or a customer email
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..utils.formatting import format_duration
from .report import AnalysisReport, Finding, Severity

__all__ = [
    "JsonFormatter",
    "MarkdownFormatter",
    "ReportFormatter",
    "TextFormatter",
    "get_formatter",
]

_WIDTH = 78
_RULE = "=" * _WIDTH
_THIN_RULE = "-" * _WIDTH

_SEVERITY_LABEL = {
    Severity.CRITICAL: "CRITICAL",
    Severity.ERROR: "ERROR",
    Severity.WARNING: "WARNING",
    Severity.INFO: "INFO",
}


class ReportFormatter(ABC):
    """Renders a report into a string."""

    #: Name used by ``--format``.
    name: str = ""

    @abstractmethod
    def format(self, report: AnalysisReport) -> str:
        """Render the report."""


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
@dataclass
class TextFormatter(ReportFormatter):
    """The console report an operator reads before starting a job.

    Ordered by what a fabricator needs first: can it be made, how big is it, how
    long will it take, and what is wrong with it.  Diagnostics come last and are
    optional, because they matter to whoever maintains the engine rather than to
    whoever runs the machine.

    Attributes:
        verbose: Include per-analyzer timings and the configuration digest.
        max_findings: Cap on listed findings; the remainder is summarised.
    """

    name = "text"
    verbose: bool = False
    max_findings: int = 40

    def format(self, report: AnalysisReport) -> str:
        """Render the full console report."""
        lines: list[str] = []
        self._header(report, lines)
        self._geometry(report, lines)
        self._manufacturing(report, lines)
        self._score(report, lines)
        self._findings(report, lines)
        self._recommendations(report, lines)
        if self.verbose:
            self._diagnostics(report, lines)
        lines.append(_RULE)
        return "\n".join(lines)

    # -- sections ---------------------------------------------------------- #
    def _header(self, report: AnalysisReport, lines: list[str]) -> None:
        lines.append(_RULE)
        lines.append("DESIGN REPORT".center(_WIDTH))
        lines.append(_RULE)
        lines.append(_field("Source", report.source_file or "-"))
        lines.append(
            _field("Format", (report.source_format or "-").upper() + f"   Units: {report.units}")
        )

        resolution = report.unit_resolution
        scale_note = str(resolution.get("summary", "-"))
        lines.append(_field("Scale", scale_note))
        if not resolution.get("declared", True):
            lines.append(
                _field("", "!! units were ASSUMED - verify part size before cutting")
            )
        lines.append("")

    def _geometry(self, report: AnalysisReport, lines: list[str]) -> None:
        lines.append("GEOMETRY")
        lines.append(_THIN_RULE)
        width = report.metric("bounds.width_mm", 0.0)
        height = report.metric("bounds.height_mm", 0.0)
        lines.append(_field("Width", _mm(width)))
        lines.append(_field("Height", _mm(height)))
        lines.append(
            _field(
                "Bounding box",
                f"({_num(report.metric('bounds.min_x_mm'))}, "
                f"{_num(report.metric('bounds.min_y_mm'))}) -> "
                f"({_num(report.metric('bounds.max_x_mm'))}, "
                f"{_num(report.metric('bounds.max_y_mm'))}) mm",
            )
        )
        lines.append(
            _field(
                "Centre",
                f"({_num(report.metric('bounds.center_x_mm'))}, "
                f"{_num(report.metric('bounds.center_y_mm'))}) mm",
            )
        )
        lines.append(_field("Objects", _int(report.metric("counts.objects"))))
        lines.append(_field("Closed paths", _int(report.metric("counts.closed_paths"))))
        lines.append(_field("Open paths", _int(report.metric("counts.open_paths"))))
        lines.append(_field("Segments", _int(report.metric("counts.segments"))))
        lines.append(
            _field("Material area", _mm2(report.metric("topology.material_area_mm2")))
        )
        lines.append(_field("Layers", _layers(report)))
        lines.append("")

    def _manufacturing(self, report: AnalysisReport, lines: list[str]) -> None:
        lines.append("MANUFACTURABILITY")
        lines.append(_THIN_RULE)
        lines.append(
            _field("Disconnected components", _int(report.metric("connectivity.components")))
        )
        lines.append(_field("Floating islands", _int(report.metric("islands.count"))))
        lines.append(
            _field(
                "Duplicate paths",
                f"{_int(report.metric('duplicates.exact_extra_copies'))} extra copies "
                f"in {_int(report.metric('duplicates.exact_groups'))} group(s)",
            )
        )
        lines.append(_field("Near duplicates", _int(report.metric("duplicates.near_pairs"))))
        lines.append(
            _field(
                "Tiny holes",
                f"{_int(report.metric('tiny_holes.count'))} of "
                f"{_int(report.metric('tiny_holes.total_holes'))} hole(s) below "
                f"{_num(report.metric('tiny_holes.min_diameter_threshold_mm'))} mm",
            )
        )
        lines.append(_field("Minimum thickness", _thickness(report)))
        lines.append(_field("Minimum gap", _gap(report)))
        lines.append(
            _field("Self-intersections", _int(report.metric("validity.self_intersecting_paths")))
        )
        lines.append("")

        lines.append("MACHINE ESTIMATE")
        lines.append(_THIN_RULE)
        lines.append(_field("Profile", str(report.metric("machine.profile", "-"))))
        lines.append(_field("Total cut length", _mm(report.metric("cut.length_mm"))))
        lines.append(
            _field("  cutting / engraving",
                   f"{_mm(report.metric('cut.cutting_length_mm'))} / "
                   f"{_mm(report.metric('cut.engraving_length_mm'))}")
        )
        lines.append(_field("Rapid traverse", _mm(report.metric("cut.rapid_length_mm"))))
        lines.append(_field("Pierces", _int(report.metric("cut.pierce_count"))))
        total = report.metric("time.total_s")
        lines.append(
            _field("Estimated time", format_duration(total) if total is not None else "-")
        )
        if total is not None:
            lines.append(
                _field(
                    "  breakdown",
                    f"cut {format_duration(report.metric('time.cutting_s', 0.0))}"
                    f" | pierce {format_duration(report.metric('time.pierce_s', 0.0))}"
                    f" | rapid {format_duration(report.metric('time.rapid_s', 0.0))}"
                    f" | setup {format_duration(report.metric('time.setup_s', 0.0))}",
                )
            )
        lines.append("")

    def _score(self, report: AnalysisReport, lines: list[str]) -> None:
        score = report.score
        lines.append("MANUFACTURING SCORE")
        lines.append(_THIN_RULE)
        bar = _score_bar(score.value)
        lines.append(f"  {score.value:5.1f} / 100   {bar}  {score.grade}")
        if score.ceiling_applied and score.ceiling_reason:
            lines.extend(_wrap(score.ceiling_reason, indent="  ", hang="  "))

        if score.deductions:
            lines.append("")
            lines.append(f"  {'Deduction':<26}{'Count':>7}{'Penalty':>10}   Note")
            for deduction in score.deductions:
                if deduction.applied_penalty <= 0.0:
                    continue
                note = "capped" if deduction.capped else ""
                lines.append(
                    f"  {deduction.code:<26}{deduction.count:>7}"
                    f"{-deduction.applied_penalty:>10.1f}   {note}"
                )
        lines.append("")

    def _findings(self, report: AnalysisReport, lines: list[str]) -> None:
        findings = report.warnings
        lines.append(f"FINDINGS ({len(findings)})")
        lines.append(_THIN_RULE)

        if not findings:
            lines.append("  No issues found.")
            lines.append("")
            return

        for finding in findings[: self.max_findings]:
            lines.extend(_render_finding(finding))

        remaining = len(findings) - self.max_findings
        if remaining > 0:
            lines.append(f"  ... and {remaining} more (use --format json for the full list)")
        lines.append("")

    def _recommendations(self, report: AnalysisReport, lines: list[str]) -> None:
        recommendations = report.recommendations
        lines.append("RECOMMENDATIONS")
        lines.append(_THIN_RULE)
        if not recommendations:
            lines.append("  None - the design is ready to cut.")
        else:
            for index, recommendation in enumerate(recommendations, start=1):
                lines.extend(_wrap(f"{index}. {recommendation}", indent="  ", hang="     "))
        lines.append("")

    def _diagnostics(self, report: AnalysisReport, lines: list[str]) -> None:
        lines.append("DIAGNOSTICS")
        lines.append(_THIN_RULE)
        lines.append(_field("Engine", report.engine_version))
        lines.append(_field("Schema", str(report.schema_version)))
        lines.append(_field("Generated", report.generated_at))
        lines.append(_field("Config digest", report.config_digest))
        lines.append(_field("Content hash", str(report.metric("document.content_hash", "-"))))
        lines.append(
            _field("Chord tolerance", f"{report.metric('tolerance.chord_mm')} mm")
        )
        if report.timings_ms:
            total = sum(report.timings_ms.values())
            lines.append(_field("Analysis time", f"{total:.1f} ms"))
            for name, milliseconds in sorted(
                report.timings_ms.items(), key=lambda item: -item[1]
            ):
                lines.append(f"      {name:<24}{milliseconds:>8.1f} ms")
        if report.skipped_analyzers:
            lines.append(_field("Skipped", ""))
            for name, reason in sorted(report.skipped_analyzers.items()):
                lines.append(f"      {name:<24}{reason}")
        lines.append("")


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
@dataclass
class JsonFormatter(ReportFormatter):
    """The machine-readable contract.

    This is what a future web service, CI gate or LLM layer consumes.  It is a
    straight serialisation of the report object with no reformatting, so the
    JSON and the text can never disagree.

    Attributes:
        indent: ``None`` produces compact output for logs and pipes.
        sort_keys: Stable key order, so two reports diff cleanly.
    """

    name = "json"
    indent: int | None = 2
    sort_keys: bool = False

    def format(self, report: AnalysisReport) -> str:
        """Serialise the report as JSON."""
        return json.dumps(
            report.to_dict(),
            indent=self.indent,
            sort_keys=self.sort_keys,
            default=_json_default,
        )


def _json_default(value: Any) -> Any:
    """Fallback encoder for values JSON does not handle natively."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "value"):  # Enum
        return value.value
    if hasattr(value, "tolist"):  # numpy scalar or array
        return value.tolist()
    return str(value)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
@dataclass
class MarkdownFormatter(ReportFormatter):
    """A report suitable for pasting into an issue tracker or an email."""

    name = "markdown"

    def format(self, report: AnalysisReport) -> str:
        """Render the report as Markdown."""
        lines: list[str] = []
        lines.append(f"# Design Report - {_basename(report.source_file)}")
        lines.append("")
        lines.append(
            f"**Score: {report.score.value:.1f}/100 - {report.score.grade}**"
        )
        lines.append("")

        lines.append("## Geometry")
        lines.append("")
        lines.append("| Property | Value |")
        lines.append("| --- | --- |")
        for label, value in [
            ("Width", _mm(report.metric("bounds.width_mm"))),
            ("Height", _mm(report.metric("bounds.height_mm"))),
            ("Objects", _int(report.metric("counts.objects"))),
            ("Closed paths", _int(report.metric("counts.closed_paths"))),
            ("Open paths", _int(report.metric("counts.open_paths"))),
            ("Material area", _mm2(report.metric("topology.material_area_mm2"))),
            ("Components", _int(report.metric("connectivity.components"))),
            ("Floating islands", _int(report.metric("islands.count"))),
            ("Tiny holes", _int(report.metric("tiny_holes.count"))),
            ("Minimum thickness", _thickness(report)),
            ("Cut length", _mm(report.metric("cut.length_mm"))),
            ("Pierces", _int(report.metric("cut.pierce_count"))),
            (
                "Estimated time",
                format_duration(report.metric("time.total_s", 0.0)),
            ),
        ]:
            lines.append(f"| {label} | {value} |")
        lines.append("")

        findings = report.warnings
        lines.append(f"## Findings ({len(findings)})")
        lines.append("")
        if not findings:
            lines.append("No issues found.")
        else:
            for finding in findings:
                location = finding.describe_location()
                suffix = f" at {location}" if location else ""
                lines.append(
                    f"- **{_SEVERITY_LABEL[finding.severity]}** "
                    f"`{finding.code}` - {finding.message}{suffix}"
                )
        lines.append("")

        if report.recommendations:
            lines.append("## Recommendations")
            lines.append("")
            for index, recommendation in enumerate(report.recommendations, start=1):
                lines.append(f"{index}. {recommendation}")
            lines.append("")

        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_FORMATTERS: dict[str, type[ReportFormatter]] = {
    "text": TextFormatter,
    "json": JsonFormatter,
    "markdown": MarkdownFormatter,
}


def get_formatter(name: str, **kwargs: Any) -> ReportFormatter:
    """Build a formatter by name.

    Args:
        name: ``"text"``, ``"json"`` or ``"markdown"``.
        **kwargs: Formatter-specific options.

    Raises:
        KeyError: If the name is not a registered formatter.
    """
    try:
        formatter_class = _FORMATTERS[name.lower()]
    except KeyError:
        raise KeyError(
            f"Unknown format {name!r}. Available: {', '.join(sorted(_FORMATTERS))}"
        ) from None
    return formatter_class(**kwargs)


def available_formats() -> tuple[str, ...]:
    """Names of registered formatters."""
    return tuple(sorted(_FORMATTERS))


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def _field(label: str, value: Any) -> str:
    """One aligned ``label: value`` line."""
    if not label:
        return f"  {'':<26}{value}"
    return f"  {label + ':':<26}{value}"


def _num(value: Any, digits: int = 2) -> str:
    """Format a number, or ``-`` when absent."""
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _int(value: Any) -> str:
    """Format an integer count, or ``-`` when absent."""
    if value is None:
        return "-"
    try:
        return f"{int(value):d}"
    except (TypeError, ValueError):
        return str(value)


def _mm(value: Any) -> str:
    """Format a length in millimetres."""
    return "-" if value is None else f"{float(value):.2f} mm"


def _mm2(value: Any) -> str:
    """Format an area in square millimetres."""
    return "-" if value is None else f"{float(value):.1f} mm^2"


def _thickness(report: AnalysisReport) -> str:
    """Render minimum thickness, distinguishing "passes" from "measured"."""
    if not report.metric("thin_features.measured", False):
        return "not measured (no closed region)"
    value = report.metric("thin_features.min_thickness_mm")
    threshold = report.metric("thin_features.threshold_mm")
    if value is None:
        return f">= {_num(threshold)} mm (passes)"
    resolved = "" if report.metric("thin_features.resolved", True) else " (upper bound)"
    return f"{value:.3f} mm{resolved}  [limit {_num(threshold)} mm]"


def _gap(report: AnalysisReport) -> str:
    """Render the smallest gap between separate cuts.

    A ``None`` measurement means no pair came within the threshold at all, which
    is a *pass*, not missing data — so it is rendered as such rather than as a
    dash that reads like a failed measurement.
    """
    threshold = report.metric("min_gap.threshold_mm")
    if threshold is None:
        return "not measured"
    value = report.metric("min_gap.smallest_mm")
    if value is None:
        return f">= {_num(threshold)} mm (passes)"
    return f"{value:.3f} mm  [limit {_num(threshold)} mm]"


def _layers(report: AnalysisReport) -> str:
    """Render the layer breakdown compactly."""
    layers = report.metric("layers") or {}
    if not layers:
        return "-"
    parts = [f"{name} ({count})" for name, count in layers.items()]
    joined = ", ".join(parts)
    return joined if len(joined) <= 50 else f"{len(layers)} layers"


def _score_bar(value: float, width: int = 20) -> str:
    """A simple ASCII gauge, readable in any terminal without colour support."""
    filled = round((max(0.0, min(100.0, value)) / 100.0) * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def _render_finding(finding: Finding) -> list[str]:
    """Render one finding as an indented block."""
    label = _SEVERITY_LABEL[finding.severity]
    lines = [f"  [{label:<8}] {finding.code}"]
    lines.extend(_wrap(finding.message, indent="      ", hang="      "))

    facts: list[str] = []
    if finding.measured is not None:
        measured = f"measured {finding.measured:.4g} {finding.unit}"
        if finding.threshold is not None:
            measured += f" (limit {finding.threshold:.4g} {finding.unit})"
        facts.append(measured)
    location = finding.describe_location()
    if location:
        facts.append(f"at {location}")
    if finding.entity_ids:
        shown = ", ".join(finding.entity_ids[:4])
        if len(finding.entity_ids) > 4:
            shown += f", +{len(finding.entity_ids) - 4} more"
        facts.append(f"entities: {shown}")
    if facts:
        lines.extend(_wrap(" | ".join(facts), indent="      ", hang="      "))

    lines.append("")
    return lines


def _wrap(text: str, indent: str = "", hang: str | None = None) -> list[str]:
    """Word-wrap text to the report width, with an optional hanging indent."""
    import textwrap

    return textwrap.wrap(
        text,
        width=_WIDTH,
        initial_indent=indent,
        subsequent_indent=hang if hang is not None else indent,
    ) or [indent + text]


def _basename(path: str | None) -> str:
    """Filename component of a path, for headings."""
    if not path:
        return "design"
    from pathlib import Path as FilePath

    return FilePath(path).name


def render(report: AnalysisReport, fmt: str = "text", **kwargs: Any) -> str:
    """Convenience wrapper: build a formatter and render in one call."""
    return get_formatter(fmt, **kwargs).format(report)
