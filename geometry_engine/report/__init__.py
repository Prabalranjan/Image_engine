"""Report data model and formatters.

The split is deliberate and strict:

``report``     the versioned data structure -- the engine's public output contract
``formatter``  presentation only, a pure function of that structure

Nothing in this package computes a measurement.  If a number appears in the text
output it came from a metric an analyzer recorded, so text, JSON and Markdown
can never disagree about what the engine found.
"""

from __future__ import annotations

from .formatter import (
    JsonFormatter,
    MarkdownFormatter,
    ReportFormatter,
    TextFormatter,
    available_formats,
    get_formatter,
    render,
)
from .report import (
    SCHEMA_VERSION,
    AnalysisReport,
    Finding,
    ScoreDeduction,
    ScoreResult,
    Severity,
    sort_findings,
    summarise,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisReport",
    "Finding",
    "JsonFormatter",
    "MarkdownFormatter",
    "ReportFormatter",
    "ScoreDeduction",
    "ScoreResult",
    "Severity",
    "TextFormatter",
    "available_formats",
    "get_formatter",
    "render",
    "sort_findings",
    "summarise",
]
