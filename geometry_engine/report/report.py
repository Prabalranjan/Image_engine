"""The report data model.

The report is a **versioned data structure**, not printed text.  Formatting is a
separate concern handled by :mod:`geometry_engine.report.formatter`.

Why that separation matters here more than usual: this object is the engine's
public output contract.  Phase 2's repair module will dispatch on
:attr:`Finding.code` to decide what to fix.  A future LLM layer will be handed
this structure, not a wall of text.  A web front-end will render it.  All three
break if the "report" is a string, and all three keep working when a new field
is added — provided the shape is explicit and versioned, which is what
:data:`SCHEMA_VERSION` is for.

The uniform finding
-------------------
Every problem the engine can detect is expressed as one :class:`Finding` with
the same shape: a machine-readable ``code``, a ``severity``, where it is, what
was measured, what the limit was, and what to do about it.  That uniformity is
what lets the manufacturing score be computed generically from a config table
rather than from bespoke logic per analyzer — and what will let an automatic
repair module be written without touching any analyzer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisReport",
    "Finding",
    "ScoreDeduction",
    "ScoreResult",
    "Severity",
]

#: Version of the report structure itself.  Bump on any breaking change to the
#: shape of the JSON output so consumers can refuse data they cannot read.
SCHEMA_VERSION = 1


class Severity(StrEnum):
    """How much a finding matters.

    Ordered from harmless to fatal.  The ordering is meaningful and is used for
    sorting and filtering, so comparison is defined explicitly against
    :attr:`rank` -- a :class:`~enum.StrEnum` would otherwise compare
    alphabetically, making ``critical < error < info < warning``.
    """

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        """Numeric severity, higher being worse."""
        return _SEVERITY_RANK[self]

    # All four comparisons are overridden together, deliberately.  Overriding
    # only ``__lt__`` leaves ``>`` inherited from :class:`str`, so ``a < b`` and
    # ``b > a`` would disagree -- sorting would order by severity while an
    # explicit ``>`` test ordered alphabetically.  That is the kind of
    # inconsistency that produces a report which is wrong only sometimes.
    def __lt__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, Severity):
            return NotImplemented
        return self.rank >= other.rank

    @classmethod
    def parse(cls, value: str) -> Severity:
        """Coerce a string to a severity, defaulting to :attr:`WARNING`."""
        try:
            return cls(value.lower())
        except ValueError:
            return cls.WARNING


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.WARNING: 1,
    Severity.ERROR: 2,
    Severity.CRITICAL: 3,
}


@dataclass(frozen=True, slots=True)
class Finding:
    """One manufacturability issue, in a shape every analyzer shares.

    Attributes:
        code: Stable machine-readable identifier, e.g. ``"THIN_FEATURE"``.  This
            is the key the score table and any future auto-repair dispatch on,
            so it must never be reworded casually.
        severity: How serious the issue is.
        message: One-line human summary.
        detail: Optional longer explanation of the physics or the consequence.
        entity_ids: Paths this finding refers to, so an operator can locate it.
        location: ``(x, y)`` in millimetres, where the problem is.
        measured: The value that was measured, in the finding's natural unit.
        threshold: The limit it was compared against.
        unit: Unit for ``measured`` and ``threshold``, e.g. ``"mm"``.
        recommendation: What to do about it, phrased as an action.
        analyzer: Which analyzer produced this, for traceability.
    """

    code: str
    severity: Severity
    message: str
    detail: str = ""
    entity_ids: tuple[str, ...] = ()
    location: tuple[float, float] | None = None
    measured: float | None = None
    threshold: float | None = None
    unit: str = "mm"
    recommendation: str = ""
    analyzer: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "detail": self.detail,
            "entity_ids": list(self.entity_ids),
            "location": list(self.location) if self.location else None,
            "measured": self.measured,
            "threshold": self.threshold,
            "unit": self.unit,
            "recommendation": self.recommendation,
            "analyzer": self.analyzer,
        }

    def describe_location(self) -> str:
        """Human-readable position, or an empty string when unknown."""
        if self.location is None:
            return ""
        return f"({self.location[0]:.2f}, {self.location[1]:.2f}) mm"


@dataclass(frozen=True, slots=True)
class ScoreDeduction:
    """A single rule's contribution to the manufacturing score.

    Present so the score is auditable.  A bare "72/100" tells a fabricator
    nothing actionable; "-24 for 3 thin features, capped at 30" tells them
    exactly what to fix first and how much it is worth.
    """

    code: str
    count: int
    per_item: float
    severity_weight: float
    raw_penalty: float
    applied_penalty: float
    capped: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "code": self.code,
            "count": self.count,
            "per_item": self.per_item,
            "severity_weight": self.severity_weight,
            "raw_penalty": self.raw_penalty,
            "applied_penalty": self.applied_penalty,
            "capped": self.capped,
        }


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """The manufacturing score and the full derivation behind it."""

    value: float
    grade: str
    start: float
    deductions: tuple[ScoreDeduction, ...] = ()
    untracked_codes: tuple[str, ...] = ()
    ceiling: float | None = None
    ceiling_reason: str = ""

    @property
    def total_deduction(self) -> float:
        """Sum of all applied penalties."""
        return sum(deduction.applied_penalty for deduction in self.deductions)

    @property
    def ceiling_applied(self) -> bool:
        """``True`` when a severity ceiling, not the penalties, set the score."""
        return self.ceiling is not None and self.value >= self.ceiling

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "value": round(self.value, 1),
            "grade": self.grade,
            "start": self.start,
            "total_deduction": round(self.total_deduction, 2),
            "deductions": [deduction.to_dict() for deduction in self.deductions],
            "untracked_codes": list(self.untracked_codes),
            "ceiling": self.ceiling,
            "ceiling_reason": self.ceiling_reason,
        }


@dataclass(frozen=True)
class AnalysisReport:
    """The complete result of analysing one design.

    Attributes:
        schema_version: Version of this structure. See :data:`SCHEMA_VERSION`.
        engine_version: Version of the package that produced the report.
        source_file: Path of the analysed file.
        source_format: ``"svg"`` or ``"dxf"``.
        generated_at: ISO-8601 UTC timestamp.
        units: Unit of every length in the report. Always ``"mm"``.
        unit_resolution: How physical scale was established, including whether
            it was declared or assumed.
        metrics: Flat, namespaced measurements, e.g. ``"cut.length_mm"``.  Flat
            rather than nested so that a consumer can address any value with a
            single stable key and adding one cannot restructure the document.
        findings: Every issue detected, most severe first.
        score: The manufacturing score with its derivation.
        timings_ms: Per-analyzer wall time, for profiling large inputs.
        skipped_analyzers: Analyzers not run, with the reason.
        config_digest: Digest of the effective configuration, so a report can be
            traced back to the thresholds that produced it.
    """

    schema_version: int
    engine_version: str
    source_file: str | None
    source_format: str | None
    generated_at: str
    units: str
    unit_resolution: Mapping[str, Any]
    metrics: Mapping[str, Any]
    findings: tuple[Finding, ...]
    score: ScoreResult
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    skipped_analyzers: Mapping[str, str] = field(default_factory=dict)
    config_digest: str = ""

    # -- metric access ----------------------------------------------------- #
    def metric(self, key: str, default: Any = None) -> Any:
        """Read a namespaced metric, with a default when absent.

        Analyzers can be skipped (degraded mode, or an explicit filter), so no
        consumer may assume a metric exists.  Going through this accessor keeps
        formatters free of ``KeyError`` handling.
        """
        return self.metrics.get(key, default)

    # -- finding access ---------------------------------------------------- #
    def by_severity(self, severity: Severity) -> tuple[Finding, ...]:
        """Findings at exactly one severity level."""
        return tuple(f for f in self.findings if f.severity is severity)

    def at_least(self, severity: Severity) -> tuple[Finding, ...]:
        """Findings at or above a severity level."""
        return tuple(f for f in self.findings if f.severity.rank >= severity.rank)

    def by_code(self, code: str) -> tuple[Finding, ...]:
        """Findings carrying a particular code."""
        return tuple(f for f in self.findings if f.code == code)

    @property
    def has_blocking_issues(self) -> bool:
        """``True`` when any finding is an error or worse.

        Drives the CLI exit code, so that this engine can gate a build pipeline
        without the caller parsing text.
        """
        return any(f.severity.rank >= Severity.ERROR.rank for f in self.findings)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        """Findings a human should read, in severity order."""
        return tuple(
            sorted(
                (f for f in self.findings if f.severity is not Severity.INFO),
                key=lambda f: (-f.severity.rank, f.code),
            )
        )

    @property
    def recommendations(self) -> tuple[str, ...]:
        """De-duplicated recommended actions, most severe first.

        De-duplication matters: 40 tiny holes produce 40 findings but exactly one
        useful instruction, and a report that repeats it 40 times is a report
        nobody finishes reading.
        """
        seen: dict[str, int] = {}
        for finding in sorted(self.findings, key=lambda f: -f.severity.rank):
            if finding.recommendation and finding.recommendation not in seen:
                seen[finding.recommendation] = finding.severity.rank
        return tuple(seen)

    def counts_by_severity(self) -> dict[str, int]:
        """How many findings there are at each severity."""
        counts = {severity.value: 0 for severity in Severity}
        for finding in self.findings:
            counts[finding.severity.value] += 1
        return counts

    # -- serialisation ----------------------------------------------------- #
    def to_dict(self) -> dict[str, Any]:
        """Full JSON-serialisable representation."""
        return {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "source": {
                "file": self.source_file,
                "format": self.source_format,
                "units": self.units,
                "unit_resolution": dict(self.unit_resolution),
            },
            "generated_at": self.generated_at,
            "metrics": dict(self.metrics),
            "score": self.score.to_dict(),
            "findings": [finding.to_dict() for finding in self.findings],
            "counts_by_severity": self.counts_by_severity(),
            "recommendations": list(self.recommendations),
            "diagnostics": {
                "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
                "skipped_analyzers": dict(self.skipped_analyzers),
                "config_digest": self.config_digest,
            },
        }


def sort_findings(findings: Iterable[Finding]) -> tuple[Finding, ...]:
    """Order findings most severe first, then by code, then by message.

    A stable total order matters for testability: two runs over the same input
    must produce byte-identical reports, or diffing two revisions of a design
    becomes useless.
    """
    return tuple(
        sorted(findings, key=lambda f: (-f.severity.rank, f.code, f.message, f.entity_ids))
    )


def summarise(findings: Sequence[Finding]) -> dict[str, int]:
    """Count findings per code."""
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.code] = counts.get(finding.code, 0) + 1
    return counts
