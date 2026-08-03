"""Deterministic manufacturing score.

This is **not** machine learning, and it is deliberately not clever.  It is a
transparent, reproducible, fully auditable rule engine, for three reasons:

1. **A fabricator has to act on it.**  "72/100" is useless; "-24 because of three
   thin webs, -8 for duplicate contours" tells them what to fix and in what
   order.  Every deduction is itemised in the report.
2. **It must not drift.**  The same file must score the same today and next year,
   or the number cannot appear on a quote or a customer-facing acceptance gate.
3. **It has to be tunable per shop, not per release.**  All penalties, caps and
   severity weights live in configuration.  Moving from 2 mm mild steel to 6 mm
   stainless changes the *thresholds* and therefore the score, without touching a
   line of code.

The formula
-----------
::

    score = start - sum over codes of min(cap, per_item * severity_weight * count)

Two design decisions inside that line are worth stating.

**Penalties saturate.**  Without the per-code cap, a traced design with 400 tiny
holes would score -1100, which carries no more information than 0 and makes every
bad design look identical.  With caps, a design with one thin web and a hundred
duplicates is distinguishable from one with ten thin webs and no duplicates,
which is the comparison that actually matters.

**Severity is a multiplier, not a separate axis.**  The same code can be raised at
different severities depending on how badly it fails — a hole narrower than the
kerf is an ``error``, one merely below the shop minimum is a ``warning`` — and
the score follows automatically without a second table.

Untracked codes score zero and are listed in the report, so adding an analyzer
never silently changes existing scores; it appears as an explicit gap until the
shop chooses a penalty for it.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..logging_setup import get_logger
from ..report.report import ScoreDeduction, ScoreResult, Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

__all__ = ["ManufacturingScoreAnalyzer", "compute_score"]

_log = get_logger(__name__)


@register_analyzer
class ManufacturingScoreAnalyzer(Analyzer):
    """Turns the accumulated findings into an auditable 0-100 score.

    Declares a dependency on every analyzer that can raise a penalised finding.
    Those dependencies are what guarantee the registry schedules this last —
    scoring a partial finding list would silently produce an inflated number.
    """

    name = "manufacturing_score"
    requires = (
        "bounds",
        "validity",
        "open_paths",
        "connectivity",
        "floating_islands",
        "duplicate_paths",
        "tiny_holes",
        "thin_features",
        "min_gap",
        "cut_length",
    )
    description = "Deterministic 0-100 manufacturability score with itemised deductions"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Score the design from every finding recorded so far."""
        score = compute_score(context.all_findings(), context.config)

        metrics: dict[str, Any] = {
            "score.value": round(score.value, 1),
            "score.grade": score.grade,
            "score.total_deduction": round(score.total_deduction, 2),
            "score.deduction_count": len(score.deductions),
        }

        findings = []
        if score.untracked_codes:
            findings.append(
                self.finding(
                    code="UNSCORED_FINDINGS",
                    severity=Severity.INFO,
                    message=(
                        f"{len(score.untracked_codes)} finding type(s) have no "
                        f"configured penalty"
                    ),
                    detail=(
                        "These did not affect the score: "
                        + ", ".join(score.untracked_codes)
                        + ". Add them under score.penalties to include them."
                    ),
                )
            )

        return AnalyzerResult(metrics=metrics, findings=tuple(findings))


def compute_score(findings: tuple[Any, ...], config: Any) -> ScoreResult:
    """Apply the configured penalty table to a set of findings.

    Args:
        findings: Every finding produced by the analysis.
        config: The effective :class:`~geometry_engine.config.EngineConfig`.

    Returns:
        A :class:`~geometry_engine.report.report.ScoreResult` carrying the value,
        the grade band and the itemised derivation.

    Notes:
        Findings are grouped by ``(code, severity)`` so that the same code raised
        at two severities contributes two separately-weighted amounts, and the
        per-code cap is then applied across both — otherwise a code could exceed
        its own cap by being split across severities.
    """
    score_config = config.score
    grouped: dict[tuple[str, Severity], int] = defaultdict(int)
    for finding in findings:
        grouped[(finding.code, finding.severity)] += 1

    raw_by_code: dict[str, float] = defaultdict(float)
    parts_by_code: dict[str, list[tuple[Severity, int, float, float]]] = defaultdict(list)
    untracked: set[str] = set()

    for (code, severity), count in grouped.items():
        rule = score_config.rule_for(code)
        if rule is None:
            untracked.add(code)
            continue
        weight = score_config.weight_for(severity.value)
        raw = rule.per_item * weight * count
        raw_by_code[code] += raw
        parts_by_code[code].append((severity, count, weight, raw))

    deductions: list[ScoreDeduction] = []
    total_penalty = 0.0

    for code in sorted(raw_by_code):
        rule = score_config.rule_for(code)
        assert rule is not None  # guaranteed: the code was only added when found
        raw = raw_by_code[code]
        applied = min(raw, rule.cap) if rule.cap > 0.0 else raw
        total_penalty += applied

        parts = parts_by_code[code]
        count = sum(part[1] for part in parts)
        # Report the dominant severity's weight, which is the one an operator
        # will recognise from the findings list.
        dominant = max(parts, key=lambda part: part[3])
        deductions.append(
            ScoreDeduction(
                code=code,
                count=count,
                per_item=rule.per_item,
                severity_weight=dominant[2],
                raw_penalty=round(raw, 3),
                applied_penalty=round(applied, 3),
                capped=applied < raw,
            )
        )

    value = max(score_config.floor, score_config.start - total_penalty)

    # Apply the severity ceiling. A design containing a fatal defect must not be
    # able to score its way back into the top band just because everything else
    # about it is clean: one floating island ruins the part regardless.
    ceiling, reason = _severity_ceiling(grouped, score_config)
    if ceiling is not None and value > ceiling:
        _log.debug("Score capped from %.1f to %.1f: %s", value, ceiling, reason)
        value = max(score_config.floor, ceiling)

    _log.debug(
        "Score %.1f after %.2f penalty across %d codes", value, total_penalty, len(deductions)
    )

    return ScoreResult(
        value=value,
        grade=score_config.band_for(value),
        start=score_config.start,
        deductions=tuple(sorted(deductions, key=lambda d: -d.applied_penalty)),
        untracked_codes=tuple(sorted(untracked)),
        ceiling=ceiling,
        ceiling_reason=reason,
    )


def _severity_ceiling(
    grouped: dict[tuple[str, Severity], int], score_config: Any
) -> tuple[float | None, str]:
    """Lowest configured ceiling implied by the severities actually present.

    Args:
        grouped: Finding counts keyed by ``(code, severity)``.
        score_config: The ``score`` configuration block.

    Returns:
        ``(ceiling, reason)``, with ``ceiling`` ``None`` when nothing caps the
        score.  The reason is surfaced in the report so a capped score never
        looks arbitrary.
    """
    present = {severity for _, severity in grouped}
    best: float | None = None
    worst_severity: Severity | None = None

    for severity in present:
        limit = score_config.ceiling_for(severity.value)
        if limit >= 100.0:
            continue
        if best is None or limit < best:
            best = limit
            worst_severity = severity

    if best is None or worst_severity is None:
        return None, ""

    count = sum(count for (_, sev), count in grouped.items() if sev is worst_severity)
    return best, (
        f"capped at {best:g} because the design has {count} "
        f"{worst_severity.value}-level finding(s)"
    )
