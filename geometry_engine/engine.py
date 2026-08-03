"""The analysis pipeline.

Responsibilities
----------------
``GeometryEngine`` is the composition root.  It owns the sequence

    parse -> normalise -> build context -> run analyzers -> assemble report

and nothing else.  All the geometry lives in :mod:`geometry_engine.geometry`, all
the measurement in :mod:`geometry_engine.analyzers`, all the presentation in
:mod:`geometry_engine.report`.  Keeping the orchestrator thin is what makes the
Phase 2 repair loop straightforward to add: it becomes

    parse -> normalise -> [analyze -> repair]* -> analyze -> report

with the same context and the same registry, and no analyzer changes.

Dependency injection
--------------------
The parser registry and the analyzer registry are constructor arguments with
sensible defaults.  In production nobody passes them; in tests they let a case
run with exactly one analyzer and a stub parser, which is the difference between
a unit test and an integration test.

Normalisation before analysis
-----------------------------
Endpoint welding runs here, before any analyzer sees the document, for the
reasons set out in :mod:`geometry_engine.geometry.graph`.  It is the single step
that separates "this file has 4,213 open paths" from "this file has twelve
closed contours", and it is recorded in the report rather than being applied
silently.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path as FilePath
from typing import Any

from .analyzers.base import AnalysisContext, AnalyzerRegistry
from .analyzers.base import registry as default_analyzer_registry
from .analyzers.manufacturing_score import compute_score
from .config import EngineConfig, load_config
from .geometry.graph import weld_open_paths
from .geometry.shape import Document, DocumentNote
from .logging_setup import get_logger, log_duration
from .parser import registry as default_parser_registry
from .parser.base import ParserRegistry
from .report.report import (
    SCHEMA_VERSION,
    AnalysisReport,
    Finding,
    Severity,
    sort_findings,
)
from .utils.hashing import content_digest

__all__ = ["GeometryEngine", "analyze_file"]

_log = get_logger(__name__)

#: Package version, reported so a stored report can be traced to the code that
#: produced it.
ENGINE_VERSION = "0.1.0"


@dataclass
class GeometryEngine:
    """Runs the full analysis pipeline over a design file.

    Attributes:
        config: Effective configuration. Defaults to the packaged defaults.
        parsers: Registry used to resolve input formats.
        analyzers: Registry supplying the analyzers and their execution order.
    """

    config: EngineConfig = field(default_factory=load_config)
    # `default_factory` returning the shared registry, rather than `default`:
    # dataclasses reject a mutable default, and sharing the process-wide registry
    # is exactly what we want -- every engine instance sees parsers and analyzers
    # registered by plugins at import time.
    parsers: ParserRegistry = field(default_factory=lambda: default_parser_registry)
    analyzers: AnalyzerRegistry = field(default_factory=lambda: default_analyzer_registry)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def analyze(
        self,
        file_path: FilePath | str,
        *,
        only: Iterable[str] | None = None,
    ) -> AnalysisReport:
        """Analyse a design file end to end.

        Args:
            file_path: Path to an SVG or DXF file.
            only: Optional subset of analyzer names to run.  Dependencies are
                pulled in automatically.

        Returns:
            A complete :class:`~geometry_engine.report.report.AnalysisReport`.

        Raises:
            ParserError: If the file cannot be read or is unsupported.
            AnalyzerError: If an analyzer fails in a way that is not merely bad
                input geometry.
        """
        path = FilePath(file_path)
        document = self.parse(path)
        return self.analyze_document(document, only=only)

    def analyze_document(
        self,
        document: Document,
        *,
        only: Iterable[str] | None = None,
    ) -> AnalysisReport:
        """Analyse an already-parsed document.

        Separate from :meth:`analyze` so that a future repair loop — which holds
        a document in memory and re-analyses it after each edit — never has to
        round-trip through a file.
        """
        normalised, preprocessing_notes = self.normalise(document)
        context = self._build_context(normalised)
        timings, skipped = self._run_analyzers(context, only)

        findings = list(context.all_findings())
        findings.extend(
            _note_to_finding(note) for note in normalised.notes
        )
        findings.extend(_note_to_finding(note) for note in preprocessing_notes)

        ordered = sort_findings(findings)
        score = compute_score(ordered, self.config)

        return AnalysisReport(
            schema_version=SCHEMA_VERSION,
            engine_version=ENGINE_VERSION,
            source_file=normalised.source_path,
            source_format=_format_of(normalised),
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            units="mm",
            unit_resolution={
                "source_unit": normalised.unit_resolution.source_unit.value,
                "scale_to_mm": normalised.unit_resolution.scale_to_mm,
                "declared": normalised.unit_resolution.declared,
                "method": normalised.unit_resolution.method,
                "detail": normalised.unit_resolution.detail,
                "summary": normalised.unit_resolution.describe(),
            },
            metrics=self._collect_metrics(context, normalised),
            findings=ordered,
            score=score,
            timings_ms=timings,
            skipped_analyzers=skipped,
            config_digest=content_digest(self.config.to_mapping()),
        )

    # ------------------------------------------------------------------ #
    # Pipeline stages
    #
    # Public, not private: anything that draws, edits or exports a design has
    # to work on the same geometry the analyzers measured, and the only way to
    # obtain that is to run these two steps.  A consumer that skips
    # normalisation and renders the raw parse will contradict its own report —
    # four separate edges that welding chained into one closed rectangle still
    # look like four open contours.
    # ------------------------------------------------------------------ #
    def parse(self, path: FilePath) -> Document:
        """Read the file into the internal representation, without analysing it."""
        parser = self.parsers.for_path(path)
        _log.info("Parsing %s with %s", path.name, type(parser).__name__)
        with log_duration(_log, f"parse {path.name}", self.config.logging.timings):
            return parser.parse(path, self.config)

    def normalise(self, document: Document) -> tuple[Document, list[DocumentNote]]:
        """Apply pre-analysis normalisation: endpoint welding and auto-closing.

        Returns the normalised document plus notes describing what changed, so
        the report can report a repaired input rather than pretending the file
        arrived clean.

        Idempotent: normalising an already-normalised document changes nothing
        and returns no notes, so a caller that needs the geometry for its own
        purposes can run this without disturbing the report.
        """
        preprocessing = self.config.preprocessing
        if not preprocessing.weld_endpoints or not document.paths:
            return document, []

        tol = preprocessing.effective_weld_tolerance(self.config.tolerance)
        with log_duration(_log, "endpoint welding", self.config.logging.timings):
            result = weld_open_paths(
                document.paths,
                tol=tol,
                auto_close_gap=preprocessing.auto_close_gap,
            )

        if not result.changed:
            return document, []

        notes: list[DocumentNote] = []
        if result.merged_count:
            notes.append(
                DocumentNote(
                    code="WELD_APPLIED",
                    severity="info",
                    message=(
                        f"{result.merged_count} entities were chained into "
                        f"{result.chains_formed} continuous contour(s); "
                        f"{result.loops_closed} closed into loops"
                    ),
                    detail=(
                        f"Endpoints within {tol} mm were treated as coincident. "
                        "Without this step the file would report every fragment as a "
                        "separate open path."
                    ),
                )
            )
        if result.auto_closed:
            notes.append(
                DocumentNote(
                    code="AUTO_CLOSED",
                    severity="info",
                    message=f"{result.auto_closed} contour(s) were closed across a small gap",
                    detail=(
                        f"Gaps up to {preprocessing.auto_close_gap} mm were treated as "
                        "rounding artefacts. Set preprocessing.auto_close_gap to null "
                        "to disable."
                    ),
                )
            )
        if result.branch_points:
            notes.append(
                DocumentNote(
                    code="BRANCH_POINT",
                    severity="warning",
                    message=(
                        f"{len(result.branch_points)} junction(s) where three or more "
                        f"contours meet were left unwelded"
                    ),
                    detail=(
                        "Joining them would require guessing which pair the designer "
                        "intended to connect. Resolve the junctions in CAD if these "
                        "contours should be continuous."
                    ),
                )
            )

        _log.info(
            "Welding: %d merged, %d loops closed, %d auto-closed",
            result.merged_count,
            result.loops_closed,
            result.auto_closed,
        )
        return document.with_paths(result.paths), notes

    def _build_context(self, document: Document) -> AnalysisContext:
        """Create the shared analysis context, deciding on degraded mode."""
        degraded = len(document.paths) > self.config.performance.max_paths_full_analysis
        if degraded:
            _log.warning(
                "Degraded mode: %d paths exceeds performance.max_paths_full_analysis=%d",
                len(document.paths),
                self.config.performance.max_paths_full_analysis,
            )
        return AnalysisContext(document=document, config=self.config, degraded=degraded)

    def _run_analyzers(
        self,
        context: AnalysisContext,
        only: Iterable[str] | None,
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Execute analyzers in dependency order, recording timings and skips.

        A failing analyzer does not abort the run.  A report missing one section
        is far more useful to a fabricator than no report at all, so the failure
        is recorded as a finding and the pipeline continues.  Only a failure in
        the pipeline itself propagates.
        """
        plan = self.analyzers.resolve(only)
        skip_list = set(self.config.performance.degraded_mode_skip) if context.degraded else set()

        timings: dict[str, float] = {}
        skipped: dict[str, str] = {}

        for analyzer in plan:
            if analyzer.name in skip_list:
                skipped[analyzer.name] = (
                    f"skipped in degraded mode (>{self.config.performance.max_paths_full_analysis} paths)"
                )
                _log.info("Skipping %s in degraded mode", analyzer.name)
                continue

            started = time.perf_counter()
            try:
                result = analyzer.analyze(context)
            except Exception as exc:
                _log.exception("Analyzer %s failed", analyzer.name)
                skipped[analyzer.name] = f"failed: {exc}"
                context.record(
                    analyzer.name,
                    _failure_result(analyzer.name, exc),
                )
            else:
                context.record(analyzer.name, result)
            finally:
                timings[analyzer.name] = (time.perf_counter() - started) * 1000.0

        return timings, skipped

    def _collect_metrics(
        self, context: AnalysisContext, document: Document
    ) -> dict[str, Any]:
        """Merge analyzer metrics with document-level provenance."""
        metrics = context.all_metrics()
        metrics.update(
            {
                "document.content_hash": document.content_hash,
                "document.path_count": len(document.paths),
                "document.layers": list(document.layers),
                "document.degraded_mode": context.degraded,
                "tolerance.chord_mm": self.config.tolerance.chord,
                "tolerance.point_mm": self.config.tolerance.point,
            }
        )
        metrics.update(
            {f"source.{key}": value for key, value in document.metadata.items()}
        )
        return metrics


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _failure_result(name: str, exc: Exception) -> Any:
    """Wrap an analyzer crash as a reportable finding."""
    from .analyzers.base import AnalyzerResult

    return AnalyzerResult(
        findings=(
            Finding(
                code="ANALYZER_FAILED",
                severity=Severity.WARNING,
                message=f"Analyzer {name!r} failed and was skipped",
                detail=f"{type(exc).__name__}: {exc}",
                analyzer=name,
                recommendation=(
                    "This is an engine defect rather than a design problem. The rest "
                    "of the report is still valid."
                ),
            ),
        )
    )


def _note_to_finding(note: DocumentNote) -> Finding:
    """Promote a parser/preprocessor note into a report finding.

    Parsers cannot construct findings directly without inverting the dependency
    between the parser and report layers, so they emit neutral notes and the
    engine — which legitimately knows about both — performs the translation.
    """
    return Finding(
        code=note.code,
        severity=Severity.parse(note.severity),
        message=note.message,
        detail=note.detail,
        entity_ids=note.entity_ids,
        analyzer="parser",
    )


def _format_of(document: Document) -> str | None:
    """Infer the source format from the first path's provenance."""
    for path in document.paths:
        if path.origin is not None:
            return path.origin.format
    if document.source_path:
        return FilePath(document.source_path).suffix.lstrip(".").lower() or None
    return None


def analyze_file(
    file_path: FilePath | str,
    config: EngineConfig | None = None,
    *,
    only: Sequence[str] | None = None,
) -> AnalysisReport:
    """Convenience wrapper: analyse one file with default wiring.

    Args:
        file_path: Path to an SVG or DXF file.
        config: Optional configuration; the packaged defaults are used otherwise.
        only: Optional subset of analyzer names.

    Returns:
        The analysis report.
    """
    engine = GeometryEngine(config=config or load_config())
    return engine.analyze(file_path, only=only)
