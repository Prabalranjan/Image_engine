"""Analyzer contract, shared context and dependency-ordered registry.

Why a registry with declared dependencies, rather than a fixed sequence
----------------------------------------------------------------------
The obvious implementation is a function that calls nine analyzers in order.
It works, and it is the wrong shape for what this engine becomes.

Three near-term requirements break a hardcoded sequence:

* **Phase 2's repair loop** runs ``analyze -> fix -> re-analyze`` repeatedly. It
  needs to re-run a *subset* of checks after a targeted edit, not all of them.
* **AI modules** will add analyzers ("does this look like the customer's brand
  style?") that must not require editing the core.
* **Degraded mode** on very large inputs skips the expensive analyzers. With a
  fixed sequence that is an ``if`` statement in the middle of the pipeline; with
  a registry it is a filter.

So each analyzer declares what it needs, the registry topologically sorts them,
and the pipeline injects a shared :class:`AnalysisContext`.

Why the context is lazy and memoised
------------------------------------
Six of the nine analyzers need the containment forest; four need the material
region; three need a spatial index.  Computing those once and sharing them turns
the most expensive parts of the analysis from O(analyzers) into O(1).  Because a
:class:`~geometry_engine.geometry.shape.Document` is immutable and content-hashed,
caching them is trivially safe.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LinearRing, LineString, MultiPolygon, Polygon

from ..config import EngineConfig
from ..exceptions import DependencyError
from ..geometry.shape import Document, Path
from ..geometry.spatial import SpatialIndex
from ..geometry.thickness import simplify_for_buffering
from ..geometry.topology import TopologyModel, build_topology
from ..logging_setup import get_logger
from ..report.report import Finding, Severity

__all__ = [
    "AnalysisContext",
    "Analyzer",
    "AnalyzerRegistry",
    "AnalyzerResult",
]

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Shared context
# --------------------------------------------------------------------------- #
@dataclass
class AnalysisContext:
    """Everything an analyzer may read, plus memoised derived geometry.

    Analyzers receive this and nothing else.  They must treat it as read-only
    apart from :meth:`record`, which the pipeline uses to publish results for
    downstream analyzers.

    Attributes:
        document: The normalised, welded document under analysis.
        config: Effective engine configuration.
        degraded: ``True`` when the document exceeded the size at which the
            expensive analyzers are skipped.
    """

    document: Document
    config: EngineConfig
    degraded: bool = False
    _results: dict[str, AnalyzerResult] = field(default_factory=dict, repr=False)

    # -- convenience ------------------------------------------------------- #
    @property
    def chord_tol(self) -> float:
        """Flattening tolerance in use, in millimetres."""
        return self.config.tolerance.chord

    @property
    def point_tol(self) -> float:
        """Coincidence tolerance in use, in millimetres."""
        return self.config.tolerance.point

    @property
    def area_tol(self) -> float:
        """Numerically-zero area threshold, in square millimetres."""
        return self.config.tolerance.area

    @property
    def paths(self) -> tuple[Path, ...]:
        """Every path in the document, including guides and annotation."""
        return self.document.paths

    @cached_property
    def cut_paths(self) -> tuple[Path, ...]:
        """Paths that will actually be processed by the machine.

        Construction and annotation geometry is excluded here, once, so that no
        analyzer has to remember to exclude it — and so a stray dimension line
        cannot inflate cut length or raise a false thin-feature alarm.
        """
        return self.document.manufactured_paths

    # -- derived geometry (each computed at most once) --------------------- #
    @cached_property
    def polylines(self) -> dict[str, NDArray[np.float64]]:
        """Flattened vertices per path id, at the configured chord tolerance."""
        return {path.id: path.polyline(self.chord_tol) for path in self.paths}

    @cached_property
    def linestrings(self) -> dict[str, LineString]:
        """Shapely linestring per path, for distance and intersection queries."""
        result: dict[str, LineString] = {}
        for path in self.paths:
            points = self.polylines[path.id]
            if points.shape[0] >= 2:
                result[path.id] = LineString(points)
        return result

    @cached_property
    def line_index(self) -> SpatialIndex:
        """R-tree over every path's linestring, with a parallel id list."""
        return SpatialIndex.build([self.linestrings[i] for i in self.linestring_ids])

    @cached_property
    def linestring_ids(self) -> tuple[str, ...]:
        """Path ids in the same order as :attr:`line_index`."""
        return tuple(self.linestrings)

    @cached_property
    def topology(self) -> TopologyModel:
        """Containment forest over the document's closed contours."""
        return build_topology(
            self.document, chord_tol=self.chord_tol, area_tol=self.area_tol
        )

    @cached_property
    def material(self) -> MultiPolygon:
        """The solid region after subtracting holes, pre-simplified if huge."""
        raw = self.topology.material
        simplified, was_simplified = simplify_for_buffering(
            raw,
            vertex_threshold=self.config.performance.simplify_vertex_threshold,
            tolerance=self.config.tolerance.simplify,
        )
        self._material_simplified = was_simplified
        if isinstance(simplified, Polygon):
            return MultiPolygon([simplified])
        if isinstance(simplified, MultiPolygon):
            return simplified
        return raw

    @property
    def material_was_simplified(self) -> bool:
        """Whether :attr:`material` was pre-simplified for performance."""
        _ = self.material  # force evaluation so the flag is populated
        return getattr(self, "_material_simplified", False)

    @cached_property
    def rings(self) -> dict[str, LinearRing]:
        """Shapely ring per closed path, for containment and duplicate work."""
        result: dict[str, LinearRing] = {}
        for path in self.paths:
            if not path.closed:
                continue
            points = self.polylines[path.id]
            if points.shape[0] >= 4:
                try:
                    result[path.id] = LinearRing(points)
                except Exception:
                    continue
        return result

    # -- inter-analyzer results -------------------------------------------- #
    def record(self, name: str, result: AnalyzerResult) -> None:
        """Publish an analyzer's result for downstream analyzers to read."""
        self._results[name] = result

    def result(self, name: str) -> AnalyzerResult | None:
        """Read a previously recorded result, or ``None`` if it did not run."""
        return self._results.get(name)

    def all_findings(self) -> tuple[Finding, ...]:
        """Every finding recorded so far, in analyzer execution order."""
        return tuple(
            finding for result in self._results.values() for finding in result.findings
        )

    def all_metrics(self) -> dict[str, Any]:
        """Every metric recorded so far, merged into one flat mapping."""
        merged: dict[str, Any] = {}
        for result in self._results.values():
            merged.update(result.metrics)
        return merged


# --------------------------------------------------------------------------- #
# Analyzer contract
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AnalyzerResult:
    """What one analyzer produced.

    Keeping metrics and findings separate is deliberate.  Metrics are *always*
    reported (a design with no problems still has a cut length); findings appear
    only when something is wrong.  Conflating them would either bury measurements
    among warnings or turn every measurement into a pseudo-warning.
    """

    metrics: Mapping[str, Any] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()

    @classmethod
    def empty(cls) -> AnalyzerResult:
        """A result carrying nothing."""
        return cls()


class Analyzer(ABC):
    """Measures one aspect of manufacturability.

    Implementations must be **pure with respect to the document**: given the same
    document and configuration they must produce the same result, with no
    mutation of the context beyond what the pipeline does.  That is what makes
    caching, parallel execution and the Phase 2 repair loop safe.
    """

    #: Unique identifier, also the key used in configuration and skip lists.
    name: ClassVar[str] = ""

    #: Names of analyzers whose results this one reads. The registry uses these
    #: to order execution and to detect cycles.
    requires: ClassVar[tuple[str, ...]] = ()

    #: One-line description shown by ``analyze_design --list-analyzers``.
    description: ClassVar[str] = ""

    #: Whether this analyzer is expensive enough to skip in degraded mode.
    expensive: ClassVar[bool] = False

    @abstractmethod
    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        """Run the analysis.

        Args:
            context: Shared, memoised view of the document.

        Returns:
            Metrics and findings.  Must not raise for merely *bad* geometry —
            reporting that geometry is bad is the entire job.  Raise only when
            the analyzer genuinely cannot run.
        """

    # -- helpers for implementations --------------------------------------- #
    def finding(
        self,
        code: str,
        severity: Severity,
        message: str,
        **kwargs: Any,
    ) -> Finding:
        """Build a finding pre-tagged with this analyzer's name."""
        return Finding(
            code=code, severity=severity, message=message, analyzer=self.name, **kwargs
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r})"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass
class AnalyzerRegistry:
    """Holds analyzers and resolves their execution order.

    An explicit object rather than module globals, so tests can build a registry
    containing exactly two analyzers and assert on ordering without touching
    process-wide state.
    """

    _analyzers: dict[str, Analyzer] = field(default_factory=dict)

    def register(self, analyzer: Analyzer) -> Analyzer:
        """Add an analyzer, replacing any existing one with the same name."""
        if not analyzer.name:
            raise DependencyError(f"{type(analyzer).__name__} has no name")
        self._analyzers[analyzer.name] = analyzer
        return analyzer

    def get(self, name: str) -> Analyzer | None:
        """Look up an analyzer by name."""
        return self._analyzers.get(name)

    def names(self) -> tuple[str, ...]:
        """Registered analyzer names, sorted."""
        return tuple(sorted(self._analyzers))

    def all(self) -> tuple[Analyzer, ...]:
        """Every registered analyzer, in dependency order."""
        return self.resolve()

    def __len__(self) -> int:
        return len(self._analyzers)

    def __contains__(self, name: object) -> bool:
        return name in self._analyzers

    def resolve(self, selected: Iterable[str] | None = None) -> tuple[Analyzer, ...]:
        """Return analyzers in an order satisfying every declared dependency.

        Args:
            selected: Optional subset of names to run.  Dependencies of the
                selection are pulled in automatically, because running an
                analyzer without what it reads would silently produce wrong
                numbers rather than an error.

        Returns:
            Analyzers in a valid execution order.

        Raises:
            DependencyError: If a dependency is unregistered, or the dependency
                graph contains a cycle.

        Notes:
            Implements Kahn's algorithm with a deterministic tie-break on name.
            Determinism matters: two runs over the same design must produce
            identical reports, and analyzer order can influence which of two
            equally-valid entity ids ends up cited in a finding.
        """
        wanted = self._closure(selected)

        in_degree = {name: 0 for name in wanted}
        dependents: dict[str, list[str]] = {name: [] for name in wanted}
        for name in wanted:
            for dependency in self._analyzers[name].requires:
                if dependency in wanted:
                    in_degree[name] += 1
                    dependents[dependency].append(name)

        ready = sorted(name for name, degree in in_degree.items() if degree == 0)
        ordered: list[str] = []

        while ready:
            name = ready.pop(0)
            ordered.append(name)
            for dependent in sorted(dependents[name]):
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    ready.append(dependent)
            ready.sort()

        if len(ordered) != len(wanted):
            unresolved = sorted(set(wanted) - set(ordered))
            raise DependencyError(
                f"Analyzer dependency cycle involving: {', '.join(unresolved)}"
            )

        return tuple(self._analyzers[name] for name in ordered)

    def _closure(self, selected: Iterable[str] | None) -> set[str]:
        """Expand a selection to include every transitive dependency."""
        if selected is None:
            return set(self._analyzers)

        wanted: set[str] = set()
        pending = list(selected)
        while pending:
            name = pending.pop()
            if name in wanted:
                continue
            analyzer = self._analyzers.get(name)
            if analyzer is None:
                raise DependencyError(
                    f"Unknown analyzer {name!r}. Registered: {', '.join(self.names())}"
                )
            wanted.add(name)
            pending.extend(analyzer.requires)
        return wanted


#: Process-wide default registry, populated by :mod:`geometry_engine.analyzers`.
registry = AnalyzerRegistry()


def register_analyzer(analyzer_class: type[Analyzer]) -> type[Analyzer]:
    """Class decorator adding an analyzer to the default registry."""
    registry.register(analyzer_class())
    return analyzer_class


def describe_registry(target: AnalyzerRegistry | None = None) -> Sequence[tuple[str, str]]:
    """``(name, description)`` pairs for CLI listing."""
    source = target or registry
    return [(analyzer.name, analyzer.description) for analyzer in source.resolve()]
