"""Analyzers: everything that measures manufacturability.

Importing this package registers every bundled analyzer with the default
:class:`~geometry_engine.analyzers.base.AnalyzerRegistry`.  The engine then asks
the registry for a dependency-ordered execution plan, so the order analyzers
appear here has no effect on the order they run in.

Adding an analyzer
------------------
Create a module, subclass :class:`~geometry_engine.analyzers.base.Analyzer`,
declare a ``name`` and any ``requires``, and decorate the class with
``@register_analyzer``.  Import it below.  Then add its thresholds to
``resources/default.yaml`` and, if it should affect the score, a penalty under
``score.penalties``.  No other file changes.

Execution order (resolved automatically from ``requires``)
----------------------------------------------------------
``validity`` gates everything that depends on containment, and
``manufacturing_score`` depends on every analyzer that can raise a penalised
finding, which is what forces it to run last.
"""

from __future__ import annotations

from .base import (
    AnalysisContext,
    Analyzer,
    AnalyzerRegistry,
    AnalyzerResult,
    describe_registry,
    register_analyzer,
    registry,
)
from .bounds import BoundsAnalyzer
from .connectivity import ConnectivityAnalyzer
from .cut_length import CutLengthAnalyzer
from .duplicate_paths import DuplicatePathAnalyzer
from .floating_islands import FloatingIslandAnalyzer
from .manufacturing_score import ManufacturingScoreAnalyzer, compute_score
from .open_paths import OpenPathAnalyzer
from .thin_features import MinGapAnalyzer, ThinFeatureAnalyzer
from .tiny_holes import TinyHoleAnalyzer
from .validity import ValidityAnalyzer

__all__ = [
    "AnalysisContext",
    "Analyzer",
    "AnalyzerRegistry",
    "AnalyzerResult",
    "BoundsAnalyzer",
    "ConnectivityAnalyzer",
    "CutLengthAnalyzer",
    "DuplicatePathAnalyzer",
    "FloatingIslandAnalyzer",
    "ManufacturingScoreAnalyzer",
    "MinGapAnalyzer",
    "OpenPathAnalyzer",
    "ThinFeatureAnalyzer",
    "TinyHoleAnalyzer",
    "ValidityAnalyzer",
    "compute_score",
    "describe_registry",
    "register_analyzer",
    "registry",
]
