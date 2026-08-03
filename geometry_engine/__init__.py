"""Geometry Engine — a manufacturability analysis kernel for laser-cut design.

This package answers one question about a design file: **can this be cut, and
what will go wrong?**  It reads SVG and DXF, normalises them into a single
format-independent representation, and produces a detailed, machine-readable
manufacturability report.

It deliberately does *not* modify geometry.  Phase 1 measures; repair, editing,
bridging, nesting and export are later phases that build on the same
representation.

Quick start
-----------
::

    from geometry_engine import analyze_file, render

    report = analyze_file("bracket.dxf")
    print(render(report, "text"))
    print(report.score.value, report.score.grade)

Or from a shell::

    analyze_design bracket.dxf
    analyze_design bracket.dxf --format json -o report.json

Architecture
------------
Layers, with dependencies pointing strictly downwards::

    cli / engine            composition root
        analyzers           measurement, one concern per analyzer
        report              output data model + formatters
    parser                  SVG/DXF -> internal representation
    geometry                format-independent primitives and derived topology
    utils                   units, tolerance policy, geometric hashing

No layer imports from one above it.  In particular, nothing above ``parser``
knows that SVG or DXF exist, which is what allows a new input format to be added
without touching any analyzer.

See ``README.md`` for the full rationale and extension guide.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Geometry Engine Team"
__license__ = "MIT"

from .config import EngineConfig, load_config
from .engine import GeometryEngine, analyze_file
from .exceptions import (
    AnalyzerError,
    ConfigurationError,
    GeometryEngineError,
    GeometryError,
    ParserError,
    UnitResolutionError,
    UnsupportedFormatError,
)
from .geometry.shape import Document, Path, PathIntent
from .report import AnalysisReport, Finding, Severity, render

__all__ = [
    "AnalysisReport",
    "AnalyzerError",
    "ConfigurationError",
    "Document",
    "EngineConfig",
    "Finding",
    "GeometryEngine",
    "GeometryEngineError",
    "GeometryError",
    "ParserError",
    "Path",
    "PathIntent",
    "Severity",
    "UnitResolutionError",
    "UnsupportedFormatError",
    "__version__",
    "analyze_file",
    "load_config",
    "render",
]
