"""Exception hierarchy for the geometry engine.

A single rooted hierarchy lets callers (CLI, future REST API, future AI agents)
catch ``GeometryEngineError`` and be certain the failure came from this package
rather than from a dependency leaking a ``ValueError``.
"""

from __future__ import annotations


class GeometryEngineError(Exception):
    """Base class for every error raised deliberately by the geometry engine."""


# --------------------------------------------------------------------------- #
# Input / parsing
# --------------------------------------------------------------------------- #
class ParserError(GeometryEngineError):
    """Base class for failures while reading an input file."""


class UnsupportedFormatError(ParserError):
    """No registered parser can handle the given file."""


class FileParseError(ParserError):
    """The file was recognised but could not be decoded."""


class UnitResolutionError(ParserError):
    """Real-world units could not be established for the document.

    Raised only in *strict* unit mode.  In permissive mode the engine falls back
    to the configured assumed unit and emits a ``UNITS_ASSUMED`` finding instead,
    because refusing to analyse a unitless SVG would make the tool unusable for
    the majority of real-world inputs.
    """


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
class GeometryError(GeometryEngineError):
    """Base class for geometric/numeric failures."""


class DegenerateGeometryError(GeometryError):
    """A construction was attempted on geometry with no meaningful extent."""


class InvalidTopologyError(GeometryError):
    """Topological invariants were violated (e.g. containment graph has a cycle)."""


# --------------------------------------------------------------------------- #
# Pipeline / configuration
# --------------------------------------------------------------------------- #
class ConfigurationError(GeometryEngineError):
    """The supplied configuration is malformed or internally inconsistent."""


class AnalyzerError(GeometryEngineError):
    """An analyzer failed while executing."""


class DependencyError(AnalyzerError):
    """An analyzer declared a dependency that is missing or forms a cycle."""
