"""Parser contract and format registry.

The parser layer is the *only* place in the engine allowed to know that SVG and
DXF exist.  Its single responsibility is to turn a file into a
:class:`~geometry_engine.geometry.shape.Document` expressed in the internal frame
(millimetres, Y-up), recording how it resolved units and what it had to skip.

Adding a format
---------------
Implement :class:`DocumentParser`, then register it::

    @register_parser
    class AiReader(DocumentParser):
        format_name = "ai"
        extensions = (".ai",)
        ...

No other module changes.  The CLI, the engine and every analyzer discover the
new format through the registry.  This is the Open/Closed principle applied at
the point where it actually pays: input formats are the axis along which this
system is most likely to grow.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path as FilePath
from typing import ClassVar

from ..config import EngineConfig
from ..exceptions import UnsupportedFormatError
from ..geometry.shape import Document, DocumentNote, Path

__all__ = [
    "DocumentParser",
    "ParserRegistry",
    "PathIdAllocator",
    "get_parser_for",
    "register_parser",
    "registry",
    "supported_extensions",
]


class DocumentParser(ABC):
    """Converts one input format into the internal representation.

    Implementations must be stateless with respect to files: a single parser
    instance may be reused for many documents, and must never leak state between
    them.  Per-document state belongs in local variables or a private helper
    object created inside :meth:`parse`.
    """

    #: Short lowercase identifier, e.g. ``"svg"``. Appears in path provenance.
    format_name: ClassVar[str] = ""

    #: File extensions this parser claims, lowercase and dot-prefixed.
    extensions: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def parse(self, file_path: FilePath, config: EngineConfig) -> Document:
        """Read a file and return a normalised document.

        Args:
            file_path: Path to an existing file.
            config: Effective engine configuration.  Parsers consult
                ``config.units`` and ``config.tolerance`` only; they must not
                apply manufacturing thresholds, which belong to analyzers.

        Returns:
            A document in millimetres with Y increasing upwards.

        Raises:
            FileParseError: If the file cannot be decoded.
            UnitResolutionError: In strict unit mode, when scale is unknowable.
        """

    def can_parse(self, file_path: FilePath) -> bool:
        """Whether this parser claims the given file, by extension.

        Overridable by parsers that need content sniffing — for example to tell
        a DXF from a DWG when both arrive with the wrong extension.
        """
        return file_path.suffix.lower() in self.extensions

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(format={self.format_name!r})"


@dataclass
class ParserRegistry:
    """Maps files to parsers.

    An explicit registry object (rather than module-level globals) so tests can
    build an isolated registry, and so a future plugin loader can populate a
    separate one per tenant without global mutation.
    """

    _parsers: list[DocumentParser] = field(default_factory=list)

    def register(self, parser: DocumentParser) -> DocumentParser:
        """Add a parser. Later registrations take precedence on conflict."""
        self._parsers.insert(0, parser)
        return parser

    def for_path(self, file_path: FilePath) -> DocumentParser:
        """Return the parser claiming ``file_path``.

        Raises:
            UnsupportedFormatError: When no registered parser claims the file.
        """
        for parser in self._parsers:
            if parser.can_parse(file_path):
                return parser
        raise UnsupportedFormatError(
            f"No parser for {file_path.name!r}. "
            f"Supported extensions: {', '.join(sorted(self.extensions()))}"
        )

    def extensions(self) -> set[str]:
        """Every extension any registered parser claims."""
        return {ext for parser in self._parsers for ext in parser.extensions}

    def formats(self) -> tuple[str, ...]:
        """Names of registered formats, de-duplicated and sorted."""
        return tuple(sorted({parser.format_name for parser in self._parsers}))

    def __len__(self) -> int:
        return len(self._parsers)


#: Process-wide default registry, populated by :mod:`geometry_engine.parser`.
registry = ParserRegistry()


def register_parser(parser_class: type[DocumentParser]) -> type[DocumentParser]:
    """Class decorator adding a parser to the default registry."""
    registry.register(parser_class())
    return parser_class


def get_parser_for(file_path: FilePath) -> DocumentParser:
    """Look up a parser in the default registry."""
    return registry.for_path(file_path)


def supported_extensions() -> tuple[str, ...]:
    """Sorted extensions supported by the default registry."""
    return tuple(sorted(registry.extensions()))


# --------------------------------------------------------------------------- #
# Shared helpers for parser implementations
# --------------------------------------------------------------------------- #
@dataclass
class PathIdAllocator:
    """Issues unique, stable, human-readable path identifiers.

    Identifiers matter more than they look: they are how a report tells an
    operator *which* contour is broken, and how a future AI editing module
    addresses geometry it wants to change.  They are therefore derived from the
    source entity where possible, with a numeric fallback, and de-duplicated so
    two SVG elements sharing an ``id`` cannot collide.
    """

    prefix: str = "p"
    _counter: int = 0
    _used: set[str] = field(default_factory=set)

    @property
    def count(self) -> int:
        """How many identifiers have been issued; usable as a source ordinal."""
        return self._counter

    def allocate(self, native_id: str | None = None, subpath: int = 0) -> str:
        """Return a fresh identifier, preferring ``native_id`` when usable."""
        self._counter += 1
        base = _sanitise(native_id) if native_id else f"{self.prefix}{self._counter}"
        candidate = base if subpath == 0 else f"{base}.{subpath}"

        if candidate not in self._used:
            self._used.add(candidate)
            return candidate

        suffix = 2
        while f"{candidate}~{suffix}" in self._used:
            suffix += 1
        unique = f"{candidate}~{suffix}"
        self._used.add(unique)
        return unique


def _sanitise(value: str) -> str:
    """Reduce an arbitrary source id to a safe, compact identifier."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value.strip())
    return cleaned[:64] or "unnamed"


@dataclass
class ParseAccumulator:
    """Collects paths and notes while a parser walks a file.

    Exists so parsers do not each reinvent "count how many TEXT entities I
    skipped and emit one summary note instead of four hundred".  Reports that
    list four hundred identical warnings are reports nobody reads.
    """

    paths: list[Path] = field(default_factory=list)
    notes: list[DocumentNote] = field(default_factory=list)
    _skipped: dict[str, int] = field(default_factory=dict)

    def add(self, path: Path) -> None:
        """Record a successfully converted contour."""
        self.paths.append(path)

    def extend(self, paths: Iterable[Path]) -> None:
        """Record several contours."""
        self.paths.extend(paths)

    def note(self, code: str, severity: str, message: str, detail: str = "") -> None:
        """Record a parser observation."""
        self.notes.append(
            DocumentNote(code=code, severity=severity, message=message, detail=detail)
        )

    def skip(self, entity_type: str) -> None:
        """Record that one entity of a given type was not converted."""
        self._skipped[entity_type] = self._skipped.get(entity_type, 0) + 1

    def finalise_skips(self) -> None:
        """Emit a single aggregated note describing everything skipped."""
        if not self._skipped:
            return
        summary = ", ".join(
            f"{count}x {name}" for name, count in sorted(self._skipped.items())
        )
        self.notes.append(
            DocumentNote(
                code="UNSUPPORTED_ENTITY",
                severity="warning",
                message=f"{sum(self._skipped.values())} entity/entities were not imported",
                detail=(
                    f"Skipped: {summary}. These carry no cuttable outline in this "
                    f"release (text must be converted to outlines before analysis)."
                ),
            )
        )

    def as_notes(self) -> Sequence[DocumentNote]:
        """All notes, including the aggregated skip summary."""
        self.finalise_skips()
        return self.notes
