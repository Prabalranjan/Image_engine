"""The internal representation: :class:`Path` and :class:`Document`.

This module is the contract that decouples everything else.  Parsers write it;
analyzers, and every future subsystem (repair, nesting, AI editing, export) read
it.  Nothing downstream of the parser layer is permitted to know whether the
input was SVG or DXF.

Three deliberate decisions
--------------------------

**1. No parent/child pointers on the primitive.**
An earlier draft of this design gave ``Shape`` mutable ``parent`` and
``children`` fields.  That conflates a *primitive* with *derived topology*:
containment is a computed relationship, not an intrinsic property of a curve.
Baking it in produces reference cycles (which break hashing, equality and JSON
serialisation), and guarantees stale state the moment a repair module moves a
vertex.  Containment lives in
:class:`~geometry_engine.geometry.topology.TopologyModel`, is derived on demand,
and is invalidated by the document's content hash.

**2. Immutability, with a content hash.**
Both :class:`Path` and :class:`Document` are frozen.  A repair operation returns
a *new* document rather than mutating one in place.  That costs a little memory
and buys three things that matter more: safe caching of every derived artefact,
trivially correct concurrency, and an undo history for free when the AI layer
starts proposing edits.

**3. Dual geometry representation.**
A path stores exact analytic ``segments`` *and* serves tolerance-parameterised
polylines from a small internal cache.  See
:mod:`geometry_engine.geometry.primitives` for why both are required.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..utils.hashing import canonical_polyline_key, content_digest
from ..utils.units import Unit, UnitResolution
from .bbox import BoundingBox
from .measurements import (
    centroid,
    close_ring,
    drop_consecutive_duplicates,
    polyline_length,
    signed_area,
)
from .primitives import Point2, Segment, Transform

__all__ = [
    "Document",
    "DocumentNote",
    "Path",
    "PathIntent",
    "PathOrigin",
]


class PathIntent(StrEnum):
    """What the fabricator is expected to do with a contour.

    Phase 1 treats everything as a cut, but the field exists now because
    retrofitting it later would mean touching every analyzer.  Layer-name and
    colour conventions (``ENGRAVE``, red = score line) are mapped here by the
    parsers, so downstream code never re-parses CAD conventions.
    """

    CUT = "cut"
    ENGRAVE = "engrave"
    SCORE = "score"
    GUIDE = "guide"          # construction geometry, not manufactured
    ANNOTATION = "annotation"  # text, dimensions, title block

    @property
    def is_manufactured(self) -> bool:
        """``True`` when the contour contributes to machine time."""
        return self in (PathIntent.CUT, PathIntent.ENGRAVE, PathIntent.SCORE)


@dataclass(frozen=True, slots=True)
class PathOrigin:
    """Provenance linking a path back to the entity it came from.

    Without this a report saying "path 417 is open" is unusable: the operator
    cannot find path 417 in their CAD program.  With it the report can say
    "DXF LWPOLYLINE handle 2F3 on layer OUTER".

    Attributes:
        format: ``"svg"`` or ``"dxf"``.
        entity_type: Native element/entity name, e.g. ``"path"``, ``"LWPOLYLINE"``.
        native_id: Native identifier — SVG ``id`` attribute or DXF handle.
        index: Ordinal position within the source file, always available as a
            fallback when the file supplies no identifier.
        subpath_index: Which subpath of a compound entity this came from (an SVG
            ``<path>`` with several ``M`` commands becomes several
            :class:`Path` objects).
    """

    format: str
    entity_type: str
    native_id: str | None = None
    index: int = 0
    subpath_index: int = 0

    def describe(self) -> str:
        """Short human-readable locator for the report."""
        parts = [self.format.upper(), self.entity_type]
        if self.native_id:
            parts.append(f"id={self.native_id}")
        else:
            parts.append(f"#{self.index}")
        if self.subpath_index:
            parts.append(f"sub={self.subpath_index}")
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class DocumentNote:
    """An observation recorded by a parser during import.

    Parsers cannot emit report findings directly — that would invert the
    dependency between the parser layer and the report layer.  Instead they
    record notes here, and the engine promotes them into findings.  This keeps
    "the file declared no units" and "a self-intersection was found" flowing
    through the same reporting channel while keeping the layers apart.
    """

    code: str
    severity: str
    message: str
    detail: str = ""
    entity_ids: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Path
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class Path:
    """A single continuous contour: the atom of the internal representation.

    ``eq=False`` is deliberate.  Python-level equality on a path would have to
    choose between identity and geometric equivalence, and geometric equivalence
    is tolerance-dependent — it is a *question the duplicate analyzer answers*,
    not a property of the type.  Paths therefore compare by identity, and
    :meth:`geometric_key` provides tolerance-aware equivalence explicitly.

    Attributes:
        id: Stable identifier, unique within its document.
        segments: Exact analytic geometry, in order, each starting where the
            previous ended.
        closed: Whether the contour returns to its start point.  Set by the
            parser (from an explicit close command) or by endpoint welding.
        layer: Source layer/group name; drives intent and lets an operator find
            the geometry again.
        intent: What the contour is for. See :class:`PathIntent`.
        origin: Provenance back to the source entity.
        attributes: Verbatim source attributes (colour, style, DXF XDATA), kept
            for future exporters and for AI modules that reason about styling.
    """

    id: str
    segments: tuple[Segment, ...]
    closed: bool = False
    layer: str = "0"
    intent: PathIntent = PathIntent.CUT
    origin: PathOrigin | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)

    #: Tolerance-keyed polyline cache.  Excluded from the (identity) hash and
    #: repr.  Mutating a dict on a frozen dataclass is legal: the *binding* is
    #: frozen, not the object it points at.
    _polyline_cache: dict[float, NDArray[np.float64]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError(f"Path {self.id!r} must contain at least one segment")

    # -- identity ---------------------------------------------------------- #
    def __hash__(self) -> int:
        return id(self)

    # -- exact geometry ---------------------------------------------------- #
    @property
    def start_point(self) -> Point2:
        """First point of the contour."""
        return self.segments[0].start

    @property
    def end_point(self) -> Point2:
        """Last point of the contour."""
        return self.segments[-1].end

    @cached_property
    def exact_length(self) -> float:
        """Sum of the analytic lengths of all segments, in millimetres.

        Preferred over the polyline length for cut-length reporting: flattening
        always *under*-estimates a convex curve, giving a systematic negative
        bias that grows with chord tolerance.
        """
        return float(sum(segment.length() for segment in self.segments))

    @property
    def segment_count(self) -> int:
        """Number of analytic segments."""
        return len(self.segments)

    @cached_property
    def gap(self) -> float:
        """Distance between the contour's endpoints, in millimetres.

        Zero for a closed path.  For an open path this is the single most useful
        repair signal: a gap of 0.001 mm is a rounding artefact, a gap of 40 mm
        is a genuinely open design.
        """
        return self.start_point.distance_to(self.end_point)

    # -- flattened geometry ------------------------------------------------ #
    def polyline(self, chord_tol: float) -> NDArray[np.float64]:
        """Flattened ``(N, 2)`` representation at the given chord tolerance.

        Results are memoised per tolerance.  In practice the engine uses exactly
        one tolerance per run, so this is a single cached array per path — but
        keying by tolerance keeps the method honest if a future analyzer wants a
        coarser approximation for a cheap first pass.

        For a closed path the returned array's first and last vertices are
        identical, matching the Shapely ring convention.

        Args:
            chord_tol: Maximum deviation of the polyline from the true curve.

        Returns:
            A read-only ``(N, 2)`` float64 array.  Callers must copy before
            mutating; the array is shared with the cache.
        """
        cached = self._polyline_cache.get(chord_tol)
        if cached is not None:
            return cached

        pieces: list[NDArray[np.float64]] = []
        for index, segment in enumerate(self.segments):
            points = segment.discretize(chord_tol)
            # Drop the joint vertex duplicated between consecutive segments.
            pieces.append(points if index == 0 else points[1:])

        combined = np.vstack(pieces) if pieces else np.zeros((0, 2), dtype=np.float64)
        combined = drop_consecutive_duplicates(combined, chord_tol * 0.5)
        if self.closed:
            combined = close_ring(combined, chord_tol * 0.5)

        combined.setflags(write=False)
        self._polyline_cache[chord_tol] = combined
        return combined

    def vertices(self, chord_tol: float) -> NDArray[np.float64]:
        """Alias for :meth:`polyline`, reading better at call sites about points."""
        return self.polyline(chord_tol)

    # -- derived measurements ---------------------------------------------- #
    def bbox(self, chord_tol: float) -> BoundingBox:
        """Axis-aligned bounds of the flattened contour."""
        return BoundingBox.from_points(self.polyline(chord_tol))

    def signed_area(self, chord_tol: float) -> float:
        """Signed area, in mm^2; ``0.0`` for open paths.

        The sign encodes winding direction: positive is anticlockwise, which by
        the engine's convention bounds material rather than a hole.
        """
        if not self.closed:
            return 0.0
        return signed_area(self.polyline(chord_tol))

    def area(self, chord_tol: float) -> float:
        """Unsigned enclosed area in mm^2; ``0.0`` for open paths."""
        return abs(self.signed_area(chord_tol))

    def perimeter(self, chord_tol: float) -> float:
        """Flattened contour length.

        Distinct from :attr:`exact_length`: this one is consistent with the
        polygon area computed from the same polyline, which matters for shape
        metrics like compactness where mixing the two produces nonsense.
        """
        return polyline_length(self.polyline(chord_tol))

    def centroid(self, chord_tol: float) -> Point2:
        """Area centroid for closed paths, vertex mean otherwise."""
        cx, cy = centroid(self.polyline(chord_tol))
        return Point2(cx, cy)

    # -- equivalence ------------------------------------------------------- #
    def geometric_key(self, chord_tol: float, grid: float) -> str:
        """Canonical key identifying this path's *shape*, ignoring direction.

        Two paths sharing a key are the same cut, even if one is traced
        backwards, starts at a different vertex, or differs by less than the
        quantisation grid.  See :mod:`geometry_engine.utils.hashing`.
        """
        return canonical_polyline_key(
            self.polyline(chord_tol), closed=self.closed, grid=grid
        )

    def descriptor(self) -> tuple[object, ...]:
        """Structural description used for the document content hash."""
        return (
            self.id,
            self.closed,
            self.layer,
            self.intent.value,
            tuple(segment.descriptor() for segment in self.segments),
        )

    # -- transformation ---------------------------------------------------- #
    def transformed(self, transform: Transform, *, new_id: str | None = None) -> Path:
        """Return a copy mapped through an affine transform.

        The polyline cache is deliberately not carried over: it belongs to the
        old coordinates.
        """
        return Path(
            id=new_id or self.id,
            segments=tuple(segment.transformed(transform) for segment in self.segments),
            closed=self.closed,
            layer=self.layer,
            intent=self.intent,
            origin=self.origin,
            attributes=dict(self.attributes),
        )

    def reversed(self) -> Path:
        """Return the same contour traced in the opposite direction.

        Used by the future repair layer to normalise winding so that outer
        boundaries run anticlockwise and holes run clockwise.
        """
        return Path(
            id=self.id,
            segments=tuple(segment.reversed() for segment in reversed(self.segments)),
            closed=self.closed,
            layer=self.layer,
            intent=self.intent,
            origin=self.origin,
            attributes=dict(self.attributes),
        )

    def with_closed(self, closed: bool) -> Path:
        """Return a copy with the closed flag changed."""
        return replace(self, closed=closed, _polyline_cache={})

    def describe(self) -> str:
        """Short locator combining id, layer and provenance, for the report."""
        origin = f" [{self.origin.describe()}]" if self.origin else ""
        return f"{self.id} (layer={self.layer}){origin}"

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        kind = "closed" if self.closed else "open"
        return f"Path({self.id!r}, {len(self.segments)} segments, {kind})"


# --------------------------------------------------------------------------- #
# Document
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Document:
    """An immutable collection of paths in the internal frame (mm, Y-up).

    A document is a *value*.  Two documents with the same geometry have the same
    :attr:`content_hash`, which is what lets the engine cache analysis results
    across the ``analyze -> repair -> re-analyze`` loop that Phase 2 will run.

    Attributes:
        paths: Every contour in the document, in source order.
        unit_resolution: How physical scale was established. Surfaced in the
            report so an operator can see whether units were declared or guessed.
        source_path: Original file location, for reporting only.
        notes: Observations recorded during parsing (assumed units, skipped
            entity types, applied welds).
        metadata: Free-form source metadata (SVG title, DXF header variables).
    """

    paths: tuple[Path, ...]
    unit_resolution: UnitResolution
    source_path: str | None = None
    notes: tuple[DocumentNote, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    # -- collection protocol ----------------------------------------------- #
    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[Path]:
        return iter(self.paths)

    def __bool__(self) -> bool:
        return bool(self.paths)

    # -- lookup ------------------------------------------------------------ #
    @cached_property
    def _by_id(self) -> dict[str, Path]:
        return {path.id: path for path in self.paths}

    def get(self, path_id: str) -> Path | None:
        """Look up a path by id, or ``None``."""
        return self._by_id.get(path_id)

    @property
    def closed_paths(self) -> tuple[Path, ...]:
        """Every closed contour."""
        return tuple(path for path in self.paths if path.closed)

    @property
    def open_paths(self) -> tuple[Path, ...]:
        """Every open contour."""
        return tuple(path for path in self.paths if not path.closed)

    @property
    def manufactured_paths(self) -> tuple[Path, ...]:
        """Contours that will actually be processed by the machine.

        Excludes construction and annotation geometry, which must not inflate
        cut length or trigger DFM warnings.
        """
        return tuple(path for path in self.paths if path.intent.is_manufactured)

    @cached_property
    def layers(self) -> tuple[str, ...]:
        """Sorted, de-duplicated list of layer names present."""
        return tuple(sorted({path.layer for path in self.paths}))

    # -- derived ----------------------------------------------------------- #
    def bbox(self, chord_tol: float) -> BoundingBox:
        """Bounds of the whole document at the given chord tolerance."""
        return BoundingBox.union_all(path.bbox(chord_tol) for path in self.paths)

    @cached_property
    def content_hash(self) -> str:
        """Stable digest of the document's geometry and unit resolution.

        Used as the cache key for derived analysis artefacts.  Two documents with
        identical geometry hash the same regardless of how they were produced,
        so re-analysing an unchanged document after a no-op repair is free.
        """
        return content_digest(
            [
                [path.descriptor() for path in self.paths],
                self.unit_resolution.source_unit.value,
                self.unit_resolution.scale_to_mm,
            ]
        )

    @property
    def units(self) -> Unit:
        """The internal unit. Always millimetres; present for explicitness."""
        return Unit.MILLIMETRE

    # -- construction ------------------------------------------------------ #
    def with_paths(self, paths: Sequence[Path]) -> Document:
        """Return a copy carrying different geometry, preserving metadata.

        This is the entry point every future repair operation will use: an
        operation consumes a document and returns a new one, never mutating.
        """
        return Document(
            paths=tuple(paths),
            unit_resolution=self.unit_resolution,
            source_path=self.source_path,
            notes=self.notes,
            metadata=dict(self.metadata),
        )

    def with_notes(self, notes: Sequence[DocumentNote]) -> Document:
        """Return a copy with additional parser/preprocessor notes appended."""
        return Document(
            paths=self.paths,
            unit_resolution=self.unit_resolution,
            source_path=self.source_path,
            notes=tuple(self.notes) + tuple(notes),
            metadata=dict(self.metadata),
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Document({len(self.paths)} paths, "
            f"{len(self.closed_paths)} closed, "
            f"units={self.unit_resolution.source_unit.value}->mm)"
        )
