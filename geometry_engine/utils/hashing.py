"""Canonical geometric hashing.

Duplicate-geometry detection is the analyzer most likely to become a performance
cliff: a traced bitmap can yield 50,000 entities, and naive pairwise comparison
is 1.25 billion tests.  This module reduces the problem to O(n) bucketing by
producing a *canonical key* per path — a string that is identical for two paths
which are the same geometry, and (almost always) different otherwise.

Four notions of "the same geometry" must collapse to one key:

1. **Exact**       — identical vertex list.
2. **Reversed**    — the same contour traced clockwise instead of anticlockwise.
3. **Rotated start** — the same closed loop starting at a different vertex.
4. **Within tolerance** — vertices differing by less than the point tolerance.

Cases 1-3 are handled exactly, by canonicalisation.  Case 4 is handled
*approximately*, by quantising onto a lattice before hashing; the residual
misses (two paths straddling a lattice boundary) are caught by the optional
Hausdorff refinement pass in the duplicates analyzer.

A hash collision here would report a false duplicate, so the digest is 128-bit
BLAKE2b rather than Python's salted, 64-bit-truncated :func:`hash`.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

from .tolerance import quantise

__all__ = ["canonical_polyline_key", "content_digest", "quantised_point_key"]

_DIGEST_BYTES = 16


def _digest(payload: bytes) -> str:
    """Stable 128-bit hex digest. Deliberately not :func:`hash` (salted per run)."""
    return hashlib.blake2b(payload, digest_size=_DIGEST_BYTES).hexdigest()


def quantised_point_key(point: tuple[float, float], grid: float) -> tuple[int, int]:
    """Lattice cell of a single point, for endpoint bucketing."""
    cell = quantise(np.asarray(point, dtype=np.float64), grid)
    return int(cell[0]), int(cell[1])


def canonical_polyline_key(
    vertices: NDArray[np.float64],
    *,
    closed: bool,
    grid: float,
) -> str:
    """Compute an orientation- and start-invariant key for a polyline.

    Args:
        vertices: ``(N, 2)`` array of coordinates in mm.  For a closed path the
            duplicated final vertex may be present or absent; both give the same
            key.
        closed: Whether the polyline forms a loop.  Closed paths additionally
            get start-vertex invariance; open paths only get endpoint-direction
            invariance (an open path traced backwards is still the same cut).
        grid: Quantisation cell size in mm, normally
            ``config.analysis.duplicates.quantisation``.

    Returns:
        A 32-character hex digest.

    Notes:
        Canonicalisation strategy:

        * Quantise to an integer lattice — makes near-identical geometry equal.
        * Drop the wrap-around duplicate vertex on closed paths.
        * For closed paths, rotate so the lexicographically smallest vertex
          comes first (start invariance), then pick the lexicographically
          smaller of the forward and reversed sequences (direction invariance).
        * For open paths, pick the lexicographically smaller of the forward and
          reversed sequences only.

        The rotation step is O(N) using ``argmin`` on a structured view rather
        than the O(N^2) "compare all rotations" approach.
    """
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"vertices must have shape (N, 2), got {points.shape}")
    if points.shape[0] == 0:
        return _digest(b"empty")

    lattice = quantise(points, grid)

    if closed and lattice.shape[0] > 1 and np.array_equal(lattice[0], lattice[-1]):
        lattice = lattice[:-1]

    # Remove consecutive duplicates introduced by quantisation, otherwise the
    # same contour sampled at two chord tolerances yields different keys.
    if lattice.shape[0] > 1:
        keep = np.ones(lattice.shape[0], dtype=bool)
        keep[1:] = np.any(lattice[1:] != lattice[:-1], axis=1)
        lattice = lattice[keep]
        if closed and lattice.shape[0] > 1 and np.array_equal(lattice[0], lattice[-1]):
            lattice = lattice[:-1]

    if lattice.shape[0] == 0:
        return _digest(b"degenerate")

    if closed:
        start = _lexicographic_argmin(lattice)
        lattice = np.roll(lattice, -start, axis=0)
        forward = lattice
        # Reverse a cycle about its first element so the loop still starts at
        # the same canonical vertex when traced the other way.
        backward = np.roll(lattice[::-1], 1, axis=0)
    else:
        forward = lattice
        backward = lattice[::-1]

    chosen = forward if _is_lexicographically_le(forward, backward) else backward
    prefix = b"C" if closed else b"O"
    return _digest(prefix + np.ascontiguousarray(chosen, dtype=np.int64).tobytes())


def _lexicographic_argmin(lattice: NDArray[np.int64]) -> int:
    """Index of the lexicographically smallest ``(x, y)`` row.

    ``np.lexsort`` sorts by the *last* key first, so y is passed before x.
    """
    order = np.lexsort((lattice[:, 1], lattice[:, 0]))
    return int(order[0])


def _is_lexicographically_le(a: NDArray[np.int64], b: NDArray[np.int64]) -> bool:
    """``True`` when flattened ``a`` sorts at or before flattened ``b``."""
    flat_a = a.reshape(-1)
    flat_b = b.reshape(-1)
    if flat_a.shape != flat_b.shape:  # pragma: no cover - same source, same length
        return flat_a.shape[0] <= flat_b.shape[0]
    diff = np.flatnonzero(flat_a != flat_b)
    if diff.size == 0:
        return True
    first = int(diff[0])
    return bool(flat_a[first] < flat_b[first])


def content_digest(chunks: object) -> str:
    """Hash arbitrary nested content into a stable identifier.

    Used for the document content hash that keys the analysis cache, enabling the
    future repair loop (``analyze -> fix -> re-analyze``) to skip unchanged work.

    Args:
        chunks: Any combination of ``bytes``, ``str``, numbers, numpy arrays and
            nested sequences/mappings thereof.

    Returns:
        A 32-character hex digest that is stable across processes and runs.
    """
    hasher = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    _feed(hasher, chunks)
    return hasher.hexdigest()


def _feed(hasher: hashlib._Hash, value: object) -> None:
    """Recursively absorb ``value`` into ``hasher`` with type-tagged framing.

    Type tags prevent structural collisions: without them ``["ab"]`` and
    ``["a", "b"]`` would hash identically.
    """
    if isinstance(value, bytes):
        hasher.update(b"b")
        hasher.update(len(value).to_bytes(8, "little"))
        hasher.update(value)
    elif isinstance(value, str):
        _feed(hasher, value.encode("utf-8"))
    elif isinstance(value, np.ndarray):
        hasher.update(b"a")
        hasher.update(str(value.dtype).encode())
        hasher.update(str(value.shape).encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, bool):
        hasher.update(b"t" if value else b"f")
    elif isinstance(value, (int, float)):
        hasher.update(b"n")
        hasher.update(repr(float(value)).encode())
    elif value is None:
        hasher.update(b"z")
    elif isinstance(value, dict):
        hasher.update(b"d")
        for key in sorted(value, key=repr):
            _feed(hasher, repr(key))
            _feed(hasher, value[key])
    elif isinstance(value, (list, tuple)):
        hasher.update(b"l")
        hasher.update(len(value).to_bytes(8, "little"))
        for item in value:
            _feed(hasher, item)
    else:
        _feed(hasher, repr(value))
