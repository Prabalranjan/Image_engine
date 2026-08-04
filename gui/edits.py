"""Pure editing operations over a Document: delete a path, mirror a path or a
whole design.

Deliberately has no Qt import. `Document`/`Path` are immutable value types
(see `geometry_engine.geometry.shape`'s module docstring), so every operation
here is "take a document, return a new one" -- the same shape as the engine's
own future repair operations are meant to have. Keeping this Qt-free means it
tests like any other geometry_engine logic, with plain pytest, and MainWindow
only has to orchestrate (call one of these, then re-analyse and redraw).
"""

from __future__ import annotations

from geometry_engine.geometry.primitives import Point2, Transform
from geometry_engine.geometry.shape import Document

__all__ = ["delete_path", "mirror_document", "mirror_path"]


def delete_path(document: Document, path_id: str) -> Document:
    """Remove one path from a document."""
    return document.with_paths([path for path in document.paths if path.id != path_id])


def mirror_path(
    document: Document, path_id: str, *, vertical: bool, chord_tol: float
) -> Document:
    """Mirror one path in place, about its own bounding-box centre.

    A no-op (returns ``document`` unchanged) if ``path_id`` is not present --
    the caller may be racing a selection that was just cleared by an edit.
    """
    target = document.get(path_id)
    if target is None:
        return document

    transform = _mirror_transform(target.bbox(chord_tol).center, vertical=vertical)
    mirrored = target.transformed(transform)
    return document.with_paths(
        [mirrored if path.id == path_id else path for path in document.paths]
    )


def mirror_document(document: Document, *, vertical: bool, chord_tol: float) -> Document:
    """Mirror every path in a document about the design's own bounding-box centre."""
    if not document.paths:
        return document
    transform = _mirror_transform(document.bbox(chord_tol).center, vertical=vertical)
    return document.with_paths([path.transformed(transform) for path in document.paths])


def _mirror_transform(center: Point2, *, vertical: bool) -> Transform:
    return Transform.mirror_y(center.y) if vertical else Transform.mirror_x(center.x)
