"""Pure editing operations over a Document: delete a path, mirror a path or a
whole design, and edit path nodes/vertices.

Deliberately has no Qt import. `Document`/`Path` are immutable value types
(see `geometry_engine.geometry.shape`'s module docstring), so every operation
here is "take a document, return a new one" -- the same shape as the engine's
own future repair operations are meant to have. Keeping this Qt-free means it
tests like any other geometry_engine logic, with plain pytest, and MainWindow
only has to orchestrate (call one of these, then re-analyse and redraw).
"""

from __future__ import annotations

import math
from dataclasses import replace

from geometry_engine.geometry.primitives import (
    Arc,
    CubicBezier,
    Line,
    Point2,
    QuadraticBezier,
    Segment,
    Transform,
)
from geometry_engine.geometry.shape import Document, Path

__all__ = [
    "delete_node_from_path",
    "delete_path",
    "erase_segment",
    "insert_node_into_path",
    "mirror_document",
    "mirror_path",
    "move_path_node",
]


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


def update_segment_start(segment: Segment, new_start: Point2) -> Segment:
    """Return a new Segment with its start point set to new_start."""
    if isinstance(segment, Line):
        return Line(new_start, segment.p1)
    elif isinstance(segment, QuadraticBezier):
        return QuadraticBezier(new_start, segment.p1, segment.p2)
    elif isinstance(segment, CubicBezier):
        return CubicBezier(new_start, segment.p1, segment.p2, segment.p3)
    elif isinstance(segment, Arc):
        cos_r, sin_r = math.cos(segment.rotation), math.sin(segment.rotation)
        dx = new_start.x - segment.center.x
        dy = new_start.y - segment.center.y
        local_x = cos_r * dx + sin_r * dy
        local_y = -sin_r * dx + cos_r * dy
        new_start_angle = math.atan2(local_y / segment.ry, local_x / segment.rx)
        old_end_angle = segment.start_angle + segment.sweep_angle
        new_sweep = old_end_angle - new_start_angle
        return Arc(segment.center, segment.rx, segment.ry, segment.rotation, new_start_angle, new_sweep)
    return segment


def update_segment_end(segment: Segment, new_end: Point2) -> Segment:
    """Return a new Segment with its end point set to new_end."""
    if isinstance(segment, Line):
        return Line(segment.p0, new_end)
    elif isinstance(segment, QuadraticBezier):
        return QuadraticBezier(segment.p0, segment.p1, new_end)
    elif isinstance(segment, CubicBezier):
        return CubicBezier(segment.p0, segment.p1, segment.p2, new_end)
    elif isinstance(segment, Arc):
        cos_r, sin_r = math.cos(segment.rotation), math.sin(segment.rotation)
        dx = new_end.x - segment.center.x
        dy = new_end.y - segment.center.y
        local_x = cos_r * dx + sin_r * dy
        local_y = -sin_r * dx + cos_r * dy
        new_end_angle = math.atan2(local_y / segment.ry, local_x / segment.rx)
        new_sweep = new_end_angle - segment.start_angle
        return Arc(segment.center, segment.rx, segment.ry, segment.rotation, segment.start_angle, new_sweep)
    return segment


def move_path_node(document: Document, path_id: str, node_index: int, new_pos: Point2) -> Document:
    """Move a vertex/node of a path to new_pos, returning a new Document."""
    target = document.get(path_id)
    if target is None or not target.segments:
        return document

    num_segs = len(target.segments)
    segments = list(target.segments)

    if target.closed:
        node_index = node_index % num_segs
        prev_idx = (node_index - 1) % num_segs
        next_idx = node_index % num_segs
        segments[prev_idx] = update_segment_end(segments[prev_idx], new_pos)
        segments[next_idx] = update_segment_start(segments[next_idx], new_pos)
    else:
        if node_index == 0:
            segments[0] = update_segment_start(segments[0], new_pos)
        elif node_index == num_segs:
            segments[-1] = update_segment_end(segments[-1], new_pos)
        elif 0 < node_index < num_segs:
            segments[node_index - 1] = update_segment_end(segments[node_index - 1], new_pos)
            segments[node_index] = update_segment_start(segments[node_index], new_pos)
        else:
            return document

    updated_path = replace(target, segments=tuple(segments), _polyline_cache={})
    return document.with_paths([updated_path if p.id == path_id else p for p in document.paths])


def erase_segment(document: Document, path_id: str, segment_index: int) -> Document:
    """Remove one segment from a path -- the "eraser" over a line portion.

    A closed path opens up, rotated so the erased segment becomes the seam.
    Erasing an end segment of an open path trims that end. Erasing a middle
    segment of an open path splits it into two paths. Erasing a path's only
    segment removes the path entirely.
    """
    target = document.get(path_id)
    if target is None or not target.segments:
        return document

    segments = list(target.segments)
    num_segs = len(segments)
    if not (0 <= segment_index < num_segs):
        return document

    if num_segs == 1:
        return delete_path(document, path_id)

    if target.closed:
        reordered = segments[segment_index + 1 :] + segments[:segment_index]
        updated = replace(target, segments=tuple(reordered), closed=False, _polyline_cache={})
        return document.with_paths(
            [updated if path.id == path_id else path for path in document.paths]
        )

    if segment_index == 0:
        updated = replace(target, segments=tuple(segments[1:]), _polyline_cache={})
        return document.with_paths(
            [updated if path.id == path_id else path for path in document.paths]
        )
    if segment_index == num_segs - 1:
        updated = replace(target, segments=tuple(segments[:-1]), _polyline_cache={})
        return document.with_paths(
            [updated if path.id == path_id else path for path in document.paths]
        )

    # Erasing from the middle of an open path splits it into two contours.
    existing_ids = {path.id for path in document.paths}
    before = replace(
        target,
        id=_unused_id(existing_ids, f"{target.id}a"),
        segments=tuple(segments[:segment_index]),
        _polyline_cache={},
    )
    after = replace(
        target,
        id=_unused_id(existing_ids | {before.id}, f"{target.id}b"),
        segments=tuple(segments[segment_index + 1 :]),
        _polyline_cache={},
    )
    new_paths = []
    for path in document.paths:
        if path.id == path_id:
            new_paths.extend([before, after])
        else:
            new_paths.append(path)
    return document.with_paths(new_paths)


def _unused_id(existing: set[str], candidate: str) -> str:
    """``candidate``, or a numbered variant of it not already in ``existing``."""
    if candidate not in existing:
        return candidate
    suffix = 2
    while f"{candidate}{suffix}" in existing:
        suffix += 1
    return f"{candidate}{suffix}"


def insert_node_into_path(document: Document, path_id: str, segment_index: int, split_point: Point2) -> Document:
    """Insert a new vertex into a path by splitting the segment at segment_index."""
    target = document.get(path_id)
    if target is None or not target.segments:
        return document

    num_segs = len(target.segments)
    if not (0 <= segment_index < num_segs):
        return document

    seg = target.segments[segment_index]
    seg1 = update_segment_end(seg, split_point)
    seg2 = update_segment_start(seg, split_point)

    new_segments = list(target.segments[:segment_index]) + [seg1, seg2] + list(target.segments[segment_index + 1:])
    updated_path = replace(target, segments=tuple(new_segments), _polyline_cache={})
    return document.with_paths([updated_path if p.id == path_id else p for p in document.paths])


def delete_node_from_path(document: Document, path_id: str, node_index: int) -> Document:
    """Delete a vertex from a path, joining adjacent segments."""
    target = document.get(path_id)
    if target is None or not target.segments:
        return document

    num_segs = len(target.segments)
    if num_segs <= 1:
        # Cannot join a single segment path by deleting a node; return unchanged
        return document

    segments = list(target.segments)
    if target.closed:
        node_index = node_index % num_segs
        prev_idx = (node_index - 1) % num_segs
        next_idx = node_index % num_segs
        joined_seg = Line(segments[prev_idx].start, segments[next_idx].end)
        if prev_idx < next_idx:
            new_segs = segments[:prev_idx] + [joined_seg] + segments[next_idx + 1:]
        else:
            # Wrapped around: prev_idx is last, next_idx is 0
            new_segs = [joined_seg] + segments[1:-1]
    else:
        if node_index == 0:
            new_segs = segments[1:]
        elif node_index == num_segs:
            new_segs = segments[:-1]
        elif 0 < node_index < num_segs:
            prev_idx = node_index - 1
            next_idx = node_index
            joined_seg = Line(segments[prev_idx].start, segments[next_idx].end)
            new_segs = segments[:prev_idx] + [joined_seg] + segments[next_idx + 1:]
        else:
            return document

    updated_path = replace(target, segments=tuple(new_segs), _polyline_cache={})
    return document.with_paths([updated_path if p.id == path_id else p for p in document.paths])

