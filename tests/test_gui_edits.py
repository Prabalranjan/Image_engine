"""Tests for gui/edits.py -- pure Document operations, no Qt involved.

Uses the same synthetic-geometry builders (`rectangle`, `circle`, `document`)
tests/conftest.py already provides for the engine's own tests.
"""

from __future__ import annotations

import pytest

from gui.edits import delete_path, mirror_document, mirror_path

from .conftest import circle, document, rectangle


class TestDeletePath:
    def test_removes_only_the_named_path(self) -> None:
        doc = document(rectangle(0, 0, 10, 10, path_id="a"), circle(5, 5, 2, path_id="b"))
        result = delete_path(doc, "a")
        assert [path.id for path in result.paths] == ["b"]

    def test_unknown_id_is_a_no_op(self) -> None:
        doc = document(rectangle(0, 0, 10, 10, path_id="a"))
        result = delete_path(doc, "does-not-exist")
        assert [path.id for path in result.paths] == ["a"]


class TestMirrorPath:
    def test_mirrors_only_the_selected_path_horizontally(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 4, path_id="moved"),
            rectangle(100, 0, 10, 4, path_id="untouched"),
        )
        result = mirror_path(doc, "moved", vertical=False, chord_tol=0.02)

        untouched = result.get("untouched")
        assert untouched is not None
        assert untouched.bbox(0.02).min_x == pytest.approx(100.0)

        moved = result.get("moved")
        assert moved is not None
        # Mirrored about its own bbox centre (x=5): bbox stays put, geometry flips.
        assert moved.bbox(0.02).min_x == pytest.approx(0.0)
        assert moved.bbox(0.02).max_x == pytest.approx(10.0)

    def test_unknown_id_is_a_no_op(self) -> None:
        doc = document(rectangle(0, 0, 10, 10, path_id="a"))
        result = mirror_path(doc, "missing", vertical=True, chord_tol=0.02)
        assert result is doc


class TestMirrorDocument:
    def test_mirrors_every_path_about_the_whole_design(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="left"),
            rectangle(20, 0, 10, 10, path_id="right"),
        )
        original_bbox = doc.bbox(0.02)
        result = mirror_document(doc, vertical=False, chord_tol=0.02)
        mirrored_bbox = result.bbox(0.02)

        assert mirrored_bbox.min_x == pytest.approx(original_bbox.min_x)
        assert mirrored_bbox.max_x == pytest.approx(original_bbox.max_x)
        # "left" and "right" swap sides of the design.
        assert result.get("left").bbox(0.02).min_x == pytest.approx(20.0)
        assert result.get("right").bbox(0.02).min_x == pytest.approx(0.0)

    def test_empty_document_is_a_no_op(self) -> None:
        doc = document()
        assert mirror_document(doc, vertical=True, chord_tol=0.02) is doc
