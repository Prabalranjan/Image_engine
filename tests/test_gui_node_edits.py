"""Tests for pure node-wise editing operations in gui/edits.py."""

from geometry_engine.geometry.primitives import Line, Point2
from geometry_engine.geometry.shape import Document, Path
from geometry_engine.utils.units import Unit, UnitResolution
from gui.edits import (
    delete_node_from_path,
    insert_node_into_path,
    move_path_node,
)


def _make_sample_doc() -> Document:
    # A path with two line segments: (0,0)->(10,0) and (10,0)->(10,10)
    seg1 = Line(Point2(0.0, 0.0), Point2(10.0, 0.0))
    seg2 = Line(Point2(10.0, 0.0), Point2(10.0, 10.0))
    path1 = Path(id="p1", segments=(seg1, seg2), closed=False)
    
    # A closed square path with 4 segments
    s1 = Line(Point2(0.0, 0.0), Point2(5.0, 0.0))
    s2 = Line(Point2(5.0, 0.0), Point2(5.0, 5.0))
    s3 = Line(Point2(5.0, 5.0), Point2(0.0, 5.0))
    s4 = Line(Point2(0.0, 5.0), Point2(0.0, 0.0))
    path2 = Path(id="p2", segments=(s1, s2, s3, s4), closed=True)

    return Document(paths=(path1, path2), unit_resolution=UnitResolution.declared_unit(Unit.MILLIMETRE, method="test"))


def test_move_path_node_open_path():
    doc = _make_sample_doc()
    # Move start node (node 0) of open path p1 to (-2.0, 0.0)
    doc2 = move_path_node(doc, "p1", 0, Point2(-2.0, 0.0))
    p1_mod = doc2.get("p1")
    assert p1_mod is not None
    assert p1_mod.start_point == Point2(-2.0, 0.0)
    assert p1_mod.segments[0].end == Point2(10.0, 0.0)

    # Move middle node (node 1) of open path p1 to (10.0, -5.0)
    doc3 = move_path_node(doc, "p1", 1, Point2(10.0, -5.0))
    p1_mod3 = doc3.get("p1")
    assert p1_mod3 is not None
    assert p1_mod3.segments[0].end == Point2(10.0, -5.0)
    assert p1_mod3.segments[1].start == Point2(10.0, -5.0)


def test_move_path_node_closed_path():
    doc = _make_sample_doc()
    # Move node 0 of closed path p2 to (-1.0, -1.0)
    doc2 = move_path_node(doc, "p2", 0, Point2(-1.0, -1.0))
    p2_mod = doc2.get("p2")
    assert p2_mod is not None
    assert p2_mod.segments[0].start == Point2(-1.0, -1.0)
    assert p2_mod.segments[-1].end == Point2(-1.0, -1.0)


def test_insert_node_into_path():
    doc = _make_sample_doc()
    # Split segment 0 of p1 at (5.0, 0.0)
    doc2 = insert_node_into_path(doc, "p1", 0, Point2(5.0, 0.0))
    p1_mod = doc2.get("p1")
    assert p1_mod is not None
    assert len(p1_mod.segments) == 3
    assert p1_mod.segments[0].end == Point2(5.0, 0.0)
    assert p1_mod.segments[1].start == Point2(5.0, 0.0)
    assert p1_mod.segments[1].end == Point2(10.0, 0.0)


def test_delete_node_from_path():
    doc = _make_sample_doc()
    # Delete middle node (node 1) of p1
    doc2 = delete_node_from_path(doc, "p1", 1)
    p1_mod = doc2.get("p1")
    assert p1_mod is not None
    assert len(p1_mod.segments) == 1
    assert p1_mod.segments[0].start == Point2(0.0, 0.0)
    assert p1_mod.segments[0].end == Point2(10.0, 10.0)
