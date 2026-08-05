"""An interactive drawing of the design.

Replaces a flat image with something you can interrogate: scroll to zoom about
the cursor, drag to pan, hover to read the millimetre coordinate under the
pointer, click a finding pin to see what it says.  The contours are real
``QGraphicsPathItem``s rather than a raster, so a 0.4 mm web stays a crisp line
at 200x magnification where a PNG would be a blur.

Scene coordinates are millimetres, with the Y axis flipped once at the view
level (``scale(1, -1)``): the engine's frame has Y increasing upwards, Qt's has
it increasing downwards, and flipping the view rather than every point keeps
every number in this module in engine coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from geometry_engine.geometry.primitives import Point2
from geometry_engine.geometry.shape import Document, PathIntent
from geometry_engine.report.report import AnalysisReport, Finding

from . import edits, theme

__all__ = ["DesignCanvas"]

#: Contour colours, matching the static preview and the PDF.
_MATERIAL = "#2f6f9f"
_OPEN = "#e8a33d"
_ENGRAVE = "#5f9e5f"
_GUIDE = "#c3ccd6"

#: Highlight colour for the selected contour. Deliberately not one of the
#: severity colours (`theme.SEVERITY`): selection is an editing concept, not a
#: manufacturing verdict, and reusing "error" red would read as a defect.
_SELECTED = "#a855f7"

#: Screen-pixel movement, press to release, below which a click is treated as
#: a selection tap rather than the start/end of a pan drag.
_CLICK_DRAG_THRESHOLD = 4.0

#: Zoom limits, as a scale factor relative to "the whole part fits the window".
_MIN_ZOOM = 0.4
_MAX_ZOOM = 4000.0

_WHEEL_STEP = 1.18

#: Samples per segment when hunting for the closest point on a contour to a
#: click -- enough to keep the found point visually snapped to a curved
#: segment, cheap enough to run on every double-click/erase-click.
_NEAREST_POINT_STEPS = 24


def _nearest_segment(path, point: QPointF) -> tuple[int, Point2] | None:
    """The (segment_index, point-on-segment) closest to a scene position.

    Samples each segment's analytic curve rather than its flattened polyline,
    so the returned point lies exactly on the true geometry regardless of
    ``chord_tol`` -- important for inserting a node that doesn't itself
    introduce a kink.
    """
    best_index: int | None = None
    best_point: Point2 | None = None
    best_dist = float("inf")
    for index, segment in enumerate(path.segments):
        for step in range(_NEAREST_POINT_STEPS + 1):
            t = step / _NEAREST_POINT_STEPS
            candidate = segment.point_at(t)
            dx = candidate.x - point.x()
            dy = candidate.y - point.y()
            dist = dx * dx + dy * dy
            if dist < best_dist:
                best_dist = dist
                best_index = index
                best_point = candidate
    if best_index is None or best_point is None:
        return None
    return best_index, best_point


@dataclass(frozen=True)
class _Pin:
    """A finding drawn at a point, kept so the view can find it again."""

    finding: Finding
    index: int
    item: QGraphicsItem


class _PinItem(QGraphicsEllipseItem):
    """A finding marker that keeps a constant screen size at any zoom.

    Drawn with :attr:`ItemIgnoresTransformations` so a pin stays a comfortable
    click target whether the view is showing 300 mm or 0.3 mm.
    """

    def __init__(self, finding: Finding, index: int, radius: float = 7.0) -> None:
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.finding = finding
        self.index = index

        colour = QColor(theme.severity_colour(finding.severity.value))
        self.setBrush(QBrush(colour))
        self.setPen(QPen(QColor("#ffffff"), 1.6))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setZValue(10)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            f"{finding.severity.value.upper()} · {finding.code}\n{finding.message}"
        )

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.setPen(QPen(QColor(theme.TEXT), 2.0))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.setPen(QPen(QColor("#ffffff"), 1.6))
        super().hoverLeaveEvent(event)


class _NodeHandleItem(QGraphicsEllipseItem):
    """An interactive node handle that can be dragged to move a vertex.

    Drag is implemented manually rather than via ``ItemIsMovable`` because
    ``ItemIgnoresTransformations`` combined with the view's Y-flip
    (``scale(1, -1)``) breaks Qt's internal drag coordinate mapping — the
    mouse delta gets computed in device pixels but applied in scene
    coordinates, inverting the Y axis.  Handling ``mouseMoveEvent``
    ourselves and using ``event.scenePos()`` sidesteps the issue entirely.
    """

    def __init__(self, path_id: str, node_index: int, pos: Point2, canvas: DesignCanvas, radius: float = 6.0) -> None:
        super().__init__(-radius, -radius, radius * 2, radius * 2)
        self.path_id = path_id
        self.node_index = node_index
        self._canvas = canvas
        self._dragging = False
        self._drag_start_scene: QPointF | None = None
        self._orig_scene_pos: QPointF | None = None
        self.setPos(pos.x, pos.y)
        self.setBrush(QBrush(QColor("#f59e0b")))
        self.setPen(QPen(QColor("#ffffff"), 1.8))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setZValue(20)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(
            f"Node {node_index} on {path_id}\n"
            "Drag to move · Double-click to delete · Double-click the line to add a node"
        )

    def hoverEnterEvent(self, event) -> None:
        self.setBrush(QBrush(QColor("#fbbf24")))
        self.setPen(QPen(QColor("#ffffff"), 2.4))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.setBrush(QBrush(QColor("#f59e0b")))
        self.setPen(QPen(QColor("#ffffff"), 1.8))
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_start_scene = event.scenePos()
            self._orig_scene_pos = self.pos()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._drag_start_scene is not None and self._orig_scene_pos is not None:
            delta = event.scenePos() - self._drag_start_scene
            new_pos = self._orig_scene_pos + delta
            self.setPos(new_pos)
            self._canvas._on_node_handle_moving(self.path_id, self.node_index, new_pos)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._canvas._on_node_handle_released(self.path_id, self.node_index, self.pos())
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._canvas.node_deleted.emit(self.path_id, self.node_index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class DesignCanvas(QGraphicsView):
    """Pan/zoom view of one design with its findings pinned on it.

    Signals:
        cursor_moved: The pointer position in millimetres, or ``None`` when the
            pointer leaves the drawing.
        zoom_changed: The current magnification, as a multiple of fit-to-window.
        finding_picked: A finding the user clicked, with its index in the
            report's finding list.
        path_selected: The id of the contour the user clicked, or ``None`` when
            the selection was cleared (clicking empty space, or a fresh
            ``set_design`` call).
        node_moved: A vertex moved (path_id, node_index, new_Point2).
        node_deleted: A vertex double-clicked for deletion (path_id, node_index).
        node_inserted: The line was double-clicked in node-edit mode to add a
            vertex (path_id, segment_index, split_point as Point2).
        segment_erased: The line was clicked in erase mode to remove that
            portion of it (path_id, segment_index).
    """

    cursor_moved = Signal(object)
    zoom_changed = Signal(float)
    finding_picked = Signal(object, int)
    path_selected = Signal(object)
    node_moved = Signal(str, int, object)
    node_deleted = Signal(str, int)
    node_inserted = Signal(str, int, object)
    segment_erased = Signal(str, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setBackgroundBrush(QBrush(QColor(theme.CARD)))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        # Panning is by drag; scrollbars would only add furniture and steal a
        # few pixels from the drawing.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The Y flip belongs to the view, not the data.
        self.scale(1.0, -1.0)

        self._pins: list[_Pin] = []
        self._id_labels: list[QGraphicsItem] = []
        self._node_handles: list[_NodeHandleItem] = []
        self._path_items: dict[str, QGraphicsPathItem] = {}
        self._document: Document | None = None
        self._chord_tol: float = 0.1
        self._selected_path_id: str | None = None
        self._node_edit_mode: bool = False
        self._erase_mode: bool = False
        self._press_pos: QPointF | None = None
        self._content = QRectF()
        self._fit_scale = 1.0
        self._empty_message = "No design loaded."
        # Until the user zooms, the view keeps re-framing itself.  Without this
        # the first fit is computed against whatever size the widget happened to
        # have while its tab was still hidden, and the design lands clipped.
        self._user_adjusted = False

    # -- building ----------------------------------------------------------- #
    def set_design(
        self,
        document: Document | None,
        report: AnalysisReport | None,
        chord_tol: float,
        *,
        preserve_view: bool = False,
    ) -> None:
        """Draw a document and pin its findings. ``None`` clears the view."""
        old_selected = self._selected_path_id if preserve_view else None

        self._scene.clear()
        self._pins = []
        self._id_labels = []
        self._node_handles = []
        self._path_items = {}
        self._document = document
        self._chord_tol = chord_tol
        self._selected_path_id = None

        if document is None or not document.paths:
            self._content = QRectF()
            self._show_placeholder()
            self.path_selected.emit(None)
            return

        self._draw_contours(document, chord_tol)
        if report is not None:
            self._draw_pins(report)

        self._content = self._scene.itemsBoundingRect()
        self._scene.setSceneRect(self._content.adjusted(-50, -50, 50, 50))
        if not preserve_view:
            self.fit()

        if old_selected is not None and document.get(old_selected) is not None:
            self.select_path(old_selected)
        elif old_selected is not None and document.paths:
            # Fall back to first path if ID changed post-welding
            self.select_path(document.paths[0].id)
        else:
            self.path_selected.emit(None)

    def _draw_contours(self, document: Document, chord_tol: float) -> None:
        for path in document.paths:
            points = path.polyline(chord_tol)
            if points.shape[0] < 2:
                continue

            painter_path = QPainterPath(QPointF(points[0][0], points[0][1]))
            for x, y in points[1:]:
                painter_path.lineTo(x, y)

            item = QGraphicsPathItem(painter_path)
            _apply_style(item, path, selected=False)
            item.setData(0, path.id)
            item.setToolTip(f"{path.id} · {path.layer} · {path.intent.name.lower()}")
            self._scene.addItem(item)
            self._path_items[path.id] = item

            label = QGraphicsSimpleTextItem(path.id)
            label.setBrush(QBrush(QColor(theme.FAINT)))
            label.setFlag(
                QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True
            )
            label.setPos(float(points[0][0]), float(points[0][1]))
            label.setZValue(5)
            label.setVisible(False)
            self._scene.addItem(label)
            self._id_labels.append(label)

    def _draw_pins(self, report: AnalysisReport) -> None:
        for index, finding in enumerate(report.findings):
            if finding.location is None or finding.severity.value == "info":
                continue
            pin = _PinItem(finding, index)
            pin.setPos(finding.location[0], finding.location[1])
            self._scene.addItem(pin)
            self._pins.append(_Pin(finding, index, pin))

    def _show_placeholder(self) -> None:
        text = QGraphicsSimpleTextItem(self._empty_message)
        text.setBrush(QBrush(QColor(theme.MUTED)))
        text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._scene.addItem(text)
        self._scene.setSceneRect(text.boundingRect())

    def set_empty_message(self, message: str) -> None:
        """Text shown when there is nothing to draw."""
        self._empty_message = message or "No design loaded."

    # -- view control ------------------------------------------------------- #
    def fit(self) -> None:
        """Frame the whole design, and resume auto-framing on resize."""
        if self._content.isEmpty():
            return
        margin = max(self._content.width(), self._content.height()) * 0.03
        self.fitInView(
            self._content.adjusted(-margin, -margin, margin, margin),
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._fit_scale = abs(self.transform().m11())
        self._user_adjusted = False
        self.zoom_changed.emit(1.0)

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """Multiply the magnification, keeping ``anchor`` (a view point) fixed."""
        if self._content.isEmpty():
            return
        self._user_adjusted = True
        current = self._relative_zoom()
        target = max(_MIN_ZOOM, min(_MAX_ZOOM, current * factor))
        if target == current:
            return
        applied = target / current

        before = self.mapToScene(anchor.toPoint()) if anchor else self._centre()
        self.scale(applied, applied)
        if anchor is not None:
            after = self.mapToScene(anchor.toPoint())
            delta = after - before
            self.translate(delta.x(), delta.y())
        self.zoom_changed.emit(target)

    def zoom_to(self, rect: QRectF) -> None:
        """Frame a specific region, in millimetres."""
        if rect.isEmpty():
            return
        self._user_adjusted = True
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoom_changed.emit(self._relative_zoom())

    def focus_finding(self, index: int, span_mm: float = 14.0) -> bool:
        """Centre and magnify on one finding. Returns ``False`` if it has no location."""
        for pin in self._pins:
            if pin.index != index:
                continue
            position = pin.item.pos()
            half = span_mm / 2.0
            self.zoom_to(
                QRectF(position.x() - half, position.y() - half, span_mm, span_mm)
            )
            self.finding_picked.emit(pin.finding, pin.index)
            return True
        return False

    def set_pins_visible(self, visible: bool) -> None:
        """Show or hide the finding markers."""
        for pin in self._pins:
            pin.item.setVisible(visible)

    def set_ids_visible(self, visible: bool) -> None:
        """Show or hide the contour identifiers the findings cite."""
        for label in self._id_labels:
            label.setVisible(visible)

    @property
    def selected_path_id(self) -> str | None:
        """The id of the currently-selected contour, or ``None``."""
        return self._selected_path_id

    def set_node_edit_mode(self, enabled: bool) -> None:
        """Enable or disable node/vertex handle overlays on the selected contour."""
        self._node_edit_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._update_node_handles()

    def set_erase_mode(self, enabled: bool) -> None:
        """Enable or disable click-to-erase-a-segment on any contour."""
        self._erase_mode = enabled
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def _update_node_handles(self) -> None:
        """Render or remove vertex handle items for the currently selected contour."""
        for handle in self._node_handles:
            self._scene.removeItem(handle)
        self._node_handles = []

        if not self._node_edit_mode or self._selected_path_id is None or self._document is None:
            return

        path = self._document.get(self._selected_path_id)
        if path is None or not path.segments:
            return

        if path.closed:
            node_pts = [seg.start for seg in path.segments]
        else:
            node_pts = [seg.start for seg in path.segments] + [path.segments[-1].end]

        for idx, pt in enumerate(node_pts):
            handle = _NodeHandleItem(path.id, idx, pt, self)
            self._scene.addItem(handle)
            self._node_handles.append(handle)

    def _on_node_handle_moving(self, path_id: str, node_index: int, pos: QPointF) -> None:
        """Live rubberbanding: rebuild the contour item so lines follow the cursor.

        ``QGraphicsPathItem.setPath()`` alone does not reliably repaint under
        the view's Y-flip (``scale(1, -1)``).  Replacing the item entirely is
        cheap and is the same code path ``_draw_contours`` uses, so it is
        guaranteed to render correctly.
        """
        if self._document is None:
            return
        try:
            temp_doc = edits.move_path_node(
                self._document, path_id, node_index,
                Point2(pos.x(), pos.y()),
            )
        except Exception:
            return
        temp_path = temp_doc.get(path_id)
        if temp_path is None:
            return
        points = temp_path.polyline(self._chord_tol)
        if points.shape[0] < 2:
            return

        # Build the new QPainterPath from the moved polyline.
        painter_path = QPainterPath(QPointF(points[0][0], points[0][1]))
        for x, y in points[1:]:
            painter_path.lineTo(x, y)

        # --- nuclear replacement: remove old item, create fresh one ---
        old_item = self._path_items.get(path_id)
        if old_item is None:
            return

        # Grab visual properties from the old item before removing it.
        old_pen = old_item.pen()
        old_z = old_item.zValue()
        old_tip = old_item.toolTip()

        self._scene.removeItem(old_item)

        new_item = QGraphicsPathItem(painter_path)
        new_item.setPen(old_pen)
        new_item.setZValue(old_z)
        new_item.setToolTip(old_tip)
        new_item.setData(0, path_id)
        self._scene.addItem(new_item)
        self._path_items[path_id] = new_item

    def _on_node_handle_released(self, path_id: str, node_index: int, pos: QPointF) -> None:
        """Commit the drag: emit the signal so the app re-analyses."""
        self.node_moved.emit(path_id, node_index, Point2(pos.x(), pos.y()))

    def select_path(self, path_id: str | None) -> None:
        """Select a contour by id, or clear the selection with ``None``.

        Restyling both the outgoing and incoming item is cheap -- two pen
        assignments -- so there's no need to redraw the scene for a selection
        change the way an edit does.
        """
        if path_id == self._selected_path_id:
            return
        if self._selected_path_id is not None:
            self._restyle(self._selected_path_id, selected=False)
        self._selected_path_id = path_id
        if path_id is not None:
            self._restyle(path_id, selected=True)
        self._update_node_handles()
        self.path_selected.emit(path_id)

    def _restyle(self, path_id: str, *, selected: bool) -> None:
        item = self._path_items.get(path_id)
        path = self._document.get(path_id) if self._document is not None else None
        if item is None or path is None:
            return
        _apply_style(item, path, selected=selected)

    def has_content(self) -> bool:
        """Whether there is a design drawn."""
        return not self._content.isEmpty()

    def _relative_zoom(self) -> float:
        if not self._fit_scale:
            return 1.0
        return abs(self.transform().m11()) / self._fit_scale

    def _centre(self) -> QPointF:
        return self.mapToScene(self.viewport().rect().center())

    # -- interaction -------------------------------------------------------- #
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt override
        if self._content.isEmpty():
            return
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        self.zoom_by(_WHEEL_STEP**steps, event.position())
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        super().mouseMoveEvent(event)
        if self._content.isEmpty():
            return
        point = self.mapToScene(event.position().toPoint())
        self.cursor_moved.emit((point.x(), point.y()))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.position().toPoint())
            if isinstance(item, _PinItem):
                self.finding_picked.emit(item.finding, item.index)
                event.accept()
                return
            if isinstance(item, _NodeHandleItem):
                super().mousePressEvent(event)
                return
            # Not a pin: this might be the start of a pan drag, or a click
            # selecting a contour. Which one it was is only known on release.
            self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        super().mouseReleaseEvent(event)
        if event.button() != Qt.MouseButton.LeftButton or self._press_pos is None:
            return
        moved = (event.position() - self._press_pos).manhattanLength()
        self._press_pos = None
        if moved > _CLICK_DRAG_THRESHOLD:
            return  # A pan, not a click.
        item = self.itemAt(event.position().toPoint())
        if isinstance(item, _NodeHandleItem):
            return  # Tapped a node handle -- preserve contour selection!
        if self._erase_mode and isinstance(item, QGraphicsPathItem):
            self._erase_at(item, event.position())
            return
        path_id = item.data(0) if isinstance(item, QGraphicsPathItem) else None
        self.select_path(path_id)

    def _erase_at(self, item: QGraphicsPathItem, view_pos: QPointF) -> None:
        path_id = item.data(0)
        path = self._document.get(path_id) if self._document is not None and path_id else None
        if path is None:
            return
        found = _nearest_segment(path, self.mapToScene(view_pos.toPoint()))
        if found is None:
            return
        segment_index, _ = found
        self.segment_erased.emit(path_id, segment_index)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.position().toPoint())
            if isinstance(item, _NodeHandleItem):
                # Let the handle's own mouseDoubleClickEvent handle deletion.
                super().mouseDoubleClickEvent(event)
                return
            if self._node_edit_mode and isinstance(item, QGraphicsPathItem):
                if self._insert_node_at(item, event.position()):
                    event.accept()
                    return
            self.fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _insert_node_at(self, item: QGraphicsPathItem, view_pos: QPointF) -> bool:
        """Add a vertex to the double-clicked line, at the nearest point on it."""
        path_id = item.data(0)
        path = self._document.get(path_id) if self._document is not None and path_id else None
        if path is None:
            return False
        found = _nearest_segment(path, self.mapToScene(view_pos.toPoint()))
        if found is None:
            return False
        segment_index, split_point = found
        self.node_inserted.emit(path_id, segment_index, split_point)
        return True

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.cursor_moved.emit(None)
        super().leaveEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        # The first show is usually the first time this widget has a real size:
        # its tab was hidden when the design was loaded.
        if not self._user_adjusted:
            self.fit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        if self._content.isEmpty():
            return
        if self._user_adjusted:
            # Re-fitting here would fight someone who has zoomed in; only the
            # readout needs updating so it stays honest.
            self.zoom_changed.emit(self._relative_zoom())
        else:
            self.fit()


def _style_for(path) -> tuple[str, float, bool]:
    """Colour, screen width and dashing for one contour, by what it is."""
    if path.intent is PathIntent.ENGRAVE or path.intent is PathIntent.SCORE:
        return _ENGRAVE, 1.2, True
    if not path.intent.is_manufactured:
        return _GUIDE, 1.0, True
    if not path.closed:
        return _OPEN, 2.2, False
    return _MATERIAL, 1.6, False


def _apply_style(item: QGraphicsPathItem, path, *, selected: bool) -> None:
    """Pen a contour item, overriding its normal colour/width when selected."""
    colour, width, dashed = _style_for(path)
    if selected:
        colour, width, dashed = _SELECTED, max(width + 1.0, 2.6), False

    pen = QPen(QColor(colour), width)
    # A cosmetic pen keeps the stroke at a fixed screen width, so zooming in
    # reveals detail instead of inflating every line into a slab.
    pen.setCosmetic(True)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    item.setPen(pen)
