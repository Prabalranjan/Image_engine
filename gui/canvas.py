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

from geometry_engine.geometry.shape import Document, PathIntent
from geometry_engine.report.report import AnalysisReport, Finding

from . import theme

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
    """

    cursor_moved = Signal(object)
    zoom_changed = Signal(float)
    finding_picked = Signal(object, int)
    path_selected = Signal(object)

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
        self._path_items: dict[str, QGraphicsPathItem] = {}
        self._document: Document | None = None
        self._selected_path_id: str | None = None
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
        """Draw a document and pin its findings. ``None`` clears the view.

        Args:
            preserve_view: When ``True``, skip the auto-fit at the end, so an
                edit-triggered redraw (delete, mirror) doesn't reset the pan/
                zoom a fresh file load intentionally does. The selection is
                always cleared on a rebuild -- a deleted path's id no longer
                exists, and re-deriving "is the old selection still valid and
                where did it move to" isn't worth the complexity for what this
                buys.
        """
        self._scene.clear()
        self._pins = []
        self._id_labels = []
        self._path_items = {}
        self._document = document
        self._selected_path_id = None
        self.path_selected.emit(None)

        if document is None or not document.paths:
            self._content = QRectF()
            self._show_placeholder()
            return

        self._draw_contours(document, chord_tol)
        if report is not None:
            self._draw_pins(report)

        self._content = self._scene.itemsBoundingRect()
        self._scene.setSceneRect(self._content.adjusted(-50, -50, 50, 50))
        if not preserve_view:
            self.fit()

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
        path_id = item.data(0) if isinstance(item, QGraphicsPathItem) else None
        self.select_path(path_id)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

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
