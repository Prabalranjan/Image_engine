"""A minimal crop tool for raster images, shown before re-analysing one.

Cropping changes the source raster, so unlike delete/mirror (which edit an
already-traced `Document` in place) this doesn't touch `geometry_engine` at
all: it saves a cropped copy to a temp file and hands that back to
`MainWindow.analyse`, which re-traces it exactly as if the user had opened
that file directly. Simple by design: drag one rectangle, no resize handles,
no multi-step tool -- matches the "easy tools" scope this was built for.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QRubberBand,
    QVBoxLayout,
    QWidget,
)

__all__ = ["CropDialog"]

#: Cap on the displayed preview's longest side, in pixels. Large source images
#: are shown scaled down; the crop rectangle is mapped back to full-resolution
#: pixel coordinates when the crop is applied.
_MAX_DISPLAY = 900


class _CropLabel(QLabel):
    """Shows the image and lets the user drag out one crop rectangle."""

    selection_changed = Signal()

    def __init__(self, pixmap: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPixmap(pixmap)
        self.setFixedSize(pixmap.size())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.selection_rect = QRect()
        self._origin: QPoint | None = None
        self._rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._rubber_band.setGeometry(QRect(self._origin, self._origin))
            self._rubber_band.show()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if self._origin is not None:
            rect = QRect(self._origin, event.position().toPoint()).normalized()
            self._rubber_band.setGeometry(rect.intersected(self.rect()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            self.selection_rect = self._rubber_band.geometry()
            self._origin = None
            self.selection_changed.emit()
        super().mouseReleaseEvent(event)


class CropDialog(QDialog):
    """Modal dialog: drag a rectangle over the source image, then crop it."""

    def __init__(self, source_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Crop {source_path.name}")
        self.setModal(True)

        #: Set on a successful crop; ``None`` until then (and if cancelled).
        self.cropped_path: Path | None = None

        self._source_path = source_path
        self._image = Image.open(source_path)
        self._image.load()

        display_pixmap, self._scale = self._build_display_pixmap(self._image)
        self._label = _CropLabel(display_pixmap)
        self._label.selection_changed.connect(self._update_ok_enabled)

        hint = QLabel("Drag a rectangle over the area to keep, then click Crop.")
        hint.setWordWrap(True)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok_button.setText("Crop")
        self._ok_button.setEnabled(False)
        self._buttons.accepted.connect(self._on_crop)
        self._buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self._label)
        layout.addWidget(self._buttons)

    # -- display ------------------------------------------------------------ #
    @staticmethod
    def _build_display_pixmap(image: Image.Image) -> tuple[QPixmap, float]:
        """Return a to-fit preview pixmap and the scale it was shown at."""
        width, height = image.size
        scale = min(1.0, _MAX_DISPLAY / max(width, height, 1))

        preview = image.convert("RGBA")
        if scale < 1.0:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            preview = preview.resize(size, Image.Resampling.LANCZOS)

        return QPixmap.fromImage(_pil_to_qimage(preview)), scale

    def _update_ok_enabled(self) -> None:
        rect = self._label.selection_rect
        self._ok_button.setEnabled(rect.width() >= 2 and rect.height() >= 2)

    # -- cropping ------------------------------------------------------------ #
    def _on_crop(self) -> None:
        rect = self._label.selection_rect
        width, height = self._image.size
        box = (
            max(0, min(width, round(rect.left() / self._scale))),
            max(0, min(height, round(rect.top() / self._scale))),
            max(0, min(width, round(rect.right() / self._scale))),
            max(0, min(height, round(rect.bottom() / self._scale))),
        )
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            QMessageBox.warning(self, "Crop too small", "Drag a larger rectangle.")
            return

        cropped = self._image.crop(box)
        with tempfile.NamedTemporaryFile(
            suffix=self._source_path.suffix or ".png", delete=False
        ) as handle:
            destination = Path(handle.name)

        # Carry the source's declared physical resolution forward, if it has
        # one -- otherwise the cropped copy silently falls back to the
        # imaging pipeline's assumed-DPI path and loses its real-world scale.
        save_kwargs = {}
        dpi = self._image.info.get("dpi")
        if dpi:
            save_kwargs["dpi"] = dpi
        cropped.save(destination, **save_kwargs)

        self.cropped_path = destination
        self.accept()


def _pil_to_qimage(image: Image.Image) -> QImage:
    """Convert an RGBA Pillow image to a QImage that owns its own memory."""
    data = image.tobytes("raw", "RGBA")
    qimage = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return qimage.copy()
