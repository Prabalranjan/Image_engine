"""The application window.

Three states, one window: an empty drop target, a busy screen, and the results.
The window owns no analysis logic -- it starts an :class:`AnalysisWorker`, waits
for a signal, and renders whatever comes back.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, QSize, Qt, Slot
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from geometry_engine.config import load_config
from geometry_engine.engine import GeometryEngine
from geometry_engine.geometry.shape import Document
from geometry_engine.parser.base import supported_extensions
from geometry_engine.parser.image_reader import ImageReader
from geometry_engine.report.formatter import render as render_report

from . import APP_NAME, APP_VERSION, edits, exporters, render, theme
from .canvas import DesignCanvas
from .crop_dialog import CropDialog
from .worker import AnalysisResult, AnalysisWorker

#: Undo depth. A capped list rather than an unbounded one -- an editing
#: session is a handful of clicks, not a document history, and this bounds
#: how many past `Document`s (each an independent copy of the geometry) stay
#: resident in memory.
_UNDO_LIMIT = 20

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().parent / "assets"

#: Lower-cased extensions the file dialog and drag-and-drop accept.
ACCEPTED = {ext.lower() for ext in supported_extensions()}


# --------------------------------------------------------------------------- #
# Small custom widgets
# --------------------------------------------------------------------------- #
class ScoreDial(QWidget):
    """A ring gauge showing the manufacturing score.

    A number alone does not say whether 68 is good; the ring's fill and colour
    do, at a glance, which is the whole point of putting it top-left.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._value = 0.0
        self._grade = ""
        self.setFixedSize(QSize(168, 168))

    def set_score(self, value: float, grade: str) -> None:
        """Set the displayed score out of 100 and its grade word."""
        self._value = max(0.0, min(100.0, float(value)))
        self._grade = grade
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        thickness = 13
        inset = thickness / 2 + 2
        box = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        colour = QColor(theme.score_colour(self._value))

        track = QPen(QColor("#e8edf3"), thickness)
        track.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(track)
        painter.drawArc(box, 0, 360 * 16)

        if self._value > 0.0:
            arc = QPen(colour, thickness)
            arc.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc)
            # Start at twelve o'clock and sweep clockwise: Qt angles are
            # sixteenths of a degree, counter-clockwise from three o'clock.
            painter.drawArc(box, 90 * 16, -round(self._value / 100.0 * 360 * 16))

        painter.setPen(QColor(theme.TEXT))
        number = QFont(self.font())
        number.setPointSize(34)
        number.setWeight(QFont.Weight.DemiBold)
        painter.setFont(number)
        painter.drawText(
            self.rect().adjusted(0, -16, 0, -16),
            Qt.AlignmentFlag.AlignCenter,
            f"{self._value:.0f}",
        )

        caption = QFont(self.font())
        caption.setPointSize(9)
        painter.setFont(caption)
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(
            self.rect().adjusted(0, 42, 0, 42),
            Qt.AlignmentFlag.AlignCenter,
            f"out of 100\n{self._grade}",
        )
        painter.end()


class DropZone(QFrame):
    """The empty state: a big target that also works as a browse button."""

    def __init__(self, on_browse, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_browse = on_browse
        self.setObjectName("DropZone")
        self.setProperty("hot", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        glyph = QLabel()
        glyph.setObjectName("DropGlyph")
        glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark = ASSETS / "icon.ico"
        if mark.exists():
            glyph.setPixmap(
                QIcon(str(mark)).pixmap(QSize(76, 76))
            )
        else:  # pragma: no cover - only when the icon was not generated
            glyph.setText("◎")

        title = QLabel("Drop a design here")
        title.setObjectName("DropTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        formats = ", ".join(sorted(ext.upper().lstrip(".") for ext in ACCEPTED))
        hint = QLabel(f"{formats} files — or click to pick one")
        hint.setObjectName("DropHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        browse = QPushButton("Choose a file…")
        browse.setObjectName("Primary")
        browse.setCursor(Qt.CursorShape.PointingHandCursor)
        browse.clicked.connect(lambda: self._on_browse())

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(browse)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addStretch(1)
        layout.addWidget(glyph)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addSpacing(12)
        layout.addLayout(buttons)
        layout.addStretch(1)

    def set_hot(self, hot: bool) -> None:
        """Highlight the zone while a valid file hovers over the window."""
        self.setProperty("hot", "true" if hot else "false")
        # Property-based selectors are only re-evaluated on an explicit repolish.
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_browse()
        super().mousePressEvent(event)


def card(*children: QWidget, spacing: int = 12, margins: int = 16) -> QFrame:
    """Wrap widgets in a white rounded panel."""
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(spacing)
    for child in children:
        layout.addWidget(child)
    return frame


def section_label(text: str) -> QLabel:
    """A small uppercase heading."""
    label = QLabel(text.upper())
    label.setObjectName("SectionLabel")
    return label


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    """Drop a file, read the report, export it."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1240, 820)
        self.setMinimumSize(QSize(980, 660))
        self.setAcceptDrops(True)

        self._settings = QSettings("GeometryEngine", "DesignChecker")
        self._worker: AnalysisWorker | None = None
        self._result: AnalysisResult | None = None
        self._filter: tuple[str, ...] | None = None
        self._undo_stack: list[Document] = []

        icon = ASSETS / "icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._build_top_bar())

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_empty_page())
        self._pages.addWidget(self._build_busy_page())
        self._pages.addWidget(self._build_results_page())
        layout.addWidget(self._pages, 1)

        layout.addWidget(self._build_bottom_bar())
        self._show_empty()

    # -- construction ------------------------------------------------------ #
    def _build_top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TopBar")

        title = QLabel(APP_NAME)
        title.setObjectName("AppTitle")
        subtitle = QLabel("Checks a design before the laser does")
        subtitle.setObjectName("AppSubtitle")

        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(title)
        text.addWidget(subtitle)

        self._open_button = QPushButton("Open file…")
        self._open_button.setObjectName("Primary")
        self._open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_button.clicked.connect(self.browse)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.addLayout(text)
        layout.addStretch(1)
        layout.addWidget(self._open_button)
        return bar

    def _build_empty_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        self._drop_zone = DropZone(self.browse)
        layout.addWidget(self._drop_zone)
        return page

    def _build_busy_page(self) -> QWidget:
        page = QWidget()

        self._busy_title = QLabel("Analysing…")
        self._busy_title.setObjectName("DropTitle")
        self._busy_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._busy_status = QLabel("")
        self._busy_status.setObjectName("DropHint")
        self._busy_status.setAlignment(Qt.AlignmentFlag.AlignCenter)

        bar = QProgressBar()
        bar.setRange(0, 0)  # indeterminate: the engine reports no percentage
        bar.setFixedWidth(300)
        bar.setTextVisible(False)

        bar_row = QHBoxLayout()
        bar_row.addStretch(1)
        bar_row.addWidget(bar)
        bar_row.addStretch(1)

        layout = QVBoxLayout(page)
        layout.addStretch(1)
        layout.addWidget(self._busy_title)
        layout.addWidget(self._busy_status)
        layout.addSpacing(16)
        layout.addLayout(bar_row)
        layout.addStretch(1)
        return page

    def _build_results_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 12)
        layout.setSpacing(14)
        layout.addWidget(self._build_summary_column())
        layout.addWidget(self._build_detail_tabs(), 1)
        return page

    def _build_summary_column(self) -> QWidget:
        column = QWidget()
        column.setFixedWidth(316)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        self._dial = ScoreDial()
        dial_row = QHBoxLayout()
        dial_row.addStretch(1)
        dial_row.addWidget(self._dial)
        dial_row.addStretch(1)
        dial_holder = QWidget()
        dial_holder.setLayout(dial_row)

        self._verdict = QLabel("")
        self._verdict.setObjectName("Verdict")
        self._verdict.setWordWrap(True)
        self._verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._tally = QLabel("")
        self._tally.setObjectName("Muted")
        self._tally.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(card(dial_holder, self._verdict, self._tally, spacing=6))

        self._banner = QLabel("")
        self._banner.setObjectName("Banner")
        self._banner.setWordWrap(True)
        self._banner.hide()
        layout.addWidget(self._banner)

        self._metrics_grid = QGridLayout()
        self._metrics_grid.setColumnStretch(0, 1)
        self._metrics_grid.setHorizontalSpacing(8)
        self._metrics_grid.setVerticalSpacing(7)
        metrics_body = QWidget()
        metrics_body.setLayout(self._metrics_grid)

        layout.addWidget(card(section_label("The numbers"), metrics_body, spacing=10))
        layout.addStretch(1)
        return column

    def _build_detail_tabs(self) -> QWidget:
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)

        # -- issues
        issues = QWidget()
        issues.setObjectName("TabPage")
        issues_layout = QVBoxLayout(issues)
        issues_layout.setContentsMargins(12, 10, 12, 12)
        issues_layout.setSpacing(10)

        self._filter_row = QHBoxLayout()
        self._filter_row.setSpacing(6)
        self._filter_row.addStretch(1)
        filter_holder = QWidget()
        filter_holder.setLayout(self._filter_row)
        issues_layout.addWidget(filter_holder)

        self._issues_view = QTextBrowser()
        self._issues_view.setOpenExternalLinks(False)
        self._issues_view.setOpenLinks(False)
        self._issues_view.anchorClicked.connect(self._on_issue_link)
        issues_layout.addWidget(self._issues_view, 1)
        self._tabs.addTab(issues, "Issues")

        # -- the design, interactive
        preview = QWidget()
        preview.setObjectName("TabPage")
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(10, 10, 10, 10)
        preview_layout.setSpacing(8)

        self._canvas = DesignCanvas()
        self._canvas.cursor_moved.connect(self._on_cursor_moved)
        self._canvas.zoom_changed.connect(self._on_zoom_changed)
        self._canvas.finding_picked.connect(self._on_finding_picked)
        self._canvas.path_selected.connect(self._on_path_selected)
        self._canvas.node_moved.connect(self._on_node_moved)
        self._canvas.node_deleted.connect(self._on_node_deleted)
        self._canvas.node_inserted.connect(self._on_node_inserted)
        self._canvas.segment_erased.connect(self._on_segment_erased)

        preview_layout.addWidget(self._build_canvas_toolbar())
        preview_layout.addWidget(self._canvas, 1)
        preview_layout.addWidget(self._build_canvas_statusbar())
        self._tabs.addTab(preview, "The design")

        # -- full text
        details = QWidget()
        details.setObjectName("TabPage")
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(10, 10, 10, 10)
        self._details_view = QTextBrowser()
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(9)
        self._details_view.setFont(mono)
        self._details_view.setLineWrapMode(QTextBrowser.LineWrapMode.NoWrap)
        details_layout.addWidget(self._details_view)
        self._tabs.addTab(details, "Full report")

        return self._tabs

    def _build_canvas_toolbar(self) -> QWidget:
        """Zoom controls and the two display toggles, above the drawing."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        def tool(text: str, tip: str, slot) -> QPushButton:
            button = QPushButton(text)
            button.setObjectName("Tool")
            button.setToolTip(tip)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(slot)
            return button

        layout.addWidget(
            tool("Fit", "Frame the whole design (or double-click the drawing)",
                 self._canvas.fit)
        )
        layout.addWidget(tool("−", "Zoom out", lambda: self._canvas.zoom_by(1 / 1.6)))  # noqa: RUF001
        layout.addWidget(tool("+", "Zoom in", lambda: self._canvas.zoom_by(1.6)))

        layout.addSpacing(10)

        self._pins_toggle = QPushButton("Problem pins")
        self._pins_toggle.setObjectName("Chip")
        self._pins_toggle.setCheckable(True)
        self._pins_toggle.setChecked(True)
        self._pins_toggle.setToolTip("Show a marker at each problem")
        self._pins_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pins_toggle.toggled.connect(self._canvas.set_pins_visible)
        layout.addWidget(self._pins_toggle)

        self._ids_toggle = QPushButton("Contour names")
        self._ids_toggle.setObjectName("Chip")
        self._ids_toggle.setCheckable(True)
        self._ids_toggle.setChecked(False)
        self._ids_toggle.setToolTip(
            "Label each contour with the name the findings use, e.g. svg2"
        )
        self._ids_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ids_toggle.toggled.connect(self._canvas.set_ids_visible)
        layout.addWidget(self._ids_toggle)

        self._node_edit_toggle = QPushButton("Edit Nodes ✜")
        self._node_edit_toggle.setObjectName("Chip")
        self._node_edit_toggle.setCheckable(True)
        self._node_edit_toggle.setChecked(False)
        self._node_edit_toggle.setToolTip(
            "Show vertex handles on selected contour · drag to move, double-click "
            "a handle to delete, double-click the line to insert a node"
        )
        self._node_edit_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._node_edit_toggle.toggled.connect(self._canvas.set_node_edit_mode)
        layout.addWidget(self._node_edit_toggle)

        self._erase_toggle = QPushButton("Erase ✂")
        self._erase_toggle.setObjectName("Chip")
        self._erase_toggle.setCheckable(True)
        self._erase_toggle.setChecked(False)
        self._erase_toggle.setToolTip(
            "Click a line to erase that portion of it (splits or opens the contour)"
        )
        self._erase_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._erase_toggle.toggled.connect(self._canvas.set_erase_mode)
        layout.addWidget(self._erase_toggle)

        layout.addSpacing(10)

        self._delete_button = tool(
            "Delete", "Delete the selected contour (or press Delete)", self.delete_selected
        )
        self._delete_button.setEnabled(False)
        layout.addWidget(self._delete_button)

        self._flip_h_button = tool(
            "Flip ↔",
            "Mirror the selected contour horizontally, or the whole design if nothing is selected",
            lambda: self.flip_selected(vertical=False),
        )
        layout.addWidget(self._flip_h_button)

        self._flip_v_button = tool(
            "Flip ↕",
            "Mirror the selected contour vertically, or the whole design if nothing is selected",
            lambda: self.flip_selected(vertical=True),
        )
        layout.addWidget(self._flip_v_button)

        self._undo_button = tool("Undo", "Undo the last edit", self.undo_edit)
        self._undo_button.setEnabled(False)
        layout.addWidget(self._undo_button)

        layout.addStretch(1)

        self._zoom_label = QLabel("")
        self._zoom_label.setObjectName("Muted")
        layout.addWidget(self._zoom_label)
        return bar

    def _build_canvas_statusbar(self) -> QWidget:
        """Cursor position and a one-line hint, below the drawing."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 0, 2, 0)

        self._hint_label = QLabel(
            "Scroll to zoom · drag to pan · double-click to fit · "
            "click a contour to select it, a pin for detail"
        )
        self._hint_label.setObjectName("Muted")

        self._coord_label = QLabel("")
        self._coord_label.setObjectName("Coord")
        self._coord_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        layout.addWidget(self._hint_label)
        layout.addStretch(1)
        layout.addWidget(self._coord_label)
        return bar

    def _build_bottom_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("BottomBar")

        self._file_name = QLabel("No file loaded")
        self._file_name.setObjectName("FileName")
        self._file_path = QLabel("")
        self._file_path.setObjectName("FilePath")

        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(self._file_name)
        text.addWidget(self._file_path)

        self._crop_button = QPushButton("Crop image…")
        self._crop_button.clicked.connect(self.crop_image)
        self._json_button = QPushButton("Export JSON")
        self._json_button.clicked.connect(self.export_json)
        self._dxf_button = QPushButton("Export DXF")
        self._dxf_button.clicked.connect(self.export_dxf)
        self._pdf_button = QPushButton("Export PDF")
        self._pdf_button.setObjectName("Primary")
        self._pdf_button.clicked.connect(self.export_pdf)
        self._again_button = QPushButton("Check another file")
        self._again_button.clicked.connect(self.browse)

        for button in (
            self._crop_button,
            self._json_button,
            self._dxf_button,
            self._pdf_button,
            self._again_button,
        ):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setEnabled(False)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(20, 10, 20, 10)
        layout.setSpacing(8)
        layout.addLayout(text)
        layout.addStretch(1)
        layout.addWidget(self._again_button)
        layout.addWidget(self._crop_button)
        layout.addWidget(self._json_button)
        layout.addWidget(self._dxf_button)
        layout.addWidget(self._pdf_button)
        return bar

    # -- state -------------------------------------------------------------- #
    def _show_empty(self) -> None:
        self._pages.setCurrentIndex(0)

    def _show_busy(self) -> None:
        self._pages.setCurrentIndex(1)

    def _show_results(self) -> None:
        self._pages.setCurrentIndex(2)

    # -- opening files ------------------------------------------------------ #
    @Slot()
    def browse(self) -> None:
        """Ask for a file and analyse it."""
        patterns = " ".join(f"*{ext}" for ext in sorted(ACCEPTED))
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a design file",
            self._start_directory(),
            f"Design files ({patterns});;All files (*)",
        )
        if chosen:
            self.analyse(Path(chosen))

    def _start_directory(self) -> str:
        """Last folder used, falling back to the bundled examples."""
        remembered = self._settings.value("last_open_dir", "", type=str)
        if remembered and Path(remembered).is_dir():
            return remembered
        examples = PROJECT_ROOT / "examples"
        return str(examples if examples.is_dir() else Path.home())

    def analyse(self, path: Path) -> None:
        """Start a background analysis of ``path``."""
        if self._worker is not None and self._worker.isRunning():
            return  # one at a time; the buttons are disabled but drops are not

        if path.suffix.lower() not in ACCEPTED:
            self._error(
                "That file type is not supported",
                f"{path.name} is not one of: "
                + ", ".join(sorted(e.upper().lstrip('.') for e in ACCEPTED)),
            )
            return
        if not path.is_file():
            self._error("File not found", str(path))
            return

        self._settings.setValue("last_open_dir", str(path.parent))
        self._file_name.setText(path.name)
        self._file_path.setText(str(path))
        self._busy_title.setText(f"Checking {path.name}")
        self._busy_status.setText("Starting…")
        self._set_actions_enabled(False)
        self._open_button.setEnabled(False)
        self._show_busy()

        self._worker = AnalysisWorker(path, self)
        self._worker.progress.connect(self._busy_status.setText)
        self._worker.succeeded.connect(self._on_success)
        self._worker.failed.connect(self._on_failure)
        self._worker.finished.connect(lambda: self._open_button.setEnabled(True))
        self._worker.start()

    @Slot(object)
    def _on_success(self, result: AnalysisResult) -> None:
        self._result = result
        self._filter = None
        self._undo_stack = []
        self._populate(result)
        self._set_actions_enabled(True)
        self._show_results()

    @Slot(str, str)
    def _on_failure(self, message: str, detail: str) -> None:
        self._result = None
        self._set_actions_enabled(False)
        self._again_button.setEnabled(True)
        self._file_name.setText("No file loaded")
        self._file_path.setText("")
        self._show_empty()
        self._error(message, detail)

    # -- rendering ---------------------------------------------------------- #
    def _populate(self, result: AnalysisResult, *, preserve_view: bool = False) -> None:
        report = result.report

        self._file_name.setText(result.path.name)
        self._file_path.setText(str(result.path))
        self._dial.set_score(report.score.value, report.score.grade)

        line, colour = render.verdict(report)
        self._verdict.setText(line)
        self._verdict.setStyleSheet(f"color: {colour};")

        counts = render.issue_counts(report)
        tally = " · ".join(
            f"{counts[name]} {name}" for name in render.SEVERITY_ORDER if counts.get(name)
        )
        self._tally.setText(tally or "nothing to report")

        warning = render.units_warning(report)
        self._banner.setText(f"⚠  {warning}" if warning else "")
        self._banner.setVisible(bool(warning))

        self._fill_metrics(render.headline_metrics(report))
        self._build_filters(counts)
        self._refresh_issues()
        self._canvas.set_design(
            result.document, report, result.chord_tol, preserve_view=preserve_view
        )
        self._canvas.set_pins_visible(self._pins_toggle.isChecked())
        self._canvas.set_ids_visible(self._ids_toggle.isChecked())
        self._details_view.setPlainText(result.text)
        if not preserve_view:
            self._tabs.setCurrentIndex(0)

    def _fill_metrics(self, metrics: list[tuple[str, str]]) -> None:
        while self._metrics_grid.count():
            item = self._metrics_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for row, (label, value) in enumerate(metrics):
            name = QLabel(label)
            name.setObjectName("Muted")
            amount = QLabel(value)
            amount.setStyleSheet("font-weight: 600;")
            amount.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self._metrics_grid.addWidget(name, row, 0)
            self._metrics_grid.addWidget(amount, row, 1)

    def _build_filters(self, counts: dict[str, int]) -> None:
        """Rebuild the severity chips for the current report."""
        while self._filter_row.count() > 1:  # keep the trailing stretch
            item = self._filter_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        blocking = counts.get("critical", 0) + counts.get("error", 0)
        options: list[tuple[str, tuple[str, ...] | None, int]] = [
            ("All", None, blocking + counts.get("warning", 0)),
            ("Must fix", ("critical", "error"), blocking),
            ("Warnings", ("warning",), counts.get("warning", 0)),
        ]
        if counts.get("info"):
            options.append(("Notes", ("info",), counts["info"]))

        group = QButtonGroup(self)
        group.setExclusive(True)
        for index, (label, severities, count) in enumerate(options):
            chip = QPushButton(f"{label} ({count})")
            chip.setObjectName("Chip")
            chip.setCheckable(True)
            chip.setChecked(index == 0)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(
                lambda _checked=False, s=severities: self._apply_filter(s)
            )
            group.addButton(chip)
            self._filter_row.insertWidget(index, chip)
        self._filter_group = group  # keep alive; QButtonGroup is not parented to layout

    def _apply_filter(self, severities: tuple[str, ...] | None) -> None:
        self._filter = severities
        self._refresh_issues()

    def _refresh_issues(self) -> None:
        if self._result is None:
            return
        self._issues_view.setHtml(
            render.findings_html(self._result.report, self._filter)
        )

    # -- the drawing -------------------------------------------------------- #
    @Slot(object)
    def _on_cursor_moved(self, position) -> None:
        if position is None:
            self._coord_label.setText("")
        else:
            self._coord_label.setText(f"{position[0]:.2f}, {position[1]:.2f} mm")

    @Slot(float)
    def _on_zoom_changed(self, zoom: float) -> None:
        self._zoom_label.setText("fit" if abs(zoom - 1.0) < 0.02 else f"{zoom:.1f}×")  # noqa: RUF001

    @Slot(object, int)
    def _on_finding_picked(self, finding, index: int) -> None:
        """Describe the clicked pin in the status line under the drawing."""
        colour = theme.severity_colour(finding.severity.value)
        self._hint_label.setText(
            f"<b style='color:{colour};'>{finding.code}</b> — {finding.message}"
        )
        self._hint_label.setTextFormat(Qt.TextFormat.RichText)

    @Slot(object)
    def _on_issue_link(self, url) -> None:
        """An issue card was clicked: show that problem on the drawing.

        The link carries the finding's index in the report, which is the same
        index the canvas pinned it under -- no lookup by message text, which
        would break the moment two findings shared wording.
        """
        target = url.toString()
        if not target.startswith(render.FINDING_LINK):
            return
        try:
            index = int(target[len(render.FINDING_LINK):])
        except ValueError:
            return

        self._tabs.setCurrentIndex(1)
        if not self._canvas.focus_finding(index):
            self._hint_label.setText(
                "That problem has no single location on the drawing."
            )
            self._hint_label.setTextFormat(Qt.TextFormat.PlainText)

    # -- editing -------------------------------------------------------------- #
    @Slot(object)
    def _on_path_selected(self, path_id: str | None) -> None:
        self._delete_button.setEnabled(path_id is not None)

    @Slot()
    def delete_selected(self) -> None:
        """Delete the selected contour, if one is selected."""
        if self._result is None:
            return
        path_id = self._canvas.selected_path_id
        if path_id is None:
            return
        self._apply_edit(edits.delete_path(self._result.document, path_id))

    @Slot(str, int, object)
    def _on_node_moved(self, path_id: str, node_index: int, new_pos) -> None:
        if self._result is None:
            return
        new_doc = edits.move_path_node(self._result.document, path_id, node_index, new_pos)
        self._apply_edit(new_doc)

    @Slot(str, int)
    def _on_node_deleted(self, path_id: str, node_index: int) -> None:
        if self._result is None:
            return
        new_doc = edits.delete_node_from_path(self._result.document, path_id, node_index)
        self._apply_edit(new_doc)

    @Slot(str, int, object)
    def _on_node_inserted(self, path_id: str, segment_index: int, split_point) -> None:
        if self._result is None:
            return
        new_doc = edits.insert_node_into_path(self._result.document, path_id, segment_index, split_point)
        self._apply_edit(new_doc)

    @Slot(str, int)
    def _on_segment_erased(self, path_id: str, segment_index: int) -> None:
        if self._result is None:
            return
        new_doc = edits.erase_segment(self._result.document, path_id, segment_index)
        self._apply_edit(new_doc)

    def flip_selected(self, *, vertical: bool) -> None:
        """Mirror the selected contour, or the whole design if none is selected."""
        if self._result is None:
            return
        path_id = self._canvas.selected_path_id
        chord_tol = self._result.chord_tol
        if path_id is not None:
            new_document = edits.mirror_path(
                self._result.document, path_id, vertical=vertical, chord_tol=chord_tol
            )
        else:
            new_document = edits.mirror_document(
                self._result.document, vertical=vertical, chord_tol=chord_tol
            )
        self._apply_edit(new_document)

    @Slot()
    def undo_edit(self) -> None:
        """Restore the document from before the last edit."""
        if not self._undo_stack:
            return
        previous = self._undo_stack.pop()
        self._undo_button.setEnabled(bool(self._undo_stack))
        self._apply_edit(previous, record_undo=False)

    def _push_undo(self, document: Document) -> None:
        self._undo_stack.append(document)
        del self._undo_stack[:-_UNDO_LIMIT]
        self._undo_button.setEnabled(True)

    def _apply_edit(self, new_document: Document, *, record_undo: bool = True) -> None:
        """Re-run analysis on an edited, already-parsed document.

        Deliberately synchronous: `analyze_document` re-runs the analyzers on
        geometry that is already traced/parsed, which is far cheaper than the
        original `AnalysisWorker` run (no file I/O, no image tracing), so this
        stays on the main thread rather than adding a second worker class. If
        this ever proves slow on very large designs, it can move to a
        background worker later using `AnalysisWorker`'s own pattern.
        """
        if self._result is None:
            return
        if record_undo:
            self._push_undo(self._result.document)

        config = load_config()
        engine = GeometryEngine(config=config)
        try:
            report = engine.analyze_document(new_document)
            document, _ = engine.normalise(new_document)
            text = render_report(report, "text", verbose=False)
        except Exception as exc:
            self._error("Could not apply the edit", f"{type(exc).__name__}: {exc}")
            return

        from .preview import render_preview

        try:
            preview_png = render_preview(document, report, config.tolerance.chord)
            preview_error = ""
        except Exception:
            preview_png = None
            preview_error = traceback.format_exc(limit=1).strip().splitlines()[-1]

        self._result = AnalysisResult(
            self._result.path, report, document, config.tolerance.chord, text, preview_png, preview_error
        )
        self._filter = None
        self._populate(self._result, preserve_view=True)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.key() == Qt.Key.Key_Delete and self._canvas.selected_path_id is not None:
            self.delete_selected()
            event.accept()
            return
        super().keyPressEvent(event)

    def _set_actions_enabled(self, enabled: bool) -> None:
        for button in (
            self._json_button,
            self._dxf_button,
            self._pdf_button,
            self._again_button,
            self._flip_h_button,
            self._flip_v_button,
        ):
            button.setEnabled(enabled)
        if enabled:
            self._delete_button.setEnabled(self._canvas.selected_path_id is not None)
            self._undo_button.setEnabled(bool(self._undo_stack))
            is_image = (
                self._result is not None
                and self._result.path.suffix.lower() in ImageReader.extensions
            )
            self._crop_button.setEnabled(is_image)
        else:
            self._delete_button.setEnabled(False)
            self._undo_button.setEnabled(False)
            self._crop_button.setEnabled(False)

    @Slot()
    def crop_image(self) -> None:
        """Open the crop tool on the currently-loaded image, then re-analyse it."""
        if self._result is None:
            return
        dialog = CropDialog(self._result.path, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.cropped_path is not None:
            self.analyse(dialog.cropped_path)

    # -- exporting ---------------------------------------------------------- #
    @Slot()
    def export_json(self) -> None:
        """Save the machine-readable report."""
        if self._result is None:
            return
        destination = self._ask_where("JSON report", "json", "JSON files (*.json)")
        if destination is None:
            return
        self._save(
            lambda: exporters.export_json(self._result.report, destination),
            destination,
        )

    @Slot()
    def export_dxf(self) -> None:
        """Save the analysed geometry as a manufacturing-ready DXF."""
        if self._result is None:
            return
        destination = self._ask_where("DXF file", "dxf", "DXF files (*.dxf)")
        if destination is None:
            return
        self._save(
            lambda: exporters.export_dxf(self._result.document, destination),
            destination,
        )

    @Slot()
    def export_pdf(self) -> None:
        """Save a printable report, drawing included."""
        if self._result is None:
            return
        destination = self._ask_where("PDF report", "pdf", "PDF files (*.pdf)")
        if destination is None:
            return
        self._save(
            lambda: exporters.export_pdf(
                self._result.report,
                self._result.path,
                destination,
                self._result.preview_png,
            ),
            destination,
        )

    def _ask_where(self, what: str, extension: str, filters: str) -> Path | None:
        assert self._result is not None
        folder = self._settings.value("last_save_dir", "", type=str)
        base = Path(folder) if folder and Path(folder).is_dir() else self._result.path.parent
        suggestion = base / f"{exporters.default_stem(self._result.path)}.{extension}"

        chosen, _ = QFileDialog.getSaveFileName(
            self, f"Save {what}", str(suggestion), filters
        )
        if not chosen:
            return None
        destination = Path(chosen)
        if destination.suffix.lower() != f".{extension}":
            destination = destination.with_suffix(f".{extension}")
        self._settings.setValue("last_save_dir", str(destination.parent))
        return destination

    def _save(self, action, destination: Path) -> None:
        """Run an export, reporting failure rather than raising into the event loop."""
        try:
            action()
        except Exception as exc:
            self._error(
                f"Could not save {destination.name}",
                f"{type(exc).__name__}: {exc}\n\n"
                "If the file is already open in another program, close it and try again.",
            )
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("Saved")
        box.setText(f"Saved to {destination.name}")
        box.setInformativeText(str(destination.parent))
        open_folder = box.addButton("Show in folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Done", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() is open_folder:
            self._reveal(destination)

    @staticmethod
    def _reveal(target: Path) -> None:
        """Open Explorer with the file selected."""
        import contextlib
        import subprocess

        with contextlib.suppress(OSError):  # the folder is a convenience, not the job
            subprocess.Popen(["explorer", "/select,", str(target)])

    # -- drag and drop ------------------------------------------------------ #
    def _dropped_path(self, event) -> Path | None:
        """The first accepted design file in a drag, if any."""
        data = event.mimeData()
        if not data.hasUrls():
            return None
        for url in data.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.suffix.lower() in ACCEPTED:
                return path
        return None

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._dropped_path(event) is not None:
            event.acceptProposedAction()
            self._drop_zone.set_hot(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._drop_zone.set_hot(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._drop_zone.set_hot(False)
        path = self._dropped_path(event)
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.analyse(path)

    # -- misc --------------------------------------------------------------- #
    def _error(self, message: str, detail: str = "") -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(APP_NAME)
        box.setText(message)
        if detail:
            box.setInformativeText(detail)
        box.exec()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        super().closeEvent(event)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    """Start the application. Returns the process exit code."""
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("GeometryEngine")
    app.setStyle("Fusion")
    app.setStyleSheet(theme.STYLESHEET)

    icon = ASSETS / "icon.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))

    try:
        window = MainWindow()
    except Exception:
        QMessageBox.critical(
            None, APP_NAME, "The application failed to start.\n\n" + traceback.format_exc()
        )
        return 1

    window.show()

    # A file passed on the command line -- from "Open with", or a shortcut.
    if len(sys.argv) > 1:
        candidate = Path(sys.argv[1])
        if candidate.is_file():
            window.analyse(candidate)

    return app.exec()
