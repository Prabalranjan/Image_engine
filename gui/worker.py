"""Background analysis.

Parsing and analysing a large DXF takes long enough to freeze a window, so it
runs on a worker thread and reports back through signals.  The preview is drawn
on the same thread for the same reason -- matplotlib's Agg backend is happy off
the GUI thread as long as nothing touches Qt from here, and nothing does: the
worker only emits plain objects.
"""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from geometry_engine.config import load_config
from geometry_engine.engine import GeometryEngine
from geometry_engine.report.formatter import render
from geometry_engine.report.report import AnalysisReport

__all__ = ["AnalysisResult", "AnalysisWorker"]


class AnalysisResult:
    """Everything the window needs to display one analysis.

    Attributes:
        path: The analysed file.
        report: The engine's report.
        text: The full console-style report, shown on the Details tab.
        preview_png: The annotated drawing, or ``None`` if it could not be
            rendered. A failed drawing must never lose the analysis, so it is
            reported as absent rather than as an error.
        preview_error: Why the drawing is missing, for the placeholder text.
    """

    def __init__(
        self,
        path: Path,
        report: AnalysisReport,
        text: str,
        preview_png: bytes | None,
        preview_error: str = "",
    ) -> None:
        self.path = path
        self.report = report
        self.text = text
        self.preview_png = preview_png
        self.preview_error = preview_error


class AnalysisWorker(QThread):
    """Runs one file through the engine and renders its preview.

    Signals:
        succeeded: Emitted with an :class:`AnalysisResult`.
        failed: Emitted with (message, detail) when the file cannot be analysed.
        progress: Emitted with a short status line for the busy screen.
    """

    succeeded = Signal(object)
    failed = Signal(str, str)
    progress = Signal(str)

    def __init__(self, path: Path, parent=None) -> None:
        super().__init__(parent)
        self._path = Path(path)

    def run(self) -> None:
        try:
            self.progress.emit(f"Reading {self._path.name}…")
            config = load_config()
            report = GeometryEngine(config=config).analyze(self._path)

            self.progress.emit("Writing the report…")
            text = render(report, "text", verbose=False)

            self.progress.emit("Drawing the design…")
            preview, preview_error = self._draw(report, config)
        except Exception as exc:
            self.failed.emit(
                f"Could not analyse {self._path.name}",
                f"{type(exc).__name__}: {exc}",
            )
            return

        self.succeeded.emit(
            AnalysisResult(self._path, report, text, preview, preview_error)
        )

    def _draw(self, report: AnalysisReport, config) -> tuple[bytes | None, str]:
        """Render the preview, downgrading any failure to a missing image."""
        from .preview import render_preview

        try:
            return render_preview(self._path, report, config), ""
        except Exception:
            return None, traceback.format_exc(limit=1).strip().splitlines()[-1]
