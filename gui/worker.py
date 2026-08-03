"""Background analysis.

Parsing and analysing a large DXF takes long enough to freeze a window, so it
runs on a worker thread and reports back through signals.  The preview is drawn
on the same thread for the same reason -- matplotlib's Agg backend is happy off
the GUI thread as long as nothing touches Qt from here, and nothing does: the
worker only emits plain data.

The file is parsed once and normalised once, and the resulting document is what
both the report and every drawing are built from.  That is not an optimisation:
normalisation welds separate entities into continuous contours, and a picture
drawn from the raw parse contradicts the report it sits next to.
"""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from geometry_engine.config import EngineConfig, load_config
from geometry_engine.engine import GeometryEngine
from geometry_engine.geometry.shape import Document
from geometry_engine.report.formatter import render
from geometry_engine.report.report import AnalysisReport

__all__ = ["AnalysisResult", "AnalysisWorker"]


class AnalysisResult:
    """Everything the window needs to display one analysis.

    Attributes:
        path: The analysed file.
        report: The engine's report.
        document: The normalised geometry the report describes, for drawing.
        chord_tol: Flattening tolerance used, so every drawing matches the
            measurements.
        text: The full console-style report, shown on the Details tab.
        preview_png: The annotated drawing for the PDF, or ``None`` if it could
            not be rendered. A failed drawing must never lose the analysis, so
            it is reported as absent rather than as an error.
        preview_error: Why the drawing is missing, for the placeholder text.
    """

    def __init__(
        self,
        path: Path,
        report: AnalysisReport,
        document: Document,
        chord_tol: float,
        text: str,
        preview_png: bytes | None,
        preview_error: str = "",
    ) -> None:
        self.path = path
        self.report = report
        self.document = document
        self.chord_tol = chord_tol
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
            engine = GeometryEngine(config=config)
            raw = engine.parse(self._path)

            self.progress.emit("Checking it…")
            # analyze_document normalises internally and records what changed as
            # findings; normalise() is idempotent, so asking for the same
            # geometry again to draw it costs a weld and changes no output.
            report = engine.analyze_document(raw)
            document, _ = engine.normalise(raw)

            self.progress.emit("Writing the report…")
            text = render(report, "text", verbose=False)

            self.progress.emit("Drawing the design…")
            preview, preview_error = self._draw(document, report, config)
        except Exception as exc:
            self.failed.emit(
                f"Could not analyse {self._path.name}",
                f"{type(exc).__name__}: {exc}",
            )
            return

        self.succeeded.emit(
            AnalysisResult(
                self._path,
                report,
                document,
                config.tolerance.chord,
                text,
                preview,
                preview_error,
            )
        )

    def _draw(
        self, document: Document, report: AnalysisReport, config: EngineConfig
    ) -> tuple[bytes | None, str]:
        """Render the PDF preview, downgrading any failure to a missing image."""
        from .preview import render_preview

        try:
            return render_preview(document, report, config.tolerance.chord), ""
        except Exception:
            return None, traceback.format_exc(limit=1).strip().splitlines()[-1]
