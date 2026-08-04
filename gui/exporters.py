"""Saving a report to disk.

JSON is delegated straight to the engine's own formatter, so an exported file
from the window is byte-identical to ``analyze_design -f json``.  The PDF is
produced by Qt's rich-text engine rather than a print library: the text stays
vector, the preview image is embedded at full resolution, and it costs no extra
dependency.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMarginsF, QSizeF, QUrl
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

from geometry_engine.exporter import write_dxf
from geometry_engine.geometry.shape import Document
from geometry_engine.report.formatter import render
from geometry_engine.report.report import AnalysisReport

from .render import pdf_html

__all__ = ["default_stem", "export_dxf", "export_json", "export_pdf", "export_text"]

#: Printing at screen resolution keeps HTML pixel sizes meaningful; the text is
#: drawn as vectors either way, and the embedded PNG is stored at its own
#: resolution, so nothing is actually rasterised at 96 dpi.
_PDF_DPI = 96
_MARGIN_MM = 14.0


def default_stem(source: Path) -> str:
    """Suggested output name for a given input file."""
    return f"{source.stem}-report"


def export_json(report: AnalysisReport, destination: Path) -> None:
    """Write the machine-readable report."""
    text = render(report, "json", indent=2, sort_keys=True)
    Path(destination).write_text(text, encoding="utf-8")


def export_text(text: str, destination: Path) -> None:
    """Write the console-style report verbatim."""
    Path(destination).write_text(text, encoding="utf-8")


def export_dxf(document: Document, destination: Path) -> None:
    """Write the analysed (normalised) geometry as a manufacturing DXF."""
    write_dxf(document, destination)


def export_pdf(
    report: AnalysisReport,
    source: Path,
    destination: Path,
    preview_png: bytes | None = None,
) -> None:
    """Write a printable report, with the annotated drawing when available.

    Args:
        report: The analysis to print.
        source: The analysed file, named in the header.
        destination: Where to write the PDF.
        preview_png: PNG bytes of the design drawing, or ``None``.

    Raises:
        RuntimeError: If Qt cannot open the destination for writing -- most
            often because the file is already open in a PDF viewer.
    """
    writer = QPdfWriter(str(destination))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(
        QMarginsF(_MARGIN_MM, _MARGIN_MM, _MARGIN_MM, _MARGIN_MM),
        QPageLayout.Unit.Millimeter,
    )
    writer.setResolution(_PDF_DPI)
    writer.setTitle(f"Design report — {source.name}")
    writer.setCreator("Laser-Cut Design Checker")

    document = QTextDocument()
    document.setDocumentMargin(0.0)

    image_url = None
    page_width = writer.width()
    if preview_png:
        image = QImage()
        if image.loadFromData(preview_png, "PNG"):
            image_url = "preview.png"
            document.addResource(
                QTextDocument.ResourceType.ImageResource,
                QUrl(image_url),
                image,
            )

    document.setHtml(
        pdf_html(report, source, image_url=image_url, image_width=page_width)
    )
    document.setPageSize(QSizeF(page_width, writer.height()))
    document.print_(writer)

    if not Path(destination).exists():  # pragma: no cover - depends on the fs
        raise RuntimeError(
            "Qt reported no error but the file was not written. "
            "Is it open in another program, or is the folder read-only?"
        )
