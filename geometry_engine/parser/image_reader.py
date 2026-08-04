"""Raster image -> internal representation.

Delegates entirely to :mod:`geometry_engine.imaging`, which does the actual
decode/trace/fit/repair work. This module's only job is the same one
``SvgReader``/``DxfReader`` do: satisfy the :class:`DocumentParser` contract and
translate the imaging package's own exceptions into the parser layer's.
"""

from __future__ import annotations

from pathlib import Path as FilePath

from ..config import EngineConfig
from ..exceptions import FileParseError, UnitResolutionError
from ..geometry.shape import Document
from ..imaging import build_document_from_image
from .base import DocumentParser, register_parser

__all__ = ["ImageReader"]


@register_parser
class ImageReader(DocumentParser):
    """Reads PNG/JPEG/WEBP files into the internal representation."""

    format_name = "image"
    extensions = (".png", ".jpg", ".jpeg", ".webp")

    def parse(self, file_path: FilePath, config: EngineConfig) -> Document:
        """Trace, fit, and auto-repair a raster image into a document."""
        try:
            return build_document_from_image(file_path, config)
        except (FileParseError, UnitResolutionError):
            raise
        except Exception as exc:  # pragma: no cover - defensive translation
            raise FileParseError(f"Cannot read {file_path.name}: {exc}") from exc
