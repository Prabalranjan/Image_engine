"""Raster image to :class:`~geometry_engine.geometry.shape.Document` pipeline.

Consumed by :class:`geometry_engine.parser.image_reader.ImageReader`. Nothing
outside this package is allowed to know that OpenCV or Pillow exist -- the same
boundary discipline :mod:`geometry_engine.parser` already applies to SVG/DXF.
"""

from __future__ import annotations

from .build_document import build_document_from_image

__all__ = ["build_document_from_image"]
