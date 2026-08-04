"""Input parsers: the only layer permitted to know about file formats.

Importing this package registers every bundled parser with the default
:class:`~geometry_engine.parser.base.ParserRegistry`, so callers need only::

    from geometry_engine.parser import load_document
    document = load_document(Path("part.dxf"), config)

Adding a format means adding a module here and decorating the class with
``@register_parser``; nothing else in the engine changes.
"""

from __future__ import annotations

from pathlib import Path as FilePath

from ..config import EngineConfig
from ..exceptions import ParserError
from ..geometry.shape import Document
from .base import (
    DocumentParser,
    ParserRegistry,
    get_parser_for,
    register_parser,
    registry,
    supported_extensions,
)
from .dxf_reader import DxfReader
from .image_reader import ImageReader
from .svg_reader import SvgReader

__all__ = [
    "DocumentParser",
    "DxfReader",
    "ImageReader",
    "ParserRegistry",
    "SvgReader",
    "get_parser_for",
    "load_document",
    "register_parser",
    "registry",
    "supported_extensions",
]


def load_document(file_path: FilePath | str, config: EngineConfig) -> Document:
    """Read any supported file into the internal representation.

    Args:
        file_path: Path to an SVG or DXF file.
        config: Effective engine configuration.

    Returns:
        A document normalised to millimetres with Y increasing upwards.

    Raises:
        ParserError: If the file is missing, unsupported, or malformed.
    """
    path = FilePath(file_path)
    if not path.is_file():
        raise ParserError(f"Input file not found: {path}")
    return get_parser_for(path).parse(path, config)
