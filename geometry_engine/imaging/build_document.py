"""Wire raster -> contours -> fitting -> repair into one Document.

The public entry point, :func:`build_document_from_image`, is the only thing
:mod:`geometry_engine.parser.image_reader` calls.
"""

from __future__ import annotations

from pathlib import Path as FilePath

import numpy as np

from ..config import EngineConfig
from ..geometry.shape import Document, DocumentNote, Path, PathOrigin
from ..parser.base import PathIdAllocator
from .contours import extract_contours
from .fitting import fit_contour
from .raster import load_and_threshold
from .repair import repair_document

__all__ = ["build_document_from_image"]

#: A contour that fits fewer than this many points cannot bound a meaningful
#: 2-D region; it is almost always a single-pixel speckle survivor.
_MIN_CONTOUR_POINTS = 3


def build_document_from_image(file_path: FilePath, config: EngineConfig) -> Document:
    """Trace, fit, and repair a raster image into a manufacturable Document.

    Args:
        file_path: Path to a PNG/JPEG/WEBP file.
        config: Effective engine configuration.

    Returns:
        A document in millimetres, Y-up, ready for
        :meth:`geometry_engine.engine.GeometryEngine.analyze_document`.

    Raises:
        FileParseError: See :func:`geometry_engine.imaging.raster.load_and_threshold`.
        UnitResolutionError: See the same function.
    """
    raster = load_and_threshold(file_path, config)
    notes: list[DocumentNote] = list(raster.notes)

    raw_contours = extract_contours(raster.mask, raster.transform)
    allocator = PathIdAllocator(prefix="img")
    paths: list[Path] = []
    fit_failures = 0

    for contour in raw_contours:
        if contour.points_mm.shape[0] < _MIN_CONTOUR_POINTS:
            continue
        try:
            segments = fit_contour(contour.points_mm, config)
        except (ValueError, ArithmeticError):
            fit_failures += 1
            continue
        paths.append(
            Path(
                id=allocator.allocate(),
                segments=segments,
                closed=True,
                layer="traced",
                origin=PathOrigin(format="image", entity_type="contour", index=allocator.count),
            )
        )

    if fit_failures:
        notes.append(
            DocumentNote(
                code="IMAGE_CONTOUR_SKIPPED",
                severity="warning",
                message=f"{fit_failures} traced contour(s) could not be fit and were skipped",
                detail="These were almost always degenerate slivers left over from tracing.",
            )
        )

    if not paths:
        notes.append(
            DocumentNote(
                code="EMPTY_DOCUMENT",
                severity="critical",
                message="No cuttable geometry was traced from the image",
            )
        )

    provisional = Document(
        paths=tuple(paths),
        unit_resolution=raster.unit_resolution,
        source_path=str(file_path),
        notes=tuple(notes),
        metadata={"image_size_px": _image_size(raster.mask)},
    )

    if not provisional.paths:
        return provisional

    repaired, repair_notes = repair_document(provisional, config)
    # `repaired` already carries `provisional.notes` forward through every
    # `Document.with_paths` call inside the repair loop; only the notes the
    # loop itself generated need to be appended here.
    return repaired.with_notes(repair_notes)


def _image_size(mask: np.ndarray) -> list[int]:
    height, width = mask.shape[:2]
    return [int(width), int(height)]
