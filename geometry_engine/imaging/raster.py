"""Decode, denoise and threshold a raster image into a binary material mask.

Scope
-----
This module's job ends at a clean binary mask in pixel space plus the transform
that maps pixel coordinates to the internal millimetre/Y-up frame. Everything
after that (contour extraction, primitive fitting) works in that frame and knows
nothing about pixels.

Method selection is by cheap, deterministic heuristics rather than a learned
classifier, matching the "avoid deep neural networks unless necessary" brief:
flat line art and scanned drawings behave differently enough that a single fixed
pipeline underserves one or the other, but a full classifier is not needed to
tell them apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path as FilePath

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from ..config import EngineConfig
from ..exceptions import FileParseError, UnitResolutionError
from ..geometry.primitives import Transform
from ..geometry.shape import DocumentNote
from ..utils.units import Unit, UnitResolution

__all__ = ["RasterResult", "load_and_threshold"]

_MM_PER_INCH = 25.4

#: Kernel used to close small pinholes/notches and remove speckle before contour
#: extraction. 1-2 px at typical tracing resolutions; large enough to remove scan
#: noise, small enough not to erode genuine thin features that the width-repair
#: stage should see and fix deliberately rather than have silently smoothed away.
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass(frozen=True, slots=True)
class RasterResult:
    """Output of decoding and thresholding one image.

    Attributes:
        mask: ``(H, W)`` uint8 array, 255 where material is, 0 elsewhere.
        transform: Maps pixel coordinates ``(col, row)`` to millimetres, Y-up.
        unit_resolution: How the pixel-to-mm scale was established.
        notes: Observations to surface in the document's report (assumed DPI,
            method chosen, oversized image rejected/downscaled).
    """

    mask: NDArray[np.uint8]
    transform: Transform
    unit_resolution: UnitResolution
    notes: tuple[DocumentNote, ...]


def load_and_threshold(file_path: FilePath, config: EngineConfig) -> RasterResult:
    """Decode an image file and reduce it to a binary material mask.

    Args:
        file_path: Path to a PNG/JPEG/WEBP file.
        config: Effective engine configuration; only ``config.imaging`` and
            ``config.units.mode`` are consulted.

    Returns:
        A :class:`RasterResult`.

    Raises:
        FileParseError: The file cannot be decoded, or is empty/oversized.
        UnitResolutionError: In strict unit mode, when the image declares no
            physical size.
    """
    imaging = config.imaging
    notes: list[DocumentNote] = []

    image, dpi = _decode(file_path)

    height_px, width_px = image.shape[:2]
    if max(height_px, width_px) > imaging.max_image_dimension:
        raise FileParseError(
            f"{file_path.name} is {width_px}x{height_px}px, exceeding the "
            f"imaging.max_image_dimension limit of {imaging.max_image_dimension}px. "
            "Downscale the source image before importing."
        )

    resolution = _resolve_unit_resolution(dpi, config, notes)
    scale = resolution.scale_to_mm
    # Flip first (still in pixel units, origin becomes bottom-left), then scale
    # to millimetres -- the same two-step composition svg_reader.py uses for its
    # own Y-down-to-Y-up conversion.
    transform = Transform.scaling(scale).compose(Transform.flip_y(float(height_px)))

    gray = _to_grayscale(image)
    denoised, denoise_method = _denoise(gray)
    equalised = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)

    mask, threshold_method = _threshold(equalised, imaging.fill_polarity)
    mask, removed = _cleanup(mask, scale, imaging.speckle_min_area_mm2)

    if not np.any(mask):
        notes.append(
            DocumentNote(
                code="EMPTY_DOCUMENT",
                severity="critical",
                message="No material was detected in the image",
                detail=(
                    f"After {denoise_method} denoising and {threshold_method} "
                    f"thresholding with fill_polarity={imaging.fill_polarity!r}, "
                    "the mask is empty. The image may be blank, inverted relative "
                    "to the configured polarity, or too low-contrast to threshold."
                ),
            )
        )

    notes.append(
        DocumentNote(
            code="IMAGE_PREPROCESSED",
            severity="info",
            message=f"Denoised with {denoise_method}, thresholded with {threshold_method}",
            detail=(
                f"{removed} small speckle component(s) below "
                f"{imaging.speckle_min_area_mm2:g} mm^2 were removed before tracing."
            ),
        )
    )

    return RasterResult(
        mask=mask,
        transform=transform,
        unit_resolution=resolution,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def _decode(file_path: FilePath) -> tuple[NDArray[np.uint8], tuple[float, float] | None]:
    """Read the file with Pillow, honouring EXIF orientation, flattening alpha.

    Returns:
        ``(bgr_image, dpi)`` where ``dpi`` is ``(x, y)`` if the file declares
        one, else ``None``. Decoding goes through Pillow rather than OpenCV's own
        reader because Pillow's format support (WEBP, EXIF orientation) is more
        complete and its failure modes are clearer exceptions.
    """
    try:
        with Image.open(file_path) as raw:
            raw.load()
            oriented = ImageOps.exif_transpose(raw)
            dpi = _extract_dpi(raw)
            if oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            ):
                background = Image.new("RGB", oriented.size, (255, 255, 255))
                rgba = oriented.convert("RGBA")
                background.paste(rgba, mask=rgba.getchannel("A"))
                converted = background
            else:
                converted = oriented.convert("RGB")
            array = np.asarray(converted)
    except (OSError, ValueError) as exc:
        raise FileParseError(f"Cannot read {file_path.name}: {exc}") from exc

    if array.size == 0:
        raise FileParseError(f"{file_path.name} decoded to an empty image")

    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    return bgr, dpi


def _extract_dpi(image: Image.Image) -> tuple[float, float] | None:
    """Pull a physical resolution out of PNG/JFIF/EXIF metadata, if present."""
    dpi = image.info.get("dpi")
    if dpi and dpi[0] and dpi[1]:
        return float(dpi[0]), float(dpi[1])
    return None


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #
def _resolve_unit_resolution(
    dpi: tuple[float, float] | None,
    config: EngineConfig,
    notes: list[DocumentNote],
) -> UnitResolution:
    """Establish the pixel-to-millimetre scale, declared or assumed.

    Mirrors the declared/assumed split :mod:`geometry_engine.parser.svg_reader`
    uses: a scale computed from file metadata is trustworthy and marked as such;
    a scale invented because the file said nothing is flagged loudly, because
    sending an assumed scale to a laser is the single most expensive mistake this
    whole pipeline can make.
    """
    if dpi is not None and dpi[0] > 0 and dpi[1] > 0:
        # A single scalar scale cannot represent anisotropic DPI; average the two
        # axes rather than distorting the image, and let the eventual analyzer
        # report catch anything that matters at that level of precision.
        average_dpi = (dpi[0] + dpi[1]) / 2.0
        return UnitResolution(
            source_unit=Unit.PIXEL,
            scale_to_mm=_MM_PER_INCH / average_dpi,
            declared=True,
            method="image:metadata-dpi",
            detail=f"Image declares {dpi[0]:g}x{dpi[1]:g} DPI; {average_dpi:g} DPI used.",
        )

    if config.units.mode == "strict":
        raise UnitResolutionError(
            "Image declares no physical DPI. Strict unit mode refuses to guess. "
            "Set units.mode=permissive to analyse with an assumed DPI."
        )

    scale = _MM_PER_INCH / config.imaging.assumed_dpi
    notes.append(
        DocumentNote(
            code="UNITS_ASSUMED",
            severity="warning",
            message=f"Image declares no physical size; assumed {config.imaging.assumed_dpi:g} DPI",
            detail=(
                "Verify the part's physical size before cutting. Set a DPI on the "
                "source image, or pass a known scale, to avoid this assumption."
            ),
        )
    )
    return UnitResolution.assumed(
        Unit.PIXEL,
        scale_to_mm=scale,
        method="image:assumed-dpi",
        detail=f"No DPI metadata; assumed {config.imaging.assumed_dpi:g} DPI.",
    )


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def _to_grayscale(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _denoise(gray: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], str]:
    """Pick median (flat art) or bilateral (textured scans) denoising.

    Heuristic: median-blur the image and look at how much energy that removed.
    Flat line art loses almost nothing to a median blur (edges are already
    clean); a scan with paper grain/pencil noise loses a lot, because the noise
    is exactly what a median filter removes. That residual is a fast, direct
    proxy for "how much did that filter actually correct", proven and computed in
    a single pass rather than run against a classifier.
    """
    quick_median = cv2.medianBlur(gray, 3)
    residual = float(np.mean(np.abs(gray.astype(np.int16) - quick_median.astype(np.int16))))

    if residual > 3.0:
        return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50), "bilateral"
    return cv2.medianBlur(gray, 5), "median"


#: Below this Otsu between-class/total-variance ratio, the histogram is not
#: cleanly two-humped and adaptive thresholding is used instead. A perfectly
#: flat logo on a flat background scores close to 1.0; a scan with lighting
#: falloff smears the histogram into one wide hump and scores much lower.
_BIMODALITY_THRESHOLD = 0.55


def _threshold(gray: NDArray[np.uint8], fill_polarity: str) -> tuple[NDArray[np.uint8], str]:
    """Pick Otsu (clean bimodal histogram) or adaptive (uneven illumination).

    Heuristic: a block-mean-variance test sounds appealing but is fooled by the
    common case this pipeline exists for -- a large flat shape on a flat
    background reads as "high local variance" purely because the shape is big,
    even though the histogram is a textbook two-spike distribution Otsu handles
    perfectly. Otsu's own between-class variance, normalised by total variance,
    measures the thing that actually matters (how cleanly separated the two
    classes are) rather than a proxy for it.
    """
    binary_flag = cv2.THRESH_BINARY_INV if fill_polarity == "dark" else cv2.THRESH_BINARY

    if _bimodality_score(gray) >= _BIMODALITY_THRESHOLD:
        _, mask = cv2.threshold(gray, 0, 255, binary_flag | cv2.THRESH_OTSU)
        return mask, "otsu"

    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        binary_flag,
        blockSize=51,
        C=10,
    )
    return mask, "adaptive"


def _bimodality_score(gray: NDArray[np.uint8]) -> float:
    """Otsu's maximum between-class variance, normalised to ``[0, 1]``."""
    histogram, _ = np.histogram(gray, bins=256, range=(0, 256))
    counts = histogram.astype(np.float64)
    total = counts.sum()
    if total <= 0.0:
        return 0.0

    probability = counts / total
    levels = np.arange(256, dtype=np.float64)
    weight_below = np.cumsum(probability)
    mean_cumulative = np.cumsum(probability * levels)
    grand_mean = mean_cumulative[-1]

    valid = (weight_below > 1e-9) & (weight_below < 1.0 - 1e-9)
    between_class = np.zeros_like(weight_below)
    between_class[valid] = (
        (grand_mean * weight_below[valid] - mean_cumulative[valid]) ** 2
    ) / (weight_below[valid] * (1.0 - weight_below[valid]))

    total_variance = float(np.sum(probability * (levels - grand_mean) ** 2))
    if total_variance <= 1e-9:
        return 1.0
    return float(np.max(between_class) / total_variance)


def _cleanup(
    mask: NDArray[np.uint8], scale_to_mm: float, min_area_mm2: float
) -> tuple[NDArray[np.uint8], int]:
    """Morphological cleanup plus a connected-component speckle floor.

    Returns:
        ``(cleaned_mask, components_removed)``.
    """
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _MORPH_KERNEL)

    min_area_px = min_area_mm2 / (scale_to_mm * scale_to_mm) if scale_to_mm > 0 else 0.0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    cleaned = np.zeros_like(closed)
    removed = 0
    for label in range(1, count):  # label 0 is the background
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area_px:
            removed += 1
            continue
        cleaned[labels == label] = 255

    return cleaned, removed
