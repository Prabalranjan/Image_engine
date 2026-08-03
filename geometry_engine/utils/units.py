"""Unit resolution and normalisation.

Why this module exists
----------------------
This is the most important boundary in the engine.  Every downstream number —
minimum web thickness, cut length, machine time, cost — is meaningless unless
the internal geometry is in a known physical unit.

The rule is absolute:

    **Internal geometry is always millimetres, Y-up.**

Parsers are the only components allowed to know about anything else.  They must
resolve the document's real-world scale, apply it, and record what they did in
:class:`UnitResolution` so the report can tell the operator when a unit was
*assumed* rather than *declared*.

The two input formats disagree about almost everything:

============  ==================================  ============================
              SVG                                  DXF
============  ==================================  ============================
Y axis        down (screen coordinates)            up (engineering)
Unit source   ``width``/``height`` + ``viewBox``   ``$INSUNITS`` header code
Default       unitless "user units"                unitless (code 0)
Nesting       arbitrary nested ``transform``       block ``INSERT`` transforms
============  ==================================  ============================
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from ..exceptions import UnitResolutionError

__all__ = [
    "DXF_INSUNITS",
    "Unit",
    "UnitResolution",
    "parse_svg_length",
    "to_millimetres",
]


class Unit(StrEnum):
    """Physical length units the engine can convert from.

    A :class:`~enum.StrEnum`, so a unit round-trips through YAML and JSON as a
    plain lowercase string with no custom encoder.
    """

    MILLIMETRE = "mm"
    CENTIMETRE = "cm"
    METRE = "m"
    INCH = "in"
    FOOT = "ft"
    POINT = "pt"        # 1/72 inch
    PICA = "pc"         # 1/6 inch
    PIXEL = "px"        # CSS pixel: 1/96 inch by definition
    MICROINCH = "uin"
    MIL = "mil"         # 1/1000 inch
    YARD = "yd"
    ANGSTROM = "angstrom"
    NANOMETRE = "nm"
    MICROMETRE = "um"
    DECIMETRE = "dm"
    KILOMETRE = "km"
    MILE = "mi"
    UNITLESS = "unitless"

    @property
    def is_physical(self) -> bool:
        """``True`` when the unit maps to a real-world length."""
        return self is not Unit.UNITLESS


#: Conversion factors to millimetres.  ``UNITLESS`` deliberately has no entry:
#: converting it is a policy decision that belongs to the parser, not to a table.
_TO_MM: dict[Unit, float] = {
    Unit.NANOMETRE: 1e-6,
    Unit.ANGSTROM: 1e-7,
    Unit.MICROMETRE: 1e-3,
    Unit.MILLIMETRE: 1.0,
    Unit.CENTIMETRE: 10.0,
    Unit.DECIMETRE: 100.0,
    Unit.METRE: 1000.0,
    Unit.KILOMETRE: 1_000_000.0,
    Unit.INCH: 25.4,
    Unit.FOOT: 304.8,
    Unit.YARD: 914.4,
    Unit.MILE: 1_609_344.0,
    Unit.MIL: 0.0254,
    Unit.MICROINCH: 2.54e-5,
    Unit.POINT: 25.4 / 72.0,
    Unit.PICA: 25.4 / 6.0,
    Unit.PIXEL: 25.4 / 96.0,
}


#: AutoCAD ``$INSUNITS`` header codes.  Code 0 means "unitless" and is the
#: single most common cause of a DXF being cut at the wrong size in production.
DXF_INSUNITS: dict[int, Unit] = {
    0: Unit.UNITLESS,
    1: Unit.INCH,
    2: Unit.FOOT,
    3: Unit.MILE,
    4: Unit.MILLIMETRE,
    5: Unit.CENTIMETRE,
    6: Unit.METRE,
    7: Unit.KILOMETRE,
    8: Unit.MICROINCH,
    9: Unit.MIL,
    10: Unit.YARD,
    11: Unit.ANGSTROM,
    12: Unit.NANOMETRE,
    13: Unit.MICROMETRE,
    14: Unit.DECIMETRE,
    # 15..20 (dekametre, hectometre, gigametre, astronomical, light year,
    # parsec) are omitted deliberately: they are not plausible for sheet metal
    # and silently accepting them would hide a corrupt header.
}


def to_millimetres(value: float, unit: Unit) -> float:
    """Convert a scalar length to millimetres.

    Args:
        value: Length expressed in ``unit``.
        unit: Source unit; must be physical.

    Returns:
        The equivalent length in millimetres.

    Raises:
        UnitResolutionError: If ``unit`` is :attr:`Unit.UNITLESS` or unsupported.
    """
    factor = _TO_MM.get(unit)
    if factor is None:
        raise UnitResolutionError(
            f"Cannot convert from {unit.value!r} to mm: no physical scale is defined for it."
        )
    return value * factor


#: ``12.7mm`` / ``-3.5e2`` / ``100%`` — the SVG/CSS length grammar we accept.
_LENGTH_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*"
    r"(mm|cm|m|in|ft|pt|pc|px|%)?\s*$"
)

_SVG_UNIT_ALIASES: dict[str, Unit] = {
    "mm": Unit.MILLIMETRE,
    "cm": Unit.CENTIMETRE,
    "m": Unit.METRE,
    "in": Unit.INCH,
    "ft": Unit.FOOT,
    "pt": Unit.POINT,
    "pc": Unit.PICA,
    "px": Unit.PIXEL,
}


def parse_svg_length(text: str | None) -> tuple[float, Unit] | None:
    """Parse an SVG/CSS length such as ``"210mm"`` or ``"1052.36"``.

    Args:
        text: Raw attribute value, or ``None``.

    Returns:
        ``(magnitude, unit)`` where a bare number yields
        :attr:`Unit.UNITLESS`, or ``None`` when the value is absent, empty or a
        percentage.  Percentages are rejected rather than guessed: a root
        ``width="100%"`` carries no absolute information at all, and inventing
        one would produce a confidently wrong physical size.
    """
    if text is None:
        return None
    match = _LENGTH_RE.match(text)
    if match is None:
        return None
    magnitude_text, unit_text = match.groups()
    if unit_text == "%":
        return None
    try:
        magnitude = float(magnitude_text)
    except ValueError:  # pragma: no cover - regex already guarantees this
        return None
    unit = _SVG_UNIT_ALIASES.get(unit_text or "", Unit.UNITLESS)
    return magnitude, unit


@dataclass(frozen=True, slots=True)
class UnitResolution:
    """How a parser established the document's physical scale.

    This is provenance, and it is surfaced in the report.  An operator must be
    able to see the difference between "this file says it is 300 mm wide" and
    "this file said nothing so we assumed 96 dpi", because only one of those is
    safe to send to a machine.

    Attributes:
        source_unit: The unit the source file was expressed in.
        scale_to_mm: Multiplier applied to source coordinates to reach mm.
        declared: ``True`` when the file stated its units unambiguously.
        method: Short machine-readable description of the resolution path,
            e.g. ``"svg:width-attribute"`` or ``"dxf:insunits"``.
        detail: Human-readable explanation for the report.
    """

    source_unit: Unit
    scale_to_mm: float
    declared: bool
    method: str
    detail: str = ""

    @classmethod
    def declared_unit(cls, unit: Unit, method: str, detail: str = "") -> UnitResolution:
        """Build a resolution for a file that stated its units explicitly."""
        return cls(
            source_unit=unit,
            scale_to_mm=to_millimetres(1.0, unit),
            declared=True,
            method=method,
            detail=detail,
        )

    @classmethod
    def assumed(cls, unit: Unit, scale_to_mm: float, method: str, detail: str) -> UnitResolution:
        """Build a resolution for a file whose units had to be guessed."""
        return cls(
            source_unit=unit,
            scale_to_mm=scale_to_mm,
            declared=False,
            method=method,
            detail=detail,
        )

    def describe(self) -> str:
        """One-line summary suitable for the text report."""
        confidence = "declared" if self.declared else "ASSUMED"
        return (
            f"{self.source_unit.value} -> mm (x{self.scale_to_mm:g}) [{confidence}] "
            f"via {self.method}"
        )
