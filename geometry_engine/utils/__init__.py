"""Cross-cutting utilities: units, tolerance predicates, geometric hashing.

Nothing in this subpackage may import from :mod:`geometry_engine.geometry`,
:mod:`geometry_engine.parser` or :mod:`geometry_engine.analyzers`.  Keeping the
dependency arrow one-way is what allows the tolerance and unit policy to be
reused by future subsystems (repair, nesting, export) without circular imports.
"""

from __future__ import annotations

from .formatting import format_duration, format_length
from .hashing import canonical_polyline_key, content_digest, quantised_point_key
from .tolerance import (
    angle_between,
    is_close,
    is_zero,
    normalise_angle,
    points_close,
    quantise,
    signed_angle_difference,
)
from .units import DXF_INSUNITS, Unit, UnitResolution, parse_svg_length, to_millimetres

__all__ = [
    "DXF_INSUNITS",
    "Unit",
    "UnitResolution",
    "angle_between",
    "canonical_polyline_key",
    "content_digest",
    "format_duration",
    "format_length",
    "is_close",
    "is_zero",
    "normalise_angle",
    "parse_svg_length",
    "points_close",
    "quantise",
    "quantised_point_key",
    "signed_angle_difference",
    "to_millimetres",
]
