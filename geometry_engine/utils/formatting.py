"""Human-readable rendering of physical quantities.

Lives in :mod:`geometry_engine.utils` rather than beside the analyzer that first
needed it, because both the ``cut_length`` analyzer (which records a formatted
duration as a metric) and the report formatters (which render times in three
output formats) need the identical function.

Putting it in either of those would create a dependency from ``report`` up into
``analyzers``, inverting the layering the package is built on — and it is exactly
the kind of small, innocuous-looking import that quietly turns a layered design
into a ball of mud.
"""

from __future__ import annotations

import math

__all__ = ["format_duration", "format_length"]


def format_duration(seconds: float) -> str:
    """Render a duration as ``1h 04m 09s`` / ``4m 09s`` / ``9.4s``.

    Machine time is read by a human planning a shift, so hours and minutes are
    far more useful than a raw second count.

    Args:
        seconds: Duration in seconds. Negative or non-finite values render ``-``.

    Returns:
        A compact, human-readable duration.
    """
    if not math.isfinite(seconds) or seconds < 0.0:
        return "-"
    if seconds < 60.0:
        return f"{seconds:.1f}s"

    total = round(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def format_length(millimetres: float) -> str:
    """Render a length in the most readable unit for its magnitude.

    Cut lengths span five orders of magnitude — a 2 mm hole and a 40 m toolpath
    appear in the same report — and reading ``41283.44 mm`` is needless work for
    the operator.

    Args:
        millimetres: Length in millimetres.

    Returns:
        The length with an appropriate unit suffix.
    """
    if not math.isfinite(millimetres):
        return "-"
    magnitude = abs(millimetres)
    if magnitude >= 1000.0:
        return f"{millimetres / 1000.0:.3f} m"
    return f"{millimetres:.2f} mm"
