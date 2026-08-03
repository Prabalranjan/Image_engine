"""Desktop front end for the geometry engine.

A thin presentation layer: it drives :mod:`geometry_engine` and renders the
resulting :class:`~geometry_engine.report.report.AnalysisReport`.  No analysis
logic lives here, so the GUI can never disagree with the CLI.

Run it with ``python -m gui`` from the project root.
"""

from __future__ import annotations

__all__ = ["main"]

APP_NAME = "Laser-Cut Design Checker"
APP_VERSION = "1.0.0"


def main() -> int:
    """Entry point. Imported lazily so ``python -m gui`` stays cheap to import."""
    from .app import main as _main

    return _main()
