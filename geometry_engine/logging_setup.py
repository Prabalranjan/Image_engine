"""Logging configuration for the geometry engine.

The package follows the library convention: modules obtain loggers via
:func:`get_logger` and never configure handlers themselves.  Only an
*application* — the CLI, or a future service — calls :func:`configure_logging`.
This keeps the engine embeddable: importing it into someone else's application
must not hijack their logging setup.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

_ROOT_NAME = "geometry_engine"
_NULL_HANDLER_INSTALLED = False


def get_logger(name: str) -> logging.Logger:
    """Return the engine logger for a module.

    Args:
        name: Usually ``__name__``.  A leading ``geometry_engine.`` is kept so
            the hierarchy mirrors the package layout and callers can silence a
            single subsystem (e.g. ``logging.getLogger("geometry_engine.parser")``).
    """
    global _NULL_HANDLER_INSTALLED
    if not _NULL_HANDLER_INSTALLED:
        logging.getLogger(_ROOT_NAME).addHandler(logging.NullHandler())
        _NULL_HANDLER_INSTALLED = True
    return logging.getLogger(name if name.startswith(_ROOT_NAME) else f"{_ROOT_NAME}.{name}")


def configure_logging(level: str = "WARNING", fmt: str | None = None) -> None:
    """Attach a stderr handler to the engine logger. Call from applications only.

    Args:
        level: Standard level name (``DEBUG``/``INFO``/``WARNING``/``ERROR``).
        fmt: Optional :mod:`logging` format string.
    """
    logger = logging.getLogger(_ROOT_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.WARNING))

    # Replace any handler we previously installed so repeat calls do not
    # duplicate output (common when a test suite reconfigures per-test).
    for handler in list(logger.handlers):
        if getattr(handler, "_geometry_engine_handler", False):
            logger.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt or "%(levelname)-8s %(name)-38s %(message)s"))
    handler._geometry_engine_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.propagate = False


@contextmanager
def log_duration(logger: logging.Logger, label: str, enabled: bool = True) -> Iterator[None]:
    """Log the wall-clock duration of a block at INFO level.

    Used by the pipeline to profile analyzers.  Kept as a context manager rather
    than a decorator so it can wrap partial work inside a method.

    Args:
        logger: Destination logger.
        label: Human-readable name of the timed operation.
        enabled: When ``False`` the timer is skipped entirely (no clock reads).
    """
    if not enabled:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("%s took %.1f ms", label, (time.perf_counter() - start) * 1000.0)
