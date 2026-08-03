"""``analyze_design`` — the command-line entry point.

Design notes
------------
**The CLI is a thin adapter.**  It parses arguments, builds an
:class:`~geometry_engine.engine.GeometryEngine`, and renders.  It contains no
geometry, no thresholds and no analysis logic, so the engine stays equally usable
from a web service, a notebook or a future AI agent.

**Exit codes are meaningful**, so this can gate a production pipeline without the
caller parsing text::

    0  analysed; no error-level findings
    1  analysed; error or critical findings present
    2  could not analyse (bad file, unsupported format, bad configuration)

**Configuration is layered on the command line too.**  ``--config`` supplies a
shop or machine profile; ``--set`` overrides a single threshold for one run.
Neither requires editing the packaged defaults.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .analyzers import describe_registry
from .config import EngineConfig, load_config, parse_override
from .engine import GeometryEngine
from .exceptions import ConfigurationError, GeometryEngineError, ParserError
from .logging_setup import configure_logging, get_logger
from .parser import supported_extensions
from .report.formatter import available_formats, get_formatter

__all__ = ["build_parser", "main"]

_log = get_logger(__name__)

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_FAILURE = 2


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Exposed separately from :func:`main` so tests can assert on argument parsing
    without executing an analysis, and so documentation can be generated from it.
    """
    parser = argparse.ArgumentParser(
        prog="analyze_design",
        description=(
            "Analyse an SVG or DXF design for laser-cut manufacturability and "
            "produce a detailed report."
        ),
        epilog=(
            "Exit codes: 0 = clean, 1 = errors found, 2 = could not analyse.\n"
            f"Supported inputs: {', '.join(supported_extensions())}"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="SVG or DXF file to analyse",
    )
    parser.add_argument(
        "-f",
        "--format",
        default="text",
        choices=available_formats(),
        help="output format (default: text)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="write the report to a file instead of stdout",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        help="YAML file layered over the packaged defaults (machine/material profile)",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        dest="overrides",
        help=(
            "override one configuration value, e.g. "
            "--set analysis.thin_features.min_thickness=2.0 (repeatable)"
        ),
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="ANALYZER",
        help="run only these analyzers, plus their dependencies (repeatable)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="include diagnostics and per-analyzer timings",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress the report; use the exit code only",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="engine log level (default: from configuration)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="refuse to analyse files whose real-world units cannot be determined",
    )
    parser.add_argument(
        "--fail-on",
        default="error",
        choices=["never", "warning", "error", "critical"],
        help="severity at which to exit non-zero (default: error)",
    )
    parser.add_argument(
        "--list-analyzers",
        action="store_true",
        help="list the registered analyzers in execution order and exit",
    )
    parser.add_argument(
        "--dump-config",
        action="store_true",
        help="print the effective configuration as YAML and exit",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"geometry-engine {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument list, defaulting to :data:`sys.argv`.

    Returns:
        A process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _load_configuration(args)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    configure_logging(
        level=args.log_level or ("DEBUG" if args.verbose else config.logging.level),
        fmt=config.logging.format,
    )

    if args.list_analyzers:
        _print_analyzers()
        return EXIT_OK

    if args.dump_config:
        _print_config(config)
        return EXIT_OK

    if args.file is None:
        parser.print_usage(sys.stderr)
        print("analyze_design: a file argument is required", file=sys.stderr)
        return EXIT_FAILURE

    try:
        engine = GeometryEngine(config=config)
        report = engine.analyze(args.file, only=args.only)
    except ParserError as exc:
        print(f"Cannot analyse {args.file}: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except GeometryEngineError as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except Exception as exc:
        _log.exception("Unhandled error")
        print(f"Internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    if not args.quiet:
        rendered = _render(report, args)
        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
            print(f"Report written to {args.output}", file=sys.stderr)
        else:
            print(rendered)

    return _exit_code(report, args.fail_on)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_configuration(args: argparse.Namespace) -> EngineConfig:
    """Resolve defaults, an optional user file, and ``--set`` overrides."""
    overrides: dict = {}
    for expression in args.overrides:
        overrides = _deep_update(overrides, parse_override(expression))
    if args.strict:
        overrides = _deep_update(overrides, {"units": {"mode": "strict"}})
    return load_config(args.config, overrides or None)


def _deep_update(base: dict, overlay: dict) -> dict:
    """Merge two nested mappings, used to combine repeated ``--set`` flags."""
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _render(report, args: argparse.Namespace) -> str:
    """Render the report in the requested format."""
    if args.format == "text":
        return get_formatter("text", verbose=args.verbose).format(report)
    return get_formatter(args.format).format(report)


def _exit_code(report, fail_on: str) -> int:
    """Map findings to an exit code according to ``--fail-on``."""
    from .report.report import Severity

    if fail_on == "never":
        return EXIT_OK
    threshold = Severity.parse(fail_on)
    return EXIT_FINDINGS if report.at_least(threshold) else EXIT_OK


def _print_analyzers() -> None:
    """List registered analyzers in the order they will execute."""
    print("Registered analyzers, in execution order:")
    print()
    for name, description in describe_registry():
        print(f"  {name:<22} {description}")
    print()
    print("Use --only NAME to run a subset; dependencies are added automatically.")


def _print_config(config: EngineConfig) -> None:
    """Print the fully resolved configuration."""
    import yaml

    print(yaml.safe_dump(config.to_mapping(), sort_keys=False, default_flow_style=False))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
