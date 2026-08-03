"""Demonstration of using the engine as a library rather than through the CLI.

Run with::

    python examples/generate_examples.py   # once, to create the input files
    python examples/demo.py

Shows the four things a downstream system (a web service, a quoting tool, or a
future AI module) actually needs from this engine:

1. analysing a file and reading typed results;
2. programmatic access to metrics and findings;
3. reconfiguring for a different machine or material;
4. gating on a threshold, the way a production pipeline would.
"""

from __future__ import annotations

from pathlib import Path

from geometry_engine import GeometryEngine, analyze_file, load_config, render
from geometry_engine.report import Severity

HERE = Path(__file__).parent


def demo_basic_analysis() -> None:
    """Analyse a file and print the operator-facing report."""
    print("=" * 78)
    print("1. Basic analysis")
    print("=" * 78)
    report = analyze_file(HERE / "bracket.dxf")
    print(render(report, "text"))


def demo_programmatic_access() -> None:
    """Read specific numbers and findings without parsing any text."""
    print("=" * 78)
    print("2. Programmatic access")
    print("=" * 78)
    report = analyze_file(HERE / "problem_panel.svg")

    print(f"  Size          : {report.metric('bounds.width_mm'):.1f} x "
          f"{report.metric('bounds.height_mm'):.1f} mm")
    print(f"  Cut length    : {report.metric('cut.length_mm'):.1f} mm")
    print(f"  Machine time  : {report.metric('time.total_formatted')}")
    print(f"  Score         : {report.score.value:.1f} ({report.score.grade})")
    print()

    print("  Findings by severity:")
    for severity, count in report.counts_by_severity().items():
        if count:
            print(f"    {severity:<9} {count}")
    print()

    print("  Blocking issues:")
    for finding in report.at_least(Severity.ERROR)[:5]:
        location = finding.describe_location() or "no location"
        print(f"    [{finding.code}] {finding.message}  @ {location}")
    print()


def demo_machine_profile() -> None:
    """Swap the machine profile and watch the estimate change.

    Nothing here touches geometry code: material and machine are configuration.
    """
    print("=" * 78)
    print("3. Machine profiles")
    print("=" * 78)

    profiles = {
        "2 mm mild steel, 1.5 kW fiber": {},
        "6 mm stainless, slower + wider kerf": {
            "machine": {
                "name": "6mm stainless",
                "kerf": 0.35,
                "cut_speed": 900.0,
                "pierce_time": 1.2,
                "material_thickness": 6.0,
            },
            "analysis": {
                # Thicker material needs a thicker minimum web and larger holes.
                "thin_features": {"min_thickness": 4.0},
                "tiny_holes": {"min_diameter": 6.0},
            },
        },
        "CO2 laser, 3 mm acrylic": {
            "machine": {
                "name": "CO2 acrylic",
                "kerf": 0.2,
                "cut_speed": 1400.0,
                "pierce_time": 0.05,
                "material_thickness": 3.0,
            },
            "analysis": {"thin_features": {"min_thickness": 1.0}},
        },
    }

    for label, overrides in profiles.items():
        config = load_config(overrides=overrides or None)
        report = GeometryEngine(config=config).analyze(HERE / "bracket.dxf")
        print(
            f"  {label:<38} {report.metric('time.total_formatted'):>10}   "
            f"score {report.score.value:5.1f}   "
            f"{len(report.at_least(Severity.ERROR))} error(s)"
        )
    print()


def demo_production_gate() -> None:
    """Use the engine as an acceptance gate, the way a pipeline would."""
    print("=" * 78)
    print("4. Production gate")
    print("=" * 78)

    minimum_score = 85.0
    for name in ("clean_panel.svg", "bracket.dxf", "problem_panel.svg"):
        report = analyze_file(HERE / name)
        accepted = report.score.value >= minimum_score and not report.has_blocking_issues
        verdict = "ACCEPT" if accepted else "REJECT"
        print(f"  {name:<22} score {report.score.value:5.1f}  ->  {verdict}")
        if not accepted:
            for recommendation in report.recommendations[:2]:
                print(f"      - {recommendation}")
    print()


def main() -> None:
    """Run every demonstration."""
    if not (HERE / "bracket.dxf").exists():
        print("Example files are missing. Run: python examples/generate_examples.py")
        return

    demo_basic_analysis()
    demo_programmatic_access()
    demo_machine_profile()
    demo_production_gate()


if __name__ == "__main__":
    main()
