"""End-to-end pipeline, report model, formatters, configuration and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path as FilePath

import pytest

from geometry_engine import __version__
from geometry_engine.cli import EXIT_FAILURE, EXIT_FINDINGS, EXIT_OK, main
from geometry_engine.config import EngineConfig, load_config, parse_override
from geometry_engine.engine import GeometryEngine, analyze_file
from geometry_engine.exceptions import ConfigurationError
from geometry_engine.report.formatter import (
    JsonFormatter,
    MarkdownFormatter,
    TextFormatter,
    available_formats,
    get_formatter,
)
from geometry_engine.report.report import (
    SCHEMA_VERSION,
    Finding,
    Severity,
    sort_findings,
)


# --------------------------------------------------------------------------- #
class TestConfiguration:
    def test_defaults_load(self) -> None:
        config = load_config()
        assert config.schema_version == 1
        assert config.tolerance.point > 0
        assert config.machine.kerf > 0

    def test_user_file_layers_over_defaults(self, tmp_path: FilePath) -> None:
        path = tmp_path / "shop.yaml"
        path.write_text("machine:\n  kerf: 0.4\n  name: Test machine\n", encoding="utf-8")
        config = load_config(path)
        assert config.machine.kerf == 0.4
        assert config.machine.name == "Test machine"
        # Untouched keys keep their defaults.
        assert config.tolerance.point == load_config().tolerance.point

    def test_overrides_layer_last(self, tmp_path: FilePath) -> None:
        path = tmp_path / "shop.yaml"
        path.write_text("machine:\n  kerf: 0.4\n", encoding="utf-8")
        config = load_config(path, {"machine": {"kerf": 0.9}})
        assert config.machine.kerf == 0.9

    def test_unknown_key_is_rejected_at_load_time(self) -> None:
        """A typo must fail once, loudly, not inside an analyzer at runtime."""
        with pytest.raises(ConfigurationError, match="Unknown configuration key"):
            load_config(overrides={"analysis": {"tiny_hole": {"min_diameter": 1.0}}})

    def test_invalid_values_are_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            load_config(overrides={"tolerance": {"point": -1.0}})
        with pytest.raises(ConfigurationError):
            load_config(overrides={"machine": {"cut_speed": 0.0}})
        with pytest.raises(ConfigurationError):
            load_config(overrides={"units": {"mode": "sloppy"}})

    def test_simplify_tolerance_must_not_exceed_point_tolerance(self) -> None:
        with pytest.raises(ConfigurationError, match="simplify"):
            load_config(overrides={"tolerance": {"simplify": 1.0}})

    def test_missing_file_is_reported(self) -> None:
        with pytest.raises(ConfigurationError, match="not found"):
            load_config("nowhere.yaml")

    def test_parse_override_builds_nested_mappings(self) -> None:
        assert parse_override("a.b.c=1.5") == {"a": {"b": {"c": 1.5}}}
        assert parse_override("a.b=true") == {"a": {"b": True}}
        assert parse_override("a=null") == {"a": None}

    def test_parse_override_rejects_malformed_input(self) -> None:
        with pytest.raises(ConfigurationError):
            parse_override("no_equals_sign")

    def test_round_trips_through_a_mapping(self) -> None:
        config = load_config()
        assert EngineConfig.from_mapping(config.to_mapping()) == config

    def test_effective_cut_speed_applies_the_derating(self) -> None:
        config = load_config()
        assert config.machine.effective_cut_speed == pytest.approx(
            config.machine.cut_speed * config.machine.acceleration_efficiency
        )


class TestReportModel:
    def test_findings_sort_most_severe_first(self) -> None:
        findings = [
            Finding(code="B", severity=Severity.INFO, message="b"),
            Finding(code="A", severity=Severity.CRITICAL, message="a"),
            Finding(code="C", severity=Severity.WARNING, message="c"),
        ]
        assert [f.code for f in sort_findings(findings)] == ["A", "C", "B"]

    def test_severity_ordering(self) -> None:
        assert Severity.INFO < Severity.WARNING < Severity.ERROR < Severity.CRITICAL

    def test_severity_comparisons_are_mutually_consistent(self) -> None:
        """``a < b`` and ``b > a`` must agree.

        ``Severity`` is a :class:`~enum.StrEnum`, so any comparison left
        un-overridden falls back to alphabetical string ordering — under which
        ``critical`` sorts before ``info``, exactly backwards.
        """
        for low, high in [
            (Severity.INFO, Severity.WARNING),
            (Severity.WARNING, Severity.ERROR),
            (Severity.ERROR, Severity.CRITICAL),
            (Severity.INFO, Severity.CRITICAL),
        ]:
            assert low < high
            assert high > low
            assert low <= high
            assert high >= low
            assert not (high < low)
            assert not (low > high)

    def test_severity_parse_is_lenient(self) -> None:
        assert Severity.parse("ERROR") is Severity.ERROR
        assert Severity.parse("nonsense") is Severity.WARNING


class TestEndToEnd:
    def test_svg_analysis_produces_a_complete_report(self, svg_file: FilePath) -> None:
        report = analyze_file(svg_file)
        assert report.schema_version == SCHEMA_VERSION
        assert report.engine_version == __version__
        assert report.units == "mm"
        assert report.source_format == "svg"
        assert report.metric("bounds.width_mm") == pytest.approx(100.0)
        assert report.metric("counts.objects") == 3
        assert 0.0 <= report.score.value <= 100.0

    def test_dxf_lines_are_welded_before_analysis(self, dxf_file: FilePath) -> None:
        """The behaviour that separates "4 open paths" from "1 closed contour"."""
        report = analyze_file(dxf_file)
        assert report.metric("counts.open_paths") == 0
        assert report.metric("counts.closed_paths") == 3
        assert report.by_code("WELD_APPLIED")

    def test_welded_outline_encloses_the_right_area(self, dxf_file: FilePath) -> None:
        import math

        report = analyze_file(dxf_file)
        expected = 100 * 50 - math.pi * 8**2 - (10 * 6 + math.pi * 3**2)
        assert report.metric("topology.material_area_mm2") == pytest.approx(
            expected, rel=1e-3
        )

    def test_a_clean_design_scores_full_marks(self, tmp_path: FilePath) -> None:
        path = tmp_path / "clean.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="10" y="10" width="80" height="80"/>'
            '<circle cx="50" cy="50" r="15"/></svg>',
            encoding="utf-8",
        )
        report = analyze_file(path)
        assert report.score.value == pytest.approx(100.0)
        assert report.score.grade == "Production ready"
        assert not report.has_blocking_issues

    def test_an_island_is_caught_end_to_end(self, tmp_path: FilePath) -> None:
        path = tmp_path / "island.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100"/>'
            '<circle cx="50" cy="50" r="30"/>'
            '<rect x="40" y="40" width="20" height="20"/></svg>',
            encoding="utf-8",
        )
        report = analyze_file(path)
        assert report.by_code("FLOATING_ISLAND")
        assert report.has_blocking_issues
        assert report.score.value <= 70.0

    def test_analysis_is_reproducible(self, dxf_file: FilePath) -> None:
        """Two runs over one file must agree, or diffing revisions is useless."""
        first = analyze_file(dxf_file)
        second = analyze_file(dxf_file)
        assert first.metrics["document.content_hash"] == second.metrics[
            "document.content_hash"
        ]
        assert [f.code for f in first.findings] == [f.code for f in second.findings]
        assert first.score.value == second.score.value

    def test_configuration_changes_the_verdict(self, svg_file: FilePath) -> None:
        strict = load_config(
            overrides={"analysis": {"thin_features": {"min_thickness": 500.0}}}
        )
        assert GeometryEngine(config=strict).analyze(svg_file).by_code("THIN_FEATURE")
        assert not analyze_file(svg_file).by_code("THIN_FEATURE")

    def test_only_runs_a_subset_with_its_dependencies(self, svg_file: FilePath) -> None:
        report = GeometryEngine().analyze(svg_file, only=["floating_islands"])
        assert "islands.count" in report.metrics
        assert "cut.length_mm" not in report.metrics
        assert "validity.self_intersecting_paths" in report.metrics  # a dependency

    def test_timings_are_recorded_for_every_analyzer(self, svg_file: FilePath) -> None:
        report = analyze_file(svg_file)
        assert len(report.timings_ms) >= 10
        assert all(value >= 0.0 for value in report.timings_ms.values())

    def test_unit_provenance_reaches_the_report(
        self, unitless_dxf_file: FilePath
    ) -> None:
        report = analyze_file(unitless_dxf_file)
        assert report.unit_resolution["declared"] is False
        assert report.by_code("UNITS_ASSUMED")

    def test_a_failing_analyzer_does_not_abort_the_run(
        self, svg_file: FilePath, monkeypatch
    ) -> None:
        """A partial report is far more useful to a fabricator than none."""
        from geometry_engine.analyzers.base import registry

        broken = registry.get("tiny_holes")
        assert broken is not None

        def explode(context):
            raise RuntimeError("simulated analyzer defect")

        monkeypatch.setattr(broken, "analyze", explode)
        report = analyze_file(svg_file)
        assert "tiny_holes" in report.skipped_analyzers
        assert report.by_code("ANALYZER_FAILED")
        assert report.metric("cut.length_mm") is not None  # the rest still ran


class TestFormatters:
    def test_all_formats_are_registered(self) -> None:
        assert set(available_formats()) == {"text", "json", "markdown"}

    def test_unknown_format_is_rejected(self) -> None:
        with pytest.raises(KeyError):
            get_formatter("postscript")

    def test_text_report_contains_the_headline_figures(self, svg_file: FilePath) -> None:
        text = TextFormatter().format(analyze_file(svg_file))
        for heading in (
            "DESIGN REPORT",
            "GEOMETRY",
            "MANUFACTURABILITY",
            "MACHINE ESTIMATE",
            "MANUFACTURING SCORE",
            "FINDINGS",
            "RECOMMENDATIONS",
        ):
            assert heading in text
        assert "Width" in text and "100.00 mm" in text

    def test_verbose_text_adds_diagnostics(self, svg_file: FilePath) -> None:
        report = analyze_file(svg_file)
        assert "DIAGNOSTICS" not in TextFormatter().format(report)
        assert "DIAGNOSTICS" in TextFormatter(verbose=True).format(report)

    def test_json_is_valid_and_carries_the_schema_version(
        self, svg_file: FilePath
    ) -> None:
        payload = json.loads(JsonFormatter().format(analyze_file(svg_file)))
        assert payload["schema_version"] == SCHEMA_VERSION
        assert payload["source"]["units"] == "mm"
        assert isinstance(payload["findings"], list)
        assert "score" in payload and "deductions" in payload["score"]

    def test_json_and_text_agree_on_the_score(self, dxf_file: FilePath) -> None:
        """Formatters must never recompute; they render what the report says."""
        report = analyze_file(dxf_file)
        payload = json.loads(JsonFormatter().format(report))
        assert payload["score"]["value"] == pytest.approx(round(report.score.value, 1))
        assert f"{report.score.value:5.1f}" in TextFormatter().format(report)

    def test_markdown_renders_a_table(self, svg_file: FilePath) -> None:
        markdown = MarkdownFormatter().format(analyze_file(svg_file))
        assert markdown.startswith("# Design Report")
        assert "| Property | Value |" in markdown

    def test_recommendations_are_deduplicated(self, tmp_path: FilePath) -> None:
        """40 tiny holes produce 40 findings but exactly one useful instruction."""
        holes = "".join(
            f'<circle cx="{10 + (i % 8) * 10}" cy="{10 + (i // 8) * 10}" r="0.2"/>'
            for i in range(40)
        )
        path = tmp_path / "many.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            f'viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100"/>{holes}'
            "</svg>",
            encoding="utf-8",
        )
        report = analyze_file(path)
        assert len(report.by_code("TINY_HOLE")) >= 30
        assert len(report.recommendations) < 6


class TestCli:
    def test_clean_design_exits_zero(self, tmp_path: FilePath, capsys) -> None:
        path = tmp_path / "clean.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="50mm" height="50mm" '
            'viewBox="0 0 50 50"><rect x="5" y="5" width="40" height="40"/></svg>',
            encoding="utf-8",
        )
        assert main([str(path)]) == EXIT_OK
        assert "DESIGN REPORT" in capsys.readouterr().out

    def test_errors_exit_one(self, tmp_path: FilePath, capsys) -> None:
        path = tmp_path / "island.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100"/>'
            '<circle cx="50" cy="50" r="30"/>'
            '<rect x="40" y="40" width="20" height="20"/></svg>',
            encoding="utf-8",
        )
        assert main([str(path)]) == EXIT_FINDINGS

    def test_fail_on_never_always_exits_zero(self, tmp_path: FilePath, capsys) -> None:
        path = tmp_path / "island.svg"
        path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" '
            'viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100"/>'
            '<circle cx="50" cy="50" r="30"/>'
            '<rect x="40" y="40" width="20" height="20"/></svg>',
            encoding="utf-8",
        )
        assert main([str(path), "--fail-on", "never"]) == EXIT_OK

    def test_missing_file_exits_two(self, capsys) -> None:
        assert main(["no_such_file.dxf"]) == EXIT_FAILURE
        assert "Cannot analyse" in capsys.readouterr().err

    def test_unsupported_format_exits_two(self, tmp_path: FilePath, capsys) -> None:
        path = tmp_path / "design.ai"
        path.write_text("x", encoding="utf-8")
        assert main([str(path)]) == EXIT_FAILURE

    def test_json_output_is_parseable(self, svg_file: FilePath, capsys) -> None:
        main([str(svg_file), "--format", "json"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["schema_version"] == SCHEMA_VERSION

    def test_output_file_is_written(self, svg_file: FilePath, tmp_path: FilePath) -> None:
        target = tmp_path / "report.json"
        main([str(svg_file), "--format", "json", "-o", str(target)])
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert payload["schema_version"] == SCHEMA_VERSION

    def test_set_override_reaches_the_analysis(
        self, svg_file: FilePath, capsys
    ) -> None:
        main([str(svg_file), "--format", "json", "--set", "machine.kerf=0.5"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["metrics"]["machine.kerf_mm"] == 0.5

    def test_bad_override_exits_two(self, svg_file: FilePath, capsys) -> None:
        assert main([str(svg_file), "--set", "nonsense"]) == EXIT_FAILURE
        assert "Configuration error" in capsys.readouterr().err

    def test_strict_mode_rejects_unitless_input(
        self, unitless_svg_file: FilePath, capsys
    ) -> None:
        assert main([str(unitless_svg_file), "--strict"]) == EXIT_FAILURE

    def test_quiet_suppresses_output_but_keeps_the_exit_code(
        self, svg_file: FilePath, capsys
    ) -> None:
        main([str(svg_file), "--quiet"])
        assert capsys.readouterr().out == ""

    def test_list_analyzers(self, capsys) -> None:
        assert main(["--list-analyzers"]) == EXIT_OK
        out = capsys.readouterr().out
        assert "floating_islands" in out and "manufacturing_score" in out

    def test_dump_config(self, capsys) -> None:
        assert main(["--dump-config"]) == EXIT_OK
        assert "machine:" in capsys.readouterr().out

    def test_missing_file_argument_is_reported(self, capsys) -> None:
        assert main([]) == EXIT_FAILURE
        assert "file argument is required" in capsys.readouterr().err

    def test_only_flag(self, svg_file: FilePath, capsys) -> None:
        main([str(svg_file), "--format", "json", "--only", "bounds"])
        payload = json.loads(capsys.readouterr().out)
        assert "bounds.width_mm" in payload["metrics"]
        assert "cut.length_mm" not in payload["metrics"]
