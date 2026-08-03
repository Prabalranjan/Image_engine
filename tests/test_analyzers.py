"""Tests for the analyzer framework and each individual analyzer.

Every analyzer is exercised on synthetic geometry whose correct answer is known
in advance, so a failure points at the analyzer rather than at a fixture file.
"""

from __future__ import annotations

import math

import pytest

from geometry_engine.analyzers import registry
from geometry_engine.analyzers.base import (
    AnalysisContext,
    Analyzer,
    AnalyzerRegistry,
    AnalyzerResult,
)
from geometry_engine.analyzers.bounds import BoundsAnalyzer
from geometry_engine.analyzers.connectivity import ConnectivityAnalyzer
from geometry_engine.analyzers.cut_length import CutLengthAnalyzer
from geometry_engine.analyzers.duplicate_paths import DuplicatePathAnalyzer
from geometry_engine.analyzers.floating_islands import FloatingIslandAnalyzer
from geometry_engine.analyzers.manufacturing_score import compute_score
from geometry_engine.analyzers.open_paths import OpenPathAnalyzer
from geometry_engine.analyzers.thin_features import MinGapAnalyzer, ThinFeatureAnalyzer
from geometry_engine.analyzers.tiny_holes import TinyHoleAnalyzer
from geometry_engine.analyzers.validity import ValidityAnalyzer
from geometry_engine.config import load_config
from geometry_engine.exceptions import DependencyError
from geometry_engine.geometry.shape import PathIntent
from geometry_engine.report.report import Finding, Severity

from .conftest import circle, document, polyline, rectangle


def context_for(doc, config=None) -> AnalysisContext:
    """Build an analysis context for a synthetic document."""
    return AnalysisContext(document=doc, config=config or load_config())


def run(analyzer: Analyzer, doc, config=None) -> AnalyzerResult:
    """Run one analyzer, first satisfying its declared dependencies."""
    ctx = context_for(doc, config)
    for dependency in analyzer.requires:
        found = registry.get(dependency)
        if found is not None:
            ctx.record(dependency, found.analyze(ctx))
    result = analyzer.analyze(ctx)
    ctx.record(analyzer.name, result)
    return result


def codes(result: AnalyzerResult) -> set[str]:
    """The set of finding codes a result produced."""
    return {finding.code for finding in result.findings}


# --------------------------------------------------------------------------- #
class TestRegistryOrdering:
    def test_dependencies_precede_dependants(self) -> None:
        ordered = [analyzer.name for analyzer in registry.resolve()]
        assert ordered.index("validity") < ordered.index("floating_islands")
        assert ordered.index("validity") < ordered.index("tiny_holes")
        assert ordered[-1] == "manufacturing_score"

    def test_ordering_is_deterministic(self) -> None:
        """Identical inputs must yield byte-identical reports across runs."""
        first = [a.name for a in registry.resolve()]
        second = [a.name for a in registry.resolve()]
        assert first == second

    def test_selection_pulls_in_dependencies(self) -> None:
        names = {a.name for a in registry.resolve(["floating_islands"])}
        assert names == {"validity", "floating_islands"}

    def test_unknown_analyzer_is_rejected(self) -> None:
        with pytest.raises(DependencyError):
            registry.resolve(["no_such_analyzer"])

    def test_cycles_are_detected(self) -> None:
        class A(Analyzer):
            name = "cycle_a"
            requires = ("cycle_b",)

            def analyze(self, context: AnalysisContext) -> AnalyzerResult:
                return AnalyzerResult()

        class B(Analyzer):
            name = "cycle_b"
            requires = ("cycle_a",)

            def analyze(self, context: AnalysisContext) -> AnalyzerResult:
                return AnalyzerResult()

        isolated = AnalyzerRegistry()
        isolated.register(A())
        isolated.register(B())
        with pytest.raises(DependencyError, match="cycle"):
            isolated.resolve()

    def test_unnamed_analyzer_is_rejected(self) -> None:
        class Nameless(Analyzer):
            def analyze(self, context: AnalysisContext) -> AnalyzerResult:
                return AnalyzerResult()

        with pytest.raises(DependencyError):
            AnalyzerRegistry().register(Nameless())


class TestAnalysisContextCaching:
    def test_derived_geometry_is_computed_once(self, simple_plate) -> None:
        ctx = context_for(simple_plate)
        assert ctx.topology is ctx.topology
        assert ctx.material is ctx.material
        assert ctx.line_index is ctx.line_index

    def test_cut_paths_exclude_construction_geometry(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="cut"),
            rectangle(20, 0, 10, 10, path_id="guide", intent=PathIntent.GUIDE),
        )
        assert {p.id for p in context_for(doc).cut_paths} == {"cut"}


class TestBounds:
    def test_reports_extents_and_counts(self, simple_plate) -> None:
        metrics = run(BoundsAnalyzer(), simple_plate).metrics
        assert metrics["bounds.width_mm"] == pytest.approx(100.0)
        assert metrics["bounds.height_mm"] == pytest.approx(60.0)
        assert metrics["counts.objects"] == 2
        assert metrics["counts.closed_paths"] == 2
        assert metrics["counts.open_paths"] == 0

    def test_empty_document_is_critical(self, mm_resolution) -> None:
        from geometry_engine.geometry.shape import Document

        empty = Document(paths=(), unit_resolution=mm_resolution)
        assert "EMPTY_DOCUMENT" in codes(run(BoundsAnalyzer(), empty))

    def test_collapsed_design_is_flagged(self) -> None:
        doc = document(polyline([(0, 0), (100, 0)], path_id="flat"))
        assert "DEGENERATE_EXTENT" in codes(run(BoundsAnalyzer(), doc))

    def test_layer_breakdown(self, simple_plate) -> None:
        assert run(BoundsAnalyzer(), simple_plate).metrics["layers"] == {"CUT": 2}


class TestValidity:
    def test_clean_geometry_produces_nothing(self, simple_plate) -> None:
        assert codes(run(ValidityAnalyzer(), simple_plate)) == set()

    def test_self_intersection_is_reported(self) -> None:
        bowtie = polyline([(0, 0), (10, 10), (10, 0), (0, 10)], path_id="x", closed=True)
        result = run(ValidityAnalyzer(), document(bowtie))
        assert "SELF_INTERSECTION" in codes(result)
        assert result.metrics["validity.geometry_reliable"] is False

    def test_acute_corner_is_reported(self) -> None:
        # A genuine spike: the tip at (25, 30) is 20 mm from a base only 1 mm
        # wide, giving an included angle of about 2.9 degrees.
        spike = polyline(
            [(0, 0), (50, 0), (50, 10), (25.5, 10), (25, 30), (24.5, 10), (0, 10)],
            path_id="spike",
            closed=True,
        )
        result = run(ValidityAnalyzer(), document(spike))
        assert "ACUTE_ANGLE" in codes(result)
        finding = next(f for f in result.findings if f.code == "ACUTE_ANGLE")
        assert finding.measured == pytest.approx(2.86, abs=0.2)

    def test_right_angles_are_not_acute(self, simple_plate) -> None:
        assert "ACUTE_ANGLE" not in codes(run(ValidityAnalyzer(), simple_plate))

    def test_sliver_is_reported(self) -> None:
        sliver = polyline(
            [(0, 0), (100, 0), (100, 0.002), (0, 0.002)], path_id="sliver", closed=True
        )
        assert "SLIVER_REGION" in codes(run(ValidityAnalyzer(), document(sliver)))


class TestOpenPaths:
    def test_closed_design_has_none(self, simple_plate) -> None:
        result = run(OpenPathAnalyzer(), simple_plate)
        assert result.metrics["open_paths.count"] == 0

    def test_a_real_gap_is_an_error(self) -> None:
        gapped = polyline([(0, 0), (50, 0), (50, 50), (0, 50), (0, 20)], path_id="g")
        result = run(OpenPathAnalyzer(), document(gapped))
        assert "OPEN_PATH" in codes(result)
        assert result.findings[0].severity is Severity.ERROR
        assert result.findings[0].measured == pytest.approx(20.0)

    def test_a_near_miss_is_only_a_warning(self) -> None:
        almost = polyline([(0, 0), (50, 0), (50, 50), (0, 50), (0, 0.2)], path_id="a")
        result = run(OpenPathAnalyzer(), document(almost))
        assert "NEARLY_CLOSED_PATH" in codes(result)
        assert result.findings[0].severity is Severity.WARNING

    def test_engraving_strokes_are_exempt(self) -> None:
        """An open engraved line is what an engraved line is."""
        stroke = polyline([(0, 0), (50, 0)], path_id="e", intent=PathIntent.ENGRAVE)
        result = run(OpenPathAnalyzer(), document(stroke))
        assert result.findings == ()
        assert result.metrics["open_paths.exempt_engraving"] == 1


class TestFloatingIslands:
    def test_island_is_detected(self, plate_with_island) -> None:
        result = run(FloatingIslandAnalyzer(), plate_with_island)
        assert "FLOATING_ISLAND" in codes(result)
        assert result.metrics["islands.count"] == 1
        assert result.metrics["islands.total_area_mm2"] == pytest.approx(100.0)

    def test_plain_hole_is_not_an_island(self, simple_plate) -> None:
        """The check that stops the analyzer crying wolf on every ordinary hole."""
        result = run(FloatingIslandAnalyzer(), simple_plate)
        assert result.metrics["islands.count"] == 0

    def test_separate_parts_are_not_islands(self) -> None:
        """Nested layouts are the most common production file; they must pass."""
        doc = document(
            rectangle(0, 0, 20, 20, path_id="a"),
            rectangle(40, 0, 20, 20, path_id="b"),
            rectangle(80, 0, 20, 20, path_id="c"),
        )
        assert run(FloatingIslandAnalyzer(), doc).metrics["islands.count"] == 0

    def test_finding_carries_a_location_for_bridge_placement(self, plate_with_island) -> None:
        finding = next(
            f for f in run(FloatingIslandAnalyzer(), plate_with_island).findings
            if f.code == "FLOATING_ISLAND"
        )
        assert finding.location is not None
        assert 45 <= finding.location[0] <= 55

    def test_tiny_islands_are_suppressed_as_noise(self) -> None:
        doc = document(
            rectangle(0, 0, 100, 60, path_id="outline"),
            circle(50, 30, 20, path_id="hole"),
            rectangle(49.9, 29.9, 0.2, 0.2, path_id="speck"),
        )
        result = run(FloatingIslandAnalyzer(), doc)
        assert result.metrics["islands.count"] == 0
        assert result.metrics["islands.suppressed_below_min_area"] == 1


class TestConnectivity:
    def test_single_piece_design(self, simple_plate) -> None:
        assert run(ConnectivityAnalyzer(), simple_plate).metrics["connectivity.components"] == 1

    def test_nested_layout_is_informational_by_default(self) -> None:
        doc = document(
            rectangle(0, 0, 20, 20, path_id="a"), rectangle(40, 0, 20, 20, path_id="b")
        )
        result = run(ConnectivityAnalyzer(), doc)
        assert result.metrics["connectivity.components"] == 2
        assert result.findings[0].severity is Severity.INFO

    def test_single_piece_policy_turns_it_into_an_error(self) -> None:
        config = load_config(
            overrides={"analysis": {"connectivity": {"single_piece": True}}}
        )
        doc = document(
            rectangle(0, 0, 20, 20, path_id="a"), rectangle(40, 0, 20, 20, path_id="b")
        )
        result = run(ConnectivityAnalyzer(), doc, config)
        assert "DISCONNECTED_COMPONENT" in codes(result)
        # Only the smaller piece is reported; the largest is the main body.
        assert len([f for f in result.findings if f.code == "DISCONNECTED_COMPONENT"]) == 1


class TestDuplicates:
    def test_exact_duplicate_is_found(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"), rectangle(0, 0, 10, 10, path_id="b")
        )
        result = run(DuplicatePathAnalyzer(), doc)
        assert "DUPLICATE_PATH" in codes(result)
        assert result.metrics["duplicates.exact_extra_copies"] == 1

    def test_reversed_duplicate_is_found(self) -> None:
        original = rectangle(0, 0, 10, 10, path_id="a")
        doc = document(original, original.reversed().with_closed(True))
        # The reversed copy needs a distinct id to be a separate path.
        doc = document(
            original,
            polyline(
                [(0, 0), (0, 10), (10, 10), (10, 0)], path_id="reversed", closed=True
            ),
        )
        assert run(DuplicatePathAnalyzer(), doc).metrics["duplicates.exact_extra_copies"] == 1

    def test_rotated_start_duplicate_is_found(self) -> None:
        doc = document(
            polyline([(0, 0), (10, 0), (10, 10), (0, 10)], path_id="a", closed=True),
            polyline([(10, 10), (0, 10), (0, 0), (10, 0)], path_id="b", closed=True),
        )
        assert run(DuplicatePathAnalyzer(), doc).metrics["duplicates.exact_extra_copies"] == 1

    def test_distinct_shapes_are_not_duplicates(self, simple_plate) -> None:
        assert run(DuplicatePathAnalyzer(), simple_plate).metrics["duplicates.exact_groups"] == 0

    def test_translated_copy_is_not_a_duplicate(self) -> None:
        """Two identical parts 50 mm apart are a layout, not a defect."""
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"), rectangle(50, 0, 10, 10, path_id="b")
        )
        assert run(DuplicatePathAnalyzer(), doc).metrics["duplicates.exact_groups"] == 0

    def test_wasted_cut_length_is_totalled(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"), rectangle(0, 0, 10, 10, path_id="b")
        )
        result = run(DuplicatePathAnalyzer(), doc)
        assert result.metrics["duplicates.wasted_cut_length_mm"] == pytest.approx(40.0)

    def test_near_duplicate_is_found(self) -> None:
        doc = document(
            polyline([(0, 0), (10, 0), (10, 10), (0, 10)], path_id="a", closed=True),
            polyline(
                [(0.02, 0.02), (10.02, 0.02), (10.02, 10.02), (0.02, 10.02)],
                path_id="b",
                closed=True,
            ),
        )
        result = run(DuplicatePathAnalyzer(), doc)
        assert "NEAR_DUPLICATE_PATH" in codes(result) or result.metrics[
            "duplicates.exact_extra_copies"
        ] == 1


class TestTinyHoles:
    def test_normal_hole_passes(self, simple_plate) -> None:
        result = run(TinyHoleAnalyzer(), simple_plate)
        assert result.metrics["tiny_holes.count"] == 0
        assert result.metrics["tiny_holes.total_holes"] == 1

    def test_sub_millimetre_hole_is_reported(self) -> None:
        doc = document(
            rectangle(0, 0, 50, 50, path_id="outline"),
            circle(25, 25, 0.3, path_id="pin"),
        )
        result = run(TinyHoleAnalyzer(), doc)
        assert "TINY_HOLE" in codes(result)

    def test_severity_escalates_below_twice_the_kerf(self) -> None:
        """A hole narrower than two kerf widths is a pierce crater, not a hole."""
        marginal = document(
            rectangle(0, 0, 50, 50, path_id="outline"),
            circle(25, 25, 0.5, path_id="small"),  # 1.0 mm across: under the limit
        )
        impossible = document(
            rectangle(0, 0, 50, 50, path_id="outline"),
            circle(25, 25, 0.1, path_id="crater"),  # 0.2 mm across: under 2x kerf
        )
        assert run(TinyHoleAnalyzer(), marginal).findings[0].severity is Severity.WARNING
        assert run(TinyHoleAnalyzer(), impossible).findings[0].severity is Severity.ERROR

    def test_narrow_slot_is_caught_despite_its_area(self) -> None:
        """A 20 x 0.4 mm slot has a 3.2 mm equivalent-circle diameter.

        Measuring the *inscribed* width rather than an area-derived diameter is
        what makes this detectable.
        """
        doc = document(
            rectangle(0, 0, 50, 50, path_id="outline"),
            polyline(
                [(15, 24.8), (35, 24.8), (35, 25.2), (15, 25.2)],
                path_id="slot",
                closed=True,
            ),
        )
        assert "TINY_HOLE" in codes(run(TinyHoleAnalyzer(), doc))

    def test_threshold_is_configurable(self, simple_plate) -> None:
        config = load_config(
            overrides={"analysis": {"tiny_holes": {"min_diameter": 20.0}}}
        )
        assert "TINY_HOLE" in codes(run(TinyHoleAnalyzer(), simple_plate, config))


class TestThinFeatures:
    def test_healthy_design_passes(self, simple_plate) -> None:
        result = run(ThinFeatureAnalyzer(), simple_plate)
        assert result.metrics["thin_features.passes"] is True
        assert result.findings == ()

    def test_thin_web_is_measured_and_located(self, thin_web_design) -> None:
        result = run(ThinFeatureAnalyzer(), thin_web_design)
        assert "THIN_FEATURE" in codes(result)
        assert result.metrics["thin_features.min_thickness_mm"] == pytest.approx(
            0.8, abs=0.02
        )

    def test_threshold_is_configurable(self, simple_plate) -> None:
        config = load_config(
            overrides={"analysis": {"thin_features": {"min_thickness": 200.0}}}
        )
        assert "THIN_FEATURE" in codes(run(ThinFeatureAnalyzer(), simple_plate, config))


class TestMinGap:
    def test_well_separated_cuts_pass(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"), rectangle(50, 0, 10, 10, path_id="b")
        )
        assert run(MinGapAnalyzer(), doc).metrics["min_gap.violations"] == 0

    def test_close_cuts_are_reported(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="a"), rectangle(10.2, 0, 10, 10, path_id="b")
        )
        result = run(MinGapAnalyzer(), doc)
        assert "SMALL_GAP" in codes(result)
        assert result.metrics["min_gap.smallest_mm"] == pytest.approx(0.2, abs=1e-6)

    def test_a_hole_is_not_a_gap_violation(self, simple_plate) -> None:
        """A hole and its parent are legitimately close; only free cuts matter."""
        assert run(MinGapAnalyzer(), simple_plate).metrics["min_gap.violations"] == 0

    def test_engraving_is_excluded(self) -> None:
        """Engraving crossing a cut contour is normal, not a kerf collision."""
        doc = document(
            rectangle(0, 0, 40, 40, path_id="cut"),
            polyline([(5, 20), (35, 20)], path_id="mark", intent=PathIntent.ENGRAVE),
        )
        assert run(MinGapAnalyzer(), doc).metrics["min_gap.violations"] == 0


class TestCutLength:
    def test_length_uses_exact_curves_not_the_polyline(self) -> None:
        """A flattened circle is always short; the report must not inherit that bias."""
        doc = document(circle(0, 0, 10, path_id="c"))
        metrics = run(CutLengthAnalyzer(), doc).metrics
        assert metrics["cut.length_mm"] == pytest.approx(2 * math.pi * 10, rel=1e-12)

    def test_pierce_count_is_one_per_contour(self, simple_plate) -> None:
        assert run(CutLengthAnalyzer(), simple_plate).metrics["cut.pierce_count"] == 2

    def test_engraving_is_totalled_separately(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="cut"),
            polyline([(0, 20), (10, 20)], path_id="mark", intent=PathIntent.ENGRAVE),
        )
        metrics = run(CutLengthAnalyzer(), doc).metrics
        assert metrics["cut.cutting_length_mm"] == pytest.approx(40.0)
        assert metrics["cut.engraving_length_mm"] == pytest.approx(10.0)

    def test_time_includes_pierce_rapid_and_setup(self, simple_plate) -> None:
        """Naive length/feed underestimates by most of a working day on real jobs."""
        metrics = run(CutLengthAnalyzer(), simple_plate).metrics
        assert metrics["time.total_s"] > metrics["time.cutting_s"]
        assert metrics["time.pierce_s"] > 0
        assert metrics["time.setup_s"] > 0
        expected = (
            metrics["time.cutting_s"]
            + metrics["time.rapid_s"]
            + metrics["time.pierce_s"]
            + metrics["time.setup_s"]
        )
        assert metrics["time.total_s"] == pytest.approx(expected)

    def test_construction_geometry_does_not_add_machine_time(self) -> None:
        doc = document(
            rectangle(0, 0, 10, 10, path_id="cut"),
            rectangle(0, 0, 500, 500, path_id="frame", intent=PathIntent.GUIDE),
        )
        assert run(CutLengthAnalyzer(), doc).metrics["cut.length_mm"] == pytest.approx(40.0)

    def test_faster_machine_takes_less_time(self, simple_plate) -> None:
        fast = load_config(overrides={"machine": {"cut_speed": 10000.0}})
        slow = run(CutLengthAnalyzer(), simple_plate).metrics["time.cutting_s"]
        assert run(CutLengthAnalyzer(), simple_plate, fast).metrics["time.cutting_s"] < slow


class TestScoring:
    def _finding(self, code: str, severity: Severity = Severity.ERROR) -> Finding:
        return Finding(code=code, severity=severity, message="test")

    def test_clean_design_scores_full_marks(self) -> None:
        assert compute_score((), load_config()).value == pytest.approx(100.0)

    def test_penalties_are_weighted_by_severity(self) -> None:
        config = load_config()
        as_error = compute_score((self._finding("TINY_HOLE", Severity.ERROR),), config)
        as_warning = compute_score(
            (self._finding("TINY_HOLE", Severity.WARNING),), config
        )
        assert as_error.total_deduction > as_warning.total_deduction

    def test_penalties_saturate_at_the_cap(self) -> None:
        """400 tiny holes must not score -1100; that carries no information."""
        config = load_config()
        many = tuple(self._finding("TINY_HOLE") for _ in range(400))
        result = compute_score(many, config)
        deduction = next(d for d in result.deductions if d.code == "TINY_HOLE")
        assert deduction.capped
        assert deduction.applied_penalty == pytest.approx(20.0)

    def test_severity_ceiling_prevents_a_fatal_design_scoring_well(self) -> None:
        """One floating island ruins the part however clean the rest is."""
        result = compute_score((self._finding("FLOATING_ISLAND"),), load_config())
        assert result.value <= 70.0
        assert result.ceiling_applied
        assert "error" in result.ceiling_reason

    def test_score_never_falls_below_the_floor(self) -> None:
        config = load_config()
        every = tuple(
            self._finding(code, Severity.CRITICAL) for code in config.score.penalties
        )
        assert compute_score(every * 50, config).value >= config.score.floor

    def test_deductions_are_itemised_and_auditable(self) -> None:
        findings = (
            self._finding("TINY_HOLE"),
            self._finding("TINY_HOLE"),
            self._finding("OPEN_PATH"),
        )
        result = compute_score(findings, load_config())
        by_code = {d.code: d for d in result.deductions}
        assert by_code["TINY_HOLE"].count == 2
        assert by_code["OPEN_PATH"].count == 1

    def test_untracked_codes_score_nothing_but_are_listed(self) -> None:
        result = compute_score((self._finding("BRAND_NEW_CODE"),), load_config())
        assert "BRAND_NEW_CODE" in result.untracked_codes

    def test_info_findings_do_not_deduct(self) -> None:
        result = compute_score(
            (self._finding("TINY_HOLE", Severity.INFO),), load_config()
        )
        assert result.total_deduction == pytest.approx(0.0)

    def test_grade_bands(self) -> None:
        config = load_config()
        assert config.score.band_for(95) == "Production ready"
        assert config.score.band_for(80) == "Minor issues"
        assert config.score.band_for(10) == "Not manufacturable"
