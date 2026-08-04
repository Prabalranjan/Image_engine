"""Layered, strongly-typed configuration for the geometry engine.

Design notes
------------
**Why typed dataclasses instead of passing dicts around?**  Analyzers are the
extension point of this system: third parties (and, later, AI modules) will add
their own.  A raw dict lets a typo like ``cfg["analysis"]["tiny_hole"]`` fail at
runtime deep inside an analyzer.  Dataclasses fail at *load* time, once, with a
precise message.

**Why layered?**  Three audiences need to set values without editing each
other's files:

* the package ships sane defaults (``config/default.yaml``);
* an operator keeps a machine/material profile in a user YAML file;
* an engineer overrides a single threshold from the shell for one run.

Resolution order is defaults ``<-`` user file ``<-`` explicit overrides, merged
recursively so a user file need only contain the keys it changes.

**Why is every threshold here rather than in the analyzer?**  Because the
thresholds *are* the manufacturing policy.  Changing material from 2 mm mild
steel to 6 mm stainless changes minimum web thickness, kerf, feed rate and
pierce time — but not a single line of geometry code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Self, get_args, get_origin

import yaml

from .exceptions import ConfigurationError

__all__ = [
    "AnalysisConfig",
    "EngineConfig",
    "ImagingConfig",
    "MachineConfig",
    "PenaltyRule",
    "PerformanceConfig",
    "PreprocessingConfig",
    "ScoreConfig",
    "ToleranceConfig",
    "UnitsConfig",
    "load_config",
]

#: Package and filename of the shipped defaults.  The package is ``resources``
#: rather than ``config`` because this module is itself named ``config`` and a
#: sibling package of the same name would shadow it on import.
DEFAULT_CONFIG_PACKAGE = "geometry_engine.resources"
DEFAULT_CONFIG_RESOURCE = "default.yaml"


# --------------------------------------------------------------------------- #
# Leaf configuration blocks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ToleranceConfig:
    """The single source of numeric tolerance for the whole engine.

    Every module receives this object; no module is allowed to invent its own
    epsilon.  Inconsistent epsilons are the classic source of "the analyzer says
    the path is closed but the topology builder says it is open" bugs.
    """

    point: float = 0.01
    chord: float = 0.02
    angle: float = 0.0017453
    area: float = 0.0001
    simplify: float = 0.005

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if value <= 0.0:
                raise ConfigurationError(f"tolerance.{f.name} must be > 0 (got {value})")
        if self.simplify > self.point:
            raise ConfigurationError(
                "tolerance.simplify must not exceed tolerance.point, otherwise "
                "pre-simplification would move vertices further than the engine's "
                "own definition of coincidence."
            )


@dataclass(frozen=True, slots=True)
class UnitsConfig:
    """Unit resolution policy.

    The internal representation is always millimetres; this block only governs
    how ambiguous *input* is interpreted.
    """

    internal: str = "mm"
    svg_user_units_per_inch: float = 96.0
    dxf_assumed_unit: str = "mm"
    mode: str = "permissive"

    def __post_init__(self) -> None:
        if self.mode not in {"strict", "permissive"}:
            raise ConfigurationError(f"units.mode must be 'strict' or 'permissive' (got {self.mode!r})")
        if self.internal != "mm":
            raise ConfigurationError(
                "units.internal is fixed at 'mm' in this release; machine profiles "
                "and thresholds assume millimetres."
            )
        if self.svg_user_units_per_inch <= 0:
            raise ConfigurationError("units.svg_user_units_per_inch must be > 0")


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Normalisation applied to every document before any analyzer runs."""

    weld_endpoints: bool = True
    weld_tolerance: float | None = None
    drop_degenerate: bool = True
    auto_close_gap: float | None = 0.05

    def effective_weld_tolerance(self, tol: ToleranceConfig) -> float:
        """Weld radius, defaulting to the global point tolerance."""
        return self.weld_tolerance if self.weld_tolerance is not None else tol.point


# --------------------------------------------------------------------------- #
# Analyzer thresholds
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TinyHolesConfig:
    min_diameter: float = 1.5
    min_area: float = 1.0


@dataclass(frozen=True, slots=True)
class ThinFeaturesConfig:
    min_thickness: float = 1.5
    probe_floor: float = 0.05
    probe_iterations: int = 14
    max_reported_regions: int = 25


@dataclass(frozen=True, slots=True)
class MinGapConfig:
    min_distance: float = 1.0


@dataclass(frozen=True, slots=True)
class DuplicatesConfig:
    quantisation: float = 0.01
    near_duplicate_distance: float = 0.05
    enable_near_duplicate_scan: bool = True


@dataclass(frozen=True, slots=True)
class OpenPathsConfig:
    nearly_closed_gap: float = 0.5


@dataclass(frozen=True, slots=True)
class FloatingIslandsConfig:
    island_depth: int = 2
    min_area: float = 0.25


@dataclass(frozen=True, slots=True)
class ConnectivityConfig:
    single_piece: bool = False


@dataclass(frozen=True, slots=True)
class ValidityConfig:
    fail_fast: bool = False


@dataclass(frozen=True, slots=True)
class AcuteAnglesConfig:
    min_angle_deg: float = 15.0
    max_reported: int = 20


@dataclass(frozen=True, slots=True)
class SliverConfig:
    min_compactness: float = 0.0005


# --------------------------------------------------------------------------- #
# Imaging (raster-to-vector) pipeline
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ImagingConfig:
    """Thresholds for the image-to-Document pipeline (:mod:`geometry_engine.imaging`).

    ``repair_target_width`` is deliberately separate from
    ``analysis.thin_features.min_thickness`` rather than reusing it directly: the
    same engine validates hand-drawn DXF/SVG (where 1.5 mm is a reasonable general
    default) and traced images destined for a specific material (where a shop
    might require 4 mm steel webs). Leaving it ``None`` falls back to
    ``analysis.thin_features.min_thickness`` so the two never silently disagree
    unless a caller explicitly asks them to.
    """

    assumed_dpi: float = 96.0
    fill_polarity: str = "dark"
    speckle_min_area_mm2: float = 0.3
    fit_tolerance_mm: float = 0.15
    corner_angle_threshold_deg: float = 25.0
    repair_target_width: float | None = None
    repair_safety_factor: float = 1.15
    repair_max_iterations: int = 8
    max_image_dimension: int = 4000

    def __post_init__(self) -> None:
        if self.fill_polarity not in {"dark", "light"}:
            raise ConfigurationError(
                f"imaging.fill_polarity must be 'dark' or 'light' (got {self.fill_polarity!r})"
            )
        if self.assumed_dpi <= 0:
            raise ConfigurationError("imaging.assumed_dpi must be > 0")
        if self.repair_max_iterations < 1:
            raise ConfigurationError("imaging.repair_max_iterations must be >= 1")
        if self.repair_target_width is not None and self.repair_target_width <= 0:
            raise ConfigurationError("imaging.repair_target_width must be > 0 when set")


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Container for per-analyzer thresholds.

    Adding an analyzer means adding one field here and one YAML block — the
    engine itself never changes.
    """

    tiny_holes: TinyHolesConfig = field(default_factory=TinyHolesConfig)
    thin_features: ThinFeaturesConfig = field(default_factory=ThinFeaturesConfig)
    min_gap: MinGapConfig = field(default_factory=MinGapConfig)
    duplicates: DuplicatesConfig = field(default_factory=DuplicatesConfig)
    open_paths: OpenPathsConfig = field(default_factory=OpenPathsConfig)
    floating_islands: FloatingIslandsConfig = field(default_factory=FloatingIslandsConfig)
    connectivity: ConnectivityConfig = field(default_factory=ConnectivityConfig)
    validity: ValidityConfig = field(default_factory=ValidityConfig)
    acute_angles: AcuteAnglesConfig = field(default_factory=AcuteAnglesConfig)
    sliver: SliverConfig = field(default_factory=SliverConfig)


# --------------------------------------------------------------------------- #
# Machine profile
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MachineConfig:
    """Machine + material profile driving cut length and time estimation.

    Kept deliberately small and physical.  A more elaborate model (per-thickness
    feed tables, corner-dwell curves) belongs in a future ``machine`` package
    that produces one of these on demand.
    """

    name: str = "Generic laser"
    kerf: float = 0.15
    cut_speed: float = 2200.0
    rapid_speed: float = 20000.0
    pierce_time: float = 0.35
    setup_time: float = 25.0
    acceleration_efficiency: float = 0.78
    material_thickness: float = 2.0

    def __post_init__(self) -> None:
        if self.cut_speed <= 0 or self.rapid_speed <= 0:
            raise ConfigurationError("machine feed rates must be > 0")
        if not 0.0 < self.acceleration_efficiency <= 1.0:
            raise ConfigurationError("machine.acceleration_efficiency must be in (0, 1]")
        if self.kerf < 0:
            raise ConfigurationError("machine.kerf must be >= 0")

    @property
    def effective_cut_speed(self) -> float:
        """Feed rate derated for acceleration losses, mm/min."""
        return self.cut_speed * self.acceleration_efficiency


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class PenaltyRule:
    """Per-finding-code contribution to the manufacturing score."""

    per_item: float = 0.0
    cap: float = 0.0


@dataclass(frozen=True, slots=True)
class ScoreBand:
    """A score range mapped to a human-readable grade."""

    min: float
    label: str


@dataclass(frozen=True, slots=True)
class ScoreConfig:
    start: float = 100.0
    floor: float = 0.0
    severity_weight: dict[str, float] = field(default_factory=dict)
    severity_ceiling: dict[str, float] = field(default_factory=dict)
    penalties: dict[str, PenaltyRule] = field(default_factory=dict)
    bands: tuple[ScoreBand, ...] = ()

    def weight_for(self, severity: str) -> float:
        """Multiplier for a severity level; unknown severities score nothing."""
        return self.severity_weight.get(severity, 0.0)

    def ceiling_for(self, severity: str) -> float:
        """Maximum score allowed while a finding of this severity is present.

        Defaults to no ceiling when a severity is not configured, so adding a new
        severity level can never silently start capping scores.
        """
        return self.severity_ceiling.get(severity, 100.0)

    def rule_for(self, code: str) -> PenaltyRule | None:
        """Penalty rule for a finding code, or ``None`` if the code is untracked."""
        return self.penalties.get(code)

    def band_for(self, score: float) -> str:
        """Human-readable grade for a numeric score."""
        for band in sorted(self.bands, key=lambda b: b.min, reverse=True):
            if score >= band.min:
                return band.label
        return "Unrated"


# --------------------------------------------------------------------------- #
# Performance + logging
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class PerformanceConfig:
    simplify_vertex_threshold: int = 2000
    near_duplicate_path_limit: int = 5000
    max_paths_full_analysis: int = 20000
    degraded_mode_skip: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    level: str = "WARNING"
    format: str = "%(levelname)-8s %(name)-38s %(message)s"
    timings: bool = False


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Root configuration object injected into the engine and every analyzer."""

    schema_version: int = 1
    tolerance: ToleranceConfig = field(default_factory=ToleranceConfig)
    units: UnitsConfig = field(default_factory=UnitsConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    imaging: ImagingConfig = field(default_factory=ImagingConfig)
    machine: MachineConfig = field(default_factory=MachineConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # -- construction ------------------------------------------------------ #
    @classmethod
    def defaults(cls) -> Self:
        """Load the configuration shipped inside the package."""
        return cls.from_mapping(_read_packaged_defaults())

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> Self:
        """Build a config from a plain nested mapping (typically parsed YAML)."""
        return _build_dataclass(cls, data, path="")

    def merged_with(self, overrides: dict[str, Any]) -> Self:
        """Return a new config with ``overrides`` deep-merged on top of this one."""
        return type(self).from_mapping(_deep_merge(self.to_mapping(), overrides))

    # -- serialisation ----------------------------------------------------- #
    def to_mapping(self) -> dict[str, Any]:
        """Round-trippable plain-dict view, used for merging and for the report."""
        return _dataclass_to_mapping(self)


# --------------------------------------------------------------------------- #
# Loading helpers
# --------------------------------------------------------------------------- #
def load_config(
    user_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> EngineConfig:
    """Resolve the effective configuration.

    Args:
        user_path: Optional YAML file layered on top of the packaged defaults.
            Need only contain the keys it changes.
        overrides: Optional nested mapping layered last, typically produced from
            CLI ``--set a.b=c`` flags via :func:`parse_override`.

    Returns:
        A fully validated :class:`EngineConfig`.

    Raises:
        ConfigurationError: If a file is missing, malformed, or a value fails
            validation.
    """
    data = _read_packaged_defaults()

    if user_path is not None:
        path = Path(user_path)
        if not path.is_file():
            raise ConfigurationError(f"Configuration file not found: {path}")
        try:
            user_data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - message passthrough
            raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(user_data, dict):
            raise ConfigurationError(f"{path} must contain a YAML mapping at the top level")
        data = _deep_merge(data, user_data)

    if overrides:
        data = _deep_merge(data, overrides)

    return EngineConfig.from_mapping(data)


def parse_override(expression: str) -> dict[str, Any]:
    """Turn a ``dotted.key=value`` CLI expression into a nested mapping.

    The value is parsed as YAML so ``true``, ``3.5``, ``null`` and ``[a, b]``
    all behave as expected.

    Example:
        >>> parse_override("analysis.tiny_holes.min_diameter=2.0")
        {'analysis': {'tiny_holes': {'min_diameter': 2.0}}}
    """
    if "=" not in expression:
        raise ConfigurationError(f"Override must look like key.path=value (got {expression!r})")
    key, _, raw_value = expression.partition("=")
    key = key.strip()
    if not key:
        raise ConfigurationError(f"Override has an empty key: {expression!r}")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Cannot parse override value {raw_value!r}: {exc}") from exc

    result: dict[str, Any] = {}
    cursor = result
    parts = key.split(".")
    for part in parts[:-1]:
        cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value
    return result


def _read_packaged_defaults() -> dict[str, Any]:
    """Read ``geometry_engine/resources/default.yaml`` from the installed package."""
    try:
        text = (
            resources.files(DEFAULT_CONFIG_PACKAGE)
            .joinpath(DEFAULT_CONFIG_RESOURCE)
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError) as exc:  # pragma: no cover
        raise ConfigurationError(
            "Packaged default configuration is missing; the installation is broken."
        ) from exc
    data = yaml.safe_load(text)
    if not isinstance(data, dict):  # pragma: no cover - defensive
        raise ConfigurationError("Packaged default configuration is not a mapping")
    return data


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto a copy of ``base``.

    Mappings merge key-by-key; every other type (including lists) is replaced
    wholesale, because partially merging a list of score bands is never what the
    caller means.
    """
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# --------------------------------------------------------------------------- #
# Generic mapping -> dataclass construction
# --------------------------------------------------------------------------- #
def _build_dataclass(cls: type, data: Any, path: str) -> Any:
    """Recursively construct ``cls`` from a mapping, validating unknown keys.

    Handles the small subset of typing constructs this config actually uses:
    nested dataclasses, ``tuple[X, ...]``, ``dict[str, X]`` and ``X | None``.
    Anything more exotic would be a sign the configuration schema is drifting
    towards a general-purpose serialisation framework, which it should not.
    """
    if not isinstance(data, dict):
        raise ConfigurationError(f"Expected a mapping at config path {path or '<root>'!r}")

    field_map = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(field_map)
    if unknown:
        where = path or "<root>"
        raise ConfigurationError(
            f"Unknown configuration key(s) at {where}: {', '.join(sorted(unknown))}. "
            f"Valid keys: {', '.join(sorted(field_map))}"
        )

    kwargs: dict[str, Any] = {}
    for name, f in field_map.items():
        if name not in data:
            continue
        child_path = f"{path}.{name}" if path else name
        kwargs[name] = _coerce(f.type, data[name], child_path)

    try:
        return cls(**kwargs)
    except ConfigurationError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid configuration at {path or '<root>'}: {exc}") from exc


def _coerce(annotation: Any, value: Any, path: str) -> Any:
    """Convert a raw YAML value to the type demanded by a dataclass field."""
    # Dataclass fields carry string annotations under `from __future__ import
    # annotations`; resolve the few we care about by name.
    if isinstance(annotation, str):
        annotation = _ANNOTATION_REGISTRY.get(annotation, annotation)

    if is_dataclass(annotation) and isinstance(annotation, type):
        return _build_dataclass(annotation, value, path)

    origin = get_origin(annotation)

    if origin is tuple:
        args = get_args(annotation)
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError(f"{path} must be a list")
        item_type = args[0] if args else Any
        return tuple(_coerce(item_type, item, f"{path}[{i}]") for i, item in enumerate(value))

    if origin is dict:
        args = get_args(annotation)
        if not isinstance(value, dict):
            raise ConfigurationError(f"{path} must be a mapping")
        value_type = args[1] if len(args) == 2 else Any
        return {k: _coerce(value_type, v, f"{path}.{k}") for k, v in value.items()}

    # `X | None` -- unwrap and recurse on the non-None member.
    args = get_args(annotation)
    if args and type(None) in args:
        if value is None:
            return None
        inner = next(a for a in args if a is not type(None))
        return _coerce(inner, value, path)

    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)

    return value


def _dataclass_to_mapping(obj: Any) -> Any:
    """Inverse of :func:`_build_dataclass`, preserving nesting and tuples->lists."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _dataclass_to_mapping(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_dataclass_to_mapping(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _dataclass_to_mapping(v) for k, v in obj.items()}
    return obj


# Resolves string annotations produced by ``from __future__ import annotations``.
_ANNOTATION_REGISTRY: dict[str, Any] = {
    "ToleranceConfig": ToleranceConfig,
    "UnitsConfig": UnitsConfig,
    "PreprocessingConfig": PreprocessingConfig,
    "AnalysisConfig": AnalysisConfig,
    "TinyHolesConfig": TinyHolesConfig,
    "ThinFeaturesConfig": ThinFeaturesConfig,
    "MinGapConfig": MinGapConfig,
    "DuplicatesConfig": DuplicatesConfig,
    "OpenPathsConfig": OpenPathsConfig,
    "FloatingIslandsConfig": FloatingIslandsConfig,
    "ConnectivityConfig": ConnectivityConfig,
    "ValidityConfig": ValidityConfig,
    "AcuteAnglesConfig": AcuteAnglesConfig,
    "SliverConfig": SliverConfig,
    "ImagingConfig": ImagingConfig,
    "MachineConfig": MachineConfig,
    "ScoreConfig": ScoreConfig,
    "PenaltyRule": PenaltyRule,
    "ScoreBand": ScoreBand,
    "PerformanceConfig": PerformanceConfig,
    "LoggingConfig": LoggingConfig,
    "dict[str, float]": dict[str, float],
    "dict[str, PenaltyRule]": dict[str, PenaltyRule],
    "tuple[ScoreBand, ...]": tuple[ScoreBand, ...],
    "tuple[str, ...]": tuple[str, ...],
    "float | None": float | None,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
}
