# Geometry Engine

An industrial-grade **manufacturability analysis kernel** for laser-cut design.

It reads SVG and DXF, normalises them into a single format-independent
representation, and produces a detailed, machine-readable report answering one
question: **can this be cut, and what will go wrong?**

Phase 1 deliberately does not modify geometry. It measures. Repair, AI-assisted
editing, bridge insertion, nesting and machine export are later phases that build
on the same representation — the architecture is shaped around making them
additive rather than disruptive.

---

## Contents

- [Desktop app](#desktop-app)
- [Quick start](#quick-start)
- [What it detects](#what-it-detects)
- [Architecture](#architecture)
- [The internal representation](#the-internal-representation)
- [Design decisions worth defending](#design-decisions-worth-defending)
- [Configuration](#configuration)
- [Extending the engine](#extending-the-engine)
- [How future AI modules plug in](#how-future-ai-modules-plug-in)
- [Performance and scalability](#performance-and-scalability)
- [Testing](#testing)
- [Known limitations](#known-limitations)

---

## Desktop app

No terminal required. Double-click **`Design Checker.bat`** (or the *Design
Checker* shortcut on the desktop), then drag an SVG or DXF onto the window.

You get a manufacturing score, the numbers, every issue with its location and
fix, and an interactive drawing of the part with a pin in each problem.
**Export JSON** for a machine; **Export PDF** for a printable report with the
drawing embedded.

**The design** tab is a live view, not a picture: scroll to zoom about the
cursor, drag to pan, double-click to reframe, and read the millimetre
coordinate under the pointer in the corner. Contours are vector items with a
cosmetic pen, so a 0.4 mm web is still a crisp line at 200x. *Show me where →*
on any issue jumps the view to that exact point; *Contour names* labels each
contour with the identifier the findings cite.

The window is a presentation layer over the same engine the CLI uses
([`gui/`](gui/)) — it runs `GeometryEngine.analyze` on a worker thread and
renders the `AnalysisReport` it gets back, so the two can never disagree.

Everything it draws comes from `GeometryEngine.normalise`, not from the raw
parse. That distinction is load-bearing: normalisation welds separate entities
into continuous contours, so a DXF whose outline is four `LINE`s is one closed
rectangle by the time the analyzers see it. Drawing the raw parse instead shows
four *open* contours next to a report that says otherwise.

If double-clicking does nothing, run **`Design Checker (show errors).bat`**: same
app, but with a console that stays open and prints what went wrong.

It needs two extras beyond the engine's own dependencies:

```bash
pip install -e ".[app]"
```

---

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate elsewhere
pip install -e ".[dev,viz]"
```

```bash
# Human-readable report
analyze_design examples/bracket.dxf

# Machine-readable, for a service or a CI gate
analyze_design examples/bracket.dxf --format json -o report.json

# Override a threshold for one run
analyze_design part.svg --set analysis.thin_features.min_thickness=2.5

# Use a shop/machine profile
analyze_design part.dxf --config profiles/6mm_stainless.yaml

# What can it check, and in what order?
analyze_design --list-analyzers
```

As a library:

```python
from geometry_engine import analyze_file, render
from geometry_engine.report import Severity

report = analyze_file("bracket.dxf")

print(report.metric("bounds.width_mm"))     # 200.0
print(report.metric("cut.length_mm"))       # 1170.5
print(report.score.value, report.score.grade)

for finding in report.at_least(Severity.ERROR):
    print(finding.code, finding.message, finding.location)

print(render(report, "text"))               # or "json", "markdown"
```

Exit codes let the engine gate a pipeline without anyone parsing text:

| Code | Meaning |
| --- | --- |
| `0` | analysed; nothing at or above the `--fail-on` severity |
| `1` | analysed; blocking findings present |
| `2` | could not analyse (bad file, unsupported format, bad config) |

### Example output

```
==============================================================================
                                DESIGN REPORT
==============================================================================
  Source:                   examples/bracket.dxf
  Format:                   DXF   Units: mm
  Scale:                    mm -> mm (x1) [declared] via dxf:insunits

GEOMETRY
------------------------------------------------------------------------------
  Width:                    200.00 mm
  Height:                   120.00 mm
  Objects:                  10
  Closed paths:             9
  Open paths:               1
  Material area:            22273.1 mm^2

MANUFACTURABILITY
------------------------------------------------------------------------------
  Disconnected components:  2
  Floating islands:         1
  Tiny holes:               0 of 7 hole(s) below 1.50 mm
  Minimum thickness:        >= 1.50 mm (passes)
  Minimum gap:              >= 1.00 mm (passes)

MACHINE ESTIMATE
------------------------------------------------------------------------------
  Total cut length:         1170.50 mm
  Pierces:                  10
  Estimated time:           1m 11s
    breakdown:              cut 40.9s | pierce 3.5s | rapid 1.4s | setup 25.0s

MANUFACTURING SCORE
------------------------------------------------------------------------------
   70.0 / 100   [##############......]  Needs review
  capped at 70 because the design has 1 error-level finding(s)
```

---

## What it detects

| Check | Analyzer | Why it matters on a laser |
| --- | --- | --- |
| Bounding box, counts, layers | `bounds` | Will it fit the sheet |
| Self-intersections | `validity` | A crossing outline has no defined interior; every containment-derived number becomes meaningless |
| Degenerate entities | `validity` | Zero-length entities can still cost a pierce |
| Sliver regions | `validity` | Tracing artefacts that cut nothing but cost a pierce each |
| Acute corners | `validity` | The head decelerates through the corner with the beam on; the material burns |
| Open contours | `open_paths` | Cuts a slit instead of releasing a part |
| Disconnected components | `connectivity` | Either a nested layout (fine) or a design that fell apart (not) |
| **Floating islands** | `floating_islands` | Material inside a cut-out drops through the bed and is lost |
| Duplicate / near-duplicate geometry | `duplicate_paths` | Cut twice: wasted time, extra pierce, back-reflection risk |
| Tiny holes | `tiny_holes` | Below ~2x kerf the result is a pierce crater, not a hole |
| **Minimum material thickness** | `thin_features` | Thin webs warp from heat and snap in handling |
| Minimum gap between cuts | `min_gap` | Kerfs merge and the feature between them disappears |
| Cut length, pierces, machine time | `cut_length` | Quoting and scheduling |
| Manufacturing score 0-100 | `manufacturing_score` | A single auditable acceptance number |

---

## Architecture

Layers, with dependencies pointing strictly **downwards**. No layer imports from
one above it.

```
┌─────────────────────────────────────────────────────────────┐
│  cli.py                       argument parsing, exit codes  │
│  engine.py                    composition root: the pipeline│
├─────────────────────────────────────────────────────────────┤
│  analyzers/     measurement — one concern per analyzer      │
│  report/        output data model + text/JSON/MD formatters │
├─────────────────────────────────────────────────────────────┤
│  parser/        SVG & DXF  ->  internal representation      │
│                 the ONLY layer that knows formats exist     │
├─────────────────────────────────────────────────────────────┤
│  geometry/      format-independent primitives, topology     │
├─────────────────────────────────────────────────────────────┤
│  utils/         units, tolerance policy, geometric hashing  │
└─────────────────────────────────────────────────────────────┘
```

The pipeline:

```
  file
    │  parser/         resolve units, flatten transforms, Y-up, mm
    ▼
  Document            immutable, content-hashed
    │  geometry/graph  endpoint welding  ← normalisation, not analysis
    ▼
  Document'
    │  AnalysisContext  lazily builds topology, material, R-tree — once
    ▼
  analyzers/          dependency-ordered, each returns metrics + findings
    │
    ▼
  AnalysisReport      versioned data model
    │  report/formatter
    ▼
  text / JSON / markdown
```

### Why the layers are drawn here

**`parser` is a hard boundary.** Nothing above it knows SVG or DXF exist. That
is what allows a new input format to be added without touching a single
analyzer — and it is why unit resolution and the Y-axis flip happen *once*, at
the boundary, rather than being rediscovered by each consumer.

**`report` does not depend on `analyzers`.** During the build, a duration
helper was briefly imported from `analyzers.cut_length` into the formatter. It
created an import cycle immediately, which is the layering rule enforcing
itself; the helper moved to `utils/formatting.py`. Small innocuous imports in
that direction are exactly how a layered design turns into a ball of mud.

**`engine` is thin on purpose.** It owns sequencing and nothing else. That is
what makes Phase 2's repair loop a small change rather than a rewrite:

```
now:      parse -> normalise -> analyze -> report
phase 2:  parse -> normalise -> [analyze -> repair]* -> analyze -> report
```

Same context, same registry, no analyzer changes.

---

## The internal representation

Everything downstream of the parser works on three types.

```python
Path        # one continuous contour — the atom
  id           stable identifier, used by findings to point at geometry
  segments     exact analytic curves: Line | Arc | QuadraticBezier | CubicBezier
  closed       whether it returns to its start
  layer        source layer/group
  intent       CUT | ENGRAVE | SCORE | GUIDE | ANNOTATION
  origin       provenance back to the source entity (DXF handle, SVG id)
  polyline(tol)  ← lazily flattened, memoised per tolerance

Document    # an immutable collection of Paths
  paths, unit_resolution, notes, metadata
  content_hash   ← keys every derived-artefact cache

TopologyModel  # DERIVED, never stored on the primitives
  nodes with depth / parent / children, material region, components
```

### Three decisions inside it

**1. No `parent` / `children` on the primitive.**
The obvious first design gives `Shape` mutable parent and child pointers. That
conflates a primitive with derived topology. Containment is a *computed*
relationship, not an intrinsic property of a curve, and baking it in produces
reference cycles (breaking hashing, equality and JSON serialisation) plus
guaranteed stale state the moment a repair operation moves a vertex.
Containment lives in `TopologyModel`, is derived on demand, and is invalidated
by the content hash.

**2. Dual geometry representation — exact curves *and* flattened polylines.**

- Flatten at parse time and you can never recover the arcs. Laser controllers
  cut native `G2`/`G3` arcs faster and cleaner than a 5,000-segment polyline, so
  a future exporter would be crippled. Cut length also acquires a systematic
  negative bias, because a chord is always shorter than the arc it spans.
- Keep curves everywhere and each of eleven analyzers needs a code path per
  curve type.

So a `Path` stores exact `segments` **and** serves `polyline(tol)` from a
memoised cache. Analyzers consume polylines; measurement and future export
consume the exact form. Chord tolerance is configuration, and it is **printed in
the report**, because a cut length is not meaningful without it.

**3. Immutability with a content hash.**
A repair returns a *new* `Document`. That costs some memory and buys safe
caching of every derived artefact, trivially correct concurrency, and a free
undo history for when the AI layer starts proposing edits.

---

## Design decisions worth defending

### Millimetres, Y-up, always

The most important decision in the engine. SVG is Y-down with `viewBox`
scaling and unitless-by-default coordinates; DXF is Y-up with units in
`$INSUNITS`, which is `0` (unitless) in a large fraction of real files.

Parsers own **all** unit resolution and record provenance in `UnitResolution`,
so the report distinguishes:

```
Scale:  mm -> mm (x1) [declared] via dxf:insunits
Scale:  px -> mm (x0.264583) [ASSUMED] via svg:assumed-96dpi
        !! units were ASSUMED - verify part size before cutting
```

Only one of those is safe to send to a machine. `units.mode: strict` refuses to
guess at all.

### Endpoint welding is pre-processing, not an analyzer

A DXF exported from Illustrator, CorelDRAW or any tracing tool represents one
circle as dozens of `LINE` and `ARC` entities that merely share endpoints. An
engine that classifies open-vs-closed on raw entities reports *"4,213 open
paths, 0 closed paths"* for a file that is actually twelve clean closed loops —
and then hole detection, island detection and area all collapse, because none of
them can run without closed regions.

So welding runs before any analyzer sees the document:

1. Cluster endpoints on a uniform grid — O(n), not O(n²) pairwise.
2. Build a multigraph: nodes are endpoint clusters, edges are paths.
3. Chain **only through degree-2 nodes**. A junction where three contours meet is
   ambiguous; joining two of them would invent geometry the designer never drew,
   so those are left alone and reported.
4. Cycles become closed contours.

Bucketing uses `floor`, not `round`. With floor, two points within one cell width
are provably in the same or an adjacent cell, so a 3×3 search is complete;
rounding does not have that property and silently misses welds across `.5`
boundaries. There is a test for exactly this.

What welding did is reported as a `WELD_APPLIED` finding — a repaired input is
never presented as a clean one.

### Floating islands are defined by nesting-depth parity

"A closed region with no structural connection" is unusable as a definition: it
flags every legitimately separate part in a nested layout, which is the most
common production file there is.

The precise definition falls out of the containment forest:

| Depth | Bounds | Verdict |
| --- | --- | --- |
| 0 | material | the part outline — fine |
| 1 | void | a hole; the slug drops out — intended |
| **2** | **material** | **an island inside a hole — falls through the bed** |
| 3 | void | a hole in that island — fine |

Even depth ≥ 2 is material cut free on every side. One rule, no distance
thresholds, no tuning, and no false positives on nested layouts.

The forest is built cycle-free by construction: rings are sorted by descending
area and a parent must be strictly larger. Without that, two coincident
duplicate rings each "contain" the other and depth computation never terminates.

### Minimum thickness by morphological opening

Three ways to answer "how thin does the material get?":

1. **Nearest distance between contours.** Cheap and wrong — it measures the gap
   between two *curves*, which equals material width only where they happen to
   be parallel. It reports nonsense on a tapering spike and misses thinness
   within a single self-approaching contour entirely.
2. **Rasterise and take a distance transform.** Robust, but quantised to the
   pixel grid: resolving a 0.1 mm feature across a 1 m sheet needs a
   10,000 × 10,000 image per analysis, and drags an image dependency into a
   vector problem.
3. **Morphological opening** — used here. Exact in the vector domain, no raster
   artefacts, Shapely only.

```
opening(r) = material.buffer(-r).buffer(+r)
residue(r) = material - opening(r)
```

`residue` is empty exactly when nothing is narrower than `2r`, and it is monotone
in `r`, so a binary search finds the critical radius in a fixed number of steps.
The residue geometry at that radius *is* the set of thin regions — so the report
says **where**, not just a number.

**One detail is load-bearing: the joins must be mitre, not round.** With the
default round join, opening uses a disc as its structuring element — the textbook
definition, and wrong here, because a disc cannot reach into a sharp convex
corner. A perfectly healthy 40 × 40 plate then reports four thin regions at its
own corners and the search converges on noise. With mitre joins, eroding and
re-dilating a polygon with no narrow feature reproduces it exactly, so the
residue is exactly empty until opposing edges genuinely cross. Both properties
are pinned by tests, including one that measures a deliberately-built 0.8 mm
bridge and gets 0.8 mm back.

### Duplicate detection is O(n), not O(n²)

A traced bitmap yields tens of thousands of contours; pairwise comparison is over
a billion tests. Four things must count as "the same geometry":

| Case | Handled |
| --- | --- |
| identical vertex list | exactly |
| traced in reverse | exactly, by canonicalisation |
| same loop, different start vertex | exactly, by canonicalisation |
| differing by less than tolerance | approximately, by lattice quantisation |

Each contour is reduced to a canonical direction- and start-invariant key
(`utils/hashing.py`), then bucketed — O(n). The near-duplicate pass, which is
inherently harder, runs only inside R-tree neighbourhoods and is disabled above
a configured contour count, with the report saying so rather than implying the
design is clean.

### Machine time is not `length / feed_rate`

The naive estimate is wrong by 3-10× on real artwork. This one accounts for:

- **Piercing** — one per contour; 400 holes is over two minutes before anything
  is cut;
- **Rapid traverse** — estimated with a nearest-neighbour tour over contour start
  points (full toolpath ordering is a TSP and belongs to a future nesting
  module; nearest-neighbour lands within ~25% of optimal, far inside the
  uncertainty of the feed model it feeds);
- **Acceleration losses** — a machine only reaches nominal feed on a long
  straight, captured by `acceleration_efficiency`;
- **Exact arc lengths** — measured from the analytic segments, never the
  flattened polyline.

### The score is a transparent rule engine, not a model

```
score = start - Σ_codes min(cap, per_item × severity_weight × count)
```

then capped by a **severity ceiling**. Three properties matter:

- **It is auditable.** "72/100" is useless to a fabricator; the report itemises
  `-8.4 for 8 tiny holes`, `-8.0 for 1 floating island`, so they know what to fix
  first.
- **Penalties saturate.** Without per-code caps a traced design with 400 tiny
  holes scores −1100, which carries no more information than 0 and makes every
  bad design look identical. With caps, one thin web plus a hundred duplicates
  stays distinguishable from ten thin webs and no duplicates.
- **A fatal defect cannot score its way into the top band.** One floating island
  ruins the part however clean the rest is, so an error-level finding caps the
  score at 70 by default. This is configuration, not code — a shop decides how
  strict its own gate is.

Codes with no configured penalty score zero and are *listed*, so adding an
analyzer never silently shifts existing scores.

---

## Configuration

Every threshold in the engine originates in `geometry_engine/resources/default.yaml`.
No analyzer hardcodes a numeric limit. Values layer:

```
packaged defaults  <-  user file (--config)  <-  CLI overrides (--set)
```

Merging is recursive, so a user file need only contain what it changes.
Configuration is parsed into **typed dataclasses**, so a typo fails once at load
time with a precise message rather than at runtime deep inside an analyzer:

```
ConfigurationError: Unknown configuration key(s) at analysis: tiny_hole.
Valid keys: acute_angles, connectivity, duplicates, floating_islands, min_gap, ...
```

Switching material is a configuration change, not a code change:

```yaml
machine:
  name: "6 mm stainless, CO2"
  kerf: 0.35
  cut_speed: 900.0
  pierce_time: 1.2
  material_thickness: 6.0

analysis:
  thin_features:
    min_thickness: 4.0      # thicker stock needs a thicker web
  tiny_holes:
    min_diameter: 6.0       # shop rule: hole >= material thickness
```

`examples/demo.py` runs the same design through three machine profiles.

The **tolerance policy** is a single object injected everywhere. No module
defines its own epsilon — inconsistent epsilons are the classic source of "the
analyzer says the path is closed but the topology builder says it is open".

---

## Extending the engine

### Adding a file format

```python
# geometry_engine/parser/ai_reader.py
from .base import DocumentParser, register_parser

@register_parser
class AiReader(DocumentParser):
    format_name = "ai"
    extensions = (".ai",)

    def parse(self, file_path, config) -> Document:
        # produce Paths in millimetres, Y-up
        # record a UnitResolution saying how you established scale
        ...
```

Import it in `parser/__init__.py`. **Nothing else changes** — the CLI, the
engine and every analyzer discover it through the registry. The only contract is
the one that matters: emit millimetres, Y-up, and be honest about how you
resolved units.

### Adding an analyzer

```python
# geometry_engine/analyzers/heat_load.py
from ..report.report import Severity
from .base import AnalysisContext, Analyzer, AnalyzerResult, register_analyzer

@register_analyzer
class HeatLoadAnalyzer(Analyzer):
    name = "heat_load"
    requires = ("validity", "topology")   # ordering is derived from this
    description = "Regions where cuts concentrate enough heat to distort"

    def analyze(self, context: AnalysisContext) -> AnalyzerResult:
        for node in context.topology.nodes:      # shared, computed once
            ...
        return AnalyzerResult(
            metrics={"heat.hotspots": count},
            findings=(self.finding("HEAT_CONCENTRATION", Severity.WARNING, "..."),),
        )
```

Then add its thresholds to `default.yaml` and, if it should affect the score, a
penalty under `score.penalties`. Three files, no core changes.

The registry topologically sorts by `requires` with a deterministic tie-break, so
two runs over the same design produce byte-identical reports.

### Adding an output format

Subclass `ReportFormatter` and register it in `report/formatter.py`. Formatters
are **pure functions of the report** — they never compute or re-derive anything.
That rule is what stops the text and JSON outputs drifting into disagreement
about what the engine found.

---

## How future AI modules plug in

The architecture was shaped around this, and the seams already exist.

**AI operates on `Document`, never on files.** The internal representation is
format-independent, immutable and content-hashed, so an AI module reasons about
geometry rather than about SVG quirks. `Document.with_paths(...)` returns a new
document — an edit history for free.

**`AnalysisReport` is already an LLM-shaped contract.** It is versioned
(`schema_version`), fully JSON-serialisable, and every issue is a uniform
`Finding(code, severity, message, entity_ids, location, measured, threshold,
recommendation)`. An LLM given this JSON has the machine-readable *what*, the
*where*, and the *how far off* — not prose it has to parse.

**Auto-repair dispatches on `finding.code`.** That is why codes are stable
identifiers rather than sentences:

```python
REPAIRS = {
    "FLOATING_ISLAND":    insert_bridge,      # location + area already in the finding
    "NEARLY_CLOSED_PATH": snap_endpoints,     # gap already measured
    "DUPLICATE_PATH":     drop_duplicates,    # entity_ids already grouped
    "THIN_FEATURE":       thicken_region,     # location + measured width available
}

for finding in report.at_least(Severity.WARNING):
    if repair := REPAIRS.get(finding.code):
        document = repair(document, finding)
```

Each finding already carries everything a repair needs. That was the point of
making findings uniform.

**The repair loop is affordable because of the content hash.** `analyze -> fix ->
re-analyze` re-runs only what changed, and analyzers can be run as a subset
(`only=[...]`) with dependencies resolved automatically.

**Analyzers are pure**, so an AI module can score a hypothesis without side
effects — propose an edit, analyse the candidate document, compare scores, keep
or discard.

**`PathIntent` and `attributes` are already carried through** for the modules
that will need styling and semantics.

---

## Performance and scalability

Designed against the realistic worst case: an image-traced panel with 100,000+
segments.

| Risk | Mitigation |
| --- | --- |
| Per-vertex Python | All vertex math is numpy-vectorised; no Python loops over coordinates |
| O(n²) proximity queries | Shapely `STRtree`; `dwithin` predicates evaluated in C |
| O(n²) duplicate detection | Canonical hashing reduces it to O(n) bucketing |
| Shapely `buffer` on 100k-vertex rings | Topology-preserving pre-simplification above a configured vertex count — and the report says it happened |
| Re-analysis in the repair loop | Content-hash-keyed caching; per-analyzer dependency declarations |
| Runaway inputs | `performance.max_paths_full_analysis` triggers degraded mode, skipping the expensive analyzers and *reporting* the skip |
| Deep group nesting | The SVG walker is iterative, not recursive — traced files nest hundreds deep |
| Cyclic DXF blocks | Block expansion is depth-limited |

Nothing is silently truncated. Every bound that is hit appears in the report as
an `ANALYSIS_DEGRADED` or `GEOMETRY_SIMPLIFIED` finding, because a report that
quietly skipped half the checks reads exactly like a clean one.

---

## Testing

```bash
pytest                                   # 277 tests
pytest --cov=geometry_engine             # ~90% line coverage
```

Tests assert against **closed-form answers** rather than recorded output — the
circumference of a circle, the exact width of a deliberately-built 0.8 mm bridge,
the area of a plate minus its holes. A test that only checks "the number is what
it was last time" cannot detect that the number was wrong from the start.

Highlights worth knowing about:

- **Arc transforms** are verified by comparing the analytically-transformed arc
  against transforming 25 sampled points — the property that lets exact curves
  survive a transform stack.
- **Mirroring reverses winding**, because winding is what distinguishes a hole
  from a solid.
- **`floor` vs `round` bucketing** in endpoint clustering has a dedicated test
  for the `.5`-boundary case that rounding silently misses.
- **Sharp corners produce no false thin-feature positives** — the test that
  justifies mitre joins.
- **Nested layouts are not islands**, and **a plain hole is not an island** —
  the two false positives that would make the tool cry wolf on real files.
- **Analysis is reproducible**: two runs produce identical hashes, findings and
  scores.
- **A crashing analyzer does not abort the run** — a partial report is far more
  useful to a fabricator than none.

Three bugs were found by these tests during the build and fixed:

1. `build_topology` tested ring area *before* validity, so a symmetric bow-tie —
   which shoelaces to exactly zero because its lobes cancel — was silently
   discarded as degenerate instead of being reported as self-intersecting.
2. The SVG reader resolved units correctly but failed to emit the
   `UNITS_ASSUMED` note on one of its two assumed-scale paths.
3. Morphological opening with round joins reported false thin regions at every
   convex corner (see above).

---

## Known limitations

Stated plainly, because a DFM tool that hides its blind spots is worse than one
that has none.

- **Text is not outlined.** `TEXT`/`MTEXT` and SVG `<text>` are skipped and
  reported as `UNSUPPORTED_ENTITY`. Outlining needs font rasterisation, which is
  a separate concern.
- **SVG `<use>` is not resolved.** Referenced geometry is skipped and reported.
- **DXF `HATCH` boundaries are not imported.**
- **Paper-space layouts are ignored**; only model space is read.
- **Z is discarded.** This is a 2-D manufacturing engine; a design with
  meaningful Z variation is not a flat cutting job.
- **Toolpath ordering is a nearest-neighbour heuristic**, not an optimised tour.
  Rapid-traverse time is an estimate, not a plan.
- **Thickness is measured on the union of all material.** Two parts overlapping
  in a broken layout are measured as one body.
- **The near-duplicate scan is disabled above a configured contour count**, and
  says so in the report.

---

## Project layout

```
geometry_engine/
    __init__.py            public API
    cli.py                 analyze_design entry point
    engine.py              the pipeline (composition root)
    config.py              typed, layered configuration
    exceptions.py          one rooted exception hierarchy
    logging_setup.py       library-safe logging
    visualize.py           optional matplotlib debug renderer

    parser/
        base.py            DocumentParser contract + format registry
        svg_reader.py      units, viewBox, Y-flip, transforms, subpaths
        dxf_reader.py      $INSUNITS, bulges, OCS, block explosion

    geometry/
        primitives.py      Line | Arc | QuadraticBezier | CubicBezier, Transform
        shape.py           Path, Document — the internal representation
        bbox.py            axis-aligned bounds
        measurements.py    vectorised polyline measurement
        graph.py           endpoint welding and contour chaining
        topology.py        containment forest, material region
        thickness.py       morphological-opening thickness probe
        spatial.py         R-tree helpers

    analyzers/
        base.py            Analyzer contract, AnalysisContext, registry
        bounds.py  validity.py  open_paths.py  connectivity.py
        floating_islands.py  duplicate_paths.py  tiny_holes.py
        thin_features.py  cut_length.py  manufacturing_score.py

    report/
        report.py          versioned data model (the output contract)
        formatter.py       text / JSON / markdown

    utils/
        units.py  tolerance.py  hashing.py  formatting.py

    resources/
        default.yaml       every threshold in the engine

tests/                     277 tests
examples/
    generate_examples.py   builds the sample designs
    demo.py                library usage, machine profiles, a production gate
```

---

## Licence

MIT.
