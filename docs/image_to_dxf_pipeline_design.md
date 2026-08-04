# Image → DXF Pipeline: Architecture Design

Status: design only, nothing implemented yet. Scope is strictly the front half of the
system — turning a raster image into manufacturable vector geometry. The existing
`geometry_engine` package (topology, validation, scoring, DXF/SVG export) is the back
half and is treated as a fixed, trusted consumer. Its data model — `Document`, `Path`,
the `Segment` family (`Line`, `Arc`, `CubicBezier`, `QuadraticBezier`), `EngineConfig` —
is the contract this pipeline must produce, not a new one.

---

## 0. Why the interface is `Document`, not DXF

`geometry_engine.parser.svg_reader.SvgReader` already turns an SVG into a `Document`:
paths, closed/open flag, layer, intent, exact curve primitives, unit resolution. It
already solves subpath-splitting (holes as separate contours), transform flattening,
and unit ambiguity reporting. The image pipeline's cheapest, lowest-risk integration
point is to **emit the same `Document` object directly** (in-process, skipping a
round-trip through SVG text), or fall back to writing SVG when running as a separate
process/service. Either way:

- No changes to `geometry_engine` are needed.
- `measure_minimum_thickness` (`geometry_engine/geometry/thickness.py`) is reused
  as-is for width analysis — see §7.
- `EngineConfig.analysis.thin_features.min_thickness` becomes the single source of
  truth for the 4 mm constraint; the image pipeline reads it rather than
  hard-coding 4.0.
- Final validation is literally: build the `Document` → `GeometryEngine.analyze()` →
  same Must-Fix/Warning report the DXF path already produces. Nothing new to test on
  the validation side.

```
Image (PNG/JPG/WEBP)
   │
   ▼
┌─────────────────────────────┐
│   IMAGE-TO-VECTOR PIPELINE  │   <- this document
│   (new package: img2vec)    │
└─────────────┬───────────────┘
              │  produces
              ▼
   geometry_engine.geometry.shape.Document
   (Path[] of Line/Arc/CubicBezier, closed, layer, intent)
              │
              ▼
┌─────────────────────────────┐
│   EXISTING GEOMETRY ENGINE  │   <- unchanged
│  topology → analyzers →     │
│  score → DXF export          │
└─────────────┬───────────────┘
              │
              ▼
     Manufacturing-ready DXF + report
```

---

## 1. Package layout

```
img2vec/
  __init__.py
  pipeline.py          # orchestrates the stages below, one entry point
  config.py            # ImagePipelineConfig — mirrors geometry_engine.config style
  io/
    loaders.py          # PNG/JPG/JPEG/WEBP decode, EXIF/orientation, ICC strip
  preprocess/
    normalize.py        # resize/DPI resolution, grayscale, CLAHE contrast
    denoise.py           # bilateral / non-local-means / median
    threshold.py         # Otsu, Sauvola (scanned docs), adaptive
    binarize.py           # cleanup: fill small holes, remove speckle
  vector/
    contours.py          # marching-squares / suzuki-abe contour extraction
    simplify.py           # Douglas-Peucker / Visvalingam pre-simplify
    fit_primitives.py     # line/arc/bezier fitting over polylines
    topology_build.py     # containment tree -> holes vs islands, orientation
  repair/
    width_analysis.py     # local width field, thin-region detection (wraps
                           # geometry_engine.geometry.thickness where possible)
    bridge_repair.py       # widen / merge / bridge / remove strategies
    island_repair.py        # tiny island simplification & removal
    manufacturability.py    # needles, acute corners, tiny holes/slots, isolated parts
  panelize/
    layout.py             # sheet fitting, panel boundary computation
    joints.py             # tabs, registration marks, joining metadata
  export/
    to_document.py        # img2vec internal model -> geometry_engine Document
    to_svg.py              # optional: write intermediate SVG for debugging/CLI use
  cli.py                   # thin CLI wrapper (kept behind the existing GUI's "Import Image" button)
```

This mirrors the existing project's convention of small, single-purpose modules under
a typed `config.py`, so the two packages read as one system.

---

## 2. Pipeline stages

Each stage is a pure function: `(data, config) -> (data, notes[])`, matching the
`ParseAccumulator`/notes pattern already used in `parser/base.py` and `svg_reader.py`,
so warnings ("assumed DPI", "merged 3 islands under 2mm² ") surface through the same
report mechanism the user already sees in the GUI.

### 2.1 Preprocessing
- **Decode**: Pillow for PNG/JPG/WEBP; strip EXIF orientation and apply it; drop
  alpha onto a white background (configurable) — cut vectors only, alpha is not
  manufacturing intent.
- **DPI resolution**: identical philosophy to the SVG reader's declared/assumed
  unit split. If the image carries a DPI tag, mark `declared`; otherwise the user
  supplies "physical width in mm" at import time (GUI field), and pixel→mm scale is
  derived from that — never silently assumed 96 dpi for a manufacturing input.
- **Grayscale + CLAHE** (`cv2.createCLAHE`): normalizes scanned drawings with uneven
  lighting before thresholding.

### 2.2 Denoising
- **Line art / logos** (flat colors, sharp edges): median blur, 3×3–5×5. Cheap,
  preserves edges.
- **Scanned drawings** (paper texture, pencil noise): bilateral filter — smooths
  noise while keeping edges sharp, which matters because the next stage's threshold
  quality depends entirely on edge sharpness.
- Selection between the two is by a fast heuristic (local variance / edge density
  histogram), not a learned classifier — keeps the "no DNN" performance goal intact.

### 2.3 Thresholding
- **Otsu's method** for images with a clean bimodal histogram (silhouettes, logos).
- **Sauvola adaptive thresholding** for scans with uneven illumination or
  background gradient — the standard document-binarization answer, and it is O(n)
  via integral images so it scales to 3000×3000 fine.
- Output: a clean binary mask, ink = material (or void, configurable — logos are
  often "the dark shape is the cut", scans of technical drawings are "the line is
  the cut", and this is a user-facing toggle, not something to infer).

### 2.4 Binarization cleanup
- Morphological opening/closing (small kernel, ~1-2px) to remove salt-and-pepper
  speckle and fill single-pixel pinholes before they become false contours.
- Connected-component filter: components under a pixel-area floor (derived from mm²
  via the resolved scale) are dropped as scan noise, not "tiny islands" — those are
  a distinct, deliberate concept handled later with full visibility to the user.

### 2.5 Edge detection / contour extraction
- **Suzuki–Abe border following** (`cv2.findContours`, `RETR_CCOMP`) directly on
  the binary mask. This is the right primitive here, not Canny+Hough: `RETR_CCOMP`
  gives a **two-level containment hierarchy for free** (outer boundary vs. hole),
  which is exactly the outline/hole split `svg_reader.py` already relies on for
  topology (`Path` per contour, holes as separate closed paths).
- Each contour becomes a raw polyline in pixel space, then scaled to mm using the
  resolved pixel→mm factor from §2.1.

### 2.6 Primitive fitting (raster noise → CAD primitives)
This is the stage that turns "noisy polyline" into "manufacturing accuracy," and is
the highest-value/highest-risk stage in the whole pipeline.

Algorithm, per closed/open polyline:
1. **Dominant-point detection**: find high-curvature vertices (corner candidates)
   using a local curvature estimate over a sliding window (e.g. the Teh-Chin or a
   simple discrete-curvature-with-suppression method). These become segment
   boundaries — the polyline is split into arcs between consecutive dominant points.
2. **Per-arc classification and fit**:
   - **Straight-line test**: fit a least-squares line; accept if max perpendicular
     deviation < chord tolerance (reuse `EngineConfig.tolerance.chord`, currently
     0.02mm, as the acceptance bound — same tolerance concept the engine already
     uses for `Segment.discretize`).
   - **Circular-arc test**: fit a circle via algebraic (Kåsa) fit refined with
     Levenberg–Marquardt geometric fit; accept if RMS residual < tolerance. A full
     closed contour whose curvature is ~constant everywhere becomes a `Circle`
     (i.e. a full-turn `Arc`, matching `Arc.full_circle`).
   - **Cubic Bézier fallback**: Schneider's algorithm (used by Potrace/Illustrator's
     "Image Trace") for anything that's neither straight nor circular — organic
     logo curves, hand-drawn silhouettes.
3. Output segments are `Line` / `Arc` / `CubicBezier` objects from
   `geometry_engine.geometry.primitives` directly — **no intermediate custom curve
   type**, so §8's export stage is a no-op passthrough.

This is deterministic computational geometry throughout — no neural net, and each
sub-step is O(n) to O(n log n) in contour point count.

### 2.7 Topology reconstruction
- Build a containment tree from the `RETR_CCOMP` hierarchy (already have parent/
  child from OpenCV) confirmed by even-odd point-in-polygon nesting, resolved with
  Shapely (`polygon.contains`) as authority — the same library the existing
  `geometry/topology.py` and `thickness.py` already depend on, so no new heavy
  dependency is introduced.
- Assign winding: outer boundaries CCW, holes CW (or vice versa per DXF convention
  — match whatever `geometry_engine`'s `TopologyModel.material` already expects, so
  boolean ops downstream agree on sign).
- This produces exactly the `Path.closed=True` + hole/outer split that
  `SvgReader._path_subpaths` produces from subpath `M` boundaries — same shape of
  data, different source.

### 2.8 Minimum-width repair
See §7 (Width Analysis) for the algorithm. Repair actions, chosen per region by
geometry shape, not uniformly:

| Local shape | Repair |
|---|---|
| A long thin sliver between two nearly-parallel edges (a "web") | **Widen**: push both bounding edges outward along their local normals until width ≥ target, redistributed symmetrically so the artwork doesn't visibly shift. |
| Two separate blobs connected by only a thin neck | **Bridge generation**: insert a short straight or filleted bridge of exactly `min_width` connecting the nearest points across the neck, rather than widening the whole neck (preserves the visual "gap" look while making it structural). |
| A whole small feature (a serif, a thin decorative line) below width everywhere | **Merge into neighbor** if within a small distance, else **simplify away** (drop) if it is decorative and isolated — user-configurable aggressiveness, default = merge before delete. |
| A tapering spike/needle | **Blunt the tip**: truncate the spike at the point where width first reaches target, replacing the tip with a small flat or rounded cap. |

All four are geometric operations on the polygon (buffer/offset + boolean union,
via Shapely — exactly the toolkit `thickness.py` already uses), not raster
repainting, so output stays vector-exact.

### 2.9 Island removal
- "Island" here means a fully disconnected solid piece with no structural
  connection to the main body once holes are cut (distinct from `floating_islands`
  analyzer's *reported* islands, which this stage tries to prevent from ever
  reaching the engine).
- Detection: connected-component analysis on the final material polygon (after
  hole subtraction) using the same union-find approach `geometry/graph.py` likely
  already implements for path connectivity — reuse if the interface fits, else a
  straightforward Shapely `unary_union` + component walk.
- Repair options ranked by minimal visual distortion: (a) auto-generate a thin
  structural bridge to the nearest larger body if within a configurable max gap;
  (b) if the island is below a minimum area and merging would be invisible at cut
  scale, drop it with a warning; (c) if neither applies, flag it for manual review
  rather than guessing — silent removal of a meaningful design element is worse
  than a manual-fix prompt.

### 2.10 Bridge generation
Shared machinery with §2.8/§2.9: given two curves (or a curve and itself, for a
self-pinching neck) and a target width, compute the shortest connecting segment
whose buffer, unioned with both sides, is nowhere thinner than the target. This is
literally the inverse of the thickness probe in `thickness.py`: instead of asking
"where is it too thin", it asks "what's the minimal addition that makes it not too
thin", solved by the same offset/buffer primitives at the same tolerance.

### 2.11 Hole preservation
- Every interior contour that survives topology reconstruction (§2.7) and is not
  merged away by width repair is a hole by construction — no separate "hole
  detection" pass is needed; it falls out of the containment tree.
- Constraint: holes must also individually satisfy tiny-hole thresholds
  (`AnalysisConfig.tiny_holes`, currently min_diameter 1.5mm) — but that check
  already exists in `analyzers/tiny_holes.py` downstream, so this stage's only job
  is to *not* accidentally weld a hole shut during width repair (bridges/widening
  must offset away from holes, not into them — implemented by excluding hole
  boundaries from the outward-offset candidate set in §2.8).

### 2.12 Smoothing
- Applied to raw pixel contours **before** primitive fitting (§2.6), not after:
  a light Gaussian/Chaikin smoothing pass on the pixel-space polyline removes
  staircase aliasing from the raster grid so the curvature estimator in §2.6 isn't
  fooled by pixel-quantization noise into over-segmenting a straight line into many
  tiny arcs.
- No smoothing is applied after primitive fitting — primitives are already exact;
  smoothing a fitted arc would just reintroduce error.

### 2.13 Simplification
- Vertex-count reduction happens twice, for different reasons, matching the
  existing engine's own two-tier approach (`thickness.simplify_for_buffering`
  exists for exactly this reason downstream):
  1. **Pre-fit**: Douglas-Peucker at roughly half the target chord tolerance,
     applied to raw pixel polylines before curvature analysis, purely for speed.
  2. **Post-repair**: after width/island repair, a final DP pass at the true
     tolerance (`EngineConfig.tolerance.simplify`) removes any redundant vertices
     the buffer/union operations introduced (Shapely booleans routinely emit
     collinear points at intersection seams).

### 2.14 DXF generation
- Not implemented here — this stage *is* `geometry_engine`'s existing DXF exporter.
  This pipeline's job ends at producing a valid `Document`.

### 2.15 Validation using the existing engine
- `Document` → `GeometryEngine.analyze(document, config)` → `AnalysisReport`,
  unchanged. If Must-Fix findings remain (e.g. a width repair didn't fully close a
  gap under floating-point slop), the pipeline can optionally do **one bounded
  auto-repair retry** informed by the specific findings (e.g. widen exactly the
  region `thin_features` flagged) before handing control back to the user — but
  never loop unboundedly; two passes max, then surface to the user like any DXF
  import would.

---

## 3. Data structures

| Structure | Purpose | Notes |
|---|---|---|
| `RasterMask` | 2D uint8 binary array + pixel→mm `Transform` | Thin wrapper; the `Transform` is literally `geometry_engine.geometry.primitives.Transform`, reused rather than reinvented. |
| `RawContour` | `(N,2)` float64 polyline + parent/hole hierarchy index + winding | Pixel or mm space depending on pipeline stage; tagged with a `space: Literal["px","mm"]` field to prevent stage-ordering bugs. |
| `FittedPath` | Ordered list of `Segment` (from `geometry_engine.geometry.primitives`) + closed flag | 1:1 precursor to a `geometry_engine.geometry.shape.Path`; kept separate only so repair stages can mutate segments before final freeze into the immutable `Path`. |
| `WidthField` | Sparse record of `(location, width, kind)` samples along medial structure | Kind ∈ {ok, thin, critical}; feeds both the repair planner and the GUI's future "heatmap" overlay. |
| `RepairPlan` | List of `(region, strategy, params)` before execution | Kept as data, not just applied inline, so the GUI can show "3 webs will be widened, 1 island will be merged" for user confirmation before committing — consistent with this project's preference for visible, reviewable actions over silent magic. |
| `PanelLayout` | Sheet count, panel bounding boxes, per-panel path assignment, joint list | See §9. |

All of these live only inside `img2vec`; nothing crosses into `geometry_engine`
except the final `Document`.

---

## 4. Libraries

| Need | Library | Why |
|---|---|---|
| Image decode | Pillow | Already the de facto standard; handles PNG/JPG/WEBP/EXIF uniformly. |
| Raster CV (denoise, threshold, contours, morphology) | OpenCV (`opencv-python-headless`) | Suzuki-Abe contours with hierarchy, Sauvola/Otsu, CLAHE, bilateral filter — all built-in, all C-speed. `-headless` avoids pulling in a GUI toolkit the app doesn't need (PySide6 is already the GUI). |
| Vector geometry (buffer, union, containment) | Shapely | Already a dependency of `geometry_engine` (`thickness.py`, presumably `topology.py`) — reuse, don't add a second geometry kernel. |
| Numerics (curvature, curve fitting) | NumPy / SciPy (`scipy.optimize.leastsq` for circle/LM fits) | Already implied by `primitives.py`'s NumPy use; SciPy is a natural, small addition. |
| Skeleton/medial axis (alternative width probe, see §7) | `scikit-image` (`skimage.morphology.medial_axis`) | Optional — only needed if the medial-axis width method is enabled instead of / alongside the morphological-opening method. |

No deep learning framework. This is a deliberate match to the "avoid deep neural
networks unless absolutely necessary" requirement — every stage above is classical
CV/computational geometry with well-understood, bounded-time algorithms.

---

## 5. Manufacturability analysis

| Defect | Detection | Repair |
|---|---|---|
| Floating islands | §2.9: connected-component analysis on final material minus holes | Bridge to nearest body, merge, or flag (ranked, §2.9). |
| Weak bridges | Width field (§7) sampled specifically at points that are graph cut-vertices/bridges in the material's connectivity graph — a bridge that's both a cut-vertex *and* near-minimum-width is the highest-priority repair target, since losing it disconnects a whole region. | Widen locally to target + safety margin (target × 1.15, configurable) since bridges take disproportionate mechanical stress. |
| Fragile tips / needle shapes | Curvature analysis on fitted contour: a vertex where the interior angle is small (< ~20°) AND the feature width tapers to near-zero within a short arc length. | Blunt/truncate (§2.8 table) or round the tip to a minimum radius. |
| Acute corners | Direct angle check between consecutive fitted segments — mirrors `analyzers/` `AcuteAnglesConfig.min_angle_deg` (15° default) so the same threshold governs both generation and validation. | Fillet with minimum machine-safe radius, or leave if the corner is convex and the material either side is well above minimum width (acute ≠ fragile unless it's also thin). |
| Tiny holes | Diameter check against `TinyHolesConfig.min_diameter` during hole extraction (§2.11), before they even reach the engine. | Enlarge to minimum diameter, or fill (remove) if decorative and small enough to be visually negligible. |
| Tiny slots | Same width-field method as thin webs, but for negative space (void) instead of material — probe the *complement* polygon. | Widen the slot (remove material) or fill it shut, depending on whether the slot is structural (a vent) or decorative. |
| Isolated components | Same as floating islands but for entire disjoint subpaths with no shared bounding region — likely separate design elements rather than a single logo's pieces. | Flag for manual placement review; do not auto-bridge unrelated design elements. |
| Impossible cuts | Self-intersecting fitted primitives (arc/line crossing itself) surviving from a bad primitive fit; degenerate zero-length segments. | Already covered by `analyzers/validity.py` and `duplicate_paths.py` downstream — this pipeline's job is to minimize how often they occur (tight tolerance in §2.6), not to re-implement detection. |

---

## 6. Panelization

**Input**: overall artwork bounding box (mm), selected sheet size (609.6×609.6 or
1219.2×609.6), a kerf/margin allowance, and the final `Document`'s paths with their
individual bounding boxes.

**Algorithm**:
1. If artwork fits within one sheet (with margin), no panelization — single output.
2. Otherwise, compute a **guillotine or shelf-packing tiling** over the artwork
   bounding box, sized to the sheet, with a "detail-avoidance cost function": a
   candidate cut line's cost is proportional to the number of *fitted primitives*
   (not raw pixels) it would cross, weighted by how close to the panel's own
   min-width threshold those primitives already are. Cut lines are searched in a
   small set of candidates (grid of positions at path-bounding-box gaps) rather
   than a continuous optimization — this keeps it deterministic and fast, and gaps
   between design elements are the *natural* place to cut anyway.
3. For each candidate tiling, evaluate: number of sheets, total waste area, number
   of primitives crossed. Pick the tiling minimizing sheets first, then waste, then
   crossings (lexicographic — matches "minimize material waste" being explicit in
   the brief while still respecting "avoid cutting through detail when possible").
4. Where a cut line unavoidably crosses geometry, split the crossed path at the
   cut using the same offset/bridge logic as §2.10, so each half of a split shape
   independently satisfies min-width at its new cut edge.
5. **Registration marks**: place small standard fiducials (crosses or corner
   notches, cut as regular geometry) at identical relative positions on every
   panel edge that borders another panel, so panels can be physically re-aligned
   after cutting.
6. **Alignment tabs**: at each panel-to-panel boundary, emit a small
   tab-and-slot pair (a protrusion on one panel, a matching notch on its
   neighbor) sized above the minimum feature thresholds, so panels self-locate
   during assembly without needing external jigs.
7. **Joining strategy metadata**: recorded per seam — which two panels, seam
   length, tab positions, and whether the seam falls on a straight run (weld/bolt
   candidate) or crosses a curved boundary (overlap-and-fasten candidate) — output
   as structured data alongside the DXF (e.g. a sidecar JSON), not just visually.

**Output**: `PanelLayout` (§3) → N `Document`s, one per panel, each independently
run through §2.15 validation before export, plus one assembly-reference drawing
showing how panels compose.

---

## 7. Width analysis algorithm

Two complementary methods, chosen by geometry complexity — this pipeline gets the
core method "for free" by reusing what already exists:

**Primary: reuse `geometry_engine.geometry.thickness.measure_minimum_thickness`
directly**, unmodified. It already:
- Takes a Shapely material polygon (which this pipeline produces at the end of
  topology reconstruction, §2.7).
- Binary-searches the critical opening radius with mitre-joined offsets (the
  file's own docstring explains at length why round joins are wrong for this and
  mitre joins are exact) — this correctness reasoning applies identically whether
  the polygon came from a DXF or from image tracing, so there is no reason to
  re-derive it.
- Returns exact `ThinRegion` locations, sorted by severity, with a resolved
  critical width — this is exactly the "detect every location where width < 4mm"
  requirement, and it's already tested and proven in production against the same
  4mm-class threshold.

Calling it during the repair loop (§2.8) rather than only at final validation
(§2.15) is the pipeline's actual job: **probe → repair the reported regions →
re-probe → repeat until `passes=True` or a bounded iteration cap**, using the
*same* function the validator will use later, so a pass here is guaranteed to be a
pass there (no risk of the repair loop declaring victory against a different
metric than the final gate checks).

**Secondary (optional, for visualization / coarse targeting before the expensive
binary search): medial-axis width field.** `skimage.morphology.medial_axis` on a
rasterized version of the material (only for this coarse pass — not for the
authoritative measurement, honoring the "no image dependency for a vector problem"
concern the existing docstring raises) returns, for every skeleton pixel, the
distance to the nearest boundary; doubling gives an approximate local width
everywhere at once, in a single pass, without any binary search. This is used only
to **rank which regions to send through the exact `measure_minimum_thickness`
probe first** (worst-approximate-width first) — cutting total repair-loop
iterations on complex images, never as the number that gates pass/fail.

Repair-strategy selection per flagged region uses local shape signals already
computable from the region geometry itself (aspect ratio of the thin patch, number
of boundary curves feeding into it, whether it sits between two disjoint bodies or
within one): see the decision table in §2.8.

---

## 8. Performance

Target: 3000×3000 image, full pipeline, few seconds.

| Stage | Cost driver | Mitigation |
|---|---|---|
| Decode/preprocess | O(pixels) | 9M pixels; OpenCV ops are C-speed, sub-100ms each. |
| Contour extraction | O(pixels) | Suzuki-Abe is linear in boundary pixels, not full image; typical line art has boundary pixel count orders of magnitude below 9M. |
| Primitive fitting | O(vertices) per contour, small constant (LM fit is iterative but on tiny per-arc point sets) | Pre-simplify (§2.13.1) before fitting so LM never runs on more than a few hundred points per arc. |
| Width analysis (binary search) | O(iterations × buffer cost), buffer cost ~O(n log n) in polygon vertex count | This is the one place the existing engine's own docstring already flags vertex count as the cost driver — `simplify_for_buffering` exists precisely for this, and this pipeline should call it (or its post-repair equivalent) before every probe, not just once. |
| Panelization | O(candidates × primitives) for candidate tilings | Candidate cut positions are bounded (bounding-box gaps), not a continuous search — keeps this linear-ish in path count. |

No stage requires GPU or a neural network; a 3000×3000 input should stay in the
low single-digit seconds on commodity hardware, dominated by the width-analysis
repair loop on complex geometry, which is also the one stage with a hard,
documented cost model already in the codebase to budget against.

---

## 9. Failure cases

- **Photographs / gradient art** (explicitly "future" in the brief): thresholding
  a photo produces either a blob or noise, not meaningful line art. The pipeline
  should detect this up front (histogram is not near-bimodal even after CLAHE,
  edge density is very high relative to any coherent contour count) and refuse
  with a clear message rather than silently producing garbage geometry — this is
  a "not yet supported" gate, not a repair target.
- **Text not converted to outlines**: same failure mode `svg_reader.py` already
  flags (`<text>` is skipped with a note) — an image of a logo with live text
  layers isn't applicable here since images have no text layer, but OCR'd/rendered
  text will trace as normal shapes, some of which (thin serif strokes) will hit
  the width-repair path hard and may become visually different from the source
  font at small sizes. Worth a specific warning when a repaired region's area
  delta versus original exceeds a threshold — "this repair changed the shape by
  X%, review it" rather than a silent pass.
- **Extremely high contour-count scans** (heavy paper texture surviving denoise):
  performance mitigation (§8) assumes contour count stays reasonable; a scan that
  still has thousands of tiny speckle contours after cleanup should trip the
  connected-component area floor (§2.4) harder, with the threshold auto-raised and
  reported, rather than feeding all of them into primitive fitting.
- **Ambiguous fill vs. line intent**: an image where it's genuinely unclear
  whether the dark region or the light region is meant to be cut (checkerboard-
  like patterns). Default to "dark = material" but make it a one-click toggle in
  the GUI with a live preview — not an algorithm decision to get exactly right.
- **Repair loop non-convergence**: pathological geometry where widening one region
  creates a new violation elsewhere (rare, but possible near densely packed
  detail). Bounded iteration cap (§2.15) turns this into a manual-review surface
  instead of an infinite loop or a silently-wrong "pass."
- **Unit ambiguity**: image has no DPI and the user skips the "physical size"
  prompt. Following the existing `units.mode: strict/permissive` precedent in
  `EngineConfig`, this should be a hard stop in strict mode and a loudly-flagged
  assumption in permissive mode — never a silent 96dpi guess for something going
  to a laser.

---

## 10. Future improvements

- **Photograph support**: would need actual segmentation (e.g. classical
  watershed/GrabCut first, since these remain deterministic and DNN-free; a
  learned segmentation model only if classical methods prove insufficient for the
  target photo styles — keep the "avoid DNN unless necessary" bar explicit here).
- **Machine-profile-aware repair targets**: currently the brief fixes 4mm
  globally; `geometry_engine.config.MachineConfig` already models material
  thickness per job, so a natural extension is deriving minimum width from
  material thickness/kerf rather than a fixed constant, exactly the way
  `MachineConfig`'s docstring already argues thresholds should follow material.
- **Interactive repair review in the GUI**: surfacing `RepairPlan` (§3) as a
  reviewable list with accept/reject per region, rendered on the existing
  PySide6 canvas (`gui/canvas.py`) before committing — consistent with the
  project's established preference for visible, confirmable actions.
- **Learned primitive-fit assist**: for very organic scanned art where classical
  corner-detection under-performs, a lightweight learned corner/curve classifier
  could suggest dominant points for the human/algorithm to confirm — opt-in, not
  a default, and only after classical methods are shown to be insufficient on
  real customer files.
- **Vectorization confidence score**: per-path metric of how much the fitted
  primitive deviates from the traced pixels, feeding into the eventual
  manufacturing score alongside the existing analyzers.
