# DECISIONS

Log of choices, borderline calls (with lean) and findings. Newest phase last.

## Phase 0: inventory (2026-11-07)

**Images.** 10 uint16 LZW RGB TIFFs in `../image_data/depth_and_surface_normal_edges` (all `*.tif`, none `*.tiff`):
taiwei_cui_070, 075, 076, 079, 080, 082, 083, 084, 088, 090. Landscape 1023×768 (W×H): 070, 075, 084, 088, 090.
Portrait 768×1023: 076, 079, 080, 082, 083. Byte-identical copies sit in `../log_chromaticity/data/batch1/images/`.

**ISD maps.** All 10 exist: `../log_chromaticity/data/batch1/output/<stem>_isd.tiff`. They are float32 with |v| = 65535
and the same size as their images, and were written in one batch run on 2026-11-05 at 11:05.
- **Route: default (512×512 and back), not `--full-res`.** The evidence is the ViT patch-seam periodicity in |∂²n|.
  The 768-px axis peaks at 24 px (= 16·768/512) and never at 16 px. The 1023-px axis peaks at 32 px (= 16·1023/512).
  On 082 the 768-px axis is flat, so that axis is inconclusive. Shell history also shows the command with no
  `--full-res`. Check script: scratchpad `check_isd_period.py`, not kept.
- Spatial spread: the median deviation from the image-mean n is 0.16–1.68°, and the maximum is 0.6–4.1°. The worst is
  084, then 079.
- **The median angle to neutral (1,1,1)/√3 is 2.5–10.7°.** It is lowest on 070 (2.5°), 079 (2.7°) and 082 (3.5°).
  The lightness-only test (is Δp closer to neutral than to n?) can't be resolved there, because those angles are
  comparable to the ISD error. That affects the Phase 4 ambiguous class.

**Existing pipeline pieces (set difference).**
- Step-edge detector: `../edges/step_edges.py`, run as `--detector step` of `edges.run_canny_batch`. It's an untracked uv
  project with skimage and no cv2. Only a **canny** run exists on disk (`edges/runs/default`). No step run is saved; the
  eval computes step detections on the fly.
- geom_v1_1: `../geometry/dedicated/baseline_output/stage_b/geom_v1_1/<stem>.npz["w"]`, (H,W) float16 in [0.05, 1], in
  the stored frame. All 10 stems are present. On 070, 19% of pixels have w < 0.5.
- Material edges: `../log_chromaticity/material_edges.py`. **No outputs on disk.**
- **The subtraction step itself was not found** in any code. `edges/README.md` describes it only as "a later step".
- Bonus: `../edges/eval/labels/dev/` has 26 hand-labelled illumination boundaries plus texture-negative boxes on exactly
  these 10 images. It could serve as a third real benchmark, for recall only.

**Environment.** `illumination_edge/` has no uv project, and the repo-root `pyproject.toml` is deleted in the working
tree (unstaged, not by me).
- Lean: run with `uv run --project ../log_chromaticity`. It has numpy, scipy, cv2, tifffile and imagecodecs, which is
  all `material_edges.py` needs.
- Use `PYTHONDONTWRITEBYTECODE=1` so the import doesn't write `__pycache__` into the read-only directory.
- Run the step detector through `--project ../edges` and consume its npz outputs, instead of adding skimage.
- Prefix every command with `env -u PYTHONPATH` (ROS leak).

**Doc mismatch.** `lcp2d_shared.py` lives in `../log_chromaticity/clustering/`, not at the top level.

**Corrections and answers (2026-11-08):**
- `edges/README.md` calls the 26 `edges/eval/labels/dev` boundaries "hand-placed"; the user says they are not.
  Provenance is below. They are not scored for now.
- The repo-root `pyproject.toml` question came back as an unfilled template, so I left it alone. It doesn't affect
  `--project` runs.

### Provenance of the 26 dev boundaries
- They were converted by `edges/eval/convert_prototype_specs.py` from the literal `SPECS` dict in
  `edges/prototype_ref/gt_specs.py`. No script that generates that dict exists anywhere in the repo.
- The prototype files reference `/home/claude/raw`, `/home/claude/viz` and `/home/claude/exp`. That is the home
  directory of a Claude sandbox session, so the specs were written in an AI-assistant session.
  - `VIZ` held the vanilla-Canny `<stem>_edges.png` overlays, read by `evaluate.py`.
  - 238 of the 268 coordinates are multiples of 10, and 97 are multiples of 50. So the seeds and ROIs were placed by
    eye on previews, not measured. Whether the session looked at canny overlays when placing them can't be
    determined from the files.
- Pixel GT (`make_gt.py`, ported exactly as `edges/eval/gt.py`) involves **no edge detector**:
  1. log luma with eps = 1e-3 · p99, then a σ = 3 mask-normalised Gaussian, giving S;
  2. the 9×9 medians at the dark and lit seeds, and `mid` = their mean;
  3. the connected component of `S < mid` containing the dark seed, inside the ROI expanded by 5 px;
  4. its inner boundary, kept where a two-sided step at offsets t ∈ {6, 15, 30} px is ≥ half the seed difference.
- What follows from that construction:
  - It is luma-only and threshold-based, so any luminance boundary between the seeds qualifies, material or
    illumination.
  - It shares preprocessing with the step detector: same luma, same eps, same normalised Gaussian. Its acceptance
    test is a far-sided two-sided step, like the detector's own step test.
  - The detector variants were compared on these labels: r_step 1.3/1.4/1.6, persistence, σ.
  - So the baseline is doubly favoured on them, through shared construction and through selection.

## Phase 1: synthetic shadow benchmark (2026-11-08)

Files:
- `common.py`: paths, I/O, `isoline`, `dist_to`, `estimate_noise_robust`.
- `make_benchmark.py`, `bench_score.py`, `check_benchmark.py`.
- Outputs in `outputs/benchmark/`.
- Run: `illumination_edge/run.sh <script>.py --help` from any directory (wrapper added 2026-11-08; the bare
  `uv run --project ../log_chromaticity` form only works from inside `illumination_edge/`).

### Full-res ISD maps
- Written to `outputs/isd_fullres/` on the GPU.
- Angle between the full-res and resize-512 maps: median 0.07–0.86° per image, p95 up to 3.1° (090), max 5.3°
  (079).
- The benchmark uses resize-512.

### Design choices
Borderline items are marked **[B]**, with my lean.
- **[B] Twins.** Each of the 60 variants gets a δ = 0 twin `<id>_d0`: same occluder, s, w and noise draw. That's 120
  injected images, which isolates the effect of ISD error. Alternative: 6 variants plus one δ = 0 variant per image.
  Lean: twins.
- **[B] Rotation axis.** It's random but ⊥ to the image-mean ISD (random azimuth). The realized error then equals δ
  (median deviation from δ 0.005°). A fully random axis would give δ·|sin θ|, sometimes about 0. Lean: ⊥ axis.
- **Parameter sampling.** s, w and δ are Latin-hypercube samples over all 60 variants, so the ranges are covered
  evenly.
- **Occluder types.** Per image, the cycle is blob, polygon, bars, blob, polygon, dappled: 20/20/10/10 overall.
  Each variant draws 8 occluder candidates and keeps the one with the largest fraction of its isoline on lit pixels,
  with at least 300 px of contour on lit pixels.
- **Penumbra.** γ_inj = 1 − Gaussian(occluder, σ = w/2.563), so w is the 10–90 % width. Edges are antialiased:
  polygons are rasterized at 1/16 px, and smooth-field masks use a first-order signed-distance threshold.
- **Lit gating.** γ_eff = 1 − lit·(1 − γ_inj). This is the physics: an occluder changes nothing where direct light is
  already blocked.
- **[B] Lit criterion.**
  1. Bin pixels by in-plane log chroma, using the per-pixel ISD and 0.08-log bins.
  2. A pixel is lit if L ≥ (local same-bin max over 201 px) − 0.6 AND L ≥ (global same-bin p98) − 1.2.
  3. Flip islands of either label smaller than 0.4 % of the image.
  4. Exclude sky (geom_v1_1 `sky_mask`), invalid pixels and rare bins.
  - Lean: keep it. Its errors are mostly conservative: dark materials and box faces called "not lit" only lose
    coverage.
  - Known non-conservative failure: 070's shadowed alley floor is called lit, so shadows are injected onto shadow.
    Likely cause: 070's ISD is only 2.5° from neutral, so the shadow floor lands in another chroma bin.
  - Review sheet: `outputs/benchmark/lit_sheet.png`.
- **Lit coverage.**
  - Pooled, **62.8 %** of the injected occluder isoline length falls on pixels judged lit. Per variant: median 72 %,
    IQR 56–86 %, min 35 %.
  - Per image, the median is 46 % (075) to 93 % (084). Per type: polygon 86 %, bars 73 %, blob 65 %, dappled 64 %.
- **GT centreline.** The thin γ_inj = 0.5 isoline, on lit pixels (lit mask eroded 2 px), valid pixels, ≥ 8 px from
  the frame. This gives 210,903 px over 60 variants; dappled carries 60 % of them.
  → `bench_score` reports pooled and per-variant-mean metrics.
- **Saturated / invalid pixels.** They are not injected (lit = 0), so they stay invalid for every detector.
- **[B] Scoring.**
  - "Not in the original output" means more than 2 px from an original detection (`--tol-orig`).
  - Confusion counts only *new* material detections: more than 2 px from the original's material edges, so real
    material edges crossing the contour don't count.
  - False alarms also exclude pixels within t of the gate edge. That's where the lit gating ends an injected shadow:
    it is a real illumination step of |s − s_real| that GT doesn't label.
  - Lean: all three as described.
- **Not done.** s is constant per variant, with no surface-orientation modulation. That favours Phase 5's
  step-constancy test. Lean: add optional modulation before Phase 5.

### Noise model
**`material_edges.estimate_noise` overestimates low-intensity noise 10–50× on these images.**
- Example: 070 R at I ≈ 270, fit 40,804 against a measured floor of 774.
- Cause: the linear NNLS fit is dominated by bright bins whose 5th-percentile "floor" is contaminated by texture.
- **This is not a silent fork.** `common.estimate_noise_robust` uses exactly the same floor statistic (bins, p5/0.75)
  but fits var = g·I + r2 in log space, with one-sided trimming of upward outliers.
  - Median log residual for I < 4000 is within ±0.13 on most image-channels.
  - Exceptions: 084 G +0.66, 090 G +0.42 and 088 R +0.26. These underestimate noise, so the injected noise there is
    too low.
- The benchmark uses the robust fit by default (`--noise-model me` selects the original).
- **[B] for Phase 4.** σ∥ depends on this model. Lean: use the robust fit there too. `material_edges` itself
  (read-only, and used by the baseline) keeps its own fit; the baseline stays unchanged.

### Checks (`check_benchmark.py`, 96 umbra regions)
- Measured umbra step |Δlog| / s: 1.000 (p5–p95 1.000–1.004).
- Angle to n_inj: median 0.009°, p95 0.105°.
- Angle to the ISD minus δ: median 0.005°.
- Noise on originally flat umbra pixels, median measured/model:

  | channel | compensated, median (p5–p95) | uncompensated |
  |---|---|---|
  | R | 0.96 (0.74–1.05) | 0.23 |
  | G | 0.96 (0.78–1.15) | 0.28 |
  | B | 0.99 (0.85–1.10) | 0.29 |

- Scorer self-test: oracle detections give recall 1, false alarms 0, confusion 0. Runtime: about 4 min for the
  build and about 1 min for the check.

## Phase 1b: review follow-ups (2026-11-08)

The user's decisions: keep the lit criterion, the twins, the ⊥ axis and the three scoring definitions; use
estimate_noise_robust in Phase 4 only (the reference baseline keeps material_edges' own fit). The 26 prototype
boundaries are an optional overlay in the annotation tool and are never scored.

### 070 manual exclusion
- `masks/taiwei_cui_070_exclude.json`: two polygons forced to "not lit". Preview:
  `masks/taiwei_cui_070_exclude_preview.png`.
  - A: the alley floor and the shadowed band of the left wall below its shadow line (y ≈ 396–400). The sunlit floor
    patch at the alley end (x 600–700, y 400–450) stays lit.
  - B: the shaded face of the right building (x > 785).
- **This is a proposal; it needs your check.**
- 070's lit fraction drops from 70.0 % to 30.4 %. The pooled share of isoline length on lit pixels drops from
  62.8 % to 59.1 %.

### Metrics
- **Primary metric: recall on lit-surface centreline pixels.** That is already what C is.
- **Non-lit remainder `nonlit_new`:**
  - Pixels: the occluder isoline on not-lit surfaces, where nothing was injected, excluding pixels within t of C.
    Without that exclusion, even the oracle scores 0.017, because those pixels border the ends of the lit centreline.
  - Value: the fraction of those pixels with a new illumination detection within t. Ideally 0.
- **`bench_score` reports** each set (base / d0 / sv) twice: over all images, and without 070 (`--exclude-stems`).

### Under-noised channels
- A channel is flagged when the robust fit's median log residual for I < 4000 exceeds 0.2: **084 G (+0.66), 090 G
  (+0.42), 088 R (+0.26).**
- The flag appears in the manifest (`undernoised`), in per_variant.csv and as a stratum ("undernoised image").

### Step variation: `_sv` variants
There are 60 of them, one per base variant. Each shares its base's occluder, w, δ, n_inj and noise draw.
- **Step field:** s(x) = s · m_surface(x) · (1 + a·f(x)).
  - (a) a smooth Gaussian random field f ∈ [−1, 1] (σ 60–150 px, scaled by its 99th |percentile|), with
    a ~ U[0.2, 0.3];
  - (b) a per-surface multiplier m, log-uniform in [0.7, 1.3], over the surfaces separated by geom_v1_1 w < 0.5.
  - Surfaces: 4-connected components of w ≥ 0.5 with area ≥ 0.5 %. Pixels on edge bands and small pieces take the
    nearest surface's label. That gives 3–10 surfaces per image. The step is softened by a σ = 1 px blur.
- **[B] Open bands.** The w < 0.5 bands don't always close, so some geometric edges separate no surfaces and get no
  s step. An example is 070's left-wall/floor crease. Lean: accept.
  - Alternative: derive s from the surface normals: s = log(1 + ρ·max(n̂·l, ε)) for a random sun direction l.
    That's more physical and steps at every crease, but it isn't "w < 0.5" as specified.
- **Measured:** 404 shadow/surface-boundary crossings. 46 of 60 `_sv` variants have at least one; the median is 3
  per variant.
- Relative s jump at a crossing (|Δs| / s): median 0.16 (IQR 0.09–0.25).
- **Don't-care for false alarms.** Region boundaries inside the injected shadow (`sjump_edge`) are excluded from
  false-alarm counting, like gate_edge: the s step makes a real but unlabelled edge there.

### Checks after the rebuild
- Step ratio is 1.000 in all three sets (p95 ≤ 1.003). For `_sv` it's measured against the mean of s_field over the
  umbra.
- Noise floor ratio: median 0.95–0.99. Uncompensated it would be 0.25–0.33.
- Oracle: recall 1, false alarms 0, confusion 0, nonlit_new 0 in every set.
- The build now takes 6.2 min and writes 180 images.

## Phase 2: annotation tool (2026-11-08)

### Choice of tool
- WSLg is present (DISPLAY=:0) and tkinter imports, but **matplotlib is not installed**. So the tool is a single
  self-contained HTML page with no dependency added. No question was needed.
- `annotate_pairs.py build` writes `outputs/annotate/annotate_pairs.html` (32 MB). It embeds per image:
  - the tonemapped view (p99.5, gamma 2.2), using `common.tone`, the same as the previews;
  - a ×4 view;
  - a bad-pixel overlay;
  - the candidate overlay.
- **Bad pixels:** saturated means any channel ≥ 65000. Near-black means any channel < max(64, 5·σ_read), with σ_read
  from estimate_noise_robust. Specular highlights aren't detectable this way; the guide says to judge them by eye.

### Candidates
- The 26 boundaries are embedded unless `--no-candidates`. They are hidden until `c` is pressed.
- What's shown: the ROI boxes, D and L seeds, and the magenta GT trace from `edges/eval/results/dev/gt`.
- Verdict keys: 1 true / 2 partly / 3 not illumination. Verdicts go to the JSON and to `<out>_candidates.csv`.

### Saving and export
- **Saving:** localStorage autosave (wrapped in try/catch), `s` downloads the JSON, and `load JSON` resumes.
- **[B] Pair index.** The pair label shown on screen is the global pair index, not a per-image one. It's only cosmetic.
- **`export`:**
  - the CSV with the specified columns;
  - **[B] extra QC columns:** `a_n_valid, b_n_valid, a_n_bad, b_n_bad, isd_map`. Lean: keep them.
  - the ISD defaults to resize-512 (`--isd-dir` switches);
  - patch medians over valid pixels only;
  - no pair is ever filtered.

### Tests
- **Headless self-test.** Windows Chrome `--headless --dump-dom` on `annotate_pairs.html#selftest` drives the real key
  and click handlers through: A/B placement, i/m/b, `[ ]`, undo, image switching, e/x/c and a candidate verdict.
  Result: PASS.
  - Synthetic clicks need an integer zoom, because event coordinates are rounded to whole screen pixels.
- Screenshot: `outputs/annotate/selftest_screenshot.png`.
- **Export check** on 088 candidate #1's seeds, a real shadow: Δ∥ = 2.82 and 2.48 for the two pairs, at 3.3° and 1.1°
  from the ISD.

## Phase 2b: edit mode and review list (2026-11-08)

Requested: an edit mode, JSON/CSV loading, a review CSV, an audit log, and tests. Existing behaviour and formats are
kept, and `t` stays the stable pair ID. These are additions:

- **[B] Edit-mode key is `E` (Shift+e), not `e`.** `e` was already the ×4 exposure toggle, so `E` keeps every existing
  key unchanged. Lean: keep `E`. To swap, change one line in `keydown`. There is also a toolbar button.
- **[B] With a review CSV loaded, `n`/`p` step through the listed pairs.** `N`/`P` (Shift) still change image, and
  "close review" restores the old `n`/`p`. Opening a listed pair enters edit mode and selects it. A listed pair that
  was deleted is drawn dashed; `r` restores it.
- **[B] Pixel data for the patch QC is in a sidecar folder.** The raw uint16 pixels go to
  `outputs/annotate/annotate_pairs_data/` (45 MB, one `.js` per image, loaded only when needed). They are lossless:
  horizontal deltas split into byte planes, then zlib. Embedding them would have made the HTML about 77 MB. Keep the
  folder next to the HTML. Without it, editing still works, but the QC lines say "pixel data missing".
  - No ISD data is in the tool.
- **Plateau check.** Each patch is moved `--plateau-shift` = 3 px further from the edge, along the A–B line. The check
  is ‖median log RGB(moved) − median(original)‖ divided by the step ‖median A − median B‖. The info panel shows it per
  patch next to the valid and bad counts, which use the exporter's definitions.
  - **[B] `--plateau-tol` = 0.10** is the flag threshold and the `g` pass criterion. Lean: keep it.
  - Browser and exporter agree exactly on the test patches: identical counts, median difference 0.
- **`g` suggestion.** It proposes the largest h ≤ 4 for which both patches are fully valid (n_valid = (2h+1)², no bad
  pixels) and both plateau fractions are ≤ tol. The suggestion is drawn dashed and is applied only on Enter.
- **Per-endpoint half-sizes (Alt+[ / Alt+]).**
  - When the two ends differ, the pair stores `half_a` and `half_b`, with `half` = min. Equal ends store `half` only,
    as before.
  - **[B] The CSV gets four columns appended at the end:** `t, half_a, half_b, n_edits`. All existing columns are
    unchanged. `t` is what a review CSV needs.
- **Audit log.**
  - Each edit appends `{op, at, before, after}` to the pair's `edits`. `before` and `after` hold only the changed
    fields.
  - Consecutive arrow nudges of the same end within 1.5 s are merged into one edit and one undo step. A drag is one
    edit.
  - `u` restores the exact state before the edit, including its log entry. An undone edit therefore leaves no record.
  - Delete moves the pair to the top-level `deleted` list, with `deleted_at` and `deleted_index`. Restore puts it back
    at the same index and logs `restore`.
  - **[B] Annotate-mode `u` on a committed pair** now also moves the pair to `deleted` (op `remove`) instead of
    dropping it. Lean: keep it, since nothing disappears.
- **Saving.**
  - JSON `version` is now 2. It adds `deleted`, `loaded_from`, `n_pairs`, `n_edited` and `n_deleted`.
  - The download name is always new: `pairs_<UTC time>[_k].json`. It never equals a loaded file's name or the
    previous save.
  - A browser can't overwrite files in any case.
- **Export.**
  - Several JSON files are merged by `t`. The newest `saved_at` wins, so successive snapshots of one session (the
    usual `pairs_*.json` glob) no longer duplicate pairs, and a pair deleted later is not exported.
  - Export reports how many exported pairs were edited, how many were deleted, and how many older records were
    superseded.
  - Export refuses to write onto an input JSON.
- **Tests.**
  - Headless Chrome `#selftest`: 64 checks, PASS. They cover the original annotate path, selection (segment hit,
    hit-radius boundary, empty-click deselect, Esc, Tab and Shift+Tab), every edit key, nudge merging, drag, undo
    chains, `g` with and without a usable suggestion (the usable case uses a pair across a real step, found by search),
    Delete and Backspace, restore and the undo of both, review-CSV navigation (reasons, image switch, a deleted listed
    pair, a missing t, end of list, `N`), a JSON save/load round trip through the real save blob, and save-name
    uniqueness.
  - Exporter check: two snapshots; the newer one edits pair 1, deletes pair 2 and adds pair 4. Rows exported: t 1, 3,
    4. The edited values and `half_a`/`half_b` are correct, the counts are reported, and writing onto an input is
    refused.

## Phase 3: reference baseline on the synthetic benchmark (2026-11-08)

Approved before this phase: edit mode, including decisions 1–6. `outputs/annotate/annotate_pairs_data/` is in
`.gitignore`; `outputs/` already covered it.

### Methods (`baseline_ref.py`; comparison only, nothing tuned)
- **step_raw.** The `../edges` step detector at its defaults (`--detector step`, no other flags), run with
  `uv run --project ../edges python -m edges.run_canny_batch` from the codebase root. Its npz `coords` are read back.
  - The originals go through a folder of symlinks, `outputs/baseline/step/_orig_inputs`, because the image folder
    also holds `archived/`.
  - The config recorded in the npz meta is the defaults: σ 2/4/8/16, r_hi 1.5, r_lo 1.25, r_step 1.4.
- **Material edges.** `material_edges.detect(img, isd)` at its defaults: α 0.06, floor 0.03, lo 2, hi 4, and its own
  `estimate_noise`, which is the original fit, as decided.
  - The ISD map is the raw resize-512 map, read as its CLI reads it. Every benchmark image gets the map of its source
    image (manifest `isd`). That is the benchmark design: δ is the map's error.
- **ref_w{0.5, 0.3, 0.7}.** Step pixels minus those within 2 px of (geom_v1_1 w < thr) or of a material edge.
  `material` = the material edges.
- **Diagnostics.** `diag_geom_w0.5` removes geometry only; `diag_mat` removes material only.

### Scoring changes
- **bench_score.** Pooled numbers now carry 95% bootstrap CIs over **variants** (2000 resamples, seed 0). Variants are
  the independent units; pixels on one contour are not.
- **pairs_score.py** (new; for the real pairs).
  - The segment test reads `half_a`/`half_b`, falling back to `half`.
  - The A–B segment is rasterised 4-connected, so no 8-connected 1-px curve can cross it unseen. Self-test: 2000
    random crossings, none missed.
  - Pixels inside either patch square are removed.
  - i and b pairs are scored by default. m pairs are scored only with `--types m`, which waits for your m review.
  - CIs: a bootstrap over pairs, as specified.
  - **[B] An image-cluster bootstrap CI is added for the pooled numbers.** With only 10 images and correlated pairs,
    the per-pair CI is too narrow. Lean: report both, and quote the image-level one in REPORT.md.
  - Real pairs have not been scored yet; that waits for your cleaned export.

### Results (base set, all images; per-variant CIs; full table in `outputs/scores/phase3_table.md`)

| method | recall [95% CI] | material confusion | FA / 1k centreline px | non-lit new |
|---|---|---|---|---|
| step_raw | 0.842 [0.764, 0.923] | – | 223 | 0.041 |
| ref_w0.5 | 0.707 [0.631, 0.787] | 0.035 [0.026, 0.045] | 185 | 0.031 |
| ref_w0.3 | 0.729 [0.652, 0.808] | 0.035 | 194 | 0.034 |
| ref_w0.7 | 0.690 [0.616, 0.769] | 0.035 | 178 | 0.030 |
| diag_geom_w0.5 | 0.722 | – | 177 | 0.030 |
| diag_mat | 0.816 | 0.035 | 245 | 0.045 |

- **Recall loss in the reference.** Of the 13.5 points the reference loses, the geometric mask costs 12 and the
  material removal 2.6. Shadows cross geometric edges often, and the 2 px removal cuts the shadow edge wherever it
  does.
- **Sensitivity to δ.** None: d0 and base agree to within 0.002. The step detector ignores the ISD, and material
  confusion is 3.4% vs 3.5%.
- **_sv set.** About 0.01 below base.
- **Without 070.** About 0.015 lower.
- **Weak spots of the step detector.**
  - Small s: recall 0.63 for s < 1. r_step = 1.4 is a step of 0.34 in log luma, about s/√3 for a grey ISD, so s ≲ 0.6
    is below its floor by design.
  - Very hard edges: recall 0.63 for w < 3.
  - Dappled occluders: 0.78.
  - Image 075: 0.53.
- **False alarms (step_raw).**
  - 44% lie 1–2 t from an isoline, i.e. offset or double responses beside the shadow edge.
  - 35% are in the umbra, 37% on the lit side.
  - 69% come from variants with w ≥ 6.
  - The FA metric counts injected-image detections that are not in the original. Removing pixels can therefore raise
    it (`diag_mat` 245 vs 223), because the material edges differ between the original and the injected image.
- **Synthetic-pair check of the segment scorer.** 1002 GT-derived i pairs, placed just outside the penumbra.
  - Segment recall: step_raw 0.929 (image-CI [0.884, 0.965]), ref_w0.5 0.803.
  - Material crossing for ref_w0.5: 0.114. It includes material edges already in the image, which a human annotator
    would avoid.
  - The scorer behaves sensibly. Segment recall is above pixel recall, as it should be for a crossing test.
- **Runtime per image** (8 parallel workers, so contended): step 1.0 s; material 4.0 s (1.4 s alone).

## Phase 3b: review follow-ups (2026-11-08)

1. **Image-level bootstrap everywhere.**
   - `bench_score` CIs now resample source images: all variants of an image move together.
   - `pairs_score` pooled numbers carry the image CI.
   - REPORT.md will quote image-level CIs.
   - ref_w0.5 base recall: 0.707 [0.619, 0.789], against [0.631, 0.787] with the per-variant CI.
2. **Coverage recall** = an illum detection within t, OR within 2 px of geom w < 0.5. It is in every summary and in
   the table (`outputs/scores/phase3_table.md`).
   - step_raw: 0.866 [0.798, 0.933]
   - ref_w0.5: 0.852 [0.778, 0.921]
   - The geometric mask therefore costs the reference 13.5 points of recall but only 1.4 points of coverage. The edges
     it removes are mostly ones geometry explains.
3. **Localization of step_raw** (`phase3_diag.py localization`; `outputs/scores/diag/localization_step_raw.png` and
   `.json`). Signed distance from each centreline pixel to the nearest new detection; + = lit side.
   - Overall:
     - median −1.0 px; 64% of nearest detections on the shadow side, 21% on the lit side, 15% exact;
     - 3.9% have no detection within 20 px;
     - within t 0.782, within t+1 0.816.
   - The shadow-side bias is expected. The GT centreline is the linear γ = 0.5 isoline. A log-domain step is centred
     where L_A + γL_D = √(L_A(L_A+L_D)), i.e. at γ = (√(1+r) − 1)/r (0.27 for s = 2). On the blur profile that point
     lies about 0.24 w toward the shadow, inside t = w/2.
   - w < 3: median 0, 39% exact, within t 0.556, within t+1 0.599.
     - The tails (5th and 95th percentiles at ±13 px) are genuine misses, not tolerance: t+1 adds only 4 points.
     - Half of this stratum's centreline is 075 v5 (see 6).
   - **recall_t1** (tolerance t+1) is in every summary: step_raw 0.871, ref_w0.5 0.736.
4. **Locality.** False alarms more than 20 px from every pixel the injection changed are reported apart (`fa_far`).
   - step_raw: 5.3 / 1k centreline px of 223, i.e. 2%. The step detector is essentially local.
   - ref_w0.5: 16.4. diag_mat: 33.7.
   - The extra non-local FA comes from the **material detector**. Its global noise fit (`ME.estimate_noise`, NNLS)
     shifts with the injected shadow: on 10 base variants the per-channel g or r² changed by 0.39–6.4×.
   - As a result, 8.3% of its material pixels more than 20 px from any change are new. The set difference then lets
     different step pixels through far from the shadow.
   - Phase 4 will report the same check for `estimate_noise_robust`.
5. **Reference confusion vs δ** (`phase3_diag.py confusion`; image CIs; paired, so the same variants with only the
   ISD rotation changed):

   | variants | n | base (δ > 0) | δ = 0 twins | difference |
   |---|---|---|---|---|
   | all | 60 | 0.0353 [0.021, 0.048] | 0.0342 [0.021, 0.047] | +0.0011 [−0.0010, 0.0034] |
   | δ ≤ 3.43° | 52 | 0.0345 | 0.0344 | +0.0001 [−0.0013, 0.0019] |
   | δ > 3.43° | 8 | 0.0384 | 0.0333 | +0.0052 [−0.0018, 0.0114] |

   - Nearly all material confusion on injected shadows is present at δ = 0. It doesn't come from ISD error; it comes
     from the shadow itself, through texture-variance changes (D_tex) and the shifted noise fit.
   - Above α = atan 0.06 = 3.43° there is a +0.5-point effect, but only 8 variants fall there and the CI includes 0.
6. **Why 075's recall is 0.53.**
   - 075's pooled recall is dominated by one variant: v5, a dappled shadow with s = 0.63 and w = 2.7. Its 10,796
     centreline px are 65% of 075's, and its recall is 0.34. The other five variants range from 0.61 to 0.99, and
     075's per-variant mean is 0.76.
   - v5 is too weak for the step detector's thresholds.
     - 075's ISD is bluish-deficient (mean n = 0.62, 0.62, 0.48), so a step of s = 0.63 along n is only 0.372 in log
       luma (luma/s = 0.59 on all 075 variants).
     - That clears the two-sided minimum ln r_step = 0.336 but not the hysteresis seed ln r_hi = 0.405. Only
       pixels where texture or noise pushes the gradient over 0.405 seed an edge.
   - Dapple size is secondary. Recall is 0.22–0.24 where the shadow or lit patch has an inscribed radius < 8 px, and
     0.36–0.37 on larger ones.
   - This is the step detector's floor, not a problem with 075's data.
   - The same variant also makes up half of the w < 3 stratum, which explains most of that stratum's low recall.
7. **[B] Recall definition.**
   - The approved recall counts every injected-image illum detection within t, including ones already present in the
     original image. On its own, that credits **chance recall**: the fraction of the centreline within t of the
     original's detections. Chance recall is 0.159 for step_raw and 0.087 for ref_w0.5.
   - Counting only new detections (more than 2 px from the original's), recall is 0.782 and 0.681.
   - The inflation favours dense detectors, but the ranking doesn't change.
   - Both numbers are now reported (`recall_chance`, `recall_new`).
   - Lean: keep the approved recall as primary, always show `recall_chance` beside it, and apply the Phase 6 decision
     rule to both recall and `recall_new`.

## Phase 4: direct pixel-level detector (2026-11-08)

`illum_edges.py`: subcommands `detect`, `features`, `tune` and `apply`; the full model is in its docstring.

### What it computes
- **Statistics.** Half-disk statistics come from material_edges' moment machinery, imported, not copied: 8
  orientations at three scales.
  - fine: full resolution, radius 4
  - coarse: half resolution, radius 6
  - coarser: quarter resolution, radius 6
  - Noise model: `estimate_noise_robust`.
- **E = |Δ∥| / σ∥.** σ∥ is the along-ISD spread of the two sides. Each pixel takes the scale and orientation with the
  largest E.
- **D is material_edges' formula.** Its numbers are identical to `ME.boundary_strength` (max abs diff 0).
  - Material edges are built with `ME.detect`'s logic: the coarse scale decides existence and the fine scale
    localizes within 3 px.
  - Parity: with ME's own noise fit, IoU against `ME.detect` is 0.987–0.994. The small residual is the coarse-scale
    validity mask.
- **Runtime:** 3.0–4.3 s per real image (default threads); 3.2–4.3 s single-threaded. Under the 5 s target.
- **Parity of the two paths:** `apply` (from the cache) is identical to `detect` on all 10 originals.

### Design changes made during the phase (each forced by a measured failure)
1. **[B] Penumbra allowance in signature 1.**
   - Inside a penumbra, the log step between two partly lit levels is log(1+γ₁r) − log(1+γ₂r), with r = e^{s n} − 1.
     It is not parallel to n: its tangent sweeps from r to r/(1+r), about ±5° at s = 3, within the n–neutral plane.
   - On true shadow pixels the deviation was mostly along e₁, the in-plane direction toward neutral (median 1.9°, p90
     8.1°), against e₂ (median 1.35°, p90 4.5°). Even at δ = 0 sig1 failed on 9–20% of them.
   - So sig1 = |Δ·e₂| ≤ α|Δ∥| + k·se₂ AND |Δ·e₁| ≤ α_pen|Δ∥| + k·se₁.
   - Tuning chose α_pen = α = 0.06 with k = 3. The allowance therefore ended up unused: the k·se term covers it at the
     chosen operating point.
2. **Texture uses the tangential gradient.**
   - The log-texture variance ratio first failed on 39–45% of true shadow pixels. It contained the edge's own
     asymmetric log ramp.
   - The tangential derivative w.r.t. the 8 quantized orientations still leaked the ramp, through orientation
     quantization and curved edges: ρ > 4 on the remaining failures.
   - The fix: take the tangent from the gradient direction of L smoothed at σ = 3 px, per pixel.
   - Texture energy and its histogram are noise-corrected. Below the noisier side's noise level they are equalized:
     φ is added to both sides, and histogram bins below 2√φ are merged.
   - Check: in the same umbra pixels, gradient energy is preserved by injection (inj/orig 1.00–1.07). After the fix, ρ
     and χ² on injected shadow edges match those of the unshadowed originals at the same pixels (ρ median 0.64–0.79
     vs 0.69–0.77).
   - **The per-pixel texture test has little power.** Two half-disks of the *same* unshadowed surface already differ
     by ρ ≈ 0.75, a factor of about 2 in energy. Tuning turned ρ off (τ_ρ = 99) and kept only a lenient χ²
     (τ_χ = 0.8). Signature 2 belongs at contour level (Phase 5).
3. **[B] Material class = D edges only; gate-failing step edges are dropped.** This follows "material score = existing
   D". The dropped edges are saved as a `rejected` mask for diagnostics.
   - Calling them material put 3–4 points of confusion on shadow penumbrae. No configuration then reached the
     reference's confusion: floor 0.040–0.115.
   - Lean: keep it this way.
4. **[B] Tuning objective:** max recall subject to confusion ≤ 0.0353 (the reference) AND FA ≤ 184.6 / 1k
   (the reference).
   - Once material = D, the confusion constraint is slack: D edges alone give 1.2%.
   - Without the FA cap, recall would be bought with false alarms.
   - Lean: keep both caps.
5. **The ambiguous class** is a per-pixel rule, not a per-image switch.
   - Rule: "neutral" = the step is also within the α cone (plus k·se) of neutral g, which is where a pure albedo
     scaling's log step lies. Then: colour-ambiguous AND no texture power → ambiguous.
   - Fraction of strong sig1-passing candidates that are colour-ambiguous: 070 0.97, 079 0.94, 082 0.78 (075, 076, 084
     0.66–0.75; 083, 088, 090 about 0.3). On the three near-neutral images, ambiguity therefore comes from the texture
     test, as decided.
   - **[B] Tuning set τ_pow = 1e-4,** so nearly every edge has "texture power", and ambiguous almost never fires: 0.3%
     of centreline. The synthetic benchmark contains no lightness-only material edges, so tuning gets no penalty for
     calling them illumination.
   - On real 088 the white lane-marking and grate outlines come out as illum (`outputs/det/p4_detect/overlays/`).
   - The m pairs will measure this.
   - Lean: don't re-tune now. Report m-pair lightness-only confusion when your m review is done, and if it is bad,
     set τ_pow from the real-image noise floor rather than from the benchmark.

### Tuning
- 600 random configurations, seed 0, on the base set (δ > 0) only, with 2-fold cross-validation by image.
- **Chosen:** α 0.06, α_pen 0.06, k 3, τ_ρ off, τ_χ 0.8, τ_pow 1e-4, lo = hi = 4, min_len 5.
- Held-out recall: 0.762 (confusion 0.015, FA 171) and 0.729 (0.013, 159).
- In-sample: 0.792.

### Results (image-level CIs; `outputs/scores/phase4_table.md`)

| set | p4 recall | ref_w0.5 recall | p4 confusion | ref confusion | p4 FA / 1k | ref FA | p4 FA far | ref FA far |
|---|---|---|---|---|---|---|---|---|
| base | 0.792 [0.657, 0.918] | 0.707 [0.619, 0.789] | 0.014 | 0.035 | 161 | 185 | 4.9 | 16.4 |
| d0 | 0.798 | 0.705 | 0.013 | 0.034 | 163 | 184 | 4.2 | 16.2 |
| sv | 0.783 | 0.699 | 0.013 | 0.034 | 151 | 185 | 4.7 | 16.5 |

- **Paired p4 − ref** (image bootstrap; `outputs/scores/diag/paired_p4_vs_ref.json`):
  - recall +0.085 [−0.052, 0.213]: not significant with 10 images; p4 is higher on 8/10 images;
  - recall_new +0.073 [−0.060, 0.192];
  - confusion −0.022 [−0.030, −0.012]: significant.
  - Without 070 the numbers are the same.
- **Other metrics:**
  - coverage: p4 0.826 vs ref 0.852;
  - chance recall: 0.145 vs 0.087;
  - non-lit new: 0.043 vs 0.031.
- **Where p4 is better:** hard edges, w < 3 (0.81 vs 0.51); bars; δ in 1–3°; s ≥ 1.5 (0.93 vs 0.80); 075 (0.73 vs
  0.38); 084 (0.87 vs 0.54).
- **Where p4 is worse:**
  - δ > 3.43° (0.55 vs 0.67). sig1 rejects these by design.
  - s in [1, 1.5) (0.44).
  - Images 080 (0.54 vs 0.73) and 088 (0.44 vs 0.68): strongly textured surfaces, where E = |Δ∥|/σ∥ of a weak shadow
    stays below lo = 4. Median E at the centreline is 2.5–4.6. On 082 v1 (δ 3.9°), sig1 passes only 47%.
  - Contour-level aggregation (Phase 5) is the obvious remedy for the textured cases.
- **Locality is good:** FA farther than 20 px from any change: 4.9 / 1k (ref 16.4; step_raw 5.3). The robust noise fit
  does not have the global drift that ME's NNLS fit has.

## Annotation post-processing A: optimize_patches.py (2026-11-09)

- **Input (definitive, 2026-11-09):** `pairs_2026-11-08T23-09-29.json`, the user's corrected snapshot: 929 pairs and
  9 deleted. Its md5 is unchanged after the runs.
  - An earlier run used `pairs_2026-11-08T22-41-01.json` by mistake. Its outputs were deleted.
- **Output:** `outputs/annotate/pairs_2026-11-09T00-25-25_autosized{.json,_review.csv,_report.md}`.
- **Counts on the definitive input:** 166 grown, 44 unchanged, 719 flagged (191 with a suggested move); patch_ok
  210 of 929. The numbers below come from the earlier run and differ by at most a few pairs.
- **Pixel-only decisions.** Every decision uses only pixels and the robust noise model. The ISD map is read only
  after all decisions, for the aggregate per-type diagnostic the spec asked for.
- **Edits.** Every change is logged in `edits` as `{op: autosize, tool, version, before, after, criteria, stopped_by}`.

### Choices
- **[B] Profile direction.** The profile is log RGB projected on the pair's own step direction (p_B − p_A), not
  plain log brightness. For i pairs that is effectively log brightness. It also locates chroma-only boundaries in
  m pairs. Lean: keep.
- **Profile smoothing.** Smoothing is σ = 1 px to find the boundary and σ = 0.5 px for the 10–90% crossings. With
  σ = 1 px for both, a sharp edge's transition widened by about 1 px. The share of i pairs that pass the own-side
  check at their current size was 0.43 with σ = 1 px, 0.50 with σ = 0.5 px, and 0.54 on the raw profile.
- **Boundary not locatable.** The boundary counts as not locatable when step < max(0.05, 6 × the profile noise).
  The patch is then not grown (48 pairs, 44 of them m).
- **[B] Contiguous growth.** h grows from the current size and stops at the first failing size. "Largest passing h"
  could skip a failing size.
- **[B] Flagged pairs stay entirely unchanged,** including the patch that passed.
- **Plateau reference.** The plateau step is measured at the annotator's sizes, recovered from the edit history on
  reruns. That is what makes the tool idempotent.
- **[B] Homogeneity check 4 is exactly as specified, plus a side check 4b (default on).**
  - MAD is robust to contamination: with max(1.5 × spread₁, 2σ) a patch passes until about 43% of it is the other
    material.
  - 4b compares each outer row/column median with the h = 1 core median. The threshold is 3 × the standard error +
    0.02 log.
  - Synthetic test 2 has a second material 2.5 px from the patch centre. 4b stops at h = 2, which is correct; check 4
    alone grows the patch to 4.
  - On the real pairs, check 4 alone gives 176 grown and 701 flagged; with 4b, 166 and 718.
  - Lean: keep 4b.

### Tests
- **Synthetic** (`--selftest`):
  - A linear-intensity penumbra between cols 96 and 104. On the log profile the 10–90% transition is cols 97.5–103.6,
    so the expected sizes are A = 3 and B = 2. Got (3, 2).
  - The second material: got (2, 2) with 4b.
- **Idempotence on the real file:** a second run changes nothing (186 edit entries both times).
- **Round trip:** the output loads in `annotate_pairs.html` (new `#roundtrip` mode, no localStorage), saves back
  identical, and exports an identical 927-row CSV. The tool's own `#selftest` still passes.

### Finding: 718 of 927 pairs (77%) fail a check at the annotator's own size
Most patches are h = 1 and close to the edge: median segment 15 px, transition about 4 px.
- **Own side: 562.** 46% fall short by ≤ 1 px and 29% by 1–2 px.
- **Plateau: 336, mostly at h = 1.** A 3×3 median is noisy against small (often m) steps.
- The diagnostic is unchanged by growth: i-pair step spread median 2.08° → 2.09°, ISD angle 1.97° → 1.99°.
- Options for the user: a 1 px margin; plateau tolerance relative to the noise of the median; or review the flags in
  the tool via the review CSV.

### A review (user, 2026-11-09)
- The autosized snapshot is accepted. The side check stays. Decisions 2–4 stay as implemented. Thresholds are not
  loosened.
- **No manual review.** Instead, optimize_patches 1.1 stores `patch_ok` and `patch_flags` per pair. A change is
  logged as op `patch_qc`, and the report gives the ISD diagnostic for all pairs and for patch_ok-only.
  - Detection scoring ignores both fields.
  - Step-based analyses (the ISD-error diagnostic, later pair-loss training) report all pairs and patch_ok-only.
  - Edits made later in the HTML tool don't update them; rerun the tool after editing.
- The exporter appends `patch_ok, patch_flags, redundancy_group, weight, eval_subset`.
- **pairs_score.py.** The primary rule is now "centre": a detection pixel within 1 px of the continuous segment
  between the two patch centres, patches included. The old patch-excluded 4-connected rule ("excl") is reported
  beside it as a sensitivity check.
  - Self-test: 1647 random crossings caught by both rules; the 1 px tolerance holds, including the segment ends.
  - Synthetic pairs, reference: centre 0.835 vs excl 0.803.

## Annotation post-processing B: balance_pairs.py (2026-11-09)

- **Input:** `pairs_2026-11-09T00-25-25_autosized.json`.
- **Output:** `outputs/annotate/pairs_2026-11-09T00-25-43_balanced{.json,_report.md}` and the export
  `outputs/annotate/pairs_balanced.csv`.
- **Pixel-only.** Only patch medians of log RGB are used.

### Choices
- **Near-duplicate:** same image and type; midpoints ≤ 30 px apart; undirected orientation ≤ 30°; side-A and side-B
  medians each ≤ 0.15 log in every channel.
- **[B] Complete linkage.** A pair joins a group only if it is a near-duplicate of every member, so a long uniform
  edge can't chain into one group. Pairs are processed in t order. Lean: keep.
- **weight = 1 / group size.**
- **Subset:** farthest-point sampling per image and type, K = 25.
  - Units: 30 px, 0.15 log, and the doubled-angle chord, where 30° = 1.
  - patch_ok pairs come first. A size bonus of 1 + 0.1(min half − 1) breaks near-ties. The first pick is the best
    patch_ok pair with the largest patches and the earliest t.
- Every change of `redundancy_group / weight / eval_subset` is logged as op `balance`.

### Result
- Groups: i 362 of 426 pairs; m 439 of 476; b 26 of 27. The largest group has 3 pairs, so there is little redundancy.
- Subset: i 215 (129 patch_ok); m 233 (70); b 27.
- **Below K = 25:**
  - i on 070 (15), 075 (20), 076 (17), 080 (13);
  - m on 079 (23), 080 (15), 082 (20);
  - every b combination.
  - No b pairs at all on 076, 082 and 090.

### Tests
- Idempotence: a second run changes nothing, for both tools.
- Round trip: both outputs load and save identically through annotate_pairs.html, and export identical 929-row CSVs.
- The input md5 is unchanged.
- Fixed along the way: the exporter wrote weight 1.0 vs 1 depending on the source, so it now always writes floats.
  The round-trip test now compares by value.
- `pairs_score.py --weighting group --subset` runs on the real export. Smoke test only, with empty detections; no
  method has been scored on real pairs.

## Phase 4 review follow-ups, freeze, real-pair scoring (2026-11-09)

User decisions:
- Primary recall stays as approved. New-detection-only recall is reported beside it, and Phase 6 must win on both.
- Phase 4 decisions 1–4 are kept.
- A/B are accepted, including complete linkage.

### Freeze
- `outputs/annotate/pairs_2026-11-09T00-25-43_balanced.json`, SHA-256
  `c8d99a82cbfd5bc9c8d5997ebab7cf6ff1a1260ad69cac5b0fd4405c392077c6`.
- The file is now read-only. The record is in `FROZEN_SNAPSHOT.md`.
- `real_pairs_report.py` refuses to run if the hash differs, and records the hash in its summary.

### Synthetic lightness-only stress set (`stress_lightness.py`; decision 5, diagnostic only, no re-tuning)
- **Sources:** 30: the 10 originals, plus for each the 2 base variants with the largest umbra.
- **Masks:** 4 per source, with sharp binary edges; k drawn from [0.4, 0.85] or [1.2, 2.5].
  - k < 1: noise is restored to the model level.
  - k > 1: the noise is scaled by k, about √k too much; flagged.
- **Boundary pixels:** 35,611 (lit 14,224; injected shadow 8,243; real non-lit 13,144).
- **Tolerance:** 2 px.
- **Reference refactor:** `baseline_ref.py` now exposes `step_batch`, `reference_masks` and `load_step(sub=…)`, so the
  stress images go through identical code. Benchmark outputs are unchanged, verified bit-identical.
- **Illumination rate on these edges** (should be ~0):

  | method | rate [image CI] |
  |---|---|
  | step_raw | 0.701 [0.628, 0.772] |
  | ref_w0.5 | 0.440 [0.371, 0.508] |
  | p4 | 0.442 [0.316, 0.587] |

  - p4's ambiguous output is 0.015; material 0.075. ref's material is 0.178.
  - p4 per image follows the ISD's angle to neutral: 070 0.82, 079 0.73, 082 0.65 (ISD 2.5–3.9° from neutral)
    against 088 0.15, 090 0.23, 080 0.27 (about 9°).
  - This is expected physics. A lightness-only edge preserves log texture exactly, so the texture test cannot help,
    and on near-neutral ISDs the colour test cannot either. Those edges should come out ambiguous. They come out
    illum because τ_pow = 1e-4 makes "texture power" nearly always true.

### Real pairs on the frozen snapshot (`real_pairs_report.py` → `outputs/scores_pairs/frozen/report.md`)
- **Detections:** the methods as frozen at Phase 3/4 (`outputs/det/{step_raw, ref_w0.5, p4}`).
- **Primary rule:** centre segment, 1 px tolerance. Image CIs.
- **i+b recall** (all pairs, unweighted):
  - step_raw 0.963 [0.930, 0.986]
  - ref_w0.5 0.625 [0.419, 0.793]
  - p4 0.817 [0.675, 0.930]
  - p4 − ref: +0.192 [0.100, 0.264], higher on 8/10 images.
  - Subset or group weighting: p4 − ref +0.13 to +0.18, CI excluding 0 every time.
  - The excl rule gives about 0.01–0.03 lower recall for every method.
  - b pairs: step 0.85, ref 0.22, p4 0.52. A b pair's step is a shadow combined with a material change, so it is not
    along the ISD and sig1 rejects it.
- **m pairs: illumination-detection rate** (material confusion on real material edges):
  - step 0.658, ref 0.181 [0.108, 0.282], p4 0.340 [0.274, 0.399].
  - Lightness-like m (step within 15° of the ISD, n = 197): step 0.766, ref 0.279, p4 0.421.
  - p4 − ref: +0.160 [0.057, 0.253] overall and +0.142 [0.047, 0.279] on lightness-like. **p4 is significantly
    worse here.**
- **Consequence for the decision rule.**
  - The synthetic "material confusion" counts material detections on shadows; p4 is better there.
  - The real m-pair rate counts illum detections on material edges; p4 is worse there.
  - So on real pairs p4 has higher recall AND higher confusion, and the comparison is not at matched confusion.
  - Matching would need p4's operating point moved on real data, which the rules forbid until Phase 6 defines how.
  - Flagged for the user.
- **Image 084 dominates the recall gap:** ref 0.178 (the geometric mask removes shadows across the steps), p4 0.515,
  step 0.99.
- **Real ISD error from i pairs:**
  - Median 2.0° (resize-512) and 1.97° (full-res). patch_ok: 1.82° and 1.65°.
  - Tail beyond the benchmark: 25% of all i pairs exceed 4° (the benchmark's δ max is 3.93°); 14% of patch_ok pairs
    do; 17.6% of all pairs exceed 6°.
  - 084 is the outlier: median 6.9° over all pairs, 2.7° over patch_ok.
  - Full-res vs resize-512 differ by at most 0.2° in median: no reason yet to switch maps.
  - The benchmark's δ range covers the median but not the tail.

## Phase 4.5 (2026-11-09)

User decisions:
- Recall: approved primary, plus new-only recall, with Phase 6 wins required on both.
- Phase 4 decisions 1–4 kept.
- The pixel-level ambiguous threshold is skipped. Phase 5 treats illum ∪ ambiguous as contour candidates.

### 1. Benchmark v2 (`outputs/benchmark_v2`)
- **Construction:** `make_benchmark.py --delta-quantiles 0:0,0.25:0.86,0.5:1.82,0.75:2.82,0.9:4.96,0.95:6.22,1:10`.
  - The knots are the real patch_ok i-pair ISD-error percentiles (resize-512 map), with the tail ended at 10°.
  - The inverse CDF is applied to the same Latin-hypercube draws, so v2 is identical to v1 except for δ: 0 of 180
    variants differ in s, w, type or centreline.
  - v2 δ percentiles 25/50/75/90/95: 0.87 / 1.84 / 2.86 / 4.94 / 5.88°; max 8.74°.
  - v1 is kept unchanged.
- **Plumbing:** `baseline_ref.py --tag v2` and `illum_edges.py --bench-tag v2` write to `det_v2/`, `material_v2/`,
  `step/bench_v2/` and `p4_v2/`. bench_score's δ strata now reach 10°.
- **Reference on v2:** recall 0.704, confusion 0.0424, FA 185.5. The caps for re-tuning were set to these v2 values.
- **Re-tuning on v2** (600 configs, 2-fold CV by image, same objective) chose **exactly the Phase 4 parameters**:
  α 0.06, α_pen 0.06, k 3, τ_χ 0.8, τ_pow 1e-4, lo = hi = 4, min_len 5. This happened with both the v1 caps and the
  v2 caps.
  - The FA cap binds, and the configuration that is best under it doesn't move.
  - So **Phase 4-v2 ≡ Phase 4 (same parameters).** Its real-image and stress outputs are identical.
  - Held-out recall on v2: 0.676 and 0.686. In-sample: 0.759.
- **v2 results** (image CIs; `outputs/scores_v2/`):
  - Recall: p4v2 0.759, ref 0.704, step 0.843.
  - Paired p4v2 − ref: recall +0.055 [−0.075, 0.192], higher on 7/10 images; confusion −0.026 [−0.037, −0.013].
  - By δ: p4v2 0.85 at δ ≤ 3.43° and 0.46 above it; the reference 0.72 and 0.66. sig1 with α = 0.06 rejects large ISD
    errors, as designed.

### 2. Stress sets
- **(a) Lightness-only**, unchanged. p4 = p4v2: illum 0.442, ref 0.440, step 0.701.
- **(b) Coincident set (`stress_coincident.py`)**
  - 20 images: each original twice. 6 masks each on lit surfaces, two per kind:
    - coincident: a chromatic albedo change plus a shadow with the same mask as occluder;
    - albedo-only;
    - shadow-only.
  - Albedo change: log = a g + c e, a ±0.4, c 0.15–0.6.
  - Shadow: make_benchmark's inject; w 1–6 px; s 0.5–3.5; δ from the v2 distribution.
  - GT: the mask boundary, labelled by kind.

  | method | coincident recall | albedo-only illum (absent) | shadow-only recall |
  |---|---|---|---|
  | step_raw | 0.855 | 0.222 | 0.921 |
  | ref_w0.5 | 0.305 | 0.046 | 0.731 |
  | p4 = p4v2 | **0.152** | 0.024 | 0.738 |

  - A shadow on a chromatic boundary yields a step that is not along the ISD, so sig1 rejects it. This is the case
    Phase 5's step constancy is for.

### 3. Operating curves (`operating_curves.py` → `outputs/scores/curves/{curves.png, report.md, curves.csv}`)
- **Families:**
  - p4v2:E: lo = hi = E, from 2 to 17.
  - p4v2:k: from 0.5 to 10, plus ∞ (sig1 off).
  - ref:r: step-contrast threshold r from 1.4 (= ref_w0.5) to 4, post hoc and stricter only.
- **Axes:**
  - Synthetic confusion: illum rate on synthetic material edges (lightness-only and albedo-only pooled).
  - Synthetic recall: v2 base.
  - Real: i+b recall against m-pair illum rate.
- **Operating points, chosen on synthetic data only:**
  - ref default: synthetic confusion 0.352, v2 recall 0.704.
  - p4v2 tuned (E 4, k 3): 0.361, 0.762.
  - **p4v2 matched (k = 2):** synthetic confusion 0.301 ≤ the reference's; v2 recall 0.737.
- **On the real curves:**

  | point | real i+b recall | real m illum |
  |---|---|---|
  | ref | 0.625 [0.419, 0.793] | 0.181 [0.108, 0.282] |
  | p4v2 matched | 0.795 [0.633, 0.924] | 0.275 [0.213, 0.335] |
  | p4v2 tuned | 0.821 | 0.349 |

  - A synthetic match does **not** transfer: at the synthetically matched point p4v2 still has +0.09 real m confusion.
  - Descriptive only, nothing chosen: on the real curves p4v2:E at real m illum about 0.18 lies between E = 6
    (0.212 / 0.799) and E = 8 (0.149 / 0.759), i.e. i+b recall about 0.78 against the reference's 0.625. The two
    curves meet at very low confusion (≈ 0.07, recall ≈ 0.59).
- **Why the synthetic and real maps differ:** the geometric mask (point 4).

### 4. Coverage recall on real pairs (illum OR geom w < 0.5 within 1 px of the segment)
- **The geometric mask alone crosses 0.376 of i-pair segments, 0.815 of b and 0.637 of m.**
  - i pairs are on one surface by construction, so geom_v1_1's w < 0.5 fires on many real shadow boundaries.
- Coverage is therefore about 0.95 for every method: step 0.978, ref 0.958, p4 0.956. It doesn't separate the methods
  on real pairs.
- **Decomposition of the reference on real pairs:**
  - geom removal alone: i+b recall 0.963 → 0.651, m illum 0.658 → 0.263;
  - material removal alone: 0.832 and 0.429.
  - The reference's low real m confusion and its low real recall are both mostly the geometric mask removing step
    edges wholesale. Much of real material and shadow structure lies inside w < 0.5 bands.

## Phase 4.5 review and pre-Phase-5 diagnostics (2026-11-09)

User decisions:
- Tuned Phase 4 is Phase 5's input. The synthetically matched point (k = 2, `det/p4_k2`) is a second reference.
- Every real-pair table now includes the diagnostics "p4 + geom" (`det/p4_geom`: illum/ambiguous minus 2 px around
  w < 0.5, the reference's removal) and "ref without geom" (`det/ref_nogeom` → `diag_mat`).
- **Comparison rule from now on (rule 3):**
  - Read real i+b recall off each method's real curve at m-confusion 0.1, 0.2 and 0.3.
  - CIs come from an image bootstrap that recomputes the whole curve per resample. Recall is made non-decreasing in
    confusion (the upper envelope). A level outside the curve's range is not reached; there is no extrapolation.
  - No operating point is chosen on real pairs.
- Phase 5 targets: large ISD error, coincident edges, lightness-only edges. Phase 5 is tuned on synthetic v2 plus
  both stress sets. **Not started:** the user asked for the diagnostics below first.
- Tool: `phase45_diag.py {rule3, leak, isd, gate}` → `outputs/scores/phase45/*.md|json`, `leak_montage.png`.
  - `operating_curves.py` now takes method families as a parameter. Its earlier output is unchanged, verified.
  - `illum_edges.labels` gained an optional direction gate (`gate_c`, `gate_margin`). It is off by default.

### Rule 3 on the frozen real pairs (recall at m-confusion 0.1 / 0.2 / 0.3)

| method | @0.1 | @0.2 | @0.3 |
|---|---|---|---|
| step_raw (r ↑) | 0.433 [0.05, 0.80] | 0.691 | 0.813 |
| ref_w0.5 (r ↑) | 0.604 [0.42, 0.77] | not reached (max 0.181) | – |
| ref without geom | 0.663 [0.45, 0.90] | 0.762 | 0.796 |
| **p4 (E)** | 0.684 [0.53, 0.86] | 0.791 [0.64, 0.92] | 0.817 |
| p4 k = 2 | 0.690 | 0.780 | 0.797 |
| p4 + geom | 0.597 | 0.618 | 0.633 (reach 0.55) |

- **p4 − ref without geom:** +0.021 [−0.17, 0.15], +0.029 [−0.04, 0.11], +0.021 [−0.03, 0.08].
- **p4 + geom − ref:** −0.008 [−0.08, 0.04] at 0.1.
- **At matched real m-confusion, Phase 4 is indistinguishable from the step detector minus material edges.** Its
  earlier real advantage over the reference came from the reference's geometric mask, which moves the reference
  down the same curve.
- Material removal and the direction test both beat the raw step detector at low confusion (+0.25 at 0.1, but with a
  wide CI).

### geom_v1_1 leak check
- **Leak:** w < 0.5 is within 2 px of the i-pair step location (max |∇ log brightness|) in 0.305 of the pairs; in
  0.197 of patch_ok pairs.
- **Elsewhere on the segment:** 0.270 of the points more than 4 px from the step, and 0.333 of the pairs have at least
  one such point. **So it is not a leak specific to shadow edges.** w < 0.5 covers broad regions.
- 084 dominates: 0.742 at the step vs 0.664 elsewhere. 070 0.40/0.34, 090 0.25/0.24, 088 and 075 about 0.03–0.05.
- The montage shows whole railings, wall faces and building corners under w < 0.5, not thin bands.
- In leak cases the w at the step has median 0.06. In 92% of them w < 0.5 holds at the step pixel itself.

### ISD-error characterization (real i pairs, resize-512)
- **Total angle:** median 2.0° (patch_ok 1.8°). Using the map at A, B or the midpoint makes no difference (2.00 /
  1.99 / 2.01).
- **Signed components** (+ toward g means the measured ISD is closer to neutral than the map):
  - toward-g: median +0.41 [IQR −0.99, 2.32];
  - perpendicular: median −0.41 [−1.96, 0.23].
- **Per-image mean bias** explains 0.44 of the mean squared error (patch_ok 0.32). Most of it is 084: +5.1° toward g
  and −4.1° perpendicular. Other images' means are within ±1.5°.
- **Relations:**
  - θ = angle(n, g): no relation (ρ −0.03; per image +0.05).
  - Distance to the nearest w < 0.5: ρ −0.38. Total median 3.8° within 2 px vs 1.6° beyond 20 px; confounded with
    084.
  - **Step size:** toward-g ρ +0.29 (patch_ok +0.47). Larger steps give a measured ISD closer to neutral (patch_ok
    medians: −0.8° and −1.1° for the two smaller quartiles, +0.4° and +1.9° for the larger).
- This is what the two-illuminant model predicts. With L_D/L_A = κ_c q, the ISD direction log(1 + κ_c q) depends on q:
  small steps point along κ, large steps tend toward neutral plus log κ. **A single per-pixel ISD can't fit every step
  size.** This supports target (a): estimate the ISD along each contour from its own step.

### Two-hypothesis direction gate (diagnostic, nothing re-tuned)
- Rule: angle(m, n) ≤ c and angle(m, g) − angle(m, n) ≥ margin, replacing sig1 and the neutral rule;
  c ∈ {3.4, 5, 6, 8}, margin ∈ {0, 1, 2}.
- **Synthetic, at E = 4:**
  - Lightness-only illum falls from 0.457 to 0.12–0.19 at margin 0, and to 0.06–0.10 at margin 2.
  - v2 recall falls from 0.762 to 0.59–0.73 (margin 0) and 0.51–0.63 (margin 2).
  - Coincident recall: 0.04–0.20.
- **Real, rule 3:** no configuration improves the real curve. At 0.1 the differences are +0.00 to +0.05, every CI
  including 0. At 0.2 they are −0.004 to −0.097, and several CIs exclude 0 (c 3.4 / m 0 and m 1; c 5 / m 2).
  - Margins hurt everywhere.
  - Small c makes the curve end below 0.2–0.3 (not reached).
- **Conclusion:** the gate moves the operating point along roughly the same real curve and removes no real confusion
  that the E threshold doesn't. Real m-pair confusion isn't mainly a neutral-vs-ISD direction problem at the pixel
  level.

## Real m-pair confusion analysis (2026-11-09)

User decisions:
- geom_v1_1: no illumination leak. On 084 the rail/coping shadow coincides with a real depth edge, and the slanted
  shadow across the steps is not in w. The mask's breadth comes from the Laplacian channel and is downstream; not
  analyzed further here.
- **Reporting rule from now on:** every pooled real-pair number is given with and without 084.
  - `real_pairs_report.py`: the "without 070" column became "without 084", with image CIs, for i+b and m. Paired
    differences come for all images and for without 084. Comparisons added: p4 − ref_nogeom and p4_geom − ref.
  - `phase45_diag.py rule3` / `gate` add a without-084 table.

### Tool: `m_confusion.py` → `outputs/scores/m_confusion/`
Files: `report.md`, `<method>_pairs.csv`, montages `<method>_called.png` / `<method>_not_called.png` (40 each).
- **Material-boundary location:** the maximum in-plane gradient along the segment, with the map ISD at the
  midpoint projected out.
  - Where the in-plane step is below max(0.05, 6 × the profile noise), the own-step gradient is used instead. That
    applies to 22% of m pairs, mostly lightness-like.
- **[B] Categories** (precedence 2 > 3 > 4 > 1):
  - (2) no crossing within 2 px of the boundary;
  - (3) darker side's per-pixel log noise ≥ 0.04;
  - (4) step within 15° of the ISD;
  - (1) otherwise.
- **Also flagged:** the crossing lies only inside the A/B patch squares; the crossing contour also crosses an i/b
  segment.

### Results (called = centre rule)

| method | images | called | (1) chromatic boundary | (2) elsewhere | (3) dark/noisy | (4) lightness-like | only inside patches |
|---|---|---|---|---|---|---|---|
| p4 | all | 162/476 (0.340) | 4 (2%) | 107 (66%) | 9 (6%) | 42 (26%) | 40 |
| p4 | w/o 084 | 117/368 (0.318) | 3 | 66 (56%) | 8 | 40 (34%) | 22 |
| ref_nogeom | all | 204/476 (0.429) | 37 (18%) | 91 (45%) | 13 (6%) | 63 (31%) | 42 |
| ref_nogeom | w/o 084 | 151/368 (0.410) | 23 | 57 (38%) | 11 | 60 (40%) | 24 |

- **The direction test does its job on chromatic boundaries:** p4 calls 4 of them illumination, against 37 for
  step − material.
- **p4's remaining confusion:**
  - **Elsewhere on the segment (2).**
    - Distances from the boundary: 2–4 px 34, 4–8 px 52, 8–16 px 20, > 16 px 1.
    - 37 of these lie only inside the patches. The centre rule counts patches; the old excl rule didn't, which is
      why p4's m rate is 0.340 under the centre rule and 0.221 under excl.
    - What they are (montage):
      - texture fragments on gravel, rock and grass (088);
      - shading/shadow bands parallel to the material boundary (the 084 rail);
      - offset responses a few px from the boundary.
  - **Lightness-like boundaries (4).** These are physically ambiguous.
- **Called vs not called (p4):**
  - In-plane step median 0.27 vs 0.38.
  - ISD angle median 12.6° vs 21.8°.
  - Brightness and noise are similar: darker-side σ 0.017 vs 0.016. Dark/noise is a minor cause.
- **"Contour also crosses an i/b segment": 0.00 (p4), 0.03 (ref_nogeom).** p4's illum output is highly fragmented
  (088: 785 components, median 5 px). This is relevant to Phase 5's contour linking.

### Without 084
- **i+b recall at default:** ref 0.753, ref_nogeom 0.920, p4 0.903, p4_geom 0.736, step 0.955.
- **m illum:** ref 0.215, ref_nogeom 0.410, p4 0.318, p4_geom 0.185.
- **Rule 3** (recall at m 0.1 / 0.2 / 0.3):
  - p4: 0.720 / 0.884 / 0.903
  - ref without geom: 0.764 / 0.868 / 0.902
  - p4 − ref without geom: −0.044 [−0.22, 0.15], +0.015 [−0.07, 0.10], +0.001 [−0.03, 0.06]
  - p4 + geom − ref: −0.013 at 0.1, −0.004 at 0.2
  - p4 k = 2: 0.764 / 0.884 / 0.896
- The equivalence holds without 084 as well.

## Split confusion metrics and blind review set (2026-11-09)

User decisions:
- m-confusion analysis accepted, including the categories and thresholds.
- Confusion is split into three metrics:
  - (a) boundary confusion: an illum crossing within 2 px of the located material boundary;
  - (b) off-boundary FA on m segments;
  - (c) patch FA rate: the share of pixels inside all pairs' patches, i, m and b, that carry an illum detection.
- i+b recall stays on the centre rule.
- Blind review: 80 m pairs per method, no overlay; the user reviews blind, and fixes go into a new snapshot.
- Phase 5 is to be proposed before it is implemented. See `PHASE5_DESIGN.md`.

### Tool: `split_metrics.py {metrics, blind}` → `outputs/scores/split/metrics.md|json`, `outputs/annotate/blind_review/`
- **[B] Rule-3 levels on the split axes:** (a) at 0.05 / 0.10 / 0.15 and (c) at 0.001 / 0.002 / 0.003.
  - The requested m-confusion levels 0.1 / 0.2 / 0.3 are outside these axes' ranges. At the default points (a) is
    0.07–0.24 (step_raw 0.50) and (c) is 0.0035–0.011.
  - The reference curves only extend downward from their default point, so higher levels go unreached.
  - Lean: keep these levels for the split axes.

### Default points

| method | images | i+b recall | (a) boundary | (b) off-boundary | (c) patch FA |
|---|---|---|---|---|---|
| step_raw | all | 0.962 | 0.498 | 0.317 | 0.0091 |
| ref_w0.5 | all | 0.625 | 0.116 | 0.099 | 0.0035 |
| ref_nogeom | all | 0.832 | 0.237 | 0.254 | 0.0076 |
| p4 | all | 0.817 | 0.116 | 0.265 | 0.0111 |
| p4_k2 | all | 0.790 | 0.095 | 0.206 | 0.0088 |
| p4_geom | all | 0.605 | 0.069 | 0.092 | 0.0053 |

- Without 084: p4 0.903 / 0.139 / 0.228 / 0.0107; ref_nogeom 0.920 / 0.255 / 0.215 / 0.0066.
- **p4's boundary confusion equals the full reference's (0.116) and is half that of ref_nogeom (0.237).** That is the
  direction test working.
- **Off-boundary FA and patch FA are where p4 is worst:** (b) 0.265 and (c) 0.0111, the highest of all methods. These
  are the texture fragments, i.e. Phase 5 target (i).

### Rule 3 on the split axes (image CIs)
- **(a) boundary confusion, all images** (recall at 0.05 / 0.10 / 0.15):
  - p4: 0.620 / 0.805 / 0.837
  - ref without geom: 0.661 / 0.760 / 0.788
  - difference: −0.041 [−0.32, 0.17], +0.045 [−0.14, 0.16], +0.049 [−0.03, 0.11] (reach 0.79)
- **(a), without 084:**
  - difference: −0.205 [−0.38, 0.01], −0.018, +0.022.
  - At the very strict level 0.05, p4 is lower, because its curve reaches low boundary confusion only at high E.
- **(c) patch FA, all images** (recall at 0.001 / 0.002 / 0.003):
  - p4: 0.668 / 0.750 / 0.774
  - ref without geom: 0.639 / 0.723 / 0.763
  - difference: +0.03, +0.03, +0.01, every CI including 0
- **(c), without 084:** −0.014 / +0.003 / −0.011.
- **p4 + geom − ref on (c):** −0.035 [−0.08, −0.01] at 0.002 without 084. The geometric removal costs p4 slightly
  more recall than it costs the reference.
- **Conclusion:** on every axis, with and without 084, p4 and ref_nogeom are within noise of each other at matched
  confusion. p4's advantage at boundaries is offset by more off-boundary and patch false alarms.

### Blind review set (`outputs/annotate/blind_review/`; replaces the first per-method version)
The user revised the request. The earlier per-method 80-pair set and its montages were deleted.
- **Sample:** 100 m pairs of the frozen snapshot, 25 per group, shuffled (seed 2).
  - Groups by who calls the pair illumination: both p4 and step − material; p4 only; step − material only; neither.
  - Available pairs per group: 86, 76, 118 and 196.
- **Review list:** `review_blind.csv` holds **only t and image**. The key, with order, group and the two calls, is in
  `review_blind_key.csv`.
- **Tool (annotate_pairs.html review mode):**
  - Verdict keys for the selected listed pair: `k` keep, `f` fixed (it warns if no edit was made since the pair was
    opened), `d` delete (the pair moves to the deleted list).
  - Relabelling with `i/m/b/t` on a listed pair is logged as a `relabel` verdict (from/to).
  - Verdicts are kept per pair in `review_verdicts` [{verdict, at, list, …}] and are undoable with `u`. The export
    gets a `review_verdict` column (the last verdict).
  - **[B] `f` clash:** in review mode `f` is the verdict key, so `F` (Shift+f) fits the view. Outside review mode, `f`
    still fits.
  - The tool contains no detection data (self-test check).
  - Self-test: 72 checks PASS, 8 of them new for verdicts.
  - Procedure: ANNOTATION_GUIDE.md §9.
- **After the reviewed snapshot comes back:** unblind; report error and relabel rates per group with CIs; re-score
  on both snapshots.

### In-image confusion examples: SEALED (`outputs/scores/m_confusion/examples_SEALED/`, `m_confusion_examples.py`)
- **Pairs used:** only those not in the blind set (verified: 0 overlap). For p4 and step − material, 3 examples per
  cause, from different images where possible.
- **Cause (2) is split** (precedence 2a > 2b > 2c > 2d):
  - 2a inside a patch: every crossing pixel inside a patch square;
  - 2b offset response: the nearest crossing 2–4 px from the boundary;
  - 2c shading band: the crossing contour ≥ 20 px with its principal axis within 30° of the boundary tangent;
  - 2d texture fragment: everything else.
- **Each example:** a thumbnail with a box, and a zoomed crop showing the segment, both patches, the boundary tick,
  illum (magenta) and material (cyan) detections. The caption gives the cause, |dperp|, dpar and ds.
- **Output:** 41 examples in 14 panels. ref_nogeom 2c has only 2 eligible pairs.
- The cause tallies with the sub-types are saved with the examples. **Not opened and not reported until the blind
  review is returned.**

## Blind review returned; snapshot v2; sky rule; re-scoring (2026-11-09)

### 1. Provenance check
- **Chain:** v2 `pairs_2026-11-09T05-33-47.json` has `loaded_from` = […, `pairs_2026-11-09T00-25-43_balanced.json`]. That
  is v1, whose SHA-256 c8d99a82… is unchanged.
- **Changes to pairs NOT in `review_blind.csv`: 37, none with a verdict**, all made during the session
  (05:02–05:28).
  - 36 m pairs were deleted: 26 on 070, 8 on 082, 2 on 084.
  - 1 m pair was moved on 084.
  - **34 of the 36 deletions are sky pairs.** v1 has 39 pairs with a patch on the sky mask. All 39 are deleted in v2;
    34 lay outside the list and 5 inside.
  - The only non-sky changes outside the list are 2 deletions and 1 move, all on 084.

### 2. Unblinded (`unblind_review.py` → `outputs/annotate/blind_review/unblinded/{report.md, outcomes.csv}`)
- **Outcome definition:** each pair's final state against v1. The verdict log is cross-checked; 5 listed pairs had no
  verdict, and 1 "keep" was in fact moved.
- **All 100 listed pairs:**
  - keep 0.30, fix 0.47, relabel to b 0.01, relabel to i 0.00, delete 0.22;
  - any error 0.70 [0.60, 0.78];
  - label error (delete or relabel) 0.23 [0.16, 0.32].
- **Per group,** any error / label error:

  | group | any error | label error |
  |---|---|---|
  | both | 0.68 | 0.16 |
  | p4 only | 0.80 | 0.28 |
  | step − material only | 0.68 | 0.24 |
  | neither | 0.64 | 0.24 |

  - Chi-square across the 4 groups: p = 0.63 (any error), 0.78 (label error).
  - Fisher, called groups vs neither: p = 0.46 and 1.00.
- **Fixes (47):** median largest endpoint move 3.2 px (p75 5.2, max 12); 36 move more than 2 px; 7 change a half-size.
- **With the sky rule** (95 pairs): label error 0.19 [0.12, 0.28]; any error 0.68.
- **Decision rule:**
  - Errors are similar across groups, so the labels are not biased toward either detector's calls, and the
    m-confusion numbers were not inflated by the labels.
  - **Overall error > 10%** (label errors alone 19–23%), so **recommend a full blind m review.**

### 3. v2 frozen
- `pairs_2026-11-09T05-33-47.json`: read-only, SHA-256 `6b71702d7ce46dff7a3cb3f48160a68a97279505f6bff85d5b4ad5954e28a952`,
  recorded in FROZEN_SNAPSHOT.md.
- Contents: 871 pairs (i 426, b 28, m 417) and 67 deleted.

### 4. Sky rule (from now on, v1 and v2)
- `pairs_score.read_pairs` excludes every pair with any patch pixel on the geom_v1_1 sky mask (upsampled nearest, as
  `common.load_geom`).
- **v1:** 39 excluded, all m (070 29, 082 10).
- **v2:** 0 excluded.
- **Snapshot switch:** real-pair scripts take `PAIRS_SNAPSHOT=v1|v2`, and v2 outputs go to `*_v2/`.
- Not changed: the leak and ISD diagnostics and the m-confusion analysis stay v1 analyses.

### 5. Re-scoring
Files: `outputs/scores_pairs/frozen{,_v2}/report.md`, `outputs/scores/split{,_v2}/metrics.md`,
`outputs/scores/phase45{,_v2}/rule3.md`.
- **v1 (sky rule) and v2 agree within about 0.01 everywhere.**
- **Default points:**

  | snapshot | method | i+b recall | (a) boundary | (b) off-boundary | (c) patch FA |
  |---|---|---|---|---|---|
  | v2 | p4 | 0.817 | 0.122 | 0.273 | 0.0113 |
  | v2 | ref_nogeom | 0.833 | 0.254 | 0.264 | 0.0072 |
  | v2 | ref | 0.623 | 0.125 | 0.110 | 0.0034 |

- **Rule 3, real m-confusion axis, v2:**
  - p4 − ref without geom: +0.007 / +0.028 / +0.027 at 0.1 / 0.2 / 0.3, every CI including 0.
  - Without 084: −0.111 / +0.006 / +0.007.
  - p4 + geom − ref: −0.008 at 0.1.
- **The sky rule changes the raw step detector most.** At m 0.1 it rises from 0.43 to 0.63 (v1), because sky m pairs
  inflated its confusion.
- **Split axes, v2:**
  - (a) without 084: p4 − ref without geom at boundary confusion 0.05 is −0.274 [−0.44, −0.04]. At a very strict
    boundary-confusion level, p4 is worse.
  - (c) patch FA: p4 + geom − ref is −0.04 [−0.07, −0.02] at 0.002.
  - Everything else is within noise.
- **Conclusion:** unchanged. At matched real confusion, Phase 4 ≈ step − material.

### 6. Examples unsealed (`outputs/scores/m_confusion/examples/`)
Tallies: v1, no sky rule, all called m pairs.

| cause | p4 | step − material |
|---|---|---|
| (1) chromatic boundary | 4 | 37 |
| (2a) inside a patch | 37 | 35 |
| (2b) offset response | 27 | 31 |
| (2c) shading band | 13 | 6 |
| (2d) texture fragment | 30 | 19 |
| (3) dark/noisy | 9 | 13 |
| (4) lightness-like | 42 | 63 |

## Phase 5: contour-level detector (2026-11-09)

User decisions:
- Partially coincident stress set added. In the fully coincident set, ambiguous counts as acceptable.
- Lightness-only contours become ambiguous. Recall is reported two ways (illum; illum ∪ ambiguous), with the cost on
  070/079/082 given separately.
- c_wide is tuned in 5–10° on v2.
- Material output is unchanged.
- Recall is also reported on textured images.
- Tuning uses synthetic data only. Real pairs are evaluated on v2 with the split metrics.

### New stress set (b′): `stress_partial.py` → `outputs/stress_partial`
- 20 images, each original twice.
- Per image: 2 partial masks and 2 albedo-only masks.
- **Partial masks:**
  - The shadow occluder is the material blob's polar radius plus d(φ). d = 0 on 30–70% of the angles and D sin² (D = 8–20
    px) elsewhere, so the shadow leaves the material boundary tangentially. Corners would split contours.
  - The coincident fraction of the shadow edges: median 0.47.
  - GT kinds: coincident, shadow (clean part), albedo_in_shadow, albedo.

### Implementation: `contours.py` (+ `contours_tune.py`); full description in its docstring
- Candidates are Phase 4's NMS pixels with E ≥ t_link.
- **Thinning:** Zhang–Suen, in numpy (no skimage or ximgproc available). Without it, 2–3 px thick NMS lines made most
  pixels "junctions", and shadow contours had a median length of 1 px.
- **Junctions:** crossing number ≥ 3.
- **Linking:**
  - Tangents must continue within 30°, and the gap may be up to 3 missing pixels.
  - NMS lines of slanted edges come in shingled runs offset sideways by up to 3 px, so linking also accepts a lateral
    offset of ≤ 3.5 px.
  - Unit tests: straight line, blob, gap, crossing, shingled runs, two parallel lines (stay separate).
  - With these fixes, the share of shadow pixels in contours shorter than 15 px fell from 71% to 27%.
- **Contour features:**
  - the contour's own ISD n_c (clean pixels within 6°), a_map, the neutral margin;
  - piecewise step constancy;
  - side-colour changes at constant step (K at 0.05 / 0.10 / 0.20);
  - lightness-order flips, texture, candidate density.
- **[B] Correction to the accepted design.**
  - Texture-equality evidence (C) is dropped as positive evidence for illumination. An albedo scaling preserves log
    texture exactly, like a shadow, so C passed on nearly every lightness-only contour and nothing came out ambiguous.
  - Texture now only rejects: a contour whose sides differ in texture, with enough power, is not output.
  - Illumination needs evidence A (off-neutral) or B (constant step across materials). This matches the user's plan:
    texture under (i), constancy under (ii).
- **Carrying:** clean pixels plus non-clean runs ≤ L_carry, or all pixels (`out_all`).
- **Tuning:**
  - 600 random configurations, 2-fold CV by image.
  - Maximize v2 illum recall subject to: synthetic material-edge illum ≤ 0.352, FA ≤ 185.5, partial coincident recall
    ≥ Phase 4's 0.149.
  - 133 configurations were feasible.
- **Chosen:** t_link 3, L_min 5, e_c 5, τ_s 0.1, τ_dir 5, τ_iso 1.1 (density rejection off), τ_flip 1.1 (off), c_wide 10,
  m0 3, col_j 0, τ_χ 0.4, τ_pow 1.6e-3, L_carry 0, out_all 0.
- **CV held-out v2 recall:** 0.753 (that configuration had FA 265 on its test fold) and 0.441.
- **Runtime:** median 4.34 s, max 5.83 s per image (one image over 5 s).

### Synthetic results (Phase 5 vs Phase 4)

| measure | Phase 5 | Phase 4 |
|---|---|---|
| v2 base recall, illum | 0.624 | 0.759 |
| v2 base recall, illum ∪ ambiguous | 0.703 | 0.762 |
| v2 d0 recall | 0.643 | |
| v2 sv recall | 0.602 | |
| v2 FA / 1k | 157 | 157 |
| v2 FA > 20 px from any change / 1k | 25.7 | 4.9 |
| synthetic material-edge illum | 0.341 | 0.361 |
| lightness-only: illum | 0.437 | 0.442 |
| lightness-only: ambiguous | 0.167 | 0.015 |
| fully coincident: recall | 0.343 | 0.152 |
| fully coincident: recall incl. ambiguous | 0.364 | |
| fully coincident: albedo illum | 0.005 | 0.024 |
| partial: coincident recall | 0.355 | 0.149 |
| partial: clean shadow sections | 0.608 | 0.652 |
| partial: albedo in shadow called illum | 0.142 | 0.095 |

- The non-local FA increase is a property of contour-level decisions: a contour crossing the injected region can
  change class along its whole length.
- On lightness-only edges, B fires. The stress masks multiply whatever lies underneath, so their boundaries cross
  materials with a constant step, which is physically identical to a neutral-ISD shadow.

### Real pairs, v2 (sky rule; `outputs/scores_pairs/frozen_v2`, `outputs/scores/split_v2`, `outputs/scores/phase45_v2`)
- **Default points (Phase 5 / Phase 4):**

  | measure | Phase 5 | Phase 4 |
  |---|---|---|
  | i+b recall | 0.760 | 0.817 |
  | i+b recall without 084 | 0.856 | 0.904 |
  | (a) boundary confusion | **0.211** | 0.122 |
  | (b) off-boundary FA | **0.173** | 0.273 |
  | (c) patch FA | **0.0047** | 0.0113 |
  | lightness-like m called illum | 0.577 | 0.466 |

- **Target (i) works:** off-boundary FA −37%, patch FA −58%.
- **Boundary confusion rises.** Whole contours are labelled, so illumination spreads onto material boundaries that
  join a contour, or that carry evidence B.
- **Rule 3, recall at fixed confusion (Phase 5 illum ∪ ambiguous − Phase 4), image CIs:**
  - m-confusion axis: at 0.2 −0.109, at 0.3 −0.057. Level 0.1 reached in only 0.80 of resamples.
  - (a) boundary axis: at 0.10 −0.27 [−0.62, −0.06]; at 0.15 −0.15 [−0.56, −0.04].
  - (c) patch axis: at 0.001 −0.07 [−0.19, −0.01]; at 0.002 −0.08 [−0.11, 0.00]; at 0.003 −0.04 [−0.10, 0.02].
  - Without 084, similar or worse.
  - **Phase 5 as tuned does not beat Phase 4 on real pairs on any axis.**
- **Recall cost on the near-neutral images 070/079/082 (i+b, n = 109):**

  | method | illum | illum ∪ ambiguous |
  |---|---|---|
  | p5 | 0.761 | 0.872 |
  | p4 | 0.899 | 0.908 |
  | ref_nogeom | 0.908 | 0.908 |

  Making these contours ambiguous costs 0.11 recall here.
- **Textured images** (Phase 4 candidate density: 088 0.203, 080 0.196, 090 0.173 ≥ the others' 0.148–0.171):

  | images | p5 | p4 | ref_nogeom |
  |---|---|---|---|
  | top 3 by density | 0.925 | 0.947 | 0.977 |
  | 080/088 | 0.845 | 0.897 | 0.948 |

  - τ_iso was tuned to 1.1, i.e. dense-texture rejection is OFF. The loss there comes from other criteria (E, L_min,
    step constancy).

## Phase 5 review: stress-set correction and ablations (2026-11-09)

User decisions:
- Blind review accepted (no bias). The full blind m review is deferred until just before the Phase 6 decision: label
  noise is non-differential, so it dilutes method differences.
- **Stopping rule:** if no variant beats Phase 4 at matched real confusion on v2, say so, and recommend the simplest
  method within noise of the best.

### Stress sets
- **Renamed "neutral-shadow"**: `outputs/stress` → `outputs/stress_neutral_shadow`; also det_stress, step/stress,
  scores/stress and the p5 cache.
  - Its masks multiply whatever lies underneath, so the boundaries cross other materials with a constant step:
    physically a neutral-ISD shadow.
  - Expected output there: illumination or ambiguous.
  - The Phase 4.5 curves' "synthetic confusion" used this set as confusion. Those numbers are historical.
- **New lightness-only set (`stress_lightonly.py` → `outputs/stress_lightness`):**
  - 30 sources: each original and its 2 v2 base variants with the largest umbra.
  - 99 masks, radius 12–35 px.
  - Each mask lies inside one homogeneous region: distance ≥ 1.25 R + 6 px to the structure map (blurred log-RGB
    gradient > 0.05, invalid or sky pixels, injected shadow edges).
  - Homogeneity check: inside and in a 6 px ring outside, per-channel std ≤ 0.08 and the means differ by ≤ 0.05.
  - The 084 original has no qualifying region (0 masks).
  - Boundary px: lit 4,147, injected shadow 1,433, real non-lit 6,640.
  - Illum rate: reference 0.637, Phase 4 0.453.
- **[B] Ablation tuning used the corrected sets.**
  - The synthetic-confusion cap is the reference's illum rate on lightness-only plus albedo-only edges, pooled: 0.368
    (Phase 4: 0.258).
  - The neutral-shadow set is reported but not penalized.
  - The other constraints are unchanged: FA ≤ 185.5; partial coincident recall ≥ 0.149 for B, C and D.

### Ablations (`ablations.py`, `ablation_report.py` → `outputs/ablations/report.md`; 400 configs each, 2-fold CV)
Variants:
- **A:** Phase 4 + contour veto (length, step/direction consistency, density, texture difference).
- **B:** A + carry along supported contours.
- **C:** B + an ambiguous class for evidence-free contours.
- **D:** full Phase 5.
- **A\*** (extra): A with Phase 5's veto parameters. **A tunes to almost no veto:** on synthetic data the FA cap is
  not binding (Phase 4 is at 157), so fragments cost nothing.

| variant | v2 recall illum / +amb | v2 FA | FA far (>20 px) | lightness-only illum (amb) | coincident set coinc (+amb) | partial coinc |
|---|---|---|---|---|---|---|
| Phase 4 | 0.759 / 0.762 | 157 | 4.9 | 0.453 (0.05) | 0.153 | 0.149 |
| A | 0.753 / 0.755 | 151 | 5.5 | 0.439 | 0.150 | 0.147 |
| A* | 0.726 / 0.728 | 158 | 13.8 | 0.434 | 0.139 | 0.143 |
| B | 0.502 / 0.502 | 185 | 51.7 | 0.215 | 0.105 | 0.152 |
| C | 0.602 / 0.759 | 184 | 35.0 | 0.355 (0.18) | 0.190 | 0.170 |
| D | 0.624 / 0.703 | 157 | 25.7 | 0.440 (0.40) | 0.364 | 0.355 |

- **Real v2 default points** (i+b recall illum / +amb; (a) boundary; (b) off-boundary; (c) patch):

  | method | i+b recall | (a) | (b) | (c) |
  |---|---|---|---|---|
  | P4 | 0.817 / 0.822 | 0.122 | 0.273 | 0.0113 |
  | A | 0.815 | 0.122 | 0.264 | 0.0112 |
  | A* | 0.758 | 0.108 | 0.230 | 0.0097 |
  | B | 0.692 | 0.103 | 0.153 | 0.0032 |
  | C | 0.819 / 0.859 | 0.149 | 0.233 | 0.0066 |
  | D | 0.760 / 0.788 | 0.211 | 0.173 | 0.0047 |
  | step − material | 0.833 | 0.254 | 0.264 | 0.0072 |

- **Rule 3, real m-confusion axis, v2, variant − Phase 4 at 0.1 / 0.2 / 0.3:**

  | variant | @ 0.1 | @ 0.2 | @ 0.3 |
  |---|---|---|---|
  | A | 0.000 | −0.001 | −0.001 |
  | A* | −0.04 | −0.05 | −0.05 |
  | B | −0.11 | −0.10 | not reached |
  | C | −0.12 [−0.20, −0.02] | −0.01 [−0.17, 0.03] | +0.026 [−0.02, 0.04] |
  | D | −0.27 [−0.55, −0.02] | −0.11 [−0.36, −0.03] | −0.06 [−0.15, −0.01] |

  - Without 084: C −0.13 / −0.06 / +0.02; D −0.44 / −0.18 / −0.05.
  - Boundary axis (a): every variant ≤ Phase 4.
  - Patch axis (c): C +0.026 at 0.003; everything else ≤ Phase 4.
- **Readings:**
  - The contour veto alone gains nothing on real pairs. With Phase 5's settings (A*) it costs 0.04–0.05 recall at
    matched confusion.
  - Carrying (B) hurts.
  - The ambiguous class (C) recovers B's loss and lowers patch FA (0.0066 vs 0.0113). C is within noise of Phase 4
    at 0.2–0.3 but worse at 0.1.
  - Whole-contour classification (D) is worst on real pairs, though best on the coincident stress sets.
  - Every contour stage raises non-local FA on synthetic data (A* 13.8 to B 51.7 vs 4.9).
- **Stopping-rule status before step 3:**
  - No variant beats Phase 4 at matched real confusion on v2.
  - Phase 4 and step − material are within noise of each other on every axis. Without 084, step − material is better
    at the strictest levels (m 0.1: +0.11; boundary 0.05: +0.27).

## Phase 6 preparation (2026-11-09): frozen candidates, draft report, held-out protocol

The ablations were accepted and the stopping rule fired: no step 3.

### Frozen candidates (`frozen/`, `candidates.py`)
- **Frozen:** step_minus_material (dev diag_mat / ref_nogeom), phase4 (p4) and variant_c (ablC).
  - Each has `params.json` and a README.
  - `frozen/MANIFEST.json` (read-only, SHA-256 2d51fb84…) holds the SHA-256 of the parameters and of every code file
    each candidate runs, the output constants and the sweeps. Its `scorer` entry covers the held-out scorer and the
    labelling tools.
- **`candidates.py run`:**
  - Refuses on any hash mismatch; `--allow-modified` overrides it and is recorded.
  - Writes, per image: illum, ambiguous and material masks, `soft`, `w_illum`, `w_union` (with geom_v1_1) and
    `p4_prob` (phase4 and variant_c).
  - With `--sweep`, it also writes the dev curve families.
  - step_raw and ref_w0.5 are available with `--baselines`.
- **`ablations.prep` refactored** into `prep` plus `prep_from` (in-memory contours and Phase 4 candidates). The cached
  path is unchanged.
- **`candidates.py verify`:** on the 10 dev originals, every mask of the five methods and every point of the three
  curve families is bit-identical to `outputs/det`.
- **[flag] Soft map:** the same construction from the hard masks for all three candidates (the step detector has no
  score):
  - conf 1 (illum) or 0.5 (ambiguous) × exp(−max(d − 2, 0)² / 2) within 5 px;
  - w_illum = 1 − 0.95 soft;
  - w_union = clip(min(geom w, w_illum), 0.05, 1);
  - material edges are not relaxed.
  - On 090: 12–19% of pixels have w_illum < 0.5, against 31% for geom.
  - Lean: keep it until the smoothness loss says otherwise.
- **Runtime, one thread:** step_minus_material 2.2–3.1 s (plus about 10 s to start the ../edges environment once per
  run); phase4 3.2–3.4 s; variant_c 4.1–4.5 s.

### Draft report (`REPORT.md`; tables from `phase6_report.py` → `outputs/phase6/`)
- **Contents:** the three candidates plus step_raw and ref_w0.5 on synthetic v2, the four stress sets, real v2
  default points and rule 3 on the m, (a) and (c) axes, with and without 084.
- **Two runs gave identical tables.** `det_stress_*/ref_nogeom` were built from the stored step and material outputs.
- **It states that v2 has been used for development:** design diagnostics, metric levels, selection of 3 of 9
  methods, and the blind label review.
- **New readings:**
  - step_raw is within noise of every candidate on the m axis with all images (without 084 it trails
    step_minus_material at 0.1): the real m-pair test has little power.
  - Without 084, step_minus_material beats phase4 at (a) 0.05: +0.27 [0.04, 0.44].
- **Bug fixed in `ablation_report.py`:**
  - The (a) and (c) "curve range" column showed the last family's (step − material's) range on every row. The
    recalls at the levels were per method and correct.
  - `outputs/ablations/report.md` still shows the wrong ranges until it is regenerated.

### Held-out protocol (`HELDOUT_PROTOCOL.md`, `ANNOTATION_GUIDE_v2.md`, `heldout.py`)
- **Commands:** prepare (ISD maps + tool, no detectors), check, freeze (tool A, SHA-256, read-only) and score
  (verifies every hash; frozen candidates + baselines with sweeps; dev metrics).
- **Guards:**
  - freeze refuses if `det/` exists;
  - score refuses before the freeze;
  - prepare refuses dev stems, byte-identical files and re-encoded copies (pixel hash);
  - reruns are logged.
- **Self-test:**
  - default-point counts are identical to the dev scorer for all five methods on two renamed dev images;
  - a regenerated ViT ISD map matches the dev map (median 0.003°, max 0.026°).
- **Guide v2:**
  - half ≥ 2 is a hard rule (65% of v2 pairs are half 1); 3 is preferred;
  - no sky pairs, with a 10 px margin;
  - m pairs only under demonstrably the same illumination and orientation;
  - in reviews, edit only listed pairs (checked by `check --before --review-csv`);
  - no candidate overlay;
  - [flag] a soft cap of about 60 pairs per image.
- **[flag] Pre-registered analysis (proposal):**
  - primary: the m axis at 0.1 / 0.2 / 0.3 vs step_minus_material and vs phase4;
  - leave-one-image-out ranges replace "without 084";
  - decision rule: keep step_minus_material unless another candidate wins at ≥ 2 of 3 levels with CIs excluding 0
    and is not significantly worse on (a) or (c);
  - the (c) levels stay the dev levels, though held-out patches are larger.
- **[flag] geom_v1_1 runs after the freeze:** it is a detector output, needed for the sky rule, ref_w0.5 and w_union.
- **[flag] Tool A runs at freeze, for parity with the dev labels;** `--no-autosize` freezes as annotated.

## Major illumination boundaries (2026-11-09): diagnostics, importance weighting, variants (a)–(c)

Objective: strong, large illumination boundaries, to relax the smoothness loss there. Working method: step − material.

### Diagnostics (`major_diag.py` → `outputs/major/diag/`)
- **084 wall edge.** Raw step edges cover 100% of the located edge; step − material covers 0%; material edges cover
  100%. The miss comes from material subtraction: 3 i pairs cross the edge, raw hit and step − material miss on all.
- **Best neutral S per i pair** (S < 0.95 × the smallest channel):
  - 084: the median angle to the ISD drops from 6.9° to 0.6°; S is used on 84% of pairs, median 357.
  - Matte images: S used on 5–31% (noise fits with one free parameter); 080 62%, 090 23%.
  - Spatial clusters (surface proxy; there are no surface labels):
    - 084/21 (x 654, y 113; coping and rails): S 464, 8.5° → 0.6°;
    - 084/18 (wall): S 211;
    - 084/17 (stairs): S 80, mostly unused;
    - 090/5 (x 165, y 554): S 587.
- **[flag] Ambient test.** With the patches moved 5 / 10 / 20 px, the step direction changes by a median 1.5 / 2.9 /
  5.8°. On 084 the change is 50–66°: the moved 3×3 patches leave the thin rails and coping, so 084 is not a valid
  ambient test.
- **Black level.** No TIFF tags. Minima reach 0 in 4/10 images. No conversion code or notes in the repo. The geometry
  audit set black level 0. S varies by surface within one image, so it is not a pedestal.
- **Step − material recall losses (v2):**
  - 76 missed: 17 step missed, 59 subtracted;
  - of the subtracted: 10 b pairs, 46 additive (S explains the angle), 3 ISD error, 0 other;
  - 47 of the 59 are on 084; without 084, 12 subtracted (9 b, 3 ISD).
  - [flag] Order: b first, then additive before ISD error.
- **m false alarms:** 189 of 417 m pairs are called:
  - by category: (1) boundary 33, (2) elsewhere 83, (3) dark/noisy 11, (4) lightness 62;
  - by contour length: 68 are on components ≥ 64 px;
  - 58% have a geometric mask (w < 0.5) within 2 px of the boundary.

### Importance weighting (`importance.py`)
- **s(σ*):** the scale-space step of the mean log brightness, sampled 2σ* on either side of the max-gradient point
  along the pair's segment.
- **Standard error** from the noise model (white noise; 4π σ² effective area; correlation e⁻² between the two points).
  A synthetic step check: the predicted SE is within 15% of the measured spread.
- **s_min = 3 × median SE:** 0.006 / 0.003 / 0.002. Every annotated pair is above it; [flag] it does not separate
  major from minor boundaries.
- **Synthetic GT s:** exact for the benchmark (model log factor); for the stress sets, the smoothed difference of the
  two images' L.

### Variants (`major_edges.py`, frozen in `frozen/major/`)
- **Glossy set:** the 54 v2 base images that have geometric regions under the shadow. A neutral S ~ U[100, 600] (plus
  its shot noise) is added to the 1–2 regions carrying the most shadow centreline, in both the shadowed and the
  original image.
- **(a)** reproduces material_edges' fine statistics exactly (max |ΔD| = 0). S is fitted per pixel, smoothed per
  contour (median within R_S) and accepted if D(S) < τ_S.
  - [flag] Budgets: weighted confusion ≤ base + 0.02; long-contour FA ≤ 1.05 × base.
  - No (a) configuration is feasible at any σ*: weighted recall +0.014 (glossy +0.027), but confusion
    +0.028–0.041, all from lightness-only edges. So the tuned (a) is off.
  - Diagnostic "(a) forced" (τ_S 1, R_S 20) is reported on real v2.
- **(b)** feasible:
  - σ* 2 and 4: L 128, |dpar| 0.5, spread 12°, CV 0.6, ratio 3;
  - σ* 8: L 16, |dpar| 0.3, spread 12°, CV 0.4, ratio 1.5;
  - synthetic coincident recall 0.35 → 0.66 at σ* 2 and 4.
- **(c):** θ = the largest threshold keeping ≥ 99% of the weighted recall [flag]: 0.66 / 0.66 / 0.45.
- **Real v2 (`outputs/major/report.md`)**, paired differences vs step − material:
  - (b) at σ* 2 / 4: weighted recall +0.033 [0.002, 0.075] / +0.037 [0.002, 0.080]; weighted any-m confusion
    +0.027 / +0.028 (CIs exclude 0); 084 wall edge 0 → 100%.
  - (c) cancels most of the confusion increase (+0.005 / +0.007, CIs include 0) and keeps the recall gain
    (+0.031 / +0.035).
  - σ* 8: (b) inactive; (c) −0.015 confusion.
  - (a) forced: recall gains only on 084; confusion +0.02 everywhere.
  - The 090 cabinet (cluster 090/5) is already 11/11 for step − material.
  - Geometric cover of the weighted i+b: 35% / 28% / 21%; detected or geometric: 0.97–0.99.

### Held-out
- **Annotation tool:** optional `M` major tag (annotate mode: the pair just placed, unlogged; edit mode: a logged
  edit) and an export `major` column. The self-test passes all 77 checks. The dev annotator HTML was not rebuilt.
- **Protocol §5a:** weighted recall and weighted any-m confusion at σ* are the primary metrics. σ* is to be fixed
  before sampling. The variants are scored with paired differences vs step − material.
- **Scorer v2** (`frozen/SCORER_v2.json`) supersedes the MANIFEST scorer entry. The held-out self-test passes; its
  weighted metrics are identical to the dev evaluation's.

## Importance-weighting review (2026-11-09): σ* = 4, |s| weights, single challenger, (c) sweep

Accepted from the review:
- σ* = 4 is a priority scale (2 and 8 are sensitivity only);
- primary weight |s|, secondary s²;
- (a) stays off;
- no binary major subset in the primary metric; secondary: 80%-|s| subsets and the M tags;
- the subset rules.

### Pre-registered held-out decision
A single challenger (b)+(c) at σ* = 4 with |s| weights vs step − material. Adopt only if the weighted-recall gain
CI excludes 0 and the weighted m-confusion change CI has lower bound ≤ 0. Image-level bootstrap. Everything else is
secondary. This is written into HELDOUT_PROTOCOL.md §5a and implemented in `heldout.py` (scorer v3,
`frozen/SCORER_v3.json`).

### (c) threshold sweep (`major_sweep.py` → `outputs/major/sweep/`; `major_edges.py` unchanged)
- **Families:** (b)+(c) and step − material + (c), with θ ∈ {0} ∪ 28 log-spaced values in [1e-3, 30]. Importance is
  Σ s(4)² over each output contour.
- **[flag] Synthetic FA is now reported against two references.**
  - (i) A fixed reference: step − material on the shadow-free source image.
  - (ii) Each variant's own source-image detections (injection-induced FA only, as in major_edges.py).
  - They bound the truth. (b) protects about 200 / 1k source-image edges that count as FA under (i) and not under
    (ii); on synthetic data we can't tell real shadows from material edges there.
  - At θ = 0, long-contour FA is 323 vs 117 under (i) and 122 vs 117 under (ii).
- **Operating point (synthetic only):** the largest θ with |s|-weighted recall ≥ 0.99 × θ = 0, giving θ = 0.2096 for
  both families. It is marked on the real curves (`curves_real.png`). The challenger is frozen at it:
  `frozen/challenger/`, SHA-256 f87a2b44….
- **Real v2 at θ\*:**
  - challenger − step − material: weighted recall +0.032 [0.003, 0.063], weighted any-m confusion +0.019
    [−0.010, 0.036];
  - s² weights: +0.037 / +0.021;
  - long-contour any-m confusion +0.029 [0.012, 0.043];
  - 80%-subset recall +0.035;
  - without 084: +0.019 [0.002, 0.050] / +0.015 [−0.019, 0.036].
  - Across the whole sweep, the challenger's real curve lies above step − material + (c).
- **Does (c) cut the baseline's own fragment FA without losing weighted recall? Yes, mildly.**
  - At θ\* on synthetic data: all-contour FA 249 → 222 / 1k (−11%), long-contour FA 117 → 116, |s|-weighted recall
    −0.8% (0.894 → 0.886).
  - On real v2: weighted recall unchanged (+0.000), weighted any-m confusion −0.013 [−0.024, −0.004], patch FA (all
    contours) 0.0072 → 0.0066.
  - Larger θ cuts more fragments at a recall cost. For example θ = 3: synthetic FA all 136, recall −7.6%; real
    weighted recall −0.011, confusion −0.097.

## Pre-sampling review (2026-11-09): amended decision rule, random sampling, guide v3, power

- **Decision rule amended** (HELDOUT_PROTOCOL.md §5a, dated amendment record):
  - D(λ) = Δrecall − λ Δconfusion_long, with |s(4)| weights; Δconfusion_long counts only detections on contours
    ≥ 16 px.
  - The image-bootstrap CI must exclude 0.
  - λ 0.25 decides; λ 0.5 is a robustness check. Outcomes: adopted (robust) / adopted (recall-first only) / not
    adopted.
  - The former two conditions are secondary.
  - Scorer v4 (`frozen/SCORER_v4.json`) prints the outcome line. The self-test agrees with the dev computation:
    D(0.25) = −0.0078 on 070 + 090.
- **§5 marked superseded:** descriptive only; "please confirm" removed.
- **Random sampling** (`heldout.py sample`):
  - pool `image_data/val_set`: 503 TIFFs, 492 eligible after excluding the 10 dev stems and acharya_mrudula_068
    (no byte-identical or re-encoded dev copies, no unreadable files);
  - seed 20261109; the full sequence is in `outputs/heldout/sample.json` (read-only);
  - no look-alikes of dev images among the first 25 draws (thumbnail correlation < 0.9).
- **[flag] Pool composition.** The pool includes 23 non-dev taiwei_cui frames, some likely from the same scenes as
  dev frames. They stay eligible, as specified. None of the first 25 draws is a taiwei_cui frame.
- **prepare --sample** prepares the first 15 + 10 reserve draws in draw order. The scored set is the first 15
  non-excluded images in draw order, computed at freeze from the snapshot's image log and recorded in frozen.json.
  Pairs outside it are hard violations.
- **Annotator:**
  - `X` excludes / includes the current image: an append-only `image_log` in the JSON, a banner, and no new pairs on
    an excluded image;
  - `--stems` keeps the given order;
  - `--targets 15 15` for held-out;
  - the export adds an `image_excluded` column;
  - the self-test passes all 80 checks.
- **check** adds notes for same-type pairs < 40 px apart along the same edge (segments within 30°, < 10 px across)
  and per-image counts against i ≥ 15, m ≥ 15.
- **Guide v3** (`ANNOTATION_GUIDE_v3.md`; v2 marked superseded):
  - spacing about one pair per 50 px, at most about 6 per edge, at least one per material or surface stretch;
  - weak and thin edges at the same spacing;
  - M = gut call;
  - m pairs spread across chromatic, lightness-only and textured, and near / away from geometric edges; about as
    many m as i, at least 15 each;
  - b: A lit;
  - glossy surfaces not avoided (glints still kept out of patches);
  - [flag] v2's 60-pair cap dropped in favour of the spacing rule.
- **Power** (`prereg_diag.py` → `outputs/major/prereg/report.md`), dev effect, 15 held-out images:
  - all images: adopted (robust) 0.21, recall-first only 0.32, not adopted 0.47;
  - without 084: 0.05 / 0.16 / 0.79.
  - Dev itself: D(0.25) = +0.022 [−0.005, 0.050], which is "not adopted". Δconfusion_long (+0.039) exceeds the
    any-contour Δconfusion (+0.019): (b) restores whole long contours.
- **(b) restorations on v2:**
  - 333 restored components: 317 cross no pair segment, 6 cross i/b only, 9 m only, 1 both;
  - 12 i/b pairs newly hit vs 10 m pairs newly hit; 0 lost.
  - By image: 084 has 7 i/b and 3 m new hits, 088 3 and 3, 075 0 and 3.

## 2026-11-09: held-out scoring (HELDOUT_PROTOCOL.md §3 steps 5–7)

- **Pre-flight:** frozen.json, the snapshot JSON and CSV, manifest.json, frozen/MANIFEST.json, frozen/major/,
  frozen/challenger/ and frozen/SCORER_v4.json all verify; outputs/heldout/det/ did not exist before scoring. The
  `scorer` entry inside frozen/MANIFEST.json no longer matches heldout.py and annotate_pairs.py; expected, it is
  superseded (→ v2 → v3 → v4) and score checks v4.
- **Step 5:** SHA-256 recorded in FROZEN_SNAPSHOT.md; tracked copies in `heldout_frozen/`.
- **Step 6, geom_v1_1** (geometry/dedicated at git 8703f93, clean tree; configs/default.yaml; hashes in
  `heldout_results/geom_code_version.txt`), on a folder linking only the 15 scored images, with HF_HUB_OFFLINE=1
  (cached DA3METRIC-LARGE weights; nothing downloaded).
  - The first run crashed in a diagnostic panel (viz_depth.render_depth: r_gate statistics None) after writing 11
    npz. render_* runs after process_one has saved the npz, so the run was resumed with the documented `--no-viz`
    (skip panels only); the 11 finished images were kept, the other 4 computed. [flag] Lean: npz unaffected.
  - Same code as dev: re-running the current code on dev taiwei_cui_070 reproduces all 21 arrays of the dev
    geom_v1_1 npz bit for bit (the dev outputs predate the window_cap / hysteresis options, which default to off).
- **Step 7:** `heldout.py score --geom-dir …` ran once (score_log.jsonl: 1 entry). Sky rule: 0 pairs excluded.
  **OUTCOME: not adopted.** D(0.25) = −0.0004 [−0.0146, 0.0095]; D(0.5) = −0.0128 [−0.0406, 0.0014]. step − material
  stays.
- **After scoring (no frozen file changed):** `heldout_post.py` (LOO, per image, dev vs held-out; recomputes the
  primary numbers from report.json and checks they equal the scorer's) and `heldout_overlays.py`.
  - [flag] The scorer's `outputs/heldout/report.md` is left byte-identical (its SHA-256 is in score_log.jsonl); the
    post-scoring tables are in `report_post.md` next to it. Lean: keep it that way rather than appending.

## 2026-11-09: after acceptance of the held-out result

- **Commit** bed0b5a (yx_dev): all of illumination_edge/ and edges/. The deleted root pyproject.toml was left
  unstaged (question to the owner).
- **Snapshot cleanliness:** the frozen snapshot and CSV hold 0 pairs on dev stems. The 871 dev pairs in
  `pairs_2026-11-10T04-23-53.json` are the v2 dev pairs (identical pair ids), restored from the shared browser
  autosave (HELDOUT_PROTOCOL.md §7).
- **Geometry protocol note:** acharya_mrudula_039 re-run alone with `--no-viz`: stage-A and stage-B npz and parquet
  files bit-identical to the original run (§7).
- **Exclusion reason** for visaria_keval_087 (supplied by the annotator after scoring; the tool logs the action
  only): "The image has too many fragmented small blocks with different reflectance across the major illumination border, which makes it very hard to annotate."
- **m-confusion decomposition** (`mconf_decomp.py` → `heldout_results/mconf_decomp/`; descriptive, no decision
  role). Harmful false relaxation (detection within 2 px of the material boundary, boundary not covered by geom
  w < 0.5), share of all m pairs, unweighted / |s(4)|-weighted:
  - held-out 0.176 / 0.248; dev 0.122 / 0.150; dev without 084 0.155 / 0.179.
  - The cause is mostly (4) lightness-like: held-out 0.154 / 0.221 of all m pairs (dev 0.086 / 0.105). Every
    "elsewhere" cause (2a–2d) is harmless by definition.
  - Geometry already covers 0.196 / 0.312 (held-out) of the at-boundary confusions.
  - [flag] "covered" = geom w < 0.5 at any pixel of the boundary zone (segment band, ±2 px along it). Lean: a
    stricter "every boundary detection pixel" rule would raise the harmful share.
- **Protocol:** marked USED; future test sets continue the draw sequence from position 26 (positions 17–25 were
  prepared reserves shown in the tool, so they are skipped).

## 2026-11-09: strict harmful rule and the failure review tool (descriptive; held-out is spent)

- **Strict pixel rule** (`mconf_decomp.py`; `m_record` now shared with the review tool; earlier columns unchanged on
  all 918 m pairs): harmful if at the boundary and some step − material pixel within 2 px of the boundary on the
  segment has geom w ≥ 0.5. It contains the zone-rule set. Unweighted / |s(4)|-weighted share of all m pairs:
  - held-out: zone 0.176 / 0.248, strict 0.192 / 0.271;
  - dev: zone 0.122 / 0.150, strict 0.134 / 0.173;
  - dev without 084: zone 0.155 / 0.179, strict 0.170 / 0.208.
- **Failure review tool** (`failure_review.py` → `outputs/failure_review/{heldout,dev}/failure_review_<set>.html`):
  read-only, its own storage key `failure_review_v1:notes:<set>` (notes only, CSV export), never the annotators'.
  - Self-test (build-time Python + headless Chrome on the page's own list filters): held-out 220/220, dev 141/141.
    Recall misses and m confusions equal the scorer's per image; categories, at-boundary and both harmful rules equal
    the decomposition's; held-out at-boundary also equals the scorer's (a) count; dev recall causes equal
    major_diag failures.csv (17 not fired, 46 additive, 10 b pair, 3 ISD error).
  - Held-out recall misses (50): 37 step not fired, 7 b pair, 3 additive (S), 3 ISD error. Dev (76): 17 / 10 / 46 / 3.
    14 of the 50 held-out misses (54 of 76 dev) are covered by geom w < 0.5.
  - [flag] i/b "geom coverage" uses the zone rule around the located step (max |grad L_4| on the segment); the
    explanation says "w_union still relaxes it" when covered.
  - [flag] 5 dev pairs have no export QC angle (NaN); the rule classes 2 of them (m confusions) as chromatic, as in
    m_confusion.py; their explanation says so.

## 2026-11-11: failure walkthrough, Step 1 (descriptive; no detector, label or parameter change)

- **New code:**
  - `step_probe.py`: the step detector's per-scale internals, run in ../edges; rebuilds raw step bit for bit, 25 / 25.
  - `walkthrough.py` (cache / desc / step1 / notes): material-detector cache bit-identical to the saved material
    masks, 25 / 25.
  - `walkthrough_step1.py`.
  - Docs: `walkthrough/QUEUE.md`, `walkthrough/TAXONOMY.md`, `walkthrough/step1/`.
- **Review tool:** walkthrough fields, saturation layer, legend, class filter, notes tags. Self-test: held-out
  235 / 235, dev 157 / 157.
- **Check set:** 22 of 23 cases match the owner's diagnosis under a proposed context-first precision order (P-SAT,
  P-PATCH, P-FAR, P-SEAM first). Under the stated order, 6 more disagree (F8, F9, F10, F22–F24), with the owner's
  class always among the flags. F4: no material edge within 5 px, so not P-OFFSET (proposal: P-COLOURBLIND +
  P-LATENT).
- **[flag] Thresholds set on the check set:**
  - dark dip 0.3 log, 4× roughness, ≤ 6 px, 3 px edge tolerance;
  - P-SAT valid fraction 0.5;
  - thin ratio guard 0.6;
  - LABEL? ×/÷1.5.
- **[flag] Order:** the proposed order edit, the "near boundary" edit and QUEUE A2(e) all await approval. No exported
  notes CSV was found.

## 2026-11-11: walkthrough Step 1 review (owner decisions applied)

- **Adopted:**
  - precision order P-SAT, P-PATCH, P-FAR, P-SEAM, P-COLOURBLIND, P-DARK, P-GATING, P-OFFSET (primary class plus all
    flags);
  - detections 2–4 px off the boundary count as near it;
  - F4 = P-COLOURBLIND + P-LATENT, its geom cover a Laplacian-only false positive on a smooth depth ramp.
  - The check set now agrees 23 / 23.
- **F10:** owner's label verdict b ("crosses a very thin shadow under the car on a material boundary"), recorded in
  `walkthrough/case_notes.json` as LABEL? -> b. v2 not edited; walkthrough tables report it both ways.
- **A2(e):** 37 of 084's 38 thin removals are additive. Pair chroma gap / floor median 10.2 before vs 0.0 after the
  best S. 1 is thin-band firing.
- **Sensitivity (±25%):**
  - most class counts move by ≤ 3;
  - the seam width cap and "below both sides" move P-SEAM most (dev 33 / 42 / 44 and 46 / 42 / 36);
  - the near-boundary cap moves P-OFFSET and unclassified (dev unclassified 33 / 24 / 22);
  - the LABEL? band moves its flag count a lot (dev 1 / 5 / 7, held-out 10 / 18 / 26), so the flag is soft;
  - P-SAT valid fraction: no change.
- **Finding:** weight-based harm (held-out 0.42 vs zone 0.25, |s|-weighted) points at the soft map's fall-off width.
  Queue item H33 added (Step 3, descriptive).
- **Notes:** the owner's 7 notes (`walkthrough/notes/failure_review_notes_dev.csv`) are imported. Every tag agrees with
  the primary class or a flag (`walkthrough/notes_vs_classes.md`).

## 2026-11-11: 070 walkthrough review (owner decisions applied retroactively to 070)

- **P-LATENT split by channel:**
  - P-LATENT-LAP / P-LATENT-GEO, and R-LATENT-* for recall;
  - LAP-FP? = Laplacian-only cover, no `depth_edge_mask` within 3 net px, and a normal change < 10° between n_hat at
    ±6 px. [flag] The 3 px and 10° are mine.
  - Harm if Laplacian relaxation were restricted (geometry = min(depth, fold)) is reported per image and pooled.
  - 070: harm, |s|-weighted, from zone / strict / weight 0.037 / 0.101 / 0.101 now to 0.157 / 0.157 / 0.427
    restricted. LAP-FP? on F4, F8 and recall 2305.
- **Thin-band raw-step position:** near / far / neither, from the steepest opposite-sign edge within 2–14 px. A
  far-edge detection is flagged R-FAREDGE and no longer counts as R-OFFSET. 070: F2 (7209) is R-FAREDGE.
- **LABEL?** is a soft flag in all summaries. Every per-image summary has a standalone-precision line.

## 2026-11-11: 075 walkthrough review

- **P-PARALLEL** class, after P-OFFSET:
  - definition: a material edge within 2 px of the located boundary; the surviving step line 4–8 px off it and
    parallel (< 20°) to the material contour;
  - it is also a flag under any class;
  - 075: 1646951 and 1642560 → P-PARALLEL; the flag is on the seam cases 1651044 and 1594657;
  - **not** on 1649570: its curved contour is 24.6° off. [flag] The 20° is the queue's orientation threshold; not
    tuned.
- **P-COLOURBLIND-WEAK:** provisional sub-flag (lo ≤ pair chroma < hi, fine D < hi); 075's 1602793 → P-COLOURBLIND.
  To be revisited after all 10 images.
- **Cross-profiles:**
  - 1646951's parallel line is the outer edge of a 4 px shadow-like dark rim (along-ISD difference, same chroma);
  - 1642560's is the edge of a 10 px lit strip that contains patch B. A and B differ almost only along the ISD, which
    supports its soft LABEL? flag.
- **Queue item 8 extended to parallel windows 4 / 6 / 8 px.** i+b recall cost: dev −0.026 / −0.049 / −0.074;
  held-out −0.018 / −0.045 / −0.065 (weighted). Zone harm falls from 0.150 to 0.122 / 0.111 / 0.107 (dev).
- **070 is unchanged** under the new rules.

## 2026-11-11: 076 walkthrough review

- **Seam noise guard:** the dip must be ≥ 4 × the darker side's log σ.
  - 070–076 reclassified: only 076's 1762743 moves (P-SEAM → P-DARK); 070 and 075 are unchanged.
  - Dev P-SEAM 42 → 41; held-out unchanged (48).
- **Material-detector strength components:**
  - D_mu (chroma-gap term) and D_tex (texture term), fine and coarse, at the winning orientation. They are computed by
    a mirrored `boundary_strength` (log_chromaticity untouched); hypot(D_mu, D_tex) equals the detector's fine and
    coarse strength exactly on all 25 images.
  - 076's 1788351: fine D is all D_mu (21.8 vs 0.0 texture). It stays unclassified.
- **Orientation-aware subtraction dropped as a general fix:** about 1:1 recall-for-harm or worse. P-PARALLEL is kept
  as a descriptive class.
- **Per-image summaries** now report the share of harmful confusions with the thin-band or paired-edge flag (H32's
  target).

## 2026-11-11: 079 walkthrough review

- **R-ADD-PARTIAL** (flag): 079's two R-ISD misses.
- **P-FOLD-SHADING?** (label-semantics flag; relaxation is physically correct there): dev 10 confusions (079 6, 082 2,
  075 1, 083 1), held-out 32. Every summary now has a sensitivity line with these pairs excluded.
- **Weight-only harm:** the distance from the located boundary point to the nearest step − material pixel is recorded
  (H33 input). Medians per image 0.1–3.3 px so far.
- **P-GATING offset extension** (fine D_mu ≥ hi, no coarse support, step ≤ 8 px; flag P-GATING-OFFSET). Moves
  unclassified → P-GATING: dev 3 (076's 1788351; 082's 1794168206947 and 083's 1794168504760, not yet walked) and
  held-out 1. Within 070–079 only 1788351 moves.

## 2026-11-11: 080 walkthrough review

- **Seam continuity check:** approved, then **not applied**, because it failed the owner's regression condition.
  - With the ±1 px window, F22 and F23 lose P-SEAM; with ±3 px, F22 still does.
  - The target, 080's vegetation dip, keeps P-SEAM either way.
  - As specified it moved 13 dev and 8 held-out confusions out of P-SEAM. Reverted; all classes are identical to before.
  - Proposed instead (not applied): a flank-roughness texture guard (≤ 0.1 log; vegetation 0.128, seams 0.031–0.055).
- **080 1556570:** a contact-shadow-like band (−2.2 along the ISD, in-plane ≤ 0.37) between the stone and its material
  edge.
- **076 1788351:** a 5 px warm colour band (R − B about 0.8 on a plateau), not a chromatic-aberration fringe. No CA
  flag added; `chan_edge_spread` is a descriptor only.
- **Queue H34 (Step 3):** inspect a sample of the 32 held-out P-FOLD-SHADING? flags.

## 2026-11-11: 082 walkthrough review

- **P-SEAM-TEX?:** soft flag (P-SEAM with flank roughness > 0.1 log), no class change; revisit after all 10 images.
- **P-PARALLEL** recorded in TAXONOMY.md as an adjacent illumination feature: the detection is correct in all 3
  examined cases. The summaries' sensitivity line now excludes P-FOLD-SHADING? and P-PARALLEL pairs.
- The seam continuity revert is accepted; `dip_cont` stays a descriptor.

## 2026-11-11: 083 walkthrough review

- **R-SAT:** first recall class (raw miss, step-detector input saturated at the edge). 083's 1794169203876: R-WEAK →
  R-SAT. Every summary has a saturation-limited line (R-SAT + P-SAT).
- **Far-edge label only for thin bands:** 083's 1794169344198 and 1 held-out miss, unclassified → R-OFFSET.
- **Material-edge suppression stage:**
  - The detector's stages are rebuilt mask by mask; final and coarse edges equal the detector's on all 25 images.
  - 1794168685850: fine min length (piece 8 px < 10).
  - Walked images (75 confusions with fine D ≥ lo): kept 26, coarse hysteresis 25, no coarse candidate 20, fine min
    length 4.
  - No class yet.
- **No rule** for 083's grass-clump and line-junction cases.

## 2026-11-11: 084 walkthrough review

- **P-SCALE?:** provisional class after P-GATING (pair chroma ≥ hi near the boundary, fine D < hi). All walked images
  reclassified.
- **No rule** for 084's siding-ridge case.
- **H29 evidence recorded:** coarse hysteresis 25 and no coarse candidate 20 of 75, vs fine min length 4.
- **H35 queued (Step 3):** a constrained additive-term model for glossy surfaces (surface-shared neutral S bounded by
  the surface's darkest pixel; a desaturation-direction test; benefit vs risk and per-constraint contributions; plus a
  glossy lightness-only synthetic stress variant).
- **Piece-length readout fixed** (the background label leaked into the length; stages unaffected).

## 2026-11-11: 088 walkthrough review

- **P-REMOTE** context class after P-PATCH: the nearest detection on the segment is > 12 px from the boundary.
  Reclassified all walked images and held-out.
- **No rule** for 088's 1794170782232; it and 083's 1794168685850 are grouped in the suppression table as "material
  evidence at the boundary, edge lost or displaced" (`walkthrough/case_notes.json`).

## 2026-11-11: 090 walkthrough and the all-10 summary

- **090:** 0 recall misses. 9 confusions (P-GATING 3, P-FAR 2, P-SEAM / P-SCALE? / P-PATCH 1 each), 1 unclassified
  (the 8–12 px parallel gap).
- **`walkthrough/summary_all10.md`** (`walkthrough_summary.py`): per-image and pooled class tables, harm with and
  without the sensitivity exclusions, the H32 / saturation / suppression lines, the soft-flag threshold sides with
  keep / drop recommendations, and the remaining unclassified cases (dev 7, held-out 27).
- **Recommendations** (awaiting the owner):
  - keep P-COLOURBLIND-WEAK as a sub-flag;
  - keep P-SEAM-TEX?, P-LABEL? and P-FOLD-SHADING? as soft flags (fragile on held-out; H34);
  - keep P-SCALE?;
  - keep P-PARALLEL at 8 px pending a check of the 8–12 px gap cases.

## 2026-11-11: all-10 summary review; Step 3 plan

- **All six flag recommendations accepted.**
- **8–12 px gap cross-profiles:** 088's 1794170627126 is a shadow-like drop (−1.0 along the ISD, flat chroma) 10 px
  before the material edge. 090's 1794171268035 is a soft shading ramp (−1.3 along the ISD, constant chroma) past the
  material edge. Both are adjacent illumination features. [flag] Widening P-PARALLEL to 12 px is proposed but not
  applied, because it would also reclassify 084's siding ridge (owner: no rule).
- **Held-out protected:** Step 3 runs on dev v2 + synthetic only; H34 is deferred until after validation.

## 2026-11-11: Step 3 review (1)+(2); runs (2) second pass and (3)

- **P-PARALLEL physical test:** a shadow-like parallel step within 12 px; along-ISD ≥ ln 1.4 and in-plane D < 2 from
  window medians across the detection. Applied uniformly.
  - Dev: 084's siding ridge and 090's gap case → P-PARALLEL; 075's rim (D 3.3) and 076's 1736655 (D 2.8) →
    unclassified; 088's gap case stays unclassified (D 3.0).
  - Held-out: 1 each way.
  - [flag] A first version using two single bilinear samples was too noisy and was replaced by window medians. At D < 4
    the test would accept 11 of 27 dev parallel-geometry confusions, vs 7 at D < 2.
- **H32, stricter AND rule:** no effect (removes 0.5–4% of pixels; harm unchanged). Neither pixel rule works.
- **H33:** plateau 1 / σ 1 recorded as the candidate soft-map setting. The adaptive plateau is worse (weight harm
  0.286 vs 0.269 frozen).
- **H29 (coarse skip where fine D ≥ 8):** 4 i/b lost (0.004) vs 28 m confusions fixed (0.087); zone harm 0.150 → 0.130;
  no new confusions. P-GATING 10 / 22 no longer confused.

## 2026-11-11: H29 review

- **P-PARALLEL:** keeps the strict in-plane D < 2 for classification and the sensitivity exclusion; D < 4 is reported
  as a bound in the summary.
- **H33:** adaptive plateau dropped; plateau 1 / σ 1 stays the candidate.
- **H32:** closed; both pixel-level thin rules fail (too broad / no effect).
- **H36 queued:** importance-weighted soft map, r = clip(|s_det(4)| / s_ref, 0, 1).
- **Combined what-if H29 + plateau 1 / σ 1 run** (dev). Next: H27 / H28 / H30 / H31.

## 2026-11-11: Step 3 (4), cue feasibility for P-COLOURBLIND (dev only)

- **H27** (shadow-step magnitude):
  - oracle s_img AUC 0.93–0.96;
  - automatic s_img as the median of long-contour along-ISD steps fails (AUC 0.12–0.20; median 1.1–1.7 vs oracle
    2.3–3.5);
  - the 90th percentile tracks the oracle and gives AUC 0.90–0.96 (P-COLOURBLIND 0.947 [0.885, 0.990]).
  - [flag] The quantile was chosen after seeing dev; it must be validated on held-out before use.
- **H28** (reference availability): i 0.82 vs colour-blind m 0.32–0.35; AUC 0.74–0.75; depends on s_img.
- **H30** (edge sharpness): AUC 0.61–0.68, CIs reach 0.5; weak.
- **H31** (thin-band polarity): thin i 86% dark band vs thin colour-blind m 20–31%; strong among thin pairs.
- **Combined what-if H29 + plateau 1 / σ 1:** weight harm 0.269 → 0.187 (dev), 0.324 → 0.225 (dev without 084), for
  −0.003 non-thin recall.

## 2026-11-11: step (4) review

- **Candidate 1** recorded: step − material + H29 (coarse-check skip where fine D ≥ 8) + soft map plateau 1 / σ 1.
  Not frozen.
- **Next:** the P-COLOURBLIND soft rule on top of candidate 1 (dev only).

## 2026-11-11: P-COLOURBLIND soft rule (dev; `step3/rule_colourblind.md`)

- **s_img from shadow-like contours undershoots** (0.71 of the per-pixel oracle) and costs too much recall.
  - The 75th percentile of the long-contour steps is closest (0.89).
  - Post-hoc lean: the 75th percentile, τ 0.5. It costs −0.031 non-thin weight recall for −0.089 weight harm; needs
    validation.
- **Polarity (c):**
  - drop the detection-pair form (0 / 23 P-COLOURBLIND marked);
  - the profile form is a small trade on 3 thin colour-blind pairs, so it stays undecided.
- **Flagged:** centre-rule, zone and strict figures under a soft rule use the effective detections (m ≥ 0.5).

## 2026-11-11: step-size gates head to head (dev; `step3/gates.md`)

- **Owner decisions:**
  - weight-based figures are primary; centre-rule figures (effective mask, g ≥ 0.5) are secondary;
  - profile polarity is a descriptor only.
- **D(λ) on dev** (HELDOUT_PROTOCOL 5a statistic, image bootstrap 2000, seed 0):
  - candidate 1 vs frozen passes at λ 0.25 and 0.5;
  - no colour-blind gate (two- or one-sided, q75 / q90, τ 0.3 / 0.5 / 0.7) and not H36 passes vs candidate 1 at
    λ 0.25 in the weight form. The best is one-sided q75 τ 0.7, at −0.0015 [−0.019, +0.012]; break-even is
    λ ≈ 0.27–0.29.
- **[flag]** Weight-form confusion_long counts an m pair when an edge-zone pixel has w_illum < 0.5 and its nearest
  detection is on a ≥ 16 px contour (my definition).
- **Lean:** no candidate 2; keep candidate 1 as the challenger. If confusion should weigh more (λ ≥ 0.3), the pick is
  one-sided q75 τ 0.5.

## 2026-11-11: gates review (owner)

- **Candidate 2:** none. Candidate 1 (H29 + soft map 1/1) stays the only challenger.
- **λ** is not changed (0.25 decides; 0.5 is the robustness check).
- **Parked option:** one-sided colour-blind gate, s_img = q75, τ 0.5.
  - Break-even λ ≈ 0.28.
  - Revisit only if downstream loss results argue for λ ≥ 0.3.
- **Weight-form confusion_long accepted.** An m pair counts when an edge-zone pixel has w_illum < 0.5 and the nearest
  detection lies on a contour of 16 px or more.
- **For the validation protocol:** the centre form cannot see a soft map, so candidate 1's soft-map gain (plateau 1 / σ 1)
  shows only in the weight form. Its centre-form gain on dev comes from H29 alone. The validation protocol must
  pre-register the weight form as primary.
- **Next:** H35, reporting D(0.25) and D(0.5) in both forms for C1 + H35 vs C1; then F25, G26; then stop.
  - After that review: freeze candidate 1 (plus H35 if it passes on dev) and draft VALIDATION_PROTOCOL.md.
  - Nothing runs on the 15 until the owner approves the protocol.

## 2026-11-11: H35, F25, G26 (dev + synthetic; held-out deferred)

- **H35** (`step3/H35.md`): a surface-shared neutral S, bounded by the region's darkest pixel, with a direction test.
  - **Dev:** 22 of 48 R-ADD recovered, all in 084; no new confusion.
  - **D(0.25) vs C1:** +0.029 [+0.000, +0.079]. It does not pass (lower bound not > 0).
  - **Constraints:** the bound and neutrality carry the safety; surface sharing and direction add little.
    "Grows with darkness" is not supported.
  - **New synthetic set:** `outputs/major/glossy_lightonly/` (seeded [0, i, 35]).
  - **[flag]** The choices are mine: lo = 2 as the release threshold, cosine 0.5, chroma radius 0.05, the
    mean-clipped-D fit, and the region minimum (5×5) as the bound.
  - **Lean:** don't add H35 to the challenger; optionally a secondary on validation.
- **F25** (`step3/F25.md`): 10 of 24 raw-hit b pairs are removed by subtraction; geometry covers all of them.
- **G26** (`step3/G26.md`): a proposal only.
  - Relabel by owner verdict, through an overlay.
  - Flag saturated pairs (P-SAT / R-SAT) with a sensitivity line.
  - The dev decision is insensitive to either.

## 2026-11-11: freeze of the Step-3 candidates, G26 accepted, validation protocol drafted

- **Frozen 2026-11-11T19:54:13** (`candidates_v2.py freeze`):
  - `frozen/candidate1/`: step − material + H29 + soft map 1 / 1.
  - `frozen/c1_h35/`: C1 + H35, all constraints.
  - Each holds params.json, MANIFEST.json (code SHA-256) and a README. The runner refuses to start if anything
    changed.
  - Dev verification (`outputs/frozen_verify/candidates_v2_dev.json`): bit-identical masks, and identical
    w_illum < 0.5 sets, on all 10 dev images.
- **H35 settings, as frozen:**
  - Candidates are material pixels within 2 px of a raw step pixel.
  - Fine half-disk statistics come from major_edges.me_stats (radius 4, guard 1.5).
  - Surfaces are geom regions split by lit-side in-plane log chroma (greedy clusters, radius 0.05).
  - Each surface has one neutral S. It is fitted on a 40-value grid by minimising the mean of min(D(S), 8), and it is
    bounded by the region's darkest valid 5×5 mean pixel (min over channels).
  - A pixel is released when S > 0, D(S) < 2 (lo) and the direction cosine is ≥ 0.5.
  - Pieces < 10 px are then dropped.
- **[open] 084's bound.** 13 of 084's 26 released surfaces fit S = 223, which is 39/40 of the region bound: the bound
  binds. Two readings remain open: the darkest 5×5 pixel is a different dark material (bound too tight), or the bound
  correctly limits the offset. Not resolved. Candidate for the glossy set (QUEUE 37).
- **G26 accepted** (options 1–3):
  - relabelling only by owner verdict, through an overlay;
  - saturated pairs kept, with a P-SAT / R-SAT exclusion sensitivity line;
  - held-out labels frozen.
- **Tracked descriptor copies:** `heldout_frozen/desc_heldout.json` and `walkthrough/desc_dev_frozen.json`. The
  scorer reads |s(4)| and edge_pos from them (image-only fields).
- **VALIDATION_PROTOCOL.md drafted** (status DRAFT). Scorer: `validation.py`.
  - The dev dry run reproduces the Step 3 numbers exactly.
  - `score` refuses until the protocol is APPROVED and quotes the current hashes.
- **[flag] Re-use.** HELDOUT_PROTOCOL marks the 15 as spent, and the frozen detector's held-out aggregates were seen
  before Step 3. This is a re-use validation (protocol §1). A fresh set from sample.json position 26 is the unbiased
  alternative.
- **[flag] Adopt-on-null for H35** (protocol §4b).
- **QUEUE 37 added:** a glossy evaluation set.

## 2026-11-11: validation protocol revised after owner review (still DRAFT)

- **§1:** a re-use validation on the 15, labelled as such.
  - The unbiased confirmation is a fresh random set from sample.json position 26 onward.
  - It is kept separate from the gloss-selected H35 set (QUEUE 37).
- **§4(a):** both adopted grades open test (b).
- **§4(b):** three printed labels replace the adopt-on-null flag.
  - Δ weight recall ≥ 0 holds by construction; the scorer checks per image that H35's mask contains candidate 1's.
  - The confusion upper bound ≤ +0.01 is the binding condition.
  - **[note]** Corner case under the literal rule: if pairs change, the bound holds and Δ weight recall = 0, the label
    is "not adopted (non-inferiority failed)". That case is conservative, and the label wording overstates it.
- **§9:** 60 held-out inputs pinned (image, raw ISD, step_raw, geom_v1_1 for each image) in
  `heldout_frozen/validation_inputs.json`.
  - The ISD maps go beyond the three requested input kinds, because the runner reads them.
  - The scorer reads `heldout_frozen/desc_heldout.json` and refuses if it differs from the outputs copy.
  - `score` re-hashes every pinned input before creating the output folder.
- **No-decision report added:** absolute recall and confusion_long (both forms); harm under zone / strict / weight,
  now and with the Laplacian restricted. The dev dry run reproduces Step 3.
- **§7 power** (dev only, 10 → 15 resampling): weight D(0.25) lower bound > 0 in 98.3% of draws; D(0.5) in 100%.
  Optimistic.
- **Check:** `validation.py score` refuses while the status is DRAFT. Nothing has run on the 15.

## 2026-11-11: H35 outcome labels follow the §4(b) rule (owner)

- **The rule passes** when the CI upper bound of Δ weight confusion_long is ≤ +0.01 and the point Δ weight recall is
  ≥ 0.
- **Labels:**
  - passes with Δ recall > 0 → "adopted (non-inferior; benefit observed)";
  - passes with Δ recall = 0 → "adopted (non-inferior; no measurable benefit)", and the report states the changed
    illumination pixels per image and the changed pairs;
  - confusion bound fails → "not adopted (non-inferiority failed)".
- This replaces the earlier no-pair-changes mapping and removes the corner case.
- **Dev dry run** reproduces the earlier figures. H35: benefit observed; 732 pixels changed on 8 images; 22 pairs
  changed, all on 084.
- **Scorer SHA-256** refreshed in protocol §9.

## 2026-11-11T20:39: validation result (re-use validation on the 15; VALIDATION_PROTOCOL.md, status USED)

- **Outcome under the pre-registered rule:**
  - **(a) candidate 1 vs step − material: not adopted.**
    - Weight D(0.25) +0.0038 [−0.0056, +0.0183] (LOO −0.0005 to +0.0063).
    - D(0.5) +0.0145 [−0.0014, +0.0411].
    - Centre form (secondary) D(0.25) +0.0059 [+0.0000, +0.0142].
  - **(b) gate closed** (not tested). Step − material stays the detector.
- **Run record:**
  - run log SHA-256 `050a141c2306b42b160b8de5d53ad95bb39b4201383bc0091c41c0ef59da5be0`;
  - protocol as run `303142380ffda27b…`;
  - tracked copies in `heldout_results/validation_2026-11-11/`.
  - No reruns, and no change to any frozen variant.
- **Interpretation (owner):**
  - **Candidate 1 is a real trade on the 15.** Δ weight recall −0.0068 [−0.0132, −0.0016]; Δ weight confusion_long
    −0.0426 [−0.0953, −0.0122]; both CIs exclude 0. Break-even λ ≈ 0.16.
  - **It was not demonstrated at λ 0.25.**
  - **C1 + H35 equals candidate 1 on every held-out metric.** No pair changed; 197 illumination pixels on 10 images
    differed, none of which changed any pair's scored fields.
- **Against the dev prediction:** dev D(0.25) was +0.0244 and the dev-resampled power was 98.3%. The held-out effect is
  about 1/6 of dev's, and the gain in confusion is much smaller (−0.043 vs −0.150).
- **Rule for future power estimates:** they must not resample the selection set unadjusted. The dev power estimate
  (98.3%) resampled the set that selected candidate 1 and treated its effect as true; the selection bias made it
  meaningless.
  - Future power uses an independent estimate (here: the held-out effect, about +0.004), or a selection-adjusted one
    (for example a shrunken effect, or a split that was not used for selection). The adjustment must be stated.

## 2026-11-11: after validation (exploratory analysis, downstream export, two protocol drafts)

- **Exploratory, post-validation attribution on the 15** (`walkthrough/post_validation/attribution.md`). It reuses the
  validation masks; no detector was re-run.
  - **H29 alone:** Δ weight recall 0.000, Δ conf_long −0.023 (all of it P-GATING: 6 pairs), post hoc D(0.25)
    +0.0058 [+0.0010, +0.0137].
  - **Soft 1/1 alone:** Δ recall −0.0068 (6 pairs: thin bands, 1 R-ADD, b), Δ conf_long −0.017, D(0.25) −0.0026.
  - **Interaction:** about 0.
  - **P-COLOURBLIND** (82 pairs) is untouched.
  - **[caution]** H29 alone was selected on the 15 after the fact. It can only be tested on new data.
- **Downstream export:** `export_weights.py`.
  - It exports w_illum and w_union for step − material, candidate 1 and C1 + H35. The soft-map width is a declared
    loss hyperparameter (`--soft-r0`, `--soft-sigma`, the same for every arm; omitted, each arm uses its frozen
    width). The width is recorded in meta.json and in every npz.
  - **[deviation, flagged]** The owner asked for this in candidates_v2.py. It is a wrapper instead, because
    candidates_v2.py is hashed in both frozen manifests: editing it would break the freeze and make `run` refuse.
  - The wrapper imports the frozen functions unchanged and runs the manifest check first.
  - Dev verification: default widths reproduce the frozen runner's illum and w_illum bit-identically on all 10 dev
    images and all 3 arms.
- **FRESH_PROTOCOL.md (draft).**
  - Power uses the held-out effect (D(0.25) +0.0038), not dev.
  - 80% power for the pooled D(0.25) needs about 200 fresh images (fresh-only about 220). D(0.5) needs about 30–40.
  - **[flag]** N_f; lean: don't test candidate 1 at λ 0.25 again, and move the λ question downstream.
  - **[flag]** H29 alone as a pre-registered secondary.
- **GLOSSY_PROTOCOL.md (draft).**
  - An image-only specular-highlight criterion (neutral highlights on chromatic surfaces; top 20% of the pool; dev
    check: 084 in the top 3).
  - Six arms (SM, SM + H35, C1, C1 + H35, and the ×1.5 bound variants of both H35 arms).
  - Rule per comparison: recall superiority plus confusion non-inferiority (+0.01), in a fixed sequence.
  - **[flags]** The criterion is a highlight proxy for an additive term; the test ordering; N_g = 20 with scenario
    power only.
- **QUEUE:** 37 drafted; 38 (fresh random set) added.

## 2026-11-11: post-validation review (owner): new phase

- **The 15 held-out images are development data from here on.**
  - Both test uses are spent (the 2026-11-09 scoring and the 2026-11-11 re-use validation).
  - They may be used in Study 1 onward, alongside dev v2. HELDOUT_PROTOCOL.md is updated.
  - Consequence: any future test on the fresh set is **fresh-only**, with no pooling with the 15.
- **The fresh set is reserved for one bundled test later.**
  - Primary: H29 + a colour-blind fix (if Study 1 produces one) vs step − material, fresh-only.
  - Pre-registered secondaries: H29 alone (candidate 1's detections at soft width 2/1) and the colour-blind fix alone.
  - Candidate 1 alone is **not** tested at λ 0.25 (about 200 images would be needed).
  - The soft-map width goes to the downstream loss study as a declared hyperparameter.
  - Power will come from the bundle's development effect, shrunk by half.
  - The owner may start blind annotation in draw order from position 26, in batches. The counted N is fixed in the
    protocol before any scoring. FRESH_PROTOCOL.md stays a draft, updated.
- **GLOSSY_PROTOCOL.md stays a draft.**
  - Fixed-sequence order: SM + H35, then C1 + H35, then the Study 2 variants.
  - 20 images.
  - Freeze only after Study 2 defines the variants. Selection and annotation do not depend on the variants.
- **Presentation summary:** the owner's summary is committed as `docs/failure_summary_2026-11-11.md`.
- **New phase (Part B).**
  - Targets: P-COLOURBLIND (precision) and R-ADD / glossy surfaces (recall).
  - Data: dev v2, the 15 and synthetic. Every table is reported for dev, for the 15, and pooled.
  - Frozen variants stay unchanged.

## 2026-11-11: Study 1b (photometric cues for P-COLOURBLIND; feasibility, no rule)

- **Scope.** Study 1 (pretrained models) is on hold: no downloads, no new environment, no licence work. Study 1b ran on
  dev v2 + the 15 with existing code and packages (`study1b_cues.py`; report `walkthrough/study1b/report.md`).
- **Population.** i vs P-COLOURBLIND (frozen classes), with and without WEAK, sat_touch excluded (as in the Step 3 cue
  study). **[flag]** That is the saturation definition used.
- **Results (pooled AUC):**
  - (a) neutral-vs-ISD position: p 0.73, z 0.76;
  - (b1) texture variance ratio 0.55; (b2) gradient χ² 0.50;
  - (c) no continuation 0.55 (continuation: 10% of i, 1% of colour-blind m);
  - H27 (q75) 0.61; H28 (automatic) 0.55;
  - logistic LOIO 0.66, below (a) alone.
- **Operating point** (halving colour-blind weight-rule harm, pooled):
  - logistic: recall cost 0.19;
  - (a) z alone: recall cost 0.041, but it removes 0.59 of the 15's colour-blind harm against 0.10 of dev's.
- **Choices (mine, flagged):**
  - logistic: scipy L-BFGS (no sklearn), L2 λ 0.01 on standardised features, median imputation;
  - H28 uses the automatic s75 instead of the oracle;
  - (c) crossing: transverse ≥ 30°, within 1.5 px of a frozen material edge, BFS radius 200 px.

## 2026-11-11: Study 1c (development data; descriptive; `walkthrough/study1c/report.md`)

- **Calibration** (s_cal from contours with continuation, or with z ≤ −2 and |dpar| ≥ 2): median ratio to the oracle
  0.95 (s75: 0.88), range 0.34–2.04; 2 images have none. H27 / H28 with s_cal: pooled AUC 0.60 / 0.57, not carried.
- **Extended continuation** (frozen material-edge or strong raw-edge crossings): i 12% (from 10%), colour-blind m 2%,
  b 8%.
- **Texture on bands:** b1, b2 and b1c are dropped (< 0.6). b2c is 0.606 [0.43, 0.71], inverted on dev.
  **[flag]** Lean: drop it too.
- **Structured rule:** contour-level z, veto by continuation (M or R), sigmoid gate, (t, w) by LOIO; (1.5, 2) on 23 of
  25 folds, with w at the grid edge **[flag]**.
  - H29 + rule vs SM, pooled: D(0.25) +0.024 [−0.020, +0.058]; D(0.5) +0.083 [+0.019, +0.136].
  - Vs H29-only: D(0.25) +0.014 [−0.033, +0.051].
  - It removes 0.33 of the colour-blind weight-rule harm (dev 0.07, the 15 0.38).
  - The effects are concentrated: recall cost in visaria_keval_076 and amir_adnan_096; gains in baskar_akilan_047 and
    acharya_mrudula_039.
  - The H27 variant hurts and is dropped.
- **Choices (mine, flagged):**
  - the rule acts per detected contour (component), with m applied through the nearest detection;
  - contour z uses 1.4826 MAD / sqrt(n) per channel plus the 1.8° ISD error;
  - a type R crossing needs log-luma contrast ≥ ln 1.25 and a gradient-direction difference ≥ 30°;
  - the rule metrics use all pairs (no saturation exclusion), as the validation metric does.

## 2026-11-12: Study 1d (development data; descriptive; `walkthrough/study1d/`)

- **Owner (Study 1c review):** all texture statistics are dropped (b2c included), and H27 / H28 are dropped from the
  rule.
- **(a) Per-image calibration** from extended-continuation contours, empirical quantiles:
  - σ_ISD (68th percentile, own noise removed, floor 0.3°) ranges 0.8–7.0° (pooled 3.0°);
  - bias: shadows sit +1.5° toward neutral (pooled median);
  - 5 images use the pooled fallback (< 3 contours).
- **(b) Variants:**
  - V1 (constant 1.8°): D(0.25) vs SM +0.025 [−0.019, +0.058].
  - **V2 (per-image σ_ISD): D(0.25) vs SM +0.026 [+0.0002, +0.049], D(0.5) +0.085.** It is the best variant.
  - V3 (bias-corrected ISD): the effect vanishes (LOIO turns the rule nearly off). The bias is treated as part of the
    physics.
  - V4 not run (its pre-declared gate was not met).
  - **[flag]** V2's strongest-bin recall cost is 0.049. A guard on V2 would be a new variant.
- **(c) Cases:**
  - The recall losses (visaria_keval_076, amir_adnan_096) come from a large shadow-direction spread or an ISD close to
    neutral, not from a local map error. V2 recovers most (16 → 6 pairs; 4 → 0).
  - The gains (baskar_akilan_047, acharya_mrudula_039) are mainly P-COLOURBLIND and P-SEAM. About 1 in 6 carry label
    flags.
- **Choices (mine, flagged):**
  - median as the bias estimate (the request said "mean offset"; the median is the robust version);
  - 68th percentile as the spread;
  - noise removed by subtracting the median own-direction variance;
  - floor 0.3°;
  - the pooled fallback uses the median of the image biases.
- **Fresh-set power** (`walkthrough/study1d/power.md`): H29 + V2 vs SM, development effect halved (D(0.25) +0.013,
  D(0.5) +0.042).
  - 80% power: about 50 fresh images for D(0.25) (0.75 at 45, 0.88 at 60); 15 for D(0.5) (0.94).
  - Optimistic: the effect is concentrated in a few images.

## 2026-11-12: Study 1d review (owner); V2g; Study 1e; z AUC; light-density power; Study 2 design

- **Accepted (owner):** the five estimation choices of Study 1d.
- **V2g (declared):** V2 + guard (no down-weighting at contour |dpar| ≥ 4).
  - D(0.25) lower bound vs SM falls from +0.0002 to −0.0108; colour-blind harm removed falls from 0.41 to 0.12.
  - Both conditions fail, so **V2 stays**. Bundle: H29 + V2.
- **Study 1e, per-image tolerance** (`walkthrough/study1e/report.md`): alpha = clip(tan(k σ_ISD), 0.04, 0.09),
  calibrated once from the frozen detector.
  - **Loosen-only:** helps only 084 (+0.165 weight recall on step − material, 19 R-ADD).
  - **Tighten-only:** trims confusions (k 1: D(0.25) +0.010, D(0.5) +0.027 ✓).
  - **On top of H29 + V2:** increment +0.008 pooled, +0.001 without 084.
  - **Lean:** not in the colour-blind bundle. Use loosen-only as a comparison arm for H35 in Study 2.
  - **[flag]** spread_img = σ_ISD (noise removed); (t, w) on H29_α reuse H29 + V2's per-image choice; the
    continuation veto uses the frozen material edges.
  - **Bug found and fixed before reporting:** images left at alpha 0.06 copied all base cells and overwrote other
    images. Only the reported (fixed) version stands.
- **Study 1b's z with per-image σ_ISD** (pair level): pooled AUC 0.725 vs 0.761 with the constant (`z_auc.md`).
  **[flag]** The noise-only variance is approximated by subtracting the in-plane half of the 1.8° Monte Carlo term.
- **Light-density power** (10 i + 10 m per image, H29 + V2 vs SM, effect halved):
  - D(0.25): 0.42 / 0.47 / 0.53 at N 40 / 50 / 60, against 0.72 / 0.80 / 0.86 at full density;
  - D(0.5): ≥ 0.96 at all three.
- **Study 2 design** (`walkthrough/study2/DESIGN.md`, not run):
  - **gloss evidence:** H35 releases only in images with an own-calibration bias ≥ 3.0° **[flag]**;
  - **acceptance tolerance:** |θ1(S) − bias| ≤ the image's empirical 95th percentile **[flag]**;
  - **comparison arm:** loosen-only tolerance.

## 2026-11-12: Study 1e review (owner); design power; glossy calibration; bundle freeze draft

- **Owner decisions:**
  - bundle = H29 + V2; V2g rejected; the per-image tolerance stays out of the bundle; loosen-only alpha is a Study 2
    comparison arm;
  - fresh test: λ 0.25 primary, λ 0.5 robustness;
  - H35 acceptance tolerance: 2 × the image's 68th-percentile scatter;
  - the three other recorded choices are accepted.
- **Design power** (H29 + V2 vs SM, effect halved; `walkthrough/study1e/power_designs.md`, `_ext.md`):
  - within N 40–60, only full density at N = 60 reaches P(D(0.25)) ≥ 0.8 (0.86; about 4,700 pairs);
  - extension: 20 i + 20 m at N = 80 gives 0.83 with about 3,200 pairs **[flag: per-pair vs per-image cost]**;
  - the subsampled designs at N ≤ 60: 0.52–0.72.
  - **[note]** The power used the out-of-fold (LOIO) development cells. The freeze uses one global (t, w).
- **Glossy dev calibration** (`walkthrough/study2/gate.md`):
  - the frozen detector ran on the 40 images (local ViT ISD maps; outputs in `outputs/glossy_dev/`; numbers only, no
    overlays); 33 calibrate;
  - bias medians: A +2.09°, B +3.11°, C/D +1.82°, development +1.47°; share ≥ 3°: 0.39 / 0.60 / 0.40 / 0.10;
  - proposed soft gate: midpoint +3.07°, s 0.44° (from the 75th percentiles) **[flag: C/D behave like A]**.
- **Bundle freeze DRAFT** (`frozen_drafts/bundle_h29_v2/`: params.json, MANIFEST.draft.json, README; runner
  `bundle_v2.py`):
  - global (t, w) = (1, 6) fitted on the 25 development images **[flag: w at the grid edge]**;
  - verification: 0 pair mismatches vs the Study 1d evaluation (bundle, H29, baseline), 0 calibration mismatches;
  - the V2-alone arm has no Study 1d reference to verify against: same code path, step − material mask;
  - **not frozen:** `freeze` refuses without the owner's approval.
- **FRESH_PROTOCOL.md updated (DRAFT):** bundle and secondaries defined; design table; chosen full density, N = 60.
  **[flag]** The 20 i + 20 m, N = 80 alternative.

## 2026-11-12: bundle review (owner); gate grid widened; code copies; fresh design fixed (drafts)

- **Fresh design (owner):** 20 i + 20 m per image, N = 80.
  - Counted set: the first 80 eligible images in draw order from position 26, excluding the 40 glossy dev images and
    positions 17–25. Today positions 26–109, with 4 glossy images skipped.
- **Gate search widened once (owner):** sigmoid w ∈ {1, 2, 3, 4, 6, 8, 12} and a linear form, w′ ∈ {2, 4, 6, 8, 12, 16}
  (my grid, flagged), by LOIO.
  - Choice: sigmoid (t 1, w 6) on 22 of 25 folds, not at the edge, so the sigmoid is frozen.
  - In-sample (fixed setting) vs SM: D(0.25) +0.036 [+0.003, +0.064], D(0.5) +0.108.
  - Out-of-fold: D(0.25) +0.014 [−0.010, +0.039], D(0.5) +0.061 [+0.023, +0.102].
  - The out-of-fold drop comes from the folds holding out acharya_mrudula_039 and baskar_akilan_047, which carry the
    gain.
- **Power recomputed with the widened out-of-fold cells** (20 i + 20 m, halved): 0.55 at N 80, 0.70 at 120, 0.84 at
  160. **[flag, owner]** The N = 80 choice was made on 0.83, the Study 1d cells.
- **Global (t, w) vs per-image tuning:** the owner accepted the difference; it is noted in FRESH_PROTOCOL.md.
- **Gloss gate not declared for H35 (owner):** the bias is not gloss-specific. It is kept as a descriptive Study 2 arm.
- **Freeze dependencies (owner):**
  - the Study 1b–1e scripts are copied unchanged to `frozen_drafts/bundle_h29_v2/code/` and hashed there; the runner
    imports the copies;
  - walkthrough.py is recorded as import-only, not enforced **[flag]**;
  - the development commands (fit / verify / power) point the copies' descriptor paths at the real files;
  - re-verified: copies vs originals, 0 differing arrays over 25 images × 4 arms; runner vs the Study 1d evaluation,
    0 pair mismatches.
- **Nothing is frozen;** the owner approves the freeze and the protocol separately.

## 2026-11-12: power correction, walkthrough copy, per-image D, export arms (owner review of the bundle round)

- **[correction] Every earlier "halved" power figure was unshrunk.**
  - Affected: Study 1d power.md; Study 1e power_density.md, power_designs.md, power_designs_ext.md; the FRESH_PROTOCOL
    §5 table; the bundle power of the last round.
  - Cause: scaling each pair's arm − reference difference by 0.5 scales D and every bootstrap replicate alike, so the
    sign of the lower bound (the power) does not change.
  - Fix (bundle_v2.py power): shrink by shifting the bootstrap distribution of D, variability kept. Correction notes
    were added to those files.
  - The scripts study1d.py / study1e.py keep the old power code (they are hashed copies in the draft; the runner does
    not use their power functions).
- **Power (information only; 20 i + 20 m):**
  - LOIO effect unhalved (D(0.25) +0.014): 0.55 / 0.70 / 0.84 at N 80 / 120 / 160 (3,206 / 4,807 / 6,412 pairs);
  - in-sample effect halved (+0.018): 0.30 / 0.42 / 0.52;
  - D(0.5): ≥ 0.81 everywhere.
  - The in-sample-halved case is lower despite its larger target, because the shift keeps the in-sample cells' larger
    image-to-image variability.
- **FRESH_PROTOCOL.md held, except for two owner-requested additions:**
  - per-image contributions to D among the secondaries;
  - the power correction note in §5.
- **walkthrough.py:** copied unchanged into `frozen_drafts/bundle_h29_v2/code/`; its hash is now enforced (no
  import-only entries left). Re-verified: copies vs originals bit-identical; 0 pair mismatches vs Study 1d.
- **Linear-form grid accepted (owner).**
- **export_weights.py arms `h29` and `bundle`:**
  - they read the frozen-draft code copies (bundle_v2 imported first), and the soft width is still the declared loss
    hyperparameter (the gate multiplies the soft map at any width);
  - `verify-bundle`: 25 images × 2 arms, illum / w_illum / w_union identical to the bundle runner;
  - the original `verify` (3 arms) still passes.

## 2026-11-12T19:59: bundle_h29_v2 FROZEN (owner approval of the draft as drafted)

- **Frozen:** `frozen/bundle_h29_v2/` (params.json, code/ with the unchanged copies of study1b_cues / study1c /
  study1d / study1e / walkthrough, MANIFEST.json SHA-256
  `1b51fb0a7bebc5a1b47a558ed070ef78c8b72a5d909ec9affa587ab9f156f1dc`, README); read-only.
  - Runner: `bundle_v2.py run`, which refuses if any file changed.
  - Export: `export_weights.py` arms `h29` / `bundle`.
- **Gate:** sigmoid, t = 1, w = 6 (global), continuation veto (M or R), per-image σ_ISD (pooled fallback), soft width
  2 / 1 as the detector default; the width is a declared loss hyperparameter downstream.
- **Verification:**
  - pre-freeze: copies vs originals bit-identical; 0 pair mismatches vs the Study 1d evaluation;
  - post-freeze (frozen code copies): the same, OK.
- **Study 1 development results** (dev v2 + the 15, 25 images; weight form; vs frozen step − material):

| estimate | Δrecall | Δconf_long | D(0.25) [95% CI] | D(0.5) [95% CI] |
|---|---|---|---|---|
| in sample (fixed t 1, w 6) | −0.036 | −0.287 | +0.036 [+0.003, +0.064] | +0.108 [+0.049, +0.162] |
| leave-one-image-out | −0.032 | −0.187 | +0.014 [−0.010, +0.039] | +0.061 [+0.023, +0.102] |

  - Versus H29-only: in sample +0.026 [−0.010, +0.057]; LOIO +0.004 [−0.020, +0.029].
  - The effect is concentrated in a few scenes. Recall losses: visaria_keval_076, amir_adnan_096 (largely fixed by the
    per-image σ). Gains: baskar_akilan_047, acharya_mrudula_039.
- **Status: PARKED.**
  - FRESH_PROTOCOL.md is ON HOLD until a downstream loss pilot. At λ 0.25 it would need about 160 images (6,400 pairs)
    for 0.84 power at the LOIO effect, and it does not reach 0.8 under the in-sample-halved scenario.
  - No further tuning on the 25 development images (owner).
- **Accepted (owner):** the enforced walkthrough.py copy, the per-image D contributions (fresh secondaries), and the
  export arms `h29` / `bundle`.

## 2026-11-12: power audit (owner: scale-vs-shift); FRESH ON HOLD; GLOSSY order; Study 2 (no-annotation parts)

- **Power audit, every power computation in the repo:**
  - **Affected:** study1d.py `power`, study1e.py `power` and `power-designs`, and their reports (study1d/power.md,
    study1e/power_density.md, power_designs.md, power_designs_ext.md), plus the FRESH_PROTOCOL §5 design table.
    - All are corrected (shrinkage by shift), recomputed and annotated.
    - Corrected: H29 + V2 vs SM with the effect halved (D(0.25) +0.013) reaches 0.8 at λ 0.25 only at N 240 (full
      density); no annotation design does at N ≤ 120. For λ 0.5: about 45 images at full density.
  - **Unaffected (no shrinkage):** prereg_diag.py (HELDOUT_PROTOCOL power), validation.py power (VALIDATION_PROTOCOL
    §7), post_validation.py fresh-power (the FRESH §7 candidate-1 archive), bundle_v2.py power (fixed last round).
    GLOSSY_PROTOCOL §6 scenario power has not been computed; it is a mixture scenario, annotated.
  - The frozen code copies of study1d / study1e keep the old power functions. The runner does not use them.
- **FRESH_PROTOCOL.md: ON HOLD** (owner), with the reason recorded at its head; reopen only after a downstream loss
  pilot; λ 0.25 stays primary.
- **GLOSSY_PROTOCOL.md (draft):**
  - test order: SM + H35, then bundle + H35 (replacing C1 + H35), then the Study 2 variants;
  - the 40 glossy dev images are excluded from its test set.
- **Gloss prevalence (item 5): the specular-highlight criterion FAILS its calibration check.**
  - 084 has G = 0 (rank 172 / 503); 075 and 076 are flagged; 10 / 40 glossy images are flagged.
  - **[flag, owner]** A criterion revision is needed before selection.
- **Study 2 synthetic** (`walkthrough/study2/synthetic.md`):
  - **Variants:** none beats frozen H35's recall-for-risk trade. (a) has the highest risk (+0.086 on glossy
    lightness-only); (b) has the best neutral-glossy gain (+0.012) at +0.041 risk; (c) no gain; bias-gated is nearly
    inert; the 2 × q68 tolerance barely binds.
  - **H35 × V2:**
    - the bundle cuts the synthetic lightness-only illumination rate 0.785 → 0.181;
    - **[flag]** but it costs about 0.11 synthetic shadow recall, on the v2 base too: probably benchmark v2's 0–4° ISD
      error;
    - 084: bundle + H35 R-ADD 7 → 13 relaxed; the S-corrected z gives +0.007 recall; no new m relaxation.
  - **[choice]** the variant definitions are recorded in the `study2.py` docstring (5th-percentile bound, β grid,
    orientation bins, 30% / 10° plausibility).

## 2026-11-12: review decisions (owner); bundle × ISD error; glossy screen; glossy subset annotation setup

- **Gloss criterion:** the automatic score is dropped. GLOSSY_PROTOCOL §2 is now a **pre-registered manual screen**.
  - The screen runs in draw order from position 200 (after the fresh set's maximum range, counted image 160 =
    position 199). 267 screenable images.
  - Inclusion: a cast-shadow edge ≥ 50 px on a non-metal glossy surface. Yes / no plus a one-line reason for every
    image. Test set = the first 20 yes.
  - Page: `glossy_screen.py build` → `outputs/glossy_screen/screen.html` (key `glossy_screen_v1`, tonemapped
    previews only).
- **Bundle × ISD error** (`walkthrough/study2/isd_error.md`): the bundle's synthetic recall cost does **not** vanish
  at δ = 0 (−0.105 on the zero-error twins, −0.119 on the base set).
  - At δ ≥ 2° it concentrates toward neutral: −0.201 vs −0.091 away.
  - **[hypothesis]** Penumbra physics: partial steps across a soft penumbra point closer to neutral than the full ISD
    step.
- **Glossy-test arm declared:** "bundle + H35 with z computed on the S-corrected step" (no further tuning).
  - It will be frozen as `frozen/bundle_h35/` together with step − material + H35 (frozen H35 settings), **on owner
    approval** (not yet).
- **Study 2 closed:**
  - variants (a), (b), (c), the bias gate and the 2 × q68 acceptance tolerance are closed; frozen H35 stays;
  - the 084 bound question moves to the real glossy subset (development data).
- **Glossy dev subset annotation (12 images; development data).**
  - Tool: the held-out annotator (`annotate_pairs.py`) with two opt-in build options, `--session` (own storage
    key and cross-session load guard) and `--glossy-tag` (per-pair G toggle; export column `glossy`).
  - Session root: `outputs/glossy_dev_annot/` (manifest, ISD copies, tool). Exports go to
    `glossy_dev/annotation/`.
  - Helper: `glossy_annot.py` (prepare / selftest / check / export).
  - Draft guide addendum: `GLOSSY_ANNOTATION.md`.
  - Self-tests pass: the tool's own self-test on the session build and on a portrait-first build (768×1365 /
    768×1020); JS-vs-Python patch-statistics parity; the pixel-data sidecar decodes exactly for all 12 images (incl.
    768×1365, 768×1020, 1023×768); a default build regression (82 checks, no session / no G behaves as before).
  - **[flag] annotate_pairs.py no longer matches frozen/SCORER_v4.json**
    (`84684960…` → `2078d9facc5c275a…`).
    - The changes are opt-in, and the default behaviour is unchanged (regression self-test).
    - But `heldout.py freeze / score` would refuse without --allow-modified, and any future test set (fresh,
      glossy) that names SCORER_v4 must name a new scorer manifest (SCORER_v5) instead.
    - The v4 version is kept as a copy in the scratchpad and in git history (bed0b5a).
  - **[flag]** The frozen detector was run on these 12 images for the Study 2 calibration (numbers only, never
    shown). The labels are not detector-blind in the held-out sense; this is development data.
  - **[flag]** The sky rule needs geom_v1_1 sky masks for the 12 images; none have been computed yet (needed before
    any scoring).

## 2026-11-12: annotator split (owner); detector-blind status; metal / glass rule

- **annotate_pairs.py restored to its frozen SCORER_v4 content** (SHA-256 `84684960…`).
  - heldout.py's scorer check reports no modified files; its own self-test passes (80 checks).
- **The glossy-session features** (separate storage key, session refusal, G toggle, glossy export column) live in a
  copy, **annotate_pairs_v5.py**.
  - The glossy tool is built from v5 (`glossy_annot.py` uses v5).
  - Self-tests pass: session and portrait builds; patch-statistics parity; pixel-data sidecar exact for all 12
    images.
  - **Future test sets will name a SCORER_v5 manifest covering annotate_pairs_v5.py.**
- **The 12-image glossy subset is not detector-blind in the held-out sense.** The frozen detector was run on these
  images for the Study 2 calibration; the numbers were never shown to the owner. **The owner accepts this for
  development data.**
- **Guide rule approved (owner):** no patches on bare metal, chrome or glass in the glossy subset
  (GLOSSY_ANNOTATION.md §4).

## 2026-11-12: bundle recall cost at δ = 0 — mechanism (`walkthrough/study2/d0_mechanism.md`)

- **(a) make_benchmark.py** injects shadows by linear-light mixing: k = (L_A + γ L_D) / (L_A + L_D) per channel; the
  penumbra follows a curved log path. It is not a log-linear ramp.
- **(b) The cost is V2's:** V2 alone −0.096, bundle −0.105, H29 alone −0.011.
- **(c) By width:** synthetic −0.03 (w < 6) → −0.17 (w 10–16); real i pairs (widths mostly 2–8 px) about −0.03 flat.
- **(d) Merging:** 93 % of the V2-lost weight is on injected-only contours.
- **Mechanism (not curvature):**
  - wide penumbras fragment the detection into short contours (median 8–16 px);
  - none of them gets the continuation veto;
  - the shallow frozen sigmoid (t 1, w 6) gives m ≈ 0.5–0.65 even near the ISD (median z −0.3), so relaxation is
    removed (m < 0.526) or the relaxed band shrinks from 3.1 to 2.3 px.
- **[flag]** V2 on non-vetoed contours acts largely as a blanket ~0.55 down-weighting. A z-free control gate on the
  development images would show how much of V2's development gain is z discrimination. Not run.
- **frozen/bundle_h35/ not frozen** (owner: not until this is understood).

## 2026-11-12: d0 mechanism reviewed (owner); bundle interpretation open

- **The frozen V2 gate (sigmoid, t = 1, w = 6)** gives m from about 0.42 to 0.66 over z in [−3, 3] (m(3) = 0.42,
  m(−3) = 0.66). On non-vetoed contours it therefore acts largely as a blanket halving of relaxation.
- **bundle_h29_v2 stays frozen, but its interpretation is open** until the z-free control gate is run.
- **bundle_h35 stays unfrozen.**
- **Glossy guide edits applied** (GLOSSY_ANNOTATION.md):
  - metal / chrome / glass excluded for all pair types (painted metal allowed);
  - A on the glossy side for one-sided m pairs (b: A lit);
  - A–B close on one smooth surface part;
  - ≥ 5 G m pairs per image where available;
  - thin-band i pairs only if the shadow patch fits inside;
  - post-freeze changes only through the G26 overlay.
- **QC:** reports G i / G m / G b per image. The < 8 G i and < 5 G m marks are **soft warnings**: printed, never in the
  hard list, and they do not block a freeze.

## 2026-11-12: Study 1f — frozen V2 gate vs a z-free control (`walkthrough/study1f/report.md`)

- **Control:** m = 0.563 (V2's pooled median m over 868 non-vetoed, zone-relevant H29 contours), ignoring z; same veto;
  with H29.
- **Weight form vs step − material, pooled:**
  - bundle D(0.25) +0.036 [+0.003, +0.064], colour-blind harm removed 0.50;
  - control +0.013 [+0.004, +0.023], colour-blind harm removed 0.00;
  - steep V2 (t 1, w 1) +0.019 [+0.008, +0.032], colour-blind harm removed 0.20.
- **Continuous metric (mean edge-zone relaxation retained vs step − material), i+b / colour-blind m:**
  - bundle 0.64 / 0.55 (ratio 0.86);
  - control 0.63 / 0.58 (ratio 0.93);
  - steep 0.86 / 0.68 (ratio 0.78).
- **Reading:**
  - The bundle's thresholded gain is real z discrimination, but it acts as a soft threshold near z ≈ 0.6 (m crossing
    0.526).
  - Continuously it is close to a blanket one-third cut of relaxation on shadows as well. The bundle's interpretation
    stays open; bundle_h35 stays unfrozen.
- **Rule (owner):** the continuous metric is a secondary in every future comparison table. Per group (i+b,
  P-COLOURBLIND m, other m): |s|-weighted mean of (1 − w_illum) over the edge zone, and the ratio retained (arm /
  step − material).

## 2026-11-12: frozen bundle relabelled; metric rule; confident gate; H29 power (owner; `walkthrough/study1f/`)

- **bundle_h29_v2 = "mostly blanket weakening"** (owner).
  - Under the continuous metric the frozen bundle retains 0.64 of i+b relaxation. It is barely more selective than a
    constant gate: colour-blind ÷ i+b retained 0.86, against 0.93 for the control.
  - Its pass/fail advantage comes from weights straddling the 0.5 threshold.
  - It stays frozen as a record (files unchanged; `frozen/` is read-only). **It is not the colour-blind fix and not a
    downstream arm.**
- **Metric rule** (owner):
  - For any arm that rescales weights (gates, soft-map width, relaxation strength) the **continuous metric is
    primary**. Pass/fail stays primary for mask changes (for example H29).
  - Continuous D(λ) = Δ(mean relaxation on i+b) − λ·Δ(mean relaxation on m pairs on contours ≥ 16 px).
    - It is |s|-weighted, with an image bootstrap (2000 draws, seed 0).
    - The m side counts only relaxation at zone pixels whose nearest detection is on a contour ≥ 16 px.
    - Break-even λ = Δ_ib / Δ_m,long.
  - Pooled break-even λ vs step − material (continuous / pass/fail): H29 0.04 / 0.05, bundle 1.47 / 0.12, control
    1.62 / 0.07, steep 0.70 / 0.11.
  - All three gates have a negative continuous D(0.25) and D(0.5).
- **Confident gate** (declared by the owner, unfitted; evaluated post hoc on the 25 images):
  - Rule: H29 with m = 0 on non-vetoed contours ≥ 16 px with z ≥ 2, m = 1 elsewhere. It selects 15 of 868 contours.
  - Vs step − material, pooled: continuous D(0.25) +0.013 [+0.007, +0.019]; pass/fail +0.015 [+0.009, +0.022].
  - Vs H29 alone: +0.003 [+0.001, +0.007] continuous, with zero added recall cost in every |dpar| bin.
  - Colour-blind harm removed: **0.02**. The harming contours mostly have z < 2 (median 0.21).
  - So it trims other-m confusion, not the colour-blind failure. No parameter search was done.
- **H29 alone fresh-set power** (shift method; 20 i + 20 m per image; `power_h29.md`), P(D(0.25) lower bound > 0):
  - With the 25-image effect and spread, as requested:
    - pass/fail 0.78 / 0.97 / 1.00 / 1.00 at N = 20 / 40 / 60 / 80;
    - continuous 0.90 / 0.99 / 1.00 / 1.00.
  - **[flag, lean: plan on these]** With the spread shifted to the 15-image effect (the dev 10 are H29's selection
    set):
    - pass/fail 0.21 / 0.39 / 0.56 / 0.68;
    - continuous 0.33 / 0.62 / 0.81 / 0.90.
- **bundle_h35 stays unfrozen** (owner).
- **[flag, open] GLOSSY_PROTOCOL.md** (draft) still lists "bundle + H35 vs bundle" as a test.
  - Given the relabelling, my lean is to replace it with H29 + H35 vs H29 (a mask change, so pass/fail is primary).
  - Not changed; the owner decides.

## 2026-11-13: glossy test arm, H29 power planning, Study 1 model track (owner; `walkthrough/study1g/`, `walkthrough/study1h/`)

- **GLOSSY_PROTOCOL.md (draft):** "bundle + H35 vs bundle" is replaced by **H29 + H35 vs H29**. Pass/fail is primary,
  since both tests are mask changes, and the continuous D(λ) is secondary. H29 runs with the frozen soft map 2 / 1 and
  no gate. `frozen/bundle_h35/` would hold SM + H35 and H29 + H35.
- **H29 power:** plan on the rows shifted to the 15-image effect (`walkthrough/study1f/power_h29.md`). The 25-image
  rows resample dev v2, H29's selection set, and overstate power. No fresh-set work now.
- **Model track: downloads (scoped exception, owner).**
  - Covered: Mask2Former Swin-L Mapillary Vistas semantic (official model-zoo `.pkl` with detectron2), SILT PVT v2-B5
    SBU, and Materialistic.
  - Official sources only. SHA-256s are in `models/DOWNLOADS.md`. Weights are never committed.
  - SDDNet: code cloned, weights not needed.
  - DINO: code only (Apache-2.0); its weights come from the Materialistic checkpoint.
  - gdown was added to the models environment only, for the Google Drive links.
- **Model track: environment.** `illumination_edge/models/` is a separate uv project, Python 3.12, pinned, with a
  committed `uv.lock` (un-ignored locally). detectron2 is pinned to commit 247691a and built without CUDA ops (no nvcc;
  pure-PyTorch deformable attention). `../log_chromaticity` is untouched.
- **Model track: licences (`models/LICENCES.md`).**
  - Mask2Former MIT; detectron2 and DINO Apache-2.0; Mapillary Vistas training data CC BY-NC-SA.
  - **SILT, SDDNet and Materialistic have no licence file.** The owner accepted them for internal feasibility only,
    with no redistribution and no use beyond feasibility without the authors' permission.
- **Model track: tone mapping.** One fixed rule (`models/README.md`): P99.5 exposure, clip, sRGB OETF, uint8. The
  camera-like variant (median luminance → 0.18, ACES filmic roll-off, sRGB) was declared once, not tuned, for the two
  retests.
- **Study 1h, feasibility (no rule), pooled AUC i vs P-COLOURBLIND m.** Study 1b's z is 0.761 for reference. Δ is the
  gain when added to z.

  | cue | AUC | fires on i pairs | Δ AUC added to z |
  |---|---|---|---|
  | SILT distance to shadow boundary | 0.730 | 44 % (no boundary within 3 px) | +0.047 [−0.044, +0.184] |
  | Materialistic, round 1 | 0.673 | 7 % | +0.025 [−0.091, +0.137] |
  | Materialistic, native retest | 0.640 / 0.641 (standard / camera tone map) | 3–4 % | +0.05 [−0.03, +0.13] |
  | Mask2Former class change | 0.596 | 3 % | +0.047 [−0.017, +0.151] |
  | Mask2Former road marking | 0.552 | 0.1 % | +0.037 [−0.008, +0.119] |

  - **No cue beats z alone. No pairwise combination with z is shown to help (every CI includes 0).**
- **Class-pair breakdown:** 0.81 of the |s|-weighted colour-blind harm is on same-class pairs (Building / Building
  alone 0.66). Lane marking / road is 0.09 and curb / road 0.01.
- **SILT dropped (owner rule).** The median shadow fraction per image is 0.47 under the standard tone map and 0.41
  under the camera-like one, both > 25 %.
  - **[flag]** "A typical sunny scene" was read as the median of the 25 images; there are no shadow labels.
- **Materialistic checkpoint valid.** A strict load gives 0 missing and 0 unexpected keys, and all 150 DINO keys come
  from the checkpoint. The round-1 result stands. The retest lowers firing on i pairs but does not raise the AUC.
  Positive controls: chromatic m 40–42 %, b 27–32 %.
- **Side check (`walkthrough/study1g/report.md`): full-resolution ViT ISD vs resize-to-512, detections held fixed.**
  - Maps differ by a median of 0.07–0.98° per image.
  - Per-image σ_ISD: median 2.62° vs 2.48°.
  - z AUC paired Δ (full − 512): −0.002 [−0.027, +0.014].
  - **Keep the resize-to-512 maps.**
- **Process note:** the side check's forked process pool deadlocked at start-up and was restarted with spawned
  workers. A Materialistic run with all 18 queries at once spilled past 16 GB; it was rerun with chunks of 6 and
  per-image resume.

## 2026-11-13: Study 3, first-principles characterisation of precision failures (set-up; development data; no detector change)

- **Arms** (frozen step − material; "confused" = desc failure "precision"; harmful = weight-rule harm, latent = confused but
  covered by geometry):
  - **A:** no chroma evidence (pair D < 2), 198 pairs (dev 41, the 15 157).
  - **B:** evidence present (D ≥ 4), 222 pairs (dev 129, the 15 93).
  - **[flag]** The 45 confused pairs with weak evidence (2 ≤ D < 4) are in neither arm unless they are anchors.
- **Anchors** (21, identified from the Mapillary classes and descriptors, checked by eye on crops):
  - 076 Road / Lane Marking pairs (white paint / asphalt);
  - 076 Junction Box pairs (signal-box frame);
  - 080 1794167608397 (grass);
  - 080 Wall / Wall lightness-like pairs (tiled wall).
  - 8 of the 21 are not confused; they are included as anchors only.
- **Controls:** 420 i pairs from the same image and |dpar| bin, without replacement (seed 0).
  - **[flag]** 245 had to fall back to the nearest |dpar| on the same image, because the bin was used up (many cases
    per image on the 15). 8 cases are unmatched.
- **Review package:** `outputs/precision_char/review/`.
  - Two pages, dev (discovery) and the 15 (confirmation), each with its own storage key, shuffled and unlabelled; the
    key is in `key.json`.
  - **[flag, lean: keep]** The label-check list adds "cast shadow", so controls can be labelled. The yes / no items add
    "unsure".
  - The harm status is worded neutrally for every item ("step − material relaxes the edge; geometry covers it").
  - The shown pair D can hint at the arm. It was kept because it was requested.
- **Item 4 link:** a pair takes the step − material contour at its located edge (≤ 3 px). Otherwise it takes the one
  on its A–B segment nearest the edge. This was needed for P-PATCH / P-OFFSET confusions away from the boundary.

## 2026-11-13: Study 3, round 2 (owner changes) and the arm-B what-if (`walkthrough/precision_char/`)

- **Key v2** (`precision_char.py update`; v1 kept as `key_v1.json`).
  - **All 848 review ids keep their pairs**, so answers already saved in the pages' storage stay attached to the same
    items.
  - 44 weak-evidence pairs (2 ≤ pair D < 4) join arm A, flagged WEAK (the 45th is an anchor). 38 new controls were
    added; 14 cases are unmatched in total.
  - New items get new ids and are inserted at seeded random positions in the page order. **[flag]** Their id numbers
    (above 348 / 500) show that they were added later, but not their arm.
- **Anchors** (21) have arm "anchor" and are excluded from every count and share. They are listed with crops in
  `outputs/precision_char/anchors/anchors.html` and `walkthrough/precision_char/anchors.md` for the owner's
  confirmation.
- **Harm status** is no longer shown in the pages. It is in `precision_char.py merge` (exports + key + harm status →
  `review_merged.csv`).
- **The 15, 40 % subset page:** `review_15_subset40.html` (220 items, stratified by arm, seed 0). It has its own storage
  key (`precision_review_v1__15_subset40`) and the same item ids as the full page.
- **Arm B tables in three versions.** Share of "subtraction offset > 2 px", pooled:
  - (a) all: 0.56;
  - (b) without on-segment linkages: 0.39;
  - (c) without P-PATCH / P-REMOTE: 0.50.
  - The share changes, mainly because 76 of the 128 offset cases are linked away from the boundary.
- **Arm-B what-if (item 6; mask changes, pass/fail primary; thresholds declared: evidence ≥ 4, parallel ≤ 4 px and
  < 20°).**
  - (i) contour evidence veto, (ii) proximity + evidence, (iii) H35 then (ii). Each was run alone and on H29.
  - **None is shown to improve on its base.** Pooled D(0.25) vs base: SM + (i) −0.013, SM + (ii) −0.005, H29 + (i)
    −0.021 (CI below 0), H29 + (ii) −0.005, (iii) vs its H35 base −0.007.
  - Break-even λ is about 0.4. H35 changes only 084.
  - Continuous D (secondary) agrees.
- **Process note:** the variants run used spawned workers (forked pools deadlocked earlier). The rebuilt SM / H29
  cells reproduce study1c's (0 mismatches).

## 2026-11-13: arm-B rules not adopted; offset share corrected; review form v2 (owner)

- **Arm-B rules (i)–(iii) are not adopted.**
  - Break-even λ is about 0.4, and none passes D(0.25) on either base.
  - (i) on H29 is significantly worse: D(0.25) vs H29 −0.021 [−0.039, −0.002].
- **Arm-B offset share corrected.** "Subtraction offset > 2 px" is **0.39** without the on-segment linkages (0.56 with
  them). The coarse stages (hysteresis 0.31 + gating 0.17) are about half of the at-boundary losses.
- **Review form v2.** `REVIEW_GUIDE.md` and an in-page "?" per field (definition, decision rules, anchor example crops).
  - Structure adds "object / occlusion boundary". "Bare metal or glass on either side" is a separate flag.
  - Label adds "material + geometry". "Same light" = the same illumination state AND a similar surface orientation.
  - Orientation: "aligned" = along any structural direction in that part of the scene; "oblique" = along none.
  - Occluder adds "n/a (outline of an object or material region)".
  - The sunlight fields name the darker side (A or B, by mean log luminance) on the page.
  - "Repeated" and "closed shape" are defined.
  - A / B labels are larger and outlined on both crops.
  - Item ids are unchanged (930); existing field keys are kept, so saved answers still load.

## 2026-11-13: arm-B round 2 diagnostics and variants (`walkthrough/armb2/report.md`; descriptive; declared, not tuned)

- **Mixed contours (item 3):** 0.00 of (i)'s or (ii)'s recall cost is on units also carrying an m or b pair.
  - **[caveat]** This is measured only where pairs were annotated on the same unit.
  - Item 7 is not run (condition ≥ 50 % not met).
- **Shadows near material edges (item 4):** 0.181 of i+b recall weight lies within 8 px of a frozen material edge.
  - Of that weight: major 0.42 (about 7.6 % of all i+b weight), thin 0.27, geometry-covered 0.31 (Laplacian).
  - (ii)'s losses: 0.013 of weight, mostly thin glossy shadows on 084.
- **H29h (item 5):** H29's own coarse edges plus strong-fine-seeded coarse candidates.
  - No gain over H29: D(0.25) −0.000 [−0.004, +0.003]; 4 more arm-B cases recovered.
  - **Not adopted.**
  - **[note]** The cache's float16 coarse strength reproduces the detector's coarse edges on 24 / 25 images (18 px
    differ on acharya_mrudula_103). H29h was built on the detector's own coarse edges, so the difference does not
    affect it.
- **Continuation override (item 6):** not shown.
  - SM: +0.004 [−0.002, +0.012]; H29: +0.004 [−0.002, +0.012].
  - It recovers 8 R-COINC misses and no b pairs, with no added weight-rule harm.
  - **Not adopted.**
- **Along-boundary decomposition (item 8):** b pairs on marked stretches 0.01, m pairs 0.02. 93 of 125 b pairs have no
  frozen material contour at the pair. Item 9 is not run (condition not met).

## 2026-11-13: two parked candidates (owner; definitions fixed as run, no retuning)

- **Defined by `armb2.py` at commit b31fcf6** (`override`, `stretches`, and the masks `<base> + override` /
  `<base> + stretch keep`). Recorded in `walkthrough/QUEUE.md` "Parked candidates".
- **P1, continuation override.**
  - Rule: step contours with extended continuation (a constant along-ISD step within 20 % for ≥ 16 px on each side of
    a crossing) are not subtracted.
  - Development result: D(0.25) +0.004 [−0.002, +0.012] on step − material and on H29; 8 R-COINC misses recovered; no
    added weight-rule harm; gain only on dev.
- **P2, along-boundary decomposition.**
  - Rule: 12 px sliding windows along material contours. A stretch is marked where dpar exceeds the contour's
    lowest-dpar stretch by ≥ 0.5 × the calibrated shadow step while dperp stays within 20 %. Step pixels on marked
    stretches are not subtracted.
  - Untested: only 1 of 125 b pairs fell on marked stretches, because 93 of 125 b pairs have no material contour
    within 3 px.
- **Re-test trigger:** both are pre-registered secondaries (on H29) in any future fresh or glossy test-set protocol.
  Re-run the item-8 diagnostic first on any new annotated set.

## 2026-11-14: glossy subset QC notes (owner; for later, no action now)

- **Dense annotation.** The glossy subset is densely annotated: 1,460 pairs in `pairs_2026-11-14T23-00-18.json`, 535
  of them closer than the guide's spacing (about one pair per 50 px along an edge).
  - The analysis will use a **declared deterministic spacing-thinning rule as primary**, with all pairs as secondary.
  - The rule is to be fixed before any scoring.
- **G on m pairs.** No m pair carries a glossy tag; this is not a tool fault.
  - `annotate_pairs_v5.py` saves G on i, m and b pairs in annotate and edit mode. The self-tests were extended to all
    three types and pass on both builds.
  - The file's edit log has 35 edit-mode G toggles (34 i, 1 b) and none on m. Annotate-mode G presses are not logged
    by design.
  - So the tags were never applied, and there is nothing to recover from the log.

## 2026-11-14: annotation-rule amendment, glass with an opaque backing (owner)

- **The rule.** Glass with an opaque backing (fabric or paper behind it), where the cast shadow is clearly visible, is
  treated as a glossy non-metal surface. The backing is the body reflection and the glass front surface is the
  additive term, matching H35's model.
  - Pairs on it are allowed, with patches off reflection streaks, and are tagged G.
  - Clear glass and bare metal stay excluded.
  - Recorded in GLOSSY_ANNOTATION.md §2 and §4, and in the GLOSSY_PROTOCOL.md §2 screening note.
- **"Glass-over-backing" stratum**, reported separately in any glossy analysis: `glossy_dev/strata/glass_over_backing.json`.
  - baskar_akilan_005 i pairs 1794551037027, 1794551044257, 1794551048695, 1794551052502.
  - baskar_akilan_005 m pairs 1794712715890, 1794712719156, 1794712722282, 1794712724364.
- **[flag] G tags:** in `pairs_2026-11-15T03-49-04.json` the 4 m pairs carry G but the 4 i pairs do not; the labels
  are unchanged (owner's call).
- **[flag] Screen page:** `glossy_screen.py`'s on-page criterion text does not mention the amendment. The screening
  has not started (no screening.csv); not changed.

## 2026-11-14: annotation-rule amendment, bare-metal stratum (owner)

- **Rule.** Bare-metal pairs that were annotated on the glossy subset are kept as a **bare-metal stratum**, recorded
  in `glossy_dev/strata/bare_metal.json` (like the glass-over-backing stratum).
  - It is **excluded from all glossy analyses** and used only as an **H35 misfire check**.
  - The rule that bare metal is not a glossy surface is unchanged. A G tag on these pairs does not bring them into the
    glossy analysis.
  - Noted in GLOSSY_ANNOTATION.md §4.
- **Members:**
  - acharya_mrudula_113 (steel bin lid, liner and rim): 20 pairs, 15 i and 5 m.
    - i pairs 1794678060442, 1794678067487, 1794678073179, 1794678088183, 1794678099508, 1794678110694,
      1794678124158, 1794678132912, 1794678136435, 1794678139992, 1794678143473, 1794678150436, 1794678166692,
      1794678635974, 1794678640731.
    - m pairs 1794679562199, 1794679566558, 1794679568217, 1794679569721, 1794679578798.
    - All present in `pairs_2026-11-15T03-49-04.json`. 13 of the i pairs carry a G tag, which the exclusion overrides.
  - **Pending:** any chrome pairs the owner keeps, to be named.

## 2026-11-14: annotation-rule amendment, m pairs with one patch on clear glass; glass-side stratum (owner)

- **Rule.** An m pair may have one patch on clear glass when the material edge is clear and the glass patch lies wholly
  on one pane without sharp reflections or glare (consistent with guide v3).
  - i and b pairs on clear glass stay excluded. Glass-over-backing stays allowed.
  - Recorded in GLOSSY_ANNOTATION.md §4.
- **Glass-side stratum** (`glossy_dev/strata/glass_side.json`): all pairs with a patch on clear glass.
  - Kept in the general precision data, excluded from H35's glossy risk analysis even if tagged G, and reported
    separately.
  - **Provisional list:** visaria_keval_025's facade window pairs (107, 115–122, 125–159 except 157) and 54–64 where
    the patch is on glass. 54 m pairs, stored by t. The owner confirms the final list after their edits.
  - **[flag] Numbering:** the numbers were read as 1-based positions among the image's pairs in the saved order (all
    types); all 54 resolve to m pairs. The tool's on-canvas labels use the global list index (m942–m1101 on this
    image), so the owner should confirm the mapping. t ids are the stable reference, because positions shift when
    pairs are deleted.

## 2026-11-15: glossy dev labels final; strata, thinning and the evaluation plan confirmed (owner)

- **Labels:** `glossy_dev/annotation/pairs_2026-11-15T19-09-15.json`. It replaces `pairs_2026-11-15T07-13-48.json`; only
  G tags were added.
  - 1,428 pairs: i 671, m 589, b 168; G i 276, G m 182, G b 30.
  - 0 hard violations. Frozen with `glossy_annot.py freeze`: a read-only snapshot and CSV in `glossy_dev/frozen/`,
    SHA-256 in `frozen.json`.
  - **Not a blind freeze:** the frozen detector ran on these images for the Study 2 calibration (numbers only). Later
    changes only through an owner-verdict overlay.
- **Strata** (`glossy_dev/strata/*.json`, resolved to t on the labels file; no pairs deleted):
  - **glass-over-backing, 8:** all 8 on baskar_akilan_005.
  - **glass-side, 51:** all on visaria_keval_025 except the headlight group.
    - Facade windows (107, 115–122, 125–159 except 157) minus 6 without a glass patch: 1794680914984,
      1794681033528, 1794681035845, 1794681038532, 1794681048356, 1794681049525.
    - 54–64 minus 9: 1794680689642, 1794680691231, 1794680692226, 1794680712949, 1794680711716, 1794680709869,
      1794680707554, 1794680729781, 1794680726384.
    - 50–53.
    - Other facade pairs 1794680978413, 1794681047034, 1794681052097.
    - acharya_mrudula_113 headlight (clear lens over a chrome reflector): m162–m165 and b137 (b137 = 1794679391213,
      m165 = 1794679656542).
  - **bare-metal, 31.** Definition: at least one patch on a metallic-looking finish (bare, polished, chrome, or
    metallic-finish alloy); opaque paint on metal stays in the main set.
    - acharya_mrudula_113 steel bin lid, liner and rim, minus 1794678635974 and 1794678640731.
    - acharya_mrudula_113 alloy wheel rims m139–m144.
    - visaria_keval_036 brushed-stainless pillar m62, m63, m79, m80.
    - visaria_keval_036 in-ground light ring m64, m65, m18.
    - The headlight pairs are not bare-metal; they are glass-side.
  - Treatment:
    - glass-over-backing: reported separately.
    - glass-side: kept in general precision data, excluded from H35's glossy risk measures even if tagged G,
      reported separately.
    - bare-metal: excluded from all glossy analyses; H35 misfire check only.
- **Thinning: D = 30 px** (within image and type, annotation order, greedy on A–B midpoints). Thinned is primary, all
  pairs secondary.
  - Kept: 1,015 of 1,428; main set 950 of 1,338; main G set 314 of 449.
  - Strata: 8 / 32 / 25.
- **Plan** (`walkthrough/study2/DEV_EVAL_PLAN.md`):
  - Loosen-only α with **k = 1**.
  - **"097 bands"** = taiwei_cui_097's G m pairs.
  - Added: per-pair lists with crops of the G i / b pairs H35 newly relaxes and the G m pairs it newly confuses (per
    arm vs its base), and the baseline's G i / b misses classified with the walkthrough recall taxonomy.
- **Frozen 2026-11-15:**
  - `glossy_dev/frozen/pairs_2026-11-15T19-09-15.json`, SHA-256
    `73a0f96b434e8159391c6c8835c38e9699bb2acc04ceb5b3fea0e8a4031283f9`;
  - `glossy_dev/frozen/glossy_dev_pairs.csv`, SHA-256
    `b774c8ac997dd971de9dfda7d4fe24ec92187bd5616bea3b0fe7ab0b043c2214`;
  - the strata files' hashes are in `glossy_dev/frozen/frozen.json`.
- **geom_v1_1 for the 12 images:** generated 2026-11-15 with the project's geometry pipeline into
  `outputs/glossy_dev/geom` (locally cached weights, offline, no visualisations). Sky masks are non-zero on
  visaria_keval_025, taiwei_cui_097 and acharya_mrudula_113.

## 2026-11-15: glossy dev evaluation run (DEV_EVAL_PLAN.md; `walkthrough/study2/dev_eval.md`; descriptive)

- **Inputs:** frozen labels (SHA-256 verified at run time); walkthrough descriptors for the glossy set (step probe,
  material cache reproduced bit-exactly, `walkthrough.py --sets glossy`); geom_v1_1; strata; thinning 30 px.
- **H35:** no change to any G pair in either base. Bare-metal misfire check clean.
- **Baseline glossy recall** 0.796 vs matte 0.970. R-ADD is 0.78 of the missed G i/b weight, yet H35 releases nothing
  there. The bound hits (up to 0.35 of surfaces) suggest its constraints block it (hypothesis, not checked).
- **H29:** not shown on the G set (D(0.25) −0.003); it cuts glass-side confusion 0.37 → 0.10.
- **Loosen-only α (k = 1):** worse on the whole main set (D(0.25) −0.013 [−0.026, −0.003]).
- **No adoption decisions.**

## 2026-11-15: glossy H35 bound variants, declared before running (owner; development data; no freeze)

- **Variants.** All are run on step − material (SM) and on H29. Each keeps H35's surface-shared S, the direction test
  (cos ≥ 0.5) and the release threshold D < 2. Only the bound changes; no tuning.
  - **H35-SB, surface bound (candidate):** per H35 surface, S ≤ the 5th percentile, over the surface's candidate pixels, of
    0.95 × min(A, B) taking the smallest channel. This replaces the geom region's darkest 5 × 5 pixel. Neutral S.
  - **H35-RP, region 2nd-percentile bound (candidate):** per geom region, the bound per channel is the 2nd percentile of
    the region's valid 5 × 5 means instead of the minimum. Neutral S ≤ the smallest channel's value, as H35.
  - **H35-CS, coloured S under the surface bound (descriptive only; cannot be selected):** H35-SB's bound per channel (the 5th
    percentile of 0.95 × min(A, B) for that channel), with a surface-shared 3-vector S (8 levels per channel), as
    H35's neutrality ablation.
- **Selection rule (pre-declared; thinned 30 px, primary).**
  - **Choose** the candidate (H35-SB or H35-RP) with the higher **median leave-one-image-out whole-main-set D(0.25)**, vs its
    base.
  - **Provided** it (a) recovers ≥ 50 % of the unconstrained ceiling's glossy-recall gain on the same base, and (b)
    raises whole-main-set conf_long by ≤ +0.01 vs its base.
  - Otherwise select none.
  - Ceiling gains (`walkthrough/study2/h35_audit.md`, thinned main G i/b weight recall): SM 0.796 → 0.938 (+0.142),
    H29 0.789 → 0.938 (+0.149).
  - **[interpretation, flagged]** The rule is applied separately on each base (SM and H29). The median is over the 12
    leave-one-out values. "Glossy-recall gain" = main-set G i/b weight-form recall vs the same base.
- **Reported:**
  - thinned primary and all pairs secondary: glossy shadow recall, main G m conf, 097 bands, whole-main-set conf;
  - D(0.25) / D(0.5) on the main G set and on the whole main set (CI, LOO range, value without baskar_akilan_030);
  - per-image tables; per-pair lists with crops (newly relaxed G i/b, newly confused m); the bare-metal misfire
    check;
  - synthetic glossy / lightness-only / glossy lightness-only rates (frozen material edges, as walkthrough_h35).
- **Outcome (2026-11-15, under the pre-declared rule): H35-SB (surface bound) selected on both bases.**
  - Median-LOO whole-main-set D(0.25) +0.027; recall gain 0.67 (SM) / 0.64 (H29) of the ceiling; Δconf +0.0078.
  - H35-RP is not eligible (0.42 / 0.40 of the ceiling).
  - **[flag]** The selection rests on 2 images (030, 105; whole-main-set D(0.25) without 030: +0.003).
  - **[flag]** On the synthetic glossy lightness-only set H35-SB raises the illumination rate 0.593 → 0.679 (H35: 0.604).
  - **Owner (2026-11-15): H35-SB is a candidate for the glossy test only, not adopted** (`walkthrough/study2/h35_variants.md`).

## 2026-11-15: H35-SB frozen for the glossy test; protocol revised; power (owner)

- **H35-SB's 26 newly relaxed glossy shadow pairs** (SM and H29 bases alike) are all R-ADD i pairs; there are no R-THIN or
  other classes.
  - baskar_akilan_030: 11 pairs, |s| 25.0, median 2.37; 8 kept after thinning.
  - taiwei_cui_105: 15 pairs, |s| 16.8, median 1.12; only 3 kept after thinning (dense pairs along one edge).
  - Median |s(4)| 1.29, against 0.91 for all main-set G i/b.
- **Frozen 2026-11-15:** `frozen/sm_h35sb/` and `frozen/h29_h35sb/` (runner `glossy_h35sb.py`; code copies, params, MANIFEST
  with SHA-256 of the originals and copies; read-only).
  - Verified first on the 12 glossy dev images: 0 cell mismatches in sm / h29 / sm_h35sb / h29_h35sb, and the sm arm equals
    the frozen detector bit-exactly.
  - Nothing else frozen.
- **GLOSSY_PROTOCOL.md (draft) revised:**
  - Primary: SM + H35-SB vs SM. Weight-form D(0.25) on all main-set pairs (thinned 30 px); adopt if the 95 % lower bound
    is > 0 and the G m lightness-only confusion rises by no more than **M (placeholder, owner)**.
  - Secondary: H29 + H35-SB vs H29. Frozen H35: descriptive.
  - Strata and thinning as the dev subset.
  - **[to do]** a lightness-only tag in the annotator.
- **Power for the primary** (shift method; `walkthrough/study2/h35sb_power.md`). Dev density, thinned, at N = 20 / 30 / 40:
  - halved effect (+0.0127): 0.08 / 0.13 / 0.17;
  - without 030 (+0.0034): 0.02 / 0.02 / 0.03.
  - All pairs reach at most 0.37; 15 i + 15 m per image at most 0.34.
  - **Low power at every N considered.**

## 2026-11-15: glossy H35 variants renamed; freeze directories renamed (owner)

- **Renamed everywhere**, to avoid confusion with Study 1d's V1–V4 z-gate variants (including the frozen bundle's V2):
  - V1 → **H35-SB** (surface bound);
  - V2 → **H35-RP** (region percentile);
  - V3 → **H35-CS** (coloured S).
  - This covers files, results, DECISIONS.md and GLOSSY_PROTOCOL.md. Runner `glossy_v1.py` → `glossy_h35sb.py`;
    `walkthrough/study2/v1_power.md` → `h35sb_power.md`.
  - The earlier entries above are rewritten with the new names.
- **Freeze directories:** `frozen/sm_v1/` and `frozen/h29_v1/` (created earlier today, never committed) were removed
  and the arms refrozen as **`frozen/sm_h35sb/`** and **`frozen/h29_h35sb/`**. The manifests now name the renamed
  runner.
  - The dev verification was rerun first: 0 cell mismatches in sm / h29 / sm_h35sb / h29_h35sb.
  - Results are unchanged: the stored cells were relabelled, not recomputed, and the power rerun is identical.
- **H35-SB is the real-data re-test of Study 2 variant (a)** (the percentile bound), which synthetic data had closed
  ("worst trade": glossy lightness-only illumination rate 0.593 → 0.679; `walkthrough/study2/synthetic.md`).
  - **[flag] The definitions differ:**
    - (a): per geom region, the 5th percentile per channel of 5 × 5 means, with the 2 × q68 tolerance.
    - H35-SB: per H35 surface, the 5th percentile of its candidate pixels' 0.95 min(A, B), smallest channel; no
      tolerance.
  - Their synthetic profiles nearly coincide: glossy 0.887 / 0.887; lightness-only 0.790 / 0.795; glossy
    lightness-only 0.679 / 0.679.
  - So the synthetic lightness-only risk that closed (a) applies to H35-SB too, and the glossy test's lightness-only
    risk check (GLOSSY_PROTOCOL.md §5) is the place it gets tested on real data.

## 2026-11-15: glossy naming note; two-part primary; L tag; power for the two-part primary (owner)

- **Naming (recorded here and in GLOSSY_PROTOCOL.md).** On the glossy dev subset, glossy V1 = **H35-SB** (surface
  bound), V2 = **H35-RP** (region percentile), V3 = **H35-CS** (coloured S). They are distinct from Study 1d's V1–V4.
  - **Frozen directories are not renamed.**
  - **[flag]** The owner's note named them `frozen/sm_v1/` and `frozen/h29_v1/`. Those were never committed and no
    longer exist: they were removed and refrozen as `frozen/sm_h35sb/` and `frozen/h29_h35sb/` under the previous
    renaming instruction (committed in 751cc22).
  - Read as "keep the frozen directories as they are now". Lean: `sm_h35sb` / `h29_h35sb` stay as frozen. Restoring
    the v1 names would mean freezing again.
- **GLOSSY_PROTOCOL.md (draft) primary revised to a two-part test.** SM + H35-SB vs SM; image bootstrap 2000, seed 0;
  main set, thinned at 30 px; weight form, |s(4)|-weighted.
  - (a) Superiority: Δ recall on main-set G i/b pairs, 95 % lower bound > 0.
  - (b) Non-inferiority, both of:
    - Δ conf_long on the whole main set (contours ≥ 16 px), 95 % upper bound ≤ +0.01;
    - Δ conf_long on owner-tagged glossy lightness-only (L) m pairs ≤ +0.05.
  - Adopt if (a) and (b) both pass.
  - Secondary: overall D(0.25) / D(0.5) and H29 + H35-SB. Annotation at guide spacing (about 1 pair per 50 px along an
    edge).
  - **[flag] Readings:**
    - 95 % bounds are the 2.5 / 97.5 % percentiles.
    - The L part is a point estimate (the bound is reported).
    - With no L m pairs in the test set, the L part is reported as not evaluable.
- **L toggle in `annotate_pairs_v5.py`** (`build --lightness-tag`, `export --lightness-tag`).
  - Key `L`, m pairs only (refused on i / b). The tag is saved, exported (`lightness` column), shown on the overlay, in
    the info panel and in the m review (banner and badge).
  - Edit-mode toggle, logged as op `lightness`, undoable.
  - Refusal rules as G: in annotate mode it tags only the pair just placed in this browser session with no edits;
    session load guards unchanged.
  - Self-tests extended, all PASS in builds with session + G + L, session + G (L inert), and no options. Patch-stat
    parity ok.
  - **Fixed a pre-existing self-test bug:** the m-review test pressed G in builds without `--glossy-tag` and failed
    there. It was guarded; the test code only.
  - **[flag]** An L-tagged m pair that is retyped keeps its tag (it can be removed in edit mode). The analysis takes
    L only on m pairs tagged G.
- **Power for the two-part primary** (`glossy_power_2part.py` → `walkthrough/study2/h35sb_power_2part.md`).
  - Shift method from the 12 dev images; draws shared across scenarios.
  - **[flag]** The dev L proxy is the G m pairs whose angle class is "lightness-like".
  - **[flag]** In the halved scenario, confusion stays at the dev values.
  - P(a and b) at N = 20 / 30 / 40:
    - dev effect: 0.15 / 0.15 / 0.16;
    - halved: 0.03 / 0.04 / 0.05;
    - without 030: 0.01 / 0.01 / 0.02.
  - Share of sets with ≥ 4 benefiting images: 0.44 / 0.76 / 0.93.
  - **(b1) binds:** P(b1) is 0.10–0.16 at every N. The dev Δconf (+0.0078; images 105 and 100) is close to the +0.01
    margin, and about +0.02 would be needed for P(b1) = 0.8.
  - (b2) is uninformative on dev (Δ = 0 on the proxy).
  - **[flag]** P(a) = 1.00 at the dev effect is a shift artefact. The unshifted P(a) equals the ≥ 4-benefiting share.

## 2026-11-15: two-part primary readings accepted; L annotation target (owner)

- `frozen/sm_h35sb/` and `frozen/h29_h35sb/` stay as they are.
- **Readings accepted:**
  - 95 % bounds are the 2.5 / 97.5 % bootstrap percentiles.
  - The L check uses the point estimate (≤ +0.05), with the upper bound reported.
  - With no L m pairs in the test set, the L check is "not evaluable".
- **Annotation target: at least 10 L m pairs (G and L, main set) in the glossy test set** (GLOSSY_PROTOCOL.md §3).
  - **[flag]** Lean: counted after thinning at 30 px; the unthinned count is reported too.

## 2026-11-15: power for an alternative part (b′) (owner; protocol unchanged)

- **(b′):** non-inferiority on overall weight-form D(0.25) (SM + H35-SB vs SM, all main-set pairs, thinned). The 95 %
  lower bound must be > −δ, δ ∈ {0.005, 0.010}. It replaces the whole-set confusion margin; (a) and the L point check
  are kept.
  - `glossy_power_2part.py --alt-b` → `walkthrough/study2/h35sb_power_2part_altb.md`. Same draws as the two-part
    power; D gets its own shift.
  - **[flag]** In the halved scenario, D's target is half the all-pairs recall gain − 0.25 × the dev confusion change.
  - P(a and b′) at N = 20 / 30 / 40:

    | scenario | δ = 0.005 | δ = 0.010 |
    |---|---|---|
    | dev effect (unshifted P(a)) | 0.44 / 0.76 / 0.93 | 0.44 / 0.76 / 0.93 |
    | halved | 0.10 / 0.23 / 0.33 | 0.17 / 0.30 / 0.41 |
    | without 030 | 0.04 / 0.05 / 0.08 | 0.07 / 0.12 / 0.16 |

  - The shifted dev row reads 1.00 because of the P(a) shift artefact.
  - With λ = 0.25, (b′) admits a confusion rise up to 4δ when there is no recall gain.
- **The protocol is not changed** (owner).

## 2026-11-15: frozen H35-SB on the 25 development images (owner; descriptive, no tuning)

- `dev25_h35sb.py` → `walkthrough/study2/dev25_h35sb.md`; crops in `outputs/dev25_h35sb/lists/` (084.html,
  newly_confused.html).
- **Setup:**
  - Arms run with the frozen runner's code (manifests checked).
  - The sm arm equals the frozen detector on all 25 images.
  - The per-pixel diagnostic replica is asserted equal to the frozen release.
- **084:** H35-SB recovers 36 / 43 of the 47 R-ADD misses (centre / weight-relaxed) on SM, and 35 / 42 on H29.
  - Comparisons: frozen H35 on the same bases 22 / 30 and 22 / 29; on candidate 1 22 / 28; loosen-only α 19.
  - Weight recall 0.697 → 0.945 on SM; no new confusion.
  - **[flag]** The step-3 "48" is 47 on 084 + 1 on 075.
  - **[flag]** The colour heuristic places all 47 on the blue wall (the rail shadows fall on it).
  - First failing condition of the 11 remaining misses: D ≥ 2 below the bound 6, S = 0 3, at the bound 1, no raw step 1.
- **25 images:**
  - SM + H35-SB vs SM: D(0.25) +0.022 [−0.000, +0.066].
  - Without 084: +0.001 [−0.000, +0.003].
  - H29 + H35-SB vs H29, without 084: −0.000 [−0.003, +0.003].
  - 6 newly confused m pairs, all on dev (088, 075), 5 of them on the H29 base. No new confusion on the 15 held-out
    images.

## 2026-11-15: working default detector = H29 + H35-SB (owner; engineering decision, NOT a validated adoption)

- **Decision:** the working default illumination-edge detector is **H29 + H35-SB on step − material**
  (`frozen/h29_h35sb/`).
  - This is an engineering decision on development evidence, **not a validated adoption**.
  - **The validated reference stays frozen step − material** (`frozen/MANIFEST.json`; REPORT.md §11).
- **Evidence (development data):**
  - **H29 vs step − material**, 25 dev images (dev v2 + the 15): weight D(0.25) +0.010 [+0.005, +0.017]
    (`walkthrough/study1c/report.md`).
  - **H35-SB:**
    - 084: 36 of the 47 R-ADD misses recovered on SM (35 on H29).
    - Glossy dev G i/b recall 0.796 → 0.892.
    - Confusion +0.0004 on the SM base (25 images).
  - **H35-SB on top of H29 vs H29**, 25 images: D(0.25) +0.022 [−0.002, +0.068] (`walkthrough/study2/dev25_h35sb.md`).
  - **[flag]** The "+0.022 combination" figure is H35-SB's increment over H29, not the combination against step −
    material. Computed for this entry from the same cells, H29 + H35-SB vs step − material on 25 images:
    - D(0.25) +0.032 [+0.006, +0.081], D(0.5) +0.044 [+0.011, +0.098];
    - without 084: D(0.25) +0.009 [+0.004, +0.016], D(0.5) +0.019 [+0.009, +0.031].
    - In the same computation H29 alone gives +0.010 [+0.004, +0.017].
- **Open risks:**
  - **Not validated.** No pre-registered test has scored this combination. The 15 held-out images are spent (re-use).
  - **Lightness-only glossy risk unmeasured on real data.** On synthetic data the glossy lightness-only illumination
    rate rises 0.593 → 0.679 (+0.086). The glossy test's L check (GLOSSY_PROTOCOL.md) is where it gets measured.
  - **Gains concentrated in few images:** 084 on the 25; 030 and 105 on the glossy dev subset.
  - **H29 × H35-SB interaction:** 5 newly confused m pairs on the H29 base against 1 on SM (all dev: 4 on 088, 1 on
    075).
    - **[flag]** Four are low weight (|s(4)| 0.28–0.41). 075's dark/noisy pair has |s(4)| 1.81.
- **Implementation:** `export_weights.py`.
  - `default` is an alias for `h29_h35sb` and is the `--arms` default.
  - New arms `h29_h35sb` and `sm_h35sb` run on the frozen runner's code. All other arms stay available.
  - meta.json records `arm_resolved`, `aliases`, `default_arm` and `default_status`; every npz records `arm`.
  - The process pool is now spawned (standing practice).
  - **Checks:**
    - `verify-default` (dev v2 + the 15): default, h29_h35sb and sm_h35sb equal `glossy_h35sb.py run` bit for bit,
      and default equals h29_h35sb (75 image-arms, 0 arrays differing).
    - The existing `verify` and `verify-bundle` still pass.
  - **[flag]** Calling `run` without `--arms` now exports only `default`. It used to export every arm.
- **Docs:** `frozen/README.md` (working-default section and status table) and REPORT.md (dated notes at the top, §7
  and §11.6; the Phase 6 text is unchanged).

## 2026-11-15: corrections accepted; colour-blind report filed; --arms documentation (owner)

- Both corrections in the working-default entry are accepted.
- `Colour-blind boundaries what we tried and why it didn't work.md` is committed unchanged as
  `docs/colour_blind_report_2026-11-13.md` (SHA-256 868b672a…, same before and after the move).
- **export_weights.py:** a run without `--arms` exports only the default. Comparisons need `--arms default,sm`. This is
  stated in `--help`, the docstring and `frozen/README.md`.
  - **[flag] To make that command work as written:**
    - `--arms` now also accepts comma-separated arms.
    - `sm` is a new alias for step_minus_material, written to `<out>/sm/` and recorded in meta.json `arm_resolved`.
  - Checked on 084: `sm` equals the verified step_minus_material export and `default` the verified h29_h35sb export.

## 2026-11-15: glossy pool exhausted; screening dropped; glossy confirmation set (owner; draft, nothing scored)

- **Owner information:** the 40 hand-picked glossy images (`image_data/glossy`) are all the glossy images in the
  ~500-image dataset (prevalence about 8 %). **The draw-order screening plan is dropped (pool exhausted).** This is
  recorded in GLOSSY_PROTOCOL.md (status, §0; §2, §5 and §6 marked superseded).
- **The 28 non-dev images** (GLOSSY_PROTOCOL.md §0.2 table, by category and scene cluster):
  - A: 15, of which 6 share a scene cluster with the dev 12 and are excluded (032, 043, 101, 011, 014, 071). The 9
    remaining are independent.
  - B: 5. C: 3. D: 5.
  - The exclusions were verified against the audit's clusters.
- **None was used in H35-SB's design.** H35-SB was audited, varied, selected and frozen on the 12 dev images only, and
  no H35 / H35-SB output, annotation or overlay exists for the 28.
  - Earlier exposure, numbers only: frozen step − material bias calibration (Study 2 gate) and the image-only gloss
    score on all 40.
- **Glossy validation redefined as a blind confirmation set** (GLOSSY_PROTOCOL.md §0): the 9 independent A images,
  plus the 5 B images for the metal misfire check only. Criteria pre-declared and descriptive, H29 + H35-SB vs H29:
  - **Efficacy:** the share of the |s(4)|-weighted G i/b weight that H29 misses which H35-SB recovers, ≥ 0.33 (point).
    Evaluable only with ≥ 5 missed pairs; otherwise "not evaluable".
  - **Safety:**
    - no new confusion on G m and L pairs (listed);
    - overall D(0.25) point ≥ −0.005;
    - no released pixels on metal in the B images (owner verifies from crops).
  - **Labels:** "consistent", "failed (reason)", "not evaluable".
  - **[flag] Readings:**
    - Efficacy, D and the ≥ 5 count use the thinned main set.
    - The new-confusion list uses all main-set pairs.
    - Any safety failure gives "failed".
    - "Not evaluable" applies only when safety passes.
    - The B crops are rendered after the A labels are frozen.
- **Annotation session set up:**
  - `glossy_confirm_annot.py` (prepare / selftest / check / export / freeze); session `glossy_confirm_9`, own storage
    key.
  - Same tool (`annotate_pairs_v5.py` with `--glossy-tag --lightness-tag`) and addendum (GLOSSY_ANNOTATION.md §7
    added: session, L tag, ≥ 10 L pairs).
  - Self-test PASS (incl. patch-stat parity and the pixel-data sidecar); `check` smoke-tested.
  - Exports to `glossy_confirm/annotation/`.
- **Superseded:** power for the 29 / 39-image design (`glossy_power_v2.py` → `walkthrough/study2/glossy_v2_power.md`),
  computed just before the pool was found exhausted.
  - P(efficacy and safety) at N = 29 / 39: dev effect 0.86 / 0.89, halved 0.13 / 0.10, without 030 0.01 / 0.004.
  - Dev efficacy 0.452; without 030 it is 0.169.

## 2026-11-15: confirmation-set draft reviewed; efficacy threshold 0.23 (owner)

- **Readings 1–4 accepted** (GLOSSY_PROTOCOL.md §0.4):
  1. Efficacy, D(0.25) and the ≥ 5 count use the thinned main set; the new-confusion list uses all main-set pairs.
  2. Any safety failure gives "failed"; "not evaluable" applies only when safety passes.
  3. The B crops are rendered after the A labels are frozen.
  4. A pair confused under both arms is not new; L pairs are G m pairs.
- **Efficacy threshold set to 0.23** (was 0.33).
  - **Reason:** 0.23 is half the dev efficacy of the same quantity, 0.452: the share of H29-missed G i/b weight that
    H35-SB recovers, on the 12 glossy dev images (thinned main set).
  - 0.33 had come from the share of the unconstrained ceiling's gain, which is a different quantity.
  - The superseded power file (`glossy_v2_power.md`) was computed at 0.33 and is left as it was.
- Committed before any confirmation annotation exists: `glossy_confirm/annotation/` holds only its README.

## 2026-11-15: confirmation-set QC, sensitivity line, proposed strata (owner; labels not frozen; no detector run)

- **QC of `glossy_confirm/annotation/pairs_2026-11-16T05-09-57.json`** (it replaces the earlier export, which was
  removed from the folder):
  - 1,614 pairs; 180 edited, 93 deleted.
  - **1 hard violation left:** adke_neel_007 m t=1794793885329, patch A leaves the image by 1 px. It was unchanged
    since the first QC.
  - 26 L tags, all on G m pairs; 16 remain after the 30 px thinning, meeting the target of ≥ 10.
  - G i / b: 193 pairs, 133 thinned. visaria_keval_042 holds 69 of the thinned ones (52 %).
- **GLOSSY_PROTOCOL.md §0.4, added before any freeze:**
  - a pre-declared sensitivity line: efficacy and safety recomputed without the image with the largest |s(4)|-weighted
    share of main-set G i/b weight (expected: visaria_keval_042);
  - per-image efficacy.
  - **[flag]** The sensitivity label is reported beside the outcome label and does not change it.
- **Proposed strata for the 9 images** (`glossy_confirm_strata.py propose` → `glossy_confirm/strata/proposed.json` +
  `outputs/glossy_confirm_annot/strata_confirm/index.html`; labels only).
  - **Glass-side:** 78 proposed + 18 "check".
  - **Glass-over-backing:** 27 borderline (076's grey window panels).
  - **Bare-metal:** 36 proposed + 19 "check" + 66 borderline (006 trim channel and door frame, 076 grey cylinder,
    094 utility cover and hood badge).
  - **[flag]** A pair with one patch on glass and one on metal goes to bare-metal (2 pairs, 076 m144 / m145).
  - Awaiting the owner's confirmation.

## 2026-11-15: confirmation-set strata decided (owner); QC clean; sensitivity qualifier (labels not frozen)

- **QC of `pairs_2026-11-16T05-27-35.json`** (it replaces 05-09-57): 0 hard violations; the 007 pair was dragged to
  column 1009.
  - 1,614 pairs; 181 edited (+1, the drag), 93 deleted.
  - 26 L tags, all on G m pairs.
- **Strata, owner decisions** (`glossy_confirm_strata.py decide` → `glossy_confirm/strata/*.json`, `counts.md`,
  `thinning_kept.json`):
  - **glass-side 76:**
    - 048 side windows;
    - 076 rear window (i and m);
    - 006 window vs frame and camera domes;
    - 007 building windows minus 2, and car windows;
    - 044 windshield, headlight lens and t 1794794439790;
    - 094 SUV lamp lens.
  - **glass-over-backing 8:** 006 large facade window i pairs; 007 t 1794794360101 and 1794794361867.
  - **bare-metal 79:**
    - 048 rims;
    - 076 chrome bar / badge, including the 2 mixed glass + badge pairs;
    - 044 chrome grille bar, and fog-light t 1794795207335 and 1794795209977;
    - 042 railings;
    - 006 silver trim channel.
  - **Pending, 4 pairs:** 044 fog-light m145–m148. Glass-side if a patch is on the lens, else main; the owner
    decides from crops (`strata_confirm/decide.html`).
  - **Main set, everything else**, including:
    - 076 grey window panels (opaque);
    - 006 upper window and bronze door frame;
    - 089 chain-link fence, 069 pole band, 076 grey cylinder;
    - 094 utility cover (none of its 8 pairs carried a G tag, so nothing was removed), hood badge, van window and DRL
      housing;
    - 048 m176, 044 t 1794795097014.
- **Thinned (30 px) main set:** 876 pairs, 111 G i/b, 12 L (pending counted as main; 873 / 111 / 12 with it
  excluded).
  - The L target of ≥ 10 is met.
  - 9 L-tagged pairs are in bare-metal (076 chrome bar) and leave all glossy measures.
- **GLOSSY_PROTOCOL.md §0.4:** when the pooled outcome is "consistent" but the sensitivity line is not, the outcome
  is reported as "consistent (rests on one image: <image>)".

## 2026-11-15: confirmation-set labels and strata FROZEN (owner; blind, before any detector run on these images)

- **Owner's final decisions:**
  - 044 fog-light m145–m148 and 089 chain-link m114–m117 stay in the main set.
  - Strata are final: glass-side 76, glass-over-backing 8, bare-metal 79. No pending pairs.
- **Frozen 2026-11-15** (`glossy_confirm_annot.py freeze`; read-only; `glossy_confirm/frozen/frozen.json`; blind = no
  detection shown; no detector output under the session root):
  - labels `glossy_confirm/frozen/pairs_2026-11-16T05-27-35.json`, SHA-256
    `46b0a9645b8600cf56d94ba0500defabb8198f40f09148a9e24cfb72f50868a6` (1,614 pairs, 0 hard violations);
  - CSV `glossy_confirm/frozen/glossy_confirm_pairs.csv`, SHA-256
    `f8993b289e8840051dcb4cb3d061ce30a8a8c3907f36be3e8329c692f41b5ffc` (glossy and lightness columns);
  - strata snapshot `glossy_confirm/frozen/strata/`: glass_side, glass_over_backing, bare_metal, thinning_kept (30 px)
    and counts. Their SHA-256 are in frozen.json.
- **Thinned main set:** 876 pairs, 111 G i/b, 12 L.
- **Next (GLOSSY_PROTOCOL.md §0.5):**
  1. geom_v1_1 for the 9 A + 5 B images (the geometry pipeline's default config, cached weights, offline).
  2. The frozen step − material detector and the walkthrough descriptors for |s(4)| and edge position.
  3. The frozen arms H29, H29 + H35-SB, SM and SM + H35-SB.
  4. Scoring under §0.4.
  5. The B-image crops, rendered only after scoring.

## 2026-11-15: glossy confirmation result (GLOSSY_PROTOCOL.md §0; H29 + H35-SB vs H29; run after the freeze)

- **Run:**
  - geom_v1_1 for the 9 A + 5 B images: the geometry pipeline's default config, offline, cached weights.
  - Step probe and walkthrough descriptors (new set `glossy_confirm` in `failure_review.set_config`; the material cache
    reproduces the frozen detector bit-exactly).
  - Frozen arms via `glossy_confirm_score.py compute`: manifests and frozen-label hashes re-checked; the base arm
    equals the frozen detector on all 14 images.
- **Sky rule:** 1 pair dropped. Main set 1,450; thinned 876.
- **Outcome label: failed (new confusion on 2 G m / L pairs; efficacy 0.086 < 0.23).**
  - **Efficacy:** 0.086, CI 0.000–0.199. 1 of 13 H29-missed G i/b pairs recovered (missed weight 13.7). Evaluable.
  - **Safety 1:** 2 newly confused G m pairs, both on acharya_mrudula_048: t 1794790714960 (L, |s(4)| 1.16) and
    t 1794790852717 (|s(4)| 1.31).
  - **Safety 2:** overall D(0.25) −0.0007 [−0.0077, +0.0051]. Passes (≥ −0.005).
  - **Safety 3:** pending the owner's crop check (`outputs/glossy_confirm_run/metal/index.html`; released pixels
    111: 159, 045: 203, 057: 0, 104: 276, 016: 1,084). It cannot change the "failed" label.
  - **L pairs** (12, thinned): Δ conf_long +0.178, 1 new confusion.
- **Sensitivity line** (without visaria_keval_042, 63 % of the thinned main-set G i/b weight): failed (the same 2 new
  confusions; efficacy 0.103 < 0.23).
- **Per image:**
  - Only acharya_mrudula_076 recovers anything: 1 of 4 missed pairs, efficacy 0.26.
  - 3 images have no missed G i/b pair.
- **Secondary:**
  - all pairs: efficacy 0.114 (19 missed); D(0.25) +0.0008;
  - SM + H35-SB vs SM, thinned: efficacy 0.000 (11 missed); 2 new confusions; D(0.25) −0.0026;
  - glass-over-backing: unchanged.
- Report: `walkthrough/study2/glossy_confirm.md`. Crops of the new confusions:
  `outputs/glossy_confirm_run/lists/newly_confused.html`.

## 2026-11-15: default retained after the failed confirmation (owner judgement; post hoc; nothing frozen changed or re-scored)

- **Decision (owner):** the working default stays **H29 + H35-SB** (`frozen/h29_h35sb/`).
  - **Status: "working default by owner judgement; failed blind confirmation; not validated".** The validated reference
    stays step − material (`frozen/MANIFEST.json`). Recorded in `frozen/README.md`.
- **1. Confirmation outcome: stays FAILED as pre-registered.**
  - Efficacy 0.086 < 0.23.
  - Safety 1: 2 new G m confusions on acharya_mrudula_048.
- **2. Rationale for retaining (owner judgement, post hoc):**
  - **Most confirmation misses lay outside H35-SB's design scope.** Counts are from the 17 G i/b pairs missed by both
    arms (all pairs; the inspection page's first failing conditions):
    - mirror-like reflections of the surroundings (S = 0): 6;
    - weak or thin shadows with no raw step pixel near the segment: 5;
    - weight-zone misses: 2;
    - bound-limited (D ≥ 2 with S at the surface bound): 4.
  - **Overall D(0.25) on the confirmation set was neutral** (−0.0007 [−0.0077, +0.0051]).
  - **Dev evidence is positive:** +0.022 on 25 images; taiwei_cui_084 36 / 47 R-ADD recovered.
- **3. Known weaknesses:**
  - **Surface definition.** On cars, geom_v1_1 region 0 is the whole car, including tyres, windows and trim.
    - H35-SB groups pixels into surfaces by lit-side colour but sets the bound from each pixel's darker side. So
      boundary pixels whose dark side lies on another material (trim, tyre, tail light) set the bound.
    - Example: 048 t 1794789519882 (R-ADD, in scope). Its bound of 309.5 is set by a tail-light pixel; the S it needs
      is 338–374 (`glossy_confirm_diag.py`).
    - The same mixing is a candidate cause of the 048 tail-light confusion (hypothesis, unverified).
  - **Coloured reflections.** 048 t 1794789534175 and t 1794789539852 (R-ISD) are not explainable by any neutral S
    (bluish shift); this is outside H35-SB's model. Their bounds are set at the black wheel-arch trim and tyre.
  - **New confusions** at glossy material boundaries on cars (tail-light lens vs paint), and releases on bare metal
    (048 rim, t 1794790609947, bare-metal stratum) and glass (007 t 1794794322546, glass-side, S = 617).
  - **H35-SB cannot distinguish sheen from mirror reflections at runtime.**
- **4. Parked future variants** (develop on the glossy dev subset + 084 only; validate only on new captures):
  - (1) **Clean-surface bound:** exclude material-boundary pixels from the bound.
  - (2) **Illuminant-line S:** Study 2 variant (b), closed only on synthetic data.
- **5. Downstream pilot:** it must include H29 (without H35-SB) and step − material as arms alongside the default, so
  that H35-SB's effect on the illumination maps is measured directly (`export_weights.py --arms default,h29,sm`).
- **Post-hoc artefacts (descriptive):**
  - `glossy_confirm_viz.py` → `outputs/glossy_confirm_eval/viz/index.html`: summary, labels-only thumbnails, pair
    cards with first failing conditions, new confusions with their releasing surfaces, per-image release maps, and
    the metal tab.
  - `glossy_confirm_diag.py` → `outputs/glossy_confirm_eval/diag_acharya_mrudula_048/`.
  - Both pages are committed with `git add -f`, since `outputs/` is ignored.
- **Pending:** the owner's metal-check verdict (safety 3). It cannot change the "failed" label.

## 2026-11-15: exporter status text; rule for pages under outputs/ (owner)

- **export_weights.py:** the built-in status (meta.json `default_status`, and the docstring) now reads "working
  default by owner judgement; failed blind confirmation; not validated (validated reference: step_minus_material,
  frozen/MANIFEST.json)".
  - Verified on a taiwei_cui_084 export (`--arms default,sm`): meta.json carries the new text.
  - default → h29_h35sb and sm → step_minus_material, and their arrays equal the verified exports.
- **Rule (from now on): pages and other artefacts under `outputs/` are not force-added to git.** Record their
  SHA-256 in DECISIONS.md instead.
  - The two pages force-added in 56c8658 stay as committed. For reference:
    - `outputs/glossy_confirm_eval/viz/index.html`, SHA-256 `21da4f69ce0a9d6b39a4430e6142fab9fd204f5860ceabeecb78ac1ccd803a2e`;
    - `outputs/glossy_confirm_eval/diag_acharya_mrudula_048/index.html`, SHA-256 `22a5f0c980fdff432ad7022499a65c3004636fb01e7a93ae6d4a41c2eb50468b`.
- The metal verdict follows separately.

## 2026-11-15: confirmation safety 3 (metal check) FAILED (owner verdict); outcome FAILED on efficacy, safety 1 and safety 3

- **Owner verdict, per group**, from the "Metal check (B images)" tab of the inspection page (groups largest first,
  up to 10 shown). Written to `outputs/glossy_confirm_run/metal/verdict.json` (`no_release_on_metal: false`):
  - acharya_mrudula_111: group 3 on bare metal; the others on painted metal.
  - baskar_akilan_045: all on polished metal.
  - baskar_akilan_057: no released pixels.
  - taiwei_cui_104: groups 1, 2, 8 not metal; the others on metal.
  - visaria_keval_016: group 8 on metal; the others are wrong releases on non-metal surfaces.
- **Metal pixels / share of the image's released pixels:**
  - 111: 15 / 159 (9.4 %)
  - 045: 203 / 203 (100 %)
  - 057: 0 / 0
  - 104: 137 / 276 (49.6 %)
  - 016: 32 / 1,084 (3.0 %)
  - all five: 387 / 1,722 (22.5 %)
  - **[flag]** "All other groups" was applied to the shown groups only. Not judged: 104, 34 px in 7 groups (62.0 % if
    they are metal); 016, 591 px in 57 groups.
- **Outcome stays FAILED, now on efficacy, safety 1 and safety 3:** "failed (new confusion on 2 G m / L pairs;
  released pixels on metal (B images); efficacy 0.086 < 0.23)". The sensitivity line fails for the same reasons.
  - `glossy_confirm_score.py score` was rerun with the verdict file. Only the safety-3 lines and the labels changed.
  - GLOSSY_PROTOCOL.md §0.6 records the result.
- **Known weakness added** (here, in frozen/README.md and in NEXT_PLAN.md): **misfires on bare / polished metal (4 of
  5 B images).**
- **walkthrough/study2/NEXT_PLAN.md** (new):
  - variants in order: (1) **dielectric plausibility cap** (first, owner), (2) clean-surface bound, (3) illuminant-line
    S;
  - development on the glossy dev subset + 084, validation only on new captures.
  - **[flag]** The cap's definition there is my draft for the owner to define. The term did not appear in the repo
    before.
- The default stays H29 + H35-SB by owner judgement (failed blind confirmation; not validated).

## 2026-11-15: NEXT_PLAN.md revised (owner; plan only, nothing run)

- `walkthrough/study2/NEXT_PLAN.md` was rewritten in place.
- **§1, synthetic glossy v2 spec:**
  - G1 neutral dielectric gloss (control);
  - G2 sky-blue coloured S;
  - G3 mirrored-scene structured S;
  - G4 mixed-material surface (paint + tyre / trim-like or red-lens band);
  - G5 metal (R 0.5–0.95, no body colour);
  - G6 glass (clear, and over a backing);
  - G7 glossy lightness-only;
  - the v1 sets kept.
  - Sizes: 60 / 60 / 60 / 60 / 40 / 40 / 30. Seed tags 51–57 (`default_rng([0, i, tag])`).
  - **[flag]** Ranges and sizes are my proposal, open to the owner's change before the build.
- **§2, variants (one change each on frozen H35-SB; constants fixed before any S is inspected):**
  - (1) **Dielectric plausibility cap:** S ≤ F_max · L_env. L_env = the image's 99.5th percentile of mean-channel
    brightness over non-clipped, non-sky pixels; F_max = 0.2. The surface-ratio form (S ≤ k · lit-side brightness,
    k = 1) is reported as descriptive only.
  - (2) **Clean-surface bound:** dark side on another chroma cluster (radius 0.05) → excluded from the bound; at least
    10 candidates must remain, else the SB bound is kept **[flag]**.
  - (3) **Illuminant-line S,** as Study 2 (b), with the SB bound applied per channel **[flag]**.
- **§3, evaluation (descriptive):**
  - synthetic v2; the 21 annotated glossy images + 084 with leave-one-image-out;
  - glossy recall, G m / L confusion, glass-side / bare-metal releases, overall D(0.25);
  - metal: released px inside the owner's judged groups per variant; new groups rendered for judgement; the unjudged
    groups (016: 57 / 591 px; 104: 7 / 34 px) recorded as not judged;
  - fitted S / L_env for the dev recoveries, the 4 confirmation confusions and the metal groups, after the constants
    are fixed;
  - the statement that none of these images can validate a variant.
- **§4, pilot glossy breakdown:** default vs h29 vs sm on 084 + the 21 glossy + the 5 B images.

## 2026-11-15: NEXT_PLAN.md confirmations and synthetic glossy v2 spec FROZEN (owner; before the build)

- **Confirmed:**
  - Variant 2 falls back to the frozen H35-SB bound when fewer than 10 candidates remain; the number of fallback
    surfaces is reported.
  - Variant 3 uses the per-channel surface bound.
- **Synthetic v2 changes before the build:**
  - G7 size 60 (each of the 30 lightness-only bases twice, with independent draws).
  - G2 and G3 additive magnitudes on the dielectric scale (F 0.04–0.2 × environment brightness), as G1.
- **Construction details fixed with the spec** (recorded in NEXT_PLAN.md §1):
  - the sky-blue direction;
  - the texture source;
  - the G4 band;
  - G6 clear vs backing;
  - L_env for construction from the base image.
- **Frozen spec:** `walkthrough/study2/synth_glossy_v2_spec.json`, SHA-256
  `c6e05f3973cfc1d428ac6efaa7111cb8323689a9690c6440933823488825d074`. It covers sizes, ranges and seed tags 51–57. The
  builder reads its parameters only from this file and refuses on a hash mismatch.

## 2026-11-16: H35-SB variants v2 run (NEXT_PLAN.md §§2–3; descriptive; no variant adopted or frozen)

- **Synthetic glossy v2** was built from the frozen spec (SHA-256 c6e05f39…): `synth_glossy_v2.py build`, 380 images
  with step and material outputs.
  - 6 bases have no glossy region and were excluded from the evaluation, as in v1. Effective sizes: 54 / 54 / 54 / 54 /
    35 / 35 / 54.
  - **Builder fix:** the G4 band masks are now the union over regions. They were rewritten by `synth_glossy_v2.py bands`,
    and every replayed image was byte-identical to the build.
- **Arms** (`h35_variants_v2.py`; constants as fixed in NEXT_PLAN.md): frozen H35-SB replica (asserted), (1) cap
  F_max = 0.2, (1d) ratio k = 1, (2) clean-surface bound, (3) illuminant-line S.
  - Runs: H29 base (primary) and SM base on the 21 annotated glossy images + 084 + the 5 B images; H29 base on
    synthetic v2 and the v1 sets.
  - Checks: the SM base equals the frozen detector on all 27 real images. Variant 3's k equals Study 2's
    calibrate_image on 084.
- **Results** (`walkthrough/study2/h35_variants_v2.md` with its reading):
  - **(1) cap:** inert except −3 px on taiwei_cui_104.
  - **(1d):** inert by construction.
  - **(2) clean:** degenerate; it falls back on 100 % of surfaces (real 10,357; synthetic 166,852).
  - **(3) illuminant-line S:** D(0.25) +0.0048 [+0.0000, +0.0119] vs frozen H35-SB. It adds new confusions,
    glass / metal releases, and 138 new B-image release groups, now rendered for the owner's judgement.
  - **Fitted S / L_env, after the runs:** dev recoveries median 0.013; confirmation confusions ≤ 0.018; metal groups
    median 0.021 (2 of 14 > 0.2).
  - None of these images can validate a variant (all development data).
- **Pages** (not in git, per the outputs/ rule; SHA-256):
  - `outputs/h35_variants_v2/metal_new/index.html` (new B-image release groups for the owner's judgement): `f08b6dc649569d308f8f91e5c31a7798ea64e209e23861d96b374d9bc444bb6d`;
  - `outputs/h35_variants_v2/newconf/index.html` (new confusions per arm): `4b2ccddae4383dab3a9a63b854f17fc98884b2b00102d3c25ae64395a7492a55`.

## 2026-11-16: variant verdicts (owner); Study 2 paused

- **(1) Dielectric cap and (1d) surface-ratio form: inert. The cap premise is rejected.**
  - Fitted S / L_env overlaps between metal misfires (median 0.021), recoveries (0.013) and confusions
    (0.003–0.018).
  - So S magnitude cannot separate metal from dielectric gloss.
- **(2) Clean-surface bound: inert as defined; it fell back on every surface.**
  - The exclusion compared raw dark-side colour with lit-side clusters, which a shadow always shifts.
  - A working version would need an illumination-invariant comparison (**parked idea**).
  - The targeted mechanism is real: 43 % of the bound-setting pixels lie on G4's second material.
- **(3) Illuminant-line S: rejected.**
  - Small gain: D(0.25) +0.0048 [+0.0000, +0.0119].
  - More glass / metal releases and confusions.
  - Its 138 new metal-image groups stay not judged (not needed).
- **Study 2 development is paused until the downstream pilot.** H35-SB stays the working default by owner decision.
- Recorded in NEXT_PLAN.md ("Results and verdicts").

## 2026-11-16: G1 surface-bound check (owner); interior surface bound parked

- **Finding** (`diagnostics/g1chk.py`, `diagnostics/g1chk2.py`, moved from the scratchpad; 20 G1 images, H29 base).
  On synthetic G1 the surface bound falls below the true S because candidates within about 5.5 px of the region
  boundary (half-disk radius 4 + 1.5 px guard) sample the neighbouring region on their darker side.
  - These account for 97 % of the below-S dark sides.
  - Excluding them, surfaces with bound < S drop from 33 % to 9 % (median bound / S 1.17 → 1.29).
  - The build is correct: S is on every glossy-region pixel, lit and umbra, and 0 DN outside.
  - Same mechanism as the real-car contamination (darker side on another surface).
  - **Synthetic v2's small H35-SB gains are partly this artefact.**
- **Leading parked fix (Study 2 paused; defined now, tested only when resumed): interior surface bound.**
  - Surfaces become pixel regions by illumination-invariant log-chromaticity within the geom region.
  - They are eroded by the side-mean reach (5.5 px).
  - The bound comes from the eroded region's darkest pixels, with the same percentile and margin as H35-SB.
  - Development on synthetic v2 + the 21 glossy images + 084 only; validation only on new captures.
- Recorded in NEXT_PLAN.md.

## 2026-11-16: H35-SB-IB (interior surface bound) and its decision rule, DEFINED before any run (owner)

- **Purpose:** one descriptive run to decide whether Study 2 resumes before the downstream pilot. Nothing is adopted
  or frozen, whatever the result.
- **Definition:** in full in NEXT_PLAN.md ("H35-SB-IB"). Frozen H35-SB on H29 with one change, the bound:
  - the region: within the geom region, the 8-connected component around each surface's lit-side seed point, with
    invariant log-chromaticity (mean-removed log B5 projected orthogonal to the local ISD) within r_inv = 0.05 of the
    seed's;
  - eroded by 5.5 px;
  - bound = the 5th percentile of 0.95 × the smallest channel of B5 over the eroded region;
  - fallback to the frozen bound if fewer than 100 pixels remain (counted).
- **Decision rule:**
  - (R): ≥ 5 main-set G i/b pairs gained (thinned, weight form).
  - (S1): no new main-set G m / L confusion (all pairs).
  - (S2): no added released pixels in judged-metal groups, and no new B-image group judged metal (pending until judged).
  - Outcome: "resume Study 2 before the pilot" only if all three hold; else "stays parked".
- **[flag] Operational choices, made before the run:**
  - the lit-side point is the seed moved 3 px up the B5 log-luminance gradient (2 / 1 px fallbacks);
  - B5 validity as region_dark;
  - 8-connectivity;
  - R counts gains (lost and net are reported);
  - 084 has no G / L tags, so it enters only the secondaries.
- Constants are fixed from here on. Any bug fix is recorded, and the run repeated once with no constant change.

## 2026-11-16: H35-SB-IB run (one descriptive run; rule committed first in a77c734): STAYS PARKED

- **Run:** `h35sb_ib.py real` (27 images) and `synth` (340 synthetic v2 images, context only). Constants as
  committed. No bug fix was needed and nothing was rerun.
- **Check:** frozen H35-SB reproduces bit for bit on all 27 images (variants-v2 masks; frozen runner arms on the 14
  confirmation / B images).
- **Outcome under the pre-declared rule: "stays parked".**
  - (R) fails: 0 thinned main-set G i/b pairs gained (all pairs 1 / 0).
  - (S1) holds: 0 new main-set G m / L confusions.
  - (S2) fails: 5 added released pixels inside a judged-metal group on taiwei_cui_104. 5 new B-image groups were
    rendered for judgement; they do not change the label.
- **Secondaries:**
  - G i/b recall thinned 0.896 → 0.896 (all pairs 0.904 → 0.907);
  - D(0.25) vs frozen H35-SB +0.0004 [+0.0000, +0.0013];
  - 2 new confusions on 048's bare-metal stratum;
  - fallback on 9,519 of 10,357 real surfaces (92 %; mostly fewer than 100 px after erosion).
- **Synthetic G1 sanity:** where the interior bound is defined (715 of 1,908 surfaces), bound < S drops 27 % → 5 %.
  Recall is unchanged.
- **Study 2 stays paused until the downstream pilot.** H35-SB stays the working default by owner decision.
- **Pages** (not in git; SHA-256):
  - `outputs/h35sb_ib/cards/index.html` (newly relaxed G i/b pairs and new confusions): `f6693d60cdcc011691079818b1a72ef29396a3f6ec3b985f9f8220842d64b194`;
  - `outputs/h35sb_ib/metal_new/index.html` (5 new B-image groups): `94811f84902ef9f8092ac6878e8eaffee6cb185b097af63989ee7d86556fd3c6`.

## 2026-11-16: Study 2 bound line closed (owner)

- The interior surface bound was tested once (a77c734 / 03e7bb9) and stays parked.
- Where it was defined, recoveries were still blocked by H35-SB's other release tests. So the remaining glossy misses
  are model-limited, not bound-limited.
- **The bound line of work is closed.**
- Further Study 2 work requires a metal / glass gate or a richer reflection model, and only after the downstream
  pilot.
- Recorded in NEXT_PLAN.md.

## 2026-11-17: Study 1 material upgrade, Phase 0 setup (study1_material_upgrade_prompt.md; dev only; nothing tuned)

- **Scope:** U1 (ISD-uncertainty allowance), U2 (texture-difference channel) and J (junction ratio test) on top of the
  frozen default `h29_h35sb`. New code in `study1/`, outputs in `outputs/study1/` (not in git). The 15-image batch is not
  opened; `study1/run_arm.py` refuses non-dev stems.
- **Runner:** `study1/run_arm.py`. Base material and H29 come from `study1/material_u1.py`, copies of
  `material_edges.boundary_strength` / `detect` and `candidates_v2.material_h29` whose only change is that alpha may be a
  scalar or a per-pixel map (downsampled by INTER_AREA for the coarse pass). H35-SB, the subtraction and `w_illum` are the
  frozen functions, imported unchanged. Output in the frozen npz format.
- **Parity (all 10 dev images, bit for bit):** the copied `boundary_strength` (fine, radius 4, alpha 0.06: strength,
  theta, dmu, dpar, valid) and `material_h29` (H29 and step − material masks) equal the frozen functions; arm `none`
  equals a fresh run of the frozen runner and the detections behind `records.json` for illum, material and w_illum.
  Scored with `pairs_score.py` (v2): i 397/426, b 14/28, m confused 166/417, as the default.
- **Targets** (`records.json`; fields `type`, `hit`, `failure`, `cause_key`): 56 lightness-like m confusions
  (`cause_key == "at boundary: lightness-like"`, = `cat == "4"`), 397 hit i pairs, 28 b pairs (14 hit).
- **Boundary helper** (`study1/targets.py`): crossing of the A–B segment with the default's illumination mask for hit
  pairs, the raw step otherwise (scorer's 1 px rule; nearest crossing group to the record's `step_pos`); normal from
  the edge pixels within 4 px. All 56 and all 397 have a crossing within 1.9 / 8.9 px of `step_pos` (median 0.6 / 0.5).
  4 b pairs fall back to the midpoint.
- **Noise model** (`study1/noise_model.py`, `outputs/study1/noise/`): var(I_c) = a·I + b from flat patches.
  - **[flag] Method changed once before use.** A first version took the per-bin median of the local variance over
    low-gradient pixels; residual texture dominated it (log-space R² < 0.5 on most channels). It now takes the 10th
    percentile, calibrated on simulated white noise, with one-sided trimming as in `common.estimate_noise_robust`.
    The first version's files are kept in `noise/fit_v1/`.
  - Fit quality: log-space R² 0.72–0.99 on the kept bins in 29 of 30 channels (088 G: 0.42). Median |log residual|
    0.03–0.39. Bins kept per channel 5/21 to 24/26. At the median intensity the model is within 0.7–1.7× of
    `estimate_noise_robust`.
  - **[flag] Spatially correlated noise.** The 5×5 / 3×3 high-pass variance ratio is 1.25–1.48 on every channel,
    where white noise gives 1. So any noise correction that assumes white noise (U2's κ·σ²) underestimates
    the filtered noise energy.
- **Code-vs-prompt discrepancies, reported at Checkpoint 0:**
  - the detector thresholds D = hypot(D_mu, D_tex), not D_mu alone;
  - the coarse pass uses radius 6 / guard 1.0 at half resolution, and the fine pass uses lo / lo hysteresis gated
    by the coarse support;
  - H35-SB recomputes its statistics at a fixed alpha 0.06 (`major_edges.me_stats`), so U1 does not reach H35-SB;
  - `edges/` is at `codebase/edges/`, not under `illumination_edge/`.
- **Prior work that overlaps with the upgrades** (docs/colour_blind_report_2026-11-13.md; entries of 2026-11-11 and
  2026-11-12), so read later results against it:
  - per-image alpha (Study 1e): tightening trims confusions but was judged redundant with V2;
  - a texture-equality cue: AUC 0.50–0.61, inverted on dev, attributed to relief texture;
  - contour continuation across materials: covers 12 % of shadows and 2 of 97 colour-blind pairs.
- **Hashes:** parity.json, targets.json and noise/summary.json, SHA-256 as recorded below.
  - `outputs/study1/parity.json`: `e166dfbcc5b8787339d7dad9f57199967b4549f0f1e927c95770fcb2b4ba4492`
  - `outputs/study1/targets.json`: `c173d8087132d039de199ffbe20f450de75cf199309dbff54ec4c233ff2f960c`
  - `outputs/study1/noise/summary.json`: `348c4bb7e7a3e1f3f332eb3eee74cfc35d86869f44699ad533d32519dd04395b`

## 2026-11-17: Study 1 Checkpoint 0 decisions (owner); J coverage gate DEFINED before diagnostic 3.5

- **Phase 0 accepted.**
- **U2 scope:** U2 uses neither D nor D_mu. It acts only on pixels within 2 px of the arm's current illumination pixels,
  i.e. raw step pixels that survive the subtraction after H35-SB.
- **D_tex:** the detector's existing term, D_tex = ½·|ln((T_L/2 + floor²) / (T_R/2 + floor²))|.
  - T_s is side s's in-plane log-chroma variance (the plane orthogonal to the ISD) minus the expected noise; floor
    0.03.
  - It enters as D = hypot(D_mu, D_tex), maximised over 8 orientations.
  - It is a chroma-texture contrast, not luma texture.
  - It is scored as a reference row in the Phase 2 diagnostic. U2's statistics keep the names S_tex and D_pat.
- **Noise for U2 (Phase 2 on):** the noise energy is measured directly on flat patches, per image, per filter U2
  uses (LoG σ = 1 and 2, the orientation gradient), as a function of intensity. It replaces κ·σ². No extrapolation
  outside the fitted intensity bins: clamp to the nearest bin and flag those pixels.
- **Parity, coarse configuration:** run (`run_arm.py parity-coarse`). The copied `boundary_strength` at half
  resolution, radius 6, guard 1.0, noise / 4, and every output of `detect_parts` (edges, strength, coarse_edges,
  fine_strength, coarse_strength, valid) equal the frozen functions bit for bit on all 10 dev images.
- **H35-SB stays frozen.** Phase 1 reports, per image, how many U1-added material pixels H35-SB releases, and which of
  the 56 that affects.
- **V2:** the Study 1d colour-blind rule. It is a contour-level soft gate on w_illum, driven by z (the step's
  neutral-vs-ISD position over its uncertainty, with the ISD error calibrated per image), with a continuation veto.
  - It is frozen only inside `bundle_h29_v2` ("mostly blanket weakening", not adopted).
  - **It is not part of `h29_h35sb`:** that arm's MANIFEST code list has no V2 code, and its output is the binary
    subtraction plus the soft map.
- **P0 added to Phase 1:** Study 1e's per-image alpha = clip(tan(k·σ_ISD,img), 0.04, 0.09), k ∈ {1, 1.5}, from the
  stored calibration (`outputs/study1e/data.json`).
  - Dev values at k = 1: 070 0.052, 075 0.09, 076 0.048, 079 0.040, 080 0.065, 082 0.09, 083 0.043, 084 0.09,
    088 0.052, 090 0.09.
  - **[flag]** 070 and 088 use the pooled fallback (fewer than 3 contours). That pooled value was computed in Study
    1d over all 25 development images, including the former held-out 15. Only the stored number is reused; no
    image is opened.
- **Texture-equality reference (Phase 2):** Study 1b's b1 (variance ratio) and b2 (gradient χ²) are reproduced on the
  same targets as reference rows.
- **The 97 colour-blind pairs vs the 56:**
  - **The 97:** Study 1b's P-COLOURBLIND m confusions of the frozen step − material detector, pooled over dev v2 and
    the former held-out 15, for which the continuation cue was defined (107 in all; 26 on dev, 81 on the 15).
    P-COLOURBLIND is an automatic class from the walkthrough taxonomy, assigned after P-SAT, P-PATCH, P-FAR and
    P-SEAM in the precedence order. The m labels are human; the class is rule-based (owner-agreed check set
    23 / 23).
  - **The 56:** confusions of the default (`h29_h35sb`) on dev at the boundary, with the step within 15° of the ISD
    (mconf_decomp class).
  - **Overlap on dev:** 23 of the 26 P-COLOURBLIND pairs are among the 56. The other 3 are now "elsewhere: offset
    response" under the default. The other 33 of the 56 carry earlier classes under step − material: P-SEAM 13,
    P-FAR 10, P-GATING 5, P-OFFSET 3, P-SAT 1, and 1 not confused under step − material.
  - **Phase 1 and 2 diagnostics are reported on both dev lists:** the 56 and the 26 dev P-COLOURBLIND.
  - The 81 on the former held-out 15 are not used until the owner confirms that those images are not the new
    batch of 15.
- **J gate (DEFINED before diagnostic 3.5; owner):**
  - Only diagnostic 3.5 runs at first.
  - J is integrated (3.6) only if **at least 5 of the 56** lie on raw-step contour pieces that carry at least one
    decisive crossing (J ≤ 2 consistent or J ≥ 4 inconsistent, at the starting thresholds, with the 3.4
    requirements met).
  - Otherwise a negative result is recorded and J stops. The thresholds are not changed to meet the gate.
- **Hashes:**
  - `outputs/study1/parity_coarse.json`: `4aad53f0d3cf37572d7d2c60e595f9e59aa21449af860fe099aaafc9ecf081f5`

## 2026-11-17: Study 1 Phase 1.1, U1 diagnostic (dev; descriptive): NEGATIVE as specified; 1.2 not run

- **Run:** `study1/u1_diag.py compute / report / blockers`; figures `study1/plots.py u1`. Report:
  `outputs/study1/u1_diag/report.md`.
- **Targets:** 397 hit i, the 56, the 26 dev P-COLOURBLIND (23 shared with the 56), 28 b. Boundary point from
  `targets.crossing`. Fine pass at radius 4.
- **θ (ISD vs grey):** the per-image median is 2.5–10.7°. It is below 3.4° only on 070 and 079 (082: 3.5°).
  - At the 56: median θ 6.5°, median tan θ 0.114, median ε 0.105.
  - So most of the 56 are not in the zone where α = 0.06 zeroes the numerator.
- **Shadow leak** ε at hit i boundaries: Q90 0.209, Q95 0.324, Q99 0.849.
- **Separation from the shadows:**
  - the 56: AUC 0.69 [0.57, 0.80], OVL 0.59;
  - dev P-COLOURBLIND: AUC 0.56 [0.40, 0.72], OVL 0.61.
- **Recoverable** (ratio > Q95(ε)): **1 of 56** (Q90: 10, Q99: 0); dev P-COLOURBLIND 0 / 0 / 0.
- **Sweep on α*** (fine D_mu ≥ lo, fine pass only): α 0.06 → 0.03 gains 8 of the 56 and puts 55 more hit i pairs at
  risk.
- **σ_n** (ISD spread within 8 px): median 0.03° at the boundaries, because the map is smooth.
  - ρ(ε, σ_n) over hit i: pooled +0.33 [+0.07, +0.49], but +0.03 on average within an image. It is a between-image
    effect.
  - **P2 not justified.**
- **P0** (Study 1e α_img), counted by α*: k = 1 tighten gains 1 of the 56 for 10 more i pairs at risk; k = 1 both
  loses 1. **Not supported.**
- **Blockers of the 56 at the frozen α** (first failing stage within 2 px):
  - fine D < lo 15, NMS 9, **coarse gating 25**, length 4, released by H35-SB 3;
  - dev P-COLOURBLIND: 17 / 3 / 6 / 0 / 0.
- **[flag] Choices (mine):**
  - o* = argmax D_mu at α = 0 (at α = 0.06 shadow D_mu is often 0 at every orientation);
  - α* added as the decision-relevant form of the ratio;
  - σ_n = √(2(1 − |mean n|)), small-angle RMS, computed in float64. A float32 first pass sat at precision (about
    0.02°) and was discarded before reporting.
- **Recommendation:** no U1 policy is supported, so phase 1.2 is not run (rule 3). Awaiting the owner at Checkpoint 1a.

## 2026-11-18: Study 1 Checkpoint 1a decisions (owner): U1 closed as negative

- **U1 negative accepted.** No pair-level runs of P0 or P1, and no 1.2 policies. U1 is closed.
- **Accepted choices:** orientation by maximising D_mu at α = 0; α* as the decision form; σ_n recomputed in float64.
- **Former held-out 15 vs the new batch of 15:** to be decided by the owner from a read-only provenance table
  (`outputs/study1/provenance/`). Until then, no non-dev P-COLOURBLIND pairs enter any diagnostic.
- **Phase 2 is on hold.** The owner first reviews the 59 unique dev target pairs (the 56 ∪ the 26 dev P-COLOURBLIND)
  in a blind sub-deck of the precision review.
- **Hashes (U1 diagnostic outputs):**
  - `outputs/study1/u1_diag/summary.json`: `0db785d95cddfba28ffdcdbe4b83654523927e20ba78a937f9e4a6bb2a8f3d29`
  - `outputs/study1/u1_diag/blockers.json`: `b6ac8387b80004d5f3f27f0dbd64af6b6062c9ea022271c7a4ec830054f23dec`
  - `outputs/study1/u1_diag/report.md`: `f2b544b2437cc42e93781935c46d121b18de09f8624f6a60b73426747755d629`

## 2026-11-18: Study 1 Checkpoint 1a items 3–6 (read-only provenance; count reconciliation; blind review sub-deck; i-pair blockers)

- **Provenance table** (`study1/provenance.py`; `outputs/study1/provenance/provenance.md`, `provenance.csv`,
  `usage.json`).
  - Read-only: built from lists, pair files and DECISIONS.md. Nothing was detected, scored or opened.
  - One row per stem of `image_data/` (503).
  - **Uses:** 140, extracted from DECISIONS.md by a delegated read and spot-checked; each cites its heading line.
    By class: 58 selection, 52 diagnostic, 24 annotation, 4 confirmation, 2 viewed only.
  - **Annotated stems:** only 46 have pairs: dev 10, held-out 15, glossy dev 12, glossy confirmation 9.
  - **The "new batch of 15" is not defined in any repository file.**
  - **[flag] The fresh range is not clean.** Draw ranks 26–199 include 14 glossy40 images used in selection, among
    them 2 glossy dev and 5 glossy confirmation images.
  - **(a) 161 stems:** 160 non-glossy fresh-range stems plus acharya_mrudula_068. Their only uses are the two
    pool-wide image-only computations (thumbnail correlation, gloss score).
  - **(b) 277 stems:** 267 glossy-screen stems (preview page built; screen never started), the 9 reserves at ranks
    17–25, and visaria_keval_087.
  - **(c) 65 stems:** dev 10, held-out 15, glossy 40.
  - Sets are to be assigned by the owner. **No non-dev P-COLOURBLIND pairs enter any diagnostic** until then.
- **P-COLOURBLIND counts reconciled** (`outputs/study1b/cues.json`):
  - P-COLOURBLIND = 107 pairs (saturation excluded): 26 dev + 81 the 15 (82 with one saturated pair).
  - "97" is the subset with Study 1b's continuation cue defined: 23 dev + 74 the 15.
  - "The other 81" is correct against 107. "97 − 26 = 71" mixes the two bases: like for like, it is 107 − 26 = 81, or
    97 − 23 = 74.
- **Blind review sub-deck** (`study1/review_subdeck.py`; `outputs/study1/review_subdeck/review_dev_sub.html`):
  - **Targets (59):** 58 are among the 378 dev items and keep their IDs. 1 was added as R-dev-379: 1794167698017
    (080), a new confusion under the default.
  - **Controls:** 59 non-target dev items, default_rng(0).
  - **Order:** 118 items, shuffled with default_rng(0). Item IDs are not displayed.
  - **Hidden from the page:** no target / control marking, no cause_key, no blocking stage.
  - **Verdict storage:** the full review's storage key and export formats, so verdicts merge with the full review.
  - **Carry-over:** items with a verdict when the sub-deck is first opened are recorded once and not shown.
  - **Checks:** the new item's record equals `per_pair.json`; a re-rendered existing 080 crop is byte-identical;
    headless render shows 118 items; carry-over hides seeded verdicts.
  - **[flag] The 20 existing verdicts are not on disk** (exports/ is empty). They live in the reviewer's browser
    storage, so the sub-deck finds them there; the exact list is unknown until exported.
  - The target / control key (`subdeck_key.json`) and `key_ext.json` (for `precision_char.py merge`) are never in the
    page. No results are computed until the owner says the sub-deck is done.
- **i-pair blockers (information only;** `u1_diag.py blockers --groups i_hit` → `blockers_i.json`):
  - Of 397 hit i pairs, 210 reach fine D ≥ lo within 2 px.
  - First blocking stage: fine D < lo 187, NMS 26, coarse gating 132, length 15, released by H35-SB 37.
  - Per image, fine D ≥ lo: 084 82 / 85, 083 39 / 57, 090 32 / 75, 082 4 / 56. No change is proposed.
- **Hashes:**
  - `outputs/study1/provenance/provenance.csv`: `7e3ca66b0e3cdb105e4cabc05ca4302605ec4fafd54b0e5277ae7fcc06a43f64`
  - `outputs/study1/provenance/usage.json`: `cd64cff3f2b97991f8330755fee7f8eac5e718131eca86f7e83cf6bb8bf3ccf3`
  - `outputs/study1/review_subdeck/review_dev_sub.html`: `e2267c1aa9f29a13abadff410a74a891a51068f8a5dfe13a60a0866869235293`
  - `outputs/study1/review_subdeck/subdeck_key.json`: `bc3ea6f0f3f325e3cee7bc0b0a74d0cce4827b962268470809c1b4ed2dfd882f`
  - `outputs/study1/u1_diag/blockers_i.json`: `aeac912d531791d99094d2b537e9da9aaba8284c1cf66ff663daa08bbeba0b32`

## 2026-11-18: Study 1 owner decisions after the provenance table: sets, confirmation 15, verdict merge (owner)

- **Former held-out 15 = dev from now on.**
  - Their 81 P-COLOURBLIND pairs (saturation excluded; Study 1b `cues.json`) join the Phase 2–3 diagnostics as a
    **secondary target list**. It is reported separately and marked **"labels not precision-reviewed"**.
  - The 59 dev targets under review stay the primary list.
- **Confirmation set (Phase 4 held-out):**
  - The first 15 stems of provenance list (a) in sample.json draw-rank order from rank 26, skipping glossy40 stems
    (none fall in this range; the first glossy stem is at rank 78). This gives ranks 26–40.
  - **No detection, scoring or viewing by Study 1.** The owner's teammate annotates them with the existing tool and
    ANNOTATION_GUIDE.md. The annotations are frozen before Phase 4.
  - The rest of the fresh range (ranks 41–199, minus the glossy40 stems) stays reserved.
  - File SHA-256, recomputed and equal to sample.json's (`outputs/study1/confirm15.json`):
    - rank 26, `acharya_mrudula_106`: `5705e4b140246b04d2b265d2686e00fedcb3d17164ee37aba55c806019ea4eed`
    - rank 27, `gade_surabhi_017`: `df420e7de876cced7e74a248d843df12aedeeac0e98b9a16b26fc51c184faec1`
    - rank 28, `adke_neel_039`: `914c0e4b28d38b3cda81d36bfa84a58106f14687cf7ecf9d5b261503368b49b8`
    - rank 29, `adke_neel_038`: `538ff318b270cbbe4ae4ef584bf23ea015d5d5bf588284848e7830b49f822115`
    - rank 30, `amir_adnan_067`: `47f7867fe02494bd111ec6a459a1ea1af0b27d3ecf976d6f172a21344c0e4c4f`
    - rank 31, `visaria_keval_048`: `55a1731751f18b6f64a7297b614a0abb431206ae5252f6c2d856a535665df383`
    - rank 32, `amir_adnan_056`: `0b845f034b2cc7e670680e0185d989b95a022359c030a05c1e4ec85931e31e19`
    - rank 33, `amir_adnan_094`: `50734c3d4513cc8a223e3ff25949c97e31bebad4e0cdd8fb823d49a8492e55c1`
    - rank 34, `visaria_keval_063`: `955918200ba245790e05c27506e439af5463626f5d8bc5fb6ea0f1dff05fb477`
    - rank 35, `acharya_mrudula_055`: `62c2f954baf644f9d2926e2039f23948de8969e5971ebf37902d02aca6c9ab0f`
    - rank 36, `acharya_mrudula_033`: `9b43ea6b9a1b50cebe207b6f2b3f0cf1a921a5cc91e250f9fd067dea5b561eeb`
    - rank 37, `gade_surabhi_015`: `bea72739e2bfe4d420c234672e8a335dbd00d6f6e6494c158f6488d3d181c848`
    - rank 38, `taiwei_cui_107`: `81daa96b8694e2cadf4abbfeb1874e90104fccfeab12a01a8bd8d013d60b57e1`
    - rank 39, `baskar_akilan_011`: `d68ed36431caa1a45d3235e5b65eaeb7f482b6765ed98a67ae3a89377277619a`
    - rank 40, `baskar_akilan_091`: `9ec2a82cf27f73cc5313447503ba92e76c380538f7724247e3983aed72323485`
- **Sub-deck path:** every recorded path is already `outputs/study1/review_subdeck/review_dev_sub.html` (DECISIONS.md,
  `study1/review_subdeck.py`). Only my chat message gave the Windows absolute form, so no file needed a fix.
  - The owner reports 107 items shown with 11 already reviewed. So 11 of the 20 earlier verdicts fall in the
    118-item sub-deck, and browser storage is shared as intended.
- **"load JSON" (review pages):** tested on a copy of `review_dev.html` (headless Chrome, seeded storage).
  - It **merges by item ID.** Stored-only items are kept and file-only items are added.
  - **On a conflict the file's record replaces the stored one, even when it is older.**
  - Added `study1/merge_verdicts.py`: an offline merge in which the newest `at` wins, conflicts are listed, and
    mixed page keys are refused. Its output loads into either page. Self-test and copy test pass.
  - The review pages themselves are unchanged.

## 2026-11-18: Study 1 Phase 2 preparation, measured noise energy per U2 filter (target-independent; owner choice pending)

- **Run:** `study1/noise_energy.py fit` on dev 10 + the former held-out 15. No pair, target or detector output was
  read. Report: `outputs/study1/noise_energy/report.md`.
- **Method:**
  - signal: log luma as the step detector computes it;
  - filters: LoG σ1, LoG σ2, Gaussian gradient σ1;
  - per-intensity-bin 10th percentile of 7×7 window energy over flat pixels;
  - calibrated for correlated noise by simulation, using the same selection and the same quantile.
  - The correlation width σ_c (0.44–0.92 px) comes from the 5×5 / 3×3 residual ratio alone.
- **Result:**
  - **LoG σ1:** the direct measurement equals the correlated-noise model, median ratio 1.07 (per image 0.99–1.45).
    This validates the model.
  - **LoG σ2:** direct 3.71× the model (1.65–15.2). Scene structure dominates, so it is **not usable** as noise.
  - **Gradient σ1:** direct 1.67× (1.20–4.17), partly structure.
- **Coverage:** with the clamp range = kept bins after trimming, the flagged share of usable pixels is 13–97 %. Bright
  bins are mostly dropped, and so is the finest-scale pixel variance on several images (083: 3 / 21 bins).
- **Owner choices pending:**
  - (1) model-propagated energy for all filters, validated by LoG σ1, instead of the direct per-filter measurement;
  - (2) the clamp range: kept bins / all data bins / a non-parametric envelope.
- **[flag] My choices:**
  - gradient scale σ1 (the prompt gives none);
  - LoG not scale-normalised;
  - flat = |∇G1.5 L| ≤ the bin's 25th percentile;
  - 9 px validity margin;
  - window 7×7, q10.
- No target diagnostics were run.
- **Hashes:**
  - `outputs/study1/noise_energy/summary.json`: `3e30a9be5ce24525839a292e14aba0b4b69232490057845fdfdf04eecc2eae85`
  - `outputs/study1/noise_energy/sim_table.json`: `c3bc0c093fb548a6e2f2370269f42f0ecf4e95ca27ff53f8c9259f6d98ce8f24`

## 2026-11-18: Study 1 U2 noise estimates by side, and the D_pat spec change (owner); implementation check (no targets)

- **Energy source (owner):** the validated correlated-noise model, propagated to all three U2 filters, with LoG σ1 as
  the per-image check.
  - The direct measurements of LoG σ2 and gradient σ1 are per-image upper bounds. Any image where the model exceeds
    them is reported.
- **Estimate by side (owner).** U2 fires on S_tex > 0. An underestimate of the dark side's noise, or an overestimate
  of the lit side's, inflates S_tex, so each side gets the estimate whose error pushes U2 towards not firing:
  - **dark side** (luma sign): upper = max(model, per-bin envelope). Only dark-side pixels beyond the data are
    flagged.
  - **lit side:** the model, extrapolated if needed.
  - **D_pat's "both sides textured" test:** the upper bound on both sides.
  - **[flag, mine]** E0 (the untextured floor) = 4 × the image median of the upper estimate. A larger floor
    compresses S_tex towards 0. This replaces 4κ·median σ².
- **D_pat spec change (owner):** the scale ratio is no longer concatenated into the histogram.
  - D_pat = the Hellinger distance between the normalised orientation histograms (12 bins, magnitude-weighted,
    gradient σ1), plus |Δ ln(E_σ2 / E_σ1)| across the two sides as a separate term.
  - Each term gets its own scale from the Phase 2 diagnostic.
  - LoG stays unnormalised.
- **Accepted (owner):** gradient σ1; 7×7 window with q10; `merge_verdicts.py`. The owner will hand over the sub-deck's
  final save to merge with `merge_verdicts.py`, not via "load JSON".
- **Implementation** (`study1/noise_energy.py`: `estimates()`, `check`):
  - **model** = per-bin calibrated finest-scale pixel variance v (interpolated in ln Y / ln v) × the simulated
    filter mean m_f(σ_c). Beyond the data, the two-parameter fit's shape is anchored at the edge bin.
  - **envelope** = the direct per-bin measurement, interpolated; nearest bin beyond the data.
  - **[flag] Bug caught before use.** The first check run used the bare two-parameter v(Y) fit. It drops most bright
    bins and underestimated them by up to about 50×; LoG σ1 check 0.02–0.80. The form was replaced with the
    validated per-bin one, so only the second run stands.
- **Check (25 images, no targets;** `outputs/study1/noise_energy/check.json`):
  - **LoG σ1:** model ÷ direct, per-image median, **0.69–1.01**. Passes.
  - **Model above the direct upper bound:**
    - LoG σ2 on 10 of 25 images (28 of 583 bins); above ×1.5 on 090 (×1.8), acharya_mrudula_079 (×4.55) and
      baskar_akilan_047 (×1.73);
    - gradient σ1 on 23 of 25 images (83 of 583 bins); above ×1.5 on 9 images, at most ×6.32
      (acharya_mrudula_039, Y ≈ 13.6k).
  - Median model ÷ direct over images: LoG σ2 0.27, gradient σ1 0.60.
  - Usable pixels beyond the data (the dark-side flag rate if every pixel were dark): 1.2–10.7 % per image.
- **Open (owner):** where the model exceeds a direct upper bound, the lit-side estimate is a sure overestimate,
  which is the direction that fires U2.
  - Proposal: lit = min(model, direct envelope) for LoG σ2 and gradient σ1.
  - Not applied.
- **Hashes:**
  - `outputs/study1/noise_energy/check.json`: `da0ddff84ebe66a5a34bfbee6b47184f14fe55f05f46ff32584112fba22c2f4e`

## 2026-11-20: Study 1 rule track reopened for the d⊥ channel by owner decision; definitions fixed at 6712b80

- **Scope (owner; Maxwell, weekly meeting 2026-11-20):** test an absolute ISD-perpendicular distance cue d⊥ for the
  material edge detector. The Study 1 material upgrade (U2 / J) and the 118-item precision sub-deck are paused, not
  closed. Code in `dperp/`, outputs in `outputs/dperp/`, report `walkthrough/dperp_report_2026-11-20.md`.
- **Data:** the 46 annotated images with their current frozen labels (dev v2 10, the 15, glossy dev 12, glossy
  confirmation 9), through the existing set configurations. The teammate's new annotations are not read.
  - **[flag]** The glossy confirmation 9 were the blind confirmation set of h29_h35sb (scored once, 2026-11-15). Here
    they are development data, so no glossy confirmation set remains for this cue.
- **Blinding:** printed output and reports carry aggregates only. Per-pair values are only in `outputs/dperp/pairs.csv`.
- **Definitions (fixed at commit 6712b80, `dperp/defs.py`):**
  - Δ = the log-RGB step of the s(4) code path: `importance.pair_s` unchanged for the edge location te; the same
    difference L(te − 8) − L(te + 8) taken per σ-4 log channel with the same sampler. Check: mean(Δ) = s(4) on all
    5,011 pairs (max deviation 4.5e-6); |s(4)| equals the descriptors' w4 exactly.
  - û = the detector's ISD at the located edge point.
    - **[flag]** The detector uses a per-pixel ISD map, not one vector per image. û samples that map bilinearly at
      te, then normalises.
  - d∥ = Δ·û; d⊥ = |Δ − d∥ û|; θ = atan2(d⊥, |d∥|).
  - σ_log(I_dark) = √(2(1 − e⁻²) · mean_c v_c(I_dark)), v_c = (g_c I + r2_c)/I² / (4πσ²).
    - Noise from `common.estimate_noise_robust`; propagation as `pair_s`'s standard error.
    - I_dark = the σ-4-smoothed RGB at the sample point with the lower σ-4 log luma.
  - ε_img = Study 1d's σ_ISD (`study1d.calibrate`, unchanged), pooled over the 46 for images with fewer than 3
    calibration contours.
  - S_A = d⊥; S_B = d⊥/σ_log; S_C = d⊥/√(σ_log² + (|d∥| sin ε_img)²).
  - **Strata:**
    - m pairs: lightness-like when the export's ISD angle (folded) is ≤ 15°, chromatic otherwise. This is the
      scorer's `--m-isd-max` rule and the cut between mconf_decomp categories (4) and (1), applied to all m pairs. 4 m
      pairs have no angle.
    - Images: glossy = the 21 images of the two glossy sets.
- **Phase 0 checks:**
  - Working-default parity: the frozen runner (`glossy_h35sb.run_image`, `check_frozen` first) on the 46.
    - The step − material base equals the frozen detector on 46 of 46 images.
    - h29_h35sb masks equal the stored ones on 34 of 34 images.
    - 3,397 stored per-pair cells match with 0 mismatches; 1,969 stored centre hits match with 0 mismatches.
    - The glossy confirmation 9 have stored masks but no stored cells.
  - ε_img parity: the 25-image calibration reproduces `outputs/study1d/best.json` exactly (25 of 25 images, maximum
    difference 0).
- **Hashes:**
  - `outputs/dperp/pairs.csv`: `cb71bb9c68ab97987ac4142a555985b5ff134d0c28b2e35ca0fcf37f7643a72d`
  - `outputs/dperp/isd_cal.json`: `98732fd49582d438c24ad259cb3f97b9aecc9a05b8de18edff190630a02d2902`
  - `outputs/dperp/p0_default_checks.json`: `f024883d2a33e86e964d73cfae6d6ed8a409c37319eceaf1f096753ed65d92cc`
  - `outputs/dperp/p0_summary.json`: `44af3612df51f2acedeb8acd9fb71cc0b21429e0a07d3454a04736f451a9741f`
  - `outputs/dperp/p0_noise.json`: `c0dee7f0d1ef08ed73261d70d94483ef2dfc6e4846b70a767bf210b8cfe01d7e`

## 2026-11-20: d⊥ study, Phase 0 review: rulings and design changes (owner)

- **Phase 0 approved.**
- **Rulings:**
  1. **ISD:** the per-pixel map sampled at the pair's crossing point is primary (definition at 6712b80).
     - The crossing point of Δ is s(4)'s located edge te, the centre of Δ's two sample points. For i/b pairs te equals
       the descriptor's edge_pos. For m pairs edge_pos is the located material boundary, and Phase 1 reports how often
       the two differ by more than 2 px.
     - **Sensitivity:** û = the component-wise median ISD over the pair's edge zone, normalised. Pooled Phase 1
       results are reported both ways.
  2. **z:** Study 1b's z (`study1b_cues._one`, unchanged). It must first reproduce `outputs/study1b/cues.json` on the
     25, then is computed for the 21 glossy images.
  3. **Current statistic:** the stored `fine_D` (maximum fine-pass D over the edge zone) is primary. fine_D at the
     crossing point is also reported.
  4. **Lightness-like stratum:** the export's angle ≤ 15° definition is kept.
     - Every within-stratum contrast of θ, S_A and S_C is marked partly circular.
     - Pooled results are primary; strata are descriptive.
  5. **All 46 images are dev.** The ~54-image fresh set is the only confirmation for this cue. The teammate's
     annotations are not read.
  6. **adke_neel_037:** nothing is dropped.
     - Every pooled result is reported with and without it, as a sensitivity only, never used for selection.
     - Also reported: its ISD direction vs the pooled ISD, and its working-default recall.
  7. **Parity report terms:** "centre form" was not the continuous form. Centre form = a detection within 1 px of the
     A–B segment. The continuous form (mean 1 − w_illum over the edge zone; m side only at zone pixels whose nearest
     detection is on a contour ≥ 16 px) was already reported, in the columns "relax i+b, continuous" and "relax m
     long, continuous". Both stay.
- **Design changes (owner):**
  - **S_B dropped.** At scale 4 the noise is negligible, so S_B is only d⊥ rescaled per image.
  - **Allowance ablation added.** D(α) = the current statistic with α (0.06 in D_mu) replaced in both the fine and
    the coarse pass; everything else is unchanged. α = 0 is Maxwell's minimal change.
    - Implementation: `study1/material_u1.material_h29(img, isd, alpha)`, which is bit-exact with the frozen
      functions at α = 0.06 (Study 1 Phase 0 parity).
    - **[flag, mine]** H35-SB keeps its own frozen α = 0.06 (walkthrough_h35), because "everything else unchanged".
- **Phase 1 statistics** (each the maximum over the pair's edge zone unless stated; zone = segment band ±1 px within
  2 px of edge_pos, as `walkthrough.py:567`):
  - D(0.06) = stored fine_D (also at the crossing point), D(0.03), D(0), D_mu(0) without D_tex, raw d⊥, S_A, S_C, θ
    and z.
  - D(α) and D_mu(0) are recomputed from the fine pass's per-orientation dmu, dpar, T and D_tex
    (`material_u1.boundary_strength(keep_all)`). The recomputed D(0.06) must equal the stored fine_D.
  - **[flag, mine] raw d⊥** = the maximum over orientations of the half-disk dmu, then over the zone. The detector's
    own returned `dmu` is taken at the best-D orientation, which is not a d⊥ statistic on its own.
  - S_A, S_C and θ are single values at Δ (scale-4 step at te), not zone maxima.
- **[flag, mine] Phase 1 statistical conventions:**
  - One common pair set: pairs where every statistic is defined. The numbers dropped (z undefined, empty zone) are
    reported.
  - Image bootstrap: 2000 draws, seed 0, images resampled with multiplicity.
  - Partial AUC: mean TPR over i/b flag rate 0–0.2 (trapezoid ROC, |s(4)|-weighted or unweighted).
  - t\*: the smallest threshold whose weighted i/b share above it is ≤ the share D(0.06) > 2 flags. It is re-solved
    in each replicate; the achieved share is reported.
  - The d⊥ floor comes from random flat segments: per image 100 segments, at the image's median pair length and a
    random orientation, with no raw-step pixel within 6 px. Δ is computed by the same `pair_vector`.

## 2026-11-20: d⊥ study, Phase 1 results (pair level; report `walkthrough/dperp_report_2026-11-20.md` §Phase 1)

- **Checks:**
  - z reproduces `outputs/study1b/cues.json` on 1,969 of 1,969 pairs of the 25 (maximum difference 0). z is defined
    on all 5,011 pairs.
  - The recomputed D(0.06) fine map equals the frozen fine pass on 46 of 46 images.
  - The stored fine_D equals the float16 rounding of the recomputed value on 5,011 of 5,011 pairs. The walkthrough
    cache stores the fine pass as float16 (`walkthrough.py:64`). Recombining the per-orientation float32 arrays is
    not exact, so each α gets a full fine pass.
  - Common set: all 5,011 pairs; no edge zone is empty.
- **Results** (pooled, |s(4)|-weighted, primary):
  - S_A vs the current statistic: ΔAUC −0.056 [−0.100, −0.013]; ΔpAUC −0.139 [−0.223, −0.035]; matched m catch
    −0.043 [−0.096, +0.016].
  - D(0): ΔAUC −0.024 [−0.060, +0.016]. Unweighted: −0.065 [−0.088, −0.039].
  - D(0.03): +0.003 [−0.020, +0.032].
  - θ: +0.018 [−0.010, +0.047].
  - z: −0.066 [−0.145, −0.001].
  - The ISD choice (crossing point vs zone median) and adke_neel_037 change nothing material.
  - At fine level, D(0) > 2 flags 0.82–0.93 of i/b pairs across the |d∥| tertiles, against 0.38–0.48 for D(0.06).
- **[flag, for owner]** On 43% of m pairs, the s(4) edge te lies more than 2 px from the located material boundary,
  so Δ is measured off the boundary on those pairs. A label-free sensitivity variant (S_A maximised over positions
  along the segment) is proposed and not run.
- **Hashes:**
  - `outputs/dperp/pairs.csv`: `75c899b2193ba327a832600bbe9f355268d8a7f29aa2658ef9b544556402b067`
  - `outputs/dperp/p1_results.json`: `9cca34068a814d626a979648550c8a0e6994f406c3174981d8dddcbee4d5a9d1`
  - `outputs/dperp/p1_floor.json`: `8d2d9ebbcb6c478c842ee4192414466aacfbafa93b085550a5a46e5a82004e60`
  - `outputs/dperp/p1_z_check.json`: `a873c3c1c090399376283b67101c73a8213f871a250109c45222e1f40348ade4`
  - `outputs/dperp/p1_stats_check.json`: `caf8efb6595345bd2cbf03bf4f6852109c7ea5f049a1bd593c3b3ecac50fd79f`

## 2026-11-20: d⊥ study, Phase 1 review (owner), Phase 1 addendum, Phase 2 pre-specified arms; exploratory grids shown

- **Owner rulings:**
  1. Placement check before Phase 2. Label-free and for all pair types: S_A_seg (the maximum d⊥ of the scale-4 step
     along the whole segment) and D(0.06) segment max. Report AUC, pAUC, and ΔAUC vs both current forms.
  2. Pointwise comparison at i/b flag rates 1 / 2 / 5 / 10 / 15 / 20%, plus ROC curves with pointwise bands and the
     stated crossings. S_A may be called negative at every threshold only if every pointwise difference is negative.
  3. The chromatic and lightness-like strata are reported in the pooled format.
  4. The α = 0 / α = 0.03 arms are run regardless of Phase 1. The exploratory S_A channel includes the OR mode.
  5. **θ is added as an exploratory Phase 2 channel** (REPLACE and OR; same grid and LOIO with nested bootstrap).
     It is **post hoc, selected from Phase 1, and not adoption-eligible on dev alone.**
  6. All exploratory grids (S_A, θ, re-tuned current) are shown in absolute units before any run.
- **Phase 1 addendum** (`dperp/p1b.py`; report §Phase 1 addendum):
  - Placement does not explain S_A's deficit: S_A_seg AUC 0.751, S_A 0.753.
  - Like-for-like, S_A_seg vs D(0.06) segment max is +0.018 [−0.033, +0.070].
  - S_A's point-estimate ROC lies below D(0.06)'s everywhere (no crossing). All six pointwise differences are
    negative. The weighted CIs exclude 0 at 1–10%; the unweighted at all six.
  - θ crosses D(0.06) six times, and none of its six weighted pointwise differences excludes 0.
  - [Note] The palette validator could not run (no node). The figure uses the reference palette's documented,
    pre-validated slots 1–4, with direct labels and tables.
- **Phase 2 pre-specified arms** (`dperp/p2.py`; the α = 0.06 arm equals the working default on 46 of 46 images):
  - **PRIMARY α = 0: not adopted.** Pass/fail D(0.25) −0.072 [−0.107, −0.042]; D(0.5) −0.026 [−0.072, +0.019].
    Recall −0.118, confusion −0.183, lightness-like confusion −0.278.
  - **SECONDARY α = 0.03: not adopted.** D(0.25) −0.009 [−0.026, +0.008]; D(0.5) +0.014 [−0.010, +0.039].
  - The continuous form agrees on both arms.
- **Exploratory grids** (pooled, |s(4)|-weighted i/b rates 1 / 2 / 5 / 10 / 15 / 20%):
  - S_A: 0.99812, 0.67179, 0.42905, 0.29592, 0.22779, 0.17543.
  - θ (rad): 0.63421, 0.27579, 0.14834, 0.10154, 0.083549, 0.072277.
  - D(0.06): 16.562, 13.164, 8.6328, 6.2266, 4.6797, 3.8086.
  - **Not run; awaiting approval.** Proposed per-pixel channel definitions and the "add t = 2 to the re-tuned grid"
    flag are in the report §2.2.
- **Hashes:**
  - `outputs/dperp/pairs.csv`: `cd51c4c01a257a0fc0cc37936b3369a056ec2329a157072f911d2919c77964c6`
  - `outputs/dperp/p1b_results.json`: `30f2a401c9dc008cb0af2fb5fc6389186dfafb510a7c3eb2beaac530becb8df9`
  - `outputs/dperp/p2_a0.json`: `004ade6749a2ef67a03a5676b9e72c22cef3a79abc5552c651c8a0c8f4281344`
  - `outputs/dperp/p2_a003.json`: `582dbe7d957819a4288cc2aff2837c99e520587ba412880b7163cacbcc955992`
  - `outputs/dperp/p2_grids.json`: `013dc9d558b3b41a715f70f0e04595dfa6b4661e8bd89b74be308ca5918521b4`
  - `outputs/dperp/arms/a006/summary.json`: `6a11933a0ee37a2b42c787ffdfa141c58ec49562f73111532136af8749a68a07`
  - `outputs/dperp/fig/roc_pooled_w.png`: `fafd6434c0ae0293287dab279111623d213c8be2eb965fab13df3befd972ab6f`

## 2026-11-20: d⊥ study, Phase 2 review (owner): reframe; S_A channel primary; extended grids (recorded before the run)

- **Relabel (owner).**
  - Maxwell's cue is the absolute ISD-perpendicular distance d⊥ alone (S_A); α is irrelevant to it.
  - The α = 0 and α = 0.03 arms are the **incumbent shadow-allowance ablation**, not a test of Maxwell's cue.
  - Pre-specified outcome: **not adopted at λ = 0.25** (α = 0: D(0.25) −0.072 [−0.107, −0.042]; α = 0.03: −0.009
    [−0.026, +0.008]). Nothing more is recorded for them.
  - The earlier entry's wording "PRIMARY / SECONDARY" for these arms is superseded by this label. The report §2.1
    now carries the outcome only.
- **Primary test of Maxwell's cue = the S_A channel at detector level.**
  - **REPLACE (primary):** S_A is the only material statistic. Fine-pass S_A > t, confirmed by coarse-pass S_A > t
    at the detector's coarse scale. No D, D_tex, texture scaling, allowance or D ≥ 8 skip.
  - **OR (secondary):** H29 material ∪ the gated S_A pixels.
  - Then the detector's own cleanup / minimum-size rule, H35-SB, subtraction and the soft map.
  - Selection per mode: LOIO over the grid by pass/fail D(0.25). Out-of-sample D(0.25) with a nested image bootstrap
    (selection redone per replicate).
  - Adoption: lower bound > 0. Pass/fail is primary, continuous is the required secondary, D(0.5) is robustness.
    Confirmation on the ~54 fresh images comes before any default change.
- **Fair baseline:** the re-tuned current statistic, changing only H29's fine-pass threshold, with the same grid and
  LOIO.
- **θ:** the same channel structure. Exploratory, post hoc from Phase 1, not adoption-eligible on dev alone.
- **Extended grids** (shown before the run; |s(4)|-weighted i/b rates 1 / 2 / 5 / 10 / 15 / 20 / 30 / 43%;
  `outputs/dperp/p2_grids.json`):
  - S_A: 0.99812, 0.67179, 0.42905, 0.29592, 0.22779, 0.17543, 0.12467, 0.089221.
  - θ (rad): 0.63421, 0.27579, 0.14834, 0.10154, 0.083549, 0.072277, 0.052046, 0.036653.
  - Re-tuned D(0.06): 16.562, 13.164, 8.6328, 6.2266, 4.6797, 3.8086, 2.8281, **2 exactly** (the frozen threshold;
    it flags 43.2% of i/b pairs at pair level).
- **[flag, mine] Channel implementation** (`dperp/p2x.py`):
  - **Per-pixel statistic:** at 8 orientations (the detector's convention), Δ_o(x) = σ-smoothed log channels at
    x − 2σe_o minus x + 2σe_o, with û(x) the per-pixel ISD map.
    - S_A(x) = max_o d⊥, oriented at the argmax.
    - θ(x) = atan2(d⊥, |d∥|) at o\* = argmax_o |Δ_o|.
  - **Fine pass:** full resolution, σ 4.
  - **Coarse pass:** the detector's coarse scale, i.e. half resolution (INTER_AREA image and ISD), σ 6 (the
    detector's fine : coarse radius ratio, 4 : 6). Maps are upsampled as the detector does.
  - **Cleanup (the detector's own rule):**
    - fine: NMS along the orientation, statistic > t;
    - support: the 7×7 dilation of the coarse edges, where coarse edges = coarse NMS pixels with statistic > t in
      8-connected pieces ≥ 10 px;
    - then fine pieces < 10 px dropped. This is the min_len 10 and snap 3 of `material_edges.detect`, and the
      candidate ∧ support, length ≥ 10 rule of `candidates_v2.material_h29`.
  - **θ's ridge** for NMS is |Δ_o\*|, because θ has no ridge of its own.
  - The coarse threshold equals the fine one (a single t; the detector's coarse hysteresis 2 / 4 has no S_A
    counterpart).
  - **Re-tuned current:** `material_h29` with only its fine lo replaced. Parity at t = 2: material and illumination
    equal the working default on 46 of 46 images.
  - **Unit check:** the per-pixel fine S_A maximised over a pair's edge zone is about 1.23× the pair S_A (median ratio;
    Spearman 0.88). For θ it is 1.12× (Spearman 0.92). So pair-level grid thresholds flag somewhat more at pixel
    level.
  - **LOIO tie-break:** the lowest grid index (the strictest threshold) wins ties.
- **Like-for-like pointwise** (`dperp/p1c.py`): S_A_seg vs D(0.06) segment max, alongside S_A vs D(0.06) zone max, at
  1–43%, pooled and per stratum, weighted and unweighted.

## 2026-11-20: d⊥ study, Phase 2 results: Maxwell's cue as a detector channel (report §2.3, §2.4)

- **Primary, S_A REPLACE: not adopted.** Out-of-sample pass/fail D(0.25) −0.022 [−0.044, −0.002]; continuous −0.017
  [−0.038, +0.002]; D(0.5) −0.085 [−0.112, −0.066].
  - LOIO picks the 20% point (t = 0.175) for all 46 images. Selected on dev: t = 0.17543.
  - vs the re-tuned current: −0.007 [−0.043, +0.007].
- **Secondary, S_A OR: not adopted.** Out-of-sample D(0.25) −0.003 [−0.007, +0.002]; D(0.5) −0.002 [−0.006, +0.005].
  - Selected on dev: t = 0.29592.
  - vs the re-tuned current: +0.012 [−0.013, +0.015].
- **Fair baseline, re-tuned current: not adopted.** Out-of-sample D(0.25) −0.014 [−0.017, +0.011]. Selected on dev:
  t = 8.6328 (5% point).
- **θ (post hoc; not adoption-eligible on dev alone):** REPLACE −0.024 [−0.046, −0.004]; OR −0.002 [−0.003, +0.003].
  The only in-sample arm with a D(0.25) lower bound above 0 is θ OR at 2%: +0.0009 [+0.0003, +0.0017].
- **[flag] Volume.** The pair-calibrated grid puts the S_A and θ channels at 1–18% of H29's base-material volume,
  so REPLACE mostly removes material (confusion +0.25).
  - The coarse confirmation is not misaligned (taiwei_cui_083: S_A 12% vs the incumbent's 15.5% of fine ridge pixels
    within 3 px of the coarse edges).
  - A volume-matched REPLACE point is outside the grid. Owner's call; not run.
- **Like-for-like pointwise:**
  - S_A_seg − D(0.06) segment max: no CI excludes 0 in any weighted scope. Some lie below 0 unweighted (3 of 8
    pooled, 3 of 8 chromatic, 1 of 8 lightness-like). None lies above 0.
  - The zone form is below 0 at every rate in 4 of 6 scopes.
- **Fixed during the run:** none. All parity checks passed first time (re-tuned t = 2 on 46 of 46 images).
- **Hashes:**
  - `outputs/dperp/pairs.csv`: `74ad4ab0f2b9344c59a4b903cce6e5145d2fd638a4a91ce7c0eaafe25de23d1a`
  - `outputs/dperp/p2_grids.json`: `d8e446e5bb85c0041b50d607f6b0c6f91ffb8ecaaf9f56bf489942f9225e4521`
  - `outputs/dperp/p2x_check.json`: `eb64599673611eca472bcd97ef9340e4d4dc8767216aa58a3cb1e9b661528062`
  - `outputs/dperp/p2x_run.json`: `7c9a3ef86352dbe52bfaaadc003c0523baa34ecf367185ae4bd983bf06114388`
  - `outputs/dperp/p2x_results.json`: `8c5a44d14ad80614edc41f58dba83ddaeadc3e2620fa46f784e60d446da7aebe`
  - `outputs/dperp/p1c_results.json`: `5badefdc0780c9ca7dc2109301af27b11ba9276672cf022a3beda242ea0f72f5`
  - `outputs/dperp/fig/d025_vs_threshold.png`: `f91062d36232c786e7de153f359abf190f53427ac7e84e4f6ea4985065966b3e`

## 2026-11-20: d⊥ study, Phase 2 follow-up (owner): catch-and-price, λ-free reporting (not a closing entry; report §2.5)

- **Owner instructions:**
  - Phase 3 and any closing entry are held until this is reported.
  - Catch-and-price for S_A OR and REPLACE at all 8 grid points, plus a volume-matched REPLACE point (post hoc
    sensitivity, not adoption-eligible).
  - λ-free reporting (break-even λ, D(λ) on [0, 2], W_m and W_ib) for every Phase 2 arm. λ = 0.25 stays the recorded
    primary; no arm is re-decided at another λ.
  - Per-stratum pointwise tables.
  - No freeze, no power run, and the ~54 fresh images are not touched.
- **[flag, mine] The volume-matched point is not reachable.**
  - S_A REPLACE base material is ≤ 211,363 px over the 46 even at t = 0.002, against H29's 882,184.
  - The cap is the coarse confirmation: ungated fine S_A ridges total 875,624 px at t = 0.089.
  - In its place I ran the maximum-volume point, t = 0.002, labelled "post hoc sensitivity, not
    adoption-eligible": pass/fail D(0.25) −0.031 [−0.054, −0.007].
- **Facts recorded:** W_ib = 3,518.7, W_m = 1,605.8, so λ = 0.456 κ.
  - Break-even λ (pass/fail): α = 0: 0.64 [0.43, 1.07]; α = 0.03: 0.35 [0.19, 0.66]; S_A REPLACE at 20%: 0.16
    [0.07, 0.25] (D > 0 below it); S_A OR at 10%: 0.39 [−0.08, 2.11].
  - S_A OR's newly lost m pairs = 0 at every grid point (pass/fail).
- **Hashes:**
  - `outputs/dperp/pairs.csv`: `bbd78ed36ef7d87cdf26fc8d5d6e88e5323ab32dd4db9018a97ec4e7bf567d17`
  - `outputs/dperp/p2y_vm.json`: `e96a4e7bf8c6926361b1b358dc9f92baa7cac58aea66b2b13c06d2ea35e81e44`
  - `outputs/dperp/p2y_catch.json`: `abae7a46ecb4919d7eacc31b5b1783b3979b8b66a6c501926d2b48710857f5d2`
  - `outputs/dperp/p2y_lam.json`: `ee89d8306e87189ced90ebc788261beabe54ddb19110946dd485bb20a58fb429`
  - `outputs/dperp/fig/d_lambda.png`: `953006efff248140764ffcf4465e159b3d5cd62e5ecc2e2d441b7c6fca596eb8`

## 2026-11-20: d⊥ study CLOSED (owner decision)

- **S_A (Maxwell's absolute ISD-perpendicular distance cue) is not adopted**, neither as the default material channel
  nor as an added channel. The material detector stays unchanged: working default H29 + H35-SB.
  - Out-of-sample pass/fail D(0.25): REPLACE −0.022 [−0.044, −0.002]; OR −0.003 [−0.007, +0.002].
  - Break-even λ: REPLACE 0.16 [0.07, 0.25] (D > 0 only below it); OR 0.39 [−0.08, 2.11] (unstable).
- **Caveat:** REPLACE was tested with a fine + coarse S_A gate and no skip analogue. Its material volume is capped at
  211k px against H29's 882k. A skip-analogue arm was not run, by owner decision.
- **Incumbent shadow-allowance ablation (not Maxwell's cue):** α = 0 and α = 0.03 are not adopted at λ = 0.25.
  - Break-even λ 0.64 [0.43, 1.07] and 0.35 [0.19, 0.66], recorded for the open λ question.
  - Conversion: λ = 0.456 κ (W_m / W_ib over the 46), so λ = 0.25 ≈ κ 0.55.
- **θ:** post hoc, not supported out of sample.
- **Frozen records** (`frozen_drafts/dperp/`, each labelled "not adopted"):
  - S_A REPLACE, t = 0.17543;
  - S_A OR, t = 0.29592;
  - θ OR at the 2% point, t = 0.27579 ("post hoc, not supported out of sample").
  - The channel code stays flag-gated and default off; no production path imports `dperp/`.
  - `dperp/freeze.py verify` reproduces all three records bit for bit on all 46 images (base material and
    illumination), and the mask hashes match.
  - No power estimate.
- **The ~54 fresh images were not spent.**
- **ISD-error statement** (owner wording, replacing my earlier flag at the owner's instruction in the review of the
  closing commit; also in the report's paragraph for Prof. Maxwell): A shadow's d⊥ is not zero, and has two parts.
  For a typical shadow it sits at a roughly depth-independent floor: median 0.059–0.092 across depth quintiles
  (r = 0.12 pooled, 0.09 within images), comparable to the 90th percentile on flat, edge-free surfaces (0.086). On top
  of that, ISD error adds a depth-proportional part, visible mainly in the deep tail: the 75th percentile rises from
  0.11 to 0.21 across depth quintiles. The measured per-image ISD scatter (ε ≈ 3.3°) bounds this part rather than
  being typical: 65% of shadow pairs sit below |d∥|·sin ε. On untextured surfaces the incumbent's threshold already has
  this two-part form, d⊥ ≥ 0.06 + 0.06|d∥|: a constant floor plus a proportional allowance at an angle of 3.4°, about
  ε. In the allowance ablation (not Maxwell's cue), removing the proportional term costs recall most on the deepest
  shadows (−0.077, −0.104, −0.141 by tertile). A single absolute d⊥ threshold cannot fit both parts at once.
- **frozen/README.md:** the status table gains a row for `frozen_drafts/dperp/` (not adopted), at the owner's
  instruction. That file is not under any MANIFEST hash.
- **Study 1 status:** the d⊥ reopening is closed. The rule track is paused again, and the precision review (dev
  sub-deck, 118 items) resumes where it stopped. Nothing in its storage or files was touched during the d⊥ study.
- **Hashes:**
  - `frozen_drafts/dperp/MANIFEST.json`: `9f49b03217879c6ac2c104167eea9ee8591187932921c00f4c9187a34fecfdaf`
  - `frozen_drafts/dperp/params.json`: `627865f1ff0cd2b4a9c0c319cda3ad6b070f753f0914a441149f457fe899cf5c`
  - `outputs/dperp/freeze_verify.json`: `b5d91f2a33ea166fb5785adf9220a25c844ea2647b710f116d6702664c2451af`
  - `outputs/dperp/pairs.csv`: `bbd78ed36ef7d87cdf26fc8d5d6e88e5323ab32dd4db9018a97ec4e7bf567d17`

## 2026-11-20: d⊥ study, shadow statistics on i only (owner ruling); gap check for reviving Maxwell's cue (criterion recorded before computing)

- **Owner ruling:** every descriptive or mechanism statement about shadows uses i pairs only. Recall and D(λ) keep
  their frozen i/b definition, and the Phase 2 outcomes stand.
  - The report's paragraph for Prof. Maxwell now uses the i-only figures (owner-approved wording, including
    "depth-dependent part" and the closing sentence on overlap in d⊥ and separation by angle).
  - The ISD-error statement in the closing entry above keeps the i/b figures it was written with. The report
    paragraph supersedes it.
- **Gap-check criterion** (owner, recorded before any computation):
  - A gap exists for a class if the |s(4)|-weighted 90th percentile of S_A on i pairs is below the weighted 10th
    percentile of S_A on that class's precision-failure m pairs, with the 95% image-bootstrap CI of
    (p10_fail − p90_i) above 0.
  - **Precision-failure m pairs:** m pairs relaxed by the working default under the pass/fail confusion definition,
    `def_wrel_long` = 1 in `outputs/dperp/pairs.csv`.
  - **Classes:** lightness-like failures, chromatic failures, all failures. All m per stratum are reference only.
  - Aggregates only (the review is blind); no detector runs.
  - **If no class meets the criterion, the d⊥ study stays closed.** If one does, stop and report.
- **[flag, mine] Conventions:**
  - Weighted quantiles as in `dperp/desc_class.py` (midpoint cumulative weight).
  - Image bootstrap: 2000 draws, seed 0, images resampled jointly for i and the failure class.
  - θ is computed the same way and labelled descriptive. The fine t grid is 400 values, geometric over the pooled
    range.
  - "Best t at i share ≤ 5% / 10%" = the smallest grid t whose weighted i share above it is ≤ the cap, which
    maximises the failure share subject to the cap.

## 2026-11-20: d⊥ gap check result: no gap; the d⊥ study stays closed

- **Result** (criterion in the previous entry; `dperp/gapcheck.py`; report "Gap check for reviving Maxwell's cue"):
  **no class meets the criterion.** p90 of S_A on i pairs is 0.265.
  - Lightness-like failures (522 pairs, 43 images): p10 0.033; p10 − p90_i = −0.232 [−0.358, −0.138].
  - Chromatic failures (95 pairs, 26 images): p10 0.095; −0.169 [−0.304, −0.062].
  - All failures (617 pairs): p10 0.034; −0.231 [−0.356, −0.137].
- **Consequence:** the d⊥ study stays closed, as pre-declared. Nothing is revived and the working default is
  unchanged.
- **θ (descriptive only):** no class meets the analogous criterion either. Chromatic failures come closest: −0.036
  [−0.095, +0.040].
- **Hashes:**
  - `outputs/dperp/gapcheck.json`: `c40b470a2615562bf1706606c5655e3760830db65b2eb06d6f6e0b0b2a29733c`

## 2026-11-24: Dev sub-deck review: merge, Phase A corrections, type-conditional mapping (recorded before reading raw types or key.json)

- **Inputs** (Study 1 dev sub-deck, 118 items):
  - The owner's CSV export `precision_review_dev_sub_2026-11-23T23-56-00.csv` was converted to the page JSON by
    `study1/subdeck_verdicts.py`. The round trip back to CSV is byte-identical; both files are kept.
  - Merged by `study1/merge_verdicts.py` (newest verdict wins) with the `review_dev` saves
    `…2026-11-24T00-13-42.json` and `precision_review_dev_2026-11-24T19-05-40.json` →
    `outputs/study1/review_subdeck/verdicts_merged_v2.json`.
  - All 118 items have exactly one verdict. R-dev-001 is the only record that changed from the first merge: label
    "unsure" → "material + geometry" (owner re-review; `at` 2026-11-14T07:10Z → 2026-11-24T18:44Z).
  - The 9 older `review_dev` records outside the deck are excluded.
- **Phase A corrections (owner):**
  - The m → i list and "every deck item is an m pair" are withdrawn.
  - The sub-deck's controls were drawn from `review_dev`'s non-target items, which hold both Study 3 cases (m) and
    Study 3 matched controls (i pairs; `precision_char.py:24`).
  - **So Phase A's blind counts mix m cases and i controls.** The 31-item read-only check (owner-approved) found the
    30 cast-shadow / shading items to be raw type i.
- **Type-conditional mapping (owner):**
  - **m pair:**
    - true material → confirmed m, should not relax;
    - material + geometry → indifferent if geom_v1_1 covers the edge zone, else should not relax (sensitivity S1:
      treated as b, should relax);
    - cast shadow / shading → m → i candidate, should relax;
    - unsure / blank → unresolved.
  - **i pair:**
    - cast shadow / shading → confirmed i, should relax;
    - true material → i → m candidate, should not relax;
    - material + geometry → indifferent if geom_v1_1 covers the edge zone, else i → m candidate (sensitivity S1:
      treated as b, should relax);
    - unsure / blank → unresolved.
  - **Either type, overriding the above in this order:**
    1. groove = yes → should not relax (075 narrow-seam ruling; TAXONOMY P-SEAM).
    2. Thin shadow → indifferent.
    3. Relaxed only by contours < 16 px → indifferent (frozen detections).
  - **R-dev-304:** unresolved. Sensitivity S2 both ways: b / should relax, and should not relax.
  - **R-dev-001:** material + geometry.
  - The blind verdicts are used as given; nothing is re-inspected after unblinding.
- **[flag, mine] Definitions used:**
  - **Thin shadow:** DECISIONS.md mentions R-THIN without a definition. The project's definition is TAXONOMY.md
    ("R-THIN: thin band… band width < about 2σ*"), implemented as `walkthrough.thin_of` (|s(8)|/|s(2)| < 0.4, or a
    fitted band width < 8 px where |s| attenuates).
    - A thin *shadow* is `thin_of` true **and** descriptor polarity "dark band" (H31: thin dark bands are
      shadow-like).
  - **geom_v1_1 covers the edge zone:** descriptor `geom_zone` (geom w < 0.5 at some edge-zone pixel; the mconf_decomp
    "covered" rule).
  - **Frozen detections:** the working default h29_h35sb (`outputs/dperp/default`, Phase 0 parity).
    - "Relaxed only by contours < 16 px" = wrel = 1 and wrel_long = 0. It applies to should-not-relax items only.
  - **Inclusion probability π:**
    - Study 1 targets (59) are all reviewed: π = 1.
    - Sub-deck controls: 59 drawn uniformly (seed 0) from the 320 `review_dev` non-target items: π = 59/320.
    - Weights are |s(4)| / π.
  - **Extrapolation:** correction rates come from blind non-anchor items only, by raw type, and are applied only to
    the unreviewed items of the sampled population (the 320 non-target `review_dev` items).
    - i rates apply only to the matched-control population.
    - Nothing is applied to pairs outside the reviewed populations, or to anchors.
  - **Metrics:** dev v2, working default, |s(4)|-weighted.
    - Weight rule: recall = wrel over should-relax items; confusion = wrel_long over should-not-relax items.
    - Zone rule: confusion = relaxed at an edge-zone pixel where geometry does not relax (cells `harm`); recall =
      centre hit.
    - Indifferent items are excluded from both. Unresolved items keep their frozen label (primary).
  - **Previously unblinded** (every result reported with and without them):
    - the anchors;
    - the failure-walkthrough pairs on 070, 075 and 084 (pairs listed in `walkthrough/taiwei_cui_0{70,75,84}.md`;
      includes R-dev-304);
    - taiwei_cui_076 t = 1794166675999;
    - R-dev-254, R-dev-127, R-dev-077.
- **Reporting statement (replaces the earlier one):** i → m was measured on matched i controls only; i pairs outside
  that population were not reviewed.

## 2026-11-24: Dev sub-deck review, Phase B results (`walkthrough/study1/subdeck_review.md`)

- **Deck:**
  - 88 m: arm A 40, arm B 35, anchors 12, and R-dev-379.
  - 30 i: Study 3 matched controls.
  - Blind set: 84 non-anchor items (54 m, 30 i). 34 previously unblinded items are reported alongside.
- **No label-type correction**, primary and every sensitivity. m → i: 0 of 54 blind m cases (0 of 88 with the
  unblinded items). i → m: 0 of 30 blind i controls.
- **Status shares, primary** (|s(4)|/π-weighted, 95% image bootstrap):
  - i controls: should relax 0.869 [0.631, 1.000]; indifferent 0.131 (thin shadows).
  - m cases: should not relax 0.346 [0.113, 0.706]; indifferent 0.613 [0.214, 0.881] (17 geometry-covered material
    + geometry, 7 relaxed only by contours < 16 px, 1 thin shadow); unresolved 0.041.
- **labels_v2** (`outputs/study1/phaseb/labels_v2/`, with a diff log; frozen labels untouched): 0 type changes, 41
  indifferent, 2 unresolved. Sensitivity columns: S1 makes 3 m pairs b; S2a makes R-dev-304 b.
- **Corrected dev metrics** (working default): every change within ±0.03, every CI including 0.
  - Weight-rule confusion 0.253 → 0.240 (Δ −0.013 [−0.051, +0.020]).
  - Lightness-like confusion 0.384 → 0.370.
  - Recall 0.951 → 0.950.
  - The change comes only from indifferent exclusions.
- **Phase 1 lightness-like AUCs on labels_v2:** unchanged (|Δ| ≤ 0.002).
- **Discovery** ("brighter side brighter than any sunlit surface of the darker material"): yes on 0 of 30 i
  controls, and on 25 of 40 lightness-like m cases (0.518 [0.192, 0.902]).
- **Hashes:**
  - `outputs/study1/review_subdeck/verdicts_merged_v2.json`: `5eb42914319aa4f1128d26718aea5c5125c7f3df845b30c44962c00c083f06b3`
  - `outputs/precision_char/review/exports/precision_review_dev_2026-11-24T19-05-40.json`: `d8db020f6bf749e0ba2c2766f24500d8e912eb30ca5310aec7ec9168e7390d0f`
  - `outputs/study1/phaseb/results.json`: `39b9c1ddc8a0a5a4908887a108349c3c7c40d19abb5305726c75bb2a06f629ac`
  - `outputs/study1/phaseb/auc_labels_v2.json`: `171640d0214669e9896ce811f497900d06a00920d663817d87fc5a0fd8d86ca2`
  - `outputs/study1/phaseb/labels_v2/frozen_v2_pairs_labels_v2.csv`: `3a4046b393d97be37cdb97a456cff2246c04840efc266bed63566d9fb7ce39b3`
  - `outputs/study1/phaseb/labels_v2/diff_log.csv`: `dbb388adbffe0f985b2fec0feda7c6b5b8ea23e67a273e5bcdb14b99d66e70fd`

## 2026-11-24: Precision review closed (owner)

Precision review (dev sub-deck, 84 blind items): no label errors (m → i 0/54, i → m 0/30; 95% upper bound ≈ 3.6%).
Measured colour-blind harm stands; no re-estimation. Remaining harm is lightness-like; chromatic failures are almost all
indifferent. review_15_subset40 parked, not opened.

Study 1 leads:
1. Non-local brightness-bound cue (reviewer-judged yes on 0/30 i, 25/40 lightness-like m; partly tautological on i,
   same-reviewer judgement), deferred until the material-linking layer exists.
2. Seam/band structure, in discovery on dev only.

No rule track reopened.

- **[note, mine] The bound's basis:** ≈ 3.6% is the rule-of-three 95% upper bound on the pooled 84 blind items
  (3/84). Per class: 0/54 → 5.6% and 0/30 → 10% (rule of three); Clopper–Pearson 6.6% and 11.6%.
- **Verification** before closing: the deck composition re-derived from key.json, the sub-deck key, the frozen labels
  and the merged verdicts matches `walkthrough/study1/subdeck_review.md` and `subdeck_review_tables.md` exactly. No
  fixes were needed.

## 2026-11-24: Seam/band lead closed (discovery, dev; not adoption-eligible) (owner)

Seam/band lead closed (discovery, dev): automatic band detection finds 8/25 grooves; none has matched flanks (flank
|Δ| 0.37–1.12) — grooves here are material boundaries with a groove, not seams on one surface; 'band with matched
flanks → no relaxation' costs recall (−0.007 at 0.086, −0.017 at 0.363) with no confusion gain.

Threshold note: 0.086 is the flat-surface d⊥ p90; the |Δ| p90 is 0.363 (reported as sensitivity).

Measuring D flank-to-flank lowers the incumbent's D on lightness-like m (share D > 2: 0.72 → 0.37).

- **[note, mine] "No confusion gain":** exactly 0 at 0.086. At the 0.363 sensitivity, confusion falls by 0.0037
  [−0.0068, −0.0012] (lightness-like −0.0059), at about 4.7 points of recall per point of confusion.
- **Scope:** read-only, the 46 dev images; Part B (reviewer-judged signature tables, the panel's widths) and Part C
  (band detection, flank-to-flank step, the 25 groove items, the matched-flank rule). Both are discovery, not
  adoption-eligible. No rule adopted.
- **Code (committed):** `study1/disc_signatures.py` (Part B), `study1/disc_bands.py` (Part C).
- **Outputs** (`outputs/` is ignored, so not committed; SHA-256):
  - `outputs/study1/discovery/partB.md`: `40ec849dd126a0e9f0554b540a8551a0018350d36c6ee31c8c9ca2bebe2148f9`
  - `outputs/study1/discovery/partB.json`: `082e6e765bf1b4a18f38fc7ce39e7349b39f6ec3942f8ea24cba0a0927a7d5d0`
  - `outputs/study1/discovery/partC.md`: `9391046aff102f75c59193cee4f68f8e882f09a426566fe1e8178657674ed8ff`
  - `outputs/study1/discovery/partC.json`: `33b2aa8e2c78e72cbd07bd7f07ddbb05d81f614589f9b7e5a56e383a6262df6e`
  - `outputs/study1/discovery/bands.csv`: `04977a71e93d1b510ea8015bda235919991fd70b4104028f80f9ebd3e051d560`

## 2026-11-24: Signature-conjunction bound (discovery, reviewer-judged; not adoption-eligible) (owner)

Signature-conjunction bound (discovery, reviewer-judged, dev sub-deck): orientation 'aligned' alone catches 25/26
lightness-like failures (w 0.98) at 2/24 non-indifferent i controls (w 0.11); adding 'occluder ≠ yes OR darker side
in sun' removes those 2 (0/24). The occluder clause is partly tautological with the cast-shadow verdict. The sunlit-side
clause needs local evidence of the darker side's illumination independent of the step itself (junctions with confident
shadows, log-texture contrast). Orientation is the most directly automatable lead. Upper bound; matched controls (not
recall); same reviewer; 10 images.

- **Definition (mine, flagged in the report):** a labels_v2 lightness-like failure is a blind lightness-like m item
  with primary status "should not relax" that the working default relaxes (wrel_long = 1).
- **Code (committed):** `study1/disc_conj.py`.
- **Output** (`outputs/` is ignored; SHA-256):
  - `outputs/study1/discovery/partD.md`: `4b01d95afb9974f8b6d1100c94cf6b59bc81f471d9fabe2201bfa5ec627dc70b`
  - `outputs/study1/discovery/partD.json`: `e441c44ecc7f7a1b9d324d9a62cc7d23dc4531a0f82ca5c46d3a6d25b79fc282`

## 2026-11-26: edge_pipeline, Phase 0 rulings (owner; recorded before any comparison)

New package `../edge_pipeline/`: reads the detector caches and writes a versioned loss-input bundle per image.
`illumination_edge/` stays the detector repo (export-only additions, no algorithm changes); the training repo reads only
the bundle. Phase 0 was a read-only inventory.

1. **Unified weight** (approved with amendments). Defaults: γ 1, r0 2, σ 1, w_min 0.05.
   - **evidence_ramp:** a(c) = clip((p_illum(c) − p_lo)/(p_hi − p_lo), 0, 1), with p_lo 0 and p_hi 1.
   - **Illumination relaxation:** R_i(x) = max_c a(c)·k(|x − c|), a grey dilation of a with kernel k (support d ≤ 5),
     where k(d) = exp(−max(d − r0, 0)²/(2σ²)) for d ≤ r0 + 3σ, else 0.
     - For binary a this equals k(d(x)). The frozen EDT expression stays as the binary-a path, and a test checks that
       the general path agrees with it on binary input.
   - **Geometry relaxation:** R_g = (1 − w_geom)/0.95. R_i and R_g are clipped to [0, 1] before T is applied.
   - **T(R) = 1 − 0.95·(1 − (1 − R)^γ)**, which equals 0.05 + 0.95·u^γ with u = (w − 0.05)/0.95 (the floor-preserving
     remap of w).
     - One shared γ applies to both terms by default; per-term T followed by min is then the same as remapping the
       combined w. Separate γ_illum / γ_geom are an option.
     - γ = 1 keeps a special case, so the frozen bits are reproduced exactly.
   - **w = clip(min(T(R_i), T(R_g)), 0.05, 1).**
2. **Material regions:** not geom regions.
   - working_default ships an empty region/group slot: null, with the schema defined. Region-dependent outputs report
     "n/a: no region source", as in metrics B2.
   - Geom regions stay available under their own name ("geometry surfaces") for H35-SB, never as material regions.
   - A loss-region builder is a later step with its own ruling. Its output is a loss input and is never registered as
     the metrics B2 region source (B2 forbids regions derived from open contours).
3. **Metrics.**
   - **legacy_illum_only:** parity only, never used for adoption decisions. It is `armb2.cells_of` applied verbatim to
     T(R_i), including its existing geometry handling. Its test is exact reproduction of the frozen targets. No new
     attribution rule on combined w.
   - **combined:** used for all comparisons.
     - Computed on the final combined w, with no geometry exemption: geometry-covered m relaxations count as harm.
     - The ≥ 16 px rule is source-agnostic: it applies to connected components of the combined relaxed set.
     - Component length is to be proposed (owner lean: skeleton pixel count) and compared with the contour-length rule
       on illumination-only relaxations.
4. **geometry_relaxes_alone:** a policy flag, true in working_default.
   - The false branch is (B): geometry relaxes only where illumination evidence agrees. Not (A).
   - Implementation and thresholds come in build step 6. Planned evidence source (owner lean, not ruled): raw step
     |s(4)| in the geometry band, before the subtraction.
   - Phase 1 defines the flag in the schema only.
5. **Network test split:** the 4 network-test images (adke_neel_006, adke_neel_007, amir_adnan_044, visaria_keval_042)
   are excluded from every phase: no runs, caches, metrics or reports.
   - Parity is on the 42 remaining images. Masks and w must be bit-exact.
   - Metric targets are recomputed by `armb2.cells_of` semantics from the existing def_* cells in
     `outputs/dperp/pairs.csv`, restricted to the 42; there is no new run on the 4.
   - These targets replace 0.929 / 0.383 (on the 46) as the Phase 4 harness target, and are recorded in Phase 1.
   - Glossy w_union references are generated with the frozen exporter for the 17 train/val glossy images only.
6. **Fresh caches:** a new Phase 4b, after harness parity and before Phase 5, builds caches for the 38 draw54
   train/val images.
   - Contents: ISD, raw step, a frozen detector run, geom_v1_1, export_fields, and descriptors from the v1.1 labels.
   - Phase 5 (sizing) reports the 42 and the 38 separately.
7. **Labels:** frozen labels are used for parity only (Phases 3–4).
   - After parity, the single label source for every comparison is `metrics/annotations` at tag `annotations-v1.1`,
     for all 80 train + val images, with descriptors computed from the caches.
   - labels_v2 is not mixed with frozen labels.
- **Other approvals:**
  - Export-only means new modules that call the frozen functions. The SHA-locked files are not edited.
  - `export_fields.py` is approved as proposed in Phase 0.
    - The source file and SHA-256 of the copied `release_sb` block are recorded next to the copy.
    - Gate: final illum and material equal `glossy_h35sb.run_image` bit for bit, on the 42 now and on the 38 in
      Phase 4b.
  - Geometry: the adapter uses the stored full-resolution w as the combined value.
    - Channel attribution at network resolution is diagnostic only and is labelled as such.
    - Full-resolution channel export is deferred to build step 6.
  - `walkthrough/study1/study1_summary.md` does not exist. Not blocking: the DECISIONS.md record is sufficient.

## 2026-11-26: edge_pipeline Phase 1 (contracts): schemas, parity targets on the 42, label diff, GPU check (for schema review)

- **Package** (`../edge_pipeline/`, committed): schemas for the edge graph, evidence, resolver contract, policy and
  bundle; a registry; YAML config; config hashing; a content-addressed cache; 53 unit tests.
  - Docs: `docs/ARCHITECTURE.md` (one page), `docs/SCHEMAS.md`, `docs/METRICS.md`.
  - Only pass 1 is built. linking, pass 2 and re-segmentation are reserved slots, and a config that fills them is
    refused.
  - `h35sb` is declared (contract and frozen params, checked against `frozen/h29_h35sb/params.json`). Its `run` comes
    in Phase 3.
- **Environment:** `edge_pipeline/run.sh` uses the metrics uv env, offline and frozen; nothing was installed.
  - That env is pinned to the detector env's numpy 2.5.4 / scipy 1.18.1 / opencv 5.0.0.93, and its numpy and cv2
    binaries are byte-identical to the log_chromaticity env's.
  - It adds PyYAML and pytest, which the detector env lacks.
- **working_default config hash** (`configs/working_default.yaml`, pinned in `tests/test_config.py`):
  `4682cf53b1c38dfffc8e594af6875fc5e28bf08d57d34c59324ef39b227cf6f2`.
- **Parity targets on the 42** (they replace 0.929 / 0.383 on the 46 as the Phase 4 harness target; ruling 5):
  - Computed with `armb2.cells_of` semantics from the def_* cells in `outputs/dperp/pairs.csv`
    (SHA-256 `1e1ccf61c4ecba00669bdc3abc351ab0cf66d01decc81ffff993ca7c040d9b3b`). Test-split rows are dropped on read.
  - Frozen labels; 4,218 pairs (i 1,900 / b 332 / m 1,986). Values are |s(4)|-weighted / unweighted, 95% image
    bootstrap (2000, rng 0) on the weighted value.
  - **recall, pass/fail: 0.9428 / 0.9220** [0.921, 0.961]
  - **confusion_long, pass/fail: 0.3893 / 0.2719** [0.280, 0.506]
  - recall, continuous: 0.8749 / 0.8490 [0.852, 0.894]
  - confusion_long, continuous: 0.3245 / 0.2190 [0.223, 0.434]
  - harm, pass/fail (reference): 0.3325 / 0.2790
  - Sanity: all 16 published values of the d⊥ report §0.3 rows that contain no network-test image (dev, the 15,
    glossy dev 12, non-glossy 25) are reproduced to 3 decimals.
  - **[flag, mine]** My first run of the script also aggregated the 46-image row in memory as a sanity check. Only
    match flags were printed, nothing was written, and it was replaced before recording by the test-free check above.
- **Metric definitions** (ruling 3, recorded before any comparison; full text in `docs/METRICS.md`):
  - **legacy_illum_only** (parity only): `armb2.cells_of` verbatim on T(R_i), with mask {a = 1}. Its test is exact
    reproduction of the targets above.
  - **combined** (all comparisons): on the final w, with no geometry exemption.
    - recall: i + b pairs with any edge-zone pixel w < 0.5.
    - confusion_long: m pairs with such a pixel in a long component.
    - Continuous forms: mean edge-zone (1 − w), with the long indicator for m.
  - **Component length (proposal, owner lean):** the pixel count of the Zhang–Suen skeleton (`contours.py`'s
    thinning, imported) of each 8-connected component of {w < 0.5}. long = ≥ 16 px, source-agnostic.
    - Known bias: thinning shortens a band by about its half-width (≈ 3 px) at each free end, while merged components
      grow.
    - The agreement with the contour-length rule on illumination-only relaxations is reported in Phase 4, before the
      combined form is used.
  - Common to both: edge zone `validation.band`; |s(4)| = descriptor w4; ratio of weighted sums; image bootstrap
    2000, rng 0; D(λ) = Δrecall − λ·Δconfusion_long (λ 0.25 primary, 0.5 robustness).
  - Per-resolver catch-and-price: w recomputed without one resolver's deltas; pairs whose cell changes, priced by
    |s(4)|.
- **Schema proposals flagged for review** (not rulings):
  - Masks: `unresolved` = nodes with p_illum ≥ 0.5 and p_mat ≥ 0.5, rasterised to d ≤ 5. In working_default these
    are the step pixels the set difference removes; emitted, does not change w.
  - Masks: `thin_shadow_deferral` = nodes with |s(8)|/|s(2)| < 0.4 on a dark band (walkthrough.thin_of); off.
  - Masks: `glossy_eval_exclusion` has no source ("n/a: no source").
  - Planned adapter semantics: p_illum = 1 at raw step nodes; p_mat = 1 within 2 px of H29 material; p_geom = R_g;
    p_refl = 0. H35-SB lowers p_mat only.
- **Label diff on the 42** (annotations-v1.1 read from the tag vs frozen pairs vs labels_v2):
  - Frozen i/b/m 1,900 / 332 / 1,986; v1.1 i/b/m 1,900 / 328 / 1,985, plus s 844 and d 565 (new types).
  - 4,213 frozen pairs are matched by t.
  - Differences, all owner edits recorded in v1.1:
    - taiwei_cui_075: 5 b pairs deleted on 2026-11-23 (v1.1 `deleted_pairs`).
    - taiwei_cui_070: 1 pair retyped m → b (also the one labels_v2 pair whose type differs from v1.1).
    - acharya_mrudula_039: 1 b pair moved (B end dragged 3 px on 2026-11-19).
  - No v1.1 i/b/m pair lacks a frozen t, and there are no sky-excluded frozen pairs. labels_v2 (dev 10): 41
    indifferent, 2 unresolved (status only).
- **GPU (read-only; nothing missing):**
  - RTX 4090 Laptop (16 GiB, compute 8.9), CUDA available; geometry env torch 2.14.1+cu130.
  - depth_anything_3, geocalib and illum_baseline import.
  - Weights cached: DA3METRIC-LARGE (1.34 GB safetensors) and GeoCalib pinhole (116 MB).
  - geom_v1_1 runtime from existing records (37 non-test images): stage A (DA3 + GeoCalib, GPU) ≈ 0.92 s per image
    after model load; stage B (CPU, single process) ≈ 6.8 s per image (context 5.2, fold 1.0, depth 0.7).
- **Code (committed):** `edge_pipeline/` (package, configs, tests, docs, `tools/parity_targets.py`,
  `tools/label_diff.py`, `tools/gpu_check.py`).
- **Outputs** (`edge_pipeline/outputs/` is ignored, so not committed; SHA-256):
  - `outputs/phase1/parity_targets.json`: `88926c6b1713adb7484b4be697ec6ef46fb9455df72f387fb2ad54edd982d79d`
  - `outputs/phase1/parity_targets.md`: `c858d48b37e253dbf1ac37f1dc5a3f1968d077fec26726dc922c00005eaa12b5`
  - `outputs/phase1/label_diff.json`: `4b3ced06cdfe4a67a40d3483337a3dd2152c24d469adf591f373cc672ed80def`
  - `outputs/phase1/label_diff.md`: `f6d2d4153d6b7316b31cb3f64cba35bb13b7570830ba6165b45a8361290a3b8a`
  - `outputs/phase1/gpu_check.json`: `229ce80006bfe51699fbcc6977deb63996c93ebaeb9470e01c494c95dba97429`

## 2026-11-27: edge_pipeline, Phase 1 review rulings (owner; recorded before Phase 2 runs anything)

Work continues on branch `edge-pipeline`, created at e98699b; `study1` is not rewritten.

1. **Node set** (schema amendment; graph schema version bumped).
   - Nodes = raw step pixels ∪ H29 material pixels (reflection later). A label without evidence at a node is 0.
   - Contour id and length are kept per source detector (step_contour_id, mat_contour_id), not per union component.
     Union components would merge crossing contours and break the legacy length rule.
2. **Adapter semantics.**
   - p_illum = 1 at raw step nodes.
   - p_mat = 1 at H29 material nodes; H35-SB lowers it where it releases.
   - p_geom = R_g at the node; p_refl = 0.
   - The subtraction tolerance moves to the policy as **r_sub** (default 2 px): a step node relaxes iff no node with
     p_mat ≥ 0.5 lies within r_sub. This must reproduce illum = raw & ~(dist ≤ 2) exactly.
   - Adding r_sub changes the working_default config hash. It is re-pinned and old → new is recorded here.
3. **Component length (combined metric):** skeleton pixel count + c per free end.
   - c is calibrated once on illumination-only components, so that the band rule matches the contour-length rule.
     The calibration uses no labels.
   - c is fixed and recorded before any comparison. Phase 4 reports agreement with the contour rule.
4. **unresolved mask:** step nodes suppressed by the subtraction (p_mat ≥ 0.5 within r_sub) that no resolver has
   adjudicated.
   - A provenance entry counts as adjudication, including "examined, no change". Resolvers must log the nodes they
     examined.
   - Emitted only; it does not change w.
5. **thin_shadow_deferral mask:** |s(8)|/|s(2)| < 0.4 on a dark band; off by default.
   - Its consumer (evaluation exclusion and/or keep-smoothing) is named when it is switched on, not now.
   - **Source of the existing thin-band rule:** `illumination_edge/walkthrough.py`, function `thin_of` (lines
     750–752), file SHA-256 `006a07691982d33d4745378353b620ea6602930371014534127dfffcbb9f6732` (last changed in
     56c8658).
     - `thin_of` is pair-level: ratio82 < 0.4, or a fitted band width < 2σ* where |s| attenuates.
     - The accepted mask rule takes only its ratio clause, at node level.
     - "Dark band" is the descriptor polarity used in the 2026-11-24 Phase A definition of a thin shadow (H31).
6. **Environment:** the metrics env is accepted.
   - A lock file with package hashes is added to `edge_pipeline/`, and the environment hash goes into the bundle
     provenance.
   - The bundle reader the training repo uses needs only numpy and the hash check.
7. **Labels after parity.**
   - s and d pairs are excluded from the detector-level metrics by an explicit type filter, recorded in
     `edge_pipeline/docs/METRICS.md`.
   - Phase 4 also records the working_default baseline on v1.1 (the 42). That baseline, not the frozen-label parity
     targets, is the A/B reference.
8. **Test-split guard:** the parity-targets script goes through the split guard, and a test shows that it refuses any
   row containing a test-split image.
- **Phase 2 scope** (build step 1): the schema amendments of rulings 1, 2 and 4 with tests; `export_fields.py`; and
  the adapters (step, material incl. H35-SB internals, geometry, ISD) → edge graph.
  - **Gate (the 42 only):**
    - export_fields: final illum and material equal `run_image` bit for bit.
    - Material: the float32 fields agree with the float16 mirror in `walkthrough/cache/me/` to float16 rounding
      (max abs diff per field reported).
    - Step: per-pair s(4), recomputed from the exported per-pixel s(4) with the descriptor's own sampling, matches w4.
      The σ-4 log-RGB Δ matches Δ in `dperp/pairs.csv`. Mismatches are reported; the sampling is not adjusted to fit.
    - H35-SB: the exported released set equals H29 material & ~final material.
    - Geometry: the combined w equals the stored full-resolution w exactly; network-resolution attribution is
      labelled diagnostic.
    - Graph: the node set equals raw ∪ H29 exactly; the p_illum / p_mat indicator maps equal their masks; contour ids
      are deterministic (two runs, identical hashes).
  - The H35-SB resolver run and the working_default policy parity stay in Phase 3.

## 2026-11-27: edge_pipeline Phase 2 (export_fields and adapters): gate results on the 42 (branch edge-pipeline)

- **Code** (committed in ef527a6, before the gate ran; the gate's step sampling is declared in
  `edge_pipeline/tools/phase2_gate.py`):
  - **Schema 0.2:**
    - Nodes = raw step ∪ H29 material, with per-source contours (step / mat) and an adjudication index.
    - Resolver results carry the examined nodes.
    - The policy has r_sub (2 px), and the subtraction and the unresolved mask are defined on the graph. A unit test
      reproduces raw & ~(common.dist_to(material) ≤ r) exactly on random masks.
  - **`illumination_edge/export_fields.py`** (new, export-only; calls the frozen functions; refuses to start if a
    manifest file or the copied block changed).
    - The copy of `glossy_h35sb.release_sb`, lines 57–72, is recorded next to it with file SHA-256
      `62f821baa034df82e663f9aa21b002a7c9c54855a9c055d232e024fb38dab0cf` and block SHA-256
      `c24986b807dc1ae5320a777c096dc01886ca0f0db0d951bb442ce21e7d1d908d`.
  - **Adapters:** step, material (incl. H35-SB internals), geometry and ISD → evidence store → edge graph, with the
    ruling-2 semantics.
  - **Environment:** `edge_pipeline/env.lock` (SHA-256 `c2f19940ff92e7db830c185229e2518bac08b3c1f2bc37fb44e8cd54bc378ead`)
    is the bundle's env_hash; the installed versions match it.
  - **`bundle_reader.py`:** standalone, numpy only. A test runs it with scipy, cv2, yaml and edge_pipeline blocked.
  - The parity-targets rows go through `sources.admit_rows`, and a test shows test-split rows are refused. Its outputs
    are byte-identical to the Phase 1 hashes.
  - No SHA-locked file changed; `check_frozen` passes. 67 unit tests pass.
- **working_default config hash: `4682cf53b1c38dfffc8e594af6875fc5e28bf08d57d34c59324ef39b227cf6f2` →
  `b2b01d3dfe87e1b07ba2c5410828001f29994ca5f063763c845f6a19ec49dcc8`** (re-pinned in `tests/test_config.py`).
  - Causes: policy.r_sub 2.0 added; config schema 0.1 → 0.2; the unresolved mask's source changed from graph / τ 0.5
    to graph.adjudicated (ruling 4).
- **Gate on the 42** (`edge_pipeline/outputs/phase2/gate.md`):
  - **export_fields:** final illum and material equal `run_image` bit for bit, 42 / 42. Also on 42 / 42: the copied
    release equals `release_sb`; the mirror's fine D equals `boundary_strength`; the replayed step fill-in equals the
    raw mask; the rebuilt H29 stages equal `material_h29`.
  - **Material vs the float16 mirror:** 0 pixels round differently, in every field. Max |float32 − float16| is
    float16 quantisation (half-spacing 0.0625 on [128, 256)):

    | field | max diff |
    |---|---|
    | fine_D | 0.0620 |
    | fine_Dmu | 0.0619 |
    | fine_Dtex | 0.00098 |
    | coarse_D | 0.0156 |
    | coarse_Dmu | 0.0156 |
    | coarse_Dtex | 0.00098 |

  - **Step: mismatch, reported as declared (sampling not adjusted).** The control |pair_s| recomputed from L₄ equals
    w4 exactly. The exported per-pixel |s(4)| sampled at the descriptor's te point matches w4 exactly on 0 of 4,218
    pairs:

    | pairs | n | median rel diff | p90 | share rel < 10% (weighted) |
    |---|---|---|---|---|
    | all | 4,218 | 0.020 | 0.24 | 0.79 (0.86) |
    | segment within ~18° of the L₄ gradient (\|cos\| ≥ 0.95) | 2,648 | 0.0077 | 0.058 | 0.95 (0.98) |
    | others | 1,570 | 0.095 | 0.59 | 0.52 (0.63) |

    - The σ-4 log-RGB Δ at the same point vs the pairs.csv Δ (sign-aligned): median cos(angle) 0.99999; median
      max-component difference 0.023 (0.010 / 0.098 in the two strata). te equals the pairs.csv te exactly.
    - **[flag, mine]** The per-pixel fields difference across the gradient normal, the pair statistics along the
      segment, so they are different quantities off-normal. Pair-level s(4) and Δ should keep being read with
      `importance.pair_s` / `dperp.defs` on the cached L₄ and log channels, not off the per-pixel maps.
  - **H35-SB: the released set alone does NOT equal H29 & ~final material (4 / 42).**
    - Of the 12,939 H29 pixels H35-SB removes, 8,564 are released by the rule. The other 4,375 (34%) are removed by
      the < 10 px piece drop after release (exported as `h35.dropped_short`; disjoint from released in 42 / 42).
    - released ∪ dropped_short equals H29 & ~final in 42 / 42.
    - The 4 images where the released set alone matches are those where H35-SB removed nothing, or 16 px.
    - **[flag, mine]** For Phase 3 parity, the h35sb resolver must lower p_mat on both sets.
  - **Geometry:** the adapter's w equals the stored full-resolution w (float16, exact cast) 42 / 42;
    `geom.attribution_net` is diagnostic-only.
  - **Graph:**
    - Node set = raw ∪ H29, 42 / 42 (1,749,987 nodes: step 1,063,550, H29 782,416, both 95,979).
    - The p_illum / p_mat indicator maps equal raw / H29 and p_refl = 0, 42 / 42.
    - Step contour length ≥ 16 equals `major_edges.long_only`, 42 / 42.
    - The content hash is identical in two independent process pools, 42 / 42.
- **Outputs** (`outputs/` folders are ignored, so not committed; SHA-256):
  - `edge_pipeline/outputs/phase2/gate.json`: `d0c63f1b5f337f169c78d8a130a4840f7beec88a409e16e38d7ee2fbc1e493f2`
  - `edge_pipeline/outputs/phase2/gate.md`: `a598e8776648d7d80e23e7c16b49542ea15389ebde7320b038ac7c33411abfd3`
  - `edge_pipeline/outputs/phase2/export_fields_npz.sha256` (one line per export npz, 42):
    `a29168f1ba04ec9817548a9939f7d256ea5551d90c1bd38db7efb3c6d3a52e5a`
  - `illumination_edge/outputs/export_fields/run_log.json`: `6cf7cae14990d6f381d5391857749d11de738548e6edcb37256833ef2c0a5c7e`

## 2026-11-27: edge_pipeline Phase 2 review rulings (owner-approved; recorded before Phase 3 runs)

- **Ruling 1, step evidence:**
  - The per-pixel edge-normal s(σ) and Δ maps (`step.abs_s*`, `step.dlogrgb4`) are node-level evidence.
  - Pair-level numbers (the |s(4)| weights, pair Δ) come only from the existing pair code (`importance.pair_s`,
    `dperp.defs`). `edge_pipeline/docs/METRICS.md` records which quantity each consumer uses.
  - Magnitude thresholds calibrated on pair statistics do not transfer to node evidence and must be re-derived there.
    θ (direction only) transfers.
  - Non-blocking diagnostic: project the per-pixel scale-4 gradient onto the segment direction at the descriptor
    point and compare with w4. Report the residual distribution; change neither quantity.
- **Ruling 2, H35-SB deltas:** two separately tagged deltas, `release` and `piece_drop`, both lowering p_mat, so
  attribution can price each on its own.
- **Ruling 3, examined set: option (b).**
  - A resolver adjudicates a node only for the labels in its may_modify.
  - H35-SB examines its candidates plus the dropped pieces (material nodes), not step nodes.
  - So in working_default, unresolved is every suppressed step node. It is emitted only and does not change w.
- **Phase 3 scope (build step 2):** the H35-SB pass-1 resolver (two tagged deltas, examined-node log); the
  working_default policy (relax rule with r_sub, the ruling-1 weight function, the masks); reference w_union for the
  17 train/val glossy images from the frozen exporter. An existing reference (dev, the 15) produced by a different
  detector version is reported, not regenerated. Harness and metric parity stay in Phase 4.
- **How I implement the rulings (mine; declared before running):**
  - **Per-label adjudication (ruling 3):** graph schema 0.2 → 0.3. `adjudicated` becomes one uint16 array per label.
    A resolver's examined and changed nodes are marked only for the labels in its may_modify.
    - unresolved = suppressed step nodes with adjudicated[p_illum] == 0. The mask source string becomes
      `graph.adjudicated.p_illum`, so the working_default config hash changes again. Old → new is recorded with the
      Phase 3 results.
    - The resolver and policy schemas also move to 0.3 (tagged deltas; weight implemented). The bundle schema moves
      to 0.3 with the graph arrays, and `bundle_reader.py` follows.
  - **Delta tags (ruling 2):** `Delta.field` is renamed `tag`. H35-SB emits `release` (p_mat 1 → 0 at
    h35.released nodes) and `piece_drop` (p_mat 1 → 0 at h35.dropped_short nodes).
    - The resolver re-derives both sets from the per-candidate evidence: release = cand & S(surface) > 0 & D(S) < 2 &
      cos ≥ 0.5, as in `release_sb`; piece_drop = 8-connected pieces < 10 px of H29 & ~release, as in
      `walkthrough_h35.released_material`. It refuses to run if they differ from the exported h35.released /
      h35.dropped_short.
    - Examined = h35.cand nodes ∪ dropped-piece nodes, adjudicated for p_mat only.
  - **Projection diagnostic (ruling 1), defined before running:**
    - p = the descriptor point (te from `importance.pair_s`, as in the Phase 2 gate); u = unit A→B; g = ∇L₄ at p
      (np.gradient, sampled with order 1).
    - Primary: proj = |s(4)|_pixel(p) · |cos(u, g)|, from the exported map. Secondary (linear):
      proj_lin = 4σ · |g · u| with σ = 4.
    - Reported: residual w4 − proj and relative residual (w4 − proj) / w4, as quantiles, overall and in the
      |cos| ≥ 0.95 / < 0.95 strata, |s(4)|-weighted and unweighted. Frozen-label pairs on the 42, all types.
  - **Attribution (Phase 3 report):** per image, w is recomputed with no H35-SB deltas, with each tag alone, and
    with all deltas.
    - Reported: the pixels where w changes (any change, and changes that cross 0.5), for all vs off, for each tag vs
      off, and for all minus each tag vs all. The interaction is the gap between the per-tag counts and the all-vs-off
      count.
  - **References for the w gate:**
    - Dev and the 15: the existing `illumination_edge/outputs/export_verify_default/{dev,heldout}/export/default/`,
      written 2026-11-15 by `export_weights.py` at 584b938 (SHA-256 `3a26b294…`). The current file (`b904952a…`)
      differs only in CLI parsing, aliases and the status string; `_one` and `run` are unchanged.
    - The detector manifests recorded in their meta.json equal the current ones (candidate1, c1_h35, sm_h35sb,
      h29_h35sb). They are not regenerated, and the exporter difference is reported.
    - The 17 train/val glossy images (glossy 12, glossy_confirm 5): `export_weights.py run --arms default` at the
      current SHA, with stems passed through the split guard, written to
      `illumination_edge/outputs/export_weights_glossy17/`.
    - Final-material reference: export_fields h35.material_final (Phase 2: equals `run_image` 42 / 42). For dev and
      the 15, also the frozen runner's files in `export_verify_default/*/frozen_runner/h29_h35sb/`.

## 2026-11-27: edge_pipeline Phase 3 (working_default: H35-SB resolver + policy): gate results on the 42 (branch edge-pipeline)

- **Code** (committed in 177f4ce, before the gate ran):
  - **Schema 0.3:** adjudication per label; `Delta.tag`; the resolver, policy, config and bundle schemas follow, and
    `bundle_reader.py` reads 0.3.
  - **`resolvers/h35sb.py`:** the `release` and `piece_drop` deltas, re-derived from the per-candidate evidence, with
    the export consistency refusal. Examined = candidates ∪ dropped-piece nodes, adjudicated for p_mat only.
  - **`policy.evaluate`:**
    - R_i by the EDT path (the frozen expression) when a is binary, else by grey dilation.
    - T(R) on R clipped to [0, 1]; at γ = 1 the geometry term is clip(w_geom, 0.05, 1).
    - The unresolved mask.
    - Not-yet-buildable options (branch B, thin_shadow_deferral, glossy_eval_exclusion) are refused at run time.
  - **`pipeline.py`:** adapters → pass 1 → policy; `variant` recomputes w with a subset of the deltas, for attribution.
  - 80 unit tests pass, including the weight-function tests below.
  - **[note]** After the first full run I added descriptive T(R_i) counts to the attribution section of
    `tools/phase3_gate.py` (final SHA-256 `a5c26441dc320a5d017a6a482d587edd8149e8dd1d3c9dd2e1b5a51e5a7b1bac`). The
    gate checks did not change, and all three full runs gave identical gate results and hashes.
- **working_default config hash: `b2b01d3dfe87e1b07ba2c5410828001f29994ca5f063763c845f6a19ec49dcc8` →
  `40050dcbe36bd2d3cce45a5ffc6ac597f659932ead4c355cb1139f8b3fb86524`** (re-pinned in `tests/test_config.py`).
  - Causes: config schema 0.2 → 0.3; the unresolved mask source `graph.adjudicated` → `graph.adjudicated.p_illum`.
- **References:**
  - **Dev and the 15** (existing, not regenerated): written 2026-11-15 by `export_weights.py` at 584b938 (SHA-256
    `3a26b29471b2…`); the current file is `b904952abb30…`. The difference is CLI parsing, aliases and the status
    string only. The detector manifests in their meta.json equal the current ones (candidate1, c1_h35, sm_h35sb,
    h29_h35sb), and their stems and input folders (raw, geom, image, ISD) equal edge_pipeline's set_config.
  - **The 17 glossy** (generated): `export_weights.py run --arms default` at `b904952abb30…`, soft width r0 2 / σ 1,
    manifests equal the current ones, written to `illumination_edge/outputs/export_weights_glossy17/{glossy,glossy_confirm}/`.
- **Gate on the 42** (`edge_pipeline/outputs/phase3/gate.md`):

  | check | result |
  |---|---|
  | final material after the H35-SB deltas = export_fields h35.material_final | 42 / 42 |
  | final material = frozen runner material (dev, the 15) | 25 / 25 |
  | policy relaxed set = frozen illum (h35.illum_final); = reference illum; = frozen runner illum (dev, the 15) | 42 / 42; 42 / 42; 25 / 25 |
  | w (γ = 1) = reference w_union bit for bit | 42 / 42 (dev 10, the 15, glossy 12, glossy_confirm 5) |
  | T(R_i) = reference w_illum | 42 / 42 |
  | determinism: graph, delta and w hashes identical in a second process pool | 42 / 42 each |
  | unresolved = suppressed step nodes (ruling 3) | 42 / 42 |

- **Weight-function tests:**
  - EDT path vs the frozen `candidates_v2.w_illum`: bit-exact on 40 random masks.
  - General dilation path vs EDT on binary input: max abs diff 0, on 40 random masks and on each of the 42 images'
    own a.
  - At γ = 0.5 and 2: w ≥ 0.05; T is non-increasing in R; R is clipped to [0, 1] before T (R in [−0.5, 1.5] gives
    finite T equal to T of the clipped R); w is monotone in the geometry weight.
- **Report:**
  - **Deltas:** release 8,564, piece_drop 4,375 nodes (the Phase 2 export sets); 317,514 nodes examined. 3 images
    have no deltas: acharya_mrudula_112, gade_surabhi_046, amir_adnan_096.
  - **Unresolved:** 281,204 of 1,063,550 step nodes (26.4% pooled).
    - Per image: median 25.0%, range 3.3% (baskar_akilan_047) to 69.4% (adke_neel_037).
    - By set: dev 25.6%, the 15 20.6%, glossy 29.6%, glossy_confirm 34.7%.
  - **Attribution** (pixels summed over the 42; any change / changes crossing 0.5):

    | comparison | w | T(R_i) |
    |---|---|---|
    | all deltas vs off | 52,851 / 20,860 | 122,282 / 68,714 |
    | release only vs off | 35,708 / 13,158 | 85,520 / 44,737 |
    | piece_drop only vs off | 12,939 / 4,393 | 33,358 / 14,587 |
    | all vs all minus release | 44,327 / 16,467 | — |
    | all vs all minus piece_drop | 22,568 / 7,702 | — |
    | interaction (all vs off − the two tags alone) | 4,204 / 3,309 | — |

    - w changes in 38 / 42 images and T(R_i) in 39 / 42. On taiwei_cui_070, H35-SB changes T(R_i) at 2,247 pixels
      and w at none: the stored geometry w is already at 0.05 at all of them.
    - **[flag, mine]** Geometry hides 69,431 of the 122,282 T(R_i) changes (57%). Per-resolver attribution on the
      final w (METRICS.md catch-and-price) therefore prices H35-SB only where geometry does not already relax.
    - **[flag, mine]** The interaction is positive: a step node is often freed only when both the released pixels and
      a dropped piece near it are gone. So a tag priced alone (vs off) and a tag priced as all minus that tag differ,
      e.g. piece_drop 12,939 vs 22,568 pixels. METRICS.md's attribution is "r's deltas removed, all other deltas
      kept", which is the all-minus-tag form; at tag level, Phase 4 should state which form it reports.
  - **Projection diagnostic (ruling 1)** (frozen-label pairs on the 42, all types; median relative residual
    (w4 − x) / w4, |s(4)|-weighted in brackets; share |rel| < 10%):

    | pairs | n | s4_pix (unprojected) | proj = s4_pix · \|cos\| | proj_lin = 4σ \|∇L₄ · u\| |
    |---|---|---|---|---|
    | all | 4,218 | −0.005 (−0.004); 0.79 | +0.010 (+0.011); 0.77 | −0.566 (−0.526); 0.03 |
    | \|cos\| ≥ 0.95 | 2,648 | −0.001 (−0.001); 0.95 | +0.004 (+0.004); 0.95 | −0.595 (−0.563); 0.03 |
    | \|cos\| < 0.95 | 1,570 | −0.057 (−0.045); 0.52 | +0.070 (+0.077); 0.47 | −0.494 (−0.451); 0.03 |

    - **[flag, mine]** Projecting does not reconcile the two quantities. Off-normal, the unprojected per-pixel s(4)
      overstates w4 (median 5.7%) and the cosine projection understates it (median 7.0%).
    - The linear gradient form overstates w4 by about 57% everywhere: the L₄ step is not linear over ±8 px.
    - This is consistent with ruling 1: pair-level numbers come from the pair code only. Neither quantity was
      changed.
- **Outputs** (`outputs/` folders are ignored, so not committed; SHA-256):
  - `edge_pipeline/outputs/phase3/gate.json`: `bbefba8bf9ac70566cccc5b83662b219662681996ddbc8c5161c75e0065dd41c`
  - `edge_pipeline/outputs/phase3/gate.md`: `2aca1c365ca27784e94edaf38e3fb135eb7f0d0e9ba6f8e30a289bed7c01984a`
  - `edge_pipeline/outputs/phase3/refs.json` (SHA-256 of every reference npz used, 42):
    `5f2e1d197a09e79a50cd3328fd9d6282c0758091b6f6b2483eeff3ff666eb6b0`
  - `illumination_edge/outputs/export_weights_glossy17/glossy/meta.json`: `891abdcdac32daf377793832a63bf7fcf5369e8bdb789ec91b4fe5d6902d323d`
  - `illumination_edge/outputs/export_weights_glossy17/glossy_confirm/meta.json`: `e4c9ba6508878938051624474aefffb7e5a3c5a7f4ee17e86a4c6d28f049230a`

## 2026-11-27: edge_pipeline Phase 3 review rulings and region builder spec v1 (owner-approved; recorded before Phase 4 runs)

- **Ruling 1, attribution basis:**
  - Primary: final w, as in `edge_pipeline/docs/METRICS.md`.
  - Also: an illumination-term-only attribution, as a pre-registered diagnostic. It is never used for adoption
    decisions.
  - Resolver prices are conditional on the geometry term. Every resolver is re-priced after any change to it (the
    gate at build step 6, its thresholds, γ_geom).
  - Phase 5 sizing reports both forms.
- **Ruling 2, attribution form, at both resolver and change (tag) level:**
  - Primary: leave-one-out (remove X, keep the rest).
  - Also reported: "alone" (X only, on the X-off base) and the interaction (the difference between the two).
  - Shapley values only if the number of resolvers grows.
- **Ruling 3, pre-registration:**
  - The T(R_i) columns added after the first Phase 3 run are accepted as descriptive.
  - From now on, any quantity used for a decision is registered in METRICS.md before the run that produces it. Later
    additions are allowed but labelled "added post hoc".
- **Ruling 4, projection diagnostic: closed.** Recorded as unreconciled: there is no simple mapping between node-level
  s(4) and pair-level w4, and the pair code reproduces w4 exactly. It is irrelevant under the Phase 2 review ruling 1.
  No more time is spent on it.
- **Ruling 5:** the region builder spec v1 below is owner-approved and recorded here as pre-registration. It is
  implemented in Phase 4c.
- **Ruling 6:** Phase 5 sizing adds a breakdown of unresolved nodes by the annotated pair type crossing them (i, b, m),
  with adke_neel_037 listed separately.
- **Phase 4 scope (bundle + harness, build step 3):**
  - Registered in METRICS.md before any run: the type filter (s and d excluded from detector-level metrics); the
    attribution forms of rulings 1–2; the component-length calibration (c calibrated label-free on illumination-only
    relaxed components, as the c at which "skeleton count + c per free end ≥ 16 px" best agrees with the
    contour-length rule, recorded before any labelled comparison).
  - Deliverables:
    - The bundle writer for working_default on the 42, with a test that a written bundle round-trips through
      `bundle_reader`, content hash and env_hash checked.
    - The weight-level harness on bundles: recall and confusion_long; pass/fail primary, continuous secondary;
      |s(4)|-weighted and unweighted; 95% image-bootstrap CIs (paired for Δ); D(λ) at λ 0.25 and 0.5; attribution
      per rulings 1–2.
  - Gate:
    - Harness parity: legacy_illum_only on the working_default bundles with frozen labels reproduces all eight
      42-image targets exactly (pass/fail recall 0.9428 / 0.9220, confusion_long 0.3893 / 0.2719; continuous recall
      0.8749 / 0.8490, confusion_long 0.3245 / 0.2190; weighted / unweighted).
    - Determinism: two runs give identical bundle and metric hashes.
  - Report:
    - c and its agreement rate with the contour-length rule.
    - The working_default baseline on v1.1 (the 42) under the combined metric, with legacy for reference, all forms,
      with CIs. This is the A/B reference.
    - Attribution for H35-SB, release and piece_drop: leave-one-out, alone and interaction, on final w and on the
      illumination term.
    - Read-only question: does piece_drop ever remove material pieces that the release did not break? If so, count
      those pixels.
  - Stop after Phase 4 and report. Phases 4b (fresh caches for the 38, as ruled after Phase 0) and 4c (region builder)
    start on separate go-aheads, then Phase 5.
- **Region builder spec v1 (owner-approved; implemented in Phase 4c):**
  - **Role:**
    - S1 units: an over-segmentation bounded by all edge evidence. False splits are allowed here because they are
      recoverable.
    - S2 loss regions: a constrained merge of adjacent S1 units, so S2 is a coarsening of S1 by construction.
    - Groups: one per S2 region until linking exists. Planned, not built now: linking runs on S1 units; a one-time
      group repair runs after pass 2 (pass-2 material labels between units of one group become cannot-links, and only
      the affected groups are re-clustered, once). No resolver re-runs.
    - The output is a loss input only. It is never registered as the metrics B2 region source.
  - **Configs:** working_default stays unchanged (regions null; parity untouched). The builder runs in a new named
    config, `working_default_regions_v1`.
  - **S1 units** (cached per image; they depend on evidence and S1 params only):
    - Surface f = max(D_fine / 2, r₄ / τ_step). r₄ is the σ = 4 response the step detector thresholds and τ_step is
      that threshold; both are to be identified. float32, from export_fields or the frozen step functions.
    - Node pixels and the occlusion edges (depth_edge_mask, upsampled, no creases) are set to max f. Occlusion edges
      are always ridges in S1.
    - Markers: h-minima of f, with a minimum marker area. A marker-controlled watershed, so units are closed by
      construction.
  - **Boundary vote** (on the region-adjacency graph of the units):
    - Γ_uv is the set of boundary pixels between adjacent units u and v.
    - A pixel of Γ_uv is covered if it lies within r_b = 2 px of a node with p_mat ≥ τ_mat (0.5), or of an occlusion
      edge when depth_edges_bound_regions is on (off in working_default_regions_v1).
    - keep_split(u, v) iff covered ≥ L_min (16 px) or covered / |Γ_uv| ≥ φ (0.5).
    - piece_drop pixels follow p_mat: they are not boundaries.
  - **S2 merge** (constrained agglomerative):
    - Every keep_split pair is a cannot-link between the current regions that contain its two units.
    - Adjacent regions merge in ascending order of the ISD-aware level distance: the material detector's D_mu form
      applied to the two regions' robust log-RGB levels, implemented as one shared function that linking will reuse.
    - A merge is refused if it would violate a cannot-link, or if the distance exceeds the material detector's lo
      threshold (the appearance veto).
    - Deterministic tie-break (e.g. by unit id). Every merge and every refusal is logged with its distance and reason.
  - **Material-loss masks** (material loss only; smoothness is unaffected):
    - A 2 px band around the S2 region boundaries, closure segments included.
    - Regions below A_min (0.05% of the image) get no anchor.
    - Sky (geometry sky_mask, upsampled) is excluded. Saturated pixels are excluded from the anchor statistic.
  - **Parameters** (all in the policy): τ_mat, r_b, L_min, φ, h, the minimum marker area, A_min, the depth option, the
    appearance veto on/off, the saturation threshold.
  - **Open items** (I propose each, record it before the builder's first labelled run, and flag it with my lean in the
    Phase 4c report): the robust region level (lean: median log-RGB excluding the boundary band); the per-region ISD
    (lean: median of the per-pixel ISD map); the texture term in the region distance; the saturation threshold; the
    exact construction of Γ_uv; the minimum marker area and the h grid in threshold units.
  - **Outputs:** S1 unit ids; the region-adjacency graph with |Γ_uv|, coverage and keep_split per edge; the merge log,
    S2 region ids and group ids; masks, params and hash, written into the bundle's region slot.
  - **Gate** (pre-registered; train + val only):
    - Each pair end maps to a region by majority over the descriptor's patch, not its centre pixel.
    - Primary: the false-merge rate, m and b pairs with both ends in one S2 region; |s(4)|-weighted and unweighted,
      with 95% image-bootstrap CIs.
    - Secondary: the i-split rate, i pairs whose ends fall in different S2 regions.
    - Reported separately: false merges on lightness-like vs chromatic m pairs (Study 1 classification); coverage
      (pairs with an end in a masked pixel); per-image region count and area distribution.
    - Baselines: S1 units alone; connected components of the complement of the material mask dilated by r_b (the
      naive version).
    - Selection on the 42: grid L_min {8, 16, 32} × φ {0.3, 0.5, 0.7} × the h grid, registered before the run. Rule:
      the lowest weighted false-merge rate; among configs within 0.01 (absolute) of that minimum, the lowest i-split
      rate; remaining ties by the larger L_min.
    - Confirmation on the 38 (after Phase 4b): the selected config must beat the naive version on false merges and S1
      units on i splits, both by the paired 95% image-bootstrap bound.
    - Determinism: two runs give identical hashes.
  - **Timing:** Phase 4c implements the builder and runs the selection on the 42, possibly alongside 4b. The
    confirmation on the 38 runs after 4b.
- **How I implement Phase 4 (mine; declared before running):**
  - **Bundle writer** (`edge_pipeline/writer.py`, `tools/phase4_bundles.py`):
    - pipeline.run → Bundle, with w, both terms, the final graph, the deltas, the resolver logs and the unresolved
      mask. Provenance: config name, hash and payload; component versions; input SHA-256s; env (env_hash = SHA-256 of
      `edge_pipeline/env.lock`).
    - Written to `edge_pipeline/outputs/bundles/working_default/`. Every bundle is read back with `bundle_reader`; its
      content hash must equal the writer's and its env_hash the lock file's.
    - `bundle_reader.read_bundle` gains an optional `expect_env_hash` that refuses a mismatch. The unit test writes
      one real image's bundle and reads it back that way.
    - Attribution arms are computed with `PipelineRun.variant` when the bundles are written: off, release only,
      piece_drop only. They are stored as w and T(R_i) maps beside the bundles (`variants/`). The all-deltas variant
      must equal the bundle's w bit for bit.
  - **Labels** (`edge_pipeline/labels.py`):
    - frozen = set_config pairs with the walkthrough descriptors (parity only).
    - v1.1 = `metrics/annotations` read from tag `annotations-v1.1` (git show), the `pairs` list only.
    - Type filter: i, b and m are scored; s and d are dropped by name; any other type is refused.
    - v1.1 descriptors: a pair whose id t matches a frozen pair with the same type and the same A / B centres and radii
      takes the frozen descriptor (w4, edge_pos). Otherwise w4 = |`importance.pair_s`(L_4, q, 4)[0]|, and for i and b
      edge_pos = its [1]. On the 42 that applies to 2 pairs, both type b (1 moved, 1 retyped m → b). An m pair needing
      a new descriptor is refused: `mconf_decomp.m_record` needs the detector context. That is Phase 4b work for the
      38.
    - Check: on matched pairs, recomputed |pair_s| equals the frozen w4 exactly.
  - **legacy_illum_only** (`harness.legacy_cells`): `armb2.cells_of`'s body (copied, marked) with wi = the bundle's
    w_illum_term.
    - The mask is the illumination node set {a = 1}, recomputed from the bundle graph and the config recorded in its
      provenance. Refused unless a is binary and the EDT of that set reproduces w_illum_term exactly.
    - gw = the bundle's w_geom_term (clip(gw, 0.05, 1) at γ = 1, so the harm test gw ≥ 0.5 is unchanged).
  - **Combined metric details** (the METRICS.md definition; these are the points it leaves open):
    - Skeleton: `contours.thin` (Zhang–Suen, imported) applied to Z_w = {w < 0.5}. 8-components do not interact under
      3 × 3 thinning, so one call serves all components.
    - Free end: a skeleton pixel with exactly one 8-neighbour in the skeleton. An isolated skeleton pixel counts as two
      ends.
    - long(x) = 0 for x outside Z_w.
  - **Calibration of c** (label-free; run, then recorded here, before any labelled comparison):
    - On each of the 42 working_default bundles, Z_i = {T(R_i) < 0.5} and its 8-components (illumination-only by
      construction).
    - Contour rule at x ∈ Z_i: `major_edges.long_only`({a = 1}, 16) at x's nearest illumination node pixel (EDT
      indices, as `cells_of`).
    - Skeleton rule at x: ℓ_c(C(x)) ≥ 16.
    - Agreement = the share of Z_i pixels where the two rules agree, pooled over the 42. c is the value in
      {0, 0.25, …, 8} with the highest agreement; ties go to the smallest c. Both disagreement directions are reported.
  - **Bootstrap:** one index matrix `default_rng(0).integers(0, n_images, (2000, n_images))`, as `parity_targets.py`.
    - Rates are ratios of summed per-image numerators and denominators; CIs are the 2.5 / 97.5 percentiles.
    - Δ and D(λ) use the same draws for both arms (paired). D(λ) = Δrecall − λ·Δconfusion_long, for pass/fail
      (primary) and continuous, weighted and unweighted.
  - **Attribution** (v1.1 labels, the 42, combined metric; arms all, off, release only, piece_drop only):
    - **Resolver level (H35-SB, the only pass-1 resolver):** leave-one-out = alone = M(all) − M(off), and the
      interaction is 0 by construction.
    - **Tag level:**
      - Leave-one-out: release = M(all) − M(piece_drop only); piece_drop = M(all) − M(release only).
      - Alone: X = M(X only) − M(off).
      - Interaction: X = leave-one-out − alone, which is M(all) − M(release) − M(piece_drop) + M(off) for both tags.
    - Each with Δrecall, Δconfusion_long (pass/fail and continuous, weighted and unweighted), D(0.25) and D(0.5),
      paired CIs, and the count of pairs whose pass/fail cell changes, by type.
    - Primary on final w. Diagnostic: the same with w replaced by each arm's T(R_i) (components from
      {T(R_i) < 0.5}).
  - **Pre-registered length-rule comparison** (METRICS.md, run with the baseline):
    - On illumination-only relaxed zone pixels (T(R_i) < 0.5 and T(R_g) ≥ 0.5): per pair, the legacy contour rule
      (nearest detection on a contour ≥ 16 px) vs the skeleton rule on Z_w components.
    - Reported: |s(4)|-weighted agreement over the i / b / m pairs that have such a pixel; m confusion_long
      (pass/fail) under each rule on those pixels.
  - **Baseline scopes:** the 42 (the A/B reference), with non-glossy 25 and glossy 17 alongside (descriptive).
  - **piece_drop question (read-only):** a piece_drop pixel is "not broken by release" when its 8-connected component
    of the H29 material mask contains no released pixel, i.e. the piece was already under 10 px before the release.
    Reported: pixels and pieces, per image and total.
  - **Determinism:** the bundles are written a second time, in a fresh process pool, to a separate folder, and the
    per-image content hashes must be identical. The metric hash (obj_hash of the results, without times or paths)
    must be identical across two harness runs.

## 2026-11-27: edge_pipeline Phase 4: end correction c = 0 (label-free calibration; recorded before any labelled comparison)

- **Code:** committed in 0acc4a4 before any run.
- **Bundles and labels before the calibration** (`tools/phase4_bundles.py`, `tools/phase4_labels.py`; neither scores
  anything):
  - 42 working_default bundles in `edge_pipeline/outputs/bundles/working_default/`. Each was read back with the
    standalone `bundle_reader` (expect_env_hash = the env.lock SHA-256 `c2f19940ff92…`) and gave the writer's content
    hash, 42 / 42.
  - The all-deltas arm equals the bundle w, 42 / 42. A second independent run gave identical content hashes, 42 / 42.
  - The v1.1 tables have 1900 / 328 / 1985 i / b / m pairs (s 844 and d 565 excluded by name). 4211 pairs take the
    frozen descriptor and 2 are recomputed (1 moved, 1 retyped). On the 4211, recomputed |pair_s| equals w4 exactly,
    and te equals edge_pos on the 2226 i / b pairs.
- **Calibration** (`tools/phase4_calibrate.py`, as registered in METRICS.md):
  - Z_i on the 42: 13,860 components, 5,886,111 pixels; 55.4% of the pixels are long under the contour rule.
  - **Agreement is highest at c = 0 and c = 0.25 (0.6398); the tie goes to the smallest, so c = 0.** It falls
    monotonically after that (0.6246 at c = 3, 0.5540 at c = 8).
  - At c = 0, 35.5% of the Z_i pixels are long by skeleton but short by contour; 0.57% are the reverse.
  - Per set at c = 0: dev 0.641, the 15 0.699, glossy 0.630, glossy_confirm 0.515.
  - **c = 0 is recorded as the end correction** and set as `harness.C_END`.
- **[flag, mine] The calibration lands on the grid boundary, and the disagreement it shows is not the end bias c was
  meant to correct.** The skeleton rule overstates length, where c assumed it understates.
  - Descriptive diagnostic, added post hoc (`tools/phase4_calib_diag.py`, label-free): components that contain a
    single illumination node piece have no "skeleton long, contour short" pixels at all. 77.5% of those pixels lie in
    components that merge 11 or more node pieces, and 17.3% in components with no node piece of 16 px or more.
  - So a Z_i component joins the bands of nearby short pieces (within about one band width) into one long component.
    The contour rule (8-connected node pieces, `major_edges.long_only`) keeps them short.
  - METRICS.md says the owner rules before any comparison uses the combined form if the two rules disagree
    materially. A 36% pixel disagreement is material. The Phase 4 harness still runs as registered, with c = 0. The
    combined confusion_long numbers and the combined-form attribution are reported as provisional pending that
    ruling. Combined recall has no length rule and is unaffected.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase4/calibration.json`: `93d8866775d2043936fa30f6c3ed838360c51098b9c74e3def82a1c1edfcce0a`
  - `edge_pipeline/outputs/phase4/calibration.md`: `f3fa5bde9451c74148ae5380bc12186d1b345b44f3cdc8119d51c77f898460f0`
  - `edge_pipeline/outputs/phase4/calib_diag.json` (post hoc): `cbf64cdc14cf1a53754ff00a426a690d5e35702ef63b828c3a0005220ef74b6b`
  - `edge_pipeline/outputs/phase4/bundles.json`: `4fe18900980236f09712ef7d4a0f0bab8ba4f2097cc89160603c746caa863a7b`
  - `edge_pipeline/outputs/phase4/labels.json`: `86d23cc92eb8d8673a5dd4d38191df1a697c956f56f6285449015628e34be35d`

## 2026-11-27: edge_pipeline Phase 4 (bundle + harness): gate, working_default baseline on v1.1, attribution (branch edge-pipeline)

- **Code:**
  - 0acc4a4, committed before any run.
  - eb5cdff: c = 0 recorded, with the post-hoc calibration diagnostic.
  - `tools/phase4_harness.py` ran once with c = 0. It was not edited after the run.
- **Gate** (`edge_pipeline/outputs/phase4/harness.md`, `bundles.json`):

  | check | result |
  |---|---|
  | legacy_illum_only on the bundles, frozen labels: the 8 targets on the 42 | 7 bit-identical; recall continuous unweighted 0.84898025572931**31** vs target …**33** (1 ULP, 2.2e-16, from summing per image first) |
  | the same: per-pair cells vs `dperp/pairs.csv` def_* (wrel, wrel_long, harm, relax, relax_long) | 4218 / 4218 identical |
  | the same: all at the published 4 decimals (recall 0.9428 / 0.9220, confusion_long 0.3893 / 0.2719; continuous 0.8749 / 0.8490, 0.3245 / 0.2190); harm 0.3325 / 0.2790 | equal |
  | bundles read back by the standalone `bundle_reader` with expect_env_hash = env.lock | 42 / 42 |
  | determinism: bundle content hashes, second independent run | 42 / 42 identical (npz and json files byte-identical too) |
  | determinism: metric hash, second independent run | identical (`e6dd2cf285aa…`) |

- **Baseline: working_default on annotations-v1.1, the 42 (the A/B reference)**:
  - Combined metric on the bundle w, c = 0, no geometry exemption; legacy_illum_only for reference.
  - 2228 i + b and 1985 m pairs. Values are value [95% image-bootstrap CI].

  | form | combined, weighted | combined, unweighted | legacy, weighted | legacy, unweighted |
  |---|---|---|---|---|
  | recall p/f | 0.9696 [0.9550, 0.9808] | 0.9475 [0.9218, 0.9651] | 0.9443 [0.9232, 0.9634] | 0.9241 [0.8969, 0.9453] |
  | confusion_long p/f **(provisional: length rule)** | 0.6532 [0.5574, 0.7408] | 0.5612 [0.4760, 0.6485] | 0.3884 [0.2762, 0.4985] | 0.2715 [0.2074, 0.3441] |
  | recall continuous | 0.9010 [0.8830, 0.9159] | 0.8760 [0.8500, 0.8940] | 0.8762 [0.8544, 0.8956] | 0.8509 [0.8248, 0.8714] |
  | confusion_long continuous **(provisional)** | 0.5439 [0.4548, 0.6314] | 0.4590 [0.3821, 0.5399] | 0.3240 [0.2237, 0.4293] | 0.2188 [0.1647, 0.2849] |

  - Non-glossy 25 and glossy 17 are in harness.md (combined recall p/f weighted 0.9790 / 0.9617; confusion_long
    0.7482 / 0.5604).
  - Relaxed pairs by source (descriptive, |s(4)| share): recall illumination 0.781, geometry 0.026, mixed 0.193;
    confusion_long illumination 0.390, geometry 0.228, mixed 0.381.
- **Pre-registered length-rule comparison** (illumination-only relaxed zone pixels; 2269 pairs have one):
  - Pair-level agreement between the contour rule and the skeleton rule is 0.925 weighted, 0.889 unweighted. 242
    pairs are long only under the skeleton rule and 9 only under the contour rule.
  - m confusion_long on those pixels: contour 0.2325, skeleton 0.2951 (weighted).
  - On the same relaxed set (T(R_i) < 0.5), the skeleton rule gives confusion_long 0.4781 against legacy's contour rule
    0.3884 (the T(R_i)-basis "all" arm vs the legacy baseline).
- **Attribution on final w (primary; v1.1, the 42; paired Δ, |s(4)|-weighted, pass/fail):**

  | form | Δrecall | Δconfusion_long (provisional) | D(0.25) | D(0.5) | cells changed: recall gain / loss; confusion up / down |
  |---|---|---|---|---|---|
  | H35-SB, leave-one-out (= alone; one resolver) | +0.0167 [+0.0015, +0.0345] | +0.0065 [+0.0011, +0.0135] | +0.0151 [+0.0003, +0.0329] | +0.0135 [−0.0013, +0.0318] | 32 / 0; 11 / 0 |
  | release, leave-one-out | +0.0132 [+0.0005, +0.0292] | +0.0037 [−0.0004, +0.0090] | +0.0123 [+0.0000, +0.0283] | +0.0114 [−0.0007, +0.0275] | 24 / 0; 9 / 1 |
  | release, alone | +0.0159 [+0.0010, +0.0337] | +0.0042 [+0.0000, +0.0097] | +0.0148 [+0.0005, +0.0326] | +0.0138 [−0.0003, +0.0317] | 30 / 0; 8 / 0 |
  | piece_drop, leave-one-out | +0.0008 [+0.0000, +0.0021] | +0.0022 [+0.0000, +0.0055] | +0.0003 [−0.0010, +0.0017] | −0.0003 [−0.0023, +0.0015] | 2 / 0; 3 / 0 |
  | piece_drop, alone | +0.0035 [+0.0008, +0.0070] | +0.0028 [+0.0000, +0.0062] | +0.0028 [−0.0002, +0.0064] | +0.0021 [−0.0014, +0.0059] | 8 / 0; 3 / 0 |
  | interaction (both tags) | −0.0027 [−0.0053, −0.0005] | −0.0006 [−0.0016, +0.0001] | −0.0026 [−0.0052, −0.0003] | −0.0024 [−0.0051, −0.0001] | — |

  - Continuous and unweighted forms are in harness.md.
- **Attribution on T(R_i) (pre-registered diagnostic; never for adoption):**
  - H35-SB: Δrecall +0.0255 [+0.0015, +0.0523], 64 recall gains. Δconfusion_long +0.0065, equal to the final-w value.
  - release leave-one-out: +0.0217 / +0.0037. piece_drop leave-one-out: +0.0008 / +0.0022.
  - Interaction: −0.0029 / −0.0006.
  - On recall, geometry hides half of H35-SB's catches: 64 on T(R_i) vs 32 on final w.
- **piece_drop question (read-only): no.**
  - All 4,375 piece_drop pixels lie in H29 components that contain a released pixel, so 0 pixels are in pieces the
    release did not break. Every dropped piece is a fragment the release created.
- **[flag, mine] The length rule** (as in the calibration entry above): the combined confusion_long, and every Δ
  built on it, is provisional until the owner rules (METRICS.md). On the same relaxed set the skeleton rule raises
  confusion_long from 0.388 to 0.478.
  - Descriptive split of the combined vs legacy gap (0.653 vs 0.388): about +0.09 is the length rule (0.478 vs 0.388
    on T(R_i)), and about +0.175 is adding geometric relaxation with no exemption (0.653 vs 0.478). The two parts are
    not strictly additive, because the components change.
  - Combined recall has no length rule and is unaffected.
- **[flag, mine] "piece_drop alone" is not a configuration that can exist.** Its pieces exist only after the release,
  so that arm cuts gaps into intact H29 contours. Leave-one-out (release without the cleanup) is meaningful, and is
  the primary form. The negative recall interaction (−0.0027) comes from the same dependence: the cleanup frees
  fewer new pairs once the release has freed them.
- **[flag, mine] The parity gate is exact at the cell level and at the published 4 decimals.** One of the eight
  float aggregates differs from the Phase 1 value by 1 ULP, from summation order. I report it as such and did not
  re-sum to hide it.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase4/harness.json`: `027cd56a4e1bcd8351e7f89a8131137d945b026cc6231ac275d3dc784caff286`
  - `edge_pipeline/outputs/phase4/harness.md`: `5ecbf7f593397e64032593ea9c0c904b4e77c718a5f82402bffa47d2bb2c5ac7`
  - Bundles, labels and calibration are listed in the c = 0 entry above. Bundle content hashes per image are in
    bundles.json.

## 2026-11-27: edge_pipeline Phase 4 review rulings (owner-approved; recorded before Phase 4b runs)

- **Ruling 1, length rule: the merged-band rule stands as the intended meaning.**
  - It is the ruled definition: components of the combined relaxed set. It agrees exactly with the contour rule on
    single-contour components. It differs where chained fragments form one continuous relaxed band in w, which the loss
    sees as one band.
  - "Provisional" is dropped from the combined confusion_long, and c = 0 stands.
  - "Contour rule on the combined relaxed set" is registered in METRICS.md as a diagnostic, never used for adoption.
  - Known limitation: a long band crossed near its tip is over-counted.
  - Combined and legacy levels are not comparable. Legacy stays as the history.
- **Ruling 2, change dependencies:**
  - "piece_drop requires release" is declared in the change metadata. The harness reports "alone" only for changes that
    can exist independently.
  - The H35-SB interaction row is void. The valid prices are release alone (H35-SB minus piece_drop) and piece_drop
    leave-one-out.
  - The Phase 4 attribution table is re-rendered with the void cells marked. No recomputation.
- **Ruling 3, piece_drop's value** (leave-one-out D(0.25) +0.0003, D(0.5) about −0.0003): no action now.
  "working_default − piece_drop" is queued as a candidate config, to be ranked with build steps 5–8 after Phase 5.
  Removing it needs its own A/B under the adoption rule.
- **Ruling 4:** the 1 ULP difference in unweighted continuous recall is accepted. It is a float-summation-order
  difference; the parity is the identical per-pair cells (4,218 / 4,218).
- **Phase 4b scope: fresh caches and bundles for the 38** draw54 train / val images (28 train, 10 val):
  - The split guard refuses any test-split image. Nothing is installed or downloaded.
  - Per image: ISD (the existing ISD pipeline, unmodified; outputs under outputs/); raw step and the frozen detector
    run (frozen/h29_h35sb runner, manifests unchanged); geom_v1_1 through the existing stage_b code path, on the GPU;
    export_fields; descriptors from the v1.1 labels with the existing pair code only (Phase 2 ruling 1; s and d follow
    the type filter); working_default bundles from the Phase 4 writer.
  - Gate:
    - export_fields final illum and material equal run_image bit for bit, 38 / 38.
    - geom_v1_1 outputs have the same keys, shapes and dtypes as the 46.
    - Descriptor-path check on the 42: the descriptor code applied to the v1.1 labels reproduces the existing
      desc_*.json values for every pair shared with the frozen labels.
    - Bundles round-trip through bundle_reader with content hash and env_hash checked, 38 / 38.
    - Determinism: two runs give identical bundle hashes.
  - Report:
    - A per-image cache inventory and the wall-clock time per stage.
    - Sanity against the 42: H35-SB change counts (release, piece_drop) and the unresolved share of step nodes.
    - The working_default baseline on the 38 (v1.1): combined and legacy, pass/fail and continuous, weighted and
      unweighted, 95% image-bootstrap CIs. This is the 38's A/B reference, kept separate from the 42.
    - Confirmation that bundles exist for all 60 train images (the 32 train images of the 42, plus the 28).
  - Stop after Phase 4b and report. Phase 4c starts on a separate go-ahead.
- **How I implement Phase 4b (mine; declared before running):**
  - **Location:** every cache for the 38 goes under `edge_pipeline/outputs/fresh38/`.
    - `images/` holds symlinks to `image_data/val_set/<stem>.tif`, for the 38 only, created after the split guard.
      Each image's SHA-256 is checked against its v1.1 annotation file.
    - Then `isd/`, `det/`, `step_probe/`, `geom/`, `frozen_runner/` and `export_fields/`.
    - Orchestration and timing: `edge_pipeline/tools/phase4b_caches.py`. Each stage is the existing command, run as a
      subprocess, in this order:
  - **Stages:**
    1. **ISD:** `log_chromaticity/make_isd_and_logchroma.py images isd --no-preview --device cuda` in its own uv
       project (offline, frozen): resize-512 ViT maps, as `heldout.py prepare` made them for the 15.
    2. **Raw step and step − material:** `illumination_edge/run.sh candidates.py run images --isd-dir isd --out det
       --candidates step_minus_material --baselines`. This gives `det/step_raw` and `det/step_minus_material`, the two
       names in `outputs/glossy_dev/det/run.json`. ref_w0.5 is skipped (no geometry), as there.
    3. **Step probe** (export_fields' step-scale replay input): `illumination_edge/step_probe.py --out step_probe` in the
       edges uv project, as for the 46.
    4. **geom_v1_1:** `cd geometry/dedicated && uv run python -m illum_baseline infer -i images -o geom --no-viz`.
       - The default config is `candidate_geom_v1_1.yaml`'s pipeline, run name geom_v1_1, `device: cuda`: stage A
         (DA3, GeoCalib) and stage B.
       - geometry/dedicated is unchanged since 8703f93, the commit of the 15's run.
       - `--no-viz` skips the diagnostic panels only, as in the 15's resumed run; HELDOUT_PROTOCOL records that it
         leaves the npz bit-identical.
    5. **Frozen runner:** `illumination_edge/run.sh glossy_h35sb.py run --stems <the 38> --img-dir images --isd-dir isd
       --raw-dir det/step_raw --geom-dir geom/stage_b/geom_v1_1 --out frozen_runner` (the runner checks its manifests).
    6. **export_fields:** `export_fields.py` gains a `paths` subcommand that takes explicit image, ISD, raw, geometry and
       step-probe folders and the stems.
       - It is the Phase 2 export-only module, not a SHA-locked file.
       - `_one` and the gate are unchanged, apart from the probe path being passed in. VERSION stays 1.0.
       - The split guard runs on every stem.
  - **edge_pipeline:**
    - `sources` gets a fifth set, `draw54`: the 38 train / val draw54 stems from split100.json, through the split
      guard. Its set_config gives the fresh38 paths and no frozen pairs.
    - The adapters read export_fields from the set's own folder.
    - The 42's sets, paths and outputs are unchanged.
  - **Descriptors** (pair code only), for every v1.1 i / b / m pair:
    - w2 / w4 / w8 = |`importance.pair_s`(L_σ, q, σ)[0]|, with L_σ = smooth(lum(img), σ).
    - edge_pos for i / b = `pair_s`(L_4, q, 4)[1].
    - edge_pos for m = s_b of `m_confusion.seg_profile`(log_rgb(img), unit ISD at the rounded segment midpoint, q). This
      is the value `mconf_decomp.m_record` stores as s_boundary, which `walkthrough._desc_one` uses as edge_pos; its
      other fields are not needed.
    - These are the walkthrough descriptor expressions. From now on, the v1.1 tables use these fresh descriptors for
      every pair, on the 42 as well.
  - **Descriptor-path check on the 42:** for every v1.1 pair shared with the frozen labels (same t, type, A / B centres
    and radii), w2, w4, w8 and edge_pos must equal desc_*.json exactly.
    - Rerunning the 42's baseline with the fresh descriptors must then reproduce the Phase 4 baseline exactly, as a
      regression check.
  - **geom gate:**
    - Each of the 38 has the key set, per-key dtype and ndim of the 42's geom_v1_1 files (which agree among
      themselves).
    - `w` has the image's (H, W). Every other array has one common network shape (h, w), plus 3 channels for n_hat.
    - The 4 network-test images are not read, so "the 46" is checked as the 42.
  - **Bundles:**
    - The Phase 4 writer writes to `edge_pipeline/outputs/bundles/working_default/`, next to the 42.
    - Each bundle is read back by `bundle_reader` with expect_env_hash = env.lock.
    - A second independent run goes to `outputs/phase4b/bundles_run2/`; content hashes must be identical.
  - **Report:**
    - The per-image inventory (files, SHA-256s) and the wall-clock time per stage.
    - Sanity: per-image release / piece_drop counts and unresolved share, 38 vs 42 (pooled, median, range).
    - The 38's baseline, combined and legacy, with its own 38-image bootstrap.
    - The ruling-1 diagnostic on the 38 and the 42.
    - The 60 train bundles: every split100 train stem of the 42 and the 38 has a bundle that reads back.
  - **Ruling 2 implementation:**
    - The H35-SB resolver declares `change_requires = {"piece_drop": ("release",)}`. `harness.alone_allowed` reads it,
      and the harness reports "alone" only for changes with no requirement.
    - The interaction row is marked void.
    - `tools/phase4_rerender.py` re-renders the Phase 4 attribution tables from harness.json with those cells marked;
      nothing is recomputed.

## 2026-11-27: edge_pipeline Phase 4b (fresh caches and bundles for the 38): gate, sanity, baseline (branch edge-pipeline)

- **Code:**
  - 3fcceb6 and e50b4b9, both committed before the stages they cover ran: the draw54 set, the export_fields `paths`
    mode, fresh descriptors, change dependencies, the 4b tools, and 3 new unit tests (95 pass).
  - Every stage ran once; no tool was edited after its run.
- **Ruling 2, as implemented:** `harness.arm_valid` voids every form that uses an arm in which a change lacks its
  prerequisite. For H35-SB the "piece_drop only" arm is impossible.
  - That voids piece_drop alone and the interaction, and also release leave-one-out (all − piece_drop only).
  - The valid prices are the ruling's: H35-SB leave-one-out, release alone (H35-SB minus piece_drop), piece_drop
    leave-one-out. METRICS.md records the general rule.
  - **[flag, mine]** The ruling names release alone and piece_drop leave-one-out as the valid prices. Release
    leave-one-out is not in its list, but voiding it is my inference from the impossible arm.
  - Re-rendered table: `edge_pipeline/outputs/phase4/attribution_rerendered.md`, with values from harness.json and no
    recomputation.
- **Gate** (`edge_pipeline/outputs/phase4b/report.md`):

  | check | result |
  |---|---|
  | export_fields final illum and material = run_image | 38 / 38; also = the frozen runner's h29_h35sb files, 38 / 38 |
  | geom_v1_1 keys, dtypes, ndim, shape pattern = the 42's (all 42 identical) | 38 / 38 |
  | step probe kept = step_raw | 38 / 38 |
  | descriptor path on the 42: fresh w2 / w4 / w8 / edge_pos = desc_*.json, every shared pair | 4211 / 4211 (i 1900, b 326, m 1985) |
  | the 42's fresh tables = the Phase 4 tables; the 42 rescored = the Phase 4 baseline (values and CIs) | 4213 / 4213; equal |
  | bundles read back by bundle_reader (content hash, env_hash = env.lock) | 38 / 38 |
  | determinism: bundle content hashes in a second run; metric hash in a second scoring run | 38 / 38; identical (`9d21083a681a…`) |
  | bundles for the 60 train images (32 of the 42 + 28 of the 38) | 60 / 60 read back; 80 bundles in the folder |

- **Caches** (`edge_pipeline/outputs/fresh38/`; per-image inventory in `outputs/phase4b/caches.md`): 17 files per image,
  none missing.
  - The geometry sidecars record stage A v2 / stage B v1, run geom_v1_1. geometry/dedicated is unchanged since
    8703f93.
  - log_chromaticity, image_data and geometry have no working-tree changes. check_frozen OK.
  - The ISD log has no mixed-sign warnings.
- **Wall-clock per stage, the 38** (s; per image in brackets): staging 8.7 (0.2); ISD 101.6 (2.7); raw step and
  step − material 52.6 (1.4); step probe 31.1 (0.8); geom_v1_1 456.4 (12.0); frozen runner 72.6 (1.9); export_fields
  168.9 (4.4); bundles 41 for two runs.
- **Sanity vs the 42:**

  | quantity | the 42 | the 38 |
  |---|---|---|
  | release nodes: total; median [min, max]; images with 0 | 8,564; 80 [0, 1,664]; 3 | 2,585; 26 [0, 915]; 10 |
  | piece_drop nodes: total; median [min, max]; images with 0 | 4,375; 59 [0, 532]; 4 | 1,854; 29 [0, 451]; 12 |
  | unresolved share of step nodes: pooled; median [min, max] | 0.264; 0.250 [0.033, 0.694 adke_neel_037] | 0.269; 0.255 [0.000 adke_neel_028, 0.517 visaria_keval_037] |

  - adke_neel_028 has no H29 pixel within 2 px of a raw step pixel (0 H35-SB candidates), so nothing is suppressed.
  - Fewer H35-SB changes per image on the 38 is consistent with a non-glossy draw (the 42 include 17 glossy images).
- **Baseline: working_default on annotations-v1.1, the 38 (the 38's A/B reference; kept separate from the 42):**
  - 1156 i + b and 622 m pairs; s 546 and d 397 excluded by name.
  - Values are value [95% image-bootstrap CI over the 38]. Combined and legacy levels are not comparable (ruling 1).

  | form | combined, weighted | combined, unweighted | legacy, weighted | legacy, unweighted |
  |---|---|---|---|---|
  | recall p/f | 0.9822 [0.9693, 0.9910] | 0.9542 [0.9200, 0.9802] | 0.9783 [0.9624, 0.9893] | 0.9507 [0.9156, 0.9769] |
  | confusion_long p/f | 0.7680 [0.6988, 0.8252] | 0.6543 [0.5857, 0.7154] | 0.3097 [0.2238, 0.3949] | 0.2347 [0.1746, 0.2915] |
  | recall continuous | 0.9082 [0.8923, 0.9202] | 0.8676 [0.8303, 0.8978] | 0.9023 [0.8842, 0.9161] | 0.8618 [0.8248, 0.8923] |
  | confusion_long continuous | 0.6603 [0.5918, 0.7212] | 0.5576 [0.4936, 0.6144] | 0.2613 [0.1873, 0.3370] | 0.1940 [0.1428, 0.2453] |

  - Legacy harm p/f: 0.1477 / 0.1399.
  - Ruling-1 diagnostic (contour rule on the combined relaxed set; never for adoption), confusion_long p/f weighted /
    unweighted: the 38 0.4696 / 0.3714; the 42 0.4499 / 0.3345.
- **[flag, mine]** On the 38, combined confusion_long (0.768) is higher than on the 42 (0.653), while legacy
  confusion_long is lower (0.310 vs 0.388).
  - The gap between the two levels is wider on the 38. That points to geometric relaxation: combined has no geometry
    exemption, and legacy harm differs (0.148 vs 0.333).
  - The 38 and the 42 are separate references. I did not compare them further.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase4b/caches.json`: `17f48d50a68ddbccda92fec8db899c46c996d5729ddacc3effee86306252734b`
  - `edge_pipeline/outputs/phase4b/caches.md`: `afd317e7cad57b6450096aaf586d2023d7497daa787b007b8a469db9d7d9323a`
  - `edge_pipeline/outputs/phase4b/labels.json`: `4d9610cd07c6f73a1fe61f2b9695f8fe56e4e497e7bb6005428dee2c9712719e`
  - `edge_pipeline/outputs/phase4b/bundles.json`: `4632db5b22a298a4526b8166de08a582eef5c380698f37ba58ffa68c36692983`
  - `edge_pipeline/outputs/phase4b/report.json`: `098e9347cdfea29ac02803d65b3cce6e20536fdd3a7fbbf761ea67cf1253bf3a`
  - `edge_pipeline/outputs/phase4b/report.md`: `96b735303608f43564771f1d296c7617859e84f91d0c602f09fd311a7ca0986b`
  - `edge_pipeline/outputs/phase4/attribution_rerendered.md`: `31aef7f44ba177a2d04310a72429960e9ddc13160472e183e5878627228ed2f2`
  - `edge_pipeline/outputs/fresh38/export_fields/run_log.json`: `a3c43107e89d82ad82a18f233c00c2872328250c52ccfd147f567dceb160900e`
  - `edge_pipeline/outputs/fresh38/det/run.json`: `12bdebd6974e1fff3d26190aeb22128f21466624ab76feac54ef698715ffcfc8`
  - `edge_pipeline/outputs/fresh38/frozen_runner/run_log.json`: `806ac13a17ee365ed673e511445993e6c4681ae94e03618a88ff6e5d40fa20bd`
  - Per-file SHA-256s for every cache of the 38 are in caches.json; per-image bundle content hashes are in bundles.json.

## 2026-11-27: edge_pipeline Phase 4b review rulings (owner-approved; recorded before Phase 4c runs)

- **Ruling 1:** the ruling-2 inference is correct; release leave-one-out is void as well. The valid prices are H35-SB,
  release alone and piece_drop leave-one-out.
- **Ruling 2, geometry gate evidence source** (replaces the unruled lean in the Phase 0 rulings, item 4):
  - Geometry relaxes only where the post-subtraction relaxed set, or a node adjudicated as b, supports it.
  - Raw-step evidence is rejected: at an occlusion edge that coincides with a material edge, the material's own luma
    change fires the raw step.
  - Known cost: 075-style b edges lose geometry relaxation until b-edge handling exists. Whether build steps 5 and 6
    are built together is decided after Phase 5.
- **Ruling 3, order:** Phase 4c next, then Phase 5 (on a separate go-ahead).
- **Ruling 4, plan note only (nothing built here):** the first U-Net run's config (working_default vs
  illumination-only w) and λ_m are chosen by a loss-level sweep on the training side, after 4c.
- **Phase 5 registrations:** written into METRICS.md in this phase, before any Phase 5 run.
  - Source decomposition of recall and confusion_long (illumination only, geometry only, both), under the merged-band
    rule and under the contour diagnostic, with the 42 and the 38 separate.
  - Gate sizing for pairs that geometry alone relaxes: m pairs (harm the gate removes) and i / b pairs (recall the gate
    costs). Each is split by the evidence a gate would see: raw step in the geometry band, a post-subtraction relaxed
    node, a b-adjudicated node (none in working_default), or none.
  - Channel attribution for those pairs (occlusion, fold, Laplacian), at network resolution, as a diagnostic.
  - Already ruled: unresolved nodes by the annotated pair type crossing them (adke_neel_037 separately); attribution
    on final w and on the illumination term.
- **Phase 4c scope (region builder spec v1, config working_default_regions_v1; working_default unchanged):**
  1. Implement it. Each OPEN item is proposed and recorded here before the first labelled run, and flagged with my
     lean in the report. The h grid is registered in METRICS.md before the run.
  2. Run the selection on the 42 with the registered grid and rule.
  3. Run the confirmation on the 38 with the registered criterion: the selected config beats the naive version on
     false merges and S1 units alone on i splits, both by the paired 95% image-bootstrap bound.
  4. Only if the confirmation passes, write bundles for all 80 train + val images in two configs:
     working_default_regions_v1, and illum_only_regions_v1 (w = clip(T(R_i), 0.05, 1) with the same regions, so
     geometry never relaxes). The two configs must have distinct config hashes. If the confirmation fails, no training
     bundles are written; stop and report.
  - Gate: everything in the spec's gate section, on the 42 (selection) and the 38 (confirmation), with both
    baselines. Region outputs and bundles are deterministic (two runs, identical hashes). Bundles round-trip through
    bundle_reader, 80 / 80 per config. The test-split guard refuses all test images.
  - Report: the OPEN-item choices, each with my lean; the selection table over the full grid, the selected config and
    the confirmation result with CIs; false merges on lightness-like vs chromatic m pairs, coverage, and the per-image
    region count and area distribution; merge-log statistics (merges, cannot-link refusals, appearance-veto refusals).
- **Read-only check of the loss code**, reported with Phase 4c. Nothing is edited, nothing is trained, nothing is
  written outside edge_pipeline/outputs/.
  - Report: location (repo, path, branch, commit) and how it reads bundles; the smoothness term (Charbonnier ε, the
    gradient operator, luma vs per channel, how w is applied, the reduction); the material term (the anchor statistic
    and the near-L1 form with its ε, per-channel handling, the reduction, non-connected group ids, masks); the
    parameterisation and every other loss term; the network metrics; the training-loop status; any per-image
    optimisation utility.
  - If the loss runs standalone: both terms once on one train image at L = constant, R = I, without writing anything.
- Stop after Phase 4c and report.

## 2026-11-27: edge_pipeline Phase 4c: OPEN-item choices and implementation (mine; recorded before the first labelled run)

- **Code:** 07f9766 (the S1 worker, regions.py and the policy additions). The evaluation, the tools and the tests (102
  pass) are committed with this entry.
- **Label-free work before this entry** (no labels read):
  - A 3-image trial of S1 over h 0.1–4, then S1 caches for all 80 images at h {0.25, 0.5, 1}, min marker area 16.
  - A timing check of the merge on 2 images, and a smoke run of the gate tool with no pairs.
- **S1 surface, identified:**
  - r₄ is the σ = 4 response the step detector thresholds (`edges.step_edges._accept`): |S₄(p + 12n) − S₄(p − 12n)|.
    S₄ is the σ = 4 mask-normalised Gaussian of the preprocessed log luma (StepConfig defaults). n is the σ = 4
    gradient normal; d = d_mult · max(σ, a_min) = 12.
  - τ_step = ln(r_step) = ln 1.4 = 0.3365.
  - r₄ is recomputed in float32 with the frozen step functions, in the edges uv project (`tools/s1_worker.py`). Check:
    float16(r₄) equals the step probe's test_4 on 80 / 80 images.
  - D_fine is export_fields mat.fine_D. The divisor 2 is the material detector's fine threshold lo = 2, so f is in
    threshold units: 1 = the detector's own threshold.
  - Ridges: every graph node (raw step ∪ H29) and the occlusion edges (depth_edge_mask, nearest-upsampled by index
    floor(r·h/H)) are set to max f.
- **Environment:**
  - The edge_pipeline env has no scikit-image, and nothing is installed. S1 (surface, markers, watershed) runs in the
    edges uv project (scikit-image 0.26, numpy 2.5.4). Its uv.lock SHA-256 is in every S1 cache key and in the
    bundle's components.
  - Everything downstream of S1 runs in the edge_pipeline env.
- **Markers (my interpretation of "h-minima of f, with a minimum marker area"):**
  - On a continuous float surface, `skimage.morphology.h_minima` returns only the minimum pixels themselves (all 1 px in
    the trial), so no area rule can act on them.
  - Markers are therefore the regional-minimum plateaus (8-connected) of the h-minima transform HMIN_h(f), the
    reconstruction by erosion of f + h over f (with skimage's float resolution shift). That is each basin's lake up to
    depth h. Plateaus under the minimum marker area are dropped.
  - Watershed: `skimage.segmentation.watershed(f, markers, connectivity=1)`, with no watershed line, so every pixel is in
    exactly one unit.
- **OPEN items** (each my proposal; the lean is the value used):
  1. **Robust region level:** per-channel median of log-RGB, log max(I, 1), over core pixels. Core = valid pixels not
     within 2 px of an S1 unit crack (dist ≤ 1 to the both-side crack pixels). If a unit has fewer than 10 core pixels,
     all its valid pixels are used. A merged region uses the median over the union of its units' cores, recomputed
     exactly. Lean: the owner's lean, with the band taken around S1 unit boundaries.
  2. **Per-region ISD:** per-component median of the per-pixel unit ISD (oriented to a positive sum, `common.unit`)
     over the same core, renormalised. A pair of regions uses n = unit(n_u + n_v). Lean: the owner's lean.
  3. **Texture term:** the D_mu denominator uses each region's in-plane texture variance, T = tr S − nᵀSn − 2 ×
     mean per-pixel log-noise variance, clipped at 0. S is the core covariance (additive sufficient statistics); the
     noise model is `material_edges.estimate_noise`, as in boundary_strength.
     - So D = max(0, d⊥ − 0.06·|d∥|) / √(0.03² + (T_u + T_v)/4).
     - There is no D_tex term. A region-level D_tex compares texture amplitudes over whole regions, which shading
       gradients and mixed content inflate.
     - Lean: this. "none" (floor only) is implemented as an option and not run.
  4. **Saturation threshold:** any channel ≥ 65000 (`common.SAT`; the material detector's validity bound and the pair
     export's bad mask). Saturated and zero pixels are excluded from every statistic and form the saturated mask.
     Lean: 65000.
  5. **Γ_uv:** 4-adjacency. Γ_uv = the pixels of the lower-id unit with a 4-neighbour in the other unit, one pixel per
     boundary position, so |Γ_uv| measures boundary length in px. A pixel is covered if it lies within r_b = 2 (EDT ≤ 2)
     of a node pixel with p_mat ≥ 0.5 in the final pass-1 graph. Lean: this.
  6. **Minimum marker area and h grid:** 16 px; h ∈ {0.25, 0.5, 1.0} threshold units.
     - Label-free trial: h 2 gives 12–42 units per image (merges cannot recover under-segmentation), and h 0.1 loses
       most lakes to the area rule.
     - On the 80, the median unit count is 751 / 824 / 406 for h 0.25 / 0.5 / 1, range 24–2,115.
     - Lean: this grid.
- **Fixed v1 parameters:** τ_mat 0.5, r_b 2, A_min 0.05% of the image, depth_edges_bound_regions off, appearance veto
  on at the material detector's lo = 2.0, α 0.06 and floor 0.03 (material detector defaults). The material-loss band is
  2 px either side of an S2 crack (dist ≤ 1 to the crack pixels).
- **Merge:**
  - A heap keyed (D, smaller region id, larger region id); a region's id is its smallest unit id. Stale entries are
    dropped by version.
  - A refused pair is reconsidered only after one of its regions changes. A region with no valid pixel has D = inf, so
    it is vetoed.
  - Refusals are counted as events; unique refused region pairs are also reported.
- **Gate implementation** (`edge_pipeline/region_eval.py`):
  - Pair end → region by majority over its patch ((2r + 1)², r = the end's half-size, clipped); ties go to the smaller
    label.
  - Naive baseline only: label 0 (the dilated mask) is ignored. An end whose patch is all 0 is unassigned, and a pair
    with an unassigned end counts as not merged and as split. That is conservative for the naive baseline on false
    merges.
  - False merge (primary): m + b pairs with both ends in one region, |s(4)|-weighted and unweighted, with 95%
    image-bootstrap CIs. i split (secondary).
  - Reported separately: m lightness-like / chromatic / unclassified and b alone; coverage (an end's centre pixel in
    band, small, sky, or any of them); regions per image and area quantiles.
  - m classes use the pair export's QC angle recomputed for the v1.1 pairs (`labels.angle_classes`): patch medians,
    ISD at the segment midpoint, folded angle ≤ 15° = lightness-like. On the 42 it is checked against the frozen
    isd_angle_folded on shared m pairs.
- **Selection** (as registered): the lowest weighted false-merge rate, then among configs within 0.01 the lowest
  weighted i-split rate, then the larger L_min. Remaining ties (mine): the lower weighted false-merge rate, the larger
  φ, then the larger h.
- **Confirmation** (as registered): on the 38, the selected config's weighted false-merge rate minus the naive
  version's, and its weighted i-split rate minus S1's (at the selected h). The 97.5th percentile of each paired
  difference must be < 0; unweighted values are reported.
- **Determinism:** the selected config's region outputs are rebuilt in a second process pool, on the 42 and the 38.
  The bundles are written twice.
- **Configs and schemas:**
  - The region builder parameters live in `policy.regions.builder`. `policy.geometry_term` (false: w = clip(T(R_i),
    0.05, 1)) is new.
  - Both are hashed only when they act: the builder only with a region source, geometry_term only when false. So
    working_default's config hash is unchanged (pinned test), and the three configs hash differently (test).
  - Config, policy and bundle schemas stay 0.3. The region slot is the optional slot 0.3 reserved: `region/*` arrays and
    a `region` meta key appear only with a region source. `bundle_reader` exposes them.
  - working_default and its bundles are not touched.
  - After the selection, `configs/working_default_regions_v1.yaml` is working_default plus region_builder_v1 at the
    selected h / L_min / φ. `illum_only_regions_v1.yaml` is the same with geometry_term false.

## 2026-11-27: edge_pipeline Phase 4c (region builder): selection, confirmation, training bundles, loss-code check (branch edge-pipeline)

- **Code:**
  - 07f9766 and 03f61ad, committed before the first labelled run.
  - 04785aa: one fix after the selection and before any confirmation output. The confirm step crashed (KeyError)
    building the paired Δ, because the baselines carry no coverage forms; the Δ now uses the forms both arms share.
    Nothing else changed.
  - b8bd5fd: the two configs, written after the passing confirmation.
- **Selection on the 42** (`edge_pipeline/outputs/phase4c/select.md`; full 27-config table there):
  - Minimum weighted false-merge rate 0.3635 (h0.5_L8_φ0.3). Within 0.01: h0.5_L8_φ{0.3, 0.5, 0.7}, h1_L8_φ{0.5, 0.7}.
  - Lowest weighted i-split among those: **h 0.5, L_min 8, φ 0.5**: false merge 0.3660 [0.2848, 0.4401], i split
    0.3572 [0.2996, 0.4273].
  - Baselines: naive false merge 0.8795 [0.8375, 0.9198], i split 0.0161. S1 units at h 0.5: false merge 0.0859,
    i split 0.9413.
  - Angle check against the frozen isd_angle_folded: 1985 / 1985 shared m pairs equal, classes equal.
  - Determinism: the selected config's region hashes are identical in a second pool, 42 / 42.
  - **[flag, mine]** Inside the 0.01 band the i-split rates differ by at most 0.017, far inside their CIs (about ±0.06).
    The registered rule picks h0.5_L8_φ0.5 over h0.5_L8_φ0.3 by 0.0004. Any of the five would be defensible on these
    numbers.
- **Confirmation on the 38** (`outputs/phase4c/confirm.md`): **passes.**
  - Weighted false merge, selected − naive: −0.5656 [−0.6599, −0.4780]; unweighted −0.5602.
  - Weighted i split, selected − S1: −0.7264 [−0.8243, −0.6120]; unweighted −0.7220.
  - Selected on the 38: false merge 0.2981 [0.2155, 0.3879], i split 0.2653 [0.1678, 0.3799].
  - Determinism: 38 / 38.
- **False merges by m class** (Study 1 classification; weighted):
  - The 42: lightness-like 0.4576 [0.3483, 0.5472] (1013 pairs), chromatic 0.1283 [0.0900, 0.1700] (968), b 0.4773.
  - The 38: lightness-like 0.2668, chromatic 0.0791, b 0.4597.
  - **[flag, mine]** The level distance is the in-plane D_mu, so it cannot see a lightness-only material boundary.
    Such boundaries stay split only where H29 material nodes cannot-link them.
  - A merged lightness-like m pair shares one material anchor in the loss. The material term would then pull R
    together across a real lightness change.
- **Coverage, the selected config** (weighted share of pairs with an end centre in a mask): band 0.112 / 0.089;
  small regions 0.023 / 0.013; sky 0.000 / 0.009; any 0.127 / 0.104 (the 42 / the 38).
- **Regions per image** (selected config):
  - The 42: median 175 [q10 68, q90 308; range 22–445]. The largest region's share of the image has median 0.219
    [q10 0.137, q90 0.524]. Median region area 0.00088 of the image; mean area share below A_min 0.017.
  - The 38: median 149 [32, 367; 11–509]; largest-region share median 0.351.
- **Merge log** (selected config; refusals are events, unique region pairs in brackets):
  - The 42: 27,954 merges; cannot-link refusals 71,308 (19,751); appearance-veto refusals 3,436 (3,436); 36,104 units
    → 8,150 regions.
  - The 38: 28,215 merges; cannot-link 125,374 (17,731); veto 2,859 (2,859); 35,358 units → 7,143 regions.
- **Training bundles** (`outputs/phase4c/bundles.json`):

  | check | working_default_regions_v1 | illum_only_regions_v1 |
  |---|---|---|
  | bundles (60 train + 20 val) | 80 | 80 |
  | config hash | `158f9816d6aa…` | `a515f4b52c3b…` |
  | bundle_reader round-trip (content hash, env_hash = env.lock), region slot present | 80 / 80 | 80 / 80 |
  | determinism: bundle and region hashes in a second run | 80 / 80, 80 / 80 | 80 / 80, 80 / 80 |
  | w check | = the working_default bundle w, 80 / 80 | = clip(T(R_i), 0.05, 1) = working_default's T(R_i), 80 / 80 |

  - The regions are identical across the two configs, 80 / 80.
  - working_default's config hash is unchanged (`40050dcbe36b…`).
  - Test-split guard: all 20 split100 test stems are refused by `sources.assert_allowed`, `adapters.image_inputs` and
    `regions.load_s1`, with no file opened.
  - The two folders are 90 MB and 45 MB.
- **Loss-code check** (read-only; a background agent did the audit and I spot-checked it with git show; nothing
  edited, nothing trained):
  - **Location:** remote-only branch `origin/illumination-pipeline`, commit
    `19a1abd0fb970400fc5339c1c2686eb102382e67` (Sanvidha Haribhakta, 2026-11-13), files `pipeline/losses.py`,
    `pipeline/train_illum.py` and others. It is not merged into edge-pipeline; `codebase/loss/` holds only
    `unified_weight.py`.
    - It does not read bundles. It reads its own `.npy` weights (label-based release, dilated and blurred) and
      k-means regions.
    - methods_facts.md:475 and metrics/DESIGN.md:201, :208 ("no loss / network code") are stale with respect to this
      branch.
  - **Smoothness:** Charbonnier √(Σ_c d² + ε²) − ε with ε = 1e-3, joint over the 3 channels, on log L.
    - Forward 4-neighbour differences, inside the image only.
    - Link weight = the minimum of the two pixels' w.
    - The sum of w·ρ is divided by Σw, pooled over the batch.
  - **Material:**
    - The anchor is the live per-channel region **mean** of r = log I − l, with no stop-gradient. There is no
      percentile anchor (metrics/SPEC_v1 assumes q 0.90 / 0.95).
    - Charbonnier ε = 1e-3, joint over channels.
    - Pooled per pixel, not per region. Ids may be non-connected (index_add by id; 0 is ignored). The only mask is
      id 0: no band, small-region, sky or saturation masks.
    - Extra terms: MaterialBoundaryLoss and PairConsistencyLoss, all λ = 1.
  - **Parameterisation:** the network predicts log L only (ResNet18 U-Net; default log L = a·ISD), and r = log I − l,
    so I = R·L is exact.
  - **Metrics:** the trainer has its own patch-point evaluation, which does not use i / b / m / s / d. The metrics
    grader (`metrics/`) reads predicted log R and is not wired to the trainer.
  - **Training:** 384 px crops. It does not read split100.json, so the test split is not excluded.
  - **Per-image optimisation utility:** none. metrics' Retinex baseline does not use w.
  - **Standalone evaluation on taiwei_cui_070** (train), w from the working_default bundle:
    - Smoothness at L = constant: 0 (exact by construction). For scale, the same loss on log I gives 0.139.
    - Material: no region source exists in working_default. With a single all-pixels region as a stand-in, the value
      is 2.191; that is not a real region source.
- **[flag, mine] Other choices to confirm:**
  - The marker construction (lakes of HMIN_h rather than skimage's h_minima pixels).
  - S1 runs in the edges env.
  - Schemas stay 0.3, with the region slot additive and the new policy fields hashed only when used.
  - The i-split rate is 0.357 on the 42. My unverified hypothesis: suppressed shadow edges near H29 material nodes
    become cannot-links, so a third of i pairs keep their two sides in different regions.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase4c/select.json`: `b72b63144f9ea349a2f11b23cf2dc5b3b53873f24d2b192f1be1916d219c6837`
  - `edge_pipeline/outputs/phase4c/select.md`: `0b3e5803c693858318fb321f6356e3daee7be9815e7e965ec58b1bfd65347023`
  - `edge_pipeline/outputs/phase4c/confirm.json`: `212bc35ef9357613337fdcfe2bb172546f1aa7cfcc62df532e4fdb8ef9a0146f`
  - `edge_pipeline/outputs/phase4c/confirm.md`: `84d1d528deffc954999f4c77adc0bd982ad5617e2586a608110e0eef9034e97d`
  - `edge_pipeline/outputs/phase4c/bundles.json`: `77d1566e9b3791b0c9765bdeb4acab81296f3a8b8d11a787ed0597ba58abdc07`
  - `edge_pipeline/outputs/regions/s1_run.json` (S1 caches; per-file SHA-256s in each cache key):
    `b6838c085adf22e8ba0dffbc6e1065772cf7900cfd299a768248da5690958297`

## 2026-11-27: edge_pipeline Phase 4c review rulings and Phase 5 scope (owner-approved; recorded before any Phase 5 run)

- **Ruling 1: regions v1 (h 0.5, L_min 8, φ 0.5) are accepted for the training layer.**
  - Known limitation: false merges on the 42 are 0.458 for lightness-like m and 0.477 for b, against 0.128 for
    chromatic m.
  - Cause: the ISD-aware region distance discounts along-ISD differences.
- **Ruling 2, implementation choices:**
  - **Marker definition:** markers are the basin lakes of depth h, i.e. the regional-minimum plateaus of the h-minima
    transform HMIN_h(f) = reconstruction by erosion of f + h over f, kept if ≥ the minimum marker area. Accepted.
  - S1 in the edges environment: accepted. That environment's lock hash goes into the region provenance, so every
    bundle lists both env hashes.
- **Ruling 3: the existing loss code (origin/illumination-pipeline, 19a1abd) is not used as is.**
  - It trains on 384 px crops without the split guard. Any model trained with it has therefore seen test images and
    cannot be evaluated on the test split.
  - Plan note only (nothing built in this phase). A new training layer will read bundles.
    - It reuses the Charbonnier smoothness with min-of-pair link weights, the log L = a·ISD parameterisation and
      R = I / L.
    - It implements the anchor as designed: stop-gradient q-percentile per region, near-L1 per channel, per-pixel
      averaging, with masks.
    - It drops the two extra terms for the first run, and adds full-image training, the split guard, the metrics/
      grader and a per-image optimisation utility.
- **Housekeeping, before the sizing runs:**
  - Rewrite the bundles of both configs (working_default_regions_v1, illum_only_regions_v1) with the edges-env lock
    hash in the region provenance.
  - Check that w, the region ids and the masks are byte-identical to the Phase 4c bundles, 80 / 80 per config. Only
    provenance and hashes may change.
  - Record the new hashes here.
- **Read-only checks (reported with Phase 5):**
  - Grep all local and remote branches for region_quantile and for any quantile-based anchor; report each location,
    commit and signature.
  - Report the exact parameterisation in pipeline/losses.py and train_illum.py: whether log L = a·ISD has any extra grey
    or brightness component or offset, and how the ISD is sampled per pixel.
- **Phase 5, sizing** (decides the order of build steps 5–8):
  - Sizing only: no adoption decisions and no threshold tuned on labels. Train + val only, with the 42 and the 38
    reported separately throughout.
  - **Registered in METRICS.md before any run** (the Phase 4b registrations stand):
    - i-split causes: each split i pair is assigned to (a) a keep_split whose covering node lies on the i edge itself
      (a material false positive), (b) a keep_split from a nearby, distinct material edge, (c) an appearance-veto
      refusal, or (d) no merge path.
    - The lightness-like share, by the Study 1 class, of region false merges (m and b separately) and of relaxation
      confusion (combined form).
    - θ sizing for a candidate θ-based p_mat resolver:
      - among the lightness-like m and b pairs that are falsely merged or relaxed, the share θ could reach;
      - θ's separation (AUC) between those pairs and i pairs, with the pair-level θ from the existing pair code;
      - no operating threshold is chosen.
  - **Run:**
    - partH, as planned in the merged prompt: (a) b pairs subtracted by step − material, split by geometry cover and by
      lightness-like vs chromatic; (b) m and i pairs relaxed only through geometry, and combined-w recall and confusion
      with geometry not relaxing alone (gated definition); (c) glossy shares of confusion and recall failures, and the
      pairs with a bare metal or glass side where it was recorded. Written to outputs/sizing/partH.md, labelled
      "diagnostic, sizing only". The continuation override is not re-tested.
    - All Phase 4b registrations, and the new registrations above.
  - **Report:** a ranking table over the candidates:
    - build step 5, the b-edge policy;
    - build step 6, the geometry gate (evidence = the post-subtraction relaxed set ∪ b-adjudicated nodes) plus the
      depth-edge region option;
    - build step 7, the continuation override;
    - build step 8, linking, then pass-2 resolvers and the global anchor;
    - the θ-based p_mat resolver;
    - working_default − piece_drop.
  - **For each candidate:**
    - the weight-level ceiling: the recall and confusion_long it can address (weighted, 95% image-bootstrap CIs), on
      final w and on the illumination term;
    - the region-level ceiling: the false merges and i splits it can address;
    - dependencies (e.g. the gate's cost on b edges until step 5 exists; the brightness bound needing linking);
    - an order, with reasons. The owner decides.
  - Stop after Phase 5 and report.

## 2026-11-27: edge_pipeline Phase 5 housekeeping: region bundles rewritten with the edges-env lock record (before the sizing runs)

- **Code:** 6cdce35, committed before the run.
  - `provenance.s1_env_info` reads the S1 env record: the SHA-256 of edges/uv.lock and its pinned numpy 2.5.4, scipy
    1.18.1 and scikit-image 0.26.0. It refuses if the lock differs from the one recorded in the S1 cache key.
  - The writer puts the record in the region provenance (`region.provenance.env`) and mirrors it as
    `provenance.env_s1`, next to `provenance.env` (edge_pipeline's env.lock).
  - `tools/phase5_rebundle.py` rewrites and checks.
- **Result** (`edge_pipeline/outputs/phase5/rebundle.json`), each 80 / 80 for both working_default_regions_v1 and
  illum_only_regions_v1:
  - Every npz array (w, both terms, group_ids, policy masks, graph, deltas, the whole region slot) is byte-identical to
    the Phase 4c bundle. The Phase 4c second run is the reference; its content hashes equal the first run's.
  - Every meta field except provenance and content_hash is equal; the region meta differs only by its new provenance
    key, and the provenance only by env_s1.
  - Both env hashes are listed: edge_pipeline `c2f19940ff92…` and edges `ce57a31f67de5a4885ed13ecff966ecfeb0e2aae2a0393ca4e79ac431fb2e87a`.
  - The bundles read back through bundle_reader with the env.lock check. A second independent run gives identical
    content hashes.
  - All 160 content hashes changed, as expected from the new provenance.
- **New hashes:** per-image content hashes are in rebundle.json (compare[].new_content_hash). SHA-256 of the sorted
  "stem:content_hash" lines:
  - working_default_regions_v1: `b97283980bd20aefb21995b145e4772a93cc395200be54924a5c1d12482ece1b`
  - illum_only_regions_v1: `417379cc74b2f36b2bfe357bd3024347b74aa40c41a828c9f201a3e90cf132eb`
  - `edge_pipeline/outputs/phase5/rebundle.json`: `d40ad74a4246abbaf2a206600752b4378dfb3439455fa98891e36613122e5ffc`

## 2026-11-27: edge_pipeline Phase 5 (sizing; diagnostic, sizing only): results, read-only checks, proposed order (branch edge-pipeline)

- **Code:** 75d9e49 (`tools/phase5_sizing.py`, `tools/phase5_render.py`), committed before the run, after the METRICS
  registrations (d570daf). One run; no tool was edited after it.
- **Checks:**
  - The combined baseline recomputed from the sizing records equals the Phase 4b baseline exactly, on the 42 and on
    the 38.
  - Fresh θ equals `dperp/pairs.csv` on 4212 / 4213 shared pairs. The one difference (0.039 rad) is the pair whose B
    end was moved in v1.1.
- **Read-only checks:**
  - **region_quantile:** absent from every local and remote branch (13 refs) and from the untracked folders. The only
    hit is this DECISIONS file's own Phase 5 entry.
  - **Quantile-based anchors:** no loss anywhere uses one. The only quantile anchor is in the metrics grader: dense
    diagnostics A1 / A2 at anchor_q [0.90, 0.95] (`metrics/config.yaml`; `metrics/core/dense.py`, the loop
    `for q in D["anchor_q"]`). It returns "n/a: no region source" and computes nothing.
    - It exists in the untracked working copy, on metric-pair-annotation and origin/metric-pair-annotation (3974a10;
      last change 20b273b, "Publish the pair-annotation tool from metrics-v1"), on metrics-v1 (65f8c5c) and on
      origin/main (332305a).
    - It is absent from main (2f5a4ef), yx_dev, origin/yx_dev, study1, the proposal branches, origin/annotations/
      sanvidha and origin/illumination-pipeline.
    - Every other quantile / percentile hit is a detector bound, a bootstrap CI or a geometry calibration.
  - **Parameterisation, 19a1abd:**
    - `train_illum.to_log_illum(out, isd)` returns `out * isd`. In `--illum isd` mode (the default) the network has
      one output channel, so log L = a(x)·n(x): one scalar per pixel times the per-pixel unit ISD. There is no grey or
      brightness component and no offset.
    - `--illum free` instead predicts 3 free channels. R follows as r = log I − l.
    - **ISD per pixel:**
      - The ISD is the native-resolution ViT map (`run_isd_vit.predict_isd`; ver3, padded to a multiple of 16, RGB
        in [0, 1]), normalised per pixel, with no sign orientation. edge_pipeline uses resize-512 maps oriented to a
        positive sum instead.
      - The trainer reloads `isd_npy/<stem>.npy`, renormalises it per pixel and stores it as float16. It indexes the
        map with the same crop slice and horizontal flip as the image, per pixel, with no interpolation. At full-image
        prediction it multiplies the full map.
- **partH** (`edge_pipeline/outputs/sizing/partH.md`; weighted, the 42 / the 38):
  - (a) b pairs subtracted by step − material: 0.098 / 0.028. Where geometry relaxes some zone pixel: 0.192 / 0.065;
    where it does not: 0.064 / 0.020. Lightness-like b: 0.094 / 0.027; chromatic: 0.137 (43 pairs) / 0.125 (5).
  - (b)(i) m pairs relaxed only through geometry: 0.149 / 0.326 of all m (lightness-like 0.093 / 0.285, chromatic
    0.242 / 0.418). (ii) i pairs: 0.018 / 0.002; b pairs: 0.065 / 0.011.
  - (b)(iii) The component-level gate simulation changes almost nothing: Δrecall −0.0002 / 0.0000, Δconfusion_long
    −0.0011 / −0.0029.
  - (c) Glossy (the 42 only):
    - The 17 glossy images hold 0.531 of the pair weight, 0.454 (T(R_i)) / 0.434 (combined) of the confusion_long
      numerator, and 0.670 / 0.684 of the recall failures.
    - 168 bare-metal or glass pairs (strata 140, precision review 28; 145 of them m) hold 0.119 of the confusion and
      0.028 of the recall failures. Their m confusion_long rate is 0.725.
- **Phase 4b registrations** (`outputs/sizing/phase5.md`):
  - **Source decomposition of confusion_long** (merged band; illumination only / geometry only / both):
    0.256 / 0.149 / 0.248 on the 42 and 0.113 / 0.326 / 0.329 on the 38.
    - Under the contour diagnostic: 0.203 / 0.062 / 0.185 and 0.078 / 0.160 / 0.232.
    - Recall: illumination only 0.757 / 0.871, geometry only 0.025 / 0.004, both 0.187 / 0.107.
  - **Gate evidence** for the pairs geometry alone relaxes:
    - At component level almost all have a post-subtraction relaxed node: m 0.148 of 0.149 / 0.323 of 0.327.
    - Locally (3 px) none has one, by construction. A relaxed node within about 3.1 px would make T(R_i) < 0.5 there.
      Raw step only: m 0.092 / 0.265; none: 0.057 / 0.062.
  - **Channels** (network resolution; diagnostic): mostly the Laplacian channel. m 0.112 of 0.149 / 0.240 of 0.327;
    occlusion 0.010 / 0.048; fold 0.023 / 0.027.
  - **Unresolved nodes:** 281,204 / 206,323. Crossed by any annotated pair: 2,085 / 1,087 (i 245 / 78, b 179 / 212,
    m 1,661 / 797).
    - adke_neel_037: 8,354 nodes (0.694 of its step nodes), of which 73 are crossed (72 by m).
    - Pairs whose zone (dilated 3 px) holds one: i 0.070 / 0.049, b 0.207 / 0.108, m 0.435 / 0.510.
  - **Attribution (valid forms):**
    - The 42 as Phase 4.
    - On the 38, H35-SB leave-one-out is Δrecall +0.0008, Δconfusion_long +0.0068 [0.0000, 0.0202], D(0.25) −0.0009.
      release alone is +0.0008 / 0.0000; piece_drop leave-one-out is 0.0000 / +0.0068, D(0.25) −0.0017.
- **New registrations:**
  - **i-split causes** (the 42 / the 38): total 0.357 / 0.265.
    - (a) keep_split on the i edge 0.052 / 0.034.
    - (b) a nearby distinct material edge 0.249 / 0.215.
    - (c) appearance veto 0.056 / 0.017.
    - (d) no merge path 0.001 / 0.000.
  - **Lightness-like share:** of m false merges 0.847 / 0.879; of b false merges 0.954 / 1.000; of the combined
    confusion_long numerator 0.711 / 0.719.
  - **θ:**
    - T has 1,137 / 511 pairs. i-pair θ q0.95 = 0.214 / 0.112 rad.
    - Reach at q 0.90 / 0.95 / 0.99: 0.184 / 0.043 / 0.000 on the 42 and 0.340 / 0.230 / 0.075 on the 38.
    - AUC T vs i: 0.696 [0.622, 0.776] / 0.748 [0.655, 0.833]. Lightness-like m vs i: 0.778 / 0.876. Chromatic m vs
      i: 0.953 / 0.970.
- **Candidate ceilings** (weighted, the 42 / the 38; full table with CIs in phase5.md):

  | candidate | weight-level ceiling | region-level ceiling | dependencies |
  |---|---|---|---|
  | Step 5, b-edge policy | recall 0.008 / 0.004 (T(R_i) 0.018 / 0.006) | b false merges 0.116 / 0.165 of m + b | needed before the gate, which costs b 0.065 / 0.011 of b weight |
  | Step 6, gate + depth option | component gate: confusion 0.001 / 0.003 at recall cost 0.000. Local gate under the ruled evidence: up to the geometry-only confusion 0.149 / 0.326 at recall cost 0.025 / 0.004 | depth option: false merges 0.010 / 0.035; i-split cost 0.007 / 0.001 | b cost until step 5 |
  | Step 7, continuation override | recall ≤ 0.020 / 0.007 (T(R_i) 0.038 / 0.011); confusion risk ≤ 0.226 / 0.131 | none | upper bound from unresolved nodes; not re-tested |
  | Step 8, linking, pass-2, anchor | the step-7 sets (overlap) | i splits 0.357 / 0.265; lightness-like m false merges 0.212 / 0.117 of m + b | the brightness bound needs linking |
  | θ-based p_mat resolver | confusion at θ > i q0.95: 0.024 / 0.218, recall cost 0.029 / 0.027; bound (all lightness-like): 0.464 / 0.552 | false merges 0.007 / 0.024 (bound 0.322 / 0.282) | none for weight; regions need cannot-links from p_mat |
  | working_default − piece_drop | measured: Δrecall −0.0008 / 0.000, Δconfusion −0.0022 / −0.0068 | Δ false merge −0.0005 / −0.0043; Δ i split −0.0065 / +0.0034 | its own A/B under the adoption rule |

- **[flag, mine] Under the ruled evidence source, the step-6 gate is either inert or the same as "geometry never relaxes
  alone".** Where geometry alone relaxes, T(R_i) ≥ 0.5, so no post-subtraction relaxed node lies within about 3.1 px.
  - A local gate (evidence near the pixel) therefore finds support only from b-adjudicated nodes. Until step 5 that is
    the illum_only config, whose bundles already exist (illum_only_regions_v1).
  - A component-level gate finds a relaxed node somewhere on nearly every geometric band and removes about 0.1–0.3% of
    the confusion.
  - So a useful gate needs an evidence rule between the two: e.g. local step-like evidence at the geometric band, or
    b adjudication. The rejected raw-step source is the one with local reach (0.092 / 0.265 of m).
- **[flag, mine]** H35-SB does not help on the 38 (D(0.25) −0.0009). Its gain on the 42 is mostly glossy-set, as Phase
  3 showed.
- **[flag, mine]** The 38 carry twice the 42's geometry-only confusion (0.326 vs 0.149), mostly the Laplacian channel.
- **Proposed order (mine; the owner decides):**
  1. **Step 6 (gate), with its evidence rule revisited first** (flag above). It addresses the largest weight-level
     block, the geometry-only confusion (0.149 / 0.326), at a small recall cost (0.025 / 0.004).
     - The training-side sweep (ruling 4) already compares working_default and illum_only, i.e. the two ends of this
       gate.
  2. **Step 5 (b-edge policy).** It is the gate's dependency (b cost 0.065 / 0.011 of b), and it supplies the
     b-adjudicated evidence the ruled gate needs. Its own weight ceiling is small (recall 0.008 / 0.004); its region
     ceiling is b false merges (0.116 / 0.165 share).
  3. **Step 8 (linking, then pass-2 and the global anchor).** It addresses the largest region-level errors: i splits
     0.357 / 0.265, three quarters from nearby material edges, and lightness-like false merges (0.85–1.0 of all false
     merges). It is the heaviest build, and the brightness bound depends on it.
  4. **θ-based p_mat resolver.** Separation is moderate (AUC 0.70 / 0.75) and reach at q0.95 is small on the 42
     (0.043). It is better as a pass-2 resolver after linking than as a pass-1 module.
  5. **Step 7 (continuation override).** Its recall ceiling is small (≤ 0.020 / 0.007) against a large confusion-risk
     bound (≤ 0.226 / 0.131). It stays parked, not re-tested.
  6. **working_default − piece_drop.** The effects are within noise on the 42 and slightly favourable on the 38
     (D(0.25) +0.0017). It needs its own A/B; low priority.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/sizing/sizing.json`: `248093d327c4c0142f47b22cab53c78c2ea6f3efd157d0b646f4be06e0fe7b95`
  - `edge_pipeline/outputs/sizing/records.json` (per-pair indicators): `739cbcba231a1882790c278f1801400138e0183c86ddf3f5605d9213c58aed0e`
  - `edge_pipeline/outputs/sizing/partH.md`: `a1d87be1c7bcbf7a86e4129f1f5264b7e55faa77a7e391e6aa0bfb8a69da3879`
  - `edge_pipeline/outputs/sizing/phase5.md`: `82540820e1db71703424096abe450143edf3168dc6c804eca18f81bf4bb8d800`

## 2026-11-27: edge_pipeline Phase 5 review rulings and Phase 6 scope (owner-approved; recorded before any Phase 6 run)

- **Ruling 1, the step-6 evidence rule:**
  - The ruled gate is a tautology. Wherever geometry relaxes alone, T(R_i) ≥ 0.5, so local post-subtraction evidence
    never supports it. Gated on local evidence it equals illum_only until b-adjudicated nodes exist; gated on the whole
    band it is inert.
  - Raw-step evidence stays rejected. No middle evidence rule is written now.
  - The first run's w is chosen by the training-side loss-level sweep among the geometry arms built in this phase. The
    sweep report includes an L-map visual check at creases.
  - An evidence rule is revisited only if an arm with geometry relaxation wins at decomposition level.
- **Ruling 2, parameterisation for the training layer:** log L = a·n, with n the edge_pipeline ISD (the resize-512 ViT
  map, oriented to a positive sum), carried in the bundle (schema bump, Part A). A grey term is a later ablation.
- **Ruling 3, glossy, metal and glass:** no special loss mask in the first run. Network metrics are reported split
  into glossy and non-glossy, with metal / glass pairs separately.
- **Ruling 4:** the sweep's selection score is registered before the sweep.
  - Primary: reflectance consistency across i pairs (Prof. Maxwell's metric 1).
  - Constraint: illumination leak across m pairs, with lightness-like m reported separately.
  - It is finalised in the training-layer prompt, using the grader inventory below.
- **Ruling 5, plan note (nothing built):** after the training layer, the order is:
  - the first run;
  - build step 8 (linking), with the first run as its local-anchor baseline;
  - the θ resolver, as a pass-2 resolver;
  - build step 5, only if an arm without geometry-alone relaxation is adopted.
  - Build step 7 stays parked. working_default − piece_drop and the depth-edge region option are deferred.
- **Ruling 6, queued (not built):** region builder v2 with junction-aware coverage, i.e. only material nodes whose
  contour runs along Γ_uv count. Motivation: 0.249 / 0.215 of i splits come from cannot-links set by a nearby, distinct
  material edge.
- **Phase 6 scope (pre-training): the ISD in bundles, and a geometry-arm A/B.**
  - **Part A, bundle schema bump (ISD):**
    - Add an ISD field: the exact ISD array material_edges consumes (the resize-512 ViT map, brought to full
      resolution as the detector does), renormalised to unit length, oriented to a positive component sum, float32.
    - Rewrite the bundles of every region config, including the Part B arm if built. working_default (no regions)
      stays untouched as the parity artefact.
    - Gate: every existing array is byte-identical to the Phase 5 bundles, 80 / 80 per config, and only the ISD field
      and the hashes change. The field equals the detector's own input after orientation. Unit norm and positive sum
      hold at every pixel. Bundles round-trip through bundle_reader (numpy only), and a second run is deterministic.
  - **Part B, a third geometry arm (working_default minus the Laplacian channel):**
    - Recipe check first: from the cached network-resolution channels, recompute the stored full-resolution geometry
      w with the recipe the geometry code uses. It must reproduce the stored w bit for bit on all 80.
    - If it does: build w_geom_nolap with the same recipe on the depth and fold channels only, and write config
      working_default_nolap_regions_v1 (w = clip(min(T(R_i), T(R_g′)), 0.05, 1), the same regions, its own config
      hash, bundles for all 80).
    - If it does not: the geometry code is not modified in this phase. Report what an export-only stage_b option
      would take (changes, runtime, whether existing outputs stay byte-identical), and skip the arm.
  - **Part C, paired weight-level A/B** (registered in METRICS.md before the run):
    - Arms: working_default_regions_v1, illum_only_regions_v1, and working_default_nolap_regions_v1 if built. Every
      pair of arms is compared.
    - Reported, for the 42 and the 38 separately, with the contour diagnostic alongside: Δrecall, Δconfusion_long,
      D(0.25) and D(0.5) on the combined metric; pass/fail primary, continuous secondary; weighted and unweighted; 95%
      paired image-bootstrap CIs; the break-even λ per comparison and set; and each confusion change split into
      chromatic and lightness-like m.
    - Informative only: no arm is eliminated at weight level. Every built and validated arm goes to the training-side
      sweep.
  - **Read-only checks (reported with this phase):**
    - Glossy counts from split100.json: how many glossy images are in train and in val, with their stems.
    - Grader inventory (metrics/): every network-level metric (name, definition, pair types, whether it reads
      predicted L, R or both); whether Prof. Maxwell's metric 1 (Δr across i pairs) is implemented; what the s and d
      pair types mean; the interface for passing predicted arrays from a training layer.
  - Stop after Phase 6 and report.

## 2026-11-27: edge_pipeline Phase 6 (ISD in bundles, geometry recipe check, geometry-arm A/B): results (branch edge-pipeline)

- **Code** (each committed before its run):
  - Part B recipe check: 9772bea and 587816f. The second fixed an import path; the first attempt failed at import,
    before any output.
  - METRICS Part C registration: dfde5a2.
  - Part A: b733d0b (schema 0.4, isd field, rebundle tool, tests; 103 pass).
  - Part C: 5c82d1a.
- **Part A: bundle schema 0.4 with the isd field** (`edge_pipeline/outputs/phase6/isd_rebundle.json`):
  - isd = `adapters.isd_field` of the stored ISD tiff as the detector reads it (cv2 IMREAD_UNCHANGED): material_edges.
    boundary_strength's own normalisation lines (float64 unit, then float32), negated where the unit vector's sum is
    < 0. float32 (H, W, 3).
  - Both region configs rewritten. working_default (no regions) is untouched: it stays the schema-0.3 parity artefact,
    and bundle_reader reads 0.3 and 0.4.
  - Gate (80 / 80 for both working_default_regions_v1 and illum_only_regions_v1):
    - Every Phase 5 array is byte-identical; isd is the only new array.
    - The meta differs only by bundle_schema 0.4, schema_versions.bundle, provenance.components["schema.bundle"],
      content_hash and the new isd description; the region meta is equal.
    - isd equals an independent reconstruction of the detector's input: the tiff re-read, the detector's lines, and
      common.unit's sign.
    - The tiff is the one export_fields' run_image gate consumed (SHA-256 equal).
    - Unit norm: max |‖n‖ − 1| 5.1e-8. Positive sum at every pixel: minimum component sum 1.68. No pixel needed a sign
      flip (the stored maps are already positive).
    - bundle_reader round-trip with env.lock checked; the second run is deterministic.
  - **New hashes** (per image in isd_rebundle.json; SHA-256 of the sorted stem:content_hash lines):
    - working_default_regions_v1: `94142ef464fbc743790745274f559662489c1f1317656c97524beb600476aa99`
    - illum_only_regions_v1: `d0f4493fefce3b878ef42fabcfb0d52ea21caa8d448a475bf320c6f7a5b89b8a`
- **Part B: recipe check fails, so the Laplacian-free arm is skipped** (`outputs/phase6/geom_recipe.json`).
  - The geometry code's recipe (illum_baseline/stage_b.py `_process_one_geometry`, outputs.py `deliverable_w`):
    - w_net = elementwise min of the channels' w_net in float64 (`geom.channels.combine`, mode min, Laplacian role
      "channel");
    - w = to_stored(clip(cv2.resize(w_net float64, upright WxH, INTER_LINEAR), 0.05, 1)) → float16.
  - The cached w_net reproduces from the cached float16 channels on 80 / 80, since min commutes with rounding.
  - The stored full-resolution w reproduces on **0 / 80**. 2,059,359 of 65,963,520 pixels (3.1%) differ by one float16
    step (max 4.9e-4), and 577 pixels flip across 0.5.
  - Cause: stage B upsamples the float64 network-resolution min, but the cache holds the channels only in float16. The
    rounding before interpolation changes the result.
  - The geometry code was not modified.
  - **What an export-only stage-B option would take** (not done):
    - Changes: none to the geometry code. Either a new config file with `channels: [depth, fold]` and a new run name,
      run through the existing `illum_baseline stage-b` on the cached stage-A outputs; or a new export-only script that
      calls `stage_b.run_geometry` and `outputs.deliverable_w` and writes min(depth, fold) and, as the check, the full
      min.
    - Correctness: with the Laplacian in role "channel", the depth and fold channel outputs do not depend on it. The
      check must reproduce the stored geom_v1_1 w bit for bit; the HELDOUT_PROTOCOL re-run showed stage B is
      bit-reproducible.
    - Runtime: stage B measured about 11–12 s per image in Phase 4b (stage A is cached and not rerun), so about 15 min
      for the 80, single process.
    - Existing outputs stay byte-identical: only a new folder (stage_b/<new run>/ or outputs/) is written; stage_a and
      stage_b/geom_v1_1 are only read.
- **Part C: paired weight-level A/B** (`outputs/phase6/ab.md`). Arms: working_default_regions_v1 (A) and
  illum_only_regions_v1 (B). Informative only.

  | set | Δrecall p/f | Δconfusion_long p/f | D(0.25) | D(0.5) | λ* (break-even) |
  |---|---|---|---|---|---|
  | the 42, merged band | +0.0253 [+0.0132, +0.0383] | +0.1750 [+0.1262, +0.2349] | −0.0185 [−0.0370, −0.0008] | −0.0623 [−0.0938, −0.0353] | 0.144 [0.074, 0.244] |
  | the 42, contour diagnostic | +0.0253 | +0.0615 [+0.0396, +0.0898] | +0.0099 [−0.0035, +0.0252] | −0.0055 [−0.0238, +0.0128] | 0.411 [0.200, 0.788] |
  | the 38, merged band | +0.0040 [+0.0000, +0.0113] | +0.3560 [+0.2928, +0.4171] | −0.0851 [−0.1008, −0.0695] | −0.1741 [−0.2049, −0.1434] | 0.011 [0.000, 0.031] |
  | the 38, contour diagnostic | +0.0040 | +0.1599 [+0.1162, +0.2041] | −0.0360 [−0.0476, −0.0243] | −0.0760 [−0.0979, −0.0544] | 0.025 [0.000, 0.071] |

  - In every row A is better only for λ < λ*: geometry relaxation buys recall at a confusion price.
  - Confusion change by class (merged band, pass/fail, weighted; parts of all m):
    - The 42: chromatic +0.106, lightness-like +0.068, unclassified +0.002. Within class: chromatic +0.277,
      lightness-like +0.111.
    - The 38: lightness-like +0.212, chromatic +0.144. Within class: +0.311 / +0.454.
  - Continuous forms and unweighted values agree in sign; full tables in ab.md.
  - **[flag, mine]** On the 42 under the contour diagnostic the comparison is near even (D(0.25) +0.010, CI spanning
    0). The merged-band rule, which is the metric, counts geometric bands merged with illumination bands as long.
- **Read-only checks:**
  - **Glossy (split100.json glossy_pool):** 21 images; train 13, val 4, test 4 (test stems not listed).
    - Train: acharya_mrudula_048, acharya_mrudula_072, acharya_mrudula_076, acharya_mrudula_113, adke_neel_037,
      baskar_akilan_013, baskar_akilan_030, taiwei_cui_089, taiwei_cui_097, taiwei_cui_100, taiwei_cui_105,
      visaria_keval_025, visaria_keval_094.
    - Val: baskar_akilan_005, gade_surabhi_013, visaria_keval_036, visaria_keval_069.
  - **Grader inventory** (metrics/ working copy = metrics-v1 65f8c5c; read-only; a background agent did the audit and I
    spot-checked it):
    - **Inputs:** the grader reads predicted log R only. ℓL = ℓI − ℓR (`core/io.py` derive_log_L); an optional log_L
      is checked against it at 1e-5. Patch statistic: per-channel median over each end's (2r + 1)² patch. Channel-RMS
      norm.
    - **Kinds:** i, m, b, s_random / s_targeted (by pool) and d_R / d_L / d_unscored (by the material and illumination
      labels). E = ‖ΔℓR‖ for i, s and d_R; E = ‖ΔℓL‖ for m and d_L. H = the profile excursion (H_R or H_L).
    - **Pass rule:** widened, τ 0.10. Exclusions: low_snr, invalid, unsure, low_contrast.
    - **Headline:** ER_i, ER_m, Split = (ER_i + ER_m)/2, Leak = ER_s_random, Long-range = ER_d_R, with image-cluster
      bootstrap CIs. Companions: mean / median E and leaked fraction E / ‖ΔℓI‖.
    - **Other blocks:** a b both_step diagnostic; strata (including glossy pool, i and m only); dense diagnostics D1–D3,
      CLI only. D4, A1 and A2 are "n/a: no region source".
    - **Prof. Maxwell's metric 1** is not implemented under that name.
      - Its quantity, E = ‖ΔℓR‖ per i pair ("R-leak"), is computed. It enters ER_i coupled with H_R, plus the mean /
        median companions with no CI.
      - There is no Δr-only i score with a CI, and the selection score is hard-wired to Split.
      - There is no lightness-like / chromatic split of m, and no metal / glass labels.
    - **s:** a no-edge pair of one material and one light (pool random or targeted; lighting lit or shadow). Random s
      gives Leak.
    - **d:** a distant pair (≥ 150 px). material same → d_R, Long-range; material different with illumination same →
      d_L, a diagnostic only; anything else is unscored.
    - **Interface:** `core.api.Grader(split, config=None, *, test=False, images=None)`. `.grade({stem: log_R},
      log_L=None, log_I_input=None)` takes full-resolution stored-frame (H, W, 3) natural-log arrays in the loader's
      ℓI units (log max(I, 1)). Test is refused unless test=True. The CLI takes npz key log_R float32.
    - On metric-pair-annotation and origin/main the grader is older: no core/api.py, and no tie_slack in the widened
      rule.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase6/geom_recipe.json`: `1602870514d1c738caa1605a63c1a73ce29fe1a73dfbd19c43d2107dbcde71ef`
  - `edge_pipeline/outputs/phase6/isd_rebundle.json`: `b34a86b9d405ff615ba048af2efc69d3f4be0b08d0f956e5c2f853c3c01f1536`
  - `edge_pipeline/outputs/phase6/ab.json`: `1886952c4e2c7b11b04a2d5792b8336854502c750e7fc358d19c27bd1076eeb8`
  - `edge_pipeline/outputs/phase6/ab.md`: `fcbf05897e489b6f3e8ef0a1217d65cb2d6ed78bb3a81900de0cd87b3a8b8eac`

## 2026-11-27: Phase 6 review rulings and Phase 7 scope (owner-approved; recorded before any Phase 7 run)

- **Ruling 1, the third geometry arm:** build working_default_nolap_regions_v1 through the export-only route: a script
  that calls the geometry code's own run_geometry and deliverable_w, with no geometry code changes and output to a new
  folder only.
  - Gate first: the same script with all three channels must reproduce the stored full-resolution w bit for bit on all
    80.
  - Then build w_geom from the depth and fold channels only, and write schema-0.4 bundles for all 80 (same regions, isd
    and masks; its own config hash).
  - Add the arm to the paired weight-level A/B: all pairs of arms, with the same registered outputs as Phase 6.
  - If the gate fails, skip the arm and report.
- **Ruling 2, sweep arms:** every built and validated arm goes to the sweep; no arm is eliminated at weight level.
  - Recorded: illum_only already passes the weight-level adoption criterion at λ = 0.25 on both sets. It is robust on
    the 38 and depends on the length rule on the 42 (contour diagnostic near even).
- **Ruling 3, selection score** (amends Phase 5 ruling 4): the grader's Split, an error rate, so lower is better.
  - Secondaries are computed in the training layer from the grader's per-pair output, without modifying the grader:
    - Prof. Maxwell's Δr-only on i pairs, with an image-bootstrap CI;
    - ER_m split into chromatic and lightness-like m (Study 1 class);
    - glossy / non-glossy, and metal / glass pairs, each with CIs;
    - Leak and Long-range.
- **Ruling 4, grader interface:** metrics/ stays untouched as the evaluation authority.
  - log I comes from the grader's own loader: full resolution, stored frame, natural log of max(I, 1).
  - Predictions are passed as {stem: log I − a·n}.
  - test=True is never passed.
- **Ruling 5:** Retinex is used in evaluation only, never in training (Part D).
- **Phase 7 scope: training layer, loss-level sweep, smoke test.**
  - **Setup:**
    - A new package training/ at the repo root, on a new branch training created from edge-pipeline HEAD.
    - It reads loss inputs only through bundle_reader and log I only through the grader's loader. It uses the split
      guard, and test images are refused everywhere.
    - Environment: an existing env that already has torch with CUDA (e.g. geometry's), with its lock hash in every run's
      provenance. Grade in-process if the grader's dependencies are present there, otherwise through the grader CLI with
      npz files in the metrics env.
    - Install or download nothing; if something is missing, list it and stop.
  - **Part A, the loss** (unit-tested before any sweep run):
    - log L = a·n, with n the bundle's isd and a one scalar per pixel; log R = log I − log L.
    - Smoothness S (the existing branch's form): Charbonnier with ε = 1e-3, joint over channels, on log L; forward
      4-neighbour differences; each link weighted by the min of its two pixels' w; normalised by Σw over the batch;
      γ = 1 (0.5 and 2 are a later sweep axis).
    - Material M:
      - per pixel and per channel, near-L1 (Charbonnier, ε = 1e-3) toward a_r;
      - a_r is the stop-gradient 0.95 quantile of predicted log R over region r, per channel, computed over the region's
        eligible pixels;
      - region ids come from the bundle;
      - the boundary band, sky and saturated pixels are excluded from both the statistic and the loss, and regions below
        A_min get no anchor;
      - averaged over anchored pixels;
      - the quantile is vectorised (sort / scatter), with no Python loop over regions;
      - non-connected labels are supported (group ids, for linking later).
    - Total = S + λ_m·M. The two extra terms of the existing branch are not used.
    - Unit tests: S = 0 at a = constant; the anchor carries no gradient; each mask is applied; the vectorised quantile
      equals a reference loop on random data; a constant shift of a leaves S and M unchanged.
  - **Part B, per-image optimisation utility:**
    - a(x) is optimised directly (no network), from a = 0 (L = 1, R = I), with Adam, a fixed seed and deterministic ops
      where possible.
    - The anchor is recomputed every step. It stops on a registered convergence rule (e.g. relative loss change < 1e-5
      over 50 steps, with a step cap).
    - The converged S, M and total per image are recorded; they are the U-Net's target loss values.
    - The global offset of a is a null direction for the loss and for every grader score. It is fixed only for display
      (zero-median a).
  - **Part C, loss-level sweep** (registered in METRICS.md before the run):
    - Grid: every built arm × λ_m ∈ {0.01, 0.03, 0.1, 0.3, 1}, at q = 0.95 and γ = 1, on all 80 train + val images.
    - Selection: the lowest Split on the 60 train images; exact ties go to the smaller λ_m.
    - Confirmation on the 20 val images: the selected config's val Split must not be significantly worse than the best
      config's val Split (the paired image-bootstrap 95% CI of the difference includes 0, or favours the selected
      config). If it fails, report and stop.
    - Visual set: 6–8 stems (crease-heavy and glossy, train + val), chosen by a label-free rule recorded before the run.
      For each arm at the selected λ_m, L and R maps for these stems.
  - **Part D, Retinex reference rows (evaluation only):**
    - Search all branches for an existing Retinex implementation and report it. If none exists, implement colour
      Retinex as in the MIT intrinsic-images benchmark: a log-I gradient goes to R if its intensity or chromaticity
      gradient exceeds a threshold, else to L, and log R is reconstructed with a Poisson solve.
    - Thresholds tuned on a small grid registered before the run, by Split on the 60 train images; reported on train
      and val.
    - A trivial row: L = constant (log R = log I).
    - Both rows are graded on train and val alongside the sweep.
  - **Part E, U-Net smoke test** (with the selected arm and λ_m):
    - U-Net: 5 downsamplings, base 32, channels capped at 512, GroupNorm. Mixed precision, Adam with a cosine schedule,
      full images at batch 1.
    - Input: log I minus its per-image mean (network input only). Output: one channel, a, through a zero-initialised
      final layer, so a = 0 and log R = log I at step 0.
    - log R = log I − a·n, with log I from the grader's loader (not the mean-subtracted input). This is the residual
      step: the network never outputs log R directly.
    - Augmentation: horizontal flips, and global exposure shifts (a constant added to log I).
    - 200 steps with a fixed seed.
    - Report: step time and peak memory; the loss trend, with no NaNs; one grader call end to end on one val image;
      determinism (two runs give the same first-step loss).
  - **Report:**
    - The full grid, train and val: Split, ER_i, ER_m, Leak and Long-range, with CIs.
    - The ruling-3 secondaries at the selected λ_m, per arm.
    - The Part D reference rows.
    - Rank agreement between the arms' weight-level D(0.25) and their decomposition-level Split, at the selected λ_m
      and across λ_m.
    - The visual set, convergence statistics and timing.
  - **Read-only check** (for the first-run attribution): confirm that the grader's per-pair output joins the harness's
    per-pair cells by pair id; report key alignment and counts on the 42 and the 38.
  - Stop after Phase 7 and report. The first run starts on a separate go-ahead, with its evaluation registered there.

## 2026-11-27: Phase 7 results: nolap arm and three-arm A/B, training layer, drift finding (sweep not run), references, smoke test (branch training)

- **Branch training**, created from edge-pipeline at 8996486 (the rulings entry).
  - Each piece of code was committed before its run.
  - Three tool bugs were fixed between failed attempts; each failed before writing any output:
    - phase6_ab --out path (the md render only; ab.json was identical on rerun);
    - the grade_refs import order;
    - the grade.headline ER keys (the grader's entries carry rate / k / n).
  - Tests: edge_pipeline 103 pass; training 11 pass.
- **Ruling 1, the nolap arm** (export-only; geometry code unchanged):
  - Gate (`edge_pipeline/tools/geom_nolap_worker.py`: `stage_b.run_geometry` + `outputs.deliverable_w`, with each run
    folder's own config_resolved.yaml on the cached stage-A outputs):
    - all three channels reproduce the stored full-resolution w bit for bit on **80 / 80**;
    - the stored w_net and each channel's w_net are also equal on 80 / 80.
  - w_geom from depth + fold (`outputs/geom_nolap/<stem>.npz`, keyed to its input SHA-256s): its config is
    `policy.geometry_source: geom_v1_1_nolap`, hashed only when not the default, so the existing hashes are unchanged.
  - Config working_default_nolap_regions_v1: hash `53cab9f18f835051e7f9231fb053df12a8d4161dadb0eb3118c8452853701bde`.
  - Its schema-0.4 bundles for the 80, each 80 / 80:
    - every array except w and w_geom_term is identical to working_default_regions_v1 (isd, regions, masks, graph);
    - w_geom_term = clip(w_nolap, 0.05, 1) and w = clip(min(T(R_i), w_geom_term), 0.05, 1);
    - bundle_reader round-trip and a deterministic second run.
  - Mean relaxed share of pixels: 0.206, vs 0.298 for working_default_regions_v1.
  - **[note]** The graph's p_geom label still records the full geom_v1_1 evidence. Only the policy's geometry term
    changes.
- **Three-arm A/B** (`edge_pipeline/outputs/phase7/ab.md`; registered outputs as in Phase 6; merged band; pass/fail;
  weighted; the 42 / the 38):

  | A − B | Δrecall | Δconfusion_long | D(0.25) | λ* | contour-diagnostic D(0.25) |
  |---|---|---|---|---|---|
  | working_default − nolap | +0.019 / +0.001 | +0.083 / +0.181 | −0.002 [−0.015, +0.012] / −0.044 | 0.223 / 0.007 | +0.011 / −0.018 |
  | working_default − illum_only | +0.025 / +0.004 | +0.175 / +0.356 | −0.019 / −0.085 | 0.144 / 0.011 | +0.010 / −0.036 |
  | nolap − illum_only | +0.007 / +0.003 | +0.092 / +0.175 | −0.016 [−0.027, −0.008] / −0.041 | 0.073 / 0.016 | −0.001 / −0.018 |

  - Weight-level order by D(0.25), on both sets: illum_only ahead of nolap, nolap ahead of working_default.
  - On the 42 under the contour diagnostic, working_default is ahead of nolap, which is ahead of illum_only.
  - The Laplacian channel accounts for about half of geometry's confusion on the 42 and about half on the 38.
  - Informative only (ruling 2).
- **Ruling 2, recorded:** illum_only passes the weight-level adoption criterion at λ = 0.25 on both sets.
  - Against working_default: D(0.25) −0.019 [−0.037, −0.001] on the 42 and −0.085 [−0.101, −0.070] on the 38, i.e.
    working_default − illum_only is negative.
  - It is robust on the 38. On the 42 it depends on the length rule: the contour diagnostic is near even, +0.010
    [−0.004, +0.025].
  - Every built arm goes to the sweep: working_default_regions_v1, working_default_nolap_regions_v1, illum_only_regions_v1.
- **Environment:**
  - Torch work runs in geometry/dedicated (torch 2.14.1+cu130, RTX 4090 Laptop; uv.lock
    `77f8eb0379a56db1594996efb17745442f54d90e7ea309b848ace814b7da1a06`, recorded in every run record).
  - That env has the grader's dependencies but at other versions (numpy 1.26 vs 2.5.4, opencv 4.11 vs 5.0), so
    grading runs in-process in the grader's own pinned env (metrics/). Predictions are formed there as ℓI − a·n from the
    grader's loader.
  - Nothing was installed.
- **Part A, the loss** (`training/training/loss.py`), as specified. Unit tests pass:
  - S = 0 at constant a; the anchor carries no gradient; each mask is excluded from both the statistic and the loss;
  - the vectorised quantile equals numpy's quantile per region (random data, ties, non-connected labels);
  - a constant shift of a leaves S and M unchanged;
  - S equals the existing branch's IlluminationSmoothnessLoss to rel 1e-12.
  - **[flag, mine] "S = 0 at a = constant" and the shift invariance hold exactly only for a constant n.**
    - With the per-pixel ISD, log L = (a + c)·n changes by c·n(x), so the global offset of a is not an exact null
      direction of S, M or the grader (the grader is invariant only to per-channel constant offsets).
    - The tests use constant n, plus a documented real-n test: S at a = 1 is 0 < S < 0.05.
- **Part B and the sweep: the registered material term drifts; the sweep is not run** (`training/outputs/phase7/
  drift.json`; label-free, no grader, no labels).
  - Run: 3 train images, working_default_regions_v1, Adam lr 0.01, a fixed 3000 steps.
  - The median a over anchored pixels moves linearly:
    - λ_m 1: −9.9 / −19.9 / −29.8 at steps 1000 / 2000 / 3000, i.e. about lr per step, on all three images;
    - λ_m 0.1: −7 to −10 by step 3000;
    - λ_m 0.01: −0.5 by step 3000, still moving.
  - The masked pixels (band, sky, saturated, small regions) are not pulled and lag behind, which opens steps in log L
    at region boundaries.
  - Diagnostics only:
    - q 0.5 with stop-gradient does not drift (median a ≤ 0.7 at λ_m 1);
    - q 0.95 with the gradient through the anchor still drifts on 2 of 3 images (to about −28).
  - **[flag, mine] Cause:**
    - In every channel, 95% of a region's eligible pixels lie below its q = 0.95 anchor. The near-L1 term pushes them
      all up on every step.
    - One scalar a per pixel cannot absorb within-region chroma, so that push never vanishes. The re-computed anchor
      follows the pixels, so the loss is nearly flat along the drift.
    - The loss-change stop rule fires while a still moves (e.g. λ_m 1, lr 0.01 stopped at step 2026 with median a
      −20).
    - So the "converged" a, and every grader score, depends on lr and the stop rule, and the sweep's selection of λ_m
      would track the artefact.
  - The U-Net shows the same tendency: in the smoke test, the median a fell from 0 to −0.18 over 200 steps.
  - Options (for the owner; none taken):
    1. q = 0.5 (no drift, but the anchor is no longer the lit level);
    2. a one-sided or asymmetric penalty matched to q (pinball with weights q / 1 − q makes the q-quantile a fixed
       point);
    3. a drift-free anchor (fixed from log I, or updated slowly);
    4. projecting out the per-region mean of the M gradient (no net push per region).
  - Option 2 is my lean: it keeps the q-quantile "lit level" semantics and has a fixed point by construction.
- **Part D, reference rows** (`training/outputs/phase7/refs.json`; grader headline with its CIs):
  - Existing Retinex: only `metrics/core/retinex.classic_retinex` on metrics-v1 65f8c5c and the working copy. It is
    classic, not colour, Retinex. The MIT colour form is implemented in `training/training/retinex.py`.

  | row | train Split | train ER_i / ER_m / Leak / Long-range | val Split | val ER_i / ER_m / Leak / Long-range |
  |---|---|---|---|---|
  | trivial (ℓR = ℓI) | 0.4996 [0.4989, 0.5000] | 0.999 / 0.000 / 0.403 / 0.899 | 0.5000 | 1.000 / 0.000 / 0.428 / 0.924 |
  | classic Retinex (threshold 0.005, configured) | 0.4996 | 0.999 / 0.000 / 0.469 / 0.899 | 0.5000 | 1.000 / 0.000 / 0.527 / 0.924 |
  | colour Retinex, selected T_Y 0.05 / T_ρ 0.005 | 0.5068 [0.4989, 0.5140] | 0.993 / 0.020 / 0.444 / 0.890 | 0.5190 [0.5045, 0.5440] | 1.000 / 0.038 / 0.508 / 0.911 |

  - All 20 colour configs are worse than the trivial row on train Split (0.507 to 0.951). The selected one is the
    grid's most-to-R corner, as the existing classic Retinex note says ("best when all-R").
  - Secondaries (validated: the layer's ER_i / ER_m equal the grader's on every row):
    - Δr-only on i equals ER_i here: 0.999 / 0.993 train, because i pairs fail on E itself.
    - Mean E on i: trivial 1.73 train.
    - The glossy and non-glossy Splits, and the metal / glass ER (22 i and 126 m marked pairs in train, 18 m in val),
      are in refs.json.
- **Part E, U-Net smoke test** (`training/outputs/phase7/smoke.json`; placeholder config working_default_regions_v1 at
  λ_m 0.1, not a selection):
  - Step time median 0.093 s (p90 0.122) and peak memory 3.69 GiB at full 1023×768 resolution with AMP. No NaN.
  - Loss: the first-10-step mean is 0.374 and the last-10 mean 0.227; the trend is periodic because 60 images cycle.
  - Determinism: the first-step loss is 0.30422642827 in both of two independent runs.
  - End-to-end grader call on one val image (acharya_mrudula_039, 101 pairs, 0.06 s, no warnings): Split 0.5, ER_i
    1.0, ER_m 0.0, Leak 0.167, Long-range 0.733. Trivial on that image: Split 0.5, Leak 0.111.
  - **[flag, mine]** The exposure-shift augmentation reaches only the loss: the input is mean-subtracted, and adding c
    to log I shifts log R and every anchor by c. So it has no effect on S, M or the input; it is a no-op as specified.
- **Read-only join check** (`training/outputs/phase7/join_check.json`): the grader's per-pair (image, id) and the
  harness's (stem, "t=" + t) match one to one.
  - The 42: 4213 / 4213 (i 1900, b 328, m 1985), with no keys on one side only and types agreeing on all.
  - The 38: 1778 / 1778 (i 939, b 217, m 622).
- **Visual set** (registered rule; `training/outputs/phase7/visual_set.json`):
  - Non-glossy: visaria_keval_037, amir_adnan_071, acharya_mrudula_073, gade_surabhi_008 (val).
  - Glossy: visaria_keval_094, taiwei_cui_097, visaria_keval_036 (val).
  - The L and R renders await the sweep.
- **Not delivered, pending the drift ruling:** the full sweep grid and its selection and confirmation, the per-arm
  secondaries at the selected λ_m, the rank agreement between weight-level D(0.25) and decomposition-level Split, the
  visual-set renders, and the convergence statistics over the sweep.
- **Outputs** (SHA-256):
  - `edge_pipeline/outputs/phase7/nolap_gate.json`: `fac2c41630f3efb1ff13403cc2a088bb3fd99695c90335a6551afc5ec8deb24b`
  - `edge_pipeline/outputs/phase7/nolap_write.json`: `061a868c0f6a30a2fc1ab1c9c632ccb42c11f8b836a1bbd2e86ef4a1b10d5b36`
  - `edge_pipeline/outputs/phase7/nolap_bundles.json`: `589ec3e0e50dc17177f2c86838463506782e46b640314446dcafbccd0053c51b`
    (sorted stem:content_hash digest `2de3b7c80f75a3e66f3bf2cf242eb8cebcaec575d132786a8a10c7a58ce36df2`)
  - `edge_pipeline/outputs/phase7/ab.json`: `5800a9114d50d992eaabac694d4309b7bebb2485217da01fa20e529e3c405f23`
  - `edge_pipeline/outputs/phase7/ab.md`: `22e021044973afd637779eb542b54d2e00444c9f682afa269eceeb3364675d47`
  - `training/outputs/phase7/drift.json`: `8e1a8cedd977e8581633161840b593792c0898d2df1b745fc2bf2b2315afdb10`
  - `training/outputs/phase7/smoke.json`: `9c89fd4842b58ee78598cb1d895cdff2aa541fe9a7e39c94b36e2cc3a2fcb5b1`
  - `training/outputs/phase7/smoke_grade.json`: `88edb0ed083f6e4f438d88a57b67b5070984529ab9a3059185c4c9844f65a86c`
  - `training/outputs/phase7/refs.json`: `c831499ecb8dfe572fe8c1dac37e60cac4c55c1801bf880d0b2a114364d37cb5`
  - `training/outputs/phase7/join_check.json`: `9166801ffb169fd1a0cb2b11356f84ee5b67cfa91fd7b9c9697a97b8daf1928c`
  - `training/outputs/phase7/visual_set.json`: `aae98cdeac6261e38072da555b6f30b988e9952307c868c98181a5e0ed0c0d16`
  - `training/outputs/phase7/m_classes_metal.json`: `07b5cea63b51eeeef2880bee7a117748bbe5e6ce94686312b3b25ebf6ead413f`

## 2026-11-27: Phase 7 review rulings and Phase 7b scope (owner-approved; recorded before any Phase 7b run)

- **Ruling 1, material anchor: exact pinball replaces the symmetric near-L1 form.**
  - Per pixel and per channel, with u = log R − a_r: penalty = q·u if u ≥ 0, and (1 − q)·(−u) if u < 0. The kink is not
    smoothed.
  - a_r is the stop-gradient per-channel q-quantile of predicted log R over region r's eligible pixels, defined as the
    ⌈q·N⌉-th smallest value (inverted-CDF quantile). That order statistic minimises the pinball sum exactly;
    interpolated quantiles do not. It is recomputed every step.
  - The anchor statistic and the loss use exactly the same pixel set (same masks), or the cancellation breaks.
  - Rationale:
    - By the envelope theorem, this gradient is the exact gradient of F_r(x) = min_c Σ ρ_q(x − c), which is convex in
      log R and therefore in a. S is convex in a.
    - So each per-image problem is convex, and its optimum does not depend on the learning rate or the stop rule.
    - The symmetric form at q ≠ 0.5 has a net per-region push of (2q − 1) per pixel, is not the gradient of any
      objective, and drifts.
  - If smoothing is ever wanted, the anchor must then be the minimiser of the smoothed loss.
- **Ruling 2, unit tests for the new M:**
  - the finite-difference gradient of F_r (with c minimised exactly) equals the stop-gradient pinball gradient, on random
    data;
  - at the anchor, the net push over a region's eligible pixels is within one pixel's weight of 0;
  - the vectorised order-statistic anchor equals a reference loop;
  - masks are applied identically to the statistic and to the loss.
- **Ruling 3, the offset of a:** the corrected tests are accepted (constant n for exact invariance, plus one real-n
  test measuring the effect). The global shift of a is only weakly constrained, through ∇n and the variation of n
  within regions.
- **Ruling 4, augmentation:** the exposure shift is dropped (a no-op under the mean-subtracted input and the
  shift-invariant loss). Horizontal flips stay.
- **Ruling 5, display:** raw a, with no zero-median normalisation.
- **Ruling 6, reference bar:** the trivial row (train Split 0.4996, val Split 0.5000). The Retinex rows stay as
  context in every report.
- **Phase 7b scope: anchor fix, gate, two-stage loss-level sweep, smoke test.**
  - **Part A:** implement ruling 1 and pass the ruling-2 tests.
  - **Part B, convergence gate** (before any sweep run):
    - The 3 train images of the drift test, working_default_regions_v1; q 0.95 at λ_m 10 and 0.3, and q 0.5 at λ_m 10.
    - Pass, all required:
      - the median a over anchored pixels changes by < 0.01 over the last 1,000 steps;
      - learning rates 0.01 and 0.003 give the same Split within 0.005, with their max per-pixel |Δa| reported;
      - the loss decreases to a plateau.
    - Report the time per image per config and the projected total for Parts C and D. If any criterion fails or the
      projection exceeds 12 h: stop and report.
  - **Part C, sweep stage 1:** 3 arms (working_default, nolap, illum_only region configs) × λ_m ∈ {0.03, 0.1, 0.3, 1,
    3, 10} at q 0.95, on all 80 train + val images. It uses the registered Phase 7 convergence rule, with per-run
    convergence statistics. The stage-1 arm is the lowest train Split among these 18.
  - **Part D, sweep stage 2:** q 0.5 at the stage-1 arm × the same 6 λ_m, on all 80.
  - **Selection and confirmation** (registered before Part C):
    - The final pick is the lowest train Split over all 24 configs; ties go to the smaller λ_m, then to q 0.95.
    - Confirmation on the 20 val images: the pick's val Split must not be significantly worse than the best config's
      val Split (the paired image-bootstrap 95% CI of the difference includes 0, or favours the pick). If it fails:
      report and stop.
  - **Report:**
    - the full grid, train and val: Split, ER_i, ER_m, Leak, Long-range, with CIs;
    - secondaries at the pick and per arm at the stage-1 λ_m: Δr-only on i, ER_m chromatic / lightness-like, glossy /
      non-glossy, metal / glass;
    - the trivial and Retinex reference rows;
    - rank agreement between the arms' weight-level D(0.25) and their Split, at the stage-1 λ_m and per λ_m, for the
      merged-band and the contour forms;
    - the q comparison (stage 1 vs stage 2 at the stage-1 arm, per λ_m);
    - the recorded visual set (visaria_keval_037, amir_adnan_071, acharya_mrudula_073, gade_surabhi_008,
      visaria_keval_094, taiwei_cui_097, visaria_keval_036): L and R maps for each arm at the stage-1 λ_m and for the
      pick;
    - convergence statistics and timing.
  - **Part E, smoke test re-run:** 200 U-Net steps with the fixed loss at the pick (arm, λ_m, q), flips only. Report
    step time, peak memory, the loss trend, no NaNs, the median-a trajectory (first vs last 10 steps), and one end-to-end
    grader call on a val image.
  - Stop after Phase 7b and report. The first run starts on a separate go-ahead, with its evaluation registered there.

## 2026-11-27: Phase 7b results: Part A done, Part B convergence gate FAILS, stopped before any sweep run (branch training)

- **Part A** (93b28e2): exact pinball M with the stop-gradient inverted-CDF order-statistic anchor (⌈q·N⌉-th smallest;
  same eligible set for the statistic and the loss).
  - The ruling-2 tests pass (17 tests in all):
    - the finite-difference gradient of F_r (c minimised by brute force) equals the stop-gradient pinball gradient
      (q 0.95, 0.5, 0.8; the anchor pixel's FD lies in its subgradient interval);
    - the net push at the anchor satisfies |Σ| ≤ 1, one pixel's subgradient width q + (1 − q), for N 1–1000 and q 0.05,
      0.5, 0.9, 0.95;
    - the vectorised order statistic equals a reference loop and numpy's inverted_cdf;
    - the masks are applied identically to the statistic and the loss.
  - The S tests and the constant-n shift test pass as before.
  - Check: ℓI loaded in the torch env is byte-identical to the grader env's (4 images).
- **Part B, convergence gate** (`training/outputs/phase7b/gate.json`; tools gate_run.py and gate_grade.py, committed
  before running).
  - Setup: the 3 drift-test train images, working_default_regions_v1; (q 0.95, λ_m 10), (q 0.95, λ_m 0.3), (q 0.5,
    λ_m 10); Adam lr 0.01 and 0.003; a fixed 5000 steps.
  - **The drift is gone.** The median a over anchored pixels moves by at most 0.043 over steps 4000–5000, against about
    10 per 1000 steps before.
  - **But three of the four criteria fail:**
    - **a stable (< 0.01 over the last 1,000 steps):** 10 / 18 runs pass. Failures range 0.014–0.043 (λ_m 0.3 worst;
      also q 0.95 λ_m 10 on 048 and 073, and q 0.5 λ_m 10 on 073).
    - **lr invariance (Split within 0.005):** only q 0.95 λ_m 10 passes (Δ 0.0036).
      - q 0.95 λ_m 0.3: 0.7031 vs 0.7442 (Δ 0.041). q 0.5 λ_m 10: 0.6286 vs 0.6394 (Δ 0.011).
      - Max per-pixel |Δa| between the two lrs: 26 / 33 / 35 (λ_m 0.3 / q 0.95 λ_m 10 / q 0.5 λ_m 10).
      - 15–59% of pixels differ by more than 0.1, and 82–95% of those are eligible (anchored) pixels.
    - **Plateau** (L_5000 ≤ L_1000 and |L_5000 − L_4000| / L_4000 < 1e-3): 9 / 18 pass. At λ_m 0.3 the loss still falls
      3–9% over the last 1,000 steps.
    - **Projection:** passes, 2.3 h for Parts C + D with 3 GPU workers (6.9 h single). The registered rule's mean cost
      is 12.9 s per image per config.
  - **The registered stop rule:** at lr 0.01 it hits the 3000-step cap in 5 of the 9 runs. a at its stop differs from
    a at step 5000 by up to 37 per pixel. The Split at the rule's stop differs from step 5000 by 0.057 (q 0.95 λ_m 0.3:
    0.760 vs 0.703), 0.018 (q 0.5 λ_m 10) and 0.004 (q 0.95 λ_m 10).
  - **Context:** the Split of these 3 images at every gate config (0.63–0.74) is worse than the trivial row on the same
    images (0.50).
  - Per the ruling, the sweep (Parts C and D), the selection and confirmation, the report items and the smoke re-run
    (Part E needs the pick) are **not run**.
- **[flag, mine] Diagnosis:** the problem is convex but badly conditioned, with nearly flat directions.
  - Shifting a uniformly within one region moves its order-statistic anchor with it. So each region's offset is a
    near-null direction of M (exact when n is constant within the region), held only by S at the region's boundary
    links, whose weights are low (w down to 0.05 at relaxed edges).
  - Both terms are piecewise linear or near-L1 (pinball, and Charbonnier with ε = 1e-3), so the optimum set can be flat
    or wide.
  - Adam at a constant lr, with a 3000-step cap, ends at lr-dependent points of that set. The scores depend on which
    point.
- **Options (for the owner; none taken):**
  1. A convergent solver for this non-smooth convex problem: e.g. a primal–dual (Chambolle–Pock) or ADMM solver for
     weighted-TV-type S + pinball M on the GPU, with a duality-gap stop. Its optimum is learning-rate-free by
     construction.
  2. Adam with a decaying schedule (e.g. cosine to 0 over a fixed budget), gated on two budgets instead of two lrs.
  3. A small strictly convex term to make the optimum unique (e.g. a tiny L2 on ∇a, or a larger Charbonnier ε). This
     changes the loss.
  4. Judge the gate on the loss value rather than on a or Split: the loss is lr-invariant, but the scores are not.
  - My lean: 1. It answers "what does this loss want" exactly. A U-Net trained with SGD would then be compared against a
    well-defined per-image optimum.
- **Outputs** (SHA-256):
  - `training/outputs/phase7b/gate_run.json`: `389b76c07c19ba6f4bd7ca822e5a52cd5a0c680b5f9650da7a310b8c42388e2a`
  - `training/outputs/phase7b/gate.json`: `502d31736f6e7dc35053e45d5e5d32ba45d75725b2d3d54c0cb03efe370df967`

## 2026-11-27: Phase 7b review rulings and Phase 7c scope (owner-approved; recorded before any Phase 7c run)

- **Ruling 1:** the gate failure is non-uniqueness, not only conditioning. With both terms near piecewise-linear, a
  region's level is optimal over an interval set by its low-w boundary links. An exact solver certifies the optimal
  value, not a unique point, so uniqueness must come from the loss.
- **Ruling 2, strict convexity (option 3),** applied identically to the per-image optimisation and to the U-Net:
  - loss = S + λ_m·Σ_r F_r + δ·Q + η·mean(a²);
  - Q = Σ_links w_link·|∇log L|² / Σw, over the same links and weights as S: a tie-breaker preferring the smoothest L
    among equal-cost solutions;
  - η·mean(a²) pins the global level of a.
- **Ruling 3, solver (option 1):** solve jointly over (a, c), with c one explicit anchor per region and channel and no
  stop-gradient. A primal–dual method (e.g. Condat–Vũ: the smooth terms through gradients, the pinball through its
  prox), stopping on the duality gap.
- **Ruling 4:** diagnose the "worse than trivial" result before any sweep. A smoother n for the parameterisation is
  evaluated, not adopted.
- **Ruling 5:** the sweep and the smoke re-run wait for this phase's results.
- **Phase 7c scope: diagnostics, uniqueness fix, n candidates.**
  - **Part A, diagnostics** (current loss; no labels used for any choice):
    - A1: ER_i, ER_m and Split per image, for every Phase 7b gate run and for the trivial row.
    - A2, the constant-a test on all 80 train + val images: grade log R = log I − a₀·n for a₀ ∈ {−0.5, −1, −2}; report
      ER_i, ER_m, Split; the angle between the patch-median n at a pair's two ends, as a distribution for m, i and random
      s pairs (s is the no-edge control); and the per-image angular spread of n.
    - A3: rerun the Phase 7b gate on illum_only_regions_v1 (same images, settings, learning rates, step count), with
      the A1 breakdown.
    - A4: per region, for every gate run on both arms, |Δa| between the two learning rates (median within the region)
      against the share of the region's boundary links with w < 0.5: the correlation and a binned table.
  - **Part B, uniqueness fix (rulings 2 and 3):**
    - B1: implement the amended loss and the joint (a, c) primal–dual solver. Warm start: a = 0, c = the per-region,
      per-channel q-quantile of log I. Register a duality-gap tolerance. Check on small cases that at the solution
      each c is a minimiser of its region's pinball sum (within tolerance), and that the objective matches the
      stop-gradient formulation.
    - B2, choose δ label-free: δ ∈ {1e-4, 1e-3, 1e-2, 1e-1} with η = 1e-6. Pick the smallest δ at which the solution
      is unique (the B3 agreement criterion) at the worst gate setting (q 0.95, λ_m 0.3, working_default) on the 3 gate
      images. Report η's effect on Split (η = 1e-6 vs 0).
    - B3, uniqueness gate at the chosen δ, on the 3 gate images:
      - settings q 0.95 at λ_m 10 and 0.3, and q 0.5 at λ_m 10; arms working_default and illum_only;
      - two solver step-size settings must agree: max |Δa| < 0.01 over all pixels, Split within 0.005, and the duality
        gap below tolerance;
      - report the time per image per config and re-project the Phase 7b sweep total; stop if > 12 h.
    - B4, with the amended loss: ER_i, ER_m and Split on the 3 gate images, both arms, every B3 setting, against the
      trivial row.
  - **Part C, n candidates** (evaluated, not adopted; the detector and the bundles keep the per-pixel map):
    - (i) a per-image ISD, the normalised mean of the map, oriented to a positive sum;
    - (ii) a low-passed map, Gaussian σ = 64 px, renormalised and oriented.
    - For each: the A2 constant-a test (ER_m floor, angle distributions), and B4 with the amended loss on both arms.
  - **Stop conditions:**
    - if the B3 uniqueness gate fails at every δ in the grid, stop and report;
    - if, with the amended loss and a unique solution, both arms are worse than the trivial row (Split > 0.50) on the 3
      gate images for the original n and for both candidates, stop and report: the loss design itself needs
      rethinking.
  - **Report:** A1–A4, B1–B4 and C as specified, plus a mapping of each finding to three mechanisms: floating levels
    at relaxed m edges (A3, A4), n variation (A2, C) and the flat set (A4, B3).
  - Stop after Phase 7c and report. The sweep and the smoke re-run are not run.

## 2026-11-27: Phase 7c addendum, Part D: alignment and representability (owner-approved; recorded before any Phase 7c run)

- **Context:** the owner added Part D to the Phase 7c scope after the scope entry above was committed (5a78bd6), and
  before any Phase 7c run. It is cheap and uses existing outputs or the grader's per-pair output only.
- **Part D:**
  - D1: next to every Split, ER_i and ER_m reported in Parts A and B, the continuous per-pair errors: the median and
    mean of E on i pairs and on m pairs, from the grader's per-pair output.
  - D2, the representability ceiling under log L = a·n: for each annotated i pair (train and val), project the
    patch-median Δlog I onto n and count the pairs whose perpendicular residual exceeds τ. Report that ceiling on
    ER_i, and the same for a free 3-channel L, for the original n and for both Part C candidates.
  - D3, failure attribution by region status, for B4's runs: ER_m on m pairs with both ends in one region vs in
    different regions; ER_i on split vs unsplit i pairs.
  - If a Part B or Part C stop condition fires: build the oracle synthetic test (a known piecewise-constant R,
    L = exp(a_true·n) with cast shadows, and perfect w, regions and n), report whether the amended loss and solver
    recover the truth, and then stop.
- Definitions: METRICS.md, "Phase 7c, Part D".

## 2026-11-27: Phase 7c B1 prototype revisions (recorded after the label-free prototype, before B2)

- The registered duality-gap bound (the box form, A = 50) is unattainable on a real image: its box terms are 4 to 9
  times N·P after 1000 iterations. As the Phase 7c scope allows ("register a duality-gap tolerance" from a prototype),
  the stop now uses a tightened certificate that is still valid: a repaired dual point for c, plus f's strong
  convexity in a. The tolerance is 1e-3 relative and the cap 40,000 iterations, set by the 12 h budget.
- For speed, the iterations run in float32 through a compiled step; the gap and the checks are in float64. The box
  form is still reported for every run.
- The loss, the step settings, the warm start and the B2–B4 criteria are unchanged.
- Disclosed: the prototype ran on one gate image at the B2 setting. With no labels, it showed that the two step
  settings disagree by sup |Δa| ≈ 1 after 40,000 iterations at δ 1e-2 and 1e-1, almost entirely as per-region constant
  offsets. B2 is run as registered regardless.
- Definitions and numbers: METRICS.md, "Phase 7c, B1 prototype revisions".

## 2026-11-28: Phase 7c results: the B3 stop fires (no δ in the grid gives a unique solution); oracle recovered; stopped (branch training)

- **Summary:**
  - The first registered stop condition fires: no δ in {1e-4, 1e-3, 1e-2, 1e-1} gives a unique solution at the worst
    gate setting.
  - So B3 fails at every δ, because the worst setting is one of B3's settings on the same images and arm.
  - Per the Part D addendum, the oracle synthetic test was run, and it recovers the truth. Then I stopped.
  - B3 as a separate run, B4, Part C's B4 and D3 on B4's runs are **not run**. D3 is reported on B2's runs instead.
  - The sweep and the smoke re-run are not run.
- **Code:** f4e15be (solver, diagnostics, tests; before B2), ca773bd (B-part grader, oracle tool, K2T scatter). Tests:
  22 pass.
- **Part A, diagnostics** (no labels used for any choice):
  - **A1, per image** (working_default; a at step 5000):

    | config | lr | Split (048 / 072 / 073) | ER_i | ER_m |
    |---|---|---|---|---|
    | trivial | – | 0.500 / 0.500 / 0.500 | 1.000 | 0.000 |
    | q .95 λ 10 | 0.01 | 0.629 / 0.676 / 0.848 | 0.392 | 0.957 |
    | q .95 λ .3 | 0.01 | 0.614 / 0.733 / 0.938 | 0.766 | 0.640 |
    | q .5 λ 10 | 0.01 | 0.593 / 0.563 / 0.826 | 0.329 | 0.928 |

    - Pair counts per image: 92 / 43 / 23 eligible i pairs and 108 / 15 / 16 m pairs.
    - **D1** (median / mean E):
      - At λ 10: E_i = 0.05 / 0.30 to 0.35, E_m = 0.35 to 0.38 / 0.56 to 0.59.
      - At λ .3: E_i = 0.33 to 0.41 / 0.63 to 0.70, E_m = 0.17 to 0.20 / 0.38.
      - Trivial: E_i = 1.92 / 1.78, E_m = 0.
    - At λ 10, i pairs are mostly fixed (ER_i 0.33–0.39) and nearly every m pair breaks (ER_m 0.93–0.96). At λ 0.3 both
      are bad.
    - Image 073 is worst in every config.
  - **A2, constant a** (all 80; a₀ ∈ {−0.5, −1, −2}): ER_m = 0.000 for every a₀ and every n (bundle, i, ii).
    - Median E_m ≤ 1.3e-3. ER_i stays at 0.999–1.000, so Split = 0.4996–0.5000 (train), 0.5000 (val), the trivial row.
    - **The bundle n is near-constant within each image:**
      - The angle between a pair's two end-patch n's has median 0.04°–0.08°, p90 0.17°–0.38°, p99 0.65°–1.3° (i, m and
        s_random alike).
      - The per-image angular spread has median 0.24° and p95 0.56°, both medians over images. The worst image has
        p95 ≈ 3°.
      - The σ = 64 px low-passed map keeps norm ≥ 0.999 in every image.
  - **A3, the 7b gate on illum_only_regions_v1** (`outputs/phase7c/a3/gate_run.json`):

    | config | Split lr .01 / .003 | max abs Δa between lrs (illum_only) | max abs Δa (working_default, 7b) |
    |---|---|---|---|
    | q .95 λ 10 | 0.658 / 0.668 | 31.2 | 33 |
    | q .95 λ .3 | 0.673 / 0.698 | 1.7 | 26 |
    | q .5 λ 10 | 0.636 / 0.639 | 35.0 | 35 |

    - a stable: 10 / 18 runs. Plateau: 6 / 18.
    - The per-image pattern is as A1, slightly better than working_default at λ 0.3 (ER_m 0.61 vs 0.64).
    - The timings were contended (another GPU job was running) and are not used.
  - **A4, per region** (508 regions with boundary links; the regions are identical across the arms):
    - |Δa| between lrs rises with the share of weak (w < 0.5) boundary links only at λ_m 0.3:
      - working_default: Spearman 0.53 (p 3e-37). The bin medians run from 0.012 (share < 0.2) to 0.108 (≥ 0.8).
      - illum_only: 0.41 (p 2e-21), 0.013 to 0.117.
    - At λ_m 10 it is weak or none: 0.14 and 0.12 (working_default), 0.09 and −0.01 (illum_only). The |Δa| there is
      ≈ 0.1 at every share.
    - Boundary w has a floor of 0.05, so no region is isolated.
- **Part B:**
  - **B1, solver checks:**
    - Synthetic: passes (METRICS.md, B1 prototype revisions).
    - Real gate images, all B2 runs:
      - every c within 3.2e-4 of its region's exact pinball minimiser set (0 entries over 1e-3);
      - P/N vs the stop-gradient formulation at the same a: relative difference ≤ 1.8e-6;
      - no box hit.
  - **B2** (q 0.95, λ_m 0.3, working_default; 40,000-iteration cap; s = 1 and 0.25):

    | δ | max abs Δa between settings (048 / 072 / 073) | Split s=1 / s=.25 | gaps ≤ 1e-3 |
    |---|---|---|---|---|
    | 1e-4 | 1.66 / 1.51 / 1.76 | 0.6218 / 0.6186 | 1 of 6 |
    | 1e-3 | 1.90 / 1.86 / 1.81 | 0.6218 / 0.6186 | 1 of 6 |
    | 1e-2 | 1.13 / 1.30 / 1.53 | 0.6186 / 0.6186 | 1 of 6 |
    | 1e-1 | 0.94 / 1.00 / 1.23 | 0.6146 / 0.6146 | 0 of 6 |

    - **No δ is unique:** max |Δa| ≈ 1, against < 0.01.
    - The Split criterion alone would pass (Δ ≤ 0.003): the per-region level differences rarely flip a pair's pass/fail.
    - The tight relative gap at the cap is 7e-2 to 1e-1 (s = 1) and 1e-3 to 3e-2 (s = 0.25). Only 048 at s = 0.25 meets
      1e-3, at 31–33k iterations.
    - Run-to-run repeat (048, s = 1, δ 1e-1): max |Δa| 1.7e-4. The disagreement is not atomics noise.
    - η = 1e-6 vs 0 at δ 1e-1 (none chosen): Split 0.6146 vs 0.6146; max |Δa| 0.009 / 0.014 / 0.016.
    - Time per image per config: 33–49 s at the cap (mean ≈ 43 s at s = 1). Compile time (≈ 60–90 s per image shape) is
      separate.
    - Projection: 24 × 80 × 43 s / 3 ≈ 7.6 h, at the cap, unconverged.
  - **B3:** fails at every δ, by B2 (see the summary). Not run separately.
  - **B4:** not run (stop). For context, the B2 runs' Split is 0.615–0.622, against the trivial row's 0.500 on the same
    images.
- **Part C:** A2 run for both candidates (above; same result as the bundle n). B4 not run (stop).
- **Part D:**
  - **D1:** given with every row above. B2 at δ 1e-1, s = 1: E_i median 0.105 (mean 0.36), E_m median 0.162 (mean
    0.375).
  - **D2, representability ceiling on ER_i under a·n** (2836 eligible i pairs, train and val):

    | n | projection, widened tol | projection, plain τ | two-end span, unbounded | two-end span, abs(a) ≤ 5 | free 3-ch L |
    |---|---|---|---|---|---|
    | bundle | 0.166 [0.114, 0.229] | 0.187 | 0.043 | 0.159 | 0 |
    | per-image ISD | 0.195 [0.137, 0.262] | 0.216 | 0.195 | 0.195 | 0 |
    | low-passed | 0.170 [0.118, 0.231] | 0.192 | 0.045 | 0.166 | 0 |

    - The unbounded span needs end coefficients |a| of median 58 (bundle), because n_A ≈ n_B. It is not a physical
      ceiling.
    - The realistic ceiling is ER_i ≥ 0.16–0.20. For a free 3-channel L it is 0 by construction.
    - The residual ρ (projection, bundle): median 0.045, p90 0.15.
  - **D3, failure attribution** (B2's runs, δ 1e-1, s = 1; k / n):
    - ER_i on split i pairs (ends in different regions): 0.94 (47 / 50). On unsplit pairs: 0.50 (54 / 108).
    - ER_m on m pairs with both ends in one region: 0.66 (27 / 41). In different regions: 0.56 (55 / 98).
    - Identical in pattern at every δ.
  - **Oracle synthetic test** (`outputs/phase7c/oracle.json`; δ 1e-1, the largest grid δ, as none was chosen):
    - Setup: 384 × 384, 16 regions, two cast shadows crossing 11 regions, perfect w, regions and n.
    - **Recovered at all three settings, both step settings.** Outside the penumbra, |a − a_true − m| has median
      2e-4 to 7.5e-4 and p99 6e-4 to 3e-3.
    - The step settings agree: max |Δa| 0.0046 / 0.0049 / 0.0020. This passes the B3 agreement criterion.
    - The tight gap is still above 1e-3 at the cap (1.7e-3 to 0.25), so the certificate is the slow part even here.
- **Mechanisms** (the requested mapping):
  - **Floating levels at relaxed m edges** (A3, A4): **supported**, but they are not what makes the score worse than
    trivial.
    - At λ_m 0.3 the lr-sensitivity of a region tracks its weak-boundary share (A4: ρ 0.53 and 0.41).
    - illum_only, whose material-edge links keep w high, cuts the lr disagreement at λ_m 0.3 from 26 to 1.7 (A3).
    - In B2, 99% of the step-setting disagreement is per-region constant offsets.
    - But the Split barely moves between the floating solutions.
  - **n variation** (A2, C): **ruled out** as a cause of the m failures. Constant a gives ER_m = 0 for the bundle n and
    both candidates, and the bundle n varies by under 1° within an image.
    - n's one-dimensionality does cap ER_i at ≥ 0.16 (D2), the same for both candidates.
  - **The flat set** (A4, B3): **confirmed in practice, unresolved by δ**.
    - With η > 0 the amended loss is strictly convex, so the solution is mathematically unique.
    - But the region-level modes are so weakly curved, held only by δQ on the boundary links (w ≥ 0.05) and by η, that
      40,000 Condat–Vũ iterations leave the two step settings ≈ 1 apart at every δ ≤ 1e-1.
    - P/N differs between the two solutions only in the 4th digit.
    - The oracle has strong coupling (w = 1 off-penumbra, 16 large regions) and no such modes. It converges and
      recovers the truth.
  - **What makes Split worse than trivial** (D3, A1): i pairs that the region builder splits fail 94% of the time.
    - Each region's level is set independently by its own c, and the relaxed boundary between them does not tie them.
    - m pairs inside one region fail 66% of the time: the pinball flattens R across a merged material edge, and L
      absorbs the edge.
    - Both are input-side (regions and w), not loss-side: the loss recovers the truth when its inputs are right.
- **[flag, mine] Options (for the owner; none taken):**
  1. **Pin region levels across boundaries independently of w.** For example, a level term over adjacent regions'
     c (or a) that does not use the relaxed w, or Q on separate weights (w_Q = 1, or a floor well above 0.05).
     - This attacks the floating modes directly. Q with S's own weights cannot (B2).
  2. Accept the near-flat set, and judge uniqueness on what the U-Net will see: the loss value and the Split, which
     agree to ≤ 0.003 across settings. Then decide on the loss design from the Split being 0.61–0.62, against 0.50.
  3. **Region inputs first:** split i pairs fail 94% and same-region m pairs 66% (D3). The region builder and w at
     relaxed edges are the limiting inputs. The oracle says the loss itself is sound.
  - My lean: 3, together with 1. The oracle shows the loss and solver work with correct inputs. The real failures sit
    where the region map splits illumination edges or merges material edges.
- **Outputs** (SHA-256; outputs/ is git-ignored, not added):
  - `training/outputs/phase7c/a1_wd.json`: `958a7c4d85173e7ec382a7ba57bfed63fb1f1e1f0f4f42415d98941a477bc156`
  - `training/outputs/phase7c/a1_illum_only.json`: `94178f0591031e38b2341ad73070c408428cf40dceb7ef2de84bbb6a5f067591`
  - `training/outputs/phase7c/a2_bundle.json`: `f4d08564434d6f97927397a7cd28565f4ba6df1a8298833393db6d07fe6be61b`
  - `training/outputs/phase7c/a2_img.json`: `22ffb95988be47ed279d3911aee5a1582a483179c02714da8c4166de4ff5d5d6`
  - `training/outputs/phase7c/a2_lp.json`: `77a4e0ca9a7956d0753e1285589ea37fdc9f5540c83e5f170bc3a9c0bf05d5a7`
  - `training/outputs/phase7c/a3/gate_run.json`: `d744f8657dbc5c92c878d509a8cbbcef75d56941beb924f4a9bf242c5e94a724`
  - `training/outputs/phase7c/a4.json`: `26a3b10fb0da2cc15f8dfd5420dfe287add817ef3018a8650feea2d9ce9326e3`
  - `training/outputs/phase7c/grade_b2.json`: `8255a158f9ecdce630debdfe897273785e6eefd63ebae8673d5402494f5d8fe1`
  - `training/outputs/phase7c/grade_b2_eta0.json`: `0584d1c95b0efae1875edda64af0a80b85d29714c7f8b8e90d1ee997d927a729`
  - `training/outputs/phase7c/oracle.json`: `c82e260545656b51ce91f7bce16c8d1fa31eb178191e07d22f92be740f608617`
  - `training/outputs/phase7c/ncand/manifest.json`: `00ff59faf28f82768a197bd19704efe1cd79bc8c2b18fa45a1a5751c6618b8a2`
  - B2 run records (`training/outputs/phase7c/solve/b2/`, δ 1e-4 / 1e-3 / 1e-2 / 1e-1):
    `5da771beac85227f6bced97fb741bb90c6e1079b2ad9a583dc343320bea56393`,
    `261ccf6803ba5718631bbd1bace86e9790a310a118e17ff3729afbebcea13f43`,
    `2f5851ae5fd8aac8095c2d0fc10aa88f35387bb2fba5bfbc6d8b9ad81e7ec056`,
    `081238a7b810d38c8fc4d393fc59a7ebac4e6459e294dd27101cfc79097cdd98`
  - η = 0 run record: `c78c424f31f8e8867ebc160fb0952fc21c1595ef060d7f7e0a6001b2fcd130c5`. Repeat run record:
    `501e0e0f5888fa10d64cb1c6248a79bf8616c3fed044615772a057d7ad6217d1`.

## 2026-11-28: Phase 7c review rulings and Phase 7d scope (owner-approved; recorded before any Phase 7d run)

- **Ruling 1, findings accepted.**
  - The oracle passes: the loss and solver are sound, and the real-image failures come from the inputs (regions and
    w).
  - n variation is ruled out. The smoothed-n candidates are dropped, and the bundle n stays.
  - The a·n floor (at least 16–20% of i pairs unfixable by any a) is noted for the parameterisation decision.
  - Region-level offsets do not converge within the cap, but Split is insensitive to them.
- **Ruling 2, convergence criterion** (amends Phase 7c ruling 1). Agreement is judged on the loss value and on Split,
  not on a.
  - Two step settings agree if their final loss values agree to a relative 1e-3 and their Splits agree within 0.005.
  - a's disagreement (the sup, the 99th percentile, and the share explained by per-region offsets) is reported for
    information only.
- **Ruling 3, loss and solver for the sweep.**
  - The loss: the amended loss with δ = 1e-4 and η = 1e-6.
  - The solver: the Phase 7c primal–dual solver as used there (the tighter valid gap bound, tolerance 1e-3, a
    40,000-iteration cap, float32 compiled steps with float64 checks, deterministic mode off).
  - Optional: a coarse step that re-optimises one offset per region on the region-adjacency graph. It is allowed only
    if, on the 3 gate images, it reaches the same loss value (relative 1e-3) and Split (within 0.005) as the plain
    solver.
- **Ruling 4, process.** The disclosed Phase 7c changes are accepted. The heredoc append to METRICS.md is noted, with no
  rework; the edit tool only from now on.
- **Ruling 5, plan note** (nothing to build in this phase):
  1. this sweep, then a branch on its outcome;
  2. the parameterisation decision;
  3. region builder v2 (junction-aware coverage), with parameters selected by loss-level Split;
  4. linking, with the per-image optimum as its baseline and the v1.1 d pairs for precision;
  5. the pass-2 resolvers: brightness bound, θ, linking residual;
  6. the first U-Net run, once a configuration passes the beats-trivial gate.
  - The b-edge policy, the continuation override and working_default − piece_drop are unchanged.
- **Phase 7d, loss-level sweep** (all 80 train+val images; definitions in METRICS.md "Phase 7d"):
  - **Grid:**
    - Stage 1: the 3 arms × λ_m ∈ {0.03, 0.1, 0.3, 1, 3, 10} at q 0.95. The stage-1 arm has the lowest train Split
      among these 18.
    - Stage 2: q 0.5 at the stage-1 arm × the same 6 λ_m.
  - **Agreement check (ruling 2):** a second step setting on the 3 gate images for every config, and on all 80 for the
    final pick. Every failure is reported. If more than 2 configs fail, stop and report.
  - **Selection:** the lowest train Split over all 24 configs. Ties go to the smaller λ_m, then to q 0.95.
  - **Beats-trivial gate:**
    - the pick's train Split has a 95% image-bootstrap CI upper bound below 0.50;
    - the paired val difference (pick − trivial) has a 95% CI entirely below 0;
    - for every config, whether its train CI upper bound is below 0.50 is also reported.
  - **Val confirmation:** the pick's val Split is not significantly worse than the best config's val Split. The paired
    95% CI of the difference includes 0, or favours the pick.
  - **Branch:** A if the pick passes the beats-trivial gate and the confirmation; B otherwise.
  - **Report:**
    - the full grid, train and val: Split, ER_i, ER_m, Leak and Long-range with CIs, plus the continuous errors;
    - secondaries at the pick and per arm at the stage-1 λ_m: Δr-only on i pairs, ER_m chromatic vs lightness-like,
      glossy / non-glossy, and metal/glass pairs;
    - the trivial and Retinex reference rows;
    - the rank agreement between weight-level D(0.25) and Split (merged-band and contour forms);
    - the q comparison;
    - the visual set (L and R maps per arm at the stage-1 λ_m, and for the pick);
    - convergence: the share of runs reaching the gap tolerance, the iterations used, the agreement results and timing.
  - **Region-error attribution** (all 80; at the pick and per arm at the stage-1 λ_m; counts and CIs):
    - ER_i on split vs unsplit i pairs, and on split pairs by cause: (a) a material false positive on the i edge, (b) a
      cannot-link from a nearby distinct material edge, (c) the appearance veto, (d) no merge path;
    - ER_m on m pairs with both ends in one region vs in different regions, and on merged pairs by lightness-like vs
      chromatic.
  - **Representability decomposition** (train+val; the 42 and the 38; glossy and non-glossy separately):
    - the floor of i pairs under a·n, under a·n + grey, and under a free 3-channel L (0);
    - for the a·n-unfixable pairs, the split of the residual into its grey part and its chroma part.
  - **Smoke test** (branch A only): the 200-step U-Net smoke test at the pick (Phase 7b Part E, flips only), with one
    end-to-end grader call. Skipped in branch B.
  - Stop after Phase 7d and report the branch. Do not start the first run.

## 2026-11-28: Phase 7d results: the agreement stop fires after stage 1 (13 of 18 configs fail); stopped, no pick and no branch (branch training)

- **Summary:**
  - Stage 1 ran in full: 18 configs × 80 images, s = 0.25, 1,440 runs, 8.1 GPU-hours.
  - The registered agreement check (ruling 2) fails for 13 of the 18 configs, against the limit of 2. Per the
    registration, I stopped and report.
  - Not run or computed:
    - the stage-2 decision (amendment) and stage 2;
    - the final pick, the beats-trivial gate, the val confirmation and the branch;
    - the pick's 80-image agreement check, and the secondaries and region-error attribution, which are defined at the
      pick or with it;
    - the visual set, the rank agreement and the smoke test.
  - Computed from existing outputs:
    - the stage-1 grid;
    - the representability decomposition (independent of the sweep);
    - the addendum R1–R3, registered to be computed before the report.
- **Registrations during the run** (all before any result was viewed by the owner, and before any sweep result was
  graded):
  - the Phase 7d addendum (6a341e7);
  - the amendment making stage 2 conditional (1d5d8fa).
  - The running sweep was never stopped or modified.
- **Code:** 3a8f436, fc183c0, bb3832c, 4f14f54.
- **The agreement failures are the s = 1 check runs not converging within the cap:**
  - All 13 fail on the loss criterion. Per-image relative loss differences on the failing images are 1.0e-3 to
    4.2e-3; 17 of 54 image checks exceed 1e-3, and the median over all 54 is 5.5e-4.
  - Only 2 configs also fail on Split: nolap λ 1 (Δ 0.0068) and illum_only λ 3 (Δ 0.0099). The other 16 agree within
    0.0036.
  - The s = 1 runs met the gap tolerance in 0 of 54. The s = 0.25 runs met it in 16 of 54 on these images.
  - s = 1 ends at the higher loss on 47 of 54 images.
  - The 5 passing configs: illum_only λ 0.03 / 0.1 / 0.3, nolap λ 0.3, working_default λ 0.3.
  - Informational: sup |Δa| is 0.95–7.4. Per-region offsets explain 42–96% of var(Δa).
- **Stage-1 convergence** (s = 0.25):
  - 43.1% of runs met the gap tolerance (21–53% per config, rising with λ_m). The median iterations is 40,000 (the cap).
  - 20.3 s per run on average.
  - Checks: no box hit; P/N vs the stop-gradient form ≤ 4.7e-5 relative. 947 region-channel c entries over 1e-3 from
    the exact minimiser set in total, on unconverged runs.
- **Stage-1 grid** (q 0.95; train Split [95% CI] / val Split; train ER_i, ER_m; train E median / mean on i and m):

  | arm | λ_m | train Split | val Split | ER_i | ER_m | E_i | E_m |
  |---|---|---|---|---|---|---|---|
  | working_default | 0.03 | 0.625 [0.595, 0.657] | 0.640 | 0.971 | 0.278 | 0.46 / 0.74 | 0.008 / 0.21 |
  | working_default | 0.1 | 0.678 [0.644, 0.714] | 0.692 | 0.910 | 0.445 | 0.19 / 0.41 | 0.055 / 0.33 |
  | working_default | 0.3 | 0.712 [0.674, 0.750] | 0.752 | 0.824 | 0.599 | 0.12 / 0.27 | 0.16 / 0.43 |
  | working_default | 1 | 0.731 [0.699, 0.763] | 0.726 | 0.706 | 0.756 | 0.09 / 0.21 | 0.28 / 0.51 |
  | working_default | 3 | 0.685 [0.656, 0.715] | 0.672 | 0.507 | 0.863 | 0.08 / 0.20 | 0.34 / 0.56 |
  | working_default | 10 | 0.666 [0.637, 0.695] | 0.662 | 0.413 | 0.918 | 0.07 / 0.23 | 0.38 / 0.62 |
  | nolap | 0.03 | 0.616 [0.584, 0.651] | 0.624 | 0.967 | 0.264 | 0.42 / 0.72 | 0.007 / 0.21 |
  | nolap | 0.1 | 0.664 [0.630, 0.700] | 0.677 | 0.912 | 0.416 | 0.18 / 0.41 | 0.043 / 0.32 |
  | nolap | 0.3 | 0.706 [0.668, 0.744] | 0.732 | 0.823 | 0.589 | 0.12 / 0.27 | 0.15 / 0.42 |
  | nolap | 1 | 0.724 [0.693, 0.756] | 0.725 | 0.706 | 0.742 | 0.09 / 0.21 | 0.26 / 0.50 |
  | nolap | 3 | 0.675 [0.649, 0.704] | 0.671 | 0.494 | 0.857 | 0.08 / 0.19 | 0.32 / 0.56 |
  | nolap | 10 | 0.663 [0.634, 0.692] | 0.664 | 0.410 | 0.915 | 0.07 / 0.22 | 0.37 / 0.61 |
  | illum_only | 0.03 | 0.600 [0.569, 0.635] | 0.613 | 0.967 | 0.233 | 0.46 / 0.77 | 0.006 / 0.20 |
  | illum_only | 0.1 | 0.653 [0.620, 0.690] | 0.666 | 0.916 | 0.390 | 0.19 / 0.43 | 0.028 / 0.31 |
  | illum_only | 0.3 | 0.703 [0.669, 0.738] | 0.710 | 0.834 | 0.571 | 0.12 / 0.28 | 0.13 / 0.41 |
  | illum_only | 1 | 0.722 [0.692, 0.753] | 0.694 | 0.705 | 0.740 | 0.09 / 0.22 | 0.24 / 0.49 |
  | illum_only | 3 | 0.673 [0.647, 0.700] | 0.666 | 0.491 | 0.854 | 0.07 / 0.19 | 0.33 / 0.55 |
  | illum_only | 10 | 0.661 [0.632, 0.691] | 0.655 | 0.409 | 0.913 | 0.06 / 0.20 | 0.36 / 0.60 |

  - Reference rows: trivial train 0.4996 / val 0.5000; classic Retinex the same; colour Retinex 0.507 / 0.519.
  - **No config's train CI upper bound is below 0.50.** The lowest train Split is 0.600 (illum_only λ 0.03), and every
    config is worse than trivial.
  - The arm order is the same at every λ_m (illum_only ≤ nolap ≤ working_default on train). The stage-1 arm is
    illum_only, at λ 0.03 (stage1.json).
  - λ_m trades ER_i for ER_m monotonically.
  - Leak falls from 0.48 (λ 0.03) to 0.12 (λ 10). Long-range falls from 0.77 to 0.51.
- **Addendum, R1, region-correct Split** (unsplit i pairs and unmerged m pairs; train):
  - The best is illum_only λ 10: 0.541 [0.516, 0.567] (val 0.534). Then nolap λ 10 0.543 and working_default λ 10
    0.548. The worst is working_default λ 1: 0.652.
  - The reference rows on the same subset: trivial 0.4994 [0.4982, 0.5000], classic Retinex the same, colour Retinex
    0.504 [0.493, 0.515].
  - **No config beats trivial even on the region-correct subset.**
  - At λ 10 the region-correct ER_i is 0.21, but ER_m is 0.88: the unmerged m pairs still fail. L absorbs material
    edges even where regions v1 separates them correctly.
- **Addendum, R2, excess failure per region error** (train):
  - ER_i(split) − ER_i(unsplit) grows with λ_m: from 0.03 [0.02, 0.05] at λ 0.03 to 0.63 [0.56, 0.69] at λ 10
    (illum_only; 611 / 730 split vs 319 / 1543 unsplit).
  - ER_m(merged) − ER_m(unmerged) is 0.10–0.27 at every λ_m. At illum_only λ 10 it is 0.11 [0.09, 0.14]
    (619 / 626 vs 1095 / 1252).
- **Addendum, R3, provisional λ_m** (reported only, not a selection): λ 10 for all three arms.
  - Informational: the stage-2 condition (λ_R1 = 10 at the stage-1 arm) would have run stage 2. It was not evaluated
    or acted on, because the agreement stop came first.
- **Representability decomposition** (2836 eligible i pairs; τ 0.10):
  - The floor:

    | n | a·n | a·n + grey | free 3-channel L |
    |---|---|---|---|
    | all | 0.187 [0.133, 0.251] | 0.041 [0.011, 0.086] | 0 |
    | the 42 | 0.223 | 0.048 | 0 |
    | the 38 | 0.115 | 0.026 | 0 |
    | glossy | 0.231 | 0.016 | 0 |
    | non-glossy | 0.164 | 0.053 | 0 |

  - The a·n-unfixable pairs: grey part median 0.144 (p90 0.27), chroma part median 0.041 (p90 0.17). 78% are fixable
    by grey; 93% in the glossy images.
- **[flag, mine] Reading:**
  - The stop is a convergence-budget issue at s = 1, not Split instability. Under ruling 2 the Splits agree in 16 of
    18 configs, and the loss differences are at most 4.2e-3.
  - But even taking the s = 0.25 grid at face value, no config beats trivial on the full set or on the region-correct
    subset.
  - The registered pick would be conditional on regions v1, and is not a training configuration.
- **Options (for the owner; none taken):**
  1. Accept the stage-1 grid under a looser loss tolerance (for example 5e-3), or judge agreement on Split alone. Then
     run the stage-2 decision and stage 2 as amended.
  2. Re-run only the 54 agreement-check runs at s = 1 with a higher cap, to confirm that the loss gap closes. That is
     about 1 h.
  3. Treat the grid as diagnostic and go to the parameterisation decision (a·n + grey), and to regions v2. R1 shows
     that the loss fails m pairs even on correct regions, and the representability floor favours a·n + grey.
- **Outputs** (SHA-256; outputs/ is git-ignored, not added):
  - `training/outputs/phase7d/stage1.json`: `68fe75298651bb975a02fe4eaab968321e9723cf2679e77ae2ccb2098d4f52f1`
  - `training/outputs/phase7d/agree.json`: `0bd33b3608bd9490bcc26224457e9f650a4208482bdcb8998c5705341e12fcfa`
  - `training/outputs/phase7d/addendum.json`: `171f4ca35f0d120ba61ad011e30656736a54560e4aa61ae29bc105600e027eab`
  - `training/outputs/phase7d/ref_rows.json`: `0b9817050a2258710b9728e801ec7b83c615f3a25374752e9a748407dbf8d645`
  - `training/outputs/phase7d/region_status.json`: `faaf658e3849aa946ac952f96bbb3c50295fb940e859008bc890167449b3e344`
  - `training/outputs/phase7d/representability.json`: `078e3631298a2cf60560f07b2cda53d9d93b33e8dbf2e59daae7a1eabd0b346a`
  - Per-config grades: `training/outputs/phase7d/grades/*.json`; runs: `training/outputs/phase7d/runs/`.

## 2026-11-28: Phase 7d review rulings and Phase 7e scope (owner-approved; recorded before any Phase 7e run)

- **Coordination:**
  - A parallel CPU session (Phase 8e) runs in the prep-8e worktree. This session does not touch that worktree or its
    outputs.
  - This session's CPU threads are capped at 4 (taskset to 4 cores, and every thread-pool variable set to 4). The GPU
    is this session's.
- **Ruling 1:** the stage-1 grid is diagnostic only. The agreement rule is not relaxed and the backup runs are not
  repeated. No pick, no branch.
- **Ruling 2, illumination model:** a·n + grey is adopted. It cuts the share of shadow pairs that no illumination value
  can fix from 18.7% to 4.1%.
- **Ruling 3, arms:** illum_only is the primary arm for diagnostics. All three arms are re-checked later at a single
  λ_m, under the new solver, illumination model and regions.
- **Ruling 4, key finding:** on region-correct pairs at λ_m 10, shadow pairs whose ends share a region fail 21%, but
  material pairs across correctly separated regions fail 88%. Phase 7e finds out why.
- **Phase 7e: why correctly separated material pairs fail** (definitions in METRICS.md "Phase 7e"):
  - **Part A, the a·n + grey code:**
    - Cherry-pick the illumination-model code from prep-8b (d3954df, b06f7d3) into training. That is the a·n + grey
      and free-colour variants in the loss, the per-image solver and the U-Net head, including the change that applies
      the colour penalty to log L itself.
    - All tests must pass, and the a·n path must reproduce Phase 7d results on one image.
  - **Part B, an exact per-region offset solve:**
    - Given a current solution, solve for additive offsets per S2 region, with everything else held fixed, minimising
      the full loss. The offsets are added to a over the region's pixels, and to the grey channel when present.
    - Solve it exactly to a registered tolerance.
    - Block alternation: every 2,000 primal–dual iterations, one exact offset solve, then continue. Stop at the gap
      tolerance or the cap.
    - Unit test: on the Phase 7c oracle scene, alternation reaches the same optimum as the plain solver.
  - **Part C, runs:**
    - Images: the 3 Phase 7b gate images, plus 3 train images drawn with a fixed seed (stems recorded).
    - Settings: illum_only; λ_m ∈ {0.3, 3, 10}; the illumination models a·n and a·n + grey.
    - Variants per setting:
      - (i) the Phase 7d solver with its 40,000-iteration cap;
      - (ii) the same, with block alternation;
      - (iii) the Phase 7d solver with a 200,000-iteration cap, at λ_m 10 only.
    - For every run: whether the gap tolerance was met, the final loss and the iterations used.
  - **Part D, grading and mechanism breakdown:**
    - For every run: Split, and the shadow-pair and material-pair error rates (overall and on region-correct pairs),
      against the trivial row on the same images.
    - For every failing material pair across correctly separated regions:
      - the log L difference profile at 1, 3 and 10 px from the edge, classified (by a rule registered before grading)
        as a step at the boundary, a smooth ramp, or a texture-like difference;
      - the boundary's w (relaxed below 0.5, or not);
      - whether either patch overlaps the 2 px boundary band;
      - each region's internal spread of log I along n over its core pixels.
    - Failure shares by class, against four candidate mechanisms:
      1. unconverged region levels: failures that disappear with alternation or the longer cap, appearing as steps at
         the boundary;
      2. variation inside a region pushed into L: ramps or texture, growing with λ_m and with region spread;
      3. relaxed material edges: failures concentrated where w < 0.5;
      4. patch overlap with the boundary band.
  - **Registered reading:**
    - If block alternation brings the failure rate of correctly separated material pairs below 0.30 at λ_m 3 or 10,
      while shadow-pair errors stay at or below the variant-(i) level, record mechanism 1 as the main cause.
    - Otherwise, report the mechanism shares; no conclusion is drawn automatically.
  - Stop after Part D and report in plain language, avoiding internal codes.

## 2026-11-28: Phase 7e results: correctly separated material pairs fail because within-region variation is pushed into L, not because region levels are unconverged (branch training)

- **Registrations, all before any Part C run:**
  - 9d400b3: the scope and definitions.
  - 1e864da: the snapshot addendum.
  - 06e0dfc: the Part B unit-test revision.
- **Code:**
  - f5c4f2a and 0a9c422: the cherry-picked prep-8b commits.
  - 06e0dfc: the GPU path for a·n + grey, the exact offset solve and alternation, the runner and the grader.
  - d9afb8a: a grader fix for a run that stops exactly at a snapshot iteration. The data were unaffected.
  - Tests: 74 pass.
  - CPU capped at 4 threads throughout; the prep-8e worktree was not touched.
- **Part A:**
  - The illumination-model code was cherry-picked cleanly.
  - The a·n reproduction check passes on acharya_mrudula_048 (illum_only, λ_m 0.3), against its Phase 7d record:
    - the same iterations (16,000) and convergence flag;
    - the final loss within 4.6e-9 relative;
    - per-pair pass/fail identical on all 235 eligible pairs;
    - max |Δa| 2.0e-4 (run-to-run atomics).
  - The a·n + grey GPU step equals the cherry-picked solver's iterates (to 1e-10, in tests).
- **Part B:**
  - The exact offset solve passes its optimality test: no single-region offset improves the loss by more than 2.1e-8
    relative, over 6 seeded starts × 2 models.
  - One unseeded draw failed the 1e-7 check once. The test is now seeded, and offset-solve step-cap hits are
    reported per run.
  - **The registered oracle unit test failed as specified,** and was revised before Part C (METRICS.md "Phase 7e,
    Part B unit-test revision"). With 40,000-iteration caps neither solver converges on the oracle scene at δ 1e-4.
  - Revised test:
    - At λ_m 0.3 both reach the tolerance and agree to 7.6e-5. Alternation is 3.5× faster.
    - At λ_m 10 neither converges within 1,000,000 iterations. The certified intervals overlap, but alternation ends
      higher.
    - So "same optimum" is certified at λ_m 0.3 only.
- **Part C** (84 runs; 6 images: acharya_mrudula_048, 072, 073, plus taiwei_cui_075, taiwei_cui_080 and
  visaria_keval_037 drawn with seed 7):
  - Variant (i) met the gap tolerance in 1–5 of 6 images per setting.
  - Variant (iii) (200,000 cap) met it in 6 of 6 at λ_m 10, for both models.
  - Alternation changed the final loss by < 1e-4 relative in every setting. It raised the share meeting the tolerance
    only at a·n λ_m 0.3 and a·n + grey λ_m 0.3 (by one or two images).
  - The offset solves hit their step cap 5 times, all at a·n + grey λ_m 10.
  - a·n + grey reaches lower losses than a·n at every λ_m (e.g. 0.166 vs 0.242 at λ_m 10).
- **Part D, the error rates** (6 images; trivial: Split 0.50, shadow-pair error 1.00, material-pair error 0.00):

  | model | λ_m | Split | shadow-pair error (all / region-correct) | material-pair error (all / correctly separated) |
  |---|---|---|---|---|
  | a·n | 0.3 | 0.616 | 0.673 / 0.556 | 0.559 / 0.529 |
  | a·n | 3 | 0.638 | 0.409 / 0.183 | 0.868 / 0.832 |
  | a·n | 10 | 0.639 | 0.386 / 0.144 | 0.892 / 0.865 |
  | a·n + grey | 0.3 | 0.616 | 0.668 / 0.556 | 0.564 / 0.529 |
  | a·n + grey | 3 | 0.602 | 0.345 / 0.124 | 0.858 / 0.819 |
  | a·n + grey | 10 | 0.609 | 0.286 / 0.046 | 0.931 / 0.916 |

  - These are variant (i). Variants (ii) and (iii) give the same values to within 0.004 in Split, and the same
    correctly-separated material failures, pair for pair.
  - a·n + grey fixes shadow pairs better (region-correct shadow error 0.046 at λ_m 10, against 0.144), but fails
    material pairs more.
  - **Trajectories (addendum):** Split settles (later changes < 0.005) by 10,000 iterations in 6 of 8 tracked runs,
    and by 20,000 in the other 2. The correctly-separated material failure rate moves by at most 0.006 between
    10,000 and 200,000 iterations.
- **Part D, the mechanisms** (failures of correctly separated material pairs under the plain 40,000 solver; 155 such
  pairs):
  1. **Unconverged region levels: 0%** at every setting. No failure disappears with alternation or the 200,000 cap.
     Only 4–6% of failures are steps at the boundary.
  2. **Variation inside a region pushed into L: 94–96%** of failures are smooth ramps (51–60%) or texture-like
     (35–43%).
     - The failure rate grows with λ_m: 0.53 (0.3), 0.82–0.83 (3), 0.86–0.92 (10).
     - At λ_m 0.3 it grows with region spread: 0.32 in the lowest spread tercile, against 0.65 and 0.60. At λ_m 3 and
       10 it is uniformly high (0.78–0.93).
  3. **Relaxed material edges:** some concentration at λ_m 0.3 (46% of failures at w < 0.5, against 30% of all such
     pairs, ratio 1.5); little at λ_m 3 and 10 (ratio 1.07–1.17).
  4. **Patch overlap with the boundary band:** none (ratio 0.89–0.98).
  - **Registered reading:** mechanism 1 is not the main cause (no setting qualifies). The shares are reported; no
    automatic conclusion.
- **[flag, mine] Reading:**
  - The material term, at the region quantile, flattens log R within each region. Real within-region variation
    (shading, texture, smooth albedo change) is therefore pushed into L, as ramps and texture.
  - Near the region boundary this makes the L difference across the material edge exceed τ, even when the regions are
    right and the levels are converged.
  - This is a property of the loss's material term, not of the solver or the regions.
- **Outputs:** `training/outputs/phase7e/grade.json`
  (`7d5d2048e8be3b82b8debae404f117c70a33a1a0972deafc5b8801c7e5ce25e1`); runs and snapshots in
  `training/outputs/phase7e/runs/`.

## 2026-11-29: Phase 7e review rulings and Phase 7f scope (owner-approved; recorded before any Phase 7f run)

- **Coordination:**
  - A CPU session (Phase 8g) runs in the prep worktree (../codebase-prep-8a); it is not touched. Only the Part D b-edge
    bundles are read from it.
  - Added by the owner on 2026-11-29: the Phase 8f "score stops relaxation" bundles (5% and 10%), which exist only in
    the prep worktree, may also be read in place, read-only. Nothing is written or run there.
  - CPU threads are capped at 4.
- **Ruling 1:** non-convergence is ruled out. The exact region-level solve and 200,000 iterations changed no failure
  into a pass, and Split settles within 10,000–20,000 iterations. Block alternation is not needed.
- **Ruling 2, the cause:** the current material term flattens reflectance inside each region. That pushes real variation
  inside regions (ramps 55%, texture 40%) into the lighting. This is a property of the term, not of the regions or the
  solver.
- **Ruling 3:** the illumination model stays a·n + grey, and the working arm stays illum_only.
- **Ruling 4:** the current material term is replaced by a three-layer design (below). Future oracle tests must include
  texture and gradual albedo.
- **Phase 7f, testing the new material loss** (definitions in METRICS.md "Phase 7f"):
  - **The loss:** smoothness unchanged (w from the bundle), plus two new layers.
    - **Layer 1, reflectance continuity across illumination edges:**
      - sample points every 4 px along step contours wherever the bundle relaxes them;
      - the mean log R over a 5×5 patch on each side, 4 px from the edge along the contour normal (from the cached
        orientation);
      - Charbonnier (ε 1e-3) of the per-channel difference norm;
      - weight r·(1 − m), with r the relaxation strength (1 − w rescaled to [0, 1]) and m the material evidence (max
        p_mat within 2 px); normalised by the total weight.
    - **Layer 2, a coarse dead-zone anchor:**
      - the mean log R per channel in 8×8 blocks of each region's core pixels;
      - penalty q·max(u − ε, 0) + (1 − q)·max(−u − ε, 0) on u = block mean − c_r, with q 0.95;
      - c_r is an explicit variable per region and channel, solved jointly with a; no stop-gradient.
    - Total = S + λ_c·(layer 1) + λ_a·(layer 2). The old region-flattening term is not used.
  - **Solver:** the primal–dual solver extended to the new terms, cap 30,000. Gap tolerance met is recorded. Graded at
    10k, 20k and 30k.
  - **Unit tests:**
    - on a synthetic scene with texture and gradual albedo inside regions plus cast shadows, layer 1 alone removes
      the shadows and leaves the texture in reflectance;
    - layer 2 ignores deviations within ±ε;
    - convexity checks.
  - **Stage 1:** the 6 Phase 7e images.
    - λ_c ∈ {1, 3, 10}; λ_a ∈ {0, 0.1, 1}, with ε ∈ {0.3, 0.5} when λ_a > 0.
    - Relax rules: illum_only with no resolver, and the Phase 8f score-stops-relaxation bundles at 5% and 10%.
    - The 3 configurations with the lowest Split go to stage 2.
  - **Stage 2:** those 3 configurations on all 80 train+val images.
    - Train and val are reported separately, with 95% image-bootstrap CIs.
    - Beats-trivial gate: the train Split CI upper bound is below 0.50, and the paired val difference from trivial is
      entirely below 0.
  - **Part D, b-edge variant** (dependent): at the stage-1 best configuration, on the 6 images then all 80. It uses
    ../codebase-prep-8a/edge_pipeline/outputs/phase8g/bundles/illum_only_b_v1/, only if its READY file exists when
    stage 2 finishes; otherwise it is skipped and reported.
  - **Report (every configuration):**
    - Split, the shadow- and material-pair error rates and the continuous errors, against the trivial row and against
      the old material term at λ_m 3 and 10;
    - the 2×2 table of edge label (relaxed or not) against pair outcome, for shadow and material pairs, with the
      correlation;
    - strata: glossy vs non-glossy, metal/glass pairs, pairs with no step response within ±3 px of the edge, and
      coinciding (boundary) pairs;
    - the failure shapes of failing material pairs;
    - convergence (gap tolerance, iterations, trajectory, timing).
  - Stop after stage 2 (and Part D, if it ran). Report in plain language.

## 2026-11-29: Phase 7f stopped by the owner after stage 1 (branch training)

"Phase 7f stopped by the owner after stage 1; the loss design is being revised before any further loss-level runs."

- **The stop:**
  - Stage 2 was stopped at the owner's instruction (12:17 local). Every completed run is kept; the run in flight was
    cut off and has no record.
  - Part D (the b-edge variant) is skipped. Its READY file had already appeared.
  - Nothing else is started.
- **Registrations and code:**
  - 36521df: the Phase 7f scope and definitions.
  - The layer-1 normal revision, an owner decision before any run: the fitted contour normal replaces the cached
    material-detector orientation, which was more than 45° off at 32–53% of sample points. It is in d33e555, with
    the loss, the solver, the sample builder and the tests.
  - Reading the Phase 8f B bundles read-only in the prep worktree was owner-approved.
  - Graders: 56df3fc and cbbf823.
  - Unit tests:
    - all pass;
    - synthetic scene: the shadow step in reflectance falls from 0.580 to 0.055, under the 0.058 threshold;
    - texture correlation ≥ 0.994;
    - the solver does not meet the gap tolerance within 30,000 iterations on that scene.
- **Stage 1** (45 configurations × the 6 Phase 7e images; trivial Split 0.500):
  - Every configuration is worse than trivial (Split 0.675–0.761), and worse than the old material term on the same
    images (0.602 at λ_m 3, 0.609 at λ_m 10).
  - No run met the gap tolerance within 30,000 iterations; Split settles within 10,000–20,000 in most.
  - **The best:** the Phase 8f 10% relax rule with continuity alone (λ_a 0). Split 0.675 at λ_c 3 and 10, 0.677 at
    λ_c 1. The anchor (λ_a > 0) made things worse at every setting.
  - **Shadow pairs:** 91–98% fail.
    - Layer 1 does make reflectance continuous at its sample points: the median cross-edge difference falls from
      0.51–0.77 in log I to 0.01–0.04 in log R.
    - 82% of shadow pairs have a sample within 3 px.
    - But the pair-level residual stays above τ: the median E on shadow pairs is 0.21–0.25, against 1.96 for trivial.
      The residual lies beyond the ±4 px patches (soft penumbrae, shading).
  - **Material pairs:** 38–61% fail.
    - The edge label predicts the outcome (best configuration): relaxed material edges fail 72 / 96, against 5 / 108
      for edges not relaxed; phi 0.72.
    - Failing material pairs are texture-like 49%, ramp 31% and step 19%.
- **Partial stage 2** (the top 3, on the 21 train images finished for all three; no val image was reached):
  - Train Split 0.706 [0.657, 0.745] (λ_c 3 and 10) and 0.707 (λ_c 1), against trivial 0.500 on the same images.
  - Shadow-pair error 0.985–0.987, material-pair error 0.427. No run met the gap tolerance.
  - The beats-trivial gate is not met; the val half was not reached.
  - Phase 7d's old term (a·n) on all 60 train images, for reference: 0.672 (λ_m 3), 0.661 (λ_m 10).
- **Outputs:**
  - `training/outputs/phase7f/stage1.json` (`f4e36341a5a4590de1c517578adf9eab572e67fcd5f9199e6e09175ae0fdd33e`)
  - `training/outputs/phase7f/stage2_partial.json` (`85eab8859df508faa08036bc7c5a8aed72152e142339f160d649da4c340393db`)
  - Runs, snapshots and sample caches: `training/outputs/phase7f/`.

## 2026-11-29: Phase 7f stage-1 rulings and Phase 7g scope (owner-approved; recorded before any Phase 7g run)

- **Coordination:**
  - A CPU session may run in the prep worktree; it is not touched. CPU threads are capped at 4.
  - Owner-approved on 2026-11-29: the 80 Phase 8f B fpr0.1 bundles there are read in place, read-only, for variant
    V-b's score marks. Nothing is written or run there.
- **Ruling 1:** the material side behaves as predicted. Material pairs fail almost only where their edge is relaxed: 72
  of 96 relaxed fail, against 5 of 108 that are not.
- **Ruling 2:** the shadow side fails because the continuity is too local. About 90% of each shadow's step moves into
  lighting, but the rest of the transition lies outside the ±4 px patches and the relaxation band, and stays in
  reflectance.
- **Ruling 3:** the dead-zone anchor hurts and is dropped for now. Same-material consistency across regions returns
  later, through linking.
- **Ruling 4:** this phase tests a revised loss; it does not sweep it.
- **Phase 7g: testing the revised loss** (definitions in METRICS.md "Phase 7g"):
  - **Part A, bundle variants** (edge_pipeline's policy code; the usual gate):
    - A scale-adaptive relaxation band. Each relaxed step contour's transition width σ* comes from the scale at which
      its step response peaks (σ ∈ {2, 4, 8, 16}). The full-relax radius is max(2, 1.5·σ*), capped at 16; the cut-off
      is that radius + 2 px.
    - illum_only bundles (regions v1) for all 80, in two variants:
      - V-a: the adaptive band;
      - V-b: the adaptive band plus the Phase 8f score relax rule at 10%.
    - The existing illum_only bundles are the reference.
  - **Part B, the revised loss:**
    - Smoothness unchanged.
    - **Deep strip continuity**, replacing the ±4 px patches:
      - sample points every 4 px along relaxed step contours of ≥ 16 px;
      - on each side, a strip 8 px wide along the contour, from just outside the relaxation band to D px along the
        normal;
      - each strip is clipped to the region of its first pixels, and excludes other relaxed bands, material
        evidence, sky and saturated pixels; it is truncated where it would cross material evidence;
      - same start region: the Charbonnier (ε 1e-3) of the norm of the per-channel difference of the two strips'
        mean log R;
      - different start regions: fall back to the Phase 7f ±4 px patches;
      - weight: relaxation strength × (1 − material evidence) × the smaller strip's normalised pixel count,
        normalised by the total.
    - Total = smoothness + 3·continuity. No anchor. Model a·n + grey; the primal–dual solver; cap 30,000; graded at
      10k, 20k and 30k.
  - **Part C, synthetic test** (must pass before any real image):
    - The scene: textured regions; one region with a gradual albedo ramp; two cast shadows with wide penumbrae
      (σ 6–10 px) crossing regions; one lightness-only material edge. Correct relaxation and regions, with the
      lightness edge not relaxed.
    - Pass:
      - shadow plateaus recovered in lighting within 0.05 log units;
      - texture energy in lighting below 10% of its energy in the image;
      - the ramp and the lightness edge stay in reflectance.
    - Also run with the lightness edge wrongly relaxed, and report what happens.
    - If the correct-input case fails, stop and report.
  - **Part D, the 6 diagnostic images:**
    - Bundle {reference, V-a, V-b} × strip depth D ∈ {16, 32}: 6 configurations, 36 runs.
    - **Owner addendum (registered before Part D runs):** a "truncation only" strip variant, for V-a and V-b at D = 32
      (12 more runs). Its strips are not clipped to regions: they extend D px from the band, stopping only at material
      evidence, other relaxed bands, sky or saturated pixels. The ±4 px fallback is not used.
    - **Report per configuration**, against trivial, the Phase 7f stage-1 best, and the old material term at λ_m 3
      and 10:
      - Split, the shadow- and material-pair error rates, Leak and Long-range;
      - shadow pairs:
        - the reflectance difference at the pair ends (trivial vs now);
        - failures split into fallback, unrelaxed, and residual above the tolerance;
        - (addendum) the share of shadow pairs whose continuity fell back to local patches;
      - material pairs: the relaxed × pass/fail table and the failure shapes;
      - strata: glossy vs non-glossy, metal/glass, no-step pairs.
  - **Positive-signal rule (registered):** if the best configuration reaches Split < 0.50 on the 6 images, run only
    that configuration on all 80 (train and val separately, 95% image-bootstrap CIs, against trivial). Otherwise stop
    after Part D.
  - Stop after Part D (or the 80-image confirmation). Report in plain language.

## 2026-11-29: Phase 7g: band rebuild under the pinned definition; the synthetic test fails, so stopped before Part D (branch training)

- **Owner instructions during the phase:**
  - The pinned definition of the scale-adaptive band supersedes Part A's description. It is registered verbatim in
    METRICS.md.
  - Its item-5 amendment: the fall-off uses σ 2/3 at every scale, k = exp(−(d − r)²/(2·(2/3)²)) on r < d ≤ r + 2.
  - s(16) is recomputed here in float32. The exact call is in METRICS.md.
  - The Phase 8i band2-4 bundles are read read-only for the gate.
  - V-a and V-b had already been built with the superseded band (ρ = 1.5σ*), so they were rebuilt before Part D.
- **The rebuild** (edge_pipeline/tools/phase7g_bundles.py; edge_pipeline/edge_pipeline/adaptive_band.py; 80 images ×
  2 variants):
  - Gate results (`edge_pipeline/outputs/phase7g/bundles.json`,
    `8b596361988e4c41e6554a4cd72407a5ab4b48a9ff2ddcc0d1de1e917d44ab4f`):
    - **V-a** (illum_only_regions_v1_adaptive): 80 / 80 on every gate. That covers read-back with the env.lock hash,
      all other arrays identical to the base, base recompute equal, and deterministic.
    - **The item-6 gate:** with σ* forced to 2, w and w_illum_term equal the Phase 8i band2-4 bundles bit for bit,
      80 / 80 (max abs diff 0.0).
    - **V-b** (illum_only_regions_v1_scorerelax_fpr0.1_adaptive): 80 / 80 on every gate. Item 6 does not apply.
  - Source bundles (each manifest is the SHA-256 over the sorted `stem:npz-sha256` lines of the 80):
    - V-a base: `edge_pipeline/outputs/bundles/illum_only_regions_v1`, manifest
      `05b49bf8dd5c21df20ddf1054a84704e9de9985c4fd7e62f99a5efcb08ff7f40`.
    - V-b base (prep, read-only): `../codebase-prep-8a/edge_pipeline/outputs/phase8f/bundles/B/
      illum_only_regions_v1_scorerelax_fpr0.1`, manifest
      `decde6cdb2221a67da79f83f33049ef1710302cae3673801a9ba5c33a8390edc`.
    - Item-6 reference (prep, read-only): `../codebase-prep-8a/edge_pipeline/outputs/phase8i/bundles/
      illum_only_regions_v1_band2-4`, manifest `c8af52021b7bc8a8e1a1bc8e5c28dd246d3639efce73ec52215f928ca1048fe5`.
    - Per-image source hashes are in bundles.json.
  - The superseded first build's gate summary is kept as `edge_pipeline/outputs/phase7g/bundles_superseded_first_build.json`
    (`50aeb4820f2481254fd1ad13c25d60bac24970a14a86cf5662b443d5729fb64d`).
  - Contour σ* over the 80 (V-a): 2 / 4 / 8 / 16 px on 49,009 / 21,360 / 21,445 / 30,671 contours. The share of pixels
    with w < 1 rises from 24.1% (reference) to 35.6% (V-a); V-b goes from 20.5% to 32.6%.
  - Per-contour σ* sidecars, for the strips' band cut-off: `edge_pipeline/outputs/phase7g/sigma/`.
- **Part C, the synthetic test** (training/tests/test_phase7g_synthetic.py; the band by the pinned rule from the scene's
  own image: r = 8 for the σ 6 penumbra and 16 for the σ 10 one; D 32, λ_c 3, 30,000 iterations):
  - **The correct-input case fails** two of its four registered criteria:

    | criterion | result | required |
    |---|---|---|
    | shadow plateau error (σ 6 / σ 10 shadow) | 0.002 / 0.084 | ≤ 0.05 |
    | texture energy in lighting | 4.3% | < 10% |
    | ramp kept in reflectance | 0.50 of its slope | ≥ 0.9 |
    | lightness edge kept in reflectance | 0.96 of its step | ≥ 0.9 |

  - The gap tolerance was not met. 228 sample points were used, 86 of them on the patch fallback.
  - **The wrongly relaxed case**, as expected: the lightness edge keeps only 0.33 of its step in reflectance. The other
    numbers are unchanged.
  - **[flag, mine] Likely mechanism of the ramp failure:** the deep strips' centres are about 2·(r + 3 + D/2) px apart
    (54 px at r = 8). Continuity forces the ramp's albedo difference over that distance into lighting, and smoothness
    then spreads it. The σ 10 shadow's 0.084 residual is consistent with the same effect where it crosses the ramp
    region.
- **Per the registered rule** ("If the correct-input case fails, stop and report"), Part D and the positive-signal run
  are not run. The Part D runner and grader are written and committed, but unused.
- **Code:** see the commit that records this entry.

## 2026-11-29: Phase 7g addendum: edge-extrapolated reflectance; the synthetic test fails at both depths, so stopped before Part D (branch training)

- **Registration:** 6e80879, the METRICS.md "Addendum to Phase 7g: edge-extrapolated reflectance", before running.
  - Each strip's log R is fitted linearly against distance from the edge and evaluated at 0. The weights are
    c_j = 1/n − s̄ (s_j − s̄)/Σ(s_k − s̄)², with the mean used if the depth extent is < 8 px.
  - The solver's ‖K‖² bound now uses absolute weights.
  - Check: on a linear profile the weights reproduce the edge value exactly (0.700 of 0.700); Σ|c| = 2.5 on a 32 px
    strip.
- **Part C rerun** (`training/outputs/phase7g_synthetic_extrap.log`,
  `4f8b33434bf9e22eada0003256a968d117704ca60062b6c7658d3bb61bcf1714`; band r 8 / 16 for the σ 6 / σ 10 penumbrae; 30,000
  iterations; the gap tolerance not met):

  | case | D | σ 6 shadow err | σ 10 shadow err | texture | ramp | lightness edge | pass |
  |---|---|---|---|---|---|---|---|
  | correct | 16 | 0.089 | 0.140 | 0.1% | 1.13 | 0.95 | no |
  | correct | 32 | 0.009 | 0.112 | 1.1% | 0.88 | 0.93 | no |
  | wrongly relaxed (reported) | 16 | 0.087 | 0.142 | 0.1% | 1.12 | 0.29 | – |
  | wrongly relaxed (reported) | 32 | 0.009 | 0.117 | 1.1% | 0.88 | 0.31 | – |
  | curved ramp (reported) | 16 | 0.090 | 0.136 | 0.1% | 1.11 | 0.95 | – |
  | curved ramp (reported) | 32 | 0.010 | 0.109 | 1.2% | 0.91 | 0.94 | – |

  - Thresholds: shadow error ≤ 0.05; texture < 10%; ramp ≥ 0.9; lightness edge ≥ 0.9.
  - **The correct-input case fails at both depths.** At D 16 both shadow plateaus fail. At D 32 the σ 10 shadow
    plateau fails (0.112), and the ramp falls just short (0.88).
  - **Against the strip means (D 32, the first Part C run):**
    - extrapolation fixes most of the ramp leak (0.50 → 0.88) and keeps texture out of lighting;
    - but the σ 10 shadow gets worse (0.084 → 0.112).
  - The wrongly relaxed lightness edge fails as expected (0.29–0.31 of its step left in reflectance).
- **[flag, mine] Likely mechanism of the shadow failure:**
  - The σ 10 penumbra extends about 3σ = 30 px, but its band is r = 16, with the cut-off at 18 px.
  - So each strip begins inside the penumbra's tail, and the linear fit extrapolates the tail's curvature back to the
    edge.
  - At D 16 the fit spans only the tail, so the error is largest there. The σ 6 shadow (tail ≈ 18 px, band 8 + 2) shows
    the same pattern at D 16.
  - A band whose cut-off covers the penumbra (≈ 3σ), or a fit that models the penumbra's shape, would address it.
    This is not tested.
- **Per the registered rule,** Part D (including the truncation-only variant and the 16 px band collateral share) is not
  run. Its runner and grader are updated for the addendum and committed, but unused.

## 2026-11-29: Phase 7g addenda 2–3: penumbra-fitted band; the synthetic test misses by 0.0012, so stopped before Part D (branch training)

- **Registrations:** d4940fa (addendum 2: the penumbra fit, the band, real penumbra widths, the Part C rerun with its
  conditional amendment); baec94b (addendum 3: where strips stop, registered before Part D).
- **The rebuild** with the penumbra-fitted band:
  - Gate results (`edge_pipeline/outputs/phase7g/bundles.json`,
    `9a763fac58d6768d15600950bd6791eae4a788c8a9a657b466992fd19a5435c6`):
    - **V-a:** 80 / 80 on every gate. The kept gate (every contour forced to r = 2 reproduces the Phase 8i narrow-band
      bundles bit for bit) passes 80 / 80 (max abs diff 0.0).
    - **V-b:** 80 / 80.
  - Same source bundles and manifests as the previous rebuild:
    - V-a base `05b49bf8dd5c21df20ddf1054a84704e9de9985c4fd7e62f99a5efcb08ff7f40`;
    - V-b base (prep, read-only) `decde6cdb2221a67da79f83f33049ef1710302cae3673801a9ba5c33a8390edc`;
    - Phase 8i reference (prep, read-only) `c8af52021b7bc8a8e1a1bc8e5c28dd246d3639efce73ec52215f928ca1048fe5`.
  - **The implementation check:** the per-class distance-transform path equals policy.illum_relaxation_dilation bit for
    bit for the r ≤ 8 classes on the 3 gate images (max abs diff 0.0).
  - **Bands:**
    - Contour radius over the 80 (V-a): r 2 on 37,640 contours and r = 30 (σ_b ≥ 11) on 41,711. The values between
      run 4,000–7,000 per step.
    - The share of pixels with w < 1 rises from 24.1% to 54.0% (V-a), and from 20.5% to 52.0% (V-b).
  - The previous (pinned-band) gate summary is kept as `edge_pipeline/outputs/phase7g/bundles_superseded_pinned.json`
    (`8b596361988e4c41e6554a4cd72407a5ab4b48a9ff2ddcc0d1de1e917d44ab4f`).
- **Real penumbra widths** (`edge_pipeline/outputs/phase7g/penumbra_pairs.json`,
  `f942182ea3ebf2597307716dba27b8ffe1a67b04f377afa183a90c66b8c5a02c`; 2,839 shadow pairs, w4-weighted):

  | σ_b (px) | all: count / weight | the 42 | the 38 |
  |---|---|---|---|
  | 1–2 | 1,446 / 0.537 | 1,094 / 0.594 | 352 / 0.421 |
  | 3–4 | 504 / 0.197 | 318 / 0.183 | 186 / 0.226 |
  | 5–7 | 375 / 0.131 | 183 / 0.097 | 192 / 0.200 |
  | 8–12 | 293 / 0.087 | 161 / 0.074 | 132 / 0.112 |
  | 13–20 | 221 / 0.048 | 144 / 0.052 | 77 / 0.042 |

  - **The share of shadow weight with σ_b ≥ 8:** 0.135 (all), 0.126 (the 42), 0.154 (the 38). By count it is 0.181.
- **Part C rerun** (D 32, the band from the scene's own fit; `training/outputs/phase7g_synthetic_penumbra.log`,
  `70abb53e8e07b2365b6a7858041e813423659ad5296b733f6d398d160dc838ac`):
  - The fit gives σ_b 6 (true 6, r 16) and σ_b 8 (true 10, r 22). Strips use the previous stop rule (see addendum 3's
    note).

  | case | σ 6 shadow | σ 10 shadow | texture | ramp | lightness edge | pass |
  |---|---|---|---|---|---|---|
  | correct | 0.046 | **0.0512** | 7.3% | 0.96 | 0.904 | no |
  | curved ramp (reported) | 0.048 | 0.048 | 7.3% | 0.98 | 0.899 | – |
  | wrongly relaxed (reported) | 0.047 | 0.056 | 7.3% | 0.97 | 0.27 | – |

  - **The correct case fails on one criterion:** the σ 10 shadow plateau, 0.0512 against 0.05. Every other criterion
    passes.
  - **The conditional amendment does not apply:** the real shadow weight with σ_b ≥ 8 is 13.5%, not under 10%.
  - So by the registered rule, Part D is not run.
- **[flag, mine]:**
  - The miss is small and comes with the fit underestimating the wide penumbra (σ_b 8 for a true σ 10), so its band (cut-off
    24 px) ends inside the penumbra tail (≈ 30 px).
  - The penumbra-fitted band roughly doubles the relaxed area on real images (24% → 54% of pixels). 41,711 contours sit
    at the 30 px cap, many of them presumably shading or texture profiles rather than shadows, and those would
    relax material edges too.
  - Neither point is tested further here.
- **Code:** edge_pipeline penumbra.py and adaptive_band (penumbra band), tools/phase7g_bundles.py,
  tools/phase7g_penumbra_pairs.py; training strips.py (addendum 3 stop rule, reach), the synthetic test, and the Part D
  runner and grader (unused).

## 2026-11-29: Phase 7g addendum 4 (owner-approved; recorded before running)

- **Owner override:** the synthetic gate is treated as passed. This is not based on any real-image result. The owner's
  reasons:
  - the wider-shadow check missed by 0.0012 (0.0512 against 0.05);
  - the cause is known: σ_b was estimated as 8 against a true 10;
  - the curved-ramp variant passes the same check (0.048).
- **Part D** at strip depth 32, with addendum 3's stopping rule:
  - Bands: the fitted band capped at 30 px (as built), and the same band capped at 16 px. The cap-16 bundles are rebuilt
    with the same gate.
  - Relax rules: none (V-a) and the 10% score rule (V-b).
  - Strips: region-clipped, and truncation-only.
  - That is 8 configurations × 6 images = 48 runs.
- **Report,** per configuration, everything Part D specifies, including:
  - the relaxed-area share and the band-width distribution;
  - the strip reach and fallback share;
  - material pairs inside bands of ≥ 16 px (collateral), with their failure rate.
- **The positive-signal rule as registered:** if the best configuration reaches Split < 0.50 on the 6 images, it alone
  runs on all 80, with train and val separately and CIs. Otherwise stop and report.
- Definitions: METRICS.md "Addendum 4 to Phase 7g".

## 2026-11-29: Phase 7g Part D results: no configuration beats trivial (best 0.556); stopped, no 80-image run (branch training)

- **Bundles:**
  - The cap-16 variants (`edge_pipeline/outputs/phase7g/bundles_cap16.json`,
    `f87e892b9343c319c0c1573becee15d915c1390e1840132895518f4c195d2f45`) pass 80 / 80 on every gate. That includes
    forced r = 2 equal to Phase 8i bit for bit (V-a16; max abs diff 0.0).
  - Relaxed area (w < 1) over the 80: 42.9% (V-a16) and 40.3% (V-b16), against 24.1% and 20.5% at base.
- **Runs:** 48 (8 configurations × the 6 images), D 32, addendum 3's stop rule, extrapolated reflectance, λ_c 3.
  - Two engineering fixes, neither affecting results:
    - the padded entries were spread over 1,024 zero columns (an atomic hot spot), so a run takes ~25 s instead of
      ~520 s;
    - the dynamo recompile limit was raised.
  - The two runs made before the first fix, and three cap-16 runs made by an unintended queued job, were deleted and
    redone with the final code.
  - No run met the gap tolerance (cap 30,000). Split settles by 20,000 in most configurations.
- **Results** (6 images; `training/outputs/phase7g/six.json`,
  `5f1930aee262cba5c7bd033833a0da286e48ad68c9ca0405b876baeda87b6def`; trivial Split 0.500, shadow-pair E median 1.96;
  Phase 7f best 0.675; old term 0.602 / 0.609):

  | config | Split | shadow err | material err | Leak | shadow E median | fallback share | strip reach (mean, full) | relaxed area (ref 0.32) | ≥16 px collateral: n / fail |
  |---|---|---|---|---|---|---|---|---|---|
  | cap30, V-a, clipped | 0.720 | 0.959 | 0.480 | 0.571 | 0.18 | 0.92 | 24.4, 0.41 | 0.65 | 167/204, 0.57 |
  | cap30, V-a, trunc | **0.556** | 1.000 | 0.113 | 0.532 | 0.82 | 0 | 24.4, 0.40 | 0.65 | 167/204, 0.13 |
  | cap30, V-b, clipped | 0.648 | 0.964 | 0.333 | 0.548 | 0.21 | 0.87 | 24.9, 0.42 | 0.64 | 164/204, 0.41 |
  | cap30, V-b, trunc | 0.569 | 1.000 | 0.137 | 0.540 | 0.79 | 0 | 24.7, 0.40 | 0.64 | 164/204, 0.16 |
  | cap16, V-a, clipped | 0.701 | 0.936 | 0.466 | 0.532 | 0.16 | 0.92 | –, – | 0.55 | 130/204, 0.61 |
  | cap16, V-a, trunc | 0.618 | 1.000 | 0.235 | 0.571 | 0.36 | 0 | 23.0, 0.33 | 0.55 | 130/204, 0.25 |
  | cap16, V-b, clipped | 0.665 | 0.968 | 0.363 | 0.548 | 0.19 | 0.84 | 24.3, 0.38 | 0.52 | 120/204, 0.48 |
  | cap16, V-b, trunc | 0.579 | 0.995 | 0.162 | 0.579 | 0.35 | 0 | 23.8, 0.35 | 0.52 | 120/204, 0.17 |

  - **No configuration reaches Split < 0.50,** so the positive-signal rule does not trigger and the 80-image run is not
    made. Every configuration is worse than trivial.
  - The truncation-only variants score best because they act least. They drop most samples (strips < 8 px), so shadows
    stay in reflectance (shadow error 0.995–1.000) while material pairs mostly pass.
  - **The region-clipped variants** move about 90% of each shadow into lighting (shadow E median 0.16–0.21, against
    1.96), but the residual stays above τ (shadow error 0.94–0.97).
    - 84–92% of their samples fall back to the ±4 px patches.
    - Shadow-pair failures by class (clipped, 6 images, about 220 eligible): fallback (ends in different regions) ≈ 65,
      unrelaxed 8–11, residual 136–145.
  - **Collateral:** 59–82% of material pairs (120–167 of 204) lie inside bands of ≥ 16 px. Their failure rate is
    0.41–0.61 with region-clipped strips and 0.13–0.25 with truncation-only strips.
  - **The edge label still predicts material-pair outcome** (clipped: phi 0.30–0.46). Material pairs on unrelaxed edges
    fail 0–1 of 27–49.
  - Failing material pairs are ramps (49–76%) and texture (24–48%); steps are ≤ 9%.
  - **Band widths** on the 6 images (V-a contours): r = 2 on 4,399, the r = 30 cap on 4,924, and the rest spread
    between.
- **Stopped** per the registered rule. Nothing else is started.

## 2026-11-29: Phase 7h: why shadow pairs still fail, and how close we are (diagnostic only; branch training)

- **Scope (owner):** diagnostics on existing outputs, with no new solver run.
  - Inputs: the 8 Phase 7g Part D configurations, the trivial row, and the old term at λ_m 3 and 10 (Phase 7e), on the
    6 images.
  - Grading only through the grader: the default config, with thresholds.tau_sweep = [0.10, 0.15, 0.20, 0.30].
  - Registered in METRICS.md "Phase 7h" (1ae688d) before computing.
- **Output:** `training/outputs/phase7h/phase7h.json` (`9430c17fff09478f4d76ebb3e9c524d89f1ff36afe7c4863e30489f4c393d330`).
- **1. The continuous scorecard** (median / mean E; Split at τ 0.10 / 0.15 / 0.20 / 0.30):

  | configuration | shadow ‖ΔR‖ | material ‖ΔL‖ | Leak ‖ΔR‖ (median) | Long-range ‖ΔR‖ (median) | Split at τ .10 / .15 / .20 / .30 |
  |---|---|---|---|---|---|
  | trivial | 1.96 / 1.83 | 0 / 0 | 0.085 | 1.31 | 0.500 / 0.500 / 0.500 / 0.500 |
  | old term λ_m 3 | 0.032 / 0.245 | 0.269 / 0.555 | 0.015 | 0.13 | 0.602 / 0.530 / 0.462 / 0.392 |
  | old term λ_m 10 | 0.019 / 0.224 | 0.284 / 0.580 | 0.008 | 0.21 | 0.609 / 0.558 / 0.499 / 0.430 |
  | 7g cap30 V-a clipped | 0.181 / 0.370 | 0.050 / 0.344 | 0.102 | 0.42 | 0.720 / 0.687 / 0.624 / 0.518 |
  | 7g cap30 V-a trunc | 0.818 / 0.967 | 0.008 / 0.070 | 0.092 | 0.62 | 0.556 / 0.546 / 0.529 / 0.511 |
  | 7g cap30 V-b clipped | 0.210 / 0.436 | 0.014 / 0.181 | 0.089 | 0.41 | 0.648 / 0.617 / 0.583 / 0.487 |
  | 7g cap30 V-b trunc | 0.785 / 0.945 | 0.006 / 0.082 | 0.101 | 0.63 | 0.569 / 0.552 / 0.531 / 0.505 |
  | 7g cap16 V-a clipped | 0.163 / 0.373 | 0.046 / 0.333 | 0.092 | 0.37 | 0.701 / 0.668 / 0.635 / 0.547 |
  | 7g cap16 V-a trunc | 0.355 / 0.804 | 0.013 / 0.163 | 0.094 | 0.58 | 0.618 / 0.598 / 0.585 / 0.561 |
  | 7g cap16 V-b clipped | 0.190 / 0.448 | 0.011 / 0.217 | 0.089 | 0.43 | 0.665 / 0.621 / 0.593 / 0.493 |
  | 7g cap16 V-b trunc | 0.349 / 0.826 | 0.009 / 0.107 | 0.093 | 0.59 | 0.579 / 0.562 / 0.553 / 0.534 |

- **2. The noise floor** (trivial row; s_random pairs: same material, same light, no edge):
  - The share with ‖ΔR‖ > τ, at τ 0.10 / 0.15 / 0.20 / 0.30:
    - the 6 images: 0.42 / 0.29 / 0.21 / 0.14;
    - all 80: train 0.43 / 0.25 / 0.17 / 0.085, val 0.44 / 0.31 / 0.21 / 0.087.
  - The grader's own fail rate on these pairs is within 0.03 of these at every τ.
- **3. The shadow residual anatomy** (the best region-clipped configuration, cap30 V-b; 212 failing shadow pairs at τ
  0.10; the decomposition is exact, max |b + c − ΔR| = 0):
  - **(b) the step not transferred at the edge:** 72% of the residual energy. ‖b‖ > ‖c‖ in 63% of pairs; median ‖b‖
    0.19 against median E 0.21. ‖b‖ alone exceeds the pair's tolerance in 62% of pairs.
  - **(c) the patch-to-patch side differences** (texture, gradients, label offsets): 28% of the energy; median ‖c‖ 0.14.
    ‖c‖ alone exceeds the tolerance in 58% of pairs.
  - **(a) not representable** under a·n + grey: median 0.010. It alone exceeds the tolerance in only 1.9% of pairs.
  - **(d) the failing test:** magnitude only 40%, profile only 31%, both 30%.
- **[flag, mine] The closing:**
  - **τ = 0.10 is binding at the floor:** on raw images, 42–44% of no-edge same-material pairs already differ by more
    than 0.10 in reflectance.
    - The old term beats trivial from τ 0.20 (0.462 at λ_m 3).
    - The best Phase 7g configurations only reach 0.487–0.493 at τ 0.30.
  - **But within the failures, one component dominates:** the step not transferred at the edge (72% of the residual
    energy) rather than texture or representability.
    - The new loss leaves about a 0.19 reflectance step right at the edge in most failing shadow pairs.
    - Many of those pairs also fail the profile test.
  - **Both matter.** Relaxing τ alone would not make the new loss competitive with the old term on shadows. The old term
    reaches a shadow median of 0.02–0.03, against 0.16–0.21. Its failures are on the material side instead.
- **Correction note (appended 2026-11-29; the text above is unchanged):** the quoted "42–44% of no-edge pairs exceed
  0.10" was a plain magnitude count (E > τ). Under the widened rule the grader uses, the share failing at τ 0.10 is
  40–43%: train 40.3%, val 42.8%, 6 images 40.5% (the grader fail rate in training/outputs/phase7h/phase7h.json;
  reproduced by Phase 7l Part A). The reading does not change: noise alone fails about 4 in 10 no-edge pairs at τ 0.10.

## 2026-11-29: Phase 7i: why continuity does not act at failing shadow edges (diagnostic only; branch training)

- **Scope (owner):** the saved outputs of the best region-clipped Phase 7g configuration (cap30 V-b, Vb__D32__clip), with
  no solver run. Registered in METRICS.md "Phase 7i" (c4716ff) before computing.
- **Output:** `training/outputs/phase7i/phase7i.json` (`c0f58a80ef9fecfce80946173a0246e632a001f9dede0149c1593a26e8a1c327`).
  The rebuilt sample points equal the saved records on all 6 images.
- **Failing shadow pairs** (212 at τ 0.10; energy = the share of Σ E² over the failing pairs):

  | class | pairs | share of pairs | share of energy | sub-reasons (pairs, energy) |
  |---|---|---|---|---|
  | 1 unrelaxed | 14 | 0.066 | 0.058 | no step response 8 (0.005); material evidence 4 (0.034); score rule 2 (0.019) |
  | 2 no sample point within 3 px | 8 | 0.038 | 0.134 | – |
  | 3 short contour (< 16 px) | 5 | 0.024 | 0.063 | none scored (short contours carry no score) |
  | 4 weight < 0.1 | 21 | 0.099 | **0.483** | material on the contour 16 (0.364); material near it 5 (0.119); 18 of 21 shadow-like at 5% |
  | 5 strips blocked / fallback | 108 | **0.509** | 0.222 | strip blocked, patch applied 78 (0.105); start regions differ, patch applied 20 (0.026); short strips 10 (0.090); all 108 shadow-like at 5% |
  | 6 active but too weak | 0 | 0 | 0 | – |
  | 7 satisfied at the sample, still failing | 56 | 0.264 | 0.040 | sample step median 0.013; pair E median 0.086 against a tolerance of 0.100, so mostly the profile test |

- **Passing shadow pairs:** only 8, all in class 5 (6 strip blocked, 2 start regions differ; patch applied).
- **[flag, mine] The closing:** ranked by the failing residual energy each fix addresses.
  1. **Zeroing material evidence only on the contour:** 36% of the energy (16 pairs, class 4 on-contour). Most of these
     contours are shadow-like by the score. With material evidence near the contour as well, class 4 is 48%.
  2. **Denser samples:** 13% (class 2, 8 pairs).
  3. **Chaining fragments or shadow-like short contours:** 6% (class 3, 5 pairs; unscored, so the score cannot vouch for
     them).
  4. **The score threshold:** 2% (class 1, the score rule, 2 pairs).
  5. **A higher continuity weight:** 0%. Wherever continuity is active with weight ≥ 0.1, it is already satisfied at the
     sample (class 6 is empty).
  - **Not addressed by any of these:**
    - class 5, strips blocked or fallen back: 51% of the failing pairs and 22% of the energy;
    - class 7: satisfied at the sample but failing at the pair, mostly on the profile test (26% of pairs, 4% of
      energy).

## 2026-11-29: Phase 7j scope (owner-approved; recorded before running)

- **Part A:** the grader's profile test, read-only.
- **Part B:** a revised continuity: the narrow band; patches at 4 / 8 / 12 / min(3σ_b, 24) px; the farthest usable;
  the shadow-like material override.
- **Part C:** a synthetic check with a coinciding edge, which must pass first.
- **Part D:** three bundles (the narrow-band base, a light bundle built here, Phase 8j's combined bundle) on the 6
  images; the positive-signal rule.
- **Owner decisions (2026-11-29):**
  - Read-only, in place, from the prep worktree: phase8i/bundles/illum_only_regions_v1_band2-4, phase8j/marks_v4, and
    phase8j/bundles17/illum_only_regions_v1_band2-4_combined, plus the caches those builds pinned.
  - The light bundle is built here by bringing in Phase 8j's edge_pipeline code.
  - Before building it, Phase 8j's combined bundle is rebuilt with the brought-in code, and must match the existing one
    bit for bit on all 80. The code taken from prep-8j (commits and files) and the cache paths read are recorded here
    with the result.
- Definitions: METRICS.md "Phase 7j".

## 2026-11-29: Phase 7j results: the profile test explains the failing shadow pairs; the revised continuity fails the synthetic check, so no real-image run (branch training)

- **Part A (profile test, read-only; the Phase 7g Vb__D32__clip solution graded with profiles):**
  - Of the 56 class-7 failing shadow pairs, 54 fail the profile test and 25 fail the magnitude test. Median
    excursion H is 0.547, against a tolerance of 0.100.
  - In 53 of the 56, the peak of the excursion lies within 3σ_b of the edge. The solution's reflectance has a dip or
    bump at the penumbra.
  - 31 of the 56 would pass if the reflectance followed the image's own step shape across the edge (median H 0.0016).
  - Output: training/outputs/phase7j/partA.json, SHA-256
    6e7f5f5022b7694703e3b3f71dbd6fd70d0874f680228f00d5aa3c8908932e3e.
- **Part C (synthetic check): FAILED.** tests/test_phase7j_synthetic.py; log training/outputs/phase7j_synth.log,
  SHA-256 97e88ee8bc181070930baad85310e959ac94482ed6fcb942954136537463dfb0.

  | criterion | value | bound | |
  |---|---|---|---|
  | shadow 0 plateau error | 0.035 | ≤ 0.05 | pass |
  | shadow 1 plateau error | 0.149 | ≤ 0.05 | fail |
  | shadow 2 (coinciding shadow) plateau error | 0.090 | ≤ 0.05 | fail |
  | texture leaked into L | 28.8% | < 10% | fail |
  | ramp kept in R | 0.49 | ≥ 0.90 | fail |
  | lightness edge step kept in R | 0.64 | ≥ 0.90 | fail |
  | coinciding stretch: material kept in R | 0.92 | ≥ 0.90 | pass |
  | coinciding stretch: shadow error | 0.089 | ≤ 0.05 | fail |

  - 464 samples were used. None used the override: no sample with material evidence at its point had a colour-step
    residual below 0.05 (the scene has no score marks, so every contour was eligible). The coinciding stretch is
    90 px.
  - Diagnostic (not registered, for the record only): the chosen patch offsets were 4 px ×44, 8 ×23, 9 ×2, 12 ×105,
    18 ×309, 24 ×445 (both sides counted). 73 of the 464 samples have their two patches in different regions. Reading:
    "farthest usable" checks only the 25 patch pixels, not the path to them, so most patches sit 18–24 px out and
    the comparison spans up to 48 px. Across a ramp or texture, means that far apart differ, and across a region
    boundary they compare two materials; continuity pushes both differences into L. The ramp value (0.49) matches the
    Phase 7g plain strip means (0.50) that edge extrapolation had fixed.
- **Part D: not run**, per the registered rule (Part C must pass before real images). No real-image solve was made
  and no positive-signal test was computed. tools/phase7j_runs.py and tools/phase7j_grade.py are committed unused.
- **The light bundle was not built** (owner instruction: rebuild the combined bundle first; with Part D not run it is
  no longer needed). The "light" rule in training/training/matinputs.py names a directory that does not exist.
- **Combined-bundle rebuild: matches bit for bit on all 80 images** (train and val).
  - Rebuilt into edge_pipeline/outputs/phase7j/bundles/illum_only_regions_v1_band2-4_combined (80 npz, 80 json), by
    edge_pipeline/tools/phase7j_bundles.py combined, which reproduces the Part 17 build path of prep-8j's
    tools/phase8j.py (load the config, run the pipeline, write the bundle with Part 17's fixed created time).
  - Every npz file and every bundle json is byte-identical to
    ../codebase-prep-8a/edge_pipeline/outputs/phase8j/bundles17/illum_only_regions_v1_band2-4_combined (checked by the
    build tool and again by a separate SHA-256 listing of all 160 files). Config hash 1e7f09c6…00af18 equals prep's.
    The hash over the sorted per-image content hashes is a44004c0f81485f24de1aa0d7365e0c8a24b12f5fe0f9f405d6fac170628e57b
    on both sides.
  - Part 17's own bundle gates pass 80/80 on the rebuild: read-back with the env.lock hash, env hash equal to the
    lock, the fixed arrays identical to the narrow-band base, only the expected arrays differing from it (the same set
    as prep's bundles17.json), and w equal to the hash Part 17's evaluation recorded.
  - Existing-bundle regression check (policy evaluated on three illum_only_regions_v1 bundles: acharya_mrudula_039,
    amir_adnan_027, taiwei_cui_076): w_illum_term, w and the config hash equal the stored ones, before and after the
    code was brought in.
  - Summary: edge_pipeline/outputs/phase7j/bundles_combined_compare.json, SHA-256
    c4a797d9d10ee2e84cc21cc3611bd8e31569d52141cb2eaa9ea002abc1152ea7.
- **Code taken from prep-8j:** whole files at commit d66d4e591a26e5ce0c5ae10d4dcbc4a288e8214c (the prep-8j tip),
  merge base fc183c04b4b1920c26eb70d3994b79a8e36340dd. Each file is identical to its blob at d66d4e5.
  - Replaced (training's copies were unchanged since the merge base, so no conflict), under
    edge_pipeline/edge_pipeline: config.py, policy.py, pipeline.py, harness.py, regions.py, resolver.py,
    resolvers/__init__.py.
  - Added, under edge_pipeline/edge_pipeline: aux_inputs.py, cues.py, resolvers/score_marks.py,
    resolvers/h35sb_glossy.py, resolvers/score_lightness.py, resolvers/coinciding_b.py (the last two only because
    prep's resolvers/__init__.py imports them).
  - Added configs: edge_pipeline/configs/phase8i/illum_only_regions_v1_band2-4.yaml and
    edge_pipeline/configs/phase8j/illum_only_regions_v1_band2-4_combined.yaml (config file SHA-256
    e873a7bcff37d4f66679ed4f946bd0004793ab5de0089dc27c3b291e1427695a).
  - The prep-8j commits that changed these paths since the merge base: c97aaa7, 993ef0e, 53aa5b1, 75e9bdc, 631c393,
    ac81462, 754f2bc, 00d1d0a, cac92b8, c5f226b, c58a95e, 77bfa0b, aab25e8, c49a40b, d66d4e5. They were not
    cherry-picked one by one; the files were taken whole at the tip.
  - Kept as they were on training: penumbra.py, adaptive_band.py, tools/phase7g_bundles.py,
    tools/phase7g_penumbra_pairs.py. They still import, and policy.suppressed keeps the call signature they use.
- **Cache paths read (read-only, in place, in the prep worktree):**
  - ../codebase-prep-8a/edge_pipeline/outputs/phase8j/marks_v4: manifest.json (51c12fd4…) and the per-image npz.
  - ../codebase-prep-8a/edge_pipeline/outputs/phase8i/h35g/r8_t2.5: manifest.json (a2dfa849…) and the per-image npz.
  - The resolvers' cache roots (score_marks.CACHE, h35sb_glossy.CACHE) were pointed at these directories by the build
    tool, not by editing the resolvers. The configs' SHA-256 pins on both manifests were checked.
  - For the comparison only: phase8j/bundles17 (the bundles), phase8j/bundles17.json (e3402abf…),
    phase8j/part17.json (50af5730…), phase8i/bundles/illum_only_regions_v1_band2-4.
  - Everything else came from this worktree's usual inputs. The full list is files_read_during_build in the summary
    json.
- Nothing was written to the prep worktree; its git status is empty.

## 2026-11-29: Phase 7l scope (owner-approved; recorded before computing); Phase 7k on hold

- **Phase 7k is on hold** (owner, 2026-11-29). Nothing of it was registered, built or run. Two open points were raised
  before the hold, for when it resumes: Part A's "fit residual within the registered tolerance" (Phase 7g registered no
  residual tolerance), and variant P's "straight line between the two extrapolated values" (both values are evaluated
  at the edge, so the line needs defining).
- **Phase 7l** (definitions: METRICS.md "Phase 7l"):
  - **Part A:** τ* from the trivial row's random no-edge pairs alone: the smallest τ on {0.10, 0.15, …, 0.50} at which
    ≥ 90% pass under the grader's full rule; τ85 and τ95 also reported. τ* is recorded here before any method is scored
    at it. From then on every report shows Split at τ 0.10 and at τ*, plus the continuous errors.
  - **Part B:** Phase 7d's 18 saved stage-1 configurations graded at τ*; the lowest train Split chosen; confirmed on
    val by the paired CI of (chosen − trivial) lying below 0, or stop.
  - **Part C:** the chosen arm and λ_m rerun with a·n + grey (Phase 7d solver settings); the lower train Split at τ*
    kept and re-confirmed on val.
  - **Part D:** Phase 8b's lighting-safe linking at its selected setting, recomputed on regions v1, as the material
    term's anchor groups; included only if train Split at τ* improves and val does not get worse.
  - **Part E** (only if confirmed): the first U-Net baseline, checkpoint chosen by val Split at τ* every 1,000 steps.
  - Stop after Part E or at the first failed confirmation.
- **Choices (mine), registered with the definitions:**
  - Values at τ* come from the grader's own per-pair judge and aggregation code, with τ* added to the sweep;
    thresholds.tau stays 0.10, so no other threshold moves.
  - Part A's denominator at each τ is the grader's own Leak population at that τ (pairs eligible at τ).
  - Part B ends the phase if it fails, so Part C runs only after a confirmed Part B.
  - Part D brings in the Phase 8b linking code from prep-8j and must reproduce Phase 8b's recorded figures at the pick.
  - Part E uses the smoke test's optimiser settings (Adam lr 1e-4); the training order is re-permuted each pass.
- **Coordination:** the prep worktree (../codebase-prep-8a) is not touched. CPU threads stay capped at 4.

## 2026-11-29: Phase 7l Part A: τ* = 0.30, fixed from the noise floor alone (recorded before any method is scored at τ*)

- **τ* = 0.30 was fixed from the noise floor alone.** Only the trivial row (log R = ℓI) was graded. No method has been
  scored at τ* or at any τ other than 0.10.
- The pairs: the grader's random same-material, same-light, no-edge pairs (s_random), 1,390 over the 80 train+val
  images (1,388 eligible at 0.10, 1,390 from 0.15 on).
- Pass share under the grader's full rule (magnitude and profile), pooled over the 80:

  | τ | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
  |---|---|---|---|---|---|---|---|---|---|
  | all 80 | 0.591 | 0.743 | 0.824 | 0.888 | **0.914** | 0.941 | 0.952 | 0.968 | 0.976 |
  | train | 0.597 | 0.756 | 0.832 | 0.891 | 0.915 | 0.938 | 0.950 | 0.967 | 0.975 |
  | val | 0.572 | 0.699 | 0.795 | 0.881 | 0.913 | 0.952 | 0.958 | 0.974 | 0.978 |

- **τ85 = 0.25, τ* = 0.30 (the 90% rule), τ95 = 0.40.**
- Every failure is on magnitude. The profile test passes on all s_random pairs at every τ. On the fixed population
  eligible at 0.10 the shares agree to within 0.001.
- **From here on,** every report shows Split at τ 0.10 and at τ* = 0.30, plus the continuous errors.
- Output: training/outputs/phase7l/noise.json, SHA-256 8b40e8084570f8814b60e3d343d0f9e8f43b954ca330508a73120b9298e9ae9b
  (tools/phase7l.py noise, at d977bb1).

## 2026-11-29: Amendment to Phase 7l (owner-approved; recorded while Part B was being graded, before any Part B result was seen)

- Parts A–C are unchanged. The old term is kept only as a reference, the **flattening reference**, and is not a
  candidate for training.
- **Part D is replaced** by two non-flattening configurations on all 80 images:
  - D1, Phase 7g's best region-clipped edge-continuity configuration (Vb__D32__clip) as it is;
  - D2, D1 plus group-level anchoring: Phase 8b's lighting-safe linking groups, one explicit anchor per group and
    channel, a Charbonnier penalty on each region's core-mean log R against its group's anchor, weighted by core pixel
    count, λ_g = 1.
- **Part E is replaced:** D1 and D2 are the candidates. A candidate qualifies only if its paired val CI against
  trivial at τ* lies below 0. The qualifying one with the lower train Split at τ* is trained; within 0.01, D2. If
  neither qualifies, nothing is trained.
- Definitions: METRICS.md "Amendment to Phase 7l".
- **Choices (mine):**
  - Part B's and C's confirmations are reported but no longer end the phase, since the old term cannot be trained.
    Part C runs regardless; D and E follow.
  - G uses the joint Charbonnier over channels (the continuity term's form). Core pixels are the eligible mask's pixels
    of each S2 region.
  - In the U-Net, D2's anchors are set to the minimiser of G at each step, without gradient.
  - Linking's reproduction check (registered above) still gates D2.

## 2026-11-29: Addendum to Phase 7l (owner-approved; recorded before D2 starts), and the D2 unit-test revision

- **D2 runs exactly as registered,** and is also graded at 10,000, 20,000 and 30,000 iterations. Its gap at the cap,
  the change from D1 (Long-range, Leak, Split at τ 0.10 and τ*) and the regions in multi-region groups are reported.
- **Part F (new):** a D1 convergence check on the 6 Phase 7e images with a cap of 150,000, graded at 30k, 60k, 100k
  and 150k. If Split at τ* improves by more than 0.02 between 30k and 150k, it is recorded that 30,000 iterations
  understate continuity-based losses and that future runs need a higher cap.
- No other change to Phase 7l's rules or order. Definitions: METRICS.md "Addendum to Phase 7l".
- **D2 unit tests: the failure was in the test design, not the solver** (owner instruction: change the test, not the
  solver). Diagnosis before any D2 run:
  - The first versions demanded a relative gap of 1e-6 on per-pixel noise (σ 0.3) with the float64 eager solver; they
    ran for over 2 hours without finishing.
  - On that scene the established no-anchor mode, which this phase did not change, does not close the gap either: 0.08
    after 60,000 iterations. Its gap trajectory and the group mode's with singleton groups agree to 3 digits, and their
    objectives agree to 1.2e-6 relative.
  - On a low-noise version (σ 0.02) neither mode closes the gap in 100,000 iterations. The absolute gap is about 6.0
    against an objective of about 7.4 (Nsc units), the same slow certificate D1 shows on real images (median 0.93 at
    30,000).
  - On the noise-free version the group term with two levels in one group meets the registered tolerance (1e-3) at
    59,000 iterations, with the certificate never negative. With singleton groups the objective there is exactly 0, so
    a relative gap cannot fall below 1 (the absolute gap is 5e-10), an artefact of the test.
  - The tests now check the registered properties at the registered tolerance (METRICS.md "D2 unit tests, revised");
    all 4 pass. pd_mat.py is unchanged since the group mode was written.

## 2026-11-29: Addendum 2 to Phase 7l (owner-approved; recorded before computing Parts G–I)

- **Part G:** every saved per-image solution of Phases 7e (14 runs), 7f stage 1 (45) and 7g Part D (8) on the 6 images,
  re-graded at τ* = 0.30 under the full rule. Ranked with trivial and the flattening reference; top 10 with
  shadow-pair and material-pair error rates.
- **Part H:** D2 diagnosis: material pairs inside one group; the shadowed share of anchored regions; whether D2's
  material failures concentrate at regions with mixed lit and shadowed area; the anchor's implied lighting offset.
- **Part I:** coarse flattening: the flattening reference with its material term on a Gaussian-smoothed log R
  (σ 4, 8). It is run on the 6 first; if a σ beats the flattening reference there, it runs on all 80 with the val
  confirmation, and if it qualifies it is the Part E training candidate.
- Definitions: METRICS.md "Addendum 2 to Phase 7l".
- **Choices (mine):**
  - There is no per-pixel shadow label. "Shadowed" is read from the flattening reference's lighting: more than
    τ* below the image's 90th-percentile lit level.
  - The anchor's implied offset is measured against D1's lighting.
  - G_σ is normalised over the eligible mask, so masked pixels never enter the smoothed log R. It does not respect
    region boundaries; the spec changes nothing else.
  - Ties: Part G by Split at τ 0.10, then the listing order; Part I by σ 4.

## 2026-11-29: Addendum 3 to Phase 7l (owner-approved; recorded before any of its results are viewed)

- **Order check:** Part I takes 76–87 s per image (191 s for the first, 84 s of it the one-off compile). That is under
  the 2-minute threshold, so Part I was not paused, and no faster smoothing was substituted. Part J runs after Part I.
- **Group anchoring is deferred** (owner): Part H shows it asks for large lighting shifts everywhere; not revisited in
  this phase.
- **Part J:** Part G's best non-flattening run (Phase 7f fpr0.1__lc10__la0.1__e0.5: continuity λ_c 10, coarse
  dead-zone anchor λ_a 0.1, ε 0.5, the Phase 8f 10% score bundle) on all 80, cap 30,000, graded at 10k, 20k and 30k,
  with Part B's val confirmation.
- **Part E (replaced):**
  - If Part J qualifies, it is trained as the "method baseline".
  - The best qualifying flattening candidate is trained as the "flattening reference": coarse flattening if it ran on
    all 80, qualified and beats the flattening reference, otherwise the flattening reference itself.
  - If J does not qualify, only the flattening candidate is trained.
  - Each network is reported with the per-image optimum of its own loss on the same images.
- Definitions: METRICS.md "Addendum 3 to Phase 7l".
- **Choices (mine):**
  - In the method baseline's U-Net loss, the dead-zone anchors are set at each step to their exact minimiser, without
    gradient (the analogue of the old term's region quantile).
  - The method baseline trains first.

## 2026-11-30: Phase 7l results: no non-flattening configuration beats trivial at τ* = 0.30; the flattening reference does, but its first U-Net does not (branch training)

- **Summary:**
  - τ* = 0.30, from the noise floor alone.
  - At τ*, only the old flattening term beats trivial on val. No continuity-based configuration qualifies: not D1, D2,
    Part J, nor coarse flattening.
  - The one network trained (the flattening reference) is far from its own per-image optimum: val Split 0.570 against
    0.387, and a loss 39% (train) and 61% (val) above the optimum per image, at the median.
  - At τ 0.10 everything, the per-image optima included, is worse than trivial.
- **Code** (all committed before its run, except the Part D linking, run a few minutes before its commit 6042f43;
  the code was unchanged):
  - d977bb1 (Parts A–B), b4ba081 (amendment; Part C runner), 6042f43 (linking from prep-8j d66d4e5, whole files:
    edge_pipeline/linking.py, split_trace.py);
  - 74ff7c9 (pd_mat group mode, D2, revised tests); ac93353, 018b774 (Parts G, H); dfd0b1b (pd_smooth, Part I);
  - ad40fa4 (phase7f_runs --out); f42d5d2 (U-Net).
  - No existing solver mode changed. The pinball path is bit-identical to b4ba081 after 500 steps; pd_param.py and
    pd_fast.py are untouched.
- **Part A:** τ* = 0.30 (entry above).
- **Part B, the flattening reference's old term** (Phase 7d's 18 saved configurations at τ*):
  - The τ 0.10 Splits equal Phase 7d's exactly on all 18.
  - Chosen: illum_only λ_m 1 (train Split at τ* 0.397). Val Split(chosen) − Split(trivial) at τ* = −0.115
    [−0.180, −0.062]: **confirmed.**
  - Train Splits at τ* run from 0.397 to 0.471 over the 18. At τ 0.10 all 18 are 0.600–0.731, worse than trivial.
- **Part C, the grey term:**
  - a·n + grey at illum_only λ_m 1 gives train Split at τ* 0.396 (val 0.387), against 0.397 for a·n: **kept.**
  - Val difference from trivial −0.113 [−0.176, −0.062]: **confirmed.** This is the flattening reference.
  - Its failure rates at τ*: shadow 0.216 / 0.259, material 0.576 / 0.515 (train / val).
  - It is reference only (amendment).
- **Part D:**
  - **D1** (Vb__D32__clip, all 80): train 0.516 [0.476, 0.558] and val 0.523 [0.487, 0.570] at τ*; val difference from
    trivial +0.023 [−0.013, +0.069]: **does not qualify.**
    - At τ* it fails shadows 0.705 / 0.776 and material pairs 0.327 / 0.269.
    - No run converged at 30,000 (median gap 0.93).
    - 86% of the used samples were on the ±4 px patch fallback.
  - **Linking:** the reproduction check passes on all 7 recorded Phase 8b figures.
    - Train: 4,938 of 11,514 regions in 994 multi-region groups.
    - Val: 1,626 of 3,779 regions in 346 groups.
  - **D2** (D1 + group anchors, λ_g 1): train 0.584 and val 0.585 at τ*; val difference from trivial +0.085
    [+0.037, +0.130]: **does not qualify.**
    - D2 − D1 in Split at τ*: +0.068 [+0.051, +0.086] train, +0.062 [+0.016, +0.102] val.
    - Long-range improves (−0.070 / −0.022), but material failures rise by 9 points.
    - Snapshots at τ*: 0.580 / 0.584 / 0.584 train at 10k / 20k / 30k. The gap at the cap: median 0.95, range 0.63–1.07.
    - 69% of regions with core pixels are in multi-region groups (85% of core pixels).
  - **D2 unit tests:** the first versions failed on the test's design, not the solver (diagnosis in the addendum entry);
    the revised tests pass.
- **Part F, D1 convergence on the 6 images (cap 150,000):**
  - Split at τ* is 0.487 / 0.481 / 0.474 / 0.469 at 30k / 60k / 100k / 150k: an improvement of 0.018. That is ≤ 0.02, so
    the registered reading ("30,000 understates continuity-based losses") is **not** recorded.
  - At τ 0.10: 0.649 → 0.644. The median shadow residual stays at 0.21.
  - The gap falls from 0.76–1.06 to 0.22–0.77; no image converged.
- **Part G** (69 rows on the 6 images at τ*):
  - The top 15 are all old-term (flattening) runs. Best: Phase 7e a·n λ_m 0.3 at 0.371; the flattening reference is
    9th at 0.400.
  - The best non-flattening run is 16th: Phase 7f fpr0.1__lc10__la0.1__e0.5 at 0.453. Thirty non-flattening runs sit
    below trivial on the 6. D1 is 33rd at 0.487.
  - At τ 0.10 all 69 rows except trivial are worse than trivial (0.60–0.74).
- **Part H** (D2 diagnosis):
  - Few material pairs join one group: 20 of 2,067 at τ*. D2's damage is mostly to pairs in different groups:
    failures 0.255 → 0.374 at τ*.
  - The damage does not concentrate at regions with mixed lit and shadowed area: +0.09 there against +0.16 elsewhere.
  - The anchor's implied lighting offset: median 0.39, p90 1.03 over 6,557 anchored regions.
  - [flag, mine] The registered "shadowed" definition is unreliable: the flattening reference's lighting carries
    material variation, and it classes 4,517 of the 6,557 anchored regions as fully shadowed.
- **Part I, coarse flattening on the 6** (against the flattening reference's 0.400 at τ*):
  - σ 4: 0.445; σ 8: 0.602. **Neither beats it**, so neither runs on 80.
  - Smoothing lowers Leak and Long-range but raises the material leak (median 0.28 / 0.40 against 0.22).
- **Part J, the best non-flattening configuration on all 80:** train 0.526 [0.487, 0.565] and val 0.544
  [0.492, 0.595] at τ*; val difference from trivial +0.044 [−0.011, +0.093]: **does not qualify.**
  - Snapshots: train 0.516 / 0.521 / 0.526 at 10k / 20k / 30k.
  - Failure rates at τ*: shadow 0.669 / 0.732, material 0.383 / 0.356.
  - Gap at the cap: median 0.92.
- **Part E, the U-Net** ("flattening reference": the Part C loss; the only network trained, since J did not qualify
  and coarse flattening did not beat the reference):
  - Training: 20,000 steps, 39.3 min (median step 0.091 s), peak GPU memory 3.74 GiB.
  - Selected checkpoint 14,000: the lowest val Split at τ* is 0.570, tied with step 18,000 and broken to the earlier
    step. Val Split at τ* ran from 0.651 at step 1,000 down to 0.570.
  - **The network vs the per-image optimum of the same loss:**

    | | U-Net train | per-image train | U-Net val | per-image val |
    |---|---|---|---|---|
    | Split τ* | 0.433 [0.403, 0.461] | 0.396 | 0.570 [0.451, 0.661] | 0.387 |
    | Split τ 0.10 | 0.788 | 0.713 | 0.881 | 0.678 |
    | shadow fail τ* | 0.099 | 0.216 | 0.416 | 0.259 |
    | material fail τ* | 0.767 | 0.576 | 0.723 | 0.515 |
    | Leak τ* | 0.034 | 0.066 | 0.042 | 0.054 |
    | Long-range τ* | 0.057 | 0.250 | 0.295 | 0.362 |

  - Paired Split difference (U-Net − per-image optimum) at τ*: +0.037 [−0.000, +0.075] train, +0.182 [+0.099,
    +0.257] val. At τ 0.10: +0.076 [+0.033, +0.118] train, +0.202 [+0.145, +0.266] val.
  - Val difference from trivial at τ*: +0.070 [−0.047, +0.166]. Val was the checkpoint-selection set, so this is
    optimistic.
  - Per-image loss gap (U-Net − optimum) / optimum: median 0.39 (p90 0.57) train, 0.61 (p90 1.55) val.
  - The continuous errors (train medians): shadow 0.124 against 0.076; material leak into lighting 0.452 against
    0.254.
  - Glossy vs non-glossy at τ*: train 0.437 vs 0.434; val 0.531 vs 0.586.
  - [flag, mine] Reading: the network flattens more than the loss's optimum. It passes more shadow pairs on train and
    fails many more material pairs. It sits well above the optimum's loss, and it generalises poorly to val
    (0.433 → 0.570).
- **Outputs** (SHA-256; outputs/ is git-ignored, not added), under training/outputs/phase7l/ unless stated:
  - noise.json `8b40e8084570f8814b60e3d343d0f9e8f43b954ca330508a73120b9298e9ae9b`
  - oldterm.json `93bd44b03297c5008484e6f631d1625ed383ddce5b66c3937a0a382cc84660d4`
  - model_C_an_bg__illum_only__lam1.json `e1f43ecb91b822fea29f5ccfe90b364e16f2aa05180e8e2f3504b38c299bb579`
  - model_D1.json `82728f76e9542fa26cc208cd536a583dee37fbc5b40f49ca75b010b441d23559`
  - model_D2.json `3cfab84d49695e447e2659622fac3258d093a1885a4f666b7c8e26b7d41f500d`; model_D2_it10000.json
    `5ae97be348bbf18d35f4515b3184bfe4e8a849cac412865a42cc392321bb1565`; model_D2_it20000.json
    `6dc66d29b1aeae3d60d97ff17862583196b778fc9f63e4cc0f711ab52b2d2ea1`
  - compare_D2_vs_D1.json `e3141b920e70eab2e3c5242c0bf2fe7ab7a6d055c68ac0056a1d4ab4683f922f`
  - edge_pipeline/outputs/phase7l/linking.json `b7f35cf1a9ed2f9dd715c30ef6f2b409bc899802a88420896e9c6a3848d706aa`
  - six_F_D1_it30000.json `4e162984b23a379208e3e8fd88cfa199889407564f61e666bef4192f7dbc58dc`; it60000
    `deb850d8a4ea9dae5fb0bea650e17d0c8361b164ef2c32a81c090422476f6a79`; it100000
    `c6b849004e68b3e0992e2ad18b92b15108e22def7d062cabdf406f4c1ea4bb74`; it150000
    `b83d3abe49f18e9c0dad3393b509d84a41e5fe593211d0f604bc5e077d230f12`
  - partG.json `a46997c722fadbb1c6d268914e570faf8e5405bdb3161cbfb28673c7a4571cd7`
  - partH.json `646e64cc6b0144fcb8c056835855afc71d17a994851344cdf1a4aecd3f16d0c1`
  - six_I_sigma4.json `d3e08ba4d518f9fa8c105f49dff843e54479104a3eed8fb97730c517543b0c84`; six_I_sigma8.json
    `b19511d6129fcb33d9070e578d0df8190b6474774d83e38cc27edbbde27e2fca`
  - model_J.json `71b5342e3a13f3fd526ffb60ff19e3a471f297c46af30bb0949cb143d756ac42`; model_J_it10000.json
    `49682c11d188ab296f787d3b0e6af8111b013b16eb367915b12753f29bc951dd`; model_J_it20000.json
    `fdd348fec449557df7ee4646e6c1a439650c44a0dc82d9e0e8d8545d92db11e3`
  - model_U_flat.json `9bd0bd31286b4b3332d277bf1a5a5e0e7a94af192c4c364e866d9a9ab7637045`;
    compare_U_flat_vs_C_an_bg__illum_only__lam1.json `a6238ccc5d8aea47ba5b913471a56412ec9164265e8fbfd2d9fc2ee309bf10ad`
  - unet/flattening_reference/: val_grades.json `ec0aefe1260f362d0cd1f4ae142a7d185121b9e7a9413d24afc6adee483bd56f`,
    selection.json `7390e5a00c4ed75572fa958c908d461604c2725d9bcf011540045336ad62f78f`, train.json
    `42e3caa98141b0d3784173a66785c13cb813bfd57dea9ee75a43df56754caef9`, ckpt_14000.pt
    `508cb4abcbc2ff4d0ccb9983de80381b0e70138877092d9226b67cff0ea1879f`, final_14000/losses.json
    `d4585d0a5a7703441220cb50c1d6ff0e216d2326053c5edc57602c8d14e81431`
  - Per-pair grades (grades/, 28 files): the SHA-256 of their sorted sha256sum listing is
    `fb3dfad8224478083871a7e73a2f0e9a7f934f0fa80e20ed7b8480718d0f4b87`.
- The test split was never graded. Stopped after Part E.

## 2026-11-30: Phase 7m Part 0: full Metrics v1 report of the Phase 7l models (branch training)

Registered in METRICS.md "Phase 7m, Part 0" before computing (commit 65e758f; tools/phase7m_part0.py, renderer
tools/phase7m_review.py, glyph fix 8af90d5 before the final render). Train and val graders, τ sweep {0.05, 0.10, 0.20,
0.30}, widened rule. The U-Net's step-20,000 coefficients were regenerated with the committed predictor (its val
predictions had been deleted by the watcher). Reproduction check: all 16 recorded Phase 7l Split values (U-Net step
14,000, optimum, D1, trivial; train and val; τ 0.10 and 0.30) reproduced to 1e-9.

- **Item 1, headline (val, per-τ population; Split [95% CI]):**
  - τ 0.05 / 0.10 / 0.20 / 0.30: U-Net s14000 0.959 / 0.881 / 0.701 / 0.570; U-Net s20000 0.950 / 0.870 / 0.693 / 0.571;
    optimum 0.809 / 0.678 / 0.485 / 0.387; D1 0.681 / 0.650 / 0.593 / 0.523; trivial and all-in-L 0.500 at every τ;
    blurred-L 0.990 / 0.957 / 0.843 / 0.740.
  - Train at τ*: U-Net 0.433 [0.403, 0.461] (s20000 0.430), optimum 0.396, D1 0.516, blurred-L 0.745.
  - Paired Split difference against trivial, val: the optimum +0.178 at τ 0.10, −0.015 [−0.070, +0.035] at 0.20,
    −0.113 [−0.176, −0.062] at 0.30. The U-Net +0.381 / +0.201 / +0.070 [−0.047, +0.166]. Train: the optimum
    +0.011 [−0.026, +0.047] at 0.20; the U-Net −0.066 [−0.098, −0.039] at 0.30.
  - **Reading (mine):** the flattening reference is better than trivial only at τ 0.30. At 0.20 the two are level on
    train and val, and at 0.05 and 0.10 it is worse.
  - Leak at τ*: U-Net 0.034 (train) / 0.042 (val); optimum 0.066 / 0.054; D1 0.124 / 0.157; trivial 0.085 / 0.087;
    all-in-L 0. Long-range at τ*: U-Net 0.057 / 0.295; optimum 0.250 / 0.362; D1 0.642 / 0.679; trivial 0.756 /
    0.772; all-in-L 0; blurred-L 0.151 / 0.170.
  - **Fixed population (pairs eligible at 0.10):** eligible counts are constant (train i 2273, m 1878, s 1077, d 681;
    val 563 / 604 / 311 / 224). On the per-τ population, the m count falls with τ (train 1879 / 1878 / 1729 / 1539;
    val 599 / 604 / 579 / 528), as low-contrast pairs (‖ΔℓI‖ ≤ τ) drop out. i counts move only at 0.05 (low_snr; val
    480 vs 563). On the fixed population at τ*, those m pairs are judged at 0.30, so every method gains on m. Val
    Split: U-Net 0.530, optimum 0.370, D1 0.507, trivial 0.499, all-in-L 0.460. The ranking is unchanged.
- **Item 2, split-fraction bins of failing eligible pairs at τ* (reversed / full leak / partial / overshoot / n/a):**
  - Train i: U-Net 3 / 6 / 174 / 37 / 4; optimum 12 / 45 / 269 / 152 / 9; D1 99 / 204 / 1037 / 191 / 56.
  - Val i: U-Net 7 / 48 / 124 / 54 / 1; optimum 16 / 33 / 59 / 38 / 0; D1 39 / 113 / 240 / 39 / 6.
  - Train m: U-Net 124 / 396 / 399 / 10 / 252; optimum 164 / 227 / 231 / 42 / 222; D1 93 / 128 / 164 / 25 / 93.
  - Val m: U-Net 52 / 97 / 167 / 0 / 66; optimum 64 / 62 / 67 / 19 / 60; D1 34 / 27 / 51 / 9 / 21.
  - At τ*, α is undefined below ‖ΔℓI‖ 0.6, so n/a is large for m. Bins at τ 0.10 are in report.json.
- **Item 3, coinciding (b) pairs** (not scored; train 397, val 145 at τ 0.10 and 147 at τ*): the both-step rate at τ*
  is U-Net 0.181 / 0.361, optimum 0.209 / 0.259, D1 0.345 / 0.340. Median α: U-Net 0.98 (train) / 0.97 (val),
  optimum 0.98 / 0.98, D1 0.83 / 0.77. The flattening models put almost the whole change on coinciding edges into L.
- **Item 3, strata at τ* (ER, eligible pairs):**
  - Glossy pool vs not: U-Net val i 0.431 vs 0.412, m 0.631 vs 0.760; train i 0.132 vs 0.080. Optimum val i 0.224 vs
    0.268. No glossy-specific failure.
  - Textured vs smooth: U-Net val i 0.647 (170) vs 0.316 (393), train 0.153 vs 0.081; optimum val i 0.388 vs 0.204.
    Texture is the largest stratum effect on shadow pairs.
  - Wandering paths (input_excursion, H_I > τ): few pairs at τ* (val i 18, train i 64). On Leak pairs: U-Net val 0.300
    (20) vs 0.024; optimum 0.450 vs 0.027.
  - Noise-dominated (only exclusion low_snr): at most 7 pairs per kind at 0.10 and 5 at τ*; uninformative.
  - Unsure: 0 pairs. All 8,343 pairs on the 80 images are confidence = sure, so the stratum is empty.
- **Item 4, anchor validity A2 and anchor fit A1** (i pairs eligible at 0.10 with a region: train 2259, val 557;
  14 / 6 n/a):
  - **The material loss uses q = 0.95** (training/loss.py material; per channel, inverted CDF, over the region's
    eligible pixels; every flattening configuration of Phase 7l). D1 has no anchor term. DESIGN.md §6 lists
    q ∈ {0.90, 0.95}; both are reported.
  - **A2 (ℓI, regions v1), q 0.95:** median −0.305 (train) / −0.283 (val). 80% / 74% of lit patches lie more than
    0.10 below the region's 95th percentile, and 51% / 47% more than 0.30. At q 0.90: median −0.21 / −0.19; 68% /
    61% below −0.10. With linking groups: q 0.95 median −0.365 / −0.343.
  - **Reading (mine):** the anchor assumption fails on most shadow pairs: the region's 95th percentile sits well above
    the lit level. The doc names highlights and glossy surfaces as a cause. Within-region texture also contributes:
    a pixel quantile exceeds a patch median by about 1.6 texture SDs.
  - **A1 (ℓR), q 0.95, regions v1 (median, share below −0.10):** U-Net s14000 −0.113 / 0.56 (train), −0.110 / 0.54
    (val). Optimum −0.085 / 0.44, −0.067 / 0.33. D1 −0.369 / 0.83, −0.379 / 0.86. Trivial = A2, and all-in-L 0
    (checks).
  - **Reading (mine):** the flattening models bring the lit patch near the region's 95th percentile mostly by flattening
    R within the region, not because the anchor was right in ℓI. D1 (no anchor) keeps ℓI's spread.
- **Item 5, review entries** (U-Net s14000, val, failing at τ*, default_rng(20261130)): 20 of 234 failing i pairs and
  20 of 382 failing m pairs, rendered to outputs/phase7m/part0/review/. Also a run folder for the review page:
  metrics/runs/phase7m_unet_s14000_val (run_metrics.py at the default config, τ 0.10 sweep).
  - 13 of the 20 sampled i pairs are on taiwei_cui_084.
  - **Post-hoc check (not registered):** I recomputed the τ* judge from that run folder's per_pair.csv (totals match:
    234 / 563 i, 382 / 528 m). taiwei_cui_084 has 97 of the 563 val i pairs and 90 of them fail: 38% of the val shadow
    failures. Without that image, val ER_i is 0.309, ER_m 0.765 and Split 0.537 (still above trivial).
  - Of the sampled failing i pairs, 11 of 20 pass for the per-image optimum.
  - Seen in the entries: most i failures are partial (α 0.41–0.93, mostly 0.75–0.85: R keeps 15–25% of a ‖ΔℓI‖ of
    1.4–2.9). Five on taiwei_cui_084 have α near 0 (four full leak, one reversed at −0.008): the whole step stays in
    R, and the optimum fails them too. Failing m pairs: the material step goes to L, ℓR is
    flat across the edge (full leak or reversed). Profile excursions are small: the failures are endpoint failures.
- **What changes the reading of Phase 7l:**
  - (a) The flattening reference's win over trivial holds only at τ 0.30. At 0.20 it is level.
  - (b) The U-Net's checkpoint choice does not matter: steps 14,000 and 20,000 agree within 0.012 at every τ.
  - (c) The U-Net's train–val gap is mostly shadow pairs on val (ER_i 0.099 → 0.416 at τ*), concentrated on one image
    and on textured surfaces.
  - (d) The q-0.95 anchor sits above the lit level on most shadow pairs in ℓI.
  - (e) The degenerate all-in-L ties trivial on Split at every τ and has Leak and Long-range 0. On val at τ* the U-Net
    (0.570) is worse than both on Split.
- Output SHA-256 (outputs/ is git-ignored):
  - training/outputs/phase7m/part0/: report.json `3381c837fc342b5cc4fb7c3f9325171e1537839d2ea47097b7311911bb676f0d`;
    review_entries.json `12419948ad3e48cd86e6580ad6a0b6e2a3fc4fb62952953beb729955d8b6968f`; review_arrays.npz
    `5c1a6bf189aac01166b3360ca83d17a15c55b47d6fb13678aae55f56e0b11de0`; review/index.md
    `491ac7bc2b8d65a6f8c3e6b247c3c4c05632dfa7a6b35b2e396ddf8f29400f01`; review/*.png, the SHA-256 of their sorted
    sha256sum listing `f29f81aa96491b870aacc509e48a9bcbd4e3feb940f537b0864863709a6320c3`.
  - The U-Net final_20000/: losses.json `eb6302bda6195256f75a7c04a0e38ca219dbec892517a4124c1b90affeb826c9`; the 80
    npz, the SHA-256 of their sorted sha256sum listing `00a8b3e6fc7ac16c97528e0b15548776ec2177f947b4a571d29938f193a9583d`.
  - metrics/runs/phase7m_unet_s14000_val/: summary.json
    `ca8f86d8eb4a35c87ed93c510cb8241e4dc7cad3dad3aecf865f6df487ac45a4`; per_pair.csv
    `29f2cb09d79e688248adc1f26d175997eabf1c23343e56443dd839538192970c`; profiles.npz
    `f7d1a1f034deaaf43ec5d9b7a604ac1043ebe2207a235002f8fa90ad839f4c2a`.
- The test split was never graded. Stopped after Part 0.

## 2026-11-30: Addendum to Phase 7m (owner-approved): configuration 9, taiwei_cui_084, and two records (branch training)

Registered in METRICS.md "Addendum to Phase 7m" before running (commit a42e16d).

- **Record (owner): "beats trivial" holds only at τ 0.30.** The flattening reference's (per-image optimum's) Split
  advantage over trivial holds only at τ 0.30: −0.113 [−0.176, −0.062] on val. At τ 0.20 the two tie: −0.015
  [−0.070, +0.035] on val, +0.011 [−0.026, +0.047] on train. At τ 0.05 and 0.10 it is worse than trivial. Any
  statement that the flattening reference beats trivial carries this qualifier.
- **Record (owner): anchor validity is an input to the linking anchor design.** Part 0's A2 shows the pixel 95th
  percentile of a region sits above the lit level: median 0.28–0.30, and 0.19–0.21 at the 90th. Fine pieces
  therefore anchor by their median, not by a high pixel percentile.
- **Part L, configuration 9** (the flattening reference with q 0.90) is registered by definition only. Part L's
  specification (configurations 1–8, screening images, solver settings, criteria) has not been received in this
  session, so configuration 9 has not run. Open, for the owner.
- **taiwei_cui_084** (tools/phase7m_part0.py look084; val; U-Net step 14,000 and the per-image optimum):
  - **Pair count:** 97 annotated i pairs (97 eligible at τ*), the most of the 20 val images. Next are 49, 44, 39, 35;
    the median is 26. It is 17% of the 563 eligible val i pairs.
  - **Shadow-pair failure at τ*:** U-Net 0.928 (90 / 97) against 0.309 (144 / 466) on the other 19 val images.
    Optimum 0.619 (60 / 97) against 0.185 (86 / 466). At τ 0.10: U-Net 1.000 against 0.852, optimum 0.896 against 0.591.
  - **Texture share at τ*:** 48% of its eligible i pairs are textured (47 / 97) against 26% elsewhere. For m pairs,
    79% against 38%.
  - **Texture does not explain the image:** within 084, the U-Net fails textured and smooth i pairs alike (0.915 vs
    0.940 at τ*). The optimum fails 0.723 vs 0.520 there, against 0.260 / 0.157 elsewhere.
  - **Reading (mine):** the failure on 084 is mostly the loss's, not the network's. The optimum of the same loss
    fails 62% of its shadow pairs, three times the rate elsewhere, and the network adds to it.
  - **Three review pictures** (failing for the U-Net, not among Part 0's sampled entries; default_rng(20261130)): all
    three cross from the bright cyan surface to a narrow dark-blue band under the stone edge.
    - All have ‖ΔℓI‖ 1.75–2.01 and α near 0 (one reversed, two full leak). The U-Net keeps the whole step in R and
      the optimum fails all three too. Each segment crosses a geometric edge (geom_cross true).
    - Whether that band is a shadow or a dark material line along the waterline is not decided here. It is worth a
      second look at the annotations: these pairs are 17% of the val shadow pairs.
- Output SHA-256 (training/outputs/phase7m/part0/look084/): look084.json
  `bd41bd432d5beabf88ae464930b5a969cb6b05aeaa11850a40fbdc400aff482b`; review_entries.json
  `297759e951572f3aefc6edbb845d54b19fa46e2754e3f807af8ded189895d00b`; review_arrays.npz
  `a75c520e46d21a091f04149044f931652544b4686da9c45524534d06d81bc7d1`; review/index.md
  `9874a8a7fcc820ccc3c81dda0c5ac285f0d55138ff4a77209c1c14a0ff6b94f4`; review/*.png, the SHA-256 of their sorted
  sha256sum listing `db5a139aa26ef592cf1558b6a3301c917cb88b0827ca5997324e0c7eabe1548e`.
- The test split was never graded.

## 2026-11-30: Report and maps of the first training run, for the project lead (owner priority task; branch training)

- **Scope.** This interrupts Part L. The config-4 solve was paused with SIGSTOP after its 4th image finished, and is
  resumed afterwards.
  - Saved outputs only; no new experiment. Train and val graders only.
  - Code: tools/report_first_run.py (commit 04d0bb2), plus an overlay colour fix (c756d67) before the final run.
- **Inputs.** Predictions are formed as tools/phase7m_part0.py forms them:
  - the U-Net step 14,000 (final_14000);
  - the per-image optimum C_an_bg__illum_only__lam1;
  - D1;
  - the grader's all_R, all_L and blur_L.
- **Checks.**
  - Every train and val headline value, with its CI (Split, Leak, Long-range, ER_i, ER_m at τ 0.10 and 0.30), equals
    Part 0's report.json to 1e-12, for all 6 methods.
  - numbers.json was byte-identical across the two runs.
- **New numbers: val without taiwei_cui_084, at τ\*.**
  - Split: U-Net 0.537 [0.429, 0.634]; optimum 0.376 [0.309, 0.436]; D1 0.526; trivial 0.500.
  - Paired difference against trivial: optimum −0.124 [−0.190, −0.064]; U-Net +0.037 [−0.071, +0.139].
- **Map images.**
  - All 20 val images, plus 8 train images from default_rng(20261130): acharya_mrudula_048, amir_adnan_000,
    amir_adnan_071, baskar_akilan_013, gade_surabhi_003, taiwei_cui_082, visaria_keval_003, visaria_keval_025.
  - Display rule: exp, then divide by the map's own 99th percentile and clip; area-resize to 640 px in linear light;
    sRGB; JPEG quality 85.
- **Outputs** (SHA-256; git-ignored, not added), in training/outputs/report_first_run/:
  - report.md `4eb1cda4d12cc02e84b356aed01c4835b0d8e81facc660a102e9075eebe1d9ad`
  - maps.html (15,493,027 bytes) `f9480a57acd16c93a31b7df942a2a669c995c122144bb6ef758fc5625828fdcf`
  - numbers.json `6fac8b006e99b82b0d1ca2e5adaca5751999724fd4b8ae5aff8336ff30512140`
  - tables.md `e5f3b06e46e94e0e20b2aab5fecc0eae193933546db5a30c526fd462ad8c2ff9`
- The test split was never graded.

## 2026-11-30: Correction check of taiwei_cui_084's upper-rail-line pairs (owner request; read-only; branch training)

- **Registration and code.** Registered in METRICS.md "Check of taiwei_cui_084's shadow pairs by group" before
  computing.
  - Tool: training/tools/check084_groups.py (commit 12b8ff6). An annotation-reader fix (5f49763) went in before the
    only completed run.
  - Part L stayed paused throughout.
- **Checks.**
  - All 97 shadow pairs' ends, r and lit end in metrics/annotations/taiwei_cui_084.json equal the grader's records.
    The annotation frame is the grader's image, 1023 × 768.
  - The groups equal diag084's: 51 / 33 / 6 / 7.
  - The network and optimum fail counts reproduce numbers.json.
- **Correction (2026-11-30)** to prep-8n's DECISIONS entry "Phase 8n (parallel)", Task 2, upper rail line. The
  statement read: "In the crops, the lit end sits on the grey concrete ledge above the dark line, and the other end
  on the blue paint." It is wrong.
  - **What is true:** on all 51 pairs the lit end (A) is on lit blue paint, and the dark end (B) is inside the thin
    dark-blue line.
  - **Patches:** every patch is 3 × 3 (r 1), with no offset and 9 valid pixels.
  - **Where the ends sit:**
    - All 51 A patches have 9 lit-paint pixels and no ledge pixel. Their patch median is a median 0.06 from the
      local lit-paint reference and 1.59 from the ledge reference.
    - All 51 B patches are nearest the dark-blue reference: median distance 1.17, against 2.94 to the ledge. Two B
      patches have 1 and 2 ledge pixels; the other 49 have none.
    - No patch touches the rail tube.
  - **Example, t=1794169764230:**
    - A at (52, 38): median ℓI (7.46, 9.34, 9.84), against lit paint (7.41, 9.31, 9.83).
    - B at (57, 26): median (6.17, 7.21, 8.11), against dark blue (6.30, 7.32, 8.18) and ledge (8.48, 8.57, 8.60).
  - prep-8n's DECISIONS.md was not edited here, because a session may be working in that worktree. The correction is
    left for the owner to apply there.
- **Relaxation along the segments** (bundle illum_only_regions_v1; minimum w; detected illumination edge crossing):
  - Upper line: w reaches the floor 0.05 on 48 of 51 segments, and stays at 1 on 2. An illumination edge crosses
    45 of 51.
  - Lower band: 0.05 on 33 of 33; crossed on 33 of 33.
  - Wall cast shadow: 0.05 on 4 of 6, 1 on 1 and 0.96 on 1; crossed on 4 of 6.
  - Material nodes cross 37 of 51 upper segments, 7 of 33 lower and 5 of 6 wall. Suppressed step nodes cross 11,
    1 and 3.
  - **Reading (mine):** the upper line is relaxed as much as the lower band, so a missing relaxation does not explain
    its failure.
- **Share of the step left in R** (1 − α, median [IQR]; network step 14,000 / optimum):
  - upper line 0.98 [0.96, 1.00] / 0.94 [0.71, 1.00];
  - lower band 0.22 / 0.03;
  - wall 0.23 / −0.01;
  - steps 0.07 / −0.04.
- **Region membership** (from diag084's pairs.csv): both ends share a region in 18 of 51 upper pairs, 16 of 33 lower
  pairs and 0 of 6 wall pairs.
- **Outputs** (SHA-256; git-ignored), training/outputs/check084/:
  - check.json `9515cac7180baec27c8f9b86846623bb4129f2b79ff191e07827b4a541052512`
  - pairs_upper.csv `3d702f510037a3341af68e18b5debc0820bfb1bf821fd096fbb1af22713f0ceb`
  - segments.csv `6e7e2d51189208ffbfdadc07a24fefb39deb5a5beadef22090e6565dfbc7be34`

## 2026-11-30: First-run report: the rebuilt maps page and the revised next steps (owner; supersedes the hashes of the first-run entry above)

- **The script.** training/tools/report_first_run.py is committed in 3d24dd9. This is the prep-8n session's
  owner-approved change: the optimum's pair overlay and the val Split averaged per image.
- **maps.html** is the rebuild with both overlays: 15,950,764 bytes,
  `56c9faad64b65c9e280beea7f52a3399bfe94c2945770a08b350f3270454a2c4`. It supersedes the 15,493,027-byte build
  `f9480a57…`.
- **New outputs:** per_image_split.json `a7a5e83267f54da1306cd34b188f6bcebb82bed03a5f09dc1ef875266009c875` and
  per_image_split.md `865f053ce64727c4c8a58cbf698757f9fe7a90d2db203d639f872f3546bdc0c0`.
- **Unchanged:** numbers.json `6fac8b00…` and tables.md `e5f3b06e…`.
- **report.md** now has the owner's two next steps in section 7, as written: "Revise the loss itself" second and
  "Decide the model's scope" last. Nothing else in it changed. New hash:
  `69f1e5d2efc6b0fc62e28c65f3e536615c8e4bc4d9c13bdc2ba32b4fc1211539`, superseding `4eb1cda4…`.
- The prep worktree was not touched. The prep session appends the taiwei_cui_084 correction there.

## 2026-11-30: taiwei_cui_084 follow-up: the dark end and the material term (owner; read-only; branch training)

- **Registration and code.** Registered in METRICS.md ("Follow-up" under the taiwei_cui_084 check) before computing.
  - Tool: training/tools/check084_groups.py material (commit 4117df7).
  - Inputs: the first run's loss inputs, illum_only_regions_v1. The fail counts reproduce numbers.json.
- **Upper rail line (51):**
  - Every dark patch has pixels in the excluded edge strip: a median 8 of 9, and all 9 in 19 pairs.
  - The dark end is excluded (more than half its pixels ineligible) in 45 of 51.
  - In 8 pairs the dark line's region has no eligible pixel at all, so the term never anchors it.
  - Of the rest, 26 have their own anchor.
  - **Share left in R** (network / optimum):
    - excluded: 45 pairs, 0.98 / 0.96. Both fail all 45.
    - own anchored region: 3 pairs, 0.98 / 0.93. Both fail all 3.
    - lit end's region and included: 3 pairs, 0.97 / 0.05. The optimum passes all 3; the network fails all 3.
- **Lower rail band (33):**
  - The dark patch touches the strip in 5 pairs; the dark end is excluded in 3.
  - **Share left in R:**
    - excluded: 0.45 / 0.44;
    - own region: 15 pairs, 0.22 / 0.01;
    - lit end's region: 15 pairs, 0.22 / 0.03.
- **Wall cast shadow (6):** excluded 1, own region 5 (0.24 / −0.03).
- **Steps (7):** own region 1, lit end's region 6 (0.08 / −0.02). Both pass all 7.
- **All 97:**
  - excluded: 49 pairs, 0.97 / 0.94; network fails 49, optimum 48.
  - own anchored region: 24 pairs, 0.24 / 0.02; network fails 23, optimum 11.
  - lit end's region and included: 24 pairs, 0.22 / 0.02; network fails 18, optimum 1.
- **Reading (mine):**
  - The upper line fails because its dark end lies in the strip the material term leaves out, or in a region too
    small to be anchored. Nothing then pulls the dark line's reflectance up to the paint, and relaxed smoothness alone
    leaves the step in R.
  - Where the dark end is in the term, the optimum moves the step into L.
- **Outputs** (SHA-256; git-ignored), training/outputs/check084/:
  - material.json `e92f13848b9af34b1464a34a8dcc71ade1e032f1866e7c0ce166f2ef8b5dde38`
  - material.csv `d3a9a97f5bd1949e0a4b977961d0e73cfc9d5a9755bfb15233ab4f41af039359`

## 2026-11-30: Ruling (Prof. Maxwell): the per-image optimum is the main result; network training is parked (branch training)

- **Ruling:**
  - The per-image optimum is the project's main result for now.
  - Network training is parked, provided obtaining the optimum is not too slow.
  - The U-Net code and checkpoints are kept, and nothing is deleted.
- **Consequences for Phase 7m:**
  - **Continue:** Part L (loss-level levers), Part E (region-masked coarse flattening) and Part F (material-failure
    diagnostics). Their registered selection rules stand.
  - **Parked:** Parts A–D (learning curves, overfit test, distillation, guided inputs). Their code stays committed
    (tools/phase7m_unet.py, phase7m_unetgrade.py, phase7m_A.py); none of them has run.
  - **The test split** stays untouched until the method is frozen. Then one registered evaluation of the optimum is
    run on it.
  - **New Part M** (raw image to optimum, measured): an end-to-end runner with a reproduction check on 5 train images;
    per-stage timing on the 80 images; iterations against quality; a methods note, methods_optimum.md. It is
    registered in METRICS.md before anything is run.
- **[flag, mine] The iteration count.** The owner's Part M text calls 30,000 the current iteration count. The saved
  optimum (Phase 7l Part C, C_an_bg__illum_only__lam1) uses a cap of 40,000, with the solve stopping early once the
  relative gap reaches 1e-3 (for example acharya_mrudula_048 stopped at 33,000). 30,000 is the cap of the
  edge-continuity runs. Part M's grid therefore adds 40,000 as the current value.

## 2026-11-30: Phase 7m Part L results: one region lever selected (the soft score merger); no edge lever and no q 0.90 (branch training)

- **Registration and code.**
  - Registered in METRICS.md "Phase 7m, consolidated" before running.
  - Code: tools/phase7m_L.py (e91b5ad), tools/phase7m_Lgrade.py (84af538) and edge_pipeline/tools/phase7m_bundles.py
    (spawn fix 1186fd2).
  - The solves ran as the base (an_bg, λ_m 1, s 0.25, tolerance 1e-3, cap 40,000).
  - Part L was paused twice for owner tasks, each time after an image had finished (SIGSTOP / SIGCONT). No image was
    re-solved.
- **Bundle sets.**
  - Configurations 2–7 matched their recorded set digests.
  - Configuration 8's rebuild passed its gate on all 80 against the Phase 8e manifest: content, region and group
    hashes, the config hash and the sorted digest.
- **Screening** (Split at τ\*; train, and val without taiwei_cui_084; each against the base, which is train 0.3960,
  val without 084 0.3762):

  | # | Lever | Train | Val without 084 | Kept |
  |---|---|---|---|---|
  | 2 | hard score keep-split (fpr 0.05) | 0.3929 (−0.003) | 0.3639 (−0.012) | no (train) |
  | 3 | soft score merger (b4, γ 0.5) | **0.3681 (−0.028)** | **0.3468 (−0.029)** | **yes** |
  | 4 | cost merger (v3, b4) | 0.3727 (−0.023) | 0.3567 (−0.020) | yes |
  | 5 | combined edges (8j) | 0.3746 (−0.021) | 0.3852 (+0.009) | no (val) |
  | 6 | coinciding edges (8g) | 0.4000 (+0.004) | 0.3819 (+0.006) | no |
  | 7 | narrow band (8i) | 0.3899 (−0.006) | 0.3775 (+0.001) | no |
  | 8 | depth keep-split (δ 1.0) | 0.4104 (+0.014) | 0.3844 (+0.008) | no |
  | 9 | q 0.90 | 0.3906 (−0.005) | 0.3812 (+0.005) | no |

  - Every configuration's val CI against trivial lies below 0.
- **Selection** (the registered rule):
  - The best kept region lever is 3, which has the lower train Split of 3 and 4.
  - No edge lever is kept, and q 0.90 is not kept.
  - The combination is therefore configuration 3 alone. No combined solve was needed.
  - Configuration 3 is confirmed on val. **The selected configuration is 3**, soft_score_merger_b4_g0.5.
- **Configuration 3 against the base** (Split [95% CI]):
  - τ\*:
    - train 0.368 [0.328, 0.411] against 0.396;
    - val 0.355 [0.288, 0.406] against 0.387;
    - val without 084 0.347 [0.275, 0.407] against 0.376.
  - τ 0.10: train 0.672 against 0.713; val 0.657 against 0.678; val without 084 0.636 against 0.668. These are still
    worse than trivial's 0.500.
  - Paired val difference against trivial at τ\*: −0.145 [−0.210, −0.093], and without 084 −0.153 [−0.226, −0.094].
    The base's are −0.113 and −0.124.
  - Failure rates at τ\* (shadow / material):
    - train 0.183 / 0.554, against 0.216 / 0.576;
    - val 0.215 / 0.494, against 0.259 / 0.515;
    - val without 084 0.142 / 0.552.
  - Leak at τ\*: 0.063 train and 0.054 val, against 0.066 and 0.054. Long-range at τ\*: 0.264 train and 0.304 val,
    against 0.250 and 0.362.
  - Converged at the cap: 32 of 80, against the base's 36.
  - Configuration 3 − base was not registered as a paired test, so these differences are point estimates.
- **[flag, mine] Consequences.**
  - The selected configuration's region builder (Phase 8f, soft score merger) and its bundles live in the prep
    worktree. They are read in place there and are not on this branch.
  - Part M, as specified, measures the regions-v1 chain, that is the base. Whether the method's frozen form should
    use configuration 3 instead is for the owner. If it should, the runner needs the Phase 8f region builder brought
    into this branch first, and that builder's score model would then join the list of learned or fitted
    components.
  - Parts C and D, which the selection was to feed, are parked.
- **Outputs** (SHA-256; git-ignored), training/outputs/phase7m/L/:
  - grades/selection.json `eaf4b688b0b1a7dd75930a84622505e1b4f42c2cca060d7b0410c9ab4e361f77`
  - grades/base.json `f4e443eeac035605f1ef7c1f95151e83fb077b260b5eaa8cea15fd289c01454a`
  - grades/hard_score_keep_split_5.json `6e1f328520cdd740adfe521cd54a8442896d65466facba77427aadfdab3a5244`
  - grades/soft_score_merger_b4_g0.5.json `4f1a2e3cc8397d66684a3a0387eec8c0eb5834e4f877e04fe447514c0a7bff2d`
  - grades/cost_merger_v3_b4.json `a949d1bb9a11da3072f3faf7a2c5b700cfbfb9f551edecf7511f594a6b206733`
  - grades/combined_edges_8j.json `45ec204c9a32c50a0d916c18e47df2556dec6e889189e1ced242d02db9d83df0`
  - grades/coinciding_edges_8g.json `d9163ba47c779a65d4900d127172bd39d1523e99bba8cb0470733709e0cb3f85`
  - grades/narrow_band_8i.json `6583fee3d352b145862dcb737fd6a3eb6e2aa5b7438cd52bda07490fbcea0642`
  - grades/depth_keep_split_d1.json `74d64583f702add558133acaef14c9f8b526c340e76c809789ccfd98b204f768`
  - grades/base_q0.90.json `8a7fa4f97bcedac42bad83f54f82e6aede7fe8cec8911cfa0175af09d57bf669`
  - **Run folders:** the SHA-256 of each folder's sorted sha256sum listing of its npz and json files.
    - hard_score_keep_split_5 `70ab464434a3f1a34d9a899cc327ed9014b3631b61811182e59bdb5c99ace2a9`
    - soft_score_merger_b4_g0.5 `7fd8fa187aff3c9ff24605a35c61c8fd56dc02694010757c51cf2701ae598271`
    - cost_merger_v3_b4 `afd82b09d321a9f069d87b325f53096d081d880c57056b42153658fb56cc8c75`
    - combined_edges_8j `7e3c0255660941b7ae0b99605d1fe9052a19bead79a0c1e367aa9104dc4a4dda`
    - coinciding_edges_8g `c6083de4ca5b5501f7b7638dc6f5a1c8e7100f0fe7ba533265be1e919076071d`
    - narrow_band_8i `f8e872f507bc4cb4f5b0dbd44c0c8bfcba3484d78c6da4bada33e4e41bfd3d82`
    - depth_keep_split_d1 `ec8e9ad58d8030f2c9a09e5fc21883e553a0dd6451369ffdd057cc9b72ae047a`
    - base_q0.90 `f255eaff08d7fa8bfe371e10e43dcbb6b756e657376397616046e1a3b09eeedb`
  - edge_pipeline/outputs/phase7m/bundles_A_d1.json (configuration 8's gate)
    `93364e00719880082af50961e31c696d99b93d0979d22e7e937efe740c207748`
- The test split was never graded.

## 2026-11-30: Owner decision: the frozen method uses configuration 3; Part M amended; base runner validated; configuration 3 imported and gated (branch training)

- **Decision (owner):** the frozen method uses configuration 3, the soft score merger, and Part M measures that chain.
  The amended Part M and the new Part L2 are registered in METRICS.md (commit 0cc8a16) before running.
- **Part M item 1, the base runner** (regions v1; tools: edge_pipeline/tools/e2e_optimum.py, training/tools/e2e_solve.py,
  training/tools/phase7m_M.py; commits 790e6c8 and earlier). The 5 train images were amir_adnan_005, amir_adnan_080,
  taiwei_cui_071, taiwei_cui_088 and visaria_keval_037. **All pass.**
  - **Every stage before the solve is bit-identical** to the saved files on all 5: the ISD ViT map, the geometry npz
    (Depth Anything 3 and GeoCalib included), the step probe, the export, the S1 units and every bundle array.
    - The step detector's output matches on 4 of 5 as whole files. On taiwei_cui_088 (dev set) the saved file
      predates three extra arrays (ambiguous, soft, w_illum) that the current detector also writes. The two arrays
      the bundle reads are bit-identical.
    - The bundle content hash differs, as registered, because the export JSON's input paths enter the provenance.
  - **The solve is not bitwise reproducible on the GPU:** x differs at float level on almost every pixel. The
    iteration counts are identical, and P/N agrees to within 3e-8.
    - max |Δ log R| is 1.4e-5 to 1.0e-4 over the 5. The registered tolerance is 1e-3.
  - **Cold single-image wall times** (2 of the 5 images): ISD 39–43 s, step detector 15–17 s, probe 7–11 s, geometry
    127–204 s, export 30–33 s, S1 6–8 s, bundle 4 s, solve 147–148 s. The timing proper is item 2.
- **Part M amended A, the import from prep-8f.**
  - **Code:** whole files, each blob SHA-1 equal to prep-8f's (commits 32559e0 and 50984e3):
    - edge_pipeline/shadow_score.py and sun.py;
    - tools phase8d, phase8e and phase8f, plus their tool imports phase8a_configs, phase8a_linking,
      phase8a_regions_v2, phase8b_linking and phase8b_regions;
    - the configuration-3 config; test_phase8f.py and its fixture config. The 3 tests pass.
    - This branch's own package files were kept. Of them, config, harness, pipeline and policy differ from
      prep-8f's.
  - **Data:** byte copies from the prep worktree, read only there. Each folder's sorted SHA-256 listing is equal
    before and after the copy:
    - outputs/phase8f/score: choice.json and model_v1_gbt.json `d9760b87…`, the model choice.json names; listing
      `f9b6c885a4a2a8e5f5d982a0aca5d6bd8c795c0a99f6606dfc4bea019f375ec7`;
    - outputs/phase8f/cscores: 161 files, with thresholds.json `bf43db4e…` as the config pins; listing
      `1a538bd369d49c82dea8b9a3717b660db31d87efb37064a531e5a8f5efaf8ff7`.
  - **Gate** (edge_pipeline/tools/phase7m_cfg3.py, acef35a): **PASS on all 80.**
    - (a) The rebuilt configuration-3 bundles are byte-identical to the prep bundles, .npz and .json, so the region
      arrays are included. The set digest is 8661086b…, equal to Part L's.
    - (b) ρ and the contour scores recompute byte-identical to the caches.
    - (c) The two ISD sources are equal.
    - Output: edge_pipeline/outputs/phase7m/cfg3_gate.json `6926b25523cf6633520e401655ad73bd1ed75aad92cdc574a82e1773f691038d`.
- **Part M amended B:**
  - The runner's default is now configuration 3 (8e2e1b7), with new in-process stages v1bundle, rho, cscore and
    bundle.
  - The driver takes --config, and it has the iteration rule and the post hoc comparison.
  - The configuration-3 reproduction on the same 5 images is running.
- **Part M amended E, post hoc (not a registered test): configuration 3 − base,** the paired val Split difference
  from Part L's optima (2000 resamples, rng 0):
  - τ\*: −0.033 [−0.057, −0.008] on all 20 val images, and −0.029 [−0.057, −0.002] without taiwei_cui_084.
  - τ 0.10: −0.021 [−0.061, +0.010], and −0.032 [−0.071, +0.005] without 084.
  - Output: training/outputs/phase7m/M/posthoc_cfg3_minus_base.json
    `f0a64c840ee24f3a437414f5d7186be9d92d0528d00a21c6e46ecb6c4141f6d9`.
- **Outputs:** training/outputs/phase7m/M/repro.json `90e1a1e260a5c3e10579560d186f54204e4dff76d200ad9c370af6fc8a7bbd81`.

## 2026-11-30: Part M paused; the session restart ended the paused jobs (branch training)

- **What happened.** The owner paused Part M with SIGSTOP. When the session restarted, the stopped processes
  (the configuration-3 reproduction and the chain queued behind it) were gone.
- **What survives.** The configuration-3 reproduction had passed 4 of 5 images: every stage is bitwise, apart from the
  dev-set detector file already explained, and max |Δ log R| ≤ 5.6e-5. It stopped during visaria_keval_037's
  geometry stage.
- **On resume:** that image is re-run, then the queued chain (iterations, the 5k check, grading). The time already
  recorded for visaria_keval_037 contains the pause, so it is discarded before any timing use.

## 2026-11-30: Owner labels of the two annotation queues: validated, committed, analysed (branch training)

- **Protocol** registered in METRICS.md ("Owner labels of the two annotation queues") before any computation (commit
  421d925, which also holds the files and the tool edge_pipeline/tools/owner_labels_1130.py).
- **Files** (byte copies of the prep exports, committed):
  - edge_pipeline/data/labels/contours_8j_labels_yueren_2026-11-30.csv
    `58fb7298cc67d36deccef8fe7a8944a0a76a6394f2d31dbacd9c9b50ec2dae03`;
  - edge_pipeline/data/labels/pairs_8m_labels_yueren_2026-11-30.csv
    `13293009943070518300e1dd232cf6db3c005e2bea1b62cef81baf3668dadb28`.
- **Validation: both pass.**
  - Rows and IDs match the queues, in order, and every other column is verbatim.
  - All labels are allowed values, with no blanks.
  - Contours (200): material 84, shadow 62, both 23, unsure 31; 62 carry notes.
  - Pairs (150): same material 48, different material 100, unsure 2; 4 carry notes.
- **Blinding** as registered, with one flag: items were shown in queue order.
- **Pairs against key.csv** (Wilson 95%; pairs within one image are not independent, so the intervals are
  optimistic):
  - **Linked (75, 34 images):** same 32, different 41, unsure 2. Precision 0.44 [0.33, 0.55]: most of what the
    linker joins is labelled different material.
  - **Near, narrowly rejected (75, 37 images):** same 16 (0.21 [0.14, 0.32]), different 59 (0.79 [0.68, 0.86]),
    unsure 0. Loosening to admit them would gain 16 correct joins at a cost of 59 wrong ones.
  - 73 of the 75 near pairs are unwitnessed (15 same, 58 different). The 2 witnessed ones split 1 / 1.
- **Contours** (all 200 on train images, 48 images; tier 1 only):
  - The frozen method's contour score (the out-of-fold v1 GBT) ranks material against shadow at AUC 0.51
    [0.41, 0.62] (84 against 62, 46 images): chance level in this slice.
  - The queue's own score, which built the queue, reaches 0.55 [0.47, 0.63].
  - The two scores are uncorrelated over the 200 (r = −0.002). Only 67 of the 200 are negative under the frozen
    score, against all 200 under the queue's score.
  - **At the 1% mark** (logit ≥ 2.356): 0 of 84 material and 0 of 62 shadow.
  - **At the 5% mark** (≥ 1.320): 10 of 84 material (0.12 [0.07, 0.21]) and 5 of 62 shadow (0.08 [0.03, 0.18]).
  - Median frozen logit: material 0.32, shadow 0.29, both 0.09.
  - **Caveat:** this is a selected slice: contours that relax, and that the queue's score called shadow-like with low
    confidence. It is not the score's overall ranking, which recorded out-of-fold AUC 0.84 on annotated pairs.
- **No refit** (owner): the soft score merger is part of the frozen method.
- **Output:** edge_pipeline/outputs/owner_labels_1130/report.json
  `2bf7bbfffec4a9aa9f269e4aa90a3b181143c1d6f5720115c2a6916a9759b72d`.

## 2026-12-01: Part M resumed (owner); configuration-3 reproduction passes; iteration count 5,000 (branch training)

- **Resume.** visaria_keval_037's partial run had every stage up to the bundle, but no solve. Its directory was moved
  aside, not used, to training/outputs/phase7m/M/e2e_cfg3_killed_visaria_keval_037, with the old log at
  repro_cfg3_killed.log. The image was re-run from scratch, so all its stage times are fresh.
  - The previous entry says the run stopped in the geometry stage. The files show it stopped in the solve.
- **Configuration-3 reproduction on the 5: all pass.**
  - Every stage is bitwise. The one exception is taiwei_cui_088's raw detector file, the dev-set file already
    explained.
  - x is not bitwise, as expected: the GPU solve is not deterministic.
  - Max |Δ log R| per image: 2.8e-5, 5.6e-5, 5.0e-5, 2.4e-5 and 1.1e-4, all under the 1e-3 tolerance.
  - Output: training/outputs/phase7m/M/repro_cfg3.json
    `4260aba8d5e9d6cc514eb04a1eb2d6039b6a6640039278acc96bc5493f9f4ba9`.
- **Iteration study (item 3 on configuration 3):** 80 solves at cap 60,000, with snapshots.
  - **Checks:**
    - The 40k snapshot is within tolerance of Part L's configuration-3 optima on all 80 (max |Δ log R| 5.3e-4,
      max |Δx| 1.3e-3), and bitwise on none.
    - Separate cap-5,000 solves on the first 3 of the 5 match their 5k snapshots to max |Δx| 1.0e-4. That is not
      bitwise, but it is below 2e-4 in log R.
  - **Split at τ\* by cap** (train / val / val without 084):

    | Cap | Train | Val | Val without 084 | Converged | Median loss gap to 60k | Median solve time (p90) |
    |---|---|---|---|---|---|---|
    | 5k | 0.369 | 0.357 | 0.349 | 0 | 8.5e-3 | 3.7 s (5.0) |
    | 10k | 0.369 | 0.355 | 0.346 | 0 | 1.3e-3 | 7.1 s (9.7) |
    | 20k | 0.368 | 0.353 | 0.343 | 5 | 1.9e-4 | 13.9 s (19.2) |
    | 30k | 0.368 | 0.356 | 0.347 | 18 | 7.1e-5 | 20.6 s (28.8) |
    | 40k | 0.368 | 0.355 | 0.347 | 32 | 1.7e-5 | 27.2 s (32.9) |
    | 60k | 0.368 | 0.354 | 0.346 | 53 | 0 | 33.0 s (43.5) |

  - **Split at τ 0.10:** train 0.678 to 0.672 and val 0.651 to 0.660 across the caps, with no trend.
  - **Paired val difference against the trivial all-R output, at τ\*:** −0.143 [−0.208, −0.091] at 5k, against
    −0.146 [−0.211, −0.094] at 60k.
  - **Registered iteration rule: 5,000.** All four candidates (5k, 10k, 20k, 30k) are within 0.005 of the 60k Split
    at τ\* on both train and val, so the smallest, 5,000, is selected.
    - The gap stop (1e-3) stays, but at 5,000 no image reaches it: in effect a fixed 5,000 iterations.
    - The loss is not converged at 5k: the median gap to 60k is 0.85%, and the median relative duality gap is 0.53.
      The grader's Split does not see the difference.
  - **Range warnings:** the grader's range warning fires on 7 images, identically at every cap. It is a property of
    those optima, not of the cap.
  - **Outputs:**
    - training/outputs/phase7m/M/iters_cfg3.json `c68e6839d65da54704b346a4bfa75216d9c1ed67f291a97b0c3f3a9e777dd4f2`;
    - check5k_cfg3.json `900cb811afa0c00f6d7d73e59a5b13bde12693b0aabb07f8a48dd4006629df17`.
- **Next: timing, as registered.** The batch GPU stages run first, then time80 on configuration 3.
  - The runner keeps cap 40,000, the registered solve settings imported from phase7l_runs. That keeps the
    comparison with the saved optima valid.
  - The solve time at the selected 5,000 is reported from this study, in place of the 40k solve.
  - The runner's own default cap is not changed without an owner instruction.

## 2026-12-01: Part M timing on configuration 3; Part M complete (branch training)

- **Timing on the 80** (cold, one fresh process per stage, cap 40,000):
  - **Total per image:** median 290 s, p90 424 s.
  - **The GPU stages:**
    - ISD: 32.6 s median.
    - Geometry: 88.8 s.
    - Solve: 106.0 s, of which import is 15.7, setup 3.4, compile 28.5 and iterations 26.9.
  - **The CPU stages:** 64 s together, of which export is 25.5 and the step detector 11.7.
  - **Batch, one process per GPU stage over the 80:**
    - ISD: 159 s in all (2.0 s per image), so 30.6 s of its cold time is one-time.
    - Geometry: 736 s (9.2 s per image), so 79.6 s is one-time.
    - The solve's one-time cost is its compile, 28.5 s.
- **Comparison on the 80** (reported only, not a gate):
  - **The solution:** all pass the tolerance, with max |Δ log R| 5.2e-4; x is bitwise on none.
  - **Stages:** every stage but the raw detector file is bitwise on all 80, including the bundle's arrays.
  - **The raw detector file** differs on 25, in key sets only. The 15 saved heldout files carry an extra w_union,
    and the 10 new dev files carry three extra arrays. All shared arrays are equal.
  - **The bundle's content hash** differs on all 80, through its provenance (the export metadata's hash, and on
    those 25 the raw file's hash), as in the base runner.
- **At the selected 5,000** (estimates, not measured):
  - cold: median 269 s;
  - warm, with models loaded and the solve compiled: about 83 s.
- **Report:** training/outputs/phase7m/M/report.md
  `18ebba978ff527c243255a0db5215c29fa45bb8622d1b98ec5e097e4f8091b21`.
- **Outputs:**
  - time80_cfg3.json `69131338eec1ce0dd9e7d2c7db85c00aacb8c84139b54760b6b6f88796b72847`;
  - batch.json `1fdfd824f860e81d76b17701795d5ba8cac6d31dff5be2c1137cd5c9d90e2117`.
- **Open for the owner:**
  - whether to switch the runner's cap to 5,000;
  - that 5,000 is a fixed-iteration solve, not a converged one: the median duality gap is 0.53, and it falls under
    1% only from 20,000.
- **Next:** Part L2, as registered.

## 2026-12-01: Owner rulings on Part M: frozen cap 20,000; batch mode, determinism, detector caches; Part L2 addenda 1 and 2 (branch training)

- **Frozen cap: 20,000** (owner, 2026-12-01). This amends the registered iteration rule, which selected 5,000.
  - **The reason is convergence, not results:** 20,000 is the smallest candidate cap with median relative duality gap
    under 1% (0.0071). Split at τ\* is within the registered 0.005 at every cap.
  - The result is called the **per-image optimum**.
  - **The runner's solve** (training/tools/e2e_solve.py) now uses FROZEN_CAP = 20,000 by default, through a new
    function solve_stem. e2e_optimum.py and e2e_solve.py take --cap. The Part M driver pins cap 40,000 for its
    registered per-image reproduction runs.
  - Part L2 and the test evaluation use 20,000.
- **Registered before computing** (METRICS.md "Part M rulings", "Part L2 at the frozen cap" and "Part L2, addendum
  1 / 2"):
  - batch-mode timing: warm per image per stage, and the one-time start-up separately;
  - determinism: two solves, max |Δ log R| and pass/fail flips at τ\* and 0.10;
  - the detector-cache audit, and the runner's output as the canonical cache;
  - L2 at cap 20,000, with seven new stage-1 configurations:
    - (f, b) ∈ {(0.02, 2), (0.05, 1), (0.02, 1)};
    - O, occlusion edges as material evidence;
    - S, the score swap to the deployable Phase 8j score;
    - G, short-contour gating;
    - R, the glossy release.
- **What the components change in configuration 3,** from the code: configuration 3's region builder reads the
  policy's relaxed set (pipeline.build_regions passes out.relaxed to regions_v4 / v5).
  - So O, G and R change w and can also change the regions, through the merger's step coverage and ℓ_s. In Phase
    8j's regions v1 they changed w only.
  - S changes only the soft score term, so it changes only the merges.
- **Configuration 8 differs from O:**
  - Configuration 8 is a regions-v1 keep-split on a photometric depth (d_c against ρ), and it leaves w unchanged.
  - O uses DA3's geometric occlusion mask in the subtraction, so it acts on w first.
- **The frozen score** is the Phase 8f v1 GBT: 8e v1 features at contour level, fitted on the 60 train images,
  out of fold on train.
  - The deployable Phase 8j score (base-plus; 8e v1 features + SAM 2.1 seg_bshare / seg_sides) is a different score,
    so configuration S is built.
  - **[flag]** If S were selected, SAM 2.1 base-plus would become a learned component of the method. The runner has
    no SAM stage.

## 2026-12-01: Detection headroom oracle on configuration 3: scope and registration (owner decision; recorded before any run; branch training)

- **Owner request:** how much would material failure and Split improve, for clutter and non-clutter separately, if
  the contour score were correct on the owner's 146 labelled material and shadow contours? Train images only.
- **The oracle is diagnostic only, not a method change.**
  - No method file and no configuration-3 default is edited.
  - An oracle arm is a copy of configuration 3's config with score_cache_sha256 pointing at an oracle copy of the
    frozen contour-score cache. regions_v5.CSCORES points at that copy in the build process only, as Part L2's
    configuration S did.
  - "Off" (the default) is configuration 3 itself.
- **Correction accepted (owner):** in configuration 3 the contour score reaches only the merger's soft term
  (regions_v5.step_logit_term). The relaxation does not read it.
  - merge-oracle = oracle-all and relax-oracle = frozen, by construction. Those two arms and their predictions are
    dropped.
  - The step-1 stop condition is replaced: the override must reach the merger, and the relaxed set and w must be
    byte-identical between the frozen and oracle-all bundles.
- **Registered** in METRICS.md "Detection headroom oracle on the frozen method":
  - the arms: frozen, oracle-non-clutter, oracle-clutter and oracle-all, on the 48 train images with a labelled
    contour, at cap 20,000 (the cap ruling);
  - clutter: prep-8o 18e0c6e, as is;
  - the two readings and their checks:
    - the oracle logits are the train cache's extremes, with a 1st / 99th-percentile fallback if either lies beyond
      3 IQR;
    - the 1-px mask, with the merger-boundary match stop at a median below 90%;
  - the decision rule, verbatim;
  - the smoke-only relaxation-decision arm, with its verbatim prediction and gate.
- **Readings (mine, flagged in the registration):**
  - **The frozen arm is solved fresh,** on the oracle arms' solver path. Part L2 used the 20k snapshot instead. The
    GPU solve is not deterministic and Part M's determinism check has not run, so the snapshot-vs-fresh flips are
    reported as the noise floor.
  - **The outlier check** is on the logit scale over train contours, i.e. the soft term per unit step-evidenced
    length. T itself is reported against its row distribution.
  - **Step 2's coverage** uses the snapshot's pass/fail, because it precedes the runs. The rule uses the fresh frozen
    solve.

## 2026-12-01: Detection headroom oracle: step 1 stops on the mask match (median 0.48 < 0.90); the wiring itself passes (branch training)

- **Registered before this step:** METRICS.md "Detection headroom oracle on the frozen method" (7f2e078) and its
  addendum 1 (37819bc).
- **Oracle values:** over the 18,524 contours of the 60 train images, max 5.105 and min −5.815.
  - The quartiles are −1.043 and 1.507 (IQR 2.550). The max is 1.41 IQR above Q3 and the min 1.87 IQR below Q1,
    both within the 3-IQR bound, so the extremes are used.
  - For reference, the 1st / 99th percentiles are −3.995 / 3.800.
- **The merger's soft term** (T = ℓ_s × logit), over the 37,444 term-carrying RAG rows of the 46 images: quantiles 1 /
  25 / 50 / 75 / 99% = −147.7 / −11.2 / −1.0 / 6.2 / 77.2.
  - At the extremes, the labelled contours' rows (median ℓ_s 28) take T = 132.7 (material) and −174.5 (shadow),
    beyond the 1st and 99th percentiles.
  - At the 1st / 99th percentiles they would be 98.8 and −119.8.
  - Reported only: the registered check is on the logit scale, and it passed.
- **Caches and configs:** 146 oracle contours (84 material, 62 shadow) on 46 images; oracle-clutter 16 (6 / 10) on 9;
  oracle-non-clutter 130 (78 / 52) on 46.
- **Identity and fidelity checks:**
  - All 146 labelled contours match the frozen cache ids and the queue's bbox. The bbox's upper bounds are
    exclusive; my check first missed that.
  - On all 46 images, the replicated vote reproduces step_logit_term's T exactly.
- **Wiring, on adke_neel_094 (9 oracle contours): pass.**
  - T changes on all 6 RAG rows that read a changed contour, and on no other row.
  - The relaxed set, w, w_illum_term and mask/unresolved are byte-identical between the frozen and oracle-all builds.
  - The frozen rebuild equals configuration 3's bundle, and oracle-all differs only in region/\* and group_ids.
  - One merge flips: shadow contour 1975's boundary (units 940 and 984; T 17.3 → −98.9) merges under the oracle.
  - **Correction:** the first wiring run reported T unchanged. That was my tool's error: its second build's hook
    wrapped the first and overwrote the frozen record. The hook now always wraps the original function, and the
    one-image check was rerun.
- **Mask match: STOP (registered).** The median fraction of a labelled contour's length within 1 px of a boundary the
  merger scores for that contour is **0.48**. The registered bar is 0.90.
  - Quartiles: 0.00 and 0.81. 45 of the 146 have no scored row at all.
  - Material: non-clutter median 0.56 (78; 23 at 0, 16 at ≥ 0.9); clutter 0.07 (6; 3 at 0, none at ≥ 0.9).
  - Shadow: non-clutter 0.51 (52; 13 at 0); clutter 0.00 (10; 6 at 0).
  - **Reading (mine):** over half of these contours' length is not on a boundary the merger scores, either because no
    S1 boundary runs there or because the boundary's vote goes to another contour. A merger oracle cannot act on that
    length. The registered rule stops here, before widening.
- **Not run:** step 2 (coverage, including addendum 1's S1 item), the smoke test, the relaxation-decision and S1-split
  arms, the full run, and every solve.
- **Process note:** the first wiring launch hung for 33 minutes in a fork-started process pool, with its workers idle.
  The pools now use spawn. Nothing it touched was kept.
- **Outputs** (SHA-256; edge_pipeline/outputs/oracle_headroom/, not in git):
  - `values.json`: `9b4ed2ff82725821fa1ce50dcb2d0b8548a99f5a2cd3a3c2ab0de9d38f29984c`
  - `caches.json`: `cde3bbdbd58187008a4ed7c96f1ab1339edabb213e913703cdf412740ea8a916`
  - `wiring.json`: `1597c3557e3e98db4af54526835b89ad935f84b1f40c6ddf618899338509618b`
  - `wiring/adke_neel_094_overlay.png`: `13a2a238509fc6f996402baaa63e3318c4047a24441e1569292f260c289e82d3`
  - `caches/oracle_all/thresholds.json`: `50fe5144535a58538af3f30388fac80d249ec9cad6512d7b75519b9db6f7bd24`
  - `caches/oracle_clutter/thresholds.json`: `01ec3845058a3e478272207477541a5b6bb67a0562bc02e5ef4e5db9c4410acf`
  - `caches/oracle_non_clutter/thresholds.json`: `4775c827bcdb2f3f627a47de1541cff0a075604fba43a4d9fbc87106c33afb2e`
- **Configs** (committed): edge_pipeline/configs/oracle_headroom/oracle_all.yaml `f1016333…`, oracle_clutter.yaml
  `0cab8bf1…`, oracle_non_clutter.yaml `5b6ca255…`.

## 2026-12-01: Detection headroom oracle after the step-1 stop: owner ruling; coverage breakdown (branch training)

- **Owner ruling, after the step-1 stop:**
  - the smoke test runs with the 1 px mask as registered;
  - the merger oracle acts on the reached length only;
  - a full run waits for a new registration.
  - The coverage breakdown and the smoke test are registered as METRICS.md addendum 2 (8bc246f).
- **Coverage breakdown** (146 oracle contours, 8,190 px; first category that applies, in the registered precedence):
  - **Gate:** pass. Each contour's reached share equals its step-1 frac_matched exactly.
  - **Pooled by length:**

    | Category | Share |
    |---|---|
    | Reached | 0.619 |
    | Misvoted, to another labelled contour | 0.002 |
    | Misvoted, to an unlabelled contour | 0.029 |
    | Unscored | 0.038 |
    | Offset | 0.021 |
    | Interior | 0.291 |

    - The per-contour median is 0.48. Longer contours are reached more.
  - **By label × clutter** (reached / interior):
    - material non-clutter 0.657 / 0.235 (78 contours); material clutter 0.190 / 0.602 (6);
    - shadow non-clutter 0.626 / 0.332 (52); shadow clutter 0.217 / 0.643 (10).
  - **The 42 / the 38** (all labels): reached 0.609 / 0.632, interior 0.307 / 0.270.
    - Material: reached 0.589 / 0.696, interior 0.290 / 0.202.
    - Material non-clutter: reached 0.618 / 0.705.
  - **The 45 contours with no scored row** (1,164 px; 26 material, 19 shadow; short, 26 px on average): interior
    0.855, misvoted to an unlabelled contour 0.107, unscored 0.030, offset 0.009.
    - Material: interior 0.798, misvoted unlabelled 0.138, unscored 0.051.
    - Shadow: interior 0.937.
  - **Addendum 1's S1 item** (3 × 3 neighbourhood in one S1 unit): 34 of 84 material contours have ≥ 50% of their
    length inside one S1 unit. By clutter: 4 of 6 cluttered, 30 of 78 non-cluttered. Material median share 0.38.
    These are out of the merger oracle's reach.
  - **Reading (mine):** the unreached length is mostly interior, i.e. no S1 boundary within 1 px, with both sides in
    one unit. Misvoting is small (3%), and almost all of it goes to unlabelled contours.
    - In clutter, interior dominates (0.62), which is where the merger oracle reaches least.
    - Widening the mask would not reach the interior length. Only a change to S1 (the S1-split arms) can.
- **Outputs** (SHA-256; edge_pipeline/outputs/oracle_headroom/):
  - `breakdown.json`: `9edfb0c6a088cb10aea8f3021cb455d3c51e34bbee86c06975c7c3913df025d6`
  - `s1cover.json`: `9d3d5ee7dc8e4b47721a4b3e26f9d950acf27094c946d58d490a2527a7deb61c`
- **Next, as registered:** step 2's pair coverage (snapshot), the 3 smoke images, then the smoke arms.

## 2026-12-01: Detection headroom oracle: step 2's pair-coverage gate stops the smoke test (6 crossed failing material pairs < 10) (branch training)

- **Pair coverage** (registered step 2; configuration 3's 20k snapshot graded on the 48 train images; segments sampled
  every 0.5 px against the 1 px oracle masks):
  - **Population:** 5,496 grader pairs; 1,335 eligible material pairs at τ\*, of which 711 fail.
  - **Crossing a mask:** 39 pairs.
    - m: 12 (5 non-clutter fail, 1 clutter fail, 5 pass, 1 ineligible);
    - i (shadow): 11 (2 fail, 9 pass);
    - d_R: 14 (8 fail);
    - b: 2.
  - **Crossed failing material pairs: 6 of 711** (0.8%), on 5 images: visaria_keval_076 2; acharya_mrudula_048,
    adke_neel_094, baskar_akilan_068 and taiwei_cui_102 1 each.
- **Gate (registered; kept by addendum 2): fewer than 10, so stop and report.**
  - The smoke test did not run, and no solve was made. Its 3 images would have been visaria_keval_076,
    acharya_mrudula_048 and adke_neel_094.
- **Reading (mine):**
  - The labelled hard contours and the annotated pairs barely overlap: the queue chose contours by score confidence,
    not by pair failures.
  - Even a perfect merger oracle on these contours could fix, directly, at most 6 failing material pairs (0.8% of the
    48 images' failing m pairs), plus whatever region changes do to uncrossed pairs.
  - Under the registered rule (≥ 20% of crossed failing material pairs, or Split −0.02 on the touched images), a bin
    of 1 or 5 crossed pairs cannot be read.
- **A first coverage call** ran before the masks were written, because of a path error in my command, and reported 0
  crossings. It was discarded; the masks were then built, and the coverage recomputed.
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/coverage_snapshot.json
    `1158741eddfa89a03e215cd826548cf0791250d7bb491d868cb4739907857de0`;
  - training/outputs/oracle_headroom/rows/snapshot.json
    `529760558d3b2ebe9ee0fa08cfd46ade239453eea53c0735513d5013c8c29f61`;
  - edge_pipeline/outputs/oracle_headroom/masks.json `dc074a457a101958bc858e05b03c48d71bff2f4ac6d9cb4fa996dc5a7373841a`.

## 2026-12-01: Detection headroom oracle switched to the grader's own failing material pairs: a diagnostic upper bound only (owner ruling; branch training)

- **Owner ruling:**
  - no smoke run outside the gate, and no new labelling;
  - the oracle source becomes the grader's own failing material pairs on train.
- **This is a diagnostic upper bound, not a method result.**
  - It uses grader annotations as its input, so it can never feed selection, tuning or adoption, and can never
    stand in for a method result.
  - Every report and output of this oracle carries that statement in its header.
- **Registered** in METRICS.md "Detection headroom oracle, Part A / Part B (grader-pair source)" before any
  computation. Part B is registered only if Part A's gate passes, and before it runs.

## 2026-12-01: Grader-pair oracle, Parts A and B: results (DIAGNOSTIC UPPER BOUND; branch training)

**DIAGNOSTIC UPPER BOUND.** The oracle source is the grader's own annotations, so this can never feed selection or
stand in for a method result.

- **Part A** (registered c580f62; configuration 3's 20k snapshot; failing eligible material pairs at τ\*; grader
  endpoint pixels):

  | Set | Failing m | S1-internal | Merger join | Not a merge |
  |---|---|---|---|---|
  | All 60 train, τ\* | 851 | 100 (0.118; lightness-like 0.73) | 335 (0.394; 0.98) | 416 (0.489; 0.55) |
  | All 60 train, τ 0.10 | 1,380 | 166 (0.120; 0.71) | 437 (0.317; 0.95) | 777 (0.563; 0.46) |
  | The 48, τ\* | 711 | 88 (0.124) | 262 (0.368) | 361 (0.508) |
  | The 42's train images, τ\* | 635 | 84 (0.132) | 274 (0.431) | 277 (0.436) |
  | The 38's train images, τ\* | 216 | 16 (0.074) | 61 (0.282) | 139 (0.644) |
  | Passing m, all 60, τ\* | 688 | 49 (0.071) | 40 (0.058) | 599 (0.871) |

  - **Checks:** all 1,980 grader m pairs on the 60 join Phase 5's class; group_ids and s2 are the same partition on all 60.
  - **Gate:** 0.511 ≥ 0.30, so Part B runs.
  - **Correction:** the rows were regraded once to add the endpoint radii that Part B's markers need. Part A's
    output is identical (parta.json `874e5353…` both times).
- **Part B** (registered 264fa76; baskar_akilan_047, acharya_mrudula_076, taiwei_cui_097):
  - **Targeted pairs:** 146 = 21 S1-internal + 125 merger join.
  - **Bundle gate:** pass. The empty-veto copy of GAEC reproduces configuration 3 byte for byte on the 3 images; the
    arms change only region/\* and group_ids.
  - **Region level:**
    - merge-veto separates every vetoable failing pair;
    - S1-marker splits all 21 S1-internal pairs, and the merger re-joins every one of them;
    - both separates all 146.
  - **Noise floor:** the fresh frozen solve equals the snapshot's outcomes exactly (0 flips, 0 full-leak changes) on
    all 3.
  - **Targeted pairs passing at τ\*:** frozen 0/146; merge-veto 14/146; S1-marker 2/21 S1-internal (2/146 overall);
    both 18/146 (5 S1-internal, 13 merger join).
  - **Prediction (verbatim: "S1-marker alone fixes < 25% of the S1-internal failing pairs; both fixes ≥ 50% of all
    targeted pairs"): FAILS.**
    - The first half holds: 2/21 = 0.095.
    - The second fails: 18/146 = 0.123.
  - **Per image** (Split at τ\* / τ 0.10, frozen → arm; material pair flips at τ\* as +fixed / −broken against
    frozen):

    | Image | Frozen | merge-veto | S1-marker | both |
    |---|---|---|---|---|
    | baskar_akilan_047 | 0.554 / 0.836 | 0.539 / 0.812 (m +1) | 0.554 / 0.836 (none) | 0.538 / 0.812 (m +2) |
    | acharya_mrudula_076 | 0.424 / 0.664 | 0.449 / 0.667 (m +2 / −5; i +1 / −3) | 0.417 / 0.646 (m +4 / −2) | 0.435 / 0.657 (m +7 / −4; i −3) |
    | taiwei_cui_097 | 0.387 / 0.654 | 0.231 / 0.574 (m +12; i +4) | 0.387 / 0.654 (none) | 0.241 / 0.574 (m +12 / −1; i +4) |

  - **Full-leak bins** (changes of bin among failing pairs, against frozen):
    - merge-veto: 16 / 12, 18 / 2, 4 / 0 (out / in) on the three images;
    - S1-marker: 0 / 0, 5 / 0, 0 / 0;
    - both: 15 / 15, 23 / 3, 3 / 0.
    - Most leave the bin while the pair still fails.
  - **Reading (mine):** separating the endpoints into different regions is far from sufficient.
    - On baskar_akilan_047, all 59 targeted pairs are separated under both, and 2 pass: ER_m 0.98 → 0.95.
    - On taiwei_cui_097 the veto alone fixes 12 of 31 merger joins (Split τ\* 0.387 → 0.231).
    - acharya_mrudula_076 moves both ways.
    - So on these images most failing material pairs fail for a reason the regions do not carry, under this loss
      and solver.
- **Stopped as registered. No full run.**
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/parta.json `874e5353c7e5e19bf8af951374d276be0941032f54a625fc5dd1603dd1c35aa7`;
  - partb_report.json `5f3c3924e1b7ed67e98cba9d5e18c69f52e676e7d38f78ba76699c4f269431c6`;
  - rows/snapshot_60.json `1c8e3f6c1d5bfade51583b026c46c8ec0d53afd7322a8744edaf21f0ba13ea84`;
  - rows/frozen.json `1b7c95473ee783ed9c8d440210bc0c356778465924333366e656e80bbf81d65d`;
  - rows/pb_veto.json `9761e0fd986ebc883a68a008b62d2ba306b8e730c03a157859440d048b560660`;
  - rows/pb_marker.json `59398a6bd31f2f7cb65a3e8551c24b0d901d3688e1378cf6630e897050fefff6`;
  - rows/pb_both.json `0e4da45e47ee5fe05f6e4503b0c3cea746b3e6015edbb777c9b7dedb180ff715`;
  - edge_pipeline/outputs/oracle_headroom/partb_bundles.json
    `1cab916489011fa374e8c6c677dd6d5b84c4d6df59912315bfd9d0815492e87b`.

## 2026-12-01: Grader-pair oracle, Part C: why separated pairs still fail (DIAGNOSTIC UPPER BOUND; branch training)

**DIAGNOSTIC UPPER BOUND.** The oracle source is the grader's own annotations, so this can never feed selection or
stand in for a method result.

- **Registered:** METRICS.md "Detection headroom oracle, Part C" (44d4985), before computing.
- **Code facts** (configuration 3, an_bg):
  - **Start:** x = 0, so a = b = 0, log L = 0 and R = log I (training/training/pd_fast.py:219). c starts at each
    region's q-quantile of ℓI (pd_fast.py:220; pd_param.py:227-228). log L = a·n + b·g, with g the grey axis
    (pd_param.py:111-116; param.py:44-48).
    - **So the owner's flat-L arm is the existing solve.** It was not run, and the L step at initialisation is 0 for
      every pair.
  - **w:** clip(T(R_i), w_min 0.05, 1) (edge_pipeline/policy.py:524, :470-476). Relaxed pixels sit at or near 0.05,
    non-relaxed ones at 1.
    - Each link uses the smaller w of its two pixels (pd_param.py:57-58), in the Charbonnier term (pd_param.py:74-75,
      :179-181) and in the δ-quadratic term (:170).
  - **The material term:** a pinball loss at q 0.95 on log R minus the region anchor, the region's 0.95-quantile of
    R. Above the anchor costs 0.95 per unit, below costs 0.05 (training/training/loss.py docstring; pd_fast.py:217;
    pd_param.py:144-145).
    - Only eligible pixels carry it: not band, sky, saturated or small (training/tools/phase7m_L.py:65, :70-71).
    - mask/unresolved is not read by the solver, so unresolved pixels carry the material term.
  - **Across regions:** no term ties R across regions; c_r is free per region. Coupling runs only through L's
    smoothness across region boundaries (w-weighted, regardless of region) and the η 1e-6 ridge toward a = b = 0.
- **Inspection** (194 material pairs failing at τ\* on the 3 images: 21 S1-internal, 125 merger join, 48 not-a-merge;
  21 are fixed under "both" and 173 still fail):
  - **Still failing (173):** the L step sits on relaxed pixels for 131, under "both" (frozen 134); spread for 25;
    on unrelaxed for 17.
    - Median share of the L step's variation on relaxed increments: 0.93.
    - Median relaxed share of the ±2 px segment: 0.36; median w there: 0.66.
    - At 20,000 iterations L carries nearly the whole step: median nL 1.06 under "both" (1.23 frozen), against
      ‖ΔℓI‖ 1.28.
    - Floating islands: 3 under "both", 0 under frozen.
  - **Fixed (21):** smaller steps (median ‖ΔℓI‖ 0.52), nL 0.45 → 0.11, and a spread or unrelaxed L step more often.
  - By class, merger joins still failing (112): the L step is on relaxed pixels for 96, and nL is 1.23 against ‖ΔℓI‖
    1.41.
- **Un-relax oracle** ("both"'s regions; w = 1 on every w < 1 pixel within 2 px of each failing pair's segment):
  - pixels changed: 3,734 / 4,793 / 1,832 on the three images. "both"'s w equals configuration 3's.
  - **Pairs fixed at τ\*:** 35 of 194 (0.180), against "both" 21.
  - **Hypothesis "relaxation cuts the tie" (≥ 50%): does not hold.** "The start holds the step" cannot be tested,
    because the flat-L arm is the existing solve.
  - **Per image** (Split τ\* / 0.10: frozen → both → un-relax; fixed by class S1-internal / merger join / not a
    merge):
    - baskar_akilan_047: 0.554 / 0.836 → 0.538 / 0.812 → 0.498 / 0.789; fixed 1/4, 7/55, 0/2. Material +8 / −0 and
      shadow +1 / −2 at τ\* against frozen; full-leak bin 27 out / 5 in.
    - acharya_mrudula_076: 0.424 / 0.664 → 0.435 / 0.657 → 0.428 / 0.660; fixed 3/14, 1/39, 6/43. Material
      +10 / −5 and shadow +0 / −3; full leak 22 / 4.
    - taiwei_cui_097: 0.387 / 0.654 → 0.241 / 0.574 → 0.194 / 0.523; fixed 1/3, 15/31, 1/3. Material +17 / −1 and
      shadow +4 / −0; full leak 7 / 1.
- **Reading (mine):**
  - In the inspection, relaxation at the material edge is where L takes the step.
  - Un-relaxing a 2 px strip around each pair's segment fixes only 18% of the pairs.
  - So the remaining failures do not need the strip to be relaxed. Two possibilities, untested here:
    - L can still step along the rest of the relaxed contour, and a strip of w = 1 around the segment is cheap to
      cross (the smoothness is TV-like);
    - or something outside the strip prefers L to carry the step: the region anchors, the eligible set, or the
      unconverged state at 20,000 iterations (relative gap about 1–2%).
- **Stopped as registered.**
- **The rows were regraded** to add the grader's nI, nL and α. Outcomes are unchanged: "both" still fixes the same
  21 of the failing set.
- **Outputs** (SHA-256; training/outputs/oracle_headroom/):
  - `partc_inspect.json`: `0af84d1951275d17572dfde28105e31f8742ddc6a52d5880c8b4827f3fa624c9`
  - `partc_report.json`: `d678e14007e0e57991fd2075c39b01fe127b5a7437c62c0242e34b09458c04fe`
  - `unrelax.json`: `6e3d47a9a440bcbd9548197edf669a70f69f1bab0e63116895eb55fc9207882a`
  - `rows/frozen.json`: `028bb97ce8b04c77eaac508569b7152f7ce2889ae12c9a410230fcefa9894ef5`
  - `rows/pb_both.json`: `e8c4ce2481135de08db20cf76e0a82c265f8954e91654c81c922864bfb1da826`
  - `rows/pc_unrelax.json`: `b036792de0dacfc27fd53e055d4ee83031434db911051247f7af50f5438ae221`

## 2026-12-01: Grader-pair oracle, Part D: impure regions (DIAGNOSTIC UPPER BOUND; the configuration arms are CONFIGURATION, NOT ORACLE; branch training)

**DIAGNOSTIC UPPER BOUND.** The oracle source is the grader's own annotations, so this can never feed selection or
stand in for a method result. The no-merge, range-split and large-unit-anchor arms take no grader input: those are
configurations, not oracles, and grader pairs only evaluate them.

- **Registered** before computing: Part D (d15ee03) and amendment 1 (6ea2487). The amendment was registered while
  Part D's two arms were already solving, before any amendment item was computed.
- **Code fact:** pinball(log R − c) at q 0.95: R below the anchor costs 0.05 per unit, above it 0.95
  (training/training/loss.py:73-74; pd_param.py:183-184). Smoothness costs N·w/Wsum per link per unit step
  (pd_param.py:58, 70-71, 181): 0.45–0.59 at w = 1 and 0.023–0.029 at w = 0.05 on the 3 images.
- **Purity** (frozen; "both" is similar):

  | Set | Failing: impurity gap > 0.30 / brighter unit / r(pred, obs) | Passing: the same |
  |---|---|---|
  | 3 images | 0.82 / 0.90 / 0.72 (n 194) | 0.52 / 0.68 / 0.14 (n 62) |
  | All 60 | 0.62 / 0.77 / 0.58 (n 851) | 0.50 / 0.63 / 0.22 (n 688) |

  - The pred / obs pair is the predicted against the observed L step. On the 3 images: r 0.54 / 0.67 / 0.65 on
    failing pairs, per image.
  - **On all 60, merger joins** are impure 0.70, with a brighter unit 0.985. S1-internal pairs have predicted
    step 0 by construction, since both endpoints share one unit.
- **Anchor composition** (darker endpoint; |N| = |ρ_K1|·(n_med·g) = 3.10 / 3.20 / 4.17 on the 3 images):
  - **3 images** (194): ambiguous 124, pure 37, range-separable 29, small-unit set 4.
  - **All 60** (851): ambiguous 0.458, pure 0.383, range-separable 0.135, small-unit set 0.005, undefined 0.019.
    - Glossy images (340 pairs): range-separable 0.082. Non-glossy (511): 0.170.
  - **By Part A class, all 60:** S1-internal pure 0.63; merger join ambiguous 0.54, pure 0.31, range-separable
    0.15.
- **Arms** (3 images; failing pairs fixed at τ\*, of 194):

  | Arm | Fixed | Prediction |
  |---|---|---|
  | isolate (oracle) | 36 (pure 7/37, range-separable 1/29, small-unit 2/4, ambiguous 26/124) | ≥ 50%: **fails** (0.186) |
  | no-merge (configuration) | 29 | report only |
  | range split (configuration) | 3 (range-separable 1/29) | ≥ 70% of range-separable: **fails** |
  | large-unit anchor (configuration) | 3 (small-unit 2/4) | ≥ 70% of small-unit set: **fails** |

  - **Per image:**

    | Image | Split τ\* frozen | isolate | no-merge | range split | large-unit anchor |
    |---|---|---|---|---|---|
    | baskar_akilan_047 | 0.554 | 0.561 | 0.648 | 0.609 | 0.554 |
    | acharya_mrudula_076 | 0.424 | 0.451 | 0.649 | 0.526 | 0.427 |
    | taiwei_cui_097 | 0.387 | 0.341 | 0.513 | 0.441 | 0.387 |

  - **The dappled-light risk:** shows on every region-splitting arm. Shadow failure rises at τ\* for:
    - no-merge: 0.125 → 0.328, 0.162 → 0.676, 0.089 → 0.489;
    - range split: 0.250, 0.338, 0.178;
    - isolate: 0.203, 0.294, 0.200.
    - No-merge breaks 19, 35 and 19 shadow pairs at τ\*.
  - The large-unit anchor is nearly inert (Split τ\* unchanged on 2 images; +0.003 on the third).
- **Reading (mine):**
  - Impurity is associated with failure (0.82 against 0.52, and the predicted L step tracks the observed one, r 0.72),
    but removing it does not fix most pairs.
  - Giving each failing pair's endpoint units their own regions fixes 19%. Every label-free split costs more in
    shadow pairs than it gains in material pairs.
  - So on these images the region anchor's impurity is not the main cause of the remaining failures.
- **Deviation (flagged):** the no-merge arm has 1,069 and 543 eligible regions on acharya_mrudula_076 and
  taiwei_cui_097, over the compiled solver's padding R_PAD 384 (pd_solver.py:302, :313-314).
  - Those two were solved with R_PAD raised to 1,280 in the solve process only. pd_solver.padded_data documents the
    padding as inert, and no file was edited.
  - baskar_akilan_047 (281 regions) was solved at 384. The value is recorded in each solve's json.
- **Outputs** (SHA-256; training/outputs/oracle_headroom/):
  - `partd_purity.json`: `4fb9857fa9e35946d291aaaaf109991790cdc0baec80cae7241514df97f4a4f6`
  - `partd_composition.json`: `e73ddf0c617b13e81f5a590f760d7be967be598b3b2cf67ef799ca80036d0602`
  - `partd_report.json`: `5d13affdb7c6dcfd9e5e876fa040d0b949991cd5b1e5013d89b3faab8324c80b`
  - `regions_partd.json`: `b6c69c26298a143f86edc76c14a01dac6ef792e70e41e149995845996805c84e`
  - `partd2_inputs.json`: `12ceb2a1d6d56e9c4419dedd49d53a5f226111f743b5ab2ab9b2db3acac4d7aa`
  - `rows/pd_isolate.json`: `3eaefc3a8978fe1b4cc31082e9e4edb089f3cbebfa0dffceca409b5c35819579`
  - `rows/pd_nomerge.json`: `0e949c6679a608bc8d1b24fa16c87122c0610cd5b70e098745342d38d9a746b6`
  - `rows/pd_rangesplit.json`: `897d543ff91ff210c868286c64500a1181abc86ab7d24a7abab94ada53f55575`
  - `rows/pd_largeanchor.json`: `90a77367c114288735a5c7d8f48f0789120bd332569d70af9c28bcf34e8746cc`

## 2026-12-01: Grader-pair oracle, Part E: the leak is what the loss wants on merged regions, a near-tie on S1 units (step 1 DIAGNOSTIC; step 2 CONFIGURATION, NOT ORACLE; branch training)

**Header:** step 1 is DIAGNOSTIC: grader pairs choose the audited pairs. Step 2's arms take no grader input; grader
pairs only evaluate them.

- **Registered** before computing (043770a).
- **Code facts: configuration 3's loss, complete** (kind an_bg; N·P = S + λM + NδQ + NηE, the solver's units):
  - **S, the Charbonnier smoothness on log L:** per link, weight N·w_link/Wsum with w_link = min(w_p, w_q), ε 1e-3
    (training/training/pd_param.py:57-58, 70-71, 179-181).
  - **λM, the pinball material term:** λ = 1, q 0.95, on log R − c_r per channel at eligible pixels
    (pd_param.py:144-145, 183-184, 192; loss.py:73-74). The λ = 1 is in tools/oracle_headroom_solve.py's call, and
    Q 0.95 is in tools/phase7l_runs.py:27.
  - **NδQ, the quadratic smoothness of log L:** δ 1e-4, the same link weights, ‖Δ log L‖²/Wsum (pd_param.py:168-171;
    phase7l_runs.py:27).
  - **NηE, the coefficient ridge:** η 1e-6, the mean over pixels of a² + b² (pd_param.py:165-166, 171;
    phase7l_runs.py:27).
  - **μP⊥:** the free kind only, so μ = 0 here (pd_param.py:41-42). There is no other term.
- **w_illum_term** is T(R_i), the illumination relaxation term of the bundle (edge_pipeline/policy.py:520-524;
  bundle.py:7, "diagnostic; the evaluation harness reads it").
  - No loss term reads it: the solver reads only w (training/tools/phase7m_L.py:66).
  - With geometry_term false, w = clip(T(R_i), 0.05, 1) = w_illum_term, byte-identical on the 3 images. 21–25% of
    pixels have w < 1, and 14–17% have w < 0.5.
- **Energy audit** (194 failing material pairs; the alternative raises log L on the leak basin by the observed step and
  resets the touched region's anchor):

  | Arm | Loss prefers leak | Near-tie | Solver state | No leak step | No basin | Median gap G |
  |---|---|---|---|---|---|---|
  | frozen | 142 | 38 | 0 | 13 | 1 | 455 |
  | no-merge (S1 units) | 6 | 160 | 0 | 20 | 8 | 944 |

  - **Frozen, "loss prefers leak":** median ΔE +15,361, of which ΔM is +13,958 and ΔS +1,627. The median basin is
    86,521 px, with a median step of 2.28.
    - So lifting L on the dark side of a merged region costs pinball far beyond the gap.
    - By class: merger join 119 of 125; S1-internal 11 of 21; not-a-merge 12 of 48 (25 of 48 are near-ties).
  - **No-merge:** 160 of 194 are near-ties (median ΔE +125 against G ≈ 944; median basin 2,025 px). None is a solver
    state.
- **Arms** (configuration 3's regions; failing pairs fixed at τ\*, of 194):
  - no relaxation: 21; median anchor: 2; both: 5. **Neither hypothesis (≥ 50%) holds.**
  - **No relaxation**, Split τ\*: 0.554 → 0.538, 0.424 → 0.583, 0.387 → 0.350.
    - On acharya_mrudula_076 shadow failure rises 0.162 → 0.544 (27 shadow pairs broken).
    - Merger joins fixed: 0/55, 1/39 and 4/31.
  - **Median anchor**, Split τ\*: 0.554 → 0.492, 0.424 → 0.466, 0.387 → 0.498.
    - Shadow failure falls (0.125 → 0.000, 0.162 → 0.103; at τ 0.10, 0.703 → 0.031 on baskar_akilan_047).
    - Material failure rises: 21 and 13 material pairs broken at τ\* on the last two images.
  - **Both:** Split τ\* 0.500, 0.488 and 0.431.
- **Reading (mine):**
  - On configuration 3's merged regions the leak is what the loss wants, through the pinball term. Even with no
    relaxation anywhere, merger joins stay failed: the region's anchor makes R flat across the edge, so L must carry
    the step.
  - When the regions are S1 units, the leak and no-leak states are within the duality gap of each other: a near-tie
    that 20,000 iterations do not resolve. That fits Part D's isolate (19%) and no-merge (15%) results.
  - The median anchor trades material for shadow failures.
- **Outputs** (SHA-256; training/outputs/oracle_headroom/):
  - `parte_energy.json`: `6541357e4d17570088b3c82bb5c3cd177c5a7772c52731853a794bbf7488d361`
  - `arms_parte.json`: `9f8383948ef0101ab4f09cc5cf682ed03cc3ff61d533010206c73585307587bb`
  - `rows/pe_norelax.json`: `da02566e9836390bc3ea892d64eab9063766fbdb707f0c2df26544730d8f7655`
  - `rows/pe_median.json`: `c29bc3ee40b497a5e79263049963516642c796ca7ba50585973415393b493149`
  - `rows/pe_both.json`: `30a9464213b822c6c02103cfc9be38f0669b6d56c3c0dae43346648ec6e12fe1`

## 2026-12-01: Part F: tie-breaker on region boundaries (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. The arms take no grader input; grader pairs only evaluate them.

- **Registered** before running (9447f6a).
- **Mechanism:** in the solve process only, links whose two pixels lie in different regions get weight 1. The
  constructor's derived quantities (Wsum, ax / ay, kq, L_f) are recomputed by its own expressions, and no file is
  edited.
  - Links changed (cross-region links with min(w) < 1), on the 3 images:
    - frozen regions: 2,793 of 7,690; 11,241 of 48,404; 9,979 of 19,376;
    - range-split regions: 13,618 of 22,300; 15,038 of 54,043; 11,675 of 22,603.
- **Predictions (verbatim):**
  - "range split + tie-breaker fixes ≥ 70% of the 29 range-separable failing pairs": **fails**, 4/29 (0.14);
  - "frozen + tie-breaker fixes ≤ 10% of the merger-join failing pairs": **holds**, 0/125.
- **All 194 failing pairs:** frozen + tie-breaker fixes 0; range split + tie-breaker fixes 6, against range split
  alone 3.
  - The 6 fixed pairs' frozen energy-audit classes: loss prefers leak 4, near-tie 1, no leak step 1.
- **Per image** (Split τ\* / 0.10):

  | Image | Frozen | Frozen + tie-breaker | Range split | Range split + tie-breaker |
  |---|---|---|---|---|
  | baskar_akilan_047 | 0.554 / 0.836 | 0.554 / 0.836 (no flip) | 0.609 / 0.898 | 0.593 / 0.914 |
  | acharya_mrudula_076 | 0.424 / 0.664 | 0.416 / 0.664 | 0.526 / 0.739 | 0.530 / 0.735 |
  | taiwei_cui_097 | 0.387 / 0.654 | 0.387 / 0.629 | 0.441 / 0.682 | 0.441 / 0.682 |

  - **Frozen + tie-breaker:** at most 1 shadow flip at τ\*, and 3 material pairs fixed at τ 0.10 on taiwei_cui_097.
  - **Range split + tie-breaker:**
    - material: +3 / −0, +2 / −3, +1 / −2 at τ\*;
    - shadow: +3 / −11, +0 / −14, +0 / −4 at τ\*;
    - full leaks: 36 → 34, 27 → 19, 10 → 10.
- **Reading (mine):**
  - The first half of the owner's reading holds on these images: on merged regions, cross-region relaxation is not
    what lets the leak through (0 changes).
  - The second half does not: keeping region boundaries unrelaxed on range-split regions frees only 4 of 29
    range-separable pairs, and the split still costs shadow pairs as before.
- **Outputs** (SHA-256; training/outputs/oracle_headroom/):
  - `partf_report.json`: `d33f14ea9793df8e03298c875df9a6ac6eade4c0eb5f734c32f2151244428403`
  - `arms_partf.json`: `bc00144841d54a477de5513daa7148b1f5fe4730ac26bdb49f02c838b745a93d`
  - `rows/pf_tb_frozen.json`: `d80f3abc0237b5ec98d674664c18045657264e8b92990011c937f051bc70057e`
  - `rows/pf_tb_range.json`: `3b52aa0fa52f7c49db41f2aadcbab84f66b6c778ac72b2e8a047eeb061faa8af`

## 2026-12-01: SAM object regions: the re-dump gate stops step 0 (2 of 49 label maps differ by one pixel) (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. A method candidate on configuration 3; grader pairs and labels only evaluate
and gate it.

- **Registered** before any run (a56f8ca): the partition, the step-0 gate, the arms, and the signal and adoption rules.
- **Why a re-dump:** the cached Phase 8j base-plus masks keep only the painted label map, in which each pixel carries
  the smallest kept mask. The registered area floors need each mask's full area, and pixels whose smallest mask falls
  under the floor need the next mask.
  - So tools/sam_dump.py re-runs tools/phase8i_sam.py's generator, line for line (checked by diff; one line of
    box_nms that I had first dropped was restored before the run), and also saves every kept mask.
  - Same PNGs, same model (facebook/sam2.1-hiera-base-plus @ b7320756), CPU, 16 threads.
- **Gate (registered: "a mismatch stops"): fails.**
  - 47 of 49 label maps are byte-identical.
  - gade_surabhi_003 and taiwei_cui_076 differ by exactly 1 pixel each (of 783,360 and 785,664), with the same mask
    counts: 668 / 57 and 573 / 98 kept / after NMS, equal to the cached records.
  - **Reading (mine):** a CPU floating-point difference at one pixel, most likely from the thread count, which the
    original run did not record (only the Phase 8a cap of 28 threads is recorded). I did not search thread counts for
    a match.
- **Not computed:** the coverage, overlays, shadow-split count and the step-0 gate. No solve was made.
- **Also counted:** 2,831 kept masks over the 49 images, of which 1,024 have stability below 0.95 (the SAM library
  default), i.e. masks a 0.95 threshold would remove.
- **For the owner:** accept the two 1-pixel differences (a tolerance, or the re-dump as the partition source), or
  have the two images re-dumped at another thread count, or rule otherwise.
- **Outputs** (SHA-256; edge_pipeline/outputs/sam_regions/, not in git):
  - `step0.json`: `206096bd28a05d1c9cffa29ed0c6992d8a7e3eb013f02daf386056b9cbdc890d`
  - `dump/jobs.json`: `77d9574684d69d0c4b39cfa1063d9750d63c41440005eb62dbc3ae3060e820d3`
  - The 49 dumps, in dump/.

## 2026-12-01: SAM object regions: owner ruling on the re-dump gate (deviation) and the stability reading (branch training)

- **Deviation from the registered re-dump gate ("a mismatch stops"), owner ruling (option 1):** the re-dump is accepted
  as the partition source.
  - Two images differ by one pixel each, gade_surabhi_003 and taiwei_cui_076, with identical mask counts. This is
    attributed to CPU thread-count variation and accepted as immaterial.
  - The other 47 of 49 are byte-identical to the cached label maps.
- **Stability threshold (owner):** "the generator's default" means the generator's own 0.92, the setting that produced
  the 8j masks. Every kept mask meets it.
  - The 1,024 of 2,831 masks under 0.95 stay in. 0.95 is the SAM library's default, which is not this generator's.
- **Recorded** in METRICS.md "SAM object regions, ruling 1" before step 0. Step 0 then runs as registered, and the
  smoke test only if its gate passes.

## 2026-12-01: SAM object regions: step-0 gate passes at floor 0.1%; smoke test meets the positive signal; better arm = no tie-breaker (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. A method candidate on configuration 3; grader pairs and labels only evaluate
and gate it.

- **Step 0 verdict: gate passes at 0.1%** (re-dump gate reported, with the two accepted 1-px images).
  - Coverage of non-clutter labelled contour length within 2 px of an object boundary:
    - at 0.5%: material 0.429, shadow 0.223 (fails on material);
    - at 0.1%: material 0.577, shadow 0.245 (passes; margin 0.333). **Chosen floor: 0.1%.**
  - The 42 / the 38 at 0.1%, non-clutter: material 0.586 / 0.566, shadow 0.320 / 0.132.
  - Clutter contours, at 0.1%: material 0.052, shadow 0.042.
  - **Shadow-split risk at 0.1%:** 9 of 64, 13 of 69 and 19 of 45 shadow pairs have their endpoints in different
    objects on baskar_akilan_047, acharya_mrudula_076 and taiwei_cui_097. Pixels in an object: 0.986, 0.953, 0.725.
- **Arms built:**
  - **S1 rebuilt** with the object-boundary pixels at fmax (tools/sam_s1.py, s1_worker's h-loop copied line for line,
    checked by diff). With no extra ridge it reproduces the cached units byte for byte on all 3 images. Units: 303 →
    354, 1,217 → 1,245, 583 → 612.
  - **Merger:** GAEC copy with the dominant-object veto. The empty-veto copy equals configuration 3's bundle byte for
    byte; the SAM bundles differ only in region/\* and group_ids (w and the relaxed set identical).
    - Regions: 43 → 67, 424 → 462, 121 → 163.
    - Vetoed merges (distinct region pairs / contraction attempts): 224 / 1,272, 240 / 937, 187 / 670.
  - **Solves** at R_PAD 1,280 in the solve process (padding inert; as Part D's no-merge arm). The tie-breaker arm
    uses Part F's mechanism.
- **Smoke results** (against frozen; Split τ\* / 0.10; ER_m and ER_i at τ\*):

  | Image | Frozen | SAM + tie-breaker | SAM, no tie-breaker |
  |---|---|---|---|
  | baskar_akilan_047 | 0.554 / 0.836; ER_m 0.984, ER_i 0.125 | 0.521 / 0.867; 0.871, 0.172 | 0.514 / 0.867; 0.871, 0.156 |
  | acharya_mrudula_076 | 0.424 / 0.664; 0.686, 0.162 | 0.436 / 0.661; 0.579, 0.294 | 0.422 / 0.661; 0.564, 0.279 |
  | taiwei_cui_097 | 0.387 / 0.654; 0.685, 0.089 | 0.280 / 0.608; 0.315, 0.244 | 0.289 / 0.642; 0.333, 0.244 |

  - **Material flips at τ\*:** tie-breaker +7 / −0, +29 / −14, +24 / −4; no tie-breaker +7 / −0, +31 / −14, +24 / −5.
  - **Shadow flips at τ\*:** +1 / −4, +4 / −13, +3 / −10; and +1 / −3, +4 / −12, +3 / −10.
  - **Full leaks at τ\*:** 36 → 18, 27 → 17, 10 → 3 (tie-breaker); 36 → 18, 27 → 17, 10 → 2.
  - **Failing material pairs fixed:** 60 / 194 and 62 / 194.
- **Positive signal (verbatim: "material failure at τ\* drops by ≥ 0.10 on at least 2 of 3 images and Split at τ\*
  improves on at least 2 of 3"): met by both arms.**
  - ER_m drops on 3 of 3 in both arms.
  - Split improves on 2 of 3 (tie-breaker) and 3 of 3 (no tie-breaker).
- **Better arm** (registered: the larger mean Split gain at τ\*): **no tie-breaker**, +0.047, against +0.043.
- **Risk shown:** shadow failure at τ\* rises on all 3 images in both arms (the dappled-light risk the shadow-split
  count foresaw).
- **Next, as registered:** the no-tie-breaker arm on all 60 train images.
  - **Reading (mine):** the train baseline is configuration 3's 20k snapshot, the frozen per-image optimum at the cap,
    as Part L2 used. On the 3 smoke images the fresh frozen solve equals the snapshot's outcomes exactly.
- **Outputs** (SHA-256):
  - edge_pipeline/outputs/sam_regions/step0.json `6f0557905ce62cf60d91619a2bb88cf6ef7bc2de47f4197f48ab29baec53019c`;
  - partition/partition.json `af7179699bf64a5ff1ed7eacfe8e7b454f4c3e0842213c5fd0e649c7f45eb892`;
  - s1/s1.json `1680396e2791079f2d3af803ef195a021d831e734bea943bd208f8e885d89182`;
  - bundles.json `a0e98b4f17486339f18cf1dfb598cde81096a810933cc02b24d5cbb76542ac00`;
  - training/outputs/oracle_headroom/arms_sam_smoke.json
    `6f07f0f2e13fa5c10b22d57e7c51e93b21f2d3e532abbe33bab4c419f0908983`;
  - rows/sam_tb.json `764ffb8c6975b89b61a5d67b883958758cf9cb053e93c64040d2e2504b56b77b`;
  - rows/sam_notb.json `a213ed1321331f5c6b88d958a1c97f9dbf2fd7c5b19f9035ac686331268e7ae0`.

## 2026-12-01: SAM object regions, train run: NOT ADOPTED (Split at τ\* worse; shadow failure up) (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE.

- **Run:** the better smoke arm (SAM regions, no tie-breaker; floor 0.1%) on all 60 train images, cap 20,000, R_PAD
  1,280 in the solve process.
  - **Gates:**
    - Re-dumped label maps: 58 of 60 byte-identical to the cache, the 2 differing being ruling 1's.
    - S1 rebuild with no extra ridge reproduces the cached units on 60 of 60.
    - Bundles: the empty-veto copy equals configuration 3 on 60 of 60; the SAM bundles differ only in region/\* and
      group_ids.
    - The 3 smoke bundles rebuilt byte-identical.
  - **Baseline:** configuration 3's 20k snapshot (train Split τ\* 0.368, as Part M recorded).
- **Train, 60 images** (configuration 3 → SAM regions; paired image-bootstrap 95% CI on SAM − configuration 3):

  | | Split τ\* | ER_m τ\* | ER_i τ\* | Split τ 0.10 |
  |---|---|---|---|---|
  | All 60 | 0.368 → 0.381 (+0.013 [−0.012, +0.041]) | 0.553 → 0.476 | 0.184 → 0.287 | 0.674 → 0.676 (+0.002 [−0.015, +0.021]) |
  | The 42 (32) | 0.359 → 0.370 (+0.010) | 0.530 → 0.447 | 0.189 → 0.292 | 0.643 → 0.641 |
  | The 38 (28) | 0.405 → 0.426 (+0.022) | 0.635 → 0.577 | 0.174 → 0.276 | 0.748 → 0.760 |

- **Adoption rule (verbatim: "adopt only if Split at τ\* improves by ≥ 0.02 on train with material failure down, then
  confirm on val ..."): fails.**
  - Material failure is down (−0.077), but Split at τ\* is worse by 0.013, not better by ≥ 0.02.
  - Not adopted. Val is not run.
- **Reading (mine):**
  - The object partition does what it was meant to on material edges: −0.077 ER_m on train, and the smoke images'
    full leaks halved.
  - It costs more on shadows (+0.103 ER_i): SAM masks follow cast shadows, the risk step 0's shadow-split count showed.
  - The net Split is slightly worse, in both sets.
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/sam_eval_sam_notb_60.json
    `a6b48429b46d620f1c37767d73acd74d21be450fee88be3d2c6beff5eedef780`;
  - rows/sam_notb_60.json `ceaf50d8548aaaefd86baa317eedfc5f5be038a2ae83a318a189170d8445b885`;
  - edge_pipeline/outputs/sam_regions/bundles.json (60) `e2b0389459e529ccf0dd4031191d8fb2193f1637f56347b9daf04b9bfff0ab2b`;
  - s1/s1.json (60) `18273de0262f7b2d8f5d32e584c2b16533f49d9bfb5df9f4ef03375b8ee8ea92`;
  - partition/partition.json (60) `0454a5d8883387235350003565bef52f98e3bc2c17c51bb9eb776420dd9edaf6`.
  - The smoke-run bundle record is kept as bundles_smoke.json.

## 2026-12-01: SAM soft penalty, step 1: the logit-AUC gate passes (0.880) (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. The check reads grader pairs only to evaluate.

- **Registered** before computing (f9c38ea).
- **Pairs on the 60 train images** (configuration 3's snapshot → SAM regions, at τ\*): 203 material pairs fixed and
  309 shadow pairs broken.
  - Left out, as registered:
    - no object boundary on the segment: 24 material, 37 shadow;
    - no step contour within 2 px of the boundary pixel: 61 material, 21 shadow.
  - **Kept:** 118 material, 251 shadow, on 47 images.
- **AUC of the frozen step logit at the object boundary,** fixed-material against broken-shadow (image-cluster
  bootstrap 95% CI):
  - **pooled 0.880 [0.795, 0.938]**;
  - the 42: 0.877 [0.776, 0.944] (101 material / 174 shadow);
  - the 38: 0.899 [0.726, 0.997] (17 / 77).
  - Median logit: material +0.03, shadow −2.56.
- **Full leaks** (failing eligible material pairs at τ\*, all 60): configuration 3 212, SAM regions 135. Secondary only.
- **Gate (verbatim: "run step 2 only if the AUC ≥ 0.80"): passes.** Step 2 runs as registered.
- **Caveat (mine):** 42% of the fixed material pairs have no step contour at their boundary, so they carry no logit;
  the AUC describes only the boundaries the soft term can see.
- **Output:** edge_pipeline/outputs/sam_regions/gate1.json `792c95199375e01e58f17e93c61db9dff95cbf6a6ee7df7c485190de689dd21f`.

## 2026-12-02: SAM soft penalty, step 2: NOT ADOPTED (best β improves Split at τ\* by 0.0096, under the 0.02 bar) (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE.

- **Arm:** the SAM-regions S1 barrier kept. The merger veto is replaced by β × [the units' dominant objects differ],
  added to each RAG row's soft term T before the merge. Floor 0.1%.
- **β** (percentiles of |T| over configuration 3's 42,180 term-carrying rows on the 60 train images): 50th 8.81, 75th
  23.20, 90th 49.50.
- **Wiring smoke (middle β, 3 images): passes.**
  - Only region/\* and group_ids differ from configuration 3; w is identical.
  - The penalty reaches the merger. Penalised unit pairs that still merge, at β = 0 → 23.2: 162 → 154, 162 → 95,
    90 → 58.
  - Regions: 42 → 44, 413 → 427, 124 → 133 (the hard veto gave 67, 462, 163).
- **Correction (mine):** the first 60-image bundle build failed with a shape error. My hooks chained across jobs in a
  pool worker, the same bug as the earlier wiring check; the hooks now always wrap the module's original function.
  - The rerun smoke is identical to the first.
  - Rebuilding the 60 SAM-regions bundles with the fixed code reproduced all 60 byte for byte, so that verdict
    stands.
- **Train, 60 images** (configuration 3's snapshot → soft arm; paired image-bootstrap 95% CI on the Split change):

  | β | Split τ\* | ER_m τ\* | ER_i τ\* | Split τ 0.10 |
  |---|---|---|---|---|
  | 8.81 | 0.368 → 0.368 (−0.0005 [−0.012, +0.010]) | 0.553 → 0.563 | 0.184 → 0.173 | 0.674 → 0.668 |
  | 23.20 | 0.368 → 0.362 (−0.0065 [−0.019, +0.004]) | 0.553 → 0.551 | 0.184 → 0.173 | 0.674 → 0.669 |
  | **49.50 (selected)** | 0.368 → 0.359 (−0.0096 [−0.022, +0.003]) | 0.553 → 0.537 | 0.184 → 0.180 | 0.674 → 0.669 |

  - **At the selected β:** the 42 0.359 → 0.351 (−0.008), the 38 0.405 → 0.388 (−0.016). The same sign on both.
- **β selected by Split at τ\*:** 49.50.
- **Adoption rule (verbatim: "adopt only if Split at τ\* improves by ≥ 0.02 with material failure down ..."):
  fails.** Material failure is down (−0.016), but the Split gain is 0.0096, under 0.02. Not adopted; val is not run.
- **Reading (mine):**
  - The soft penalty keeps most of the hard veto's shadow safety: ER_i is flat to lower, against +0.103 under the
    veto.
  - But it gives back most of the material gain: −0.016 ER_m, against −0.077.
  - Split improves monotonically with β over the three values tried.
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/sam_eval_soft_b50_60.json `5be6295b636351a19d15a35f13e19187e6647e61dfc37559be1e27c5f5af4775`;
  - sam_eval_soft_b75_60.json `e9639b0009345455fc3418cc20306722daadb02f49e62cc799625a9a492e632f`;
  - sam_eval_soft_b90_60.json `a4970369e7534ea56f4ba093fe9d440c6ec09e213d0a601df5a7d904c58d4b4a`;
  - rows/soft_b50_60.json `47d78dce0abc7aee651a2cd68cb930c8925eda5744fea35eb729cd96e3a0160b`;
  - rows/soft_b75_60.json `017a4c8bc8b00a0552e1d4a7e5fb22af74fd8b632cd6aec65de111af1d6c1c52`;
  - rows/soft_b90_60.json `fda51bfab3e1ee18f1b7c0f986afe4f5da48e4ee3dc94e64e85f024dd0dc780a`;
  - edge_pipeline/outputs/sam_regions/beta.json `e783b0e53a3e4d0389321d5934ca225bab8112d04f471537c45bd766d0506990`;
  - soft_smoke.json `51725c1a37f7b8da45556f17691f1f717b9db32a1ee5cf63e2f3e7ba58b591a0`;
  - soft_train60.json `e7e3feb136b080801d57f7a7c7d321690158b0a7910c9fde669aa0a6231d3f66`.

## 2026-12-02: SAM soft penalty, finish: step A selects β 49.5 (gain 0.0096), NOT ADOPTED; step B not run (gain under 0.010); stop (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. β\* reads grader pairs on train only, to choose one scalar.

- **Registered** before any run (39398f4).
- **β95** = 76.21, the 95th percentile of |T| over the same 42,180 rows. The recomputed 50th, 75th and 90th
  percentiles reproduce exactly.
- **β\*** = 22.10 from step 1's boundary rows (156 material, 258 shadow; 23 / 14 had no unit crossing within 2 px).
  - At β\*: 58.3% of material rows and 7.8% of shadow rows are blocked (margin 0.506).
  - At 49.5: 66.0% and 24.4%.
  - Median β needed: material 6.75, shadow 120.1.
- **Train, 60 images** (configuration 3's snapshot → soft arm; paired 95% CI on the Split change):

  | β | Split τ\* | ER_m τ\* | ER_i τ\* | Split τ 0.10 | Full leaks τ\* |
  |---|---|---|---|---|---|
  | configuration 3 | 0.368 | 0.553 | 0.184 | 0.674 | 212 |
  | β\* 22.10 | 0.363 (−0.0059 [−0.018, +0.005]) | 0.552 | 0.173 | 0.669 | 205 |
  | **49.50 (selected)** | 0.359 (−0.0096 [−0.022, +0.003]) | 0.537 | 0.180 | 0.669 | 193 |
  | β95 76.21 | 0.370 (+0.0011 [−0.014, +0.017]) | 0.537 | 0.202 | 0.669 | 187 |

  - The 42 / the 38, Split τ\*: β\* 0.357 / 0.388; 49.5 0.351 / 0.388; β95 0.359 / 0.406.
- **Selection** among 49.5, β\* and β95 by Split at τ\*: **49.5**.
- **Adoption rule (verbatim):** fails. The gain is 0.0096 < 0.02, with ER_m down by 0.016.
- **Step B** ("only if step A's best Split improvement is between 0.010 and 0.020"): **not run**. The best is 0.0096,
  under 0.010.
- **Nothing passes: stopped and reported**, as registered. Val is not run.
- **Process note:** the β\* solve process hung on visaria_keval_018 for 30 minutes (CPU busy, GPU idle) after 55 of 60
  images. It was stopped by PID and the 5 remaining images were rerun.
  - visaria_keval_018 then solved in 164 s with relative gap 0.10, the poorest convergence in the arm. The other 4
    solved normally.
  - Every one of the 60 images was solved once, at the same cap and settings.
- **Reading (mine):**
  - Split improves with β up to about 49.5, then worsens: shadow failure rises from β95 on.
  - The soft penalty's best is a 0.0096 gain, and its CI includes 0.
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/sam_eval_soft_bstar_60.json `bc6286d535f79ac82447186cb9d28a344ea8f819de8023ca3413e662b9fe049d`;
  - sam_eval_soft_b95_60.json `d6121c68354cee7cb22cf36691a81d55228d9a71cb23d71225ca2fc2a7536784`;
  - rows/soft_bstar_60.json `c558f7b7ac51a828ed3235837775e027196d0d45e09c1f8078fd52be29867069`;
  - rows/soft_b95_60.json `b675bb72ec1c6a45ac2332f4fec2ce8e2c76e01b8bbce9b31c1899f11c138c08`;
  - edge_pipeline/outputs/sam_regions/betastar.json `dbed2896ee5f8725a35fea32995e2e62907ba41320257b0feaa0d5094d45b461`;
  - beta.json (with β95) `bb725ca0a2670ee1a225789d61ddb6184603ef18b15be492b85109020dde0048`; the first version is
    kept as beta_v1.json;
  - soft_stepA60.json `c6df4e12b476a5df6ed0a7887fe64266607a7bc3ab313105cb374d44d45408a1`.

## 2026-12-02: SAM arms, severity breakdown: the hard veto meets the proposal threshold on the primary measure (POST-HOC ANALYSIS; not an adoption; branch training)

**Header:** POST-HOC ANALYSIS of existing train solves. Adoption still requires a registered rule and val
confirmation.

- **Registered** before computing (40d8e2f). No new solve.
  - The five arms were regraded only to carry the grader's nR. Their pass/fail and bin outcomes are identical to the
    recorded rows (checked on configuration 3, the hard veto and soft 49.5).
- **Pairs:** 3,791 eligible material and shadow pairs at τ\* on the 60 train images (nI > 0).
- **Severity Split** (primary: fractions; improvement = configuration 3 − arm; paired image-bootstrap 95% CI):

  | Arm | Severity Split | Improvement | The 42 / the 38 | Secondary (absolute) | Full leaks |
  |---|---|---|---|---|---|
  | configuration 3 | 0.317 | – | – | – | 212 |
  | **SAM hard veto** | 0.293 | **+0.025 [+0.001, +0.046]** | +0.027 / +0.015 | −0.002 [−0.023, +0.017] | 135 |
  | soft β 22.1 | 0.312 | +0.005 [−0.002, +0.013] | +0.004 / +0.013 | +0.004 [−0.003, +0.012] | 205 |
  | soft β 49.5 | 0.303 | +0.014 [+0.006, +0.023] | +0.014 / +0.019 | +0.010 [+0.002, +0.018] | 193 |
  | soft β 76.2 | 0.304 | +0.014 [+0.003, +0.025] | +0.016 / +0.011 | +0.007 [−0.003, +0.017] | 187 |

  - **Means:** under the hard veto the material leak fraction falls 0.521 → 0.416 and the shadow residual fraction
    rises 0.114 → 0.169. Soft 49.5: 0.496 and 0.110.
- **Histograms** (10 bins of 0.1, 0 → 1; counts):
  - **Material leak fraction:**
    - configuration 3 [362, 142, 115, 78, 77, 65, 70, 56, 102, 472];
    - hard veto [424, 217, 141, 107, 79, 74, 66, 59, 82, 290];
    - soft 49.5 [365, 170, 112, 91, 92, 55, 66, 69, 92, 427].
  - **Shadow residual fraction:**
    - configuration 3 [1720, 226, 86, 47, 20, 24, 31, 27, 28, 43];
    - hard veto [1456, 252, 165, 69, 55, 42, 33, 53, 36, 91];
    - soft 49.5 [1715, 233, 103, 35, 28, 33, 22, 24, 13, 46].
  - The hard veto empties the top material bin (472 → 290) and fills the shadow tail.
- **Pairs that flip at τ\* against configuration 3** (median severity before → after):
  - **Hard veto:**
    - material fixed 203: 0.90 → 0.16, of which 33 were full leaks before;
    - material broken 84: 0.17 → 0.65;
    - shadow fixed 77: 0.26 → 0.08;
    - shadow broken 309: 0.04 → 0.39.
  - **Soft 49.5:** material fixed 103 (0.69 → 0.23), material broken 79 (0.17 → 0.64), shadow fixed 67 (0.32 →
    0.07), shadow broken 59 (0.05 → 0.22).
  - **Reading (mine):** the fixed material pairs were mostly heavy leaks (median 0.90 under the hard veto). The
    broken shadow pairs were clean before (median 0.04), and after are moderate (0.39), not marginal.
- **Proposal threshold (verbatim: "an arm qualifies if severity Split improves by ≥ 0.02 on train with the CI excluding
  zero, and with the same sign on the 42 and the 38"):**
  - **the SAM hard veto qualifies** on the primary measure: +0.025, CI lower bound +0.001, the same sign on both
    sets;
  - **no soft arm qualifies** (best +0.014).
  - **Caveats (mine):**
    - the CI's lower bound is close to zero;
    - the secondary (absolute) measure shows no gain for the hard veto;
    - the pass/fail Split, the registered adoption metric, was worse for it (+0.013).
  - This is a proposal for the owner to take to Yueren and Prof. Maxwell, not an adoption. Stopped as registered.
- **Outputs** (SHA-256; training/outputs/oracle_headroom/):
  - `severity.json` `70f996b0ecfeef6de7792224e2338fac29a4fdb0d68666422482465e33a3ecc5`;
  - rows/snapshot_60_sev.json `b9ae9a5daa57a6e485672b489d9ddd55294f932c93988d2912f69f17190d90b8`;
  - rows/sam_notb_60_sev.json `afd7a5138339cb02f1097dfd177b9bd05a9f5b9acc04a2b15f8f74da0158bfa8`;
  - rows/soft_bstar_60_sev.json `c6a951b22e750e2115e3be732a25c99b070163c29caba17f5351dcc48741a242`;
  - rows/soft_b90_60_sev.json `31fe520e8e2d654d9cc49a11735c21eaa866114fd531e4290bc918ad70e5c480`;
  - rows/soft_b95_60_sev.json `c4fb4a0e17a0b3f30f94a084973bf5df0b968948cb16289b93c68accfa252482`.

## 2026-12-02: Logit-gated SAM veto: t_J selected (Split gain 0.0125), NOT ADOPTED; severity secondary +0.026 (CONFIGURATION, NOT ORACLE; branch training)

**Header:** CONFIGURATION, NOT ORACLE. t was chosen from step 1's boundary set (grader pairs, train only).

- **Registered** before any run (d242c11).
  - **Correction (mine)** before any solve (37bb36c): my registered wiring gates had their two reference points
    swapped. Under the rule, t = −∞ is the hard veto, and t = +∞ lifts every boundary with a logit; there is no
    reference bundle for it. The owner's rule and the t values are unchanged.
- **Code fact:** the merger's soft term is length-weighted. T_row = ℓ_s × logit (regions_v5.py:185; ℓ_s from :166 and
  :176), and region edges sum T (regions.py:509, :531). The gate uses the length-independent mean logit.
- **t from step 1's boundaries** (179 material-fixing, 272 shadow-breaking; 61 / 21 without a logit, always vetoed):
  - t_J = −1.396 (vetoes 92.7% of material, 27.2% of shadow);
  - t_85 = −1.053 (86.0% / 23.5%).
- **Wiring (3 smoke images; corrected gates): passes.**
  - t = −∞ equals the hard-veto bundles byte for byte on all 3. Only region/\* and group_ids differ from
    configuration 3.
  - At t_J the gate lifts 138, 34 and 38 contraction attempts; regions 73 / 480 / 172.
  - The 60-image bundles at both t: only region/\* and group_ids differ.
- **Train, 60 images** (configuration 3's snapshot → arm; paired 95% CI on the Split change):

  | Arm | Split τ\* | ER_m τ\* | ER_i τ\* | Split τ 0.10 | Full leaks |
  |---|---|---|---|---|---|
  | configuration 3 | 0.368 | 0.553 | 0.184 | 0.674 | 212 |
  | **t_J −1.40 (selected)** | 0.356 (−0.0125 [−0.030, +0.004]) | 0.513 | 0.199 | 0.658 | 165 |
  | t_85 −1.05 | 0.359 (−0.0090 [−0.023, +0.005]) | 0.517 | 0.202 | 0.661 | 176 |

  - The 42 / the 38, Split τ\*: t_J 0.349 / 0.386 (−0.010 / −0.018); t_85 0.351 / 0.393.
- **Selection** by pass/fail Split at τ\*: **t_J**.
- **Adoption rule (verbatim):** fails. The gain is 0.0125 < 0.02, with ER_m down by 0.040. Not adopted; val is not run.
- **Secondary, outside the rule** (2e2ff99's severity definitions; improvement = configuration 3 − arm; paired CI):

  | Arm | Severity Split (relative) | The 42 / the 38 | Absolute | Material leak / shadow residual (mean) |
  |---|---|---|---|---|
  | configuration 3 | 0.317 | – | – | 0.521 / 0.114 |
  | t_J | 0.291, +0.026 [+0.010, +0.043] | +0.028 / +0.024 | +0.016 [+0.002, +0.029] | 0.459 / 0.123 |
  | t_85 | 0.294, +0.023 [+0.009, +0.037] | +0.026 / +0.020 | +0.014 [+0.002, +0.026] | 0.462 / 0.126 |

  - **Flips at τ\* against configuration 3, t_J** (median severity before → after):
    - material fixed 150: 0.86 → 0.16, 21 full leaks before;
    - material broken 89: 0.22 → 0.59;
    - shadow fixed 71: 0.31 → 0.09;
    - shadow broken 104: 0.04 → 0.37.
- **Reading (mine):**
  - The logit gate keeps most of the hard veto's material gain (ER_m −0.040, against −0.077) at a fraction of its
    shadow cost (ER_i +0.015, against +0.103).
  - It is the best SAM arm on pass/fail Split so far, but under the bar.
  - On the post-hoc severity measure, both t would meet the earlier proposal threshold (+0.026 and +0.023, CI above
    zero, the same sign on both sets). Unlike the hard veto, the absolute measure also improves.
  - That threshold is not this part's rule; reported for the owner.
- **Outputs** (SHA-256):
  - training/outputs/oracle_headroom/sam_eval_lg_tJ_60.json `9645ecb31fbdc4366e4a725274a8ddcc62df8ea836e080c9782417a4eca6bfed`;
  - sam_eval_lg_t85_60.json `ddded67ff7b9ddcaa869d82e79b9fce6fd2382636f8d6334d07c8d1db23f419b`;
  - rows/lg_tJ_60.json `bea139654d78109b5466b410f963fb6ee20bb7c0734d80b0ddc1d538bdb03a77`;
  - rows/lg_t85_60.json `de6ca194844c628e06f3b05c0e5c9cc569a9522cbd935622761fdff011eb75a0`;
  - severity_lg.json `1791e7e7af13437a47a2d04de3fa28c64589258572b93642eb6c45cc1229b07d`;
  - edge_pipeline/outputs/sam_regions/tgate.json `daf7c85c1597a79ebfd1a27fb9983cb94dcd1210bc8bcb7d57d53d4efe0339fb`;
  - lgveto_smoke.json `a957ed691987f9335492364890d3b8a9efb2bb5dd1556f55677a47362d6f3ba9`;
  - lgveto_train60.json `1940e196ef399b6843333f44267b328ef5393b265289e446db926fc42ec0ed95`.

## 2026-12-02: Severe material failures under the logit-gated veto (t_J): 46% have no SAM separation, 29% are separated but still leak, 16% are S1-internal, 10% gated through (ANALYSIS; branch training)

**Header:** ANALYSIS of existing train solves (grader pairs used to select and describe). No solve and no rebuild.

- **Registered** before computing (7b6e627).
  - **Disclosure:** the two severe counts below (611 and 707) were seen while checking the row files' fields,
    before registering.
- **Gates: all pass.**
  - The lg_tJ bundles' S1 units equal outputs/sam_regions/s1.
  - The merge-log replay reproduces group_ids on all 60 images.
  - Lifted contractions per image equal lgveto_train60.json's lifted_by_gate, and every one has a mean logit < t_J.
  - The Phase 8o feature manifest matches; every pair joins Phase 5's class.
  - The t_J regrade (for the endpoint ℓI medians) equals rows/lg_tJ_60.json on all 6,454 pairs (norm difference 0,
    no flag mismatch).
- **Population** (grader material pairs failing at τ\*, 60 train images; severe = min(nL / nI, 1) ≥ 0.5):
  - **t_J:** 790 failing, **611 severe** (77%); 165 of them full leaks.
  - **Configuration 3:** 851 failing, 707 severe (83%).
- **Survival reasons** (first match; share of severe; lightness-like share within):

  | Reason | All 60 | Lightness-like | The 42 (464) | The 38 (147) |
  |---|---|---|---|---|
  | S1-internal | 95 (15.5%) | 0.66 | 80 (17.2%), 0.68 | 15 (10.2%), 0.60 |
  | No SAM separation | 281 (46.0%) | 0.77 | 204 (44.0%), 0.79 | 77 (52.4%), 0.71 |
  | Gated through | 60 (9.8%) | 0.97 | 56 (12.1%), 0.96 | 4 (2.7%), 1.00 |
  | Separated but leaking | 174 (28.5%) | 0.68 | 123 (26.5%), 0.69 | 51 (34.7%), 0.65 |
  | Other | 1 (0.2%) | 1.00 | 1 | 0 |
  | All severe | 611 | 0.75 | 0.77 | 0.69 |

  - For comparison, the 179 non-severe failing pairs are 56% lightness-like.
  - **No SAM separation (281):**
    - 140 have an endpoint unit with no dominant object; 141 have the same dominant object at both ends.
    - A sub-0.1% mask would separate the endpoint pixels in only 21.
    - At pixel level, 122 have endpoint pixels in different objects and 116 have an endpoint pixel in no object.
      The 80% unit rule loses those.
    - 113 still share a final region; 168 are in different final regions.
  - **Gated through (60):**
    - concentrated: 31 are on baskar_akilan_047, and 16 images in all;
    - large steps: median nI 1.68, against 0.76–0.89 for the other reasons;
    - 29 of the 60 are full leaks;
    - the median mean logit of the joining contraction is −2.22 (t_J −1.40).
  - **Other (1):** baskar_akilan_068 t=1794268841080. Its endpoint units hold objects 1 and 2, but they were first
    joined by a contraction that was not lifted (mean logit −1.21). So both regions already carried the same object
    set from earlier lifts.
- **Context** (medians, all 60):

  | Reason | nI | Darker side ℓI | Depth step (share ≥ 0.1) | Cluttered / no crossing contour | Glossy-image share |
  |---|---|---|---|---|---|
  | S1-internal | 0.89 | 7.86 | 0.013 (9%) | 5 / 49 | 0.56 |
  | No SAM separation | 0.80 | 7.90 | 0.022 (10%) | 7 / 100 | 0.44 |
  | Gated through | 1.68 | 8.13 | 0.012 (8%) | 1 / 5 | 0.15 |
  | Separated but leaking | 0.76 | 7.99 | 0.023 (13%) | 3 / 51 | 0.33 |

  - Only 16 of 611 cross a cluttered contour (Phase 8o primary cut 0.118).
  - 206 (34%) have no crossing step contour (Phase 8g cid 0), including half the S1-internal ones.
  - No image of the 38 is in the glossy pool, so the glossy shares come from the 42 alone.
- **Concentration:** 56 of the 60 images hold a severe pair.
  - Top 5 hold 34.5%: baskar_akilan_047 59, acharya_mrudula_076 51, acharya_mrudula_048 43, taiwei_cui_088 30,
    acharya_mrudula_113 28.
  - Top 10 hold 51.9%. Two of the three smoke images are the top two.
- **Reading (mine):**
  - **The largest group is not a gate problem.** The SAM barrier never sees 46% of the severe leaks: their units
    straddle objects (no ≥ 80% object) or the two sides lie in one object. Lowering the mask floor reaches few (21).
  - **29% are separated by the final regions and still leak.** That is consistent with the earlier oracle finding
    (Parts C–E) that region separation alone does not fix most leaks.
  - **Gated through is small and narrow:** large, nearly all lightness-like steps, half on one image, with boundary
    logits well below t_J. A different t would mainly move baskar_akilan_047.
  - Depth (DA3) steps are small across every reason (about 90% under 0.1 in ln depth), so occlusion depth does not
    separate these pairs.
  - Clutter is not a driver. A third of the pairs have no step contour at the edge, so detection is missing there.
- **Contact sheets** (training/outputs/oracle_headroom/severe_lg/sheets/; 6 crops per reason, at most 2 per image;
  original | R | L; S1 grey, SAM cyan, final regions yellow, A red, B green):
  - s1_internal.png `86e62e4221b9180507c013c57e716084c9b7ba5f1b3aa6518b6c6aa0645ddb59`;
  - no_sam_separation.png `07b058b352671626f0346035c2cbe89738815644b1619f8929f5179e5255b260`;
  - gated_through.png `91362965e4c00b8df43e64f416c4bd48c339f59a6cacdbf3e1013666df504445`;
  - separated_but_leaking.png `8d34f79ed2ca9e75f41ede5bd18b2eea4d9c4642a603f1884321b840f3c16b79`;
  - other.png (1 crop) `45d47bb15c50c77b6e5538f67579ae4941cd18f698d72a2a67accd278ab06ea1`;
  - sheets.json `c9b763cce3025c1dd50af6f096b0672a1669640e2edd12fc11c7753c1814dd89`.
- **Outputs** (SHA-256):
  - edge_pipeline/outputs/sam_regions/severe_lg/pairs.json `5e38afe9b820763c0daaca64f525ea77eb973ef78c6db20ad5abfd58a19d487d`;
  - training/outputs/oracle_headroom/severe_lg/ctx.json `937491b7af3dbcf95ce972174e10c5f618236d1a30688899dd813d18657244ea`;
  - report.json `957d884c11363ab3fc74da2c7fc8ccdb8003696a4c4f4a3f44826450de529d9e`.
- Code: edge_pipeline/tools/severe_lg.py, training/tools/severe_lg_report.py.

## 2026-12-03: Part M rulings carried out: batch-mode timing, determinism, detector caches, canonical cache (branch training)

- **Scope:** METRICS.md "Part M rulings", items 2–4, on the 80 train and val images, at the frozen cap 20,000.
  Configuration 3 only. No test image was read.
- **Batch mode** (edge_pipeline/tools/e2e_batch.py and e2e_batch_worker.py, commit e77396e; link fix 612ad82):
  - one process per stage, in the stage's own environment; each model is loaded once and the solver compiled once;
    then a loop over the 80;
  - warm time per image = the call's time minus the solver's compile; start-up = the stage's wall time minus the sum
    of warm times.
- **Timing** (seconds; 4 CPU threads; work folder on /mnt/f):

  | Stage | Device | Warm median | Warm p90 | Start-up |
  |---|---|---|---|---|
  | ISD | GPU | 2.71 | 3.68 | 71.8 |
  | Step detector | CPU | 1.68 | 2.36 | 5.1 |
  | Candidates | CPU | 2.31 | 2.92 | 9.8 |
  | Probe | CPU | 3.06 | 4.44 | 4.3 |
  | Geometry (DA3 + GeoCalib, stage B) | GPU | 0.61 | 1.02 | 179.7 |
  | Export | CPU | 15.87 | 20.33 | 10.2 |
  | S1 units | CPU | 2.83 | 3.38 | 10.7 |
  | Regions-v1 bundle | CPU | 6.52 | 9.83 | 13.4 |
  | ρ (6a) | CPU | 3.32 | 4.61 | 7.9 |
  | Contour scores (6b) | CPU | 3.70 | 4.90 | 9.7 |
  | Configuration-3 bundle | CPU | 5.10 | 6.46 | 6.3 |
  | Solve, pass A | GPU | 18.49 | 25.43 | 189.5 |
  | Solve, pass B | GPU | 17.72 | 25.15 | 136.2 |

  - **Totals:** the stage medians add up to 66 s per image warm. Start-up adds up to about 520 s once per batch
    (with pass A's solve).
  - **The solve's warm time:**
    - iterations, median 13.7 s (13.8 in pass B), matching the iteration study's 13.9 s;
    - setup, 0.7 s;
    - the rest is the objective check and writing the .npz and the two float32 TIFFs.
    - 5 of 80 reach the gap stop in both passes, as in the study.
  - **The first image's solve** (acharya_mrudula_039) is the slowest: 90 s warm in A, 67 s in B. The compile timer
    misses part of the first-call warm-up, so the definition counts that part as warm. It moves the maximum, not the
    median or the p90.
- **Clean timing:**
  - a 20-s monitor logged CPU and GPU use (batch_cfg3_contention.log); phase7m_M.py contention (commits 617bf9c,
    1d9f284) flags any other process with ≥ 20% CPU, or on the GPU, inside a stage's window.
  - **The first pass was not clean:**
    - ISD, step detector, candidates and probe ran on 2026-12-01 with no monitor;
    - geometry overlapped another session's phase8s.py feat (prep-8r), and export its severe_lg.py classify
      --workers 8.
  - Those six stages were re-run on a quiet machine on 2026-12-02 (21:46–22:28). All twelve stages are now clean.
  - **The table is the clean set.** The first pass is kept in batch_timing_first_pass.json.
    - On the quiet machine ISD, the step detector and the candidates were slower than in the unmonitored first pass
      (ISD 2.71 against 1.47 s median).
    - So run-to-run spread on this machine is of that order, and contention does not explain it.
    - Geometry's first-pass p90 was 12.4 s under contention, against 1.0 s clean.
- **Batch against the per-image runner** (phase7m_M.py batchcmp; reported only):
  - every pre-solve stage is bitwise equal on all 80, apart from the step detector's meta and the export's JSON;
  - the step detector file differs only in meta runtime_s;
  - the export JSON differs only in its five input paths (the work-folder name);
  - the bundle arrays are equal on all 80, but its content_hash differs on all 80, through the export JSON's hash in
    its provenance.
  - **The solve:** x is bitwise equal to the iteration study's 20,000 snapshot on none. The max |Δ log R| is
    8.1e-4, within the 1e-3 tolerance on all 80.
- **Determinism** (ruling 3; phase7m_M.py determinism; A = batch_cfg3, B = batch_cfg3_B, the same bundles):
  - x is bitwise equal on none of the 80;
  - max |Δ log R| over all pixels and images: 7.7e-5 (median over images 1.6e-5);
  - pass/fail flips: none, at τ\* (train 5,550 eligible pairs, val 1,627) or at 0.10 (train 5,909, val 1,702), in any
    kind;
  - added to methods_optimum.md §8, with the cap change.
- **Detector caches** (ruling 4; phase7m_M.py detcache; the runner's raw step file against each set's saved cache):
  - 55 of 80 identical (draw54 38, glossy 12, glossy_confirm 5).
  - **25 differ in their key sets only; every shared array is equal.**
    - **heldout, 15:** the saved files carry an extra w_union. heldout/det/run.json records geom_dir, and
      candidates.py writes w_union only with --geom-dir (candidates.py:30, 311, 418). The runner does not pass it.
    - **dev, 10:** the saved files lack ambiguous, soft and w_illum. They are dated 2026-11-08, before the detector's
      first commit bed0b5a (2026-11-09), so an earlier detector version wrote them.
  - **Downstream:** the edge pipeline reads only illum from this file (edge_pipeline/edge_pipeline/adapters.py:89), and
    illum is equal on all 80. So the difference changes no bundle array, but it does change the bundle's content hash
    through the raw file's hash.
- **Canonical cache, from now on:** the runner's pre-solve outputs of the 80 (training/outputs/phase7m/M/e2e_cfg3/,
  folders isd, det, probe, geom, export, regions, bundle_v1, rho, cscores, bundle).
  - canonical_cache_manifest.txt: 3,600 files, each with its SHA-256;
  - its own SHA-256 is `f7a3d15c7eb76c8b6c2c2cb107b8dbacfb6a9d02431c58e3ab262aa7a1b42382`.
- **Incidents** (none changed a result):
  - **A branch in another session's worktree:** on 2026-12-01 I checked out a new branch (prep-7m-l2) in
    ../codebase-prep-8a while another session was on prep-8o there. Reverted at once: back to prep-8o, the branch
    deleted, no file changed (same commit). The L2 builds moved to their own worktree ../codebase-prep-l2
    (DECISIONS 2026-12-01, the build-location amendment).
  - **A misplaced batch root:** a relative --root resolved under edge_pipeline/ (run.sh changes directory). Killed;
    only the stray edge_pipeline/training/ folder was deleted. The driver now refuses relative roots (f5298f8).
  - **Two session exits** ended the batch run. Finished stages were kept in batch_timing.json, and the run resumed
    stage by stage.
  - The second resume failed on a dangling working_default_regions_v1 link left by an interrupted run. Fixed in
    e2e_optimum.redirect (612ad82).
  - **Monitors that did not stop:** they matched their own command line, so they kept logging after the runs ended.
    Stopped by hand; the analysis uses only each stage's window.
  - **A lost write:** batch_cfg3/taiwei_cui_075/probe/taiwei_cui_075_step.npz, written by the re-time, had 144 bytes
    zeroed at offset 13,633,905 (a CRC failure in member ori_8). Every other byte matched the runner's copy.
    - Regenerated alone: the new file is identical to the runner's (`0e060fc03128cd21116e263c30284f53015d202ae4a93aa6cf3dc143ad03e611`).
    - Its 80-image timing records were kept. The corrupt copy is in M/_keep_probe_timing/.
    - The re-timed export read the file at 22:20 and recorded the good file's hash (export JSON inputs.step_probe
      `0e060fc0…`). So the content it saw was intact, and the zeros reached the disk later. The later stages had read
      the first-pass file, so nothing else was affected.
    - A zip check of every .npz in batch_cfg3 and e2e_cfg3 found no other bad file.
- **Outputs** (training/outputs/phase7m/M/, SHA-256):
  - batch_cfg3/batch_timing.json `245f39f82a182fcfb71beed9d18e52fc69ea5005c13cd0ff2fceaf8884379090`;
  - batch_cfg3_B/batch_timing.json `e1f2c3887622c179b240eed1b772f1b0e44d1f99b9bb3973ee4415279a4c6a55`;
  - batch_timing_first_pass.json `e26660af1e715c1d776940433789301cedc372af77b2e421b2f482b356a47689`;
  - batch_contention.json `0f230c762a09f406da33d3f2f23d63302ae3d7919a0f30ddc1940552e5b1e2a1`;
  - batchcmp_cfg3.json `3dd9f74fdfcbef932f622de2214a1900563c201ed5d02d151cf27e551bdeafcb`;
  - determinism_cfg3.json `d5b1c6181d95cf1ab6ce976b0b188f0854df13a7c9f91bee5583c8e216fd5862`;
  - detcache.json `c84e13bad4b37af2672e4008ee26efd6d3831eca9a64a17c370b2e551e88e3ae`;
  - canonical_cache_manifest.txt `f7a3d15c7eb76c8b6c2c2cb107b8dbacfb6a9d02431c58e3ab262aa7a1b42382`.
- **Next:** Part L2 as registered, at cap 20,000.

## 2026-12-03: Phase 7m Part L2: nothing selected; configuration 3 stays (seven stage-1 configurations; stage 2 not triggered) (CONFIGURATION, NOT ORACLE; branch training)

- **Registered:** METRICS.md "Phase 7m, Part L2", "Part L2 at the frozen cap", "Part L2, addendum 1 / 2". Train and val
  only; the test split was not read.
- **Base:** configuration 3's 20k snapshot (training/outputs/phase7m/M/iters_cfg3/cap_20000), not re-solved.
- **Every new configuration** was solved on all 80 at cap 20,000: an_bg, λ_m 1, q 0.95, s 0.25, tolerance 1e-3.
- **Inputs and gates:**
  - **The floor / strip inputs** (edge_pipeline/tools/phase7m_l2_inputs.py):
    - the gate passes on all 80: at f 0.05 and b 2, the recomputed w and mask/band equal the stored ones bitwise;
    - inputs/gate.json `62b3f87de7671ef9c06bb916ab7adca3d4625524ac1c12ae44c9470ad64cbe42`.
  - **The prep bundles** O, S, G and R, plus a control: ../codebase-prep-l2, branch prep-7m-l2 (from prep-8r 0f55e27),
    tool commit d79961a, run 1 and run 2 in independent pools.
    - **Control:** equal to configuration 3 on all 80 (recorded digest 8661086b…).
    - **Every configuration:** all 80 read back, the env hash is the lock, determinism holds (run 1 = run 2), and only
      the registered arrays differ (none unexpected).
    - **What changed:**

      | Configuration | w changed on | Regions changed on |
      |---|---|---|
      | O, occlusion evidence | 69 | 67 |
      | S, the 8j score | 0 | 80 |
      | G, short-contour gating | 80 | 80 |
      | R, glossy release | the 17 glossy only | 12 |

    - On R's 63 non-glossy images only graph/meta changed, as amended (4504fed).
    - bundles.json `12a3d3e460e7b51d1f8173db18415d62e321707f555329a4c4e89dcef9a8854b`.
  - **The first build attempt hung:** its forked pool workers deadlocked before writing any bundle. The tool now uses
    spawned, single-threaded workers, as phase8b_regions.pool does (d79961a). Nothing had been written, so nothing was
    discarded.
- **taiwei_cui_084 for configuration 3** (check084_groups.py material --config cfg3), by how the material term
  treats each pair's ends. The 97 shadow pairs:
  - dark end excluded: 50 pairs, 47 failures at τ\*, 0.96 of the step left in R;
  - own anchored region: 14 pairs, 6 failures, 0.09;
  - lit end's region, included: 33 pairs, 2 failures, 0.04.
  - material_cfg3.json `b4b6c1bcec8b7bb153211511495c0ab979e6dd71de41fa900346b32fe145a5ee`.
- **Split at τ\*** (lower is better):

  | Configuration | Train | Val | Val without 084 | Paired val diff vs base [95% CI] | Same, without 084 |
  |---|---|---|---|---|---|
  | base (configuration 3) | 0.368 | 0.353 | 0.343 | | |
  | f0.02_b2 | 0.376 | 0.359 | 0.351 | +0.0062 [+0.0001, +0.0150] | +0.0076 [+0.0006, +0.0169] |
  | f0.05_b1 | 0.381 | 0.372 | 0.354 | +0.0192 [+0.0044, +0.0337] | +0.0104 [+0.0018, +0.0175] |
  | f0.02_b1 | 0.382 | 0.379 | 0.365 | +0.0263 [+0.0108, +0.0382] | +0.0213 [+0.0068, +0.0333] |
  | O, occlusion evidence | 0.366 | 0.360 | 0.349 | +0.0072 [−0.0031, +0.0176] | +0.0055 [−0.0049, +0.0183] |
  | S, the 8j score | 0.366 | 0.351 | 0.335 | −0.0020 [−0.0186, +0.0126] | −0.0088 [−0.0224, +0.0042] |
  | G, short-contour gating | 0.368 | 0.374 | 0.373 | +0.0216 [+0.0015, +0.0463] | +0.0296 [+0.0081, +0.0514] |
  | R, glossy release | 0.367 | 0.353 | 0.343 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

- **Selection** (the registered rule):
  - the pick (lowest train Split at τ\*) is S, at 0.0020 below the base, against the required 0.01;
  - its paired val CI includes 0, on all 20 and without 084;
  - so nothing is selected, and configuration 3 stays.
  - **Stage 2** (λ_m 0.5 and 2) was not run: no configuration lowers train Split by 0.01.
- **What each one did** (from the report's ER columns):
  - **Lower floor / half strip:** worse everywhere. The half strip (b 1) raises material failures, train ER_m τ\*
    0.553 → 0.592–0.596, more than it lowers shadow failures (0.184 → 0.169–0.170).
  - **O:** a wash on train (−0.002); val +0.007, mainly from the non-glossy images (0.369 → 0.383).
  - **S:** small gains on train, val, val without 084, non-glossy train, and glossy val. The largest is on glossy
    val (0.305 → 0.284), where ER_i and ER_m are both lower at 0.10. S is worse on glossy train (0.364 → 0.367)
    and on non-glossy val (0.369 → 0.374). The CI resolves none of these.
  - **G** trades shadow for material failures: train ER_i τ\* 0.184 → 0.218, ER_m 0.553 → 0.519; on val the
    shadow cost dominates (+0.022).
  - **R:** acts on the 17 glossy images only. Train glossy 0.364 → 0.361; train non-glossy is unchanged.
    - On the 4 glossy val images the solution changes (max |Δx| 1.9–13.3), but no val pair's pass/fail changes at τ\*
      or 0.10, hence the zero difference.
    - The median material step in L moves 0.232 → 0.230.
- **Glossy against non-glossy:** train has 13 glossy and 47 non-glossy images, val 4 and 16; all values are in
  report.md. On glossy val (4 images) S is the best, at 0.284 against the base's 0.305; there the CIs are about 0.3
  wide.
- **taiwei_cui_084's four pair groups:** failures at τ\* / pairs, and the median share of the step left in R:

  | Configuration | Upper rail line | Lower rail band | Wall cast shadow | Steps |
  |---|---|---|---|---|
  | base | 48 / 51, 0.97 | 6 / 33, 0.04 | 1 / 6, 0.09 | 0 / 7, −0.02 |
  | f0.05_b1 | 44 / 51, 0.66 | 9 / 33, 0.04 | 2 / 6, 0.08 | 0 / 7, −0.03 |
  | f0.02_b1 | 44 / 51, 0.72 | 9 / 33, 0.04 | 2 / 6, 0.09 | 0 / 7, −0.03 |
  | f0.02_b2 | 48 / 51, 0.97 | 7 / 33, 0.04 | 1 / 6, 0.09 | 0 / 7, −0.03 |
  | O | 48 / 51, 0.97 | 10 / 33, 0.05 | 2 / 6, 0.06 | 0 / 7, −0.02 |
  | S | 50 / 51, 0.98 | 6 / 33, 0.05 | 6 / 6, −0.16 | 0 / 7, −0.02 |
  | G | 48 / 51, 0.97 | 6 / 33, 0.04 | 1 / 6, 0.10 | 0 / 7, 0.00 |
  | R | 48 / 51, 0.97 | 6 / 33, 0.04 | 1 / 6, 0.09 | 0 / 7, −0.02 |

  - **Only the half strip moves the upper rail line:** 48 → 44 failures; the share left in R falls 0.97 → 0.66–0.72.
    That is consistent with the excluded dark end being the cause (Part L follow-up), but it is not enough to pass.
  - **S fails all 6 wall cast-shadow pairs** (base 1), over-correcting them (−0.16 left in R). So its val gain
    without 084 (−0.009) is larger than with it (−0.002).
- **Convergence** (gap stop reached, of 80): f0.02_b2 3, f0.05_b1 5, f0.02_b1 3, O 6, S 3, G 9, R 5. The base's
  snapshot has 5.
- **Code:**
  - training/tools/phase7m_L2.py (f5298f8; the 084 groups from the val grade's rows, b88f740);
  - edge_pipeline/tools/phase7m_l2_inputs.py (f5298f8);
  - ../codebase-prep-l2 edge_pipeline/tools/phase7m_l2_bundles.py (d79961a).
- **Outputs** (training/outputs/phase7m/L2/, SHA-256):
  - report.md `802a14efc88c55d177ed378250ac44b74ebc0e2a445ea610c60626632b4f7616`;
  - select.json `02574935befc7f471653b09e5898e794e77d0e60d98c777149672a5299bf814d`;
  - grades/base.json `55c1461537451b2622e5f3e6e13f11f645632fc60a5fd129800bfda7d07d4a7a`;
  - grades/f0.02_b2.json `9477b7eec3dd4a263c3e3deda76c9d3be70a9b650602d9e91396d2a082089e69`;
  - grades/f0.05_b1.json `051807100bf224df7244f0847e37a7d5eacb2f6ec6666560d789165251e42aa3`;
  - grades/f0.02_b1.json `5a9f25445bd9e440a90ac593709b2628a71d298669b7159c4f50a3c020c01daf`;
  - grades/l2_O_occlusion.json `b9b8251377aaf46217aaad7313c5dba0479ff5c67b6ad21d4b99aa4861178fb4`;
  - grades/l2_S_score8j.json `514b2e0feaf7443a4df78bc7544a7353471645caba7f7eb893e6b73f347c4758`;
  - grades/l2_G_minlen16.json `204d2bf9377ca4f5eaba2c03e2e7cff321661b8be08f7bc5cbe59aadbf9fe0a4`;
  - grades/l2_R_glossy.json `09a49c1a7b3034d18ba5e9947346dd7a3b07289cdae04cb232d00d41845f25a6`.
- **The frozen method is unchanged:** configuration 3 at cap 20,000.
- **Next:** owner's call. Parts E and F continue; the test split stays untouched.

## 2026-12-11: Continuous base edge detector, Phase 1: base swap only, material side unchanged (owner, after Prof. Maxwell; REGISTRATION, before any image or labelled computation; branch cbase-p1)

- **Decision (owner):** the illumination side's base becomes a Sobel-like continuous measure with soft measures
  instead of hard thresholds.
  - The base is the step detector's per-σ Sobel magnitude mag/k (edges/canny_edges.py:231 → edges/step_edges.py:145),
    with k replaced by the measured peak of an ideal unit log step.
  - Dropped from the step path: NMS, hysteresis, the ln 1.4 step test and the fine-to-coarse exclusion.
- **Phase 1 swaps the base only.** The material detector (H29), H35-SB and the 2 px gate G stay exactly as frozen. The
  edge-ness becomes R_i = s_E·(1 − G), with s_E a logistic of a continuous map E. It replaces the edge-ness built
  from the hard illum mask (candidates_v2.w_illum, :51-57). The transfer T, the 0.05 floor, γ and the min with
  geometry are unchanged.
- **Frozen default untouched:** h29_h35sb, its code, its params and its caches are not modified; the comparison
  weight is produced by the frozen exporter into Phase 1's own outputs folder.
- **Definitions** (maps, τ, logistic, weight, step-4 measures and the parity gates): edge_pipeline/docs/METRICS.md,
  "Continuous base edge detector, Phase 1".
- **Worktree:** ../codebase-cbase, branch cbase-p1 from training 09a94d3. Read-only inputs are symlinks into the main
  checkout (the same 81 targets as ../codebase-prep-l2, edge_pipeline/outputs excluded).
- **Stop after step 4** (three images: taiwei_cui_084, 070, 075) and report. No pair metric, no adoption.

## 2026-12-11: Continuous base edge detector, Phase 1, steps 1–4: τ = 0.152; sobel_fine is the only map with a low background floor; all three variants give s ≈ 1 at the seams and at the thin-shadow failures (FEW-IMAGE CHECK, NOT AN ADOPTION; branch cbase-p1)

- **Step 1, exact k** (peak of the Sobel magnitude on an ideal unit log step, discrete skimage Gaussian):
  - σ 2: k 1.50204 (asymptotic 1.59577 was +6.24 % high);
  - σ 4: 0.78564 (+1.56 %); σ 8: 0.39741 (+0.39 %); σ 16: 0.19929 (+0.09 %).
  - A step of height 0.5 reads 0.500000 at every σ. The 45° step reads 1.0009 (σ 2) and 1.0001 (σ ≥ 4).
  - The continuous-Φ formula gives 1.48832 at σ 2: edges/README.md's "7.2 %" is against that formula; against the
    kernel actually used, the error is 6.2 %.
- **Gates:**
  - (1) the exporter's illum equals the frozen runner's illum (3/3);
  - (2) the Phase 1 code path, fed the frozen R_i, reproduces the exporter's w_union bit for bit (max |Δ| 0, 3/3);
  - the frozen runner's manifest check passed; `git diff` is empty under illumination_edge/frozen/; the runner's
    outputs equal outputs/study1/_frozen_runner bit for bit.
  - No valid pixel has an exactly zero σ = 2 gradient, so n is a unit vector at every valid pixel.
- **τ** = 0.15206 (pooled p90 of sobel_fine on 889,253 background pixels; per image 0.158 / 0.156 / 0.128 for
  084 / 070 / 075).
- **Noise floor on the background pixels, pooled median / p90 (log units):**
  - sobel_fine 0.050 / 0.152;
  - sobel_max 0.158 / 0.324;
  - dc 0.235 / 0.755 (075: 0.331 / 1.501);
  - step_soft 0.074 / 0.285 (075: 0.104 / 0.492).
  - Background share with s > 0.5: sobel_fine 1.7–2.0 %; sobel_max 8.7–22.0 %; step_soft 6.6–20.3 % (highest in 075).
  - **Reading:** dc, maximised over d up to 48 px along a noise-driven n, picks up texture and large-scale shading
    away from any edge, and tanh(sobel_fine/τ) does not suppress it enough (τ sits at the floor's p90).
- **Transition width (FWHM of 1 − w, px; peak 0.95 at every site for every weight):**

  | Site | Image, pair | A → B (x, y) | Rise v1 / v2 | Frozen | sobel_fine | sobel_max | step_soft |
  |---|---|---|---|---|---|---|---|
  | sharp 1 | 075 t=1794166005052 | (198, 591) → (223, 562) | 5.6 / 3.75 | 7.25 | 10.25 | ≥ 68.25 | 13.5 |
  | sharp 2 | 075 t=1794166026794 | (10, 549) → (31, 519) | 5.1 / 4.0 | 8.0 | 9.75 | ≥ 66.75 | 15.5 |
  | soft 1 | 070 t=1794165624689 | (176, 358) → (177, 432) | 35.6 / 22.75 | 13.25 | 18.5 | 74.5 | 42.5 |
  | soft 2 | 084 t=1794169391558 | (108, 678) → (122, 709) | 18.7 / 11.5 | 7.0 | 14.75 | ≥ 64.25 | 27.0 |
  | soft 3 | 084 t=1794169400765 | (364, 527) → (383, 557) | 17.7 / 11.5 | 6.75 | 16.25 | ≥ 65.75 | 27.0 |
  | soft 4 | 070 t=1794165616551 | (430, 376) → (430, 421) | 15.1 / 12.0 | 7.25 | 15.75 | 72.5 | 28.25 |
  | soft 5 | 075 t=1794166430035 | (980, 465) → (965, 476) | 8.7 / 8.25 | 9.0 | 9.0 | ≥ 48.75 | ≥ 32.0 |

  - **Sharp class:** under the registered rise (v1), 0 of 27 geometry-free i pairs qualified, even at ≤ 4 px.
    Amendment 1 (METRICS.md; level-crossing rise v2, registered before any sharp width was computed) let 3 qualify
    at ≤ 4 px (fallback); all 3 are in 075, so the per-image cap of 2 leaves **2 sharp sites (fewer than the 3–5
    asked)**. The sharpest geometry-free shadow in the three images has a 10–90 % rise of 3.75 px.
  - **Reading:** sobel_fine's width follows the edge's own blur (about 10 px sharp, 15–18 px soft) and is 1.3–2.5×
    the frozen band. step_soft is about 2× wider than sobel_fine. sobel_max's σ = 16 halo makes it 50–75 px wide.
- **Peak s on the named pairs (max over the A–B segment; R_i = s·(1 − G)):**

  | Pair | Gate on segment | Frozen R_i | s / R_i sobel_fine | sobel_max | step_soft |
  |---|---|---|---|---|---|
  | 075 m t=1794171590032 (seam) | yes | 1.00 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
  | 075 m t=1794171588342 (seam) | yes | 1.00 | 1.000 / 1.000 | 1.000 / 1.000 | 0.996 / 0.996 |
  | 075 m t=1794166135247 (seam) | yes | 1.00 | 1.000 / 1.000 | 1.000 / 1.000 | 0.999 / 0.999 |
  | 070 i t=1794176887209 (thin shadow) | no | 1.00 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
  | 075 i t=1794166338440 (thin shadow) | yes | 0.73 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
  | 075 i t=1794166046021 (thin shadow) | no | 0.43 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

  - Peak E on the seams: sobel_fine 0.75–1.47, step_soft 0.58–0.70. All are far above E0 = 0.30, so the logistic
    saturates. The gate touches every seam segment but leaves ungated seam pixels at s ≈ 1.
  - The frozen default already relaxes all three seams fully (R_i 1.00), and fully relaxes the 070 thin-shadow pair.
    The continuous base raises the two 075 thin-shadow pairs from 0.73 and 0.43 to 1.00.
  - **Reading:** at these six pairs the base swap changes nothing on the material side (seams stay relaxed) and closes
    the partial relaxation of the two 075 thin shadows. Peak s alone cannot separate seams from shadows: both are
    strong log-luma steps.
- **Code** (uncommitted on branch cbase-p1 at the time of this entry): edges/continuous_base.py,
  illumination_edge/cbase_p1.py, illumination_edge/cbase_p1_frozen.py.
- **Outputs** (illumination_edge/outputs/cbase_p1/, not in git, SHA-256):
  - results.json `000b208fddcfcfa7f326957fb5f8be72cb49efa1c2826b0c86da0b8bc524dfa3`;
  - panels/taiwei_cui_070.png `bce76debd012d4e29be68c222456d11dacd1042c4144175e4c062b0a48e49282`;
  - panels/taiwei_cui_075.png `82fead9d58c99758bb5f357e82fde62a11c0adbea453f14fdaa9b557ed7aace2`;
  - panels/taiwei_cui_084.png `7d87740b5741ecfd3c3834fb27c9ca9f2321c220cb12064aaeae1a4e39a16708`;
  - maps/taiwei_cui_070.npz `e88b3e48bab5531f8fa1dcfca82acdc0dc5404c888b0d7d2b0d2e23d0adc0527`;
  - maps/taiwei_cui_075.npz `5e2f5f6a4aa8511c8da864963ac744be6a5cbd7c99fa5d31d130fe56146a8e85`;
  - maps/taiwei_cui_084.npz `96fc1d1145b452754593cf8d3bc16fa363d0a727e3797381fc069377c156a7f4`;
  - frozen/gate1.json `e68e8bd1d488d017229f084e71bd8021547744267bfae3d7e82e4453be5858bf`.
- **Stopped after step 4.** The frozen default and its caches are unchanged. Next: owner's call.

## 2026-12-11: Continuous base Phase 1, steps 5–6: sobel_fine only; decision rule registered (owner; REGISTRATION, before computing; branch cbase-p1)

- **Owner rulings:**
  - Both flagged step-4 choices are correct: sharp sites are sharp shadow edges from labelled i pairs with geometry
    inactive; the gate and the background use the material edges after the release rule.
  - Phase 1 continues with **sobel_fine** as the base. step_soft and sobel_max are dropped; no further work on dc.
    The logistic stays at midpoint 0.30, width 0.05 in this phase.
- **Step 5:** soft-shadow height at the 7 step-4 sites, plus a label-free synthetic sweep of blurred steps.
- **Step 6 (with the owner's amendment):**
  - Read-out for both detectors: the min illumination weight (after the material gate, before the union with
    geometry) along each pair's segment. The frozen default is read through its continuous w_illum, never its mask.
  - i pairs give recall, m pairs give harm (geometry-covered m pairs count as harm, as registered), b pairs are
    reported separately. Relaxed area = fraction of valid pixels with illumination weight < 0.5.
- **Decision rule (registered before computing):** adopt sobel_fine if, in both the 42 and the 38, i-pair recall at
  weight < 0.5 rises and m-pair harm at weight < 0.5 rises by ≤ 2 points. Point estimates decide. The outcome is
  reported either way.
- **Definitions:** edge_pipeline/docs/METRICS.md, "Phase 1, steps 5–6".

## 2026-12-11: Continuous base Phase 1, steps 5–6: sobel_fine NOT ADOPTED (recall does not rise, harm +15 / +12 points in the 42 / the 38); soft shadows are under-relaxed beyond a ~16 px rise (DEVELOPMENT DATA, REGISTERED RULE; branch cbase-p1)

- **Gates:**
  - frozen runner and exporter on the 80: gate 1 (exporter illum = runner illum) 80 / 80;
  - runner illum and material equal an existing frozen run on 48 / 48 images that have one;
  - the step-4 annotation files equal annotations-v1.1 for 084, 070 and 075.
- **Decision (registered rule, point estimates): NOT ADOPTED.**

  | Scope | Recall (i, m_I < 0.5): frozen → sobel_fine | Harm (m, m_C < 0.5): frozen → sobel_fine | Rule |
  |---|---|---|---|
  | the 42 | 0.950 → 0.946 (−0.4 pt) | 0.702 → 0.850 (+14.8 pt) | fails both |
  | the 38 | 0.969 → 0.914 (−5.5 pt) | 0.794 → 0.916 (+12.2 pt) | fails both |

  - Paired image-bootstrap 95 % CIs of the difference (information only):
    - recall: 42 [−0.035, +0.021], 38 [−0.113, −0.011];
    - harm: 42 [+0.104, +0.199], 38 [+0.084, +0.166].
- **Pair tables (unweighted; i / b read m_I, m harm reads m_C):**

  | Scope (images) | Detector | i mean m_I | i < .75 / .5 / .25 | b < .5 | m harm < .75 / .5 / .25 | m mean m_C | m_I-only harm < .5 | relaxed area pooled / median |
  |---|---|---|---|---|---|---|---|---|
  | all 80 | frozen | 0.091 | 0.961 / 0.956 / 0.950 | 0.960 | 0.752 / 0.724 / 0.682 | 0.319 | 0.578 | 0.156 / 0.144 |
  | all 80 | sobel_fine | 0.113 | 0.958 / 0.936 / 0.907 | 0.985 | 0.913 / 0.866 / 0.803 | 0.185 | 0.799 | 0.189 / 0.174 |
  | the 42 | frozen | 0.098 | 0.955 / 0.950 / 0.942 | 0.936 | 0.727 / 0.702 / 0.655 | 0.342 | 0.561 | 0.170 / 0.167 |
  | the 42 | sobel_fine | 0.102 | 0.966 / 0.946 / 0.922 | 0.985 | 0.901 / 0.850 / 0.782 | 0.201 | 0.779 | 0.195 / 0.192 |
  | the 38 | frozen | 0.078 | 0.972 / 0.969 / 0.967 | 0.995 | 0.833 / 0.794 / 0.765 | 0.245 | 0.635 | 0.141 / 0.123 |
  | the 38 | sobel_fine | 0.136 | 0.941 / 0.914 / 0.879 | 0.986 | 0.952 / 0.916 / 0.870 | 0.137 | 0.865 | 0.181 / 0.156 |
  | val (20) | frozen | 0.079 | 0.975 / 0.972 / 0.963 | 0.986 | 0.781 / 0.754 / 0.719 | 0.289 | 0.595 | 0.157 / 0.141 |
  | val (20) | sobel_fine | 0.132 | 0.959 / 0.915 / 0.860 | 0.966 | 0.919 / 0.879 / 0.831 | 0.173 | 0.810 | 0.177 / 0.153 |
  | val − 084 (19) | frozen | 0.075 | 0.981 / 0.976 / 0.966 | 0.993 | 0.740 / 0.710 / 0.672 | 0.328 | 0.588 | 0.159 / 0.143 |
  | val − 084 (19) | sobel_fine | 0.143 | 0.955 / 0.904 / 0.839 | 0.965 | 0.903 / 0.856 / 0.799 | 0.193 | 0.820 | 0.179 / 0.170 |

  - Pair counts on the 80: i 2839, b 545, m 2607. The train scope (60) is in results.json.
- **Where recall moves (i pairs, all 80, share with m_I < 0.5, by rise v2 on the A–B segment):**
  - ≤ 4 px (758 pairs): 0.966 → 0.992;
  - 4–8 px (887): 0.953 → 0.983;
  - 8–16 px (686): 0.965 → 0.969;
  - > 16 px (508): **0.937 → 0.722**.
  - Every i pair had Δ ≥ ln 1.1 (no "not measured" bin).
- **Step 5 (soft-shadow height):**
  - At the 7 step-4 sites, sobel_fine relaxes fully: peak s ≥ 0.9998 and min w 0.050 everywhere.
    - Peak E is 0.72 at the two softest sites (rise v2 22.75 and 11.5 px) and 0.92–2.05 elsewhere.
    - Relaxed length along the profile: sobel_fine 14.5–33 px, frozen 6.75–24.75 px.
    - These are strong shadows (Δ 0.79–2.33 log units), so they do not test the question.
  - **Synthetic blurred steps** (peak s, sobel_fine): s ≥ 0.5 needs about
    - h ≥ 0.31 at a 2 px rise; h ≈ 0.45 at 4 px; h ≈ 0.55 at 8 px; h ≈ 0.75 at 12 px; h ≈ 0.95 at 16 px;
    - h ≈ 1.4 at 24 px; h ≈ 1.8 at 32 px; above 2.0 at 48 px.
    - That is about h / rise ≥ 0.06 log units per px once the rise exceeds ~8 px.
  - **Answer:** yes, soft shadows are under-relaxed by sobel_fine. A blur wider than ~16 px pushes the σ = 2 gradient
    below the logistic's midpoint unless the step is very large. On the 80 this costs 21 points of recall on the 508
    i pairs with a rise above 16 px, while sharp shadows gain 3 points.
- **Reading:**
  - Harm rises because sobel_fine relaxes every log-luma edge that is not within 2 px of a detected material edge.
    m_I-only harm rises 0.578 → 0.799 on the 80. The frozen default's step test and hysteresis removed much of
    that. Relaxed area grows 2.5–4 points per scope.
  - The segment-min read-out is lenient for recall (frozen 0.95–0.97) and strict for harm (frozen 0.70–0.79 before
    any change).
- **Code:** illumination_edge/cbase_p1_step6_frozen.py, illumination_edge/cbase_p1_step56.py.
- **Outputs** (illumination_edge/outputs/cbase_p1/, not in git, SHA-256):
  - step56/results.json `116931db08a53f7ab8d90e04281d1a40f898cbf82e4ff5f8b1852641d9869211`;
  - step56/pairs.jsonl `c943a39bb0452baf93e5f2384dd00e15f5eb011a20096cc20e02de511a12e136`;
  - step6/frozen_gates.json `ee78e89053ed14b36099c33365eb6b5bf758423bf5c9edbdcb938727da2372bd`.
- **Stopped after step 6.** The frozen default is unchanged. Next: owner's call.

## 2026-12-11: Continuous base Phase 1b: soft step detector (owner; REGISTRATION, before any labelled computation; branch cbase-p1)

- **sobel_fine stays not adopted;** its Phase 1 verdict stands.
- **Phase 1b:** keep the frozen step detector's evidence and replace each hard decision with a soft one.
  - Per σ: a logistic on mag_σ/k_σ (midpoint 0.30) stands in for the hysteresis band.
  - A logistic on the scale's own two-sided contrast (midpoint ln 1.4) stands in for the step test.
  - A disk max filter of radius 2σ over the finer scales gives a soft fine-to-coarse exclusion.
  - Variant s_soft_r adds a ramp check (contrast at ±2d against ±d) in place of NMS.
- **Weight:** as Phase 1. The base map × (1 − the frozen hard material gate), then the default transfer, floor and γ;
  the union with geometry is unchanged.
- **Steps:**
  - (5) raw-step sanity share;
  - (6) few-image check, with a drop rule at 2× the frozen default's relaxed area;
  - (7) pair metrics on the 80 with the registered edge-zone read-out (|s(4)| weights, Z(q)) on each arm's continuous
    illumination weight, sweeping a joint midpoint shift Δ ∈ {−0.10, −0.05, 0, +0.05, +0.10}.
- **Decision rule:** adopt a soft variant if at some Δ its i recall (θ 0.5) is ≥ the frozen default's and its m harm with
  geometry (θ 0.5) is ≤ frozen + 2 points, in both the 42 and the 38; that Δ becomes its default. If both qualify,
  prefer the lower relaxed area.
  - Filled in and flagged: weighted rates decide (the registered primary); among several qualifying Δ, the lowest
    pooled relaxed area on the 80 wins.
- **Definitions:** edge_pipeline/docs/METRICS.md, "Continuous base, Phase 1b".
- **Stop after step 7.**

## 2026-12-11: Continuous base Phase 1b results: NEITHER SOFT VARIANT ADOPTED (no Δ passes in both the 42 and the 38); s_soft recovers soft-shadow recall but trades recall against harm no better than the frozen default (DEVELOPMENT DATA, REGISTERED RULE; branch cbase-p1)

- **Gates:**
  - the exact disk max filter equals `ndi.maximum_filter(footprint=disk)` for r = 4, 8, 16, 32;
  - label gate: phase4b/labels.json's (t, type) sets equal annotations-v1.1's i / b / m pairs on 80 / 80 images
    (i 2839, b 545, m 2607; no empty zone);
  - **read-out parity (added check):** the frozen arm's combined recall over i + b reproduces Phase 4b's
    working_default baseline exactly. The 42: pf 0.96959 weighted / 0.94749 unweighted, cont 0.90098 / 0.87599. The
    38: 0.98225 / 0.95415, cont 0.90817 / 0.86756.
  - The frozen side is reused from Phase 1 step 6 (gates 80 / 80 and 48 / 48 there).
- **Step 5, raw-step sanity** (share of frozen raw-step pixels with s > 0.5, Δ 0):
  - 3 check images: s_soft 0.913, s_soft_r 0.719;
  - all 80: s_soft 0.92, s_soft_r 0.72.
  - s_soft reproduces the frozen logic on most raw-step pixels. **s_soft_r does not (28 % of raw-step pixels fall
    below 0.5):** its ramp check also suppresses real step edges.
- **Step 6, few-image check** (pooled relaxed area, w_I < 0.5):
  - frozen 0.121; s_soft 0.088 (0.73×); s_soft_r 0.071 (0.59×). Neither is dropped.
  - Per scale (s_soft): σ 2 0.087, σ 4 0.0002, σ 8 0.0001, σ 16 0.0011. Nearly all relaxation comes from σ = 2. The
    coarse scales act only on wide penumbrae that σ = 2 does not cover (the panels).
- **Step 7, decision (weighted, θ 0.5; points vs the frozen default, recall / harm with geometry):**

  | Arm | the 42 | the 38 | Qualifies |
  |---|---|---|---|
  | s_soft Δ −0.10 | +1.71 / +6.01 | +0.10 / +2.34 | no (harm) |
  | s_soft Δ −0.05 | +1.33 / +3.72 | −0.70 / +1.45 | no |
  | s_soft Δ 0 | +0.33 / +1.69 | −1.54 / +0.83 | no (38 recall) |
  | s_soft Δ +0.05 | −0.31 / +0.15 | −2.08 / −0.27 | no |
  | s_soft Δ +0.10 | −0.97 / −1.24 | −3.90 / −1.65 | no |
  | s_soft_r Δ −0.10 … +0.10 | −2.85 … −4.88 / +2.07 … −3.86 | −4.74 … −9.31 / +1.09 … −2.60 | no (recall at every Δ) |

  - **No Δ works for s_soft in both sets:** the 42's harm needs Δ ≥ 0, and the 38's recall needs Δ ≤ −0.10, where the
    38's harm misses by 0.34 points.
- **Weighted rates by scope** (i recall < .75 / .5 / .25, cont; b < .5; m harm with geometry < .75 / .5 / .25, cont;
  m illumination-only < .5; relaxed area pooled). The full tables (unweighted, all Δ, all scopes, CIs) are in
  pairs_results.json.

  | Scope | Arm | i | b | m harm (geo) | m illum | area |
  |---|---|---|---|---|---|---|
  | 42 | frozen | .960 / .955 / .949, .889 | .882 | .730 / .691 / .631, .588 | .542 | .170 |
  | 42 | s_soft Δ0 | .972 / .959 / .940, .864 | .918 | .754 / .708 / .642, .539 | .538 | .124 |
  | 42 | s_soft_r Δ0 | .946 / .914 / .859, .792 | .892 | .732 / .681 / .587, .508 | .485 | .100 |
  | 42 | sobel_fine (ref) | .975 / .968 / .956, .887 | .928 | .796 / .763 / .706, .582 | .610 | .195 |
  | 38 | frozen | .981 / .980 / .977, .904 | .971 | .830 / .788 / .710, .700 | .461 | .141 |
  | 38 | s_soft Δ0 | .984 / .965 / .938, .876 | .955 | .841 / .797 / .709, .677 | .486 | .092 |
  | 38 | s_soft_r Δ0 | .974 / .916 / .784, .775 | .885 | .826 / .781 / .690, .664 | .441 | .072 |
  | 38 | sobel_fine (ref) | .976 / .962 / .948, .877 | .956 | .876 / .839 / .774, .717 | .561 | .181 |
  | val | frozen | .969 / .966 / .957, .890 | .925 | .810 / .768 / .724, .673 | .505 | .157 |
  | val | s_soft Δ0 | .976 / .946 / .897, .851 | .917 | .816 / .779 / .728, .631 | .509 | .106 |
  | val − 084 | frozen | .972 / .968 / .957, .892 | .934 | .791 / .747 / .702, .650 | .523 | .159 |
  | val − 084 | s_soft Δ0 | .983 / .948 / .891, .852 | .926 | .799 / .759 / .703, .604 | .550 | .107 |

- **i recall by blur width** (θ 0.5, weighted, all 80; pairs per bin 758 / 887 / 686 / 508):

  | Arm | ≤ 4 px | 4–8 px | 8–16 px | > 16 px |
  |---|---|---|---|---|
  | frozen | .973 | .963 | .964 | .941 |
  | sobel_fine | .991 | .979 | .978 | .835 |
  | s_soft Δ −0.10 | .986 | .975 | .980 | .941 |
  | s_soft Δ 0 | .975 | .969 | .971 | .876 |
  | s_soft_r Δ 0 | .936 | .950 | .937 | .704 |

  - The coarse scales recover most of sobel_fine's soft-shadow loss: > 16 px goes .835 → .876 at Δ 0, and to .941
    (= frozen) at Δ −0.10.
- **Reading:**
  - s_soft at Δ 0 is close to the frozen default on the 42 (+0.3 recall, +1.7 harm). It uses 27–35 % less relaxed area
    (pooled on the 80: 0.108 against 0.156).
  - On the 38 it loses 1.5 points of recall. Its trade-off curve over Δ runs at or slightly below the frozen default's
    point on both sets; it does not dominate it.
  - The ramp check (s_soft_r) removes real steps (raw-step sanity 0.72) and loses recall at every Δ. It is not a
    workable stand-in for NMS in this form.
- **Code:** edges/soft_step.py, illumination_edge/cbase_p1b_check.py, illumination_edge/cbase_p1b_zones.py,
  illumination_edge/cbase_p1b_pairs.py.
- **Outputs** (illumination_edge/outputs/cbase_p1b/, not in git, SHA-256):
  - pairs_results.json `839255453eff2704e602a062feba812b6c29848ce2f5b0b2b7ba81083ae197a9`;
  - zones.json `92129e5a955c65a708c654512e5f92835fd9ca2c56b9ad72754ec104228d1797`;
  - check/results.json `d6a119f8250a003a33c4ca5c16376a7badb1e94925001c39678fff70aeb88b71`;
  - check/panels/taiwei_cui_070.png `c5c47e6e8b2a83ec56d621d8b6d53ae7a81575a829c98159c1af9a94cd724afa`;
  - check/panels/taiwei_cui_075.png `7a3ebfd98ffc7279a110010b229b6d0d3e230d33a537c031ad54bed5eaf41522`;
  - check/panels/taiwei_cui_084.png `c1aeb213a8c58891a7e64e0238fe07a80b979ec78be6f626b93f97126fc73206`.
- **Stopped after step 7.** The frozen default is unchanged. Next: owner's call.

## 2026-12-11: Phase 2a: confidence-weighted material subtraction on the frozen step edges (owner; REGISTRATION, before any labelled computation; branch cbase-p1)

- **Idea:** keep the frozen raw step mask and the frozen distance fall-off. Replace only the hard material decision
  (within 2 px of the released material) with a soft confidence.
  - A soft material evidence s_mat mirrors the frozen material path, with logistics at the frozen midpoints shifted
    by Δm. The fine pass is at 2, the coarse support at 3 (dilated 7 × 7) and the strong-fine skip at 8.
  - conf(p) = 1 − (max of s_mat within 2 px). The release rule stays hard: raw pixels the frozen release rescued keep
    conf 1.
  - e(x) = max_p conf(p)·g(|x − p|) with the frozen fall-off. The remap, floor, γ and the union with geometry are
    unchanged.
- **Order:**
  - (4) parity gate first: binary conf must reproduce the frozen default bit for bit on all 80, else stop;
  - (5) few-image check at Δm = 0;
  - (6) pair metrics on the 80 with the registered edge-zone read-out, Δm ∈ {−1, −0.5, 0, +0.5, +1}.
- **Decision rule:** as Phase 1b. Adopt if at some Δm, in both the 42 and the 38, i recall (θ 0.5) ≥ frozen and m harm
  with geometry (θ 0.5) ≤ frozen + 2 points. The improvement-with-CIs statement is reported separately (definition in
  METRICS.md, flagged as my reading).
- **Definitions:** edge_pipeline/docs/METRICS.md, "Phase 2a".
- **Stop after step 6.**

## 2026-12-11: Phase 2a results: NOT ADOPTED. Soft material confidence cuts harm at every Δm (−2 to −15 points) but costs recall at every Δm (−2 to −16 points; every CI excludes zero), in both sets (DEVELOPMENT DATA, REGISTERED RULE; branch cbase-p1)

- **Gates:**
  - (step 4) binary conf reproduces the frozen `w_illum` and `w_union` bit for bit on 80 / 80 images (max |Δ| 0);
  - the frozen arm's rates equal Phase 1b's frozen arm exactly (same pairs and read-out).
- **Step 5** (Δm 0; relaxed area w_I < 0.5):
  - pooled 0.067 against frozen 0.121. Per image: 084 0.067 / 0.119; 070 0.036 / 0.049; 075 0.098 / 0.197.
  - Mean conf on raw step pixels is 0.39 / 0.58 / 0.35 (084 / 070 / 075). The frozen default keeps 0.67 / 0.75 / 0.59
    of them.
  - In the panels, the soft gate mostly removes short step fragments in clutter (leaf litter, railing texture); long
    shadow edges keep their relaxation.
- **Step 6, decision (weighted, θ 0.5; points vs frozen, recall [CI] / harm with geometry [CI]):**

  | Δm | the 42 | the 38 | Pooled area (80) |
  |---|---|---|---|
  | −1.0 | −16.4 [−21.9, −11.6] / −14.9 [−19.6, −11.1] | −13.5 [−22.5, −6.3] / −8.0 [−10.9, −5.2] | 0.070 |
  | −0.5 | −9.7 [−13.7, −6.4] / −12.8 [−17.1, −9.3] | −9.5 [−16.8, −3.8] / −6.5 [−9.5, −3.8] | 0.089 |
  | 0 | −5.7 [−8.8, −3.2] / −9.9 [−13.3, −7.0] | −5.4 [−10.3, −1.7] / −5.6 [−8.2, −3.1] | 0.106 |
  | +0.5 | −3.3 [−6.0, −1.3] / −7.4 [−10.3, −5.0] | −3.7 [−6.8, −1.2] / −3.3 [−5.4, −1.4] | 0.119 |
  | +1.0 | −2.0 [−4.2, −0.4] / −5.9 [−8.3, −3.9] | −2.6 [−5.2, −0.7] / −2.3 [−4.2, −0.5] | 0.130 |

  - Frozen pooled area on the 80: 0.156.
  - **Decision: not adopted.** Recall is below frozen at every Δm in both sets.
  - **Improvement with CIs excluding zero (registered reading): none.** At every Δm and in both sets, the harm CI is
    wholly favourable, but the recall CI is wholly unfavourable.
- **Weighted rates** (i < .75 / .5 / .25, cont | b < .5 | m harm with geometry < .75 / .5 / .25, cont | m
  illumination-only < .5 | area). CIs for every difference and the unweighted rates are in pairs_results.json.

  | Scope | Arm | i | b | m harm (geo) | m illum | area |
  |---|---|---|---|---|---|---|
  | 42 | frozen | .960 / .955 / .949, .889 | .882 | .730 / .691 / .631, .588 | .542 | .170 |
  | 42 | Δm 0 | .927 / .899 / .850, .811 | .736 | .657 / .592 / .479, .501 | .357 | .116 |
  | 42 | Δm +1 | .949 / .935 / .912, .861 | .817 | .692 / .633 / .544, .543 | .428 | .143 |
  | 38 | frozen | .981 / .980 / .977, .904 | .971 | .830 / .788 / .710, .700 | .461 | .141 |
  | 38 | Δm 0 | .944 / .926 / .875, .831 | .882 | .796 / .733 / .633, .652 | .274 | .095 |
  | 38 | Δm +1 | .964 / .954 / .940, .872 | .920 | .814 / .765 / .659, .674 | .351 | .116 |
  | val | frozen | .969 / .966 / .957, .890 | .925 | .810 / .768 / .724, .673 | .505 | .157 |
  | val | Δm 0 | .921 / .895 / .840, .798 | .799 | .732 / .671 / .575, .588 | .326 | .106 |
  | val | Δm +1 | .949 / .939 / .911, .851 | .871 | .761 / .709 / .636, .624 | .388 | .131 |
  | val − 084 | frozen | .972 / .968 / .957, .892 | .934 | .791 / .747 / .702, .650 | .523 | .159 |
  | val − 084 | Δm 0 | .950 / .928 / .875, .829 | .803 | .707 / .643 / .538, .557 | .354 | .108 |
  | val − 084 | Δm +1 | .971 / .963 / .941, .876 | .878 | .734 / .681 / .605, .595 | .416 | .133 |

  - val without 084, Δm +1: recall −0.5 [−1.1, 0.0], harm −6.6 [−11.6, −2.8]. This is the closest to a free harm
    reduction, but it is not a decision scope.
  - b pairs lose 6.5–31 points at θ 0.5 (42) across Δm. The confidence also removes b-pair relaxation.
- **Reading:**
  - The sweep moves along a recall-for-harm trade-off: from Δm 0 to +1, recall loss halves and harm reduction shrinks.
    It does not reach recall parity within the registered range.
  - The frozen material detector keeps most pixels out of the gate through its NMS, hysteresis and length pruning,
    not its thresholds alone. On 084, the fine strength's median over valid pixels is 2.3 (Phase 1 audit), above the
    fine midpoint 2.
  - So a logistic on the unthinned D map, dilated by 2 px, puts material evidence next to many true shadow
    edges in textured regions.
- **Code:** illumination_edge/cbase_p2a.py.
- **Outputs** (illumination_edge/outputs/cbase_p2a/, not in git, SHA-256):
  - pairs_results.json `1b901dbb2e48caa6a2485c3484cf24ab401801dd9cdb7e4ca7f216b33e41a071`;
  - gate.json `bb751463cac5c8ae7d41d1f2f5ad945c2fc877287a08afce3781360a3b7542e7`;
  - check.json `882fe4526f82ddb8fe4174824ef39b34e179f66d59d9e8e0a5a178bd5d18e771`;
  - check/taiwei_cui_070.png `d14be130a243297f83cc6cdc8605032fbc4dc3f2d48883c03a8b22befc19b6da`;
  - check/taiwei_cui_075.png `2c0109b266d36cc83077b7ae34f37e9a2bf63939515b269bcb8b47642b1c8e75`;
  - check/taiwei_cui_084.png `5bdefc80f9281e10147d526c839a578aa852218e0290c2078298305cdbad8f9b`.
- **Stopped after step 6.** The frozen default is unchanged. Next: owner's call.

## 2026-12-11: Phase 2b: calibrated and structured confidence weighting for the material subtraction (owner; REGISTRATION, before any labelled computation; branch cbase-p1)

- **Owner:** Phase 2a stays not adopted; the CI reading used there is accepted.
- **Phase 2b compares two soft arms against a hard reference curve,** not against the single frozen point:
  - **hard curve:** the frozen material path with all its thresholds shifted together, Δ ∈ {−1, −0.5, 0, +0.5, +1,
    +2}. Everything else is frozen (support, min length, release rule, 2 px subtraction, fall-off). Δ = 0 must
    reproduce the frozen default bit for bit, else stop.
  - **soft-calibrated:** the Phase 2a gate at Δm ∈ {+1, +1.5, +2, +3}.
  - **soft-structured:** candidate contours from the frozen thinning at permissive settings (NMS > 1, hysteresis 1/2,
    no minimum length, skip at 6). Each contour gets a confidence from its mean fine strength (midpoint 2 + Δs) and
    its length (midpoint 10 px), Δs ∈ {−1, −0.5, 0, +0.5, +1}. Then the Phase 2a confidence, release rule and fall-off.
- **Decision rule (owner):**
  - A soft arm is adopted if, in both the 42 and the 38, some point with recall within ±3 points of frozen has lower
    harm (with geometry, θ 0.5) than the hard curve interpolated at the same recall.
  - The pair-resampling 95 % CI of that difference must exclude zero.
  - Among several, the one closest to frozen recall wins.
  - The bootstrap, interpolation and closeness details are filled in and flagged in METRICS.md.
- **Definitions:** edge_pipeline/docs/METRICS.md, "Phase 2b".
- **Stop after step 5.**

## 2026-12-11: Phase 2b results: NEITHER SOFT ARM ADOPTED. Soft-calibrated lies below the hard curve on the 42 (−2.1 points of harm at frozen recall, CI [−4.8, +0.1]); on the 38 the hard curve spans only 0.7 points of recall, and every soft point falls outside it (DEVELOPMENT DATA, REGISTERED RULE; branch cbase-p1)

- **Gates:**
  - (step 1) hard Δ 0 reproduces, bit for bit on 80 / 80 images, the frozen pre-release material, released material,
    `w_illum` and `w_union`. Its pair cells equal the frozen arm's.
- **Step 2, soft-calibrated: mean conf on raw step pixels vs the frozen keep share:**
  - 80 images (frozen keep share 0.734): Δm +1 0.629, +1.5 0.671, +2 0.706, +3 0.761;
  - 3 check images (frozen 0.635): 0.501 / 0.548 / 0.589 / 0.659.
  - Δm ≈ +2.5 matches the frozen keep share.
- **Step 3, soft-structured sanity:**
  - The candidates cover 100 % of the frozen pre-release and released material pixels (80 images; 575,040 contours).
  - The share of raw step pixels with conf < 0.5 is 0.416 / 0.414 / 0.409 / 0.399 / 0.386 for Δs −1 … +1. The frozen
    subtracted share is 0.266.
  - **The structured arm subtracts more than frozen, and Δs barely moves it.** The permissive candidates join into
    long networks whose mean fine strength is far above 2 + Δs, so their confidence saturates near 1 (see the panels).
- **Step 4** (relaxed area, 3 check images, pooled):
  - frozen 0.121;
  - hard 0.111 – 0.139 (Δ −1 … +2);
  - soft-calibrated 0.090 – 0.120 (Δm +1 … +3);
  - soft-structured 0.096 – 0.099.
- **Step 5, decision (weighted, θ 0.5; harm = m with geometry; pair-resampling CIs):**

  | Point | the 42: recall / harm; soft − hard-interp [CI] | the 38: recall / harm; status |
  |---|---|---|
  | frozen (= hard Δ 0) | .9554 / .6912 | .9801 / .7882 |
  | hard curve, Δ −1 … +2 | recall .9475 – .9697, harm .6782 – .7288 | recall .9788 – .9860, harm .7757 – .8130 |
  | cal Δm +1.0 | .9351 / .6327; outside hard range | .9537 / .7652; outside range |
  | cal Δm +1.5 | .9437 / .6492; outside hard range | .9613 / .7720; outside range |
  | cal Δm +2.0 | .9536 / .6654; −2.06 [−4.81, +0.13] | .9694 / .7831; outside range |
  | cal Δm +3.0 | .9636 / .6967; −1.66 [−3.49, +0.92] | .9752 / .8031; outside range |
  | str Δs −1 … +1 | .9313 – .9417 / .6561 – .6634; outside hard range | .9705 – .9719 / .7647 – .7671; outside range |

  - **Not adopted.** No soft point qualifies in either set: the two inside the 42's hard range have CIs reaching zero,
    and none lies inside the 38's.
  - On the 38 the hard curve is nearly vertical: recall moves 0.7 points while harm moves 3.7 points. Every soft point
    sits 0.5 – 2.6 points of recall to its left. So the interpolation rule cannot be applied there.
  - The extrapolated 38 differences (JSON) are not interpretable, because the end segment is almost vertical.
- **Recall-vs-harm plot** (recall_harm.png):
  - On the 42, both soft arms lie below and left of the hard curve.
  - On the 38, they lie left of and below the curve's lower end. Lowering Δ trades harm against recall more cheaply
    there than either soft arm does near frozen: hard Δ −1 gives −1.3 harm for −0.1 recall; str Δs +1 gives −2.1 harm
    for −0.8 recall.
- **Weighted rates by scope** (i < .75 / .5 / .25, cont | b < .5 | m harm with geometry < .75 / .5 / .25, cont | m
  illumination-only < .5 | area | Δ vs frozen at θ 0.5 with image-bootstrap CI). All points, unweighted rates and
  every CI are in results.json.

  | Scope | Arm | i | b | m harm (geo) | m illum | area | Δ recall | Δ harm |
  |---|---|---|---|---|---|---|---|---|
  | 42 | frozen | .960 / .955 / .949, .889 | .882 | .730 / .691 / .631, .588 | .542 | .170 | — | — |
  | 42 | hard Δ −1 | .952 / .947 / .941, .880 | .855 | .719 / .678 / .609, .569 | .512 | .159 | −0.8 [−1.5, −0.2] | −1.3 [−2.3, −0.4] |
  | 42 | hard Δ +1 | .967 / .963 / .959, .897 | .921 | .746 / .711 / .654, .610 | .574 | .179 | +0.7 [0.0, +1.4] | +2.0 [+1.0, +3.1] |
  | 42 | cal Δm +2 | .966 / .954 / .938, .884 | .878 | .724 / .665 / .588, .575 | .483 | .160 | −0.2 [−1.3, +0.9] | −2.6 [−4.3, −1.0] |
  | 42 | cal Δm +3 | .972 / .964 / .954, .896 | .905 | .748 / .697 / .620, .601 | .537 | .171 | +0.8 [−0.6, +2.4] | +0.5 [−1.5, +2.6] |
  | 42 | str Δs 0 | .944 / .933 / .918, .859 | .829 | .709 / .657 / .571, .543 | .479 | .141 | −2.2 [−3.2, −1.4] | −3.4 [−4.8, −2.2] |
  | 38 | frozen | .981 / .980 / .977, .904 | .971 | .830 / .788 / .710, .700 | .461 | .141 | — | — |
  | 38 | hard Δ −1 | .981 / .979 / .974, .900 | .943 | .826 / .776 / .697, .686 | .433 | .132 | −0.1 [−0.5, +0.3] | −1.3 [−2.4, −0.4] |
  | 38 | hard Δ +1 | .983 / .982 / .979, .906 | .977 | .835 / .798 / .730, .712 | .500 | .148 | +0.2 [0.0, +0.5] | +1.0 [+0.4, +1.9] |
  | 38 | cal Δm +2 | .977 / .969 / .958, .890 | .957 | .830 / .783 / .688, .692 | .423 | .130 | −1.1 [−2.6, +0.2] | −0.5 [−2.0, +0.8] |
  | 38 | cal Δm +3 | .983 / .975 / .969, .900 | .962 | .847 / .803 / .716, .710 | .486 | .140 | −0.5 [−1.9, +0.9] | +1.5 [+0.3, +2.7] |
  | 38 | str Δs 0 | .977 / .970 / .960, .886 | .906 | .824 / .765 / .679, .675 | .406 | .115 | −1.0 [−1.7, −0.3] | −2.3 [−3.5, −1.2] |
  | val | frozen | .969 / .966 / .957, .890 | .925 | .810 / .768 / .724, .673 | .505 | .157 | — | — |
  | val | hard Δ −1 | .967 / .964 / .955, .886 | .918 | .804 / .761 / .710, .659 | .481 | .146 | −0.2 [−0.7, 0.0] | −0.7 [−1.4, −0.3] |
  | val | cal Δm +2 | .960 / .953 / .937, .873 | .938 | .790 / .731 / .660, .651 | .446 | .147 | −1.3 [−4.1, +0.7] | −3.7 [−6.8, −1.0] |
  | val | str Δs 0 | .957 / .942 / .927, .859 | .918 | .796 / .738 / .678, .635 | .450 | .131 | −2.4 [−4.5, −0.6] | −3.0 [−4.2, −1.9] |
  | val − 084 | frozen | .972 / .968 / .957, .892 | .934 | .791 / .747 / .702, .650 | .523 | .159 | — | — |
  | val − 084 | hard Δ −1 | .969 / .966 / .954, .888 | .927 | .784 / .739 / .688, .636 | .502 | .148 | −0.2 [−0.9, 0.0] | −0.8 [−1.5, −0.3] |
  | val − 084 | cal Δm +2 | .976 / .971 / .958, .891 | .935 | .767 / .703 / .628, .623 | .473 | .149 | +0.2 [−0.4, +0.9] | −4.4 [−7.5, −1.2] |
  | val − 084 | str Δs 0 | .961 / .946 / .930, .864 | .927 | .777 / .716 / .652, .609 | .473 | .132 | −2.2 [−4.7, −0.1] | −3.2 [−4.5, −1.8] |

- **Reading:**
  - Calibrating the Phase 2a gate (Δm +2) brings recall back to frozen on the 42 and on val without 084. It keeps
    a harm reduction (−2.6 on the 42, −4.4 on val − 084, CIs below zero against the frozen point). On the 38 it
    loses 1.1 recall for −0.5 harm.
  - Against the hard curve (the registered comparison), the 42's gain does not clear the CI, and the 38 cannot be
    judged inside the curve's range.
  - The structured arm reproduces the frozen thinning too permissively. Its confidence saturates, so it behaves
    like a fixed, heavier subtraction.
- **Code:** illumination_edge/cbase_p2b.py.
- **Outputs** (illumination_edge/outputs/cbase_p2b/, not in git, SHA-256):
  - results.json `c5005000f2525a07186fb753874caf981f5d2c6885174ed67a0268526e52998e`;
  - gate.json `7282afa4a8415e5796352cc2b70267fbf69729114fe32da02b54a2f8498dcc3e`;
  - recall_harm.png `77b590699fea255d2f7dce88ed3cc1a2a18ccf1c855a4bbf767c7616e131fc9a`;
  - check/taiwei_cui_070.png `bd930240d7ab2df6faa486c1ca4f60fc2953f29fe0d972d795a4da5ade8bf4d5`;
  - check/taiwei_cui_075.png `ab0fc6a81d36695bc1cf89ef24f359d9731bbff533cf3f840f3e41ce65d0250b`;
  - check/taiwei_cui_084.png `d31f9a7e5706554941ac047d9121f055fae0d0d5b4f310500d39a75e712ecd2f`.
- **Stopped after step 5.** The frozen default is unchanged. Next: owner's call.

## 2026-12-11: Failure decomposition of the frozen default (owner; diagnostic, no decision rule; REGISTRATION, before computing; branch cbase-p1)

- **What:** decompose the frozen default's (h29_h35sb) failures on the 80 train + val images with the registered
  edge-zone read-out (failure = weight < 0.5 in the zone).
  - **Harmed m pairs:** each gets one cause, in order — geometry-only, released, gate miss, material silent — with
    the geometry–illumination overlap counted.
  - Photometry r = |d⊥|/|d| per cause.
  - A thin-structure flag (an opposite-polarity raw step within 6 px along the segment).
  - **Missed i and b pairs:** step miss (split by blur width and glossy) or subtracted (split by r and glossy).
  - Panels: up to 5 per cause.
- No detector change and no decision.
- **Definitions:** edge_pipeline/docs/METRICS.md, "Failure decomposition of the frozen default h29_h35sb".

## 2026-12-11: Failure decomposition of the frozen default: material silent (lightness-like) and geometry-only dominate harm; gate miss next; the release rule is ~1 %; recall misses are few, and on the 38 they are wide-blur step misses (DIAGNOSTIC; branch cbase-p1)

- **Gates:**
  - rise v2 in this env equals Phase 1's on 2839 / 2839 i pairs;
  - harmed ⇔ geometry relaxed or illumination relaxed on every m pair;
  - every "subtracted" miss has all its zone raw pixels within 2 px of the released material;
  - the totals match the registered rates (harm with geometry 0.691 / 0.788 weighted; i misses 4.5 % / 2.0 %
    weighted).
- **1. Harmed m pairs** (counts; shares of all m pairs, unweighted | weighted):

  | Cause | the 42 (1985 m) | the 38 (622 m) |
  |---|---|---|
  | harmed (all) | 1195 (60.2 % \| 69.1 %) | 423 (68.0 % \| 78.8 %) |
  | a. geometry-only | 340 (17.1 % \| 14.9 %) | 183 (29.4 % \| 32.7 %) |
  | b. released | 18 (0.9 % \| 1.1 %) | 5 (0.8 % \| 1.3 %) |
  | c. gate miss | 227 (11.4 % \| 12.9 %) | 62 (10.0 % \| 11.0 %) |
  | d. material silent | 610 (30.7 % \| 40.2 %) | 173 (27.8 % \| 33.8 %) |
  | overlap (geometry and illumination) | 353 (17.8 % \| 24.9 %) | 160 (25.7 % \| 32.9 %) |

- **2. Photometry r = |d⊥|/|d|** (share of the cause's pairs, unweighted | weighted; bins [0, .1) / [.1, .25) /
  [.25, .5) / ≥ .5; undefined ≤ 0.2 %):

  | Group | the 42 | the 38 |
  |---|---|---|
  | all m (reference) | 24 / 26 / 22 / 27 % \| 32 / 28 / 21 / 18 % | 25 / 33 / 25 / 17 % \| 32 / 36 / 23 / 9 % |
  | harmed (all) | 31 / 28 / 19 / 22 % \| 42 / 27 / 16 / 14 % | 30 / 33 / 23 / 14 % \| 35 / 36 / 21 / 8 % |
  | geometry-only | 7 / 21 / 27 / 44 % \| 8 / 28 / 30 / 34 % | 14 / 31 / 32 / 23 % \| 14 / 43 / 30 / 13 % |
  | released | 0 / 78 / 17 / 0 % (1 undefined) | 0 / 100 / 0 / 0 % |
  | gate miss | 3 / 31 / 33 / 33 % \| 5 / 36 / 31 / 26 % | 8 / 40 / 39 / 13 % \| 11 / 40 / 40 / 9 % |
  | material silent | 56 / 28 / 10 / 6 % \| 68 / 22 / 6 / 3 % | 55 / 31 / 8 / 6 % \| 65 / 26 / 6 / 4 % |

  - **Material silent is the lightness-like class:** 56 % of these pairs (68 % weighted) have r < 0.1, against
    24–25 % of all m pairs. Gate-miss pairs are chromatic (r ≥ 0.25 for 66 % / 52 %), so the detector does see a
    material edge there, just not within 2 px.
- **3. Thin-structure flag** (opposite-polarity raw step within 6 px; share of the cause's pairs, unweighted |
  weighted; undefined = no raw step on the segment):

  | Cause | the 42 | the 38 |
  |---|---|---|
  | geometry-only | 1.8 % \| 2.2 % (158 undefined) | 5.5 % \| 7.1 % (44 undefined) |
  | released | 11 % \| 8 % (1 undefined) | 0 % (0 undefined) |
  | gate miss | 19 % \| 24 % (22 undefined) | 21 % \| 22 % (3 undefined) |
  | material silent | 11 % \| 13 % (44 undefined) | 7.5 % \| 8.0 % (10 undefined) |

- **4. Missed i and b pairs** (shares of all pairs of that type, unweighted | weighted):

  | Group | the 42 | the 38 |
  |---|---|---|
  | i missed | 129 (6.8 % \| 4.5 %) of 1900 | 47 (5.0 % \| 2.0 %) of 939 |
  | i step miss | 87 (4.6 % \| 1.8 %) | 42 (4.5 % \| 1.3 %) |
  | — by blur ≤ 4 / 4–8 / 8–16 / > 16 px | 19 / 21 / 19 / 28 | 2 / 0 / 4 / 36 |
  | — glossy / non-glossy | 56 / 31 (glossy images hold 974 of 1900 i) | 0 / 42 (the 38 has no glossy image) |
  | i subtracted | 42 (2.2 % \| 2.6 %) | 5 (0.5 % \| 0.7 %) |
  | — by r [0, .1) / [.1, .25) / [.25, .5) / ≥ .5 | 9 / 27 / 6 / 0 | 4 / 1 / 0 / 0 |
  | — glossy / non-glossy | 33 / 9 | 0 / 5 |
  | b missed | 40 (12.2 % \| 11.8 %) of 328 | 10 (4.6 % \| 2.9 %) of 217 |
  | b step miss | 16 (4.9 % \| 2.3 %); blur 6 / 3 / 2 / 2, 3 not measured; glossy 7 / 9 | 4 (1.8 % \| 1.1 %); blur 0 / 0 / 3 / 1 |
  | b subtracted | 24 (7.3 % \| 9.5 %); r 6 / 12 / 5 / 1; glossy 12 / 12 | 6 (2.8 % \| 1.8 %); r 5 / 0 / 1 / 0 |

  - Weighted counts per bin are in results.json.
- **5. Panels:** 5 pairs per cause (all eight causes have ≥ 5), the highest w4 first. The top material-silent pairs are
  lightness-only boundaries (white window frame against a dark window or shutter, car panels; r 0.04–0.06), where
  M0 is empty and the raw step relaxes the boundary.
- **Reading (descriptive):**
  - **Harm** (69 % / 79 % weighted) has two main parts:
    - material silent, 40 % / 34 % weighted: mostly lightness-like crossings that the chromaticity-based material
      detector cannot see by design;
    - geometry-only, 15 % / 33 %: the geometry term, which no material-side change touches.
  - Gate misses (13 % / 11 %) are the part a better gate could address. They are chromatic, and a fifth are
    thin-structure crossings.
  - The release rule accounts for about 1 %.
  - **Recall misses are small** (weighted 4.5 % / 2.0 %). On the 42 they split between step misses (spread over
    blur widths, 2 / 3 on glossy images) and subtractions (mostly glossy, low r). On the 38 they are almost all step
    misses with blur > 16 px.
- **Code:** illumination_edge/cbase_diag.py.
- **Outputs** (illumination_edge/outputs/cbase_diag/, not in git, SHA-256):
  - results.json `5e40ddca2cd0ee1085c8906a069e7cb3deb16371862c4514b5ce05895b832355`;
  - pairs.jsonl `06a004a3a8624986500b9c221002c9d8accb346b79607535595601859ba9f757`;
  - panels/m_geometry-only.png `46de70c38fd0774906c34c943ed51d1c1c193882789cb18936d91a9c9ffd2a2d`;
  - panels/m_released.png `5e7d9c8924e30feb47508c6c1962497f902ea46a7ea98cb8f1f0a5a62fbd29b5`;
  - panels/m_gate_miss.png `870462a7424cbf19bdc131cf368c135862b6544d4a686230ae4dfb34877d511c`;
  - panels/m_material_silent.png `66d202ef2b1b0b22eba307201473e9e450373ec6552ff6aca2371488a6b72124`;
  - panels/i_step_miss.png `e8749c13fb7e5a78e3e34fa1c1ba0049b0416c038badf64fbd1751fc25401345`;
  - panels/i_subtracted.png `91f8fe13ff343821f6907bb6a1866815e08d97f007df341ca4c356f5c41a7681`;
  - panels/b_step_miss.png `f31b941098488c2820280e543c01e5f481de6a0372944d79d63810fcc2402da2`;
  - panels/b_subtracted.png `4dbd36e92613165a52c59a9a1baa14ee64ec81eba6e3b4bf99872a86b1f22b66`.
- **Stopped.** No detector change.

## 2026-12-11: Sobel base detector: a continuous 7 × 7 / 9 × 9 OpenCV Sobel base (owner, after Prof. Maxwell; REGISTRATION, before any labelled computation; branch sobel-base)

- **Request:** Prof. Maxwell asked for a fully continuous base edge detector on a 7 × 7 or 9 × 9 Sobel: no thresholds,
  no hysteresis, no non-max suppression, no step test, and OpenCV only.
- **Definitions:** METRICS.md "Sobel base detector", items 1–7.
- **Branch:** worktree ../codebase-sobel, branch sobel-base, cut from cbase-p1 0e4e310. cbase-p1 carries the
  continuous-base line (the 42 / 38 pair framework, the failure review). Its frozen default is training's
  configuration 3, unchanged.
- **Inputs:** the git-ignored inputs are symlinks into the main checkout, with the same targets as ../codebase-cbase.
  outputs/cbase_p1 is a symlink to ../codebase-cbase's folder (read-only: the step-6 input links and the frozen runner's
  masks).
- **Scope:** the frozen default (h29_h35sb, configuration 3) stays the default and is not touched. No loss, smoothness
  weight or per-image optimum is touched. Detector numbers come from the 80 train + val images only; test is untouched.
- **Environment:** edges/.venv has no OpenCV. The detector runs in the log_chromaticity env and its tests in the
  metrics env: both have OpenCV 5.0.0 (byte-identical cv2 binary) and numpy 2.5.4. Nothing was installed.
- **No decision rule.** This builds and measures the detector; nothing is adopted.
- **Then stop and report.**

## 2026-12-11: Sobel base detector: built and measured. Magnitude does not separate i from m; ISD alignment gives an i-vs-m AUC of about 0.83, capped because the ISD lies about 6° from grey (DEVELOPMENT DATA, NO DECISION RULE; branch sobel-base)

- **Code:**
  - edges/sobel_base.py, edges/tests/test_sobel_base.py (registration commit a951a53);
  - illumination_edge/sobel_base_run.py and sobel_base_tiffhash.py (this commit).
  - The frozen default, the loss, the weights and the optimum are untouched. Only the 80 train + val images were read.
- **OpenCV:** 5.0.0 (log_chromaticity and metrics envs; numpy 2.5.4).
  - The ksize tests pass (50 tests, metrics env): cv2.Sobel and getDerivKernels + sepFilter2D both run for
    k = 3, 7, 9.
  - The unnormalised unit-ramp gain is 8, 2048 and 32768; the normalised gain is 1. Unnormalised sepFilter2D equals
    cv2.Sobel.
  - ksize 9 is outside the documented set, but works on 5.0.0. The test fails loudly on a version that breaks it.
- **I/O audit (report only; nothing changed):**
  - **The step detector:** edges/canny_edges.py:129 reads the raw TIFF with **tifffile** (+ imagecodecs).
    - Its log luma is numpy.
    - Its smoothing, Sobel, NMS and hysteresis run in **scikit-image** (skimage.feature.canny, skimage.filters.gaussian;
      canny_edges.py:23-24, step_edges.py:29). This is on log-image data.
    - edges/io.py:85 writes PNG masks with **imageio**; that is output only.
  - **geom_v1_1:** geometry/dedicated/illum_baseline/io_tiff.py reads the raw TIFF with **tifffile**.
  - **Everything else on the raw path uses cv2 + numpy:** common.load_rgb / log_rgb (the pipeline, the metrics
    loader hooks, the material detector's runners, export_weights / export_fields, edge_pipeline), the ISD maker
    (log_chroma_utils.load_tiff: cv2 + cvtColor) and the ISD readers.
  - **No Pillow on any raw-image input path.** Pillow appears only in figure scripts (e.g. cbase_p1.py panels).
- **Loader parity, all 80 (build.json):**
  - sobel_base.load_rgb equals common.load_rgb bit for bit on 80 / 80 (dtype uint16, shape, values).
  - It equals the step detector's tifffile loader on 80 / 80 (SHA-256 of dtype, shape and bytes).
  - The ISD equals adapters.isd_field on 80 / 80, and log I equals common.log_rgb cast to float32 on 80 / 80.
  - No TIFF has an Orientation tag.
- **Channel order of the ISD:**
  - The per-image mean unit ISD is about (0.62, 0.59, 0.51), so R > G > B, as expected for daylight.
  - Reversing the channels at the same argmax pixel drops the i-vs-m AUC of cosθ to 0.43–0.53 in every scope,
    against 0.73–0.84 with the stored order (item 5's guard).
- **NaN cosθ (|v| exactly 0):**
  - k = 3: 6,179 pixels over the 80; k = 7: 3,000; k = 9: 0.
  - k = 3 has 4 per image: the corners. BORDER_REFLECT_101 makes the border-normal gradient exactly 0 on the
    outermost row and column. At k = 7 and 9, rounding leaves it about 0.
  - The rest are flat clipped regions (075, 080, 083).
  - No pair's argmax has NaN cosθ.
- **Synthetic (synth.json):**
  - Ramp along n: |v| = s within 4e-5 (relative); cosθ = 1; d_perp/s ≤ 5e-5.
  - Step ⊥ n: cosθ ≤ 1.2e-6 on edge pixels.
  - Blurred step (h = 1), peak / FWHM in px:

    | w | k = 3 | k = 7 | k = 9 |
    |---|---|---|---|
    | 0 | 0.500 / 2.00 | 0.3125 / 3.00 | 0.273 / 3.50 |
    | 2 | 0.356 / 2.58 | 0.264 / 3.61 | 0.239 / 3.97 |
    | 4 | 0.229 / 4.11 | 0.198 / 4.73 | 0.186 / 5.01 |
    | 8 | 0.124 / 7.57 | 0.118 / 7.93 | 0.116 / 8.11 |
    | 16 | 0.063 / 14.80 | 0.063 / 14.98 | 0.062 / 15.08 |

    - Σ|v| across the edge is 1.0000 in every case.
    - The FWHM follows the penumbra once w ≥ 4 (the automatic spreading). The kernel sets a floor of 2 / 3 / 3.5 px
      for a sharp step.
    - The peak falls about as 1/w: a 16 px penumbra of height 1 peaks at 0.06 log/px.
  - Anisotropy (peak ratio to 0°):
    - ramp: 1.0000 at every angle;
    - sharp step, 22.5° / 45°: k = 3 1.075 / 1.061, k = 7 1.028 / 1.021, k = 9 1.021 / 1.016;
    - w = 2–4: within 1 % for k = 7 and 9, within 3 % for k = 3.
- **Panels:** outputs/sobel_base/panels/ (070, 075, 084, acharya_mrudula_072, acharya_mrudula_094).
  - Above the median |v|, cosθ is near 1 almost everywhere: shadows, texture and material edges alike.
- **Pairs** (annotations-v1.1). The 42: i 1900, m 1985, b 328, s lit 475, s shadow 369, d same 563. The 38: i 939,
  m 622, b 217, s lit 325, s shadow 221, d same 344. 55 d pairs that are not same-material were excluded.
  - **Median s** (log/px; k = 3 / 7 / 9):

    | type | the 42 | the 38 |
    |---|---|---|
    | i | 0.83 / 0.60 / 0.55 | 0.67 / 0.44 / 0.39 |
    | m | 0.73 / 0.44 / 0.38 | 0.84 / 0.51 / 0.45 |
    | b | 1.14 / 0.75 / 0.66 | 0.90 / 0.61 / 0.55 |

  - **Coverage against the raw step's crossing rate:**
    - i: raw 0.951 (42) / 0.962 (38); C(τ) matches it at τ_eq = 0.12 / 0.12 (k = 7) and 0.12 / 0.10 (k = 9).
    - b: raw 0.951 / 0.986; τ_eq = 0.28 / 0.16 (k = 7) and 0.26 / 0.15 (k = 9).
    - m coverage is ≥ 0.97 up to τ = 0.1 (k = 7, 9), like i's. In the 38 it is above i's at every τ ≥ 0.15.
      Magnitude alone does not separate i from m.
  - **i vs m AUC at the argmax** (image-bootstrap CI), cosθ against −d_perp; no winner is picked:

    | scope | k | cosθ | −d_perp |
    |---|---|---|---|
    | the 42 | 7 | 0.829 [0.790, 0.867] | 0.779 [0.730, 0.825] |
    | the 42 | 9 | 0.837 [0.799, 0.874] | 0.780 [0.730, 0.827] |
    | the 38 | 7 | 0.805 [0.758, 0.847] | 0.820 [0.766, 0.864] |
    | the 38 | 9 | 0.822 [0.775, 0.863] | 0.833 [0.778, 0.877] |
    | val | 9 | 0.831 [0.784, 0.885] | 0.802 [0.736, 0.885] |
    | val − 084 | 9 | 0.843 [0.781, 0.897] | 0.845 [0.786, 0.899] |
    | (k = 3, the 42 / the 38) | 3 | 0.781 / 0.731 | 0.770 / 0.773 |

  - **Median cosθ at the argmax** (k = 7, 9): i 0.999, b 0.997–0.999, m 0.984–0.992.
  - **The ISD is close to grey:** the angle between each image's mean ISD and grey is 0.9–12.8°, median 6.0°.
    - A purely neutral reflectance change therefore has cosθ ≈ 0.995.
    - So lightness-like material edges look ISD-aligned. This matches the failure decomposition's "material silent
      (lightness-like)".
- **Noise floor** (median |v| in annotated patches, k = 9):
  - all patches: 0.030–0.038 (42), 0.041–0.052 (38);
  - s patches: 0.019–0.046 (42), 0.032–0.060 (38).
  - Spearman ρ with mean log I: −0.01 to −0.06.
  - **Reading (registered rule):** "larger in dark patches" is **refuted** for s patches at every k and for all
    patches at k = 9. It is mixed for all patches at k = 3 and 7 (the 38 agrees, the 42 does not).
  - Caveat: annotators avoid near-black patches. Below ln DN 6 there are only 260 patches in the 42 and 23 in the 38,
    so patch |v| reflects texture and kernel leakage more than sensor noise.
- **Spot checks** (k = 7 / 9):
  - 070 t=1794176887209 (i, thin shadow): s 0.94 / 0.83, cosθ 1.000, d_perp 0.014. The raw step and the frozen default
    both miss it.
  - 075 t=1794166422173 (m, asphalt / paint): s 0.66 / 0.59, cosθ 0.998 / 0.999, d_perp 0.036 / 0.032.
  - 075 t=1794166444532 (m): s 0.68 / 0.60, cosθ 0.999, d_perp 0.032 / 0.030.
  - Both 075 m pairs are crossed by the raw step and the frozen default. They are as ISD-aligned as the thin shadow.
  - **084, upper rail line** (my reading of "thin shadow under the handrail"):
    - i (51): s 0.97 / 0.85, cosθ 0.993 / 0.990, d_perp 0.115 / 0.112; raw step crosses 50, frozen 42.
    - m (49): s 0.43 / 0.38, cosθ 0.945 / 0.941.
  - **084, wall cast shadow** (my reading of "blue-wall right segment"):
    - i (6): s 0.51 / 0.48, cosθ 0.975.
    - m (5): s 0.22 / 0.19, cosθ 0.34 / 0.74; raw step crosses 0 of the 5.
- **Outputs** (git-ignored; SHA-256), illumination_edge/outputs/sobel_base/:
  - synth.json `ec7ec34a27ff3e6fed72883f335b5dc1c39f0ef71771d85607475c4e197bbfcf`;
  - parity/tifffile_hashes.json `45449c014c537c81d437df85db7b19832998de1eacf097a4bfc938b3be635f17`;
  - parity/build.json `aededfe7434a1979295dba574d551c66cb72ab0a48c89ce4237c84cac15cc3f9` (holds every cache npz
    SHA-256);
  - pairs_results.json `38330fe8cf7f21a561a656d49989957fd7691a58c7c936230c6bbc763135174d`;
  - pairs.jsonl `79ab2e9e4df52b001b8529dba8bcad87cb48f4e142b7e4d9567a9a88280fbaf3`;
  - tables.md `f43ceaf608947e8588c1aa56b672931df15c3b78e02afc707f5c3b5fa2ee37a5`;
  - panels/panels.json `d2bcb65fc4f23d1dae751ab19466c07d0d2b195758b229bd62de6edd8ed93b2b`;
  - panels/taiwei_cui_070.png `ac605d25df0fc2f8e9dd2baa067c73fac0a2fca5d654aa7fc99f8c9ae6b65f98`;
  - panels/taiwei_cui_075.png `eb60953b453bdc2aa7a7fce1d68a76e55191637bac113392377c2afac51b7bee`;
  - panels/taiwei_cui_084.png `dccb763e27a58b85d22e05a5707947fc20138b2a06f337f9fa38d416083fcfd0`;
  - panels/acharya_mrudula_072.png `686a32d6b43a8b5530b712eb8d7bd373d37781c12a817a0af425d64f70749e36`;
  - panels/acharya_mrudula_094.png `803904720dafd3c1dd4b124e5b0d12762257ed111e746bb0b3394848fd530487`.
  - Caches: edge_pipeline/outputs/sobel_base/k{3,7,9}/ (240 npz + json, 6.1 GB).
- **Stopped.** No adoption, and nothing downstream of the detector was changed.

## 2026-12-11: Edge-profile cue on the Sobel-base caches (owner; cache-only diagnostic; REGISTRATION, before any labelled computation; branch sobel-base)

- **Why:** colour direction cannot separate lightness-like material edges from shadow edges here, because the ISDs lie
  a median 6° from grey. This tests a non-colour cue instead: the 1D log-intensity profile across the edge, judged
  against cast-shadow physics (BIDR):
  - a depth cap D_full = log(1 + D/A) per image;
  - sharp edges relative to the band width mean a full-depth shadow;
  - a thin cast shadow is a dark band.
- **Definitions:** METRICS.md "Edge-profile cue on the Sobel-base caches", items 1–7.
- **ISD source (setup item 1; read-only check):**
  - **How it is made:** the ViT ISD network (vit_12_linear.pth) runs on the linear image resized to 512 × 512
    (INTER_AREA). Its output is L2-normalised per pixel (model_utils.predict), resized back with INTER_LINEAR,
    renormalised (make_isd_and_logchroma.unit), and stored as unit × 65535 in float32.
  - **No magnitude:** on all 80 maps the per-pixel norm is 65535.00 ± 0.01. The network's pre-normalisation norm is
    discarded and was never stored. So the ISD map carries no magnitude and no full-shadow depth.
  - **The one existing annotation-free image-level shadow depth** is Phase 8d's Q2 ρ (edge_pipeline/cues.py
    point_steps / rho_fit):
    - points every 8 px on raw-step contours, with patch steps at ± 12 px along the L4 gradient;
    - ρ = the deeper component mean of a two-component Gaussian mixture over the darkening depths.
    - Its cache for the 80 is in codebase-prep-8a edge_pipeline/outputs/phase8d_rev/rho/ (SHA-256 of the 80 json
      hashes, sorted by name: `e0e423d47c1337cbf87128803e10c891d7e5a257bb8813a1de46161a5ea0eb6b`).
    - It is used here only as an information column beside D_full, never in a descriptor.
- **Annotations never feed a descriptor or D_full.** D_full is computed and written in a label-free step before any
  annotation file is opened.
- **Glossy pool flag:** split100.json `glossy_pool`.
- **Environment:** no scikit-learn in any env; the logistic regression is numpy with the scikit-learn default objective
  (L2, C = 1). Node is not installed, so the dataviz palette validator could not be run; the scatter uses the
  reference palette's validated categorical slots 1 and 2 plus a marker-shape encoding.
- **No decision rule. Stop and report.**

## 2026-12-11: Edge-profile cue: edge softness r and depth-near-cap |log q| carry signal (AUC about 0.65–0.77). The cap and polarity do not, and band shape points the other way (m pairs are the bands). D_full reads about 1.4× high (DIAGNOSTIC, DEVELOPMENT DATA, NO DECISION RULE; branch sobel-base)

- **Code:** edges/edge_profile.py and edges/tests/test_edge_profile.py (7 tests; commit 54a61f8, with Amendment 1);
  illumination_edge/edge_profile_run.py (this commit).
  - Only the 80 train + val images were read. The default, loss, weights and optimum are untouched.
- **Order kept:** dfull.json was written and hashed (`604ad189…`, 2026-12-11 19:52) before the labelled step opened any
  annotation file.
  - The pair step's argmax pixel equals the Sobel-base pairs.jsonl `at7` on every pair (gate).
  - The scatter plots were redrawn once, to fix a label collision; tables.md was byte-identical after the re-run.
- **Synthetic calibration (synth.json):**
  - steps: β 0.17–0.31;
  - equal-flank dark bands: β 0.90–1.00, polarity −1, W within 0.1 px of the band width for edges ≤ 2 px;
  - w_e: 1.6 px on a sharp step, 6.6 px on an 8 px penumbra (an underestimate, monotone);
  - r: 1.83 on a sharp step, 1.07 at 8 px.
- **D_full** (label-free): median 4.31 along n, range 2.16–6.96, no NaN. A median of 21,900 candidates per image; the
  top-decile cosθ cutoff has a median of 0.998.
- **D_full validation** against m_i, the median lit − dark along n over an image's i pairs:

  | scope | n | Pearson | Spearman | median D_full / m_i | Phase 8d \|ρ\| vs m_i (Spearman) |
  |---|---|---|---|---|---|
  | the 42 | 42 | 0.47 | 0.48 | 1.50 | 0.39 |
  | the 38 | 36 | 0.71 | 0.70 | 1.32 | 0.55 |
  | all 80 | 78 | 0.56 | 0.58 | 1.40 | 0.39 |

  - D_full ranks the images better than Phase 8d's ρ, but reads about 1.4× high. Glossy images read higher: a median
    ratio of 1.61 (17 images) against 1.38 (61 non-glossy).
  - Largest ratios: gade_surabhi_046 4.44 (m_i 1.10), adke_neel_074 3.69 (m_i 1.18, 9 i pairs), adke_neel_096 2.92
    (m_i 0.83), then four glossy images at 2.24–2.62, and amir_adnan_023, acharya_mrudula_039 and baskar_akilan_068
    at 2.22–2.34.
  - No i pairs: amir_adnan_069 and baskar_akilan_056. One i pair: visaria_keval_003.
- **Colour-ambiguous subset** (k = 7 cosθ ≥ the scope's median m cosθ):
  - i / m: the 42 1776 / 993; the 38 854 / 311; train 2108 / 990; val 525 / 314; val − 084 437 / 264.
  - Information, not registered: cosθ itself still has an i-vs-m AUC of 0.71–0.74 inside every subset.
- **AUC, i positive, oriented as BIDR predicts** (CI: image bootstrap):

  | score | the 42 | the 38 | train | val | val − 084 |
  |---|---|---|---|---|---|
  | −r (softer) | 0.765 [0.723, 0.804] | 0.692 [0.629, 0.747] | 0.757 | 0.679 [0.605, 0.751] | 0.712 [0.634, 0.779] |
  | +w_e | 0.471 [0.414, 0.530] | 0.588 [0.521, 0.657] | 0.527 | 0.480 | 0.531 |
  | +β (no prediction) | 0.231 [0.181, 0.279] | 0.166 [0.116, 0.223] | 0.197 | 0.293 | 0.262 |
  | −polarity, β ≥ 0.5 | 0.566 [0.509, 0.620] | 0.478 [0.378, 0.584] | 0.519 | 0.581 | 0.528 |
  | −\|log q\| | 0.701 [0.639, 0.762] | 0.642 [0.558, 0.717] | 0.697 | 0.625 [0.492, 0.741] | 0.589 [0.457, 0.709] |
  | −max(0, log q) | 0.509 [0.478, 0.539] | 0.512 [0.477, 0.548] | 0.508 | 0.526 | 0.522 |

  - **Subset medians, i against m:**
    - r: 1.47 / 1.76 (42), 1.51 / 1.75 (38);
    - β: 0.29 / 0.54 and 0.28 / 0.53;
    - q: 0.75 / 0.55 and 0.81 / 0.65.
  - **b pairs, reported separately:** medians r 1.63 / 1.59, β 0.38 / 0.34, q 0.88 / 0.84 (42 / 38). They lie between
    i and m, nearer to i.
- **Logistic bound** (fit on train, n 3098, none dropped; standardised):
  - coefficients: log r −0.603, w_e +0.065, β −0.732, β·polarity −0.016, log q −0.966, |log q| −1.557,
    intercept +0.992;
  - the same in original units: −2.4025, +0.0199, −3.2515, −0.0345, −1.9774, −3.4880, +4.0840.
  - AUC: train 0.844; val 0.721; val − 084 0.734; val ∩ the 42 0.726; val ∩ the 38 0.761.
- **Thin stratum** (β ≥ 0.5, W ≤ 8 px, uncensored; all pairs).
  - Shares are pol −1 / |log q| ≤ log 1.5 / q < 1/1.5 / BIDR-consistent:

    | scope | i (n) | i shares | m (n) | m shares |
    |---|---|---|---|---|
    | the 42 | 325 | .70 / .64 / .35 / .64 | 996 | .57 / .24 / .75 / .54 |
    | the 38 | 143 | .64 / .33 / .67 / .63 | 301 | .73 / .37 / .61 / .68 |
    | train | 292 | .63 / .46 / .53 / .57 | 1001 | .61 / .25 / .74 / .58 |
    | val | 176 | .77 / .68 / .31 / .75 | 296 | .59 / .34 / .65 / .56 |
    | val − 084 | 114 | .64 / .51 / .47 / .61 | 250 | .63 / .34 / .64 / .59 |

  - q > 1.5 is ≤ 3 % everywhere, for i and m alike.
  - Thin m bands have w_e of 6.2–6.9 px against W of 3.3–3.7 px. So the soft-and-shallow clause (w_e ≥ W/2) admits
    almost every shallow thin m band.
  - **Answer to the question:** in the 42, thin i bands are mostly dark and near the cap, while thin m bands are mostly
    shallow. In the 38 that does not hold: thin i bands are mostly shallow too, and thin m bands are dark as often as i.
    The registered consistency rule separates i from m by at most 0.19 (val) and is reversed in the 38.
- **Spot checks** (k = 7 argmax):
  - 070 t=1794176887209 (i, thin shadow): dark band, β 0.87, W 9.0, w_e 2.0, q 0.95, r 1.72. A textbook full-depth
    shadow.
  - 070 t=1794165897383 (b in annotations-v1.1): step, β 0.35, q 1.41, c 5.37. The profile runs into the car's dark
    underside.
  - 075 t=1794166422173 and t=1794166444532 (painted line): bright bands (polarity +1), β 0.86–0.88, q 0.58–0.61.
    They break the polarity rule.
  - 075 manhole seams (t=1794166135247, t=1794171588342, t=1794171590032): dark thin bands, W 1.9–2.6, q 0.53–0.84,
    r 1.78–2.16. They pass the registered rule: profile-wise they are ambient-occluded crevices.
  - 075 postbox (t=1794171617879, t=1794171635191): steps, β 0.28–0.30, q 1.01–1.32. An occlusion boundary that looks
    like a full-shadow step.
  - **084 upper rail line:**
    - i (51): every pair a thin dark band (polarity −1 100 %, β 0.86, W 4.0, q 0.81 [0.76, 0.84]).
    - m (49): polarity −1 24 %, band 57 %, q 0.70 [0.46, 0.94].
- **Outputs** (git-ignored; SHA-256), illumination_edge/outputs/edge_profile/:
  - dfull.json `604ad1894bd885c3e9f3d9d99dc056c6583df4d82f715da288c06f288f11149d`;
  - synth.json `4ace30bcd126d6f6cfba7890eb53dd52bf455667750a89aefba8e88bb6de280d`;
  - results.json `75678ab95910fe5222cf383f2229f312fb5f897e709421075c7dc8a788992391`;
  - pairs.jsonl `1c49424588b67ed51c63067bf8edb335a67ab4433a9dd7c2e888724d3698f200`;
  - tables.md `7847a2cae09efd43df57f347779793060ec9e3df895fa35dfea8ab254e27b886`;
  - scatter/scatter_{the42, the38, train, val, val_without_084, all80}.png `a60becf0…`, `9eebc53b…`, `11d2bf05…`,
    `3814553a…`, `f0856420…`, `4a1509b1…`;
  - spot/: 9 named-pair plots and the two 084 upper-rail-line grids. Their full hashes are listed in spot_hashes.txt
    `198ef7483d165f24e21381d3f6d9a5ea12520a0c8a70d4c1d3179a7497c210ee`.
- **Stopped.** No adoption, and nothing downstream changed.

## 2026-12-11: Edge-profile cue, rerun (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions and the adoption rule:** METRICS.md "Edge-profile cue, rerun", items 1–5.
- **The only adoption decision** is which full-shadow depth estimator items 2–5 use: the |v|-weighted KDE peak of log c
  (Silverman bandwidth, the owner's pick) or the first run's |v|-weighted 75th percentile.
  - It is decided on train only, by the registered rule: Spearman with the i-pair median ≥ the old one's, and median
    ratio in [0.8, 1.25].
  - Val is reported only.
- **Order:** both estimators are computed and dpeak.json is hashed before any annotation file is opened.
- **The decisive number** for "do the profile cues add to colour" is the val AUC of combined − colour only, with a
  paired image-bootstrap CI. No threshold is attached to it; it is reported.
- **Nothing here** changes the default, the loss, the weights or the optimum. **Stop and report.**

## 2026-12-11: Edge-profile cue, rerun: the old full-shadow estimator is kept; the profile cues add nothing to colour on val (+0.005, CI [−0.033, +0.038]); softness holds on steps; the gated band rule catches m but keeps few thin shadows (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/edge_profile.py `candidates` / `d_peak` (+ test), illumination_edge/edge_profile_v2.py.
  - dpeak.json was written and hashed (2026-12-11 21:35) before the labelled step.
  - Gates pass: the old estimator recomputed from the candidates equals dfull.json on 80 / 80, and every descriptor
    other than q equals the first run's pairs.jsonl.
- **D_peak** (label-free): median 3.92, range 1.47–7.40; prominence median 5.71.
- **Validation** (Spearman / median estimator ÷ reference):

  | scope | n | old vs i median | old vs i P75 | peak vs i median | peak vs i P75 |
  |---|---|---|---|---|---|
  | the 42 | 42 | 0.477 / 1.50 | 0.556 / 1.30 | 0.310 / 1.33 | 0.430 / 1.16 |
  | the 38 | 36 | 0.701 / 1.32 | 0.731 / 1.17 | 0.678 / 1.12 | 0.725 / 1.03 |
  | train | 59 | 0.657 / 1.37 | 0.712 / 1.22 | 0.588 / 1.21 | 0.663 / 1.09 |
  | val | 19 | 0.416 / 1.56 | 0.405 / 1.40 | 0.396 / 1.28 | 0.405 / 1.16 |
  | val − 084 | 18 | 0.441 / 1.58 | 0.420 / 1.40 | 0.434 / 1.32 | 0.432 / 1.16 |

- **Adoption (registered rule, train): D_peak is NOT adopted; D_old is kept.**
  - The Spearman condition fails: 0.588 < 0.657.
  - The ratio condition passes: 1.21 ∈ [0.8, 1.25].
  - D_peak is better calibrated (its ratio to the i-pair P75 is 1.03–1.16) but ranks images worse.
- **Five worst images** (|log(estimator ÷ i median)|), the same five for both estimators:
  - gade_surabhi_046: ×4.44 (old), ×4.75 (peak);
  - adke_neel_074: ×3.69 / ×3.42;
  - adke_neel_096: ×2.92 / ×2.85;
  - adke_neel_037 (glossy): ×2.62 / ×2.78;
  - visaria_keval_025 (glossy): ×2.46 / ×2.50.
  - Their peak prominence is 3.4–4.7, against a median of 5.7: prominence does not flag them.
- **Colour versus profile** (logistic, fit on all train i / m, n 4255, none dropped; val AUC [image-bootstrap CI]):

  | eval | pairs | n i / m | colour | profile | combined | combined − colour |
  |---|---|---|---|---|---|---|
  | val | all | 564 / 627 | 0.829 [0.780, 0.886] | 0.721 [0.653, 0.791] | 0.834 [0.779, 0.895] | **+0.005 [−0.033, +0.038]** |
  | val − 084 | all | 467 / 527 | 0.844 | 0.740 | 0.861 | +0.017 [−0.010, +0.047] |
  | val ∩ 42 | all | 389 / 451 | 0.827 | 0.713 | 0.831 | +0.004 [−0.045, +0.050] |
  | val ∩ 38 | all | 175 / 176 | 0.850 | 0.745 | 0.866 | +0.015 [−0.039, +0.066] |
  | val | strict | 413 / 194 | 0.705 [0.584, 0.830] | 0.720 | 0.756 | +0.052 [+0.002, +0.104] |
  | val − 084 | strict | 340 / 183 | 0.762 | 0.736 | 0.807 | +0.045 [−0.007, +0.106] |
  | train (in-sample) | all | 2275 / 1980 | 0.827 | 0.839 | 0.900 | +0.073 [+0.054, +0.093] |

  - **Combined coefficients** (standardised / original units): log θ +0.250 / +0.224; log d_perp −1.696 / −1.503;
    log r −0.363 / −1.396; β −0.660 / −2.821; log q −0.136 / −0.249; |log q| −1.356 / −2.669; intercept +0.257 /
    −0.924.
    - Colour only: log θ −1.289, log d_perp −0.377. In the combined model the sign of log θ flips: log d_perp ≈ log|v|
      + log sin θ, and the profile features take up |v|.
  - **The strict subset is not colour-blind:** θ ≤ α holds for 80 % of i and 37 % of m pairs, and colour still has a
    val AUC of 0.705 inside it (0.762 without 084).
- **Softness:**
  - ρ(log r, β) = +0.47 to +0.54 in every scope: band-like profiles read sharper.
  - −r AUC on steps only (β < 0.5): 0.765 [0.716, 0.812] (42), 0.687 [0.610, 0.752] (38), 0.742 (train), 0.715 (val),
    0.716 (val − 084). **Softness is real on steps.**
  - On bands: 0.697 (42), 0.392 [0.310, 0.487] (38, reversed), 0.560 (val).
- **Thin bands** (β ≥ 0.5, W ≤ 8), tolerance 1.5. Shares shadow-consistent i / m; the gated rule's thin-i recall and
  thin-m catch:

  | scope | thin i / m | consistent i / m | gated recall i [CI] | gated catch m [CI] |
  |---|---|---|---|---|
  | the 42 | 325 / 996 | 0.48 / 0.13 | 0.48 [0.27, 0.68] | 0.87 [0.84, 0.90] |
  | the 38 | 143 / 301 | 0.23 / 0.25 | 0.23 [0.14, 0.34] | 0.75 [0.69, 0.82] |
  | train | 292 / 1001 | 0.30 / 0.15 | 0.30 | 0.85 |
  | val | 176 / 296 | 0.57 / 0.19 | 0.57 [0.21, 0.81] | 0.81 [0.74, 0.87] |
  | val − 084 | 114 / 250 | 0.33 / 0.19 | 0.33 [0.14, 0.51] | 0.81 [0.73, 0.87] |

  - No band prior: recall 1, catch 0. Ungated: recall 0, catch 1.
  - At tolerance 1.25 / 2 (all 80): consistent i 0.21 / 0.56, m 0.09 / 0.29.
- **Spot checks** (D_old adopted, so the descriptors, q and the plots equal the first run's; spot_hashes.txt is
  identical):
  - 070 thin shadow: W 9.0, so it is **not** in the thin stratum. It is shadow-consistent (q 0.95), and strict
    (θ 0.84° < α 2.48°).
  - Manhole seam t=1794166135247: thin and shadow-consistent, so the gated rule would keep it as illumination. The
    other two seams fail on q (0.53, 0.65).
  - The painted lines fail on polarity.
  - Postbox t=1794171635191: consistent (q 1.32), but a step, not thin.
  - **084 upper rail line:**
    - i: 51 / 51 thin and consistent (q 0.81).
    - m: 10 % consistent; median θ 19.2° against 7.0° for i.
- **Outputs** (git-ignored), illumination_edge/outputs/edge_profile_v2/:
  - dpeak.json `472a90e51220b0d33aba054b72d0b74d47cda1c2a697d015452024fd77216141`;
  - results.json `cdfd40f5d2b99e1463e7b68ef001d45a30001f397223105b94643be7c845322c`;
  - pairs.jsonl `7fabd4cb5d282ce5b826f698fa00d08489f5d0ecb6112da5ee97f5ec1ec07b56`;
  - tables.md `d9c1c0cfef832e5d11b108fae5825553c8bbc1e1b9409d916a61a8b1a30db309`;
  - spot_hashes.txt `198ef7483d165f24e21381d3f6d9a5ea12520a0c8a70d4c1d3179a7497c210ee`.
- **Stopped.** Nothing downstream changed.

## 2026-12-11: Signed lightness cue (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Idea:** a pure lightness change lies along g, at angle α from the ISD n, toward the projected grey axis u. A shadow
  lies along n. Oriented bright minus dark (v·n ≥ 0), a lightness edge lands at ℓ ≈ +1 and a shadow at 0. θ and
  d_perp are blind to that direction and sign.
- **Definitions, models, decision summary:** METRICS.md "Signed lightness cue on the Sobel-base caches", items 1–5.
- **No adoption decision in this run** (owner). The decision summary has a fixed primary (Δ colour + signed − colour,
  val strictly ambiguous subset) and secondary (all val pairs), each with Δ, its paired CI and the threshold table.
  The owner decides after reading it.
- **Sampling choice for the tangent-averaged variant:** nearest-neighbour remap. The sign of v is arbitrary per pixel,
  and bilinear mixing could cancel opposite-signed vectors.
- **Nothing here** changes the default, the loss, the weights or the optimum. **Stop and report.**

## 2026-12-11: Signed lightness cue: it adds nothing measurable to colour (primary Δ +0.002, CI [−0.006, +0.012]); nothing adopted (none was to be decided in this run) (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/signed_lightness.py and its tests (26 pass; commit 863db78), illumination_edge/signed_lightness_run.py
  (this commit).
- **Gates:**
  - the colour baseline's val AUC on all val pairs reproduces 0.829 (0.82936);
  - θ recomputed from the cache equals the rerun's to within 5.1e-8;
  - no pair has sin α < 1e-6 (0 NaN);
  - |ℓ| > 3 (clipped for the models): i 1.6 %, m 16.9 %, b 2.4 %.
- **Decision summary** (Δ = colour + signed − colour; thresholds read as point ≥ t / CI low ≥ t / share of resamples
  ≥ t):

  | comparison | n i / m | Δ | CI | t = 0 | t = 0.01 | t = 0.02 | t = 0.03 | t = 0.05 |
  |---|---|---|---|---|---|---|---|---|
  | **primary: val, strict** | 413 / 194 | +0.0021 | [−0.006, +0.012] | Y / n / 0.69 | n / n / 0.06 | n / n / 0.00 | n / n / 0.00 | n / n / 0.00 |
  | secondary: val, all | 564 / 627 | −0.0015 | [−0.011, +0.009] | n / n / 0.42 | n / n / 0.01 | n / n / 0.00 | n / n / 0.00 | n / n / 0.00 |
  | primary, val − 084 | 340 / 183 | +0.0067 | [−0.000, +0.014] | Y / n / 0.97 | n / n / 0.16 | n / n / 0.00 | n / n / 0.00 | n / n / 0.00 |
  | secondary, val − 084 | 467 / 527 | +0.0039 | [−0.003, +0.010] | Y / n / 0.88 | n / n / 0.03 | n / n / 0.00 | n / n / 0.00 | n / n / 0.00 |

  - **Nothing is adopted;** by registration no adoption decision is made in this run.
- **AUC, val:**
  - all pairs: colour 0.829, colour + signed 0.828, interaction 0.837 (+0.008 [−0.027, +0.042]);
  - strict subset: 0.705 / 0.707 / 0.757 (interaction +0.052 [+0.003, +0.105]).
  - val ∩ the 42 and val ∩ the 38 behave the same way (signed − colour −0.003 to +0.002).
- **Univariate, strict subset:** −ℓ AUC 0.68 (42), 0.68 (38), 0.65 (val); −c_out 0.63, 0.66, 0.57.
- **ℓ medians, strict subset (all 80):** i 0.10 [IQR −0.15, 0.42]; m 0.47 [0.11, 0.73]; b 0.23.
  - On all pairs: i 0.13, m 0.87, b 0.29.
- **α terciles** (per-image median α; cuts 4.70°, 7.19°), Δ on val all:
  - lowest +0.005 [−0.006, +0.012] (10 images);
  - middle +0.012 [−0.003, +0.033] (5);
  - highest −0.016 [−0.025, +0.003] (5).
  - The predicted rise with α is not seen. taiwei_cui_084 (α 8.3°) is in the highest tercile.
- **Coefficients, colour + signed** (standardised / original units): log θ −1.034 / −0.925; log d_perp −0.387 /
  −0.343; ℓ −0.291 / −0.241; c_out −0.411 / −4.954; intercept +0.126 / −3.122.
  - Colour only: log θ −1.289 / −1.154, log d_perp −0.377 / −0.334, intercept +0.209 / −3.950.
- **Tangent-averaged variant:**
  - val all: 0.834 → 0.832 (Δ −0.002 [−0.014, +0.011]);
  - val strict: 0.708 → 0.710 (+0.003 [−0.009, +0.014]).
- **Spot checks** (ℓ at x):
  - painted line: +0.44 and +0.34 (not ≈ 1);
  - postbox: +0.42 and +1.00;
  - seams: +0.25, +0.82 and +0.78;
  - 070 thin shadow: −0.35 (α 2.4°);
  - 070 b: +0.06, with the largest c_out of the set (0.13).
  - **084 upper rail line:** i ℓ median 0.76 [0.57, 0.94], θ 7.0° at α 6.6°: the handrail shadow reads as a lightness
    edge. m ℓ 0.66 [−4.76, 1.58].
- **Reading (mine):**
  - ℓ = sin ε / sin α for an ISD error ε. Where α is a few degrees, an ISD error of about 1° moves ℓ by about 0.3–0.4.
    That is the size of the i–m separation in the strict subset, so the signed cue is swamped by ISD error.
  - θ and d_perp already carry what ℓ separates.
- **Outputs** (git-ignored), illumination_edge/outputs/signed_lightness/:
  - results.json `569904972d8a3eb9f9250fc2001bcb91b59c01860ab6e20408bc7c977a554729`;
  - pairs.jsonl `e54041f512258332a00a67b01f0ae965e749153548fb5fba03a0b8ad7450f9a5`;
  - tables.md `b0f5214b7fc3846060597ccb4e61d7d0dec29320b66a8f30ef80f41fdda47f9b`.
- **Stopped.** Nothing downstream changed.

## 2026-12-11: Image-recalibrated ISD and texture continuity (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions:** METRICS.md "Image-recalibrated ISD and texture continuity", items 1–8.
- **Co-primary comparisons, fixed now,** on the val strictly ambiguous subset: **A.** recal − colour; **B.** colour +
  texture − colour. Secondary: the same on all val pairs. Both again without 084.
- **Nothing is adopted in this run.**
- **Choices of mine, registered:**
  - the image's map ISD is the component-wise median of the per-pixel map, normalised;
  - the relative mode density uses a ≤ 2000-candidate subsample (rng 0);
  - the mean shift stops below a 1e-9 rad step (≤ 1000 iterations);
  - the local map is a bilinear blend of tile modes on the tile-centre grid;
  - geometry-covered is geom_v1_1 `w` < 0.5 at the argmax pixel (the project's `edge_thr`);
  - texture uses cv2.Sobel with scale 1/8 on the 0.5-px residual grid; the angle is mod 180°.
- **Order:** isd_emp.json is written and hashed before any annotation file is opened.
- **Nothing here** changes the default, the loss, the weights or the optimum. **Stop and report.**

## 2026-12-11: Image-recalibrated ISD and texture continuity: recalibration hurts overall (A −0.19 on the val strict subset) but fixes 084's map; texture adds nothing (B +0.002); nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/isd_recal.py, edges/texture.py and their tests (5 pass; commit ccf2c60);
  illumination_edge/isd_texture_run.py.
  - isd_emp.json was hashed (22:43) before the labelled step.
  - The colour baseline reproduces val AUC 0.82936. No feature is non-finite on any i or m pair.
- **Empirical ISD (label-free):**
  - n_emp moved a median of 3.8° from the median map ISD (max 8.3°); every mean shift had support.
  - **Flags:** moved > 5° on 23 images; toward grey (by > α/2) on **49 of 80**; both on 21.
  - The median α is 6.2° (map) against 1.6° (n_emp) on the grey-flagged images, and 5.0° against 3.9° on the rest.
- **ISD validation** (median angle to the i-pair ISD, in degrees):

  | scope | map median | map at i points | n_emp | local |
  |---|---|---|---|---|
  | the 42 | 1.32 | 1.27 | 2.56 | 1.62 |
  | the 38 | 1.51 | 1.57 | 2.27 | 1.84 |
  | train | 1.52 | 1.56 | 2.60 | 1.70 |
  | val | 1.21 | 1.17 | 2.27 | 1.22 |

  - n_emp is closer than the map on only 27 of 78 images.
  - **Where the map is off by > 3° (16 images), n_emp is closer on 12.** Examples: 084 4.59 → 0.74 (local 0.57);
    baskar_akilan_013 4.55 → 0.40; adke_neel_074 4.06 → 0.11; adke_neel_096 9.20 → 1.84; amir_adnan_080 3.74 → 0.76.
  - **Where the map is good, n_emp locks toward grey.** Examples: gade_surabhi_003 2.05 → 8.42; visaria_keval_094
    0.67 → 7.73; amir_adnan_005 0.42 → 7.20.
  - The i-pair ISD's own α has a median of 4.3° on the grey-flagged images: between the map's 6.2° and n_emp's 1.6°.
- **Decision summary** (Δ, CI; then point / CI-low / share at t = 0 and 0.01):
  - **A, recal − colour:**
    - co-primary, val strict: **−0.191 [−0.334, −0.049]**, n/n/0.00 at t = 0;
    - secondary, val all: −0.079 [−0.166, −0.018];
    - without 084: −0.256 [−0.369, −0.134] and −0.118 [−0.191, −0.058].
  - **B, colour + texture − colour:**
    - co-primary, val strict: **+0.0022 [−0.005, +0.009]**, Y/n/0.75 at t = 0 and n/n/0.01 at 0.01;
    - secondary, val all: +0.0023 [−0.002, +0.008];
    - without 084: +0.0034 [−0.002, +0.010] and +0.0044 [+0.001, +0.009]. The last is the only CI above 0; every
      share at t = 0.01 is ≤ 0.03.
- **Information models (val):**
  - local recal: −0.083 all, −0.167 strict;
  - recal + texture + profile: −0.049 all, +0.009 strict (train in-sample +0.037 / +0.127).
- **Univariate, strict subset (all 80):**
  - −θ 0.716, −θ_emp 0.463, −θ_loc 0.491;
  - −T_E on steps 0.595, on bands 0.379; −T_O on steps 0.596, on bands 0.430.
  - −T_E on steps differs by set: 0.535 (42) against 0.739 (38).
- **Geometry-covered** (w < 0.5 at x), all pairs:
  - i 0.185 / 0.075 (42 / 38); m 0.316 / 0.523; val i 0.223, m 0.415;
  - the strict subset is similar.
  - 084 upper rail line: i 0.90 and m 0.90 covered. Wall cast shadow: i 0.00, m 1.00.
- **Noise check:** Spearman(T_E, the darker window's mean b) on i pairs is +0.16 (42) and −0.09 (38). There is no
  consistent dark-side noise effect.
- **Coefficients** (standardised):
  - colour: log θ −1.289, log d_perp −0.377;
  - recal: log θ_emp −0.625, log d_perp_emp −0.011;
  - colour + texture: log θ −1.327, log d_perp −0.323, T_E −0.042, T_O −0.128.
  - Original units are in tables.md.
- **Degenerate T_E:** two 075 m pairs (t=1794171617879, t=1794166351099) have one flat flank window (E ≈ 0, a clipped
  region). T_E is about 32 instead of NaN, because the registered NaN rule is for E exactly 0.
- **Spot checks:**
  - 075 painted lines: θ_loc 0.19° / 0.54°, so the local map makes them look like shadows. T_E 1.3 / 2.7.
  - 070 thin shadow: θ 0.84 → θ_emp 1.68, θ_loc 2.02. T_E 2.27 (the dark side is 10× rougher).
  - 084 upper rail line: i θ 7.0 → θ_emp 2.3 / θ_loc 2.0, m about 19 throughout. **The recalibration fixes 084's
    handrail shadows.**
- **Outputs** (git-ignored), illumination_edge/outputs/isd_texture/:
  - isd_emp.json `cd9ea9d98846c06ca716aaa8ac0003b820e420a23abf7dcf28180377d48024d3`;
  - results.json `9b81bf4956dcd8bb6efe3567467621625f8d2eb9aacbddcb134039f3db9133ae`;
  - pairs.jsonl `fc7f4bd34d94952bf067ed48d0418c4b8e4bceb2bedd82225d06656d8baf2e5a`;
  - tables.md `2cc242977d73485aeaf97bed2c34d337a383a8e74319467fc6e8518062ecfab9`.
- **Stopped.** Nothing adopted; nothing downstream changed.

## 2026-12-11: Shadow-selective ISD recalibration (owner, generalising Maxwell et al. 2019 §3.2; REGISTRATION, before any labelled computation; branch sobel-base)

- **Why a retry:** the last mean shift ran on the strongest edges near the map ISD, which are mostly lightness and
  material edges, and locked toward grey on 49 of 80 images. This version selects shadow-like candidates first: soft,
  uniform-flanked steps darker in every channel, away from grey, within 5° of the map.
- **Definitions, filter values and the primary comparison:** METRICS.md "Shadow-selective ISD recalibration",
  items 1–6.
  - **Primary:** selective − colour on all val pairs.
  - **Secondary:** the same on the val strictly ambiguous subset.
  - **Nothing is adopted.**
- **Choices of mine, registered:**
  - the edge-centre tie rule (> behind, ≥ ahead along e);
  - the weighted median for the start;
  - D_sel = NaN under fallback;
  - the cap as a 5° rotation toward the estimate;
  - **the correction applied as a rotation of the per-pixel map** (n_map → n_sel). Fallback images then keep the
    baseline features exactly, so every change comes from images actually corrected. The last run's global form is
    reported as information.
  - In the local variant the near-grey rule applies image-wide.
- **Order:** shadow_isd.json is written and hashed before any annotation file is opened.
- **Nothing here** changes the default, the loss, the weights or the optimum. **Stop and report.**

## 2026-12-11: Shadow-selective ISD recalibration: it falls back on 60 of 80 images and, where it applies, mostly moves the ISD away from the i-pair ISD; primary Δ +0.002 [−0.000, +0.006]; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/shadow_isd.py and its tests (5 pass; commit 6622ffd); illumination_edge/shadow_isd_run.py.
  - shadow_isd.json was hashed (23:12) before the labelled step.
  - The colour baseline reproduces val AUC 0.82936.
- **Unit-test finding** (the test was loosened, documented): with h = 0.15, a lightness cluster 6.5° from the shadow
  direction at |Δ| ≈ 1.2 lies inside one bandwidth and pulls the mode by about 0.7°. h separates the two only for
  deeper steps (about 2h = 0.3 at |Δ| ≈ 3).
- **Candidates** (medians per image):
  - 216,000 edge centres, subsampled to 20,000;
  - F1 5,795; F2 1,343; F3 117; F4 84; F5 **26.5**.
- **Fallback on 60 of 80 images:** 37 too few candidates, 16 map near grey (≤ 3.1°), 7 inlier share < 0.3.
  - The 20 corrections are 0.17–3.32° (median 0.94°); none hit the 5° cap.
  - **084 falls back** ("too few candidates": F3 leaves 6 and F5 leaves 1), so its 5.8° map error stays.
- **Candidate selectivity at the pairs' argmax** (share passing edge centre + F1–F3; soft-weighted in brackets):
  - the 42: i 0.138 (0.074), m 0.047 (0.010), b 0.040;
  - the 38: i 0.067 (0.034), m 0.051 (0.008), b 0.060;
  - val: i 0.092 (0.050), m 0.041 (0.005).
  - The filters prefer i, by 3× in the 42 and 1.3× in the 38. Softness weighting raises that to about 7× and 4×. But
    they pass ≤ 14 % of i pairs.
- **ISD error** (median angle to the i-pair ISD; improved / worsened against n_map):

  | scope | map | selective | 2D | local |
  |---|---|---|---|---|
  | all 80 | 1.50 | 1.68 (6 / 14) | 1.57 (10 / 15) | 1.61 (37 / 41) |
  | the 42 | 1.32 | 1.23 (6 / 9) | 1.12 (10 / 10) | 1.47 (21 / 21) |
  | the 38 | 1.51 | 1.82 (0 / 5) | 1.80 (0 / 5) | 1.76 (16 / 20) |
  | val | 1.21 | 1.41 (0 / 2) | 1.21 (1 / 3) | 1.59 (9 / 10) |

  - Map off (> 3°, 16 images): selective 2 / 2. Map ok: 4 / 12.
  - **Information, not registered:** against the per-pixel map at the i points (median 1.49°), the selective
    correction improves 4 and worsens 16 of the 20 corrected images (median change +0.55°). The local variant
    improves 4, worsens 17 and leaves 57 equal.
  - Item 3's local column is compared with the image-median map, so in fallback images it partly measures
    per-pixel against median map.
- **The three images that locked toward grey last run** (gade_surabhi_003, visaria_keval_094, amir_adnan_005) fall
  back here and stay at the map's 2.67° / 0.66° / 0.44°. Last run they reached 8.42° / 7.73° / 7.20°.
- **Full-shadow depth** (the 20 corrected images):
  - D_sel against the i-pair median: Spearman 0.25, median ratio 1.03;
  - D_old on the same images: 0.63, 1.57.
  - Against the i-pair P75: D_sel 0.35 / 0.94; D_old 0.63 / 1.39.
  - D_sel is calibrated but ranks the images poorly (n 20; val has only 2).
- **Decision summary** (selective − colour; then point / CI-low / share at t = 0 and 0.01):
  - **primary, val all: +0.0019 [−0.000, +0.006]**, Y/n/0.81 and n/n/0.00;
  - secondary, val strict: +0.0044 [−0.002, +0.016], Y/n/0.73 and n/n/0.12;
  - without 084: +0.0017 [−0.001, +0.006] and +0.0030 [−0.004, +0.014].
  - Map split (val): map off (4 images, no corrections) +0.0001; map ok (16) +0.0019 [−0.001, +0.007].
- **Information models (val all / strict, minus colour):** 2D +0.001 / +0.008; local +0.001 / +0.002; global −0.007 /
  −0.000; colour + depth (q_sel) −0.000 / +0.007.
- **Coefficients** (standardised): selective log θ_sel −1.333, log d_perp_sel −0.384 (colour: −1.289, −0.377).
- **Spot checks:** every named 075 and 070 pair is in a fallback image (075 too few candidates; 070 map near grey),
  so θ_sel = θ. The 084 groups are unchanged.
- **Outputs** (git-ignored), illumination_edge/outputs/shadow_isd/:
  - shadow_isd.json `c4d1661a0bcf82b1192cd0f31c1ae2f6f320ebe68edb3bcca99cc4aad83694f9`;
  - results.json `03a777ac02378b1d6277a138c32ca50b59dd874aba5ccc0b2547df9c8f80c6d9`;
  - pairs.jsonl `57fa018939b41bf571d1d139580c08c397745853109227e28b1343f8a0198795`;
  - tables.md `147cfdfed442c320b90163ef7431f58bcf451da8c5381ea4e03699209cabb223`.
- **Stopped.** Nothing adopted; nothing downstream changed.

## 2026-12-11: Three uses of α (owner, after Maxwell et al. 2019; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions, value grids and comparisons:** METRICS.md "Three uses of the ISD-to-grey angle α", items 0–5.
  - 60 lightness-channel settings: ρ ∈ {1.1, 1.25, 1.5, 2.0, 3.0} × leak guard k ∈ {0, 1, 2, 3} × refusal floor ∈
    {2.0°, 3.1°, 4.0°}.
  - **No setting is picked in this run.** Any later choice is made on train and confirmed on val.
- **Read-only findings, registered as context:**
  - **The material detector cannot see a pure lightness edge where tan α ≤ 0.06 (α ≤ 3.43°).** Its in-plane gap
    d_mu − 0.06·|d_par| is then ≤ 0. At α = 6° an untextured lightness edge needs c > 1.33 log units to pass lo = 2.
  - The lightness channel is OR-ed into the released material mask m1, just before the 2 px subtraction.
  - SAM 2.1 label maps exist for all 80 images (Phase 8i, codebase-prep-8a); the training branch's SAM partitions
    cover the 60 train images only.
  - Configuration 3's per-pair optimum grades exist for the 60 train images only (snapshot_60.json).
- **Choices of mine, registered:**
  - ε0 = 1.5205° (train only, from the shadow-ISD run's validation table);
  - shares are ratios of sums over images;
  - the depth channel is depth_w_net < 0.5, bilinearly upsampled;
  - a SAM boundary is a 4-neighbour label change;
  - the reading rule for "failures concentrate at low α".
- **Nothing here** changes the frozen default, the loss, the weights or the optimum. **Stop and report.**

## 2026-12-11: Three uses of α: the α-scaled lightness channel fires on noise and costs i recall at every setting; low α concentrates material failures in the 42 (Spearman −0.43) but not cleanly; nothing picked (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/lightness_channel.py and its tests (3 pass; commit 9f4aaa2); illumination_edge/alpha_run.py.
  - Gate: F == raw & ~(dist_to(M1) ≤ 2) on 80 / 80.
- **Lightness channel** (all edge centres, median 216,000 per image):
  - **It fires everywhere:** median calls per image range from 31,600 (ρ 3, k 3) to 117,000 (ρ 1.1, k 0).
  - The cause: c_imp divides by sin α. At α ≈ 6° a 0.01 log-unit flank difference along u reads as c_imp ≈ 0.1 ≥
    ln 1.1, and the registered rule has no edge-strength floor.
- **Results** (train / val, non-refused, floor 3.1°; shares in %):

  | setting | recovered misses | new false material | Δ i recall | Δ m false-relaxation |
  |---|---|---|---|---|
  | ρ 1.1, k 0 | 96.9 / 97.4 | 92.9 / 93.0 | −52.3 / −57.3 | −35.2 / −32.5 |
  | ρ 1.5, k 2 | 83.7 / 90.8 | 69.5 / 70.1 | −16.8 / −30.4 | −26.7 / −25.6 |
  | ρ 3.0, k 3 | 49.4 / 66.0 | 31.5 / 40.0 | −7.6 / −19.3 | −17.6 / −18.7 |

  - Every one of the 60 settings lowers i recall with a CI below 0, on train and on val.
  - **Frontier:** 16 of 20 (ρ, k) are not dominated on train at floors 2.0 and 3.1, and 14 at 4.0. It is a monotone
    trade-off with no knee.
  - At ρ 1.5, k 2, floor 3.1: the 42 −21.8 / −25.9, the 38 −12.6 / −28.6, val − 084 −20.2 / −27.8 (Δ recall /
    Δ false-relaxation).
  - **084:** its handrail i pairs read c_imp = 11.1 (median; the map ISD is 5.8° off), so the channel erases them: F
    crosses 0.82 of them, F new 0.00.
- **"Don't know" flag** (α_img < floor): 5 / 16 / 20 images at 2.0 / 3.1 / 4.0°. The full table is in tables.md.
  - Floor 3.1°: adke_neel_026, adke_neel_099, baskar_akilan_004, visaria_keval_018, visaria_keval_017,
    baskar_akilan_051, baskar_akilan_068, taiwei_cui_070, adke_neel_008, taiwei_cui_079, adke_neel_028,
    gade_surabhi_013 (glossy), amir_adnan_066, acharya_mrudula_094, gade_surabhi_046, amir_adnan_096. That is 9 from
    the 38 and 7 from the 42; 6 are val.
- **Fallback evidence on the flagged images** (floor 3.1°; shares crossed, m / i):
  - depth channel 0.112 / 0.016;
  - geometric weight w < 0.5: 0.531 / 0.179;
  - SAM boundary 0.704 / 0.381;
  - any of the three: 0.820 / 0.497;
  - existing material M1: 0.551 / 0.104.
- **By α** (frozen default; physics cuts < 3.1 / 3.1–6 / ≥ 6°):

  | measure | < 3.1° | 3.1–6° | ≥ 6° |
  |---|---|---|---|
  | i recall | 92.9 | 96.6 | 91.6 |
  | m false-relaxation | 49.0 [42.7, 55.9] | 59.6 [49.0, 69.3] | 40.4 [35.3, 45.8] |
  | colour AUC (all) | 0.758 | 0.818 | 0.858 |
  | configuration 3 m fail at τ 0.10 (train) | 0.814 | 0.845 | 0.682 |

  - Terciles (cuts 4.70°, 7.20°): m false-relaxation 56.4 / 47.3 / 38.5; colour AUC 0.796 / 0.807 / 0.876.
  - Spearman(α_img, m false-relaxation): all 80 −0.302 [−0.499, −0.086]; the 42 −0.431 [−0.650, −0.175]; the 38
    −0.243 [−0.553, +0.107].
  - **Registered reading:** holds on all 80 (the lowest group exceeds the highest, and the CI is below 0). It is not
    monotone: the middle group is highest. In the 38 the CI includes 0.
- **Spot checks:**
  - 075 painted lines: c_imp −0.04 and +0.23.
  - Postbox: +4.13 and +3.73 (called at every ρ). Two seams: +1.19 / +1.25 (called); the third: 0.00.
  - 070 thin shadow: c_imp −0.08 at x, but crossed by calls from nearby centres. 070 b: −7.63.
- **Outputs** (git-ignored), illumination_edge/outputs/alpha/:
  - results.json `203f6090c8f4c3f29a1e5843d4b5f8f97822d9a1eb921afe8d8369389ddd0bd4`;
  - pairs.jsonl `541b91f753d32c7961ea039d5ba55f52fe6bc28bda100f014b580775c1e981b5`;
  - tables.md `5b4b565942274f48866e6d8282ff055ec50a31e4b8faa78e4159c4ea0ef17d55`;
  - alpha_vs_m_false_relax.png `5ab9fc189d7903d7b286fcd2df641d30f6993c8eec1b9c66bd7c5c1f7ae90963`;
  - cimp/ (80 npz: the per-centre c_imp and guard ratio).
- **Stopped.** No setting picked; nothing downstream changed.

## 2026-12-11: Material-detector ISD allowance sweep (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions, grids, stage rule and readouts:** METRICS.md "Material-detector ISD allowance sweep", items 0–5.
- **The sweep:** the cone factor a = tan φ (φ ∈ {1.0, 1.5, 2.0, 2.5, 3.0, 3.43}°) and the hysteresis scale
  h ∈ {1.0, 1.25, 1.5}. All new masks go to outputs/cone_sweep/; frozen files and caches are untouched.
- **Choices of mine, registered:**
  - the current point uses a = 0.06 exactly (tan 3.43° = 0.05994 would not reproduce the default);
  - h scales the coarse lo / hi and the fine lo only. H29's skip threshold 8.0 stays (it is not one of the three);
  - H35-SB stays fully frozen (its own D uses a = 0.06, τ = 2);
  - the strengths are computed once per (image, a) and reused for every h.
- **Parity gate first;** any mismatch stops the run.
- **No setting is picked.** Stop and report.

## 2026-12-11: Material-detector ISD allowance sweep: narrowing the cone trades i recall for m false relaxation at about 1 : 2 at φ 2–2.5°, about 1 : 1 at φ 1°; raising h only adds false relaxation; the changes do not localise by α or ISD error; nothing picked (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** illumination_edge/cone_sweep.py and cone_sweep_eval.py (commits ccb95d5 and the eval commit).
- **Parity:** at a = 0.06 and h = 1, the H29 material, the released material and the illumination equal the frozen
  runner's bit for bit on **80 / 80**.
- **Timing:** one image end to end takes 11.1 s (median; single thread): strengths 6.8 s, thresholds 0.24 s,
  H35-SB 4.1 s.
  - The full-grid estimate was 11.4 min with 16 workers, under 45 min, so **the full 18-setting grid ran instead of
    stages 1–2**.
  - Actual wall time: 11.5 min.
- **Downstream changes** (percentage points, Δ i recall / Δ m false-relaxation; h = 1.0):

  | φ | train | val | val − 084 | the 42 | the 38 |
  |---|---|---|---|---|---|
  | 1.0° | −6.1 / −6.7 | −4.4 / −4.5 | −5.1 / −4.9 | −6.6 / −6.0 | −3.9 / −6.8 |
  | 1.5° | −3.8 / −5.2 | −2.3 / −4.8 | −3.4 / −5.3 | −3.9 / −5.2 | −2.7 / −4.8 |
  | 2.0° | −2.1 / −3.9 | −0.9 / −3.5 | −1.5 / −3.6 | −1.9 / −4.2 | −1.8 / −2.4 |
  | 2.5° | −1.0 / −2.4 | +0.2 / −2.2 | −0.2 / −2.5 | −0.9 / −2.6 | −0.5 / −1.8 |
  | 3.0° | −0.7 / −1.1 | +0.0 / −0.8 | +0.0 / −0.8 | −0.5 / −1.4 | −0.7 / +0.0 |
  | 3.43° | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

  - The CIs are in tables.md. On val the Δ false-relaxation CI excludes 0 for φ ≤ 2.5°; the Δ recall CI excludes 0
    only at φ 1.0°.
- **Material level** (train, h = 1):
  - recovered misses: φ 1.0 24.5 %, 2.0 15.1 %, 2.5 9.6 %;
  - new false material: 15.3 %, 6.1 %, 3.5 %.
  - Most recovered crossings do not remove a relaxing step pixel: the downstream gain is far smaller than the
    recovered share.
- **Hysteresis scale** h = 1.25 / 1.5 shrinks the material (median 15,056 px → 12,542 / 10,709 at φ 3.43°). It adds
  m false relaxation (+2.2 / +3.9 train), for little recall (+0.5 / +1.1).
- **Train frontier** (11 settings): φ 1.0, 1.5, 2.0, 2.5, 3.0 and 3.43 at h 1; φ 1.0 and 1.5 at h 1.25; φ 3.43
  at h 1.25; φ 3.0 and 3.43 at h 1.5. Val is in tables.md. **No setting is picked.**
- **Localisation (h = 1):**
  - Spearman(per-image Δ m false-relaxation, α) is +0.02 to +0.12 across φ (every CI spans 0).
  - Spearman(per-image Δ i recall, map ISD error) is −0.10 to +0.11 (every CI spans 0).
  - The gains are not concentrated at α > φ, and the losses are not concentrated where the map ISD is off.
  - At φ 2.0°: α < 3.1° −1.8 / −3.4; map off > 3° −0.9 / −1.7; 084 +2.1 / −3.0.
- **Spot checks** (h = 1):
  - the 075 painted lines are never crossed by the material detector, at any φ;
  - postbox t=1794171617879 is crossed at φ 2.0–3.0° (its illumination removed), but not at 1.0–1.5° or 3.43°;
  - seam t=1794166135247's illumination is removed at φ ≤ 2.0°;
  - postbox t=1794171635191's illumination is removed at φ ≤ 2.5°;
  - the 070 thin shadow is unchanged (the raw step misses it); 070 b is unchanged;
  - 084 upper rail line: i F 0.82 → 0.84–0.88, m F 0.27 → 0.22–0.24.
- **Region outcomes (item 4): skipped.** Rebuilding regions needs export_fields per setting. Its gate is bit-equality
  with the frozen run_image, which a changed detector fails by design. The regions-v1 bundle would then follow. Not
  cheap, and it would mean changing gate code.
- **Outputs** (git-ignored), illumination_edge/outputs/cone_sweep/:
  - parity.json `bd2c8b9f9f486642d1c1a4dc95ea9bd3f390d4d4aad1390e66625e6158aab3d2`;
  - results.json `e6eaa37eb411949af0abb7a9ce9aa021bb23233ede826b7a1a1fb1d6f20555ab`;
  - pairs.jsonl `a3b75992d2d892fb50b88ec56448600f93d6a9848e814613bcdc4c3a84cb7b0b`;
  - tables.md `aa6002e9d1a30805c0596afc864b08c0b94d1a1e04f22cbf2f48cd8bcf5905dc`;
  - masks_log.json `4fc26c37434176b0c73b953ab9984aa850aa895d36f4e0462e74f72accda4efb`;
  - masks_sha256.txt (the 1,440 mask files) `ad9fe6d6eda93175ab48e3d54b563e2e6d691a049639e83041a19e91d1caa5dd`;
  - scatter_sha256.txt `667faa308c77673b52b5276eaca91e5953f1931fbeb1c03e1d8bf5e0b7122163`.
- **Stopped.** Frozen files and caches untouched; nothing picked.

## 2026-12-12: What blocks missed material edges, Part A (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions, the attribution rule and the readouts:** METRICS.md "What blocks missed material edges, Part A",
  items A0–A3.
- **Part B** (region outcomes, with the export-gate change) is registered separately, before its labelled
  computation, once the export and region code paths are mapped.
- **Choices of mine, registered:**
  - **"Best candidate point"** = the band pixel that gets furthest through the pipeline (ties: larger D). The
    attribution is that pixel's first failing stage.
  - **Stage 2** means "would pass without texture" (gap/0.03 > lo) but D ≤ lo.
  - **Stage 3** includes failing the coarse hysteresis support with no H29 skip.
  - **Stage 7** is "material on the band but > 2 px from the relaxing step".
  - **The cost side** is the same trace applied to all i pairs, plus the route taken by false-material i pairs:
    passing i pairs have no failing stage, so the requested "same attribution" is read this way.
  - **The normaliser cap** is per pass, from the frozen run's winning-orientation N.
  - **Minimum length** relaxes the detector's own two length filters, not H35-SB's.
- **The frozen detector is not edited.** The replica is gated bit for bit against it.
- **Stop and report** after Part B.

## 2026-12-12: Export gate: versioned detector configuration (owner request; CODE CHANGE to illumination_edge/export_fields.py; branch sobel-base)

- **Reason:** measuring region outcomes for narrower material-detector cones (Part B) needs exports from a changed
  detector. The old gate required bit-equality with the frozen run_image, which any other detector fails by design.
  The owner asked for a deliberate, narrow change.
- **The change:**
  - Every export now records detector_config = {id, params, param_hash} in its json, and the run log records id and
    param_hash.
  - **Default (no --detector-config):** id frozen_h29_h35sb, alpha 0.06. The same calls (CV.material_h29, ME.detect
    defaults) and the same gate keys and checks (bit-equality with glossy_h35sb.run_image). It must still pass exactly
    as before.
  - **--detector-config FILE:**
    - the material detector's alpha is passed to boundary_strength, detect and the mirrors;
    - H29's stages are the export's own rebuilt stages (material_h29 has 0.06 built in);
    - H35-SB and the subtraction are frozen;
    - the gate keys are *_equals_registered, comparing with the masks registered for that configuration (each file's
      SHA-256 listed in a manifest pinned by its SHA-256);
    - a configuration carrying the frozen alpha is refused.
  - **Unchanged:** the export VERSION ("1.0"), the frozen-manifest check, the copy-source check and the test-split
    refusal.
- **Registered configurations:** illumination_edge/detector_configs/cone_phi{1.5,2.0,2.5,3.0}.json. alpha = tan φ, the
  same float the cone sweep used. The reference is outputs/cone_sweep/masks/phi{φ}_h1.0 with manifest masks_sha256.txt
  `ad9fe6d6…`.
- **Tests:** illumination_edge/tests/test_export_gate.py, 3 passed (metrics env):
  - config loading and its refusals;
  - the frozen branch on taiwei_cui_075: gate passes, every export array equals the canonical configuration-3
    export's;
  - the registered branch: φ 2.0 passes; a φ 1.5 detector against φ 2.0's masks fails on the *_registered keys.
- **Not changed:** e2e_optimum.py, e2e_batch_worker.py (they call the default path), the frozen files, every existing
  export and cache.

## 2026-12-12: Material-region outcomes for narrower cones, Part B (owner; REGISTRATION, before any Part B labelled computation; branch sobel-base)

- **Definitions and the primary readout:** METRICS.md "Material-region outcomes for narrower ISD cones, Part B",
  items B1–B6.
- **The region builder:** configuration 3 with linking off (no groups) and depth edges not bounding regions, both as
  frozen. All code is on this branch.
- **Inputs:** the canonical configuration-3 cache and outputs/phase8f are reached through read-only symlinks.
- **Bundle pinning:** for non-default cones the bundle uses e2e_optimum's own unpinned-image route, a work-folder
  manifest and config copy naming the recomputed contour-score file. No tracked config is edited.
- **Parity at 3.43° is gated first.** Nothing is adopted.

## 2026-12-12: What blocks missed material edges (Part A) and region outcomes for narrower cones (Part B): misses stop below threshold or sit > 2 px from the step; the subtraction tolerance is the largest single lever; narrower cones trade i continuity for m separation about 1 : 1 except at low α; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Part A gates:** the replica's fine and coarse D and θ equal material_edges.boundary_strength bit for bit. mat29, m1
  and illum equal the frozen runner (current cone) and the cone sweep (2.0°). m1 ⊆ mat29. All on 80 / 80.
- **A1, the 075 painted lines:**
  - Both stop at stage 3 (below thresholds / no support), at both cones.
  - **At the step crossing** they are lightness edges: |d_par| 0.96–2.3 log units against d_mu 0.07–0.13, a ratio of
    about 3.2°, inside the 3.43° cone. The gap is 0.013–0.05 and D 0.42–1.7, under lo = 2.
  - **At 2.0°** the best colour point reaches D 2.03 (fine, an NMS maximum), but the coarse score is 0.89 and there is
    no support.
  - **Texture is not involved:** N sits at its floor, 0.03.
  - The panels are in outputs/material_trace/panels/.
- **A2, attribution of missed m pairs** (all 80; current cone / 2.0°):

  | stage | current cone | 2.0° |
  |---|---|---|
  | 1 cone | 0 % | 0 % |
  | 2 texture | 0 % | 0 % |
  | 3 below thresholds / no support | 48.1 % | 39.8 % |
  | 4 NMS | 2.0 % | 2.1 % |
  | 5 component < 10 | 6.3 % | 8.6 % |
  | 6 H35-SB | 1.0 % | 1.6 % |
  | 7 material present, > 2 px from the relaxing step | 42.6 % | 47.8 % |

  - n = 1,209 / 1,110.
  - Strict subset (current cone): stage 3 62.4 %, stage 7 30.8 %.
  - The 42 has more at stage 3 (52.2 %); the 38 more at stage 7 (54.1 %).
  - Stages 1 and 2 never decide: the best candidate is the furthest-progressing band pixel, and some band pixel always
    has a non-zero gap. Cone suppression shows up as a reduced gap, which falls under stage 3.
- **Cost side** (i pairs, current cone, all 80):
  - best-candidate stages: stage 3 80.8 %, stage 7 11.2 %;
  - 317 i pairs are crossed by m1. All of them by the colour route (none texture-only); 279 via coarse support and 38
    via the H29 skip only. 79 of them have their illumination removed.
- **A3, single-stage relaxations** (train / val; Δ i recall / Δ m false-relaxation, percentage points):
  - **texture cap at the median:** −0.6 / −2.6 and −0.7 / −2.9 (recovered misses 17.9 % / 27.9 %);
  - texture cap at P75: −0.2 / −1.4 and +0.2 / −1.3;
  - hysteresis × 0.75: −1.1 / −2.7 and −0.7 / −2.1;
  - hysteresis × 0.5: −3.1 / −4.5 and −3.0 / −3.8 (new false material 19–21 %);
  - minimum length 7 or 5: ≤ 0.4 either way;
  - **subtraction tolerance 3 px:** −1.3 / −4.5 and −3.0 / −5.4 (val without 084: −0.9 / −5.3);
  - **subtraction tolerance 4 px:** −2.6 / −7.5 and −6.6 / −9.4 (val without 084: −2.4 / −8.5).
  - The tolerance is the largest lever, consistent with 43 % of misses being stage 7.
- **Part B timing:** one image through every stage takes 61 s including start-ups (export 23.5 s, s1 12.1 s,
  in-process 25.0 s).
  - The estimate was 25 min for the full grid (under 60), so **all five cones ran**.
  - Actual: 11.2 min at 3.43° and 8.0–8.5 min at each other cone. The export runs set by set.
- **Part B exports:** every image passed its gate at every cone (*_equals_registered at the four new cones).
- **Part B parity at 3.43° (80 / 80):** the export arrays equal the canonical cache's, and so do group_ids, region/s2
  and region/s1_units.
- **B5, regions** (configuration 3; no linking, so regions = groups; depth edges do not bound regions).
  Δ m separation / Δ i continuity against 3.43°, percentage points:

  | cone | val | train | val − 084 | the 42 | the 38 |
  |---|---|---|---|---|---|
  | 1.5° | +5.7 / −8.0 | +6.6 / −7.4 | +7.2 / −5.8 | +6.3 / −8.4 | +6.6 / −5.8 |
  | 2.0° | +4.3 / −5.5 | +4.8 / −4.1 | +5.7 / −4.5 | +4.3 / −4.1 | +6.1 / −4.9 |
  | 2.5° | +2.6 / −2.7 | +2.9 / −2.2 | +3.4 / −2.6 | +2.6 / −2.4 | +3.4 / −2.0 |
  | 3.0° | +1.1 / −1.8 | +2.1 / −2.0 | +1.3 / −1.1 | +1.6 / −1.5 | +2.6 / −2.9 |

  - **The equal-weight sum:** −2.2 to −0.1 on val and −0.8 to +0.8 on train; every CI spans 0.
  - **α terciles** (sum): < 4.70° +8.4 [+3.5, +13.1] at 1.5° and +4.0 [+1.0, +7.2] at 2.5°; 4.70–7.20° −7.8 at 1.5°;
    ≥ 7.20° −3.6 at 1.5°.
  - At the current cone the share of separated m pairs is 50.5 % in the lowest α tercile against 74.2 % in the
    highest.
  - **Over-segmentation:** the median regions per image rise from 212 to 231 (train) and from 216 to 269 (val) at
    1.5°. The median region size is about unchanged.
  - **Other pair types** (val, 1.5°): lit–lit together 88.5 % (current 88.5 %); dark–dark 69.4 % (80.2 %);
    same-material 35.7 % (40.2 %).
- **B6, spot checks:**
  - the 075 painted lines are in the same region at every cone;
  - the postbox and seam pairs are split at every cone;
  - the 070 thin shadow stays together; 070 b is together at 2.0–2.5° only;
  - **084 upper rail line i together:** 0.35 → 0.10 at 1.5°, so narrower cones split the handrail shadows;
  - 084 wall cast shadow i together: 0.33 → 0.50.
- **Outputs** (git-ignored):
  - illumination_edge/outputs/material_trace/:
    - gates.json `a84c43ecbc9dba6de77b7346313dc2031671e24578ce3e9bf17de91c9d28eef7`;
    - results.json `39e7e1d4a29e41e9617ba39193f6169afd85fa7f6bc286ff562e5232b044bee0`;
    - pairs.jsonl `63b33914ae411bff6bb8e7344f388fc0ceefe791cf1e4442439681173970dd55`;
    - tables.md `74e9e548dc9da2b6b66793d6949d2f98b12788f5b0739cd35b5d387a45bc1cf0`;
    - panels (4) `1005e507…`, `2ee9d085…`, `db1c81bb…`, `ed74bc4f…`.
  - edge_pipeline/outputs/region_sweep/:
    - parity.json `4cf5b61aff17d7aebe8ee4814c0794d7446524c6e14a57f157761ae2555c078d`;
    - results.json `83f3687fd820b2241a8e1de5ddb545b07a72b3157eb98953f51a586aa40c47bb`;
    - pairs.jsonl `330bcf3236a98748c390730742f2e7cda27986ef4d2b5707eb8ac319c8ad183d`;
    - tables.md `317f3f4b531579f9643500bc94f680bf0af74c42aa2fe0cc7c772af6dd7771f3`;
    - bundle digests (SHA-256 of the sorted per-file SHA-256 list): φ 1.5 `3920d4bb…`, 2.0 `d3448a62…`,
      2.5 `c89ce292…`, 3.0 `dca2214f…`, 3.43 `537f1176…`.
  - The canonical cache, outputs/phase8f and outputs/phase8d_rev were read through symlinks only.
- **Stopped.** Nothing adopted; the frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Material detector confirmation and rescue run, plus the depth-edge region policy (owner; REGISTRATION, before any labelled computation; branch sobel-base)

- **Definitions, grids and readouts:** METRICS.md "Material detector: confirmation and rescue run, plus the depth-edge
  region policy".
  - Stage 1: 28 configurations (1a 6, 1b 12, 1c 10).
  - Stage 2: 2a with 12 α rules; 2b with three depth-boundary variants; 2c with the top two mask-changing
    configurations.
- **Choices of mine, registered:**
  - **net** = Δ i recall − Δ m false-relaxation at pair level, and Δ m separation + Δ i continuity at region level;
  - fine_tau replaces H29's skip threshold;
  - corr uses NMS & D ≥ τw near a SAM or depth boundary;
  - **directional matching:** the step normal is the Sobel-base k = 7 e_angle; the material orientation is the fine
    θ; positions are sampled on the normal at 0.5 px steps, rounded;
  - **the 1b offset's sign** is set by the channel-mean log I at p ± 2n;
  - **the reading rule** for "localisation bias against spread";
  - **2b threshold variants** supply depth_w_net < τ as the occlusion mask by overriding pipeline.region_inputs in the
    driver process. The option's own default uses geom.depth_edge_mask.
- **Export gate:** export_fields gets a registered-variant path for tex cap / fine_tau / corr, recorded in the change
  entry below once it is written. It is run for every variant that feeds the region builder. Pair-level-only variants
  are recorded by registered configurations with SHA-pinned masks: no export consumes them.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Export gate extension: registered detector variants (owner request for this run; CODE CHANGE to illumination_edge/export_fields.py; branch sobel-base)

- **Reason:** the region runs (Stage 2b, 2c) need exports from mask-changing detector variants (texture-normaliser
  cap, H29 skip threshold, corroborated weak colour). The owner's rule is that every detector variant passes the
  versioned gate and that the frozen configuration still passes bit-equality.
- **The change:**
  - The registered branch now accepts variant parameters. material_fields delegates to
    material_variants.export_material_fields (the gated replica), which builds the same field keys. The gate compares
    with the variant's registered masks (manifest `fbc2561d…`).
  - The refusal rule is now "parameters identical to the frozen configuration" (previously "the frozen alpha"), so
    variants at the frozen cone are allowed.
  - A configuration whose subtraction is not the frozen 2 px is refused. Export always applies 2 px, and subtraction
    rules never change the material.
- **Unchanged:** the default path (no --detector-config) and its gate.
- **Tests** (illumination_edge/tests/test_export_gate.py), 4 passed:
  - the frozen branch's export arrays equal the canonical configuration-3 export (taiwei_cui_075);
  - the cone branch: pass, and fail on mismatch;
  - the variant branch: tol2_cap passes; finetau4's detector against finetau3's masks fails; tol4_cap (3+ px
    subtraction) and tol2_now (identical to frozen) are refused.

## 2026-12-12: Rescue run results: the pair-level train top three (tolerance and texture cap) do not hold on val, through 084; corroborated and fine-only rescue hold on val; at region level only the α rule φ 1.5° / αc 4.7° holds on val; the fine-only path over-segments regions; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Gates:**
  - the frozen rebuild equals the runner on 80 / 80;
  - every variant export (tol2_cap, finetau3; all 80, every 2b / 2c chain) passed its registered gate;
  - export gate tests: 4 passed.
- **Stage 1** (pair level, percentage points against frozen; net = Δ i recall − Δ m false-relaxation; train / val /
  val − 084):
  - **1a:**
    - tol3_now +3.3 / +2.4 / +4.5;
    - tol4_now +4.8 / +2.8 / +6.2;
    - tol2_cap +2.1 / +2.2 / +1.4;
    - tol3_cap +6.5 / +0.3 / +5.4;
    - tol4_cap +8.5 [+5.4, +11.5] / +3.3 [−6.0, +10.8] / +9.0 [+6.1, +11.6].
  - **The cap's own effect:** recovered misses 17.9 % train and 27.9 % val; new false material 3.2 % and 5.5 %.
  - **1b, directional:** every setting is worse than isotropic matching on val (val nets −3.2 to −11.5).
    - At ω 15°, Δ m false-relaxation rises by +4.7 to +8.4 on train.
    - The best on train is d6_w30_cap at +1.5 [−1.5, +4.4].
  - **1b diagnosis** (515 stage-7 misses, all 80):
    - median signed offset −2.0 px, IQR [−3.7, +2.6]; 0.40 on the bright side;
    - median |offset| 3.1 px; median angle 18°;
    - the reading is "spread (tolerance problem)" in every scope.
  - **1c, fine-only:**
    - finetau3 +4.8 / +3.9 [+1.0, +6.7] / +4.2 (new false material 25.9 % train);
    - finetau4 +3.6 / +3.4 [+1.8, +4.9] / +3.4;
    - finetau5 +2.5 / +2.1;
    - finetau6 +1.5 / +2.0.
  - **1c, corroborated:**
    - corr_w1.0_either +4.0 / +4.1 [+1.8, +6.4] / +4.1;
    - corr_w1.5_either +3.9 / +4.1 [+2.0, +6.3] / +4.2;
    - corr_w1.0_sam +3.7 / +3.2;
    - depth-only +0.3 to +0.9.
  - **Strict missed m no longer relaxed** (train): up to 17.7 % (tol4_cap), 12.7 % (finetau3) and 11.9 %
    (corr_w1.0_either).
  - **The 075 painted lines:** no configuration crosses either one with material; both stay relaxed.
  - **Top three by train net:** tol4_cap, tol3_cap and tol4_now. None holds on val (every val CI spans 0). All three
    hold on val − 084.
    - At 084, tol4_cap keeps 0.02 of the upper-rail i pairs, against 0.82 when frozen.
  - **These hold on val:** finetau3 to finetau6, corr_*_sam and corr_*_either. They are not in the train top three.
  - **The two distinct mask-changing configurations** with the highest train net: tol4_cap (texture-cap masks, run as
    tol2_cap because export subtracts 2 px) and finetau3.
- **Stage 2** (region level, net = Δ m separated + Δ i together; frozen regions per image: train 212, val 216).
  - Everything ran (about 25 min estimated, under 90).

    | arm | train net | val net | val − 084 | regions train / val |
    |---|---|---|---|---|
    | 2a φ1.5 / αc 4.7 | +2.1 [−0.1, +4.6] | **+3.1 [+0.2, +7.2]** | +3.6 [+0.1, +8.6] | 211 / 220 |
    | 2a φ1.5 / αc 6.0 | +1.9 [−0.5, +4.4] | +2.8 [−0.7, +7.2] | +3.3 | 208 / 244 |
    | 2a φ2.5 / αc 4.7 | +0.9 [+0.1, +1.9] | +1.9 [−0.5, +5.3] | +2.3 | 212 / 216 |
    | 2b frozen, depth default | +2.1 [+0.6, +3.7] | +1.5 [−0.2, +4.0] | +2.2 [+0.3, +4.7] | 237 / 240 |
    | 2b frozen, depth w < 0.25 | +0.9 [−0.3, +2.5] | −1.2 | +0.1 | 244 / 272 |
    | 2b frozen, depth w < 0.5 | +1.2 [−0.3, +3.1] | −1.7 | +0.4 | 254 / 272 |
    | 2b tol2_cap, default / 0.25 / 0.5 | +1.1 / −0.3 / −0.0 | −2.1 / −4.1 / −3.9 | −0.5 / −2.8 / −2.3 | 227–252 (train) |
    | 2b finetau3, default / 0.25 / 0.5 | −7.9 / −8.7 / −8.6 | −9.3 / −9.9 / −9.8 | −6.8 / −7.6 / −7.4 | 518–528 (train) |
    | 2c tol2_cap | −0.5 [−3.0, +1.8] | −3.2 [−7.4, +2.0] | −1.7 | 210 / 234 |
    | 2c finetau3 | −8.6 [−13.6, −3.7] | −9.6 [−17.1, −2.1] | −7.5 | **508** / 422 |

  - **Readouts for 2b frozen, depth default:**
    - Δ m separated +2.9 [+1.7, +4.5], Δ i together −0.9;
    - m separated only by depth 3.0 %, i split by depth 1.3 % (train);
    - the 42 +1.0 [−0.2, +2.4], the 38 +4.8 [+2.3, +8.0].
  - **2a φ1.5 / αc 4.7:** the 42 +3.0 [+0.8, +5.4]; the 38 +0.4 [−1.7, +3.3].
  - **Same-material together** (train): frozen 42.6 %; 2c finetau3 22.3 %; 2c tol2_cap 39.8 %.
  - **2a pair level:** φ1.5 / αc 6.0 nets train +1.8 [+0.1, +3.8] and val +1.5 [+0.0, +3.7]. The others are +0.1 to +1.6 on
    train.
  - **Top three by train region net:**
    - 2a_phi1.5_ac4.7 holds on val;
    - 2b_frozen_depth_default does not (the val CI reaches −0.2);
    - 2a_phi1.5_ac6.0 does not.
  - **Spot checks:** 075, 070 and 084 are unchanged by all three region arms.
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/material_variants/:
    - results.json `58d0cddf0167237e739c`;
    - pairs.jsonl `f1a5c40014755a204c65`;
    - diag.jsonl `2854c03dcf7b7c162ba8`;
    - tables.md `3adae959bc0930e92d7c`;
    - masks_sha256.txt `fbc2561d3852444d84ad`.
  - edge_pipeline/outputs/region_variants/:
    - results.json `0497111c7f55bc35a5fc`;
    - pairs.jsonl `f8e85f7bcd3075c4c68f`;
    - tables.md `dc76dff32a0ccde95ba5`.
  - Bundle digests: tol2_cap `932ba22291d6e8a0`, finetau3 `96361c569d7be478`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Oracle ISD correction on badly-mapped images, plus the image-only trigger search (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Definitions, arms and readouts:** METRICS.md "Oracle ISD correction on badly-mapped images, with tolerance 4 px and
  the texture cap; image-only trigger search". The owner's caveat is stated there: an oracle upper bound, not a method.
- **Disclosure:** before writing the registration I listed S_3 and S_4 from the stored isd_texture table. That table is
  the earlier run's labelled output, which already reported "16 images with the map off by > 3°". No new labelled
  quantity was computed, and the definitions below were not changed after seeing it.
- **Choices of mine, registered:**
  - The corrected TIFF keeps the map files' format (R, G, B under cv2 I/O; unit × 65535). The map files carry that
    norm.
  - The corrected ISD replaces the map for every ISD-reading stage on the selected images: detector, H35-SB, export and
    region builder. The raw step edges read no ISD, so they are unchanged.
  - Arm d's cap is recomputed under the corrected ISD, because the cap is the image median of N under whatever ISD the
    detector sees.
  - Arm-b configurations take export_fields' frozen code path: the isd key is not a detector-variant key. No change to
    export_fields is needed.
  - Region outcomes are built once on S_3 and restricted to S_4. S_4's masks are identical in the two configurations.
  - The trigger criterion (separation ≥ 0.85 on train and val in the same direction, train CI low ≥ 0.70, and val
    sensitivity and specificity ≥ 0.8 at the train Youden threshold) is mine.
  - The "worst i pairs" ordering for the spot checks is mine.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Oracle ISD correction: even with the bad maps fixed, tolerance 4 + cap does not hold on val (net −0.3 to +1.7, CIs span 0); the fix alone is about neutral overall and negative on the selected images; 084's handrail loss is not caused by its map; no image-only signal finds the bad maps; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA, ORACLE UPPER BOUND; branch sobel-base)

- **Code:**
  - illumination_edge/isd_oracle.py and the 8 configurations in detector_configs/isd_oracle/ (commit 76044e1);
  - edge_pipeline/tools/isd_oracle_regions.py.
- **Gates:**
  - Every selected image: the map rebuild equals the runner. The replica on the corrected ISD equals the frozen runner
    (glossy_h35sb.run_image) on the corrected ISD in m29, m1 and illum. The corrected TIFF reads back equal.
  - Arm-b export: 32 / 32 pass the registered gate, with the export's recorded ISD SHA-256 equal to the corrected
    TIFF's.
  - Frozen bit-equality tests: 4 passed.
- **Selection:**
  - S_3 has 16 images (train 11, val 5: gade_surabhi_046, taiwei_cui_084, amir_adnan_023, adke_neel_074,
    visaria_keval_069), 5 of them glossy. S_4 has 9 (val 4).
  - **ISD error before → after** (global / local):
    - 084: 4.59 → 0.74 / 0.57;
    - adke_neel_096: 9.20 → 1.84 / 2.60;
    - gade_surabhi_046: 7.37 → 5.97 / 4.82.
  - **Worse after the global correction on 3 images:** baskar_akilan_099 3.53 → 3.62, baskar_akilan_051 3.31 → 4.76,
    taiwei_cui_080 3.14 → 3.92. The local correction improves 15 of 16 (baskar_akilan_051 3.31 → 3.97).
- **Pair level against arm a** (net, percentage points; train / val / val − 084):

  | (s, v) | (b) fix alone | (c) tol4 + cap, map | (d) tol4 + cap, fixed | (d) − (c), val |
  |---|---|---|---|---|
  | 3, global | +0.2 / −0.7 / −1.4 | +8.5 / +3.3 [−6.0, +10.8] / +9.0 | +8.5 / **−0.3 [−10.1, +9.0]** / +5.5 [+0.2, +10.2] | −3.6 [−7.2, +0.0] |
  | 3, local | +0.1 / −0.2 / −1.2 | same | +8.0 / **+0.3 [−9.0, +9.0]** / +5.7 | −3.0 |
  | 4, global | −0.4 / −0.9 / −1.6 | same | +7.9 / **+1.2 [−9.0, +9.7]** / +7.2 | −2.1 |
  | 4, local | −0.5 / −0.4 / −1.4 | same | +7.4 / **+1.7 [−7.9, +9.8]** / +7.4 | −1.6 |

  - **(d) does not hold on val** in any (s, v).
  - **On the selected images:**
    - (b) global nets −1.0 (s 3) and −6.5 [−16.0, −0.9] (s 4). The corrected ISD finds less material, so the m false
      relaxation rises by +3.9 and +7.0.
    - (d) nets −4.2 to −13.5, against (c) +1.2 / −1.0.
  - **The rest:** (d) = (c) = +9.3 (s 3).
  - **net(b) / net(d) on val:** not meaningful (both are near 0, with signs that differ). The fix alone contributes
    nothing positive.
- **084 spot checks** (share relaxed, a / c / b / d, global s 3):
  - upper rail line, i: 0.82 / 0.02 / 0.96 / **0.10**; m: 0.27 / 0.10 / 0.35 / 0.20;
  - wall cast shadow, i: 0.50 / 0.67 / 0.67 / 0.33.
  - **The fix repairs 084 at the frozen tolerance, but tolerance 4 + cap still erases the handrail shadows.** The 084
    loss comes from the subtraction and cap, not from the map.
- **Other selected images:** the worst i pairs lost under (c) mostly stay lost under (d). In visaria_keval_069,
  baskar_akilan_030 and 099, acharya_mrudula_072 and amir_adnan_080, one to three come back at s 3, but not at s 4: at s 4 those
  images are outside S_4, so (d) = (c).
- **Region level, arm b on the selected images** (information only; Δ percentage points against frozen):
  - S_3 global: m separated −6.3 [−10.9, −1.6], b separated −10.5, i together −4.7; regions 198 against 188.
  - S_3 local: m −8.2 [−13.3, −3.3], b −14.0 [−27.0, −3.0], i −0.3; regions 186.
  - S_4 val: i together +7.7 (global) and +7.1 (local), with m −3.2 / −7.6.
  - Region counts move by image: amir_adnan_023 goes from 352 to 210, and baskar_akilan_051 from 34 to 61.
- **Trigger signals** (S_3 against the rest; train AUC / val AUC, with P(selected > rest)):
  - T1 angle(map, n_emp): 0.71 [0.55, 0.85] / 0.73;
  - T2 map spread: 0.56 / 0.74;
  - T3 local versus map: 0.66 / 0.74;
  - T3b max tile angle: 0.52 / 0.40;
  - T4a mode prominence: 0.48 / 0.51;
  - T4b α ratio: 0.35 / 0.43;
  - T5 strong-edge share within 1° of the map: 0.33 [0.16, 0.51] / 0.29, so a lower share goes with a bad map.
  - **No signal meets the registered criterion, so no trigger is proposed.** The best, T1, gives val sensitivity 0.60
    and specificity 0.79 at its train threshold.
  - Scatters: illumination_edge/outputs/isd_oracle/scatter/T*.png.
- **Timing:**
  - label-free masks 3.3 min; signals under 1 min;
  - region chain per variant: export 161 / 243 s, s1 13 / 24 s, in-process stages 52 s.
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/isd_oracle/:
    - results.json `2fb235cbca4947141a1a`;
    - pairs.jsonl `b7a990c6b8caf1b367b4`;
    - tables.md `6fa00da765c4f674da79`;
    - signals.json `2f9a03a8850f91e90bc1`;
    - masks_sha256.txt `075791f1bb1e92573f0c`;
    - masks_info.json `21e73c4aa9a0341ddc0f`.
  - edge_pipeline/outputs/isd_oracle/: regions_results.json `e2a0521ba418de23cd27`, regions_tables.md
    `84aaf6f8dd36672d5281`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Decision scope for the subtraction-tolerance line: val without taiwei_cui_084 (Yueren's decision; recorded before any computation of the shadow-guard run; branch sobel-base)

- **Decision (Yueren):** the decision scope is **val without taiwei_cui_084**.
- **Why:** 084 is accepted as a known loss. Its map ISD is about 5–6° off, and it is glossy. The oracle run showed that
  the wider subtraction erases its handrail shadows even with the map fixed.
- **How it applies:**
  - Choices are made on train and confirmed on val without 084. "Holds" means net > 0 there, with the CI excluding 0.
  - Val with 084 is still reported beside every number. The 42 and the 38, and train and val, are reported separately.
- **Applies from** the shadow-guard run (registered next) onward. Earlier entries keep the scope they were registered
  with.
- Nothing is adopted by this entry.

## 2026-12-12: Shadow guards for the wider subtraction tolerance, plus the combined region arm (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Definitions, grids and readouts:** METRICS.md "Shadow guards for the wider subtraction tolerance, plus the combined
  region arm". Decision scope: val without 084 (entry above).
- **Grids (owner):** r ∈ {0.5, 0.7}; τ ∈ {0.5, 0.7}; w ∈ {8, 12} px. 15 configurations per base and 60 in all.
- **Choices of mine, registered:**
  - **G1:**
    - the nearest material pixel by numpy offset search (no scipy on image data), ties to the smallest (distance, dy,
      dx);
    - K = ceil(|pq| / 0.5) equal steps with bilinear cv2.remap;
    - the end peaks are the end samples, compared with the interior minimum.
  - **G2:** θ and d_perp at the ring pixel itself (k = 7 v, map ISD), as the signed-lightness run's colour_of at the
    argmax point.
  - **G3:** the profile at the ring pixel along its own k = 7 e_angle.
  - **Thin-shadow erasure:** "erased" is relative to the frozen configuration's crossings.
  - **"Most often erased":** the count over the 15 tol4_cap configurations.
  - **Combined arm:** the depth option is switched on in a copy of the phi1.5 work folder's own (re-pinned) config, as
    region_variants does for variant detectors.
- **Export gate:** the guards change only the subtraction (> 2 px), which export refuses. They are pair-level only and
  SHA-pinned, as the rescue run's tol 3 / 4 configurations were. The frozen bit-equality test is rerun.
- **Nothing is adopted. Stop and report.**
- **Correction (before any labelled computation):**
  - The registered formula read illum = (raw & ~(d ≤ 2)) ∪ (ring & keep). That keeps the whole ring, which makes
    every guard identical to the frozen configuration. It is corrected in METRICS.md to (raw & ~(d ≤ t)) ∪
    (ring & keep), which is what the run brief describes.
  - A one-image label-free test of the masks caught it: the "none" guard did not equal its base.

## 2026-12-12: Shadow guards: no guard beats its unguarded base on train or on val without 084; tol4_cap unguarded leads and holds in the decision scope (+9.0 [+6.1, +11.6]); G3 restores thin shadows and makes tol4_cap hold on val with 084, at a train cost; the combined region arm holds (+6.7 [+2.0, +13.2]); nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:**
  - illumination_edge/shadow_guards.py and the 60 configurations in detector_configs/shadow_guards/ (commit d0b7fc5);
  - edge_pipeline/tools/combined_region.py.
- **Gates:**
  - All 80 images: the frozen illum is rebuilt equal; the base masks equal the registered ones; each "none" guard equals
    its base; the offset-search distance equals cv2's.
  - Frozen bit-equality tests: 4 passed. The guards are pair-level only (subtraction > 2 px); no export consumes them.
  - Timing: masks 1.6 min and readouts 1 min. All 60 ran together.
- **Decision scope:** val without 084. Net in percentage points; train / **val − 084** / val:
  - **tol3_now:** none +3.3 / **+4.5** / +2.4. Best guard on train g2t0.7: +3.2 / +3.9 / +1.8. g1r0.5: +2.9 / +4.1 /
    +3.2.
  - **tol4_now:** none +4.8 / **+6.2** / +2.8. Best guard on train g2t0.7: +4.6 / +5.4 / +1.9. g1r0.5: +4.1 / +5.6 /
    +4.7 [+2.1, +7.9].
  - **tol3_cap:** none +6.5 / **+5.4** / +0.3. Best guard on train g2t0.7: +6.3 / +4.7 / −0.3. g3w8: +4.8 / +3.3 /
    +4.4 [+1.1, +7.0].
  - **tol4_cap:** none +8.5 / **+9.0 [+6.1, +11.6]** / +3.3 [−6.0, +10.8].
    - g2t0.7: +8.0 / +6.8 / +1.6;
    - g1r0.5: +7.3 / +7.7 / +2.6;
    - g3w8: +5.7 / +4.9 / **+6.5 [+2.9, +9.6]**;
    - g3w12: +5.8 / +4.7 / +6.5 [+2.7, +10.0].
  - **Every guard lowers the train net and the decision net against its own base.**
- **Give-back** (train m false relaxation against the base's none; share of the base's m gain):
  - G1 0.03–0.20; G2 0.06–0.32; G3 0.21–0.36; G1∨G2 0.09–0.45; G1∨G3 0.23–0.47.
  - For tol4_cap: g3w8 +3.3 pp (0.26), g2t0.7 +1.6 (0.13), g1r0.5 +1.3 (0.10).
- **Thin-shadow i pairs** (β ≥ 0.5, W ≤ 10; share of those relaxed by the frozen configuration that are erased):
  - tol4_cap none erases train 6.1 %, val − 084 8.4 %, val 32.3 %, the 42 20.3 % and the 38 2.2 %. The val share is
    mostly 084: 53 pairs in val against 9 in val − 084.
  - G3 cuts it: tol4_cap g3w12 erases train 1.9 %, val − 084 5.6 % and val 6.7 %. G2 t0.5 cuts train to 1.9 % but val
    only to 25.6 %. G1 barely moves it (30.5 %).
  - 72 thin i pairs are erased by tol4_cap none. On 7 of them, every erased pixel lies within 2 px of the capped
    material, where no guard applies.
- **Top three by train net:** tol4_cap_none, tol4_cap_g2t0.7 and tol4_cap_g2t0.5.
  - All hold on val without 084: +9.0 [+6.1, +11.6], +6.8 [+3.8, +9.3] and +6.2 [+3.4, +8.6].
  - None holds on val with 084.
- **Combined region arm** (α rule + depth default; 27 of 80 images on cone 1.5°). Net = Δ m separated + Δ i together;
  train / **val − 084** / val:
  - α rule alone: +2.1 [−0.1, +4.6] / **+3.6 [+0.1, +8.6]** / +3.1;
  - depth default alone: +2.1 [+0.6, +3.7] / **+2.2 [+0.3, +4.7]** / +1.5;
  - **combined:** +3.3 [+0.9, +6.0] / **+6.7 [+2.0, +13.2]** / +5.3 [+1.1, +10.9].
  - All three hold in the decision scope, and combined holds with 084 too.
  - Combined, train: m separated +5.5, i together −2.2, lit-lit −1.1, dark-dark −2.1, same-material −3.4; regions 238
    against 212.
  - The 42: +3.2. The 38: +5.5.
  - The spot-check pairs and the 084 groups are unchanged by every arm.
- **Spot checks:**
  - **084 upper rail i** (share relaxed): frozen 0.82; tol3_now 0.59, tol4_now 0.37, tol3_cap 0.12, tol4_cap 0.02;
    tol4_cap g2t0.7 0.06, g2t0.5 0.18.
  - **075:** every base and top-three guard un-relaxes the postbox m (t=…635191) and the seam t=…135247. tol3/4_now
    keep t=…617879 relaxed. The painted lines and the seams t=…590032 and t=…588342 stay relaxed everywhere.
  - **070:** the b pair under the car is un-relaxed by every base. The thin shadow t=…887209 is not relaxed even when
    frozen.
  - **Five most-often-erased thin pairs:** all 084, and all erased by all 15 tol4_cap configurations. Four of them have
    no ring pixel on the pair (erased within 2 px of the capped material). The fifth has G1 ratio 1.04, P 0.22, pol
    +1.
  - **Without 084 (information):** baskar_akilan_013, visaria_keval_069 ×3 and amir_adnan_071, all erased by all 15.
    - Three have no ring pixel on the pair.
    - The two with one show a single |v| peak between p and q (G1 ratio 2.13 and 1.34), P 0.17 and 0.24, and
      polarity +1.
  - Plots: illumination_edge/outputs/shadow_guards/profiles/.
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/shadow_guards/:
    - results.json `0c01fca5c324f0e8d938`;
    - pairs.jsonl `b65aabd0d3f60537354f`;
    - tables.md `74cfd6e1c123e86c2c07`;
    - masks_sha256.txt `1ac11f46103b938f2258`;
    - mask_stats.json `d9243a887d1a442890e6`.
  - edge_pipeline/outputs/combined_region/: results.json `0776bc1c5b33a2a6f879`, tables.md `844570ebceaa151d49ff`.
- **Unregistered additions** (information):
  - the "five without 084" list;
  - restricting the plotted pixel to the ring. The registered rule did not exclude pixels within 2 px of the capped
    material; those are reported as "no guard applies".
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: What creates material on thin shadows under tolerance 4 + cap, and a targeted veto (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Definitions:** METRICS.md "What creates material on thin shadows under tolerance 4 + texture cap, and a targeted
  veto". Decision scope: val without 084 (c49faf1).
- **Grids (owner):** w ∈ {8, 12}; τ ∈ {none, 0.3, 0.5}; scope ∈ {cap-added, all}. That is 12 configurations, plus the
  conditional single-stage variant under the fixed 80 % rule.
- **Choices of mine, registered:**
  - the causing step pixel and material pixel (nearest midpoint; offset search);
  - the location bins (≤ 1, 1–2, 2–4 px);
  - the stage order A–E, with "first stage where the capped pass admits q and the frozen pass does not";
  - the "material pixel's own gradient direction" = the k = 7 e_angle at the material pixel, as in G3;
  - the 80 % rule for "a single creating stage";
  - "the cap alone flips" = erased under tol4_cap but not under tol4_now.
- **Structural note:** the texture term Dtex has no normaliser, so the cap can only add material through the colour
  term Dmu = gap / N.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Thin-shadow material under tol 4 + cap is created at the fine-candidate stage (92 %), mostly 2–4 px from the shadow step; the cap sets the fine N to the 0.03 floor. The material-pixel veto without τ holds on val with and without 084, at a smaller train cost than G3; the τ-gated veto barely fires; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** illumination_edge/thin_veto.py and 14 configurations in detector_configs/thin_veto/ (12 grid + 2 stage-A).
  - Masks manifest `2b0e16e4…`.
  - Gates: the capped replica's m1 equals the registered tol4_cap m1 (traced images, and all 80 for the stage
    attribution); the frozen replica's m1 equals the runner on all 80; the unvetoed rebuild equals the tol4_cap illum.
- **Part 1 (trace):**
  - **Map ISD:** 62 pairs traced, 46 erased. By location, the causing material pixel q is on the edge in 4, near in 6
    and in the ring in 36.
  - **By stage:**
    - fine candidate 36;
    - H29 shortcut 3 (all visaria_keval_069);
    - present at frozen 7 (six 084 pairs and amir_adnan_071, which the tolerance alone erases).
  - **The cap alone flips 22 of 46.** The rest are also erased under tol4_now.
  - **36 of 39 cap-added q (92 %) come from the fine candidate,** so the stage-A variant was added (registered 80 % rule).
  - **084 (map):** 41 erased, all on the upper rail line; q in the ring 35 and near 6; never on the step itself.
    - At the stage-A q: the frozen S is already above lo (median 11.5). The fine N falls from 0.108 to 0.030, and S
      rises to 40.
    - So the cap moves the NMS ridge onto the shadow's flank; it does not merely cross a threshold.
    - The colour change there is far off the ISD (median 76°). Dtex is a median 0.78, unchanged by construction.
  - **084 with the oracle global ISD:** 40 erased (37 rail, 3 wall). Fine candidate 32, coarse support 2, present at
    frozen 6. The corrected ISD does not change the mechanism.
  - **The fine-pass cap equals the 0.03 floor** on 084, baskar_akilan_013 and amir_adnan_071 (0.033 on 069). The
    image's median N sits at the floor, so the cap removes the texture normalisation in the fine pass.
  - **Outside 084:**
    - baskar_akilan_013: q on the edge, fine candidate (shortcut path);
    - visaria_keval_069 ×3: on the edge, H29 shortcut;
    - amir_adnan_071: ring, present at frozen.
    - Here the material sits on the shadow step itself.
- **Part 2** (net, percentage points; train / **val − 084** / val):
  - tol4_cap: +8.5 / **+9.0 [+6.1, +11.6]** / +3.3 [−6.0, +10.8];
  - tol4_cap + G3 w8: +5.7 / **+4.9** / +6.5 [+2.9, +9.6];
  - **veto w8, τ none, cap-added:** +7.6 [+4.8, +10.4] / **+7.3 [+4.2, +10.4]** / **+6.2 [+3.2, +9.4]**;
  - **veto w8, stage A:** +8.2 [+5.1, +11.2] / **+7.8 [+4.5, +10.9]** / **+6.6 [+3.5, +10.0]**. w12 is about the same;
  - veto τ none, all: +5.8 / +3.5 [−0.5, +7.1] (w8) and +5.5 / +1.8 (w12);
  - veto τ 0.3: +8.2–8.3 / +8.2–8.8 / +2.8–3.3;
  - veto τ 0.5: identical to tol4_cap within ±0.1. Few material pixels have P ≥ 0.5: 23,191 of 2.04 M.
- **Top three by train net:** veto_w8_t0.5_capadded, veto_w8_t0.5_all and veto_w12_t0.5_capadded.
  - All hold on val without 084 (+9.0); none holds on val with 084.
  - They are near no-ops (tol4_cap ± 0.1).
- **Thin-shadow erasure** (train / val − 084 / val, %):
  - tol4_cap 6.1 / 8.4 / 32.3; G3 w8 2.6 / 6.5 / 7.9;
  - veto τ none cap-added 5.8 / 8.4 / 17.1; stage A 6.1 / 8.4 / 17.7; veto τ none all 3.8 / 7.5 / 6.7.
- **m give-back against tol4_cap** (train pp; given-back m pairs train / val − 084, with dark thin bands in
  brackets):
  - G3 w8: +3.3; 65 (50) / 25 (19);
  - veto τ none cap-added: +0.9; 18 (16) / 10 (5);
  - stage A: +0.3; 5 (3) / 6 (3);
  - veto τ none all: +3.1; 62 (55) / 31 (24).
  - Most given-back m pairs are dark thin bands.
  - **075 seams:** …590032 and …588342 are relaxed in every configuration. …135247 (un-relaxed by tol4_cap) is relaxed
    again only by the "all" τ-none vetoes.
- **Spot checks:**
  - **084, all 97 i** (share relaxed): frozen 0.88, tol4_cap 0.43, G3 w8 0.85; veto τ none cap-added 0.69, stage A
    0.68; veto τ none all 0.94.
  - **084 upper rail i** under the top three: 0.02, the same as tol4_cap.
  - **The five outside-084 pairs:** stay erased under every veto except amir_adnan_071 under veto τ none all. Its q
    is frozen material, which the "all" scope can veto.
  - **070 and 075:** the same as tol4_cap for the top three. The 075 painted lines stay relaxed.
- **Outputs** (git-ignored; SHA-256 prefixes), illumination_edge/outputs/thin_veto/:
  - trace.json `de445d818d0fbc20baa4`;
  - results.json `ca6a48498ec85a3592f7`;
  - pairs.jsonl `fe16e68827e996932d11`;
  - tables.md `149f6bf219d0e760fd1e`;
  - masks_sha256.txt `2b0e16e4eef43eee0833`;
  - mask_stats.json `2eafc8d12772d1afb961`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Continuous Sobel-base relaxation screened against the discrete pipelines (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Definitions:** METRICS.md "Continuous Sobel-base relaxation, with and without a material term, screened against
  the discrete pipelines at pair level". Decision scope: val without 084 (c49faf1).
- **Grids (owner):**
  - k ∈ {7, 9}; σ ∈ {0.05, 0.10, 0.20}; g ∈ {cos¹⁰⁰, cos²³⁰, cos⁴⁶⁰, P(shadow)};
  - material arms {none, frozen, candidate} × {hard 2, hard 4, soft 2, soft 3}.
  - That is 216 configurations.
- **Choices of mine, registered:**
  - **The discrete candidate's native weight:** configuration 3's own tube, remap and floor on the candidate's
    illumination mask. This is justified by a check made before registration: configuration 3's relaxed node set
    equals the runner's illumination mask, and its band is the fixed EDT kernel (r0 2, σ 1, γ 1, w_min 0.05). It is
    gated on all 80 by reproducing the bundle's w_illum_term bit for bit.
  - **The candidate is not run through export:** export refuses a 4 px subtraction. Regions are not rerun (as the brief
    says).
  - **The candidate's operating point** for the matched comparison is ρ = 0.5.
  - **The "holds" definitions:** for AUC, a paired difference against the candidate; for matched, Δ < 0.
  - P(shadow) is applied unchanged to k = 9.
  - The geometry combination uses max(relaxation, 1 − w_geom_term).
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Continuous Sobel-base screen: the continuous base ranks i over m better than both discrete pipelines (AUC about 0.83 against 0.77 for the candidate and 0.70 for frozen, val without 084), but at the candidate's operating point (i recall 97 %) it relaxes more m (+5 to +14 pp); none holds against the candidate; the material term helps the continuous base in every base map; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edge_pipeline/tools/discrete_weights.py and illumination_edge/continuous_screen.py.
- **Gates:** on all 80, configuration 3's EDT band on the runner's illumination mask reproduces the bundle's
  w_illum_term bit for bit. The policy is fixed band, binary a, no lift.
- **Timing:** discrete weights 0.5 min; pair values 0.9 min (all 216 + 2, both k); readouts 3 min. Everything ran.
- **AUC** (i vs m on the pair max relaxation; train / **val − 084** / val; the 42 / the 38):
  - discrete frozen 0.697 / **0.699** / 0.695; 0.703 / 0.671;
  - discrete candidate 0.747 / **0.767** / 0.759; 0.757 / 0.721;
  - pure form best (k9 σ 0.1 cos⁴⁶⁰): 0.817 / **0.779** / 0.747; 0.809 / 0.768;
  - best overall (k9 σ 0.1 cos⁴⁶⁰ + candidate material, soft 3): 0.834 / **0.828** / 0.790; 0.822 / 0.824.
  - **Against the candidate on val − 084:** +0.061 [−0.007, +0.127]. Only k9 σ 0.05 cos²³⁰ frozen soft 3 reaches a CI
    low end of 0.000 (+0.061 [0.000, 0.124]); it is flagged as holding (AUC), at the boundary.
- **Matched comparison** (the candidate's operating point: i recall 96.6 % and m false relaxation 46.9 % at ρ 0.5 on
  val − 084):
  - every continuous configuration relaxes more m at the same i recall: train +6.6 at best, val − 084 +5.3 at best,
    with all CIs reaching or crossing 0 on the positive side;
  - the pure form's best is +10.3 / +13.3;
  - discrete frozen is +8.5 / +11.0.
  - **No configuration dominates the candidate at its operating point.**
- **ρ 0.5** (i recall / m false relaxation %, val − 084):
  - discrete frozen 98.1 / 62.4;
  - candidate 96.6 / 46.9 (net against frozen +14.1 [+10.2, +18.2]);
  - best continuous k9 σ 0.1 cos⁴⁶⁰ cand soft 3: 77.3 / 31.9 (net +9.8 [−3.8, +22.2]);
  - pure form 83.3 / 47.6 (net 0.0).
  - The continuous maps sit at lower recall and lower false relaxation for the same ρ.
- **Thin-shadow i relaxed at ρ 0.5** (val − 084 / val): frozen 96.1 / 95.9; candidate 94.6 / 84.6; best continuous
  68.2 / 50.8; pure 75.2 / 56.4.
- **The material term on the continuous base** (median over the 24 base maps, arm − none):
  - AUC goes up in 100 % of base maps for every arm and form: train +0.003 to +0.020; val − 084 +0.008 to +0.060.
  - Matched improves by 0.5–5.6 pp (train) and 2.6–8.6 pp (val − 084).
  - Soft 3 is the strongest; the candidate and frozen masks are about equal.
  - **The pure form is the weakest arm.**
- **Frontier (train):** k9 σ 0.1 cos⁴⁶⁰ cand soft 3 and frozen soft 3.
  - **Top three by AUC:** cand soft 3, frozen soft 3 and cand soft 2 (all k9 σ 0.1 cos⁴⁶⁰). None holds on val − 084.
  - **Top three by matched:** k9 σ 0.05 cos⁴⁶⁰ frozen soft 2, k9 σ 0.1 cos⁴⁶⁰ frozen soft 3, and k9 σ 0.05 cos²³⁰ frozen
    soft 3. None holds (matched); the last holds (AUC) at the boundary.
  - k9 beats k7, and cos⁴⁶⁰ ≥ cos²³⁰ > P(shadow) ≈ cos¹⁰⁰.
- **Geometry combined (information):** configuration 3 has geometry_term false, so w_geom_term = 1 everywhere. The
  combined readouts equal the plain ones by construction.
- **Spot checks** (mean max relaxation):
  - **084 upper rail i:** continuous 0.08–0.19, against discrete frozen 0.89 and candidate 0.52. cos⁴⁶⁰ of the map's
    about 5° error is about 0.2, so the continuous form never relaxes 084's shadows.
  - **075 seams and painted lines:** continuous 0.26–0.85, against 0.95 discrete.
  - **The five outside-084 thin shadows:** continuous 0.11–0.94 with candidate soft 3 (069 t=…684631 drops to 0.14 with
    the candidate mask, against 0.84 pure); the candidate erases 2 of 5 (0.00).
  - Panels: illumination_edge/outputs/continuous_screen/panels/<stem>.png for 084, 070, 075, baskar_akilan_013,
    visaria_keval_069 and amir_adnan_071.
- **Implementation note:** the matched threshold uses the weighted (bootstrap) form of the registered linear
  interpolation between consecutive distinct i values. With unit weights this is the (1 − r0) quantile, interpolated.
- **Outputs** (git-ignored; SHA-256 prefixes), illumination_edge/outputs/continuous_screen/:
  - pair_values.npz `032329030aaf7a7b56ed`;
  - pair_meta.json `a42d585f0b249a473712`;
  - results.json `2c866666fd48de5e86ae`;
  - tables.md `782c94c1b6bc7f3a869d`;
  - timing.json `37c0e35dac28e05f5243`;
  - discrete/gate.json `b4fef6245bac067d66c8`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Folds as material-region boundaries on top of the region candidate (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Step 0 (read before registering):**
  - **The region option** depth_edges_bound_regions uses geom.depth_edge_mask: a boolean of accepted occlusion edges
    on the 378 × 504 geometry grid, nearest-upsampled (pipeline.region_inputs). A region-graph boundary pixel within
    r_b = 2 px of it counts as covered.
  - **Channels:** geom_v1_1 stores, per channel, a soft weight and a strength, as float16 on the same grid.
    - depth: depth_w_net (floor 0.05), depth_strength, depth_dZ, depth_q_over_s and the bool depth_edge_mask;
    - fold: fold_w_net (floor 0.215), fold_strength in [0, 1] and fold_r_n;
    - Laplacian: laplacian_w_net, laplacian_strength, laplacian_q and laplacian_L_over_rho;
    - also n_hat, normal_valid, sigma_theta, the depth map D (float32), sky_mask, w_net = min(depth, fold) and the
      full-resolution w.
  - **There is no binary fold or Laplacian output,** so thresholds are on the w_net channels.
  - **Label-free coverage (all 80, medians):** fold_w_net < 0.25 covers 3.8 % of pixels and < 0.5 covers 4.8 %; 70 of
    80 images have folds. About 10 % of fold pixels are also depth edges. laplacian_w_net < 0.5 covers 19 %.
- **Definitions:** METRICS.md "Folds (convex / concave) as material-region boundaries on top of the region
  candidate". Decision scope: val without 084.
- **Grids (owner):** k ∈ {3, 6} px and ε ∈ {0.2 %, 0.5 %}; {concave, convex, all} × τ {0.25, 0.5} × g {none, 1, 2}, plus
  Laplacian-only at the two τ.
- **Choices of mine, registered:**
  - the fold normal from the fold_strength structure tensor (σ 2 grid px);
  - k in full-resolution px, converted to the grid;
  - fold and Laplacian pixel = w_net < 0.5, with depth excluded;
  - the colour score = mat.fine_Dmu, the material detector's colour term after its normaliser;
  - the 1c crossing pixels = band pixels within 2 px of the class;
  - the 1a panel images: 075, 070, and the train image with the most fold pixels, chosen without pairs;
  - the boundary mechanism: OR into the occlusion mask in-process;
  - the 075 "curb / road edge" proxy: pairs crossing a fold or depth edge;
  - the "changes most" spot-check rule.
- **Export gate:** no detector changes in this run. The candidate's detectors (frozen; cone φ 1.5) use exports that
  already passed the gate. The frozen bit-equality test is rerun.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Folds as region boundaries: concave and convex folds do not differ in m + b share on train; concave-fold boundaries gain on train (+1.4 [+0.3, +2.9]) but not on val without 084 (−0.7); all folds and Laplacian boundaries split i pairs; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** illumination_edge/fold_sign.py (Stage 1) and edge_pipeline/tools/fold_regions.py (Stage 2).
- **Gates and timing:**
  - Frozen bit-equality tests: 4 passed. No detector changed.
  - One build takes 9.6 s; all 20 arms × 80 images took 11.7 min (estimated 21, under 90), so every arm ran,
    convex included.
- **1a, fold sign** (fold pixels: fold_w_net < 0.5, not depth; pooled concave / convex / undecided):
  - k3 ε 0.2 %: 0.09 / 0.06 / 0.85;
  - k3 ε 0.5 %: 0.03 / 0.02 / 0.95;
  - k6 ε 0.2 %: 0.24 / 0.22 / 0.55;
  - k6 ε 0.5 %: 0.13 / 0.09 / 0.78.
  - **Most fold pixels are undecided.**
  - Panels (chosen label-free): 075, 070 and amir_adnan_000. The 075 kiosk base and the curb line read as concave.
    Some ridges show a concave / convex doublet across their width.
- **1b, composition** (k6 ε 0.5 %; m + b share of m + b + i):
  - train: depth 0.79; concave 0.79; convex 0.80; undecided 0.70; Laplacian only 0.68;
  - val − 084: depth 0.80; concave 0.93; convex 0.76; undecided 0.71; Laplacian only 0.69.
  - On train, concave and convex folds are not distinguishable by pair composition. Same-material pairs cross convex
    folds more (112 d_same against 81 m on train).
- **1c, chroma across folds** (AUC, m + b against i; train k6 ε 0.5 %):
  - concave: colour score 0.652 [0.505, 0.789], d_perp 0.635;
  - convex: 0.602 / 0.601.
  - These are weak. Val − 084 has 3–9 i pairs per class (CIs from 0.07 to 1.00).
- **1d, choice:** the train concave − convex m + b share is negative at every (k, ε): −0.007, −0.004, −0.012 and
  −0.002. The registered rule takes the largest, **k6 ε 0.5 %**. The physics prediction (concave more material than
  convex) is not seen on train.
- **Stage 2** (net = Δ m separated + Δ i together, against the candidate with no folds; train / **val − 084** / val;
  median regions on train, candidate 238, frozen 212):
  - **concave:**
    - τ 0.5 none: +1.4 [+0.3, +2.9] / **−0.7 [−2.4, +0.8]** / −0.4; 251 regions;
    - τ 0.25 none: +1.2 [+0.1, +2.8] / −0.7 / −0.4; 245;
    - the chroma gates g 1 and 2 shrink both the gain and the loss.
  - **convex:** +0.1 to +0.3 / −0.3 to 0.0. Neutral, as the physics expects.
  - **all folds:** τ 0.5 none −0.0 / −4.0 [−8.4, +0.2]; τ 0.5 g2 +1.3 / −2.9; 268–284 regions. Same-material
    together drops from 39.2 % to 33.8 % (train).
  - **Laplacian only:** τ 0.25 −1.3 / **−8.2 [−13.0, −3.3]**; τ 0.5 −2.5 / −9.4; 318–346 regions.
  - **Against frozen,** every fold arm stays positive on val − 084 (+2.5 to +6.7). The candidate alone is +6.7.
  - **The 42 / the 38** (concave τ 0.5): +1.2 / +0.3.
- **Fold-crossing pairs** (Δ m + b separated / Δ i together against the candidate; train, 445 m + b and 191 i):
  - concave τ 0.5: +7.9 / −4.2;
  - all τ 0.5: +19.3 / −33.0;
  - Laplacian τ 0.5: +7.9 / −12.6.
  - Val − 084 (84 / 34 pairs): concave +3.6 / −5.9.
- **Top three by train net:** concave τ 0.5 none, all τ 0.5 g2 and concave τ 0.25 none. **None holds on val without
  084.**
- **Spot checks:**
  - **084 groups:** unchanged, except all τ 0.5 g2, which splits more upper-rail i (0.35 → 0.25 together).
  - **070 under the car:** split in every arm.
  - **075:** the fold- and depth-crossing pairs are unchanged by the top three, except the s_shadow pair t=…506781
    (split by all τ 0.5 g2).
  - **Most-changed fold pairs:** the m pairs (taiwei_cui_083 b, acharya_mrudula_076, taiwei_cui_076,
    baskar_akilan_047, amir_adnan_005) become split. The i pairs (acharya_mrudula_113, 084 ×2, baskar_akilan_068,
    acharya_mrudula_079) become split under the all-fold arm.
  - Crops: edge_pipeline/outputs/fold_regions/crops/.
- **Implementation note:** EO.build writes <out>/<stem>.npz directly, so the readout path was corrected after the
  build (no rebuild).
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/fold_sign/: signs.json `f977b08855f4b62045a1`, stage1.json `465ddaecbb1aa1c96301`,
    pairs.jsonl `79b65427f409028822c1`, tables.md `4a74ef0487177fc35649`;
  - edge_pipeline/outputs/fold_regions/: results.json `d27882e6908cf142e9d3`, tables.md `4608d51be9f62f87790e`,
    timing.json `29ee8afe4d7d3c3fe8f5`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Illumination ceiling for bright lightness-like material edges (owner; REGISTRATION, before any labelled computation of this run; branch sobel-base)

- **Definitions, grids and readouts:** METRICS.md "Illumination ceiling for bright lightness-like material edges".
  Decision scope: val without 084 (c49faf1), val with 084 beside every number.
- **Physics (owner):** a material's fully lit level is its brightness ceiling within a neighbourhood. A bright band
  above the ceiling with lit flanks must be a lighter material; a sunlit gap has shadowed flanks and is at most the
  ceiling. Not applicable to dark lines. Specular highlights are out of scope; glossy images are reported separately.
- **Grid (owner):** Rp ∈ {40, 80} px; P ∈ {75, 90}; δ ∈ {0.03, 0.06}; m1 ∈ {0.1, 0.2}; m2 ∈ {0.1, 0.2, 0.3}; 48 settings.
- **Choices of mine, registered:**
  - β, polarity, t\* and W are computed on the brightness profile b(t) (the channel mean of the sampler's P(t)), not on
    the ISD projection, so the class agrees with the levels. Agreement with the stored descriptors is reported.
  - χ is kept as a 3-vector in its pixel's own plane (Euclidean distance).
  - Near-saturated profile samples: those whose bilinear support touches a near-saturated pixel.
  - The corridor is a straight strip in s = (p − x)·e across the disc: [t_lo − 3, t_hi + 3] for bands, [−3, 3] for
    steps.
  - The interior falls back to the sample nearest the band centre when no sample lies in |t − c| ≤ W/4.
  - Step sides: ties make the + side bright.
  - ℓ by numpy's linear percentile; the rule is evaluated as ℓ ≤ min(reference + m1, bright − m2).
  - "Missed" m pairs are read from the thin-veto run's stored crossings of veto_w8_stageA.
  - The choice-rule tie-break (larger caught share, then grid order).
  - Stage 2's timing image (075) and the fallback (stride-2 pool lattice, minimum 50) if over 4 hours.
  - The ceiling mask is added to the candidate's material after the stage-A veto, without veto.
  - Paint in shadow: the texture windows (1 px grid, 13 tangent samples, gap 1 px beyond the half-maximum band edges,
    flank σ = mean of both sides, ≥ 10 valid samples) and r = the stored k3/k9 ratio at x.
  - Spot checks: the first three pairs per 084 group × type are plotted; the five-i ranking tie-break.
  - Glossy = glossy_pool (17 images; 084 is not flagged), as extra information scopes.
- **Export gate:** no detector changes. The ceiling mask changes the subtraction (4 px, as the candidate) and the
  region boundaries in-process only; no export consumes it. The frozen bit-equality test is rerun.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Confidence-weighted material suppression on the discrete and continuous bases (owner; REGISTRATION, before any labelled computation of this run; branch confidence-sub, worktree ../codebase-confsub)

- **Worktree:** a new branch, confidence-sub, off sobel-base aad7c0b, in ../codebase-confsub. Another run is using
  sobel-base, whose working tree is not touched.
  - The environment links (log_chromaticity, metrics, image_data) and the output folders are linked read-only from
    ../codebase-sobel.
  - New outputs go only to illumination_edge/outputs/confidence_sub/.

### Step 0: the earlier attempt, retrieved before any computation

- **Phase 2a** (branch cbase-p1, worktree ../codebase-cbase):
  - Registration commit 39811dc; results a4d705b, 2026-12-11.
  - Code: illumination_edge/cbase_p2a.py. Outputs: ../codebase-cbase/illumination_edge/outputs/cbase_p2a/
    (pairs_results.json `1b901dbb…`, gate.json `bb751463…`, check.json `882fe452…`, check/*.png).
  - Definitions: METRICS.md "Phase 2a: confidence-weighted material subtraction on the frozen step edges".
  - **Inputs:** material_edges.detect at its defaults; D_fine = fine_strength; D_coarse = coarse_strength
    (upsampled). No NMS, hysteresis or length pruning.
  - **The mapping:**
    - s_mat = f · max(c, h);
    - f = σ((D_fine − (2 + Δm)) / 0.5);
    - c = the 7 × 7 box max of σ((D_coarse − (3 + Δm)) / 0.5);
    - h = σ((D_fine − (8 + Δm)) / 1.0).
  - **Where it was applied:**
    - On the frozen raw step pixels: conf(p) = 1 − the max of s_mat over the 2 px disk.
    - The H35-SB release rule was kept hard: conf = 1 on raw pixels near pre-release material that the release freed.
    - Then e(x) = max over raw p of conf(p) · g(|x − p|) (the frozen fall-off), w_I = 1 − 0.95 e, and min with w_geom.
  - **Settings:** Δm ∈ {−1, −0.5, 0, +0.5, +1}.
  - **Read-out:** the Phase 1b pair labels and zones, |s(4)|-weighted, at θ ∈ {.75, .5, .25}. Harm was read with
    geometry.
  - **Gate:** binary conf reproduced w_illum and w_union bit for bit on 80 / 80.
  - **Result: NOT ADOPTED.** At every Δm and in both the 42 and the 38, harm fell by 2–15 points but recall fell by
    2–16 points (CIs exclude 0). For example, Δm 0, the 42: recall −5.7, harm −9.9.
  - **Why:** the logistic on the unthinned D map, dilated 2 px, puts material evidence next to many true shadow edges in
    texture. The frozen detector keeps pixels out through NMS, hysteresis and length pruning, not its thresholds
    alone.
- **Phase 2b** (cbase-p1; registration 872d576, results 5f5a787; code illumination_edge/cbase_p2b.py):
  - It compared, against a hard reference curve (frozen thresholds shifted by Δ ∈ {−1 … +2}):
    - **soft-calibrated:** the 2a gate at Δm ∈ {+1, +1.5, +2, +3};
    - **soft-structured:** permissive thinned contours, with confidence from mean strength (midpoint 2 + Δs) and length
      (midpoint 10 px).
  - **Result: NEITHER ADOPTED.**
    - Soft-calibrated Δm +2 lay below the hard curve on the 42: −2.1 harm at frozen recall [−4.8, +0.1].
    - On the 38, every soft point fell outside the hard curve's recall range.
    - Soft-structured subtracted more than frozen, because its confidence saturated on long networks.
- **How this run differs:**
  1. Confidence lives on the fine NMS ridges, so it is thinned, unlike 2a's unthinned map. There is no H29 skip term,
     no hard release rule and no length pruning.
  2. A Gaussian spread (σd 2 or 3) replaces 2a's hard 2 px disk max.
  3. Suppression multiplies the relaxation map (R × (1 − c_spread)), instead of weighting raw step pixels before the
     fall-off.
  4. It adds the cap + stage-A veto normaliser and an optional coarse-support factor σ((D_coarse − 2) / s), against 2a's
     7 × 7 box at midpoint 3 + Δm.
  5. It applies to the continuous base as well.
  6. It uses the continuous screen's pair read-out (segment max, AUC, ρ, matched against the discrete candidate). There
     is no geometry, because configuration 3 has geometry_term false.
  - **No arm reproduces Phase 2a or 2b exactly,** so no reproduction check applies. The closest is discrete, frozen
    normaliser, D0 2, s 0.5, coarse on; it differs in points 1–3.
- **Definitions:** METRICS.md "Confidence-weighted material suppression on the discrete and continuous bases".
  Decision scope: val without 084.
- **Choices of mine, registered:**
  - the stage-A veto on ridge pixels (a fine candidate under the cap but not under frozen, plus a dark thin band,
    w 8);
  - the spread support 3σd;
  - the discrete base = configuration 3's band on the raw step mask with no subtraction;
  - the continuous clip after suppression;
  - the per-base "confidence against binary" comparison set (best by train AUC and best by train matched).
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Region merge threshold and a first material-linking layer (owner; REGISTRATION, before any labelled computation of this run; branch region-linking)

- **Where:** branch region-linking, cut from sobel-base 8c44b1c, in worktree ../codebase-linking (two other runs use
  sobel-base and confidence-sub; their working trees are not touched). Inputs outside git are symlinks with the same
  targets as codebase-sobel's; sobel-base's own outputs (region_sweep, combined_region, fold_regions, …) are linked
  read-only. This run writes only to edge_pipeline/outputs/region_linking/.
- **Definitions, grids and readouts:** METRICS.md "Region merge threshold and a first material-linking layer".
  Decision scope: val without 084 (c49faf1), val with 084 beside every number.
- **Part A:** configuration 3's merge is GAEC (c = A − β·R − γ·T); its merge parameters are β 4.0, γ (score_gamma)
  0.5 and lo (veto_threshold) 2.0. Each × {0.75, 1.25, 1.5}, one at a time, as bundle-only rebuilds of the region
  candidate; a ×1.0 parity rebuild must equal the candidate bit for bit.
- **Part B design (Yueren's planning notes):** region descriptors on the 2-px-eroded interior (median log RGB; χ
  perpendicular to the per-pixel ISD; brightness b; texture σ of k = 3 |∇b| and an 8-bin orientation histogram).
  Tier 1 requires d_χ ≤ δχ, d_b ≤ δb and texture (|log σ ratio| ≤ δt and 1 − cos ≤ 0.3); average or complete
  linkage only. Grid (owner): δχ {0.02, 0.04} × δb {0.1, 0.2} × δt {none, 0.3, 0.6} × linkage × A_min {200, 500} = 48.
- **Choice rule (fixed now):** top three tier-1 settings on train by score = Δ same-material together + Δ (m + b)
  separated (equal weight), ties in grid order; reported on val without 084.
- **Tier 2 (information only):** the top setting without the brightness condition; false links by α tercile.
- **Part C:** the top three on cached region maps (candidate, frozen, cone 1.5° and 2.0° everywhere, all / concave
  folds τ 0.5) and on Part A's best merge setting, against the candidate without linking.
- **Choices of mine, registered:**
  - The merge parameters gridded are β, γ and lo. L_min, φ and the appearance veto are inactive under GAEC; alpha,
    floor and the texture term belong to the shared region distance (the cone line), h and min_marker_area to S1.
  - Part A's best = the largest train net (Δ m separated + Δ i together); ties to the smaller |multiplier − 1|.
  - χ is a 3-vector in the pixel's own plane, region median per component, Euclidean distance (as the ceiling run).
  - The interior: a 5 × 5 single-label window on valid pixels. A region needs ≥ 20 interior pixels to link.
  - σ_t = 1.4826 × MAD of |∇b| (floor 1e-4); the histogram is weighted by |∇b| on [0, π); an empty histogram counts as
    1 − cos = 1.
  - δt none drops both texture conditions (the σ ratio and the histogram).
  - Grouping on D = the max of the normalised terms, flat groups at cophenetic distance ≤ 1, so complete linkage
    keeps every in-group pair a tier-1 candidate; average linkage allows a non-candidate pair inside a group if the
    mean D of each merge is ≤ 1.
  - Anchor = 95th percentile of b (channel-mean log I) over valid pixels; moved = |group − region| > 0.1.
  - Readouts at group level use the mode group label over each patch (region-sweep rule, lifted to groups).
  - Spot-check ranking: the five m pairs by the number of the 48 settings that falsely link them; the five
    same-material pairs among those newly linked by the top setting, by the same count.
- **Nothing is adopted. Stop and report.**
- **Label-free outputs pinned before any labelled readout (2026-12-12):**
  - Part A parity passed: the ×1.0 rebuild equals the candidate's group_ids, region/s2 and region/s1_units on all 80.
  - Part B: the 48 tier-1 settings and their 48 brightness-free twins were linked on the candidate (all 80). Only the
    top setting's twin is read, after the choice.
  - Manifest outputs/region_linking/manifest_labelfree_AB.json (1841 files: Part A bundles and parity, Part B
    descriptors and groups), SHA-256 `f050cc5ee8527de113f69821811eb82393960a82d61a010aa5c29d499c2b6c84`.

## 2026-12-12: Confidence-weighted suppression: on the discrete base it beats the binary candidate on AUC (val without 084 0.865 against 0.767, Δ +0.098 [+0.059, +0.141]) but not at the candidate's operating point (matched +3.4, CI spans 0); on the continuous base it ties the binary soft mask; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch confidence-sub)

- **Code:** illumination_edge/confidence_sub.py. It reuses continuous_screen.eval_cfg for the read-out.
- **Gates:** on all 80, the frozen replica's m1 equals the runner and the capped replica's m1 equals tol4_cap.
  431,834 of 1,145,101 stage-A ridge pixels are vetoed.
- **Timing:** pair values 3.8 min and readouts 2.6 min. All 144 configurations ran.
- **Reproduction:** none. No arm repeats Phase 2a / 2b; see the registration.
- **AUC** (train / **val − 084** / val; the 42 / the 38):
  - references: discrete frozen 0.697 / **0.699** / 0.695; discrete candidate 0.747 / **0.767** / 0.759; continuous
    + candidate soft 3 0.834 / **0.828** / 0.790.
  - **Discrete + confidence:**
    - best frozen D2 s1.0 coarse σd 3: 0.833 / **0.865** / 0.797; 0.810 / 0.863;
    - capveto D4 s1.0 coarse σd 3: 0.829 / **0.866** / **0.833**; 0.817 / 0.864.
  - **Continuous + confidence:** best frozen D2 s1.0 coarse σd 3: 0.840 / 0.827 / 0.772.
  - **Holds (AUC against the candidate on val − 084):** the discrete top three by AUC and by matched (+0.090 to
    +0.099, CIs above 0); none of the continuous ones.
- **Matched** (pp; val − 084 / val):
  - discrete frozen D2 s1 coarse σd 3 +3.4 [−1.4, +13.3] / +33.2;
  - discrete frozen D4 s1 coarse σd 2 +2.5 / +28.5;
  - **discrete capveto D4 s1 coarse σd 3 −0.6 [−5.2, +7.3] / +4.8 [−3.6, +9.7];**
  - continuous best +9.7 to +10.1.
  - **None holds (matched).** The capveto discrete arm ties the candidate at its operating point, including with 084.
- **ρ 0.5** (i recall / m false relaxation %, net against configuration 3; val − 084 / val):
  - candidate 96.6 / 46.9, +14.1 / 92.9 / 45.1, +13.3;
  - discrete capveto D4 s1 coarse σd 3: 98.1 / 55.6, +6.8 [+3.3, +10.7] / 94.7 / 54.4, +5.8;
  - discrete frozen D2: 97.9 / 59.4, +2.8 / 87.2 / 60.4, −7.7.
- **Thin-shadow i relaxed at ρ 0.5** (val − 084 / val): candidate 94.6 / 84.6; discrete capveto 96.1 / 90.3; discrete
  frozen D2 94.6 / 68.7; continuous ≈ 66 / 46.
- **Confidence against binary** (paired; val − 084):
  - **discrete:** frozen D2: ΔAUC +0.098 [+0.059, +0.141], Δmatched +3.4 [−0.8, +13.6]; frozen D4 σd 2: +0.090
    [+0.046, +0.137], +2.5 [−4.0, +13.2];
  - **continuous:** frozen D2: −0.001 [−0.010, +0.008], +0.6; frozen D3 s0.25: −0.002, +0.2.
  - **Confidence beats binary on ranking for the discrete base only.** Neither base beats its binary reference at the
    candidate's operating point.
- **Grid trends:**
  - The best arms all have the coarse factor and s 1.0 (soft slopes).
  - On the discrete base, the frozen normaliser leads on train AUC. Capveto matches it on val − 084 and is far more
    robust with 084 (val AUC 0.833 against 0.797; matched +4.8 against +33.2).
- **Frontiers:** discrete 2 configurations and continuous 3 (tables.md).
- **Spot checks** (mean max relaxation):
  - **084 upper rail i:** discrete frozen-confidence 0.25–0.50 against candidate 0.52 and frozen 0.89. Continuous
    0.03–0.04.
  - **075 postbox m:** 0.29–0.62 against candidate 0.00 and frozen 0.95. Seams 0.75–0.91 (discrete) against 0.95.
    Painted lines about 0.92–0.95.
  - **Five outside-084 thin shadows:** discrete confidence 0.37–0.93; the candidate erases 2 of 5 (0.00).
  - Panels: illumination_edge/outputs/confidence_sub/panels/<stem>.png (6 images). Each has the discrete top arm
    beside the candidate, and the continuous top arm beside its soft binary reference.
- **Outputs** (git-ignored, in ../codebase-confsub/illumination_edge/outputs/confidence_sub/; SHA-256 prefixes):
  - pair_values.npz `a50c87a74cb669edf227`;
  - pair_meta.json `a42d585f0b249a473712`;
  - results.json `66c5a1274281544b5f5a`;
  - tables.md `961ffc9b274d1bcae1c6`;
  - gates.json `2c0c0de318c7cddc6d3a`;
  - timing.json `f165111b6dff61a80c41`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.
  sobel-base's working tree was not touched.

## 2026-12-12: Softened alignment on the continuous base with confidence-weighted material suppression (owner; REGISTRATION, before any labelled computation of this run; branch confidence-sub)

- **Definitions:** METRICS.md "Softened alignment on the continuous Sobel base with confidence-weighted material
  suppression". Decision scope: val without 084 (c49faf1).
- **Hypothesis (owner):** the steep alignment term does most of the material separation on the continuous base and
  makes it brittle to ISD error. With mild or no alignment, confidence suppression should do the separating.
- **Grid (owner):** σ ∈ {0.05, 0.10}; g ∈ {1, cos¹⁰, cos³⁰, cos¹⁰⁰}; normaliser ∈ {frozen, capveto}; D0 ∈ {2, 3, 4};
  σd ∈ {2, 3}; coarse on; s = 1. That is 96 configurations.
- **Choices of mine, registered:**
  - the cos⁴⁶⁰ columns are information only, to extend the trend;
  - the "best material setting" for the trend = the highest mean train AUC over the four g;
  - the top three by train AUC;
  - clip at 0.95 after suppression (as confidence_sub).
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Merge threshold and first material linking: β × 0.75 is the best merge arm on train (+1.2) but does not hold on val without 084; tier-1 linking adds same-material continuity at a small m cost, and the top three are the grid's loosest corner; only δt none holds (score +2.5 [+0.1, +5.1]); aggressive boundaries do not pay off with linking; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch region-linking)

- **Registration:** 05e0fd2. Label-free outputs pinned in 301a3f0 (manifest `f050cc5e…`); Part C group maps were
  added after the choice (manifest_labelfree_ABC.json `d29e5445e6de…`, 3281 files; its 1841 Part A/B entries are
  unchanged).
- **Check:** the candidate without linking reproduces the combined-region arm (train m 68.7, i 80.8, same-material
  39.2 %), and the Part A ×1.0 rebuild matches it bit for bit on all 80.
- **Part A (net = Δ m separated + Δ i together against the candidate; train / val − 084 / val):**
  - β × 0.75 (3.0): +1.2 [+0.2, +2.2] / +0.7 [−0.7, +2.1] / +0.8. Fewer regions (221 vs 238 on train); m −0.6,
    i +1.8. **Best by the registered rule; does not hold.**
  - β × 1.25 / × 1.5: −0.1 / −1.1 and −0.9 / −1.8. More regions: m +0.6 / +1.2, every together-kind falls.
  - γ × 0.75 / 1.25 / 1.5: +0.1 / +0.7 / +1.1 on train, then −0.5 / −0.6 / −1.5 on val − 084. Close to neutral.
  - lo × 0.75 (1.5): +1.1 / +0.3. 270 regions; m +1.7, but lit-lit −2.8 and same-material −2.0.
  - lo × 1.25 / 1.5: −0.4 / −0.2 on train; −0.7 / −1.5 on val − 084. Same-material +2.0 / +2.8 at m −1.0 / −1.4.
  - **Reading:** each parameter trades m separation against every together-kind in near-proportion. No arm holds.
- **Part B (tier 1 on the candidate; score = Δ same-material together + Δ (m + b) separated):**
  - The score rises steadily as the thresholds loosen. All 48 settings are ≥ +0.4 on train.
  - **The top three are the grid's loosest corner:** δχ 0.04, δb 0.2, average linkage, A_min 200, with δt 0.6,
    none or 0.3. Their train scores are +2.6 [+1.0, +4.2], +2.5 [+1.0, +4.0] and +2.4 [+0.9, +3.8].
  - **Val without 084:** δt 0.6 +1.5 [−0.0, +3.1] (does not hold); **δt none +2.5 [+0.1, +5.1] (holds)**; δt 0.3
    +1.1 [−0.1, +2.5] (does not hold). With 084: +1.4 / +2.3 / +1.1. The 42 / the 38: +2.4 / +2.3, +2.8 / +2.1,
    +2.2 / +1.8, all with CIs above 0.
  - **The top setting on train:** same-material +3.2 [+1.7, +5.0] (39.2 → 42.4 %); m + b separated −0.6; i +0.6;
    lit-lit +1.8; dark-dark +2.1; net −0.1. Groups per image 206 (from 238 regions); 64 % of regions stay
    singletons; median group size 2 regions.
  - **Average beats complete** at every matched setting. A_min 200 beats 500 at loose thresholds.
  - **Anchor shift (information):** at the top setting, 21.5 regions per image (median; 12 % of all regions; 33 % of
    the regions in multi-region groups) move their 95th-percentile anchor by > 0.1 log units. δt none: 40 per image
    (20 %; 43 %). Tier 2: 48.5 per image (26 %; 54 %).
- **Tier 2** (top setting without δb; information): score +4.3 [+1.9, +6.7] on train and +3.9 [+0.7, +6.9] on
  val − 084. Same-material +5.9 / +5.3; i +1.3 / +1.5; m + b −1.6 / −1.3.
  - **False links by α tercile (all 80; m + b pairs; tier 1 → tier 2):** < 4.70°: 3 → 7 of 886; 4.70–7.20°: 10 → 18
    of 965; ≥ 7.20°: 6 → 24 of 1301.
  - The brightness condition mostly blocks links in the middle and high terciles. The low-α tercile changes least.
- **Part C (against the candidate without linking; val − 084 score / net at the top setting, unlinked in
  parentheses):**
  - candidate +1.5 / +0.0;
  - frozen −1.7 / −7.5 (−1.9 / −6.7);
  - cone 1.5° everywhere +3.9 [−0.0, +7.7] / −5.6 (+2.0 / −5.3);
  - cone 2.0° everywhere −0.7 / −6.0 (−0.9 / −5.5);
  - all folds τ 0.5 −2.6 / −3.5 (−3.6 / −4.0);
  - concave folds τ 0.5 −1.6 / −0.4 (−2.2 / −0.7). On train this is the best input with linking (+4.9 [+3.0, +6.6]
    / +1.3), as in the folds run, and again it does not carry to val − 084;
  - β × 0.75 +2.0 / +0.8; with δt none +2.6 [−1.3, +6.7] / +0.4.
  - **Linking gives back part of the same-material loss of aggressive boundaries but not their i loss.** No input
    beats the candidate with linking in the decision scope once net is considered.
- **Spot checks** (candidate → top three):
  - 075 painted lines: together in all arms (linking does not fix them). Postbox and seams: split in all arms.
  - 070 thin shadow: together in all arms. 070 under the car: split in all arms.
  - 084: wall cast shadow i together 0.33 → 0.50. Upper rail line i 0.35, m 0.06 and wall m 0.00 are unchanged. The
    Part A arms leave 084 unchanged, except γ × 1.25 / 1.5 and lo × 0.75 (upper rail i 0.35 → 0.25).
  - **Most often falsely linked m:** visaria_keval_025 t=…939442 and t=…942108 (48 of 48 settings), baskar_akilan_068
    t=…208188 (42), visaria_keval_025 t=…798516 (24), adke_neel_096 t=…828258 (20).
    - In the crops, 025's patches are brick on both sides of a stone string course, and 068's are both on the painted
      brick wall: visually close materials.
  - **Most often newly linked same-material:** amir_adnan_069 ×2 (48), amir_adnan_071 (44), acharya_mrudula_101 (42),
    acharya_mrudula_112 (40). 069's group spans the lit brick facade across many non-adjacent mortar and brick pieces.
  - Crops: edge_pipeline/outputs/region_linking/B/crops/ (image, regions, groups, whole-image group overlay).
- **Timing:**
  - Part A: one build 13 s alone; 800 builds in 21.9 min wall with 12 workers. Median 18 s per build: the machine was
    shared with the other runs (load about 44).
  - Part B linking: 4.6 min wall for 80 images × 96 settings (10 workers, alongside Part A). Per image (median): fields
    1.7 s, descriptors 1.6 s, 96 linkings with anchor shifts 19 s.
  - Part C linking: 2.1 min (6 inputs × 3 settings).
- **Outputs** (git-ignored; SHA-256 prefixes), edge_pipeline/outputs/region_linking/:
  - A/results.json `1c4f3d133f09ea169d9f`, A/tables.md `0b4b2102931baab08c66`;
  - B/results.json `30fbee910de0e945741d`, B/tables.md `91719692e79821afc8ea`;
  - C/results.json `29a9dab0b40a5de41371`, C/tables.md `dc57a11ffe9b1c098426`;
  - merge/parity.json `d4d29a9e880cbc0443b2`, merge/timing.json `ef406f3a7eb65739d6db`;
  - timing_link_B.json `e133de45f3b77eb32dfb`, timing_link_C.json `249d1ff6836969d471f7`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Softened alignment: the hypothesis is not supported. AUC falls as alignment softens (train 0.834 at cos¹⁰⁰ to 0.799 with none), and confidence does not take over the separation; the best continuous arm ties the previous continuous reference and stays below discrete + confidence; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch confidence-sub)

- **Code:** illumination_edge/soft_align.py.
- **Gates:** on all 80, the replica m1 matches the runner and tol4_cap.
  - Reference columns against confidence_sub: disc_capveto, discrete_frozen and discrete_cand are bit-equal.
    cont_ref_cand_soft3 differs by ≤ 6e−8 on 7 of 5991 pairs (float32 rounding; the same against the continuous
    screen).
- **Timing:** pairs 4.4 min. All 96 + 24 information columns + 4 references ran.
- **The alignment trend** at the best material setting (σ 0.05, frozen, D0 2, σd 2). Values are AUC train / val − 084 /
  val, then 084 upper-rail mean max relaxation i / m:

  | g | AUC (train / val − 084 / val) | 084 upper rail i / m |
  |---|---|---|
  | 1 | 0.799 / 0.791 / 0.717 | 0.44 / 0.74 |
  | cos¹⁰ | 0.812 / 0.803 / 0.736 | 0.37 / 0.64 |
  | cos³⁰ | 0.822 / 0.813 / 0.747 | 0.29 / 0.56 |
  | cos¹⁰⁰ | 0.833 / 0.824 / 0.760 | 0.17 / 0.45 |
  | cos⁴⁶⁰ (information) | 0.834 / 0.828 / 0.767 | 0.06 / 0.26 |
  | previous continuous reference | 0.834 / 0.828 / 0.790 | 0.09 / 0.15 |
  | discrete + confidence | 0.829 / 0.866 / 0.833 | 0.64 / 0.48 |

  - Softening the alignment recovers 084's rail shadows, but relaxes its rail m pairs about as fast.
  - **ρ 0.5 with g = 1** (val − 084): i recall 100 %, m false relaxation 93.5 %, net −29.2 against configuration 3.
- **Top three by train AUC:** s0.05 cos¹⁰⁰ frozen σd 2 at D0 4, 3 and 2.
  - Train 0.834; val − 084 0.820–0.824; val 0.760–0.764.
  - Matched (val − 084): +8.3 to +9.5.
  - None holds on AUC or matched against the discrete candidate.
  - The best per exponent is always the frozen normaliser with σ 0.05.
- **Paired comparisons** (top three − reference; val − 084 / val):
  - **(a) against discrete + confidence (capveto D4):** ΔAUC −0.042 to −0.046 (CIs reach about 0) / −0.069 to −0.072
    (CIs exclude 0). Δmatched +8.9 to +10.1 / +32 to +33.
  - **(b) against the previous continuous:** ΔAUC −0.004 to −0.008 (CIs span 0) / −0.026 to −0.030. Δmatched −1.1 to
    0.0.
- **Spot checks** (top arm, s0.05 cos¹⁰⁰ frozen D4 σd 2):
  - **084:** rail i 0.23, rail m 0.48. Discrete + confidence 0.64 / 0.48; previous continuous 0.09 / 0.15.
  - **075 postbox m:** 0.64 / 0.42 (the candidate gives 0.00). Seams 0.70–0.86; painted lines 0.88–0.92.
  - **The five outside-084 thin shadows:** 0.57–0.91, against 0.11–0.79 for the previous continuous.
  - Panels: illumination_edge/outputs/soft_align/panels/<stem>.png (6 images; the top arm beside discrete + capveto
    D4).
- **Reading:**
  - Without steep alignment, the continuous base relaxes every gradient (texture, material and shading alike).
  - The material detector's ridges cover only the material it detects. Weaker material texture stays relaxed, so the
    confidence cannot replace the alignment term.
  - On the discrete base, the step detector has already excluded most non-step texture, which is why confidence works
    there.
- **Outputs** (git-ignored, ../codebase-confsub/illumination_edge/outputs/soft_align/; SHA-256 prefixes):
  - pair_values.npz `bbbd608206aabb017586`;
  - results.json `57a7b9d4d8a745204f57`;
  - tables.md `086e0eea1769acb3c399`;
  - ref_parity.json `77116f2578e7d786a1ac`;
  - timing.json `879e30abf95976ce619a`.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Illumination ceiling: at the pair points the top settings catch about a quarter of the missed m pairs but call 12–18 % of i pairs material, because the χ-matched pool around a shadowed side is mostly shadow; the dense masks lower the net under subtraction (train −7.0, val without 084 −4.3) and over-segment regions (−9 to −17); nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:** edges/ceiling.py and edges/tests/test_ceiling.py (8 tests pass); illumination_edge/ceiling_run.py;
  edge_pipeline/tools/ceiling_regions.py.
- **Gates:**
  - The dense code path at the 5,991 pair points reproduces the Stage 1 calls for the top three settings.
  - With an empty ceiling mask, the subtraction rebuilds the candidate's illum on all 80.
  - Recomputed candidate crossings equal the thin-veto run's stored ones.
  - The continuous base without the mask reproduces the screen's stored k9_s0.1_cos460_cand_soft3 column.
  - Frozen bit-equality tests: 4 passed.
- **Saturation:** all 80 images have near-saturated pixels (median 528 px, 59,383 in all; most in taiwei_cui_083).
  - Pair points with an excluded level sample: i 4, m 32, b 3.
  - No decision because a level window was empty: m 9, b 1 (the 075 postbox t=…617879 is one).
- **Classes at the pair points** (b(t) descriptors; i / m / b):
  - bright band 177 / 575 / 76;
  - dark band, not applicable: 392 / 861 / 102;
  - step 2,270 / 1,171 / 367.
  - The β class and polarity agree with the stored p(t) descriptors on 98.9 %.
- **Stage 1** (all 48 settings and all scopes in illumination_edge/outputs/ceiling/tables.md):
  - **Top three by the registered train score** (missed m caught − i called):
    - R80_P75_d0.06_a0.2_b0.2: +8.3 [+1.4, +14.2];
    - R80_P75_d0.06_a0.2_b0.1: +7.8;
    - R80_P75_d0.06_a0.2_b0.3: +7.1.
    - Only m2 differs among them, and it barely matters: the bright level of a caught pair is usually far above ℓ.
  - **R80_P75_d0.06_a0.2_b0.2** (train / **val − 084** / val):
    - missed m caught 26.5 / **23.2 [17.0, 29.2]** (42 of 181) / 23.2;
    - all m 27.9 / 25.2 / 24.1;
    - i called 18.2 / **12.4 [8.2, 17.3]** (58 of 467) / 12.2;
    - b called 16.1 / 13.3 / 12.9;
    - score +8.3 / **+10.8 [+3.7, +17.0]** / +11.0;
    - the 42 +8.7, the 38 +8.6 [−1.1, +17.4];
    - glossy +5.4 (i called 21.9 %), not glossy +10.5.
  - **Grid marginals on train** (mean score, pp): R80 +4.3 vs R40 +0.8; δ 0.06 +4.2 vs 0.03 +0.9; m1 0.2 +3.7 vs 0.1 +1.4.
    - P90 calls about half as much as P75 on both sides, at the same score.
    - 39 of 48 settings score > 0 on train; 7 have a CI above 0.
  - **No decision** is rare (i 1.0 %, m 5.9 % on train). **Not applicable** (dark bands): i 10.7 %, m 33.0 %.
  - **By class** (train, top setting): m bright bands 178 / 431 called (missed 57 / 138); steps m 374 / 896; i steps
    374 / 1,901.
    - Most false i calls are steps: 443 of 498.
  - **False-material i list:** 498 i pairs are called material at any of the top three (train 427, val 71; glossy
    images 220). 464 are called at all three.
    - The most come from baskar_akilan_030 (33), baskar_akilan_013 (31), visaria_keval_018 (25),
      visaria_keval_076 (22) and baskar_akilan_051 (22).
    - The full list is in stage1.json and tables.md.
- **Why the false i calls (unregistered information, train i steps at the top setting):**
  - For the 374 called material, the χ distance between the lit and shadowed sides has median 0.138, and 88 % exceed
    δ = 0.06.
  - For the 1,511 not called, the median is 0.062.
  - So the pool matched to the shadowed side's χ excludes the lit pixels, and ℓ falls to the shadow level. The
    physics' "ISD error barely matters" does not hold at δ ≤ 0.06: shadows shift χ by more than δ here (map ISD
    error and sky colour).
- **Timing:**
  - 075: 199,152 centres in 136 s (one worker). The estimate was 0.12 h for all 80 (under 4 h), so there was no
    fallback.
  - The full run took 24.3 min on 28 workers (contended with another session). Median 216k centres per image.
- **Stage 2 masks:** 14.7k–28.6k centres per image are called material (median; 8.6k–20.6k of them bright bands).
  This removes a median of 3.7k–4.4k illumination pixels against the candidate. Manifest `a953e5aa…`.
- **3a, subtraction against the discrete candidate** (net pp; train / **val − 084** / val; the 42 / the 38):
  - b0.2: −7.0 [−11.8, −2.0] / **−4.3 [−14.0, +4.0]** / −5.3 [−13.3, +2.7]; −8.6 / −2.3.
    - Δ i recall −20.0 / −16.5; Δ m false relaxation −13.0 / −12.1.
  - b0.1: −6.6 / **−3.6 [−13.4, +4.9]** / −4.5; −8.2 / −1.5.
  - b0.3: −7.3 / **−4.9 [−14.1, +3.4]** / −5.7; −8.9 / −2.8.
  - Glossy: −10.5 to −11.6. Not glossy: −4.0 to −4.7.
  - **None holds.**
  - **Thin-shadow i pairs un-relaxed** (of those the candidate relaxes): train 9.9–12.2 %; val − 084 15.3–18.4 %
    (15–18 of 98).
- **3b, regions against the region candidate** (net pp; train / **val − 084** / val; median regions on train):
  - b0.2: −10.3 [−15.2, −5.5] / **−14.1 [−21.9, −6.6]** / −13.8; 413 regions.
    - m separated +10.5 and i together −20.8 (train). Lit-lit together 88 → 71 and same-material 39 → 24.
  - b0.1: −11.4 / **−16.7** / −15.9; 475 regions.
  - b0.3: −9.4 / **−12.0** / −12.2; 381 regions.
  - The candidate has 238 regions. **None holds;** every arm is also below frozen (−5.3 to −10.6 across train,
    val − 084 and val).
- **3c, continuous base + ceiling** (information; k9 σ 0.1 cos⁴⁶⁰ cand soft 3; AUC train / val − 084):
  - without the mask: 0.834 / 0.828;
  - b0.2: 0.815 / 0.827 (Δ −0.019 / −0.002);
  - b0.1: 0.822 / 0.833 (Δ −0.012 / +0.005);
  - b0.3: 0.811 / 0.822 (Δ −0.023 [−0.045, −0.000] / −0.006).
  - Matched against the discrete candidate (pp, val − 084): +9.5 without the mask, +7.2 to +10.1 with it. No change
    holds.
- **Paint in shadow** (information; reference < ℓ − m1 at the top setting; AUC m vs i; train / val − 084):
  - **Softness r:**
    - all: 0.758 [0.711, 0.798] (1,572 i / 586 m) / 0.669 [0.578, 0.744] (322 / 167);
    - bands: 0.721 / 0.516 (35 / 55);
    - steps: 0.730 / 0.664.
  - **Texture |log ratio|** (bands W ≥ 6): 0.570 [0.411, 0.668] (46 / 50) / 0.623 [0.264, 0.844] (13 / 21). Weak,
    with few pairs.
  - The 42: r 0.782. The 38: r 0.645, and bands only 0.313 (33 / 40).
- **Spot checks** (top setting; calls the same at all three):
  - **075 painted lines** t=…422173 and t=…444532: bright bands, interior 9.3 far above ℓ + m2. Not material: the
    flanks (8.12, 8.06) sit 0.05 below ℓ − m1, because ℓ (the 75th percentile of textured asphalt) lies above the flank
    median. They stay relaxed in 3a.
  - **075 postbox:** t=…635191 is called material (a step, small pool of 476). t=…617879 has no decision: its bright
    side is saturated.
  - **075 seams** t=…590032, t=…588342 and t=…135247: dark bands, not applicable, as expected.
  - **070:** the thin shadow t=…887209 is a dark band (not applicable). Under the car, t=…897383 has no decision
    (pool 7).
  - **084:**
    - upper rail line i: all 51 are dark bands (not applicable), and their relaxation is unchanged (0.49);
    - upper rail line m: material 0.10, not 0.31, no decision 0.43;
    - wall cast shadow i: material 3 of 6, and 3a un-relaxes them (0.67 → 0.17);
    - wall cast shadow m: none called.
  - **The five most-called i pairs** (all three settings): acharya_mrudula_076 t=…115214 (a bright band under a car,
    whose χ-matched pool is the dark underside, ℓ 5.51); taiwei_cui_097 t=…931122 and t=…932964; taiwei_cui_100
    t=…109267; adke_neel_037 t=…876376 (steps whose pool sits at the shadow level).
  - Plots: illumination_edge/outputs/ceiling/profiles/.
- **Implementation notes:**
  - The first Stage 1 launch failed in the library (step-side broadcast with more than one point) before writing any
    output. It was fixed, and a several-points test was added.
  - The region-build helper checks every mask file against the manifest.
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/ceiling/:
    - pairs.jsonl `6d65eae2b35d73bba837`;
    - stage1.json `e50d8fa94d7fbb62706e`;
    - saturation.json `54acc94b5f49259ac538`;
    - time1.json `421b00db101c289965e6`;
    - masks_sha256.txt `a953e5aa729d917f2fbc`;
    - mask_stats.json `7da4b997c01ed43bdb82`;
    - results2.json `b38a72b949024f525e66`;
    - pairs2.jsonl `0a1a62f53ba4762e0c82`;
    - cont.json `9c910b87e9aa6b8cce09`;
    - paint.json `744ed869580d90964042`;
    - spots.json `de1dc03b1b15718ff4de`;
    - tables.md `f61d894dbd3441881bcb`.
  - edge_pipeline/outputs/ceiling_regions/: results.json `c457af260095d56b5ce2`, tables.md `b89b27eb9a25573e666d`,
    timing.json `2a1df45f373b72972fe5` (3 arms × 80 builds in 4.8 min).
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Illumination ceiling, second iteration (owner; REGISTRATION, before any computation of this run; branch sobel-base)

- **Definitions, grids, the gate and readouts:** METRICS.md "Illumination ceiling, second iteration: shadow-shift
  pooling, like-with-like levels, a softness gate and ridge masks". Decision scope: val without 084 (c49faf1), val
  with 084 beside every number.
- **Fixes (owner):**
  - an image shadow shift s_χ and shift pooling;
  - like-with-like percentiles (P_L of the reference against P_L of the pool; the median bright level against P_H of
    the pool);
  - a softness gate;
  - a bands-only scope;
  - ridge-length filtering of the dense masks.
- **Grid (owner):** r_s {1.2, 1.35} × shift {off, on} × δ {0.06, 0.10} × P_L {75, 90} × P_H {90, 95} × m1 {0.1, 0.2} × m2
  {0.1, 0.2} × r_g {none, 1.3, 1.5} × scope {bb, bs} = 768 (576 distinct: r_s does nothing with the shift off). Rp 80.
- **Gate (owner, fixed now):** train i called ≤ 5 % and train missed m caught ≥ 15 %. Up to the top three passing
  settings by train score go to Stage 2. If none passes, stop after Stage 1.
- **Choices of mine, registered:**
  - **s_χ:**
    - "top decile" = the 90th percentile of finite |v|_7 over all pixels;
    - "within 10° of the map ISD" = θ of the k = 7 v at the centre ≤ 10°;
    - d = the difference of the side-window χ means;
    - the component-wise median;
    - the spread = the median ‖d − s_χ‖;
    - the fallback s_χ = 0 below 50 candidates.
  - **Validation:** per-image i-pair medians at steps (≥ 3 pairs).
  - **Reference percentile:** over the valid profile samples of the reference window(s).
  - **r:** read from the caches at x, gated equal to the stored edge_profile_v2 r; a non-finite r fails a softness
    gate.
  - **Out-of-scope classes** count as not applicable.
  - **Collapsing duplicates:** shift-off settings are reported once.
  - **Tie-break:** larger caught share, then grid order.
  - **Ridge:** an 8-connected component's pixel count ≥ L.
  - **Spot-check setting:** the first chosen setting, or the best train score if the gate fails.
- **Workers:** at most 8 (owner).
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Soft step detector + confidence-weighted material suppression (owner; REGISTRATION, before any labelled computation of this run; branch confidence-sub)

### Step 0: the soft step detector, retrieved before any computation

- **Phase 1b s_soft** (branch cbase-p1; registration 6176d5b, results ba8b8ea, 2026-12-11):
  - Code: edges/soft_step.py, illumination_edge/cbase_p1b_check.py, cbase_p1b_zones.py and cbase_p1b_pairs.py.
  - Outputs: ../codebase-cbase/illumination_edge/outputs/cbase_p1b/ (pairs_results.json `83925545…`, zones.json
    `92129e5a…`, check/results.json `d6a119f8…`, panels). No maps were cached.
- **Design:** the frozen step detector's evidence, with each hard decision replaced by a logistic of width 0.05.
  - A soft hysteresis band on mag_σ / k_σ (midpoint 0.30);
  - a soft step test on the two-sided contrast dc_σ (midpoint ln 1.4);
  - a soft fine-to-coarse exclusion (disk max, radius 2σ);
  - s = the max over σ ∈ {2, 4, 8, 16}.
- **Hard stages left:** none of NMS, hysteresis or length pruning. Phase 1b removed them all, and s is dense. Only the
  scale set, the disk-max exclusion and the validity mask are fixed.
- **Phase 1b results** (weighted, θ 0.5, against frozen; recall / harm with geometry):
  - s_soft Δ 0: the 42 +0.33 / +1.69, the 38 −1.54 / +0.83.
  - No Δ in {−0.10 … +0.10} passed in both sets, so it was **not adopted**. It used 27–35 % less relaxed area.
  - s_soft_r (a ramp check in place of NMS) lost recall at every Δ.
  - Raw-step sanity: 0.92 of frozen raw-step pixels had s > 0.5.
- **Owner decisions after retrieval (2026-12-12):**
  - **(1)** Run the detector unchanged in its edges env, flagged as an inherited exception to "OpenCV + numpy only" (the
    frozen raw step detector also uses scikit-image).
    - Guard every skimage / scipy call on dtype and value range.
    - Compare skimage's gaussian with cv2.GaussianBlur on one image and report the max difference.
    - All new code stays OpenCV + numpy.
  - **(2)** Test three readings of "relaxation from its ridges" as a grid dimension: (a) dense dilation, (b) NMS ridges
    (my addition, flagged) and (c) direct, R = s. That gives 3 × 36 = 108 configurations, reported per reading.
- **Definitions:** METRICS.md "Soft step detector + confidence-weighted material suppression". Decision scope: val
  without 084.
- **Choices of mine, registered:**
  - the ridge NMS direction from the structure tensor (σ 1.5);
  - relaxation = 0.95 R (configuration 3's transfer);
  - binary-subtraction references act on the source s before the reading;
  - "tie" means the paired ΔAUC CI spans 0, and "beat" means the CI is above 0;
  - temperature = the width of both logistics together (0.5×, 1×, 2× the registered 0.05);
  - Δ = 0.
- **Nothing is adopted. Stop and report.**

## 2026-12-12: Soft step + confidence: it ties discrete + confidence on val without 084 (ΔAUC −0.034 [−0.093, +0.019]) and on val with 084 (−0.004), and beats it on train; the direct reading at the softest width ranks best; the material term is essential on the soft step base (confidence > binary 4 px > binary 2 px > none); nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch confidence-sub)

- **Code:** illumination_edge/soft_step_maps.py (edges env, Phase 1b's .venv) and illumination_edge/soft_step_conf.py.
  Workers ≤ 8.
- **Guards:**
  - Every skimage / scipy call on image data passed the dtype / range guard: gaussian 704, map_coordinates 1280, sobel
    704, binary_erosion 352, maximum_filter1d 8880.
  - skimage gaussian against cv2.GaussianBlur (taiwei_cui_075, σ 2, kernel 17, zero border): max |Δ| 8.9e−15 (relative
    8e−16).
  - **Reproduction:** the raw-step share with s > 0.5 at w 0.05 is 0.920 (Phase 1b: 0.92).
  - The replica m1 gates pass on 80. The reference columns equal confidence_sub's exactly (max |Δ| 0).
- **Timing:** maps 1.0 min; pairs 3.7 min; readouts about 4 min. All 108 configurations + 12 references ran.
- **Top three by train AUC** (all reading (c) direct, w 0.10 = 2× the registered width):

  | configuration | AUC train / **val − 084** / val | matched, val − 084 |
  |---|---|---|
  | capveto D4 σd 3 | 0.858 / **0.832** / 0.829 | +2.7 [−7.6, +12.9] |
  | capveto D3 σd 3 | 0.858 / **0.835** / 0.828 | +1.1 |
  | frozen D3 σd 3 | 0.858 / **0.822** / 0.786 | +5.1 |

  - Only capveto D3 holds on AUC against the discrete candidate. None holds on matched.
  - **Best per reading** (train / val − 084 / val): (a) dense 0.840 / 0.793 / 0.761; (b) ridges 0.848 / 0.823 / 0.814;
    (c) direct 0.858 / 0.832 / 0.829.
  - Every reading's best uses w 0.10.
- **Paired comparisons** (top arm, capveto D4 σd 3; train / val − 084 / val):
  - **(a) against discrete + confidence:** ΔAUC +0.029 [+0.005, +0.050] / **−0.034 [−0.093, +0.019]** / −0.004
    [−0.076, +0.057]. Δmatched −7.5 [−12.8, −1.3] / +3.2 [−5.4, +12.0] / −6.5 [−18.1, +9.9].
    - **It ties in the decision scope and with 084, and beats on train.** The registered "tie" holds (the CI spans 0);
      "beat" does not.
  - **(b) against the discrete candidate:** ΔAUC +0.112 / +0.065 [−0.003, +0.129] / +0.069 [+0.014, +0.120]. For
    capveto D3, val − 084 is +0.068 [+0.003, +0.131].
- **The material term on the soft step base** (w 0.05; paired against alone, val − 084):
  - binary 2 px frozen: ΔAUC +0.023 to +0.034; Δmatched −1.5 to −4.7;
  - binary 4 px candidate: +0.095 to +0.105; −17 to −23;
  - best confidence: +0.122 to +0.145; −7.0 to −17.3.
  - **AUC (reading c):** alone 0.677, binary 2 px 0.710, binary 4 px 0.781, confidence (capveto D4 σd 3, w 0.05)
    0.831.
  - **Soft step alone ranks below configuration 3** (0.677 against 0.699): the texture rejection alone is not enough.
- **ρ 0.5** (val − 084; i recall / m false relaxation %, net against configuration 3):
  - top arm 87.8 / 38.7, +13.4 [+1.6, +23.7];
  - discrete + confidence 98.1 / 55.6, +6.8;
  - candidate 96.6 / 46.9, +14.1;
  - soft alone 95.1 / 72.3, −12.9;
  - binary 4 px 94.0 / 49.0, +9.4.
  - Thin-shadow i relaxed: top 75.2, discrete + confidence 96.1, candidate 94.6.
- **Temperature:** on val − 084 the sharper widths rank as well or better (capveto D4 σd 3: w 0.025 0.843, w 0.05 0.831,
  w 0.10 0.832). The train choice (w 0.10) is not the val-best. Information, not a re-choice.
- **Spot checks** (top arm):
  - **084:** rail i 0.60, rail m 0.28. Discrete + confidence 0.64 / 0.48; candidate 0.52 / 0.34.
  - **075:** postbox m 0.36 / 0.23; seams 0.62–0.67; painted lines 0.81–0.90.
  - **The five outside-084 thin shadows:** 0.11–0.73 (amir_adnan_071 0.11).
  - Panels: illumination_edge/outputs/soft_step_conf/panels/<stem>.png. At w 0.10 the map has a broad low-level
    relaxation haze, where discrete + confidence has crisp lines.
- **Outputs** (git-ignored, ../codebase-confsub/illumination_edge/outputs/soft_step_conf/; SHA-256 prefixes):
  - pair_values.npz `87257842b57a7c1c861f`;
  - results.json `667bd5024d90879797b0`;
  - tables.md `26dc21f0a89c6cde10da`;
  - maps_info.json `645f7445a547f8b7cc00`;
  - gauss_check.json `5e88923f7d844a605082`;
  - gates.json `1d69e43861e9089f444e`;
  - ref_parity.json `4e2e92d83fbffad29cfa`;
  - timing.json `f51aa175cfa496b34910`;
  - maps/ (80 npz).
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Linking extension: tier 1 past the loosest corner, tier 2 as a registered arm, on two region-map branches (owner; REGISTRATION, before any computation of this run; branch region-linking)

- **Definitions, grids and readouts:** METRICS.md "Linking extension: tier 1 past the loosest corner and tier 2 as a
  registered arm". Decision scope: val without 084 (c49faf1), val with 084 beside every number. At most 8 workers.
- **Region-map rule (owner, fixed before any ceiling v2 result is read):**
  - **Status at registration:** sobel-base holds only the ceiling v2 registration (d25b7e9) and no results entry.
  - **Branch A, the current region candidate (default merge):** runs now. It is final if ceiling v2's gate fails or
    none of its region arms holds against the candidate on val without 084.
  - **Branch B, ceiling v2's top holding region arm by train net:** runs only after the results entry is committed and
    only if the gate passed and an arm holds (net > 0, CI excluding 0). Then the choice rule applies to branch B, with
    branch A beside it.
  - Identical grids, choice rule and readouts for both branches.
- **Grids (owner):** average linkage only. Tier 1: δχ {0.04, 0.06, 0.08} × δb {0.2, 0.3, 0.4} × δt {none, 0.6} × A_min
  {100, 200} = 36. Tier 2 (no brightness condition): δχ {0.02, 0.04, 0.06} × δt {none, 0.6} × A_min {100, 200} = 12.
  Descriptors, texture, cut-off and the interior minimum unchanged.
- **Choice rule (owner):**
  - The best of each tier by train score (Δ same-material together + Δ (m + b) separated).
  - Each holds if its val-without-084 score is > 0 with the CI excluding 0.
  - Both hold: the higher train score wins. One holds: it wins. Neither: no winner.
- **Parity (branch A):** the previous top setting (δχ 0.04, δb 0.2, δt 0.6, average, A_min 200) must reproduce the
  previous group arrays and train readouts exactly, or the run stops.
- **Winner output:** a copy of the region bundle with group_ids replaced by the linked groups, plus region/groups and
  region/link_table, the linking setting in meta "groups", and the content hash recomputed. It is checked with the
  material loss's reader on one image (load only).
- **Choices of mine, registered:**
  - Grid order for ties: δχ, then δb ascending; δt 0.6 before none; A_min 200 before 100. A winner tie goes to tier 1.
  - Grid edge: each best setting's extreme dimensions are named, loose end or strict end.
  - Spot-check rankings count within the setting's own tier grid.
  - Winner bundles keep the region-level band and small masks.
  - The load check uses matinputs.read through a temporary rule entry in the checking process only; no tracked file is
    edited.
- **Nothing is adopted. Stop and report.**
- **Branch A label-free outputs pinned before any labelled readout (2026-12-12):** 48 settings linked on the candidate
  (80 images, 8 workers, 0.7 min). Manifest outputs/region_linking2/branchA/manifest_labelfree.json (240 files),
  SHA-256 `3ef4c020a882ba7065e172455775ea6f3a3edf6d6cf40019628a6b7be9bd7dd6`.

## 2026-12-12: Linking extension, branch A (the current region candidate): tier 2 δχ 0.06, δt none, A_min 200 wins (val without 084 score +9.0 [+3.4, +14.9]); the best tier-1 setting does not hold (+3.1 [−0.5, +7.0]); both best settings sit at the loose edge of their grids; the winner moves the anchor of half the regions; branch B pending (ceiling v2 results not committed); nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch region-linking)

- **Registration:** 63b4e9b; label-free group maps pinned in 4d26003 (manifest `3ef4c020…`).
- **Region map:** branch A, the current region candidate. At 17:08 PST sobel-base's head was still d25b7e9: the
  ceiling v2 registration, with no results entry. **Branch B is pending**, and branch A is not yet final.
- **Merge step score (γ term):**
  - The Phase 8f contour score: model v1, gradient-boosted trees (outputs/phase8f/score/model_v1_gbt.json, SHA-256
    `d9760b87…`). It scores each step.raw contour (≥ 16 px; tools/phase8f.py _cs_one). It is read per image by
    regions_v5.load_cscores from the work folder's cscores/, pinned by score_cache_sha256 in each config. γ is 0.5
    everywhere.
  - On the 53 images at cone 3.43° the score files equal the canonical pinned cache (thresholds.json `bf43db4e…`).
    The 27 cone-1.5° images carry the same model rescored on their own cone-1.5 export, each pinned by its work
    folder's manifest.
  - Branch A is the region candidate itself, so the source is the candidate's (outputs/region_linking2/branchA/
    stepscore.json).
- **Parity: passed.** Relinking δχ 0.04, δb 0.2, δt 0.6, average, A_min 200 gives the previous group arrays on all 80
  and identical train readouts (score +2.6 [+1.0, +4.2]; same-material 42.5 %; m + b separated 62.2 %).
- **Tier 1** (36; train score / val − 084 score):
  - Train scores run from +2.3 to +5.4; looser is better on train.
  - **Best: δχ 0.08, δb 0.4, δt none, A_min 200: +5.4 [+2.5, +8.5] / +3.1 [−0.5, +7.0]. Does not hold** (val
    +2.9).
  - On val − 084 it gives same-material +6.7, m + b −3.6, i +1.9, net −2.1. 127 groups per image from 239 regions;
    35 % of regions stay singletons.
  - Several less loose tier-1 settings do hold on val − 084, for example δχ 0.06, δb 0.4, δt none (+5.2 [+1.4, +9.8]).
    The rule picks by train score, so none of them is a candidate.
- **Tier 2** (12):
  - **Best: δχ 0.06, δt none, A_min 200: +6.3 [+3.4, +9.2] on train, +9.0 [+3.4, +14.9] on val − 084. Holds** (val
    +8.2; the 42 +7.2; the 38 +5.5).
  - Next: A_min 100 +6.2 / +8.0; δt 0.6 +5.8 / +8.0.
- **Choice rule:** only tier 2 holds, so **the winner is tier 2: δχ 0.06, δt none, average, A_min 200.**
- **The winner, against the candidate without linking:**

  | scope | same-material | m + b separated | i together | net |
  |---|---|---|---|---|
  | train | +10.2 (39.2 → 49.5 %) | −4.0 | +2.3 | −1.8 [−3.7, +0.1] |
  | val − 084 | +13.9 [+7.9, +20.4] | −4.9 [−7.6, −2.7] | +4.1 | −0.1 [−3.2, +3.0] |

  - Lit-lit +3.3 / +4.5; dark-dark +5.5 / +5.2 (train / val − 084).
  - b separated −3.5 on train and −7.7 on val − 084.
  - 110 groups per image (train median); 32 % singletons; median group size 4 regions.
- **Grid edge:** both best settings sit at the loose end of their grids.
  - Tier 1: δχ 0.08, δb 0.4 and δt none are all at the loose end.
  - Tier 2: δχ 0.06 and δt none are at the loose end.
  - Both take the strict A_min (200), and within tier 2 A_min 100 is close (+6.2).
  - The optimum on train may still lie beyond δχ 0.06 (tier 2) and beyond δχ 0.08, δb 0.4 (tier 1).
- **False links (m + b pairs newly together) by α tercile, winner:**

  | scope | < 4.70° | 4.70–7.20° | ≥ 7.20° |
  |---|---|---|---|
  | train | 20 / 590 | 36 / 740 | 41 / 1048 |
  | val − 084 | 14 / 296 | 7 / 225 | 12 / 149 |
  | all 80 | 34 / 886 | 43 / 965 | 57 / 1301 |

  - The tier-1 best: 15 / 886, 28 / 965, 40 / 1301 (all 80).
- **Anchor shift (information):**
  - Winner: a median of 111 regions per image (50 % per image) move their anchor by > 0.1 log units on train, 154
    (52 %) on val − 084. That is 51 % of all regions on train.
  - Tier-1 best: 86 per image (39 %).
  - Previous top setting: 21.5 per image (10 %).
- **Winner output (branch A, label-free):** edge_pipeline/outputs/region_linking2/branchA/winner_bundles/: 80 bundles
  (npz + json, 583 MB).
  - Each is the candidate bundle with group_ids = the linked groups, region/groups and region/link_table (region id,
    group id) added, the linking setting in meta "groups", and the content hash recomputed. Each was read back with
    bundle_reader.
  - Manifest outputs/region_linking2/branchA/manifest_winner.json (160 files), SHA-256
    `fb901154f55375de8df1c188207564e84463ab0cf9a32ea22cf97edd9fbb71a8`.
  - **Load check:** training/tools/linking_loadcheck.py, training env, load only. matinputs.read on taiwei_cui_075
    through a temporary rule entry, env hash checked: accepted. Its regions equal the written group map (347 regions
    → 136 groups).
- **Spot checks (winner; same group):**
  - 075 painted lines: together, unchanged (already together without linking). Postbox and seams: split.
  - 070 thin shadow: together. **070 under the car (b): split → together** (a false link).
  - 084: upper rail i 0.35 (unchanged), upper rail m 0.06 → 0.10, wall cast shadow i 0.33 → 0.50, wall m 0.00.
  - **Five m most often falsely linked** (each in 12 of 12 tier-2 settings): baskar_akilan_068 t=…208188,
    visaria_keval_025 t=…939442, adke_neel_083 t=…782811, adke_neel_096 t=…828258, amir_adnan_027 t=…380883.
  - **Five same-material most often newly linked** (12 of 12): taiwei_cui_083 t=…840709 and t=…857874,
    acharya_mrudula_112 t=…569713, acharya_mrudula_101 t=…015119, visaria_keval_036 t=…999740.
  - In the crops, both 083 cases are paving slabs joined across a joint (adke_neel_083 annotated m, taiwei_cui_083
    same). The groups span lit and shaded pavement.
  - Crops: edge_pipeline/outputs/region_linking2/branchA/crops/c0.06_bnone_tnone_ave_a200/.
- **Timing:** linking 0.7 min wall for 80 images × 48 settings (8 workers). Per image: fields 0.4 s, descriptors
  0.3 s, 48 linkings with anchor shifts 2.7 s.
- **Outputs** (git-ignored; SHA-256 prefixes), outputs/region_linking2/branchA/:
  - results.json `796c87c68477d6cc0c6d`, tables.md `f8a77877b7c275d67db8`;
  - parity.json `8facd58a60d9a38dd975`, stepscore.json `550265e062a9464ee4a1`;
  - timing_link.json `4bec3d3d901f377950d2`, loadcheck.json `e8c440a3878a678cd0fa`.
- **Stopped** (branch B pending). Nothing adopted. The frozen default, its caches, the loss, the weights and the
  optimum are untouched.

## 2026-12-12: Illumination ceiling, second iteration: the gate passes (95 settings); like-with-like levels and the softness gate cut i calls from 18 % to under 5 % (train); shift pooling never helps (s_χ does not match the i-pair shift); ridge masks are near neutral (subtraction val without 084 +0.6 to +0.9, regions −0.4 to +1.0); nothing holds; nothing adopted (DIAGNOSTIC, DEVELOPMENT DATA; branch sobel-base)

- **Code:**
  - edges/ceiling.py (additions: reference percentiles, side χ, shift pooling, calls2, ridge filter, s_χ estimate);
  - edges/tests/test_ceiling.py (10 tests pass);
  - illumination_edge/ceiling2_run.py and edge_pipeline/tools/ceiling2_regions.py.
- **Gates:**
  - r from the caches equals the stored edge_profile_v2 r at every pair point.
  - With an empty mask, the subtraction rebuilds the candidate's illum on all 80.
  - Stage 1 and Stage 2 calls come from the same calls2 path.
  - Every region-build mask is checked against the manifest.
- **s_χ** (label-free; shift.json `bfcea621…`, hashed before the pairs were read):
  - no fallback at either r_s; candidates per image 99–2,578 (median 422) at r_s 1.2 and 217–4,020 (1,055) at
    r_s 1.35;
  - ‖s_χ‖ median 0.062 (0.007–0.328) at r_s 1.2 and 0.056 at r_s 1.35;
  - the spread (median ‖d − s_χ‖) is about 0.10, larger than δ.
- **Validation** (75 images with ≥ 3 i steps):
  - median ∠(s_χ, s_i) 50.7° (r_s 1.2) and 49.8° (r_s 1.35);
  - ‖s_χ − s_i‖ < ‖s_i‖ (closer than no shift) in 33 % and 39 %;
  - median ‖s_χ‖ 0.053 against ‖s_i‖ 0.035; norm correlations Pearson 0.07 / 0.08, Spearman 0.10 / 0.06.
  - **The image-level shift does not predict the shift at i pairs.** The first run's 0.138 was the shift at the falsely
    called pairs, not a typical one.
- **Stage 1** (576 distinct settings, all scopes: illumination_edge/outputs/ceiling2/tables.md):
  - 506 settings have train i called ≤ 5 %; 165 have missed m caught ≥ 15 %; **95 pass both**.
  - **The gate passed.** Chosen (top three passing by train score), all with the shift off, δ 0.10, P_L 75, m1 0.2 and
    bright bands + steps:
    - **A** = H90 m2 0.1 r_g 1.5;
    - **B** = H90 m2 0.2 r_g 1.3;
    - **C** = H95 m2 0.1 r_g 1.3.
  - Missed m caught / i called / score (train; **val − 084**; val):
    - A: 21.9 / 3.8 / +18.1 [+12.1, +23.6]; **14.9 [7.8, 22.7] / 4.1 / +10.8 [+3.9, +18.5]**; +10.9;
    - B: 22.1 / 4.8 / +17.3; **16.0 / 4.1 / +12.0**; +11.9;
    - C: 20.9 / 3.8 / +17.2; **14.4 / 3.4 / +10.9**; +10.9.
    - The 42: +15.9 to +17.4. The 38: +14.4 to +15.3. Glossy: +18.6 to +21.1. Not glossy: +14.1 to +14.4.
  - **The first run's top setting, in the same tables:** 26.5 / 18.2 / +8.3 (train); 23.2 / 12.4 / +10.8 (val − 084).
  - **The best train scores overall do not pass:** +19.0 with i called 6.9–9.5 % (δ 0.06, the shift off).
  - **Factor marginals** (train mean score, unregistered information):
    - shift off +11.6 vs on +9.3;
    - bands + steps +12.5 vs bands only +7.6. No bands-only setting passes.
    - The softness gate lowers i called (3.5 → 2.2 → 1.6 %) and missed m caught (13.5 → 12.4 → 11.5 %) together.
  - **Shift on minus off, paired over the 192 shift-off settings** (unregistered information): the median train score
    is −2.2 (r_s 1.2) and −2.3 (r_s 1.35), and higher in 0 of 192. It lowers missed m caught by about 3 points and i
    called by 0.3. On val − 084 the score is −1.9.
- **False calls:**
  - 143 i pairs are called material at the chosen three (train 118, val 25; glossy images 54; 91 steps and 52 bright
    bands). 80 are called at all three.
  - The most come from visaria_keval_076 (14), baskar_akilan_013 (13), visaria_keval_018 (9), baskar_akilan_051 (8)
    and visaria_keval_090 (8).
  - Of the first run's 498 false-called i pairs, A clears 411, B 390 and C 413.
- **Stage 2 masks:**
  - dense calls median 12k–16k centres per image; after the ridge filter, L 10 keeps 3.4k–3.6k and L 20 keeps
    1.2k–1.8k. Most dense calls are still scattered.
  - Manifest `e0a9bee3…`. 25.3 min on 8 workers (median 133 s per image).
- **3a, subtraction against the discrete candidate** (net pp; train / **val − 084** / val; the 42 / the 38):
  - A L10: +1.9 [+0.5, +3.5] / **+0.9 [−1.7, +3.4]** / +0.1; +1.7 / +1.5. Δ i recall −1.1 / −1.9; Δ m false
    relaxation −3.0 / −2.8.
  - A L20: +0.8 / **−0.4** / −0.6.
  - B L10: +2.1 [+0.3, +4.2] / **+0.7** / +0.1. B L20: +0.9 / **−0.0** / −0.3.
  - C L10: +2.3 [+0.7, +4.1] / **+0.6 [−1.6, +2.7]** / +0.5; +1.9 / +1.8. C L20: +1.3 [+0.2, +2.4] / **+0.2** /
    −0.2.
  - Glossy: +0.5 to +1.9, with CIs above 0.
  - **None holds on val without 084.**
  - Thin-shadow i pairs un-relaxed: 0–4 of 294 on train; 4–5 of 98 on val − 084. In the first run this was 31 and 17.
- **3b, regions against the region candidate** (net pp; train / **val − 084** / val; median regions train / val − 084;
  candidate 238 / 247):
  - A L10: +0.3 / **+0.7 [−1.6, +3.0]** / +0.2; 256 / 294. A L20: +0.8 [+0.1, +1.8] / **+0.4** / −0.1; 241 / 264.
  - B L10: +0.4 / **+0.3** / −0.1; 255 / 289. B L20: +0.5 / **+0.5** / +0.1; 242 / 269.
  - C L10: +0.8 / **+0.1** / −0.2; 256 / 283.
  - C L20: +0.8 / **+1.0 [+0.0, +2.1]** / +0.5; 243 / 266. Its CI's low end is exactly 0.0, so it **does not hold**
    under the registered rule (> 0); it is at the boundary.
  - Against frozen, every arm is +6.9 to +7.7 on val − 084. The candidate alone is +6.7.
- **Spot checks** (shift off = A; shift on = A with the shift at r_s 1.2; first run → off / on):
  - **075 painted lines** t=…422173 and t=…444532: not → **material / material**.
    - In 3a, t=…422173 is un-relaxed by all six masks, while t=…444532 stays relaxed.
    - In regions, both stay in one region in every arm: a line boundary does not close.
  - **075 postbox:** t=…635191 material → not / not (r 1.49 < 1.5). t=…617879 stays no decision (saturated bright
    side).
  - **070 under the car:** no decision (pool too small) in all.
  - **084 wall cast shadow i (6):** the first run called 3; now 0 off and 0 on. Their relaxation is unchanged (0.67).
  - **The five first-run most-called i pairs:** 076, 097 ×2 and adke_neel_037 are now not called. taiwei_cui_100
    t=…109267 (r 2.09, a sharp step at a planter's rim) is still called with the shift off and cleared with it on.
  - Plots: illumination_edge/outputs/ceiling2/profiles/ (16; b(t) with the shift-off and shift-on levels, and both
    pools on crops).
- **Unregistered additions:** the factor marginals and the paired shift-on-minus-off comparison (information).
- **Outputs** (git-ignored; SHA-256 prefixes):
  - illumination_edge/outputs/ceiling2/:
    - shift.json `bfcea621c02c4ece721a`;
    - pairs.jsonl `34db71a6559f25c76768`;
    - calls.npy `3911759b69b7b2109caf`;
    - stage1.json `90270cca87cbbfbf82c3`;
    - masks_sha256.txt `e0a9bee3f84dfaf1a1a6`;
    - mask_stats.json `6fd3460e7cf9d137ee68`;
    - results2.json `5d09755e83c929a881cd`;
    - spots.json `837c4f7450ed7b1a6d74`;
    - tables.md `ff072bf382784d2f6973`.
  - edge_pipeline/outputs/ceiling2_regions/: results.json `aea5e665ae09f10378db`, tables.md `c6d7e2560fe6f75d745d`,
    timing.json `fbb846332b041cb4713e` (6 arms × 80 in 5.0 min).
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the weights and the optimum are untouched.

## 2026-12-12: Pipeline study integration branch: sobel-base + confidence-sub + region-linking merged; only METRICS.md / DECISIONS.md conflicted; the gates pass (INTEGRATION; branch pipeline-study)

- **Branch:** pipeline-study in the new worktree ../codebase-pipeline.
  - Cut from sobel-base 1f7c5c2 (ceiling v2 results).
  - Merged confidence-sub 8c426ab (merge 08147a1) and region-linking 6ed5b16 (merge 793026f).
  - Wiring as the sibling worktrees:
    - top-level image_data, log_chromaticity and metrics, edges/.venv and uv.lock, and geometry/dedicated/{.venv,
      uv.lock, data, baseline_output*} are links to ../codebase-sobel's targets;
    - illumination_edge/outputs and edge_pipeline/outputs are real folders. Their entries link to codebase-sobel's
      targets, plus confidence-sub's confidence_sub, soft_align and soft_step_conf and region-linking's
      region_linking and region_linking2.
  - New outputs go only to edge_pipeline/outputs/pipeline_study/ (real) and <Project>/pipeline_study/.
- **Region-linking has no "branch A final" entry.** Its registration (63b4e9b) makes branch A final if ceiling v2's gate
  fails or none of its region arms holds against the candidate on val without 084. Ceiling v2's results (1f7c5c2):
  regions −0.4 to +1.0, none holds. So **branch A is final under its registered rule**, and branch B does not run.
  This is recorded here, not on region-linking.
- **Conflicts:** only edge_pipeline/docs/METRICS.md and illumination_edge/DECISIONS.md, in both merges.
  - Both sides only appended sections after the merge base (aad7c0b, then 8c44b1c).
  - Every section of both sides is kept, with no text edits, in date order. All are dated 2026-12-12, so the order
    within the date is the commit time of the commit that introduced each section's heading (git blame on each
    branch tip).
  - Checks: each side's hunk plus the common suffix equals the tail of that branch's file; the prefix is unchanged;
    the multiset of non-empty lines is identical before and after.
  - Git had folded the shared last line "- **Stopped.** …" into the common suffix. It is restored to both sides' final
    sections.
  - **No code conflicts.** The merges add illumination_edge/{confidence_sub, soft_align, soft_step_conf,
    soft_step_maps}.py, edge_pipeline/edge_pipeline/material_linking.py, edge_pipeline/tools/{region_linking,
    region_linking2}.py and training/tools/linking_loadcheck.py, and change nothing else.
- **Gates (all pass):**
  - **Frozen bit-equality:** illumination_edge/tests/test_export_gate.py, 4 passed (the frozen branch's export arrays
    equal the canonical configuration-3 export; the cone and variant branches pass and fail as registered).
    edge_pipeline's suite: 106 passed.
  - **Linking winner bundles:** manifest_winner.json SHA-256 `fb901154f55375de8df1c188207564e84463ab0cf9a32ea22cf97edd9fbb71a8`,
    as registered. Every winner file is checked against it when a candlink bundle is built.
  - **Reference columns** (illumination_edge/pipeline_refcheck.py, merged code, 4 images: taiwei_cui_075,
    acharya_mrudula_101, adke_neel_054, amir_adnan_071; 216 pairs):
    - confidence_sub (147 columns; references cont_ref_cand_soft3, discrete_frozen, discrete_cand) and soft_step_conf
      (120 columns; references a/b/c alone, bin2frozen, bin4cand, disc_capveto_D4_s1.0_coarse_sd3, discrete_frozen,
      discrete_cand) reproduce the stored pair values with max |difference| 0.0 on every column;
    - outputs/pipeline_study/refcheck.json `64fb97db31974996905d`.
- Nothing adopted.

## 2026-12-12: Export gate for the smoothness weight (owner request for the pipeline study; CODE CHANGE: new edge_pipeline/edge_pipeline/weight_export.py; branch pipeline-study)

- **Reason:** the pipeline study gives the loss smoothness weights from four non-frozen relaxation maps. The owner's
  rule: extend the versioned export gate (done for detector variants and regions) to the weight. Each export records a
  configuration id and a parameter hash. Configuration 3's path stays bit-exact with no configuration given.
- **The change** (a new module; no existing file is edited):
  - **Default (no configuration):** policy.evaluate on the canonical configuration-3 bundle's graph and recorded policy,
    with a unit geometry weight.
    - Gate: w, w_illum_term and w_geom_term equal the bundle's bit for bit.
    - It passed on all 80 (in the export workers and in the test process).
  - **Registered configurations:** edge_pipeline/configs/pipeline_study/weights/{b_disc_cand, c_disc_conf, d_soft_conf,
    e_sobel_cont}.json, each with id, arm, params and a pinned manifest.
    - The gate requires: params and id as registered; the registered R file as listed; the recomputed R and shaped w
      within 1e-6 of the registered ones. Exact equality is reported beside it.
    - Refused: a configuration identical to the frozen one, and an unpinned or changed manifest.
  - Every export records smoothness_weight = {id, arm, kind, params, param_hash, shaping, version}.
- **Why a 1e-6 tolerance rather than a hash (found while testing):**
  - OpenCV 5.0.0's cv2.distanceTransform(DIST_L2, DIST_MASK_PRECISE) is not bit-reproducible across thread states.
  - With cv2.setNumThreads(1), the first call in a process returns one result and every later call another. With ≥ 2
    threads it returns a third, which is the same across processes. On taiwei_cui_075's candidate material mask the
    distances differ by up to 3.1e-5 on 112,222 pixels.
  - The step band k(d) is unaffected near the edges, so configuration 3's gate and arm b stay bit-exact. Arm e's soft
    material factor (1 − exp(−d² / 18)) reaches far enough to show it: ≤ 6e-8 in R on 1,298–3,937 pixels.
  - Recomputing c and d on 075 matched exactly. Mismatched configurations differ by > 0.1.
  - The frozen code's dist_to is unchanged. The bundles use the registered R files, which are verified by SHA-256.
- **Tests** (edge_pipeline/tests/test_weight_export.py, metrics env), 5 passed:
  - the default is configuration 3 bit for bit (taiwei_cui_075), and the registered shaping of its R reproduces w;
  - b and e pass against their own manifests (max |ΔR| ≤ 1e-7);
  - b's map against e's manifest fails, and b's reference with altered params (band σ 1.5) fails on the param hash and
    on R;
  - the refusals.
- **Not changed:** policy.py, the frozen files, export_fields.py, e2e_optimum.py, e2e_solve.py and every existing cache
  and bundle.

## 2026-12-12: Pipeline study, Stage 0: registration (owner): weight shaping, five weight arms, four geometry and three region variants, screening set, panel images, ranking scalar S = 100 × Split at τ*, stage rules, evaluation tool; label-free maps pinned before any optimum result (REGISTRATION; branch pipeline-study)

- **Definitions:** METRICS.md "Pipeline study, Stage 0". Decision scope: val without 084 (c49faf1); 084 beside every
  number. Nothing is adopted in Stage 0.
- **Load and resources before the heavy steps:** 32 cores; load 0.7 at the start, 6–8 while another session ran 4
  workers and the GPU session prepared; RAM 26–29 GB free of 31; 503 GB free on F:. All steps used ≤ 8 workers.
- **The weight-shaping finding (configuration 3, from the code):**
  - w = clip(min(1 − 0.95·R, T_geom), 0.05, 1), R = k(d) with r0 2, σ 1; T_geom = 1 (geometry_term false).
  - There is no remap or exponent beyond γ = 1 (policy.transfer's special case). The floor 0.05 is w_min and the clip.
  - So weight = shaping(1 − R) = 0.05 + 0.95·(1 − R), clipped, for every arm.
  - **One consequence:** arm e (the Sobel continuous base) was screened with w = max(1 − R, 0.05). Under the shared
    shaping its weight is up to 0.05·R higher. Its threshold-free ranking is unchanged; its ρ operating points shift
    slightly. Arms a–d were screened with configuration 3's transfer and keep their weights exactly.
- **Label-free R maps** (illumination_edge/pipeline_weights.py export, log_chromaticity env, 8 workers, 3.8 min wall,
  median 21 s per image): edge_pipeline/outputs/pipeline_study/weights/<arm>/<stem>.npz + json, 517 MB.
  - export.json `4e40ada21efe46a7e982`, export_pairs.json `52c3bd0bea58ea45da73`.
- **Consistency gate (5,991 pairs × 5 arms): passes.**
  - a and b: exact on all pairs;
  - c: max |Δ| 6.0e-8 (4,206 exact);
  - d: 6.0e-8 (3,431 exact);
  - e: 6.0e-8 (5,476 exact).
  - The non-exact ones are float32 rounding of the stored values. No pair is missing.
  - Also passed: the default bit-equality gate on all 80; e's relax self-check on all 80; the ridge replica's m1 gates
    (frozen and cap) on all 80.
- **Registered manifests (SHA-256, pinned in each configuration):**
  - b_disc_cand `1e2f0b2779b362358c8525cd87af2a9ee26c6a12740989ecf89a40da400bda29`;
  - c_disc_conf `f67c214a317c5ee13e43bb2b2a83ab918d7bea0d4b6d4d249fd0505df425d4eb`;
  - d_soft_conf `0e700a16bd2a9caefef779c1f4aac78a457646be8a6463bd379eaba1ab53d1f3`;
  - e_sobel_cont `5c412c139fc14bac99ed1b5a95590952b0870e5fd632b6bc1b51adfd006b59cc`.
- **Geometry upsampling check (label-free, all 80):** geometry's own upsampling applied to the stored combined w_net
  reproduces the stored full-resolution w within 4.9e-4 (one float16 step). A median 3.1 % of pixels differ, because
  the stored w_net is float16. w_net is the min of the three channels on all 80.
  - geomcheck.json `5dc0b04f15ad69b79ee6`.
- **Screening set and panel images** (edge_pipeline/configs/pipeline_study/imagesets.json `04e9f363c7f63f707850`, copied
  to <Project>/pipeline_study/manifests/):
  - screen12: acharya_mrudula_101, acharya_mrudula_113 (glossy), acharya_mrudula_103, taiwei_cui_075, taiwei_cui_083,
    taiwei_cui_100 (glossy) from the 42; adke_neel_028, baskar_akilan_051, acharya_mrudula_073, amir_adnan_005,
    amir_adnan_027, amir_adnan_071 from the 38 (low, low, mid, mid, high, high in each group);
  - panel4: taiwei_cui_070, taiwei_cui_075, taiwei_cui_084, adke_neel_054.
- **Ranking scalar:** S = 100 × Split at τ* 0.30 on the stage's train images (Split = (ER_i + ER_m) / 2, the selection
  score of Phase 7l and Part L2), with τ 0.10 and the continuous errors per pair type beside it.
  - My reading of "thresholded + continuous, equal weight per pair type": the registered headline is thresholded
    Split at both τ with the continuous E reported beside it. No composite of the two was ever registered, so S uses
    Split at τ* alone.
- **Stage rules, as given:**
  - the top 2 by S, plus a third within 0.5 points of the second;
  - regions frozen through Stage 3;
  - final choice on train, confirmed on val without 084 (paired difference against configuration 3 > 0, CI excluding 0).
- **Choices of mine, registered:**
  - The R map is stored before shaping, so the geometry variants reuse it.
  - The geometry and region variants are transferred whole: masks follow the region map, and the graph stays
    configuration 3's.
  - The panel images get their own image set and ready flags.
  - The 38-image panel draw uses a fresh generator with the same seed.
  - Arm e's R is not capped at 0.95 before shaping. Shaping clips at 1 and the floor clips at 0.05.
- **Nothing adopted.** The frozen default, its caches, the loss, the solver and the optimum are untouched.

## 2026-12-12: Pipeline study: a sixth weight arm, "discrete candidate + ceiling contour" (f_cand_ceiling), added after Stage 1's registration; its gate passes; the research session's region bundles are excluded from every stage (owner; REGISTRATION ADDENDUM; branch pipeline-study)

- **Why:** the research session (branch ceiling-contour, results commit b95ffba) reports that ceiling setting C with
  contour voting (C_w40_g0_v0.3_L10) passed its registered subtraction gate against the discrete candidate: val without
  084 +3.3 [+0.8, +5.9]. The owner added it as a sixth smoothness-weight arm **after Stage 1's registration**
  (ad1b70e). It was added before any optimum result of Stage 1 was read: none exists in runs/ at this point.
- **Definition:** METRICS.md "Addendum: a sixth weight arm, f_cand_ceiling".
  - m1' = candidate m1 ∪ voted ceiling mask C, read from <Project>/pipeline_study/bundles/ceiling_contour__material/.
    Every file is checked against manifests/ceiling_contour__all80.json `53112e2dc723ae278f5e6761b8dd67c4c7d3f712124b5b2c9434d3af613135d5`.
  - illum = raw & ~(dist_to(m1') ≤ 4); R = the frozen band (r0 2, σ 1) on illum; weight = configuration 3's shaping.
- **Gate (all pass; 80 images, log_chromaticity env, 73 s):**
  - m1' and illum equal the research session's stored masks bit for bit on all 80.
  - The pair readout (near_segment on illum against the candidate), aggregated with the research session's own code,
    equals its stored results_sub.json (SHA-256 `6a6b9df06b26c2717ee0…`, the prefix pinned at b95ffba) for
    C_w40_g0_v0.3_L10 exactly, values and CIs, in all 7 scopes. Net in pp:
    - train +3.85 [+0.99, +7.09];
    - **val without 084 +3.31 [+0.75, +5.93]**;
    - val +3.10 [+0.95, +5.49];
    - the 42 +2.90 [+0.04, +6.04];
    - the 38 +5.49 [+1.84, +8.76].
  - The 5 spot calls match.
  - Median |C| 10,391 px; median illum pixels removed against the candidate 1,553.5.
  - weights/f_cand_ceiling/export.json `bb59df30e5822954e3a6`, export_pairs.json `d17735516a205e7f623a`.
- **Export gate:** the manifest is pinned in edge_pipeline/configs/pipeline_study/weights/f_cand_ceiling.json, SHA-256
  `2185546ebf4467c706d932b1be9744d31d9f0f9f522b0aef0fa015582feb3b13`. Recomputing from params on taiwei_cui_075 and
  adke_neel_028 reproduces it exactly.
- **Bundles:** bundle id ceiling_contour_weight (arm f, geometry none, regions frozen). Flags:
  ready/ceiling_contour_weight__screen.json (the screen12 images) first, then __panel4 and __all80.
- **Excluded from every stage:** the research session's region bundles, <Project>/pipeline_study/bundles/
  ceiling_contour/ (ready/ceiling_contour__all80.json, written at 8ce1849).
  - Their region route failed its gate (train choice −1.3 [−6.1, +4.1]), and the flag marks them "not gated".
  - No stage of this study uses them. pipeline_eval.py refuses them, and the shared README says so.
  - Their flag and files are left as the research session wrote them. bundles/ceiling_contour__material/ holds masks
    only and is the input of arm f.
- **Nothing adopted.**

## 2026-12-12: Correction to the arm f entry above: Stage 1 optimum outputs already existed when arm f was added (CORRECTION; branch pipeline-study)

- The entry above says no optimum result of Stage 1 existed in runs/ when arm f was added. **That is wrong.**
- When it was committed (6ade659), the GPU session had already written Stage 1 outputs for the 12 screening images:
  - runs/a_cfg3.g_none.r_frozen, runs/b_disc_cand.g_none.r_frozen and runs/c_disc_conf.g_none.r_frozen: 12 each;
  - d_soft_conf: in progress.
- **This session has not read, graded or opened any of them.** Arm f's definition, gate and manifest depend only on the
  research session's masks and stored readout, and on label-free maps.
- Arm f is therefore an addition after Stage 1's registration (ad1b70e) and after Stage 1 solving had begun, but before
  any Stage 1 result was evaluated.

## 2026-12-12: Pipeline study, Stage 0: bundles, manifests and ready flags written for the screening set and all 80; the evaluation tool reproduces Part L2's rows (STAGE 0 OUTPUTS; branch pipeline-study)

- **Order, as registered:**
  - The screening bundles for arms a–e (geometry none, regions frozen) were built and read back by the training repo's
    readers, and the registration was committed (ad1b70e). Only then were ready/<id>__screen12 and __panel4 written.
  - Then all 60 arm × geometry × region bundle ids for all 80 images: 4,800 bundles (4,725 new and 75 kept), 7
    workers, 35 min.
  - Then arm f (after its addendum, 6ade659): bundle id ceiling_contour_weight, with __screen, __panel4 and __all80.
- **Checks at write time (every bundle):**
  - the content hash is recomputed with bundle_reader and the bundle is read back with the env hash checked;
  - the R file passes the export gate;
  - the geometry file is the configuration-3 bundle's input;
  - candlink files match manifest_winner `fb901154…`.
  - a_cfg3.g_none.r_frozen's arrays equal the canonical configuration-3 bundle's bit for bit on all 80.
- **Load check with the training readers** (training env, 10 bundles): training.common.loss_inputs (e2e_solve's call,
  with an absolute bundle folder) and training.matinputs.read accept them and return the same w.
  - Mean w on taiwei_cui_075 / amir_adnan_071: a 0.811 / 0.838, b 0.877 / 0.910, c 0.876 / 0.912, d 0.884 / 0.918,
    e 0.965 / 0.977.
  - Arms c and d never reach the floor (min w 0.052–0.064).
- **Ready flags:** 128, every manifest's SHA-256 verified against its flag. The index is
  edge_pipeline/outputs/pipeline_study/ready_index.json, SHA-256
  `ba30019cdb4491197da5cddd2dc579db646dac56d79be3fc1d4d7a5bf576c025`.
  - Screening flags (manifest SHA-256 prefixes):
    - a_cfg3 `1960d66c1f6928fe`;
    - b_disc_cand `03d8332fe0ba922e`;
    - c_disc_conf `e139f20d3078c927`;
    - d_soft_conf `e3bd5bf57c354d6e`;
    - e_sobel_cont `7c71a65269d30a8b`;
    - ceiling_contour_weight `1a32dc389ddce34d`.
  - 61 bundle ids × all80 and × panel4. Bundles take 45 GB on F: (503 GB free before).
- **Shared README:** <Project>/pipeline_study/README.md (layout, e2e_solve call, the exclusion).
- **The evaluation tool** (training/tools/pipeline_eval.py, grader env), tested on configuration 3's stored outputs
  (e2e_cfg3, cap 40,000) for taiwei_cui_075 and amir_adnan_071, against configuration 3's 20k snapshot:
  - it runs end to end in 18 s: grading, the log L check, scopes, paired CIs and a panel;
  - **reproduction:** the 20k snapshot's rows (eligible and fail at τ 0.10 and 0.30) equal Part L2's stored base rows
    on all 174 pairs of the two images;
  - the 40k stored outputs differ from them on one pair at τ 0.10 (amir_adnan_071): ΔS 0.00, ΔSplit 0.10 +0.009.
  - Outputs: edge_pipeline/outputs/pipeline_study/eval_test/: results.json `1e8756b745a21816f844`, rows.json
    `476f07bf2cc0f928567e`, tables.md `b47bad1c9bcbe2d3d564`, panels/taiwei_cui_075.png `65bcd4e192ddcfaca892`.
- **Code changes since the registration commit** (6ade659):
  - pipeline_bundles: arm f's bundle-id alias and a --flag-set name;
  - pipeline_eval: refuses the excluded region bundles and finds the "__screen" manifest for screen12.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the solver and the optimum are untouched.

## 2026-12-12: Pipeline study: ranking scalar accepted; Split's definition, an equal-weight companion S_eq, a continuous-error guard and the common cap registered before Stage 1 is evaluated (owner; REGISTRATION ADDENDUM; branch pipeline-study)

- **Ranking scalar accepted (owner):** S = 100 × Split at τ* 0.30 on the stage's train images; τ 0.10 and the
  continuous errors per pair type beside it.
- **Split's definition:** METRICS.md "Addendum: Split's definition, …".
  - Split = (ER_i + ER_m) / 2. Each ER is a pooled ratio of sums over the eligible pairs of its kind (widened rule).
  - It weights the two kinds it covers equally. Leak (s_random) and Long-range (d_R) get weight 0, so **it does not
    weight all scored pair types equally.**
  - As the owner asked, S_eq = 100 × mean(ER_i, ER_m, ER_s_random, ER_d_R) at τ* is reported beside S. S ranks.
- **Guard (registered now):** an arm is flagged when any continuous error worsens against configuration 3 with the
  paired CI excluding 0, even when S improves.
  - The continuous errors: mean E of i, m, s_random and d_R; mean leaked fraction of i and m.
  - Scopes: train at every stage; also val without 084 at confirmation.
- **Cap:**
  - The GPU harness solved every Stage 1 arm so far at the frozen cap of 20,000. That is 60 solve records for a–e on
    screen12, all with cap 20,000; 2 converge before the cap (d and e, one image each). Arm f's solves are pending.
  - The tool now refuses runs at mixed caps.
  - **Reference:** the GPU session's own a_cfg3.g_none.r_frozen solve at 20,000. Its bundle is bit-equal to the
    canonical configuration-3 bundle. No stored snapshot is the reference.
- **The one-pair difference between the 20k snapshot and the 40k outputs** (Stage 0 test, taiwei_cui_075 and
  amir_adnan_071):
  - **The pair:** amir_adnan_071 t=1795413620783, an i pair.
  - **At τ 0.10:**
    - 20k: E 0.0818 (tolerance 0.10, passes); H_R 0.1021 against its widened tolerance max(τ, H_I 0.0777) + 1e-5 =
      0.10001, so it fails (bin overshoot, α 1.057);
    - 40k: E 0.0819; H_R 0.0873, so it passes.
  - At τ* 0.30 both pass, so S is the same (ΔS 0.00); ΔSplit 0.10 is +0.009 on the two images.
  - The difference is the profile test on one shadow edge. It is not the endpoint error.
  - **Reference:** the 20k cap (Part M ruling 1), and within this study the GPU session's own 20k solve. The 40k
    outputs (e2e_cfg3) were only the tool test's input.
- **Tool changes** (training/tools/pipeline_eval.py): S_eq and the per-kind error rates in the paired tables; the
  guard flags (vs configuration 3, per scope, and beside the stage rule); the cap check.
  - Re-tested on the two images: unchanged values, no flags (the 20k snapshot against the 40k outputs).

## 2026-12-12: Pipeline study: three headline errors at every stage, one tolerance rule (margin 0.5 points), and the rules of Stages 4–6 registered before any Stage 1 result is read (owner; REGISTRATION ADDENDUM; branch pipeline-study)

- **Definitions:** METRICS.md "Addendum: the three headline errors, one tolerance rule, and the rules of Stages 4–6".
- **At the time of registration:** the GPU session had not finished Stage 1 (arm f pending). This session had read,
  graded or opened no Stage 1 output.
- **Owner's rules, as given:**
  1. **Headline errors.** Split error (i and m pairs; ranks), leak error (s pairs, random pool) and long-range error
     (d pairs, same material), per scope at every stage. Each has paired image-bootstrap CIs against configuration 3
     and against the stage's best.
  2. **Tolerance rule.** A guarded metric may worsen against its reference by up to 0.5 points. An arm is blocked
     only if the lower bound of its paired 95% CI for the worsening exceeds 0.5. Reported: estimate, CI, and pass at
     0.25 and 1.0 (information). Stages 1–3: leak error guarded against configuration 3.
  3. **Stage 4.** Long-range error is co-primary. A region arm wins if its long-range error improves against the
     Stage 4 reference (CI excluding 0) and it passes the tolerance rule on split error. Among several, the best
     long-range error wins. If none qualifies, the reference stays.
  4. **Stages 5–6.** Rank by split error, with the leak guard and the long-range rule applied as above.
- **My readings, registered (the owner may overrule before Stage 1 is read):**
  - **"Points" for the continuous errors:** 100 × the metric's unit (mean E: 0.005 log units at 0.5; leaked
    fraction: percentage points). The continuous-error guard (8bb7cd7) now uses the tolerance rule, so "one rule for
    every guarded metric" holds. Its zero-margin flags stay as information.
  - **Stage 4:** the continuous-error guard still applies (registered for every stage). Leak error is reported but not
    guarded, because rule 3 names none.
  - **"The long-range rule" at Stages 5–6:** applied as Stage 4's when the configuration's regions differ from the
    reference's (must improve, CI excluding 0). Otherwise long-range error is guarded by the tolerance rule.
  - Stage 6 confirmation keeps §9's paired S condition on val without 084, with the guards evaluated there too.
- **Tool:** training/tools/pipeline_eval.py --stage-kind {weights, regions, cross, confirm}.
  - Tested on the Stage 0 test pair (2 images, 20k against 40k): all three kinds run; nothing is blocked; the Stage 4
    rule keeps the reference.

## 2026-12-12: Pipeline study, Stage 1 (smoothness-weight screening, 12 train images): d_soft_conf and e_sobel_cont are carried by the stage rule; d improves S against configuration 3 (−5.4 [−10.4, −1.3]); nothing is blocked; the gains come from the 38 (DIAGNOSTIC, SCREENING; branch pipeline-study)

- **Inputs:** the GPU session's solves for the six arms (geometry none, regions frozen) on screen12.
  - All 72 at cap 20,000; every solve's bundle content hash equals its manifest.
  - Arm f (ceiling_contour_weight) was run on the screening set only. Its three non-screening panel images were not
    queued, so arm f has a panel only for taiwei_cui_075.
- **Reference check (registered):** the GPU session's configuration-3 solve reproduces Part L2's stored 20k base rows
  on the 12 images: 1,263 pairs × 2 τ, 0 differences.
- **Ranking, train (12 images; S = 100 × Split at τ*, lower is better; Δ against configuration 3, paired 95% CI):**
  | arm | S | ΔS | S_eq | ΔS_eq | leak | Δleak | long-range | Δlong-range |
  |---|---|---|---|---|---|---|---|---|
  | d_soft_conf | 27.31 | −5.44 [−10.42, −1.26] | 20.84 | −4.25 [−7.94, −1.06] | 8.5 | −1.4 [−4.9, +1.4] | 20.3 | −4.7 [−9.0, +0.0] |
  | e_sobel_cont | 28.67 | −4.08 [−9.81, +1.18] | 22.53 | −2.56 [−6.45, +1.03] | 8.5 | −1.4 [−4.3, +1.2] | 24.3 | −0.7 [−3.4, +2.2] |
  | ceiling_contour_weight | 30.03 | −2.72 [−5.50, −0.69] | 22.52 | −2.57 [−4.27, −1.01] | 7.0 | −2.8 [−6.3, +0.0] | 23.0 | −2.0 [−5.3, +1.2] |
  | c_disc_conf | 30.35 | −2.40 [−5.65, −0.08] | 22.39 | −2.70 [−5.12, −0.59] | 6.6 | −3.3 [−6.6, −0.9] | 22.3 | −2.7 [−6.4, +1.3] |
  | b_disc_cand | 31.75 | −1.00 [−3.22, +0.77] | 23.61 | −1.48 [−2.89, −0.02] | 8.0 | −1.9 [−4.7, +0.0] | 23.0 | −2.0 [−4.4, +0.7] |
  | a_cfg3 (reference) | 32.75 | – | 25.09 | – | 9.9 | – | 25.0 | – |
  - Per type at τ*: d lowers ER_i 17.0 → 12.1 % and ER_m 48.5 → 42.5 %. Arm f lowers ER_m (−5.6 [−10.9, −0.9]) but not
    ER_i (+0.2).
- **Stage rule (§9):** the top 2 by train S are d_soft_conf (27.31) and e_sobel_cont (28.67).
  - The third, ceiling_contour_weight (30.03), is 1.36 points behind e, more than 0.5, so it is not carried.
  - **Carried to Stage 2: d_soft_conf and e_sobel_cont.**
  - d against e: ΔS −1.36 [−3.75, +0.90]; the screen does not separate them. e's own ΔS against configuration 3 spans
    0.
- **Guards (tolerance rule, margin 0.5; train):** nothing is blocked.
  - Leak worsening estimates are all negative (improvements). The largest upper bound is +1.36 (d); every lower bound
    is ≤ 0, so all pass at 0.25 and 1.0 too.
  - The continuous errors' worsening lower bounds are all < 0 (the largest is −0.72, b). There are no zero-margin
    flags.
- **By scope (ΔS against configuration 3):**
  - the 38 (6 images): d −10.73 [−18.20, −4.12], e −10.51 [−19.36, −4.38], f −5.41, c −3.58, b −2.48;
  - the 42 (6): every arm within ±1.1 points, every CI spanning 0;
  - glossy (2 images; information): every arm equal or worse (d +1.95, e +3.81);
  - non-glossy (10): d −8.29 [−13.02, −4.26], e −7.06.
- **Panels:** eval/stage1/panels/taiwei_cui_075.png (6 arms); eval/stage1_panel4/panels/ (070, 075, 084, adke_neel_054;
  arms a–e). On adke_neel_054, d relaxes a wide continuous band along the cast shadow where the discrete arms leave a
  broken line; e's weight is sparse and speckled over texture.
- **Caveats:** 12 images, 6 per group; the CIs are wide. Stage 1 screens; nothing is confirmed.
- **Outputs** (<Project>/pipeline_study/eval/; SHA-256 prefixes):
  - stage1/: results.json `f7be5b4edf2b248c443b`, rows.json `05e103707f0e020abc98`, tables.md `c0eadc1e84206eb9fd23`,
    panels/taiwei_cui_075.png `caf582ec773c11b362e8`;
  - stage1_panel4/: results.json `f3c45657471334b175ed`, tables.md `ccde5569b8880abd173f`; panels adke_neel_054
    `ee8f145270ee1955bd92`, taiwei_cui_070 `c232df34d61d5f0000bd`, taiwei_cui_075 `709b2ee99173c020609e`,
    taiwei_cui_084 `3a583975af4235c51114`.
- **Nothing adopted.**

## 2026-12-12: Pipeline study, Stage 1 re-rank on all 60 train images, and the overnight hand-off to Stage 2 (owner; REGISTRATION, before the GPU solves any expansion image; branch pipeline-study)

- **Re-rank (owner):**
  - Arms c_disc_conf, d_soft_conf, e_sobel_cont and ceiling_contour_weight (f) on all 60 train images.
  - The 12 screening images reuse their Stage 1 solves. The 48 others are new: 192 expansion solves, cap 20,000,
    bundles from the existing __all80 flags (the GPU runner's --subset --train-only).
  - Arms a and b are not re-run.
- **Configuration 3 = the stored 20k snapshot:** training/outputs/phase7m/M/iters_cfg3/cap_20000/<stem>.npz.
  - Pinned by <Project>/pipeline_study/manifests/snapshot_60.json (SHA-256
    `140129244212955f8956fef2ceb9fcc5b8b4b480561d651fd5563c0486993310`; 60 files).
  - log L = x₀·n + x₁·g, with n the isd of bundles/a_cfg3.g_none.r_frozen; log R = ℓI − log L (as Part L / L2).
  - The eval tool reads it as run a_cfg3.snapshot20k.
  - It reproduced the fresh Stage 1 solve on all 1,263 screening pairs.
  - Checked again here through the tool: on all 60 train images it reproduces Part L2's stored base rows, 12,908
    pair × τ calls, 0 differences.
- **The 60-image ranking replaces the 12-image ranking, whatever it says.** Same stage rule (top two, a third within
  0.5 points), same guards and tolerance rule (stage kind weights: leak and the continuous errors guarded against
  configuration 3, margin 0.5). Val is not touched.
- **Reported as in Stage 1, plus:**
  - the 42 and the 38 (train: 32 and 28 images);
  - the d − c paired comparison (ΔS, ΔS_eq, Δleak, Δlong-range per scope);
  - per-image ΔS for each arm (S per image = 100 × (ER_i + ER_m) / 2 at τ*, n/a without an eligible i or m pair).
- **Stage 2's weights** are the two (or three) arms this re-rank carries.
- **Wait condition (fixed; the Stage 1 one also waited for unrequested panel solves):**
  - all 192 requested files runs/<arm>/<stem>/<stem>_optimum.json exist (4 arms × the 48 images);
  - each of the 4 arm folders holds a _status__*.json newer than this registration;
  - no GPU runner process (training/tools/pipeline_study.py) is running.
  - It stops early if a new status file reports failures.
  - taiwei_cui_070 and adke_neel_054 already have Stage 1 panel solves for c, d and e. They are read only after the
    expansion's status files exist, so a re-solve is never read half-written.
- **Overnight hand-off (owner):**
  1. When the 192 have landed: run the registered re-rank, commit its results entry, and write
     <Project>/pipeline_study/ready/stage2_weights.json naming the carried arms (bundle ids and manifest SHA-256 of
     their screen12 and all80 manifests). Record the file's SHA-256 in DECISIONS.md.
  2. Then wait for Stage 2's 72 solves (3 second-derivative terms × 2 weights × the 12 screening images; the GPU
     session's registration 427f0f4) and evaluate them under the registered rules:
     - **matched convergence (GPU session's rule):** only runs that reached relative gap ≤ 1e-3 are ranked; runs at
       the cap are reported with their gap;
     - rank by S with the usual guards (stage kind weights), commit, and stop.
- **My readings for Stage 2, registered now:**
  - **Reference for the guards:** configuration 3 = the snapshot, on the 12 screening images.
  - **A configuration is ranked only if** all 12 of its images reached the gap. A configuration with any image at the
    cap is reported (per image gap) and not ranked, because S over a partial image set is not comparable.
  - **The first-derivative runs of the two carried weights** (Stage 1 solves at the cap) are reported beside them as
    information. They are not at matched convergence, so they are not ranked against the converged terms.
  - **Stage rule** among the ranked Stage 2 configurations: top two, plus a third within 0.5 points.

## 2026-12-12: Pipeline study, Stage 3 pre-screen at pair level: every geometry option relaxes material pairs far more than shadow pairs; the i-vs-m AUC falls for every arm × option (CI excluding 0); no option is flagged under 1 % (INFORMATION ONLY; changes nothing in Stage 3; branch pipeline-study)

- **Registration:** bb8bcb2 (METRICS.md "Addendum: Stage 3 pre-screen at pair level"), committed before computing.
  Run while the GPU session solved the Stage 1 expansion, with 4 workers, in 75 s.
- **Inputs:** arms c, d, e, f × geometry none / depth / depthfold / full on the 60 train images.
  - Pairs (annotations-v1.1): i 2,275, m 1,980, b 398, s 1,078, d 723.
  - The combined weights equal the all80 bundles' w (c, d, e on 3 images × 4 options).
- **Newly relaxed beyond the weight alone (train; share of the type's pairs, ρ 0.10 / 0.30 / 0.50):**
  | arm | option | i | m | b | s | d |
  |---|---|---|---|---|---|---|
  | c | depth | 0.1 / 0.1 / 0.3 | 1.5 / 2.6 / 3.9 | 0.5 / 1.5 / 2.0 | 1.3 / 1.2 / 1.6 | 0.0 / 0.3 / 1.1 |
  | c | depthfold | 0.3 / 0.4 / 1.0 | 3.3 / 5.8 / 8.5 | 0.5 / 1.5 / 2.3 | 7.9 / 7.6 / 6.8 | 2.1 / 2.4 / 3.5 |
  | c | full | 0.5 / 0.8 / 1.8 | 7.3 / 11.8 / 18.1 | 1.3 / 2.5 / 4.0 | 21.6 / 22.1 / 20.5 | 4.7 / 4.4 / 5.7 |
  | d | depth | 0.0 / 0.1 / 0.3 | 1.2 / 4.0 / 5.3 | 0.3 / 1.3 / 2.3 | 0.9 / 1.3 / 1.8 | 0.1 / 0.3 / 2.8 |
  | d | depthfold | 0.0 / 0.5 / 1.4 | 2.1 / 8.6 / 13.4 | 0.3 / 1.8 / 3.5 | 4.1 / 7.6 / 7.7 | 1.2 / 2.4 / 6.9 |
  | d | full | 0.1 / 1.1 / 2.9 | 4.7 / 17.8 / 27.5 | 0.5 / 3.0 / 6.3 | 13.2 / 23.2 / 23.3 | 2.5 / 5.3 / 11.5 |
  | e | depth | 0.2 / 0.5 / 0.6 | 3.4 / 5.5 / 6.2 | 1.5 / 2.3 / 3.3 | 1.8 / 2.1 / 2.2 | 0.4 / 1.9 / 3.5 |
  | e | depthfold | 0.6 / 1.9 / 3.2 | 7.5 / 12.9 / 15.3 | 1.8 / 4.8 / 7.3 | 6.7 / 9.3 / 8.1 | 1.0 / 4.7 / 8.3 |
  | e | full | 1.3 / 3.6 / 5.9 | 14.7 / 25.4 / 30.3 | 2.5 / 6.5 / 12.3 | 17.8 / 24.3 / 23.8 | 1.4 / 6.9 / 12.4 |
  | f | depth | 0.5 / 0.4 / 0.4 | 5.5 / 5.5 / 4.8 | 3.5 / 3.0 / 2.5 | 2.2 / 1.7 / 1.6 | 1.4 / 1.1 / 1.0 |
  | f | depthfold | 1.5 / 1.3 / 1.4 | 13.8 / 13.9 / 12.5 | 7.0 / 7.0 / 6.5 | 9.5 / 8.4 / 7.0 | 4.8 / 4.8 / 4.1 |
  | f | full | 3.9 / 3.7 / 3.6 | 28.1 / 27.2 / 25.4 | 10.1 / 10.3 / 10.1 | 25.8 / 24.2 / 21.0 | 8.9 / 8.0 / 7.1 |
  - Geometry newly relaxes **m pairs 5–30× as often as i pairs** in every combination. s and d pairs are hit too
    (full: s 13–26 %).
- **ΔAUC (i vs m, train; combination − weight alone):**
  - depth: −0.020 (f) to −0.050 (e);
  - depthfold: −0.022 (f) to −0.079 (e);
  - full: −0.094 (f) to −0.200 (e).
  - Every CI excludes 0. AUC alone: c 0.829, d 0.858, e 0.834, f 0.769.
  - The drop is larger in the 38 (full: −0.19 to −0.34) than in the 42 (−0.07 to −0.15).
- **Δ m false relaxation at the candidate's train i recall (r0 0.928):**
  - c: +0.038 / +0.063 / +0.126 (depth / depthfold / full);
  - d: +0.048 / +0.111 / +0.225;
  - e: +0.040 / +0.076 / +0.157.
  - Every CI is above 0.
  - **f: n/a.** f's i recall at any relaxation > 0 is 0.912, below r0, so the matched threshold would be 0 (the first
    run printed a degenerate 1.000; the tool now reports n/a).
- **1 % flag:** no option is flagged (under 1 % of every type at all three ρ). The only row under 1 % of every type is
  d + depth in the 38 at ρ 0.10 (i 0.0, m 0.2, b 0.0, s 0.5, d 0.0 %). It is not flagged at 0.30 or 0.50.
- **Reading (information only):** at pair level the geometry options add relaxation mostly where material edges are,
  and least for depth alone. This changes nothing in Stage 3 unless the owner says so.
- **Outputs** (edge_pipeline/outputs/pipeline_study/geom_prescreen/; SHA-256 prefixes): results.json
  `e08f5801874140cb9440`, tables.md `5fdd8597f2ff11eb5789`, pair_values.npz `6a44419005c26eb02ae2`, pair_meta.json
  `f3f13c902b96f2675db3`.

## 2026-12-12: Pipeline study, amendment before Stage 2: the reference grade drift D, and Stage 2 ranks solves at gap ≤ G (owner; REGISTRATION, before D is computed and before Stage 2 runs; branch pipeline-study)

- **Why (owner):** the first-derivative term never reached the 1e-3 bar. The Stage 1 solves stopped at the 20k cap on
  11–12 of 12 images (gap about 0.4–0.5 %). The 1e-3 rule of the hand-off (7c7e506) would compare Stage 2's terms
  against a bar the reference itself does not meet.
- **1. D, the reference grade drift:**
  - **What:** configuration 3's 20k solves (Part M batch_cfg3: training/outputs/phase7m/M/batch_cfg3/<stem>/
    <stem>_optimum.npz) against its cached 40k-cap solves (e2e_cfg3/<stem>/<stem>_optimum.npz). These are the folders
    the report session named in its amendment on report-assets (be28ee1).
  - **Images:** the 60 train images.
  - **Same loss inputs (checked before registration, label-free):** the two folders' bundles are array-equal in w,
    isd, group_ids and the band / sky / saturated / small masks on all 60. Only the provenance meta (and so the
    content hash) differs, so D isolates the cap.
  - **Readout** (pipeline_eval.py, the grader at τ 0.10 and 0.30, widened rule, pairs not used_in_loss):
    - **graded pairs changed:** pairs whose call (fail or pass) differs between the two, among pairs eligible in
      both (eligibility is image-only), at τ 0.30 and 0.10, in total and per image, by kind;
    - **ΔS** = S(40k) − S(20k) on the 60, with the paired image-bootstrap CI (2000, rng 0); per scope (the 42, the 38)
      beside it;
    - **information:** the same between the stored 20k snapshot (iters_cfg3/cap_20000, the re-rank's reference) and
      batch_cfg3.
  - Committed when computed.
- **2. Hand-off amended (replaces the 1e-3 rule of 7c7e506 for Stage 2):**
  - **G** = the largest gap at stop among the 72 Stage 1 solves (6 arms × screen12), as the GPU session registers it.
    My own read of the 72 solve records gives max gap_rel 0.0375 (a_cfg3 on baskar_akilan_051; 2 of 72 converged).
    The GPU session's registered G is used; a mismatch is reported.
  - **A Stage 2 solve is ranked if its gap at stop ≤ G.** Solves above G are reported with their gap and are not
    ranked.
  - **First-derivative solves** reuse Stage 1 and count by definition. They are ranked with the Stage 2 terms. This
    replaces my earlier reading (7c7e506) that kept them out.
  - **My reading, kept:** S needs a configuration's whole image set. A configuration (term × weight) is ranked if all
    12 of its solves are ≤ G. One with any solve above G is reported per image with its gaps and not ranked.
  - The rest of the hand-off stands: rank by S, stage rule (top two, a third within 0.5), guards against
    configuration 3 under the tolerance rule (stage kind weights), commit, stop.

## 2026-12-12: Pipeline study, D (the reference grade drift): configuration 3 at the 40k cap changes 10 of 5,550 graded pairs at τ* (6 of 60 train images; ΔS −0.03 [−0.22, +0.11] points) and 17 of 5,909 at τ 0.10 (ΔSplit 0.10 −0.17 [−0.38, −0.01]); the 20k snapshot equals the 20k batch exactly (RESULT; branch pipeline-study)

- **Registration:** 5d29938. Graded with pipeline_eval.py (--allow-mixed-cap, which D needs by definition) on the 60
  train images.
  - 20k = Part M batch_cfg3 (cap 20,000).
  - 40k = e2e_cfg3 (cap 40,000).
  - Same loss inputs on all 60 (checked).
- **Graded pairs changed, 20k → 40k (eligibility identical in both):**
  - **τ* 0.30: 10 of 5,550 eligible pairs, on 6 images.**
    - Per image: acharya_mrudula_076 3, acharya_mrudula_048 2, amir_adnan_080 2, visaria_keval_025 1,
      taiwei_cui_071 1, visaria_keval_093 1.
    - By kind: i 3 fail → pass; m 2 fail → pass and 3 pass → fail; d_R 1 each way.
  - **τ 0.10: 17 of 5,909, on 13 images.**
    - Per image: taiwei_cui_100, visaria_keval_025, acharya_mrudula_076 and adke_neel_099 2 each; taiwei_cui_079,
      amir_adnan_096, baskar_akilan_068, visaria_keval_076, baskar_akilan_013, visaria_keval_018, baskar_akilan_054,
      amir_adnan_066 and amir_adnan_071 1 each.
    - By kind: i 4 fail → pass; m 5 fail → pass and 2 pass → fail; s_random 2 fail → pass; d_R 3 fail → pass and 1
      pass → fail.
- **Change in S (40k − 20k; paired image-bootstrap CI):**
  - train (60) −0.03 [−0.22, +0.11] points (S 36.84 at 20k);
  - the 42 (32) −0.03 [−0.23, +0.11];
  - the 38 (28) +0.02 [−0.28, +0.33].
  - At τ 0.10: ΔSplit −0.17 [−0.38, −0.01] points on train.
- **The stored 20k snapshot (iters_cfg3/cap_20000, the re-rank's reference) against batch_cfg3:** 0 pairs changed at
  either τ, ΔS 0.00. The two 20k references are interchangeable for grading.
- **Reading:** running the first-derivative term twice as long moves S by about 0.03 points on train, within ±0.3.
  That is far below the 0.5-point stage margin and the Stage 1 differences between arms (1–5 points).
- **Outputs** (edge_pipeline/outputs/pipeline_study/D_drift/; SHA-256 prefixes): results.json `8ac71876200154012204`,
  rows.json `8abff8a66cac2ffb6f4c`, tables.md `2d8eaecd591ce028d92e`, pair_changes.json `7f862c03256b8a10e21b`.

## 2026-12-12: Pipeline study, addition to the 60-image re-rank report: ΔS split into ΔER_i and ΔER_m (owner; REGISTRATION, before the re-rank is computed; branch pipeline-study)

- For each arm, against configuration 3 (the 20k snapshot), at τ* 0.30, in points: ΔS, ΔER_i (the change in the
  shadow-pair failure rate) and ΔER_m (the material-pair failure rate). Each has a paired 95% image-bootstrap CI
  (2000, rng 0; the same resamples as ΔS).
- Scopes: the 60 train images, the 42 (32) and the 38 (28).
- ΔS = ½ ΔER_i + ½ ΔER_m exactly, so the table shows which pair type drives each arm's change.
- **Tool:** pipeline_eval.py tables add "ΔS split into ΔER_i and ΔER_m" for every scope. Tested on the Stage 0 test
  pair.
- Reporting only; the ranking, stage rule and guards are unchanged.

## 2026-12-12: Pipeline study, amendment to the Stage 2 ranking: rank on the 2× solutions, only where S is stable within 0.5 points; the Laplacian is never carried (owner; REGISTRATION, before any Stage 2 result lands; replaces "ranked if gap ≤ G" of 5d29938; branch pipeline-study)

- **Solutions:** the GPU session saves each second-derivative solve twice: when it reaches gap ≤ G, and at twice that
  solve's iteration count (the 2× solution).
- **Rule (owner):**
  - **Rank on the 2× solutions,** and only term × weight combinations whose S moves by ≤ 0.5 points between the two
    solutions. That is |S(2×) − S(at G)| over the 12 screening images, S = 100 × Split at τ*.
  - **The others are reported, unranked,** with that change and their gaps (per image, at both saves).
  - **The Laplacian is reported but never carried to Stage 3.**
  - **First-derivative solves reuse Stage 1** (the carried arms' screen12 solves at the 20k cap) and count by
    definition.
- **My readings, registered:**
  - **Missing solutions:** a combination is stability-tested only if all 12 images have both saves. One with any
    image that never reached gap ≤ G (so it has no G or 2× save) is reported with its gaps, unranked.
  - **The Laplacian** is shown in the tables with its S and stability. It is excluded from the stage rule's carry and
    from "the stage's best" used for the paired comparisons.
  - **The ranked set:** the stable Hessian and mix combinations on their 2× solutions, plus the first-derivative
    solves of the two carried weights. They are ranked by train S on the 12 screening images.
  - **Stage rule:** top two, plus a third within 0.5 points.
  - **Guards:** against configuration 3 (the 20k snapshot on screen12) under the tolerance rule (stage kind weights:
    leak and the continuous errors, margin 0.5). Blocked combinations are named. The carry decision is the owner's,
    as in Stage 1.
  - The stability check uses the same grader readout (τ 0.30, widened rule, pairs not used_in_loss). It is computed
    for every second-derivative combination, the Laplacian included.
- The rest of the hand-off stands. After evaluating Stage 2: commit, and stop.

## 2026-12-12: Pipeline study, Stage 1 re-rank on all 60 train images: by S the order is d, e, c, f; e and f are blocked by the tolerance rule (shadow-pair mean E worsens beyond 0.5 points), so the carried weights are d_soft_conf and c_disc_conf (RESULT, replaces the 12-image ranking; branch pipeline-study)

- **Registration:** 7c7e506, with the additions 339a8a6 (ΔS split) and 5d29938 / 517cd6f (Stage 2 amendments).
- **Inputs:** the 192 expansion solves, all landed by 23:21: 4 arms × 48, 0 failed, cap 20,000, each status file new.
  - With the 12 screening solves, each arm has 60 train images.
  - Configuration 3 = the stored 20k snapshot (snapshot_60.json).
  - Val is not touched.
- **Train, 60 images** (S = 100 × Split at τ*; Δ against configuration 3 with paired 95% CI; points):
  | arm | S | ΔS | ΔER_i | ΔER_m | Δleak | Δlong-range | S_eq |
  |---|---|---|---|---|---|---|---|
  | configuration 3 | 36.84 | – | – | – | – | – | 26.60 |
  | d_soft_conf | 32.24 | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | −1.11 [−2.42, +0.00] | −1.76 [−4.00, +0.49] | 23.59 |
  | e_sobel_cont | 33.18 | −3.66 [−5.98, −1.50] | +1.51 [−1.65, +4.40] | −8.84 [−12.02, −5.99] | −0.93 [−2.29, +0.27] | +0.29 [−2.01, +2.55] | 24.61 |
  | c_disc_conf | 33.94 | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | −1.86 [−3.21, −0.72] | −1.91 [−3.94, +0.00] | 24.21 |
  | ceiling_contour_weight | 34.56 | −2.28 [−3.63, −1.02] | +0.31 [−1.31, +1.96] | −4.87 [−7.25, −2.65] | −1.30 [−2.60, −0.25] | +0.29 [−1.94, +2.64] | 25.21 |
  - **Every arm's gain comes from material pairs** (ΔER_m −4.9 to −8.8). ΔER_i is within ±1.5 points and spans 0 for
    every arm.
- **ΔS split, the 42 (32 images) and the 38 (28):**
  - **the 42:**
    - d −3.28 [−6.18, −0.52] (ER_i +2.28 [−2.00, +6.62], ER_m −8.84);
    - e −2.17 [−4.85, +0.32] (ER_i **+4.09 [+1.44, +6.52]**, ER_m −8.42);
    - c −2.60 [−4.80, −0.53] (ER_i −0.54, ER_m −4.67);
    - f −2.00 [−3.60, −0.34] (ER_i +1.01, ER_m −5.00).
  - **the 38:**
    - d −7.17 [−10.07, −3.97] (ER_i −5.53 [−12.22, +0.90], ER_m −8.82);
    - e −6.92 [−9.98, −4.22] (ER_i −3.55, ER_m −10.29);
    - c −3.84 [−6.09, −1.65] (ER_i −0.92, ER_m −6.76);
    - f −2.73 [−4.96, −0.74] (ER_i −1.05, ER_m −4.41).
- **d − c (paired):**
  - train: ΔS −1.70 [−3.09, −0.37], Δleak +0.74 [+0.19, +1.37], Δlong-range +0.15 [−1.17, +1.57], ΔS_eq −0.63
    [−1.43, +0.16];
  - the 42: ΔS −0.68 [−2.00, +0.75];
  - the 38: ΔS −3.33 [−5.73, −0.94].
- **Per-image ΔS** (tables.md lists every image; one image is n/a, with no eligible i or m pair at τ*), better / worse
  / equal:
  - c 34 / 16 / 9 (from −25.4 to +11.5);
  - d 39 / 16 / 4 (−26.0 to +15.4);
  - e 37 / 19 / 3 (−38.0 to +11.1);
  - f 28 / 18 / 13 (−15.4 to +15.4).
- **Guards (tolerance rule, margin 0.5 points; train):** the shadow-pair mean E (‖ΔℓR‖) rises for every arm against
  configuration 3 (0.183 log units → c 0.196, d 0.206, f 0.206, e 0.211). Worsening in points (100 × log units):
  - c +1.30 [−0.25, +2.79]: passes;
  - d +2.28 [+0.16, +4.55]: passes (lower bound 0.16 ≤ 0.5);
  - **e +2.76 [+0.78, +4.56]: blocked;**
  - **f +2.22 [+0.92, +3.49]: blocked.**
  - At margin 1.0 all four pass; at 0.25, e and f fail (f also on leaked fraction i, +1.33 [+0.45, +2.22]).
  - The leak error improves for every arm, so no leak block.
  - Zero-margin flags (information): d mean E_i; e and f mean E_i and leaked i.
- **Stage rule (§9) with the guards:**
  - by S alone: d 32.24, e 33.18, c 33.94, f 34.56;
  - e and f are blocked, and a blocked arm is not carried;
  - among the unblocked: d, then c (33.94); no third (f is blocked).
  - **Carried to Stage 2: d_soft_conf and c_disc_conf.**
- **The carry depends on a registered reading (7ba22fc):** "points" for mean E means 100 × log units, so 0.5 points =
  0.005 log units.
  - The owner had not explicitly confirmed it. Under any margin from 0.92 points up (e.g. 1.0), e is not blocked, and
    the carry would be d and e (by S).
  - I applied the registered rule. The owner can overrule before Stage 2 is evaluated; Stage 2's weights are in
    ready/stage2_weights.json.
- **Replaces the 12-image ranking, as registered.** Stage 1's screen had carried d and e (e was not blocked on 12
  images).
- **Panels:** eval/stage1_rerank60/panels/ (070, 075, adke_neel_054; the train panel images).
- **Outputs** (<Project>/pipeline_study/eval/stage1_rerank60/; SHA-256 prefixes): results.json
  `64087bd3e99c3f5aa01f`, rows.json `b8c726ef5bd7e31b46d8`, tables.md `777ae415476ad9bd0994`; panels adke_neel_054
  `49119554feba95caee2b`, taiwei_cui_070 `6bee934dea86f9d186b3`, taiwei_cui_075 `5d31c9cc484da7a4112d`.
- **Nothing adopted.**
- **Hand-off file:** <Project>/pipeline_study/ready/stage2_weights.json, SHA-256
  `0b227297980af23436b07d423a07f2e80d16d681e05a3ed86e1fafc7a06eb7cc` (written after febbf31).
  - It names d_soft_conf.g_none.r_frozen (screen12 manifest `e3bd5bf5…`, all80 `a764f86f…`) and
    c_disc_conf.g_none.r_frozen (screen12 `e139f20d…`, all80 `5a0d3ff7…`).
  - It also records why e and f are not carried.

## 2026-12-12: Pipeline study: ruling on "points" for continuous errors (confirmed), the carry stays d and c, and a Stage 2 addition on the shadow residual (owner; RULING + REGISTRATION, before any Stage 2 result lands; branch pipeline-study)

- **Ruling (owner):** the registered reading stands. 0.5 points on a continuous error = 0.005 log units (points = 100
  × log units, the same scale as S), as registered before computing (7ba22fc). It is recorded in METRICS.md as
  confirmed for the rest of the study.
- **The carry is d_soft_conf and c_disc_conf.** ready/stage2_weights.json stays as written (SHA-256 `0b227297…`).
- **Stage 2 addition (owner):**
  - For every term × weight, report the shadow-pair mean E (‖ΔℓR‖ at τ 0.10 eligibility, the shadow residual) and
    ER_i at τ*. Each is compared against configuration 3 (the 20k snapshot) and against the same weight's
    first-derivative solve (Stage 1, screen12), with paired 95% image-bootstrap CIs (2000, rng 0), in points.
  - The question: does a second-derivative term recover the shadow residual that every weight arm worsened?
    (Re-rank: mean E_i +1.3 to +2.8 points for every arm.)
  - Reported for all six term × weight combinations (the Laplacian included), on the 2× solutions. The stop-at-G
    solutions are beside them as information.
  - Reporting only; ranking, stability and guards as amended (517cd6f).
- **Tool:** pipeline_eval.py --compare X=Y now also gives ΔER_i, ΔER_m and Δ mean E i, in points with paired CIs.
- **Housekeeping (no text changed):** the Stage 1 results entry's "Outputs" and "Nothing adopted" bullets had been
  separated from their entry. The re-rank registration (7c7e506) was inserted after that entry's "Caveats" line, so
  later entries went between. They are moved back under "Caveats"; the file's line multiset is unchanged.

## 2026-12-13: Pipeline study, Stage 2 addition: arm e (Sobel continuous) joins Stage 2 as a reference arm (owner; REGISTRATION, before any Stage 2 result is read; branch pipeline-study)

- **Why (owner):** a reference arm for Prof. Maxwell's question about a continuous Sobel base.
- **At registration (00:26):**
  - The GPU session had started Stage 2. Folders runs/d_soft_conf.g_none.r_frozen.l_{hessian, laplacian, mix} and
    runs/c_disc_conf.g_none.r_frozen.l_hessian (with .stopG) exist.
  - This session has read, graded or opened none of them.
- **Files:**
  - ready/stage2_weights.json stays as written: d and c, the registered carry (`0b227297…`).
  - **ready/stage2_extra.json, SHA-256 `8469562456f0a0b54f63bd90d1a64060dbc9739026fce552e9e5916fce95e6e6`**, names
    e_sobel_cont.g_none.r_frozen with its screen12 manifest (`7c71a65269d30a8bafaf63fc8bfcbb5f17a6f9ff9928346d6eda3943d24ba9a7`)
    and all80 manifest (`f45756bf1dc37f07f34e324713e742483ae5b19225d3439892701dfd3cfe574c`). Terms: hessian, mix,
    laplacian, which is 36 solves on screen12.
- **Rules (owner):**
  - e's first-derivative combination stays blocked by the Stage 1 guard (shadow-pair mean E +2.76 [+0.78, +4.56]
    points on the 60).
  - e's Hessian and mix combinations face the same guards as every combination: the stability test (517cd6f) and the
    tolerance rule against configuration 3. One that passes is eligible to carry to Stage 3 under the stage rule.
  - The Laplacian is never carried.
- **Order (owner):**
  1. Evaluate d and c as soon as their 72 solves land, and commit.
  2. Then evaluate e's 36 solves as an addendum and re-apply the stage rule across all ranked combinations.
  3. Report e's shadow-pair mean E and ER_i per term, against configuration 3 and against e's own first-derivative
    solve (as 2026-12-12's Stage 2 addition), since that is why it was blocked.
- **My readings, registered:**
  - **e's first-derivative solve** (Stage 1, screen12) is the comparison baseline for e's terms. It is not ranked,
    because it is blocked.
  - **"Re-apply the stage rule across all ranked combinations":** one ranking by train S on screen12 over every
    stable, unblocked combination: the first-derivative solves of d and c, and the Hessian and mix combinations of d,
    c and e. The stage rule is top two plus a third within 0.5 points. The Laplacian is excluded from the carry.
  - **Wait conditions:** two separate waits.
    - d and c: the six folders <d|c>.g_none.r_frozen.l_<term>, 12 solve records each, each with a status file
      reporting no failure.
    - e: the three e folders, likewise.
    - Neither wait requires the GPU runner to be idle, because the other arm may still be solving.

## 2026-12-13: Pipeline study, Stage 2 (d and c): every second-derivative term recovers the shadow residual, but the Hessian and the Laplacian do it by pushing material edges into L and are blocked; mix is stable and unblocked; the stage rule carries d first-derivative and d + mix (RESULT; e follows as an addendum; branch pipeline-study)

- **Inputs:** the 72 solves for d and c (3 terms × 2 weights × screen12), all landed by 01:03, 0 failed.
  - Each has its stop-at-G save, G = 0.03747 (GPU-registered). The largest gap at the G save was 3.73e-2.
  - The 2× solutions' gaps are at most 1.27e-2.
  - Configuration 3 = the 20k snapshot. The first-derivative solves are Stage 1's.
- **Stability (|S(2×) − S(G)| ≤ 0.5 points; all 12 images have both saves):**
  - d: hessian +0.00, mix +0.10, laplacian +0.19;
  - c: hessian +0.38, mix +0.27, **laplacian +0.65 (unstable)**.
- **Train, screen12** (points; Δ against configuration 3 with paired 95% CI; configuration 3 S 32.75):
  | combination | S | ΔS | ΔER_i | ΔER_m | Δleak | Δlong-range | blocked by |
  |---|---|---|---|---|---|---|---|
  | d first-derivative | 27.31 | −5.44 [−10.42, −1.26] | −4.86 | −6.02 | −1.41 | −4.73 | none |
  | **d + mix** | **28.05** | −4.70 [−8.98, −1.21] | −7.89 [−17.28, +0.00] | −1.50 [−4.94, +2.96] | −2.82 | −4.05 | none |
  | c first-derivative | 30.35 | −2.40 [−5.65, −0.08] | −1.42 | −3.38 | −3.29 | −2.70 | none |
  | c + mix | 30.93 | −1.82 [−4.08, +0.48] | −6.28 [−11.78, −1.16] | +2.63 [−0.35, +7.30] | −2.35 | −1.35 | none |
  | d + hessian | 36.55 | +3.80 [−0.86, +8.43] | −9.31 | +16.92 [+11.95, +21.88] | −4.23 | +6.08 | mean E m, leaked m |
  | c + hessian | 37.45 | +4.70 [+0.43, +8.87] | −7.89 | +17.29 | −1.88 | +6.08 | mean E m, leaked m |
  | d + laplacian | 37.52 | +4.77 | −8.50 | +18.05 | −2.82 | +5.41 | mean E m, leaked m |
  | c + laplacian | 38.78 | +6.03 | −7.49 | +19.55 | −2.35 | +4.05 | mean E m, leaked m (and unstable) |
  - **The Hessian and Laplacian guard failures** (worsening against configuration 3, points):
    - material mean E +8.8 to +10.8 (lower bounds +5.8 to +7.7);
    - material leaked fraction +24.8 to +30.5;
    - blocked at 0.25, 0.5 and 1.0.
  - **Mix passes:** its largest worsening is material leaked fraction +4.20 [−1.97, +11.84] (d) and +2.62 [−0.38,
    +5.26] (c).
- **The owner's question, the shadow residual** (shadow-pair mean E on the 2× solutions, points; paired CIs):
  | combination | mean E i | vs configuration 3 | vs same weight's first derivative | ΔER_i vs first derivative |
  |---|---|---|---|---|
  | d + hessian | 0.1000 | −3.95 [−6.84, −1.98] | −3.53 [−5.52, −1.28] | −4.45 [−7.10, −1.94] |
  | d + mix | 0.1136 | −2.59 [−5.67, −0.66] | −2.17 [−3.43, −0.70] | −3.04 [−4.55, −1.36] |
  | d + laplacian | 0.0985 | −4.10 [−6.79, −2.33] | −3.68 [−5.71, −1.11] | −3.64 [−5.57, −2.03] |
  | c + hessian | 0.1117 | −2.79 [−4.42, −1.50] | −2.35 [−4.01, −0.76] | −6.48 [−11.79, −1.60] |
  | c + mix | 0.1207 | −1.89 [−3.39, −0.84] | −1.45 [−2.42, −0.44] | −4.86 [−8.92, −1.06] |
  | c + laplacian | 0.1125 | −2.70 [−4.05, −1.62] | −2.26 [−3.82, −0.50] | −6.07 [−11.36, −1.74] |
  - **Yes, every second-derivative term recovers it.** Against its own first-derivative solve, shadow-pair mean E
    falls (every CI below 0), to below configuration 3's, and shadow failures fall by 3–6.5 points.
  - **The cost is on material pairs.** Against the first derivative, ER_m rises +20.7 to +24.1 (Hessian, Laplacian)
    and +4.5 / +6.0 (mix, d / c). Long-range error rises +6.8 to +10.8 for the Hessian and Laplacian.
  - Mix against its first derivative: ΔS +0.74 [−1.02, +3.16] (d), +0.58 [−1.49, +3.17] (c).
- **By scope (S):**
  - the 42: d + mix 26.85 against d 27.29;
  - the 38: d + mix 35.84 against d 31.49.
  - The material cost falls on the 38.
- **Stage rule** over the ranked (stable, unblocked) combinations, the Laplacian excluded from the carry:
  - by train S: d first-derivative 27.31, d + mix 28.05, c first-derivative 30.35, c + mix 30.93;
  - c is not within 0.5 points of 28.05.
  - **Carried to Stage 3 so far: d first-derivative and d + mix.** e's addendum may change this when the stage rule is
    re-applied (3d95598).
- **Outputs** (<Project>/pipeline_study/eval/stage2_dc/; SHA-256 prefixes): results.json `3b429b27d02454145b78`,
  rows.json `e3959495b837d449018e`, tables.md `c1ef6c91cc47bfa45299`, stage2_rank.json `77ee0b571f0a04e750ab`,
  stage2_rank.md `bae435034f797b70178b`.
  - Code: training/tools/pipeline_stage2.py (the ranking rules), with pipeline_eval.py.
- **Nothing adopted.**

## 2026-12-13: Pipeline study, Stage 2 addendum (arm e, Sobel continuous): e + mix is stable and unblocked (S 29.40) but 1.35 points behind d + mix; the Hessian and Laplacian are blocked as for d and c; the stage rule re-applied across all ranked combinations still carries d first-derivative and d + mix (RESULT; branch pipeline-study)

- **Registration:** 3d95598 (e joins Stage 2 as a reference arm; ready/stage2_extra.json `84695624…`).
- **Inputs:** e's 36 solves landed by 01:43, 0 failed; all 12 images have both saves.
  - Gaps: at most 3.75e-2 at the G save (G 0.03747), at most 1.28e-2 at 2×.
  - Evaluated together with d and c (eval/stage2_all), with the same reference (the 20k snapshot) and resamples. d's
    and c's numbers are unchanged from f9cf5ad.
- **e per term** (screen12, train; points; Δ against configuration 3 with paired 95% CI; configuration 3: mean E i
  0.1395, ER_i 17.0 %):
  | e combination | S | ΔS | stable (S(2×) − S(G)) | ΔER_m | blocked by |
  |---|---|---|---|---|---|
  | first-derivative (Stage 1) | 28.67 | −4.08 [−9.81, +1.18] | by definition | −4.51 | **the Stage 1 guard** (60 images) |
  | hessian | 36.83 | +4.08 [−1.57, +9.11] | yes (−0.19) | +17.67 [+12.60, +22.82] | mean E m +9.48 [+5.11, +13.37], leaked m +26.72 |
  | **mix** | **29.40** | −3.35 [−8.30, +0.47] | yes (−0.19) | +0.38 [−3.73, +4.76] | none (largest: leaked m +5.76 [−1.90, +15.39]) |
  | laplacian | 36.05 | +3.30 [−2.70, +8.98] | **no (−0.58)** | +16.92 | mean E m +10.47 [+6.17, +14.31], leaked m +29.89 |
- **e's shadow residual** (the reason e was blocked; shadow-pair mean E and ER_i on the 2× solutions):
  | e combination | mean E i | ER_i | Δ mean E i vs configuration 3 | ΔER_i vs configuration 3 | Δ mean E i vs e's first derivative | ΔER_i vs e's first derivative |
  |---|---|---|---|---|---|---|
  | first-derivative | 0.1281 | 13.4 | −1.15 [−5.31, +1.55] | −3.64 [−14.29, +5.13] | – | – |
  | hessian | 0.0994 | 7.5 | −4.01 [−6.91, −2.22] | −9.51 [−19.12, −1.89] | −2.87 [−4.87, −0.63] | −5.87 [−9.74, −1.36] |
  | mix | 0.1107 | 9.9 | −2.89 [−6.53, −0.66] | −7.09 [−16.52, +0.21] | −1.74 [−2.84, −0.60] | −3.44 [−6.44, −0.34] |
  | laplacian | 0.0975 | 6.7 | −4.20 [−6.72, −2.65] | −10.32 [−19.62, −2.91] | −3.05 [−5.33, −0.40] | −6.68 [−10.07, −2.66] |
  - **Every e term recovers the shadow residual.** Shadow-pair mean E falls against e's first derivative (every CI
    below 0) and below configuration 3's.
  - **The 12-versus-60 caveat:** on these 12 screening images e's first derivative does not show the shadow worsening
    that blocked it on the 60 (−1.15 here against +2.76 [+0.78, +4.56] on the 60). Stage 2's guards are evaluated on
    the 12, as registered, so e + mix's "unblocked" is a 12-image finding.
  - **As for d and c, the price is on material pairs:** against e's first derivative, ER_m rises +22.2 (Hessian), +21.4
    (Laplacian) and +4.9 [+1.6, +8.6] (mix). Mix: ΔS +0.72 [−2.08, +3.56].
  - By scope: e + mix scores 28.88 in the 42 (e first-derivative 29.17) and 34.46 in the 38 (31.72).
- **Stage rule re-applied across all ranked combinations** (stable, unblocked; the Laplacian excluded from the carry;
  e's first derivative blocked):
  - by train S: d first-derivative 27.31, d + mix 28.05, **e + mix 29.40**, c first-derivative 30.35, c + mix 30.93;
  - the third (e + mix) is 1.35 points behind the second, outside 0.5.
  - **Carried to Stage 3: d_soft_conf first-derivative and d_soft_conf + mix.** This is unchanged by the addendum.
- **Outputs** (<Project>/pipeline_study/eval/stage2_all/; SHA-256 prefixes): results.json `38764a626bab358a6689`,
  rows.json `52e771cf63f4d71f2dc1`, tables.md `89cdf0588a71c5f5fdfe`, stage2_rank.json `3af5642b9fbc40792b87`,
  stage2_rank.md `c5fd13e4e5da0c7f522f`.
- **Stopped.** Nothing adopted.

## 2026-12-13: Pipeline study, Stages 3 and 4 and the loss-term re-rank on 60: registration (owner; REGISTRATION, before any of their solves; branch pipeline-study)

- **Definitions:** METRICS.md "Addendum: Stage 3 (geometry), Stage 4 (regions) and the loss-term re-rank on 60".
- **Stage 3 (owner):**
  - The Stage 2 carry (d first-derivative, d + mix) × geometry none (reused), depth, depth + folds, full geom_v1_1.
    The geometry weight is combined with the smoothness weight by min; regions frozen; the 12 screening images.
  - Mix follows the Stage 2 ruling (stop at G, continue to 2×; ranked on 2× only if S moves ≤ 0.5 points).
  - Same stage rule, guards and tolerance rule against configuration 3.
  - Reported: the three headline errors, the ER_i / ER_m split, shadow-pair mean E, per scope (42, 38), with the
    geometry pre-screen's prediction beside each result.
  - 72 new solves.
- **Stage 4 (owner):**
  - The Stage 3 carry × region arms α rule + depth bounds, and + tier-2 linking (frozen reused). Same rules.
  - Also reported: long-range error on the glossy and the non-glossy images of the 42.
- **Loss-term re-rank on 60 (owner):**
  - After Stage 4, the GPU solves d + mix (geometry none, frozen regions; Stage 2 ruling) on the 48 train images
    outside the screening set. It continues every d first-derivative expansion solve that stopped above G to 40k
    iterations, keeping the 20k solution.
  - Compared with d first derivative on all 60: paired CIs, per scope (42, 38), the ER_i / ER_m split, shadow-pair mean
    E, guards and the tolerance rule against configuration 3, and the stability rule (for d first derivative, 20k
    against 40k on the continued images).
  - The 60-image comparison replaces the 12-image ordering for the loss term that goes to Stages 5 and 6, whatever it
    says.
- **Found at registration (label-free; solve records only):** of d's 60 first-derivative train solves, one stopped
  above G. It is the expansion image amir_adnan_096, gap 0.0834 (median 0.0041). It is the only image to continue.
- **My readings, registered:**
  - **Stage 3:** first-derivative solves at the new geometries count by definition, as in Stage 2.
  - **Stage 4:**
    - the reference is each carried combination's own frozen-region solve;
    - "passes the tolerance rule on split error" = the lower CI bound of ΔS (arm − reference) ≤ 0.5 points;
    - continuous errors are guarded against configuration 3;
    - per carried combination, its Stage 4 winner (or frozen) is kept, and the Stage 4 carry is the stage rule over
      those.
  - **Loss-term re-rank:**
    - each term is scored on its longer solution (mix: 2×; d first-derivative: 40k on amir_adnan_096, 20k elsewhere)
      if stable;
    - the stable, unblocked term with the lower S on the 60 goes to Stages 5 and 6;
    - if neither qualifies, it is reported and the owner decides.
- **Hand-offs:**
  - ready/stage3_combos.json now;
  - ready/stage4_combos.json after Stage 3 is evaluated and committed;
  - ready/mix60.json now (the GPU runs it after Stage 4).
  - Each file's SHA-256 goes in DECISIONS.md. Evaluate each stage when its solves land, commit, and stop after the
    loss-term re-rank.
- **Written (after 5b42734):**
  - screen12 ready flags for d_soft_conf.g_{depth, depthfold, full}.r_frozen: manifests `3c7129fa…`, `ff4b97f4…`,
    `1d6e8229…`;
  - **ready/stage3_combos.json**, SHA-256 `cbea19f717a5a98ac7b6dedfe947b5dba320ccaa9576e4d19794b0bf24994742`: 8
    combinations (2 terms × 4 geometries) with bundle id, manifests (screen12, all80), loss term and solver; geometry
    none marked reuse; 72 new solves;
  - **ready/mix60.json**, SHA-256 `22936a02573b6a9e741b608b156e8b5030fd4ad9bfeb24583276a283b9364221`: d + mix on the 48
    train images outside screen12 (bundle d_soft_conf.g_none.r_frozen, all80 manifest `a764f86f…`), and the
    continuation of d first-derivative on amir_adnan_096 (gap 0.0834 at 20k) to 40,000, keeping the 20k solution.

## 2026-12-13: Pipeline study, Stage 3 (geometry): no geometry option improves on none; the stage rule carries d first-derivative with geometry none and with depth; the realised material cost follows the pre-screen's order (RESULT; branch pipeline-study)

- **Inputs:** 72 new solves (d first-derivative and d + mix × depth, depthfold, full; screen12), landed by 09:33, 0
  failed. Mix runs have both saves for all 12 images. Geometry none reuses the Stage 1 and Stage 2 solves. Reference:
  configuration 3 (the 20k snapshot), S 32.75.
- **Train, screen12** (points; Δ against configuration 3; the pre-screen's prediction for d × that geometry, pair level
  on 60, beside it):
  | combination | S | ΔS | ΔER_i | ΔER_m | Δ mean E i | stable | blocked | pre-screen new i / m at ρ 0.5; ΔAUC; Δ matched m FR |
  |---|---|---|---|---|---|---|---|---|
  | none, first-derivative | 27.31 | −5.44 [−10.42, −1.26] | −4.86 | −6.02 | −0.42 | – | none | – |
  | **depth, first-derivative** | **27.39** | −5.36 [−9.80, −1.56] | −5.47 | −5.26 | −1.13 | – | none | 0.3 / 5.3 %; −0.044; +0.048 |
  | none, mix | 28.05 | −4.70 [−8.98, −1.21] | −7.89 | −1.50 | −2.59 | +0.10 | none | – |
  | depthfold, first-derivative | 28.33 | −4.42 [−8.84, −0.84] | −5.47 | −3.38 | −0.84 | – | none | 1.4 / 13.4 %; −0.060; +0.111 |
  | depth, mix | 28.41 | −4.34 [−8.46, −0.87] | −8.30 | −0.38 | −3.16 | +0.10 | none | as depth |
  | depthfold, mix | 29.55 | −3.20 [−7.12, +0.07] | −7.89 | +1.50 | −2.98 | +0.48 | none | as depthfold |
  | full, first-derivative | 29.87 | −2.88 [−7.13, +1.17] | −6.88 | +1.13 | −2.07 | – | none | 2.9 / 27.5 %; −0.175; +0.225 |
  | full, mix | 30.32 | −2.43 [−6.58, +1.16] | −10.12 | +5.26 | −3.16 | +0.07 | **leaked m +9.91 [+1.36, +21.44]** | as full |
- **Against the same term at geometry none** (paired, train; ΔS; ΔER_m):
  - first-derivative: depth +0.07 [−1.25, +1.96]; +0.75. depthfold +1.01 [−0.44, +2.76]; +2.63 [+0.00, +5.50]. full
    +2.56 [−0.20, +6.09]; **+7.14 [+2.55, +12.99]**.
  - mix: depth +0.36; +1.13. depthfold +1.50 [+0.09, +3.13]; +3.01 [+0.25, +6.25]. full +2.27; +6.77 [+1.07, +12.82].
  - Geometry lowers ER_i slightly (−0.4 to −2.2) and shadow-pair mean E (depth first-derivative −0.71 [−1.41, −0.04]).
- **Pre-screen against the result:**
  - **Agreement:** the predicted material cost (new m relaxed 5 → 13 → 28 %, Δ matched m FR +0.05 → +0.11 → +0.23)
    has the same order as the realised ΔER_m (depth < depthfold < full). Depth, which the pre-screen ranked least
    harmful, is the only option with ΔS against none near 0.
  - **Where the pre-screen fell short:** its predicted shadow gain (new i relaxed 0.3–2.9 %) shows as only a small fall
    in ER_i.
- **By scope (S):**
  - the 42: none 27.29, depth 27.10, none mix 26.85, depth mix 26.95; all within ±1.1 of configuration 3's 28.14.
  - the 38: none 31.49, depth 32.87, depthfold 34.22, full 38.99 (configuration 3 42.22). Geometry's material cost
    falls on the 38: full mix ΔER_m +18.18 [+8.93, +28.89].
- **Stage rule** (stable, unblocked; by train S): none first-derivative 27.31, depth first-derivative 27.39, none mix
  28.05 (0.66 behind the second, outside 0.5), …
  - **Carried to Stage 4: d_soft_conf first-derivative × geometry none, and × depth** (regions frozen in Stage 3).
- **Outputs** (<Project>/pipeline_study/eval/stage3/; SHA-256 prefixes): results.json `84800b435effd2ed479e`,
  rows.json `bcaf8293e61d7e124dbf`, tables.md `5d38672703cbc296ece2`, stage3_rank.json `0b3105119c028635f55a`,
  stage3_rank.md `d3614d034f1ab4842741`. Code: training/tools/pipeline_rank.py stage3.
- **Nothing adopted.**
- **Hand-off (after f494de3):**
  - screen12 ready flags for d_soft_conf.g_{none, depth}.r_{cand, candlink}: manifests `6877562b…`, `b2a482f2…`,
    `1b560981…`, `87a8bd21…`;
  - **ready/stage4_combos.json**, SHA-256 `6fe655d2d756d553c121edf51b3f19822d1ac6af893dea74d4e47409883e500a`: 6
    combinations (2 carried × frozen / cand / candlink). Frozen is reused; loss term first-derivative; 48 new solves.
    Each combination's Stage 4 reference is its frozen-region solve.

## 2026-12-13: Pipeline study, conditional start of Stage 5 if d + mix wins the 60-image loss-term re-rank (owner; REGISTRATION, before the 60-image loss-term result is read and before Stage 4's result; branch pipeline-study)

- **Rule (owner):**
  - **If** the 60-image comparison (5b42734) puts d + mix ahead of d first derivative: Stage 5 begins by checking d +
    mix under Stage 4's carried region arm (with depth, if depth is in the final carry) on the 12 screening images,
    against d + mix with frozen regions, under the Stage 4 rule, before anything goes to Stage 6.
  - **If** d first derivative stays ahead, nothing changes.
- **My readings, registered:**
  - **"Stage 4's carried region arm":** the non-frozen region arm (cand or candlink) of a Stage 4 carried combination.
    - If several carried combinations have region arms, each distinct (region arm, geometry) pair is checked.
    - If Stage 4 carries only frozen-region combinations, there is no region arm to check. d + mix goes on with
      frozen regions, and this is reported.
  - **Geometry:** depth if a depth combination is in Stage 4's final carry, matching that combination's region arm.
    Otherwise none.
  - **Solves:** d + mix (Stage 2 solver: stop at G, continue to 2×) on the bundle d_soft_conf.g_<geometry>.r_<region
    arm> on screen12 (12 new).
    - The reference is d + mix with frozen regions at the same geometry, reusing Stage 2 (none) or Stage 3 (depth)
      solves.
  - **Stage 4 rule:** the check passes if, against that reference:
    - long-range error improves (paired CI entirely below 0);
    - the lower CI bound of ΔS is ≤ 0.5 points;
    - the continuous-error guards pass against configuration 3;
    - the run is stable (|S(2×) − S(G)| ≤ 0.5, both saves on all 12).
  - **Outcome:** if it passes, d + mix with that region arm (and geometry) is what goes on toward Stage 6. If it fails,
    the reference stays (d + mix with frozen regions), as in Stage 4.
  - **Hand-off:** if the condition holds, ready/stage5_mix_regions.json (bundle ids, manifest hashes, loss term mix,
    reference runs) is written with its SHA-256 in DECISIONS.md. It is evaluated when it lands. Otherwise no file is
    written.

## 2026-12-13: Pipeline study, Stage 4 (regions): no region arm qualifies under the long-range co-primary rule, so frozen regions stay; the region candidate lowers S by about 3 points but worsens long-range error; candidate + linking improves long-range but its CI reaches 0 (RESULT; branch pipeline-study)

- **Inputs:** 48 new solves (d first-derivative × geometry none, depth × cand, candlink; screen12), landed by 10:03,
  0 failed, cap 20,000. Frozen regions reuse Stages 1 and 3. Reference per combination: its frozen-region solve;
  guards against configuration 3 (S 32.75).
- **Against each combination's frozen-region solve** (paired, train, points):
  | combination | region arm | S | ΔS vs frozen | Δlong-range vs frozen | LR improves (CI < 0) | split tolerance | guards | qualifies |
  |---|---|---|---|---|---|---|---|---|
  | geometry none (frozen S 27.31) | cand | 24.31 | −3.01 [−6.22, −0.41] | **+4.05 [−0.65, +7.94]** | no | yes | pass | no |
  | geometry none | candlink | 28.43 | +1.11 [−2.89, +4.17] | −2.70 [−9.56, +2.96] | no | yes | pass | no |
  | depth (frozen S 27.39) | cand | 23.81 | −3.57 [−6.45, −1.19] | **+3.38 [+0.71, +6.13]** | no | yes | pass | no |
  | depth | candlink | 30.10 | +2.72 [−0.78, +5.66] | −6.08 [−12.90, **+0.00**] | **no: the upper bound is exactly 0.0** | yes | pass | no |
  - **The rule keeps frozen for both carried combinations.** Stage 4 carry: d first-derivative × geometry none and ×
    depth, regions frozen; by S: none 27.31, depth 27.39.
  - **The tension, for the owner:**
    - the region candidate is the best by S (23.81 with depth; ΔS against configuration 3 −8.94 [−14.28, −4.51]);
    - its gain is material (ΔER_m against configuration 3 −12.0 to −12.4), mostly in the 38 (S 25.4–25.8 against
      31.5–32.9 frozen);
    - but it worsens the co-primary long-range error.
    - Candidate + linking does the reverse: long-range −2.7 / −6.1, with S worse.
- **Shadow residual** (mean E i; Δ against configuration 3): every region arm is within ±1.2 of its frozen version
  (cand −0.08 / −0.13; candlink −1.01 / −1.18). Regions do not touch the shadow residual.
- **Long-range error on the 42, glossy (2 images) and non-glossy (4)** (points):
  | combination | glossy | non-glossy |
  |---|---|---|
  | none, frozen | 48.1 [40.0, 58.3] | 27.1 [18.5, 35.1] |
  | none, cand | 55.6 [46.7, 66.7] | 30.5 [14.8, 43.8] |
  | none, candlink | 33.3 [25.0, 40.0] | 23.7 [12.9, 31.6] |
  | depth, frozen | 44.4 [33.3, 58.3] | 27.1 [18.5, 35.1] |
  | depth, cand | 51.9 [40.0, 66.7] | 32.2 [22.2, 40.6] |
  | depth, candlink | 33.3 [25.0, 40.0] | 20.3 [6.5, 30.6] |
  - Glossy long-range error is about twice the non-glossy one. Linking lowers it most on glossy images (48.1 → 33.3).
    The candidate raises it on both.
- **For the conditional Stage 5 start (95b5d13):** Stage 4 carries only frozen-region combinations, so there is no
  region arm to check. If d + mix wins the 60-image re-rank, it goes on with frozen regions, as registered; no
  stage5_mix_regions.json.
- **Outputs** (<Project>/pipeline_study/eval/stage4/; SHA-256 prefixes): results.json `69bb43d31e71cf8bb04e`,
  rows.json `f2b0eade496e907f1039`, tables.md `310997f5a1a7a781c246`, stage4_rank.json `2a76f9eff6a9f3f0a331`,
  stage4_rank.md `52fbcb1ecc9748af111e`. Code: training/tools/pipeline_rank.py stage4.
- **Nothing adopted.**

## 2026-12-13: Pipeline study, loss-term re-rank on 60 train images: d first derivative stays ahead of d + mix (ΔS mix − d +1.22 [+0.27, +2.23]); both are stable and unblocked; mix trades shadow failures for material failures; the loss term for Stages 5 and 6 is d first derivative (RESULT; replaces the 12-image ordering; branch pipeline-study)

- **Registration:** 5b42734 (re-rank), 95b5d13 (the conditional Stage 5 start).
- **Inputs:**
  - **d + mix:** 2× solutions on all 60 train images (screen12 from Stage 2 + 48 new); every image reached gap ≤ G;
    the median G save at 12,000 iterations, the largest at 120,000. 2× gaps at most 0.0288 (median 0.0054).
  - **d first derivative:** the Stage 1 / expansion 20k solves, with amir_adnan_096 continued to 40,000 (gap 0.0834 at
    20k → 0.0525 at 40k, still above G). Scored on the longer solution (40k on 096, 20k elsewhere).
  - **Reference:** configuration 3, the 20k snapshot.
- **A GPU-side correction during the run** (training branch 9cfd99f, b9b50d9):
  - amir_adnan_096's d + mix reached G only at 120k. Its 2× continuation ran to 240k, past the registered 200k cap.
  - The GPU session moved that solve aside (.overcap240k) and re-solved it with the continuation stopped at the cap:
    200k, 1.67× it_G, gap 0.0254.
  - My first evaluation overlapped the move (10:54–10:57). It was discarded unread for the decision (folder renamed
    eval/losscheck60_superseded_overlap) and the whole evaluation re-run on the fixed files. The aggregates came out
    identical: amir_adnan_096's per-image S is 13.3 under both versions.
- **Train, 60 images** (points; Δ against configuration 3, S 36.84):
  | term | S | ΔS | ΔER_i | ΔER_m | Δleak | Δlong-range | shadow mean E (Δ) | stable | blocked |
  |---|---|---|---|---|---|---|---|---|---|
  | **d first derivative** | **32.24** | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | −1.11 | −1.91 | 0.2062 (+2.28 [+0.16, +4.55]) | yes (40k − 20k: 0.00) | no (mean E i passes at 0.5) |
  | d + mix | 33.46 | −3.38 [−5.67, −1.05] | −4.22 [−7.84, −0.70] | −2.53 [−5.35, +0.13] | −1.58 | −2.06 | 0.1795 (−0.39 [−2.10, +1.31]) | yes (2× − G: −0.08 [−0.35, +0.13]) | no |
- **d + mix − d first derivative (paired):**
  | scope | ΔS | ΔER_i | ΔER_m | Δ shadow mean E | Δleak | Δlong-range | ΔS_eq |
  |---|---|---|---|---|---|---|---|
  | train (60) | **+1.22 [+0.27, +2.23]** | −3.86 [−5.35, −2.43] | +6.30 [+4.65, +7.94] | −2.67 [−3.78, −1.63] | −0.46 | −0.15 | +0.46 [−0.20, +1.15] |
  | the 42 (32) | +0.57 [−0.54, +1.69] | −4.62 [−6.57, −2.91] | +5.75 [+3.76, +7.64] | −3.62 [−5.17, −2.19] | −0.45 | +0.23 | +0.23 |
  | the 38 (28) | +2.93 [+1.00, +5.01] | −2.37 [−4.50, −0.43] | +8.24 [+5.41, +11.22] | −0.78 [−1.17, −0.41] | −0.48 | −0.82 | +1.14 [+0.06, +2.28] |
  - Per image (ΔS mix − d): better on 16, worse on 28, equal on 15 (one n/a).
- **Reading:**
  - Mix recovers the shadow residual on 60 as it did on 12: shadow failures −3.9, shadow mean E −2.7, both CIs below 0,
    and shadow mean E back to configuration 3's level.
  - It costs more on material pairs: +6.3, most in the 38.
  - The 12-image ordering (d 27.31, d + mix 28.05) holds on 60, now with the CI excluding 0.
- **Decision (registered rule):** both stable and unblocked; the lower S is d first derivative. **The loss term for
  Stages 5 and 6 is d first derivative**, replacing the 12-image ordering, as registered.
  - The conditional Stage 5 start (95b5d13) does not trigger: d first derivative stays ahead, so nothing changes. No
    stage5_mix_regions.json.
- **Outputs** (<Project>/pipeline_study/eval/losscheck60/; SHA-256 prefixes): results.json `9988809fe6590035cc61`,
  rows.json `23ee889e5be2e4b5441c`, tables.md `5092a1e0dac32ba3b637`.
  - The longer-solution run d_long is a folder of links: runs/d_soft_conf.g_none.r_frozen/<stem>, and
    runs/d_soft_conf.g_none.r_frozen.cap40k/amir_adnan_096.
- **Stopped.** Nothing adopted. The frozen default, its caches, the loss, the solver and the optimum are untouched.

## 2026-12-13: Pipeline study, region re-rank on the 60 train images and Stage 6 (val confirmation): registration; Stage 6 held (owner; REGISTRATION, before any new solve and before any val grade is read; branch pipeline-study)

- **Region re-rank on 60 (owner):**
  - **Geometry none.** It ranks first in the carry on the 12 (27.31 against depth 27.39) and is the simpler pipeline.
    Depth is reported as tied.
  - **Arms:** d first derivative, geometry none, × regions frozen (the existing 60 solves; amir_adnan_096 scored on
    its 40k solution, as the loss-term re-rank), cand (α rule + depth bounds) and candlink (+ tier-2 linking), on all
    60 train images.
    - screen12 reuses the Stage 4 solves; 48 new per arm, 96 new solves.
  - **The Stage 4 rule**, against frozen on the 60:
    - a region arm qualifies only if long-range error improves with the paired CI excluding 0 (entirely below 0);
    - split error passes the tolerance rule (the lower CI bound of ΔS ≤ 0.5 points);
    - the guards against configuration 3 pass (the 20k snapshot; continuous errors, margin 0.5).
    - If both qualify, the lower S wins. If neither does, frozen stays.
  - **The 60-image result replaces the 12-image one, whatever it says.**
  - **Reported:** per scope (42, 38), the three headline errors, the ER_i / ER_m split, shadow-pair mean E, and
    long-range error on the 42's glossy and non-glossy images.
  - **My readings, registered:**
    - first-derivative region solves count by definition (Stages 3–4);
    - any that stop above G = 0.03747 are listed with their gap (information; the owner asked for no continuation
      here).
  - **Hand-off:** ready/regions60.json (bundle ids, all80 manifest hashes, the 48 stems), SHA-256 in DECISIONS.md.
    Evaluated when the solves land, then committed.
- **Stage 6, val confirmation (owner), held:**
  - **Hold (owner's amendment):** after the 60-image region re-rank is committed, ready/stage6.json is not written
    until the owner says so. Region variants may first be added under the same Stage 4 rule.
  - **The final pipeline** (d first derivative, geometry none, the region re-rank's winner) on the 20 val images.
    Configuration 3 comes from its stored 20k batch solves (training/outputs/phase7m/M/batch_cfg3; D showed them
    identical to the snapshot on train).
  - **Confirmed** if ΔS (final − configuration 3) < 0 with the paired CI excluding 0 on val without 084.
  - **Reported beside it:** val with 084, the three headline errors, the ER_i / ER_m split, per scope (val's 42 and
    38) and the guards.
    - **My reading:** the owner's statement makes ΔS the confirmation criterion. The guards (tolerance rule against
      configuration 3, margin 0.5, on val without 084) and §9's long-range rule (regions differ from configuration 3's
      → long-range must improve) are reported and flagged, and the owner decides on a flagged one.
  - **Stability:** any val solve that stops above G is continued to 40k, keeping the 20k solution. It must satisfy
    |S(40k) − S(20k)| ≤ 0.5 over the set (the loss-term re-rank's rule).
  - **Information rows on val, never selectable** (listed in stage6.json after the final pipeline):
    - c and e first derivative (ablation 1; d against c paired);
    - d + mix (ablation 2);
    - the region candidate if it is not the final arm.
  - **No val grade is read before the region re-rank is committed.** Stage 6 is evaluated when its solves land, then
    committed, then stop.
- **Hand-off written (after b3547d2):** ready/regions60.json, SHA-256
  `9f4649d87509c1a4e86f37f8bca0a7fa2a581c73dcd17075ef87e053bd96b92a`.
  - It holds d_soft_conf.g_none.r_cand and d_soft_conf.g_none.r_candlink (all80 manifests) on the 48 train images
    outside screen12: 96 new solves. The reference is frozen.

## 2026-12-13: Pipeline study, region variants (B), the final region choice on 60 (C), Stage 6 held (D): registration (owner, replacing the earlier region / Stage 6 messages; REGISTRATION, before building or solving any variant and before any val grade; branch pipeline-study)

- **Replaces** the owner's earlier messages on the region re-rank, the region variants and Stage 6. Everything already
  registered and committed under them stays (b3547d2, 825e2b7). This entry registers only what is new.
- **Train only until Stage 6.** No val grade is read before the final region choice is committed.
- **Fixed for B–D:** d first derivative, geometry none (first on the 12: 27.31 against depth 27.39; the simpler
  pipeline). Depth is reported as tied.
- **A. Region re-rank on 60:** already registered (b3547d2), regions60.json written (825e2b7). Arms: frozen (the
  existing 60 solves), cand, candlink. Evaluated when the GPU's 96 solves land, then committed. **The final region
  choice is made in C, not in A.**
- **B. Region variants:**
  - **Source:** the reflection session's group maps for the 60 train images (../codebase-reflection/training/outputs/
    region_failure/group_maps/<variant>/, read-only; its registration 880d22c).
    - Every file's SHA-256 is checked against the variant's manifest.json, and each manifest.json against the
      SHA-256 the reflection session's DECISIONS.md records. Not yet committed at this registration; the build waits
      for it.
  - **The ten variants** (folder names as written):
    1. v1_cand_c0.10_a200;
    2. v1_cand_c0.08_a50;
    3. v2_cand_c0.10_a200_g0.7;
    4. v2_frozen_c0.10_a200_g0.7;
    5. v3_frozen_tier2_c0.06_a200;
    6. split_cand_far0.15;
    7. split_cand_far0.20;
    8. split_frozen_far0.15;
    9. split_frozen_far0.20;
    10. v4_frozen.
    - If the reflection session writes a different set, I build what it writes and list the differences.
  - **Bundles** (Stage 0 export path and gates, all 60 train images): bundle id d_soft_conf.g_none.r_<variant>.
    - **Smoothness weight:** arm d's registered R through the export gate, geometry none.
    - **Region slot:** the base region bundle's (frozen: the canonical configuration-3 bundle's; cand: the region
      candidate's, as A), with group_ids replaced by the variant's group map and the variant recorded in meta groups,
      as the linking winner bundles.
    - **Gates:**
      - the map's json names the same base bundle with the same SHA-256;
      - the map's labels equal the base's region labels;
      - the content hash is recomputed and read back by bundle_reader with the env hash.
    - Manifests per bundle id; ready/regionvars12.json (the 12 screening images) with its SHA-256 here.
  - **Screen on the 12 against frozen, under the Stage 4 rule:**
    - a variant qualifies only if long-range error improves (paired CI entirely below 0) and the split error passes
      the tolerance rule (lower CI bound of ΔS ≤ 0.5 points), with the continuous-error guards against configuration 3;
    - first-derivative solves count by definition; any stopping above G is listed with its gap.
  - **Carry:** the qualifying variant with the lowest S, plus the second if it is within 0.5 points. They are written
    to ready/regionvars60.json for the 48 other train images (SHA-256 here). If none qualifies, no file is written and
    C follows.
  - **Reported per variant:**
    - S, long-range error, ER_i / ER_m, per scope (42, 38);
    - long-range error on the glossy and non-glossy images of the 42;
    - the reflection session's proxy prediction beside the actual;
    - the different-material d-pair guard: pairs in one group, out of 40, from the reflection session's guard
      readout. Information only, not a selection constraint.
- **C. Final region choice on 60:**
  - **Contenders:** cand and candlink (from A) and any variant carried to the 60 (from B), each against frozen on the
    60, under the Stage 4 rule. The frozen reference is the existing 60 solves, amir_adnan_096 on its 40k solution.
  - The lowest S among qualifying arms wins; if none qualifies, frozen stays. Reported as in B.
  - Committed, and the owner is told.
  - **Time-box:** if the choice is not committed by 16:30 (2026-12-13), stop and report what is available. A's arms
    alone then decide under the same rule.
- **D. Stage 6 (val confirmation): held.** ready/stage6.json is not written until the owner says so. When it is:
  - as registered in b3547d2, with the final region arm from C;
  - **one information row added:** frozen regions, if the final arm is not frozen. The rows are c and e first
    derivative (ablation 1; d against c paired), d + mix (ablation 2), the region candidate if it is not the final arm,
    and frozen regions if the final arm is not frozen. They are listed in stage6.json after the final pipeline.

## 2026-12-13: Pipeline study, region variants (B): ten variant bundles built for the 60 train images and handed to the GPU for the 12-image screen (BUILD; branch pipeline-study)

- **Source:** the reflection session's group maps, written and pinned at reflection-sizing 541a234. It wrote the same
  ten variants as registered (33b5d49); no differences.
  - The ten manifest.json SHA-256 values from that entry are copied to
    edge_pipeline/configs/pipeline_study/region_variants_pins.json, and every manifest matches its pin.
- **Build** (pipeline_bundles.py variants; 6 workers, 5.0 min): 600 bundles, 10 variants × 60 train images, bundle ids
  d_soft_conf.g_none.r_<variant>. Every gate passed on all 600:
  - each map's npz and json are the ones listed in its pinned manifest;
  - the map's base bundle (bundles/a_cfg3.g_none.r_{cand, frozen}) still has the SHA-256 the map recorded;
  - that base's region slot equals arm d's base (d_soft_conf.g_none.r_{cand, frozen}) array for array;
  - the map's labels equal the base's region labels, and its group_ids equal its labels → groups table on the base;
  - the content hash is recomputed and the bundle read back with the env hash.
  - Smoothness weight: arm d's registered R (export gate), geometry none.
  - Bases: v1 × 2, v2_cand and split_cand × 2 on cand; v2_frozen, v3, split_frozen × 2 and v4 on frozen.
- **Hand-off:**
  - screen12 ready flags for the ten bundle ids;
  - **ready/regionvars12.json**, SHA-256 `68cab0c525a4aa1403133d772feec4a1d5aeb24c3fbcda0e5560ab3f4a209c92`: 10 variants ×
    12 = 120 solves, d first derivative (Stage 1 solver), with bundle manifests and each variant's group-map manifest
    pin. The reference is runs/d_soft_conf.g_none.r_frozen (Stage 1).
- **Proxy predictions and the d-pair guard** (reflection 541a234; information, beside the actuals when the screen is
  evaluated): estimated Δsplit / Δlong-range against frozen, and different-material d pairs in one group (of 40):
  | variant | est. Δsplit / Δlong-range vs frozen | diff-material d in one group |
  |---|---|---|
  | v1_cand_c0.10_a200 | −0.19 / −6.52 | 13 |
  | v1_cand_c0.08_a50 | −0.53 / −4.68 | 10 |
  | v2_cand_c0.10_a200_g0.7 | −0.81 / −2.91 | 8 |
  | v2_frozen_c0.10_a200_g0.7 | +0.04 / −3.61 | 11 |
  | v3_frozen_tier2_c0.06_a200 | +0.26 / −3.73 | 13 |
  | split_cand_far0.15 | −0.68 / −2.85 | 8 |
  | split_cand_far0.20 | −0.70 / −3.04 | 8 |
  | split_frozen_far0.15 | +0.12 / −3.92 | 10 |
  | split_frozen_far0.20 | +0.03 / −4.36 | 11 |
  | v4_frozen | +0.39 / −4.74 | 11 |
  - For reference: frozen 8, cand 6, candlink 10.

## 2026-12-13: Pipeline study, A (region re-rank on 60): neither cand nor candlink qualifies under the Stage 4 rule; cand worsens long-range and the shadow residual, candlink improves long-range but fails the split tolerance (RESULT; the final region choice is made in C; branch pipeline-study)

- **Inputs:** 96 new solves (cand and candlink × the 48 train images outside screen12, 0 failed, cap 20,000) plus the
  Stage 4 screen12 solves. The frozen reference is the existing 60 (amir_adnan_096 on its 40k solution).
  Configuration 3 = the 20k snapshot.
- **Train, 60** (points; against frozen, S 32.24, long-range 24.5):
  | arm | S | ΔS vs frozen | Δlong-range vs frozen | ΔER_i vs frozen | ΔER_m vs frozen | guards vs configuration 3 | qualifies |
  |---|---|---|---|---|---|---|---|
  | cand | 31.15 | −1.09 [−2.21, −0.12] | **+3.52 [+0.60, +6.73]** (worse) | +1.78 [+0.57, +3.14] | −3.96 [−5.81, −2.17] | **blocked:** shadow mean E +3.86 [+1.38, +6.48], leaked i +2.30 [+0.50, +4.14] | no |
  | candlink | 34.57 | **+2.33 [+1.25, +3.46]** (tolerance fails: lower bound 1.25 > 0.5) | −5.73 [−9.31, −2.04] (improves) | +0.04 | +4.61 [+2.43, +7.00] | pass | no |
  - **Under A alone, frozen stays.**
  - The 12-image readings hold on 60: cand trades long-range and shadow error for material error; candlink is the
    reverse.
- **By scope (S; Δlong-range against configuration 3):**
  - the 42: frozen 32.65, cand 31.84, candlink 34.81; candlink's long-range −10.09 [−14.93, −5.26];
  - the 38: frozen 33.27, cand 31.19, candlink 36.22.
- **Long-range error on the 42, glossy / non-glossy:** frozen 42.2 / 25.1, cand 47.0 / 29.1, candlink 29.7 / 21.5.
- **Outputs** (<Project>/pipeline_study/eval/regions60_A/; SHA-256 prefixes): results.json `c47bc1fbcc79b55fc59c`,
  rows.json `9acfe00b37015801d2e9`, tables.md `1db44b3b0ca58196624b`, stage4_rank.json `a0097bec99c1cce0cbb6`,
  stage4_rank.md `6491c839752cf7f99bd6`.
- No val grade read. Nothing adopted.

## 2026-12-13: Pipeline study, B addition: two late region variants (V2 with one ISD per image, on candidate regions, δχ 0.10 and 0.15) (owner; REGISTRATION, before building or solving them and before any variant result; branch pipeline-study)

- **Variants (owner):** V2 with one ISD per image, on candidate regions, at δχ 0.10 and δχ 0.15. Group maps by the
  reflection session (reflection-sizing ae61284, tools/chroma_v2b.py):
  - v2b_cand_c0.10_a200_g0.7, manifest.json SHA-256
    `6f5b89f77bc8cfdc433921e6b60762e1bb6bc83963ac75b7fc24d4bf619b03e8`;
  - v2b_cand_c0.15_a200_g0.7, `914052d56ab038dc56b8fff871084372019e153b55a53b462247f3bbb75d59ef`.
  - Both files match their pins (checked at 12:22). Added to region_variants_pins.json.
- **Built like the other ten** (same gates, all 60 train images; bundle ids d_soft_conf.g_none.r_<variant>).
  regionvars12.json was already written, so **ready/regionvars12_late.json** holds these two on the 12 screening
  images, with its SHA-256 here.
- **Screened under the same rule against frozen** (the Stage 4 rule; guards against configuration 3).
- **The carry to the 60 is decided only after all twelve variants are evaluated** (the ten plus these two).
- **Proxy and guard beside the actual** (reflection ae61284; est. Δsplit / Δlong-range against frozen;
  different-material d pairs in one group, of 40): v2b c0.10 −0.60 / −3.61, 9; v2b c0.15 −0.59 / −4.62, 9.

## 2026-12-13: Pipeline study, amendment to B's screening rule: carry from the 12 by point estimates; C keeps the full Stage 4 rule (owner; REGISTRATION, before any variant result is read; replaces B's 12-image CI rule of 33b5d49; branch pipeline-study)

- **Reason (owner):** A showed the 12-image screen is underpowered for a CI-based long-range test. Candidate + linking:
  −2.70 [−9.56, +2.96] on the 12, −5.73 [−9.31, −2.04] on the 60.
- **State at registration:** no variant solve had been graded or opened by this session. The two late variants' bundles
  were being built.
- **Screen on the 12, against frozen, by point estimates:**
  - **Eligible:** a variant whose long-range change (paired, against frozen) is below 0, whose split change (ΔS
    against frozen) is ≤ +0.5 points, and that is not blocked by a guard (the continuous-error guards against
    configuration 3, margin 0.5).
  - **Carry:**
    - the two eligible variants with the lowest S;
    - plus the eligible variant with the largest long-range gain (most negative change), if it is not already one
      of them;
    - at most three.
  - **All twelve variants count,** the two late ones (one ISD per image) included once their solves land. The carry is
    decided only after all twelve are evaluated.
- **Hand-off:** ready/regionvars60.json for the carried variants on the 48 other train images, with its SHA-256 here.
  If no variant meets the point-estimate condition, no file is written and C follows.
- **C on the 60 is unchanged:** the full Stage 4 rule (long-range improves with the CI excluding 0; split passes the
  tolerance rule; guards against configuration 3). The lowest S among qualifying arms wins (cand, candlink and the
  carried variants); frozen if none.
- **My readings:**
  - ties in S go to the larger long-range gain, then the variant order of 33b5d49 / 8526258;
  - "blocked by a guard" means the tolerance rule (lower CI bound of the worsening > 0.5 points).
- **Late variants built (after 9b6d98d):** 120 bundles, 2 variants × 60 train images, with every gate passing.
  - Their maps store group_ids and labels only, with no labels → groups table. The builder now derives the table from
    the map, with a gate that each base region carries exactly one group id. Otherwise the build is as for the ten.
  - screen12 flags: manifests `d975dd4f…` (δχ 0.10), `4cdd4c32…` (δχ 0.15).
  - **ready/regionvars12_late.json**, SHA-256 `ada0524a8f687bd70c78128c81106b3cdbdcf888fe781dc3103eceb9d016656a`: 2
    variants × 12 = 24 solves.

## 2026-12-13: Pipeline study, Stage 6 hold released (owner; INSTRUCTION, before C's choice and before any val grade; branch pipeline-study)

- **Owner:** write ready/stage6.json as soon as C's final region choice is committed, without waiting for the owner.
  C's decision is reported in the same message as the hand-off.
- **stage6.json** follows D (33b5d49, b3547d2):
  - the final pipeline: d first derivative, geometry none, C's region arm, on the 20 val images; configuration 3 from
    its stored 20k batch solves;
  - then the information rows, never selectable: c and e first derivative, d + mix, the region candidate if it is
    not the final arm, and frozen regions if the final arm is not frozen;
  - bundle ids, all80 manifest hashes, loss term and solver, and the stability rule for any solve that stops above G.
  - Its SHA-256 goes in DECISIONS.md.
- Stage 6 is evaluated when its solves land, then committed; then stop.

## 2026-12-13: Pipeline study, B (region variants on the 12): every variant improves long-range error but raises S against frozen by +2.3 to +5.6, so none meets the amended point-estimate condition and none is carried; C (final region choice on 60): frozen stays (RESULT; branch pipeline-study)

- **Inputs:** 144 screening solves (12 variants × screen12; 0 failed, cap 20,000). The reference is d first derivative,
  geometry none, frozen (Stage 1 solves, S 27.31). Guards against configuration 3 (the 20k snapshot). The carry was
  decided after all twelve were evaluated (13:32).
- **Against frozen, train, the 12** (points; paired 95% CI; reflection proxy in brackets; different-material d pairs in
  one group, of 40):
  | variant | S | ΔS (proxy) | Δlong-range (proxy) | ΔER_i | ΔER_m | diff-mat d |
  |---|---|---|---|---|---|---|
  | v2b_cand_c0.10_a200_g0.7 | 29.63 | +2.31 [−1.74, +5.65] (−0.60) | −5.41 [−10.90, −0.63] (−3.61) | −1.01 | +5.64 | 9 |
  | v3_frozen_tier2_c0.06_a200 | 29.71 | +2.40 [−2.29, +5.55] (+0.26) | −3.38 [−8.45, +1.46] (−3.73) | −1.21 | +6.02 | 13 |
  | v1_cand_c0.08_a50 | 29.80 | +2.49 [−1.66, +5.13] (−0.53) | −6.08 [−11.51, −0.67] (−4.68) | −1.42 | +6.39 | 10 |
  | v1_cand_c0.10_a200 | 29.99 | +2.67 [−1.58, +6.11] (−0.19) | −6.08 [−12.50, −0.68] (−6.52) | −1.42 | +6.77 | 13 |
  | v2b_cand_c0.15_a200_g0.7 | 30.58 | +3.27 [−1.19, +6.55] (−0.59) | −4.73 [−11.88, +1.47] (−4.62) | −0.61 | +7.14 | 9 |
  | v2_frozen_c0.10_a200_g0.7 | 30.84 | +3.53 [−1.74, +7.40] (+0.04) | −4.05 [−9.76, +2.08] (−3.61) | −1.21 | +8.27 | 11 |
  | v2_cand_c0.10_a200_g0.7 | 31.12 | +3.80 [−1.43, +7.26] (−0.81) | −6.76 [−13.01, −1.38] (−2.91) | −1.42 | +9.02 | 8 |
  | split_cand_far0.15 | 31.23 | +3.92 [−1.03, +7.30] (−0.68) | −7.43 [−15.00, −0.77] (−2.85) | −0.81 | +8.65 | 8 |
  | split_cand_far0.20 | 31.67 | +4.35 [+1.22, +7.10] (−0.70) | −6.76 [−13.02, −0.77] (−3.04) | −1.82 | +10.53 | 8 |
  | split_frozen_far0.15 | 32.16 | +4.84 [−0.02, +8.38] (+0.12) | −7.43 [−13.38, −2.10] (−3.92) | −1.21 | +10.90 | 10 |
  | split_frozen_far0.20 | 32.82 | +5.51 [+0.54, +9.20] (+0.03) | −7.43 [−15.13, −0.70] (−4.36) | −1.01 | +12.03 | 11 |
  | v4_frozen | 32.94 | +5.62 [+0.84, +9.25] (+0.39) | −5.41 [−10.18, −0.72] (−4.74) | −0.40 | +11.65 | 11 |
  - No variant is blocked by a guard.
- **The amended screen (9b6d98d):** a variant is eligible if long-range change < 0, ΔS ≤ +0.5 and it is not blocked.
  - **Every variant fails ΔS ≤ +0.5** (its ΔS is +2.31 to +5.62), so no variant is point-eligible and no variant is
    carried.
  - **ready/regionvars60.json is not written.** C follows.
  - **For the record, the replaced CI rule** (33b5d49) would have qualified six: v2b c0.10, v1 c0.08, v1 c0.10,
    v2_cand, split_cand 0.15, split_frozen 0.15. Their ΔS CIs reach below +0.5. The owner replaced that rule before
    any variant result was read.
- **Proxy against actual:**
  - The proxy predicted the long-range gains about right: actual −3.4 to −7.4 against predicted −2.9 to −6.5.
  - It missed the split cost: actual ΔS +2.3 to +5.6 against predicted −0.8 to +0.4. Every variant raises material
    failures (+5.6 to +12.0); the group-relation proxy does not see the solve's material leak.
- **By scope (S; long-range error):**
  - **the 42 (6):** frozen 27.3; 33.7. Variants S 31.6–35.3 (worse), long-range 19.8–26.7 (better).
  - **the 38 (6):** frozen 31.5; 1.6. Variants S 24.7–31.1 (better), long-range 0.0–3.2.
  - **the 42, glossy / non-glossy long-range:** frozen 48.1 / 27.1; variants 25.9–40.7 / 16.9–23.7.
  - The linking gain in long-range sits in the 42 (and its glossy images); the S cost also sits in the 42.
- **C, final region choice on 60:**
  - **Contenders:** cand and candlink from A. No variant was carried.
  - Under the full Stage 4 rule on the 60 (5d3fa9a):
    - cand fails (long-range +3.52 [+0.60, +6.73]; blocked on shadow mean E);
    - candlink fails (ΔS +2.33 [+1.25, +3.46] against the 0.5 tolerance).
  - **Final region choice: frozen.** The final pipeline is d first derivative (discrete + confidence → soft step +
    confidence, arm d_soft_conf), geometry none, frozen regions: bundle d_soft_conf.g_none.r_frozen.
  - Committed at 13:35, before the 16:30 time-box. No val grade read.
- **Outputs** (<Project>/pipeline_study/eval/regionvars12/; SHA-256 prefixes): results.json `9f01fb6aac5ce1415e6b`,
  rows.json `574665de24681af4b866`, tables.md `185bb50e255d5c80db56`, variants_rank.json `7d31ee0fee5b29a613b4`,
  variants_rank.md `4367f321a12304c6a6a8`.
- **Next:** ready/stage6.json, as instructed (841a75f). Nothing adopted.
- **Correction:** the parenthetical in the C bullet above reads "discrete + confidence → soft step + confidence". Arm
  d is soft step + confidence (d_soft_conf). The "discrete + confidence →" is a slip.

## 2026-12-13: Pipeline study, Stage 6 hand-off: ready/stage6.json written (HAND-OFF; after 123e158; branch pipeline-study)

- **ready/stage6.json**, SHA-256 `7f09e8503771d490daa748c3605f0d36a6fc9aa73bbdc342dc49513c59a1cc05`:
  - **Final pipeline:** d first derivative (soft step + confidence), geometry none, frozen regions,
    d_soft_conf.g_none.r_frozen (all80 manifest `a764f86f…`), Stage 1 solver (cap 20,000), on the 20 val images.
  - **Configuration 3:** the stored 20k batch solves (batch_cfg3; no solve).
  - **Information rows** (never selectable), after the final pipeline:
    - c first derivative (c_disc_conf.g_none.r_frozen);
    - e first derivative (e_sobel_cont.g_none.r_frozen);
    - d + mix (Stage 2 solver);
    - the region candidate (d_soft_conf.g_none.r_cand; not the final arm).
    - No frozen row: the final arm is frozen.
  - **Stability rule:** any first-derivative val solve that stops above G (0.03747) is continued to 40,000, keeping the
    20k solution.
  - **Reusable:** taiwei_cui_084's Stage 1 panel solves for d, c and e (same bundles and solver) are listed as
    reusable. This session has not opened or graded them.
- **Confirmation:** ΔS < 0 with the CI excluding 0 on val without 084; the rest reported beside, as registered. Evaluated
  when the solves land, committed, then stop.
