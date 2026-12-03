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
- **Correction note** (appended 2026-11-28 on the owner's Phase 8b ruling 4; the text above is unchanged): on the 42
  the selected config's regions per image have median **180** (q90 **333**), not "175 [q10 68, q90 308]" as written
  under "Regions per image" above. The other values there (q10 68, range 22–445) stand.
  - Source: this entry's own `outputs/phase4c/select.json` (n_regions_median 180.0), reproduced exactly by the Phase 8a
    rebuild of regions v1 (`outputs/phase8a/regions_v2/eval.json`: median 180, q10 68.9, q90 333.2).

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

## 2026-11-28: Phase 8a (parallel): isolation, Part D implementation, Part A registration (recorded before any Part A run)

- **Scope:** owner-approved CPU-only preparation while Phase 7d runs. Nothing in this phase is adopted. Every choice is
  pre-registered and evaluated at region or group level only. Order: D, then A, then B; stop after B.
- **Isolation:**
  - A new git worktree `../codebase-prep-8a`, branch prep-8a, created from fc183c0, the commit Phase 7d runs on. The
    Phase 7d worktree, its outputs and every existing bundle and config are untouched.
  - Inputs that live outside git are symlinked read-only into the worktree. These are metrics/, image_data/,
    log_chromaticity/, the illumination_edge/outputs entries, edge_pipeline/outputs/{bundles, fresh38, geom_nolap,
    phase4b, phase4c, phase5, regions, sizing}, geometry/dedicated/{.venv, uv.lock, baseline_output*, data} and
    edges/uv.lock. training/outputs (where Phase 7d writes) is not linked, and nothing under it is read.
  - Every new output goes to new folders: edge_pipeline/outputs/phase8a/ (a real folder in the worktree).
  - CPU only: `edge_pipeline/run_cpu.sh` and `training/run_cpu.sh` set CUDA_VISIBLE_DEVICES="" and cap the
    OMP / MKL / OpenBLAS / numexpr threads at nproc − 4 = 28.
    - They call the env interpreters directly, not through uv, so nothing is synced or installed into an env that
      Phase 7d shares.
    - Process-pool tools run one thread per worker with at most 28 workers.
  - The test-split guard applies throughout (sources.assert_allowed, labels, the training guard).
- **Part D: parameterisation variants (code and unit tests only; d3954df):**
  - `training/training/param.py` holds log L for each kind and the U-Net's loss for any kind. The kinds are: an
    (a·n), an_bg (D1: a·n + b·g, g = (1, 1, 1)/√3) and free (D2: a free 3-channel log L plus μ·P).
  - `training/training/pd_param.py` is the Phase 7c primal–dual solver for any kind. `training/unet.py` gains
    `cout`, the head's output count (default 1).
  - pd_solver.py and loss.py are not modified, so the Phase 7d code path is unchanged.
  - **Choices (mine):**
    - **D2's P⊥ term.** Per loss link (the 4-neighbour forward differences), P⊥ projects onto the orthogonal
      complement of span{n_link, g}, with n_link = unit(n_p + n_q). That is the pair rule the region distance uses.
      The basis comes from Gram–Schmidt from g; where n_link ∥ g, the span is g alone.
      - P = Σ_links ρ_ε(P⊥Δ log L) / number of links: unweighted by w, as "mean(|P⊥ ∇log L|)" says.
      - ρ_ε is the loss's Charbonnier, ε = 1e-3, not the plain norm. The plain norm has no gradient at 0, and the
        U-Net starts at log L = 0: the first test run gave a NaN gradient at step 0.
    - **η term:** η·mean Σ_k coef_k², the coefficient form: a² for a·n (the Phase 7c term), a² + b² for D1, ‖log L‖²
      for D2. An option η·mean‖log L‖² (eta_on "logL") exists for the D2 → D1 limit test.
    - **D1 with b fixed at 0:** the fixed coefficient is the indicator of a constraint set in Condat–Vũ (projected
      after each primal step). The step-size bound uses the active columns only, so the step sizes equal
      pd_solver's.
    - **Solver steps:** ‖K‖² ≤ max(10, 8β² + 2β² [+ 8 for D2's term]), β² = max_p ‖B_p‖². For D1,
      ‖[n g]‖² = 1 + |n·g|. The stop is pd_solver's tightened certificate, extended by D2's term and the fixed set.
    - pd_param is uncompiled and device-agnostic. The padded, compiled GPU step of pd_solver is not extended in this
      phase.
  - **Tests** (`training/tests/test_param.py`, CPU, float64; 34 pass; the existing CPU tests still pass, 18, with 5
    CUDA-only tests skipped):
    - **a·n recovered:** kind "an" and D1 with b fixed at 0 run pd_solver.Problem's iteration with equal step sizes.
      Iterates agree to ≤ 1e-10 after 2000 steps, b stays exactly 0, and the objective and gap agree. Solved to a
      1e-7 gap, D1 with b = 0 reaches the a·n optimum (log L within 1e-6), and its c pass the c-optimality check. Its
      objective equals the Phase 7c stop-gradient objective (rel 1e-4).
    - **S and masks as for a·n:** D1 at b = 0 gives loss.amended_total_loss's S, M, Q and total exactly. For every
      kind, S = Q = 0 at a constant log L (with D2's P = 0). Values at ineligible pixels never change M. The solver's
      eligible set, regions, data and link weights are identical across kinds.
    - **D2 → D1 as μ grows** (constant n, η on log L for both, solved to a 1e-7 gap):
      - D2's optimum is never above D1's, and it rises monotonically in μ ∈ {0, 0.1, 1, 10, 100}.
      - The relative gap shrinks about as 1/μ, the Charbonnier being smooth at 0, to ≤ 2e-6 at μ = 100.
      - sup |log L_D2 − log L_D1| ≤ 1e-4, and P → 0.
    - **Finite differences:** gradcheck of the U-Net loss without M for every kind. With M, central differences on
      every coefficient away from a pinball kink (the anchor pixels), against autograd. The solver's smooth gradient
      for both η forms, the adjoints of K₁, K₂, K₃, and the ‖K‖² bound by power iteration.
    - The U-Net head with cout 1 / 2 / 3 outputs log L = 0 at step 0, and its loss has a finite gradient.
  - **[flag, mine]** With a spatially varying n, D2's limit set is wider than D1's:
    - ∇(a·n) = ∇a·n + a·∇n, and a·∇n is not in span{n, g}, so D1 solutions pay a small P.
    - As μ → ∞, D2 tends to log L with every link difference in span{n_link, g}. That differs from D1 by the a·∇n
      component.
    - The limit test therefore uses a constant n. A per-pixel P⊥ applied to log L itself (rather than to its
      gradient) would make the limit exactly D1, but it is not what the scope says.
- **Part A: region builder v2 (code c97aaa7, before any run; definitions in METRICS.md "Phase 8a (parallel): Part A"):**
  - **Implementation:**
    - New policy fields `coverage` ("v1" | "junction_v2"), `theta_tol_deg` and `tangent_half_px` (3). They are hashed,
      and written into the region params, only when coverage ≠ v1, so every v1 config and region hash is unchanged.
    - A pinned test checks the three v1 config hashes. v1 rebuilt in this worktree gives the v1 bundles' region hash.
    - New source `region_builder_v2`; the policy refuses a source / coverage mismatch.
    - `regions.rag_v2` scores each (u, v, pixel) triple of Γ_uv, so a pixel shared by two boundaries gets each pair's
      own tangent.
    - The bundle's region stats gain the label-free coverage counts for v2 only.
  - **Choices (mine):**
    - Node orientation is mat.fine_theta (the edge-normal angle), and the contour runs at t + 90°.
    - The tangent window is Chebyshev ± 3 px over the same pair's Γ pixels, as a stand-in for "± 3 px of the boundary
      chain".
    - An undefined tangent falls back to v1.
    - The v1 disk (Euclidean ≤ r_b) is kept.
  - **Checks before any labelled run** (`edge_pipeline/tests/test_regions_v2.py`, 11 pass; edge_pipeline 114 pass):
    - θ_tol = 90° reproduces v1's RAG exactly.
    - A crossing material contour stops covering a boundary at a T-junction, while a contour running along the
      boundary still covers it.
    - PCA tangents of straight and staircase chains are correct.
    - The disk offsets equal dist_to's reach.
    - Label-free smoke run on one image: v1 rebuilt equals its bundle's region hash. One bundle per arm passes the
      gate checks, with only the created stamp differing in meta, which the gate allows (as Phase 6's did).
  - Registered grid, outputs and bundle gate: METRICS.md. No selection is made. Bundles go to
    `edge_pipeline/outputs/phase8a/bundles/<config>/`, never to outputs/bundles/.

## 2026-11-28: Phase 8a (parallel): Part B registration, linking prototype (recorded before any Part B run)

- **Definitions, grid and selection rule:** METRICS.md "Phase 8a (parallel): Part B". Code: `edge_pipeline/linking.py`,
  `tools/phase8a_linking.py`, `tests/test_linking.py` (6 pass). They are committed with this entry, before any
  labelled Part B run.
- **Label-free work before this entry** (one image, no pairs read):
  - a timing and smoke run of the nodes, distances, clustering and S2 mapping;
  - a check of the texture energy against the noise model on 3 images.
- **OPEN item 1, the texture match (my proposal):** the median in-plane log-gradient energy per unit, compared in the
  material detector's D_tex form, and combined as hypot(D_mu, D_tg).
  - P⊥_n removes gradients along the ISD, i.e. shading and shadow edges.
  - **Revised once, label-free, before this entry.** My first form subtracted the expected noise energy
    (2·mean var, as the S2 statistics do).
    - On 3 images the per-pixel noise model's 2·var exceeded the measured gradient energy by about tenfold: median
      ratio E / 2var ≈ 0.07–0.09 on two images, and 0 / 49 and 0 / 610 units above it.
    - So Tg was 0 almost everywhere, and the term was inert.
    - The registered form drops the noise term and uses the median.
  - **[flag, mine]** Without a noise term, dark units carry more gradient energy from noise. D_tg can therefore
    separate the lit and shadowed parts of one material, which lowers d_R recall. The texture on / off axis of the grid
    shows its net effect.
- **OPEN item 2, how unit groups map onto S2 regions for the loss (my lean, the owner's):**
  - An S2 region joins a group only if units covering ≥ 50% of its core area belong to that group, and never to two
    groups; otherwise it stays a singleton.
  - Added: a group of one unit does not count (it is that unit's own group, so joining it changes nothing).
  - Ties at exactly 50% / 50% leave the region a singleton.
  - Consequence: linking never splits an S2 region. Units of one S2 region that link to different groups do not divide
    it; the region follows its majority group or stays alone.
- **Choices (mine):**
  - **Linkable units:** area ≥ A_min, with a core statistic and a texture energy.
  - **The distance is pure appearance:** no cannot-links. keep_split between adjacent units is not used; the m
    false-link rate measures what that costs.
  - **d pairs:** all confidences (the i / b / m population has no confidence filter either). The kind follows the
    grader's rule.
  - **Rates are at the unit level** (pairs whose ends lie in different units), because linking acts on units. The
    i-recovery tie-break is at the S2 level, as the scope says. The S2-level shares are reported alongside.
  - **Weighting:** d pairs are unweighted (no |s(4)| descriptor). m and i are weighted, as in the region gate; their
    unweighted rates are reported too.
  - **Selection** uses point estimates. The tie order after split-i recovery (smaller t, complete, texture on)
    prefers fewer links.
- **Label-free observation (one image, for the record):** D_mu is 0 for more than a quarter of that image's unit pairs.
  Its along-ISD discount, max(0, d⊥ − 0.06|d∥|), makes units that differ mainly along the ISD indistinguishable. This
  is the expected lightness blind spot; the class split of the false links measures it.

## 2026-11-28: Phase 8a (parallel): results, Parts D, A and B (branch prep-8a; nothing adopted; stopped after Part B)

- **Code and runs:**
  - Every piece of code was committed before its run: Part D d3954df; Part A c97aaa7, registered in 525b881; Part B
    993ef0e, with its registration.
  - One run each, and no tool was edited after its run.
  - CPU only: CUDA_VISIBLE_DEVICES = "", at most 26 of the 28-thread cap in use at once (Part A bundles 20 workers,
    Part B 6).
  - No Phase 7d output was read.
- **Part D** (code and unit tests only; see the isolation entry):
  - 34 new tests pass, and the existing CPU tests still pass.
  - Nothing ran on a GPU, and nothing was graded.
- **Part A, region builder v2** (`edge_pipeline/outputs/phase8a/regions_v2/eval.md`; weighted; descriptive; no
  selection):
  - **Sanity:**
    - v1 rebuilt in this worktree equals the v1 bundles' region hash on 80 / 80 images.
    - Its numbers equal Phase 4c / Phase 5 exactly. On the 42: false merge 0.366, i split 0.357, causes (a) 0.052,
      (b) 0.249, (c) 0.056, (d) 0.001. On the 38: 0.298 and 0.265.
  - **Coverage (label-free):** v2 keeps 0.78 / 0.85 / 0.91 of the Γ pixels the v1 rule covers, at θ_tol 20 / 30 / 45°
    (both sets). keep_split edges fall by 10–30%.
  - **The 42, paired Δ (v2 − v1) [95% CI]:**

    | config | Δ false merge m + b | Δ b | Δ i split | Δ cause (b) |
    |---|---|---|---|---|
    | t20_L8 | +0.021 [−0.001, 0.044] | +0.024 | −0.027 [−0.057, 0.002] | −0.024 |
    | t20_L16 | +0.024 [−0.015, 0.065] | +0.068 | −0.060 [−0.091, −0.030] | −0.048 |
    | t30_L8 | +0.015 | +0.021 | −0.009 | −0.006 |
    | t30_L16 | +0.032 [−0.001, 0.068] | +0.071 | −0.047 [−0.081, −0.010] | −0.040 |
    | t45_L8 | +0.008 | +0.013 | +0.001 | +0.001 |
    | t45_L16 | +0.026 | +0.086 [0.005, 0.151] | −0.045 [−0.072, −0.016] | −0.038 |

    - Chromatic m false merges rise by 0.009–0.025 in every config. Lightness-like m changes by −0.001 to +0.021.
  - **The 38, paired Δ (v2 − v1):**
    - False merges rise in every config: +0.019 (t45_L8) to +0.103 (t20_L16), all CIs above 0. Most of it is b:
      +0.04 to +0.19.
    - i splits fall significantly only at t20_L8 (−0.025), t30_L16 (−0.042) and t45_L16 (−0.039).
  - **[flag, mine] The junction-aware rule trades false merges for i splits, and the trade is unfavourable at
    L_min 8.**
    - Cause (b) falls by at most 0.048 of 0.249 (the 42) and 0.047 of 0.214 (the 38).
    - So most "nearby distinct material edge" splits are not junction artefacts. Their covering nodes run along Γ.
    - The L_min 16 configs remove more splits, but mostly by raising the length bar, and they pay the largest
      false-merge cost (b pairs).
  - **Regions per image (the 42):** median 180 (v1) → 134–158 (v2). The largest region's share rises from 0.221 to
    0.27–0.28. Coverage masks change little (any: 0.127 → 0.098–0.122).
  - **[flag, mine] An earlier entry's numbers do not match its own output.** The Phase 4c results entry gives the
    regions-per-image median on the 42 as "175 [q10 68, q90 308]". Its own select.json says 180 and q90 333, and this
    run reproduces those. The earlier entry is not edited.
  - **Bundles** (`outputs/phase8a/bundles.json`): **the gate passes.** 18 configs × 80, each 80 / 80 on:
    - round trip (content hash, env_hash = env.lock);
    - determinism (second pool);
    - all 32 non-region arrays byte-identical to the arm's v1 bundle;
    - region/s1_units identical;
    - meta and provenance as registered;
    - region hash equal to the evaluation run's.
    - Regions are identical across the three arms, 480 / 480 (config, image).
    - The 18 config hashes are distinct and differ from every v1 hash.
    - The v2 regions differ from v1 on 79 / 80 images per config.
    - The two bundle folders take 11 GB each. bundles_run2 exists only for the determinism check and can be deleted
      (the owner decides).
- **Part B, linking prototype** (`outputs/phase8a/linking/link.md`):
  - **Result: no config is admissible, so nothing is selected (the registered outcome when none passes).**
  - **The d_L constraint fails in all 20 configs.** Train d_L pairs: 22, of which 21 have ends in different units. The
    best rate is 2 / 21 = 0.095, at every complete-linkage config.
    - Diagnostic, added post hoc: both of those pairs are lightness-like (adke_neel_054, acharya_mrudula_073).
    - D_mu between their units is exactly 0. Their ISD lies 4.2° and 9.3° from grey, and the level difference lies
      almost entirely along it (d∥ −2.73 vs d⊥ 0.15; −0.29 vs 0.01), which the α-discount zeroes.
    - **No threshold t ≥ 0 in this distance family can separate them.** This is the ISD-near-grey blind spot. The
      texture term does not rescue them either.
  - **The m constraint is met only by complete linkage:** 0.021–0.059 weighted on train. Average linkage gives
    0.084–0.320.
    - The m false links are almost all lightness-like. Example, t1_complete: lightness-like 0.050, chromatic 0.004.
  - **d_R recall is low wherever m false links are low:**
    - Complete linkage: 0.030 (t0.5, texture off) to 0.117 (t2, texture on).
    - Average linkage: 0.165 to 0.550, at m false links of 0.08 to 0.32.
    - Texture on raises complete-linkage recall a little (e.g. 0.073 → 0.102 at t1.5) at about equal m false links.
    - Split-i recovery under complete linkage is ≤ 0.043 (weighted).
  - **Train, for reference** (ends in different units): d_R 656 pairs, m 1743.
    - 17–22% of those pairs have an end unit below A_min, which is never linked.
    - Without linking, d_R ends share an S2 region on 0.369 of pairs (train).
  - **Val** (20 images; descriptive, the registered rates with CIs for every config):
    - Only 7 d_L pairs, every one in different units.
    - Complete linkage has 0 / 7 d_L false links and m false links of 0.012–0.042, with d_R recall of 0.066–0.165.
  - **S2 mapping (OPEN item lean):**
    - Ties at 50 / 50 occurred twice in all 80 images.
    - Under complete linkage, 7020–7627 of 15,293 S2 regions join a multi-unit group.
    - Nearly every linkable unit (31.3–32.0k of 32.1k) lands in some multi-unit group, even at t 0.5. The many
      D_mu = 0 unit pairs make that so.
  - **[flag, mine] Before any new grid:**
    - the d_L constraint on 21 train pairs has a resolution of about 0.048 per pair;
    - the failing pairs are blind-spot pairs that D_mu scores at exactly 0.
    - Linking on D_mu alone can therefore not meet it. A lightness term (|d∥| beyond the α-discount, e.g. the
      brightness bound planned as a pass-2 resolver) or a cannot-link source would be needed. That is an owner
      decision.
  - Group assignments: `outputs/phase8a/linking/<config>/<stem>.npz` (unit_group, region_group), for 20 configs × 80
    images. No bundle was written.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8a/, not in git):
  - `regions_v2/eval.json`: `451d5a54d5568332b4d9e640ac9c49d187fdf7d996002d0803c4017a4181fbf8`
  - `regions_v2/eval.md`: `ffd6f6c9eb37171e1cf016cd0acc9b2ec54e8dfe66eab3bdfb2568f57ae7cd3a`
  - `regions_v2/records.json`: `e624157fcf7a1a62ed7c19d892e0562340abcc1617960da27bd81aec0b430a48`
  - `bundles.json` (per-config SHA-256 of the sorted stem:content_hash lines inside): `5a84978dda2f37945074c9c08d2e0f5c6fa7f819eff0739489532aee80e879ea`
  - `linking/link.json`: `d45ca2fd7a8ba95e074edc2e58b4ae960541b1a19652ee9d84112e4806cdab22`
  - `linking/link.md`: `2911ea175c820c833cfa0dd8eac18db5ca986eb8dc7cd575171c69f5545d6761`
  - `linking/records.json`: `3bce50da7c9d2cb0d846fd2977a3237eb3ea5bff6b8f2dd00c2a36fed9e61289`
- Stopped after Part B. These entries merge after both phases stop.

## 2026-11-28: Phase 8b (parallel): rulings on the Phase 8a report (owner-approved; recorded before anything runs)

- **Scope:** CPU-only preparation, while Phase 7d runs or after it.
  - The prep-8a worktree continues, on branch prep-8b created from prep-8a HEAD (f3c006a).
  - The Phase 8a isolation rules stand (run_cpu.sh; threads ≤ nproc − 4; train + val only).
  - No Phase 7d output is read, even if 7d finishes during this phase.
  - Nothing is adopted. Choices are pre-registered and evaluated at region or group level only. Selection by
    loss-level Split comes after Phase 7d.
  - Order: these rulings and the housekeeping, then Parts T, S, G and L. Stop after Part L.
- **Ruling 1, D2:** P⊥ applies to log L itself, not to its gradient, so that D2 → D1 exactly as μ → ∞.
  - The Charbonnier smoothing (ε = 1e-3) is accepted.
  - The limit test uses the real, varying bundle n.
- **Ruling 2, builder v2 (junction-aware coverage) is not adopted.**
  - The t45_L8 bundles (3 arms) are kept for the later loss-level check.
  - bundles_run2 and the bundles of the other v2 configs are deleted, after confirming their hashes are recorded. They
    regenerate deterministically.
- **Ruling 3, linking with the D_mu family is not admissible.** Finding recorded:
  - The persistent false links are lightness-like pairs with D_mu = 0 exactly.
  - The ISD lies 4–9° from grey and the level difference along it.
  - The 8a texture term's form is kept for reuse.
- **Ruling 4:** a correction note is appended to the Phase 4c results entry: v1's regions per image have median 180
  (q90 333), not 175 (q90 308). The old text is not edited.
- **Ruling 5:** the input symlinks go into .git/info/exclude.

## 2026-11-28: Phase 8b (parallel): housekeeping done, ruling 1 implemented, Parts T, S, G and L registered (before any of them runs)

- **Housekeeping (rulings 2, 4, 5):**
  - Before deleting, every on-disk Phase 8a bundle's meta content hash was checked against outputs/phase8a/bundles.json
    (its SHA-256 is recorded in the Phase 8a results entry): 2,880 / 2,880 match, and run1 = run2.
  - Deleted: bundles_run2 and the bundles of the 15 other v2 configs. Kept: the t45_L8 bundles of the 3 arms (80 each,
    1.8 GB).
  - Phase 4c correction note appended (80fe21b).
  - .git/info/exclude now lists /metrics, /image_data and /geometry/dedicated/{baseline_output,
    baseline_output_batch2, data}.
  - **[flag, mine]** In a linked worktree that file is the main checkout's own. The other four paths were already
    ignored there, but /metrics was not. The main checkout's `git status` therefore no longer lists its untracked
    metrics/. That changes a display, not a file; deleting the /metrics line undoes it.
- **Ruling 1, D2 (b06f7d3):** P⊥ now applies per pixel to log L itself:
  - P = Σ_p ρ_ε(P⊥_p log L_p) / (number of pixels), Charbonnier ε = 1e-3, so P = 0 exactly on D1's set for any n.
  - In the solver, K₃ = P⊥_p B x per pixel, a contraction, so ‖K‖² gains β² rather than 8β².
  - **The limit test uses a real, varying bundle n:** the working_default_regions_v1 isd of the first train stem,
    sampled every 32 px over the 8 × 10 window with the largest angular spread (1.8°).
    - The resize-512 map is so smooth that no 8 × 10 crop varies by even 0.7°; that was the first attempt, and the test
      refused it by its own spread check.
    - D2 rises monotonically to D1 over μ ∈ {0, 0.1, 1, 10, 100} (gap ≤ 2e-6 at μ = 100), and log L converges.
  - All 34 Part D tests pass.
- **Code for Parts T, S, G and L** (53aa5b1, committed before any run; 127 edge_pipeline tests pass, 7 of them new):
  - **Label-free work before this entry** (one image, no pairs): timing and smoke runs of the tracer, builder v3, the
    blind-spot worker, one v3 bundle through the gate checks, and Part L's distances, links and guard.
  - v1 rebuilt again equals its bundle's region hash.
  - **Builder v3 has its own policy fields** (merge_rule, beta). They are hashed only when merge_rule ≠ constrained,
    so v1 and v2 hashes are unchanged; a test checks this.
- **Registered definitions, grids and the Part L selection rule:** METRICS.md "Phase 8b (parallel)".
- **Choices (mine):**
  - **Part T, direct vs inherited.** A blocking cannot-link always lies on the two regions' shared boundary, because
    keep_split pairs are adjacent units. So "direct" is read as: the crossing's own unit pair is the blocker.
    "Inherited" is read as: only other member-unit pairs on the R1 | R2 border block, off the crossing.
  - **Part T, straddle threshold:** ≥ 5 node pixels deeper than r_b inside a unit. Shallower nodes are the ones that
    cover the unit's own boundary.
  - **Part T, class priority:** a, b3, b4, b1, b2, c, d (direct before inherited), keeping Phase 5's a > b > c > d.
  - **Part T, false merge involved:** judged on the final regions R1 and R2.
  - **Part G:** s_uv is fixed per unit pair (additive contraction sums A and R; appearance is not re-measured on merged
    regions). Ties go to the smaller region ids.
    - The rag's keep_split column keeps v1's rule for reference only.
    - The merge log records merges only, with their net cost.
  - **Part G, re-classifying v3 splits with T's classes:** the blocking edges are the covered edges (R > 0). c =
    adjacent with no covered edge; d = not adjacent.
  - **Part L:**
    - The texture match passes at D_tg ≤ τ_c.
    - A unit link must be in one unit group and pass the link test itself (relevant under average linkage).
    - "A direct covered material boundary" is a keep_split unit edge (v1 rule) between the two regions.
    - Links are added in order of unit-link count, so the guard keeps the better-supported links.
    - Pooled false links use unweighted counts (d_L pairs have no |s(4)|).
    - Recovery uses weights.
  - **Part S, near grey:** the per-image median angle ≤ 10°. Lightness-like errors are reported as their share in
    near-grey images and as rates inside each group.

## 2026-11-28: Phase 8b (parallel): results, Parts T, S, G and L (branch prep-8b; nothing adopted; stopped after Part L)

- **Code and runs:**
  - Code: 53aa5b1, registered in 2a0de4e; the Part G conditional's code 4b6cd0f, committed after Part T triggered it and
    before its run.
  - One run each; no tool was edited after its run.
  - CPU only: at most 28 threads at once (bundles 20 + conditional 6; bundles 20 + Part L 8).
  - The edges env (scikit-image, for S1) is linked read-only from the main checkout and called directly.
  - No Phase 7d output was read.
  - v1 rebuilt equals the v1 bundles' region hash on 80 / 80, in both T and G.
- **Part T, the i splits of regions v1** (`edge_pipeline/outputs/phase8b/trace/trace.md`; share of all i weight [95%
  CI]):

  | class | the 42 | the 38 |
  |---|---|---|
  | a (Phase 5 (a)) | 0.052 [0.021, 0.089] | 0.034 [0.007, 0.069] |
  | b3 direct, straddling unit (sliver) | 0.060 [0.040, 0.085] | 0.045 [0.015, 0.084] |
  | b4 direct, no straddle | 0.011 [0.005, 0.017] | 0.015 [0.001, 0.034] |
  | b1 inherited, false merge involved | **0.103** [0.075, 0.132] | **0.114** [0.065, 0.170] |
  | b2 inherited, no false merge | 0.074 [0.049, 0.101] | 0.040 [0.017, 0.069] |
  | c appearance veto | 0.056 [0.036, 0.076] | 0.017 [0.004, 0.033] |
  | d no merge path | 0.001 | 0.000 |
  | total (= Phase 5 exactly) | 0.357 | 0.265 |

  - Every traced crossing's last refusal agrees with its class (merge-log replay): 658 / 658 on the 42, 249 / 249 on
    the 38. The 2 d pairs have no crossing.
  - **b1 is the largest class.** The false merge involved is lightness-like in 170 / 185 b1 pairs (the 42) and
    104 / 106 (the 38).
    - So a third of the i splits come from a region that already merged across a lightness-like material boundary and
      inherited a cannot-link from elsewhere on its border.
    - Their blocking contour lies far from the shadow edge: median 53 px (the 42), 40 px (the 38).
  - b3 slivers: the blocking contour is 12 px (the 42) or 11 px (the 38) from the shadow edge, at the median.
    Class a: 1.1 / 1.3 px.
  - 3 examples per class (stem and coordinates) are in trace.md.
  - **Part G's conditional fired:** b3 = 0.060 > 0.05 on the 42 (0.045 on the 38).
- **Part S, the lightness blind spot** (`outputs/phase8b/blindspot/blindspot.md`):
  - **The ISD is near grey almost everywhere.** The per-image median angle from grey ranges 1.0–12.9°, with median
    6.1° and q90 9.3°.
    - 75 / 80 images lie within 10°: the 42 39 / 42, the 38 36 / 38, train 56 / 60, val 19 / 20.
    - The 5 beyond: taiwei_cui_083, adke_neel_037, taiwei_cui_105, amir_adnan_037, taiwei_cui_102 (10.6–12.9°).
  - The shares of lightness-like errors in near-grey images therefore mostly track the image share (0.94):
    - region false merges (v1): m 0.950, b 0.797 (weighted);
    - relaxed m (combined, pass/fail long): 0.961 / 0.962 / 0.965 (working_default / nolap / illum_only);
    - 8a linking false links: 0.79–0.93 over the 20 configs.
  - **Rates inside each group:**
    - Region false merges are the same near and beyond: lightness-like m 0.400 vs 0.403, b 0.485 vs 0.500.
    - Relaxed lightness-like m is higher near grey: 0.782 vs 0.612 (working_default), 0.704 vs 0.530 (nolap),
      0.612 vs 0.423 (illum_only).
    - 8a linking false links are lower near grey under complete linkage (e.g. t1_complete_texoff 0.039 vs 0.149).
  - **[flag, mine] The 10° split does not isolate the blind spot.** With 75 / 80 images inside it, the blind spot is
    the operating condition of this data set, not a subset. The per-pair angle between the level difference and n̄
    (the 8a d_L diagnostic) is the quantity that separates it, not the per-image ISD angle.
- **Part G, builder v3, greedy additive edge contraction** (`outputs/phase8b/gaec/gaec.md`; weighted; Δ = v3 − v1 with
  paired CIs; descriptive, no selection):

  | β | the 42: Δ false merge | Δ i split | the 38: Δ false merge | Δ i split |
  |---|---|---|---|---|
  | 0.5 | +0.151 [0.113, 0.187] | −0.226 [−0.255, −0.194] | +0.210 [0.147, 0.270] | −0.187 [−0.257, −0.122] |
  | 1 | +0.114 | −0.199 | +0.184 | −0.174 |
  | 2 | +0.093 | −0.160 | +0.164 | −0.156 |
  | 4 | +0.065 [0.024, 0.103] | −0.129 [−0.160, −0.097] | +0.122 [0.066, 0.175] | −0.129 [−0.196, −0.073] |
  | 8 | +0.036 [0.003, 0.066] | −0.078 [−0.109, −0.046] | +0.108 [0.049, 0.166] | −0.082 [−0.151, −0.020] |

  - **Where the i-split drop comes from:** inherited splits (b1 + b2: 0.177 → 0.026–0.073 on the 42) and the veto (c:
    0.056 → 0.005–0.008).
    - Direct splits rise with β: b3 0.060 → 0.042–0.103; a 0.052 → 0.043–0.061.
    - So the hard cannot-link's inheritance is what v3 removes, as intended.
  - **The cost:** false merges, mostly b and lightness-like m.
    - The 42: b +0.07 to +0.23; lightness-like m +0.04 to +0.18; chromatic m ≤ +0.005 at β ≥ 4.
    - The 38: b +0.25 to +0.36.
    - Regions per image (the 42, median): 132 (β 0.5) to 265 (β 8), against 180 for v1.
  - **[flag, mine] No β is free on both sets.**
    - β 8 is the mildest: the 42 +0.036 false merges for −0.078 i splits.
    - On the 38 the false-merge cost is about 1.3× the i-split gain even at β 8.
    - The loss-level check after Phase 7d decides.
  - **Bundles** (`outputs/phase8b/bundles.json`): **the gate passes.** 15 configs × 80, each 80 / 80 on:
    - round trip, env_hash, determinism;
    - all non-region arrays byte-identical to the arm's v1 bundle, and s1_units identical;
    - meta and provenance as registered;
    - region hash equal to the evaluation run's.
    - Regions are identical across arms, 400 / 400. The 15 config hashes are distinct and new.
    - 8.8 GB, plus 8.8 GB in bundles_run2, which exists for the determinism check only.
  - **Conditional, S1 at a 4 px minimum marker area under v1's S2** (`outputs/phase8b/s1a4.md`; new S1 caches in
    outputs/phase8b/s1/, 80 / 80 probe checks pass; region level only):
    - Units per image rise from 784 to 2226 (median, the 42), and regions from 180 to 602.
    - The 42: false merges −0.037 [−0.061, −0.014], i splits −0.018 [−0.045, 0.012], b3 −0.038 [−0.058, −0.021].
    - The 38: false merges +0.038 [0.003, 0.068], i splits +0.043 [−0.009, 0.093], b3 −0.012.
    - Chromatic m false merges halve on both sets (0.128 → 0.066; 0.079 → 0.054).
    - **[flag, mine]** The sliver gain is real on the 42 but does not carry to the 38. The 3× region count would also
      put many more pixels in the small-region and band masks of the loss.
- **Part L, lighting-safe linking** (`outputs/phase8b/linking/link.md`):
  - **Selection (train, as registered): pick dp0.2_tc2_average_k1.** 21 of the 24 configs are admissible: pooled false
    links on m ∪ d_L 0.010–0.024, and 2 d_L false links each.
  - **Recovery is very small.** Weighted recovery of S2-split i pairs is at most 0.040 [0.014, 0.077] on train, at the
    pick. On val (the 20) it is 0.003 [0.000, 0.010] at the pick, with pooled false links 0.023, 0 / 7 d_L, and d_R
    recall 0.119.
  - The 2 train d_L false links at the pick: acharya_mrudula_073 (lightness-like) and amir_adnan_027 (chromatic).
  - d_R recall on train: 0.04–0.20.
  - **Diagnostic, added post hoc:** recovery at the pick by Part T class (train, S2-split i pairs):
    - c (veto) splits: 34 / 116 recovered (0.269 of their weight);
    - a, b1–b4 (0.86 of the split weight): 2 / 614.
  - **[flag, mine] The guard blocks recovery of every cannot-link split by construction.** A Part T class a or b split
    exists because R1 and R2 share a keep_split edge, and that is exactly the "direct covered material boundary" the
    guard forbids in one group. So no chain of unit links can rejoin those regions while the guard holds. Recovery is
    limited to the veto class, 0.056 / 0.017 of i weight.
    - The lit–shadow bridge mechanism needs the guard narrowed: e.g. only boundaries the trace calls direct, or
      cannot-links excluding inherited ones. That is an owner decision.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8b/, not in git):
  - `trace/trace.json`: `793366d72108a40082032b417c04102f89c1048c3b74db4c18aab9cd1412106f`
  - `trace/trace.md`: `837cd647991fad6c721ff7b30d85e09080a086572dd2361d88638d4932ab5164`
  - `trace/records.json`: `7130d33c1952ff2f3df1a1cf0ceeb7b4e1b1aa8414a7c484dc4217e3e85352d9`
  - `blindspot/blindspot.json`: `9505c28cbdd977a2b1208c19f7d722b37fa1e229393faa25b85d0503bae4e869`
  - `blindspot/blindspot.md`: `e06da5a59758e13f8c172ba0bd05ed97bc6eafaee0396267ae26f9cf860a316b`
  - `gaec/gaec.json`: `2ef045cc00e5c8e96dfea9058e5e2087df46ec4d0f07c59d2d225a5ca1e1c592`
  - `gaec/gaec.md`: `7b48c7b6233c9a682cfabca2bcdff4147766a50ee297607addeee29163121260`
  - `gaec/records.json`: `4c85513105a924bf25e4b634127164cf270c18ab1c916fdcbde93581b32ee41d`
  - `bundles.json` (per-image content hashes of both runs): `1152a2829c8324c3c2050ced3883fe58da657ea56b19cc38ec2a115cf9247706`
  - `s1a4.json`: `6adc35bbd7eb84b0bd2bfc73b3b00f8329347045e0de363fc18aa026345615f2`
  - `s1a4.md`: `662280ea4e806f7034dc0fe7cc7eaada402096722b540404d6a4a22ca0179b33`
  - `s1/s1_worker_result.json`: `dd986e7a7c86ec6481ad9092322623cbcd25830ec248eb2c2651fb6054f1e954`
  - `linking/link.json`: `c42562b1dc2f7e3ae10a97ce2287e0b444d3e607386e6f8e7fb5c14600b5e362`
  - `linking/link.md`: `88f568d1ee672ce89605a48b568d23d4c60c52c54fa8c2f4376041ddf3dd2335`
  - `linking/records.json`: `6b4afcc1d7f8d900d796ecc102828265cd5a1b6ab21875e9b8202e1074f06862`
- Stopped after Part L. These entries merge after both phases stop.

## 2026-11-28: Phase 8c (parallel): scope and registration, colour-blind cues for lightness edges (before the first labelled computation)

- **Scope:** owner-approved, CPU-only sizing of how well each cue separates lightness-like material edges (targets)
  from shadow edges (controls).
  - No resolver is built, and nothing is selected for adoption.
  - Branch prep-8c from prep-8b HEAD (bd6e5ed), in the same worktree; the 8a / 8b isolation rules stand.
  - No Phase 7d output is read.
  - Stop after the combination.
- **Code:** 75e9bdc, committed before any labelled computation. 129 edge_pipeline tests pass, 2 of them new: AUC, KDE
  mode, logistic fit, and X-crossing preservation.
- **Definitions, parameters, score signs and evaluation choices:** METRICS.md "Phase 8c (parallel)".
- **Label-free work before this entry:** one smoke image with two fake pair positions (no annotation read): timing
  (4 s per image) and the feature path.
  - It showed that a K = 5 group mode built from 3 near-identical contours had a spread of 0.003, so the normalised R
    feature blew up (78).
  - The spread floor was therefore raised from 0.01 to the KDE bandwidth (0.05) before registration.
- **Choices (mine):**
  - **Step contours** are components of the raw step set (graph nodes) with ≥ 16 px, the region builder's length
    convention. The node-level σ-4 Δ is export_fields step.dlogrgb4.
  - **Mode:** a length-weighted Gaussian KDE, bandwidth 0.05, over the darkening contours only.
  - **R2:** spherical k-means with a deterministic farthest-point initialisation. A contour's dark side is 8 px down
    the L₄ gradient. A pair's group is the majority over its dark patch. An undefined group mode falls back to the image
    mode.
  - **R3:** the anchor is per pair (along its own n̄). K = 1 is primary.
  - **P:** a 3 px disc around the edge point. The peak σ is taken from the medians.
  - **X:** runs ≤ 8 px within 1 px of H29, sides as 4-connected non-material components in a ± 10 px window, the
    3–8 px annulus. Longer runs are coincident stretches, not crossings.
  - **Score signs fixed in advance:** R and X up, P down.
  - **Combination:** standardised features, missing set to 0 with indicators, L2 C = 1, folds by a rng(0) permutation
    of the train stems.
  - **Reach:** a b1 split counts as reached if any falsely merged m pair inside R1 or R2 is flagged. b1 splits whose
    false merge involves only b pairs count as not reached; their share is reported as the ceiling.

## 2026-11-28: Phase 8c (parallel): results, colour-blind cues for lightness edges (sizing only; branch prep-8c; stopped after the combination)

- **Code and runs:**
  - Code 75e9bdc, registered in ece999d.
  - One features run (80 images, label-free, 24 workers) and one evaluation run; no tool was edited after its run.
  - CPU only. No Phase 7d output was read.
- **Population:** targets (lightness-like m) / controls (i): 1013 / 1900 on the 42, 358 / 939 on the 38.
- **Separation** (`edge_pipeline/outputs/phase8c/eval.md`; AUC unweighted [95% image-bootstrap CI], with the registered
  score signs; recall at control FPR 0.10):

  | cue | the 42 | the 38 | coverage, targets / controls (the 42) |
  |---|---|---|---|
  | R_raw K1 / K3 / K5 | 0.367 / 0.446 / 0.466 | 0.423 / 0.348 / 0.350 | 1 / 1 |
  | R_norm K1 / K3 / K5 | 0.369 / 0.452 / 0.483 | 0.417 / 0.304 / 0.326 | 1 / 1 |
  | R3 flag K1 (targets / controls flagged) | 0.070 / 0.013 | 0.084 / 0.004 | 1 / 1 |
  | P: s(8)/s(2) | 0.589 [0.532, 0.651]; recall 0.115 | 0.773 [0.700, 0.837]; recall 0.445 | 0.70 / 0.94 |
  | P: s(4)/s(2) | 0.603 [0.534, 0.673]; 0.118 | 0.785 [0.723, 0.841]; 0.498 | 0.70 / 0.94 |
  | P: peak σ | 0.602 [0.551, 0.653] | 0.748 [0.687, 0.802] | 0.70 / 0.94 |
  | X (covered pairs) | 0.526 [0.300, 0.705] | 0.707 [0.439, 0.870] | **0.03 / 0.10** |
  | combination (out of fold / held out) | 0.713 [0.659, 0.769]; recall 0.314 | 0.735 [0.681, 0.788]; 0.377 | 1 / 1 |

  - **Combination:** train out-of-fold 0.720 [0.673, 0.774], recall 0.239 / 0.324 at FPR 0.05 / 0.10; val
    0.734 [0.666, 0.789], recall 0.132 / 0.287.
  - Weighted AUCs run 0.00–0.05 lower for P and the combination.
- **R (shadow-ratio consistency) separates in the wrong direction on both sets**, at every K. Under the registered sign
  (a larger deviation from the mode = material), the AUC is 0.30–0.48.
  - **Diagnostic, added post hoc:** the image modes are built from node-level σ-4 steps on step contours, median
    −1.52 / −1.35 log units (the 42 / the 38).
    - The targets' patch steps (median s∥ −1.31 / −1.60) lie closer to them than the controls' (−2.91 / −3.25).
    - The annotated shadows are deeper than the typical step contour, and the σ-4 node step and the patch-median step
      are not on the same scale.
    - So |s∥ − mode| measures "deep shadow" more than "not a shadow".
  - **[flag, mine]** Read with the sign reversed, R reaches about 0.63–0.70 AUC. That is post hoc and partly that scale
    effect, so R as registered is negative evidence for a mode-based ratio test.
  - Orientation groups (K 3, 5) help on the 42 below 5° (0.54–0.58) and hurt on the 38.
- **R3 (the brightness bound) is high-precision, low-recall:**
  - flags 7.0% of targets at 1.3% of controls (the 42), and 8.4% at 0.4% (the 38), at K = 1;
  - K = 3 flags 11.3% / 3.9% (the 42).
  - It is the only cue whose false-positive rate on shadows stays near 1%.
- **P (profile width)** is the strongest single cue, much stronger on the 38 (AUC 0.75–0.79) than on the 42
  (0.59–0.60).
  - It covers 70% of targets and 94% of controls: a lightness-like m edge often has no raw step pixel within 3 px.
  - p_peak's discrete values give recall 0 at both FPR points; its threshold lands on the controls' mode, σ = 2.
- **X (X-junctions) is not usable at this coverage:** 3% of targets and 10% of controls on the 42, 3% / 9% on the 38.
  The CIs span 0.3–0.9.
- **[flag, mine] The combination leans on the missing-P indicator.** Its largest weight is miss_P, +1.72: "no step
  pixel near the edge" predicts material. That is a detector-coverage effect, not a colour-blind cue, and those edges
  are not relaxed by the step detector anyway.
  - **Diagnostic, added post hoc:** on pairs where P exists, the combination's AUC is 0.654 (train, out of fold) and
    0.705 (val).
  - A refit without the three missing indicators gives 0.656 / 0.683 on those pairs.
  - So the colour-blind part of the combination is worth about 0.65–0.70 AUC, mostly P plus R3.
- **By per-pair ISD angle from grey:**
  - The combination: < 5° 0.672, 5–10° 0.724, ≥ 10° 0.832 (the 42); 0.749 / 0.723 / 0.766 (the 38).
  - P is steady across the bins.
  - Few pairs lie beyond 10°: 97 / 214 (the 42).
- **Glossy vs non-glossy (the 42; the 38 has no glossy image):** combination 0.722 / 0.706; P 0.60 / 0.58–0.61. R_raw K1
  is worst on glossy (0.268).
- **Reference pairs:** chromatic m scores like the targets under the combination (AUC vs i 0.80 / 0.82; half flagged at
  FPR 0.10), as expected for material edges. b pairs score like controls (0.55 / 0.43).
- **Potential reach** (at control FPR 0.10; weighted):
  - **Lightness-like region false merges flagged:** the combination 0.188 / 0.336 (the 42 / the 38); P s(4)/s(2)
    0.066 / 0.351; R3 0.045 / 0.110.
  - **Part T's b1 splits with a flagged defining m pair:** the combination 0.794 / 0.896, against a ceiling of 0.899 /
    1.000 (b1 splits that have a defining m pair at all).
  - **[flag, mine]** The b1 reach is lenient: a b1 region often holds several falsely merged m pairs, and one flag
    suffices. Reaching a split also needs the flagged edge to become a cannot-link at the right place, which this
    sizing does not test.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8c/, not in git):
  - `eval.json`: `ed4dcd17d410bfb6fcef9d2ddef5bc64d4798457e2f93e9fd6166ea56e28f6ae`
  - `eval.md`: `3342b9f0238699a779a1ebcb15c3bda7f7f9d35adca83ed6e353e81ab3a0f87b`
  - `features/<stem>.json` (80 per-pair feature files, 3.9 MB): SHA-256 of the sorted "file:sha256" lines
    `1fdcea5cfc5376e738afc54f48f4568813004cbaf08c63f6a7c5a8ccd2c04495`
- Stopped after the combination. These entries merge after both phases stop.

## 2026-11-28: Phase 8d (parallel): revised scope, housekeeping, registration (before the first labelled computation)

- **An earlier Phase 8d run exists** and is superseded by this scope.
  - The owner's first Phase 8d prompt arrived truncated (mid-Part E, no stop line). I ran it as registered there:
    Part A diagnostics, builder v4 with support-ordered phases and repair, and R3 at pair scale.
  - Its code and DECISIONS / METRICS entries are on the renamed branch prep-8d-first (52e7622 … 2059f96). Its outputs
    (15 GB of bundles) are in edge_pipeline/outputs/phase8d/.
  - Nothing of it is carried over here. This branch starts again from prep-8c HEAD (1123200), as the revised scope
    says.
  - Its findings, for the record, all region level:
    - conflict-driven repair as specified there had 2–6% precision;
    - support ordering without repair beat v3 β 8 on the 42;
    - R3 at pair scale recalled 0.12 / 0.24 at 1% control FPR.
  - The owner decides whether those outputs are kept.
- **Isolation:** branch prep-8d from 1123200, same worktree, CPU only, no Phase 7d output read. New outputs go to
  edge_pipeline/outputs/phase8d_rev/, so the earlier run's folder is untouched.
- **Housekeeping (done):** the v3 bundles_run2 is deleted, after checking its hashes are recorded. 1,200 / 1,200 bundle
  metas match outputs/phase8b/bundles.json, whose SHA-256 the Phase 8b results entry records, and run1 = run2.
  - From now on determinism is checked by recomputing region hashes, without a second bundle set.
- **Code:** 631c393, before any labelled computation. 132 edge_pipeline tests pass, including 3 new ones:
  - the tiered builder respects every cannot-link (keep_split and added), with and without V3;
  - it is deterministic;
  - the v1 and v3 hashes are unchanged.
  - The new policy fields (s1_tau_g, the tiered fields) are hashed only when they act. The 33 variant configs hash
    distinctly.
- **Label-free work before this entry** (one image, outputs in the scratchpad; no annotation read):
  - A V1 S1 cache at τ_g 0.05: 503 → 429 units, and v1's S2 on it gives 83 regions against 148.
  - The ρ cache: 2119 darkening points; ρ (K 1) −2.99 from the mixture.
  - V1 / V2 / V3 builds in 1–4 s, with no cannot-link violated.
  - **V2's repairs undo about 460 boundaries on that image and leave 266 regions against v1's 148.**
  - P4 never decided (P3 always separated the top two).
- **Definitions, grids and evaluation:** METRICS.md "Phase 8d (parallel): Part Q diagnostics and region builder v4
  variants".
- **Choices (mine):**
  - **Q2:** points every 8 px (greedy, raster order); the pair code's 9 × 9 patches 12 px either side along the L₄
    gradient; group ρ needs ≥ 10 points; the degenerate fallback also applies when the two means coincide.
  - **V1:** g_L is the Sobel response / 8 of the step detector's own preprocessed log luma at σ = 1.
  - **V2, "inherited" (my reading).** A keep_split pair is always adjacent, so it always lies on the r₁|r₂ boundary.
    - I take the candidate boundary to be a single unit edge: the highest-attraction non-cannot-link edge between the
      two regions (it also becomes the merge's tree edge).
    - A refusal is inherited when such an edge exists, and direct, with no repair, when every unit edge between the two
      regions is a cannot-link.
  - **V2, details:**
    - Coverage and step coverage are summed over all unit edges between the two regions.
    - Tier 1 needs exactly 0 covered and 0 step-covered pixels.
    - Points (pair-scale depths) supply a boundary's depth and contour, because the scope's ρ is at pair scale and
      node-level steps are not (Phase 8c).
    - P3 ranks |depth − ρ| and the raw jump on one log scale.
    - P4 is the attraction summed at merge time. A repair continues until no cannot-link is left between reg(x) and
      reg(y), or a cycle is fully protected.
  - **V3:** the R3′ test for a boundary uses Q2's per-image anchor along the median ISD (one anchor per image), and the
    image ρ (K 1). A converted pair gets cannot-links on every unit edge between the regions.
  - **Determinism:** each bundle's region hash is compared with the evaluation run's (an independent process pool).

## 2026-11-28: Phase 8d (parallel): results, Q1, Q2, V1–V3, bundles (revised scope; branch prep-8d; nothing adopted; stopped after the bundles)

- **Code and runs:**
  - Code 631c393, registered in 5e43814.
  - One run each, in the registered order: Q1, Q2 (the label-free ρ cache, then its evaluation), the V1 S1 caches,
    the evaluation, the bundles. No tool was edited after its run.
  - CPU only: at most 24 workers. No Phase 7d output was read.
  - The first attempt at the registration edit was refused by the edit tool (the files had changed with the branch
    switch). Nothing was committed or run until it went in.
- **Q1, S1-level share of the false merges on regions v1** (`outputs/phase8d_rev/q1.md`; weighted [CI]):

  | group | the 42 | the 38 |
  |---|---|---|
  | all (m + b) | 0.234 [0.175, 0.299] | 0.120 [0.068, 0.196] |
  | m lightness-like | 0.198 | 0.184 |
  | m chromatic | 0.791 [0.684, 0.867] | 0.560 [0.278, 0.789] |
  | b | 0.111 | 0.033 |

  - Lightness-like false merges are mostly S2-level (undoable by an S2 rule). Chromatic ones are mostly inside one S1
    unit, where no S2 rule can act.
- **Q2, ρ at pair scale and R3′** (`outputs/phase8d_rev/q2.md`; targets lightness-like m vs controls i):
  - **ρ sources:** a mixture on almost every image (K = 1: 4208 / 4208 pairs on the 42; 1692 / 1778 on the 38, the rest
    by the p90 fallback).
  - **R3′ margin, K = 1:**
    - AUC 0.588 [0.517, 0.657] (the 42) and 0.609 [0.542, 0.675] (the 38).
    - Recall at control FPR 1 / 2 / 5%: 0.117 / 0.145 / 0.192 and 0.240 / 0.293 / 0.324.
    - Flag rates (targets / controls / b / chromatic m): 0.227 / 0.073 / 0.104 / 0.338 and 0.257 / 0.015 / 0.000 /
      0.333.
  - **Depth match |s∥ − ρ|, K = 1:**
    - AUC 0.765 [0.715, 0.815] (the 42) and 0.696 [0.614, 0.769] (the 38).
    - Recall 0.062 / 0.115 / 0.239 and 0.182 / 0.221 / 0.341.
    - Chromatic m vs i: 0.857 / 0.837. b vs i: 0.571 / 0.576.
  - K = 3 is no better on the 38 (match 0.649) and about equal on the 42 (0.772).
  - **[flag, mine]** The depth match is the strongest colour-blind cue measured so far. It is above 8c's P (0.60 / 0.79
    there) on the 42, and at full coverage, not P's 70%. Its low-FPR recall stays modest.
- **The variants** (`outputs/phase8d_rev/eval.md`; weighted; Δ vs v1 with paired CIs):
  - **V1 (S1 sensitivity; v1's S2):** small and mixed.
    - τ_g 0.05: the 42 Δ false merges +0.028, Δ i splits +0.018 (CIs include 0), regions 180 → 144; the 38 +0.065 /
      −0.010.
    - τ_g 0.10: the 42 −0.016 / +0.029; the 38 +0.076 / +0.034.
    - Units change little (median 753 / 787 vs 784 on the 42), but S2 merges more.
    - Of the Phase 8b traced splits, 0.30–0.45 are restored, b1 0.44–0.60. New splits replace them, so the i-split rate
      barely moves.
  - **V2 and V3 over-fragment.**
    - The 42: false merges fall to 0.214 (V2₀) and 0.16–0.22 (V3), Δ −0.12 to −0.21. i splits rise to 0.56–0.79, Δ +0.21
      to +0.43, all CIs away from 0.
    - The 38: false merges −0.08 to −0.21; i splits +0.31 to +0.53.
    - Regions per image rise to 376–450 (the 42) and 513–548 (the 38), against 180 / 150. The largest regions shrink:
      q99 area share 0.019–0.025 vs 0.080.
    - The new splits are direct (b3 0.18–0.30, b4 0.18–0.38 on the 42), because undone boundaries and V3 conversions
      become cannot-links on the shadow edges themselves.
    - b1, the target class, does fall to 0.008–0.029 (the 42) and 0.004–0.020 (the 38).
  - **Repairs (V2 and V3; summed over images):**
    - On the 42: 33–50k attempted, 18–22k completed, 8.6–22k failed (a fully protected cycle), 33–40k boundaries undone
      (about 800–950 per image).
    - Deciding class: "only" (a single unprotected boundary) 53–57%, P3 42–46%, P2 1.3–1.7%, P4 almost never.
    - **Undone boundaries are cut almost at random.** Crossed by an m or b pair: 0.017–0.022 (the 42), 0.009–0.012 (the
      38). Crossed by an i pair: 0.013–0.019 and 0.010–0.012. That is no better than chance, with most cut boundaries
      crossed by no annotated pair at all.
    - V3 converts 5–10k tier-2 boundaries.
  - **[flag, mine] V2's repair rule does not find the false merge.**
    - It undoes about 1.9 boundaries per completed repair, chosen by P3 or as the only unprotected one. That is 800–950
      per image on the 42, more than v1's whole merge count there (about 670 per image: 27,954 merges over 42 images).
    - Only 3–4% of the undone boundaries are crossed by any annotated pair.
    - Those cuts land on correct merges as often as on false ones. The result is the inverse of v3: false merges halve,
      i splits double.
    - Part T's b1 class falls, but the b3 / b4 splits the cuts create replace it many times over.
    - Narrowing repair to cycles with P2 evidence, or capping undone boundaries per repair, would be the next registered
      test. That is an owner decision.
  - **v3 at β 4, for reference:** Δ false merges +0.065 (the 42) / +0.122 (the 38), Δ i splits −0.129 / −0.129. It
    restores 0.48 / 0.59 of the traced splits, b1 0.80 / 0.84.
  - **Q1 per variant:** the S1-level share of the false merges rises under V2 / V3 (0.38–0.60 on the 42). The S2-level
    false merges are the ones the cuts remove; S1-level merges are untouched by construction.
- **Bundles** (`outputs/phase8d_rev/bundles.json`): **the gate passes.** 33 configs × 80, each 80 / 80 on:
  - round trip and env_hash;
  - all non-region arrays byte-identical to the arm's v1 bundle;
  - meta and provenance as registered, with V1's S1 inputs allowed;
  - determinism: the region hash equals the independent evaluation run's.
  - Regions are identical across the three arms, 880 / 880. The 33 config hashes are distinct.
  - No second bundle set was written. 20 GB, plus the V1 S1 caches (2 × 0.45 GB).
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8d_rev/, not in git):
  - `q1.json`: `9428623afa849a66b7cbdc0915c4199c7d8f2738d29cb6c5f996a861b3173a20`
  - `q1.md`: `000345745a2506e8dd99ba2defdb90002e4dd50b426a1a29dad8e7683f1d7af2`
  - `q2.json`: `5e103a9a5b016a3268f1282ea4321cabd6760f626fc42ff0b8409790c0c7d904`
  - `q2.md`: `55b7a1b840ee639458c933eb304a9fef3e3bcc5f1e8a4695669a6a4f8e655407`
  - `q2_pairs.json`: `b6bffd4eecf47919df854733457eef8446431ba769391d60d58cf2adf9cb29aa`
  - `rho/` (160 files): SHA-256 of the sorted "file:sha256" lines `89e3dfe1df05676dde1901af95a40b5eab4507af0820e44a55e975c06b6b0a00`
  - `s1_tg0.05/s1_worker_result.json`: `a3dc3dda77069a1954f01be17b07962b96dfecd490404efea2f723d950520ceb`
  - `s1_tg0.1/s1_worker_result.json`: `3a9ef872c30bd4234f2ab9b1539a848be4cf1ef4868308e75ddbb04ea7d26320`
  - `eval.json`: `3434f1dbd148feb8330ec875f9e7e1bc5a745254c41891001c850bf56ca78dce`
  - `eval.md`: `f3f42b10d2476c30b233b54a658c59061c988c7adf87904002f3cc0da13b4419`
  - `eval_records.json`: `9398983480085c2a59f761860c2098c5dead9cfc311b07a654ce24885aca465b`
  - `bundles.json`: `b354d8b644fa6bc6d6dc9c433b14f60d1931d489b621bf91de70afcc9788e56d`
- Stopped after the bundles. These entries merge after both phases stop.

## 2026-11-28: Phase 8e (parallel): rulings on the revised Phase 8d (owner-approved; recorded before anything runs)

- **Scope:** CPU-only. Part A, a depth-based keep-split rule; Part B, one restricted repair retry; Part C, a combined
  shadow-vs-material score and a score-based keep-split rule; Part D, ratio-gated linking; Part E, sun-direction
  feasibility.
  - Branch prep-8e from prep-8d HEAD (0758ed6); isolation as before.
  - Nothing adopted; labels only for evaluation, except the Part C models.
  - Stop after Part E.
- **Ruling 1:** the S1 gradient-term variants (V1) are not adopted. Lightness false merges happen mostly at the merge
  stage, not inside S1 units.
- **Ruling 2:** conflict-driven repair is not adopted as built; it cut boundaries almost at random. One restricted retry
  follows in Part B.
- **Ruling 3:** orientation groups for the shadow depth are dropped. One ρ per image is used.
- **Ruling 4:** every existing variant bundle is kept until the loss-level selection after Phase 7d. The outputs of the
  first, truncated Phase 8d run (outputs/phase8d/, 15 GB) are deleted, after confirming DECISIONS.md records that run.

## 2026-11-28: Phase 8e (parallel): housekeeping and registration (before the first labelled computation)

- **Housekeeping (ruling 4):** outputs/phase8d/ is deleted, 15 GB.
  - That run is recorded in DECISIONS.md on branch prep-8d-first: its registration and results entries ("Phase 8d
    (parallel): Phase 8c findings recorded; …" and "… results, Parts A, B and E"), with output SHA-256s matching the
    files on disk before deletion (bundles.json `1e0efdcc…`, eval.json `84656bfc…`, r3.json `d2dc5816…`).
  - This branch's line notes it in the revised Phase 8d entry.
  - **[flag, mine]** prep-8d-first is not an ancestor of prep-8e. Its entries survive only if that branch is kept or
    merged.
- **Code:** ac81462, before any labelled computation. 135 edge_pipeline tests pass, 3 new:
  - the logistic and tree models fit separable data and rank the right feature first;
  - the tiered builder in v1 order without repair equals v1;
  - the sun directions and a synthetic cast shadow.
  - The new policy fields are hashed only when they differ from their defaults, so every earlier config and region hash
    is unchanged (the existing pinned tests pass).
- **Label-free work before this entry** (2 smoke images, outputs in the scratchpad; no annotation read):
  - **Part B's base:** the tiered builder in v1 order reproduces v1's regions exactly on both images.
  - **Part A:** δ 0.5 adds 238 / 420 keep-splits (regions 148 → 206, 95 → 174).
  - **Part B:** only 7–9 repairs complete per image; most refusals have no P2 boundary on the cycle.
  - **Part D:** 0.1 s per linking config.
  - **Part E:** 22 s per image. R²_gain 0.07 and 0.22, and both fits chose k = 16, the top of the first grid, so the k
    grid was extended to 64 before registration. About 40% of pixels are predicted shadowed (attached shadows
    included).
- **Definitions, grids, criteria and hyperparameters:** METRICS.md "Phase 8e (parallel)".
- **Choices (mine):**
  - **Part A:** "contour-level darkening" is the median depth of the whole crossing contour's Q2 points; the bound is
    applied at unit level.
  - **Part B:**
    - The base is the tiered builder in v1 order, so the forest exists.
    - A P2 boundary also needs step or material coverage.
    - Among several qualifying boundaries, P3 then P4 choose.
    - The criterion is pooled over the 80 images, with m pairs as "material pairs".
  - **Part C:**
    - Pairs and boundaries share one feature set at pair scale (the boundary's depth from the Q2 points near it), and
      the margin uses the per-image anchor for both.
    - The keep rule uses the model with the higher out-of-fold train AUC.
    - **[flag, mine]** Pair features (patches) and boundary features (units, Γ) are similar but not identical, so the
      rule's realised false-positive rate on boundaries can differ from the pair-level t.
  - **Part D:** the guard is v1's material keep_split only, and region links need one unit link.
  - **Part E:** the hemisphere is "up" in the camera frame (no gravity correction); attached shadows count; the score is
    the difference in shadowed patch share; failed-fit images are excluded from the AUC.

## 2026-11-28: Phase 8e (parallel): results, Parts A–E (branch prep-8e; nothing adopted; stopped after Part E)

- **Code and runs:**
  - Code ac81462, registered in 2376f94.
  - One run each, in order A, B, C, D, E. The Part A and Part C bundle gates overlapped the next part's runs: at most 26
    of the 28-thread cap in use.
  - No tool was edited after its run. No Phase 7d output was read.
- **Part A, depth keep-split rule on regions v1** (`outputs/phase8e/eval_A/eval.md`; weighted, Δ vs v1 with paired CIs):

  | config | the 42: Δ false merges / Δ shadow splits / Δ lightness m | the 38: Δ false merges / Δ shadow splits |
  |---|---|---|
  | δ 0.5 | −0.151 / +0.309 / −0.228 | −0.123 / +0.248 |
  | δ 0.5 + bound | −0.163 / +0.313 / −0.245 | −0.137 / +0.245 |
  | δ 0.75 | −0.138 / +0.236 / −0.202 | −0.103 / +0.188 |
  | δ 0.75 + bound | −0.150 / +0.250 / −0.217 | −0.110 / +0.186 |
  | δ 1.0 | −0.109 / +0.124 / −0.178 | −0.057 / +0.134 |
  | δ 1.0 + bound | −0.131 / +0.151 / −0.199 | −0.070 / +0.144 |

  - The rule fires on 44–67% of the 15,028 candidate boundaries on the 42 (6,657 at δ 1.0 to 10,105 at δ 0.5 + bound).
  - The new splits are direct: b3 + b4 0.20–0.48 on the 42 (v1 0.07).
  - **[flag, mine]** In plain terms, it removes about one false merge per extra shadow split at δ 1.0, and about one
    per two at δ 0.5.
    - Real shadow depths scatter around the image's ρ by about 0.7 log units (Phase 8d), so a depth gap of 0.5–1.0 also
      flags many genuine shadow edges.
    - The bound flags add a little on both sides.
  - **Bundles:** 6 configs × 3 arms × 80; **the gate passes** (480 / 480 consistent across arms; every check 80 / 80).
- **Part B, restricted repair: the keep criterion FAILS. Repair is recorded as dropped**, and no bundles are written.
  - Undone boundaries crossed by an annotated pair, all 80 images: material (m) 38 vs shadow (i) 40. The criterion
    needed m ≥ 2 × i.
  - The inherited-split drop (0.029) did exceed the new direct splits (0.017).
  - 1,326 boundaries were undone over the 80; only 621 repairs completed out of 115,665 attempts. Most refusals have no
    qualifying P2 boundary on the cycle.
  - Effects are small: the 42 Δ false merges −0.024, Δ shadow splits +0.009; the 38 +0.004 / −0.001.
- **Part C, combined shadow-vs-material score** (`outputs/phase8e/score/score.md`; lightness-like m vs shadow pairs):
  - **Trees:** out of fold on train AUC 0.842 [0.791, 0.887], recall 0.103 / 0.300 / 0.530 at shadow FPR 1 / 5 / 10%;
    val 0.815 [0.743, 0.889], recall 0.083 / 0.360 / 0.578.
  - **Logistic:** train 0.829, val 0.787.
  - The 42: 0.818 (trees); the 38: 0.873.
  - Chromatic m vs shadows: 0.91–0.95 (material is material). b vs shadows: 0.56–0.62.
  - **Importances:** shadow-depth match first in both models (logistic |w| 0.91; trees gain share 0.31), then the
    sub-threshold material strength D (0.83 / 0.19), then edge softness (peak σ, r42) and the ISD angle. The
    no-step indicator is moderate (logistic 0.42, trees 0.03), not dominant as in Phase 8c.
  - **The rule** used the trees (higher out-of-fold train AUC). Thresholds from the out-of-fold shadow scores: 2.36
    (FPR 1%) and 1.32 (FPR 5%).
    - **FPR 1%:** the 42 Δ false merges −0.021 [−0.054, 0.003], Δ shadow splits +0.020 [0.001, 0.042], lightness m
      −0.043; the 38 +0.005 / +0.002.
    - **FPR 5%:** the 42 −0.039 [−0.060, −0.019] / +0.027 [0.009, 0.047], lightness m −0.062; the 38 −0.007 / +0.016.
    - It adds 408–1,690 keep-splits (the 42), against Part A's 6,657–10,105.
  - **[flag, mine]** The score is the best colour-blind separation so far (val 0.82). As a keep-split rule it is
    conservative and better balanced than the depth rule (about 1.4 false merges removed per extra shadow split at
    FPR 5% on the 42), but small. On the 38 it does nothing measurable.
  - **Bundles:** 2 configs × 3 × 80; **the gate passes** (160 / 160).
- **Part D, ratio-gated linking: no config is admissible on any base.** Nothing is selected, and no linking bundles are
  written (`outputs/phase8e/link/link.md`).
  - **Base v1:**
    - Recovery of split shadow pairs is only 0.022–0.040 (train).
    - Pooled false links 0.017–0.031 pass, but every config has 3–4 false links on the 18 train d_L pairs; the limit
      is 2.
  - **Bases A δ 0.5 / A δ 1.0:**
    - Linking does rejoin what the depth rule split: recovery 0.21–0.27 (δ 0.5) and 0.15–0.18 (δ 1.0).
    - But pooled false links run 0.066–0.085, above 0.05. Lightness-like m false links run 0.09–0.14 (weighted).
  - **[flag, mine]** As on v1 in Phase 8b, the guard keeps the inherited, false-merge-driven splits apart, and the
    lit–shadow link test catches lightness-like material edges whose step happens to match ρ.
- **Part E, sun direction: no-go** (`outputs/phase8e/sun.md`).
  - The sun fit failed on 16 / 80 images (6 / 42, 10 / 38), under the early-stop threshold of half, so the alignment
    check ran. Fit quality R²_gain: median 0.125, q10 0.038, q90 0.304.
  - **Alignment AUC (shadow pairs vs lightness-like material pairs): 0.506 [0.485, 0.531] (the 42), 0.481
    [0.449, 0.509] (the 38)**, against a go criterion of 0.75 on both. The predicted cast-shadow boundaries do not line
    up with the annotated shadow edges.
  - **[flag, mine]** 30 of the 64 fits chose k = 64, the top of the extended grid; the fitted sun is strong relative to
    the sky.
    - The masks include attached shadows, and the camera-frame "up" ignores the GeoCalib gravity.
    - Either could matter, but at an AUC near 0.5 neither is likely to move it to 0.75.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8e/, not in git; bundles 15 GB):
  - `eval_A/eval.json`: `bd4fdb186d0f04b06c925ac698172dd4a4756d433122dc3b473cf269a03ecd6d`
  - `eval_A/eval.md`: `bd871f039064d85521fadb62800667ca37cc02a9e9c15212126f65f832e5a123`
  - `eval_B/eval.json`: `d201c4cbc09b65dcf9e80c3a3a31350cebc0fd1276ac85e0fdcb9a08adb5d648`
  - `eval_B/eval.md`: `5b0976ae9bd44e2c740bee7c4ecfb42b8fb2141ed0d8a0e1ede1c7740253055c`
  - `eval_C/eval.json`: `a6f7f54592a393fb7c19f06bf8f06c9b98faeaeaf07617f8ed0b544f25ddfe2f`
  - `eval_C/eval.md`: `3e5bc6dd7b7f88d1a3d6f89f90eb7d8c02f607c2e301c91f67c663472925b17c`
  - `score/score.json`: `f94d15129610f1bd70b4ec23ed5bab08cb2e663e482a727e449a81d86072cd67`
  - `score/score.md`: `a48ad993bcf58d68c3a735bc6d21a43bd4f8a8748cae173e815c6892127056f8`
  - `score/selection.json`: `79a250ace3435adb4c056e6244421266f91d4758100d8ead239850d1e46339f7`
  - `score/model_lr.json`: `2481764b5953e7c14d6c5b53efa34ef44ce5402900316c1ffe705adc3609a5f7`
  - `score/model_gbt.json`: `33f235a7a8fa0d2033e1a45eb96bac672a8965af183788e1b21e80e8f6840328`
  - `score/features/` (80 files): SHA-256 of the sorted "file:sha256" lines `9731d71c3c810e533ee431a604afba43761a7ee725f0361a753cee09b32deaa4`
  - `link/link.json`: `2ebb45e3d693689a28f4a3206a387787275f15f72a8ed27e5b46906b5eb0ab31`
  - `link/link.md`: `e8dc489390b2c700c2ca8c0abb139a28f9516aeeb4c698e5dc3277ab8542a9dc`
  - `sun.json`: `20912670ad59daf41192e9f184641c20338d4bc90ece33424e496d7583e453dd`
  - `sun.md`: `920d0b4433fbef782e8ce677e26289403e0aebdbf907105851fa01f28730a280`
  - `bundles_A.json`: `2585b1ca375930f73419e6ed79db464914fa69fb052a92ef8263d6726425da81`
  - `bundles_C.json`: `55b832aad20daba3e0e63a39066d84f7710ebea63e6d042adcdad8f735c271aa`
- Stopped after Part E. These entries merge after both phases stop.

## 2026-11-28: Phase 8f (parallel): rulings on Phase 8e (owner-approved; recorded before anything runs)

- **Scope:** CPU-only. Part A, score v2 (new label-free features, same protocol); Part B, the score in the relax rule;
  Part C, the score as a soft cost in the cost-based merger.
  - Branch prep-8f from prep-8e HEAD (945f59c).
  - A GPU session (Phase 7e) runs in the main training worktree. It is not touched, and no Phase 7d or 7e output is
    read.
  - **The working arm is illum_only.** Bundles are written for that arm only.
  - Nothing adopted. Labels only for training the score (out of fold) and for evaluation.
  - Stop after Part C.
- **Ruling 1, not adopted:** the depth keep-split rule (it trades errors roughly one for one) and ratio-gated linking (no
  setting passed).
- **Ruling 2:** repair is dropped for good. The sun-direction route is parked (no-go).
- **Ruling 3:** the score is kept. It will be used softly, not as a hard threshold.
- **Ruling 4:** prep-8d-first is tagged phase8d-first-record so that run's record survives. No merge.
- **Ruling 5:** all existing variant bundles are kept until the reduced loss-level sweep has selected its configs.

## 2026-11-28: Phase 8f (parallel): housekeeping and registration (before the first labelled computation)

- **Housekeeping:**
  - Tag phase8d-first-record → 2059f96 (prep-8d-first HEAD), local only. No merge.
  - No bundle set is deleted (ruling 5).
  - The Phase 8e variant configs (configs/phase8e/A, C) were written during 8e but never committed. Committed now
    (a0b6cd8), unchanged.
- **Code:** 754f2bc, before any labelled computation. 138 edge_pipeline tests pass, 3 new:
  - a v2 model scores by its own feature names, and v1 model files keep the 8e layout;
  - the resolver raises p_mat only on contours scored at or above t, the raised nodes stop relaxing, and a cache other
    than the pinned one is refused;
  - the soft term keeps two units apart when γ·T exceeds A, a negative logit only attracts, and the defaults leave
    every earlier config hash unchanged.
- **Label-free work before this entry** (1 image, scratchpad; no annotation read): the v2 contour values exist for all
  92 contours of the image; normal change is missing on 17% (no valid DA3 normal at the points), and the 8e feature dZ on 83%.
- **Definitions, grids, gates:** METRICS.md "Phase 8f (parallel)".
- **Choices (mine):**
  - **Part A:**
    - "Darkening along n over its 8-px sample points" is the Q2 cache's per-point depth (the 8-px samples) of the
      contour's darkening points.
    - "Normal change" compares the normal at the dark patch centre with the normal at its mirror across the contour
      point, since the cache stores no bright centre.
    - Closedness is the endpoint gap over the pixel count (0 for a loop), so lower means more closed.
  - **Contour scores:** to put the score into the relax rule and the merger, every step contour is scored from
    contour-level features (from its Q2 points), not from pairs.
    - **[flag, mine]** The model is trained on pair features (annotated patches) and applied to contour features, and
      t is the pair-level threshold. The realised false-positive rate on contours can differ from the nominal one; the
      share of contours above each t is reported.
  - **Part B:**
    - "Raise p_mat" sets p_mat = 1 on the hot contour's step nodes. The resolver runs last and is marked as not
      affecting regions, so the builder sees the earlier graph and regions v1 stay unchanged.
    - The contour rule uses the base's illumination node set for every arm, as in Phase 6.
  - **Part C:**
    - ℓ_s counts Γ pixels within 2 px of a relaxed node (8e's step coverage). A boundary's contour is the majority of
      its Γ pixels' nearest contours within 2 px.
    - T is signed: shadow-like contours (negative log-odds) make a merge more attractive, as the formula implies.
    - The configs pin the score cache by its SHA-256 (score_cache_sha256), so the config hash covers the scores used.

## 2026-11-28: Phase 8f (parallel): results, Parts A–C (branch prep-8f; nothing adopted; stopped after Part C)

- **Outputs** (edge_pipeline/outputs/phase8f/, not committed; SHA-256):
  - score/score.json `73b71a02…`, score/choice.json `9d9f9d5d…`, score/model_v1_gbt.json `d9760b87…`;
  - cscores/thresholds.json `bf43db4e…`;
  - evalB/evalB.json `0ffa6906…`;
  - evalC/evalC.json `4606738f…`, evalC/same_beta.json `b11d78a9…`;
  - bundles_B.json `ad44d3ff…`, bundles_C.json `35c36c1c…`.
  - Code at 754f2bc; the supplementary same-β command and the configs at 3274519.
- **Part A, score v2: not chosen.**
  - Trees, out-of-fold train AUC: v1 0.8416 (reproduces 8e exactly), v2 0.8489. The gain, +0.0072, is below the
    +0.01 bar, so **v1 is used**.
  - Val (the full model): v1 0.815 [0.743, 0.889], v2 0.803 [0.711, 0.902]. The 42: v1 0.818, v2 0.809. The 38: v1
    0.873, v2 0.908.
  - Logistic: v2 is higher out of fold (0.846 vs 0.829) but lower on val (0.751 vs 0.787).
  - Of the new features, only normal change carries weight (trees gain share 0.156, second after match). The shape and
    consistency features each have ≤ 0.036; occlusion coincidence 0.006.
  - v1 trees on val at the out-of-fold train thresholds: recall 0.092 / 0.251 / 0.462 at shadow FPR 0.012 / 0.035 /
    0.067 (nominal 1 / 5 / 10%).
- **Contour scores:** 24,945 contours over the 80 images. Thresholds (log-odds) 2.356 / 1.320 / 0.530.
  - Share of contours at or above t (1 / 5 / 10%): the 42 9.1 / 28.6 / 45.2%; the 38 11.0 / 29.3 / 45.9%.
  - Most step contours are not annotated shadows, so these shares are not false-positive rates. They do show the
    contour-level score sits high: at the 5% threshold, more than a quarter of all contours are switched.
- **Part B, the score in the relax rule** (weight level against illum_only; merged-band rule; weighted Δ [paired 95%
  CI]):
  - All gates hold: regions equal to v1 on 80 / 80 for each threshold, w ≥ the base w everywhere, no new relaxing
    pixels.
  - Illumination node pixels that stop relaxing: the 42 3.1 / 11.7 / 20.7% (of 782,346); the 38 3.4 / 10.9 / 19.3%
    (of 561,690).
  - **The 42** (base recall 0.944, confusion 0.478, confusion on lightness-like m 0.649):
    - 1%: recall −0.021 [−0.035, −0.008], confusion −0.027 [−0.041, −0.016], lightness-like m −0.026, chromatic m
      −0.028;
    - 5%: recall −0.057 [−0.092, −0.030], confusion −0.074 [−0.099, −0.051], lightness-like m −0.087, chromatic m
      −0.054;
    - 10%: recall −0.086 [−0.127, −0.052], confusion −0.115 [−0.151, −0.083], lightness-like m −0.143, chromatic m
      −0.072.
  - **The 38** (base 0.978, 0.412, 0.497):
    - 1%: recall −0.004 [−0.011, 0.000], confusion −0.015 [−0.026, −0.006], lightness-like m −0.012;
    - 5%: recall −0.031 [−0.078, −0.005], confusion −0.057 [−0.080, −0.035], lightness-like m −0.068;
    - 10%: recall −0.060 [−0.128, −0.018], confusion −0.112 [−0.156, −0.072], lightness-like m −0.134.
  - Continuous and unweighted rates move the same way. Under the contour rule, the recall changes are the same and the
    confusion drops are 0.6–0.8 times as large.
  - **Reading:** each threshold cuts confusion by 1.3× (the 42) to 4× (the 38, at 1%) the recall it costs. The drop
    falls mostly on lightness-like m, the score's target. Only the 1% setting on the 38 is almost free in recall.
  - Bundles: 3 × 80, gates pass (80 / 80 on round trip, env hash, base arrays identical, w ≥ base, recomputed w and
    regions equal).
- **Part C, the score as a soft merge cost** (weighted; false merges m + b / shadow-pair splits / regions per image):
  - The 8e hard rule rebuilt here reproduces its 8e region hashes on 80 / 80.
  - **The 42:** v1 0.366 / 0.357 / 180; cost-based merger β 4 0.431 / 0.228 / 226; 8e hard rule 0.327 / 0.384 / 194.
    Soft configs: false merges 0.423–0.459, shadow splits 0.162–0.208, 180–232 regions.
  - **The 38:** v1 0.298 / 0.265 / 150; β 4 0.420 / 0.136 / 204; 8e hard rule 0.291 / 0.282 / 162. Soft configs:
    false merges 0.436–0.475, shadow splits 0.099–0.125, 175–212 regions.
  - Against v1, every soft config has many more false merges (+0.06 to +0.18) and many fewer shadow splits (−0.14 to
    −0.20). Inherited splits almost vanish (0.03–0.04 vs 0.177 on the 42); direct splits stay near v1's.
  - **Supplementary (not registered): each soft config against the cost-based merger at its own β** (γ = 0; v3 β 2
    rebuilt for this; Δ = soft − v3):
    - The 42: shadow splits −0.020 to −0.035 (CIs exclude 0 except at γ 1, where they reach or cross it); false merges −0.009
      to +0.004, all CIs spanning 0; at γ 1, lightness-like m false merges −0.033 (β 2, [−0.065, −0.002]) and −0.032
      (β 4, [−0.065, 0.000]).
    - The 38: shadow splits −0.002 to −0.015; false merges +0.004 to +0.028, with CIs excluding 0 at β 4, γ 0.25 and
      0.5.
  - **Reading:** the soft term is a small refinement of the cost-based merger, not a different trade-off. It inherits
    that merger's +0.07 to +0.16 false merges against v1, and the score's own effect is a few points of shadow splits on
    the 42 and close to nothing on the 38.
  - Bundles: 6 × 80, gates pass (80 / 80 on round trip, env hash, non-region arrays identical to illum_only_regions_v1,
    recomputed region hashes equal).
- **Flags, mine:**
  - The model is trained on pairs and applied to contours. The contour scores run high (over a quarter of all contours
    above the 5% threshold), which makes Part B's thresholds act more loosely than their names.
  - Part C's same-β comparison was added after seeing the registered tables, because the registered comparators
    include no β 2 reference. It is descriptive only.

## 2026-11-28: Phase 8g (parallel): Part 0 bundles released; registration (before the first labelled computation)

- **Scope (owner-approved):** Part 0, coinciding-edge bundles for the GPU test; Part H, safe cleanup; Part 1, occlusion
  test; Part 2, edge-level thresholds for the score; Part 3, diffuse edges; Part 4, reflections. CPU only, branch
  prep-8g from prep-8f HEAD (fe63286). A GPU session (Phase 7f) runs in the main training worktree: not touched, its
  outputs not read. Nothing adopted. Stop after Part 4.
- **Code:** 00d1d0a. 140 edge_pipeline tests pass, 2 new: the resolver lifts only shadow-like suppressed nodes and
  changes no label, the policy lift relaxes exactly those, a wrong cache is refused; lift_subtraction is hashed only
  when set (every earlier config hash unchanged).
- **Part 0 bundles (label-free; released before this entry because the GPU test waits on them):**
  illum_only_b_v1, config hash `a2289855…`, 80 bundles in outputs/phase8g/bundles/illum_only_b_v1/, READY written.
  - Gate: 80 / 80 on round trip, env hash, region arrays + group ids + isd + w_geom_term + graph p_mat / p_illum
    identical to illum_only_regions_v1, w ≤ base, no lift outside the suppressed set, and recomputed content / w /
    region hashes equal. w changes on 77 images.
  - bundles0.json `f15e93f9…` (per-image content hashes; sorted manifest `54a2e251…`).
  - Suppressed step nodes adjudicated b: the 42 25.6% (71,983 of 281,204); the 38 17.9% (36,839 of 206,323).
- **Label-free work before this entry:** 2 smoke images (the relaxing node set grows by exactly the adjudicated
  nodes); the Part H inventory below.
- **Definitions, rules, thresholds:** METRICS.md "Phase 8g (parallel)".
- **Choices (mine):**
  - **Part 0:**
    - "Score below 0.5" is the trees model's probability, i.e. log-odds < 0, read from the 8f contour-score cache. Its
      model file is identical to the 8e trees model (folds, fold models, full model, thresholds).
    - "The subtraction is lifted for them" is a policy field, lift_subtraction, naming the resolver whose examined
      nodes are exempt. The b nodes are recorded as adjudicated for p_illum, with no label changed, so p_mat (material
      evidence) is intact. The resolver is marked as not affecting regions, so regions v1 and the boundary band the
      loss excludes are unchanged.
    - The harness recomputes the relaxing node set with the same lift, so weight-level evaluation of these bundles
      works.
  - **Part H:** "S1 caches of the revised 8d variants" = phase8d_rev/s1_tg0.05 and s1_tg0.1. The ρ cache
    phase8d_rev/rho is kept (the score uses it). v1's S1 caches live in the main checkout (outputs/regions) and are
    not touched.
  - **Part 1:** coverage is judged at the crossing pixels, within 2 px of a p_mat ≥ 0.5 node. **[flag, mine]** The
    "adds coverage" bar (≥ 10% of the m + b crossing weight uncovered) is my threshold.
  - **Part 2:** the edge population is every step contour ≥ 16 px. The density-ratio weights come from a logistic
    classifier on the contour features (pair edges vs all edges), clipped at the 99th percentile.
  - **Part 3:** "log I along n" uses the image's median ISD, as the sun fit did. The fit is per region at network
    resolution.
  - **Part 4:** the additive-vs-multiplicative test uses the crossing contour's Q2 points, split by the v1 region of
    their dark centre. Grazing angle uses |n · r̂|, so it does not depend on the normals' sign convention.

## 2026-11-28: Phase 8g (parallel): Part H, regeneration record of the sets deleted (written before deletion)

Each set can be regenerated from the commit and configs below. Its per-image content hashes stay in the kept
manifest (SHA-256 checked against this file by tools/phase8g.py cleanup before anything is removed).

| set (edge_pipeline/outputs/…) | size | manifest (kept) | generating commit | configs |
|---|---|---|---|---|
| phase8d_rev/bundles (33 sets) | 21.1 GB | phase8d_rev/bundles.json `b354d8b6…` | 631c393 | configs/phase8d (33) |
| phase8d_rev/s1_tg0.05 (S1 cache, τ_g 0.05) | 0.47 GB | tree SHA-256 `8874c4091040cd0a52a3549d9bd89cebe7ba06bfd8c9275afe7c6f9754cb6319` (322 files) | 631c393 | its s1_jobs.json (marker area 16, τ_g 0.05) |
| phase8d_rev/s1_tg0.1 (S1 cache, τ_g 0.1) | 0.47 GB | tree SHA-256 `25202af9c455ddebf392ca9a39a3a860313bb08d6f2e5d5274cfcb7674fe4a2c` (322 files) | 631c393 | its s1_jobs.json (marker area 16, τ_g 0.1) |
| phase8b/s1 (S1 cache, marker area 4) | 0.47 GB | tree SHA-256 `174f03b85e57345f01b74ce847b95186cbbbd4a28b79c1fbfc07e1a14cd97875` (322 files); s1a4.json `6adc35bb…` | 4b6cd0f | its s1_jobs.json (marker area 4) |
| phase8e/bundles/A (depth keep-split, 18 sets) | 11.4 GB | phase8e/bundles_A.json `2585b1ca…` | ac81462 | configs/phase8e/A (18; committed a0b6cd8) |
| phase8a/bundles (v2 t45_L8, 3 sets) | 1.9 GB | phase8a/bundles.json `5a84978d…` | c97aaa7 | configs/phase8a (t45_L8) |
| phase8b/bundles v3 β 0.5, 1, 2, 8 (12 sets) | 7.4 GB | phase8b/bundles.json `1152a282…` | 53aa5b1 | configs/phase8b |

- The tree SHA-256 is over the sorted "relative path:file SHA-256" lines.
- Kept: v3 β 4 (3 sets), phase8e/bundles/C, all of phase8f/bundles, phase8g/bundles/illum_only_b_v1, the ρ cache
  phase8d_rev/rho, every result file. outputs/regions (v1 S1 caches) and outputs/bundles (v1 bundles) are symlinks
  into the main checkout and are not touched.

## 2026-11-29: Phase 8g (parallel): results, Parts 0, H, 1–4 (branch prep-8g; nothing adopted; stopped after Part 4)

- **Outputs** (edge_pipeline/outputs/phase8g/, not committed; SHA-256): bundles0.json `f15e93f9…`, report0.json
  `d85731b7…`, cleanup.json `007cd29e…`, part1.json `2358dd84…`, part2.json `730fad9d…`, part3.json `19d414a8…`,
  part4.json `3476736f…`; per-image records in records/ (12 MB). Code at 00d1d0a (Part 0), 31f6faa (report0,
  cleanup), c8b24f3 (Parts 1–4).
- **Part 0, coinciding edges relax** (illum_only_b_v1 vs illum_only_regions_v1; merged-band rule; weighted Δ [paired
  95% CI]). The bundles were released before the labelled report (READY; gate in the registration entry).
  - Suppressed step nodes adjudicated b: the 42 25.6%, the 38 17.9%. Relaxing node pixels +9.2% (the 42) and +6.6%
    (the 38).
  - **b pairs relaxed:** already high before. The 42 0.882 → 0.909 (+0.027 [+0.005, +0.063]); the 38 0.971 → 0.981
    (+0.011 [0.000, +0.030]).
  - **Confusion on m:** the 42 0.478 → 0.555 (+0.077 [+0.048, +0.117]); lightness-like m +0.057, chromatic m +0.106.
    The 38 0.412 → 0.509 (+0.097 [+0.054, +0.143]); lightness-like +0.115, chromatic +0.057. Under the contour rule
    the rises are +0.029 (the 42) and +0.032 (the 38).
  - **Shadow recall:** the 42 0.955 → 0.977 (+0.021 [+0.005, +0.043]); the 38 0.980 → 0.981 (+0.001).
  - **Reading:** lifting the subtraction on shadow-like contours relaxes some missed shadows and a few b pairs, but it
    also relaxes far more material weight. On the merged-band rule, confusion rises 3.5× (the 42) to ~30× (the 38) the
    gain in b + shadow recall.
- **Part H:** 18 directories deleted, 43.3 GB freed (55.1 → 11.8 GB in outputs/phase8a, 8b, 8d_rev, 8e, 8f, 8g; disk
  264 → 224 GB used). Every manifest checked against this file first; afterwards one image of each of three kept sets (8e
  hard rule, v3 β 4, illum_only_b_v1) read back through bundle_reader, and READY is still present.
- **Part 1, occlusion test: FAIL** (the registered rule needs both sets).
  - Crossing pairs: the 42 200 (weight 156.5), the 38 117 (132.1).
  - Type mix by weight: the 42, lightness-like m 0.189, chromatic m 0.352, b 0.212, shadow 0.246; the 38, 0.624, 0.313,
    0.037, 0.027. No other pair type exists in the v1.1 pairs.
  - m + b share of the crossing weight: the 42 0.754 [0.610, 0.885] (fails 90%); the 38 0.973 [0.940, 1.000] (passes).
  - Already covered by detected material evidence: m + b crossings 0.754 (the 42) and 0.557 (the 38), so occlusion
    does add coverage (25% and 44% uncovered).
  - Shadow pairs that cross an occlusion edge: 1.5% of shadow weight (the 42) and 0.3% (the 38). Material pairs: 6.2%
    and 23.4%.
  - **Reading:** occlusion edges are mostly material, but on the 42 a quarter of the crossing weight is shadows,
    consistent with cast shadows that start at depth edges.
- **Part 2, edge-level thresholds.**
  - Classifier (pair edges vs all edges, train) AUC 0.873. Train shadow pairs with a crossing edge: 2,050 of 2,275.
    Effective sample size of the weights 497 (clip 30.4).
  - Thresholds (log-odds) at 1 / 5 / 10% edge-level shadow FPR: 3.540 / 2.613 / 1.864. The same edge scores
    unweighted: 2.931 / 1.444 / 0.548. The 8e pair-level ones: 2.356 / 1.320 / 0.530.
  - Edges flagged at the new thresholds: the 42 1.7 / 6.4 / 17.5%; the 38 1.7 / 7.9 / 18.3%. Unweighted: 3.9–4.7 /
    26–27 / 45–46%.
  - **Val check:** the weighted shadow FPR at the train thresholds is 3.0 / 8.6 / 16.3%, two to three times the
    nominal rates. The reweighting is optimistic out of sample.
  - **Reading:** weighting the shadow pairs toward the edge population raises the thresholds a lot, because the
    shadow pairs whose edges resemble the typical (unannotated) edge score higher than the rest. The flagged share
    falls from about a quarter of all edges to 6–8% at 5%. Even so, by the val check the realised false-positive rate
    is above the nominal one.
- **Part 3, diffuse edges.**
  - No step response within 3 px: shadow pairs 2.5% of weight in both sets (count 5.7% and 7.2%); material pairs 21%
    (count ~40%).
  - Relaxed: no-step shadow pairs 0.306 (the 42) and 0.482 (the 38), vs 0.972 and 0.993 with a step. No-step
    material pairs 0.164 / 0.163, vs 0.643 / 0.539 with a step.
  - Shading fit: R² median 0.370 (the 42; 4,933 regions) and 0.330 (the 38; 4,078); quartiles 0.20–0.58 and
    0.18–0.52; area-weighted median 0.27 / 0.24.
  - No-step shadow pairs inside one region with a prediction: 77 (the 42) and 45 (the 38). Correlation of predicted
    with observed darkening: Pearson −0.076 [−0.502, 0.400] and 0.304 [−0.013, 0.537]; Spearman −0.164 and 0.322. Both
    CIs include 0.
  - **Reading:** diffuse shadow edges are rare by weight. Normal-based shading explains about a third of the
    within-region variance, but it does not predict the darkening at no-step shadow pairs.
- **Part 4, reflections** (the 42 only: the 38 has no glossy image and no metal/glass mark).
  - Glossy images (17 of 42) hold 45.4% of the confusion weight (50.6% of the m weight), and **77.5% of the
    missed-shadow weight** (52.9% of the shadow weight). Missed-shadow rate: glossy 0.065 [0.029, 0.103] vs
    non-glossy 0.021 [0.012, 0.031].
  - Metal/glass pairs (145 m, 22 shadow): 13.9% of the confusion weight (10.7% of the m weight), 5.8% of the
    missed-shadow weight (1.1% of the shadow weight).
  - Separation of metal/glass m pairs (118) from other m pairs (950) within the glossy images, AUC [95% CI]: neutral
    0.404 [0.319, 0.515]; bright vs anchor 0.406 [0.254, 0.665]; grazing 0.408 [0.254, 0.582]; additive vs
    multiplicative 0.374 [0.164, 0.548] (coverage 39% / 18%). Every CI includes 0.5.
  - **Reading:** the glossy images' problem is mainly missed shadows, not confusion. None of the four reflection cues
    separates metal/glass pairs reliably.
- **Flags, mine:**
  - Part 0's confusion rise is large; the GPU test will show whether relaxing these nodes is worth it at the loss level.
  - Part 2's reweighting assumes the score distribution of shadow edges given their features is the same for annotated
    and unannotated edges. The val check shows it under-states the FPR.
  - Part 3's reference correlation over all shadow pairs inside one region was not registered; it is descriptive only.
  - Part 4's metal/glass marks cover only the 42 (the glossy strata and the dev precision review).

## 2026-11-29: Phase 8h (parallel): rulings on Phase 8g (owner-approved; recorded before anything runs)

- **Scope:** CPU-only diagnostics. What the relaxed material edges are (Part 4), geometry as a complement to the
  detectors (Part 5), why shadows are missed in glossy images (Part 3), what no-step shadow pairs look like (Part 2),
  shadow pairs crossing occlusion edges (Part 1). Order 4, 5, 3, 2, 1; stop after Part 1.
  - Branch prep-8h from prep-8g HEAD (8cf9bf1). The GPU session (Phase 7f), if still running, is not touched and its
    outputs are not read.
  - Diagnostics only: nothing adopted, no bundles written. The working configuration is illum_only with regions v1
    (the illum_only_regions_v1 bundles).
- **Ruling 1:** the coinciding-edge (b) policy is pending the GPU test; its weight-level trade looks unfavourable.
- **Ruling 2:** the occlusion rule failed as registered. The occlusion variant stays as one loss-level test.
- **Ruling 3:** score thresholds will be chosen by their validated false-positive rate, not the nominal one.
- **Ruling 4:** dropped: the normal-based shading prior, and reflection detection from cheap cues.
- **Ruling 5:** missed shadows in glossy images get diagnosed (Part 3).

## 2026-11-29: Phase 8h (parallel): registration (before the first labelled computation)

- **Rules:** METRICS.md "Phase 8h (parallel)". Code: tools/phase8h.py, plus tools/phase8h_step.py, which runs in the step
  detector's environment (edges/.venv: scikit-image is not in the metrics env) with the same CPU and thread caps.
- **Label-free / smoke work before this entry:** 2 images, to check the records build (one read of their pairs; no
  tables computed).
- **Choices (mine):**
  - **Relaxed m pair** = counted in the pass/fail confusion (merged band, long map), the metric that reports it;
    **missed shadow** = the pass/fail recall miss.
  - **Part 4:**
    - The relaxing node "nearest its crossing" is the one nearest the edge point. The material boundary's
      orientation at the crossing is the normal to the pair's segment, since pairs are drawn across the edge.
    - Class order B, A/D, C, E. A requires no final material within 6 px, and D material at 2–6 px. A relaxing node
      with final material within 2 px is suppressed, so "no material within r_sub" holds for every relaxing node
      not in B.
    - "3–5 px away" is read as 2 < d\* ≤ 5, so no distance falls between A/D and C.
  - **Score threshold (ruling 3):** the validated 5% threshold is the weighted 95th percentile of the val shadow pairs'
    edge scores, under Phase 8g's reweighting. It is chosen on val by construction.
  - **Part 5:** the fold and Laplacian channels are each channel's own weight below 0.5 (the geometry exporter's
    attribution cut). "Material evidence near the crossing" uses the registered 3 px radius.
  - **Part 3:** "piece drop" as a reason for no release is read as a material piece that kept ≥ 10 px after its
    candidates were released.
  - **Part 2:** the step response is the detector's two-sided step test without its Canny stage, at σ 8, 16, 32; σ 32
    is beyond the detector's own scales (2–16). Concavity is relative to each image's own 90th percentile.

## 2026-11-29: Phase 8h (parallel): results, Parts 4, 5, 3, 2, 1 (branch prep-8h; diagnostics only; stopped after Part 1)

- **Outputs** (edge_pipeline/outputs/phase8h/, not committed; SHA-256): part4.json `2c105d88…`, part5.json `8918c279…`,
  part3.json `89bce1fd…`, part2.json `4cd52eff…`, part1.json `bb7e0470…`, part1_contact_sheet.png `f4ae45d3…`,
  step_out.json `8df71abf…`; per-image records in records/ (2.7 MB). Code at f14fc4f, plus 26079ba (an empty-group
  guard in the share helper, needed because the 38 has no glossy image).
- **Part 4, what the relaxed material edges are** (weight shares of the relaxed m pairs; illum_only_regions_v1):
  - Relaxed m pairs: the 42 718 of 1,985; the 38 206 of 622.
  - **The 42:** A, misclassified own edge, 0.53; B, release 0.01; C, collateral 0.35; D, offset 0.07; E, other 0.03.
  - **The 38:** A 0.47, B 0.02, C 0.40, D 0.08, E 0.03.
  - By m class: lightness-like pairs are mostly A (0.63 on the 42, 0.54 on the 38; C 0.28 / 0.33). Chromatic pairs are
    mostly C (0.72 / 0.73; A 0.07 / 0.12).
  - Glossy vs non-glossy (the 42): A 0.49 vs 0.56, C 0.36 vs 0.34; no real difference.
  - C splits about evenly between a crossing contour (> 30°) and a parallel one 2–5 px away (the 42: 106 vs 125 by
    weight).
  - **Class A and the score:** the validated 5% threshold is 3.296 (log-odds; 482 val shadow pairs). The train 5%
    threshold recomputed here equals Phase 8g's 2.613. Median A score: −0.39 (the 42) and −0.31 (the 38). At the
    threshold, 2 of 339 A pairs (the 42) and 0 of 86 (the 38) are flagged.
  - **Reading:** half of the relaxed material weight is a material edge that the step detector fires on and the
    material detector misses entirely (no evidence within 6 px). Another third is collateral relaxation from a nearby
    or crossing step contour. Releases contribute almost nothing. The score cannot separate the A edges from shadows
    at a validated false-positive rate.
- **Part 5, geometry as a complement** (coincidence within 3 px of the edge point; weights):
  - **Material pairs with no material evidence near the crossing that a channel coincides with:** occlusion 0.017
    (the 42) / 0.203 (the 38); fold 0.245 / 0.222; Laplacian 0.409 / 0.569.
  - **As material evidence** (undetected m weight added vs shadow weight marked as material):
    - occlusion: the 42 10.8 vs 24.8; the 38 44.3 vs 3.5;
    - fold: 157.6 vs 184.9; 48.5 vs 44.5;
    - Laplacian: 263.1 vs 549.6; 124.2 vs 119.2.
    - Nearly all of the marked shadow weight is relaxed now and would be lost.
  - **As an illumination candidate** (missed shadow weight added vs m weight newly relaxed):
    - occlusion: 0.5 vs 58.8; 0 vs 41.3;
    - fold: 5.5 vs 96.8; 3.2 vs 57.4;
    - Laplacian: 46.5 vs 230.1; 3.7 vs 188.6.
  - Relaxed class-A pairs coinciding: occlusion 0.02 / 0.26, fold 0.29 / 0.27, Laplacian 0.46 / 0.67.
  - **Reading:** no channel is a clean complement. As material evidence, only occlusion on the 38 adds clearly more
    material than shadow. Fold is about even on the 38 and worse on the 42. The Laplacian channel coincides with much
    of everything, shadows included. As an illumination candidate, every channel relaxes 5× (Laplacian, the 42) to over 100×
    (occlusion) more material weight than the missed shadow weight it would recover.
- **Part 3, why shadows are missed** (missed shadow pairs, weights):
  - The 42: 129 pairs (weight 111.6); missed-shadow rate glossy 0.065, non-glossy 0.021. The 38: 47 (24.7), no glossy
    image.
  - **Classes:** every missed shadow is either without a step response or switched off by material evidence; no pair
    is partly relaxed or other.
    - The 42 glossy: switched off 0.68, no step 0.32. The 42 non-glossy: no step 0.60, switched off 0.40.
    - The 38: no step 0.64, switched off 0.36.
  - **Switched off, why the material stayed:** every suppressing pixel was an H35-SB candidate. This holds by
    construction: candidates are the H29 pixels within 2 px of a step pixel, which is exactly what suppresses.
    The release failed because of the surface fit (no positive offset S, or undefined) or D(S) ≥ 2, never the cosine
    test:
    - the 42: 0.52 surface fit, 0.48 D(S) ≥ 2 (glossy 0.50 / 0.50);
    - the 38: 0.82 surface fit, 0.18 D(S) ≥ 2.
  - **Reading:** glossy images miss shadows mainly because material evidence sits on the shadow edge and H35-SB cannot
    fit a shadow-explaining offset there. Non-glossy misses are mostly edges without a step response.
- **Part 2, what no-step shadow pairs look like:**
  - The 42: 108 pairs (weight 61.9). The 38: 68 (30.6).
  - **Registered classes:** wide penumbra 0.92 (the 42) and 0.96 (the 38); shallow, offset, concavity and other share
    the rest (≤ 0.04 each).
  - They are strong shadows, not shallow ones: median darkening −1.77 / −1.84.
  - **[flag, mine; post-hoc, descriptive]:** the "wide penumbra" class is inflated by the classes' order. Its test
    passes at σ 8 too for most pairs (median σ 8 response 0.63 and 0.82, above ln 1.4). It also reaches a step that
    sits a few pixels away:
    - 79% (the 42) and 84% (the 38) of the no-step weight has a step pixel 3–8 px from the labelled edge point;
    - only 18% (the 42) and 9% (the 38) respond at σ 16 / 32 but not at σ 8, the signature of a genuinely wide
      penumbra.
    - Most no-step shadow pairs are therefore offset: the detector found the shadow edge, 3–8 px from where it was
      labelled.
- **Part 1, shadow pairs crossing occlusion edges:**
  - The 42: 29 pairs (weight 38.5), 20 at the edge (≤ 3 px), 9 elsewhere on the segment. The 38: 3 pairs, all at the
    edge.
  - 31 of the 32 are relaxed now.
  - 9 of the 20 at-edge pairs on the 42 come from one image (taiwei_cui_084).
  - Contact sheet: outputs/phase8h/part1_contact_sheet.png.
  - From the crops (my reading, not scored): most at-edge cases are shadows cast along an object's lip or contact line
    (a ledge over a pool, a post's base), where the depth edge and the shadow boundary coincide.
- **Flags, mine:**
  - Part 3's "was it a candidate" split is uninformative by construction (see above).
  - Part 2's class order makes "wide penumbra" absorb offset pairs. The post-hoc breakdown above is descriptive.
  - Part 4's material-boundary orientation is the normal to the pair segment. For pairs drawn obliquely across the
    edge, θ is overstated, which moves pairs from A/D to C.

## 2026-11-29: Phase 8i (parallel): scope and registration (before the first labelled computation)

- **Scope (owner-approved):** Part A, cheap structural levers (weight level, then bundles); Part B, built-but-unused
  cues on the hard material edges; Part C, typed geometric evidence; Part D, a class-agnostic segmentation model.
  Order A, B, C, D; stop after D (or after C if D cannot run). Nothing adopted.
  - Branch prep-8i from prep-8h HEAD (0b9eb54). CPU only. Part D may use the GPU only while no Phase 7f process runs.
    At the start a Phase 7f run (phase7f_runs.py, stage 1) held the GPU. Its worktree and outputs are not touched.
- **Definitions, grids, rules and thresholds:** METRICS.md "Phase 8i (parallel)".
- **Code (Part A):** policy field min_relax_len (A2; hashed only when set; one shared function now computes the
  evidence ramp for the policy and the harness), resolver h35sb_glossy (A4), tools/phase8i.py. 141 tests pass, 1 new.
- **Label-free work before this entry:** the A4 cache.
  - With the frozen radius and tolerance, the re-run reproduces the exported release and final material bit for bit
    on all 17 glossy images.
  - The loosened settings remove 4,056 / 4,749 / 5,791 / 6,489 more material pixels (radius 6 / 6 / 8 / 8, τ 2.5 / 3 /
    2.5 / 3; h35g.json).
- **Choices (mine):**
  - **A1:** "fades out by 5 px" is the kernel's cut-off r0 + 3σ, so σ = (cut-off − r0)/3.
  - **A2:** "step contours" are the graph's step contours (8-connected step.raw components), measured in pixels.
  - **A4:**
    - "The window used to estimate the offset" is the half-disk statistics radius. "The offset-fit tolerance" is τ.
      The grid is {6, 8} px × τ {2.5, 3}.
    - The loosened release is added to the frozen one (union), so it only ever releases more.
    - It acts on the weight only. Regions stay those of the frozen release, so every Part A bundle keeps regions v1.
  - **Selection rule:** confusion and recall are the combined metric's weighted pass/fail rates on the merged band,
    pooled per set. "Largest drop" is summed over the two sets. A lever whose best does not improve keeps its
    current value and gets no bundle.
  - **Part B:**
    - "Validated" thresholds come from the val shadow pairs, at pair level.
    - The softness, normal-change and θ directions are fixed on train.
  - **Part C:**
    - Segments are cut by connected component and a 16 × 16 network-pixel grid.
    - The fold tolerance is 0.3 log units.
    - Untypable segments (no ρ, or no fit) count as material.
  - **Part D:** the model runs in a separate environment in the worktree, so no environment the GPU session uses is
    modified.

## 2026-11-29: Phase 8i (parallel): results, Parts A–D (branch prep-8i; nothing adopted; stopped after Part D)

- **Outputs** (edge_pipeline/outputs/phase8i/, not committed; SHA-256): h35g.json `c5fddde0…`, gridA.json `ebbf5bef…`,
  evalA.json `30262da8…`, bundlesA.json `decf96a0…`, partB.json `cc338ed2…`, partC.json `31062c80…`, partD.json
  `88eddec8…`. Masks: sam/masks/ (104 MB with the inputs). Code: cac92b8 (A), c5f226b (tie-break), then the Part B / C /
  D commits up to 37a68f0.
- **Part A, structural levers** (weighted Δ vs illum_only_regions_v1, merged band [paired 95% CI]):
  - **Selected: a narrower relaxation band, full relax to 2 px with cut-off 4 px.** It is the only lever value that
    passes the rule, and it is also the best combination: every combination adding another lever loses more than
    0.01 recall.
    - The 42: recall −0.0068 [−0.0102, −0.0039], confusion −0.045 [−0.060, −0.031]; contour rule −0.019.
    - The 38: recall −0.0035 [−0.0072, −0.0010], confusion −0.043 [−0.064, −0.026].
    - The confusion drop is mostly collateral: relaxed collateral weight 231.8 → 178.0 (the 42) and 86.4 → 66.7 (the
      38). Hard material edges barely move (350.4 → 348.6).
    - Glossy missed-shadow weight rises 86.5 → 98.2.
    - [mine] Cut-offs 1–5, 2–3 and 2–4 give identical pass/fail cells: at integer pixel distances they relax the
      same pixels (d ≤ √5). The tie went to 2–4, the closest to the current setting, as registered. The combination
      search first broke it by iteration order (1–5); I fixed that to the registered grid-distance tie-break and
      re-ran before evaluating (c5f226b).
  - **Not selected** (recall falls > 0.01 on a set; 42 recall / confusion Δ):
    - relax only long contours: L 8 −0.015 / −0.040; L 16 −0.034 / −0.064; L 32 −0.075 / −0.109;
    - switch-off radius: 3 px −0.017 / −0.058; 4 px −0.034 / −0.090; 6 px −0.076 / −0.137.
    - All of them trade 2–4 confusion points per recall point, against 6.6 for the narrower band. All cut
      collateral the most.
  - **Glossy-only release loosening:** it recovers glossy missed shadows (86.5 → 84.6 / 81.1 / 75.9 / 75.9 weight
    for radius 6 / 6 / 8 / 8, τ 2.5 / 3 / 2.5 / 3). It adds a little confusion (+0.003 to +0.004 on the 42; no glossy
    image in the 38), so the rule does not select it.
  - **Bundles:** illum_only_regions_v1_band2-4 (config hash `02aacf89…`), 80 / 80 on every gate.
- **Part B, cues on the hard material edges** (339 on the 42, 86 on the 38; pair level; thresholds at val shadow
  FPR):
  - **AUC, the 42 / the 38:**
    - combined score 0.724 / 0.806;
    - depth match 0.729 / 0.676; margin 0.569 / 0.643;
    - θ 0.689 / 0.825; normal change 0.655 / 0.791;
    - softness r42 0.585 / 0.796;
    - X-junction covers 1–2% only, since hard edges by definition have no material nearby.
  - **Recall at 5%, the 42:** combined 52.0 of 350.4 weight; margin 49.9; match 43.6; θ 19.4. Normal change and peak
    catch nothing at 1% or 5%: their overlap is in the tails.
  - **The single cues together catch 82 hard edges (60.2) that the combined score misses** on the 42; 19 (22.7) on the
    38. But "any single cue at 5%" flags 22.5% of the val shadow pairs (descriptive), so the extra catches are not
    at a 5% rate.
- **Part C, typed geometric evidence:**
  - **Occlusion:** the contact-shadow rule rarely fires (446 of 8,256 segments on the 42). Shadow pairs at occlusion
    edges are typed shadow in 2 of 18 (the 42) and 0 of 3 (the 38). As material evidence the trade is unchanged:
    the 42 adds 10.5 material weight against 21.9 shadow weight marked (untyped 10.8 / 24.8); the 38 adds 41.7 against
    3.5.
  - **Fold:** typing is near chance, correct on 0.60 / 0.57 of shadow-pair weight and 0.47 / 0.43 of m weight. As
    material evidence, the typed fold halves both sides (the 42: 86.1 added vs 90.7 marked; untyped 157.6 / 184.9).
    As an illumination candidate it recovers 4.1 missed-shadow weight for 68.7 m weight newly relaxed.
  - On hard material edges: occlusion typing is right on 1.00 / 0.90; fold on 0.53 / 0.56.
  - [mine] The 8g per-region shading fits are poorly conditioned (coefficients in the thousands). 355 of 5,920 fold
    segments (the 42) get a |prediction| > 2 log units. That limits the fold test but does not explain the result.
- **Part D, segmentation model** (SAM 2.1 hiera-small; CPU, because the Phase 7f run held the GPU throughout):
  - **Model:** facebook/sam2.1-hiera-small @ ee5bba1d82bb, Apache-2.0, model.safetensors SHA-256
    `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60` (all file hashes in segmodel/model_record.json).
  - **Environment:** segmodel/.venv (excluded from git), uv. Requested torch 2.14.1, torchvision 0.29.1, transformers
    5.5.4, numpy, scipy, pillow; their dependencies are in segmodel/packages.txt (SHA-256 `799d28f5…`).
  - **Run:** 80 images, median 25 s each, median 44 masks per image, median 23.5% of pixels in no mask.
  - **Boundary share** of the crossing contour, hard edges vs shadows: AUC 0.724 [0.644, 0.781] (the 42) and 0.718
    [0.636, 0.801] (the 38). Recall at val shadow FPR 5%: 93.3 of 350.4 weight (the 42), 29.6 of 102.7 (the 38). On the
    42 that is 1.8 times the combined score's 52.0. At 1% it catches nothing.
  - **Ends in different masks (weighted):** shadow pairs 0.234 (the 42) / 0.457 (the 38); chromatic m 0.658 / 0.905;
    lightness-like m 0.745 / 0.808; b 0.427 / 0.626; hard edges 0.771 / 0.736. The model does split a quarter to almost
    half of the shadows into their own masks.
  - **Score refit with the three segmentation features** (lightness-like m vs shadows):
    - trees: train out-of-fold AUC 0.842 → 0.872, val 0.815 → 0.871 [0.810, 0.933]; val recall at 1 / 5 / 10% 0.083
      / 0.360 / 0.578 → 0.238 / 0.535 / 0.670;
    - logistic: 0.829 → 0.859 (train), 0.787 → 0.856 (val).
    - The boundary share ranks third in the trees' importances.
- **Choices and flags (mine):**
  - Part D images were tone-mapped to 8 bits for the model: the 99.5th percentile of the per-pixel channel maximum
    maps to 1, then gamma 1/2.2. SAM's small-region clean-up is replaced by dropping masks under 100 px (no hole
    filling). The checkpoint is published as the video variant and loads into the image model with all 357 weights
    (a library warning).
  - The pair-level segmentation flag (ends in different masks) uses the annotated patch centres, as the other pair
    features do. A deployed rule would use the contour-level features only.
  - Part B's union-of-cues result is descriptive: its false-positive rate is not controlled.

## 2026-11-29: Phase 8j (parallel): rulings on Phase 8i (owner-approved; recorded before anything runs)

- **Scope:** CPU only. A deployable segmentation score, bundle variants on the adaptive band, and the cost of region
  clipping for the new loss.
  - Branch prep-8j from prep-8i HEAD (36d545d). The GPU session (Phase 7g) runs in the main training worktree. That
    worktree is not touched, except to read 7g's adaptive-band bundles, read-only, for the Part 3 check.
  - Nothing the GPU session reads is modified or deleted: the Phase 8f bundles (especially the 10% score relax-rule
    ones), the illum_only bundles, regions v1.
  - Nothing adopted.
- **Ruling 1:** the narrower relaxation band passed. As a base it is superseded by 7g's adaptive band, which keeps the
  narrow band at sharp edges.
- **Ruling 2:** the structural levers rejected by the 0.01-recall rule are re-tested at loss level, under the new
  loss.
- **Ruling 3:** geometry as typed evidence is closed. The occlusion variant remains as one bundle variant.
- **Ruling 4:** the segmentation model becomes an evidence source for the score, with edge-level features only. Its
  masks are never used as regions, because it splits shadows into their own masks.

## 2026-11-29: Phase 8j (parallel): registration (before the first labelled computation)

- **Prompt:** the first copy arrived truncated (Part 2 cut off; Part 4, the order and the stop point missing). Only
  the rulings were recorded until the owner re-sent it in full. Order 3, 5, 1, 2, 4; stop after Part 4.
- **Definitions, rules, grids:** METRICS.md "Phase 8j (parallel)".
- **Code:**
  - policy fields band / band_cache_sha256 (the adaptive band) and extra_material (B3), each hashed only when set;
  - aux_inputs.py: one loader of the per-image inputs, used by the pipeline and the harness;
  - tools/phase8j.py.
  - 143 tests pass, 2 new. Every earlier config hash is unchanged.
- **Part 3, the pinned definition** (owner, mid-session; registered verbatim in METRICS.md; it replaces my first
  reading, which was built label-free and never evaluated):
  - **Items 5 and 6 conflicted.** The kernel exp(−(d − r)²/2) failed the gate on all 80 images (2.06 M pixels change
    pass/fail; max |Δw| 0.28). σ = 2/3 passes it bit for bit on all 80, on both the dilation and the EDT paths
    (gate6.json). I flagged this; the owner then amended item 5 to σ = 2/3. Nothing was built with σ = 1.
  - **The owner amended item 1:** s(16) uses export_fields' own call, pixel_s on smooth(L, 16), recomputed from the
    images. The GPU session's METRICS.md (read-only, that one entry) records no s(16) call yet. Its Phase 7g entry
    predates the pin and still describes ρ = 1.5σ\* from step.scale. So the call follows export_fields' own line
    verbatim. The bit-for-bit check against 7g's bundles will show any mismatch.
  - A first cache built s(16) with the step detector's two-sided test, before that amendment. It was discarded unused.
  - **Band cache:** band.json, manifest SHA-256 `dbd4bb82…`.
    - The recomputed s(2), s(4), s(8) equal the export bit for bit on all 80. s(16) is available at 92.9% of nodes on
      average.
    - σ\*_node over the step pixels: 2 → 742,635; 4 → 300,792; 8 → 340,105; 16 → 439,282. 8,749 nodes have no
      available scale.
  - On two smoke images (first cache) the relaxed share (w < 0.5) went from 0.05 to 0.18 and from 0.22 to 0.42 (fixed
    band → adaptive).
  - 7g's adaptive-band bundles do not exist yet, so the bit-for-bit check is pending.
- **Choices (mine):**
  - **Part 3:**
    - The contour is the graph's step contour.
    - A scale is unavailable where one of its ±2σ sample points falls outside the image. A contour with no σ\*_node
      gets 2.
  - **Part 5:**
    - "Just outside the relaxation band" = r + 3. "Different regions" includes a start outside the image or in
      region 0.
    - Truncation stops at any w < 1 (any band, own included).
  - **Part 1:** "whether the contour's two sides fall in different masks" is measured as the share of the contour's
    Q2 sample points whose two sides do (a contour-level number, not a single flag).
  - **Part 2:** the log tone map's black and white points pool all channels.
  - **Part 4:**
    - **[flag, mine]** B3 adds the occlusion mask to the material evidence of the subtraction, not as graph nodes.
      The graph requires every node to come from the step or material detector. Adding a third source changes the
      graph schema the shared bundle reader validates. The effect on w is the same as nodes with p_mat = 1 at those
      pixels, but provenance is recorded in the config, not per node.
    - Regions stay v1 in all six variants (weight-level changes only).
    - B6 takes radius 8, τ 2.5. τ 3 recovered the same glossy weight (75.9), so the smaller loosening is taken.

## 2026-11-29: Phase 8j (parallel): owner addendum: Part 3 stopped, Part 4 on hold

- **Addendum (owner-approved):**
  - In Phase 7g the adaptive band is being replaced: the band will be sized to each contour's measured penumbra width
    (cut-off about 3·σ_b, from a blurred-step profile fit), not the scale ladder.
  - **Part 3** stops. It is not finalised against the pinned definition. The code is kept, to be adapted once the new
    definition is registered.
  - **Part 4** holds. Nothing is built on the old band. It resumes on the owner's go-ahead, with the definition from
    7g's "Phase 7g addendum 2" entry in the main worktree's METRICS.md, read-only.
  - **Parts 1 and 2** continue as written.
  - **Part 5** continues with the current pinned band. Strip start positions will shift under the new band, so a quick
    rerun may follow.
- **State of Part 3 when stopped:**
  - Gate 6 passes bit for bit on all 80 (σ = 2/3).
  - Against 7g's pinned-band bundles (outputs/phase7g/bundles/illum_only_regions_v1_adaptive, 80 images, read-only):
    w differs on all 80 (check7g.json). 673,003 pixels differ; 517,461 change pass/fail; max |Δw| 0.95. Mine is never
    higher than 7g's: my band is wider on some contours. Median relaxed share: mine 0.319, 7g 0.310.
  - Diagnosis (label-free, on the bundles alone):
    - Mine was compared with three alternative readings: no unavailable-scale exclusion, σ\* over all of a contour's
      step nodes, and contours as relaxed pieces. None reproduces 7g's w; mine is the closest.
    - On contours where my σ\* is larger, 7g's is smaller even when every node there has the same σ\*_node in my
      cache. The difference is therefore in the per-node scale. My s(2)–s(8) equal the export bit for bit, so most
      likely it lies in s(16) or its availability.
    - Not resolvable without 7g's code or σ cache, which I did not read (isolation rule). Moot now that the definition
      is being replaced.
- **Part 4:** nothing was built. The six variant configs exist in configs/phase8j and were smoke-run label-free on one
  image; no labelled evaluation, no bundles.

## 2026-11-29: Phase 8j (parallel): results, Parts 5, 1, 2 (Parts 3 and 4 on hold; nothing adopted)

- **Outputs** (edge_pipeline/outputs/phase8j/, not committed; SHA-256):
  - band.json `06af1cde…`, gate6.json `ad167352…`, check7g.json `503956a2…`;
  - part5.json `31689a5c…`, part1.json `37d9ec29…`, part2.json `29a33abc…`, sam_bplus/timing.json `ce85e6f8…`;
  - masks in sam_log/ and sam_bplus/ (80 each), kept with the 8i masks and the segmentation environment.
  - Code up to 199ad71.
- **Part 5, region clipping under the pinned adaptive band** (weights; sample points every 4 px on relaxed contours ≥ 16
  px):
  - The band relaxes a median 0.34 (the 42) and 0.27 (the 38) of each image's pixels.
  - **Fallback:** the two strips start in different v1 regions (or in none) at 0.459 (the 42) and 0.446 (the 38) of
    the sample points.
    - Shadow pairs with a sample point within 8 px: the 42 1,694 of 1,900, the 38 847 of 939.
    - Of those, falling back to local patches: 0.352 of the weight on the 42 (612 pairs) and 0.260 on the 38 (225).
  - **Truncation only:** mean reachable depth 4.0 px (the 42) and 3.7 px (the 38); only 8.4% of strips reach 32 px.
    - Other relaxed bands (w < 1) stop most strips: under this band they cover about a third of each image.
    - Strips crossing a v1 region boundary: 1.7% and 1.5%. Of these, 1.5% and 1.0% have material evidence within 4
      px; none within 2 px, by construction.
    - **Risk:** strips run across the edge of 4.9% (the 42) and 7.9% (the 38) of the lightness-like m pairs with no
      material evidence within 3 px. By weight, 2.6% and 3.8%, or 1.1% and 1.3% of all m weight.
  - **Note (addendum):** strip start positions depend on the band (σ\* + 3). Under 7g's penumbra-width band they will
    shift, so a quick rerun may follow.
- **Part 1, deployable segmentation score** (8e features + contour-level boundary share and sides share, 8i masks;
  trees):
  - train out-of-fold AUC 0.842 → 0.872; val 0.815 → 0.851 [0.784, 0.917];
  - val recall at the out-of-fold 1% / 5% thresholds 0.092 / 0.251 → 0.158 / 0.323;
  - actual val shadow FPR 0.007 / 0.039.
  - **Adoption rule: 0.323 < 0.42, not met.**
  - Importances: the boundary share is third (0.139), after match and D; the sides share 0.047.
  - The logistic version reaches 0.436 at 5%, but its realised val shadow FPR there is 6.6%. The rule is on the trees
    model.
- **Part 2, segmentation variants** (trees; val recall at the out-of-fold 5% threshold, val AUC, realised val FPR):
  - log tone map, SAM small: 0.330, AUC 0.847, FPR 0.041;
  - base-plus on CPU: 22 s per image (3-image timing), projected 29.6 min, so it ran on all 80. Recall 0.347, AUC
    0.835, FPR 0.051. Model facebook/sam2.1-hiera-base-plus @ b7320756, Apache-2.0, model.safetensors SHA-256
    `2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780` (segmodel/model_record_bplus.json).
  - **No variant meets 0.42. The registered choice for Part 4 is the 8e score** (Part 4 on hold).
  - The logistic versions reach 0.455 (log) and 0.452 (base-plus) at realised val FPR 7.3% and 8.3%.
- **Flags, mine:**
  - Across the three mask sets the segmentation features add 0.07–0.10 val recall at a held 5% rate. That is
    consistent but below the bar. The 8i figure (0.535) used the annotated patch positions and val-quantile
    thresholds, so it is not comparable.
  - Part 5's strip and fallback geometry follows 7g's registered strip definitions, as far as they are recorded.
    Sample points come from cues.sample_points, not 7g's ordered branches.

## 2026-11-29: Phase 8j (parallel): owner addenda 2 and 3 (recorded before their labelled computations)

- **Addendum 2, ruling (score adoption):** the 0.42 bar was anchored to Phase 8i's baseline of 0.36, measured under a
  different threshold protocol. Under this phase's protocol the baseline is 0.25.
  - **Amended bar:** at least +0.05 val recall at the out-of-fold 5% threshold over the same-protocol baseline, with
    realised val false positives within 1.5 points of nominal.
  - The base-plus deployable score meets it (0.347 vs 0.251, +0.096; realised val FPR 5.1% at nominal 5%) and is
    **adopted for the relax-rule variants**.
  - The reason is the protocol mismatch, not the result.
- **Addendum 2, new parts:**
  - Part 6, contour scores with the adopted score.
  - Part 7, a preview of the new strip stopping rule (pinned band; a quick rerun of Part 5).
  - Part 8, pre-staging of Part 4's graph-level changes, plus, once 7g's final band code exists, a read-only
    cherry-pick checked bit for bit against 7g's bundles.
  - Part 9 (optional), an annotation queue of 200 train contours (generated only, never labelled by me).
  - Order 6, 7, 8, 9. Part 4's build stays on hold until the owner's go-ahead.
- **Addendum 3, Part 10 (after Part 9):** external segmentation cues, one model at a time, lightest first:
  1. a boundary detector;
  2. a shadow detector;
  3. a general semantic model;
  4. a street-scene model with marking classes;
  5. a material model.
  - **Scope:** no intrinsic-decomposition models; CPU only. Each model's settings, features and thresholds are
    registered before its first labelled computation. A report follows each model, with no waiting between models.
  - **Obtaining models:** skip any that is gated, research-restricted, or would take over 60 min for all 80 without a
    registered downscale. Separate environments where dependencies conflict.
  - **Edge-level features only.**
  - **Evaluation per model:** hard material edges and all lightness-like m vs shadows; AUC, recall at the out-of-fold
    5% threshold, realised val FPR; the gain over the adopted score in a refit.
  - **Combined refit:** includes each model whose single refit gains ≥ +0.02 val recall at 5%.

## 2026-11-29: Phase 8j (parallel): results, Parts 6–9 (Part 4 on hold)

- **Outputs** (SHA-256): part6.json `cb6eba0c…`, cscores/thresholds.json `0aebb50f…`, part7.json `4735ea48…`,
  part8.json `ba4d214f…`, part9.json `93fcfdee…`, annotation_queue/queue.csv `03017083…`; pre-stage manifests B1
  `668f0fa9…`, B2 `8c243bad…`, B3 `a5f1d813…`, B4 `ed46ec79…`, B5 `975fff62…`, B6 `dfe1d994…`.
- **Part 6, contour scores (adopted score):**
  - Thresholds (out of fold, pair level): 1% at log-odds 2.477, 5% at 1.243.
  - Realised val shadow rate at pair level: 0.009 and 0.051.
  - **[flag]** At contour level, the val shadow pairs' crossing contours are flagged at 0.110 and 0.162: the
    pair-to-contour gap seen in 8f / 8g. A relax rule using these thresholds would mark about 11–16% of shadow
    edges.
  - Contours flagged: the 42 10.5% / 28.1%; the 38 12.5% / 29.8% (at 1% / 5%).
- **Part 7, the new stopping rule** (pinned band; to be rerun under the final band; weights):

  | | region-clipped, 42 | region-clipped, 38 | truncation-only, 42 | truncation-only, 38 |
  |---|---|---|---|---|
  | mean reach | 5.3 px | 5.3 px | 5.7 px | 5.7 px |
  | strips reaching 32 px | 10.1% | 10.9% | 11.7% | 12.6% |
  | shadow pairs falling back / dropped | 0.846 | 0.853 | 0.778 | 0.816 |
  | risk, share of unmarked lightness m weight | 0.020 | 0.014 | 0.039 | 0.044 |
  | risk, share of all m weight | 0.008 | 0.005 | 0.016 | 0.015 |

  - With 7g's < 8-pixel rule, most points fall back or are dropped, because the bands of long contours still stop
    strips at once under the pinned band. The rerun under the penumbra-fitted band will show whether that changes.
- **Part 8, pre-staged** (no w). Relaxing node pixels switched off, on the 42 / the 38:
  - B1 (score at 1%): 3.7% / 4.2%;
  - B2 (score at 5%): 12.4% / 12.2%;
  - B3 (occlusion): 7.3% / 6.7%;
  - B4 (contours < 16 px): 27.6% / 34.1%;
  - B5 (switch-off radius 4): 14.5% / 14.8%;
  - B6 (glossy release): 4,818 node pixels switched on (the 42 only; no glossy image in the 38).
  - **The cherry-pick is deferred.** 7g's penumbra band code (edge_pipeline/adaptive_band.py modified, penumbra.py
    untracked) is uncommitted in the main checkout, and its addendum 3 run was still under way. It is copied and
    checked bit for bit once committed. No variant w is built until the owner's go-ahead.
  - **[flag, unchanged]** B3 adds the occlusion mask as material evidence at weight level, not as graph nodes. The
    graph schema requires every node to come from the step or material source. Changing that is an owner decision.
  - New resolver score_lightness_seg: the 8f relax rule with the 8j cache. The 8f resolver's behaviour and hash are
    unchanged (its tests pass).
- **Part 9, annotation queue** (generated only; nothing labelled):
  - 200 contours on 48 train images, all from the hard-material tier (8,581 of 18,524 candidates), ranked by score
    uncertainty (|log-odds| near 0) then segmentation disagreement.
  - Many are texture contours (foliage, branches, glass reflections); the labels "both" and "unsure" are there for
    them.
  - Files: outputs/phase8j/annotation_queue/ (queue.csv, crops/, sheets/, README.md).

## 2026-11-29: Phase 8j (parallel): owner addendum 4: Part 11 (inserted before continuing Part 10)

- **Part 11:** a weight-level evaluation of 7g's fitted-band bundles, read-only from the main worktree.
  - Sets: band cap 30 px and 16 px, each without a relax rule and with the 10% score rule. The 30 px sets now; the 16
    px sets when they appear (at the start, only 1 of 80 cap-16 bundles existed and no cap-16 score set).
  - All 80 train + val images, against the current illum_only bundles and Phase 8i's narrower band.
  - Nothing is written in the main worktree. A short summary follows Part 11, then Part 10 resumes.
- **Read-only inputs** besides the bundles: 7g's per-contour band sidecar (outputs/phase7g/sigma/<set>/<stem>.json, keys
  r and sigma_b by graph step-contour id), for the band-width distribution and the "inside a band ≥ 16 px" test.
- Part 10 so far: only the availability survey (model hub API; no download).

## 2026-11-29: Phase 8j (parallel): Part 11 results, cap 30 (read-only; 16 px pending when this was written)

- **Output:** part11_cap30.json `159d986c…` (part11_cap30.md). Code: tools/phase8j.py part11. A first run counted
  non-m pairs in the "none" class column; it was fixed (only m pairs) and re-run before this entry. The same fix is in
  the held Part 4 evaluation.
- **7g's band at cap 30, against the current illum_only bundles** (weighted Δ, merged band [paired 95% CI]):
  - **The 42:** recall +0.046 [+0.030, +0.064]; confusion +0.365 [+0.291, +0.446], from 0.478 to 0.843. Lightness-like
    m +0.260, chromatic +0.523. Contour rule +0.124.
  - **The 38:** recall +0.021 [+0.010, +0.036]; confusion +0.469 [+0.395, +0.542], from 0.412 to 0.881.
  - With the 10% score rule: the 42 recall +0.021, confusion +0.323; the 38 recall −0.000, confusion +0.431.
  - Against Phase 8i's band 2–4 the rises are larger still (confusion +0.410 on the 42, +0.512 on the 38).
- **Relaxed area:** pixels with w < 0.5 go from 0.169 to 0.554 (the 42) and from 0.138 to 0.486 (the 38). With w < 1:
  0.262 → 0.573 and 0.218 → 0.503.
- **Where the extra confusion comes from:** the Phase 8h classes barely move (own edge A 350.4 → 350.4; collateral C
  231.8 → 229.6 on the 42). The rise is m pairs not relaxed before: 505.4 weight on the 42 and 248.7 on the 38, about
  37% and 47% of all m weight. The wide bands sweep over material edges that no step contour touches.
- **Inside a band ≥ 16 px:** 1,429 of 1,985 m pairs (1,083.8 of 1,376.8 weight, 79%) on the 42; 446 of 622 (432.1 of
  529.3, 82%) on the 38.
- **Band widths (relaxing contours, the 42):** r = 2: 19,428 contours; 3–8: 6,360; 9–15: 5,548; 16–29: 11,141; 30:
  22,575. The median contour r is 16. By relaxing pixels, r = 2 holds 306k and r ≥ 16 holds 312k.
- **Reading:** under the fitted band, half of the image relaxes. The fitted σ_b runs at the top of its range on many
  contours, so a third of the contours get the 30 px cap. Confusion on material roughly doubles.

## 2026-11-29: Phase 8j (parallel): Part 11 results, cap 16, and Part 10 results (models 1–5, combined)

- **Part 11, cap 16** (part11_cap16_cap30.json `95b88055…`, all four 7g sets in one run; the cap-30 rows equal the
  earlier run). Against the current illum_only bundles (weighted Δ, merged band [CI]):
  - **No relax rule:**
    - the 42: recall +0.037 [+0.022, +0.054]; confusion +0.282 [+0.215, +0.350], from 0.478 to 0.760;
    - the 38: recall +0.018 [+0.009, +0.030]; confusion +0.368 [+0.295, +0.436], from 0.412 to 0.780.
  - **With the 10% score rule:**
    - the 42: recall −0.003 [−0.040, +0.028]; confusion +0.224 [+0.166, +0.288], to 0.702;
    - the 38: recall −0.022 [−0.078, +0.014]; confusion +0.296 [+0.216, +0.375], to 0.708.
  - **Relaxed area (w < 0.5):** 0.430 (the 42) and 0.369 (the 38), against 0.554 and 0.486 at cap 30.
  - **m newly relaxed** (no 8h class): 390.6 weight on the 42 and 196.7 on the 38. The 8h classes are again unchanged.
  - **m pairs inside a band ≥ 16 px:** 887.7 of 1,376.8 weight (the 42) and 347.8 of 529.3 (the 38).
  - **Band widths:** the cap moves every contour above 16 to 16. On the 42, 33,716 contours sit at 16, 59% of the
    relaxing contours with a band; 2 px: 19,428.
  - **Reading:** capping at 16 roughly halves the excess relaxed area against cap 30. Confusion still rises by about 0.3
    for a 0.02–0.04 recall gain. The 10% score rule removes the recall gain and only part of the confusion.
- **Part 10, external models** (CPU; each model's report in outputs/phase8j/ext/<model>/report.md):

  | model | val recall @ OOF 5% (adopted 0.347) | gain | val AUC change | single features (hard edges vs shadows, AUC 42 / 38) |
  |---|---|---|---|---|
  | 1. PiDiNet tiny-l (boundaries) | 0.446, FPR 0.053 | **+0.099** | +0.018 | mean boundary prob. 0.61 / 0.40 (direction: lower on material) |
  | 2. Shadow detector | — | — | — | not run (see below) |
  | 3. SegFormer-B0 ADE20K | 0.347, FPR 0.037 | +0.000 | −0.001 | boundary share 0.56 / 0.35; sides 0.46 / 0.66 |
  | 4. MaskFormer R50 Mapillary Vistas | 0.314, FPR 0.037 | −0.033 | −0.011 | boundary 0.46 / 0.64; sides 0.48 / 0.68; marking 0.52 / 0.54 |
  | 5. Apple DMS46 (materials) | 0.307, FPR 0.050 | −0.040 | +0.003 | boundary 0.52 / 0.62; sides 0.55 / 0.67 |

  - Reports SHA-256: pidinet `b8b1575f…`, segformer `b382a4ca…`, maskformer_vistas `ccda1a3b…`, dms46 `8c635718…`,
    combined `4b072ec3…`.
  - **Combined refit** (registered rule: models gaining ≥ +0.02): PiDiNet only. Val AUC 0.853 [0.779, 0.929] against
    0.835; val recall at the out-of-fold 5% threshold 0.446 against 0.347; realised val FPR 0.053.
  - **Model 2 (shadow detector) was not run:**
    - No licensed, ungated SBU / ISTD model on the model hub.
    - BDRAR, MTMT and Unveiling-Deep-Shadows declare no licence. DSC's weights need a university OneDrive login.
    - SynShadow (MIT) offers DSDNet++ fine-tuned on ISTD, and was downloaded. Its constructor also loads a separate
      ResNeXt-101 backbone file. The fine-tuned checkpoint holds those weights, but running it needs a local patch of
      the downloaded code. The session's permission system refused that step. The code is unmodified and nothing was
      evaluated. Owner decision pending.
  - **Environments:** all four models ran in the existing segmentation environment with no new package (torch 2.14.1,
    torchvision 0.29.1, transformers 5.5.4). Model files and records are in ~/.cache/phase8j_models/<model>/
    (model_record.json each: source, version, licence, SHA-256). Inputs are the Phase 8i 8-bit tone-mapped PNGs; DMS46
    and SegFormer resize internally as their authors specify.
  - **Timing (CPU, per image):** PiDiNet 0.6 s, SegFormer 0.4 s, MaskFormer 1.2 s, DMS46 1 s. No downscale was needed.
  - **[flag, mine]**
    - PiDiNet's gain is large for a feature that is weak and inconsistent on its own (AUC below 0.5 on the 38). Val is
      only 20 images, so it should be confirmed on more data before it is relied on.
    - The semantic, street-scene and material models' sides features are better on the 38 than on the 42, but add
      nothing to the score.

## 2026-11-29: Phase 8j (parallel): owner addendum 5 (recorded before its labelled computations)

- **Ruling 1:** the penumbra-fitted band is rejected for relaxation (confusion 0.76–0.88 for +0.02–0.05 recall). The
  next loss design keeps relaxation on Phase 8i's narrow band (full relaxation to 2 px, cut-off at 4 px). The penumbra
  fit is used only to place continuity patches. So Part 8's planned cherry-pick of 7g's band code is no longer needed.
- **Ruling 2:** occlusion stays policy-level evidence; no schema change.
- **Ruling 3:** the shadow-detector patch is approved: on the downloaded copy only, skip loading the separate backbone
  file, whose weights are in the fine-tuned checkpoint. The diff is recorded with Part 13's results.
- **Ruling 4:** Part 7's rerun is dropped. Deep strips are being replaced by short offset patches (Part 14).
- **New parts:**
  - Part 12: Part 4 resumed on the narrow-band base, with bundles.
  - Part 13: the shadow detector, then a pooled 80-image confirmation of the external cues, with an adoption rule.
  - Part 14: sizing of offset continuity patches.
  - Order 12, 13, 14; stop after 14.
- **Part 14 input:** 7g's penumbra code is now committed in the main checkout (410361d, "penumbra-fitted band …"). Its
  per-contour σ_b sidecars are outputs, which this project never commits. "Once they're committed" is read as: the
  code and the run that produced them are committed. They are read read-only.

## 2026-11-29: Phase 8j (parallel): results, Parts 12–14 (stopped after Part 14)

- **Outputs** (SHA-256):
  - part12.json `14ae0031…`, bundles12.json `afb36a48…`;
  - ext/synshadow/report.json `911a8783…`, part13_pooled.json `03689b18…`;
  - part14.json `c0faa565…`.
  - Bundles: outputs/phase8j/bundles12/illum_only_regions_v1_band2-4_B1 … B6. Sorted-manifest hashes: B1 `7de6ae0a…`,
    B2 `14e83859…`, B3 `575397b7…`, B4 `fce8f402…`, B5 `2e0a8f43…`, B6 `b482a27f…`.
- **Part 12, variants on the narrow-band base:**
  - The recomputed base equals Phase 8i's band 2–4 bundles' w on 80 / 80.
  - All six bundle sets pass the gate on 80 / 80: round trip, env hash, region arrays + group ids + isd + w_geom_term
    identical, only by-design arrays differ, w equal to the evaluation's. The arrays that differ:
    - all six: w, w_illum_term;
    - B1, B2, B6 (resolvers): graph p_mat / provenance / adjudication arrays and their delta arrays;
    - B1, B2, B3, B5, B6: mask/unresolved. B6 also changes it, because the loosened release changes the suppressed
      set; the registration listed only B3 and B5.
  - Weighted Δ against the base (merged band [paired 95% CI]); recall / confusion:

    | variant | the 42 | the 38 |
    |---|---|---|
    | B1 (score, 1%) | −0.023 [−0.045, −0.008] / −0.029 [−0.043, −0.019] | −0.007 / −0.035 |
    | B2 (score, 5%) | −0.051 / −0.088 | −0.051 / −0.074 |
    | B3 (occlusion evidence) | −0.009 / −0.009 | −0.004 / −0.083 [−0.126, −0.047] (lightness-like m −0.112) |
    | B4 (contours < 16 px off) | −0.036 / −0.053 | −0.025 / −0.060 |
    | B5 (switch-off 4 px) | −0.034 / −0.069 | −0.046 / −0.064 |
    | B6 (glossy release) | +0.004 / +0.004 | 0 / 0 (no glossy image) |

  - **By 8h class (the 42, relaxed m weight, base → variant):**
    - own-edge (A) falls most under B2: 348.6 → 286.6;
    - collateral (C) falls most under B5 (178.0 → 125.0) and B4 (→ 135.2).
  - **Relaxed area (w < 0.5)** from the base's 0.135 (the 42): B4 0.088, B2 0.120, B5 0.115.
  - **Glossy missed-shadow weight** (the 42, base 98.2): B1 118.7, B2 142.9, B3 101.9, B4 137.5, B5 136.4, B6 86.3.
    Every confusion-reducing variant costs glossy recall; the glossy release recovers some.
- **Part 13, the shadow detector:**
  - **Patch (owner-approved, ruling 3)**, applied to the downloaded copy only. ~/.cache/phase8j_models/synshadow/src/
    models/networks/base/resnext/resnext101_regular.py, original SHA-256 `94308a6a…`, patched `cda5f149…`:

    ```
    -        backbone_path = str(Path(__file__).parent / 'resnext_101_32x4d.pth')
    +        backbone_path = None  # Phase 8j patch (owner-approved, addendum 5 ruling 3): the fine-tuned checkpoint holds these weights
    ```

  - The handler also registers empty parent packages (models, models.networks), so the packages' training-only
    `__init__` imports are skipped. The downloaded files are not changed by that.
  - The checkpoint loads with torch.load(weights_only=True), strict. Settings: 480 × 640 bicubic input, ToTensor;
    sigmoid output, bilinear to full resolution; 0.6 s per image on CPU. Record:
    ~/.cache/phase8j_models/synshadow/model_record.json (MIT).
  - **Single features:** the dark-minus-bright shadow-probability difference separates hard edges from shadows at AUC
    0.753 (the 42) and 0.733 (the 38), and lightness-like m at 0.768 / 0.819. It is the strongest external single cue
    so far and the most consistent across sets.
  - **[flag]** Its single-feature 5% threshold is degenerate. Many shadow pairs tie near a difference of 0, so the
    realised val FPR is 0.197.
  - **Refit (val, 20 images):** AUC 0.835 → 0.849; recall at 5% 0.347 → 0.343 (−0.003). It becomes the most important
    feature (0.327).
- **Part 13, pooled confirmation (80 images, 5-fold by image, nested thresholds):**
  - Adopted: AUC 0.872 [0.842, 0.903], recall at 5% 0.374, realised FPR 0.042.
  - **+PiDiNet:** recall 0.448, **gain +0.074 [+0.048, +0.101]**, AUC +0.004, FPR 0.045. **ADOPT** under the registered
    rule.
  - +shadow detector: recall 0.344, gain −0.030 [−0.057, −0.006], AUC +0.011, FPR 0.039. Not adopted.
  - +both: recall 0.395, gain +0.020 [−0.008, +0.048], AUC +0.016. Not adopted.
  - **Reading:** PiDiNet's val result holds on all 80. The shadow detector improves the ranking overall (AUC) but not
    at the strict 5% operating point.
- **Part 14, offset continuity patches** (narrow-band base; 7g's σ_b, read-only):
  - Offsets: d = 3 px for 42% of points (σ_b = 1), 24 px (the cap) for 29% (the 42).
  - **Points with an unusable patch:**
    - fitted offset: 0.625 (the 42) and 0.606 (the 38);
    - fixed 4 px: 0.609 and 0.598;
    - reasons: another piece's band 0.45–0.47, material evidence 0.24–0.28, outside / sky / saturated each ≤ 0.03.
  - **Shadow pairs with both patches usable** at their nearest point (weight share of the pairs with a point within 8
    px; 1,694 of 1,900 on the 42, 847 of 939 on the 38):
    - fitted offset: 0.679 (the 42), 0.746 (the 38);
    - fixed 4 px: 0.726, 0.714.
  - Own-band overlap (amended rule; not counted as unusable): 0.53–0.55 of points at the fitted offset, all at 4 px.
  - **Reading:** patches can be placed for about 70% of shadow weight either way. The fitted offset neither helps nor
    hurts usability much: it gains on the 38 and loses on the 42.

## 2026-11-29: Phase 8j (parallel): owner addendum 6 (recorded before its labelled computations)

- **Ruling:** the shadow detector is not adopted for hard marks: it lowers recall at the strict 5% point despite a
  better AUC. It is kept for a possible soft use later.
- **Part 15:** score v4 = the adopted score + PiDiNet's feature. In the same pooled 80-image cross-validation, the
  normal-change feature is re-tested on top of v4; it joins on gain ≥ +0.03 with a CI excluding 0. Out-of-fold
  contour marks at 1% and 5% for all 80 images.
- **Part 16:** the corrected brightness bound as a separate rule (score marks at 5% OR the bound at its 1%
  threshold), against score marks alone, on the narrow-band base, with a registered joining rule.
- **Part 17:** the combined bundle (narrow band + score marks at 5% [+ the bound if it joined] + switch-off 4 px +
  short contours off + occlusion evidence + the loosened glossy release), with leave-one-out contributions and
  bundles.
- Order: the ruling, then 15, 16, 17; stop after 17.

## 2026-11-29: Phase 8j (parallel): results, Parts 15–17 (stopped after Part 17)

- **Outputs** (SHA-256):
  - part15.json `3e2e9c3f…`, marks_v4/manifest.json `51c12fd4…`, part16.json `0822746e…`, part17.json `50af5730…`;
  - bundles17.json `e3402abf…`. The combined bundle: outputs/phase8j/bundles17/illum_only_regions_v1_band2-4_combined
    (config hash `1e7f09c6…`; sorted manifest `a44004c0…`).
  - New resolver score_marks: the 8f relax rule on per-image out-of-fold marks, cache pinned by SHA-256.
- **Part 15, score v4** (pooled 80-image cross-validation, nested thresholds):
  - adopted: AUC 0.872, recall 1% / 5% 0.131 / 0.374, realised FPR 0.007 / 0.042;
  - **v4** (+ PiDiNet): AUC 0.876, recall 0.126 / 0.448, FPR 0.003 / 0.045. Gain +0.074 [+0.048, +0.101].
  - **v4 + normal change:** recall at 5% 0.419; gain −0.028 [−0.057, −0.001]. **Does not join.** The final score is v4.
  - **Contour marks** (all 80, out of fold):
    - shares marked: 9.6% / 30.0% (the 42) and 10.3% / 29.2% (the 38) at 1% / 5%;
    - the bound at its 1% threshold marks 8.4% / 9.4%.
  - Shadow pairs whose crossing contour is marked at 5%: 5.2% pooled, but 3.3% on the 60 train-split images and 13.3%
    on the 20 val-split images. Both groups are scored out of fold the same way, so the pair-to-edge gap seen in Part 6
    sits mainly in the val images. At 1%: 0.7% pooled.
- **Part 16, the brightness bound as a separate rule** (narrow-band base):
  - Score v4 marks at 5% alone, against the base: the 42 recall −0.046, confusion −0.107 [−0.166, −0.069]; the 38
    recall −0.017, confusion −0.073. Relaxed hard-edge weight 348.6 → 264.5 (the 42), 100.8 → 81.6 (the 38).
  - Adding the bound (OR): the 42 recall −0.015 [−0.026, −0.008], confusion −0.006; the 38 −0.001 / −0.004. It removes
    4.5 more hard-edge weight on the 42 and none on the 38.
  - **Overlap:**
    - contours (the 42): score only 3,628, bound only 563, both 622;
    - hard edges (the 42): score only 77, bound only 8, both 12.
  - **Registered rule: the bound does not join** (confusion drop < 0.01, and on the 42 recall falls by 0.015).
- **Part 17, the combined bundle** (narrow band + v4 marks at 5% + switch-off 4 px + short contours off + occlusion
  evidence + glossy release), against the narrow-band base (weighted, merged band [paired 95% CI]):
  - **The 42:** recall 0.937 → 0.829 (−0.108 [−0.142, −0.079]); confusion 0.433 → 0.240 (−0.193 [−0.252, −0.147]).
    Lightness-like m −0.236, chromatic −0.126. Contour rule −0.116.
  - **The 38:** recall 0.975 → 0.894 (−0.081 [−0.126, −0.047]); confusion 0.369 → 0.137 (−0.232 [−0.279, −0.185]).
  - **Relaxed area (w < 0.5):** 0.135 → 0.056 (the 42), 0.110 → 0.041 (the 38).
  - **By 8h class** (relaxed m weight, the 42): own edge A 348.6 → 239.9; release B 9.5 → 1.3; collateral C 178.0 → 77.9;
    offset D 45.7 → 10.6; other E 12.5 → 1.4.
  - **Glossy missed-shadow weight** (the 42): 98.2 → 213.0.
  - **Leave-one-out** (the combination minus a component, Δ against the combination; recall / confusion):

    | component removed | the 42 | the 38 |
    |---|---|---|
    | score marks | +0.038 / +0.084 | +0.009 / +0.039 |
    | switch-off 4 px | +0.023 / +0.035 | +0.035 / +0.046 |
    | short-contour gating | +0.032 / +0.033 | +0.022 / +0.036 |
    | occlusion evidence | +0.006 / +0.005 | +0.003 / +0.057 |
    | glossy release | −0.004 / 0.000 | 0 / 0 |

  - Each component still contributes inside the combination. The leave-one-out contributions sum to less than the
    total, so the components overlap partly. The score marks carry the most on the 42; occlusion carries the most
    confusion on the 38.
  - **Bundles:** 80 / 80 on every gate. Region arrays, group ids, isd and w_geom_term are identical. Only w,
    w_illum_term, the resolvers' graph label / provenance / adjudication arrays and deltas, and mask/unresolved differ.
    w equals the evaluation's.
- **[flag, mine]** The combination trades about 0.08–0.11 recall for about 0.19–0.23 lower confusion. It more than
  doubles the glossy missed-shadow weight (98 → 213), and the loosened glossy release recovers only a little of it.

## 2026-11-30: Phase 8k (parallel): scope and registration, linking v2 (recorded before the first labelled computation)

- **Scope (owner-approved; a requirement from the project lead):** regions of the same material, however disjoint,
  must end with the same reflectance up to texture. Phase 8k builds groups that join a material's lit and shadowed
  parts, precision first. Nothing is adopted.
- **Isolation:** branch prep-8k from prep-8j HEAD d66d4e5; CPU only, threads capped; the GPU session's worktree and
  outputs are only read (Part 5's saved solutions, bundles).
- **Parts** (definitions: METRICS.md "Phase 8k (parallel)"):
  - **1:** each S1 unit of regions v1 gets the SynShadow detector's mean shadow probability: lit ≤ 0.3, shadowed
    ≥ 0.7, otherwise uncertain. Label distribution, and agreement with the annotated shadow pairs.
  - **2:** link tests: same-light (|Δ·n| ≤ 0.2, chroma ≤ τ_c, texture), lit–shadow (chroma ≤ τ_c, the darker side's
    step within δ of ρ, texture); uncertain units same-light only; cannot-link across directly covered material
    boundaries.
  - **3:** region-level groups by complete linkage (every pair in a group passes), on robust region levels;
    grid τ_c ∈ {2, 1} × δ ∈ {0.3, 0.5}.
  - **4:** precision (false links on m ∪ d_L, lightness-like separately) and coverage (distant same-material pairs,
    shadow pairs, regions in multi-region groups); selection on train (max distant same-material coverage s.t. pooled
    false-link rate ≤ 0.05 and ≤ 2 distant different-material false links), confirmed on val.
  - **5:** the anchor's demand under the flattening reference's and D1's saved solutions, against D2's 0.39.
- **Choices (mine), registered with the definitions:**
  - An uncertain unit may take a same-light link with a unit of any state, never a lit–shadow link.
  - A lit–shadow link also needs the shadowed side to be the darker one.
  - The unit probability is the mean over the unit's core pixels.
  - The region-level "high quantile of block means over the region's lit units" is read as 16 × 16 px image blocks
    over the lit units' core pixels, ranked by brightness along the ISD, the 0.9 quantile. A region without a lit
    part takes its shadowed part's level (state shadowed), then its uncertain part's. A region with both lit and
    shadowed parts links as lit, and these are counted.
  - Groups use complete-linkage clustering cut at d ≤ 1, which guarantees that every pair in a group passes.
  - Val confirmation: the pick's pooled false-link rate ≤ 0.05, ≤ 2 d_L false links, and its d_R coverage CI above 0.
  - Part 5's demand: the RMS gap between a region's mean log R and its group's weighted geometric median (the D2
    term's minimiser) under each saved solution. D2's 0.39 measured D2's jointly solved anchors against D1's
    lighting, so the comparison is close but not identical; Phase 8b's groups are measured the same way as a
    like-for-like reference.

## 2026-11-30: Amendment to Phase 8k (owner-approved; recorded before the first labelled computation)

- Received after the registration above and before anything labelled ran. Definitions: METRICS.md "Amendment to Phase
  8k".
- **1. Unit-level nodes and groups:** S1 units, complete linkage. Units below A_min take only same-light links, and
  never anchor a group.
- **2. Added cannot-links:** across a step contour marked material by score v4 at 1%; and lit–shadow pairs for which
  the corrected brightness bound fires.
- **3. Brightness-bound validation:** after grouping, drop lit–shadow links whose implied lit appearance of the
  shadowed unit exceeds the image's 99.5th-percentile level along n; report how many go.
- **4. Added coverage:** shadow pairs whose lit and shadowed units land in one group.
- **5. Part 5 at unit level.**
- **Choices (mine):**
  - A cluster with no anchoring unit is dissolved.
  - "Separated by a marked contour" is read at RAG edges: the marked contour holds the majority of, and ≥ 50% of,
    the edge's boundary pixels within 2 px.
  - The bound cannot-link applies to lit–shadow pairs only.
  - The validation's implied appearance is the shadowed unit's 0.9-quantile block brightness plus the link's lift;
    violating pairs become cannot-links and the clustering is rerun until none remain.
  - Pair ends are grouped through their S1 units. Link-induced rates keep the "different S2 regions" population.

## 2026-11-30: Phase 8k (parallel): results, Parts 1–5 (branch prep-8k; nothing adopted)

- **Summary:** the unit-level groups are almost perfectly precise but cover almost nothing.
  - Pooled false links 0.002–0.005, and no distant different-material pair is grouped.
  - Distant same-material coverage is 0.02–0.03 on train, and its val CI touches 0, so **the pick is not confirmed**.
  - The anchor's demand under these groups is small (median 0.05), but mostly because the groups are small
    look-alike cliques.
- **Part 1, unit states (SynShadow):**
  - About 75% of units are lit, 19–21% shadowed and 4–6% uncertain (all 80; val 81% / 15% / 4%).
  - Agreement: the dark end of a shadow pair is in a shadowed unit for 0.528 [0.450, 0.599] of shadow weight on the
    42 and 0.559 [0.416, 0.698] on the 38. Dark shadowed with the bright end lit: 0.448 / 0.520. Val alone: 0.378.
  - Read from the end patch directly instead of the unit: 0.567 / 0.644. So the unit aggregation costs a few
    points; the detector itself misses the rest.
  - Of 2,839 shadow pairs, 1,151 have both ends lit.
  - Lightness-like material pairs read dark-shadowed / bright-lit in 0.058 (42) and 0.086 (38) of their weight.
    These are the potential lit–shadow false links.
- **Part 2, links:**
  - Over 199,810 RAG edges: 45,730 are keep_split, 3,644 cross a contour marked at 1% (1,072 of them not already
    keep_split).
  - At tc2_d0.5: 1.91 M same-light and 198 k lit–shadow candidate unit links. The bound cuts 315; cannot-links cut
    5,359.
  - Direct unit links on pair ends (tc2_d0.5): d_R 68 same-light and 63 lit–shadow of 868; d_L 0 of 28; m 100 and 7
    of 2,307; i 24 and 333 of 2,647.
- **Part 3, groups:**
  - About 8,200 multi-unit groups on train (5–6 units each), holding 80% of units (88% of valid pixels). They touch
    73% of regions, and 1,540 hold both lit and shadowed units.
  - Validation removes 480–693 lit–shadow links over the 80 (46 units leave groups at tc2_d0.5).
- **Part 4, selection:** all 4 configs are admissible on train; **pick tc2_d0.5** (the highest d_R coverage).

  | train, ends in different regions | Phase 8b pick | tc2_d0.5 |
  |---|---|---|
  | pooled false links m ∪ d_L | 0.019 | 0.004 [0.001, 0.008] |
  | d_L false links | 2 | 0 |
  | d_R coverage | 0.197 | 0.028 [0.014, 0.042] |
  | d_R coverage, different light | 0.160 | 0.014 |
  | shadow pairs grouped (w) | 0.043 | 0.006 |
  | lit and shadowed units grouped, ends in different regions (w) | 0.066 | 0.015 [0.002, 0.035] |

  - Val: pooled false links 0.004, 0 d_L, d_R coverage 0.013 [0.000, 0.031]. **Not confirmed**, since the CI's
    lower bound is 0; the same holds for every config.
  - On the 42 / 38: pooled false links 0.005 / 0.002; d_R coverage 0.026 / 0.018; different-light d_R coverage
    0.014 / 0.000.
  - Among shadow pairs with ends in different units, the unit groups join only 0.9% (train). Regions v1 already
    puts 64–74% of them in one region, which the Phase 8b reference inherits.
- **Part 5, the anchor's demand** (tc2_d0.5, unit level, saved solutions read-only):
  - D1: median 0.050, p90 0.551. Lit–shadow groups 0.119; same-light groups 0.047.
  - Flattening reference: median 0.046, p90 0.370.
  - The Phase 8b groups under the same measure: D1 0.273 (p90 1.036), flattening reference 0.083. D2's recorded
    figure was 0.39 / 1.03 (region level, D2's anchors).
  - Grouped split pairs under D1 (few): shadow pairs 0.101 (n 7), d_R 0.057 (n 14), m 0.061 (n 6).
- **[flag, mine]** Complete linkage at unit level makes many small cliques of near-identical units. That is what
  buys the precision, and also why coverage and demand are both small: a material whose shading or texture drifts
  across its units cannot form one clique. Lit–shadow candidates are plentiful at unit level (333 of 2,647 shadow pairs
  pass directly), but clustering joins most units into same-light cliques first.
  - Possible levers are an owner decision: two-stage grouping (cliques first, then lit–shadow links between cliques)
    or region-level cores with unit-level validation.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8k/, not in git). Group assignments are in groups/<config>/,
  states in state/.
  - `part1_4.json`: `920ddf6ca82b946da90a186ee31a43fb3e31fdc04bc4b72f8c9746460ec900d7`
  - `part1_4.md`: `db8801a695a9d93121bfb0cfe604e293db997e77372541404b9322f2b68dc76b`
  - `records.json`: `45993db1c8332ce78ab53fcc0bd80e36df2636d3772c67bc651119048fe05220`
  - `part5.json`: `ac13fadda526de5a8ecb536316d403968d00594af592537898c33480e34b58da`
  - `part5.md`: `a13ca07d0c939fa9e84cecbc220e6eaa06fa365b906c3e04ece44de3bdeac520`

## 2026-11-30: Phase 8l (parallel): scope, addendum and registration (recorded before the first labelled computation)

- **Scope (owner-approved):** new cues for lightness-like material edges. Nothing is adopted. Branch prep-8l from
  prep-8k ad8ab14; CPU only; the GPU session untouched (only read for the grader's code, which is in this worktree).
- **Parts** (definitions: METRICS.md "Phase 8l (parallel)"):
  1. texture continuity across each step contour on log-image gradients;
  2. shadow-detector sidedness as (a) a protect rule and (b) monotone-constrained score features;
  3. shadow-direction consistency;
  4. a combined refit of whichever parts gain ≥ +0.03 recall at 5%;
  5. witness linking for Phase 8k;
  6. (addendum) depth excess for coinciding edges.
  - Addendum 1: every separation is reported on all pairs and on pairs qualifying at τ* = 0.30.
- **Choices (mine), registered with the definitions:**
  - Contour sides by the sign along the L₄ gradient at the nearest contour pixel. Texture distance = the mean of an
    orientation-histogram distance and a KS distance on noise-normalised log gradient magnitudes. "Both smooth" =
    both sides' median z² ≤ 4.
  - Part 2(b) constrains only the darker-side probability (decreasing). The difference feature is left out because it
    would bypass the constraint. The monotone trees are a new function; the existing score code is unchanged.
  - Part 3's confident shadow contours: ≥ 64 px with an out-of-fold v4 logit ≤ the fold's 5% threshold − 2.
  - Part 5 uses Phase 8k's pick, tc2_d0.5. A witness's colour / texture cluster is everything passing the same-light
    test with its lit or shadowed unit.
  - τ*-qualification uses the grader's own patch medians, and is applied to both positives and negatives.
  - Coinciding pairs = b.
- **Correction before any computation:** Part 1's noise model uses common.estimate_noise_robust, not regions.Image's
  estimate_noise, which overstates low-intensity noise 10–50× (METRICS.md updated).

## 2026-11-30: Phase 8l (parallel): results, Parts 1–6 (branch prep-8l; nothing adopted)

- **Summary:** no new cue separates lightness-like material edges from shadows well enough to help the score. No part
  reaches the +0.03 recall gain, so Part 4's combined refit does not run. The monotone shadow-detector features raise
  the score's AUC and its 1% recall but not its 5% recall.
- **Check:** the pooled v4 row reproduces Phase 8j Part 15 exactly (AUC 0.876, recall 0.126 / 0.448 at 1% / 5%, FPR
  0.003 / 0.045).
- **τ* qualification changes almost nothing:** 1,880 of 1,900 (42) and 935 of 939 (38) shadow pairs qualify, and
  874 / 1,013 and 316 / 358 lightness-like m pairs. Every separation moves by ≤ 0.01.
- **Part 1, texture continuity** (`cues.md`):
  - The texture distance runs the wrong way: AUC 0.447 [0.380, 0.505] for hard edges vs shadows and 0.410 for all
    lightness-like m (42: 0.455 / 0.403; 38: 0.402 / 0.423). Shadow pairs differ more across the edge than material
    pairs do.
  - Its two halves split:
    - orientation-histogram distance: AUC 0.624 (hard) and 0.619 (lightness-like), with recall at 5% only 0.11 / 0.07;
    - noise-normalised magnitude distance: AUC 0.36 / 0.32, strongly reversed.
  - **[flag, mine]** The reversal is expected in hindsight. Shot noise normalisation makes z depend on brightness, so a
    shadow's darker side has a different z distribution even with the same texture.
  - Both-smooth contours are rare (0.9% of shadow pairs, 8% of hard edges); within them AUC 0.21 (31 vs 22 pairs).
  - Coverage of lightness-like m is 0.58: 42% have no crossing contour.
- **Part 2, shadow-detector sidedness** (pooled, all 80):
  - The protect rule applies to 35% of shadow pairs but only 2.9% of lightness-like m. Against v4 it changes recall
    at 5% by −0.005 [−0.010, −0.001] (0.448 → 0.443; FPR 0.045 → 0.042).
  - Monotone features (darker-side probability decreasing):
    - AUC 0.894 [0.867, 0.920] against 0.876;
    - recall at 1%: 0.169 against 0.126;
    - recall at 5%: 0.438 against 0.448 (gain −0.010 [−0.042, +0.023]), so it does not qualify;
    - hard edges: 1% recall 0.151 against 0.101, 5% recall 0.356 against 0.321.
- **Part 3, shadow direction:** 77 / 80 images have ≥ 3 confident shadow contours.
  - AUC 0.571 (hard) and 0.582 (lightness-like); 42: 0.59 / 0.61; 38: 0.51 / 0.52. Recall at 5%: 0.04 / 0.05.
  - Added to v4: −0.023 [−0.041, −0.006].
- **Part 4:**
  - Texture added to v4: −0.039 [−0.072, −0.006] (AUC 0.886, 1% recall 0.167).
  - No part qualifies, so no combined refit.
  - Hard-edge recall under v4: 0.101 / 0.321 at 1% / 5% (405 lightness-like hard edges in the pooled rows).
- **Part 5, witness linking** (Phase 8k units, tc2_d0.5): 488 witnesses over 80 images (median 3.5; 62 images have
  ≥ 1).
  - Pairs whose end units are anchoring and lit/shadowed:
    - distant different-material pairs: only 1 (none linked either way);
    - distant same-material pairs: 63 / 252 linked without the witness requirement, 30 with it;
    - material pairs: 7 / 68 linked without, 3 with;
    - shadow pairs: 333 / 1,033 without, 267 with.
  - Pooled false-link rate (d_L ∪ m): 0.101 without, 0.043 with.
- **Part 6, depth excess** (pairs on shadow-like contours: 35% of shadow pairs, 37% of coinciding pairs, 2% of m):
  - AUC 0.554 [0.461, 0.668]; recall at 5% 0.104 (all 80).
  - 42: 0.482; 38: 0.690 [0.492, 0.867].
- **[flag, mine]** The shadow-detector features are the only new signal that moves the score. They sharpen its strict
  end (1% recall +0.04, hard edges +0.05) without helping at 5%. That may be worth revisiting if the marks move to the
  1% threshold.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8l/, not in git; per-contour features in features/):
  - `cues.json`: `b10eb186ffb9b71082bb4dc15297b7764db415b93911a2ab45a57ff314a493c1`
  - `cues.md`: `f724cc00ef03b6d339d2ee49e528872d795d0c51871b6a848f771250e1f22a21`
  - `part5.json`: `cc7b78fa82731d6e7f0103aed2ef366c13b7a9679282c67dd90580df1e480226`
  - `part5.md`: `f32821021a7339e195b44bb491c1adfd6e312dc2747b2386a74bdf2c932b1869`
  - `tau.json`: `c5db94363723fe4ae666c412eab8478ffdfd6175ca77abc8e1e4df822481853d`

## 2026-11-30: Phase 8m (parallel): rulings on Phase 8l, scope and registration (recorded before the first labelled computation)

- **Rulings (owner):**
  - Dropped as cues: texture continuity, shadow direction, depth excess.
  - Adopted for linking: the witness rule. A lit-to-shadow link is allowed only if the image contains a direct witness
    for that material, i.e. adjacent lit and shadowed pieces across a confident shadow edge.
  - The cannot-link operating point is 1% shadow false positives, using score v4 plus the shadow detector's
    constrained sidedness features, refit under the Phase 8l protocol.
- **Scope (owner-approved; nothing adopted):**
  - Part 1: two-stage grouping. Same-light clusters of fine pieces by complete linkage, then witnessed lit-to-shadow
    links between clusters. Grid τ_c ∈ {2, 1} × δ ∈ {0.3, 0.5}.
  - Part 2: coverage and precision. Selection on train (max distant same-material coverage, pooled false links
    ≤ 0.05), confirmed on val. Phase 8k's best and the witness-only variant are on the same tables.
  - Part 3: anchor demand with pieces at their median level.
  - Part 4: an annotation queue of 150 train piece pairs (generated only, nothing labelled).
  - Val is reported with and without taiwei_cui_084. Branch prep-8m from prep-8l ae59a4b; CPU only.
- Definitions: METRICS.md "Phase 8m (parallel)".
- **Choices (mine), registered with the definitions:**
  - Stage 1 links only lit–lit and shadowed–shadowed pieces; uncertain pieces stay singletons. Small pieces join
    clusters but never anchor them (Phase 8k's rule).
  - A cluster's level, ISD, covariance, noise and texture are medians over its anchoring pieces.
  - Stage 2 is greedy, by ascending distance, and has no chaining:
    - each shadowed cluster joins at most one lit cluster;
    - a join is refused if any piece-level cannot-link connects it to the group.
  - "A witness for that material": a witness whose lit piece is in, or passes the same-light test with, the lit
    cluster, and whose shadowed piece is in, or passes it with, the shadowed cluster.
  - Confident shadow edges use the refit score's out-of-fold logits, with Phase 8l's rule: ≤ the 5% threshold − 2,
    contours ≥ 64 px.
  - The witness-only variant = Phase 8k's pick (tc2_d0.5) with unwitnessed lit–shadow unit links cut.
  - The queue's near-threshold rejects are lit–shadow cluster pairs whose stage-2 distance is in (1, 1.5]. Whether a
    pair was linked is kept in a separate key file, so the labelling sheet does not reveal it.

## 2026-11-30: Phase 8m (parallel): results, Parts 0–4 (branch prep-8m; nothing adopted)

- **Summary:**
  - Two-stage grouping puts the lit and shadowed sides of shadow pairs in one group about 5× as often as Phase 8k
    (train 0.086 against 0.018), at the same precision.
  - Distant same-material coverage does not move (0.028 on train), and val does not confirm the pick, with or without
    taiwei_cui_084.
- **Part 0, score v5** (v4 + constrained sidedness, pooled 80):
  - AUC 0.894 [0.867, 0.920]; recall 0.169 / 0.438 at 1% / 5%; realised shadow FPR 0.005 / 0.042. v4: 0.876,
    0.126 / 0.448, 0.003 / 0.045.
  - Hard material edges: 0.151 / 0.356 at 1% / 5% (v4 0.101 / 0.321).
  - Contours marked at 1%: 12.1% (42), 13.7% (38). Confident shadow contours: 7.8% / 5.8%.
  - 4,985 RAG edges are cut by the 1% marks.
- **Part 1, stages** (all 80, tc2_d0.5):
  - 13,068 clusters (9,696 lit, 3,372 shadowed; 10,363 with ≥ 2 pieces) and 593 witnesses.
  - 3,130 stage-2 candidates; the validator cuts 60, and 522 joins are made.
- **Part 2, selection:** all 4 configs are admissible; **pick tc2_d0.5**.

  | train, ends in different regions | Phase 8k best | witness-only | pick tc2_d0.5 |
  |---|---|---|---|
  | pooled false links m ∪ d_L | 0.004 | 0.005 | 0.005 [0.002, 0.010] |
  | m false links (count) / d_L false links | 5 / 0 | 6 / 0 | 6 / 1 |
  | d_R coverage | 0.028 | 0.026 | 0.028 [0.013, 0.045] |
  | d_R coverage, different light | 0.014 | 0.007 | 0.010 |
  | lit and shadowed pieces of shadow pairs grouped (w) | 0.018 | 0.034 | 0.086 [0.047, 0.131] |
  | the same, ends in different regions (w) | 0.015 | 0.010 | 0.049 [0.017, 0.093] |

  - **Val:** pooled false links 0.000; d_R coverage 0.013 [0.000, 0.031]; lit and shadowed pieces grouped
    0.180 [0.030, 0.377]. **Not confirmed** (the CI's lower bound is 0).
  - Without taiwei_cui_084: d_R coverage 0.014 [0.000, 0.033], lit and shadowed pieces grouped 0.181, also not
    confirmed.
  - The 42 / 38: pooled false links 0.002 / 0.008; d_R coverage 0.026 / 0.018; lit and shadowed pieces grouped
    0.071 / 0.147.
- **Part 3, anchor demand** (pieces at their median, all 80):
  - Pick: D1 median 0.043, p90 0.466; flattening reference 0.044 / 0.344.
  - Pick's lit–shadow groups: D1 0.111, flattening reference 0.075 (4,519 pieces).
  - Phase 8k's best under the same measure: D1 0.043 / 0.553. Witness-only: 0.041 / 0.469. D2's recorded figure was
    0.39 / 1.03.
- **Part 4, annotation queue** (generated, nothing labelled):
  - 150 piece pairs from 46 train images (75 linked of 383 available, 75 near of 15,846), shuffled.
  - The crops show both pieces, outlined, with their surroundings. queue.csv has an empty label column; key.csv
    holds the decisions.
- **[flag, mine]** Stage 2 does what it should: lit–shadow joins are now witnessed, validated and non-chaining. But
  coverage of distant same-material pairs is capped by stage 1: complete linkage still splits a material into many
  small same-light clusters (13,068 clusters for 71k pieces), and distant pairs fall in different clusters.
  - The queue labels will show whether the stage-2 decisions are right, before the stage-1 thresholds are loosened.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8m/, not in git; groups in groups/<config>/, queue in queue/):
  - `score.json`: `55ca91f03d768b2ebbcdac91a24d93c7f826674220ec96ead3570116e7dddfee`
  - `score.md`: `3868653e1f7f23859e6a34bacca976156ac6a9b3919cf0f3a4e6321761943ccb`
  - `marks_v5/manifest.json`: `ebec33b222e941b2708063f731853ab229ba2c62cdb77190ab5950e1a267c20f`
  - `part1_2.json`: `69154c60a31937715b66cc431f377f510ec4f27d1e53dec20cac0ec615c113e6`
  - `part1_2.md`: `92db424bf458f320cb1bfb9a9fb467047f8933d4004be92053d51687147ecc1c`
  - `records.json`: `98d5598b9f2f7020263a85e92468cb3fa535e7908854b90f3a0978770f1e0d30`
  - `part3.json`: `3344c9f2ab93ffc786d1562da68ac0fded0d3bcf3d03ddf476dd6207ef345f89`
  - `part3.md`: `eb704e0e8e5ba994a9814462b02f4f6915879b6952edc1ae6398cc9be631d4fd`
  - `queue/info.json`: `657bf17331cd45affcdac7ab1dfdadd3e0b917d8e7d2ca9aa1c6ac8afbc78edf`
    (queue.csv `ba95e96e2f4e17cf832c4a730078737985253228d28b86cd2346fafe954bf712`, key.csv
    `4262aea37e567ba0fa849918fb69c0ceed3f6d25ade27fb115a95a64e522fa71`)

## 2026-11-30: Phase 8n (parallel): optimum overlay, val Split per image, the taiwei_cui_084 diagnostic, labelling pages (branch prep-8n; nothing adopted, nothing labelled)

- **Scope:** three owner tasks from existing outputs only, with no new experiments. Definitions were registered in
  METRICS.md "Phase 8n (parallel)" before any error, pass/fail or Split value was computed.
- **Main-checkout write (owner-approved):** the owner paused the GPU session so that maps.html could be rebuilt in place.
  - Changed: main training/tools/report_first_run.py, adding the second overlay and the per-image Split. The change
    is left uncommitted on the main branch training, for the owner.
  - Rebuild: training/outputs/report_first_run/, using the grader env, CPU only, taskset 0–3.
  - Unchanged: numbers.json (`6fac8b006e99b82b0d1ca2e5adaca5751999724fd4b8ae5aff8336ff30512140`) and tables.md
    (`e5f3b06e46e94e0e20b2aab5fecc0eae193933546db5a30c526fd462ad8c2ff9`) came out byte-identical to the hashes
    recorded for the first-run report.
  - New maps.html: 15,950,764 bytes, `56c9faad64b65c9e280beea7f52a3399bfe94c2945770a08b350f3270454a2c4`. The previous
    version was 15,493,027 bytes, `f9480a57…`.
  - New per_image_split.json `a7a5e83267f54da1306cd34b188f6bcebb82bed03a5f09dc1ef875266009c875` and per_image_split.md
    `865f053ce64727c4c8a58cbf698757f9fe7a90d2db203d639f872f3546bdc0c0`.
  - Nothing else in the main checkout was written. report.md is untouched.
- **Task 1, the optimum overlay:**
  - Every drawn pair's exclusions at τ* agree between the network and the optimum (the build checks this).
  - On taiwei_cui_084, the overlays draw 90/97 (network) and 60/97 (optimum) shadow pairs as failing.
- **Task 2, val Split per image** (pooled → per-image, τ*):

  | Method | val | val without 084 |
  |---|---|---|
  | Network | 0.570 → 0.556 [0.448, 0.661] | 0.537 → 0.547 |
  | Optimum | 0.387 → 0.382 | 0.376 → 0.379 |
  | All-in-R | 0.500 → 0.500 | 0.500 → 0.500 |

  - At τ 0.10: network 0.881 → 0.879, optimum 0.678 → 0.693.
  - baskar_akilan_056 is left out of every per-image average: it has no eligible shadow pair.
- **Task 2, the taiwei_cui_084 diagnostic** (outputs/phase8n/diag084/; the reproduction check against numbers.json
  passed):
  - The groups reproduce the owner's counts: 51 / 33 / 6 / 7.
  - **Upper rail line (51):**
    - Network fails 51/51 and optimum 48/51 at τ*; median E is 1.85 / 1.63.
    - 44/51 touch a 5% material contour, 43 touch a region boundary, and only 18 share a merged region.
    - In the crops, the lit end sits on the grey concrete ledge above the dark line, and the other end on the blue
      paint.
    - **Correction (2026-11-30):** the statement above is wrong.
      - What is true: on all 51 upper-rail-line pairs, the lit end (A) is on lit blue paint and the dark end (B) is
        inside the thin dark line. Neither end is on the ledge.
      - Source: the training branch's DECISIONS.md entry "2026-11-30: Correction check of taiwei_cui_084's
        upper-rail-line pairs" (training/tools/check084_groups.py, commits 12b8ff6, 5f49763 and aa0d345), which
        measured each patch against local lit-paint, dark-blue and ledge references:
        - all 51 A patches are 9 lit-paint pixels with no ledge pixel;
        - all 51 B patches are nearest the dark-blue reference (2 of them contain 1 and 2 ledge pixels);
        - no patch touches the rail tube.
      - The original text is kept as written; only this note was added. The counts in this entry and in diag084's
        outputs are unchanged.
      - The two rail counts differ. This entry's "6 upper-line pairs touch the rail" counts patches within the 3 × 3
        neighbourhood of a hand-traced mask accurate to about ±3 px; it is not overlap with the tube. The check084
        entry finds no patch on the tube.
  - **Lower rail band (33):**
    - Network fails 33/33 and optimum 7/33; median E is 0.50 / 0.13.
    - 4 touch a 5% material contour; 16 share a merged region.
    - Both ends are on blue paint, either side of the rail's shadow band.
  - **Wall cast shadow (6):** network fails 6/6, optimum 5/6.
  - **Steps (7):** both pass 7/7 at τ*.
  - **Rail contact:** no endpoint patch overlaps either rail tube except 6 upper-line pairs.
- **Task 3, labelling pages** (tools/label_pages.py; generated only):
  - phase8j/annotation_queue/label.html: 36.5 MB, `b5becd1bf0fbc7921454249d79c4166343fd6f0c62266e4146cde9625229d73c`.
  - phase8m/queue/label.html: 41.7 MB, `b94127f34ca649b672687e5741bdcedc4eb07b5d2910ec878d0040cb094467b8`.
  - Both are self-contained, with base64 images.
  - The 8j crops' score header strip is removed before embedding.
  - key.csv was never read.
  - Export keeps each queue's own columns. The 8m export appends a notes column.
- **Outputs** (SHA-256; under edge_pipeline/outputs/phase8n/diag084/, not in git):
  - `pairs.csv`: `b7fe50cc60630075c933edbdda04ee4e8f5ceba6aeb248b6abb642f529060202`
  - `summary.json`: `b63a673cb9cb2e004ce49f5961fc8a833f1a8d5ec6f7faffe436e1e58ffac575`
  - `summary.md`: `9f056ee0fb2e0ce4cba83c026939f3b988e27da40535ea16c20e77c57f880491`
  - `crop_upper.png`: `00dc762a1798ecae742a550112d0b68987e0527a5cdaef9c131573ac0ed9dd25`
  - `crop_lower.png`: `b7b6fa74c774a9687613b3d4b7170c7960db5e87eda80e44005b0262dd634e7e`
- **Pending:** when exported label CSVs come back, the labelling protocol is registered in METRICS.md before any
  labelled computation uses them.
  - **Done since (2026-11-30, branch training):** main METRICS.md "Owner labels of the two annotation queues", commit
    421d925.

## 2026-12-01: Phase 8o (parallel): θ as score features: scope and registration (recorded before the first labelled computation)

- **Owner request:**
  - two label-free contour features:
    - θ, the angle between the contour's median log-RGB step and n;
    - z⊥, the step's off-n component over the noise model;
  - a redundancy check against the faint-material-evidence feature;
  - both features added to the frozen method's contour score and to the deployable Phase 8j score, each refitted
    under its own protocol;
  - evaluation on pairs and on the owner's 200 labelled hard contours, clutter and non-clutter apart;
  - the 8j qualification bar. Nothing is adopted.
- **Registered** in METRICS.md "Phase 8o (parallel)" before any labelled computation.
- **Readings of the request (mine, flagged in the registration):**
  - **Faint material evidence:** no feature has that name. Taken as D, the median mat.fine_D over the contour, the
    scores' only material-detector feature.
  - **The two scores:**
    - "The frozen method's score" is configuration 3's contour score: phase8f v1 trees, outputs/phase8f/cscores.
    - "The deployable Phase 8j score" is the adopted base-plus score: v1 + seg_bshare, seg_sides,
      outputs/phase8j/cscores.
    - Both are fitted under the 8f protocol, so "its own protocol" is the same fold scheme for both. Phase 8j's later
      score v4 (pooled CV, with PiDiNet) was never adopted, and is not refitted here.
  - **Clutter proxy:** the walkthrough's raw-step density (QUEUE item 10), registered for pairs, applied to contours.
    - The primary top decile is taken over the 200 labelled contours, as the walkthrough took it over its set.
    - A secondary decile, over all train contours, is also reported.
  - **Qualification:** the 8j addendum-2 bar per score: val recall at the out-of-fold 5% mark ≥ the baseline + 0.05,
    with the realised val shadow FPR in [0.035, 0.065].
- **Reproduction gates** before any with-θ number is read:
  - the frozen baseline's out-of-fold AUC and thresholds equal phase8f choice.json;
  - the deployable baseline's thresholds equal phase8j cscores;
  - both baselines' contour logits equal their caches on all 80 images.
- **Isolation:** branch prep-8o from prep-8n; CPU only (12 workers, 1 thread each); nothing the GPU session reads is
  touched; the main checkout is only read.

## 2026-12-01: Phase 8o (parallel): θ as score features: results (branch prep-8o; nothing qualifies; nothing adopted)

- **Gates pass.**
  - Frozen baseline: out-of-fold AUC 0.84165, equal to choice.json; thresholds equal.
  - Deployable baseline: thresholds equal to phase8j cscores.
  - Both baselines' contour logits equal their caches on all 80 images (max |Δ| 0).
  - The refitted baseline models are byte-identical to the recorded ones: frozen `d9760b87…`, deployable `9532d569…`.
  - On the 200 labelled contours, the frozen baseline gives AUC 0.512 and 10/84 material at the 5% mark, as the main
    session's owner-labels analysis recorded.
- **Features:** 22,137 of 24,945 contours have θ and z⊥. The others have fewer than 20 strip pixels on a side.
- **Part 1, redundancy with D (Spearman; contours):**
  - θ: 0.60 overall [0.57, 0.63] (the 42 0.60, the 38 0.60), and 0.70 on lightness-like material contours
    [0.63, 0.75]. At pair level, 0.73 on lightness-like m pairs and 0.61 on shadow pairs.
  - z⊥: 0.24 [0.18, 0.31] overall, and 0.28 on lightness-like material contours.
  - **Reading (mine):** θ carries much of what D already carries; z⊥ much less.
- **Part 2, refits** (lightness-like m vs shadow pairs; marks are the out-of-fold train 1% / 5% shadow quantiles):

  | Score | Split | AUC: base → with θ | Recall at 5%: base → with θ |
  |---|---|---|---|
  | Frozen | train OOF | 0.842 → 0.848 | 0.300 → 0.292 |
  | Frozen | val | 0.815 → 0.831 | 0.251 → 0.234 (gain −0.017 [−0.040, +0.007]) |
  | Frozen | val without 084 | 0.838 → 0.852 | 0.250 → 0.233 |
  | Deployable | train OOF | 0.868 → 0.874 | 0.395 → 0.389 |
  | Deployable | val | 0.835 → 0.849 | 0.347 → 0.340 (gain −0.007 [−0.048, +0.045]) |
  | Deployable | val without 084 | 0.868 → 0.886 | 0.344 → 0.330 |

  - The 42 / the 38: frozen 0.278 → 0.271 / 0.318 → 0.302; deployable 0.384 → 0.373 / 0.385 → 0.391.
  - Recall at 1% falls with θ: frozen train 0.103 → 0.071; deployable 0.133 → 0.113.
  - θ is the second most important feature in both full models: frozen 0.205, deployable 0.180, after match.
  - **Reading (mine):** θ adds a little overall ranking, but no reach at the marks. The highest-scoring part of the
    ranking is unchanged or worse.
- **Part 2b, the 200 labelled contours** (84 material, 62 shadow, 23 both, 31 unsure; selection caveat as registered):

  | Model | AUC, material vs shadow | Material / shadow / both at the 5% mark |
  |---|---|---|
  | Frozen baseline | 0.512 [0.417, 0.614] | 10/84, 5/62, 0/23 |
  | Frozen + θ | 0.514 [0.416, 0.603] | 17/84, 6/62, 3/23 |
  | Deployable baseline | 0.551 [0.474, 0.629] | 0/84 (by construction) |
  | Deployable + θ | 0.567 [0.468, 0.655] | 1/84, 0/62 |

  - Nothing reaches the 1% mark under any model.
  - **Frozen + θ:** the logits rise overall (median material 0.32 → 0.58, shadow 0.29 → 0.45). Its 7 extra material
    contours come with 1 shadow and 3 both, so separation does not improve.
  - **Cluttered** (primary decile: 6 material and 10 shadow; secondary: 4 and 9) is too small to read: AUCs 0.50–0.72,
    with CIs spanning 0–1.
  - **Not cluttered:** frozen 0.508 → 0.501, deployable 0.540 → 0.577.
  - **The 42's images:** frozen 0.506 → 0.535, deployable 0.564 → 0.517. **The 38's:** frozen 0.516 → 0.497,
    deployable 0.548 → 0.629.
- **Part 3:** neither score qualifies.
  - Frozen: val gain −0.017, FPR 0.041.
  - Deployable: val gain −0.007, FPR 0.053.
  - The same holds without taiwei_cui_084: −0.017 and −0.014.
- **Outputs** (SHA-256; edge_pipeline/outputs/phase8o/, not in git):
  - `results.json`: `f15b196e32015f4c9fe8f6d1485386511c158ad361434a59989f8bd5a8a2bc54`
  - `results.md`: `9b9b1d86b62378e39b18ff4e697389d4abb82a29a80ff5bb30667cd55629d972`
  - `labelled_scores.csv`: `fe26af35826bb9a8ab07b1776fe62064c738cc803364160284ac2e92c02f7df3`
  - `features/manifest.json`: `392c331989d6006ec743d4f6b9309c0018c74b6c3c66c054d496d9f8223120e3`
  - `model_frozen_theta.json`: `ae6d15c2de5212758b8ac0ae8dc5895109893dd245b46623da78d5f4b2dc1e08`
  - `model_deployable_theta.json`: `7fef2b41c8e714994cb0fefe246412abdd430a2907b18b9f0fbebc96da1abd82`

## 2026-12-01: Phase 8p (parallel): colour identifiability of lightness-like material edges on the hard slice: scope and registration (recorded before the first labelled computation)

- **Owner request:** test whether, under BIDR, a neutral material step (along grey) and a shadow step (on the curve
  from the 1/(1 + S) tangent to the 1/S tangent, chord n) are separable in colour on the hard slice, given the ISD's
  uncertainty.
  - New contour scores: m_sector, m_chord, |z_c| and combined.
  - Baselines: frozen, 8j, θ and |d⊥|.
  - The decision rule is registered verbatim: COLOUR WORTH MORE WORK or COLOUR AT CEILING.
- **Registered** in METRICS.md "Phase 8p (parallel)" before any labelled computation.
- **Readings (mine, flagged in the registration):**
  - **Branch:** prep-8p from prep-8o. The task named prep-8o, which already holds Phase 8o; prep-8o contains prep-8n.
  - **σ_n with ≥ 2 pairs:** the per-pair RMS angle to the image's n (dispersion), not the SE of the mean.
  - **Angles:** φ_lit and φ_umbra are in-plane angles, atan2(·ê, ·ĝ), like ψ. Their out-of-plane angle is reported.
  - **Sides:** the 8j / 8f Q2 patches (9 × 9 boxes at the dark centre 12 px down the L4 gradient, and at its mirror),
    without the features' darkening-point filter, which would select against chromatic steps.
  - **θ in the rule:** the Phase 8o formula on this phase's Δ and image n. Phase 8o's own feature is reported for
    reference.
  - **"Pooled over all 80":** all labelled contours. The 200 lie on train images only.
  - **"The gain has the same sign":** positive on both the 42 and the 38.
  - **Clutter:** Phase 8o Part 2b's registered proxy, primary decile over the 200.
- **Isolation:** CPU only. No decomposition runs. The frozen detector and its consumers are not touched. The main
  checkout is only read.

## 2026-12-01: Phase 8p (parallel): colour identifiability: results (branch prep-8p): COLOUR AT CEILING

- **Verdict: COLOUR AT CEILING.**
  - The best new score on non-clutter contours is combined, with AUC 0.628, 90% CI [0.540, 0.716].
  - It fails the AUC ≥ 0.65 condition and the lower bound > 0.55 condition.
  - It passes the other two: it beats θ by +0.058 [−0.013, +0.132], and the gain is positive on both the 42 (+0.054)
    and the 38 (+0.090).
- **Checks:**
  - Registration was committed before any labelled computation: 5872098.
  - The frozen and 8j logits of the 200 labelled contours equal Phase 8o's labelled_scores.csv (max |Δ| 0). The
    clutter flags are equal too.
  - Unit tests check the BIDR identities: S from N, φ_lit < α < φ_umbra, shadow steps on the curve give
    φ_chord = ψ, and full depth gives ψ = α.
- **Step 1, smoke test** (taiwei_cui_102, visaria_keval_018, adke_neel_094): nothing looked wrong, so the run went on.
  - S is 0.11–0.43, with blue highest.
  - The curve ends exactly at N.
  - Every Δ has a positive grey component, within N's scale.
  - visaria_keval_018 has σ_n = 7.0° against a sector of 0.8°–4.5°.
- **Data:** 24,945 contours. 24,302 have every new score. 2 images have no i pairs (amir_adnan_069, baskar_akilan_056)
  and 1 has a single pair (bootstrap σ_n). No image has an undefined S.
  - Bright and dark sides swapped on 126 contours.
  - The 8f darkening-point filter would have changed 149 contours.
- **Evaluated:** 83 material and 61 shadow contours on 45 images. 1 material and 1 shadow contour lie on amir_adnan_069,
  which has no n. Both (23) and unsure (31) are not compared.
- **Table 2, per image** (median [p10, p90], degrees):

  | Quantity | The 42 | The 38 | All |
  |---|---|---|---|
  | α | 6.5 [3.0, 9.7] | 5.9 [1.8, 10.3] | 6.0 [2.5, 10.0] |
  | φ_lit | 2.6 [1.0, 4.8] | 2.3 [0.6, 4.5] | 2.5 [0.8, 4.7] |
  | φ_umbra | 11.3 [5.7, 17.0] | 11.3 [3.9, 20.0] | 11.3 [4.6, 18.3] |
  | α − φ_lit | 3.3 [1.6, 5.3] | 3.2 [1.1, 6.2] | 3.3 [1.3, 5.6] |
  | σ_n | 3.1 [1.6, 5.6] | 1.6 [0.7, 3.3] | 2.4 [0.8, 5.3] |

  - Out of plane: the lit tangent ≤ 0.5°, the umbra tangent ≤ 2.9°.
  - α < 5° on 33 images: 19 of the 42 and 14 of the 38.
  - **Reading (mine):** the hypothesis holds at image level. The gap between grey and the shadow sector's grey-side
    edge (α − φ_lit, median 3.3°) is the size of the ISD uncertainty (σ_n, median 2.4°).
- **Table 3, curve check on labelled shadows** (n 61):
  - **Spearman ψ vs depth fraction:** −0.18 (the 42 −0.05, the 38 −0.32). The positive prediction fails.
  - **Inside [φ_lit − 2σ_ψ, φ_umbra + 2σ_ψ]:** 53/61 = 0.87, with 5 below and 3 above.
  - **z_c:** mean +0.25, SD 1.14, so the out-of-plane noise model is about right.
  - **m_chord:** mean −0.00, SD 2.47, so the in-plane spread is about 2.5× the model's.
  - Median σ_ψ 3.6°, of which se_ψ 1.7°.
- **Table 4, resolvable (combined ≥ 2) labelled material contours:** 28/83 = 0.34. Shadows, for reference: 9/61 = 0.15.
  - **Not cluttered:** the 42 17/49, the 38 10/28.
  - **Cluttered:** the 42 1/4, the 38 0/2.
  - **By α:** 8/30 (0.27) at α < 5°, 20/53 (0.38) at α ≥ 5°.
  - Of the 27 resolvable non-clutter contours, 20 pass via |z_c| (out of plane) and 12 via m_sector.
- **Table 5, AUC** (material vs shadow; 90% CI):

  | Subset | m_sector | m_chord | \|z_c\| | combined | frozen | 8j | θ | \|d⊥\| | θ_8o (ref.) |
  |---|---|---|---|---|---|---|---|---|---|
  | Pooled (83 / 61) | 0.504 | 0.495 | 0.616 | 0.617 | 0.519 | 0.545 | 0.583 | 0.590 | 0.672 |
  | Not cluttered (77 / 51) | 0.491 | 0.484 | 0.612 | 0.628 [0.540, 0.716] | 0.516 | 0.533 | 0.570 [0.460, 0.679] | 0.590 | 0.674 |
  | Cluttered (6 / 10) | 0.733 | 0.683 | 0.633 | 0.533 | 0.667 | 0.667 | 0.733 | 0.583 | 0.767 |
  | The 42 (53 / 30) | 0.536 | 0.545 | 0.542 | 0.564 | 0.506 | 0.564 | 0.525 | 0.573 | 0.691 |
  | The 38 (30 / 31) | 0.446 | 0.426 | 0.713 | 0.684 | 0.537 | 0.534 | 0.635 | 0.600 | 0.656 |
  | α < 5° (30 / 19) | 0.389 | 0.407 | 0.707 | 0.696 | 0.470 | 0.581 | 0.582 | 0.653 | 0.568 |
  | α ≥ 5° (53 / 42) | 0.549 | 0.527 | 0.573 | 0.596 | 0.546 | 0.532 | 0.597 | 0.565 | 0.742 |

  - The cluttered bin has CIs spanning roughly 0.2–1.0, too small to read.
  - The full CIs are in results.md.
- **Readings (mine):**
  - **The in-plane (grey vs sector) cue carries nothing.** m_sector and m_chord are at chance (0.49), and below chance at
    α < 5°. On this slice, shadows are as often below φ_lit as material is: the smoke images show shadows at ψ ≈ 0
    with φ_lit 1.9°.
  - **What there is comes from the out-of-plane |z_c|.** It is chromatic content, mostly on the 38 and at α < 5°.
  - **θ_8o, reported for reference only, is the strongest score: 0.674 non-clutter.** It uses 3–12 px strip medians and
    the contour's bundle ISD. The new scores beat this phase's θ (the registered comparator) but not θ_8o. The verdict
    is the same either way.
  - **Crops:** the top "material" contours include visaria_keval_094's roofline against sky, a strong colour step, not
    a lightness-like one. The top "shadow" (acharya_mrudula_101 c234) is a mortar line: the Q2 patches 8–16 px out
    land on grey mortar on one side and red brick on the other. The side sampling picks up neighbouring material,
    which puts colour on the shadow steps.
- **Amendment 1 (registered at 8cff6d9, after steps 1–6 were read; outside the rule):** the Spearman correlation of ψ
  with dark-side mean log intensity on labelled material contours. The prediction was negative.
  - **Pooled:** −0.210 [−0.360, −0.044] (n 83, 40 images).
  - **Not cluttered:** −0.185 [−0.341, −0.003].
  - **Cluttered:** +0.429 [−0.636, +1.000] (n 6).
  - **The 42:** −0.187 [−0.377, +0.017]. **The 38:** −0.201 [−0.479, +0.158].
  - The sign matches the prediction everywhere except the 6-contour cluttered bin. The 90% CI excludes 0 only when
    pooled and in the not-cluttered bin.
- **Code:** `edge_pipeline/colour_8p.py`, `tools/phase8p.py`, `tools/phase8p_plot.py` and `tests/test_phase8p.py` (7
  pass). The figure is drawn with geometry/dedicated/.venv, read-only, because matplotlib is not in the metrics env.
- **Outputs** (SHA-256; edge_pipeline/outputs/phase8p/, not in git):
  - `results.json`: `40070d9cafc8f696ffe248fd959a2f3e66923995b6c688cfcb1529d4407ab97e`
  - `results.md`: `0cda708e7c206d546349f9089160da3857ff3bfe89ff3566e84c66bf14069323`
  - `labelled.csv`: `0ba2756e808c0d1bac2e33067259e720fb7afa445aa6b3367dc9ad59558c7de8`
  - `features/manifest.json`: `8a4f798f7cf37fb2a300fca021962c45a5c88199daca6166bd42d048acfeaf21`
  - `images.json`: `7e7516a7deb1973dcc24fc6e6d8bbb50f247826b1d5bdd239203c7445d6cfed7`
  - `smoke/plane.png`: `2744278ac096e7058118cb54975568f0bc57f05e8dbd78632447fdcec149cd84`
  - `smoke/smoke.json`: `902abe4945ad0055d811a37f25eb5051b78c24f033c3cd5611303c9b2166e999`
  - `crops/material_1_visaria_keval_094_c1600.png`: `c26c91c64d1433d6c515d51ce01de61426c428616e2d67f156e46339861f6b70`
  - `crops/material_2_visaria_keval_094_c38.png`: `b89c1bfd08217b6b7948daddbde6e247736d40dc096bc2f9ffd59b0dc9109a4a`
  - `crops/material_3_acharya_mrudula_073_c322.png`: `b6258c847d8771dbba62f3c4d8cd2eec2a1bafaa4936d2982a4f596dea6d51fc`
  - `crops/material_4_adke_neel_099_c204.png`: `74b39f5ab233b71eaba90d0076547ad5d45bf998eea741accf3766ef4d9f01b5`
  - `crops/material_5_visaria_keval_094_c2200.png`: `1895d325920a135e767cc06d66b7e2e3951c9a051e82308691f4ded932bdba5e`
  - `crops/shadow_1_acharya_mrudula_101_c234.png`: `eadb3e49d064f64e3ad3b6eb8c105ff636aa3e705c4b80fc60d46746ae9ebf3a`
  - `crops/shadow_2_taiwei_cui_102_c4668.png`: `5449b2f99cf6b02da2e331527205f063c7ebddb9765455cda287ed6e92cb8905`
  - `crops/shadow_3_acharya_mrudula_113_c1097.png`: `eca6fb5b58580e3bf9f6602e4afdfcb01ee2a744ac1ca86ca381494a5b85737c`
  - `crops/shadow_4_taiwei_cui_102_c1991.png`: `ee7370e011746e174a2122863d5f1dd9ee8182d1d4ad441303bb57bd7fe4af77`
  - `crops/shadow_5_taiwei_cui_071_c817.png`: `355cc533f656817f13cd956e5ae7d3398f437c3016dc402b8e889a6fb1bbe8dd`

## 2026-12-01: Phase 8q (parallel): are false merges at lightness-like material edges direct or chained? Scope and registration (recorded before any computation)

- **Owner request:** for configuration 3's false merges at lightness-like material edges:
  - the merge path between the units on the edge's two sides;
  - direct (one link across the edge) against chained (two or more links);
  - whether chains pass through thin units (Lightbrush's seed-size-1 criterion);
  - the decision rule, registered verbatim: merge hygiene next, or not.
- **Registered** in METRICS.md "Phase 8q (parallel)" before any computation.
- **Readings (mine, flagged in the registration):**
  - **The report that gave 85–88%:** Phase 5's lightness-like share of m false merges, 0.847 / 0.879 on the 42 / the
    38 (tools/phase5_sizing.py, on regions v1). Its definition is applied unchanged to configuration 3's s2, behind a
    reproduction gate on regions v1.
  - **The merge graph:** the bundles keep the RAG and GAEC's merge log, so no merge order is reconstructed by
    re-running the builder. The registered gate replays the log against s2.
  - **The two sides:** the S1 units just outside the pair's ±2 px edge zone along the segment, not the end units. A
    unit between an end and the edge, on the same side, would otherwise count as a chain link.
  - **The builder's uniformity tolerance:** the appearance test D_μ < lo (s_uv > 0) on single pixels, not the S1
    marker depth h.
  - **The rule** reads |s(4)|-weighted shares on train, with every class in the denominator, S1-level included.
  - **Clutter:** the walkthrough's pair proxy (QUEUE item 10). Its decile is retaken over every v1.1 pair of the 80,
    because the walkthrough's cuts were over its own 10- and 15-image sets.
- **Branch:** prep-8q from prep-8p (90f87ad), made in place in this worktree after Phase 8p's results commit. No file
  changed.
- **Isolation:** CPU only. No decomposition runs. The frozen detector and its consumers are only read. The main
  checkout is only read (configuration 3's frozen-cap optima, for the full-leak bins of the smoke-test choice).

## 2026-12-01: Phase 8q (parallel): results: configuration 3's false merges at lightness-like edges are direct or S1-level, almost never chained; NOT MERGE HYGIENE (branch prep-8q)

- **Gates (all 80):**
  - **A, the definition:** pass. On regions v1, fm and cls equal Phase 5's records.json for all m pairs (0
    mismatches). The lightness-like share of m false merges reproduces sizing.json exactly: 0.8469186214563151 /
    0.8792335760675536.
  - **B, the merge log:** pass on all 80. Replaying region/merge_log reproduces region/s2, and every logged pair is
    adjacent at its step. The merge graph is recovered from the bundles, with no rebuild.
  - **C, clutter:** 1,963 of 1,964 shared pairs equal the walkthrough's cached values. The one mismatch
    (acharya_mrudula_039, t 1794275150163, a b pair) is v1.1's only moved pair (desc_source "fresh (moved)"), so its
    segment differs.
    - **Reading (mine, made after a 2-image debug run and before any result was read):** gate C does not compare moved
      pairs. Strictly by t, the gate fails on that one pair. The clutter split is kept.
- **Context:** configuration 3's own lightness-like share of m false merges is 0.852 (565 of 716) on the 42 and 0.895
  (149 of 187) on the 38. Phase 5's figure carries over to configuration 3.
- **Step 1, smoke test:** the three train images with the most full-leak m pairs at τ\*, among those with lightness-like
  false merges:
  - baskar_akilan_047: 36 full leaks; 61 false merges, 51 direct and 10 S1-level;
  - acharya_mrudula_076: 27; 50, of which 28 direct, 21 S1-level and 1 off-region;
  - taiwei_cui_071: 11; 17, of which 6 direct and 11 S1-level.
  - No chain on any of the three. The overlays show direct joins across crosswalk-paint / asphalt and similar
    neutral steps, and S1 units that span worn paint.
  - Full-leak bins: configuration 3 at cap 20,000. The pooled train m bins (168 / 212 / 215 / 44 / 212) equal Part M's
    iters_cfg3.json at cap 20,000.
- **Step 2** (|s(4)|-weighted [95% image-bootstrap CI]; counts in brackets):

  | Split | n | S1-level | Direct | One link elsewhere | Chained | Off-region |
  |---|---|---|---|---|---|---|
  | Train (60 images) | 589 | 0.371 [0.275, 0.499] (298) | 0.602 [0.460, 0.709] (271) | 0.005 (2) | 0.001 [0.000, 0.003] (1) | 0.022 (17) |
  | Train, the 42 | 480 | 0.358 | 0.612 | 0.006 | 0.001 | 0.023 |
  | Train, the 38 | 109 | 0.422 | 0.560 | 0 | 0 | 0.018 |
  | Val (20) | 125 | 0.298 [0.144, 0.561] (58) | 0.658 [0.397, 0.803] (61) | 0.029 (1) | 0 | 0.015 (5) |
  | Val without taiwei_cui_084 | 124 | 0.298 | 0.658 | 0.029 | 0 | 0.015 |
  | Val, the 42 / the 38 | 85 / 40 | 0.324 / 0.247 | 0.613 / 0.747 | 0.043 / 0 | 0 / 0 | 0.020 / 0.006 |

  - **Path length on train** (weighted / counts): 0 links 0.379 / 0.521; 1 link 0.620 / 0.477; 2 links 0.001 / 0.002;
    none longer.
  - **The one chain:** taiwei_cui_097 (train), 2 links through unit 403 (985 px), which is not thin. So the share of
    chains through a thin unit is 0 of 1, under all three variants.
  - **Thin units:** 2,726 of 71,462 S1 units (3.8%). Only 1 is shape-thin (no 2 × 2 block at all), as min_marker_area
    16 implies. A side unit is thin in 0.07% of train false merges (weighted).
  - **Clutter** (primary decile cut 0.0909 over all v1.1 pairs of the 80; secondary 0.0965):
    - train cluttered (68): S1-level 0.471, direct 0.513, chained 0;
    - train not cluttered (521): S1-level 0.348, direct 0.622, chained 0.001;
    - val cluttered (16): direct 0.927. The secondary decile gives the same picture.
- **Verdict (registered rule, train, weighted): NOT MERGE HYGIENE.**
  - Chained is 0.001 against the ≥ 0.50 bar, and the thin share of chained is 0 against ≥ 0.5. Counts agree (0.002;
    0), so no flag.
- **Reading (mine, not part of the rule):**
  - About 60% of these false merges are one contraction across the edge itself. That is the merge-side target.
  - About 37% weighted (51% by count) are already one S1 unit before any merge. No merge-side change, hygiene or
    detection, can separate those. They need the S1 surface f, or its markers, to see the edge.
- **Outputs** (SHA-256; edge_pipeline/outputs/phase8q/, not in git):
  - `gates.json`: `053fe180db05aee396dfa4975fdf5d16a98f239d6ebaabb04ab22c8ab178f83c`
  - `gates_records.json`: `c51bf39c0560f88efc4d733dae257d084fa0359ebc239474a5f1098ea19f6ee7`
  - `leaks.json`: `cd006a797c052157b627ece4b274af408d99d85ca0e981ed747a7ddabb864065`
  - `records.json`: `4acc5031f27f10e5b3c0ccf42b62ef797bbfe4b9ce7a247db7c7740c0cc81ec9`
  - `summary.json`: `6c4b427b0b6344f4b6275436a4c38b34894716cb7ab3a6b24b531c601fc46fbb`
  - `smoke/smoke.json`: `12834efbf8bd316b62b03f3f6c0c49a2505984bec0ea97e12f8aa327e73aaebc`
  - `smoke/baskar_akilan_047_overlay.png`: `65ffec6b795cf2d4db36938754230c49654557396066c6d7196ec2c6dfb97736`
  - `smoke/acharya_mrudula_076_overlay.png`: `fc3de6e10d77161539db23cd2d1382b8d53e8384642c4c53cb127e086f7f982b`
  - `smoke/taiwei_cui_071_overlay.png`: `dd230ba48b26afb200c55dcd95cd5d9a125b092d4ddbbc9f2587c6256ace8249`

## 2026-12-01: Phase 8r (parallel): why Phase 8o's θ beats θ on Phase 8p's step: scope and registration (recorded before any labelled computation)

- **Owner request:** find which measurement factor makes Phase 8o's θ (AUC 0.674 not cluttered) beat Phase 8p's θ
  (0.570). Decision rule: MEASUREMENT LEVER or NO LEVER, registered verbatim.
- **Step 0, Phase 8o's verdict on θ** (quoted from its 2026-12-01 results entry):
  - "## 2026-12-01: Phase 8o (parallel): θ as score features: results (branch prep-8o; nothing qualifies; nothing
    adopted)"
  - "**Reading (mine):** θ adds a little overall ranking, but no reach at the marks. The highest-scoring part of the
    ranking is unchanged or worse."
  - "**Part 3:** neither score qualifies. Frozen: val gain −0.017, FPR 0.041. Deployable: val gain −0.007, FPR 0.053.
    The same holds without taiwei_cui_084: −0.017 and −0.014."
  - **θ is not in configuration 3's score.** That score is phase8f's v1 trees (match, margin, r42, r82, peak, angle, D,
    dZ, length, nostep), not the 8j score. Its "angle" is the ISD's angle from grey at the Q2 points, not θ.
  - **Owner:** this task's payoff is the measurement, for features sharing the 8p-style sampling, not θ itself.
- **Owner decisions:**
  - **Contour set:** the 132 contours where both θs are defined (121 not cluttered). The 0.674 was on θ_8o's defined
    subset, which lacks 12 of Phase 8p's 144.
  - **Location:** a new worktree, codebase-prep-8r on branch prep-8r from prep-8p. Branch prep-8q and
    codebase-prep-8a were in use by another session's Phase 8q.
- **Registered** in METRICS.md "Phase 8r (parallel)":
  - five factors (N, STAT, DIST, SHAPE, SIDE) and the named pair DIST × SHAPE;
  - forward swaps as decision cells; reverse swaps and the darkening filter, report only;
  - parity gates;
  - the regions-v1 ISD statement: the ViT resize-512 map, in which a contour's own pixels are part of the input that
    predicts its n.
- **Isolation:** CPU only. The frozen detector and its consumers are not touched. The other session's checkout and
  branch are not touched.

## 2026-12-01: Phase 8r (parallel): why Phase 8o's θ beats θ on Phase 8p's step: results (branch prep-8r): NO LEVER

- **Verdict: NO LEVER.**
  - No single factor recovers ≥ 0.05 AUC of the gap on the 121 not-cluttered contours with a positive gain on both the
    42 and the 38.
  - The named pair, DIST × SHAPE, recovers +0.083 but is −0.030 on the 38.
- **Commits:** registration fec54b7, made before any labelled computation; results in this commit.
- **Step 1, parity: pass.**
  - The 8o recipe equals the cached θ_8o on all 132 (max |Δ| 0). Its AUC on the 121 is 0.6735 (71 material / 50
    shadow).
  - The 8p recipe equals Phase 8p's θ on all 144 (max |Δ| 0). Its AUC on the 144's not-cluttered contours is 0.5702.
  - With o = 12 and median-compare, the recomputed dark centres equal the Q2 cache's at all 879 points.
- **Contour-set component** (8p θ, the 144 → the 132):
  - **Not cluttered:** 0.570 → 0.567. **All:** 0.583 → 0.585. Negligible.
  - **The 12 excluded** (θ_8o undefined: fewer than 20 strip pixels on one side at 3–12 px):
    - 7 material and 5 shadow; 6 on the 42's images and 6 on the 38's;
    - 5 are cluttered: 1 material and 4 shadow.
- **The gap** (8o − 8p, not cluttered, the 132): +0.107 [+0.008, +0.212].
  - It sits almost wholly on the 42 (+0.194 [+0.071, +0.332]). On the 38 it is +0.020 [−0.116, +0.144].
- **Forward cells** (recovery = AUC(cell) − AUC(8p) on the 121; paired 90% CI):

  | Cell | AUC (121) | Recovery | Share of gap | The 42 | The 38 | Eligible |
  |---|---|---|---|---|---|---|
  | N (local n) | 0.558 | −0.008 [−0.036, +0.020] | −0.08 | −0.010 | −0.017 | yes |
  | STAT (median) | 0.568 | +0.001 [−0.039, +0.048] | 0.01 | +0.043 | −0.055 | yes |
  | DIST (near patches) | 0.607 | +0.040 [−0.024, +0.106] | 0.37 | +0.061 | +0.032 | yes |
  | SHAPE (far strips) | 0.530 | −0.044 [−0.171, +0.096] | — | +0.084 | −0.188 | no: undefined on 64 of 132 |
  | SIDE (gradient) | 0.565 | −0.002 [−0.039, +0.039] | −0.02 | +0.006 | −0.018 | yes |
  | DIST × SHAPE (near strips) | 0.649 | +0.083 [−0.012, +0.176] | 0.77 | +0.182 | −0.030 | yes |

- **Reverse cells** (loss against 8o's 0.674; report only):
  - image n −0.017; mean −0.009; near patches with gradient sides −0.004;
  - far strips −0.137 (defined on 68 of 132);
  - far patches with gradient sides −0.114 [−0.202, −0.037].
- **The regions-v1 ISD map, next to the N result** (as registered):
  - The bundle's isd is the frozen material detector's resize-512 ViT map (ViT_Patch2Patch_ver3, 16-px patches,
    global attention), normalised and resized back.
  - A contour's own pixels, and both its sides, are inside the input patch that predicts n at the contour.
  - Phase 8o's local n is this map's median over the contour's pixels.
  - Swapping it in for the image's n from lit-dark pairs changes the AUC by −0.008 forward and −0.017 in reverse. So
    the local, self-including n is not what makes 8o's θ better.
- **Prediction** (report only; N recovers the largest share): **does not hold.** N is about 0. The largest single
  factor is DIST.
- **Darkening filter** (report only): it changes the point set of 1 contour among both the 144 and the 132 (a shadow),
  and makes none undefined. ΔAUC is +0.000 in every bin.
- **Phase 8p's scores on the 132** (report only; the Phase 8p verdict is unchanged). Not cluttered:
  - combined 0.637 [0.544, 0.723];
  - |z_c| 0.622 [0.528, 0.710];
  - m_sector 0.506 [0.383, 0.617].
- **Readings (mine):**
  - **Side distance carries the gap.**
    - Moving 8p's patches from 12 px to 7.5 px out is the only single swap that helps on both groups (+0.040).
    - Near strips reach 77% of the gap, but only on the 42.
    - Pulling 8o's sides back out to 12 px removes most of its advantage (−0.114).
    - n source, statistic and side labelling each move the AUC by less than 0.01 pooled.
  - **The same-sign condition is hard to meet, because the gap itself barely exists on the 38** (+0.020).
  - **The 8–16 px strip band is mostly claimed by neighbouring step contours.** The median contour's thinner side has
    15 pixels, against 105 at 3–12 px, and 48 of the 144 have none at all. So far strips are not a usable recipe on
    this slice.
- **Step 3:** not triggered (NO LEVER). No feature list made.
- **Isolation audit** (owner request, mid-run):
  - prep-8q holds the other session's 78e641d and 11b05c9. No commit after prep-8p mixes the two tasks.
  - Both branches only add to METRICS.md and DECISIONS.md. A later merge will conflict where both appended, to be
    resolved by keeping both blocks.
  - Phase 8q's 9 recorded outputs match their SHA-256s. They were never written by this task. The read-only
    outputs/phase8q symlink that worktree setup mirrored into codebase-prep-8r was removed.
- **Code:** `edge_pipeline/theta_recipes_8r.py`, `tools/phase8r.py`.
- **Outputs** (SHA-256; edge_pipeline/outputs/phase8r/ in codebase-prep-8r, not in git):
  - `results.json`: `d49f4f69a244fd5b60421cb9f5f5277bac163ea7d8cfcf64d6c057468d80b6fd`
  - `results.md`: `5819c4786de00648e89e3b4c2e15fd72fcead46b21a1730dbe543b160ae39489`
  - `rows.csv`: `616a0af15ee0c7c788a99e3b12f13d9a0ee78469130c5b5feb3efcc33ddddae6`
  - `theta/manifest.json`: `822262efd0c0712171c5fa0a8396f2a94526fa300c4946ddf477144a5bb5c806`

## 2026-12-01: Correction to the Phase 8p results reading on α − φ_lit (add-on to the Phase 8p report)

- **The Phase 8p results entry** (2026-12-01, "colour identifiability: results") said, under Table 2, that the gap
  between grey and the shadow sector's grey-side edge was α − φ_lit, median 3.3°. That is wrong. The earlier entry
  stands unedited; this entry corrects it.
- **Corrected:**
  - **φ_lit** (median 2.5°) is the grey margin, the angle from grey to the lit-end tangent 1/(1 + S). It is set against
    σ_n (median 2.4°).
  - **α − φ_lit** (median 3.3°) is the distance from the lit tangent to the chord n.
- **Medians per image, stated separately** (degrees; Phase 8p images.json, label-free):

  | Group | φ_lit | α − φ_lit | σ_n |
  |---|---|---|---|
  | The 42 | 2.61 | 3.28 | 3.10 |
  | The 38 | 2.30 | 3.21 | 1.56 |
  | All | 2.51 | 3.26 | 2.37 |

- **The conclusion is unchanged:** the grey margin is the size of the ISD's uncertainty, as the hypothesis states.
  Phase 8p's verdict (COLOUR AT CEILING) does not change.
- The same medians are in Phase 8r's results.md, "Add-on to the Phase 8p report".

## 2026-12-02: Phase 8s (parallel): noise-matched texture continuity: scope and registration (recorded before the first labelled computation)

- **Owner request:** two texture-continuity statistics with explicit noise matching, against Phase 8l's tex_dist, on
  the labelled hard contours.
  - Statistic 1: the log ratio of noise-corrected high-pass variances.
  - Statistic 2: the chi-square distance between local-ternary-pattern histograms at a 2σ noise threshold.
  - Decision rule, registered verbatim: TEXTURE USABLE or TEXTURE NOT USABLE.
- **Location:** codebase-prep-8r, branch prep-8s from prep-8r (0f55e27).
  - prep-8s was free. No METRICS entry used the name, and nothing had touched that worktree since 2026-12-01.
  - The one busy peer session was running a Phase 7m batch in the main checkout.
- **Registered** in METRICS.md "Phase 8s (parallel)".
- **Readings (mine, flagged there):**
  - **"Linear raw data"** is the linear uint16 image. No camera raw exists, and the adapters' "raw" npz holds detector
    masks.
  - **"Flat patches":** 8 × 8 tiles in the lowest 20% of smoothed log-gradient within each intensity bin, with a plane
    removed before the variance is taken.
  - **"log I"** is the log of the channel mean, as in Phase 8l, with the per-channel fits combined.
  - **Noise subtraction** follows the request, without the high-pass noise gain. That gain, κ, is measured on flat tiles
    as a diagnostic.
  - **"Same sign"** means AUC > 0.5 on both groups' not-cluttered contours.
  - **"Coverage"** is the share of not-cluttered material contours.
- **Gates:**
  - Phase 8l's tex_dist must reproduce on every labelled contour.
  - Step 1 stops on any noise-fit residual above 30%.
- **Isolation:** CPU only, with modest worker counts while the peer's batch runs. The frozen detector and its
  consumers are not touched.
