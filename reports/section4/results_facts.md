# Results fact sheet (Section 4)

NOT COMPUTED marks items that needed new detector maps. The train+val map build (`reports/section4/build_maps_trainval.sh`) was stopped on 2026-11-20 at the owner's request. It had finished geom_v1_1 for all 80 images (`maps/geometry/stage_b/geom_v1_1/`) and 16 of 80 ISD maps; it never reached the raw step detector, the weight exports or the material edges.

**Scope**
- Train and val splits only. No test scoring: `run_metrics.py` was never given `--test`, so test images are not loaded (`metrics/run_metrics.py:166-176`). The wrapper refuses `--test` (`reports/section4/run_metrics_s4.py`).
- No existing code or output was modified. New files are all under `reports/section4/`.

**Snapshot**
- `reports/section4/annotations_snapshot/` is a copy of `metrics/annotations/` taken 2026-11-20T23:13:03-08:00. The newest source file is from 2026-11-20 20:30:03 (`SNAPSHOT.txt`); checksums are in `SHA256SUMS`.
- Every number below uses this snapshot.

---

## 1. Annotation status (snapshot 2026-11-20)

Source: `reports/section4/annotation_status.md`, produced by `reports/section4/annotation_status.py` (`main`).
- Annotated = all pairs in the snapshot.
- Eligible = no `invalid`, `unsure`, `low_snr` or `low_contrast` exclusion. The flags come from `metrics/core/pair_metrics.py:judge`, read from `metrics_baselines_prelim/per_pair.csv`. They do not depend on maps.
- Groups: dev = dev_v2 + heldout; glossy = glossy_dev + glossy_confirm.
- d pairs are labelled material/illumination.
  - `same/same` and `same/different` are scored as d_R.
  - `different/same` is scored as d_L.
  - Any label of `unsure` makes the pair unscored (`pair_metrics.py:kind_of`).

**Pairs, annotated / eligible**

| split | group | i | m | b | s random | s targeted | d same/same | d same/diff | d diff/same | d diff/unsure | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | dev | 508 / 508 | 507 / 482 | 53 / 52 | 113 / 113 | 0 | 20 / 20 | 38 / 38 | 0 | 0 | 1239 / 1213 |
| train | glossy | 772 / 770 | 945 / 904 | 189 / 189 | 151 / 151 | 0 | 25 / 25 | 70 / 70 | 1 / 1 | 0 | 2153 / 2110 |
| train | draw54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| val | dev | 160 / 160 | 151 / 141 | 23 / 23 | 75 / 75 | 0 | 26 / 26 | 38 / 38 | 0 | 1 / 1 | 474 / 464 |
| val | glossy | 495 / 495 | 260 / 239 | 47 / 47 | 59 / 59 | 0 | 15 / 14 | 46 / 46 | 0 | 0 | 922 / 900 |
| val | draw54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| test | dev | 258 / – | 259 / – | 50 / – | 94 / – | 0 | 21 / – | 51 / – | 0 | 0 | 733 / – |
| test | glossy | 119 / – | 187 / – | 28 / – | 83 / – | 0 | 16 / – | 33 / – | 0 | 0 | 466 / – |
| test | draw54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Totals: 5,987 annotated pairs. Eligibility is not computed for test (`–`), because computing it would require loading the test images.
- Consistency check: train eligible i 1278, m 1386, s random 264 and d_R 153 equal the `n` in the metric run's ER table (`metrics_baselines_prelim/summary.json` `summary.train.all_R.headline["0.1"].wide.ER`).

**Images with at least one pair**

| split | dev | glossy | draw54 |
|---|---|---|---|
| train | 15 / 15 | 13 / 13 | 0 / 32 |
| val | 5 / 5 | 4 / 4 | 0 / 11 |
| test | 5 / 5 | 4 / 4 | 0 / 11 |

**Per annotator** (`pair.annotator`)
- `yueren`: 25 dev images (2,446 pairs) and 21 glossy images (3,541 pairs).
- `annotator_b`: assigned all 54 draw54 images (file field `assigned_to`), with 0 pairs so far.
- Annotator ids are listed in `annotations_snapshot/annotators.json`.

**Overlap set for inter-annotator agreement: none exists yet.**
- No image has pairs from more than one annotator (`annotation_status.md`).
- No relabels file exists. `metrics/runs/relabel_agreement/agreement.md` (2026-11-18) reads "No relabels yet".
- The tool supports a blind relabel mode (`metrics/DESIGN.md:341-343`; `metrics/tools/relabel_agreement.py`).
- "Agreement analysis waits for double-annotated pairs" (`metrics/DESIGN.md:235`).

---

## 2. Edge-map coverage (train+val) — NOT COMPUTED

The map build was skipped. The script is ready but has not been run: `reports/section4/coverage.py` → `coverage/summary.md`. The default-arm and step_minus_material weights exist for none of the 80 images, and only the w_geom column could be filled from the partial build.

---

## 3. Detector accuracy on pairs

### 3a. Scorer

The project's frozen pair scorer exists and is used here, imported rather than copied.
- `illumination_edge/pairs_score.py:near_segment`, rule `centre`, which the docstring (lines 12-14) calls PRIMARY.
- Hash-locked in `illumination_edge/frozen/SCORER_v4.json`: pairs_score.py `1824b7e5…`.

**Definition**
- A pair is a hit ("relaxed") if any True pixel of the detection mask lies within 1 px (Euclidean, pixel centres) of the continuous segment between the A and B patch centres. Patch interiors are included.
- Sky rule: pairs with a patch pixel on the geom_v1_1 sky mask are dropped (`pairs_score.py:read_pairs` / `patch_on_sky`).
- Rates (docstring lines 18-21):
  - i/b recall = hit rate;
  - m confusion = hit rate on m pairs.
- The scorer's own CIs (`stats`, seed 0) are replaced here by your 2000-resample image bootstrap with seed 20261118.
- Section 4 additions (`reports/section4/detector_pairs.py`):
  - Weight arms are binarised at w < 0.5, the repo convention (`metrics/config.yaml` `maps.geom_v1_1.edge_thr`).
  - unsure and invalid-patch pairs are dropped.
  - s random pairs get a false-relaxation rate.
  - Secondary rule `segmin`, your fallback: min w along the segment < 0.5.

### 3b. Rates — NOT COMPUTED

The map build was skipped. The script is ready but has not been run: `reports/section4/detector_pairs.py`. If it is run, note the arm coverage:
- Phase 4 (`illumination_edge/outputs/det/p4`) and variant C (`outputs/det/ablC`): outputs exist only for the 10 dev_v2 images (`frozen/MANIFEST.json` `dev_name`). They are therefore reported on the 9 dev_v2 train/val images only; 084 is test.
- draw54 has no pairs, so every draw54 cell is n/a.

### 3c. The blind confirmation the default failed

**What it tested**
- H29 + H35-SB (treatment) against H29 (base). It was **not** a comparison with step_minus_material.
- Pre-declared and blind. The criteria are "descriptive checks of consistency with the development evidence … not a powered test and not an adoption rule" (`illumination_edge/GLOSSY_PROTOCOL.md:22-23`).
- Arms: `illumination_edge/glossy_confirm_score.py:219`, `stats_for(X, "h29", "h29_h35sb", A_STEMS)`.

**Criteria** (`GLOSSY_PROTOCOL.md:106-121`; `glossy_confirm_score.py:56` `EFF_T, D_T, LAM, MIN_MISSED = 0.23, -0.005, 0.25, 5`; `label()` lines 193-208)
- **Efficacy:** the share of the |s(4)|-weighted G-tagged i/b weight that H29 misses which H35-SB recovers.
  - Passes at ≥ 0.23; evaluable only with ≥ 5 missed pairs.
  - The threshold was changed from 0.33 to 0.23 before any annotation (`illumination_edge/DECISIONS.md:3030-3042`).
- **Safety 1:** no newly confused G m / L pair.
- **Safety 2:** D(0.25) = Δrecall(i/b) − 0.25·Δconf_long(m) ≥ −0.005.
- **Safety 3:** no released pixels on metal in 5 metal-check images.
- **Scorer:** the weight form (`illumination_edge/armb2.py:cells_of`, lines 64-87). A pair counts as relaxed if w_illum < 0.5 anywhere in a ±2 px edge zone around the located edge. This is not the `near_segment` rule above.

**Images**
- 9 glossy category-A images, annotated: acharya_mrudula_048, acharya_mrudula_076, adke_neel_006, adke_neel_007, amir_adnan_044, taiwei_cui_089, visaria_keval_042, visaria_keval_069, visaria_keval_094 (`GLOSSY_PROTOCOL.md:29-31`; `glossy_confirm_score.py:50` `A_STEMS`).
- 5 category-B images, metal check only: `glossy_confirm_score.py:52` `B_STEMS`.
- Selection: the 9 independent category-A images of the 40-image glossy pool, after excluding scene clusters shared with dev images (`DECISIONS.md:2991-2998`).
- Labels frozen blind on 2026-11-15 (`illumination_edge/glossy_confirm/frozen/frozen.json`).
- Pairs: main set 1,450 (1,451 minus 1 sky pair); thinned main set 876 (`glossy_confirm/frozen/strata/counts.md`; `DECISIONS.md:3133`).
- These 9 images are now the `glossy_confirm` group in split100 (`metrics/splits/split100.json`). The recorded numbers below are quoted, not re-scored.

**Numbers** (`illumination_edge/outputs/glossy_confirm_run/score.json`; `illumination_edge/walkthrough/study2/glossy_confirm.md:3-47`)
- **Efficacy:** 0.086 (95% image-bootstrap CI 0.000–0.199). 1 of 13 missed pairs recovered. **Fail.**
- **Safety 1:** 2 newly confused pairs, both on acharya_mrudula_048: t=1794790714960 and t=1794790852717. **Fail.**
- **Safety 2:** D(0.25) = −0.0007 [−0.0077, +0.0051]. **Pass.**
- **Safety 3:** 387 of 1,722 released pixels (22.5 %) are on metal, in 4 of 5 B images (`outputs/glossy_confirm_run/metal/verdict.json` `safety3: FAIL`). **Fail.**
- **Label:** "failed (new confusion on 2 G m / L pair(s); released pixels on metal (B images); efficacy 0.086 < 0.23)" (`score.json` `label`).
- **Sensitivity line** without visaria_keval_042 (63 % of the weight): efficacy 0.103 (CI 0.000–0.225), still failed (`glossy_confirm.md:7`).
- **Secondary:** SM + H35-SB vs SM on the thinned set gives efficacy 0.000 (11 missed), 2 new confusions, D(0.25) −0.0026 (`DECISIONS.md:3147`).

**Decision** (`DECISIONS.md:3155-3195`, 2026-11-15)
- The confirmation "stays FAILED as pre-registered". The owner nevertheless kept H29 + H35-SB as the working default (post hoc).
- Status: "working default by owner judgement; failed blind confirmation; not validated" (`DECISIONS.md:3158`; `illumination_edge/export_weights.py:62-63` `DEFAULT_STATUS`).
- The validated reference stays step_minus_material.
- 2026-11-20: the 9 images are now development data, so "no glossy confirmation set remains" (`DECISIONS.md:3727-3728`).

---

## 4. Metric baselines (train / val)

**Run**
- `metrics/run_metrics.py`, unchanged, via `reports/section4/run_metrics_s4.py` (snapshot annotations).
- Tables: `reports/section4/baselines_table.py` → `metrics_baselines*/tables.md`.
- Settings: τ = 0.10, widened (headline) pass rule (`pair_metrics.py:judge`, `out["pass"] = pass_wide`).
- CIs: image cluster bootstrap, B = 2000, seed 20261118 (`metrics/core/aggregate.py:bootstrap`; `metrics/config.yaml` `bootstrap_n`, `bootstrap_seed`).
- The pair metrics do not read detector maps. All numbers come from `metrics_baselines_prelim/` (snapshot annotations, existing maps).

**Headline** (`summary.json` `summary.<split>.<method>.headline["0.1"].wide`; CIs from `.ci.ci`)

| split | method | Split [95% CI] | Leak [95% CI] | Long-range [95% CI] |
|---|---|---|---|---|
| train | all_R | 0.499 [0.498, 0.500] | 0.356 [0.253, 0.463] | 0.869 [0.795, 0.925] |
| train | all_L | 0.500 [0.500, 0.500] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| train | blur_L | 0.947 [0.929, 0.964] | 0.375 [0.271, 0.488] | 0.464 [0.353, 0.558] |
| val | all_R | 0.499 [0.497, 0.500] | 0.358 [0.272, 0.465] | 0.895 [0.823, 0.952] |
| val | all_L | 0.500 [0.500, 0.500] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| val | blur_L | 0.909 [0.871, 0.965] | 0.381 [0.267, 0.492] | 0.468 [0.373, 0.585] |

**ER per pair kind, k failing / n eligible**

| split | method | i | m | s random | d_R |
|---|---|---|---|---|---|
| train | all_R | 0.998 (1276/1278) | 0.000 (0/1386) | 0.356 (94/264) | 0.869 (133/153) |
| train | all_L | 0.000 (0/1278) | 1.000 (1386/1386) | 0.000 (0/264) | 0.000 (0/153) |
| train | blur_L | 0.966 (1234/1278) | 0.929 (1288/1386) | 0.375 (99/264) | 0.464 (71/153) |
| val | all_R | 0.998 (654/655) | 0.000 (0/380) | 0.358 (48/134) | 0.895 (111/124) |
| val | all_L | 0.000 (0/655) | 1.000 (380/380) | 0.000 (0/134) | 0.000 (0/124) |
| val | blur_L | 0.973 (637/655) | 0.845 (321/380) | 0.381 (51/134) | 0.468 (58/124) |

**Mean leaked_frac** (`.companions.<kind>.leaked_frac_mean`)

| split | method | i | m |
|---|---|---|---|
| train | all_R | 1.000 | 0.000 |
| train | all_L | 0.000 | 1.000 |
| train | blur_L | 0.336 | 0.679 |
| val | all_R | 1.000 | 0.000 |
| val | all_L | 0.000 | 1.000 |
| val | blur_L | 0.430 | 0.623 |

**Dense diagnostics D1–D3 — preliminary only.** These come from the existing maps (`metrics/config.local.yaml` `maps.*`), on a subset of images. The uniform-map rerun was skipped with the build.

| split | method | D1 (images) | D2 (images) | D3 (images) |
|---|---|---|---|---|
| train | all_R | 0.000 (15) | 1.000 (20) | 0.000 (20) |
| train | all_L | 0.098 (15) | 0.000 (20) | 1.000 (20) |
| train | blur_L | 0.011 (15) | 0.925 (20) | 0.122 (20) |
| val | all_R | 0.000 (5) | 1.000 (8) | 0.000 (8) |
| val | all_L | 0.076 (5) | 0.000 (8) | 1.000 (8) |
| val | blur_L | 0.010 (5) | 0.931 (8) | 0.112 (8) |

Source: `metrics_baselines_prelim/summary.json` `dense["<split>/<method>"]` (`metrics/core/dense.py:diagnostics`); `n_images` = images with the map.
- D1 needs `smoothness_weight`, which exists for dev_v2 and heldout only.
- D2 and D3 also have glossy_confirm, because illumination and material edges exist for it.
- D4, A1 and A2: "n/a: no region source".

**Retinex baseline: [not found]** as code. It is queued: a "Detector-based Retinex baseline … reintegrate by Poisson solve" (`metrics/PROGRESS.md:19, 438-440`). `metrics/core/baselines.py:28` has only all_R, all_L and blur_L.

---

## 5. Failure analysis of the default detector (dev_v2, train/val)

Source: `reports/section4/failures/summary.md`, `failures.csv` and `examples.json`, produced by `reports/section4/failure_summary.py` (a read-only join).

**Inputs** (existing outputs, both on the v2 dev pairs under the centre rule)
- Default arm: `illumination_edge/outputs/failure_review/dev_default/dev_default_data/records.json` (2026-11-16, `illumination_edge/failure_review_default.py`). Per pair it gives:
  - `failure` under h29_h35sb;
  - `prev_failure` under step_minus_material;
  - `flip` (fixed/broken).
- Taxonomy classes: `illumination_edge/outputs/failure_review/dev/dev_data/records.json` (`wt.class`, 2026-11-11). Classes are defined in `illumination_edge/walkthrough/TAXONOMY.md:30-106`.
  - They were computed for step_minus_material failures. Default failures that also failed under step_minus_material keep their class.
  - The 3 pairs newly broken by the default have no class.
- No default-native class assignment exists [not found].
- No standalone flip-summary file exists [not found]. The flips come from the `flip` field.

**Coverage and totals**
- 9 dev_v2 train/val images, 670 pairs. taiwei_cui_084 is test and is excluded (201 pairs).
- Default: 162 failures (30 recall misses, 132 m confused).
- step_minus_material: 28 recall misses, 141 m confused.
- Flips: 10 fixed, all m pairs (P-GATING 5, P-FAR 2, P-PATCH 1, P-OFFSET 1, P-SEAM 1); 3 broken.
- Note: the default's large R-ADD gain (35 fixed i pairs) is entirely on 084, which is test, so it is excluded here.

**Failures by category**

| category (TAXONOMY classes) | recall misses | m confused | total | examples (image, pair id) |
|---|---|---|---|---|
| thin shadows (R-THIN) | 12 | 0 | 12 | taiwei_cui_070 t=1794176887209 (i); taiwei_cui_070 t=1794179119792 (b) |
| glossy / specular (R-ADD) | 1 | 0 | 1 | taiwei_cui_075 t=1794166338440 (i; owner tag "GLOSS, OFFSET", `walkthrough/notes/failure_review_notes_dev.csv:8`) |
| lightness-only material boundaries (P-COLOURBLIND) | 0 | 26 | 26 | taiwei_cui_079 t=1794171717869; taiwei_cui_088 t=1794170321786 |
| material edge missed by the material detector, caught by the step detector (P-GATING 11, P-OFFSET 6, P-SCALE? 2) | 0 | 19 | 19 | taiwei_cui_075 t=1794171635191 (P-OFFSET); taiwei_cui_075 t=1794171638908 (P-GATING) |
| narrow geometric seams (P-SEAM) | 0 | 33 | 33 | taiwei_cui_075 t=1794171649570; taiwei_cui_088 t=1794170702764 |
| other | 17 | 54 | 71 | see below |

The "other" row breaks down as:
- P-PATCH 15, P-FAR 12, P-DARK 10;
- R-COINC 9;
- unclassified 7;
- P-PARALLEL 4, P-SAT 3, R-ISD 3;
- new under default 3;
- P-REMOTE 2, R-SAT 1, R-WEAK 1, R-OFFSET 1.

Examples: taiwei_cui_083 t=1794169203876 (b, R-SAT); taiwei_cui_075 t=1794171615774 (m, P-SAT).

**Notes**
- Examples are the two highest-|s(4)| failures per category (`records.json` `w4`).
- Every m confusion is a material edge that the step detector fired on and the material detector did not remove. The fourth category keeps only the classes where material evidence existed but was gated, displaced or below scale (TAXONOMY.md: P-GATING, P-OFFSET, P-SCALE?).
- Manhole covers: "manhole" appears only in prose (`illumination_edge/docs/failure_summary_2026-11-11.md:38`). No pair is tagged as a manhole [not found]. P-SEAM is the dark-dip seam class (TAXONOMY.md:41-46).
- Glossy failures on the glossy images: no failure review of the default exists for glossy_dev or glossy_confirm [not found]. `illumination_edge/walkthrough/study2/dev_eval.md:200-206` classifies step_minus_material misses on glossy dev only.
- Pairs newly broken by the default:
  - taiwei_cui_079 t=1794167152646 (i);
  - taiwei_cui_079 t=1794167177831 (i);
  - taiwei_cui_080 t=1794167698017 (m).

---

## Figures (`reports/section4/figures/`; PDF + 300-dpi PNG)

Tone map: `illumination_edge/common.py:tone` (99.5th percentile, gamma 2.2). The "existing sample figure" was not found in the repo or the project folder [not found]; please point me to it if it uses a different tone map.

| figure | size | script and command |
|---|---|---|
| a. edge panel — NOT MADE (needs E_mat, E_step, E_ill and w for train/val images; the build was skipped) | 7 in | `env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py edges STEM1 STEM2` |
| b. `fig_failure_gallery.{pdf,png}` | 3.33 in | `env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py gallery` (needs `failure_summary.py` first) |
| c. `fig_baselines.{pdf,png}` | 3.33 in | `env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py baselines [metrics_baselines]` |

## Reproduce (in order)

What was run (from the repo root):
```
metrics/run.sh ../reports/section4/run_metrics_s4.py --existing-maps --out "$PWD/reports/section4/metrics_baselines_prelim"
python3 reports/section4/baselines_table.py metrics_baselines_prelim
python3 reports/section4/annotation_status.py metrics_baselines_prelim
python3 reports/section4/failure_summary.py
env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py gallery
env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py baselines metrics_baselines_prelim
```
Not run (needs the skipped map build): build_maps_trainval.sh, coverage.py, detector_pairs.py, make_figures.py edges,
and run_metrics_s4.py without --existing-maps.
