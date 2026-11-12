# Held-out protocol (15 randomly sampled images)

> **STATUS: USED (scored once, 2026-11-09T21:17).** This held-out set is spent: outcome "not adopted", step − material
> is the detector (`REPORT.md` §11, `heldout_results/`). Its images and labels may no longer serve as an unbiased test
> of any method or change. Draw positions 1–25 are consumed; future test sets start at position 26 (§8). Sections 1–6
> are kept as pre-registered; §7 holds the protocol notes from execution.
>
> **SECOND USE (2026-11-11T20:39:54): re-use validation** of the frozen Step-3 candidates, under
> `VALIDATION_PROTOCOL.md` (owner decision 2026-11-11; labelled re-use, not unbiased).
> - Outcome: (a) candidate 1 vs step − material **not adopted**, weight D(0.25) +0.0038 [−0.0056, +0.0183]; (b) gate
>   closed.
> - Run log SHA-256 `050a141c2306b42b160b8de5d53ad95bb39b4201383bc0091c41c0ef59da5be0`
>   (`heldout_results/validation_2026-11-11/`).
> - The 15 are now used twice. Any further work on them is exploratory.
>
> **STATUS CHANGE (owner, 2026-11-11): the 15 are development data from here on.**
> - Both test uses are spent. The 15 may be used for development (Study 1 onward), alongside dev v2.
> - No future test may pool with them; the fresh set's test is fresh-only (FRESH_PROTOCOL.md).

**Purpose:** one unbiased evaluation of the frozen methods. The v2 dev pairs were used to design and select them
(`REPORT.md` §3). The held-out images are drawn at random, annotated blind, frozen, and scored once by code that was
frozen before any held-out label existed.

**Pre-registration status:** every section below was fixed before any held-out image was sampled for annotation.
The last change is the amendment of 2026-11-09 (§5a, amendment record). Nothing in §2, §5a or §5 changes after
annotation starts.

## 1. What is frozen before any held-out work starts

- **Candidates:** `frozen/MANIFEST.json` (SHA-256 `2d51fb846f10f9365bf740330b8f9bf39f69113a3c4efc962856fcf0076f087a`,
  frozen 2026-11-09T10:35). It holds:
  - the parameters and README of step_minus_material, phase4 and variant_c;
  - the SHA-256 of every code file they run;
  - the soft-map / weight constants and the curve sweeps.
- **Major variants:** `frozen/major/MANIFEST.json` (parameters per σ* and code hashes).
- **The single primary challenger:** `frozen/challenger/MANIFEST.json`.
- **Scorer and labelling tools:** `frozen/SCORER_v4.json` (§5a). It covers heldout.py, importance.py, major_edges.py,
  major_sweep.py, split_metrics.py, m_confusion.py, pairs_score.py, phase45_diag.py, annotate_pairs.py,
  optimize_patches.py, pairs_common.py and run.sh.
  - Supersession chain, all before any held-out image was sampled: the `scorer` entry of `frozen/MANIFEST.json` →
    SCORER_v2 → SCORER_v3 → SCORER_v4.
- **The draw:** `outputs/heldout/sample.json`, read-only (§2).
- **Enforcement:**
  - `freeze` and `score` refuse to run if any of these files changed. `--allow-modified` overrides that, and the
    override is recorded in frozen.json / run.json.
  - Changing a method or the scorer after the held-out labels exist invalidates the held-out set for that change.
  - `candidates.py verify` checks that the frozen CLI reproduces every dev detection bit for bit. It passed at
    freeze time.

## 2. Images: random sampling

- **Pool:** `../image_data/val_set`, same camera and pipeline as the dev images. It holds 503 TIFFs from 7
  photographers.
- **Exclusions** (`heldout.py sample` checks every pool file):
  - the 10 dev stems;
  - byte-identical or re-encoded (same pixels) copies of dev images;
  - `acharya_mrudula_068`.

  Unreadable files, and files that are not 3-channel uint16, would also be ineligible; there are none.
- **Eligible: 492 images.** Excluded: 11 (10 dev stems + acharya_mrudula_068).
- **Draw:** n = 15 with seed 20261109.
  - Method: `numpy.random.default_rng(seed).permutation` over the eligible stems sorted by file name.
  - The full ordered sequence of all 492 eligible images, with each file's SHA-256, is recorded in
    `outputs/heldout/sample.json` (read-only; `sample` refuses to redraw).
  - First 25 in draw order:
    1. baskar_akilan_099
    2. baskar_akilan_068
    3. acharya_mrudula_103
    4. acharya_mrudula_112
    5. visaria_keval_076
    6. acharya_mrudula_079
    7. gade_surabhi_046
    8. gade_surabhi_003
    9. acharya_mrudula_039
    10. acharya_mrudula_101
    11. baskar_akilan_047
    12. baskar_akilan_076
    13. visaria_keval_017
    14. amir_adnan_023
    15. visaria_keval_087
    16. amir_adnan_096
    17. visaria_keval_064
    18. baskar_akilan_028
    19. gade_surabhi_023
    20. baskar_akilan_092
    21. amir_adnan_039
    22. acharya_mrudula_109
    23. baskar_akilan_044
    24. gade_surabhi_004
    25. baskar_akilan_087
  - None of the 25 resembles a dev image (thumbnail correlation < 0.9; recorded per image in sample.json).
- **Inclusion check.** The annotator judges each image from the raw image only, when opening it in the annotation
  tool: it must show a visible cast shadow and at least one material boundary.
  - If it doesn't, press `X` in the tool. This is logged in the saved JSON's `image_log`.
  - The image is replaced by the next one in the seeded sequence.
  - `prepare --sample` prepares the first 15 + 10 reserve images in draw order. If more than 10 are excluded, rerun
    `prepare --sample --reserve 20 --force`.
- **Annotation order = draw order.** The tool lists the images in that order.
- **Scored set:** the first 15 non-excluded images in draw order. It is computed from the frozen snapshot's image
  log and recorded in frozen.json. Pairs on excluded images, or on images beyond the scored set, are hard check
  violations.

## 3. Steps

| step | command | what it does | detector outputs? |
|---|---|---|---|
| 0 | `heldout.py sample` (done) | the seeded draw → `outputs/heldout/sample.json` | none |
| 1 | `heldout.py prepare --sample` | the first 15 + 10 reserve draws: validates and hashes the images; ViT ISD maps (resize-512, local weights); builds `outputs/heldout/annotate/annotate_heldout.html` in draw order, with no candidate overlay and targets i ≥ 15, m ≥ 15 | **none.** Refuses if `outputs/heldout/det/` exists |
| 2 | annotate per `ANNOTATION_GUIDE_v3.md`, in draw order; `X` excludes an image (inclusion check) | i / m / b pairs; the tool shows no ISD and no detections | none |
| 3 | `heldout.py check pairs.json` (`--before` / `--review-csv` for reviews) | report only. Hard: half < 2, patch outside the image, bad pixels, unlisted review edits, pairs outside the scored set. Notes: half 2, the per-image counts against the targets, same-type pairs < 40 px apart along the same edge, long m segments, the scored set and the exclusions | none |
| 4 | `heldout.py freeze pairs.json` | tool A (optimize_patches: pixels and noise model only), then read-only copies of the snapshot and CSV in `outputs/heldout/snapshot/`, plus `frozen.json` with their SHA-256, the scored set and the image log. Refuses on hard violations, if detections exist, or if already frozen | none |
| 5 | record the SHA-256 in `FROZEN_SNAPSHOT.md` (held-out section); keep a copy outside `outputs/` (git-ignored) | | |
| 6 | geom_v1_1 for the prepared images: `cd geometry/dedicated && env -u PYTHONPATH uv run python -m illum_baseline infer -i ../../illumination_edge/outputs/heldout/images -o OUT` (GPU) | sky mask (sky rule), ref_w0.5, `w_union` | geometric edges, **after** the freeze |
| 7 | `heldout.py score --geom-dir OUT/stage_b/geom_v1_1` | verifies every hash; runs the frozen methods on the scored set; scores; prints the graded outcome; writes `outputs/heldout/report.md` / `report.json` and appends to `score_log.jsonl` | yes |

Without `--geom-dir`, step 7 still runs. The sky rule is then not applied and ref_w0.5 / `w_union` are skipped; the
report says so.

## 4. Rules

1. **No detector output on a held-out image before the freeze.** Enforced: `freeze` refuses once `det/` exists, and
   `score` refuses before `frozen.json` exists.
2. The labels never consult the ISD or any detection. Pairs are never rejected for disagreeing with the ISD.
3. **Nothing is tuned, changed or re-selected after scoring.** A second `score` run is allowed (it is
   deterministic), but it is logged and the report says how many earlier runs there were.
4. The held-out numbers are reported alone, never pooled with dev for the unbiased estimate.
5. All CIs are image-level bootstraps (2000 draws, seed 0).

## 5a. PRE-REGISTERED PRIMARY ANALYSIS (as amended 2026-11-09)

Objective: strong, large illumination boundaries, where the smoothness loss must be relaxed. Fine and thin shadows
come later.

**Priority scale σ\* = 4 px.** The illumination map is full resolution, so σ* is a priority scale, not a property
of the loss. Shadows narrower than about 8 px count as thin; widths above about 16 px count fully. σ* = 2 and 8 are
sensitivity analyses only.

**Weights.** s(σ*) is computed from the image only (`importance.py`):
- L = the mean of the log channels, smoothed at σ*;
- the profile is sampled along the A–B segment, extended outward, and the edge is its max |gradient|;
- s is the difference of L 2σ* on either side of the edge.

The primary weight is **w = |s(4)|** (L1 / TV / robust smoothness losses). The secondary weight is s(4)² (L2). There
is no binary "major" subset in the primary metric.

**Single challenger:** `challenger_bc_s4` (`frozen/challenger/`) = step − material + (b) protected contours (the
frozen σ* = 4 parameters) + (c) importance filter. The importance is Σ s(4)² over an output contour; the threshold
is θ = 0.2096. θ was chosen on synthetic data only: the largest θ that keeps ≥ 99% of the |s|-weighted synthetic
recall (`outputs/major/sweep/`). The baseline is the frozen step_minus_material.

**Decision statistic.** D(λ) = Δrecall − λ · Δconfusion_long, challenger minus baseline, where:
- Δrecall = the change in |s|-weighted i+b recall at σ* = 4 (hit: an illumination pixel within 1 px of the A–B
  segment);
- Δconfusion_long = the change in |s|-weighted m-confusion counting only detections on contours ≥ 4σ* = 16 px
  (8-connected). Each m pair carries its own |s|.

Each is a pooled ratio over the scored images; the CI comes from the image-level bootstrap (2000 draws of the 15
images, seed 0, paired).

**Decision (λ = 0.25 decides):**

| D(0.25) CI excludes 0 (lower bound > 0) | D(0.5) CI excludes 0 | outcome |
|---|---|---|
| yes | yes | **adopted (robust)** |
| yes | no | **adopted (recall-first only)** |
| no | either | **not adopted**: step − material stays |

λ = 0.5 is a pre-registered robustness check with no decision role. `heldout.py score` prints the outcome line.

**Rationale for λ = 0.25:** missed major illumination edges cannot be recovered later. False relaxations at material
boundaries can be removed by later tools.

**Secondary (reported, cannot change the decision):**
- the former two-condition rule (amendment record below);
- s² weights;
- σ* = 2 and 8;
- the other frozen variants (`frozen/major/`) and the frozen candidates;
- weighted any-m confusion (all contours) and weighted (a) boundary confusion;
- the §5 metrics;
- the 80%-|s| subsets: per image, the i/b pairs (and separately the m pairs) that carry 80% of the image's total
  |s|;
- the human `M` tags (AUC of |s| for tagged vs untagged pairs, and recall on the tagged pairs).

**Scorer v4:** `frozen/SCORER_v4.json` (SHA-256 `d6f443db53616b13173a5353a47dccbb1cd0ef0242d84925abadba7f40bd9e8b`).

**Amendment record:**
- **2026-11-09, first version (scorer v3).** Adopt only if the weighted-recall-gain CI excludes 0 and the CI of the
  weighted any-m confusion change has lower bound ≤ 0.
- **2026-11-09, amendment (scorer v4; before any held-out image was sampled).** The decision becomes the graded
  D(λ) rule above (amended in the protocol owner's review, before sampling). The two conditions become secondary
  reporting.

**Dev reference (v2, used for development, so not an unbiased estimate),** challenger − step − material:

| images | Δrecall | Δconfusion_long | D(0.25) | D(0.5) |
|---|---|---|---|---|
| all 10 | +0.032 | +0.039 | +0.022 [−0.005, 0.050] | +0.013 [−0.013, 0.038] |
| without 084 | +0.019 | +0.038 | +0.009 [−0.008, 0.035] | −0.000 [−0.017, 0.022] |

On dev itself the challenger would be "not adopted".

**Power** (`prereg_diag.py`). Simulated 15-image held-out sets are drawn from the dev images with replacement, so
the true effect equals the dev effect.

| assumption | adopted (robust) | adopted (recall-first only) | not adopted |
|---|---|---|---|
| dev effect, all 10 images | 0.21 | 0.32 | 0.47 |
| dev effect, without 084 | 0.05 | 0.16 | 0.79 |

**Self-test:** on two renamed dev images, the held-out scorer reproduces the dev evaluation exactly:
- |s|-weighted, σ* = 4, step − material on 070 + 090: recall 0.981, confusion 0.398;
- D(0.25) = −0.0078 on those two images.

The outcome line is printed.

## 5. SUPERSEDED (descriptive secondary reporting only; no decision role)

The analysis first proposed here is superseded by §5a. Its metrics are still reported, as description:
- rule-3 recall on the any-m axis at 0.1 / 0.2 / 0.3 for the three candidates, with paired differences vs
  step_minus_material and vs phase4;
- the (a) and (c) axes;
- default points (i+b recall illum and illum + ambiguous, (a) / (b) / (c));
- step_raw and ref_w0.5 as reference rows;
- leave-one-image-out ranges.

Its "two of three levels" rule has **no decision role**.

The (c) patch-FA levels (0.001 / 0.002 / 0.003) were set on dev patches, which were mostly 3×3. Held-out patches
are larger, so absolute (c) rates are not comparable with dev.

## 6. Self-test (done)

`heldout.py selftest` runs the whole chain in a scratch root on two dev images under new names (070, 090), with
their dev ISD maps and v2 pairs:
- prepare refuses the re-encoded copies, then runs with a hidden self-test flag (recorded in the manifest);
- check reports the dev pairs' half-1 patches as hard violations;
- freeze runs once, and a second freeze is refused;
- score runs with geom_v1_1.

**Result:**
- every default-point count is identical to the dev scorer's for all five methods;
- the weighted metrics and the decision statistic equal the dev evaluation's;
- a regenerated ViT ISD map for 070 matches the dev map: median 0.003°, max 0.026°.

## 7. Protocol notes from execution (2026-11-09; added after scoring, nothing above changed)

- **Annotation autosave incident (step 2).** Every build of the annotation tool autosaves under one browser-storage
  key (`pair_annot_v1`), and Chrome shares that storage across all `file://` pages. Opening the held-out tool
  therefore restored the dev session's autosave: the 871 v2 dev pairs (identical by pair id to
  `pairs_2026-11-09T05-33-47.json`), their 67 deletions and verdicts, and the dev `loaded_from` list.
  - The held-out tool holds only held-out images, so the dev pairs were never displayed; they rode along in the save
    `pairs_2026-11-10T04-23-53.json` (1,974 pairs = 871 dev + 1,103 held-out).
  - They were removed by filtering to the manifest's images (`pairs_2026-11-10T04-23-53_heldout_only.json`) before
    the hard-violation fixes and the freeze.
  - The frozen snapshot and its CSV hold 0 pairs, 0 deletions, 0 verdicts and 0 image-log entries on dev stems.
  - The tool was not changed (it is covered by SCORER_v4). A per-build storage key is the fix for any future set.
- **Inclusion check.** Draw 15, visaria_keval_087, was excluded in the tool (2026-11-10T02:24:33Z) and replaced by
  draw 16. The tool logs the action only. Reason (supplied by the annotator on 2026-11-09, after scoring; not in the tool's log): "The image has too many fragmented small blocks with different reflectance across the major illumination border, which makes it very hard to annotate."
- **geom_v1_1 (step 6)** ran on a folder linking only the 15 scored images (the protocol's command named the
  prepared folder of 25), offline from cached weights, git 8703f93.
  - The first run crashed in a diagnostic panel (`viz_depth.render_depth`: r_gate statistics None) after saving 11
    npz. It was resumed with the documented `--no-viz` (skip panels), which kept the 11 and computed the other 4.
  - Check: re-running acharya_mrudula_039 (one of the first 11) alone with `--no-viz` reproduces the original run's
    stage-A and stage-B npz (all 2 + 21 arrays) and candidate parquet files bit for bit. The sidecar JSON differs
    only in timestamps, timings, git commit and `focal/f_pooled` (pooled over the run's images; QA only, not used).
  - The current code also reproduces the dev geom_v1_1 npz of taiwei_cui_070 bit for bit.
- **Report files.** The scorer's `report.md` is kept byte-identical (its SHA-256 is in score_log.jsonl); the
  post-scoring tables are in `report_post.md` (`heldout_post.py`).

## 8. Future test sets

- Continue the seeded sequence in `outputs/heldout/sample.json` (tracked copy `heldout_frozen/sample.json`; seed
  20261109, 492 eligible) **from position 26**, in order: 26 acharya_mrudula_106, 27 gade_surabhi_017, 28
  adke_neel_039, 29 adke_neel_038, 30 amir_adnan_067, …
- Skip every used or excluded image. Positions 1–25 are all consumed: 1–14 and 16 were scored, 15 was excluded,
  and 17–25 were prepared as reserves and appeared in the held-out annotation tool, so they may have been seen.
- Do not redraw: `sample` refuses to overwrite sample.json. A new set needs its own frozen snapshot, scorer
  manifest and pre-registration before any of its images is annotated.
