# Fresh random set: one bundled test (H29 + V2 vs step − material)

Status: ON HOLD (owner, 2026-11-12). Reopen only after a downstream loss pilot.

> **Why on hold:** at λ 0.25 the bundle test (frozen `bundle_h29_v2` vs step − material, 20 i + 20 m per image) needs
> about 160 images (about 6,400 pairs) for 0.84 power at the leave-one-image-out development effect (D(0.25)
> +0.014). It does not reach 0.8 at N ≤ 160 under the in-sample-halved scenario (+0.018 by shift: 0.30 / 0.42 / 0.52 at
> N 80 / 120 / 160). If the test is ever reopened, λ 0.25 stays primary (λ 0.5 robustness). The text below is the draft
> as held.

## 1. Purpose

- **The single unbiased test of a bundle on random images**, fresh-only.
  - The 15 former held-out images are development data now (HELDOUT_PROTOCOL.md, status change 2026-11-11). No
    pooling with them.
- **Not tested here:** candidate 1 alone at λ 0.25. At the held-out effect size it would need about 200 images
  (archived power table, §7). Its soft-map width goes to the downstream loss study as a declared loss hyperparameter
  (`export_weights.py`).
- **Separate from the glossy set:** this set is random and never gloss-selected (GLOSSY_PROTOCOL.md).

## 2. Arms (the bundle is frozen before any scoring; the baseline is frozen now)

| role | arm | definition | status |
|---|---|---|---|
| baseline | step − material | frozen step − material, soft width 2 / 1 | frozen (`frozen/MANIFEST.json`) |
| **primary** | bundle | H29 + the V2 colour-blind contour gate, soft width 2 / 1 (`bundle_v2.py`, arm `bundle`) | **draft** (`frozen_drafts/bundle_h29_v2/`; freeze on approval) |
| secondary 1 | H29 alone | candidate 1's detections at soft width 2 / 1 (`bundle_v2.py`, arm `h29`) | detections frozen (`frozen/candidate1/`) |
| secondary 2 | V2 alone | step − material + the V2 gate, soft width 2 / 1 (`bundle_v2.py`, arm `v2`) | **draft** (same manifest) |

- Every arm uses the baseline's soft width (2 / 1), so the comparison is between detectors only.
  - **[flag, owner]** This assumes the soft width stays at 2 / 1 for the detector test. The lean is yes, since the
    width is now a loss hyperparameter.
- **The V2 gate (Studies 1c–1d; definitions in the `bundle_v2.py` docstring).**
  - Per detected contour: m = 1 if it continues across a frozen material edge, or a strong raw step edge, with a
    constant along-ISD step. Otherwise m = sigmoid(−(z − t) / w).
  - z is the neutral-vs-ISD position. Its uncertainty uses the image's own σ_ISD, calibrated from the frozen
    detector's continuing contours (pooled development value when an image has < 3).
  - The soft map is multiplied by m of the nearest detection.
- **Gate: sigmoid, global (t, w) = (1, 6).** The same (t, w) is used for secondary 2.
  - **Search (owner, 2026-11-12):** leave-one-image-out over the 25 development images, on sigmoid w ∈ {1, 2, 3, 4, 6,
    8, 12} and a linear form m = clip(1 − (z − t) / w, 0, 1) with w ∈ {2, 4, 6, 8, 12, 16}.
  - **Result:** (sigmoid, 1, 6) on 22 of 25 folds, not at the grid edge, so the sigmoid is frozen.
    `walkthrough/study1e/bundle_fit.md`.
  - **Fit:** in-sample pooled D(0.25) vs H29-only +0.026.
- **Global (t, w) vs per-image tuning (owner, 2026-11-12):** the freeze uses one global (t, w). The power estimate (§5)
  uses the out-of-fold (per-fold tuned) development cells. The owner accepted this difference.
- **Runner check:** `bundle_v2.py verify` reproduces the Study 1d evaluation on the 25 development images (0 pair
  mismatches for the bundle, H29 and baseline arms; 0 calibration mismatches).

## 3. Images: random draw and blind annotation in batches

- **Sequence:** `outputs/heldout/sample.json` (tracked `heldout_frozen/sample.json`; seed 20261109; 492 eligible), from
  **position 26** in order (26 acharya_mrudula_106, 27 gade_surabhi_017, 28 adke_neel_039, …).
  - It skips every used or excluded image (HELDOUT_PROTOCOL §8).
  - No redraw. No selection on content.
- **Annotation may start now:** blind, in draw order, in batches.
  - The annotator never sees detections, scores or any arm's output.
  - Each batch is frozen as it is completed (snapshot plus SHA-256), with the frozen tools (`frozen/SCORER_v4.json`).
  - Pair sampling, autosize and tool-A review follow HELDOUT_PROTOCOL §3–4.
  - A separate browser profile is used (the autosave incident, FROZEN_SNAPSHOT.md).
  - An image excluded under the tool's existing rules is replaced by the next position, and logged.
- **The counted set (owner, 2026-11-12):** the first **80** eligible images in draw order from position 26.
  - Excluded: the 40 glossy dev images (`image_data/glossy/glossy_40_audit.csv`), positions 17–25 (reserves, possibly
    seen), and every used or excluded image of `sample.json`.
  - Today these are positions 26–109: 4 glossy images fall in that span. Annotation-tool exclusions extend it by one
    position each.
  - Images annotated beyond the 80th are not scored in this test.
- **Annotation design (owner, 2026-11-12): 20 i + 20 m pairs per image**, about 3,200 pairs in total. b pairs are
  labelled as the tool and guide label them. Pair placement otherwise follows HELDOUT_PROTOCOL §3–4.
- **No scores, detections or development figures are computed on fresh images before the protocol is approved.** The
  only exception is the annotation tool itself.
  - Study 3's image-only gloss score G is computed on the whole pool, these images included. It is not a detector
    output or a score, and it plays no role in this set's draw or analysis.

## 4. Analysis (fresh-only)

Metrics as VALIDATION_PROTOCOL §4: the edge zone, the weight form (primary), confusion_long and the centre form
(secondary). |s(4)|-weighted pooled ratios over the N fresh images. Image bootstrap, 2000 draws, seed 0, with LOO
ranges.

- **Primary: bundle vs step − material, weight form.** D(λ) = Δrecall − λ Δconfusion_long.
  - **Adopted (robust):** the D(0.25) and D(0.5) CI lower bounds are both > 0.
  - **Adopted (recall-first only):** only the D(0.25) lower bound is > 0.
  - **Not adopted:** otherwise.
- **Pre-registered secondaries (no decision role):**
  - H29 alone vs step − material;
  - the colour-blind fix alone vs step − material;
  - same statistics for both.
- **Also reported (no decision role):**
  - the centre form;
  - the G26 P-SAT / R-SAT exclusion line;
  - harm under zone / strict / weight, now and with the Laplacian restricted;
  - per-class (where classes are available) and per-image tables;
  - **per-image contributions to D** (owner, added 2026-11-12). For each image: its share of the
    pooled Δrecall and Δconfusion_long (|s|-weighted, over the pooled totals) and its contribution to D(0.25) and
    D(0.5), sorted. Also the D left after removing the top 1, 2 and 3 contributing images. This makes dependence on a
    few scenes visible.
- **One logged run**, with `validation.py score`'s safeguards:
  - approval line;
  - quoted hashes;
  - pinned inputs (images, ISD, step_raw, geom);
  - the frozen pair snapshot;
  - a single output folder.
  - The scorer gets a `fresh` set and the bundle arms, and is dry-run on development data (dev v2 + the 15) before
    approval.

## 5. Power, annotation design and N (chosen 2026-11-12; owner to confirm)

- **Effect size:** the bundle's development D(0.25) on dev v2 + the 15 (pooled), **shrunk by half**.
  - This follows the power rule (DECISIONS.md 2026-11-11): no unadjusted resampling of the selection set. The halving
    is the stated adjustment.
- **Variability:** per-image ratio components from dev v2 + the 15 (25 images), resampled to N (2000 simulated sets,
  seed 1). Each simulated set gets the protocol's image bootstrap (2000 draws, seed 0).
- **Results** (H29 + V2 vs step − material, development effect halved: D(0.25) +0.013, D(0.5) +0.042;
  `walkthrough/study1e/power_designs.md`, `power_designs_ext.md`). Pairs = expected annotated pairs.

| annotation design per image | N | pairs | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 i + 25 m | 40 / 50 / 60 | 1,572 / 1,964 / 2,357 | 0.22 / 0.25 / 0.27 | 0.64 / 0.74 / 0.80 |
| 10 i + 30 m | 40 / 50 / 60 | 1,469 / 1,837 / 2,206 | 0.22 / 0.25 / 0.27 | 0.63 / 0.72 / 0.78 |
| 20 i + 20 m | 40 / 50 / 60 | 1,603 / 2,004 / 2,405 | 0.20 / 0.22 / 0.25 | 0.61 / 0.71 / 0.79 |
| full density (as HELDOUT §3) | 40 / 50 / 60 | 3,148 / 3,936 / 4,727 | 0.26 / 0.31 / 0.34 | 0.79 / 0.86 / 0.92 |
| 20 i + 20 m (extension) | 80 / 100 / 120 | 3,206 / 4,008 / 4,807 | 0.30 / 0.37 / 0.42 | 0.89 / 0.94 / 0.97 |
| 15 i + 25 m (extension) | 80 / 100 / 120 | 3,144 / 3,927 / 4,713 | 0.31 / 0.41 / 0.45 | 0.89 / 0.94 / 0.98 |

- **[corrected 2026-11-12, power audit]** This table now applies the halving as a shift: Study 1d V2 out-of-fold
  effect, D(0.25) +0.026 → +0.013. The earlier version (scaled differences) showed the power at the full effect, e.g.
  0.83 for 20 i + 20 m at N = 80. No design here reaches 0.8 at λ 0.25.

- **Chosen (owner, 2026-11-12): 20 i + 20 m per image, N = 80** (about 3,200 pairs). Its power, 0.83, was estimated
  with the Study 1d out-of-fold cells (sigmoid w ≤ 6).
- **[correction, 2026-11-12] The "halved" power figures in this section were not halved.** They scaled each pair's
  arm − reference difference by 0.5. D and every bootstrap replicate scale with it, so the sign of the lower bound,
  and hence the power, was unchanged. They are the power at the full development effect.
  - The figures the owner requested (information only; `walkthrough/study1e/bundle_fit.md`) shrink by shifting the
    effect, with variability kept:
    - LOIO unhalved (D(0.25) +0.014): 0.55 / 0.70 / 0.84 at N 80 / 120 / 160;
    - in-sample halved (+0.018): 0.30 / 0.42 / 0.52.
    - D(0.5): 1.00 and 0.81 / 0.93 / 0.99 respectively.
  - This section is otherwise held as is, pending the owner's decision on the fresh set.
- **[flag, owner] Power recomputed after the widened gate search** (`bundle_v2.py power`, same method, out-of-fold
  cells of the widened search, effect halved):

| N (20 i + 20 m) | pairs | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|
| 80 | 3,206 | 0.55 | 1.00 |
| 120 | 4,807 | 0.70 | 1.00 |
| 160 | 6,412 | 0.84 | 1.00 |
| 200 | 8,014 | 0.91 | 1.00 |

  - The out-of-fold effect fell because the widened search changes the choice when acharya_mrudula_039 or
    baskar_akilan_047 is held out. These are the two images that carry most of the gain, and the alternative settings
    do worse on them.
  - Pooled out-of-fold D(0.25) vs step − material is now +0.014 [−0.010, +0.039], against +0.026 before. The frozen
    setting itself is unchanged.
  - At this estimate, N = 80 has power 0.55 for λ 0.25. About 150 images would be needed for 0.8. λ 0.5 is fully
    powered at N = 80.
- **N is fixed here at approval.** If annotation has already passed N, the extra images are not scored. If it hasn't
  reached N, the test waits.
- **Caveats:** the effect is concentrated in a few development images, and the subsampled designs assume the
  annotated pairs are a random subset of a full annotation.

## 6. Known limitations

- **The bundle is developed on dev v2 + the 15**, so its development effect is optimistic; hence the halving.
- **Same annotation tools and protocol as the earlier sets.**
- **The weight-form definitions were fixed after dev** (pre-registered in VALIDATION_PROTOCOL before the 15 were
  scored).

## 7. Archive: candidate-1 power at the held-out effect size (superseded design)

- **Design:** pooled with the 15, kept for the record (`walkthrough/post_validation/fresh_power.md`).
- **Effect:** held-out D(0.25) +0.0038, D(0.5) +0.0145.
- **Fresh images for 80% power:**
  - D(0.25): about 200 pooled, about 220 fresh-only;
  - D(0.5): about 30–40.
- This drove the owner's decision not to test candidate 1 alone at λ 0.25.
- **[power audit 2026-11-12] Unaffected.** This estimate used the held-out effect as is (`post_validation.py
  fresh-power`): no shrinkage, so no scale-vs-shift error.
