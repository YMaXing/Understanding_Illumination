# Fresh random set: one bundled test (H29 + V2 vs step − material)

Status: DRAFT (revised 2026-11-12: bundle chosen (H29 + V2) and drafted, not frozen; nothing scored; owner approval needed)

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
- **Global (t, w) = (1, 6)**, fitted once on the 25 development images (pooled weight-form D(0.25) vs H29-only,
  +0.026 in sample). The same (t, w) is used for secondary 2.
  - **[flag, owner]** w = 6 is the largest value of the declared grid. A wider grid was not searched.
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
- **The counted N** (the first N annotated images in draw order) **is fixed in this protocol before any scoring.**
  Images annotated beyond N are not scored in this test.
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
  - per-class (where classes are available) and per-image tables.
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
| 15 i + 25 m | 40 / 50 / 60 | 1,572 / 1,964 / 2,357 | 0.55 / 0.64 / 0.70 | ≥ 0.99 |
| 10 i + 30 m | 40 / 50 / 60 | 1,469 / 1,837 / 2,206 | 0.52 / 0.59 / 0.65 | ≥ 0.99 |
| 20 i + 20 m | 40 / 50 / 60 | 1,603 / 2,004 / 2,405 | 0.55 / 0.65 / 0.72 | ≥ 0.99 |
| full density (as HELDOUT §3) | 40 / 50 / 60 | 3,148 / 3,936 / 4,727 | 0.72 / 0.80 / 0.86 | 1.00 |
| 20 i + 20 m (extension) | 80 / 100 / 120 | 3,206 / 4,008 / 4,807 | 0.83 / 0.89 / 0.94 | 1.00 |
| 15 i + 25 m (extension) | 80 / 100 / 120 | 3,144 / 3,927 / 4,713 | 0.80 / 0.89 / 0.93 | 1.00 |

- **Chosen (draft): full density, N = 60** (about 4,700 pairs). It is the cheapest design within the requested grid
  (N 40–60) with P(D(0.25)) ≥ 0.8.
- **[flag, owner] The fewest pairs:** 20 i + 20 m at N = 80 (about 3,200 pairs, power 0.83) needs about one third
  fewer pairs, but 20 more images. Which is cheaper depends on whether the annotation cost is per pair or per image.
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
