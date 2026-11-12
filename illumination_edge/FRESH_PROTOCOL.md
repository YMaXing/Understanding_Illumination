# Fresh random set: one bundled test (H29 + colour-blind fix vs step − material)

Status: DRAFT (revised 2026-11-11 after the post-validation review; nothing scored; the bundle is not yet defined)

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
| **primary** | bundle | H29 + the colour-blind fix from Study 1 (if one is produced), soft width 2 / 1 | **to define and freeze** |
| secondary 1 | H29 alone | candidate 1's detections at soft width 2 / 1 (`export_weights.py --soft-r0 2 --soft-sigma 1`, arm candidate1) | detections frozen (`frozen/candidate1/`) |
| secondary 2 | colour-blind fix alone | step − material + the fix, soft width 2 / 1 | **to define and freeze** |

- Every arm uses the baseline's soft width (2 / 1), so the comparison is between detectors only.
  - **[flag, owner]** This assumes the soft width stays at 2 / 1 for the detector test. The lean is yes, since the
    width is now a loss hyperparameter.
- **If Study 1 produces no colour-blind fix:**
  - the bundle reduces to H29 alone, which becomes the primary;
  - secondary 2 is dropped;
  - this is recorded here before scoring.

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

## 5. Power and N (to compute once the bundle is defined)

- **Effect size:** the bundle's development D(0.25) on dev v2 + the 15 (pooled), **shrunk by half**.
  - This follows the power rule (DECISIONS.md 2026-11-11): no unadjusted resampling of the selection set. The halving
    is the stated adjustment.
- **Variability:** per-image ratio components from dev v2 + the 15 (25 images), resampled to N (2000 simulated sets,
  seed 1). Each simulated set gets the protocol's image bootstrap (2000 draws, seed 0).
- **Reported:** power for D(0.25) and D(0.5) at N ∈ {15, 30, 45, 60, 90, 120}, and the N for 80% power.
  - N is then fixed here, before any scoring.
  - If annotation has already passed N, the extra images are not scored. If it hasn't reached N, the test waits.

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
