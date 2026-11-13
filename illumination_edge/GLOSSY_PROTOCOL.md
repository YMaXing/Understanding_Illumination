# Glossy evaluation set: H35's benefit (QUEUE 37)

Status: DRAFT (revised 2026-11-12: test order with the frozen bundle; the 40 glossy dev images excluded; the gloss criterion FAILED its calibration check (§2); nothing selected, annotated or run)

## 1. Purpose and why a selected set

- **Test:** does H35 (the constrained additive-term model) recover shadow edges on glossy surfaces without adding
  confusion?
- **Why not a random set:**
  - On dev its whole effect was one image (084: 22 of 48 R-ADD misses recovered).
  - On the 15 held-out images it changed no pair.
  - A random set will mostly contain no glossy surfaces, so the benefit can only be measured on a set selected for
    gloss.
- **Consequences of selecting:** the result applies to gloss-selected images only. It is **not** an estimate for
  random images, and this set is kept separate from the fresh random set (FRESH_PROTOCOL.md).

## 2. Image pool and selection (image-only; no detector outputs)

- **Pool:** the seeded sequence `outputs/heldout/sample.json` (tracked copy `heldout_frozen/sample.json`; seed
  20261109).
  - Positions 1–25 are consumed.
  - The fresh random set takes the first N_f eligible images from position 26 (FRESH_PROTOCOL.md §3).
  - The fresh random set is annotated from position 26 in batches, and its N is fixed later (FRESH_PROTOCOL.md §3).
  - **The glossy scan therefore starts at position 251**, which leaves positions 26–250 to the fresh set. It skips
    used and excluded images, and any image already annotated for the fresh set.
  - **The 40 glossy dev images** (`image_data/glossy/`, owner's audit) are development data and are excluded from this
    test set (owner, 2026-11-12).
  - **[flag, owner]** 251 is my choice: the fresh set needs at most about 120 images plus skips (FRESH_PROTOCOL §5).
    Lean: 251.
- **Gloss criterion G** (computed from the image file only; no detector, ISD-free, no geometry network, no labels).
  On the 16-bit linear RGB image I:
  1. valid pixels: 0 < I_c < 65000 in every channel;
  2. blur at 5×5. Luma Y = mean_c I; chroma c = (max_c I − min_c I) / max_c I;
  3. highlight pixels: valid, Y ≥ the image's 99th percentile of valid Y, c ≤ 0.08 (near-neutral);
  4. highlight components: 8-connected, ≥ 4 px. One counts as **specular on a chromatic surface** when the median
     chroma of its 3–9 px outer ring is ≥ 0.25;
  5. **G** = the number of counted highlight pixels / the number of valid pixels × 10⁴. That is highlight area per
     10,000 px on chromatic surfaces.
- **Selection:**
  - Compute G on every eligible image of the pool before any annotation.
  - T = the 80th percentile of G over that pool. The file of G values is hashed and its SHA-256 recorded here.
  - Walk the sequence in draw order from the start position and take every image with G ≥ T until **N_g = 20**
    images are collected (§6).
  - Images excluded by the annotation tool's existing rules are skipped and logged.
- **Calibration check (Study 3), before selection** (this may revise the criterion; nothing else may):
  - On the whole val_set pool, 084 must rank in the top 20% by G.
  - The matte dev images (for example 075, 076, 082) should rank low.
  - Study 3 also reports the share of pool images flagged.
  - On the synthetic glossy set, G is reported but not required: the synthetic offset is a uniform sheen without
    highlights.
  - If the check fails, the criterion is revised on dev only and the check rerun. Every revision is logged.
- **[result 2026-11-12] The check FAILED** (`walkthrough/study2/gloss_prevalence.md`).
  - 084 has G = 0: rank 172 of 503, at the 33rd percentile, not flagged.
  - The matte dev images 075 and 076 are flagged (88th and 92nd percentiles).
  - Only 8 of the 27 category-A glossy images are flagged; 10 of 40 in all.
  - The specular-highlight criterion does not capture the gloss in these images. A revised criterion (on dev only)
    needs an owner decision before any selection.
- **[flag, owner] The criterion targets specular highlights, while H35 models an additive neutral term (sheen or
  ambient).** Both arise on glossy surfaces, but highlights are only a proxy for H35's condition.
  - The alternative is a chroma–luma slope: on additive-term surfaces, dark pixels are less saturated than bright
    pixels of the same hue. It is closer to H35's physics but confounded by the ISD (shadow colour), which is why it
    is not the default.
  - Lean: highlights as primary; report the slope statistic per selected image as a descriptor.

## 3. Annotation

- Blind, with the frozen annotation tools (`frozen/SCORER_v4.json`).
- Pair sampling and review follow HELDOUT_PROTOCOL §3–4 (the same pair types and the same autosize / tool-A rules).
  The annotator never sees detections or G.
- Its own frozen snapshot (SHA-256 recorded before scoring) and its own manifest.

## 4. Arms (all frozen before selection)

| arm | definition | status |
|---|---|---|
| SM | frozen step − material | frozen (`frozen/MANIFEST.json`) |
| SM + H35 | H35 (all constraints, frozen settings) releasing pixels from the frozen material edges | **to freeze** (new manifest) |
| bundle | H29 + V2 colour-blind gate (soft 2/1) | frozen (`frozen/bundle_h29_v2/`, 2026-11-12) |
| bundle + H35 | the bundle with H35 (all constraints) releasing pixels from its H29 material edges before the gate; whether V2's z uses the S-corrected step is decided from Study 2 item 7 before the freeze | **to freeze** |
| Study 2 variants | defined by Study 2 before any glossy-set data: (a) percentile darkest-pixel bound on same-surface pixels; (b) S on the direct–ambient illuminant line; (c) scene-calibrated S. Each is applied to its base as Study 2 specifies. | **to define and freeze after Study 2** |

- Each H35 arm is compared with its own base, using that base's soft map (SM 2/1, bundle 2/1). bundle + H35 replaces
  C1 + H35 (owner, 2026-11-12).
- **The earlier ×1.5 bound variant is superseded by Study 2 variant (a)**, which addresses the same open question
  (084's bound binds).
- Before the freeze, Study 2 reports each variant's synthetic risk: glossy, glossy lightness-only (neutral and
  coloured S) and lightness-only.
- **Selection and annotation do not depend on the variants.** They may proceed before the freeze. No arm is run on a
  glossy-set image before the freeze.

## 5. Analysis (weight form primary; as VALIDATION_PROTOCOL §4)

- Metrics: weight-form recall and confusion_long; centre form secondary.
- CIs: image bootstrap, 2000 draws, seed 0; LOO ranges.
- **Rule per comparison (H35 arm vs its base):**
  - **superiority on recall:** the Δ weight recall CI lower bound is > 0;
  - **and non-inferiority on confusion:** the Δ weight confusion_long CI upper bound is ≤ +0.01.
- **Order (fixed sequence, owner decision 2026-11-11; each test only if the previous passed):**
  1. SM + H35 vs SM;
  2. bundle + H35 vs bundle (replacing C1 + H35; owner, 2026-11-12);
  3. the Study 2 variants, in an order fixed at the freeze.
- **Labels:** "superior and non-inferior" / "not shown" / "not tested (sequence stopped)".
- **No decision role:**
  - harm under zone / strict / weight, now and with the Laplacian restricted;
  - per-image R-ADD-like recoveries;
  - released-pixel counts;
  - the per-image G and the slope statistic.

## 6. Sample size (descriptive; to be finalised before selection)

- **No independent effect estimate exists.** The only data are one dev image (084), which is also the selection
  image, and the synthetic glossy set (shadow recall +0.007).
  - Per the power rule (DECISIONS.md 2026-11-11), the dev images must not be resampled unadjusted.
- **N_g = 20 images** (owner decision 2026-11-11). Power is stated as a scenario rather than an estimate.
  - Scenario: a share p of the selected images respond like 084 (weight recall +0.15 on that image), and the others
    show no change.
  - The power for p ∈ {0.1, 0.2, 0.3} is computed from the 15 held-out images (no H35 change) plus 084's per-image
    effect, and reported here before selection.
  - Whether 20 is enough depends on p, which the gloss criterion's hit rate decides. A null here means "not shown on
    gloss-selected images", not "no effect".
  - **[power audit 2026-11-12]** No scenario power has been computed yet.
    - The mixture scenario (a share p of images respond like 084) changes the effect through which images carry it, not
      by scaling per-pair differences, so it is not affected by the scale-vs-shift error.
    - Any shrinkage of an effect here must be a shift of the bootstrap distribution, with variability kept (DECISIONS.md
      2026-11-12).

## 7. Pre-registration files (to fill before selection)

- G values on the pool and T;
- the selection log;
- the manifests of SM + H35 and the Study 2 variants;
- the snapshot of the glossy pairs;
- the scorer and its dev dry run.
