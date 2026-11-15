# Glossy evaluation set: H35's benefit (QUEUE 37)

Status: DRAFT (revised 2026-11-12: manual pre-registered screen replaces the gloss score; two tests: SM + H35, H29 + H35 (2026-11-13, replacing bundle + H35); Study 2 variants closed; nothing screened, annotated or run)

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

## 2. Image pool and selection: pre-registered manual screen (owner, 2026-11-12)

The automatic gloss score was dropped: it failed its calibration check (084 had G = 0; matte 075 and 076 were
flagged). The record is in `walkthrough/study2/gloss_prevalence.md`.

- **Pool and order:** the seeded draw sequence (`heldout_frozen/sample.json`), starting after the fresh set's maximum
  range.
  - The fresh set's maximum range is 160 counted images, the 160th eligible image from position 26 being at
    **position 199**, so screening starts at **position 200**.
  - Skipped: the 40 glossy dev images (development data, excluded from this test set), the held-out images, and
    sample.json's excluded list.
  - 267 screenable images (`glossy_test/screening/screen_list.json`).
- **Screen:** by the owner, blind to detector outputs, on tonemapped previews only, in strict draw order.
  - Tool: `glossy_screen.py build` → `outputs/glossy_screen/screen.html`. Own storage key `glossy_screen_v1`; no
    overlays.
- **Inclusion criterion (as shown on the page):** the image has a cast-shadow edge at least 50 px long on a
  **non-metal glossy surface**: car paint, painted metal or wood with visible sheen, glazed ceramic, polished stone.
- **Screening note (annotation-rule amendment, owner, 2026-11-14):** glass with an opaque backing (fabric or paper
  behind it) where the cast shadow is clearly visible counts as a non-metal glossy surface. The backing is the body
  reflection and the glass front surface is the additive term, as in H35's model. Clear glass and bare metal stay
  excluded. Pairs on such glass form a separate "glass-over-backing" stratum, reported separately in any glossy
  analysis (GLOSSY_ANNOTATION.md §4).
- **Recording:** every screened image gets yes / no and a one-line reason (`glossy_screen.py export` →
  `glossy_test/screening/screening.csv`). This also estimates the prevalence.
- **Test set:** the first 20 included images in draw order (`glossy_test/screening/test_set.json`).
- **No re-screening after annotation starts.** The screening file is hashed before any annotation, and its SHA-256 is
  recorded here.

## 3. Annotation

- Blind, with the frozen annotation tools (`frozen/SCORER_v4.json`).
- Pair sampling and review follow HELDOUT_PROTOCOL §3–4 (the same pair types and the same autosize / tool-A rules).
  The annotator never sees detections or G.
- Its own frozen snapshot (SHA-256 recorded before scoring) and its own manifest.

## 4. Arms (all frozen before selection)

| arm | definition | status |
|---|---|---|
| SM | frozen step − material | frozen (`frozen/MANIFEST.json`) |
| SM + H35 | H35 (all constraints, frozen settings) releasing pixels from the frozen material edges | **to freeze in `frozen/bundle_h35/`** on owner approval |
| H29 | H29 material edges (coarse check skipped where fine strength ≥ 8, pieces ≥ 10), frozen soft map 2/1, no gate | code frozen in `frozen/bundle_h29_v2/` (arm `h29`) |
| H29 + H35 | H29 with H35 (all constraints, frozen settings) releasing pixels from its material edges; soft map 2/1; no gate (declared 2026-11-13; no further tuning) | **to freeze as `frozen/bundle_h35/`** (with SM + H35), on owner approval |
| ~~bundle + H35~~ | **replaced by H29 + H35 (owner, 2026-11-13):** the frozen bundle is "mostly blanket weakening", not the colour-blind fix and not a downstream arm (DECISIONS.md 2026-11-12) | dropped |
| ~~Study 2 variants~~ | **closed (owner, 2026-11-12):** (a), (b), (c), the bias gate and the 2 × q68 tolerance did not improve on frozen H35 on synthetic data (`walkthrough/study2/synthetic.md`). Frozen H35 stays; the 084 bound question moves to the real glossy subset (development data). | closed |

- Each H35 arm is compared with its own base, using that base's soft map (SM 2/1, H29 2/1). H29 + H35 replaces
  bundle + H35 (owner, 2026-11-13), which had replaced C1 + H35 (2026-11-12).
- **The earlier ×1.5 bound variant is superseded by Study 2 variant (a)**, which addresses the same open question
  (084's bound binds).
- Before the freeze, Study 2 reports each variant's synthetic risk: glossy, glossy lightness-only (neutral and
  coloured S) and lightness-only.
- **Selection and annotation do not depend on the variants.** They may proceed before the freeze. No arm is run on a
  glossy-set image before the freeze.

## 5. Analysis (pass/fail weight form primary; as VALIDATION_PROTOCOL §4)

- Metrics: weight-form (pass/fail) recall and confusion_long are primary: both tests are mask changes (metric rule,
  DECISIONS.md 2026-11-12). Secondary: the continuous D(λ) (`study1f.py` definition) and the centre form.
- CIs: image bootstrap, 2000 draws, seed 0; LOO ranges.
- **Rule per comparison (H35 arm vs its base):**
  - **superiority on recall:** the Δ weight recall CI lower bound is > 0;
  - **and non-inferiority on confusion:** the Δ weight confusion_long CI upper bound is ≤ +0.01.
- **Order (fixed sequence, owner decision 2026-11-11; each test only if the previous passed):**
  1. SM + H35 vs SM;
  2. H29 + H35 vs H29 (owner, 2026-11-13; replacing bundle + H35, which had replaced C1 + H35).
  (The Study 2 variants are closed; no third test.)
- **Labels:** "superior and non-inferior" / "not shown" / "not tested (sequence stopped)".
- **No decision role:**
  - harm under zone / strict / weight, now and with the Laplacian restricted;
  - per-image R-ADD-like recoveries;
  - released-pixel counts;
  - per-image screening reasons (from the screen).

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

- the screening file (`glossy_test/screening/screening.csv`) and the test set (SHA-256);
- the manifest of `frozen/bundle_h35/` (SM + H35, H29 + H35);
- the snapshot of the glossy pairs;
- the scorer and its dev dry run.
