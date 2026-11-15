# Glossy dev subset: evaluation plan (DRAFT, 2026-11-15; nothing scored)

**Status:** draft. The owner has decided the strata (2026-11-15) and approved D = 30 px, loosen-only α with k = 1, and
"097 bands" = taiwei_cui_097's G m pairs. **No scoring** until the owner's final confirmation, the DECISIONS.md record
and the label freeze (snapshot + SHA-256).

**What this is:** a descriptive evaluation on **development data** (12 glossy dev images), **not a test**.
- The frozen detector was run on these images earlier for the Study 2 gloss calibration (numbers only, never shown).
- H35 was developed on dev v2 (084).

## 1. Data

- **Labels:** `glossy_dev/annotation/pairs_2026-11-15T19-09-15.json`. It replaces `pairs_2026-11-15T07-13-48.json`;
  only G tags were added.
  - 1,428 pairs (i 671, m 589, b 168; G i 276, G m 182, G b 30), session `glossy_dev_12`.
  - 0 hard violations (`glossy_annot.py check`, 2026-11-15).
  - Frozen as a hashed snapshot before scoring; later changes only through an owner-verdict overlay.
- **Strata** (`glossy_dev/strata/*.json`; owner decisions 2026-11-15, resolved to t on the labels file; no pairs
  deleted):

  | stratum | size (thinned at 30 px) | definition | treatment |
  |---|---|---|---|
  | glass-over-backing | 8 (8) | glass with an opaque backing, cast shadow clearly visible (baskar_akilan_005) | reported separately |
  | glass-side | 51 (32) | a patch on clear glass (visaria_keval_025 facade, skylight and windows; acharya_mrudula_113 headlight lens over a chrome reflector) | kept in general precision data; excluded from H35's glossy risk measures even if tagged G; reported separately |
  | bare-metal | 31 (25) | at least one patch on a metallic-looking finish (bare, polished, chrome, or metallic-finish alloy); opaque paint on metal stays in the main set (113 bin, 113 wheel rims, 036 pillar, 036 light ring) | excluded from all glossy analyses; H35 misfire check only |

  The **main set** is all pairs not in a stratum.
- **Thinning:** within each (image, type), annotation order (t ascending). A pair is kept if its A–B midpoint is ≥ D px
  from every kept pair's midpoint.
  - **D = 30 px (approved 2026-11-15):** 1,015 of 1,428 kept; main set 950 of 1,338; main G set 314 of 449 (G i 170, G m
    120, G b 24) (`glossy_dev/strata/thinning.md`).
  - **Thinned = primary; all pairs = secondary.**
- **Inputs:**
  - images `image_data/glossy/` (read-only);
  - resize-512 ViT ISD maps (`outputs/glossy_dev/isd`, as used for the annotation tool);
  - geom_v1_1 (`outputs/glossy_dev/geom/stage_b/geom_v1_1`, generated 2026-11-15 with locally cached weights,
    offline, no visualisations).
- **Sky rule (as the held-out scorer):** pairs with any patch pixel on the geom_v1_1 sky mask are dropped. Sky covers
  visaria_keval_025 0.058, taiwei_cui_097 0.017 and acharya_mrudula_113 0.008 of the image; it is 0.000 (to three
  decimals) on the other 9.

## 2. Arms (frozen code and settings; no tuning)

| arm | definition | soft map |
|---|---|---|
| step − material (SM) | frozen baseline | 2 / 1 |
| SM + H35 | H35 (all constraints, frozen settings) releasing pixels from the frozen material edges | 2 / 1 |
| H29 | H29 material edges (coarse check skipped where fine strength ≥ 8, pieces ≥ 10) | 2 / 1 |
| H29 + H35 | H35 on H29's material edges | 2 / 1 |
| *descriptive:* SM, loosen-only α | per-image material tolerance α = max(tan(k · σ_ISD,img), 0.06), clipped to [0.04, 0.09], with σ_ISD,img from the study1d calibration on the image's own extended-continuation contours (study1e "loosen") | 2 / 1 |

**k = 1** (approved 2026-11-15).

## 3. Metrics

- **Primary:** pass/fail weight form. A pair is relaxed if w_illum < 0.5 anywhere in its edge zone (located edge ± 2
  px, 1 px band). |s(4)|-weighted.
- **Secondary:** the continuous relaxation metric (study1f: |s|-weighted mean of 1 − w_illum over the edge zone;
  continuous D(λ)).
- **Scopes:** pooled, per image, per stratum.
- **Risk measures (main set only):**
  1. **Recall on G i / b pairs** (shadow edges on glossy surfaces). Baseline SM recall on G i / b, and on matte i / b
     for comparison, is reported as the room to improve.
  2. **Confusion on G m pairs**, long-contour confusion as in the validation metric. The **097 bands** (taiwei_cui_097's
     G m pairs; approved 2026-11-15) are reported separately.
  3. **Overall D(0.25) / D(0.5)** = Δrecall − λ Δconf_long for each arm vs its base (SM + H35 vs SM, H29 + H35 vs H29;
     also each vs SM).
     - Image-bootstrap 95 % CIs (2000 draws, seed 0) and LOO ranges.
     - **Descriptive only:** 12 images, no decision rule.
- **H35 diagnostics:**
  - **Bare-metal misfire check:** under SM + H35 and H29 + H35, released material pixels within the bare-metal pairs'
    edge zones and patches. Also the count and |s|-weighted share of bare-metal m pairs that become relaxed.
  - **Per-image bound-hit rate of the fitted S:** the share of fitted surfaces where S sits at the bound set by the
    region's darkest 5 × 5 pixel.
- **Per-pair lists with crops (owner, 2026-11-15), per arm vs its base (SM + H35 vs SM, H29 + H35 vs H29):**
  - **(a1)** G i / b pairs (main set) that the arm **newly relaxes**;
  - **(a2)** G m pairs (main set) that the arm **newly confuses**.
  - Each listed pair gets an id, image, |s(4)|, |dpar| and pair D, plus context and close crops with the pair drawn
    (tonemapped image; no detector overlay).
- **Baseline's G i / b misses (owner, 2026-11-15):** the step − material misses among main-set G i / b pairs, classified
  with the walkthrough recall taxonomy (primary class plus flags: R-SAT, R-ADD, R-THIN, R-OFFSET, R-COINC, R-ISD,
  R-WEAK, …, as `walkthrough.classify`). Counts and |s|-weighted shares, thinned and all pairs.
- **Strata reporting:**
  - glass-over-backing: recall / confusion reported separately.
  - glass-side: precision data as usual, outside the glossy risk measures.
  - bare-metal: only the misfire check.
- **Both thinned (primary) and all pairs (secondary)** for every table.

## 4. Order of work after approval

1. Freeze the labels (snapshot + SHA-256) and record the confirmed strata and D.
2. Export pairs and compute per-pair descriptors (as the held-out scorer), and apply the sky rule.
3. Run the five arms. Detections for SM already exist (`outputs/glossy_dev/det`); H29 / H35 / α are computed from the
   frozen code.
4. Tables as §3. Readings descriptive.

## 5. Decisions

- Strata: owner decisions 2026-11-15 (`glossy_dev/strata/*.json`); final confirmation pending.
- Thinning D = 30 px, thinned primary, all pairs secondary (approved 2026-11-15).
- Loosen-only α: k = 1 (approved 2026-11-15).
- 097 bands = taiwei_cui_097's G m pairs (approved 2026-11-15).
