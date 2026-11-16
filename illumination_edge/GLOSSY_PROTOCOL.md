# Glossy evaluation set: H35's benefit (QUEUE 37)

Status: DRAFT (revised again 2026-11-15, owner): **the glossy validation is now a blind confirmation set (§0).** The
owner's 40 hand-picked glossy images are all the glossy images in the ~500-image dataset (prevalence about 8 %), so the
draw-order screening plan is dropped: the pool is exhausted. §0 is the current design. §§1–7 below are the earlier
designs, kept for the record; where they conflict with §0, §0 holds. Scored 2026-11-15: FAILED (§0.6).

**Naming (owner, 2026-11-15).** The glossy H35 variants were numbered V1–V3 on the dev subset: **V1 = H35-SB** (surface
bound), **V2 = H35-RP** (region percentile), **V3 = H35-CS** (coloured S). These are unrelated to Study 1d's V1–V4
z-gate variants (including the frozen bundle's V2). H35-SB is frozen as `frozen/sm_h35sb/` and `frozen/h29_h35sb/`;
the frozen directories are not renamed.


## 0. Confirmation set (current design; draft, owner 2026-11-15)

### 0.1 Why a confirmation set, not a test

- **The glossy pool is exhausted.** The owner's 40 hand-picked glossy images (`image_data/glossy/glossy_40_audit.csv`)
  are all the glossy images in the ~500-image dataset, a prevalence of about 8 %.
  - Screening in draw order (§2) would find no new glossy images, so it is dropped.
  - The fresh random set (FRESH_PROTOCOL.md) excludes all 40.
- What is left is a **small, blind, pre-declared confirmation set.** Its criteria are descriptive checks of consistency
  with the development evidence. They are **not a powered test** and not an adoption rule.
  - H29 + H35-SB is the working default on development evidence (DECISIONS.md 2026-11-15), and this set does not
    change that status.

### 0.2 Images

- **Confirmation set (annotated, blind): the 9 independent category-A images.**
  - acharya_mrudula_048, acharya_mrudula_076, adke_neel_006, adke_neel_007, amir_adnan_044, taiwei_cui_089,
    visaria_keval_042, visaria_keval_069, visaria_keval_094.
- **Metal misfire check only (no annotation): the 5 category-B images.**
  - acharya_mrudula_111, baskar_akilan_045, baskar_akilan_057, taiwei_cui_104, visaria_keval_016.
- **The 28 hand-picked images not in the dev subset:**
  - 6 category-A images share a scene cluster with a dev image and are excluded:
    - baskar_akilan_032 (bus, with 030);
    - baskar_akilan_043 (chair, with 013);
    - taiwei_cui_101 (planter, with 100);
    - gade_surabhi_011 and gade_surabhi_014 (cars, with 013);
    - acharya_mrudula_071 (fence / box, with 072).
  - Categories C (indoor / soft light) and D (glossy parts minor) are not used.

| category | image | scene cluster | content (owner's audit) | role |
|---|---|---|---|---|
| A | acharya_mrudula_048 | car-acharya-048 | red car paint; shadows near car body | **confirmation set (efficacy + safety)** |
| A | acharya_mrudula_071 | fence-acharya-071-072 | brown painted box, person/fence shadows | excluded: same scene cluster as a dev image |
| A | acharya_mrudula_076 | alley-acharya-076 | silver car in alley, partial shade | **confirmation set (efficacy + safety)** |
| A | adke_neel_006 | wall-adke-006 | smooth white panel wall with shadow edge; window glass | **confirmation set (efficacy + safety)** |
| A | adke_neel_007 | hydrant-adke-007 | painted hydrant, curved shading + lamp shadow | **confirmation set (efficacy + safety)** |
| A | amir_adnan_044 | street-amir-044 | white SUV, street tree shadows | **confirmation set (efficacy + safety)** |
| A | baskar_akilan_032 | bus-baskar-030-032 | same bus and tree shadows, shifted | excluded: same scene cluster as a dev image |
| A | baskar_akilan_043 | chair-baskar-013-043 | same chair, other view | excluded: same scene cluster as a dev image |
| A | gade_surabhi_011 | cars-gade-011-013-014 | black glossy car + white car, shadows | excluded: same scene cluster as a dev image |
| A | gade_surabhi_014 | cars-gade-011-013-014 | white SUV front, kerb shadow | excluded: same scene cluster as a dev image |
| A | taiwei_cui_089 | box-taiwei-089 | green painted utility box, mostly shading edges | **confirmation set (efficacy + safety)** |
| A | taiwei_cui_101 | planter-taiwei-100-101 | same planter, other view | excluded: same scene cluster as a dev image |
| A | visaria_keval_042 | pole-visaria-042 | painted pole, steel railings, granite wall shadows | **confirmation set (efficacy + safety)** |
| A | visaria_keval_069 | hydrant-visaria-069 | black/yellow hydrant, curved shading | **confirmation set (efficacy + safety)** |
| A | visaria_keval_094 | car-visaria-094 | dark grey car, person shadow nearby | **confirmation set (efficacy + safety)** |
| B | acharya_mrudula_111 | bin-acharya-111 | stainless bin lid + concrete base with person shadow | **metal misfire check only** (no annotation) |
| B | baskar_akilan_045 | panel-baskar-045 | brushed steel panel + blue painted strip, shadow edge | **metal misfire check only** (no annotation) |
| B | baskar_akilan_057 | plate-baskar-057 | steel diamond plate with shadow edge | **metal misfire check only** (no annotation) |
| B | taiwei_cui_104 | bin-taiwei-104 | steel/painted bin with shadow | **metal misfire check only** (no annotation) |
| B | visaria_keval_016 | statue-visaria-016 | bronze statue, granite paving | **metal misfire check only** (no annotation) |
| C | visaria_keval_002 | indoor-visaria-002 | indoor steel bin, glass door; soft light | not used (indoor / soft light) |
| C | visaria_keval_004 | indoor-visaria-004 | indoor table/chair, window light | not used (indoor / soft light) |
| C | visaria_keval_007 | indoor-visaria-007 | indoor glossy chair shell, window-light shadows on carpet | not used (indoor / soft light) |
| D | acharya_mrudula_036 | street-acharya-036 | shadows mostly on matte sidewalk/grass; car small | not used (glossy parts minor or absent) |
| D | adke_neel_003 | building-adke-003 | overcast/soft light; car at edge | not used (glossy parts minor or absent) |
| D | adke_neel_043 | paving-adke-043 | shadows on brick/kerb; glossy parts minor | not used (glossy parts minor or absent) |
| D | amir_adnan_055 | crosswalk-amir-055 | crosswalk paint lines: useful for colour-blind, not glossy | not used (glossy parts minor or absent) |
| D | visaria_keval_068 | street-visaria-068 | dark scene; glossy objects far | not used (glossy parts minor or absent) |

- **Not used in H35-SB's design (checked 2026-11-15).**
  - H35-SB was audited, varied, selected and frozen on the 12 glossy dev images only (`glossy_eval`, `glossy_h35audit`,
    `glossy_h35var`, `glossy_h35sb` all read the 12-image `glossy` config).
  - No H35 or H35-SB output, no annotation and no overlay exists for any of the 28.
  - **Earlier exposure, numbers only:**
    - The frozen step − material detector ran on all 40 for the Study 2 gloss-gate calibration
      (`walkthrough/study2/gate.md`: per-image bias and contour counts; the gate was not adopted).
    - The image-only gloss score was computed on all 40 (`gloss_prevalence.md`).
    - The images appear in `heldout_frozen/sample.json` only as members of the draw pool.
  - **[flag]** The owner chose the 40 and assigned their categories by eye. The confirmation set is therefore
    gloss-selected and owner-selected, and its result applies to such images only.

### 0.3 Annotation (blind)

- Same tool and addendum as the dev subset: `annotate_pairs_v5.py` and GLOSSY_ANNOTATION.md (§7 there gives this
  session).
  - Spacing as the guide: about 1 pair per 50 px along an edge.
  - G and L tags; at least 10 L pairs in the set as a target (L = G m pairs whose sides differ in lightness only).
- **Session `glossy_confirm_9`.** Own storage key; prepared with `glossy_confirm_annot.py prepare`; self-test PASS.
- No detection is shown and no arm runs on these images until the labels are frozen
  (`glossy_confirm_annot.py freeze` refuses if a detector output folder exists).
- **Strata as the dev subset,** listed by the owner after annotation and before scoring:
  - glass-over-backing: reported separately;
  - glass-side: excluded from the glossy safety lists;
  - bare-metal: excluded from all glossy measures, e.g. visaria_keval_042's steel railings.
- **Thinning at 30 px as the dev subset;** both the thinned and the all-pairs values are reported.

### 0.4 Criteria (pre-declared, descriptive): H29 + H35-SB vs H29

Arms: frozen `h29_h35sb` and its base H29, soft map 2 / 1 (`glossy_h35sb.py run`). Weight form, |s(4)|-weighted, main
set (strata excluded).

- **Efficacy:** the share of the G i/b weight that H29 misses which H35-SB recovers.
  - "Missed" means no edge-zone pixel with w_illum < 0.5 under H29; "recovered" means relaxed under H29 + H35-SB.
  - Passes if the point estimate is **≥ 0.23**. The image-bootstrap CI (2000 draws, seed 0) is reported.
  - **Why 0.23 (owner, 2026-11-15):** it is half the dev efficacy of this same quantity, 0.452 on the 12 glossy dev
    images (thinned main set; `walkthrough/study2/glossy_v2_power.md`).
    - The earlier 0.33 came from the share of the unconstrained ceiling's gain, a different quantity (gain over the
      ceiling, not the share of H29's misses recovered).
  - **Evaluable only if the set has ≥ 5 such missed pairs.** Otherwise "not evaluable".
- **Safety, all of:**
  1. **No new confusion on G m and L pairs.** No main-set G m pair (L pairs included) goes from not confused to
     confused (weight form, nearest detection on a contour ≥ 16 px). Any such pair is listed with a crop.
  2. **Overall D(0.25) point ≥ −0.005**, on all main-set pairs of the 9 images.
  3. **No released pixels on metal surfaces in the 5 B images.**
     - Released pixels = H29 material pixels that H29 + H35-SB removes.
     - Each released piece is shown on a crop of the tonemapped image, and the owner verifies from the crops that none
       lies on a metal surface.
- **Outcome label:**
  - **"failed (reason)"** if any safety criterion fails, or if efficacy is evaluable and below 0.23. Every failing
    criterion is named.
  - **"not evaluable"** if every safety criterion passes but efficacy is not evaluable (< 5 missed pairs).
  - **"consistent"** if every safety criterion passes and efficacy is evaluable and ≥ 0.23.
- **Reported, no role in the label:**
  - SM + H35-SB vs SM, the same quantities;
  - the CIs and per-image values;
  - all-pairs (unthinned) values;
  - the glass-over-backing stratum.
- **Pre-declared sensitivity line (owner, 2026-11-15; added before any freeze):** efficacy and safety recomputed
  without the dominant image.
  - **Dominant image:** the image with the largest share of the |s(4)|-weighted main-set G i/b weight (thinned main
    set). It is fixed from the frozen labels and |s(4)| before any arm runs.
    - From the labels at QC, visaria_keval_042 holds 69 of the 133 thinned G i/b pairs (52 %) and is expected to be
      that image. The weighted share decides.
  - **Recomputed without it:** efficacy (with its "≥ 5 missed pairs" rule), the new-confusion list on G m / L pairs,
    and overall D(0.25). The B-image metal check is unaffected.
  - The line gets its own label using the same rules ("consistent" / "failed (reason)" / "not evaluable").
  - **Qualifier (owner, 2026-11-15):** if the pooled outcome is "consistent" but the sensitivity line is not, the
    outcome is reported as **"consistent (rests on one image: <image>)"**. Otherwise the sensitivity label is
    reported next to the outcome label without changing it.
- **Per-image efficacy (pre-declared, descriptive):** for every image with at least one H29-missed G i/b pair, the
  share of its missed weight that is recovered, with its number of missed pairs.
- **Readings (accepted by the owner, 2026-11-15):**
  - Efficacy and D(0.25) use the thinned main set (as the dev subset), and "≥ 5 missed pairs" is counted there. The
    new-confusion list uses all main-set pairs, since thinning could hide a confusion.
  - The B-image crops are rendered only after the A labels are frozen.
  - A pair confused under both arms is not "new".
  - L pairs are G m pairs, so criterion 1 covers both.

### 0.5 Order of work

1. Annotate the 9 A images (session `glossy_confirm_9`), run QC, then list the strata.
2. Freeze the labels (`glossy_confirm_annot.py freeze`: SHA-256, read-only).
3. Run the frozen arms on the 9 A and 5 B images.
4. Score the 9 A images under §0.4.
5. Render the B-image crops for the owner's metal check.
6. Report with the outcome label.

**[superseded]** The power analysis for a 29 / 39-image set (9 hand-picked + 20 / 30 screened;
`walkthrough/study2/glossy_v2_power.md`) was computed before the pool was found exhausted. It is kept for the record
only.


### 0.6 Result (2026-11-15; run after the blind freeze; `walkthrough/study2/glossy_confirm.md`)

- **Outcome label: FAILED** on efficacy, safety 1 and safety 3:
  "failed (new confusion on 2 G m / L pairs; released pixels on metal (B images); efficacy 0.086 < 0.23)".
  - **Efficacy:** 0.086 (CI 0.000–0.199). 1 of 13 H29-missed G i/b pairs recovered. Evaluable.
  - **Safety 1:** 2 new G m confusions on acharya_mrudula_048 (one an L pair).
  - **Safety 2:** overall D(0.25) −0.0007 [−0.0077, +0.0051]. Passes.
  - **Safety 3: FAIL** (owner verdict from the crops, `outputs/glossy_confirm_run/metal/verdict.json`): misfires on
    bare / polished metal in 4 of the 5 B images.

    | B image | released px | on metal | share of the image's released px | notes |
    |---|---|---|---|---|
    | acharya_mrudula_111 | 159 | 15 | 9.4 % | group 3 on bare metal; the others on painted metal (not metal) |
    | baskar_akilan_045 | 203 | 203 | 100 % | all groups on polished metal |
    | baskar_akilan_057 | 0 | 0 | – | no released pixels |
    | taiwei_cui_104 | 276 | 137 | 49.6 % | groups 1, 2, 8 not metal, the other shown groups on metal; 34 px in 7 groups not shown in the tab (not judged) |
    | visaria_keval_016 | 1,084 | 32 | 3.0 % | group 8 on metal; the other shown groups are wrong releases on non-metal surfaces; 591 px in 57 groups not shown (not judged) |
    | all 5 | 1,722 | 387 | 22.5 % | |

  - **[flag]** The tab showed at most 10 groups per image (largest first). "All other groups" was applied to the
    shown groups only. If 104's unshown groups are metal too, its share is 62.0 % (171 px).
- **Sensitivity line** (without visaria_keval_042): failed for the same reasons (efficacy 0.103).
- **Owner, post hoc:** H29 + H35-SB is retained as the working default by owner judgement. It failed blind
  confirmation and is not validated (DECISIONS.md 2026-11-15).

## 1. Purpose and why a selected set

- **Test (revised 2026-11-15):** does **H35-SB** recover shadow edges on glossy surfaces without adding net confusion?
  - H35-SB is the constrained additive-term model with its darkest-pixel bound replaced by a surface bound
    (`frozen/sm_h35sb`, `frozen/h29_h35sb`).
  - Why the change: on the 12-image glossy dev subset, frozen H35 changed no glossy pair. The darkest-pixel bound
    blocked 0.92 of its target (R-ADD) misses, and H35-SB was selected under a pre-declared rule
    (`walkthrough/study2/h35_audit.md`, `h35_variants.md`).
- **Why not a random set:**
  - On dev its whole effect was one image (084: 22 of 48 R-ADD misses recovered).
  - On the 15 held-out images it changed no pair.
  - A random set will mostly contain no glossy surfaces, so the benefit can only be measured on a set selected for
    gloss.
- **Consequences of selecting:** the result applies to gloss-selected images only. It is **not** an estimate for
  random images, and this set is kept separate from the fresh random set (FRESH_PROTOCOL.md).

## 2. Image pool and selection: pre-registered manual screen (owner, 2026-11-12)

> **Superseded (2026-11-15) by §0** (pool exhausted; confirmation set). Kept for the record.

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

- Blind, with the frozen annotation tools (`frozen/SCORER_v4.json`; the glossy session features of
  `annotate_pairs_v5.py`).
- Pair sampling and review follow HELDOUT_PROTOCOL §3–4. The annotator never sees detections.
- **Glossy tags and rules as the dev subset** (GLOSSY_ANNOTATION.md, including the 2026-11-14 amendments):
  - **G** on pairs on glossy surfaces.
  - Patches off specular highlights.
  - Glass-with-backing allowed, tagged G.
  - m pairs may have one patch on clear glass.
  - Bare metal and chrome are not glossy surfaces.
- **New tag, required for the non-inferiority part (b) of the primary (§5): lightness-only (L).**
  - The owner tags each G m pair whose two sides differ in lightness only (same hue), as for the dev subset's 097
    bands and 036 tiles.
  - It is tagged in annotation, before any detection exists on the test images.
  - Tool: the `L` toggle, `annotate_pairs_v5.py build --lightness-tag` (added 2026-11-15).
    - It works on m pairs only and is refused on i / b pairs.
    - It tags the pair just placed; in edit mode and the m review it toggles the selected pair as a logged edit.
    - It is shown on the overlay ("L") and in the m-review banner and badge, saved as `"lightness": true`, and exported
      as the `lightness` column (`export --lightness-tag`).
    - Self-tested in builds with session + G + L, session + G, and no options (all PASS).
  - **L m pairs** = main-set m pairs tagged both G and L.
  - **Annotation target (owner, 2026-11-15): at least 10 L m pairs in the test set.**
    - **[flag]** Lean: counted after the 30 px thinning, since the L check is scored on thinned pairs. The unthinned
      count is reported too.
- **Spacing: annotate at the guide spacing, about 1 pair per 50 px along an edge** (ANNOTATION_GUIDE.md). Thinning at
  30 px (below) then removes only denser placements.
- **Strata, defined before scoring, as the dev subset:**

  | stratum | membership | treatment |
  |---|---|---|
  | glass-over-backing | patches on glass with an opaque backing | reported separately |
  | glass-side | a patch on clear glass | kept in the general precision data, excluded from the glossy risk measures even if tagged G, reported separately |
  | bare-metal | at least one patch on a metallic-looking finish (bare, polished, chrome, metallic-finish alloy); opaque paint on metal stays in the main set | excluded from all glossy analyses; H35 / H35-SB misfire check only |

  - The owner lists the members after annotation and before scoring.
  - **Main set** = all pairs in no stratum.
- **Thinning (as the dev subset): D = 30 px.**
  - Within each (image, type), annotation order, greedy on A–B midpoints (`glossy_strata.py thin`).
  - **Thinned is primary, all pairs secondary.**
- Its own frozen snapshot (SHA-256 recorded before scoring) and its own manifest.

## 4. Arms (all frozen before selection)

| arm | definition | role | status |
|---|---|---|---|
| SM | frozen step − material, soft map 2 / 1 | base | frozen (`frozen/MANIFEST.json`) |
| **SM + H35-SB** | H35-SB (surface bound: S ≤ the 5th percentile over the surface's candidate pixels of 0.95 min(A, B); otherwise H35: surface-shared neutral S, cos ≥ 0.5, D < 2) releasing pixels from the frozen material edges; soft 2 / 1 | **primary** | **frozen 2026-11-15** (`frozen/sm_h35sb/`; runner `glossy_h35sb.py run`) |
| H29 | H29 material edges (coarse check skipped where fine strength ≥ 8, pieces ≥ 10); soft 2 / 1 | base of the secondary | frozen (`frozen/candidate1/` material; `glossy_h35sb.py` arm `h29`) |
| **H29 + H35-SB** | H35-SB on H29's material edges; soft 2 / 1 | **secondary** | **frozen 2026-11-15** (`frozen/h29_h35sb/`) |
| SM + H35, H29 + H35 | frozen H35 (all constraints; `frozen/c1_h35` code, `walkthrough_h35`) on each base; soft 2 / 1 | descriptive only | code frozen |
| ~~bundle + H35~~, ~~Study 2 variants~~ | replaced / closed (DECISIONS.md 2026-11-12, -13) | – | dropped |

- **Verification:** `glossy_h35sb.py verify` reproduced the dev H35-SB and base cells exactly (0 mismatches) before the freeze
  (`outputs/frozen_verify/glossy_h35sb_dev.json`).
- No arm is run on a glossy-test image before the labels are frozen.

## 5. Analysis

> **Superseded (2026-11-15) by §0** (pool exhausted; confirmation set). Kept for the record.

- **Metrics:** weight form (pass/fail) is primary for these mask changes (metric rule, DECISIONS.md 2026-11-12):
  - recall = i+b pairs with w_illum < 0.5 in the edge zone;
  - conf_long = m pairs relaxed in the edge zone with the nearest detection on a contour ≥ 16 px.
  - |s(4)|-weighted, pooled over images.
  - The continuous D(λ) and the centre form are secondary.
- **CIs:** image bootstrap (2000 draws, seed 0), plus LOO ranges.
- **Primary (decision; revised 2026-11-15): SM + H35-SB vs SM, a two-part test.**
  - Image bootstrap, 2000 draws, seed 0. Main set (strata excluded), thinned at 30 px, weight form, |s(4)|-weighted.
  - **(a) Superiority:** Δ recall on the **main-set G i/b pairs**. Passes if the **95 % lower bound is > 0**.
  - **(b) Non-inferiority, both of:**
    1. Δ conf_long (weight form, contours ≥ 16 px) on the **whole main set** (all m pairs). Passes if the **95 % upper
       bound is ≤ +0.01**.
    2. Δ conf_long on the **owner-tagged glossy lightness-only (L) m pairs** (§3). Passes if it is **≤ +0.05**.
  - **Adopt if (a) and (b) both pass.** Otherwise report "benefit not shown" (a) or "non-inferiority not shown" (b1 or
    b2).
  - **Readings of the rule (accepted by the owner, 2026-11-15):**
    - 95 % bounds are the 2.5 % and 97.5 % percentiles of the bootstrap, as in every earlier test.
    - (b2) is read as the **point estimate** ≤ +0.05, since the rule gives a bound only for (b1). The 95 % upper bound
      for (b2) is reported alongside it.
    - If the test set has no L m pairs, (b2) cannot be evaluated. Report that, and decide on (a) and (b1) only.
- **Secondary (reported, no adoption role):**
  - weight-form D(0.25) and D(0.5) on all main-set pairs, with CI and LOO (the former primary statistic);
  - H29 + H35-SB vs H29, with the same two-part test;
  - all pairs (unthinned) for every primary quantity.
- **Descriptive:**
  - frozen H35 on each base;
  - glossy shadow recall (G i/b) and G m confusion;
  - the 097-like lightness-only bands;
  - per image and per stratum;
  - per-pair lists with crops (newly relaxed G i/b, newly confused m);
  - the bare-metal misfire check;
  - the continuous metric.
- **No decision role:** harm under zone / strict / weight; released-pixel counts; per-image screening reasons.

## 6. Sample size (descriptive; the owner sets N before selection)

> **Superseded (2026-11-15) by §0** (pool exhausted; confirmation set). Kept for the record.

- **Power for the two-part primary** (`walkthrough/study2/h35sb_power_2part.md`, `glossy_power_2part.py`).
  - Shift method on the 12 glossy dev images: 2000 simulated sets (seed 1), inner image bootstrap 2000 (seed 0),
    thinned main set.
  - **[flag]** L is untagged on dev. Its proxy is the G m pairs whose descriptor angle class is "lightness-like".
  - Scenarios:
    - dev effect;
    - halved: recall gain halved, confusion at the dev values (conservative);
    - without baskar_akilan_030: all quantities at their 11-image values.

  | scenario | N | P(a) | P(b) | P(a and b) | share ≥ 4 benefiting images |
  |---|---|---|---|---|---|
  | dev effect | 20 / 30 / 40 | 1.00 / 1.00 / 1.00 (unshifted 0.44 / 0.76 / 0.93) | 0.15 / 0.15 / 0.16 | 0.15 / 0.15 / 0.16 | 0.44 / 0.76 / 0.93 |
  | halved | 20 / 30 / 40 | 0.18 / 0.30 / 0.41 | 0.15 / 0.15 / 0.16 | 0.03 / 0.04 / 0.05 | 0.44 / 0.76 / 0.93 |
  | without 030 | 20 / 30 / 40 | 0.10 / 0.16 / 0.21 | 0.12 / 0.11 / 0.10 | 0.01 / 0.01 / 0.02 | 0.44 / 0.76 / 0.93 |

- **(b1) binds.** The dev Δconf_long on the whole main set (+0.0078) is close to the +0.01 margin, and comes from two
  images (taiwei_cui_105, taiwei_cui_100).
  - P(b1) stays at 0.10–0.16 for every N.
  - A margin of about +0.018 to +0.024 would give P(b1) = 0.8.
- **(b2) is uninformative on dev.** The L proxy shows no change on any dev image. The synthetic glossy lightness-only
  rise (+0.086) exceeds +0.05.
- **(a) depends on how many benefiting images are drawn** (dev: 030 and 105).
  - The unshifted P(a) equals the share of sets with ≥ 4 benefiting images.
  - At the dev effect, the shifted P(a) = 1.00 is an artefact of a negative shift.
- **A null here means "not shown on gloss-selected images", not "no effect".**
- The shift method is used throughout: the dev images are not resampled unadjusted, and per-pair differences are
  never scaled (DECISIONS.md 2026-11-11, -12).
- The former primary's power (`h35sb_power.md`) is kept for the record.
- The owner sets N (the earlier decision was N_g = 20, 2026-11-11).

## 7. Pre-registration files (to fill before selection)

- the screening file (`glossy_test/screening/screening.csv`) and the test set (SHA-256);
- the manifests of `frozen/sm_h35sb/` and `frozen/h29_h35sb/` (SHA-256), and the runner `glossy_h35sb.py`;
- the two-part rule as written in §5 (margins +0.01 and +0.05), and the `--lightness-tag` build (self-tested);
- the snapshot of the glossy pairs (SHA-256), the strata lists and the thinning list;
- the scorer (the glossy_eval cells and statistics, frozen with the test protocol) and its dev dry run (the 12 dev
  images reproduce `walkthrough/study2/h35_variants.md`).
