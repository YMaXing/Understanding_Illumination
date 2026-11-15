# Glossy evaluation set: H35's benefit (QUEUE 37)

Status: DRAFT (revised 2026-11-15: the primary test is SM + H35-SB vs SM, with frozen H35-SB = H35 with a surface bound, selected on the glossy dev subset. Second revision the same day: the primary is a two-part test, (a) superiority on glossy shadow recall and (b) non-inferiority on confusion, overall and on lightness-only glossy m pairs (§5). Overall D(0.25) / D(0.5) and H29 + H35-SB are secondary; frozen H35 is descriptive. Strata and thinning as the dev subset; L tag in the annotator. Nothing screened, annotated or run.)

**Naming (owner, 2026-11-15).** The glossy H35 variants were numbered V1–V3 on the dev subset: **V1 = H35-SB** (surface
bound), **V2 = H35-RP** (region percentile), **V3 = H35-CS** (coloured S). These are unrelated to Study 1d's V1–V4
z-gate variants (including the frozen bundle's V2). H35-SB is frozen as `frozen/sm_h35sb/` and `frozen/h29_h35sb/`;
the frozen directories are not renamed.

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
