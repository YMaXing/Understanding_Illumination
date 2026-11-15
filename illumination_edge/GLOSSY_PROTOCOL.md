# Glossy evaluation set: H35's benefit (QUEUE 37)

Status: DRAFT (revised 2026-11-15: the primary test is now SM + H35-SB vs SM, with frozen H35-SB = H35 with a surface bound, selected on the glossy dev subset; H29 + H35-SB secondary; frozen H35 descriptive; strata and thinning as the dev subset; a lightness-only risk check with its margin still to be set by the owner. Nothing screened, annotated or run.)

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
- **New tag, required for the risk check (§5): lightness-only.**
  - The owner tags each G m pair whose two sides differ in lightness only (same hue), as for the dev subset's 097
    bands and 036 tiles.
  - It is tagged in screening or annotation, before any detection exists on the test images.
  - **[to do before annotation]** The annotator needs this tag: an `L` toggle like `G`, an annotate_pairs_v5 build
    option, self-tested.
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
- **Primary (decision): SM + H35-SB vs SM.**
  - Statistic: pass/fail weight-form **D(0.25) = Δrecall − 0.25 Δconf_long on all main-set pairs** of the test
    images (i, b and m, glossy or not; strata excluded), thinned at 30 px.
  - **Adopt if:**
    1. the 95 % image-bootstrap **lower bound of D(0.25) > 0**; **and**
    2. the **required risk check** passes: weight conf_long on the **G m lightness-only pairs** (owner-tagged, §3) does
       not increase by more than **M = [margin: to be set by the owner before scoring]**. Statistic: the CI upper bound
       of Δconf_long on those pairs ≤ M.
  - Otherwise: "not shown" (D) or "risk check failed".
  - **[flag]** "All main-set pairs" is read as all pair types of the main set, thinned as the dev subset. The all-pairs
    (unthinned) value is reported as secondary.
- **Secondary (reported, no adoption role): H29 + H35-SB vs H29**, the same statistic and risk check.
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

- **Power for the primary** (`walkthrough/study2/h35sb_power.md`; shift method on the 12 glossy dev images, 2000
  simulated sets; adopt if the 95 % lower bound of D(0.25) > 0):

  | design | target effect | N = 20 | N = 30 | N = 40 |
  |---|---|---|---|---|
  | dev density, thinned (primary) | dev effect halved (+0.0127) | 0.08 | 0.13 | 0.17 |
  | dev density, thinned (primary) | without baskar_akilan_030 (+0.0034) | 0.02 | 0.02 | 0.03 |
  | dev density, all pairs (secondary) | halved (+0.0186) | 0.18 | 0.28 | 0.37 |
  | dev density, all pairs (secondary) | without 030 (+0.0172) | 0.16 | 0.24 | 0.32 |
  | 15 i + 15 m per image | halved (+0.0127) | 0.12 | 0.23 | 0.34 |
  | 15 i + 15 m per image | without 030 (+0.0034) | 0.01 | 0.01 | 0.03 |

- **Power is low at every N considered.** The dev effect rests on two images, so the image-level spread is large, and
  the halved or without-030 effects are small against it.
- **A null here means "not shown on gloss-selected images", not "no effect".**
- The shift method is used throughout: the dev images are not resampled unadjusted, and variability is kept
  (DECISIONS.md 2026-11-11, -12).
- The owner sets N (the earlier decision was N_g = 20, 2026-11-11).

## 7. Pre-registration files (to fill before selection)

- the screening file (`glossy_test/screening/screening.csv`) and the test set (SHA-256);
- the manifests of `frozen/sm_h35sb/` and `frozen/h29_h35sb/` (SHA-256), and the runner `glossy_h35sb.py`;
- the risk-check margin M and the lightness-only tag build (self-tested);
- the snapshot of the glossy pairs (SHA-256), the strata lists and the thinning list;
- the scorer (the glossy_eval cells and statistics, frozen with the test protocol) and its dev dry run (the 12 dev
  images reproduce `walkthrough/study2/h35_variants.md`).
