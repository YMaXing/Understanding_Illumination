# Failure walkthrough, Step 1: descriptors, case diagnostics, check set (descriptive only)

No detector, label or parameter was changed.

> **Update 2026-11-11:** the owner adopted the proposed precision order and the near-boundary rule. The check set now
> agrees 23 / 23. Current counts, the ±25% threshold sensitivity and A2(e) are in `addendum.md`; the "stated order"
> columns below are historical.

Detail files:
- `tables.md`: the QUEUE A–C tables for dev, dev without 084, and held-out;
- `cases.md`: the E15–E24 case diagnostics;
- `checkset.md`: the check-set table;
- `fig/`: profiles and crops.

Rules: `../TAXONOMY.md`. Queue: `../QUEUE.md`.

## 1. What was built, and checks

- **`step_probe.py`** (runs in `../edges`): the step detector's own per-scale quantities for all 25 images:
  - Canny, Sobel magnitude, two-sided test and Sa at σ 2/4/8/16;
  - its rebuilt output equals the saved raw-step masks bit for bit, **25 / 25**.
- **`walkthrough.py cache`:** the material detector's internals (fine and coarse strength, coarse edges, support);
  `edges` equals the saved material masks bit for bit, **25 / 25**.
- **`walkthrough.py desc`:** per-pair descriptors (QUEUE A–C) and taxonomy classes for dev (871 pairs) and held-out
  (1,098).
  - Rebuilt step − material (raw ∧ ¬dist ≤ 2 px) equals the frozen detections on every image.
  - Recall misses and m confusions equal the scorer's: dev 76 / 189, held-out 50 / 276.
- **Review tool (item 13):** both sets now show every new field and flag, the class under both orders, and
  class-specific explanations.
  - It has a saturation layer (key 7) and a full layer-colour legend.
  - It has a walkthrough-class filter.
  - Self-test: held-out 235 / 235, dev 157 / 157. All earlier scorer and decomposition checks pass, and the class
    counts equal the descriptor file.
- **Notes importer (item 14):**
  - `walkthrough.py notes CSV` tabulates your tags against the computed classes (→ `notes_vs_classes.md`);
  - `failure_review.py build --notes CSV` shows them beside the classes.
  - Tested on a synthetic CSV.
  - **I found no exported notes file** (not in your Windows Downloads or the project). Give me its path and I'll
    import it.

## 2. Check set: your diagnosis vs the automatic class

| case | your diagnosis | automatic, stated order | automatic, proposed order (§4.1) | flags |
|---|---|---|---|---|
| F1 (084 wall: 3 i pairs cross it) | R-ADD | R-ADD ×3 | R-ADD ×3 | R-ADD |
| F2 | R-THIN | R-THIN | R-THIN | R-THIN, R-OFFSET |
| F3 | P-COLOURBLIND | P-COLOURBLIND | P-COLOURBLIND | — |
| F4 | P-OFFSET + P-LATENT | **unclassified** | **unclassified** | P-LATENT |
| F5 | P-DARK + P-LATENT | P-DARK | P-DARK | P-LATENT |
| F6 | P-PATCH | P-PATCH | P-PATCH | P-FAR, P-LATENT |
| F7 | P-PATCH | P-PATCH | P-PATCH | P-FAR, P-LATENT |
| F9 | P-PATCH | **P-SEAM** | P-PATCH | P-SEAM, P-FAR, P-LATENT |
| F8 | P-FAR | **P-COLOURBLIND** | P-FAR | P-COLOURBLIND, P-OFFSET, P-LATENT |
| F10 | P-FAR + P-LABEL? | **P-SEAM** | P-FAR | P-SEAM, P-LATENT (no LABEL?) |
| F11 (+4 b pairs on the edge) | R-COINC | R-COINC ×5 | R-COINC ×5 | — |
| F12 | R-OFFSET + R-ADD | R-ADD | R-ADD | R-OFFSET |
| F13 | R-THIN | R-THIN | R-THIN | — |
| F14 | P-OFFSET | P-OFFSET | P-OFFSET | — |
| F15, F19 | P-SAT | P-SAT | P-SAT | F19: P-LATENT |
| F16, F17, F18 | P-GATING | P-GATING | P-GATING | — |
| F20, F21 | P-COLOURBLIND | P-COLOURBLIND | P-COLOURBLIND | — |
| F22 | P-SEAM | **P-OFFSET** | P-SEAM | — |
| F23 | P-SEAM | **P-GATING** | P-SEAM | — |
| F24 | P-SEAM | **P-OFFSET** | P-SEAM | — |

All 23 cases (28 pairs) agree under the proposed order except F4. Under your stated order 6 more disagree. In every
one of those 6 the class you named is among the flags; only the order picks a different primary class.

### Fixes I made after the first run (operational rules only)

1. **P-SAT.** "Any saturated pixel in a patch or the ±12 px zone" made F16 P-SAT: its patch B is 67% saturated.
   - P-SAT now means what the class says: the material test lacks valid pixels.
   - Rule: < 50% valid pixels in the test's own fine (r 4) or coarse (r 12) half-disk at the boundary.
   - Results: F15 0.64 / **0.14**, F19 0.80 / **0.28** → P-SAT; F16 1.00 / 0.65 → P-GATING.
   - The literal "any pixel ≥ 65000" rule is kept for item 7 and item 12.
2. **R-THIN.** The erf fit gave F12 a "band" of 2.3 px. Its |s| is flat across σ (ratio 1.07) but far below the eq. 3
   step (0.82 vs 2.33): patch A is 11% saturated (a glossy highlight), not a thin band.
   - Rule: thin needs |s(8)|/|s(2)| < 0.4, or w < 8 px with |s| actually attenuating (ratio < 0.6).
3. **R-ADD.** It also fires when a material edge lies within 2 px of the segment, not only on removal. F12's raw step
   survived subtraction because it fired 2.7 px off. The material edge sits 1.7 px from the segment, and best S 3294
   aligns the step (3.39° → 0.63°), so the on-boundary response would have been removed.
4. **P-OFFSET.** It now applies only to detections at the boundary or 2–4 px off it (2b), not to in-patch
   detections (2a); F6 was P-OFFSET before.
5. **P-GATING.** A thin structure whose material edge lands > 5 px from the step pixels now also counts, even with
   coarse support.
   - F17: a 6-px bright stripe, fine D 18.6. Coarse support exists, but the nearest material edge is 6.0 px from
     the step pixels (about one stripe width).
6. **P-SEAM.** A "dark band" test (does the level return beyond a patch?) found none of F22–F24, because the groove
   lies between A and B.
   - Replaced by the dark-dip test (TAXONOMY.md).
   - A first version fired on 42% of dev m pairs (texture dips). The robust version (dip below both sides, depth ≥ 4×
     flank roughness, step − material on a dip edge) fires on 54 / 417 dev m pairs and 5 i/b pairs.

### Disagreements I can't resolve by a rule fix

- **F4: I think P-OFFSET is wrong.** There is no material edge within 5 px of the surviving step pixels: the nearest
  is 7.0 px from the segment and 12.2 px from the step pixels, on the next dark panel edge (`fig/F4_9549_crop.png`).
  - The "offset" is between the step response and the located boundary (2.45 px): category 2b.
  - The material detector is silent there: fine D 2.1, coarse D 3.9, just below hi 4, so no coarse edge.
  - The chroma evidence is weak: gap 0.052, D_pair 1.7 < 2. The step is lightness-like (6.7°).
  - Geometry: only the Laplacian channel gives w < 0.5. Depth and fold are not there: the depth is a smooth ramp and
    the normals are constant across it (E16). So the geometric cover is a geometric false positive, not a fold or
    panel corner.
  - Proposal §4.2 would make F4 **P-COLOURBLIND + P-LATENT**. I've left it unclassified until you decide.
- **F10 P-LABEL?:** my rule doesn't flag it, narrowly. As input for your label check:
  - |dpar| is 1.24 × the image's i-pair median: a shadow-sized along-ISD step;
  - but the chroma gap is large (0.62, D 20.6);
  - the dark side is at 0.64 × the shadow reference and the bright side at 1.14 × the lit reference; the rule needs
    ≥ 0.67 on the dark side.
  - So it looks more like **b** (shadow plus material change) than a pure m pair. Profile: `fig/E19_F10_profile.png`.
- **F8:** P-COLOURBLIND under the stated order. It is at the boundary with no chroma evidence (2.6°, gap 0).
  - It is also far field (99.5th depth percentile).
  - Only the order decides.

## 3. Case diagnostics (E15–E24, `cases.md`)

- **E15 (F2, F13).** The two-sided test reaches d = 12 px at σ 2 and 4 (24 at 8, 48 at 16).
  - F2: a dark band 9.5 px wide (erf fit 5.9). At the near edge the d = 12 sample on the band side lands near the far
    edge, so the test hovers at ln 1.4: a gapped response. The far edge's crossing is continuous (t = 17.2)
    (`fig/E15_F2_step_response.png`).
  - F13: a 5.0 px dark band. Canny fires at σ 2 and 4, but the two-sided test reaches only 0.29 / 0.30 < 0.34, so
    it is rejected. The only raw crossing is at 19.7 px.
- **E16 (F4):** Laplacian only, no depth or fold; the depth and normal profiles are flat across it; w_illum 0.05
  (`fig/E16_F4_geometry.png`).
  **E17 (F5):** depth + Laplacian, with `depth_edge_mask` at the boundary, so a depth edge (occlusion). Standalone
  boundary confusion yes; harmful now no.
- **E18 (F6 / F7 / F9):** all category 2a. Excluding detections inside the patches, none is confused any more
  (item-9 variant).
- **E19:**
  - F8: 99.5th depth percentile, not cluttered, weight-based harm yes.
  - F10: 99.9th percentile, cluttered, weight-based harm no; brightness ratios as above.
- **E20 (F11):**
  - 5 b pairs on the grass / road edge, all removed by subtraction (d_raw 0, d_mat ≤ 0.5), all covered by depth +
    Laplacian (F11 also by fold);
  - angles to the ISD 14–25°;
  - the 2 other 075 b pairs are elsewhere.
- **E21 (F12):**
  - the raw step is 2.7 px off, the material edge 1.7 px from the segment;
  - patch A is 11% saturated and the zone peaks at 65535: the highlight pulls the step outward
    (`fig/E21_F12_step_response.png`).
  - i/b misses with best S > 1000 counts: dev 10 / 76 (084 3, 082 2, 083 2, 088 2, 075 1); held-out 17 / 50.
- **E22 (F14–F19):**
  - F14: offset 3.0 px, not saturated, zone max 46,466 (you estimated about 48,000).
  - F15 and F19: patch B 100% saturated; coarse valid 0.14 / 0.28.
  - F16–F18: fine D 18.1 / 18.6 / 9.1, structures 9.0 / 5.8 / 5.3 px wide.
- **E23 (F20 / F21):**
  - item 7 (i), chroma gap 0.009 / 0.000 (you estimated about 0.01);
  - bright stripe 8.2 / 7.8 px wide (erf 7.0 / 6.3);
  - sharp edges: 10–90% widths 2.2 and 1.5 px, and 2.0 and 2.0 px.
- **E24 (F22–F24):**
  - dark grooves 1.0 / 2.0 / 3.0 px wide and 0.39 / 0.75 / 1.55 log deep;
  - step − material fires on a groove edge in all three;
  - paired raw edges for F22 (4.5 px) and F24 (5.1 px), not F23;
  - no geometric cover; harmful by weight in all three, by zone in F22 and F23.

## 4. Proposed taxonomy / QUEUE edits (not applied)

1. **Precision order: context first** (P-SAT, P-PATCH, P-FAR, P-SEAM, then P-COLOURBLIND, P-DARK, P-GATING,
   P-OFFSET).
   - Motivated by F8, F9, F10 and F22–F24: their mechanism classes are symptoms of the context (far field, in-patch,
     seam).
   - Effect on dev confusions (189): P-SEAM 18 → 42, P-FAR 5 → 20, P-PATCH 24 → 32, P-GATING 42 → 17,
     P-OFFSET 32 → 18.
   - Held-out (276): P-COLOURBLIND 109 → 62, P-FAR 9 → 39, P-SEAM 13 → 48.
   - This is a big redistribution. I lean towards adopting it, because it is the only order that reproduces your
     check set, but it is your call.
2. **"Near the boundary" for mechanism classes:** treat category 2b (detection 2–4 px from the boundary) like "at the
   boundary" for P-COLOURBLIND / P-DARK / P-GATING. Motivated by F4.
3. **New QUEUE item A2(e): material-side thinness.**
   - On dev, 38 of the 59 "removed by subtraction" misses are thin. All 38 are in 084 and all are classed R-ADD.
   - Held-out: 2 / 13.
   - Proposed: report fine / coarse D on thin i/b misses, to tell whether 084's removals come from the additive term
     or from the material detector firing on thin bands.

## 5. Headline numbers (`tables.md`)

| | dev | dev without 084 | held-out |
|---|---|---|---|
| misses: removed by subtraction / fired 1–3 px / did not fire | 59 / 7 / 10 | 12 / 6 / 10 | 13 / 17 / 20 |
| misses thin (rule), unweighted / weighted | 0.67 / 0.52 | 12 / 28 = 0.43 unweighted | 0.56 / 0.50 |
| hits thin | 0.13 / 0.10 | | 0.09 / 0.06 |
| harm now, share of m pairs (zone / strict / weight-based), weighted | 0.15 / 0.17 / 0.27 | | 0.25 / 0.27 / 0.42 |
| standalone boundary confusion, weighted | 0.31 | | 0.56 |
| item 7 at the boundary: (o) sat / (i) no chroma / (ii) gating / (iii) offset / (iv) other | 6 / 31 / 42 / 13 / 14 | | 2 / 123 / 16 / 21 / 24 |
| subtraction radius 4 vs 2: weighted recall / boundary confusion | 0.855 vs 0.885 / 0.240 vs 0.307 | | 0.918 vs 0.944 / 0.507 vs 0.560 |

- **Weight-based harm is much higher than the zone rule** (held-out 0.42 vs 0.25). The w_illum band (2 px plateau
  plus 3σ) reaches boundaries the centre rule misses.
- **Geometry at m boundaries:**
  - dev: 55% of m boundaries are relaxed by geometry (Laplacian 53%, depth 24%, fold 24%);
  - held-out: 39% (Laplacian 37%, fold 16%, depth 2%);
  - Laplacian-only cover: 17% / 21%.
- **Missing QC angles:** all 5 dev pairs without an export QC angle are saturation-touching, with a patch ≥ 50%
  saturated (item 12). Held-out has none. 13 dev and 11 held-out saturation-touching pairs do have an angle.
- **patch_ok:** only 49 / 417 dev and 28 / 501 held-out m pairs are patch_ok, so the "patch_ok only" rows (C9) are
  small.

## 6. Flags

- **New thresholds (all mine, set on the check set):**
  - the dark-dip test: 0.3 log, 4× roughness, ≤ 6 px, 3 px edge tolerance;
  - the P-SAT valid fraction: 0.5;
  - the thin rule's 0.6 ratio guard;
  - the LABEL? ×/÷1.5 reference band.
  Each was set to reproduce your check cases without breaking the others.
- **Cross-set comparison:** all descriptors are computed on held-out too, for the review tool. The held-out set is
  spent, but none of this feeds back into a decision.
- **Profile figures:** the step-test curves use the segment direction as the normal; the detector uses each pixel's
  gradient normal.

Stopping here for your review before Step 2.
