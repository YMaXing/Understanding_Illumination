# Walkthrough: taiwei_cui_076 (dev v2; descriptive only)

17 i/b pairs, 31 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 1 (1.00 / 1.00) | 0 (0) / 0 | 1 | 1 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 1 | 0 (0) / 0 | 1 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 1 (0.05 / 0.00) | 0 / 0 / 1 | 0 / 0 / 1 | 0 (0) / 0 | 1 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-SEAM | 7 (0.37 / 0.38) | 5 / 5 / 6 | 5 / 5 / 6 | 0 (0) / 1 | 8 |
| P-COLOURBLIND | 8 (0.42 / 0.35) | 7 / 7 / 8 | 7 / 7 / 8 | 0 (0) / 0 | 11 |
| P-DARK | 1 (0.05 / 0.08) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| P-GATING | 1 (0.05 / 0.14) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 4 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 2 |
| P-PARALLEL | 1 (0.05 / 0.05) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 19 | 12 / 12 / 15 | 12 / 12 / 15 | 0 (0) / 3 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.941 / 0.979 (unweighted / weighted, 17 pairs); any-m confusion 0.613 / 0.641 (31 pairs); harm zone 0.380, strict 0.380, weight-based 0.474 (weighted).

**Precision, 31 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 19 (0.641), at the boundary 14 (0.453), weight-based 18 (0.547). Harm now: zone 12 (0.380), strict 12 (0.380), weight 16 (0.474). If Laplacian relaxation were restricted: zone 12 (0.380), strict 12 (0.380), weight 16 (0.474).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 6/12 (0.50 / 0.59); strict 6/12 (0.50 / 0.59); weight 7/15 (0.47 / 0.57).

**Excluding the 0 P-FOLD-SHADING? and 1 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 18 (0.631), at the boundary 14 (0.467), weight-based 18 (0.564). Harm now: zone 12 (0.391), strict 12 (0.391), weight 16 (0.488). If Laplacian relaxation were restricted: zone 12 (0.391), strict 12 (0.391), weight 16 (0.488).

**Weight-only harm (H33 input):** 4 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=1555 3.7, t=6312 3.7, t=0820 2.9, t=7674 2.9 (no centre-rule detection); median 3.3.

**Saturation-limited:** R-SAT 0 of 1 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 19 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 11): kept: material edge at the boundary 3, fine NMS: no peak above lo 0, no coarse candidate 4, coarse hysteresis 4, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### R-THIN (1 in this image)

- t=1794166815419 (i), |s4| 0.49, flags R-THIN
  - split: did not fire (> 3 px); d_raw 28.2, d_mat 17.3 px; |s8|/|s2| 0.35, w 3.5 px, bright band; eq.3 step 1.47; best S 0 (angle 2.1 -> 2.1 deg); test max 0.43; raw edge neither; geom none
  - R-THIN: a bright band about 3.5 px wide (|s(8)|/|s(2)| = 0.35) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794166815419](taiwei_cui_076/R-THIN_1794166815419.png)

### P-PATCH (1 in this image)

- t=1794166571555 (m), |s4| 0.03, flags P-SEAM, P-PATCH
  - -3.8 px off (2a); D_pair 1.6 (gap 0.047), angle 22.9 deg, sigma_dark 0.008; fine/coarse D 4.4/2.2, support False; mat offset 229.8; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 4.4/0.0, coarse 2.2/0.3; dip 1.05/2.0 px; valid 1.00/1.00; depth pct 12; geom none; harm zone/strict/weight False/False/True
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Also: P-SEAM.
  - ![1794166571555](taiwei_cui_076/P-PATCH_1794166571555.png)

### P-SEAM (7 in this image)

- t=1794171683897 (m), |s4| 0.87, flags P-GATING, P-SEAM
  - at boundary; D_pair 3.0 (gap 0.091), angle 7.9 deg, sigma_dark 0.011; fine/coarse D 5.6/2.5, support False; mat offset 47.8; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.6/0.0, coarse 2.5/0.2; dip 1.40/3.0 px; valid 1.00/1.00; depth pct 59; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 3.0 px dark groove (1.40 log deep) lies at the boundary and the step detector fires on its edge. Also: P-GATING.
  - ![1794171683897](taiwei_cui_076/P-SEAM_1794171683897.png)
- t=1794171679002 (m), |s4| 0.78, flags P-COLOURBLIND, P-SEAM
  - at boundary; D_pair 1.5 (gap 0.046), angle 5.4 deg, sigma_dark 0.010; fine/coarse D 2.2/1.5, support False; mat offset 43.9; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.2/0.2, coarse 1.5/0.2; dip 1.42/1.5 px; valid 1.00/1.00; depth pct 62; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 1.5 px dark groove (1.42 log deep) lies at the boundary and the step detector fires on its edge. Also: P-COLOURBLIND.
  - ![1794171679002](taiwei_cui_076/P-SEAM_1794171679002.png)
- t=1794171682507 (m), |s4| 0.77, flags P-GATING, P-SEAM
  - at boundary; D_pair 3.0 (gap 0.089), angle 8.1 deg, sigma_dark 0.010; fine/coarse D 4.2/2.5, support False; mat offset 46.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 4.2/0.0, coarse 2.5/0.1; dip 1.58/2.0 px; valid 1.00/1.00; depth pct 59; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 2.0 px dark groove (1.58 log deep) lies at the boundary and the step detector fires on its edge. Also: P-GATING.
  - ![1794171682507](taiwei_cui_076/P-SEAM_1794171682507.png)

### P-COLOURBLIND (8 in this image)

- t=1794171696525 (m), |s4| 0.68, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.0 deg, sigma_dark 0.010; fine/coarse D 0.7/0.2, support False; mat offset 50.6; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.7/0.0, coarse 0.1/0.1; dip 0.24/4.0 px; valid 1.00/1.00; depth pct 72; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 0.7 < 4).
  - ![1794171696525](taiwei_cui_076/P-COLOURBLIND_1794171696525.png)
- t=1794166666312 (m), |s4| 0.67, flags P-COLOURBLIND
  - -3.7 px off (2b); D_pair 1.1 (gap 0.034), angle 4.9 deg, sigma_dark 0.010; fine/coarse D 1.5/1.4, support False; mat offset 84.9; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 1.5/0.0, coarse 1.4/0.1; dip 0.00/n/a px; valid 1.00/1.00; depth pct 70; geom none; harm zone/strict/weight False/False/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.034, pair D 1.1; detector fine D 1.5 < 4).
  - ![1794166666312](taiwei_cui_076/P-COLOURBLIND_1794166666312.png)
- t=1794171695184 (m), |s4| 0.64, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.3 deg, sigma_dark 0.010; fine/coarse D 0.4/0.5, support False; mat offset 90.4; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.4/0.0, coarse 0.5/0.2; dip 0.08/1.0 px; valid 1.00/1.00; depth pct 71; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 0.4 < 4).
  - ![1794171695184](taiwei_cui_076/P-COLOURBLIND_1794171695184.png)

### P-DARK (1 in this image)

- t=1794166762743 (m), |s4| 1.09, flags P-DARK, P-OFFSET, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 134.6 (gap 4.038), angle 61.0 deg, sigma_dark 0.333; fine/coarse D 19.9/5.2, support True; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 33 px); D_mu/D_tex fine 19.8/2.0, coarse 4.6/2.3; dip 0.56/5.5 px; valid 0.77/0.94; depth pct 77; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.333 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Also: P-OFFSET.
  - ![1794166762743](taiwei_cui_076/P-DARK_1794166762743.png)

### P-GATING (1 in this image)

- t=1794166788351 (m), |s4| 1.81, flags P-GATING, P-GATING-OFFSET
  - -5.6 px off (2d); D_pair 0.0 (gap 0.000), angle 2.7 deg, sigma_dark 0.038; fine/coarse D 21.8/3.6, support False; mat offset 25.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 21.8/0.0, coarse 3.4/1.0; dip 0.08/5.0 px; valid 1.00/1.00; depth pct 28; geom none; harm zone/strict/weight False/False/False
  - P-GATING: fine D 21.8 >= 4 but no coarse support where it matters (coarse D 3.6; structure about 16.9 px). The surviving step pixel is 5.6 px off (P-GATING-OFFSET).
  - ![1794166788351](taiwei_cui_076/P-GATING_1794166788351.png)

### P-PARALLEL (1 in this image)

- t=1794166736655 (m), |s4| 0.59, flags P-PARALLEL, P-LATENT, P-LATENT-GEO
  - -6.5 px off (2d); D_pair 5.9 (gap 0.177), angle 10.5 deg, sigma_dark 0.007; fine/coarse D 3.4/2.9, support True; mat offset 7.2; suppression stage kept: material edge at the boundary (fine piece 34 px); D_mu/D_tex fine 3.4/0.0, coarse 2.9/0.6; dip 0.14/7.0 px; valid 1.00/1.00; depth pct 53; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving step line runs parallel to it 6.5 px off (6 deg). Latent: geometry covers it today.
  - ![1794166736655](taiwei_cui_076/P-PARALLEL_1794166736655.png)

## Unclassified / needs review (0)


## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088): **Precision, 366 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 180 (0.567), at the boundary 100 (0.322), weight-based 178 (0.559). Harm now: zone 46 (0.150), strict 51 (0.175), weight 80 (0.275). If Laplacian relaxation were restricted: zone 68 (0.229), strict 71 (0.237), weight 120 (0.399).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 1 miss; weighted i+b recall 0.979.
- **R-THIN t=1794166815419:**
  - a 3.5 px bright band (|s(8)|/|s(2)| 0.35);
  - no raw step within 28 px (raw edge "neither"); best two-sided test 0.43, Canny silent near it;
  - no geometric cover;
  - low weight (|s4| 0.49).

**Precision:** 19 m confusions, 1 unclassified. 076 is harmful now, with almost no geometric help.
- **Harm:**
  - now: zone / strict / weight 12 / 12 / 15 confusions, 12 / 12 / 16 of all m pairs (|s|-weighted 0.380 / 0.380 /
    0.474);
  - unchanged if Laplacian relaxation were restricted: none of the 3 latent covers is Laplacian-only;
  - standalone: any-m 0.641, at the boundary 0.453.
- **P-COLOURBLIND (8; harm 7 / 7 / 8):** lightness-only paint.
  - Top case 1696525: a white stripe on grey (angle 1.0°, chroma gap 0).
  - Also 1695184 (1.3°) and 1666312 (3.7 px off, 4.9°).
  - All uncovered.
- **P-SEAM (7 after the noise guard, 8 before; harm 5 / 5 / 6):**
  - Most are pavement cracks or joints: 1683897 and 1679002 are 1.5–3 px dark grooves on light concrete (dip 1.40 /
    1.42 log). The step detector fires on both groove edges.
  - Their flags show the mechanism under the seam: P-GATING (fine D 5.6, no coarse support) and P-COLOURBLIND
    (pair D 1.5).
  - **1762743 → P-DARK** under the approved noise guard. Its 0.56 dip is shallower than 4 × the darker side's log σ
    (0.333), so it is a noise dip in a very dark region, not a groove. It also carries P-OFFSET.
- **P-PARALLEL (1): 1736655.** Material edge at the boundary, step line 6.5 px off; fold + Laplacian cover.
- **P-PATCH (1): 1571555,** negligible weight (|s4| 0.03).

**Formerly unclassified: t=1794166788351 → P-GATING + P-GATING-OFFSET** under the approved extension (2026-11-11: fine chroma term ≥ hi, no coarse support, surviving step pixel ≤ 8 px). It is the image's heaviest confusion (|s4| 1.81). 076 now has 0 unclassified.
- From a dark floor (A) to a tan, shaded surface (B).
- No pair chroma (D 0.0, angle 2.7°), but the material detector's fine D is 21.8 at the boundary, with no coarse
  support (coarse 3.6).
- The detection is 5.6 px off the boundary (2d).
- It would be P-GATING if the near-boundary rule reached 6 px, and P-COLOURBLIND by pair chroma if fine D didn't
  exceed hi.
- **Strength components (approved 2026-11-11):** fine D is all chroma-gap term (D_mu 21.8, D_tex 0.0); coarse D 3.6
  (D_mu 3.4, D_tex 1.0).
  - So the material detector is **not** firing on texture: its 4 px half-disks at the boundary see a strong in-plane
    chroma step that the patch medians (pair D 0.0) don't. A narrow chromatic rim at the boundary is a likely
    explanation.
  - Reclassified by the P-GATING offset extension (above).

**LABEL?:** none.

## Proposed QUEUE.md edits (from 076; both approved 2026-11-11 and applied)

1. **P-SEAM noise guard.** Require the dark dip to be deeper than the darker side's noise: depth ≥ 4 × that side's
   per-pixel log σ, or simply σ_dark < 0.04. Otherwise the pair falls through to P-DARK.
   - Case: 1762743 (σ_dark 0.333, dip 0.56).
   - Effect elsewhere to be reported with the change.
2. **No rule yet for 1788351.** Pair chroma 0 with a high fine D at the boundary is a mismatch between the patch
   statistics and the detector's half-disks.
   - Proposed: add the fine-D components (D_mu vs D_tex) to the descriptors, so we can see whether the material
     detector fires on texture contrast.
   - Decide the class once more cases accumulate. It stays unclassified for now.

## After the 080 review (2026-11-11): colour band or chromatic-aberration fringe at 1788351?

Per-channel log profile (`taiwei_cui_076/XPROF_CH_1794166788351.png`):
- From the dark floor (R / G / B about 6.8 / 6.7 / 7.1), all channels rise at t ≈ 11–13 into a **warm plateau** at
  t ≈ 13–18 (R 9.0, G 8.56, B 8.2; R − B about +0.8).
- At t ≈ 18–20, G and B rise to meet R on a neutral bright surface (about 9.0 / 9.1 / 9.2).
- That is a 5 px band with a flat plateau, a real colour band (a warm-toned rim), **not** a chromatic-aberration fringe.
  A fringe would be a 1–2 px opposite-coloured excursion at a single high-contrast edge.
- So I did not add the "possible CA fringe" flag.
- The channel-edge-spread descriptor (`chan_edge_spread`, 1.75 px here) is unreliable on its own: inside the ±4 px
  window R has no step, so its "edge position" is noise. It stays a descriptor only.
