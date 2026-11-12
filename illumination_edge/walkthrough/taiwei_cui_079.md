# Walkthrough: taiwei_cui_079 (dev v2; descriptive only)

30 i/b pairs, 22 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 2 (1.00 / 1.00) | 0 (0) / 0 | 2 | 2 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 2 | 0 (0) / 0 | 2 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 2 (0.17 / 0.22) | 0 / 0 / 1 | 0 / 0 / 2 | 2 (1) / 0 | 2 |
| P-SEAM | 3 (0.25 / 0.13) | 1 / 1 / 2 | 1 / 1 / 2 | 0 (0) / 1 | 4 |
| P-COLOURBLIND | 5 (0.42 / 0.44) | 0 / 0 / 0 | 0 / 1 / 1 | 0 (0) / 5 | 6 |
| P-DARK | 1 (0.08 / 0.12) | 0 / 0 / 0 | 1 / 1 / 1 | 1 (0) / 0 | 2 |
| P-GATING | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 2 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-OFFSET | 1 (0.08 / 0.09) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 3 |
| P-PARALLEL | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 12 | 2 / 2 / 4 | 3 / 4 / 7 | 3 (1) / 6 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.933 / 0.957 (unweighted / weighted, 30 pairs); any-m confusion 0.545 / 0.750 (22 pairs); harm zone 0.079, strict 0.079, weight-based 0.297 (weighted).

**Precision, 22 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 12 (0.750), at the boundary 9 (0.555), weight-based 14 (0.854). Harm now: zone 2 (0.079), strict 2 (0.079), weight 6 (0.297). If Laplacian relaxation were restricted: zone 3 (0.172), strict 4 (0.224), weight 9 (0.524).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 0/2 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 1/4 (0.25 / 0.16).

**Excluding the 9 P-FOLD-SHADING? and 0 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 6 (0.649), at the boundary 3 (0.304), weight-based 8 (0.833). Harm now: zone 2 (0.139), strict 2 (0.139), weight 6 (0.524). If Laplacian relaxation were restricted: zone 3 (0.304), strict 3 (0.304), weight 8 (0.833).

**Weight-only harm (H33 input):** 4 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=2979 1.9 (no centre-rule detection), t=7148 1.5 (no centre-rule detection), t=6522 1.8, t=4418 1.9; median 1.8.

**Saturation-limited:** R-SAT 0 of 2 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 12 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 9): kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 2, coarse hysteresis 4, coarse min length 0, fine min length 1. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### R-ISD (2 in this image)

- t=1794167053496 (i), |s4| 0.97, flags R-ISD, R-ADD-PARTIAL
  - split: removed by material subtraction; d_raw 0.3, d_mat 0.0 px; |s8|/|s2| 1.01, w 23.0 px, step; eq.3 step 1.07; best S 786 (angle 8.8 -> 4.9 deg); test max 1.11; raw edge near; geom none
  - R-ISD: the step is 8.8 deg from the map ISD (> 3.4) and no additive term explains it. A neutral additive term explains part of the angle (8.8 -> 4.9 deg; R-ADD-PARTIAL).
  - ![1794167053496](taiwei_cui_079/R-ISD_1794167053496.png)
- t=1794167065411 (i), |s4| 0.79, flags R-ISD, R-ADD-PARTIAL
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.4 px; |s8|/|s2| 1.00, w 24.0 px, step; eq.3 step 0.83; best S 805 (angle 9.3 -> 6.2 deg); test max 0.98; raw edge near; geom none
  - R-ISD: the step is 9.3 deg from the map ISD (> 3.4) and no additive term explains it. A neutral additive term explains part of the angle (9.3 -> 6.2 deg; R-ADD-PARTIAL).
  - ![1794167065411](taiwei_cui_079/R-ISD_1794167065411.png)

### P-FAR (2 in this image)

- t=1794167364418 (m), |s4| 0.97, flags P-DARK, P-OFFSET, P-FAR, P-LATENT, P-LATENT-LAP
  - -2.0 px off (2b); D_pair 29.4 (gap 0.881), angle 32.7 deg, sigma_dark 0.106; fine/coarse D 13.2/3.3, support True; mat offset 2.2; suppression stage fine min length (fine piece 2 px); D_mu/D_tex fine 13.2/0.0, coarse 2.9/1.5; dip 0.11/5.5 px; valid 1.00/1.00; depth pct 100; geom laplacian; harm zone/strict/weight False/False/True
  - P-FAR: far field (depth percentile 100). Latent: geometry covers it today. Also: P-DARK, P-OFFSET.
  - ![1794167364418](taiwei_cui_079/P-FAR_1794167364418.png)
- t=1794167361215 (m), |s4| 0.95, flags P-SEAM, P-SEAM-TEX?, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - -7.5 px off (2c); D_pair 32.0 (gap 0.961), angle 46.6 deg, sigma_dark 0.056; fine/coarse D 27.4/6.0, support True; mat offset 4.2; suppression stage kept: material edge at the boundary (fine piece 94 px); D_mu/D_tex fine 27.4/0.0, coarse 5.9/0.7; dip 1.27/6.0 px; valid 1.00/1.00; depth pct 97; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 97). Latent: geometry covers it today. The flanks are textured (roughness 0.127 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-SEAM.
  - ![1794167361215](taiwei_cui_079/P-FAR_1794167361215.png)

### P-SEAM (3 in this image)

- t=1794171720792 (m), |s4| 0.63, flags P-COLOURBLIND, P-SEAM, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.6 deg, sigma_dark 0.023; fine/coarse D 4.0/0.9, support False; mat offset 103.4; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 4.0/0.0, coarse 0.9/0.0; dip 0.48/2.5 px; valid 1.00/1.00; depth pct 76; geom fold; harm zone/strict/weight False/False/False
  - P-SEAM: a 2.5 px dark groove (0.48 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics). Also: P-COLOURBLIND.
  - ![1794171720792](taiwei_cui_079/P-SEAM_1794171720792.png)
- t=1794167346522 (m), |s4| 0.35, flags P-SCALE?, P-OFFSET, P-SEAM, P-SEAM-TEX?
  - 2.1 px off (2b); D_pair 9.2 (gap 0.277), angle 15.1 deg, sigma_dark 0.014; fine/coarse D 2.6/1.8, support False; mat offset 4.2; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.5/0.8, coarse 1.8/0.3; dip 1.11/5.0 px; valid 1.00/1.00; depth pct 65; geom none; harm zone/strict/weight False/False/True
  - P-SEAM: a 5.0 px dark groove (1.11 log deep) lies at the boundary and the step detector fires on its edge. The flanks are textured (roughness 0.194 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-SCALE?, P-OFFSET.
  - ![1794167346522](taiwei_cui_079/P-SEAM_1794167346522.png)
- t=1794167278417 (m), |s4| 0.13, flags P-GATING, P-SEAM
  - at boundary; D_pair 43.8 (gap 1.315), angle 66.7 deg, sigma_dark 0.016; fine/coarse D 6.0/2.2, support False; mat offset 36.8; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.7/1.9, coarse 1.3/1.7; dip 0.87/3.0 px; valid 1.00/1.00; depth pct 38; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 3.0 px dark groove (0.87 log deep) lies at the boundary and the step detector fires on its edge. Also: P-GATING.
  - ![1794167278417](taiwei_cui_079/P-SEAM_1794167278417.png)

### P-COLOURBLIND (5 in this image)

- t=1794171717869 (m), |s4| 1.20, flags P-COLOURBLIND, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 0.7 (gap 0.022), angle 3.9 deg, sigma_dark 0.016; fine/coarse D 2.8/2.2, support False; mat offset 80.8; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 2.8/0.4, coarse 2.2/0.2; dip 0.28/3.5 px; valid 1.00/1.00; depth pct 74; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.022, pair D 0.7; detector fine D 2.8 < 4). Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics).
  - ![1794171717869](taiwei_cui_079/P-COLOURBLIND_1794171717869.png)
- t=1794171721695 (m), |s4| 0.80, flags P-COLOURBLIND, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 1.9 (gap 0.057), angle 6.0 deg, sigma_dark 0.025; fine/coarse D 2.2/2.6, support False; mat offset 113.9; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 2.2/0.0, coarse 2.5/0.5; dip 0.22/2.5 px; valid 1.00/1.00; depth pct 76; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.057, pair D 1.9; detector fine D 2.2 < 4). Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics).
  - ![1794171721695](taiwei_cui_079/P-COLOURBLIND_1794171721695.png)
- t=1794171714873 (m), |s4| 0.68, flags P-COLOURBLIND, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.9 deg, sigma_dark 0.010; fine/coarse D 0.6/0.2, support False; mat offset 62.9; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.6/0.2, coarse 0.0/0.2; dip 0.07/7.0 px; valid 1.00/1.00; depth pct 54; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 0.6 < 4). Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics).
  - ![1794171714873](taiwei_cui_079/P-COLOURBLIND_1794171714873.png)

### P-DARK (1 in this image)

- t=1794167356478 (m), |s4| 1.08, flags P-DARK, P-GATING, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 15.3 (gap 0.459), angle 9.9 deg, sigma_dark 0.040; fine/coarse D 8.9/1.9, support False; mat offset 8.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 8.8/1.2, coarse 1.9/0.1; dip 0.82/2.5 px; valid 1.00/1.00; depth pct 77; geom laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.040 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Also: P-GATING.
  - ![1794167356478](taiwei_cui_079/P-DARK_1794167356478.png)

### P-OFFSET (1 in this image)

- t=1794167293648 (m), |s4| 0.78, flags P-OFFSET
  - at boundary; D_pair 20.0 (gap 0.600), angle 19.5 deg, sigma_dark 0.019; fine/coarse D 4.1/3.8, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 47 px); D_mu/D_tex fine 4.0/1.0, coarse 3.8/0.1; dip 1.14/3.0 px; valid 1.00/1.00; depth pct 68; geom none; harm zone/strict/weight True/True/True
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius.
  - ![1794167293648](taiwei_cui_079/P-OFFSET_1794167293648.png)

## Unclassified / needs review (0)


## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 2 misses; weighted i+b recall 0.957. Both are R-ISD and uncovered.
- **t=1794167053496 and 1794167065411:** shadow edges in the dark scene. The raw step fires on the edge (raw edge
  "near"), but a material edge coincides with it (d_mat ≤ 0.4), so subtraction removes it.
- **The steps are 8.8° and 9.3° from the map ISD.**
  - Best S (786 / 805 counts) lowers that to 4.9° / 6.2°: a substantial partial additive effect, but not below 3.4°,
    so R-ADD doesn't apply.
  - These look like ISD error plus an additive term.
- **No geometric cover:** both are real recall losses whatever the geometry.

**Precision:** 12 m confusions, 0 unclassified.
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 4 confusions, 2 / 2 / 6 of all m pairs (|s|-weighted 0.079 / 0.079 / 0.297);
  - if Laplacian relaxation were restricted: 3 / 4 / 9 m pairs (0.172 / 0.224 / 0.524);
  - standalone: any-m 0.750, at the boundary 0.555.
- **079 has the largest zone-vs-weight gap so far** (0.079 vs 0.297).
  - Two of the six weight-harmful m pairs (1794167242979, 1794167337148) have **no** centre-rule detection at all.
  - A nearby detection's soft band (2 px plateau plus σ = 1 px fall-off) reaches their boundary.
  - Direct support for H33 (soft-map width).
- **P-COLOURBLIND (5, all latent through the fold channel, normal change 50–68°):** kerb top / kerb face / road
  boundaries.
  - Lightness-only (angle 1.9–6.0°, pair D ≤ 1.9) on real folds, with depth edges at 2 of them.
  - **A label-semantics question:** if both sides are the same concrete, the lightness step is orientation shading
    (illumination), not material. Geometry relaxes them in either case, so they are harmless and robust: fold, not
    Laplacian.
  - The same holds for the seam 1720792 (fold, 47°).
- **P-FAR (2):** 1364418 (dark/noisy, at the 100th depth percentile) and 1361215 (LAP-FP?). Both are Laplacian-only
  latent, harmful under the weight rule only (1364418).
- **P-SEAM (3):** 1720792 (above), 1346522 (weight-harmful) and 1278417 (zone-harmful, tiny weight 0.13).
- **P-OFFSET (1): 1293648,** the weed patch at the pavement. Material edge 2.2 px from the step pixels; harmful under
  all three rules.
- **P-DARK (1): 1356478** (σ 0.040, at the limit), Laplacian-only latent.
- **H32:** none of the zone-harmful confusions carries the thin-band or paired-edge flag; 1 of 4 weight-harmful
  (|s|-weighted 0.16).

**LABEL?:** none by the rule; see the fold-shading question above.

## Applied after review (2026-11-11)

- **R-ADD-PARTIAL** on both R-ISD misses (8.8 → 4.9°, 9.3 → 6.2°).
- **P-FOLD-SHADING?** on the 6 fold-covered confusions above. Relaxation there is physically correct: orientation
  shading is an illumination change.
  - The sensitivity line, excluding the 9 m pairs that meet the rule (6 confused, 3 not): harm |s|-weighted, zone /
    strict / weight, 0.139 / 0.139 / 0.524 (now) and 0.304 / 0.304 / 0.833 (if Laplacian relaxation were restricted);
    standalone any-m 0.649.
  - The *shares* rise because the excluded pairs were harmless, latent confusions.
- **Weight-only harm distances** (located boundary to the nearest step − material pixel): 1.9 / 1.5 px for the two
  pairs without a centre-rule detection, 1.8 / 1.9 px for the others. All lie inside the soft map's 2 px plateau.

## Proposed QUEUE.md edits (from 079; all approved 2026-11-11 and applied)

1. **R-ADD-PARTIAL flag** for R-ISD misses where best S lowers the angle to the ISD by ≥ 2° without reaching 3.4°.
   - It separates "ISD error only" from "ISD error plus additive term".
   - Cases: 1794167053496 (8.8 → 4.9°), 1794167065411 (9.3 → 6.2°).
2. **P-FOLD-SHADING? soft flag:** an m pair with no or weak chroma evidence, covered by the fold channel, with a normal
   change > 30° across the boundary. The lightness step may be orientation shading, not material: a label-semantics
   question, not a detector failure.
   - Cases: 1717869, 1714873, 1715630, 1714078, 1721695, 1720792.
3. **H33 input:** for weight-only harm (weight-harmful but not zone-harmful), record the distance from the boundary to
   the nearest w_illum < 0.5 detection pixel. That is the fall-off reach H33 will vary.
   - Cases: 1242979, 1337148 (no centre-rule detection), 1346522, 1364418.
