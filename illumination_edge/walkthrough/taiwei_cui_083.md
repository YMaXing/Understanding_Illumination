# Walkthrough: taiwei_cui_083 (dev v2; descriptive only)

67 i/b pairs, 44 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 1 (0.14 / 0.42) | 0 (0) / 1 | 0 | 1 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 2 (0.29 / 0.16) | 0 (0) / 0 | 2 | 2 |
| R-OFFSET | 1 (0.14 / 0.11) | 0 (0) / 1 | 0 | 2 |
| R-COINC | 1 (0.14 / 0.09) | 0 (0) / 1 | 0 | 1 |
| R-ISD | 1 (0.14 / 0.17) | 0 (0) / 0 | 1 | 1 |
| R-WEAK | 1 (0.14 / 0.05) | 0 (0) / 1 | 0 | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 7 | 0 (0) / 4 | 3 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 4 (0.22 / 0.26) | 0 / 0 / 2 | 0 / 0 / 3 | 1 (1) / 0 | 4 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 3 (0.17 / 0.14) | 0 / 0 / 0 | 2 / 2 / 3 | 2 (1) / 1 | 3 |
| P-SEAM | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-COLOURBLIND | 3 (0.17 / 0.14) | 2 / 3 / 3 | 2 / 3 / 3 | 0 (0) / 1 | 3 |
| P-DARK | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-GATING | 4 (0.22 / 0.21) | 1 / 1 / 1 | 2 / 2 / 3 | 2 (1) / 1 | 7 |
| P-SCALE? | 1 (0.06 / 0.07) | 0 / 0 / 1 | 0 / 0 / 1 | 0 (0) / 0 | 1 |
| P-OFFSET | 1 (0.06 / 0.04) | 0 / 0 / 0 | 0 / 0 / 1 | 1 (1) / 0 | 4 |
| P-PARALLEL | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| unclassified / needs review | 2 (0.11 / 0.14) | 1 / 1 / 2 | 1 / 1 / 2 | 0 (0) / 0 | - |
| **all** | 18 | 4 / 5 / 9 | 7 / 8 / 16 | 6 (4) / 3 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.896 / 0.909 (unweighted / weighted, 67 pairs); any-m confusion 0.409 / 0.516 (44 pairs); harm zone 0.090, strict 0.122, weight-based 0.394 (weighted).

**Precision, 44 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 18 (0.516), at the boundary 10 (0.237), weight-based 20 (0.651). Harm now: zone 4 (0.090), strict 5 (0.122), weight 11 (0.394). If Laplacian relaxation were restricted: zone 7 (0.173), strict 8 (0.205), weight 19 (0.633).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 1/4 (0.25 / 0.16); strict 1/5 (0.20 / 0.12); weight 2/9 (0.22 / 0.15).

**Excluding the 2 P-FOLD-SHADING? and 0 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 17 (0.517), at the boundary 9 (0.228), weight-based 19 (0.656). Harm now: zone 4 (0.094), strict 5 (0.127), weight 11 (0.409). If Laplacian relaxation were restricted: zone 7 (0.180), strict 8 (0.213), weight 19 (0.656).

**Weight-only harm (H33 input):** 7 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=0277 4.6, t=2679 2.6, t=8809 3.0, t=9614 3.7, t=7905 1.6 (no centre-rule detection), t=5056 0.8, t=6940 3.1 (no centre-rule detection); median 3.0.

**Saturation-limited:** R-SAT 1 of 7 recall failures (|s(4)|-weighted 0.42); P-SAT 0 of 18 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 17): kept: material edge at the boundary 4, fine NMS: no peak above lo 0, no coarse candidate 5, coarse hysteresis 6, coarse min length 0, fine min length 2. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 1 (1794168685850: fine min length).

## Top failures per class (by |s(4)|; up to 3 each)

### R-SAT (1 in this image)

- t=1794169203876 (b), |s4| 3.06, flags R-SAT, R-WEAK, R-LATENT-GEO
  - split: did not fire (> 3 px); d_raw 5.0, d_mat 0.2 px; |s8|/|s2| 0.92, w n/a px, step; eq.3 step n/a; best S n/a (angle n/a -> n/a deg); test max 3.36; raw edge neither; geom depth, fold, laplacian
  - R-SAT: the step detector's input is saturated at the edge (patches 100% / 0% saturated, test window 23% valid), so its validity mask removes the edge before Canny. Also: R-WEAK.
  - ![1794169203876](taiwei_cui_083/R-SAT_1794169203876.png)

### R-THIN (2 in this image)

- t=1794168942489 (i), |s4| 0.81, flags R-THIN, R-OFFSET
  - split: fired nearby, gap or offset (1-3 px); d_raw 1.4, d_mat 11.7 px; |s8|/|s2| 0.25, w 5.5 px, dark band; eq.3 step 1.56; best S 0 (angle 1.5 -> 1.5 deg); test max 1.14; raw edge neither; geom none
  - R-THIN: a dark band about 5.5 px wide (|s(8)|/|s(2)| = 0.25) is narrower than the step test's 12 px reach, so its far sample lands back on the surround. Also: R-OFFSET.
  - ![1794168942489](taiwei_cui_083/R-THIN_1794168942489.png)
- t=1794169130517 (i), |s4| 0.37, flags R-THIN
  - split: did not fire (> 3 px); d_raw 14.1, d_mat 0.6 px; |s8|/|s2| 0.04, w 2.6 px, dark band; eq.3 step 1.40; best S 0 (angle 1.4 -> 1.4 deg); test max 0.34; raw edge neither; geom none
  - R-THIN: a dark band about 2.6 px wide (|s(8)|/|s(2)| = 0.04) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794169130517](taiwei_cui_083/R-THIN_1794169130517.png)

### R-OFFSET (1 in this image)

- t=1794169344198 (b), |s4| 0.82, flags R-OFFSET, R-LATENT-GEO
  - split: fired nearby, gap or offset (1-3 px); d_raw 1.8, d_mat 3.6 px; |s8|/|s2| 1.08, w 23.8 px, step; eq.3 step 1.22; best S 1138 (angle 3.4 -> 2.6 deg); test max 2.18; raw edge far; geom fold, laplacian
  - R-OFFSET: the raw step fired 1.8 px off the segment.
  - ![1794169344198](taiwei_cui_083/R-OFFSET_1794169344198.png)

### R-COINC (1 in this image)

- t=1794169236848 (b), |s4| 0.69, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.0 px; |s8|/|s2| 0.91, w 26.9 px, step; eq.3 step 0.71; best S 6798 (angle 18.4 -> 11.5 deg); test max 0.72; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794169236848](taiwei_cui_083/R-COINC_1794169236848.png)

### R-ISD (1 in this image)

- t=1794168811854 (i), |s4| 1.26, flags R-ISD
  - split: removed by material subtraction; d_raw 0.2, d_mat 0.2 px; |s8|/|s2| 1.29, w 34.8 px, step; eq.3 step 1.36; best S 0 (angle 6.6 -> 6.6 deg); test max 1.56; raw edge near; geom none
  - R-ISD: the step is 6.6 deg from the map ISD (> 3.4) and no additive term explains it.
  - ![1794168811854](taiwei_cui_083/R-ISD_1794168811854.png)

### R-WEAK (1 in this image)

- t=1794169235751 (b), |s4| 0.34, flags R-WEAK, R-LATENT-GEO
  - split: did not fire (> 3 px); d_raw 13.0, d_mat 10.9 px; |s8|/|s2| 1.07, w 134.0 px, step; eq.3 step 0.20; best S 0 (angle 17.1 -> 17.1 deg); test max 0.40; raw edge neither; geom depth, laplacian
  - R-WEAK: the step is below the detector's thresholds (eq. 3 step 0.20 log, best two-sided test 0.40 vs ln 1.4 = 0.34).
  - ![1794169235751](taiwei_cui_083/R-WEAK_1794169235751.png)

### P-PATCH (4 in this image)

- t=1794168490277 (m), |s4| 1.81, flags P-PATCH
  - 4.8 px off (2a); D_pair 6.0 (gap 0.181), angle 11.7 deg, sigma_dark 0.016; fine/coarse D 7.6/3.6, support True; mat offset 4.2; suppression stage kept: material edge at the boundary (fine piece 30 px); D_mu/D_tex fine 7.6/0.0, coarse 3.4/1.1; dip 0.08/1.5 px; valid 1.00/1.00; depth pct 53; geom none; harm zone/strict/weight False/False/True
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch).
  - ![1794168490277](taiwei_cui_083/P-PATCH_1794168490277.png)
- t=1794168508809 (m), |s4| 0.74, flags P-SEAM, P-SEAM-TEX?, P-PATCH
  - -3.0 px off (2a); D_pair 35.1 (gap 1.053), angle 30.0 deg, sigma_dark 0.017; fine/coarse D 33.3/2.3, support False; mat offset 3.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 33.3/0.0, coarse 1.6/1.7; dip 2.34/4.5 px; valid 1.00/1.00; depth pct 42; geom none; harm zone/strict/weight False/False/True
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). The flanks are textured (roughness 0.275 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-SEAM.
  - ![1794168508809](taiwei_cui_083/P-PATCH_1794168508809.png)
- t=1794169284442 (m), |s4| 0.32, flags P-PATCH, P-LATENT, P-LATENT-LAP, LAP-FP?
  - -3.5 px off (2a); D_pair 3.9 (gap 0.116), angle 8.0 deg, sigma_dark 0.016; fine/coarse D 3.5/3.1, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 0 px); D_mu/D_tex fine 3.3/0.9, coarse 2.9/0.9; dip 0.13/0.5 px; valid 1.00/1.00; depth pct 86; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794169284442](taiwei_cui_083/P-PATCH_1794169284442.png)

### P-FAR (3 in this image)

- t=1794169293096 (m), |s4| 0.92, flags P-GATING, P-FAR, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 8.5 (gap 0.254), angle 10.8 deg, sigma_dark 0.032; fine/coarse D 10.1/2.6, support False; mat offset 5.8; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 10.1/0.0, coarse 2.3/1.0; dip 0.55/1.5 px; valid 1.00/1.00; depth pct 94; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 94). Latent: geometry covers it today. Also: P-GATING.
  - ![1794169293096](taiwei_cui_083/P-FAR_1794169293096.png)
- t=1794169320892 (m), |s4| 0.41, flags P-GATING, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 6.9 (gap 0.208), angle 8.8 deg, sigma_dark 0.015; fine/coarse D 8.6/2.6, support False; mat offset 9.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 8.6/0.0, coarse 2.1/1.4; dip 0.13/2.0 px; valid 1.00/1.00; depth pct 97; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 97). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-GATING.
  - ![1794169320892](taiwei_cui_083/P-FAR_1794169320892.png)
- t=1794169308487 (m), |s4| 0.34, flags P-GATING, P-OFFSET, P-FAR, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 7.6 (gap 0.229), angle 8.8 deg, sigma_dark 0.018; fine/coarse D 11.5/2.6, support False; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 0 px); D_mu/D_tex fine 11.5/0.0, coarse 2.5/0.2; dip 0.48/3.5 px; valid 1.00/1.00; depth pct 96; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 96). Latent: geometry covers it today. Also: P-GATING, P-OFFSET.
  - ![1794169308487](taiwei_cui_083/P-FAR_1794169308487.png)

### P-COLOURBLIND (3 in this image)

- t=1794169195056 (m), |s4| 0.72, flags P-COLOURBLIND, P-COLOURBLIND-WEAK, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 2.0 (gap 0.060), angle 5.9 deg, sigma_dark 0.015; fine/coarse D 2.7/0.8, support False; mat offset 19.4; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.7/0.4, coarse 0.0/0.8; dip 0.41/4.0 px; valid 1.00/1.00; depth pct 65; geom fold, laplacian; harm zone/strict/weight False/True/True
  - P-COLOURBLIND: weak chroma evidence (chroma gap 0.060, pair D 2.0; detector fine D 2.7 < 4). Latent: geometry covers it today. Weak chroma evidence (lo <= pair chroma < hi; provisional sub-flag).
  - ![1794169195056](taiwei_cui_083/P-COLOURBLIND_1794169195056.png)
- t=1794169253321 (m), |s4| 0.56, flags P-COLOURBLIND
  - at boundary; D_pair 1.9 (gap 0.056), angle 6.2 deg, sigma_dark 0.016; fine/coarse D 2.2/2.0, support False; mat offset 14.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.2/0.0, coarse 1.8/0.7; dip 0.55/12.5 px; valid 1.00/1.00; depth pct 76; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.056, pair D 1.9; detector fine D 2.2 < 4).
  - ![1794169253321](taiwei_cui_083/P-COLOURBLIND_1794169253321.png)
- t=1794169224395 (m), |s4| 0.32, flags P-COLOURBLIND, P-OFFSET
  - at boundary; D_pair 1.2 (gap 0.037), angle 5.0 deg, sigma_dark 0.026; fine/coarse D 1.1/5.6, support True; mat offset 4.5; suppression stage fine min length (fine piece 1 px); D_mu/D_tex fine 1.1/0.0, coarse 5.6/0.5; dip 0.06/1.0 px; valid 1.00/1.00; depth pct 60; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.037, pair D 1.2; detector fine D 1.1 < 4). Also: P-OFFSET.
  - ![1794169224395](taiwei_cui_083/P-COLOURBLIND_1794169224395.png)

### P-GATING (4 in this image)

- t=1794168504760 (m), |s4| 0.84, flags P-GATING, P-GATING-OFFSET, P-LATENT, P-LATENT-LAP, LAP-FP?
  - 5.7 px off (2d); D_pair 11.0 (gap 0.330), angle 24.4 deg, sigma_dark 0.011; fine/coarse D 5.5/3.3, support False; mat offset 15.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.1/2.0, coarse 3.1/0.9; dip 0.75/2.5 px; valid 1.00/1.00; depth pct 45; geom laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 5.5 >= 4 but no coarse support where it matters (coarse D 3.3; structure about 131.0 px). Latent: geometry covers it today. The surviving step pixel is 5.7 px off (P-GATING-OFFSET). The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794168504760](taiwei_cui_083/P-GATING_1794168504760.png)
- t=1794169193600 (m), |s4| 0.63, flags P-GATING
  - at boundary; D_pair 6.7 (gap 0.200), angle 9.6 deg, sigma_dark 0.014; fine/coarse D 4.1/0.8, support False; mat offset 29.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 4.1/0.0, coarse 0.1/0.8; dip 0.76/6.0 px; valid 1.00/1.00; depth pct 65; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 4.1 >= 4 but no coarse support where it matters (coarse D 0.8; structure about 6.6 px).
  - ![1794169193600](taiwei_cui_083/P-GATING_1794169193600.png)
- t=1794169275043 (m), |s4| 0.55, flags P-GATING, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 30.2 (gap 0.907), angle 30.4 deg, sigma_dark 0.017; fine/coarse D 12.2/2.9, support False; mat offset 9.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 12.2/0.6, coarse 2.9/0.5; dip 1.43/7.0 px; valid 1.00/1.00; depth pct 86; geom laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 12.2 >= 4 but no coarse support where it matters (coarse D 2.9; structure about 5.5 px). Latent: geometry covers it today.
  - ![1794169275043](taiwei_cui_083/P-GATING_1794169275043.png)

### P-SCALE? (1 in this image)

- t=1794168502679 (m), |s4| 0.83, flags P-SCALE?
  - -2.6 px off (2b); D_pair 5.5 (gap 0.165), angle 9.2 deg, sigma_dark 0.012; fine/coarse D 2.2/3.0, support False; mat offset 28.3; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 1.5/1.6, coarse 3.0/0.5; dip 0.91/2.0 px; valid 1.00/1.00; depth pct 56; geom none; harm zone/strict/weight False/False/True
  - P-SCALE? (provisional): the patches show chroma (pair D 5.5 >= 4) but the detector's fine pass at the boundary is weak (fine D 2.2; D_mu 1.5, D_tex 1.6).
  - ![1794168502679](taiwei_cui_083/P-SCALE?_1794168502679.png)

### P-OFFSET (1 in this image)

- t=1794169255438 (m), |s4| 0.52, flags P-OFFSET, P-LATENT, P-LATENT-LAP, LAP-FP?
  - 2.4 px off (2b); D_pair 7.3 (gap 0.220), angle 15.8 deg, sigma_dark 0.014; fine/coarse D 8.0/5.2, support True; mat offset 3.0; suppression stage fine min length (fine piece 6 px); D_mu/D_tex fine 8.0/0.0, coarse 5.1/0.1; dip 0.40/2.0 px; valid 1.00/1.00; depth pct 73; geom laplacian; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 3.0 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794169255438](taiwei_cui_083/P-OFFSET_1794169255438.png)

## Unclassified / needs review (2)

- t=1794168519614 (m, precision), |s4| 1.08, flags none
  - -6.6 px off (2d); D_pair 22.5 (gap 0.675), angle 18.1 deg, sigma_dark 0.021; fine/coarse D 8.7/3.7, support True; mat offset 3.2; suppression stage kept: material edge at the boundary (fine piece 14 px); D_mu/D_tex fine 8.7/0.1, coarse 3.6/0.3; dip 0.81/2.0 px; valid 1.00/1.00; depth pct 30; geom none; harm zone/strict/weight False/False/True
  - ![1794168519614](taiwei_cui_083/UNCL_1794168519614.png)
- t=1794168685850 (m, precision), |s4| 0.53, flags none
  - at boundary; D_pair 9.8 (gap 0.294), angle 17.3 deg, sigma_dark 0.018; fine/coarse D 8.3/4.3, support True; mat offset 10.0; suppression stage fine min length (fine piece 8 px); D_mu/D_tex fine 8.3/0.0, coarse 4.3/0.1; dip 0.09/2.0 px; valid 1.00/1.00; depth pct 75; geom none; harm zone/strict/weight True/True/True
  - ![1794168685850](taiwei_cui_083/UNCL_1794168685850.png)

## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 7 misses; weighted i+b recall 0.909 (67 pairs). 1 unclassified.
- **R-WEAK 1794169203876 (b, |s4| 3.06, the heaviest miss): really saturation.**
  - Patch A is 100% saturated (red in the crop), and the fine and coarse test windows are only 23% / 9% valid.
  - The step detector's validity mask (sat_frac 0.98) drops the saturated side, so Canny never fires near the edge,
    although the two-sided test reaches 3.36. R-WEAK fires only through "no Canny pixel".
  - There is no recall-side saturation class.
  - Covered by depth + fold + Laplacian, so it is latent.
- **R-WEAK 1794169235751 (b, |s4| 0.34):** a genuinely weak step (eq. 3 step 0.20); depth-covered.
- **R-ISD 1794168811854 (i, |s4| 1.26):** a shadow edge at 6.6° from the ISD, removed by a coinciding material edge.
  Best S does not help (S = 0). Uncovered.
- **R-THIN (2):**
  - 1794168942489: a 5.5 px dark band; the raw step runs 1.4 px off, crossing neither band edge.
  - 1794169130517: 2.6 px wide, no raw step within 14 px.
- **R-COINC (1): 1794169236848** (b), depth-covered.
- **Unclassified 1794169344198 (b):**
  - The raw step is 1.8 px off. raw_edge says "far" because the band-edge test found another opposite-sign edge 13.5 px
    away.
  - But this is a wide step (w 23.8 px), not a thin band, so R-FAREDGE should not apply and it should be R-OFFSET.
  - Fold + Laplacian cover, so it is latent.

**Precision:** 18 m confusions; 3 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 4 / 5 / 11 m pairs (|s|-weighted 0.090 / 0.122 / 0.394);
  - if Laplacian relaxation were restricted: 7 / 8 / 19 (0.173 / 0.205 / 0.633);
  - standalone: any-m 0.516, at the boundary 0.237.
- **Weight-only harm (7 pairs, median 3.0 px from the nearest relaxed pixel):** a large zone-vs-weight gap (0.090 vs
  0.394), as in 079.
- **P-GATING (4; 1 harmful):**
  - 1794169193600: at the boundary, fine D 4.1, no coarse support; harmful.
  - 1794168504760 (P-GATING-OFFSET, LAP-FP?): moved by the extension.
- **P-PATCH (4):** the heaviest (1794168490277, |s4| 1.81) is weight-harmful. 1794168508809 also carries P-SEAM and
  P-SEAM-TEX? (flank roughness above 0.1).
- **P-FAR (3):** at the 94th–97th depth percentile, all Laplacian-only latent. None is harmful now; 2 / 2 / 3 if
  Laplacian relaxation were restricted.
- **P-COLOURBLIND (3; 2–3 harmful):** lightness-like steps of 5–6°, pair D 1.2–2.0. One carries P-COLOURBLIND-WEAK
  (D 2.0) and P-FOLD-SHADING?.
- **P-OFFSET (1):** LAP-FP?, latent.

**Unclassified (3):**
- **1794168685850 (harmful under all three rules): brick and mortar.**
  - The material detector sees the boundary at both scales (fine D 8.3, coarse D 4.3, coarse support), but the
    nearest material edge is 8.9 px from the segment and 10 px from the step pixels.
  - So the evidence is there but the final edge is missing: non-maximum suppression, hysteresis or the 10 px minimum
    length removed it.
- **1794168519614: a grass clump on the pavement.**
  - Material edge at the boundary; the surviving step pixels are 6.6 px off, inside the clump.
  - Not parallel (P-PARALLEL fails on angle): clump texture.
- **1794168502679: a junction of crossing light lines** (rails or joints), 2.6 px off.
  - Pair chroma present (D 5.5), but the detector's fine D is only 2.2 (D_mu 1.5, D_tex 1.6), the reverse of 076's
    1788351.

## Proposed QUEUE.md edits (from 083)

1. **R-SAT recall class.**
   - Rule: the raw step misses and the step detector's input is saturated at the edge (fine test window valid
     fraction < 0.5, or a patch ≥ 50% saturated). The validity mask then removes the edge before Canny.
   - Order: first among recall classes (context first, as for precision).
   - Case: 1794169203876.
2. **R-FAREDGE only for thin bands.** For a non-thin step with the raw step 1–3 px off, use R-OFFSET as before.
   - Case: 1794169344198.
3. **Material-edge suppression descriptor:** at the boundary, is there a fine NMS peak above lo, is it inside coarse
   support, and how long is its connected component (vs min_len 10)? This tells "evidence present but the edge was
   removed after the evidence stage" (NMS / hysteresis / length) apart from the other mechanisms.
   - Case: 1794168685850.
   - A class to be decided once the descriptor exists.
4. 1794168519614 (clump texture) and 1794168502679 (line junction) stay unclassified; no rule proposed.

## Applied after the review (2026-11-11)

- **R-SAT** (now the first recall class): 1794169203876 moves R-WEAK → **R-SAT** (patch A 100% saturated, test window
  23% valid).
- **Far-edge label only for thin bands:** 1794169344198 moves unclassified → **R-OFFSET** (raw step 1.8 px off a 24 px
  wide step). 083's recall now has 0 unclassified.
- **Material-edge suppression stage** for 1794168685850: **fine min length**.
  - A fine NMS peak above lo sits at the boundary, inside coarse support, but its connected piece within support is
    8 px, under min_len 10. So the detector removes this material edge at the last stage.
- **Across the 7 walked images** (75 m confusions with fine D ≥ lo at the boundary):
  - material edge kept at the boundary 26 (confused anyway: offset, parallel, etc.);
  - coarse hysteresis 25 (a coarse candidate exists but never reaches hi);
  - no coarse candidate 20;
  - fine min length 4;
  - fine NMS and coarse min length 0.
- **All dev:** kept 75, coarse hysteresis 51, no coarse candidate 36, fine min length 6.
- **Held-out:** no coarse candidate 79, kept 69, coarse hysteresis 28, fine min length 9, coarse min length 3, fine
  NMS 1.
- No class yet.

## After the 084 review (2026-11-11)

- 1794168502679 (line junction): unclassified → **P-SCALE?** (provisional class: pair D 5.5 ≥ hi, fine D 2.2).
