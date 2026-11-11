# Walkthrough: taiwei_cui_075 (dev v2; descriptive only)

27 i/b pairs, 46 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 1 (0.14 / 0.13) | 0 (0) / 0 | 1 | 1 |
| R-THIN | 1 (0.14 / 0.15) | 0 (0) / 0 | 1 | 1 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 1 |
| R-COINC | 5 (0.71 / 0.72) | 0 (0) / 5 | 0 | 5 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 7 | 0 (0) / 5 | 2 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 3 (0.12 / 0.19) | 1 / 3 / 3 | 3 / 3 / 3 | 2 (1) / 0 | 3 |
| P-PATCH | 2 (0.08 / 0.09) | 0 / 0 / 0 | 0 / 0 / 1 | 1 (1) / 0 | 2 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-SEAM | 9 (0.35 / 0.30) | 2 / 2 / 7 | 2 / 2 / 7 | 1 (1) / 0 | 10 |
| P-COLOURBLIND | 3 (0.12 / 0.07) | 2 / 2 / 2 | 2 / 2 / 2 | 0 (0) / 1 | 3 |
| P-DARK | 1 (0.04 / 0.03) | 0 / 0 / 1 | 0 / 0 / 1 | 0 (0) / 1 | 1 |
| P-GATING | 4 (0.15 / 0.15) | 3 / 3 / 3 | 3 / 3 / 3 | 0 (0) / 1 | 7 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 2 (0.08 / 0.10) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 1 | 8 |
| P-PARALLEL | 2 (0.08 / 0.07) | 0 / 0 / 1 | 0 / 0 / 2 | 1 (0) / 0 | 4 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 26 | 9 / 11 / 18 | 11 / 11 / 20 | 5 (3) / 4 | |
| flag P-LABEL? (soft) | | | | | 3 |

Image totals: i+b recall 0.741 / 0.807 (unweighted / weighted, 27 pairs); any-m confusion 0.565 / 0.520 (46 pairs); harm zone 0.195, strict 0.257, weight-based 0.391 (weighted).

**Precision, 46 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 26 (0.520), at the boundary 15 (0.298), weight-based 24 (0.463). Harm now: zone 9 (0.195), strict 11 (0.257), weight 18 (0.391). If Laplacian relaxation were restricted: zone 11 (0.257), strict 11 (0.257), weight 21 (0.437).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 6/9 (0.67 / 0.56); strict 7/11 (0.64 / 0.51); weight 14/18 (0.78 / 0.68).

**Excluding the 1 P-FOLD-SHADING? and 4 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 21 (0.476), at the boundary 14 (0.315), weight-based 21 (0.454). Harm now: zone 9 (0.213), strict 11 (0.280), weight 17 (0.404). If Laplacian relaxation were restricted: zone 11 (0.280), strict 11 (0.280), weight 19 (0.436).

**Weight-only harm (H33 input):** 9 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=5247 3.5, t=9974 3.5, t=7688 2.1, t=5774 0.5, t=6853 2.2, t=1006 0.8, t=3690 1.7, t=6951 4.5, t=9570 3.5; median 2.2.

**Saturation-limited:** R-SAT 0 of 7 recall failures (|s(4)|-weighted 0.00); P-SAT 3 of 26 precision failures (|s(4)|-weighted 0.19).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 23): kept: material edge at the boundary 13, fine NMS: no peak above lo 0, no coarse candidate 4, coarse hysteresis 5, coarse min length 0, fine min length 1. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### R-ADD (1 in this image)

- t=1794166338440 (i), |s4| 0.82, flags R-ADD, R-OFFSET
  - split: fired nearby, gap or offset (1-3 px); d_raw 2.7, d_mat 1.7 px; |s8|/|s2| 1.07, w 2.3 px, step; eq.3 step 2.33; best S 3294 (angle 3.4 -> 0.6 deg); test max 1.00; raw edge neither (parallel run); geom none
  - R-ADD: a neutral additive term (best S 3294 counts; angle 3.4 -> 0.6 deg) explains the off-ISD step that produced the material edge here. Also: R-OFFSET.
  - ![1794166338440](taiwei_cui_075/R-ADD_1794166338440.png)

### R-THIN (1 in this image)

- t=1794166046021 (i), |s4| 0.93, flags R-THIN
  - split: did not fire (> 3 px); d_raw 3.3, d_mat 18.0 px; |s8|/|s2| 0.16, w 5.0 px, dark band; eq.3 step 1.79; best S 256 (angle 1.1 -> 1.1 deg); test max 2.63; raw edge neither; geom none
  - R-THIN: a dark band about 5.0 px wide (|s(8)|/|s(2)| = 0.16) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794166046021](taiwei_cui_075/R-THIN_1794166046021.png)

### R-COINC (5 in this image)

- t=1794177217055 (b), |s4| 1.22, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.0 px; |s8|/|s2| 1.08, w 31.8 px, step; eq.3 step 1.30; best S 0 (angle 14.2 -> 14.2 deg); test max 1.66; raw edge near; geom depth, fold, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, fold, laplacian) relaxes it anyway.
  - ![1794177217055](taiwei_cui_075/R-COINC_1794177217055.png)
- t=1794177231413 (b), |s4| 1.16, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.0 px; |s8|/|s2| 1.12, w 27.8 px, step; eq.3 step 1.34; best S 0 (angle 14.8 -> 14.8 deg); test max 1.67; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794177231413](taiwei_cui_075/R-COINC_1794177231413.png)
- t=1794177222857 (b), |s4| 0.90, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.1, d_mat 0.5 px; |s8|/|s2| 0.99, w 23.5 px, step; eq.3 step 1.04; best S 134 (angle 21.6 -> 21.5 deg); test max 1.62; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794177222857](taiwei_cui_075/R-COINC_1794177222857.png)

### P-SAT (3 in this image)

- t=1794171615774 (m), |s4| 2.52, flags P-SAT, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 0.0 (gap 0.000), angle n/a deg, sigma_dark 0.020; fine/coarse D 8.0/5.7, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 12 px); D_mu/D_tex fine 8.0/0.2, coarse 5.6/0.9; dip 0.53/2.5 px; valid 0.80/0.28; depth pct 38; geom laplacian; harm zone/strict/weight False/True/True
  - P-SAT: saturation leaves the material test 80% / 28% valid pixels (fine / coarse half-disks). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794171615774](taiwei_cui_075/P-SAT_1794171615774.png)
- t=1794171617879 (m), |s4| 2.26, flags P-SAT
  - at boundary; D_pair 0.0 (gap 0.000), angle n/a deg, sigma_dark 0.019; fine/coarse D 7.0/3.3, support False; mat offset 2.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 7.0/0.6, coarse 3.2/0.9; dip 1.19/6.5 px; valid 0.64/0.14; depth pct 33; geom none; harm zone/strict/weight True/True/True
  - P-SAT: saturation leaves the material test 64% / 14% valid pixels (fine / coarse half-disks).
  - ![1794171617879](taiwei_cui_075/P-SAT_1794171617879.png)
- t=1794171641006 (m), |s4| 1.34, flags P-SAT, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 6.2 (gap 0.187), angle 5.7 deg, sigma_dark 0.022; fine/coarse D 8.2/2.7, support False; mat offset 15.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 8.2/0.0, coarse 2.4/1.2; dip 0.10/2.0 px; valid 0.29/0.89; depth pct 27; geom laplacian; harm zone/strict/weight False/True/True
  - P-SAT: saturation leaves the material test 29% / 89% valid pixels (fine / coarse half-disks). Latent: geometry covers it today.
  - ![1794171641006](taiwei_cui_075/P-SAT_1794171641006.png)

### P-PATCH (2 in this image)

- t=1794171624864 (m), |s4| 2.15, flags P-PATCH
  - 12.1 px off (2a); D_pair 13.4 (gap 0.402), angle 9.2 deg, sigma_dark 0.020; fine/coarse D 10.5/12.2, support True; mat offset 5.1; suppression stage kept: material edge at the boundary (fine piece 49 px); D_mu/D_tex fine 10.5/0.0, coarse 12.2/0.4; dip 0.51/2.5 px; valid 1.00/0.96; depth pct 27; geom none; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch).
  - ![1794171624864](taiwei_cui_075/P-PATCH_1794171624864.png)
- t=1794171599081 (m), |s4| 0.95, flags P-SEAM, P-PATCH, P-LATENT, P-LATENT-LAP, LAP-FP?
  - 4.0 px off (2a); D_pair 45.2 (gap 1.356), angle 41.6 deg, sigma_dark 0.015; fine/coarse D 39.5/18.7, support True; mat offset 3.2; suppression stage kept: material edge at the boundary (fine piece 251 px); D_mu/D_tex fine 39.5/0.0, coarse 18.6/0.7; dip 0.75/1.5 px; valid 1.00/1.00; depth pct 52; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-SEAM.
  - ![1794171599081](taiwei_cui_075/P-PATCH_1794171599081.png)

### P-SEAM (9 in this image)

- t=1794171649570 (m), |s4| 1.81, flags P-SEAM, P-LABEL?
  - -7.5 px off (2d); D_pair 11.2 (gap 0.336), angle 8.0 deg, sigma_dark 0.041; fine/coarse D 14.5/7.3, support True; mat offset 8.0; suppression stage kept: material edge at the boundary (fine piece 14 px); D_mu/D_tex fine 14.5/0.0, coarse 7.3/0.7; dip 0.47/5.5 px; valid 1.00/1.00; depth pct 41; geom none; harm zone/strict/weight False/False/True
  - P-SEAM: a 5.5 px dark groove (0.47 log deep) lies at the boundary and the step detector fires on its edge. Possible label error (P-LABEL?, soft flag).
  - ![1794171649570](taiwei_cui_075/P-SEAM_1794171649570.png)
- t=1794171636853 (m), |s4| 1.76, flags P-GATING, P-SEAM, P-SEAM-TEX?
  - 2.1 px off (2b); D_pair 7.8 (gap 0.233), angle 10.0 deg, sigma_dark 0.020; fine/coarse D 17.8/2.4, support False; mat offset 7.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 17.8/0.0, coarse 1.8/1.6; dip 2.22/6.0 px; valid 1.00/1.00; depth pct 18; geom none; harm zone/strict/weight False/False/True
  - P-SEAM: a 6.0 px dark groove (2.22 log deep) lies at the boundary and the step detector fires on its edge. The flanks are textured (roughness 0.186 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-GATING.
  - ![1794171636853](taiwei_cui_075/P-SEAM_1794171636853.png)
- t=1794171651044 (m), |s4| 1.18, flags P-PARALLEL, P-SEAM
  - 5.9 px off (2d); D_pair 10.0 (gap 0.301), angle 7.5 deg, sigma_dark 0.045; fine/coarse D 12.8/4.1, support True; mat offset 3.6; suppression stage kept: material edge at the boundary (fine piece 54 px); D_mu/D_tex fine 12.8/0.0, coarse 3.9/1.3; dip 0.69/3.5 px; valid 1.00/1.00; depth pct 42; geom none; harm zone/strict/weight False/False/False
  - P-SEAM: a 3.5 px dark groove (0.69 log deep) lies at the boundary and the step detector fires on its edge. Parallel double edge (P-PARALLEL flag).
  - ![1794171651044](taiwei_cui_075/P-SEAM_1794171651044.png)

### P-COLOURBLIND (3 in this image)

- t=1794166422173 (m), |s4| 0.79, flags P-COLOURBLIND
  - at boundary; D_pair 0.3 (gap 0.009), angle 3.7 deg, sigma_dark 0.022; fine/coarse D 0.7/0.4, support False; mat offset 109.1; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.7/0.0, coarse 0.1/0.3; dip 0.05/1.5 px; valid 1.00/1.00; depth pct 56; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.009, pair D 0.3; detector fine D 0.7 < 4).
  - ![1794166422173](taiwei_cui_075/P-COLOURBLIND_1794166422173.png)
- t=1794166444532 (m), |s4| 0.73, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 3.4 deg, sigma_dark 0.024; fine/coarse D 0.8/0.4, support False; mat offset 115.1; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.8/0.0, coarse 0.3/0.2; dip 0.07/2.0 px; valid 1.00/1.00; depth pct 55; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 0.8 < 4).
  - ![1794166444532](taiwei_cui_075/P-COLOURBLIND_1794166444532.png)
- t=1794171602793 (m), |s4| 0.62, flags P-COLOURBLIND, P-COLOURBLIND-WEAK, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 3.4 (gap 0.102), angle 7.4 deg, sigma_dark 0.013; fine/coarse D 2.0/2.6, support False; mat offset 21.9; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 2.0/0.0, coarse 2.6/0.1; dip 0.00/n/a px; valid 1.00/1.00; depth pct 49; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-COLOURBLIND: weak chroma evidence (chroma gap 0.102, pair D 3.4; detector fine D 2.0 < 4). Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics). Weak chroma evidence (lo <= pair chroma < hi; provisional sub-flag).
  - ![1794171602793](taiwei_cui_075/P-COLOURBLIND_1794171602793.png)

### P-DARK (1 in this image)

- t=1794171643690 (m), |s4| 0.99, flags P-DARK, P-GATING, P-OFFSET, P-LATENT, P-LATENT-GEO, P-LABEL?
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.4 deg, sigma_dark 0.040; fine/coarse D 4.9/1.8, support False; mat offset 5.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 4.9/0.0, coarse 0.0/1.8; dip 0.09/4.0 px; valid 1.00/1.00; depth pct 29; geom fold; harm zone/strict/weight False/False/True
  - P-DARK: the darker side's log noise (0.040 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Possible label error (P-LABEL?, soft flag). Also: P-GATING, P-OFFSET.
  - ![1794171643690](taiwei_cui_075/P-DARK_1794171643690.png)

### P-GATING (4 in this image)

- t=1794171638908 (m), |s4| 2.22, flags P-GATING
  - at boundary; D_pair 16.9 (gap 0.506), angle 9.7 deg, sigma_dark 0.020; fine/coarse D 18.1/2.8, support False; mat offset 29.7; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 18.1/0.0, coarse 2.8/0.3; dip 2.21/8.5 px; valid 1.00/0.65; depth pct 26; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 18.1 >= 4 but no coarse support where it matters (coarse D 2.8; structure about 9.0 px).
  - ![1794171638908](taiwei_cui_075/P-GATING_1794171638908.png)
- t=1794166370214 (m), |s4| 1.31, flags P-GATING
  - at boundary; D_pair 16.5 (gap 0.496), angle 9.5 deg, sigma_dark 0.031; fine/coarse D 18.6/3.7, support True; mat offset 6.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 18.6/0.0, coarse 3.3/1.7; dip 0.07/9.5 px; valid 1.00/1.00; depth pct 24; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 18.6 >= 4 but no coarse support where it matters (coarse D 3.7; structure about 5.8 px).
  - ![1794166370214](taiwei_cui_075/P-GATING_1794166370214.png)
- t=1794166372733 (m), |s4| 1.12, flags P-GATING
  - at boundary; D_pair 9.2 (gap 0.275), angle 7.5 deg, sigma_dark 0.027; fine/coarse D 9.1/2.9, support False; mat offset 7.1; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 9.1/0.0, coarse 2.7/1.2; dip 0.02/1.0 px; valid 1.00/1.00; depth pct 25; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 9.1 >= 4 but no coarse support where it matters (coarse D 2.9; structure about 5.3 px).
  - ![1794166372733](taiwei_cui_075/P-GATING_1794166372733.png)

### P-OFFSET (2 in this image)

- t=1794171635191 (m), |s4| 2.56, flags P-OFFSET
  - at boundary; D_pair 8.8 (gap 0.265), angle 6.4 deg, sigma_dark 0.029; fine/coarse D 7.9/5.5, support True; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 92 px); D_mu/D_tex fine 7.9/0.0, coarse 5.5/0.3; dip 0.06/5.5 px; valid 1.00/1.00; depth pct 19; geom none; harm zone/strict/weight True/True/True
  - P-OFFSET: a material edge lies 3.0 px from the surviving step pixels, outside the 2 px subtraction radius.
  - ![1794171635191](taiwei_cui_075/P-OFFSET_1794171635191.png)
- t=1794171604100 (m), |s4| 0.81, flags P-OFFSET, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 12.2 (gap 0.367), angle 13.6 deg, sigma_dark 0.018; fine/coarse D 13.6/2.7, support True; mat offset 2.2; suppression stage fine min length (fine piece 4 px); D_mu/D_tex fine 13.6/0.0, coarse 2.0/1.8; dip 0.00/n/a px; valid 1.00/1.00; depth pct 46; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today.
  - ![1794171604100](taiwei_cui_075/P-OFFSET_1794171604100.png)

### P-PARALLEL (2 in this image)

- t=1794171646951 (m), |s4| 1.27, flags P-PARALLEL
  - 4.5 px off (2d); D_pair 11.4 (gap 0.343), angle 8.2 deg, sigma_dark 0.039; fine/coarse D 16.6/11.9, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 54 px); D_mu/D_tex fine 16.6/0.0, coarse 11.9/0.1; dip 0.73/4.0 px; valid 1.00/1.00; depth pct 37; geom none; harm zone/strict/weight False/False/True
  - P-PARALLEL: a material edge sits at the boundary and the surviving step line runs parallel to it 4.5 px off (6 deg).
  - ![1794171646951](taiwei_cui_075/P-PARALLEL_1794171646951.png)
- t=1794171642560 (m), |s4| 1.10, flags P-PARALLEL, P-LATENT, P-LATENT-LAP, P-LABEL?
  - -5.2 px off (2d); D_pair 5.8 (gap 0.173), angle 6.9 deg, sigma_dark 0.039; fine/coarse D 20.0/4.9, support True; mat offset 6.0; suppression stage kept: material edge at the boundary (fine piece 133 px); D_mu/D_tex fine 20.0/0.0, coarse 4.8/0.2; dip 0.05/2.0 px; valid 1.00/1.00; depth pct 25; geom laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving step line runs parallel to it 5.2 px off (0 deg). Latent: geometry covers it today. Possible label error (P-LABEL?, soft flag).
  - ![1794171642560](taiwei_cui_075/P-PARALLEL_1794171642560.png)

## Unclassified / needs review (0)


## LABEL? candidates (3; soft flag)

- t=1794171642560 (P-PARALLEL): rule: |dpar| 0.88 x the image's i-pair median, dark side 0.81 x shadow ref, bright side 0.72 x lit ref, chroma evidence present
- t=1794171643690 (P-DARK): rule: |dpar| 0.89 x the image's i-pair median, dark side 0.74 x shadow ref, bright side 0.69 x lit ref, chroma no chroma evidence
- t=1794171649570 (P-SEAM): rule: |dpar| 1.28 x the image's i-pair median, dark side 0.71 x shadow ref, bright side 1.46 x lit ref, chroma evidence present
## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088): **Precision, 366 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 180 (0.567), at the boundary 100 (0.322), weight-based 178 (0.559). Harm now: zone 46 (0.150), strict 51 (0.175), weight 80 (0.275). If Laplacian relaxation were restricted: zone 68 (0.229), strict 71 (0.237), weight 120 (0.399).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 7 misses, none unclassified. Weighted i+b recall 0.807.
- **R-COINC (5, 0.72 of the missed |s|):** the grass / road b pairs (F11 and the four with it, E20).
  - All removed by subtraction (d_raw 0, d_mat ≤ 0.5).
  - All covered by depth (+ fold or Laplacian), so none is uncovered even if Laplacian relaxation were restricted.
  - Harmless today and robust to the geometry restriction.
- **R-ADD (1): F12.**
  - The raw step runs parallel 2.7 px off (raw edge "neither (parallel run)", so R-OFFSET stays).
  - Best S 3294 aligns the step (3.4° → 0.6°).
  - No geometric cover.
- **R-THIN (1): F13.** A 5.0 px dark band with no raw step within 3 px (raw edge "neither"); no geometric cover.
- **If Laplacian relaxation were restricted:** 2 misses uncovered (F12, F13); both are uncovered today anyway.

**Precision:** 26 m confusions; 0 unclassified after the two approved edits (3 before).
- **Harm, m pairs (|s|-weighted):**
  - now: zone 9 / strict 11 / weight 18 (0.195 / 0.257 / 0.391);
  - if Laplacian relaxation were restricted: 11 / 11 / 21 (0.257 / 0.257 / 0.437);
  - standalone (no geometric cover): any-m 0.520, at the boundary 0.298.
- **075 is mostly harmful now:** only 9 of 26 confusions are latent (5 Laplacian-only, 3 of them LAP-FP?; 4 depth or
  fold). The image's harm is driven by what step − material does, not by geometry.
- **Harmful classes now (zone / strict / weight):**
  - P-GATING 3 / 3 / 3: the bright stripes F16–F18, 5–9 px wide;
  - P-SEAM 2 / 2 / 7;
  - P-COLOURBLIND 2 / 2 / 2: the white road line, F20 and F21;
  - P-SAT 1 / 3 / 3: F15, F19, t=1794171641006;
  - P-OFFSET 1 / 1 / 1: F14.
- **P-SEAM (9, the largest class):**
  - F22–F24 (the joints);
  - the dark rims around the light arch shapes (t=1794171649570 and 1651044), where the step line runs along the
    rim's outer edge 6–7.5 px from the boundary;
  - 1636853 (2.1 px off, a 6 px groove with fine D 17.8 and no coarse support; P-GATING flag too).
- **P-SAT (3):** F15 and F19 (patch B fully saturated), and t=1794171641006 (fine half-disk only 29% valid; latent,
  Laplacian-only).
- **P-PATCH (2):** t=1794171624864 (12 px off, inside a patch, no cover) and 1599081 (LAP-FP?).

**Reclassified under the two approved edits (2026-11-11):**

| t | before | now | flags |
|---|---|---|---|
| 1794171646951 | unclassified | **P-PARALLEL** | P-PARALLEL (4.5 px off, 6.5°) |
| 1794171642560 | unclassified | **P-PARALLEL** | P-PARALLEL (5.2 px off, 0.0°), P-LATENT-LAP, P-LABEL? |
| 1794171602793 | unclassified | **P-COLOURBLIND** | P-COLOURBLIND-WEAK (pair D 3.4, fine D 2.0), P-LATENT-GEO, P-FOLD-SHADING? (added after the 079 review) |
| 1794171651044 | P-SEAM | P-SEAM | + P-PARALLEL flag (5.9 px, 5.0°) |
| 1794171594657 | P-SEAM | P-SEAM | + P-PARALLEL flag (6.3 px, 0.6°) |
| 1794171649570 | P-SEAM | P-SEAM | **no** P-PARALLEL flag: on the curved arch contour the step line is 24.6° off the material contour (limit 20°) |

**Updated precision table (075):**
- P-SEAM 9, P-GATING 4, P-SAT 3, P-COLOURBLIND 3 (1 weak), P-PATCH 2, P-OFFSET 2, P-PARALLEL 2, P-DARK 1,
  unclassified 0.
- P-PARALLEL harm: zone / strict / weight 0 / 0 / 1 now, 0 / 0 / 2 if Laplacian relaxation were restricted.
- Image totals unchanged (harm |s|-weighted 0.195 / 0.257 / 0.391).

**What the parallel line is (cross-profiles, `taiwei_cui_075/XPROF_*.png`; mean log RGB, along-ISD and in-plane change
relative to patch A):**
- **1646951: a dark rim, shadow-like.**
  - The light shape (9.46) drops at its material edge (t 6.7) into a 4 px dark rim (t 8–11, about 6.8).
  - Then it rises 0.4 to the dark background (t ≥ 12, 7.1–7.5).
  - The rim differs from the background along the ISD (−4.5 vs −4.0) with the same in-plane chroma (0.5–0.8 vs about
    0.5), so it looks like a narrow shadow or dark outline around a raised shape.
  - step − material survives on the rim's **outer** edge (t 12.0); the raw step on the material edge (t 7.0) was
    subtracted.
  - Not a bevel highlight or a halo (no bright band).
- **1642560: a real lit-strip edge alongside the boundary.**
  - From A (dark, 7.1) a 10 px bright strip rises at t 10.6 and falls at t 21.2 (+2.9 along the ISD, in-plane ≤ 0.3).
  - The surviving step lines are the strip's two edges. The material edge (t 16.9) and patch B lie **inside** the
    strip.
  - So A and B differ almost only along the ISD: this "m" pair looks like an illumination pair (i or b), which
    supports its soft LABEL? flag.

**Queue item 8, orientation-aware windows (`../item8_orientation.md`):** step − material minus raw pixels within k px
of a parallel (< 20°) material edge.

| set | k = 4 | k = 6 | k = 8 |
|---|---|---|---|
| i+b recall cost, dev (unweighted / weighted) | −0.040 / −0.026 | −0.064 / −0.049 | −0.086 / −0.074 |
| i+b recall cost, dev without 084 | −0.011 / −0.010 | −0.028 / −0.027 | −0.054 / −0.054 |
| i+b recall cost, held-out | −0.015 / −0.018 | −0.039 / −0.045 | −0.055 / −0.065 |
| any-m confusion (weighted), dev / held-out; baseline 0.538 / 0.740 | 0.440 / 0.688 | 0.365 / 0.635 | 0.314 / 0.620 |
| harm, zone rule (weighted), dev / held-out; baseline 0.150 / 0.248 | 0.122 / 0.219 | 0.111 / 0.211 | 0.107 / 0.207 |

**LABEL? (soft flag, 3; rule only, no verdicts; 1642560 now supported by its cross-profile):**
- t=1794171642560 (unclassified), 1643690 (P-DARK), 1649570 (P-SEAM).
- All three have a shadow-sized along-ISD step (0.88–1.28 × the image's i-pair median), with the dark side at
  0.71–0.81 × the shadow reference.
- The crops don't show a clear label error: 1649570 and 1642560 sit on rimmed or structured boundaries. Your call; no
  edit.

## Proposed QUEUE.md edits (from 075; both approved 2026-11-11 and applied)

1. **Parallel double edge (offset beyond the near rule).**
   - For m confusions where a material edge crosses the segment at the located boundary (d_mat ≤ 1 px), and the
     surviving step pixels lie 4–8 px off it on a contour parallel (< 20°) to that material contour: flag
     P-PARALLEL.
   - Report it under P-OFFSET (cap extended to 8 px for this geometry), or as its own class; your choice.
   - Cases: 1646951, 1642560 (both unclassified now), 1649570 and 1651044 (P-SEAM primary now, flag only).
2. **Weak chroma evidence (lo ≤ D_pair < hi, fine D < hi) at or near the boundary.**
   - No class covers this band.
   - Proposed: P-COLOURBLIND-WEAK as a sub-flag of P-COLOURBLIND, or a new class after P-COLOURBLIND.
   - Case: 1602793. To be checked against the other dev images before fixing a rule.
