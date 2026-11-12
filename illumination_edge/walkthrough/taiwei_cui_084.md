# Walkthrough: taiwei_cui_084 (dev v2; descriptive only)

101 i/b pairs, 100 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 47 (0.98 / 0.94) | 33 (13) / 5 | 42 | 47 |
| R-THIN | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 1 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 1 |
| R-COINC | 1 (0.02 / 0.06) | 0 (0) / 1 | 0 | 38 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 48 | 33 (13) / 6 | 42 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 16 (0.33 / 0.30) | 0 / 0 / 1 | 0 / 0 / 2 | 2 (1) / 13 | 16 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 6 (0.12 / 0.11) | 0 / 0 / 0 | 3 / 4 / 4 | 3 (1) / 2 | 8 |
| P-SEAM | 7 (0.15 / 0.17) | 0 / 0 / 0 | 2 / 2 / 2 | 2 (0) / 4 | 10 |
| P-COLOURBLIND | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-DARK | 1 (0.02 / 0.04) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 2 |
| P-GATING | 6 (0.12 / 0.20) | 0 / 0 / 0 | 3 / 3 / 3 | 3 (0) / 3 | 14 |
| P-SCALE? | 1 (0.02 / 0.04) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 2 |
| P-OFFSET | 9 (0.19 / 0.13) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 9 | 10 |
| P-PARALLEL | 2 (0.04 / 0.02) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 2 | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 48 | 2 / 2 / 3 | 10 / 11 / 13 | 10 (2) / 33 | |
| flag P-LABEL? (soft) | | | | | 1 |

Image totals: i+b recall 0.525 / 0.644 (unweighted / weighted, 101 pairs); any-m confusion 0.480 / 0.544 (100 pairs); harm zone 0.039, strict 0.039, weight-based 0.055 (weighted).

**Precision, 100 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 48 (0.544), at the boundary 18 (0.257), weight-based 47 (0.533). Harm now: zone 2 (0.039), strict 2 (0.039), weight 4 (0.055). If Laplacian relaxation were restricted: zone 10 (0.158), strict 11 (0.170), weight 18 (0.238).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 1/2 (0.50 / 0.49); strict 1/2 (0.50 / 0.49); weight 2/3 (0.67 / 0.55).

**Excluding the 0 P-FOLD-SHADING? and 2 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 46 (0.538), at the boundary 18 (0.261), weight-based 46 (0.532). Harm now: zone 2 (0.040), strict 2 (0.040), weight 4 (0.055). If Laplacian relaxation were restricted: zone 10 (0.160), strict 11 (0.172), weight 18 (0.242).

**Weight-only harm (H33 input):** 2 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=2730 4.8 (no centre-rule detection), t=7383 3.4; median 4.1.

**Saturation-limited:** R-SAT 0 of 48 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 48 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 48): kept: material edge at the boundary 25, fine NMS: no peak above lo 0, no coarse candidate 6, coarse hysteresis 15, coarse min length 0, fine min length 2. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### R-ADD (47 in this image)

- t=1794169586352 (i), |s4| 1.91, flags R-ADD
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.0 px; |s8|/|s2| 0.85, w 18.6 px, dark band; eq.3 step 2.06; best S 146 (angle 4.5 -> 0.4 deg); test max 2.14; raw edge near; geom none
  - R-ADD: a neutral additive term (best S 146 counts; angle 4.5 -> 0.4 deg) explains the off-ISD step that produced the material edge here.
  - ![1794169586352](taiwei_cui_084/R-ADD_1794169586352.png)
- t=1794169421379 (i), |s4| 1.53, flags R-ADD
  - split: removed by material subtraction; d_raw 0.1, d_mat 0.2 px; |s8|/|s2| 1.19, w 39.4 px, step; eq.3 step 1.65; best S 236 (angle 10.3 -> 1.8 deg); test max 1.90; raw edge near; geom none
  - R-ADD: a neutral additive term (best S 236 counts; angle 10.3 -> 1.8 deg) explains the off-ISD step that produced the material edge here.
  - ![1794169421379](taiwei_cui_084/R-ADD_1794169421379.png)
- t=1794169419778 (i), |s4| 1.51, flags R-ADD, R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.4, d_mat 0.0 px; |s8|/|s2| 0.83, w 15.2 px, step; eq.3 step 1.65; best S 350 (angle 10.3 -> 2.8 deg); test max 1.70; raw edge near; geom fold
  - R-ADD: a neutral additive term (best S 350 counts; angle 10.3 -> 2.8 deg) explains the off-ISD step that produced the material edge here. Also: R-COINC.
  - ![1794169419778](taiwei_cui_084/R-ADD_1794169419778.png)

### R-COINC (1 in this image)

- t=1794169744604 (b), |s4| 2.27, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.1, d_mat 0.0 px; |s8|/|s2| 0.80, w 18.1 px, step; eq.3 step 2.32; best S 0 (angle 5.5 -> 5.5 deg); test max 2.45; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794169744604](taiwei_cui_084/R-COINC_1794169744604.png)

### P-PATCH (16 in this image)

- t=1794169888051 (m), |s4| 1.14, flags P-PATCH, P-LATENT, P-LATENT-GEO
  - 11.0 px off (2a); D_pair 30.5 (gap 0.916), angle 72.2 deg, sigma_dark 0.014; fine/coarse D 29.8/2.0, support False; mat offset 13.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 29.8/0.0, coarse 0.3/2.0; dip 0.00/n/a px; valid 1.00/1.00; depth pct 39; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today.
  - ![1794169888051](taiwei_cui_084/P-PATCH_1794169888051.png)
- t=1794169508980 (m), |s4| 0.98, flags P-PATCH, P-LATENT, P-LATENT-LAP, LAP-FP?
  - -12.7 px off (2a); D_pair 11.6 (gap 0.349), angle 46.2 deg, sigma_dark 0.010; fine/coarse D 26.8/5.6, support True; mat offset 7.8; suppression stage kept: material edge at the boundary (fine piece 63 px); D_mu/D_tex fine 26.8/0.1, coarse 5.4/1.4; dip 1.18/3.5 px; valid 1.00/1.00; depth pct 58; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794169508980](taiwei_cui_084/P-PATCH_1794169508980.png)
- t=1794169944878 (m), |s4| 0.70, flags P-PATCH, P-LATENT, P-LATENT-LAP
  - 3.9 px off (2a); D_pair 10.6 (gap 0.319), angle 30.7 deg, sigma_dark 0.016; fine/coarse D 10.5/1.6, support False; mat offset 10.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 10.4/1.2, coarse 1.2/1.0; dip 0.18/2.5 px; valid 1.00/1.00; depth pct 74; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today.
  - ![1794169944878](taiwei_cui_084/P-PATCH_1794169944878.png)

### P-FAR (6 in this image)

- t=1794169722875 (m), |s4| 0.76, flags P-GATING, P-FAR, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 5.2 (gap 0.155), angle 10.3 deg, sigma_dark 0.036; fine/coarse D 7.4/2.8, support False; mat offset 18.9; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 7.4/0.0, coarse 2.7/0.5; dip 0.36/2.0 px; valid 1.00/1.00; depth pct 99; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 99). Latent: geometry covers it today. Also: P-GATING.
  - ![1794169722875](taiwei_cui_084/P-FAR_1794169722875.png)
- t=1794169737716 (m), |s4| 0.75, flags P-DARK, P-GATING, P-FAR, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 10.3 (gap 0.309), angle 53.8 deg, sigma_dark 0.076; fine/coarse D 17.3/2.4, support False; mat offset 11.4; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 17.3/0.0, coarse 2.4/0.6; dip 0.36/2.0 px; valid 1.00/1.00; depth pct 99; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 99). Latent: geometry covers it today. Also: P-DARK, P-GATING.
  - ![1794169737716](taiwei_cui_084/P-FAR_1794169737716.png)
- t=1794169726751 (m), |s4| 0.63, flags P-SCALE?, P-FAR, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 4.9 (gap 0.146), angle 11.3 deg, sigma_dark 0.029; fine/coarse D 3.7/1.5, support False; mat offset 5.8; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.6/0.3, coarse 1.3/0.8; dip 0.27/2.0 px; valid 1.00/1.00; depth pct 97; geom fold; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 97). Latent: geometry covers it today. Also: P-SCALE?.
  - ![1794169726751](taiwei_cui_084/P-FAR_1794169726751.png)

### P-SEAM (7 in this image)

- t=1794169902191 (m), |s4| 0.84, flags P-GATING, P-SEAM, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 14.0 (gap 0.420), angle 80.8 deg, sigma_dark 0.016; fine/coarse D 29.6/2.8, support False; mat offset 8.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 29.6/0.0, coarse 2.8/0.1; dip 0.50/4.5 px; valid 1.00/1.00; depth pct 42; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-SEAM: a 4.5 px dark groove (0.50 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today. Also: P-GATING.
  - ![1794169902191](taiwei_cui_084/P-SEAM_1794169902191.png)
- t=1794169868152 (m), |s4| 0.80, flags P-GATING, P-SEAM, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 12.4 (gap 0.372), angle 67.2 deg, sigma_dark 0.016; fine/coarse D 32.2/3.7, support False; mat offset 9.1; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 32.2/0.0, coarse 3.7/0.4; dip 0.50/4.5 px; valid 1.00/1.00; depth pct 37; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-SEAM: a 4.5 px dark groove (0.50 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today. Also: P-GATING.
  - ![1794169868152](taiwei_cui_084/P-SEAM_1794169868152.png)
- t=1794169909882 (m), |s4| 0.70, flags P-GATING, P-SEAM, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 11.5 (gap 0.344), angle 49.7 deg, sigma_dark 0.015; fine/coarse D 11.8/2.6, support False; mat offset 7.1; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 11.7/1.2, coarse 2.6/0.1; dip 0.61/5.5 px; valid 1.00/1.00; depth pct 56; geom laplacian; harm zone/strict/weight False/False/False
  - P-SEAM: a 5.5 px dark groove (0.61 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today. Also: P-GATING.
  - ![1794169909882](taiwei_cui_084/P-SEAM_1794169909882.png)

### P-DARK (1 in this image)

- t=1794169464527 (m), |s4| 1.06, flags P-DARK
  - at boundary; D_pair 4.1 (gap 0.124), angle 5.8 deg, sigma_dark 0.052; fine/coarse D 7.7/3.9, support True; mat offset 5.8; suppression stage fine min length (fine piece 6 px); D_mu/D_tex fine 7.7/0.0, coarse 3.6/1.4; dip 0.84/5.5 px; valid 1.00/1.00; depth pct 79; geom none; harm zone/strict/weight True/True/True
  - P-DARK: the darker side's log noise (0.052 >= 0.04) swamps the chroma test.
  - ![1794169464527](taiwei_cui_084/P-DARK_1794169464527.png)

### P-GATING (6 in this image)

- t=1794169687630 (m), |s4| 1.86, flags P-GATING, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 30.4 (gap 0.912), angle 46.9 deg, sigma_dark 0.013; fine/coarse D 13.9/2.7, support False; mat offset 11.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 13.9/0.0, coarse 2.7/0.4; dip -0.10/0.5 px; valid 1.00/1.00; depth pct 59; geom laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 13.9 >= 4 but no coarse support where it matters (coarse D 2.7; structure about 128.9 px). Latent: geometry covers it today.
  - ![1794169687630](taiwei_cui_084/P-GATING_1794169687630.png)
- t=1794169700989 (m), |s4| 0.99, flags P-GATING, P-LATENT, P-LATENT-GEO, P-LABEL?
  - 3.3 px off (2b); D_pair 69.4 (gap 2.082), angle 37.1 deg, sigma_dark 0.027; fine/coarse D 23.8/2.6, support False; mat offset 23.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 23.8/0.2, coarse 1.4/2.1; dip 0.50/3.0 px; valid 1.00/1.00; depth pct 65; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 23.8 >= 4 but no coarse support where it matters (coarse D 2.6; structure about 4.4 px). Latent: geometry covers it today. Possible label error (P-LABEL?, soft flag).
  - ![1794169700989](taiwei_cui_084/P-GATING_1794169700989.png)
- t=1794169911190 (m), |s4| 0.79, flags P-GATING, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 23.9 (gap 0.718), angle 30.9 deg, sigma_dark 0.024; fine/coarse D 15.8/2.0, support False; mat offset 7.1; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 15.8/0.8, coarse 2.0/0.3; dip 0.67/5.5 px; valid 1.00/1.00; depth pct 62; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 15.8 >= 4 but no coarse support where it matters (coarse D 2.0; structure about 12.3 px). Latent: geometry covers it today.
  - ![1794169911190](taiwei_cui_084/P-GATING_1794169911190.png)

### P-SCALE? (1 in this image)

- t=1794169457051 (m), |s4| 1.00, flags P-SCALE?
  - at boundary; D_pair 8.1 (gap 0.242), angle 77.9 deg, sigma_dark 0.012; fine/coarse D 2.1/1.5, support False; mat offset 17.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 1.4/1.5, coarse 1.5/0.1; dip 1.41/7.0 px; valid 1.00/1.00; depth pct 72; geom none; harm zone/strict/weight True/True/True
  - P-SCALE? (provisional): the patches show chroma (pair D 8.1 >= 4) but the detector's fine pass at the boundary is weak (fine D 2.1; D_mu 1.4, D_tex 1.5).
  - ![1794169457051](taiwei_cui_084/P-SCALE?_1794169457051.png)

### P-OFFSET (9 in this image)

- t=1794169693136 (m), |s4| 1.01, flags P-OFFSET, P-LATENT, P-LATENT-GEO
  - -2.9 px off (2b); D_pair 27.2 (gap 0.815), angle 40.6 deg, sigma_dark 0.017; fine/coarse D 32.0/23.4, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 219 px); D_mu/D_tex fine 32.0/0.0, coarse 23.4/0.2; dip 0.21/12.5 px; valid 1.00/1.00; depth pct 77; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today.
  - ![1794169693136](taiwei_cui_084/P-OFFSET_1794169693136.png)
- t=1794169517189 (m), |s4| 0.51, flags P-OFFSET, P-LATENT, P-LATENT-GEO
  - -3.1 px off (2b); D_pair 30.6 (gap 0.917), angle 41.1 deg, sigma_dark 0.019; fine/coarse D 31.2/12.5, support True; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 66 px); D_mu/D_tex fine 31.2/0.3, coarse 12.5/0.7; dip 0.19/1.5 px; valid 1.00/1.00; depth pct 55; geom fold; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 3.0 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today.
  - ![1794169517189](taiwei_cui_084/P-OFFSET_1794169517189.png)
- t=1794169570025 (m), |s4| 0.50, flags P-OFFSET, P-LATENT, P-LATENT-GEO
  - 3.5 px off (2b); D_pair 47.6 (gap 1.429), angle 68.3 deg, sigma_dark 0.015; fine/coarse D 50.1/32.3, support True; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 259 px); D_mu/D_tex fine 50.1/0.0, coarse 32.2/0.7; dip 0.57/5.5 px; valid 1.00/1.00; depth pct 0; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 3.0 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today.
  - ![1794169570025](taiwei_cui_084/P-OFFSET_1794169570025.png)

### P-PARALLEL (2 in this image)

- t=1794169558132 (m), |s4| 0.43, flags P-PARALLEL, P-LATENT, P-LATENT-GEO
  - -5.0 px off (2d); D_pair 41.1 (gap 1.234), angle 52.2 deg, sigma_dark 0.016; fine/coarse D 37.2/29.8, support True; mat offset 4.0; suppression stage kept: material edge at the boundary (fine piece 63 px); D_mu/D_tex fine 37.2/0.2, coarse 29.8/0.3; dip 0.19/2.0 px; valid 1.00/1.00; depth pct 41; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving detection lies 5.0 px off on a parallel (9 deg), shadow-like step (along-ISD -0.72, in-plane D 0.1 < 2): an adjacent illumination feature. Latent: geometry covers it today.
  - ![1794169558132](taiwei_cui_084/P-PARALLEL_1794169558132.png)
- t=1794169555225 (m), |s4| 0.27, flags P-PARALLEL, P-LATENT, P-LATENT-GEO
  - -8.8 px off (2d); D_pair 43.9 (gap 1.317), angle 68.3 deg, sigma_dark 0.011; fine/coarse D 46.1/30.8, support True; mat offset 5.4; suppression stage kept: material edge at the boundary (fine piece 71 px); D_mu/D_tex fine 46.1/0.1, coarse 30.8/0.2; dip 0.35/6.0 px; valid 1.00/1.00; depth pct 26; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving detection lies 8.8 px off on a parallel (12 deg), shadow-like step (along-ISD -0.54, in-plane D 0.0 < 2): an adjacent illumination feature. Latent: geometry covers it today.
  - ![1794169555225](taiwei_cui_084/P-PARALLEL_1794169555225.png)

## Unclassified / needs review (0)


## LABEL? candidates (1; soft flag)

- t=1794169700989 (P-GATING): rule: |dpar| 0.90 x the image's i-pair median, dark side 1.17 x shadow ref, bright side 1.48 x lit ref, chroma evidence present
## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

084 is the blue-wall siding scene: 101 i/b and 100 m pairs, 23% of v2.

**Recall:** 48 misses; weighted i+b recall 0.644 (0.525 unweighted). 0 unclassified.
- **R-ADD (47, 0.94 of the missed |s|):** all removed by material subtraction.
  - The material edge lies on the shadow edge (d_mat 0.0–0.2). Best S (median 409 counts) takes the angle to the ISD
    from 10–16° down to 0.3–2.8°.
  - A2(e) showed the chroma the material detector saw vanishes once S is removed (37 / 38 thin ones).
  - So 084's recall loss is one mechanism, the additive term, on the wall's shadow edges (F1 included).
- **Geometry:** it covers 39 of the 48, but mostly through the Laplacian channel (33, of which 13 are LAP-FP?); depth or
  fold covers only 6. If Laplacian relaxation were restricted, **42 of the 48 misses would be uncovered**.
- **R-COINC (1): 1794169744604** (b, |s4| 2.27), depth-covered.

**Precision:** 48 m confusions, 2 unclassified, 1 LABEL? (soft).
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 4 m pairs (|s|-weighted 0.039 / 0.039 / 0.055);
  - if Laplacian relaxation were restricted: 10 / 11 / 18 (0.158 / 0.170 / 0.238);
  - standalone: any-m 0.544, at the boundary 0.257.
- **Geometry does most of the work here:** 43 of 48 confusions are latent, and 33 of those are depth or fold. That is
  more robust than in 070 or 083.
- **P-PATCH (16, the largest class):** many detections inside the patches, on the siding ridges.
- **P-OFFSET (9), P-SEAM (7), P-GATING (6), P-FAR (6):** almost all latent. Only P-DARK 1794169464527 (a dark object
  in shadow, σ 0.052; fine min length, piece 6 px) is harmful now.
- **Material-edge suppression stage** (48 confusions with fine D ≥ lo): kept 25, coarse hysteresis 15, no coarse
  candidate 6, fine min length 2.

**Unclassified (2):**
- **1794169457051 (zone-harmful): patch chroma, detector blind.** A cluttered object with highlights.
  - Pair chroma is clear (D 8.1, angle 77.9°), but the detector's fine D at the boundary is only 2.1 (D_mu 1.4,
    D_tex 1.5), with no coarse candidate.
  - Same pattern as 083's 1794168502679 (pair D 5.5, fine D 2.2).
- **1794169555225: the neighbouring siding ridge.** The material edge is kept at the boundary, and the surviving step
  line is 8.8 px off, on the next ridge. Just beyond P-PARALLEL's 8 px window; the ridges are periodic.

**LABEL? (soft): 1794169700989** (P-GATING): the dark side is 1.17 × the shadow reference and the bright side 1.48 ×
the lit one, with a shadow-sized along-ISD step. Rule only.

## Proposed QUEUE.md edits (from 084)

1. **P-SCALE? class (patch chroma, detector blind)** after P-GATING.
   - Rule: near the boundary, valid, pair chroma D_pair ≥ hi, but the detector's fine D < hi at the boundary. The
     chroma difference exists at patch scale but not inside the detector's 4 px half-disks (an intermediate band,
     clutter, or the A / B patches beyond a transition).
   - Counts now: dev 5 (3 unclassified: 084's 1457051, 083's 1502679 and one in 090, not yet walked; the others are
     P-SEAM and P-FAR primaries), held-out 7 (5 unclassified).
   - It would absorb 8 unclassified cases across both sets.
2. No rule for 1794169555225 (periodic siding at 8.8 px). I checked a repeated-parallel-lines descriptor (≥ 3 raw-step
   crossings on the segment): it hits 38 dev confusions, mostly seams, so it doesn't separate. The case stays
   unclassified.

## Applied after the review (2026-11-11)

- 1794169457051: unclassified → **P-SCALE?** (provisional class: pair D 8.1, fine D 2.1). 084 now has 1 unclassified
  confusion (the siding ridge, 1794169555225; no rule, by decision).
