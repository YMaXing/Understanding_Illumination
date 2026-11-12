# Walkthrough: taiwei_cui_088 (dev v2; descriptive only)

44 i/b pairs, 78 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-COINC | 3 (1.00 / 1.00) | 0 (0) / 3 | 0 | 3 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 3 | 0 (0) / 3 | 0 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 5 (0.14 / 0.10) | 0 / 0 / 2 | 0 / 0 / 2 | 0 (0) / 3 | 5 |
| P-REMOTE | 2 (0.05 / 0.02) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 2 |
| P-FAR | 5 (0.14 / 0.16) | 0 / 0 / 0 | 5 / 5 / 5 | 5 (5) / 0 | 5 |
| P-SEAM | 13 (0.35 / 0.42) | 6 / 6 / 6 | 6 / 6 / 6 | 0 (0) / 7 | 13 |
| P-COLOURBLIND | 2 (0.05 / 0.09) | 2 / 2 / 2 | 2 / 2 / 2 | 0 (0) / 0 | 6 |
| P-DARK | 1 (0.03 / 0.03) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 2 |
| P-GATING | 2 (0.05 / 0.04) | 1 / 1 / 2 | 1 / 1 / 2 | 0 (0) / 0 | 11 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 3 (0.08 / 0.06) | 2 / 2 / 2 | 2 / 2 / 2 | 0 (0) / 1 | 13 |
| P-PARALLEL | 1 (0.03 / 0.02) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| unclassified / needs review | 3 (0.08 / 0.06) | 0 / 1 / 1 | 1 / 1 / 1 | 1 (1) / 2 | - |
| **all** | 37 | 11 / 12 / 15 | 17 / 17 / 20 | 6 (6) / 15 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.932 / 0.887 (unweighted / weighted, 44 pairs); any-m confusion 0.474 / 0.568 (78 pairs); harm zone 0.160, strict 0.173, weight-based 0.223 (weighted).

**Precision, 78 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 37 (0.568), at the boundary 23 (0.385), weight-based 34 (0.572). Harm now: zone 11 (0.160), strict 12 (0.173), weight 16 (0.223). If Laplacian relaxation were restricted: zone 17 (0.266), strict 17 (0.266), weight 22 (0.323).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 3/11 (0.27 / 0.19); strict 3/12 (0.25 / 0.17); weight 3/15 (0.20 / 0.14).

**Excluding the 0 P-FOLD-SHADING? and 1 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 36 (0.562), at the boundary 23 (0.390), weight-based 34 (0.580). Harm now: zone 11 (0.163), strict 12 (0.176), weight 16 (0.226). If Laplacian relaxation were restricted: zone 17 (0.270), strict 17 (0.270), weight 22 (0.328).

**Weight-only harm (H33 input):** 5 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=6599 3.0, t=9323 3.5 (no centre-rule detection), t=9766 2.2, t=1243 3.5, t=2232 0.4; median 3.0.

**Saturation-limited:** R-SAT 0 of 3 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 37 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 36): kept: material edge at the boundary 20, fine NMS: no peak above lo 0, no coarse candidate 10, coarse hysteresis 6, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 1 (1794170782232: no coarse candidate).

## Top failures per class (by |s(4)|; up to 3 each)

### R-COINC (3 in this image)

- t=1794170653718 (b), |s4| 2.47, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.5, d_mat 0.1 px; |s8|/|s2| 0.99, w 23.3 px, step; eq.3 step 2.79; best S 1247 (angle 8.8 -> 2.1 deg); test max 2.74; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794170653718](taiwei_cui_088/R-COINC_1794170653718.png)
- t=1794170639989 (b), |s4| 2.13, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.1, d_mat 0.4 px; |s8|/|s2| 0.99, w 26.1 px, step; eq.3 step 2.34; best S 1469 (angle 7.8 -> 4.2 deg); test max 2.35; raw edge near; geom depth, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, laplacian) relaxes it anyway.
  - ![1794170639989](taiwei_cui_088/R-COINC_1794170639989.png)
- t=1794170636249 (b), |s4| 2.03, flags R-COINC, R-LATENT-GEO
  - split: removed by material subtraction; d_raw 0.0, d_mat 0.9 px; |s8|/|s2| 0.92, w 26.0 px, step; eq.3 step 2.13; best S 0 (angle 12.1 -> 12.1 deg); test max 2.17; raw edge near; geom depth, fold, laplacian
  - R-COINC: depth, illumination and material change together; subtraction removed it but geometry (depth, fold, laplacian) relaxes it anyway.
  - ![1794170636249](taiwei_cui_088/R-COINC_1794170636249.png)

### P-PATCH (5 in this image)

- t=1794170669190 (m), |s4| 0.58, flags P-PATCH, P-LATENT, P-LATENT-GEO
  - -5.1 px off (2a); D_pair 8.3 (gap 0.249), angle 26.5 deg, sigma_dark 0.013; fine/coarse D 7.6/6.6, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 22 px); D_mu/D_tex fine 7.6/0.0, coarse 6.6/0.1; dip 0.42/2.0 px; valid 1.00/1.00; depth pct 65; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today.
  - ![1794170669190](taiwei_cui_088/P-PATCH_1794170669190.png)
- t=1794170670127 (m), |s4| 0.49, flags P-PATCH, P-LATENT, P-LATENT-GEO
  - -3.8 px off (2a); D_pair 11.2 (gap 0.335), angle 21.2 deg, sigma_dark 0.014; fine/coarse D 15.0/3.9, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 22 px); D_mu/D_tex fine 15.0/0.0, coarse 3.8/0.8; dip 0.23/1.5 px; valid 1.00/1.00; depth pct 55; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today.
  - ![1794170670127](taiwei_cui_088/P-PATCH_1794170670127.png)
- t=1794170779766 (m), |s4| 0.41, flags P-PATCH
  - 2.4 px off (2a); D_pair 9.2 (gap 0.277), angle 22.4 deg, sigma_dark 0.035; fine/coarse D 9.1/4.7, support True; mat offset 2.8; suppression stage kept: material edge at the boundary (fine piece 39 px); D_mu/D_tex fine 9.1/0.0, coarse 4.7/0.0; dip 0.09/3.5 px; valid 1.00/1.00; depth pct 70; geom none; harm zone/strict/weight False/False/True
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch).
  - ![1794170779766](taiwei_cui_088/P-PATCH_1794170779766.png)

### P-REMOTE (2 in this image)

- t=1794170417792 (m), |s4| 0.25, flags P-REMOTE
  - 27.4 px off (2d); D_pair 0.0 (gap 0.000), angle 2.5 deg, sigma_dark 0.022; fine/coarse D 3.7/2.4, support False; mat offset 6.7; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 3.7/0.0, coarse 2.4/0.0; dip 1.43/2.5 px; valid 1.00/1.00; depth pct 12; geom none; harm zone/strict/weight False/False/False
  - P-REMOTE: the nearest detection on the segment is 27.4 px from the material boundary; the long segment crosses another edge, and the boundary itself is not relaxed.
  - ![1794170417792](taiwei_cui_088/P-REMOTE_1794170417792.png)
- t=1794170406186 (m), |s4| 0.13, flags P-REMOTE
  - 36.4 px off (2c); D_pair 6.7 (gap 0.200), angle 23.2 deg, sigma_dark 0.015; fine/coarse D 6.4/3.3, support False; mat offset 15.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 6.4/0.0, coarse 3.3/0.0; dip 0.70/4.0 px; valid 1.00/1.00; depth pct 28; geom none; harm zone/strict/weight False/False/False
  - P-REMOTE: the nearest detection on the segment is 36.4 px from the material boundary; the long segment crosses another edge, and the boundary itself is not relaxed.
  - ![1794170406186](taiwei_cui_088/P-REMOTE_1794170406186.png)

### P-FAR (5 in this image)

- t=1794170372005 (m), |s4| 0.67, flags P-COLOURBLIND, P-COLOURBLIND-WEAK, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 3.9 (gap 0.117), angle 7.8 deg, sigma_dark 0.016; fine/coarse D 3.7/2.0, support False; mat offset 31.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.7/0.0, coarse 2.0/0.0; dip 0.05/3.5 px; valid 1.00/1.00; depth pct 95; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 95). Latent: geometry covers it today. Weak chroma evidence (lo <= pair chroma < hi; provisional sub-flag). The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-COLOURBLIND.
  - ![1794170372005](taiwei_cui_088/P-FAR_1794170372005.png)
- t=1794170370016 (m), |s4| 0.67, flags P-GATING, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 2.8 (gap 0.085), angle 6.7 deg, sigma_dark 0.016; fine/coarse D 4.5/1.8, support False; mat offset 30.8; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 4.5/0.0, coarse 1.8/0.0; dip 0.09/2.0 px; valid 1.00/1.00; depth pct 95; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 95). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-GATING.
  - ![1794170370016](taiwei_cui_088/P-FAR_1794170370016.png)
- t=1794170364702 (m), |s4| 0.65, flags P-COLOURBLIND, P-COLOURBLIND-WEAK, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 2.1 (gap 0.064), angle 6.1 deg, sigma_dark 0.017; fine/coarse D 3.4/1.8, support False; mat offset 32.8; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.4/0.0, coarse 1.8/0.0; dip 0.04/1.5 px; valid 1.00/1.00; depth pct 94; geom laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 94). Latent: geometry covers it today. Weak chroma evidence (lo <= pair chroma < hi; provisional sub-flag). The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-COLOURBLIND.
  - ![1794170364702](taiwei_cui_088/P-FAR_1794170364702.png)

### P-SEAM (13 in this image)

- t=1794170702764 (m), |s4| 1.62, flags P-OFFSET, P-SEAM, P-SEAM-TEX?, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 19.0 (gap 0.571), angle 18.8 deg, sigma_dark 0.023; fine/coarse D 13.1/11.7, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 40 px); D_mu/D_tex fine 13.1/0.0, coarse 11.7/0.8; dip 1.50/4.5 px; valid 1.00/1.00; depth pct 45; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-SEAM: a 4.5 px dark groove (1.50 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today. The flanks are textured (roughness 0.188 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-OFFSET.
  - ![1794170702764](taiwei_cui_088/P-SEAM_1794170702764.png)
- t=1794170652988 (m), |s4| 1.13, flags P-SEAM, P-LATENT, P-LATENT-GEO
  - -4.9 px off (2d); D_pair 15.3 (gap 0.458), angle 24.1 deg, sigma_dark 0.016; fine/coarse D 15.6/15.4, support True; mat offset 3.6; suppression stage kept: material edge at the boundary (fine piece 21 px); D_mu/D_tex fine 15.6/0.0, coarse 15.4/0.0; dip 2.10/4.0 px; valid 1.00/1.00; depth pct 47; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-SEAM: a 4.0 px dark groove (2.10 log deep) lies at the boundary and the step detector fires on its edge. Latent: geometry covers it today.
  - ![1794170652988](taiwei_cui_088/P-SEAM_1794170652988.png)
- t=1794170393499 (m), |s4| 0.81, flags P-GATING, P-OFFSET, P-SEAM, P-SEAM-TEX?
  - at boundary; D_pair 4.4 (gap 0.133), angle 33.8 deg, sigma_dark 0.011; fine/coarse D 4.9/1.9, support False; mat offset 3.6; suppression stage kept: material edge at the boundary (fine piece 11 px); D_mu/D_tex fine 4.9/0.5, coarse 1.9/0.1; dip 1.75/2.5 px; valid 1.00/1.00; depth pct 47; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 2.5 px dark groove (1.75 log deep) lies at the boundary and the step detector fires on its edge. The flanks are textured (roughness 0.177 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-GATING, P-OFFSET.
  - ![1794170393499](taiwei_cui_088/P-SEAM_1794170393499.png)

### P-COLOURBLIND (2 in this image)

- t=1794170321786 (m), |s4| 0.85, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.2 deg, sigma_dark 0.027; fine/coarse D 3.2/0.3, support False; mat offset 53.7; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.2/0.0, coarse 0.3/0.0; dip 0.07/0.5 px; valid 1.00/1.00; depth pct 85; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 3.2 < 4).
  - ![1794170321786](taiwei_cui_088/P-COLOURBLIND_1794170321786.png)
- t=1794170801134 (m), |s4| 0.83, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.3 deg, sigma_dark 0.023; fine/coarse D 1.3/0.2, support False; mat offset 29.1; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 1.3/0.0, coarse 0.2/0.0; dip 0.22/9.5 px; valid 1.00/1.00; depth pct 86; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 1.3 < 4).
  - ![1794170801134](taiwei_cui_088/P-COLOURBLIND_1794170801134.png)

### P-DARK (1 in this image)

- t=1794170696445 (m), |s4| 0.56, flags P-DARK, P-OFFSET, P-LATENT, P-LATENT-GEO
  - -3.5 px off (2b); D_pair 20.8 (gap 0.623), angle 35.2 deg, sigma_dark 0.041; fine/coarse D 10.0/19.4, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 46 px); D_mu/D_tex fine 10.0/0.0, coarse 19.4/0.0; dip 1.00/9.5 px; valid 1.00/1.00; depth pct 47; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.041 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Also: P-OFFSET.
  - ![1794170696445](taiwei_cui_088/P-DARK_1794170696445.png)

### P-GATING (2 in this image)

- t=1794170396599 (m), |s4| 0.54, flags P-GATING
  - -3.0 px off (2b); D_pair 5.7 (gap 0.172), angle 11.7 deg, sigma_dark 0.012; fine/coarse D 4.7/1.7, support False; mat offset 22.5; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 4.7/0.1, coarse 1.7/0.1; dip 0.67/3.0 px; valid 1.00/1.00; depth pct 52; geom none; harm zone/strict/weight False/False/True
  - P-GATING: fine D 4.7 >= 4 but no coarse support where it matters (coarse D 1.7; structure about 9.3 px).
  - ![1794170396599](taiwei_cui_088/P-GATING_1794170396599.png)
- t=1794170395145 (m), |s4| 0.32, flags P-GATING
  - at boundary; D_pair 3.7 (gap 0.111), angle 12.5 deg, sigma_dark 0.013; fine/coarse D 5.8/2.0, support False; mat offset 33.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.8/0.0, coarse 2.0/0.3; dip 1.33/2.0 px; valid 1.00/1.00; depth pct 43; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 5.8 >= 4 but no coarse support where it matters (coarse D 2.0; structure about 20.4 px).
  - ![1794170395145](taiwei_cui_088/P-GATING_1794170395145.png)

### P-OFFSET (3 in this image)

- t=1794170745310 (m), |s4| 0.43, flags P-OFFSET
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.7 deg, sigma_dark 0.037; fine/coarse D 4.0/3.5, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 29 px); D_mu/D_tex fine 4.0/0.0, coarse 3.5/0.0; dip 1.28/2.5 px; valid 1.00/1.00; depth pct 67; geom none; harm zone/strict/weight True/True/True
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius.
  - ![1794170745310](taiwei_cui_088/P-OFFSET_1794170745310.png)
- t=1794170656619 (m), |s4| 0.37, flags P-OFFSET, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 5.0 (gap 0.149), angle 13.7 deg, sigma_dark 0.013; fine/coarse D 12.9/6.3, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 29 px); D_mu/D_tex fine 12.9/0.0, coarse 6.3/0.3; dip 0.71/2.5 px; valid 1.00/1.00; depth pct 70; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius. Latent: geometry covers it today.
  - ![1794170656619](taiwei_cui_088/P-OFFSET_1794170656619.png)
- t=1794170761361 (m), |s4| 0.35, flags P-OFFSET
  - at boundary; D_pair 6.3 (gap 0.190), angle 16.8 deg, sigma_dark 0.029; fine/coarse D 7.2/3.8, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 11 px); D_mu/D_tex fine 7.2/0.0, coarse 3.8/0.0; dip -0.01/0.5 px; valid 1.00/1.00; depth pct 71; geom none; harm zone/strict/weight True/True/True
  - P-OFFSET: a material edge lies 2.2 px from the surviving step pixels, outside the 2 px subtraction radius.
  - ![1794170761361](taiwei_cui_088/P-OFFSET_1794170761361.png)

### P-PARALLEL (1 in this image)

- t=1794170625327 (m), |s4| 0.47, flags P-PARALLEL, P-LATENT, P-LATENT-GEO
  - -6.1 px off (2d); D_pair 22.1 (gap 0.664), angle 44.1 deg, sigma_dark 0.036; fine/coarse D 21.4/22.4, support True; mat offset 3.2; suppression stage kept: material edge at the boundary (fine piece 71 px); D_mu/D_tex fine 21.4/0.0, coarse 22.4/0.0; dip 0.12/1.0 px; valid 1.00/1.00; depth pct 56; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving detection lies 6.1 px off on a parallel (2 deg), shadow-like step (along-ISD -0.47, in-plane D 0.7 < 2): an adjacent illumination feature. Latent: geometry covers it today.
  - ![1794170625327](taiwei_cui_088/P-PARALLEL_1794170625327.png)

## Unclassified / needs review (3)

- t=1794170782232 (m, precision), |s4| 0.45, flags P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 7.6 (gap 0.227), angle 23.4 deg, sigma_dark 0.036; fine/coarse D 7.8/4.1, support True; mat offset 9.5; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 7.8/0.0, coarse 4.1/0.0; dip 0.08/6.0 px; valid 1.00/1.00; depth pct 70; geom laplacian; harm zone/strict/weight False/True/True
  - ![1794170782232](taiwei_cui_088/UNCL_1794170782232.png)
- t=1794170627126 (m, precision), |s4| 0.38, flags P-LATENT, P-LATENT-GEO
  - -9.3 px off (2d); D_pair 22.9 (gap 0.686), angle 29.3 deg, sigma_dark 0.038; fine/coarse D 24.8/27.2, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 94 px); D_mu/D_tex fine 24.8/0.0, coarse 27.2/0.0; dip 0.25/2.5 px; valid 1.00/1.00; depth pct 58; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - ![1794170627126](taiwei_cui_088/UNCL_1794170627126.png)
- t=1794170624313 (m, precision), |s4| 0.34, flags P-LATENT, P-LATENT-GEO
  - -6.6 px off (2c); D_pair 25.5 (gap 0.765), angle 53.6 deg, sigma_dark 0.036; fine/coarse D 19.2/21.0, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 71 px); D_mu/D_tex fine 19.2/0.0, coarse 21.0/0.0; dip 0.04/2.0 px; valid 1.00/1.00; depth pct 53; geom depth, fold, laplacian; harm zone/strict/weight False/False/False
  - ![1794170624313](taiwei_cui_088/UNCL_1794170624313.png)

## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 3 misses; i+b recall 0.932 unweighted / 0.887 weighted (44 pairs; the misses are heavy). 0 unclassified.
- **R-COINC (3):** all removed by subtraction on coincident edges, all covered by depth or fold, so they stay covered
  even if Laplacian relaxation were restricted.

**Precision:** 37 m confusions (of 78 m pairs); 5 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 11 / 12 / 16 m pairs (|s|-weighted 0.160 / 0.173 / 0.223);
  - if Laplacian relaxation were restricted: 17 / 17 / 22 (0.266 / 0.266 / 0.323);
  - standalone: any-m 0.568, at the boundary 0.385.
- **P-SEAM (13, the largest class; 6 harmful):**
  - The 6 harmful seams have no geometric cover (dips 0.34–1.75 log, 2.5–5 px).
  - The other 7 are covered by depth or fold, so they are latent and robust.
  - 2 carry P-SEAM-TEX? (1794170393499, harmful; 1794170702764, latent).
- **P-FAR (5): all Laplacian-only covers flagged LAP-FP?.** None is harmful now, but all 5 become harmful if Laplacian
  relaxation were restricted. This is the image's whole Laplacian sensitivity.
- **P-OFFSET (3; 2 harmful), P-COLOURBLIND (2; both harmful), P-GATING (2; 1 harmful), P-PATCH (5; weight-harmful 2),
  P-DARK (1), P-PARALLEL (1).**
- **Material-edge suppression** (36 with fine D ≥ lo): kept 20, no coarse candidate 10, coarse hysteresis 6.

**Unclassified (5):**
- **1794170417792 and 1794170406186: remote detections.** The nearest detection on the segment is 27.4 / 36.4 px from
  the located material boundary.
  - These long m segments cross some other edge far from the boundary; the boundary itself is not relaxed.
  - Harmless under every rule. An annotation-geometry artifact, like P-PATCH.
- **1794170627126 and 1794170624313:** material edge kept at the boundary, surviving step 9.3 / 6.6 px off. Parallel-like,
  but beyond P-PARALLEL's 8 px, or 2c (shading band) and not parallel. Both depth + fold + Laplacian latent.
- **1794170782232 (strict- and weight-harmful): evidence at both scales, edge elsewhere.**
  - Fine D 7.8 and coarse D 4.1 at the boundary, coarse support, pair D 7.6. The nearest material edge is 9.5 px
    from the step pixels.
  - The fine NMS candidates near the zone fall outside support, so the stage reads "no coarse candidate".
  - Like 083's brick case, the material edge exists nearby but not on this boundary.
  - Laplacian-only cover (LAP-FP?).

## Proposed QUEUE.md edits (from 088)

1. **P-REMOTE context class** (annotation geometry), after P-PATCH.
   - Rule: the nearest detection on the segment is > 12 px from the located boundary (beyond the soft map's reach and
     P-PARALLEL's 8 px window), and not inside a patch.
   - The material boundary is not relaxed; the long m segment crosses another edge.
   - **Threshold choice:** a first count at > 8 px lumped in three 8.8–9.3 px cases (084's siding ridge, which you
     decided to leave without a rule; 088's 1794170627126; one in 090). Dev distances above 8 px are 8.8, 9.3, 9.3,
     27.4 and 36.4, so 12 px separates the truly remote ones.
   - Counts at > 12 px: dev 2 (088's 1794170417792 and 1794170406186, both currently unclassified), held-out 6 (4
     unclassified, 2 P-FAR). None is harmful under any rule.
   - Held-out has 6 more cases between 8 and 12 px (8.0–10.8). They stay where they are.
2. No rule yet for 1794170782232 (evidence at both scales, edge displaced). It stays unclassified with 083's brick
   case as a reference.

## Applied after the review (2026-11-11)

- **P-REMOTE** (context class after P-PATCH, nearest detection > 12 px from the boundary): 1794170417792 (27.4 px) and
  1794170406186 (36.4 px) move from unclassified to P-REMOTE. On held-out, 6 move (4 from unclassified, 2 from P-FAR).
- **Why the two parallel-like detections are not P-PARALLEL.** Both have the material edge at the boundary
  (mat_at_edge) and valid pixels; each fails a different condition:
  - 1794170627126 fails **distance**: the surviving step line is 9.3 px off, beyond the 4–8 px window. Its orientation
    passes (8.2° from the material contour, limit 20°).
  - 1794170624313 fails **orientation**: 6.6 px off is inside the window, but its contour is 34.0° from the material
    contour. It is category 2c (a shading band whose principal axis follows the boundary on a larger scale, while the
    local orientation at the crossing differs).
- **P-SEAM-TEX?:** 2 of 088's 13 P-SEAM cases carry it: 1794170393499 (harmful) and 1794170702764 (latent).
- **Suppression table:** 1794170782232 and 083's 1794168685850 are grouped as "material evidence at the boundary, edge
  lost or displaced" (stages: no coarse candidate / fine min length).
- 088 now has 3 unclassified confusions: the two parallel-like ones above and 1794170782232.
