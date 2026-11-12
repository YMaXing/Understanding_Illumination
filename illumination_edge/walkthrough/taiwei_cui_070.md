# Walkthrough: taiwei_cui_070 (dev v2; descriptive only)

18 i/b pairs, 21 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 3 (1.00 / 1.00) | 2 (1) / 0 | 3 | 3 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 2 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 3 | 2 (1) / 0 | 3 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 3 (0.33 / 0.38) | 0 / 0 / 0 | 0 / 0 / 2 | 1 (0) / 2 | 3 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 2 (0.22 / 0.35) | 0 / 1 / 1 | 1 / 1 / 1 | 1 (1) / 1 | 5 |
| P-SEAM | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 2 |
| P-COLOURBLIND | 2 (0.22 / 0.12) | 1 / 1 / 1 | 1 / 1 / 2 | 1 (1) / 0 | 3 |
| P-DARK | 1 (0.11 / 0.07) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| P-GATING | 1 (0.11 / 0.09) | 0 / 0 / 0 | 1 / 1 / 1 | 1 (0) / 0 | 2 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-PARALLEL | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 9 | 1 / 2 / 2 | 3 / 3 / 6 | 4 (2) / 4 | |
| flag P-LABEL? (soft) | | | | | 1 |

Image totals: i+b recall 0.833 / 0.884 (unweighted / weighted, 18 pairs); any-m confusion 0.429 / 0.642 (21 pairs); harm zone 0.037, strict 0.101, weight-based 0.101 (weighted).

**Precision, 21 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 9 (0.642), at the boundary 4 (0.200), weight-based 9 (0.628). Harm now: zone 1 (0.037), strict 2 (0.101), weight 2 (0.101). If Laplacian relaxation were restricted: zone 3 (0.157), strict 3 (0.157), weight 7 (0.427).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 0/1 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 0/2 (0.00 / 0.00).

**Excluding the 2 P-FOLD-SHADING? and 0 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 9 (0.648), at the boundary 4 (0.202), weight-based 9 (0.634). Harm now: zone 1 (0.037), strict 2 (0.102), weight 2 (0.102). If Laplacian relaxation were restricted: zone 3 (0.158), strict 3 (0.158), weight 7 (0.431).

**Weight-only harm (H33 input):** 1 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=4072 0.1; median 0.1.

**Saturation-limited:** R-SAT 0 of 3 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 9 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 7): kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 2, coarse hysteresis 3, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Counts (with the owner's pending label verdicts applied)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 3 (1.00 / 1.00) | 2 (1) / 0 | 3 | 3 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 2 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 3 | 2 (1) / 0 | 3 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 3 (0.38 / 0.50) | 0 / 0 / 0 | 0 / 0 / 2 | 1 (0) / 2 | 3 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 1 (0.12 / 0.13) | 0 / 1 / 1 | 1 / 1 / 1 | 1 (1) / 0 | 4 |
| P-SEAM | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-COLOURBLIND | 2 (0.25 / 0.16) | 1 / 1 / 1 | 1 / 1 / 2 | 1 (1) / 0 | 3 |
| P-DARK | 1 (0.12 / 0.09) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| P-GATING | 1 (0.12 / 0.12) | 0 / 0 / 0 | 1 / 1 / 1 | 1 (0) / 0 | 1 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-PARALLEL | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 8 | 1 / 2 / 2 | 3 / 3 / 6 | 4 (2) / 3 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.842 / 0.893 (unweighted / weighted, 19 pairs); any-m confusion 0.400 / 0.574 (20 pairs); harm zone 0.044, strict 0.121, weight-based 0.121 (weighted).

**Precision, 20 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 8 (0.574), at the boundary 4 (0.238), weight-based 8 (0.558). Harm now: zone 1 (0.044), strict 2 (0.121), weight 2 (0.121). If Laplacian relaxation were restricted: zone 3 (0.187), strict 3 (0.187), weight 7 (0.507).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 0/1 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 0/2 (0.00 / 0.00).

**Excluding the 2 P-FOLD-SHADING? and 0 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 8 (0.581), at the boundary 4 (0.241), weight-based 8 (0.564). Harm now: zone 1 (0.045), strict 2 (0.122), weight 2 (0.122). If Laplacian relaxation were restricted: zone 3 (0.189), strict 3 (0.189), weight 7 (0.513).

**Weight-only harm (H33 input):** 1 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=4072 0.1; median 0.1.

**Saturation-limited:** R-SAT 0 of 3 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 8 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 6): kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 2, coarse hysteresis 2, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

Relabelled pairs: t=1794165897383 m -> b (crosses a very thin shadow under the car on a material boundary (owner, 2026-11-11)): recall hit

## Top failures per class (by |s(4)|; up to 3 each)

### R-THIN (3 in this image)

- t=1794176887209 (i), |s4| 1.07, flags R-THIN, R-FAREDGE
  - split: fired nearby, gap or offset (1-3 px); d_raw 1.6, d_mat 161.8 px; |s8|/|s2| 0.23, w 5.9 px, dark band; eq.3 step 1.94; best S 0 (angle 0.8 -> 0.8 deg); test max 0.76; raw edge far; geom none
  - R-THIN: a dark band about 5.9 px wide (|s(8)|/|s(2)| = 0.23) is narrower than the step test's 12 px reach, so its far sample lands back on the surround. The raw step fired on the band's far edge.
  - ![1794176887209](taiwei_cui_070/R-THIN_1794176887209.png)
- t=1794179119792 (b), |s4| 1.03, flags R-THIN, R-OFFSET, R-LATENT-LAP
  - split: fired nearby, gap or offset (1-3 px); d_raw 1.7, d_mat 73.0 px; |s8|/|s2| 0.12, w 4.9 px, dark band; eq.3 step 2.72; best S 461 (angle 3.8 -> 3.5 deg); test max 0.74; raw edge neither; geom laplacian
  - R-THIN: a dark band about 4.9 px wide (|s(8)|/|s(2)| = 0.12) is narrower than the step test's 12 px reach, so its far sample lands back on the surround. Also: R-OFFSET.
  - ![1794179119792](taiwei_cui_070/R-THIN_1794179119792.png)
- t=1794179092305 (i), |s4| 0.87, flags R-THIN, R-OFFSET, R-LATENT-LAP, LAP-FP?
  - split: fired nearby, gap or offset (1-3 px); d_raw 1.4, d_mat 54.1 px; |s8|/|s2| 0.37, w 6.4 px, dark band; eq.3 step 1.43; best S 0 (angle 2.4 -> 2.4 deg); test max 1.08; raw edge neither (parallel run); geom laplacian
  - R-THIN: a dark band about 6.4 px wide (|s(8)|/|s(2)| = 0.37) is narrower than the step test's 12 px reach, so its far sample lands back on the surround. The cover is Laplacian-only on smooth depth (LAP-FP?). Also: R-OFFSET.
  - ![1794179092305](taiwei_cui_070/R-THIN_1794179092305.png)

### P-PATCH (3 in this image)

- t=1794165901805 (m), |s4| 1.64, flags P-SEAM, P-SEAM-TEX?, P-PATCH, P-FAR, P-LATENT, P-LATENT-LAP
  - -3.1 px off (2a); D_pair 16.1 (gap 0.484), angle 22.0 deg, sigma_dark 0.029; fine/coarse D 16.4/2.0, support False; mat offset 20.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 16.4/0.0, coarse 0.0/2.0; dip 1.13/2.5 px; valid 1.00/1.00; depth pct 100; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. The flanks are textured (roughness 0.146 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-SEAM, P-FAR.
  - ![1794165901805](taiwei_cui_070/P-PATCH_1794165901805.png)
- t=1794165888815 (m), |s4| 1.09, flags P-PATCH, P-FAR, P-LATENT, P-LATENT-GEO
  - -5.6 px off (2a); D_pair 24.0 (gap 0.721), angle 20.8 deg, sigma_dark 0.029; fine/coarse D 26.6/7.0, support True; mat offset 3.6; suppression stage kept: material edge at the boundary (fine piece 48 px); D_mu/D_tex fine 26.6/0.0, coarse 7.0/0.2; dip 0.29/4.0 px; valid 1.00/1.00; depth pct 99; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. Also: P-FAR.
  - ![1794165888815](taiwei_cui_070/P-PATCH_1794165888815.png)
- t=1794165890548 (m), |s4| 0.65, flags P-PATCH, P-FAR, P-LATENT, P-LATENT-GEO
  - -10.5 px off (2a); D_pair 31.6 (gap 0.949), angle 44.5 deg, sigma_dark 0.022; fine/coarse D 24.9/6.6, support True; mat offset 8.5; suppression stage kept: material edge at the boundary (fine piece 24 px); D_mu/D_tex fine 24.9/0.0, coarse 6.5/0.6; dip 0.32/5.5 px; valid 1.00/1.00; depth pct 99; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. Also: P-FAR.
  - ![1794165890548](taiwei_cui_070/P-PATCH_1794165890548.png)

### P-FAR (2 in this image)

- t=1794165897383 (m), |s4| 2.20, flags P-GATING, P-SEAM, P-FAR, P-LATENT, P-LATENT-GEO, P-LABEL?
  - 2.5 px off (2b); D_pair 20.6 (gap 0.619), angle 11.9 deg, sigma_dark 0.033; fine/coarse D 23.5/2.4, support False; mat offset 21.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 23.5/0.0, coarse 1.2/2.1; dip 0.74/2.0 px; valid 1.00/1.00; depth pct 100; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 100). Owner's label verdict: b (crosses a very thin shadow under the car on a material boundary (owner, 2026-11-11)); v2 not edited. Latent: geometry covers it today. Possible label error (P-LABEL?, soft flag). Also: P-GATING, P-SEAM.
  - ![1794165897383](taiwei_cui_070/P-FAR_1794165897383.png)
- t=1794165904072 (m), |s4| 0.89, flags P-COLOURBLIND, P-OFFSET, P-FAR, P-LATENT, P-LATENT-LAP, LAP-FP?
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.6 deg, sigma_dark 0.038; fine/coarse D 1.8/7.3, support True; mat offset 5.0; suppression stage fine min length (fine piece 8 px); D_mu/D_tex fine 1.8/0.0, coarse 7.3/0.1; dip 0.00/0.5 px; valid 1.00/1.00; depth pct 100; geom laplacian; harm zone/strict/weight False/True/True
  - P-FAR: far field (depth percentile 100). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?). Also: P-COLOURBLIND, P-OFFSET.
  - ![1794165904072](taiwei_cui_070/P-FAR_1794165904072.png)

### P-COLOURBLIND (2 in this image)

- t=1794165859549 (m), |s4| 0.55, flags P-COLOURBLIND, P-LATENT, P-LATENT-LAP, LAP-FP?
  - -2.5 px off (2b); D_pair 1.7 (gap 0.052), angle 6.7 deg, sigma_dark 0.024; fine/coarse D 2.1/3.9, support False; mat offset 12.2; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.1/0.0, coarse 3.9/0.0; dip -0.00/0.5 px; valid 1.00/1.00; depth pct 66; geom laplacian; harm zone/strict/weight False/False/False
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.052, pair D 1.7; detector fine D 2.1 < 4). Geometry: Laplacian-only w < 0.5, a geometric false positive on a smooth depth ramp (no depth or fold edge; normals constant). Latent: geometry covers it today. The cover is Laplacian-only on smooth depth (LAP-FP?).
  - ![1794165859549](taiwei_cui_070/P-COLOURBLIND_1794165859549.png)
- t=1794165862685 (m), |s4| 0.51, flags P-COLOURBLIND
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.2 deg, sigma_dark 0.021; fine/coarse D 1.7/0.7, support False; mat offset 50.3; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 1.7/0.0, coarse 0.7/0.0; dip 0.09/7.5 px; valid 1.00/1.00; depth pct 81; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 1.7 < 4).
  - ![1794165862685](taiwei_cui_070/P-COLOURBLIND_1794165862685.png)

### P-DARK (1 in this image)

- t=1794165809557 (m), |s4| 0.60, flags P-DARK, P-LATENT, P-LATENT-GEO
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.3 deg, sigma_dark 0.072; fine/coarse D 3.2/0.4, support False; mat offset 19.9; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.2/0.0, coarse 0.4/0.0; dip 0.08/7.0 px; valid 1.00/1.00; depth pct 18; geom depth, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.072 >= 0.04) swamps the chroma test. Latent: geometry covers it today.
  - ![1794165809557](taiwei_cui_070/P-DARK_1794165809557.png)

### P-GATING (1 in this image)

- t=1794171506648 (m), |s4| 0.77, flags P-GATING, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 3.7 (gap 0.111), angle 8.0 deg, sigma_dark 0.031; fine/coarse D 7.0/2.5, support False; mat offset 43.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 7.0/0.0, coarse 2.5/0.0; dip -0.03/0.5 px; valid 1.00/1.00; depth pct 86; geom laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 7.0 >= 4 but no coarse support where it matters (coarse D 2.5; structure about 13.7 px). Latent: geometry covers it today.
  - ![1794171506648](taiwei_cui_070/P-GATING_1794171506648.png)

## Unclassified / needs review (0)


## LABEL? candidates (1; soft flag)

- t=1794165897383 (P-FAR): owner verdict b: crosses a very thin shadow under the car on a material boundary (owner, 2026-11-11)
## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** all 3 misses are R-THIN dark bands 4.9–6.4 px wide (|s(8)|/|s(2)| 0.12–0.37), so the step test's d = 12 px
reach is wider than the band.
- **Raw-step position (queue edit 2, applied retroactively):**
  - 7209 (F2): the raw step fired on the band's far edge (crossing 17.2, far edge 17.25), so it is now **R-FAREDGE**,
    not R-OFFSET.
  - 9119 (b): the only crossing is at −2.2, off the band (near edge 3.5, far edge 11.5), so R-OFFSET stays.
  - 2305: no crossing of the extended line; the raw step runs parallel 1.4 px away, so R-OFFSET stays.
  - Your notes tag all three "THIN, OFFSET"; the tool now says "far edge detected" for 7209.
- **Geometry:** two of the three are covered by the Laplacian channel only (R-LATENT-LAP), and 7209 is not covered.
  2305's cover is a likely false positive (LAP-FP?: no depth edge, normal change 3.1°). If Laplacian relaxation were
  restricted, all 3 misses would be uncovered.

**Precision:** 9 m confusions; none is unclassified.
- **Harm now:** only 1 by the zone rule (F3, P-COLOURBLIND) and 2 by the strict and weight rules (adding F8, P-FAR).
- **8 of 9 are latent** (geometry covers them).
- **4 of the 8 latent covers are Laplacian-only (queue edit 1, applied retroactively):**
  - LAP-FP? on F4 (normal change 0.8°, no depth edge; confirmed by you) and F8 (8.1°, no depth edge).
  - Not flagged: F9 (normals change 81° across it, far field) and t=1794171506648 (depth edge within 3 net px, 58°).
    Their Laplacian covers look geometric.
- **The rest:** F5 and F6 are depth + Laplacian; F7 and F10 are fold + Laplacian.
- **Why so many latent:** 070's geometry mask covers 19.1% of the image, almost all from the Laplacian channel (19.0%;
  depth 1.9%, fold 2.6%). So on 070, "latent" mostly means "relaxed by the Laplacian channel". If that channel is
  restricted, harm rises from zone 1 / strict 2 / weight 2 m pairs (|s|-weighted 0.037 / 0.101 / 0.101) to 3 / 3 / 7
  (0.157 / 0.157 / 0.427). Standalone (no geometric cover): any-m confusion 0.642, at the boundary 0.200.
- **P-FAR (2):**
  - F8 is at the boundary, colour-blind (2.6°) and harmful under the strict and weight rules, so far field does not mean
    harmless.
  - F10 is your b verdict. As b it is a recall hit: weighted recall 0.884 → 0.893, any-m confusion 0.642 → 0.574.
- **P-PATCH (3: F6, F7, F9):** all at the 99th–100th depth percentile, all latent. Excluding detections inside the
  patches clears all three.
- **P-GATING t=1794171506648:** a 13.7 px structure, fine D 7.0, no coarse support (coarse 2.5), angle 8.0°;
  Laplacian-only latent.

**LABEL? (soft flag):** only F10 (your verdict b). The rule flags nothing else in 070.

**Unclassified:** none.

## Proposed QUEUE.md edits (from 070; both approved 2026-11-11 and applied)

1. **Split P-LATENT by geometric channel, and add a Laplacian-only false-positive check.**
   - Flag P-LATENT-LAP when the cover is Laplacian-only.
   - Also flag LAP-FP? when, in addition, the depth profile across the boundary is smooth (no `depth_edge_mask` within
     3 net px) and the normals are constant.
   - Report harm "if Laplacian relaxation were restricted" beside harm now.
   - Cases: F4 (confirmed), F8, F9, t=1794171506648.
2. **Thin-band misses: record which band edge the raw step fired on** (near edge, far edge, or neither, from the dip
   or band geometry), so R-OFFSET on a thin band separates "far edge detected" from a genuine offset.
   - Cases: 7209 (far edge), 9119 (neither), 2305 (parallel run).
