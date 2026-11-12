# Walkthrough: taiwei_cui_090 (dev v2; descriptive only)

75 i/b pairs, 51 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 0 | 0 (0) / 0 | 0 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 1 (0.11 / 0.21) | 0 / 0 / 0 | 0 / 0 / 0 | 1 (0) / 0 | 1 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 2 (0.22 / 0.32) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 1 | 2 |
| P-SEAM | 1 (0.11 / 0.11) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 3 |
| P-COLOURBLIND | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-DARK | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-GATING | 3 (0.33 / 0.18) | 2 / 2 / 2 | 3 / 3 / 3 | 1 (0) / 0 | 4 |
| P-SCALE? | 1 (0.11 / 0.08) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 1 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 2 |
| P-PARALLEL | 1 (0.11 / 0.10) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 9 | 5 / 5 / 5 | 6 / 6 / 6 | 2 (0) / 2 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 1.000 / 1.000 (unweighted / weighted, 75 pairs); any-m confusion 0.176 / 0.261 (51 pairs); harm zone 0.155, strict 0.155, weight-based 0.216 (weighted).

**Precision, 51 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 9 (0.261), at the boundary 6 (0.163), weight-based 14 (0.358). Harm now: zone 5 (0.155), strict 5 (0.155), weight 8 (0.216). If Laplacian relaxation were restricted: zone 6 (0.163), strict 6 (0.163), weight 11 (0.291).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 0/5 (0.00 / 0.00); strict 0/5 (0.00 / 0.00); weight 0/5 (0.00 / 0.00).

**Excluding the 2 P-FOLD-SHADING? and 1 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 8 (0.250), at the boundary 6 (0.174), weight-based 13 (0.354). Harm now: zone 5 (0.165), strict 5 (0.165), weight 8 (0.231). If Laplacian relaxation were restricted: zone 6 (0.174), strict 6 (0.174), weight 11 (0.310).

**Weight-only harm (H33 input):** 3 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=9054 4.0 (no centre-rule detection), t=3391 4.3 (no centre-rule detection), t=9332 2.7 (no centre-rule detection); median 4.0.

**Saturation-limited:** R-SAT 0 of 0 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 9 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 9): kept: material edge at the boundary 4, fine NMS: no peak above lo 0, no coarse candidate 0, coarse hysteresis 5, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### P-PATCH (1 in this image)

- t=1794171231516 (m), |s4| 1.39, flags P-SEAM, P-PATCH, P-LATENT, P-LATENT-LAP
  - 5.9 px off (2a); D_pair 26.3 (gap 0.788), angle 21.8 deg, sigma_dark 0.020; fine/coarse D 16.3/10.4, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 46 px); D_mu/D_tex fine 16.3/0.6, coarse 10.4/0.8; dip 1.11/5.5 px; valid 1.00/1.00; depth pct 84; geom laplacian; harm zone/strict/weight False/False/False
  - P-PATCH: the detections lie only inside a patch (texture or clutter under the patch). Latent: geometry covers it today. Also: P-SEAM.
  - ![1794171231516](taiwei_cui_090/P-PATCH_1794171231516.png)

### P-FAR (2 in this image)

- t=1794171259209 (m), |s4| 1.67, flags P-GATING, P-SEAM, P-SEAM-TEX?, P-FAR
  - at boundary; D_pair 9.3 (gap 0.280), angle 8.0 deg, sigma_dark 0.033; fine/coarse D 13.0/2.0, support False; mat offset 11.3; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 13.0/0.0, coarse 2.0/0.3; dip 0.78/3.0 px; valid 1.00/1.00; depth pct 91; geom none; harm zone/strict/weight True/True/True
  - P-FAR: far field (depth percentile 91). The flanks are textured (roughness 0.171 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-GATING, P-SEAM.
  - ![1794171259209](taiwei_cui_090/P-FAR_1794171259209.png)
- t=1794171271797 (m), |s4| 0.38, flags P-OFFSET, P-FAR, P-LATENT, P-LATENT-GEO
  - -3.5 px off (2b); D_pair 15.2 (gap 0.456), angle 24.3 deg, sigma_dark 0.015; fine/coarse D 11.3/4.1, support True; mat offset 3.0; suppression stage kept: material edge at the boundary (fine piece 35 px); D_mu/D_tex fine 11.3/0.7, coarse 4.0/0.4; dip 0.13/1.0 px; valid 1.00/1.00; depth pct 90; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-FAR: far field (depth percentile 90). Latent: geometry covers it today. Also: P-OFFSET.
  - ![1794171271797](taiwei_cui_090/P-FAR_1794171271797.png)

### P-SEAM (1 in this image)

- t=1794171227952 (m), |s4| 0.74, flags P-OFFSET, P-SEAM
  - at boundary; D_pair 14.0 (gap 0.420), angle 21.8 deg, sigma_dark 0.013; fine/coarse D 10.4/3.6, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 33 px); D_mu/D_tex fine 10.4/0.1, coarse 3.6/0.4; dip 0.97/2.5 px; valid 1.00/1.00; depth pct 70; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 2.5 px dark groove (0.97 log deep) lies at the boundary and the step detector fires on its edge. Also: P-OFFSET.
  - ![1794171227952](taiwei_cui_090/P-SEAM_1794171227952.png)

### P-GATING (3 in this image)

- t=1794170831778 (m), |s4| 0.57, flags P-GATING
  - at boundary; D_pair 4.5 (gap 0.135), angle 9.8 deg, sigma_dark 0.036; fine/coarse D 4.9/2.9, support False; mat offset 40.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 4.9/0.0, coarse 2.9/0.0; dip 0.06/1.0 px; valid 1.00/1.00; depth pct 19; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 4.9 >= 4 but no coarse support where it matters (coarse D 2.9; structure about 8.8 px).
  - ![1794170831778](taiwei_cui_090/P-GATING_1794170831778.png)
- t=1794171246797 (m), |s4| 0.37, flags P-GATING
  - at boundary; D_pair 8.8 (gap 0.265), angle 22.9 deg, sigma_dark 0.009; fine/coarse D 7.3/3.3, support False; mat offset 38.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 7.3/0.0, coarse 3.3/0.4; dip 0.40/7.0 px; valid 1.00/1.00; depth pct 81; geom none; harm zone/strict/weight True/True/True
  - P-GATING: fine D 7.3 >= 4 but no coarse support where it matters (coarse D 3.3; structure about 14.4 px).
  - ![1794171246797](taiwei_cui_090/P-GATING_1794171246797.png)
- t=1794170955025 (m), |s4| 0.21, flags P-GATING, P-LATENT, P-LATENT-LAP
  - at boundary; D_pair 8.2 (gap 0.247), angle 16.1 deg, sigma_dark 0.010; fine/coarse D 6.1/3.0, support False; mat offset 8.6; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 6.1/0.0, coarse 3.0/0.5; dip 0.25/7.0 px; valid 1.00/1.00; depth pct 39; geom laplacian; harm zone/strict/weight False/False/False
  - P-GATING: fine D 6.1 >= 4 but no coarse support where it matters (coarse D 3.0; structure about 134.0 px). Latent: geometry covers it today.
  - ![1794170955025](taiwei_cui_090/P-GATING_1794170955025.png)

### P-SCALE? (1 in this image)

- t=1794171244017 (m), |s4| 0.49, flags P-SCALE?
  - at boundary; D_pair 14.7 (gap 0.441), angle 22.8 deg, sigma_dark 0.011; fine/coarse D 3.6/3.5, support False; mat offset 101.0; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 3.5/0.6, coarse 3.4/0.4; dip 0.45/1.5 px; valid 1.00/1.00; depth pct 78; geom none; harm zone/strict/weight True/True/True
  - P-SCALE? (provisional): the patches show chroma (pair D 14.7 >= 4) but the detector's fine pass at the boundary is weak (fine D 3.6; D_mu 3.5, D_tex 0.6).
  - ![1794171244017](taiwei_cui_090/P-SCALE?_1794171244017.png)

### P-PARALLEL (1 in this image)

- t=1794171268035 (m), |s4| 0.67, flags P-PARALLEL, P-LATENT, P-LATENT-GEO
  - 9.3 px off (2d); D_pair 18.9 (gap 0.567), angle 21.2 deg, sigma_dark 0.017; fine/coarse D 15.2/2.9, support True; mat offset 5.4; suppression stage kept: material edge at the boundary (fine piece 23 px); D_mu/D_tex fine 15.2/0.0, coarse 2.9/0.1; dip 0.31/1.5 px; valid 1.00/1.00; depth pct 90; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-PARALLEL: a material edge sits at the boundary and the surviving detection lies 9.3 px off on a parallel (6 deg), shadow-like step (along-ISD -0.90, in-plane D 1.7 < 2): an adjacent illumination feature. Latent: geometry covers it today.
  - ![1794171268035](taiwei_cui_090/P-PARALLEL_1794171268035.png)

## Unclassified / needs review (0)


## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 0 misses; i+b recall 1.000 (75 pairs).

**Precision:** 9 m confusions (of 51 m pairs); 1 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 5 / 5 / 8 m pairs (|s|-weighted 0.155 / 0.155 / 0.216);
  - if Laplacian relaxation were restricted: 6 / 6 / 11 (0.163 / 0.163 / 0.291);
  - standalone: any-m 0.261, at the boundary 0.163.
  - None of the harmful confusions carries the thin-band or paired-edge flag, so H32 would not help here.
- **P-GATING (3; 2 harmful):**
  - 1794170831778: a small dark blob outlined by the step detector but not the material detector (fine D ≥ hi, no
    coarse support): a small structure.
  - 1794171246797: a gravel texture fragment.
  - 1794170955025: latent, Laplacian-only.
- **P-FAR (2; 1 harmful):** 1794171259209 (|s4| 1.67, the heaviest) is a bush at the 90th depth percentile and carries
  P-GATING, P-SEAM and P-SEAM-TEX? (vegetation dip). It is harmful under all three rules.
- **P-SCALE? (1; harmful): 1794171244017,** moved from unclassified by the provisional class.
- **P-SEAM (1; harmful), P-PATCH (1).**
- **Weight-only harm:** 3 pairs, none with a centre-rule detection, 2.7–4.3 px from the nearest relaxed pixel.
- **Suppression** (9 with fine D ≥ lo): kept 4, coarse hysteresis 5.

**Unclassified (1): 1794171268035.** The material edge is kept at the boundary and the surviving step line is 9.3 px
off. That is the same 8–12 px gap as 084's siding ridge and 088's 1794170627126: beyond P-PARALLEL's window, short of
P-REMOTE. Fold + Laplacian latent.

## Proposed QUEUE.md edits (from 090)

None new. The 8–12 px gap now holds 3 dev cases (084, 088, 090) and 6 on held-out; it is listed in the summary for a
decision.
