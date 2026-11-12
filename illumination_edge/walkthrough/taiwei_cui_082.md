# Walkthrough: taiwei_cui_082 (dev v2; descriptive only)

61 i/b pairs, 9 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

## Counts (as labelled)

### Recall (i/b not hit)

| class | primary: count (share / \|s(4)\|-weighted) | covered by geometry: Laplacian-only (LAP-FP?) / depth or fold | uncovered if Laplacian restricted | carries the flag |
|---|---|---|---|---|
| R-SAT | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ADD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-THIN | 5 (1.00 / 1.00) | 1 (1) / 0 | 5 | 5 |
| R-OFFSET | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-COINC | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-ISD | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| R-WEAK | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 (0) / 0 | 0 | - |
| **all** | 5 | 1 (1) / 0 | 5 | |

### Precision (m confused)

| class | primary: count (share / \|s(4)\|-weighted) | harm now (zone / strict / weight) | harm if Laplacian restricted (zone / strict / weight) | latent: Laplacian-only (LAP-FP?) / depth or fold | carries the flag |
|---|---|---|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PATCH | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-SEAM | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-COLOURBLIND | 1 (0.17 / 0.08) | 0 / 0 / 1 | 0 / 0 / 1 | 0 (0) / 0 | 1 |
| P-DARK | 4 (0.67 / 0.77) | 2 / 2 / 2 | 2 / 2 / 2 | 0 (0) / 2 | 4 |
| P-GATING | 1 (0.17 / 0.15) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 3 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-PARALLEL | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 6 | 2 / 2 / 3 | 2 / 2 / 3 | 0 (0) / 2 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 0.918 / 0.971 (unweighted / weighted, 61 pairs); any-m confusion 0.667 / 0.834 (9 pairs); harm zone 0.336, strict 0.336, weight-based 0.399 (weighted).

**Precision, 9 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 6 (0.834), at the boundary 4 (0.643), weight-based 6 (0.767). Harm now: zone 2 (0.336), strict 2 (0.336), weight 3 (0.399). If Laplacian relaxation were restricted: zone 2 (0.336), strict 2 (0.336), weight 4 (0.461).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 0/2 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 1/3 (0.33 / 0.16).

**Excluding the 2 P-FOLD-SHADING? and 0 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 4 (0.761), at the boundary 2 (0.485), weight-based 4 (0.664). Harm now: zone 2 (0.485), strict 2 (0.485), weight 3 (0.576). If Laplacian relaxation were restricted: zone 2 (0.485), strict 2 (0.485), weight 4 (0.664).

**Weight-only harm (H33 input):** 1 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=1392 2.5; median 2.5.

**Saturation-limited:** R-SAT 0 of 5 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 6 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 5): kept: material edge at the boundary 0, fine NMS: no peak above lo 0, no coarse candidate 3, coarse hysteresis 2, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### R-THIN (5 in this image)

- t=1794167983941 (i), |s4| 0.58, flags R-THIN
  - split: did not fire (> 3 px); d_raw 7.1, d_mat 32.1 px; |s8|/|s2| 0.12, w 3.8 px, dark band; eq.3 step 1.46; best S 0 (angle 0.9 -> 0.9 deg); test max 0.34; raw edge neither; geom none
  - R-THIN: a dark band about 3.8 px wide (|s(8)|/|s(2)| = 0.12) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794167983941](taiwei_cui_082/R-THIN_1794167983941.png)
- t=1794167980230 (i), |s4| 0.40, flags R-THIN
  - split: did not fire (> 3 px); d_raw 4.7, d_mat 27.1 px; |s8|/|s2| 0.25, w 5.2 px, dark band; eq.3 step 0.83; best S 3532 (angle 1.4 -> 0.0 deg); test max 0.60; raw edge neither; geom none
  - R-THIN: a dark band about 5.2 px wide (|s(8)|/|s(2)| = 0.25) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794167980230](taiwei_cui_082/R-THIN_1794167980230.png)
- t=1794168231799 (i), |s4| 0.32, flags R-THIN
  - split: did not fire (> 3 px); d_raw 46.2, d_mat 67.1 px; |s8|/|s2| 0.13, w 3.2 px, bright band; eq.3 step 1.27; best S 0 (angle 1.9 -> 1.9 deg); test max 0.20; raw edge neither; geom none
  - R-THIN: a bright band about 3.2 px wide (|s(8)|/|s(2)| = 0.13) is narrower than the step test's 12 px reach, so its far sample lands back on the surround.
  - ![1794168231799](taiwei_cui_082/R-THIN_1794168231799.png)

### P-COLOURBLIND (1 in this image)

- t=1794168301392 (m), |s4| 0.36, flags P-COLOURBLIND
  - 2.4 px off (2b); D_pair 0.0 (gap 0.000), angle 1.4 deg, sigma_dark 0.032; fine/coarse D 2.1/0.8, support False; mat offset 146.7; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 2.1/0.0, coarse 0.8/0.2; dip 0.42/10.0 px; valid 1.00/1.00; depth pct 51; geom none; harm zone/strict/weight False/False/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.000, pair D 0.0; detector fine D 2.1 < 4).
  - ![1794168301392](taiwei_cui_082/P-COLOURBLIND_1794168301392.png)

### P-DARK (4 in this image)

- t=1794168263346 (m), |s4| 1.34, flags P-DARK, P-GATING
  - at boundary; D_pair 5.0 (gap 0.149), angle 7.5 deg, sigma_dark 0.057; fine/coarse D 7.9/1.3, support False; mat offset 27.7; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 7.9/0.0, coarse 1.2/0.4; dip 0.02/1.0 px; valid 1.00/1.00; depth pct 21; geom none; harm zone/strict/weight True/True/True
  - P-DARK: the darker side's log noise (0.057 >= 0.04) swamps the chroma test. Also: P-GATING.
  - ![1794168263346](taiwei_cui_082/P-DARK_1794168263346.png)
- t=1794168290389 (m), |s4| 1.04, flags P-DARK, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 0.0 (gap 0.000), angle 1.7 deg, sigma_dark 0.043; fine/coarse D 3.1/0.3, support False; mat offset 119.0; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 3.1/0.0, coarse 0.3/0.1; dip 0.69/7.5 px; valid 1.00/1.00; depth pct 69; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.043 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics).
  - ![1794168290389](taiwei_cui_082/P-DARK_1794168290389.png)
- t=1794168297989 (m), |s4| 0.71, flags P-DARK, P-LATENT, P-LATENT-GEO, P-FOLD-SHADING?
  - at boundary; D_pair 0.0 (gap 0.000), angle 2.2 deg, sigma_dark 0.062; fine/coarse D 1.7/0.4, support False; mat offset 29.8; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 1.7/0.0, coarse 0.4/0.0; dip -0.02/0.5 px; valid 1.00/1.00; depth pct 48; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.062 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Lightness-only across a real fold: possibly orientation shading (P-FOLD-SHADING?, label semantics).
  - ![1794168297989](taiwei_cui_082/P-DARK_1794168297989.png)

### P-GATING (1 in this image)

- t=1794168206947 (m), |s4| 0.74, flags P-GATING, P-GATING-OFFSET
  - -5.3 px off (2c); D_pair 3.6 (gap 0.107), angle 7.8 deg, sigma_dark 0.046; fine/coarse D 5.5/2.8, support False; mat offset 9.9; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.5/0.0, coarse 2.8/0.2; dip 0.09/6.0 px; valid 1.00/1.00; depth pct 17; geom none; harm zone/strict/weight False/False/False
  - P-GATING: fine D 5.5 >= 4 but no coarse support where it matters (coarse D 2.8; structure about 12.9 px). The surviving step pixel is 5.3 px off (P-GATING-OFFSET).
  - ![1794168206947](taiwei_cui_082/P-GATING_1794168206947.png)

## Unclassified / needs review (0)


## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 5 misses, all R-THIN, all low weight (|s4| ≤ 0.58), so weighted i+b recall stays 0.971 over 61 pairs.
- **1983941 and 1980230:** thin dark cast-shadow lines (3.8 / 5.2 px, |s(8)|/|s(2)| 0.12 / 0.25) on light concrete.
  - No raw step within 4.7–7.1 px; best two-sided test 0.34 / 0.60 at most.
  - 1980230 has a large best S (3532) but an angle of only 1.4°: the additive term is irrelevant for a thin band.
- **2231799:** a 3.2 px bright line on a dark surface; the nearest raw step is 46 px away.
- **Two other R-THIN misses** (lower weight) are of the same kind.
- **Geometry:** one is covered by the Laplacian channel only (LAP-FP?); the others are uncovered. If Laplacian
  relaxation were restricted, all 5 would be uncovered.
- These are real thin illumination bands, below the scale the method targets (σ* = 4); H32 leaves them out by design.

**Precision:** 6 m confusions (of 9 m pairs), 0 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 3 m pairs (|s|-weighted 0.336 / 0.336 / 0.399);
  - if Laplacian relaxation were restricted: 2 / 2 / 4 (0.336 / 0.336 / 0.461);
  - standalone: any-m 0.834, at the boundary 0.643 (only 9 m pairs, so shares move in large steps).
- **P-DARK (4; 2 harmful):**
  - 1794168263346 (|s4| 1.34, the heaviest): stair-edge lines in a dark region, σ 0.057, fine D 7.9 with no coarse
    support (P-GATING flag).
  - Its darker-side noise is the limiting factor: harmful under all three rules.
  - Two are fold-covered vertical panel or door edges (1794168290389, 1794168297989), flagged P-FOLD-SHADING? (normal
    change across a real fold). They are latent, and the relaxation is physically correct there.
  - Excluding the 2 P-FOLD-SHADING? pairs, the |s|-weighted harm *share* rises (zone 0.485) because they were harmless.
- **P-GATING + P-GATING-OFFSET (1): 1794168206947** (formerly unclassified; moved by the extension).
  - A diagonal stair-edge line 5.3 px off the boundary, fine chroma term 5.5, no coarse support, σ 0.046.
  - Not harmful.
- **P-COLOURBLIND (1): 1794168301392,** 2.4 px off, angle 1.4°, weight-harmful only.
- **Weight-only harm (H33):** 1 pair (1301392), 2.5 px from the nearest relaxed pixel.

## Proposed QUEUE.md edits (from 082)

None. 082's failures fall into existing classes; no new pattern.
