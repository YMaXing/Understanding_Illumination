# Walkthrough: taiwei_cui_080 (dev v2; descriptive only)

14 i/b pairs, 15 m pairs. Classes: adopted rules (`TAXONOMY.md`); primary class plus all flags. Crops: image (tonemapped), step - material orange, raw step yellow, material edges cyan, geom w < 0.5 blue tint, saturation red, segment white, A green / B magenta patches, located edge white tick. Weights |s(4)|.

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
| P-PATCH | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-REMOTE | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-FAR | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-SEAM | 1 (0.20 / 0.26) | 1 / 1 / 1 | 1 / 1 / 1 | 0 (0) / 0 | 1 |
| P-COLOURBLIND | 2 (0.40 / 0.21) | 2 / 2 / 2 | 2 / 2 / 2 | 0 (0) / 0 | 2 |
| P-DARK | 1 (0.20 / 0.22) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 1 | 1 |
| P-GATING | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-SCALE? | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 0 |
| P-OFFSET | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | 1 |
| P-PARALLEL | 1 (0.20 / 0.30) | 0 / 0 / 1 | 0 / 0 / 1 | 0 (0) / 0 | 1 |
| unclassified / needs review | 0 (0.00 / 0.00) | 0 / 0 / 0 | 0 / 0 / 0 | 0 (0) / 0 | - |
| **all** | 5 | 3 / 3 / 4 | 3 / 3 / 4 | 0 (0) / 1 | |
| flag P-LABEL? (soft) | | | | | 0 |

Image totals: i+b recall 1.000 / 1.000 (unweighted / weighted, 14 pairs); any-m confusion 0.333 / 0.473 (15 pairs); harm zone 0.226, strict 0.226, weight-based 0.368 (weighted).

**Precision, 15 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 5 (0.473), at the boundary 3 (0.226), weight-based 6 (0.504). Harm now: zone 3 (0.226), strict 3 (0.226), weight 4 (0.368). If Laplacian relaxation were restricted: zone 3 (0.226), strict 3 (0.226), weight 4 (0.368).

**Harmful confusions that H32 would address (thin band or paired edge), count (share / |s(4)|-weighted):** zone 1/3 (0.33 / 0.55); strict 1/3 (0.33 / 0.55); weight 1/4 (0.25 / 0.34).

**Excluding the 0 P-FOLD-SHADING? and 1 P-PARALLEL m pairs (relaxation physically justified; sensitivity):** standalone (no geometric cover): any-m confusion 4 (0.386), at the boundary 3 (0.263), weight-based 5 (0.421). Harm now: zone 3 (0.263), strict 3 (0.263), weight 3 (0.263). If Laplacian relaxation were restricted: zone 3 (0.263), strict 3 (0.263), weight 3 (0.263).

**Weight-only harm (H33 input):** 1 m pairs; distance from the located boundary point to the nearest relaxed (step - material) pixel (px): t=6570 1.6; median 1.6.

**Saturation-limited:** R-SAT 0 of 0 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 5 precision failures (|s(4)|-weighted 0.00).

**Material-edge suppression stage** (m confusions with fine D >= lo at the boundary, 3): kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 0, coarse hysteresis 1, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## Top failures per class (by |s(4)|; up to 3 each)

### P-SEAM (1 in this image)

- t=1794167608397 (m), |s4| 1.09, flags P-GATING, P-SEAM, P-SEAM-TEX?
  - at boundary; D_pair 31.5 (gap 0.944), angle 26.0 deg, sigma_dark 0.035; fine/coarse D 5.6/2.9, support False; mat offset 15.2; suppression stage coarse hysteresis (fine piece 0 px); D_mu/D_tex fine 5.5/0.4, coarse 2.9/0.4; dip 0.68/3.0 px; valid 1.00/1.00; depth pct 59; geom none; harm zone/strict/weight True/True/True
  - P-SEAM: a 3.0 px dark groove (0.68 log deep) lies at the boundary and the step detector fires on its edge. The flanks are textured (roughness 0.128 > 0.1 log): the dip may be texture (P-SEAM-TEX?, soft). Also: P-GATING.
  - ![1794167608397](taiwei_cui_080/P-SEAM_1794167608397.png)

### P-COLOURBLIND (2 in this image)

- t=1794167684310 (m), |s4| 0.55, flags P-COLOURBLIND
  - at boundary; D_pair 1.3 (gap 0.038), angle 5.6 deg, sigma_dark 0.030; fine/coarse D 0.7/0.4, support False; mat offset 33.2; suppression stage fine NMS: no peak above lo (fine piece 0 px); D_mu/D_tex fine 0.7/0.0, coarse 0.4/0.0; dip 0.00/n/a px; valid 1.00/1.00; depth pct 75; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.038, pair D 1.3; detector fine D 0.7 < 4).
  - ![1794167684310](taiwei_cui_080/P-COLOURBLIND_1794167684310.png)
- t=1794167680811 (m), |s4| 0.34, flags P-COLOURBLIND
  - at boundary; D_pair 0.3 (gap 0.009), angle 4.1 deg, sigma_dark 0.032; fine/coarse D 1.8/0.8, support False; mat offset 24.5; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 1.8/0.0, coarse 0.8/0.0; dip -0.07/0.5 px; valid 1.00/1.00; depth pct 73; geom none; harm zone/strict/weight True/True/True
  - P-COLOURBLIND: no chroma evidence (chroma gap 0.009, pair D 0.3; detector fine D 1.8 < 4).
  - ![1794167680811](taiwei_cui_080/P-COLOURBLIND_1794167680811.png)

### P-DARK (1 in this image)

- t=1794167662474 (m), |s4| 0.92, flags P-DARK, P-OFFSET, P-LATENT, P-LATENT-GEO
  - -2.9 px off (2b); D_pair 11.7 (gap 0.350), angle 18.3 deg, sigma_dark 0.061; fine/coarse D 12.0/5.1, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 74 px); D_mu/D_tex fine 12.0/0.0, coarse 5.0/0.6; dip 0.23/2.5 px; valid 1.00/1.00; depth pct 83; geom fold, laplacian; harm zone/strict/weight False/False/False
  - P-DARK: the darker side's log noise (0.061 >= 0.04) swamps the chroma test. Latent: geometry covers it today. Also: P-OFFSET.
  - ![1794167662474](taiwei_cui_080/P-DARK_1794167662474.png)

### P-PARALLEL (1 in this image)

- t=1794167556570 (m), |s4| 1.24, flags P-PARALLEL
  - -6.2 px off (2d); D_pair 36.3 (gap 1.089), angle 32.1 deg, sigma_dark 0.016; fine/coarse D 6.8/8.4, support True; mat offset 7.0; suppression stage kept: material edge at the boundary (fine piece 28 px); D_mu/D_tex fine 6.7/0.6, coarse 8.4/0.4; dip 0.59/9.5 px; valid 1.00/1.00; depth pct 31; geom none; harm zone/strict/weight False/False/True
  - P-PARALLEL: a material edge sits at the boundary and the surviving detection lies 6.2 px off on a parallel (11 deg), shadow-like step (along-ISD -1.18, in-plane D 2.0 < 2): an adjacent illumination feature.
  - ![1794167556570](taiwei_cui_080/P-PARALLEL_1794167556570.png)

## Unclassified / needs review (0)


## LABEL? candidates (0; soft flag)

## Pooled

- dev images walked so far (070, 075, 076, 079, 080, 082, 083, 084, 088, 090): **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- all 10 dev images: **Precision, 417 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 189 (0.538), at the boundary 106 (0.307), weight-based 192 (0.539). Harm now: zone 51 (0.150), strict 56 (0.173), weight 88 (0.269). If Laplacian relaxation were restricted: zone 74 (0.223), strict 77 (0.230), weight 131 (0.389).
- dev without 084: **Precision, 317 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 141 (0.536), at the boundary 88 (0.319), weight-based 145 (0.541). Harm now: zone 49 (0.179), strict 54 (0.208), weight 84 (0.324). If Laplacian relaxation were restricted: zone 64 (0.239), strict 66 (0.246), weight 113 (0.427).
- held-out (15): **Precision, 501 m pairs (count and |s(4)|-weighted share):** standalone (no geometric cover): any-m confusion 276 (0.740), at the boundary 186 (0.560), weight-based 271 (0.736). Harm now: zone 88 (0.248), strict 96 (0.271), weight 158 (0.417). If Laplacian relaxation were restricted: zone 142 (0.417), strict 145 (0.431), weight 225 (0.602).


## Reading (reviewer; 2026-11-11)

**Recall:** 0 misses; i+b recall 1.000 (14 pairs).

**Precision:** 5 m confusions, 0 unclassified, no LABEL? or P-FOLD-SHADING? flags.
- **Harm:**
  - now: zone / strict / weight 3 / 3 / 4 m pairs (|s|-weighted 0.226 / 0.226 / 0.368);
  - unchanged if Laplacian relaxation were restricted: the only latent confusion is fold-covered;
  - standalone: any-m 0.473, at the boundary 0.226.
- **P-COLOURBLIND (2, both harmful):** 1684310 and 1680811 are faint lightness lines on dark asphalt (angle 5.6° /
  4.1°, pair D 1.3 / 0.3). The step detector fires along them; no geometry.
- **P-SEAM (1, harmful): 1608397,** at the green / dry-yellow grass boundary.
  - Its "dip" (0.68 log, 3 px) is a dark gap in the grass texture, not a groove. Pair chroma is large (D 31.5), fine
    D 5.6 with no coarse support (P-GATING flag).
  - **A false seam:** the dip test fires on vegetation texture.
  - H32 would address it (thin or paired edge), which is why this image's H32 share is 1 / 3 (0.55 weighted).
- **P-PARALLEL (1, weight-harmful): 1556570.** A grey stone in vegetation: the material edge sits on the stone outline
  and the step line runs 6.2 px outside it. It could be a contact shadow around the stone, or vegetation texture.
  Not resolved from the crop.
- **P-DARK (1): 1662474,** a dark junction of material edges (σ 0.061), fold + Laplacian latent.
- **Weight-only harm (H33):** 1 pair (1556570), 1.6 px from the nearest relaxed pixel.

## Proposed QUEUE.md edits (from 080)

1. **Seam continuity check.** A groove is a line, so require the dark dip to persist along the boundary: the same dip
   (depth ≥ half, position within 1 px) in profiles offset ±3 px parallel to the boundary. Otherwise it is a texture
   dip (no P-SEAM).
   - Case: 1608397 (vegetation).
   - Control cases that must keep P-SEAM: F22–F24 and the 076 cracks (1683897, 1679002).
   - Effect on all images to be reported with the change.
2. **Optional:** a cross-profile for 1556570 (as for 075's P-PARALLEL cases), to tell a contact shadow from texture.

## After the review (2026-11-11)

**Seam continuity check: not adopted; it failed the regression.** The dip must persist in profiles offset ±3 px along
the boundary.

| case | dip depth | depth at the ±3 px offsets, window ±1 px | window ±3 px | must keep P-SEAM |
|---|---|---|---|---|
| F22 | 0.39 | 0.13 / 0.38 (fails) | 0.13 / 0.45 (fails) | yes |
| F23 | 0.75 | 0.22 / 0.25 (fails) | 0.82 / 0.83 | yes |
| F24 | 1.55 | 1.27 / 1.60 | 1.56 / 1.64 | yes |
| 076 crack 1683897 | 1.40 | 1.13 / 1.69 | 1.27 / 1.69 | yes |
| 076 crack 1679002 | 1.42 | 1.48 / 1.56 | 1.48 / 1.56 | yes |
| **080 vegetation 1608397** (target) | 0.68 | 0.83 / 0.50 (passes) | 0.83 / 0.50 (passes) | no |

- The check drops F22 (a shallow joint fading at one offset) and, with the ±1 px window, F23. It keeps the vegetation
  dip, whose dark gap between the grass types really is line-like.
- Applied as specified, it moved 13 dev confusions out of P-SEAM, including F22 and F23, and 8 held-out ones.
- **Reverted** before anything else was regenerated; `dip_cont` is kept as a descriptor. All dev and held-out classes
  are identical to before the test.
- **What separates the vegetation case instead:** flank roughness 0.128 log vs 0.031–0.055 for every seam and crack
  above, and pair chroma 31.5 vs 1.5–5.9.
- **Proposed instead (not applied): a seam texture guard,** flank roughness ≤ 0.1 log. Effect to be reported if
  approved.

**Cross-profile of 1556570 (`taiwei_cui_080/XPROF_1794167556570.png`): a contact-shadow-like band, not texture.**
- From the stone (A, about 10.0), the profile darkens between t ≈ 15 and 22, on the stone side of the material edge
  (t 23.8): −2.2 along the ISD with in-plane change ≤ 0.37.
- At the material edge the in-plane chroma jumps to about 0.9–1.0 (vegetation).
- So the surviving step line (t 16.6) is the edge of a shadow-like band at the stone's base, 6–7 px from the boundary:
  a real illumination edge alongside it, not vegetation texture.
