# Step 1 case diagnostics (QUEUE.md E15-E24; dev v2)

## E15. F2 and F13: support radius vs band width

The step detector's two-sided test compares the smoothed log luma d = 3 max(sigma, 4) px on either side of a Canny pixel (d = 12 px at sigma 2, 12 px at sigma 4, 24 px at sigma 8, 48 px at sigma 16) and needs a difference >= ln 1.4 = 0.336. For a band narrower than d, the far sample on the band side lands beyond the band, back on the surround's level.

| case | t | band width (erf fit) | stripe width (profile) | \|s(8)\|/\|s(2)\| | polarity | raw-step crossings (t) | located edge | d_raw | figure |
|---|---|---|---|---|---|---|---|---|---|
| F2 | 1794176887209 | 5.9 | 9.5 | 0.23 | dark band | [17.2] | 7.5 | 1.6 | `fig/E15_F2_step_response.png` |
| F13 | 1794166046021 | 5.0 | 5.0 | 0.16 | dark band | [19.7] | 8.5 | 3.3 | `fig/E15_F13_step_response.png` |

## E16-E17. F4 and F5: geometry at the boundary

| case | channels with w < 0.5 at the boundary | depth pct | w_illum min at boundary | at boundary | cat | harmful (zone / strict / weight) | standalone boundary confusion | figure |
|---|---|---|---|---|---|---|---|---|
| F4 | laplacian | 66 | 0.05 | False | 2b | False / False / False | False | `fig/E16_F4_geometry.png` |
| F5 | depth, laplacian | 18 | 0.05 | True | 3 | False / False / False | True | `fig/E16_F5_geometry.png` |

F4: depth_edge_mask within 3 net px of the boundary: False.

F5: depth_edge_mask within 3 net px of the boundary: True.

## E18. F6 / F7 / F9: detections inside the patches (item-9 variants)

| case | cat | called | at boundary | after excluding detections inside the patches: called / at boundary / harmful | depth pct | figure |
|---|---|---|---|---|---|---|
| F6 | 2a | True | False | False / False / False | 99 | `fig/F6_crop.png` |
| F7 | 2a | True | False | False / False / False | 99 | `fig/F7_crop.png` |
| F9 | 2a | True | False | False / False / False | 100 | `fig/F9_crop.png` |

## E19. F8 / F10: far field

| case | depth pct | clutter (density / cluttered) | weight-based harm | dark side / shadow ref | bright side / lit ref | \|dpar\| / s_img | chroma gap |
|---|---|---|---|---|---|---|---|
| F8 | 99.5 | 0.062 / False | True | 940 / 2009 = 0.47 | 2283 / 11025 = 0.21 | 0.47 | 0.000 |
| F10 | 99.9 | 0.088 / True | False | 1288 / 2009 = 0.64 | 12538 / 11025 = 1.14 | 1.24 | 0.619 |

F10 profile: `fig/E19_F10_profile.png`. References: s_img = median |dpar| of the image's i pairs; lit / shadow = median linear brightness of the i pairs' A / B patches.

## E20. F11: b pairs on the 075 grass / road edge (chained from t=1794177217055: midpoints within 60 px, same orientation within 30 deg)

| t | eq. 3 step dp (A - B) | angle to ISD | d_raw | d_mat | hit | geom cover | channels | class |
|---|---|---|---|---|---|---|---|---|
| 1794177217055 | +1.49, +1.77, +0.64 | 14.2 | 0.0 | 0.0 | False | True | depth, fold, laplacian | R-COINC |
| 1794177222857 | +1.27, +1.57, +0.29 | 21.5 | 0.1 | 0.5 | False | True | depth, laplacian | R-COINC |
| 1794177229527 | +1.09, +1.46, +0.17 | 24.9 | 0.0 | 0.0 | False | True | depth, laplacian | R-COINC |
| 1794177231413 | +1.52, +1.85, +0.65 | 14.8 | 0.0 | 0.0 | False | True | depth, laplacian | R-COINC |
| 1794177245202 | +0.99, +1.26, +0.15 | 24.3 | 0.0 | 0.0 | False | True | depth, laplacian | R-COINC |

Other b pairs in 075 not on this edge: ['1794166208598', '1794166227131'].

## E21. F12: raw-step response across the glossy rim

F12: raw step 2.7 px from the segment (nearest crossing of the extended line: []); located edge t = 8.5; material edge 1.7 px from the segment; best S 3294 counts, angle 3.39 -> 0.63 deg; patch A saturation 0.11, zone max 65535. Figure: `fig/E21_F12_step_response.png`.

i/b misses with best S > 1000 counts: dev 10 of 76 ([('taiwei_cui_084', 3), ('taiwei_cui_082', 2), ('taiwei_cui_083', 2), ('taiwei_cui_088', 2), ('taiwei_cui_075', 1)]); held-out 17 of 50 ([('gade_surabhi_003', 4), ('amir_adnan_023', 3), ('baskar_akilan_068', 2), ('acharya_mrudula_103', 2), ('visaria_keval_076', 2), ('amir_adnan_096', 2), ('acharya_mrudula_079', 1), ('gade_surabhi_046', 1)]).

## E22. F14-F19

| case | item-7 class | fine D | coarse D | coarse support | material-to-step offset (px) | structure width (erf w / seam) | sat A / B / zone | zone max | valid frac fine / coarse | classifier |
|---|---|---|---|---|---|---|---|---|---|---|
| F14 | (iii) offset | 7.9 | 5.5 | True | 3.0 | 21.1 / n/a | 0.00 / 0.00 / 0.00 | 46466 | 1.00 / 1.00 | P-OFFSET |
| F15 | (o) saturation | 7.0 | 3.3 | False | 2.2 | n/a / n/a | 0.00 / 1.00 / 0.35 | 65535 | 0.64 / 0.14 | P-SAT |
| F16 | (o) saturation | 18.1 | 2.8 | False | 29.7 | 9.0 / n/a | 0.00 / 0.67 / 0.14 | 65535 | 1.00 / 0.65 | P-GATING |
| F17 | (iv) other | 18.6 | 3.7 | True | 6.0 | 5.8 / 6.1 | 0.00 / 0.00 / 0.00 | 39167 | 1.00 / 1.00 | P-GATING |
| F18 | (ii) coarse gating | 9.1 | 2.9 | False | 7.1 | 5.3 / n/a | 0.00 / 0.00 / 0.00 | 42040 | 1.00 / 1.00 | P-GATING |
| F19 | (o) saturation | 8.0 | 5.7 | True | 2.2 | n/a / n/a | 0.00 / 1.00 / 0.29 | 65535 | 0.80 / 0.28 | P-SAT |

## E23. F20 / F21: white road line

| case | item-7 class | chroma gap | D_pair | erf band width | stripe width (profile) | polarity | 10-90% near edge (t, px) | 10-90% far edge (t, px) |
|---|---|---|---|---|---|---|---|---|
| F20 | (i) no chroma evidence | 0.009 | 0.29 | 7.0 | 8.2 | bright band | 5.5, 2.2 | 13.8, 1.5 |
| F21 | (i) no chroma evidence | 0.000 | 0.00 | 6.3 | 7.8 | bright band | 7.2, 2.0 | 15.0, 2.0 |

## E24. F22-F24: seams

| case | dark dip depth / width (px) / position | located boundary | raw-step crossings | paired edge (seam width) | step - material on a dip edge | geom cover / channels | harmful zone / strict / weight | figure |
|---|---|---|---|---|---|---|---|---|
| F22 | 0.39 / 1.0 / 28.0 | 27.5 | [18.4, 22.9, 29.6] | True (4.5) | True (s-m crossings [18.4, 22.9, 29.6]) | False / none | True / True / True | `fig/E24_F22_profile.png` |
| F23 | 0.75 / 2.0 / 16.5 | 15.5 | [13.8, 26.6] | False (n/a) | True (s-m crossings [13.8, 26.9]) | False / none | True / True / True | `fig/E24_F23_profile.png` |
| F24 | 1.55 / 3.0 / 23.5 | 22.5 | [21.8, 26.9] | True (5.1) | True (s-m crossings [26.9]) | False / none | False / False / True | `fig/E24_F24_profile.png` |
