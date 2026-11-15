# Glossy dev subset: evaluation (DEV_EVAL_PLAN.md; development data; descriptive)

Frozen labels `glossy_dev/frozen/pairs_2026-11-15T19-09-15.json` (SHA-256 73a0f96b434e8159…, verified). Definitions: `glossy_eval.py` docstring. Pairs: 1428; sky rule drops 0; main set (no stratum) 1338; main G set 449. **Thinned (30 px) is primary; all pairs secondary.** |s(4)|-weighted throughout.

## Loosen-only α (k = 1), per image

| image | calibration contours | σ_ISD (°) | α_img | α used |
|---|---|---|---|---|
| acharya_mrudula_072 | 6 (image) | 3.21 | 0.0561 | 0.0600 |
| baskar_akilan_005 | 4 (image) | 1.67 | 0.0400 | 0.0600 |
| adke_neel_037 | 2 (pooled) | 4.94 | 0.0865 | 0.0865 |
| taiwei_cui_105 | 11 (image) | 6.92 | 0.0900 | 0.0900 |
| baskar_akilan_030 | 4 (image) | 1.61 | 0.0400 | 0.0600 |
| gade_surabhi_013 | 10 (image) | 4.82 | 0.0844 | 0.0844 |
| acharya_mrudula_113 | 7 (image) | 1.36 | 0.0400 | 0.0600 |
| taiwei_cui_100 | 6 (image) | 2.93 | 0.0512 | 0.0600 |
| visaria_keval_025 | 12 (image) | 5.12 | 0.0896 | 0.0896 |
| baskar_akilan_013 | 9 (image) | 2.68 | 0.0467 | 0.0600 |
| taiwei_cui_097 | 5 (image) | 8.87 | 0.0900 | 0.0900 |
| visaria_keval_036 | 10 (image) | 5.01 | 0.0876 | 0.0876 |

## Absolute measures, main set, thinned (30 px), primary

| arm | G i/b recall (n 194) | matte i/b recall (n 384) | G m conf_long (n 120) | G m conf_long excl. 097 bands (n 103) | 097 bands conf_long (n 17) | G i/b mean relaxation | G m mean relaxation (long) |
|---|---|---|---|---|---|---|---|
| SM | 0.796 | 0.970 | 0.179 | 0.102 | 0.760 | 0.711 | 0.168 |
| SM + H35 | 0.796 | 0.970 | 0.179 | 0.102 | 0.760 | 0.711 | 0.168 |
| H29 | 0.789 | 0.967 | 0.161 | 0.082 | 0.760 | 0.699 | 0.150 |
| H29 + H35 | 0.789 | 0.967 | 0.161 | 0.082 | 0.760 | 0.699 | 0.150 |
| SM loosen-alpha (k 1) | 0.801 | 0.970 | 0.227 | 0.144 | 0.859 | 0.716 | 0.210 |

### D(λ) on the main G set (G i/b recall, G m confusion), thinned (30 px), primary; image bootstrap 2000 / seed 0; LOO range

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|
| SM + H35 | SM | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| H29 | SM | -0.0073 | -0.0179 | -0.0028 [-0.0122, +0.0148]; -0.0082 to +0.0056 | +0.0016 [-0.0122, +0.0304]; -0.0082 to +0.0112 | -0.0079 [-0.0186, +0.0125] | -0.0036 [-0.0186, +0.0269] |
| H29 + H35 | H29 | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| SM loosen-alpha (k 1) | SM | +0.0049 | +0.0484 | -0.0072 [-0.0272, +0.0163]; -0.0121 to +0.0018 | -0.0193 [-0.0590, +0.0131]; -0.0289 to -0.0017 | -0.0059 [-0.0231, +0.0157] | -0.0164 [-0.0496, +0.0124] |
| H29 + H35 | SM | -0.0073 | -0.0179 | -0.0028 [-0.0122, +0.0148]; -0.0082 to +0.0056 | +0.0016 [-0.0122, +0.0304]; -0.0082 to +0.0112 | -0.0079 [-0.0186, +0.0125] | -0.0036 [-0.0186, +0.0269] |

### D(λ) on the whole main set, thinned (30 px), primary; image bootstrap 2000 / seed 0; LOO range

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|
| SM + H35 | SM | +0.0000 | +0.0054 | -0.0013 [-0.0047, +0.0000]; -0.0016 to +0.0000 | -0.0027 [-0.0094, +0.0000]; -0.0031 to +0.0000 | -0.0013 [-0.0045, +0.0000] | -0.0026 [-0.0089, +0.0000] |
| H29 | SM | -0.0043 | -0.0165 | -0.0002 [-0.0053, +0.0066]; -0.0019 to +0.0018 | +0.0039 [-0.0037, +0.0157]; +0.0007 to +0.0065 | -0.0011 [-0.0072, +0.0057] | +0.0028 [-0.0054, +0.0144] |
| H29 + H35 | H29 | +0.0000 | +0.0054 | -0.0013 [-0.0047, +0.0000]; -0.0016 to +0.0000 | -0.0027 [-0.0094, +0.0000]; -0.0031 to +0.0000 | -0.0013 [-0.0045, +0.0000] | -0.0026 [-0.0089, +0.0000] |
| SM loosen-alpha (k 1) | SM | +0.0014 | +0.0588 | -0.0133 [-0.0261, -0.0025]; -0.0154 to -0.0076 | -0.0280 [-0.0529, -0.0064]; -0.0323 to -0.0166 | -0.0107 [-0.0203, -0.0021] | -0.0229 [-0.0416, -0.0058] |
| H29 + H35 | SM | -0.0043 | -0.0111 | -0.0016 [-0.0081, +0.0063]; -0.0033 to +0.0011 | +0.0012 [-0.0095, +0.0149]; -0.0021 to +0.0056 | -0.0023 [-0.0089, +0.0052] | +0.0003 [-0.0096, +0.0131] |

### Per image, thinned (30 px), primary: G i/b recall / G m conf_long per arm (n G i/b, n G m)

| image | n | SM | SM + H35 | H29 | H29 + H35 | SM loosen-alpha (k 1) |
|---|---|---|---|---|---|---|
| acharya_mrudula_072 | 30, 5 | 0.48 / 0.00 | 0.48 / 0.00 | 0.48 / 0.00 | 0.48 / 0.00 | 0.48 / 0.00 |
| baskar_akilan_005 | 24, 18 | 0.81 / 0.14 | 0.81 / 0.14 | 0.81 / 0.00 | 0.81 / 0.00 | 0.81 / 0.14 |
| adke_neel_037 | 2, 27 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| taiwei_cui_105 | 17, 0 | 0.71 / – | 0.71 / – | 0.71 / – | 0.71 / – | 0.78 / – |
| baskar_akilan_030 | 54, 13 | 0.77 / 0.05 | 0.77 / 0.05 | 0.75 / 0.05 | 0.75 / 0.05 | 0.77 / 0.05 |
| gade_surabhi_013 | 1, 4 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| acharya_mrudula_113 | 0, 3 | – / 0.28 | – / 0.28 | – / 0.28 | – / 0.28 | – / 0.28 |
| taiwei_cui_100 | 5, 0 | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| visaria_keval_025 | 16, 33 | 0.98 / 0.28 | 0.98 / 0.28 | 0.98 / 0.28 | 0.98 / 0.28 | 0.98 / 0.50 |
| baskar_akilan_013 | 31, 0 | 0.92 / – | 0.92 / – | 0.92 / – | 0.92 / – | 0.92 / – |
| taiwei_cui_097 | 14, 17 | 1.00 / 0.76 | 1.00 / 0.76 | 1.00 / 0.76 | 1.00 / 0.76 | 1.00 / 0.86 |
| visaria_keval_036 | 0, 0 | – / – | – / – | – / – | – / – | – / – |

### Strata, thinned (30 px), primary

| stratum | arm | i/b recall (n) | m conf_long (n) | m any-zone relaxed (n) |
|---|---|---|---|---|
| glass-over-backing | SM | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | SM + H35 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | H29 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | H29 + H35 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | SM loosen-alpha (k 1) | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-side | SM | 0.000 (1) | 0.366 (31) | 0.452 (31) |
| glass-side | SM + H35 | 0.000 (1) | 0.366 (31) | 0.452 (31) |
| glass-side | H29 | 0.000 (1) | 0.096 (31) | 0.364 (31) |
| glass-side | H29 + H35 | 0.000 (1) | 0.096 (31) | 0.364 (31) |
| glass-side | SM loosen-alpha (k 1) | 0.000 (1) | 0.366 (31) | 0.452 (31) |
| bare-metal | SM | 1.000 (10) | 0.620 (15) | 0.751 (15) |
| bare-metal | SM + H35 | 1.000 (10) | 0.620 (15) | 0.751 (15) |
| bare-metal | H29 | 1.000 (10) | 0.620 (15) | 0.751 (15) |
| bare-metal | H29 + H35 | 1.000 (10) | 0.620 (15) | 0.751 (15) |
| bare-metal | SM loosen-alpha (k 1) | 1.000 (10) | 0.620 (15) | 0.751 (15) |

## Absolute measures, main set, all pairs, secondary

| arm | G i/b recall (n 288) | matte i/b recall (n 533) | G m conf_long (n 161) | G m conf_long excl. 097 bands (n 143) | 097 bands conf_long (n 18) | G i/b mean relaxation | G m mean relaxation (long) |
|---|---|---|---|---|---|---|---|
| SM | 0.775 | 0.963 | 0.161 | 0.096 | 0.776 | 0.697 | 0.151 |
| SM + H35 | 0.775 | 0.963 | 0.161 | 0.096 | 0.776 | 0.697 | 0.151 |
| H29 | 0.770 | 0.961 | 0.138 | 0.072 | 0.776 | 0.688 | 0.130 |
| H29 + H35 | 0.770 | 0.961 | 0.138 | 0.072 | 0.776 | 0.688 | 0.130 |
| SM loosen-alpha (k 1) | 0.804 | 0.963 | 0.201 | 0.131 | 0.869 | 0.723 | 0.184 |

### D(λ) on the main G set (G i/b recall, G m confusion), all pairs, secondary; image bootstrap 2000 / seed 0; LOO range

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|
| SM + H35 | SM | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| H29 | SM | -0.0050 | -0.0222 | +0.0005 [-0.0092, +0.0171]; -0.0054 to +0.0075 | +0.0061 [-0.0092, +0.0344]; -0.0054 to +0.0151 | -0.0031 [-0.0140, +0.0152] | +0.0022 [-0.0140, +0.0314] |
| H29 + H35 | H29 | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000]; +0.0000 to +0.0000 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| SM loosen-alpha (k 1) | SM | +0.0290 | +0.0400 | +0.0190 [-0.0214, +0.0934]; -0.0100 to +0.0360 | +0.0090 [-0.0429, +0.0873]; -0.0200 to +0.0265 | +0.0182 [-0.0177, +0.0863] | +0.0099 [-0.0354, +0.0804] |
| H29 + H35 | SM | -0.0050 | -0.0222 | +0.0005 [-0.0092, +0.0171]; -0.0054 to +0.0075 | +0.0061 [-0.0092, +0.0344]; -0.0054 to +0.0151 | -0.0031 [-0.0140, +0.0152] | +0.0022 [-0.0140, +0.0314] |

### D(λ) on the whole main set, all pairs, secondary; image bootstrap 2000 / seed 0; LOO range

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|
| SM + H35 | SM | +0.0000 | +0.0043 | -0.0011 [-0.0037, +0.0000]; -0.0012 to +0.0000 | -0.0021 [-0.0073, +0.0000]; -0.0025 to +0.0000 | -0.0010 [-0.0034, +0.0000] | -0.0019 [-0.0067, +0.0000] |
| H29 | SM | -0.0031 | -0.0156 | +0.0008 [-0.0037, +0.0072]; -0.0012 to +0.0025 | +0.0047 [-0.0026, +0.0164]; +0.0007 to +0.0070 | +0.0001 [-0.0052, +0.0065] | +0.0038 [-0.0038, +0.0153] |
| H29 + H35 | H29 | +0.0000 | +0.0043 | -0.0011 [-0.0037, +0.0000]; -0.0012 to +0.0000 | -0.0021 [-0.0073, +0.0000]; -0.0025 to +0.0000 | -0.0010 [-0.0034, +0.0000] | -0.0019 [-0.0067, +0.0000] |
| SM loosen-alpha (k 1) | SM | +0.0087 | +0.0499 | -0.0037 [-0.0198, +0.0098]; -0.0113 to +0.0011 | -0.0162 [-0.0408, +0.0016]; -0.0226 to -0.0069 | -0.0021 [-0.0153, +0.0097] | -0.0124 [-0.0309, +0.0018] |
| H29 + H35 | SM | -0.0031 | -0.0113 | -0.0003 [-0.0056, +0.0067]; -0.0024 to +0.0016 | +0.0025 [-0.0067, +0.0155]; -0.0015 to +0.0059 | -0.0009 [-0.0062, +0.0059] | +0.0018 [-0.0068, +0.0140] |

### Per image, all pairs, secondary: G i/b recall / G m conf_long per arm (n G i/b, n G m)

| image | n | SM | SM + H35 | H29 | H29 + H35 | SM loosen-alpha (k 1) |
|---|---|---|---|---|---|---|
| acharya_mrudula_072 | 35, 5 | 0.49 / 0.00 | 0.49 / 0.00 | 0.49 / 0.00 | 0.49 / 0.00 | 0.49 / 0.00 |
| baskar_akilan_005 | 24, 37 | 0.81 / 0.12 | 0.81 / 0.12 | 0.81 / 0.00 | 0.81 / 0.00 | 0.81 / 0.12 |
| adke_neel_037 | 2, 28 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| taiwei_cui_105 | 54, 0 | 0.62 / – | 0.62 / – | 0.62 / – | 0.62 / – | 0.81 / – |
| baskar_akilan_030 | 67, 27 | 0.74 / 0.07 | 0.74 / 0.07 | 0.72 / 0.07 | 0.72 / 0.07 | 0.74 / 0.07 |
| gade_surabhi_013 | 1, 4 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| acharya_mrudula_113 | 0, 3 | – / 0.28 | – / 0.28 | – / 0.28 | – / 0.28 | – / 0.28 |
| taiwei_cui_100 | 7, 0 | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| visaria_keval_025 | 28, 39 | 0.99 / 0.22 | 0.99 / 0.22 | 0.99 / 0.22 | 0.99 / 0.22 | 0.99 / 0.41 |
| baskar_akilan_013 | 56, 0 | 0.94 / – | 0.94 / – | 0.94 / – | 0.94 / – | 0.94 / – |
| taiwei_cui_097 | 14, 18 | 1.00 / 0.78 | 1.00 / 0.78 | 1.00 / 0.78 | 1.00 / 0.78 | 1.00 / 0.87 |
| visaria_keval_036 | 0, 0 | – / – | – / – | – / – | – / – | – / – |

### Strata, all pairs, secondary

| stratum | arm | i/b recall (n) | m conf_long (n) | m any-zone relaxed (n) |
|---|---|---|---|---|
| glass-over-backing | SM | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | SM + H35 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | H29 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | H29 + H35 | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-over-backing | SM loosen-alpha (k 1) | 1.000 (4) | 1.000 (4) | 1.000 (4) |
| glass-side | SM | 0.000 (1) | 0.291 (50) | 0.445 (50) |
| glass-side | SM + H35 | 0.000 (1) | 0.291 (50) | 0.445 (50) |
| glass-side | H29 | 0.000 (1) | 0.123 (50) | 0.381 (50) |
| glass-side | H29 + H35 | 0.000 (1) | 0.123 (50) | 0.381 (50) |
| glass-side | SM loosen-alpha (k 1) | 0.000 (1) | 0.291 (50) | 0.459 (50) |
| bare-metal | SM | 1.000 (13) | 0.695 (18) | 0.800 (18) |
| bare-metal | SM + H35 | 1.000 (13) | 0.695 (18) | 0.800 (18) |
| bare-metal | H29 | 1.000 (13) | 0.695 (18) | 0.800 (18) |
| bare-metal | H29 + H35 | 1.000 (13) | 0.695 (18) | 0.800 (18) |
| bare-metal | SM loosen-alpha (k 1) | 1.000 (13) | 0.695 (18) | 0.800 (18) |

## H35 diagnostics

### Bare-metal misfire check (all bare-metal pairs, sky rule applied)

| base | pairs with released material pixels near them (zone or patch, + 2 px) | released pixels near them | m pairs newly relaxed (any zone pixel) | i/b pairs newly relaxed |
|---|---|---|---|---|
| SM | 0 of 31 | 0 | 0 of 18 | 0 of 13 |
| H29 | 0 of 31 | 0 | 0 of 18 | 0 of 13 |

### Per-image fitted S: surfaces, releases and bound hits (H35 on each base)

| image | SM: surfaces / with releases / bound hit (share) | SM: released px | H29: surfaces / with releases / bound hit (share) | H29: released px |
|---|---|---|---|---|
| acharya_mrudula_072 | 347 / 2 / 22 (0.06) | 2 | 367 / 2 / 24 (0.07) | 2 |
| baskar_akilan_005 | 43 / 2 / 3 (0.07) | 4 | 47 / 2 / 3 (0.06) | 4 |
| adke_neel_037 | 223 / 0 / 57 (0.26) | 0 | 230 / 1 / 71 (0.31) | 1 |
| taiwei_cui_105 | 322 / 43 / 114 (0.35) | 503 | 368 / 46 / 130 (0.35) | 514 |
| baskar_akilan_030 | 327 / 11 / 49 (0.15) | 52 | 361 / 13 / 60 (0.17) | 57 |
| gade_surabhi_013 | 302 / 3 / 11 (0.04) | 10 | 355 / 4 / 13 (0.04) | 10 |
| acharya_mrudula_113 | 318 / 0 / 25 (0.08) | 0 | 395 / 0 / 25 (0.06) | 0 |
| taiwei_cui_100 | 315 / 9 / 47 (0.15) | 36 | 341 / 9 / 48 (0.14) | 36 |
| visaria_keval_025 | 515 / 0 / 32 (0.06) | 0 | 533 / 0 / 35 (0.07) | 0 |
| baskar_akilan_013 | 262 / 11 / 41 (0.16) | 50 | 281 / 12 / 39 (0.14) | 55 |
| taiwei_cui_097 | 373 / 13 / 106 (0.28) | 45 | 377 / 14 / 98 (0.26) | 47 |
| visaria_keval_036 | 623 / 0 / 10 (0.02) | 0 | 791 / 0 / 12 (0.02) | 0 |

## Per-pair lists (main set; all pairs, thinned-out ones marked): crops in `outputs/glossy_eval/lists/index.html`

### (a1) SM + H35 vs SM: G i/b pairs newly relaxed: 0 (|s|-weighted 0.00)


### (a2) SM + H35 vs SM: G m pairs newly confused (long): 0 (|s|-weighted 0.00)


### (a1) H29 + H35 vs H29: G i/b pairs newly relaxed: 0 (|s|-weighted 0.00)


### (a2) H29 + H35 vs H29: G m pairs newly confused (long): 0 (|s|-weighted 0.00)


## Baseline (step − material) G i/b misses, walkthrough recall taxonomy (main set)

**thinned (30 px):** 48 of 194 G i/b pairs missed by step − material (centre rule, as the walkthrough), |s|-weighted 0.222 of G i/b weight.

| primary class | misses | |s|-weighted share of the misses | share of all G i/b weight |
|---|---|---|---|
| R-ADD | 21 | 0.779 | 0.173 |
| R-WEAK | 14 | 0.064 | 0.014 |
| R-THIN | 6 | 0.056 | 0.013 |
| R-ISD | 5 | 0.084 | 0.019 |
| unclassified / needs review | 2 | 0.017 | 0.004 |

Flags (any, counts): R-ADD 21, R-WEAK 15, R-LATENT-LAP 7, R-THIN 6, R-ISD 5, R-FAREDGE 3, R-COINC 3, R-LATENT-GEO 3, LAP-FP? 3, R-ADD-PARTIAL 2.

**all pairs:** 78 of 288 G i/b pairs missed by step − material (centre rule, as the walkthrough), |s|-weighted 0.250 of G i/b weight.

| primary class | misses | |s|-weighted share of the misses | share of all G i/b weight |
|---|---|---|---|
| R-ADD | 38 | 0.771 | 0.193 |
| R-WEAK | 18 | 0.049 | 0.012 |
| R-THIN | 12 | 0.089 | 0.022 |
| R-ISD | 6 | 0.063 | 0.016 |
| unclassified / needs review | 2 | 0.010 | 0.003 |
| R-COINC | 1 | 0.009 | 0.002 |
| R-OFFSET | 1 | 0.008 | 0.002 |

Flags (any, counts): R-ADD 38, R-WEAK 20, R-THIN 13, R-LATENT-LAP 10, R-FAREDGE 9, R-COINC 8, R-ISD 7, R-LATENT-GEO 6, LAP-FP? 5, R-ADD-PARTIAL 3, R-OFFSET 1.

## Step-mask pixels per arm (all images)

| arm | pixels |
|---|---|
| SM | 227696 |
| SM + H35 | 228583 |
| H29 | 209875 |
| H29 + H35 | 210785 |
| SM loosen-alpha (k 1) | 236508 |

## Reading (2026-11-15; 12 glossy dev images; development data, descriptive; thinned 30 px primary)

- **H35 does nothing measurable on the glossy risk measures, in either base.**
  - On the main G set, SM + H35 vs SM and H29 + H35 vs H29 change no pair: Δrecall 0, Δconf_long 0, and empty per-pair
    lists (a1) and (a2).
  - H35 releases few material pixels: 0–514 per image, about 700 in total on step − material. None of them changes the
    relaxation of a G pair.
  - On the whole main set, H35 newly confuses one non-G m pair's long-contour zone (Δconf_long +0.005; D(0.25) −0.001).
  - **Bare-metal misfire check: clean.** No released pixel lies near any of the 31 bare-metal pairs, and no bare-metal
    pair changes.
- **There is room to improve on glossy shadows.** Baseline G i/b recall is 0.796 (thinned; 0.775 all pairs), against
  0.970 on matte i/b in the same images.
  - The step − material G i/b misses carry 0.222 of the G i/b weight (thinned; 48 of 194 pairs).
  - **R-ADD dominates them: 0.78 of the missed weight**, which is 0.17 of all G i/b weight. These are shadows the material
    subtraction removes where a neutral additive term would make the step shadow-consistent, i.e. exactly H35's target.
  - The rest: R-ISD 0.08, R-WEAK 0.06, R-THIN 0.06.
- **So H35's constraints block it on its own target cases.**
  - The fitted S sits at its bound (the region's darkest 5 × 5 pixel) on up to 0.35 of surfaces: taiwei_cui_105 0.35,
    taiwei_cui_097 0.28, adke_neel_037 0.26.
  - Most surfaces release nothing.
  - **[hypothesis, not checked]** The darkest-pixel bound (or the shared-S / direction constraints) stops the release at
    the R-ADD misses. A per-miss check of which constraint fails would test this; it was not part of the plan and was not
    run.
- **H29 vs step − material** (G set, thinned):
  - G m conf_long 0.179 → 0.161, G i/b recall 0.796 → 0.789; D(0.25) −0.003 [−0.012, +0.015], not shown.
  - On glass-side m pairs H29 cuts confusion strongly: 0.366 → 0.096.
- **Loosen-only α (k = 1)** raised α on 6 of the 12 images (to 0.084–0.090).
  - It adds G m confusion (0.179 → 0.227; the 097 bands 0.76 → 0.86) for little recall (+0.005).
  - G set D(0.25): −0.007 [−0.027, +0.016].
  - Whole main set: −0.013 [−0.026, −0.003], worse than step − material. On all pairs the G-set point estimate is
    positive (+0.019) but its CI includes 0.
- **The 097 bands** (lightness-only glossy bands) are confused at 0.76 by step − material, the colour-blind failure on a
  glossy surface. No arm reduces it.
- **Strata (reported separately):**
  - glass-over-backing: i/b recall 1.00 (4); its 4 m pairs are all confused (1.00) under every arm.
  - glass-side: m conf_long 0.37 (SM), 0.10 (H29).
  - bare-metal: m conf_long 0.62 under every arm. H35 never touches it.
- **Caveats:**
  - 12 images; per-image n is small (G i/b per image 0–54 thinned).
  - Development data, and the frozen detector had run on these images before.
  - All CIs are descriptive.
