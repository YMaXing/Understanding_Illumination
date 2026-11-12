# Study 1e: per-image material tolerance (development data; descriptive what-if; nothing frozen)

Definitions: `study1e.py` docstring. Weight form (all pairs) for D; centre rule for class transitions.

## alpha per image (frozen 0.06)

| image | σ_ISD (°) | source | alpha k = 1 | alpha k = 1.5 |
|---|---|---|---|---|
| taiwei_cui_070 | 2.97 | pooled | 0.052 | 0.078 |
| taiwei_cui_075 | 7.01 | image | 0.090 | 0.090 |
| taiwei_cui_076 | 2.74 | image | 0.048 | 0.072 |
| taiwei_cui_079 | 1.55 | image | 0.040 | 0.041 |
| taiwei_cui_080 | 3.70 | image | 0.065 | 0.090 |
| taiwei_cui_082 | 5.51 | image | 0.090 | 0.090 |
| taiwei_cui_083 | 2.45 | image | 0.043 | 0.064 |
| taiwei_cui_084 | 6.36 | image | 0.090 | 0.090 |
| taiwei_cui_088 | 2.97 | pooled | 0.052 | 0.078 |
| taiwei_cui_090 | 5.36 | image | 0.090 | 0.090 |
| acharya_mrudula_039 | 1.42 | image | 0.040 | 0.040 |
| acharya_mrudula_079 | 2.97 | pooled | 0.052 | 0.078 |
| acharya_mrudula_101 | 2.13 | image | 0.040 | 0.056 |
| acharya_mrudula_103 | 1.05 | image | 0.040 | 0.040 |
| acharya_mrudula_112 | 2.97 | pooled | 0.052 | 0.078 |
| amir_adnan_023 | 0.95 | image | 0.040 | 0.040 |
| amir_adnan_096 | 2.97 | pooled | 0.052 | 0.078 |
| baskar_akilan_047 | 2.31 | image | 0.040 | 0.061 |
| baskar_akilan_068 | 2.38 | image | 0.042 | 0.063 |
| baskar_akilan_076 | 1.90 | image | 0.040 | 0.050 |
| baskar_akilan_099 | 2.50 | image | 0.044 | 0.066 |
| gade_surabhi_003 | 3.18 | image | 0.056 | 0.083 |
| gade_surabhi_046 | 4.05 | image | 0.071 | 0.090 |
| visaria_keval_017 | 0.84 | image | 0.040 | 0.040 |
| visaria_keval_076 | 5.36 | image | 0.090 | 0.090 |

## Blast radius: frozen material-edge pixels added / removed (SM detector at the image's alpha)

| arm | images changed | px added | px removed | frozen material px | largest change (image: added / removed) |
|---|---|---|---|---|---|
| k 1.0, loosen | 7 | 11753 | 26895 | 100298 | taiwei_cui_075: 4592 / 8591 |
| k 1.0, tighten | 18 | 48705 | 23317 | 200969 | visaria_keval_017: 6349 / 3293 |
| k 1.0, both | 25 | 60458 | 50212 | 301267 | taiwei_cui_075: 4592 / 8591 |
| k 1.5, loosen | 18 | 21368 | 43969 | 205493 | taiwei_cui_075: 4592 / 8591 |
| k 1.5, tighten | 7 | 27693 | 12423 | 95774 | visaria_keval_017: 6349 / 3293 |
| k 1.5, both | 25 | 49061 | 56392 | 301267 | taiwei_cui_075: 4592 / 8591 |

## Class transitions (centre rule, SM_alpha vs frozen step − material)

| arm | recall misses recovered (by frozen class) | i+b newly missed | precision confusions fixed (by frozen class) | m newly confused |
|---|---|---|---|---|
| k 1.0, loosen | 21: R-ADD 19, R-COINC 1, R-ISD 1 | 0 | 0:  | 11 |
| k 1.0, tighten | 0:  | 11 | 21: P-COLOURBLIND 8, P-GATING 4, unclassified / needs review 3, P-FAR 3, P-OFFSET 2, P-DARK 1 | 5 |
| k 1.0, both | 21: R-ADD 19, R-COINC 1, R-ISD 1 | 11 | 21: P-COLOURBLIND 8, P-GATING 4, unclassified / needs review 3, P-FAR 3, P-OFFSET 2, P-DARK 1 | 16 |
| k 1.5, loosen | 26: R-ADD 20, R-COINC 5, R-ISD 1 | 1 | 4: unclassified / needs review 2, P-SEAM 2 | 19 |
| k 1.5, tighten | 0:  | 8 | 13: P-COLOURBLIND 5, P-GATING 3, P-OFFSET 2, unclassified / needs review 1, P-FAR 1, P-DARK 1 | 2 |
| k 1.5, both | 26: R-ADD 20, R-COINC 5, R-ISD 1 | 9 | 17: P-COLOURBLIND 5, unclassified / needs review 3, P-GATING 3, P-OFFSET 2, P-SEAM 2, P-FAR 1, P-DARK 1 | 21 |

## Decision statistics (weight form; D(λ) [CI]; 084 alone: point values only)

| arm | comparison | scope | Δrecall | Δconf_long | D(0.25) | D(0.5) |
|---|---|---|---|---|---|---|
| k 1.0, loosen | SM_alpha vs SM | pooled | +0.0152 | +0.0138 | +0.0118 [-0.0056, +0.0387] | +0.0083 [-0.0120, +0.0357] |
| k 1.0, loosen | SM_alpha vs SM | pooled without 084 | +0.0013 | +0.0130 | -0.0019 [-0.0067, +0.0019] | -0.0052 [-0.0144, +0.0009] |
| k 1.0, loosen | SM_alpha vs SM | 084 | +0.1649 | +0.0236 | +0.1590 | +0.1531 |
| k 1.0, loosen | H29_alpha + V2 vs SM | pooled | -0.0232 | -0.2277 | +0.0337 [+0.0059, +0.0571] ✓ | +0.0906 [+0.0500, +0.1274] ✓ |
| k 1.0, loosen | H29_alpha + V2 vs SM | pooled without 084 | -0.0283 | -0.2293 | +0.0291 [+0.0017, +0.0535] ✓ | +0.0864 [+0.0427, +0.1272] ✓ |
| k 1.0, loosen | H29_alpha + V2 vs SM | 084 | +0.0311 | -0.2085 | +0.0832 | +0.1354 |
| k 1.0, loosen | H29_alpha + V2 vs H29 + V2 | pooled | +0.0092 | +0.0064 | +0.0076 [-0.0043, +0.0222] | +0.0060 [-0.0075, +0.0212] |
| k 1.0, loosen | H29_alpha + V2 vs H29 + V2 | pooled without 084 | +0.0026 | +0.0069 | +0.0009 [-0.0058, +0.0094] | -0.0008 [-0.0092, +0.0081] |
| k 1.0, loosen | H29_alpha + V2 vs H29 + V2 | 084 | +0.0805 | +0.0002 | +0.0805 | +0.0804 |
| k 1.0, tighten | SM_alpha vs SM | pooled | -0.0071 | -0.0685 | +0.0100 [-0.0026, +0.0220] | +0.0271 [+0.0069, +0.0473] ✓ |
| k 1.0, tighten | SM_alpha vs SM | pooled without 084 | -0.0078 | -0.0743 | +0.0108 [-0.0025, +0.0234] | +0.0293 [+0.0071, +0.0497] ✓ |
| k 1.0, tighten | SM_alpha vs SM | 084 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| k 1.0, tighten | H29_alpha + V2 vs SM | pooled | -0.0386 | -0.2519 | +0.0244 [-0.0072, +0.0524] | +0.0873 [+0.0422, +0.1308] ✓ |
| k 1.0, tighten | H29_alpha + V2 vs SM | pooled without 084 | -0.0376 | -0.2555 | +0.0263 [-0.0070, +0.0563] | +0.0901 [+0.0405, +0.1369] ✓ |
| k 1.0, tighten | H29_alpha + V2 vs SM | 084 | -0.0494 | -0.2086 | +0.0028 | +0.0549 |
| k 1.0, tighten | H29_alpha + V2 vs H29 + V2 | pooled | -0.0062 | -0.0178 | -0.0017 [-0.0102, +0.0062] | +0.0027 [-0.0089, +0.0145] |
| k 1.0, tighten | H29_alpha + V2 vs H29 + V2 | pooled without 084 | -0.0067 | -0.0193 | -0.0019 [-0.0112, +0.0069] | +0.0029 [-0.0096, +0.0155] |
| k 1.0, tighten | H29_alpha + V2 vs H29 + V2 | 084 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| k 1.0, both | SM_alpha vs SM | pooled | +0.0081 | -0.0548 | +0.0218 [-0.0026, +0.0514] | +0.0355 [+0.0038, +0.0678] ✓ |
| k 1.0, both | SM_alpha vs SM | pooled without 084 | -0.0065 | -0.0613 | +0.0088 [-0.0066, +0.0235] | +0.0242 [-0.0034, +0.0481] |
| k 1.0, both | SM_alpha vs SM | 084 | +0.1649 | +0.0236 | +0.1590 | +0.1531 |
| k 1.0, both | H29_alpha + V2 vs SM | pooled | -0.0294 | -0.2455 | +0.0320 [-0.0008, +0.0602] | +0.0934 [+0.0463, +0.1368] ✓ |
| k 1.0, both | H29_alpha + V2 vs SM | pooled without 084 | -0.0350 | -0.2486 | +0.0271 [-0.0045, +0.0566] | +0.0893 [+0.0392, +0.1364] ✓ |
| k 1.0, both | H29_alpha + V2 vs SM | 084 | +0.0311 | -0.2085 | +0.0832 | +0.1354 |
| k 1.0, both | H29_alpha + V2 vs H29 + V2 | pooled | +0.0031 | -0.0114 | +0.0059 [-0.0099, +0.0236] | +0.0088 [-0.0097, +0.0279] |
| k 1.0, both | H29_alpha + V2 vs H29 + V2 | pooled without 084 | -0.0041 | -0.0124 | -0.0010 [-0.0125, +0.0123] | +0.0021 [-0.0133, +0.0190] |
| k 1.0, both | H29_alpha + V2 vs H29 + V2 | 084 | +0.0805 | +0.0002 | +0.0805 | +0.0804 |
| k 1.5, loosen | SM_alpha vs SM | pooled | +0.0182 | +0.0134 | +0.0148 [-0.0051, +0.0423] | +0.0115 [-0.0107, +0.0388] |
| k 1.5, loosen | SM_alpha vs SM | pooled without 084 | +0.0046 | +0.0126 | +0.0014 [-0.0069, +0.0130] | -0.0017 [-0.0136, +0.0109] |
| k 1.5, loosen | SM_alpha vs SM | 084 | +0.1649 | +0.0236 | +0.1590 | +0.1531 |
| k 1.5, loosen | H29_alpha + V2 vs SM | pooled | -0.0258 | -0.2239 | +0.0302 [+0.0020, +0.0555] ✓ | +0.0861 [+0.0441, +0.1250] ✓ |
| k 1.5, loosen | H29_alpha + V2 vs SM | pooled without 084 | -0.0311 | -0.2252 | +0.0252 [-0.0031, +0.0505] | +0.0815 [+0.0362, +0.1233] ✓ |
| k 1.5, loosen | H29_alpha + V2 vs SM | 084 | +0.0311 | -0.2085 | +0.0832 | +0.1354 |
| k 1.5, loosen | H29_alpha + V2 vs H29 + V2 | pooled | +0.0066 | +0.0102 | +0.0041 [-0.0101, +0.0198] | +0.0015 [-0.0149, +0.0181] |
| k 1.5, loosen | H29_alpha + V2 vs H29 + V2 | pooled without 084 | -0.0002 | +0.0110 | -0.0030 [-0.0121, +0.0064] | -0.0057 [-0.0172, +0.0052] |
| k 1.5, loosen | H29_alpha + V2 vs H29 + V2 | 084 | +0.0805 | +0.0002 | +0.0805 | +0.0804 |
| k 1.5, tighten | SM_alpha vs SM | pooled | -0.0062 | -0.0294 | +0.0012 [-0.0087, +0.0114] | +0.0086 [-0.0048, +0.0260] |
| k 1.5, tighten | SM_alpha vs SM | pooled without 084 | -0.0067 | -0.0319 | +0.0012 [-0.0093, +0.0124] | +0.0092 [-0.0048, +0.0286] |
| k 1.5, tighten | SM_alpha vs SM | 084 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| k 1.5, tighten | H29_alpha + V2 vs SM | pooled | -0.0359 | -0.2381 | +0.0236 [-0.0066, +0.0495] | +0.0831 [+0.0396, +0.1233] ✓ |
| k 1.5, tighten | H29_alpha + V2 vs SM | pooled without 084 | -0.0347 | -0.2406 | +0.0255 [-0.0067, +0.0545] | +0.0856 [+0.0393, +0.1310] ✓ |
| k 1.5, tighten | H29_alpha + V2 vs SM | 084 | -0.0494 | -0.2086 | +0.0028 | +0.0549 |
| k 1.5, tighten | H29_alpha + V2 vs H29 + V2 | pooled | -0.0035 | -0.0040 | -0.0025 [-0.0088, +0.0026] | -0.0015 [-0.0099, +0.0064] |
| k 1.5, tighten | H29_alpha + V2 vs H29 + V2 | pooled without 084 | -0.0038 | -0.0044 | -0.0027 [-0.0090, +0.0029] | -0.0016 [-0.0102, +0.0071] |
| k 1.5, tighten | H29_alpha + V2 vs H29 + V2 | 084 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| k 1.5, both | SM_alpha vs SM | pooled | +0.0120 | -0.0160 | +0.0160 [-0.0075, +0.0467] | +0.0200 [-0.0075, +0.0530] |
| k 1.5, both | SM_alpha vs SM | pooled without 084 | -0.0022 | -0.0193 | +0.0027 [-0.0115, +0.0197] | +0.0075 [-0.0129, +0.0315] |
| k 1.5, both | SM_alpha vs SM | 084 | +0.1649 | +0.0236 | +0.1590 | +0.1531 |
| k 1.5, both | H29_alpha + V2 vs SM | pooled | -0.0293 | -0.2279 | +0.0277 [-0.0046, +0.0554] | +0.0847 [+0.0390, +0.1271] ✓ |
| k 1.5, both | H29_alpha + V2 vs SM | pooled without 084 | -0.0349 | -0.2296 | +0.0225 [-0.0088, +0.0504] | +0.0799 [+0.0313, +0.1267] ✓ |
| k 1.5, both | H29_alpha + V2 vs SM | 084 | +0.0311 | -0.2085 | +0.0832 | +0.1354 |
| k 1.5, both | H29_alpha + V2 vs H29 + V2 | pooled | +0.0031 | +0.0061 | +0.0016 [-0.0141, +0.0188] | +0.0001 [-0.0179, +0.0188] |
| k 1.5, both | H29_alpha + V2 vs H29 + V2 | pooled without 084 | -0.0040 | +0.0066 | -0.0057 [-0.0167, +0.0064] | -0.0074 [-0.0218, +0.0074] |
| k 1.5, both | H29_alpha + V2 vs H29 + V2 | 084 | +0.0805 | +0.0002 | +0.0805 | +0.0804 |

## Recall by |dpar| bin, R-ISD recovered, confusion and harm by class (SM_alpha vs SM; weight form)

| arm | scope | \|dpar\| 0–1: Δ relaxed | \|dpar\| 1–2: Δ relaxed | \|dpar\| 2–3: Δ relaxed | \|dpar\| 3–4: Δ relaxed | \|dpar\| 4–∞: Δ relaxed | R-ISD recovered (centre / weight) | weight harm (all m) | harm by class: fixed / new |
|---|---|---|---|---|---|---|---|---|---|
| k 1.0, loosen | pooled | +0.000 | +0.000 | +0.003 | +0.028 | +0.014 | 1 / 1 of 5 | 0.361 → 0.373 | P-SEAM 1 / 0; not a frozen confusion 0 / 9 |
| k 1.0, loosen | pooled without 084 | +0.000 | +0.000 | +0.000 | +0.003 | +0.000 | 1 / 1 of 5 | 0.387 → 0.398 | P-SEAM 1 / 0; not a frozen confusion 0 / 7 |
| k 1.0, loosen | 084 | +0.000 | +0.000 | +0.052 | +0.189 | +0.239 | 0 / 0 of 0 | 0.055 → 0.082 | not a frozen confusion 0 / 2 |
| k 1.0, tighten | pooled | +0.000 | -0.020 | -0.007 | -0.008 | +0.000 | 0 / 0 of 5 | 0.361 → 0.326 | P-COLOURBLIND 4 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 2 / 0; P-OFFSET 2 / 0; P-PATCH 1 / 0; P-SEAM 3 / 0; not a frozen confusion 3 / 2; unclassified / needs review 1 / 0 |
| k 1.0, tighten | pooled without 084 | +0.000 | -0.020 | -0.007 | -0.009 | +0.000 | 0 / 0 of 5 | 0.387 → 0.349 | P-COLOURBLIND 4 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 2 / 0; P-OFFSET 2 / 0; P-PATCH 1 / 0; P-SEAM 3 / 0; not a frozen confusion 3 / 2; unclassified / needs review 1 / 0 |
| k 1.0, tighten | 084 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 0 of 0 | 0.055 → 0.055 | none |
| k 1.0, both | pooled | +0.000 | -0.020 | -0.004 | +0.021 | +0.014 | 1 / 1 of 5 | 0.361 → 0.338 | P-COLOURBLIND 4 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 2 / 0; P-OFFSET 2 / 0; P-PATCH 1 / 0; P-SEAM 4 / 0; not a frozen confusion 3 / 11; unclassified / needs review 1 / 0 |
| k 1.0, both | pooled without 084 | +0.000 | -0.020 | -0.007 | -0.006 | +0.000 | 1 / 1 of 5 | 0.387 → 0.360 | P-COLOURBLIND 4 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 2 / 0; P-OFFSET 2 / 0; P-PATCH 1 / 0; P-SEAM 4 / 0; not a frozen confusion 3 / 9; unclassified / needs review 1 / 0 |
| k 1.0, both | 084 | +0.000 | +0.000 | +0.052 | +0.189 | +0.239 | 0 / 0 of 0 | 0.055 → 0.082 | not a frozen confusion 0 / 2 |
| k 1.5, loosen | pooled | +0.133 | +0.000 | -0.000 | +0.028 | +0.014 | 1 / 1 of 5 | 0.361 → 0.376 | P-SEAM 1 / 0; not a frozen confusion 0 / 14; unclassified / needs review 2 / 0 |
| k 1.5, loosen | pooled without 084 | +0.133 | +0.000 | -0.003 | +0.003 | +0.000 | 1 / 1 of 5 | 0.387 → 0.400 | P-SEAM 1 / 0; not a frozen confusion 0 / 12; unclassified / needs review 2 / 0 |
| k 1.5, loosen | 084 | +0.000 | +0.000 | +0.052 | +0.189 | +0.239 | 0 / 0 of 0 | 0.055 → 0.082 | not a frozen confusion 0 / 2 |
| k 1.5, tighten | pooled | +0.000 | -0.020 | -0.003 | -0.008 | +0.000 | 0 / 0 of 5 | 0.361 → 0.332 | P-COLOURBLIND 3 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 1 / 0; P-OFFSET 2 / 0; P-SEAM 3 / 0; not a frozen confusion 1 / 0 |
| k 1.5, tighten | pooled without 084 | +0.000 | -0.020 | -0.004 | -0.009 | +0.000 | 0 / 0 of 5 | 0.387 → 0.355 | P-COLOURBLIND 3 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 1 / 0; P-OFFSET 2 / 0; P-SEAM 3 / 0; not a frozen confusion 1 / 0 |
| k 1.5, tighten | 084 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0 / 0 of 0 | 0.055 → 0.055 | none |
| k 1.5, both | pooled | +0.133 | -0.020 | -0.004 | +0.021 | +0.014 | 1 / 1 of 5 | 0.361 → 0.347 | P-COLOURBLIND 3 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 1 / 0; P-OFFSET 2 / 0; P-SEAM 4 / 0; not a frozen confusion 1 / 14; unclassified / needs review 2 / 0 |
| k 1.5, both | pooled without 084 | +0.133 | -0.020 | -0.007 | -0.006 | +0.000 | 1 / 1 of 5 | 0.387 → 0.369 | P-COLOURBLIND 3 / 0; P-DARK 1 / 0; P-FAR 1 / 0; P-GATING 1 / 0; P-OFFSET 2 / 0; P-SEAM 4 / 0; not a frozen confusion 1 / 12; unclassified / needs review 2 / 0 |
| k 1.5, both | 084 | +0.000 | +0.000 | +0.052 | +0.189 | +0.239 | 0 / 0 of 0 | 0.055 → 0.082 | not a frozen confusion 0 / 2 |

## Reading (2026-11-12; development data; descriptive what-if; nothing frozen)

- **alpha per image:** tan(k σ_ISD), clipped to [0.04, 0.09].
  - At k = 1: 7 images loosen (075, 080, 082, 084, 090, gade_surabhi_046, visaria_keval_076); 18 tighten.
  - At k = 1.5: 18 images loosen, 7 tighten.
  - **Blast radius:** the changed pixels (added + removed) total about 36–38% of the frozen material pixels in the
    affected images (k 1: loosen 38,648 of 100,298; tighten 72,022 of 200,969). The largest changes are 075
    (+4,592 / −8,591 px) and visaria_keval_017 (+6,349 / −3,293).
- **Loosen-only works on 084 and nowhere else.**
  - On step − material, 084 gains +0.165 weight recall: 19 R-ADD misses recovered, for +0.024 confusion.
  - Without 084, D(0.25) is −0.002 (k 1) or +0.001 (k 1.5), and weight harm rises slightly (0.387 → 0.398 / 0.400,
    up to 12 new harmful m pairs).
  - R-ISD: 1 of 5 recovered.
- **Tighten-only trims confusions at a small recall cost.**
  - k 1 on step − material: Δrecall −0.007, Δconf −0.069. D(0.25) +0.010 [−0.003, +0.022]; D(0.5) +0.027 ✓.
  - It fixes 21 frozen confusions (P-COLOURBLIND 8, P-GATING 4, …) and loses 11 i+b pairs (centre rule).
- **On top of H29 + V2, the tolerance adds little outside 084.**
  - Best total: H29 at α (k 1, loosen) + V2 vs step − material, D(0.25) +0.034 [+0.006, +0.057] ✓. Without 084:
    +0.029 [+0.002, +0.054] ✓.
  - But the increment over H29 + V2 is +0.008 [−0.004, +0.022] pooled, and +0.001 without 084. It is a one-image
    effect.
  - Tightening adds nothing on top of V2 (−0.002), because V2 already removes those confusions.
- **Reading:** the per-image tolerance is a second route to 084's R-ADD misses (a glossy surface, the H35 target),
  not a general improvement. Lean: keep it out of the colour-blind bundle. Carry loosen-only into Study 2 as a
  comparison arm for H35 (DESIGN.md).
- **Study 1b's z with per-image σ_ISD** (pair level, `z_auc.md`) is slightly *worse* as a ranking: pooled AUC 0.725 vs
  0.761.
  - Per-image σ rescales z image by image. That helps the rule's per-image decisions (V2's better D) but blurs the
    cross-image ranking that an AUC measures.
  - The loss is in the > 6° bin (0.78 → 0.66).
