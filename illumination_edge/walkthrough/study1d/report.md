# Study 1d: per-image ISD uncertainty and bias, rule variants, case checks (development data; descriptive)

Dev v2 + the 15. Definitions: `study1d.py` docstring. Weight form; all pairs; image-bootstrap CIs (2000, seed 0).

## (a) Per-image calibration from extended-continuation contours (degrees)

| image | set | contours | source | bias toward neutral (θ1) | bias across (θ2) | q68 of \|θ1 − bias\| | median own noise | σ_ISD (noise removed) |
|---|---|---|---|---|---|---|---|---|
| taiwei_cui_070 | dev | 1 | pooled | +1.47 | -0.27 | 3.01 | 0.38 | 2.97 |
| taiwei_cui_075 | dev | 5 | image | -0.20 | -0.83 | 7.22 | 1.69 | 7.01 |
| taiwei_cui_076 | dev | 21 | image | +1.65 | -1.21 | 2.78 | 0.48 | 2.74 |
| taiwei_cui_079 | dev | 4 | image | +0.37 | -7.46 | 1.99 | 1.24 | 1.55 |
| taiwei_cui_080 | dev | 7 | image | +1.77 | -1.61 | 3.76 | 0.68 | 3.70 |
| taiwei_cui_082 | dev | 6 | image | +1.53 | -2.59 | 5.52 | 0.39 | 5.51 |
| taiwei_cui_083 | dev | 33 | image | -0.33 | -0.64 | 2.50 | 0.45 | 2.45 |
| taiwei_cui_084 | dev | 14 | image | +6.32 | -2.15 | 6.37 | 0.44 | 6.36 |
| taiwei_cui_088 | dev | 1 | pooled | +1.47 | -0.27 | 3.01 | 2.14 | 2.97 |
| taiwei_cui_090 | dev | 18 | image | -1.02 | -1.63 | 5.42 | 0.81 | 5.36 |
| acharya_mrudula_039 | 15 | 9 | image | +2.39 | -0.29 | 1.54 | 0.59 | 1.42 |
| acharya_mrudula_079 | 15 | 2 | pooled | +1.47 | -0.27 | 3.01 | 1.81 | 2.97 |
| acharya_mrudula_101 | 15 | 6 | image | +1.41 | +3.25 | 2.15 | 0.35 | 2.13 |
| acharya_mrudula_103 | 15 | 5 | image | +2.97 | +0.41 | 1.30 | 0.76 | 1.05 |
| acharya_mrudula_112 | 15 | 1 | pooled | +1.47 | -0.27 | 3.01 | 0.35 | 2.97 |
| amir_adnan_023 | 15 | 8 | image | +2.12 | +0.23 | 1.00 | 0.31 | 0.95 |
| amir_adnan_096 | 15 | 2 | pooled | +1.47 | -0.27 | 3.01 | 0.91 | 2.97 |
| baskar_akilan_047 | 15 | 13 | image | +2.82 | -0.08 | 2.33 | 0.23 | 2.31 |
| baskar_akilan_068 | 15 | 10 | image | -0.58 | -0.14 | 2.50 | 0.75 | 2.38 |
| baskar_akilan_076 | 15 | 4 | image | +3.09 | -0.24 | 1.92 | 0.29 | 1.90 |
| baskar_akilan_099 | 15 | 6 | image | +1.84 | -0.76 | 2.59 | 0.65 | 2.50 |
| gade_surabhi_003 | 15 | 12 | image | -0.33 | +0.71 | 3.21 | 0.46 | 3.18 |
| gade_surabhi_046 | 15 | 20 | image | +0.14 | +0.10 | 4.11 | 0.73 | 4.05 |
| visaria_keval_017 | 15 | 19 | image | -0.86 | +1.05 | 0.91 | 0.35 | 0.84 |
| visaria_keval_076 | 15 | 16 | image | -0.26 | +0.37 | 5.38 | 0.47 | 5.36 |

Pooled fallback: bias +1.47 / -0.27, q68 3.01, σ_ISD 2.97. Constant used by V1: 1.80. Images on the fallback: 5.

## (b) Variants (H29 base; veto: extended continuation; (t, w) by LOIO, w grid [1, 2, 3, 4, 6])

V3's strongest-bin (|dpar| > 4) recall cost vs H29-only, pooled: 0.000 → V4 not run (threshold 0.03).

| variant | comparison | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |
|---|---|---|---|---|---|---|
| V1 | vs step − material | dev | -0.0173 | -0.1889 | +0.0300 [+0.0200, +0.0387] ✓; +0.0285 to +0.0352 | +0.0772 [+0.0648, +0.0894] ✓; +0.0733 to +0.0799 |
| V1 | vs step − material | the 15 | -0.0566 | -0.2979 | +0.0179 [-0.0642, +0.0699]; -0.0074 to +0.0427 | +0.0924 [-0.0257, +0.1700]; +0.0432 to +0.1207 |
| V1 | vs step − material | pooled | -0.0394 | -0.2567 | +0.0248 [-0.0191, +0.0580]; +0.0104 to +0.0390 | +0.0890 [+0.0241, +0.1452] ✓; +0.0595 to +0.1049 |
| V1 | vs H29-only | dev | -0.0116 | -0.0908 | +0.0112 [-0.0010, +0.0249]; +0.0083 to +0.0171 | +0.0339 [+0.0205, +0.0537] ✓; +0.0286 to +0.0402 |
| V1 | vs H29-only | the 15 | -0.0566 | -0.2747 | +0.0121 [-0.0710, +0.0656]; -0.0150 to +0.0366 | +0.0808 [-0.0387, +0.1642]; +0.0279 to +0.1084 |
| V1 | vs H29-only | pooled | -0.0369 | -0.2053 | +0.0144 [-0.0315, +0.0512]; -0.0021 to +0.0283 | +0.0657 [-0.0026, +0.1290]; +0.0319 to +0.0810 |
| V2 | vs step − material | dev | -0.0229 | -0.1939 | +0.0255 [+0.0114, +0.0390] ✓; +0.0226 to +0.0310 | +0.0740 [+0.0617, +0.0891] ✓; +0.0699 to +0.0785 |
| V2 | vs step − material | the 15 | -0.0398 | -0.2584 | +0.0248 [-0.0168, +0.0600]; +0.0122 to +0.0360 | +0.0894 [+0.0224, +0.1427] ✓; +0.0652 to +0.1030 |
| V2 | vs step − material | pooled | -0.0324 | -0.2341 | +0.0261 [+0.0002, +0.0489] ✓; +0.0184 to +0.0326 | +0.0846 [+0.0452, +0.1209] ✓; +0.0696 to +0.0924 |
| V2 | vs H29-only | dev | -0.0172 | -0.0959 | +0.0067 [-0.0082, +0.0219]; +0.0029 to +0.0129 | +0.0307 [+0.0150, +0.0521] ✓; +0.0255 to +0.0389 |
| V2 | vs H29-only | the 15 | -0.0398 | -0.2352 | +0.0190 [-0.0239, +0.0554]; +0.0056 to +0.0299 | +0.0778 [+0.0076, +0.1361] ✓; +0.0520 to +0.0908 |
| V2 | vs H29-only | pooled | -0.0299 | -0.1827 | +0.0157 [-0.0119, +0.0405]; +0.0071 to +0.0220 | +0.0614 [+0.0178, +0.1048] ✓; +0.0443 to +0.0685 |
| V3 | vs step − material | dev | -0.0122 | -0.1140 | +0.0163 [-0.0023, +0.0277]; +0.0125 to +0.0222 | +0.0448 [+0.0179, +0.0605] ✓; +0.0379 to +0.0509 |
| V3 | vs step − material | the 15 | -0.0030 | -0.0402 | +0.0070 [-0.0011, +0.0187]; +0.0030 to +0.0098 | +0.0171 [+0.0031, +0.0397] ✓; +0.0092 to +0.0231 |
| V3 | vs step − material | pooled | -0.0070 | -0.0681 | +0.0100 [+0.0010, +0.0200] ✓; +0.0077 to +0.0124 | +0.0270 [+0.0107, +0.0456] ✓; +0.0226 to +0.0325 |
| V3 | vs H29-only | dev | -0.0065 | -0.0159 | -0.0025 [-0.0181, +0.0055]; -0.0046 to +0.0031 | +0.0015 [-0.0154, +0.0115]; -0.0024 to +0.0072 |
| V3 | vs H29-only | the 15 | -0.0030 | -0.0171 | +0.0012 [-0.0038, +0.0077]; -0.0005 to +0.0031 | +0.0055 [-0.0016, +0.0167]; +0.0023 to +0.0078 |
| V3 | vs H29-only | pooled | -0.0045 | -0.0166 | -0.0004 [-0.0066, +0.0050]; -0.0015 to +0.0020 | +0.0038 [-0.0035, +0.0115]; +0.0018 to +0.0062 |
| V2g | vs step − material | dev | -0.0229 | -0.1939 | +0.0255 [+0.0114, +0.0390] ✓; +0.0226 to +0.0310 | +0.0740 [+0.0617, +0.0891] ✓; +0.0699 to +0.0785 |
| V2g | vs step − material | the 15 | -0.0337 | -0.1057 | -0.0072 [-0.0312, +0.0191]; -0.0150 to -0.0013 | +0.0192 [-0.0111, +0.0602]; +0.0064 to +0.0308 |
| V2g | vs step − material | pooled | -0.0290 | -0.1390 | +0.0058 [-0.0108, +0.0243]; +0.0019 to +0.0096 | +0.0405 [+0.0161, +0.0695] ✓; +0.0340 to +0.0505 |
| V2g | vs H29-only | dev | -0.0172 | -0.0959 | +0.0067 [-0.0082, +0.0219]; +0.0029 to +0.0129 | +0.0307 [+0.0150, +0.0521] ✓; +0.0255 to +0.0389 |
| V2g | vs H29-only | the 15 | -0.0337 | -0.0826 | -0.0130 [-0.0357, +0.0101]; -0.0185 to -0.0074 | +0.0076 [-0.0186, +0.0387]; -0.0005 to +0.0155 |
| V2g | vs H29-only | pooled | -0.0265 | -0.0876 | -0.0046 [-0.0195, +0.0114]; -0.0073 to -0.0010 | +0.0173 [-0.0006, +0.0386]; +0.0130 to +0.0229 |

Chosen (t, w): V1: (1.5, 3)×1, (1.5, 4)×22, (1.5, 6)×1, (2, 6)×1; V2: (0.5, 1)×2, (1, 4)×1, (1, 6)×22; V3: (3, 3)×1, (4, 3)×23, (4, 4)×1; V2g: (0.5, 1)×1, (1, 4)×1, (1, 6)×22, (2, 6)×1

### Recall cost by |dpar| bin and colour-blind harm removed

| variant | reference | scope | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i+b total | CB harm removed |
|---|---|---|---|---|---|---|---|---|---|
| V1 | H29-only | dev | 0.000 | 0.000 | 0.010 | 0.013 | 0.019 | 0.012 | 0.12 (19) |
| V1 | H29-only | the 15 | 0.164 | 0.062 | 0.049 | 0.022 | 0.119 | 0.057 | 0.38 (43) |
| V1 | H29-only | pooled | 0.147 | 0.041 | 0.032 | 0.017 | 0.093 | 0.037 | 0.34 (62) |
| V1 | SM | dev | 0.098 | 0.000 | 0.021 | 0.016 | 0.019 | 0.017 | 0.12 (19) |
| V1 | SM | the 15 | 0.164 | 0.062 | 0.049 | 0.022 | 0.119 | 0.057 | 0.38 (43) |
| V1 | SM | pooled | 0.157 | 0.041 | 0.036 | 0.019 | 0.093 | 0.039 | 0.34 (62) |
| V2 | H29-only | dev | 0.000 | 0.019 | 0.017 | 0.013 | 0.046 | 0.017 | 0.12 (19) |
| V2 | H29-only | the 15 | 0.131 | 0.106 | 0.025 | 0.019 | 0.050 | 0.040 | 0.47 (43) |
| V2 | H29-only | pooled | 0.118 | 0.077 | 0.021 | 0.016 | 0.049 | 0.030 | 0.41 (62) |
| V2 | SM | dev | 0.098 | 0.019 | 0.028 | 0.016 | 0.046 | 0.023 | 0.12 (19) |
| V2 | SM | the 15 | 0.131 | 0.106 | 0.025 | 0.019 | 0.050 | 0.040 | 0.47 (43) |
| V2 | SM | pooled | 0.127 | 0.077 | 0.026 | 0.018 | 0.049 | 0.032 | 0.41 (62) |
| V3 | H29-only | dev | 0.000 | 0.000 | 0.007 | 0.008 | 0.000 | 0.006 | 0.00 (19) |
| V3 | H29-only | the 15 | 0.048 | 0.007 | 0.000 | 0.000 | 0.000 | 0.003 | 0.00 (43) |
| V3 | H29-only | pooled | 0.043 | 0.005 | 0.003 | 0.004 | 0.000 | 0.005 | 0.00 (62) |
| V3 | SM | dev | 0.098 | 0.000 | 0.018 | 0.011 | 0.000 | 0.012 | 0.00 (19) |
| V3 | SM | the 15 | 0.048 | 0.007 | 0.000 | 0.000 | 0.000 | 0.003 | 0.00 (43) |
| V3 | SM | pooled | 0.053 | 0.005 | 0.008 | 0.006 | 0.000 | 0.007 | 0.00 (62) |
| V2g | H29-only | dev | 0.000 | 0.019 | 0.017 | 0.013 | 0.046 | 0.017 | 0.12 (19) |
| V2g | H29-only | the 15 | 0.131 | 0.106 | 0.025 | 0.019 | 0.011 | 0.034 | 0.11 (43) |
| V2g | H29-only | pooled | 0.118 | 0.077 | 0.021 | 0.016 | 0.020 | 0.026 | 0.12 (62) |
| V2g | SM | dev | 0.098 | 0.019 | 0.028 | 0.016 | 0.046 | 0.023 | 0.12 (19) |
| V2g | SM | the 15 | 0.131 | 0.106 | 0.025 | 0.019 | 0.011 | 0.034 | 0.11 (43) |
| V2g | SM | pooled | 0.127 | 0.077 | 0.026 | 0.018 | 0.020 | 0.029 | 0.12 (62) |

**V2g vs V2 (declared rule):** D(0.25) lower bound vs step − material: V2 +0.0002, V2g -0.0108; colour-blind harm removed: V2 0.41, V2g 0.12 (drop +0.29). **Chosen: V2.**

**Bundle variant carried forward:** H29 + V2.

## (c) Case checks

### Recall losses

**visaria_keval_076**: ISD-to-neutral angle (pair medians) 6.6° [5.5, 8.1]; calibration 16 contours (image): bias θ1 -0.26°, θ2 +0.37°, q68 5.38°, σ_ISD 5.36°.

| pair | type | \|dpar\| | pair p / z (1b) | lost under | contour (n px) | contour p (V1 / V3) | contour z V1 / V2 / V3 | contour θ1 − bias (°) | rank of \|θ1 − bias\| among calibration | local ISD vs image median ISD (°) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1794270219305 | i | 3.11 | +0.60 / +1.3 | V1 | 587 (163) | +0.72 / +0.74 | +2.8 / +0.3 / +0.3 | +5.12 | 0.56 | 0.29 |
| 1794270223032 | i | 2.77 | +0.45 / -0.5 | V1 | 587 (163) | +0.72 / +0.74 | +2.8 / +0.3 / +0.3 | +5.12 | 0.56 | 0.29 |
| 1794270230901 | i | 3.73 | +0.71 / +3.4 | V1 | 587 (163) | +0.72 / +0.74 | +2.8 / +0.3 / +0.3 | +5.12 | 0.56 | 0.29 |
| 1794270367186 | i | 1.84 | +0.82 / +5.9 | V1, V2, V2g | 1257 (18) | +0.89 / +0.90 | +7.0 / +0.4 / +0.4 | +5.29 | 0.69 | 0.80 |
| 1794270368727 | i | 2.05 | +0.87 / +6.6 | V1, V2, V2g | 1194 (61) | +0.96 / +0.96 | +8.8 / +0.5 / +0.5 | +5.68 | 0.69 | 0.76 |
| 1794270373833 | i | 1.83 | +0.85 / +6.9 | V1, V2, V2g | 1277 (15) | +0.88 / +0.89 | +7.7 / +0.4 / +0.4 | +5.21 | 0.56 | 0.77 |
| 1794270378213 | i | 2.07 | +0.86 / +2.8 | V1 | 1198 (71) | +0.81 / +0.82 | +4.4 / +0.3 / +0.4 | +4.89 | 0.56 | 0.69 |
| 1794270379871 | i | 2.09 | +0.76 / +3.7 | V1 | 1198 (71) | +0.81 / +0.82 | +4.4 / +0.3 / +0.4 | +4.89 | 0.56 | 0.69 |
| 1794270382789 | i | 2.12 | +0.79 / +4.8 | V1 | 1264 (24) | +0.76 / +0.78 | +1.8 / +0.3 / +0.3 | +4.59 | 0.50 | 0.74 |
| 1794270384042 | i | 2.09 | +0.80 / +5.6 | V1 | 1323 (31) | +0.77 / +0.79 | +4.0 / +0.3 / +0.3 | +4.65 | 0.50 | 0.75 |
| 1794270627670 | i | 2.65 | +0.97 / +15.2 | V1 | 1319 (29) | +0.71 / +0.73 | +1.7 / +0.2 / +0.3 | +4.45 | 0.44 | 0.57 |
| 1794270652226 | b | 0.78 | -4.50 / -3.8 | V1 | 895 (15) | +0.77 / +0.78 | +3.6 / +0.3 / +0.3 | +5.11 | 0.56 | 0.14 |
| 1794270813791 | b | 0.13 | -4.96 / -4.4 | V1, V2, V2g | 309 (55) | +0.86 / +0.88 | +4.3 / +0.5 / +0.5 | +6.49 | 0.75 | 0.80 |
| 1794270955342 | b | 0.21 | -7.51 / -3.4 | V1, V2, V3, V2g | 673 (17) | +0.75 / +0.78 | +2.4 / +0.3 / +0.4 | +5.11 | 0.56 | 0.02 |
| 1794270957144 | b | 0.18 | +11.68 / +4.4 | V1 | 676 (34) | +0.77 / +0.79 | +2.9 / +0.3 / +0.4 | +5.26 | 0.62 | 0.09 |
| 1794270960874 | b | 0.49 | +5.16 / +4.1 | V1, V2, V2g | 674 (20) | +1.03 / +1.04 | +4.5 / +0.6 / +0.7 | +6.94 | 0.81 | 0.08 |

**amir_adnan_096**: ISD-to-neutral angle (pair medians) 3.0° [2.8, 3.4]; calibration 2 contours (pooled): bias θ1 +1.47°, θ2 -0.27°, q68 3.01°, σ_ISD 2.97°.

| pair | type | \|dpar\| | pair p / z (1b) | lost under | contour (n px) | contour p (V1 / V3) | contour z V1 / V2 / V3 | contour θ1 − bias (°) | rank of \|θ1 − bias\| among calibration | local ISD vs image median ISD (°) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1794284385650 | i | 5.22 | +0.19 / -0.3 | V1 | 82 (282) | +0.68 / +0.35 | +1.0 / +0.2 / -0.1 | +0.44 | 0.50 | 0.49 |
| 1794284391349 | i | 5.37 | +0.42 / -0.2 | V1 | 82 (282) | +0.68 / +0.35 | +1.0 / +0.2 / -0.1 | +0.44 | 0.50 | 0.49 |
| 1794284396167 | i | 5.06 | +0.32 / -0.2 | V1 | 82 (282) | +0.68 / +0.35 | +1.0 / +0.2 / -0.1 | +0.44 | 0.50 | 0.49 |
| 1794284470382 | i | 5.19 | +0.60 / +0.3 | V1 | 82 (282) | +0.68 / +0.35 | +1.0 / +0.2 / -0.1 | +0.44 | 0.50 | 0.49 |

### Gains: which confusions the rule removes (H29 + best variant vs H29-only; also V1)

**baskar_akilan_047**

| variant | m pairs un-relaxed | by primary class | flags among them (P-FOLD-SHADING?, P-PARALLEL, P-LABEL?, LAP-FP?) | weight-harmful under H29 |
|---|---|---|---|---|
| V1 | 34 | P-SEAM 15, P-COLOURBLIND 10, P-FAR 6, P-GATING 2, P-PATCH 1 | {'P-LABEL?': 3, 'P-FOLD-SHADING?': 2} | 17 |
| V2 | 19 | P-SEAM 8, P-COLOURBLIND 8, P-GATING 2, P-PATCH 1 | {'P-LABEL?': 3, 'P-FOLD-SHADING?': 1} | 10 |

**acharya_mrudula_039**

| variant | m pairs un-relaxed | by primary class | flags among them (P-FOLD-SHADING?, P-PARALLEL, P-LABEL?, LAP-FP?) | weight-harmful under H29 |
|---|---|---|---|---|
| V1 | 16 | P-COLOURBLIND 9, P-SEAM 5, P-OFFSET 2 | {'P-LABEL?': 2, 'P-FOLD-SHADING?': 1} | 15 |
| V2 | 18 | P-COLOURBLIND 11, P-SEAM 5, P-OFFSET 2 | {'P-LABEL?': 2, 'P-FOLD-SHADING?': 1} | 17 |


## Reading (2026-11-12; development data, descriptive; nothing frozen)

- **(a) Calibration.**
  - 20 of 25 images have ≥ 3 extended-continuation contours; 5 use the pooled fallback.
  - After removing noise, the per-image σ_ISD ranges from 0.8° to 7.0° (pooled 3.0°), against V1's constant 1.8°.
  - Shadow step directions sit on average **+1.5° toward neutral** of the ViT ISD (pooled median bias). The largest is
    084 at +6.3°.
- **(b) Variants (H29 base, extended-continuation veto, LOIO).**
  - **V2 (per-image σ_ISD) is best.** Pooled vs step − material:
    - D(0.25) +0.0261 [+0.0002, +0.0489] ✓ (LOO +0.018 to +0.033); D(0.5) +0.085 ✓.
    - On the 15 alone, +0.025 [−0.017, +0.060]; dev +0.026 ✓.
    - Vs H29-only: D(0.25) +0.016 [−0.012, +0.041]; D(0.5) +0.061 ✓.
    - It removes 0.41 of the colour-blind weight-rule harm (dev 0.12, the 15 0.47).
    - Recall cost 0.030. By |dpar| bin: 0.12 in 0–1, 0.08 in 1–2, ≤ 0.02 in 2–4, 0.05 above 4.
  - **V1 with the wider w grid** (w = 4 on 22 folds): D(0.25) +0.025 [−0.019, +0.058]. Same as Study 1c.
  - **V3 (bias correction) removes the effect.**
    - Rotating the ISD by the image bias moves it toward neutral, so colour-blind pairs stop standing out.
    - LOIO then picks t = 4 (nearly off): colour-blind harm removed 0.00, D(0.25) vs H29-only −0.000.
    - The +1.5° bias looks like part of the shadow physics (ambient / sheen toward neutral), not an ISD error to remove.
  - **V4 was not run.** The pre-declared gate (V3's strongest-bin cost > 0.03) was not met, because V3 is nearly off.
  - **[flag]** V2's strongest-bin cost is 0.049. A strong-step guard on V2 would be a new, not pre-declared variant.
- **(c) Recall losses: not a local ISD-map error.**
  - **visaria_keval_076:** this image's shadows scatter widely around the ISD (q68 5.4°), and the ISD is only 6.6° from
    neutral.
    - The lost contours sit +4.5° to +6.9° from the image bias. That is typical of its own calibration contours
      (rank 0.44–0.81), and the local ISD agrees with the image median to within 0.8°.
    - V1's 1.8° made them look neutral (z +1.7 to +8.8). V2 (σ 5.4°) brings z to about +0.3, and the losses fall from
      16 pairs to 6.
  - **amir_adnan_096:** the ISD is 3.0° from neutral and the image has only 2 calibration contours (pooled fallback).
    - Its strong shadows (|dpar| ≈ 5.2) lie on one 282-px contour with p 0.68. A 0.44° deviation moves p a lot when
      the ISD is only 3° from neutral.
    - V2 (z +0.2) recovers all 4 pairs.
  - **Both are calibration problems** (spread too small, or ISD close to neutral), not map errors. Per-image σ fixes
    most of them.
- **(c) Gains are mostly real colour-blind and seam confusions.**
  - **baskar_akilan_047** (V2: 19 m pairs no longer relaxed): P-SEAM 8, P-COLOURBLIND 8, P-GATING 2, P-PATCH 1.
    4 carry label-semantics flags (P-LABEL? 3, P-FOLD-SHADING? 1).
  - **acharya_mrudula_039** (V2: 18): P-COLOURBLIND 11, P-SEAM 5, P-OFFSET 2. Flags: P-LABEL? 2, P-FOLD-SHADING? 1.
  - About 1 in 6 of these gains sit on flagged label semantics. Neutral-looking seams (dark joints) are removed along
    with colour-blind edges.
