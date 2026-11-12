# Study 1c: calibration, extended continuation, texture retest, structured rule (development data; descriptive)

Dev v2 + the 15. Definitions: `study1c.py` docstring. Cue AUCs: i vs P-COLOURBLIND, sat_touch excluded, image-bootstrap CI.

## 1. Shadow-step calibration (per image)

| image | set | calibration contours: M only / z only / both | s_cal | oracle (i pairs) | s_cal / oracle | s75 / oracle |
|---|---|---|---|---|---|---|
| taiwei_cui_070 | dev | 1 / 0 / 0 | 1.13 | 3.33 | 0.34 | 0.59 |
| taiwei_cui_075 | dev | 3 / 29 / 0 | 2.99 | 3.22 | 0.93 | 0.82 |
| taiwei_cui_076 | dev | 16 / 12 / 0 | 3.09 | 3.12 | 0.99 | 0.78 |
| taiwei_cui_079 | dev | 2 / 0 / 0 | 1.64 | 2.97 | 0.55 | 0.68 |
| taiwei_cui_080 | dev | 2 / 29 / 0 | 2.8 | 2.96 | 0.95 | 0.81 |
| taiwei_cui_082 | dev | 4 / 4 / 0 | 2.23 | 2.34 | 0.95 | 0.99 |
| taiwei_cui_083 | dev | 19 / 18 / 13 | 2.38 | 2.58 | 0.92 | 0.83 |
| taiwei_cui_084 | dev | 8 / 5 / 0 | 2.21 | 3.31 | 0.67 | 0.71 |
| taiwei_cui_088 | dev | 0 / 7 / 0 | 2.88 | 2.85 | 1.01 | 0.78 |
| taiwei_cui_090 | dev | 2 / 39 / 5 | 2.83 | 3.5 | 0.81 | 0.79 |
| baskar_akilan_099 | 15 | 4 / 0 / 0 | 1.43 | 2.14 | 0.67 | 0.83 |
| baskar_akilan_068 | 15 | 6 / 0 / 0 | 3.38 | 2.89 | 1.17 | 0.99 |
| acharya_mrudula_103 | 15 | 2 / 30 / 0 | 2.19 | 2.9 | 0.76 | 0.88 |
| acharya_mrudula_112 | 15 | 0 / 0 / 0 | None | 3.39 | – | 0.88 |
| visaria_keval_076 | 15 | 10 / 17 / 4 | 2.33 | 1.93 | 1.21 | 1.19 |
| acharya_mrudula_079 | 15 | 0 / 32 / 0 | 2.53 | 2.66 | 0.95 | 0.98 |
| gade_surabhi_046 | 15 | 16 / 0 / 0 | 1.44 | 1.07 | 1.34 | 1.95 |
| gade_surabhi_003 | 15 | 2 / 28 / 6 | 3.1 | 3.2 | 0.97 | 1.02 |
| acharya_mrudula_039 | 15 | 1 / 8 / 1 | 3.14 | 3.08 | 1.02 | 0.91 |
| acharya_mrudula_101 | 15 | 5 / 7 / 0 | 2.31 | 2.52 | 0.92 | 1.01 |
| baskar_akilan_047 | 15 | 9 / 0 / 0 | 2.33 | 3.43 | 0.68 | 0.96 |
| baskar_akilan_076 | 15 | 0 / 3 / 0 | 2.79 | 2.06 | 1.35 | 1.38 |
| visaria_keval_017 | 15 | 16 / 2 / 0 | 3.18 | 2.98 | 1.07 | 0.94 |
| amir_adnan_023 | 15 | 5 / 7 / 0 | 3.88 | 1.9 | 2.04 | 1.44 |
| amir_adnan_096 | 15 | 0 / 0 / 0 | None | 4.76 | – | 0.35 |

Ratio to the oracle, median [min, max]: s_cal 0.95 [0.34, 2.04] (n 23); s75 0.88 [0.35, 1.95] (n 25).

| cue | dev | the 15 | pooled | missing (i / CB) |
|---|---|---|---|---|
| H27 with s75 (Study 1b) | 0.735 [0.555, 0.865] (26 / 423) | 0.605 [0.449, 0.748] (81 / 498) | 0.610 [0.492, 0.735] (107 / 921) | 0 / 0 |
| H27 with s_cal | 0.735 [0.499, 0.914] (26 / 423) | 0.550 [0.402, 0.707] (78 / 467) | 0.595 [0.468, 0.735] (104 / 890) | 31 / 3 |
| H28 with s75 (Study 1b) | 0.555 [0.472, 0.636] (26 / 423) | 0.546 [0.455, 0.615] (81 / 498) | 0.550 [0.489, 0.601] (107 / 921) | 0 / 0 |
| H28 with s_cal | 0.715 [0.525, 0.852] (26 / 423) | 0.514 [0.452, 0.597] (78 / 467) | 0.573 [0.506, 0.675] (104 / 890) | 31 / 3 |

## 2. Extended continuation (crossing a frozen material edge M, or another strong raw step edge R)

| scope | group | Study 1b (c) | type M (this study) | type R | M or R | defined |
|---|---|---|---|---|---|---|
| dev | i | 0.13 (51) | 0.07 (26) | 0.07 (27) | 0.13 (53) | 393 / 423 |
| dev | P-COLOURBLIND | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 23 / 26 |
| dev | P-COLOURBLIND without WEAK | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 20 / 23 |
| dev | b | 0.00 (0) | 0.00 (0) | 0.04 (1) | 0.04 (1) | 23 / 27 |
| the 15 | i | 0.08 (37) | 0.06 (28) | 0.05 (22) | 0.11 (50) | 447 / 498 |
| the 15 | P-COLOURBLIND | 0.01 (1) | 0.01 (1) | 0.01 (1) | 0.03 (2) | 74 / 81 |
| the 15 | P-COLOURBLIND without WEAK | 0.02 (1) | 0.02 (1) | 0.02 (1) | 0.03 (2) | 61 / 68 |
| the 15 | b | 0.04 (3) | 0.03 (2) | 0.06 (5) | 0.09 (7) | 79 / 97 |
| pooled | i | 0.10 (88) | 0.06 (54) | 0.06 (49) | 0.12 (103) | 840 / 921 |
| pooled | P-COLOURBLIND | 0.01 (1) | 0.01 (1) | 0.01 (1) | 0.02 (2) | 97 / 107 |
| pooled | P-COLOURBLIND without WEAK | 0.01 (1) | 0.01 (1) | 0.01 (1) | 0.02 (2) | 81 / 91 |
| pooled | b | 0.03 (3) | 0.02 (2) | 0.06 (6) | 0.08 (8) | 102 / 124 |

AUC of 'no extended continuation' (i vs CB): dev 0.567 [0.519, 0.608] (23 / 393) | the 15 0.542 [0.513, 0.569] (74 / 447) | pooled 0.551 [0.523, 0.579] (97 / 840)

## 3. Texture on bands 4–20 px from the edge (drop if pooled AUC < 0.6)

| cue | dev | the 15 | pooled | missing (i / CB / b) | keep? |
|---|---|---|---|---|---|
| b1 variance ratio (log luminance) | 0.439 [0.295, 0.618] (26 / 423) | 0.549 [0.419, 0.647] (81 / 498) | 0.512 [0.400, 0.602] (107 / 921) | 0 / 0 / 0 | no (drop) |
| b2 gradient chi2 (log luminance) | 0.422 [0.242, 0.651] (26 / 423) | 0.591 [0.500, 0.679] (81 / 498) | 0.557 [0.451, 0.637] (107 / 921) | 0 / 0 / 0 | no (drop) |
| b1c chroma variance ratio | 0.403 [0.250, 0.536] (26 / 423) | 0.451 [0.368, 0.574] (81 / 498) | 0.414 [0.328, 0.522] (107 / 921) | 0 / 0 / 0 | no (drop) |
| b2c chroma gradient chi2 | 0.458 [0.243, 0.710] (26 / 423) | 0.587 [0.416, 0.661] (81 / 498) | 0.606 [0.429, 0.708] (107 / 921) | 0 / 0 / 0 | yes |
## 4. Structured rule: m = 1 if the contour continues (veto), else sigmoid(−(z − t) / w); weight form

Check: the rule's base (m = 1) reproduces the validation weight-form cells of step − material: mismatches dev 0, the 15 0.

(t, w) chosen by leave-one-image-out; the out-of-fold rule is scored. D(λ) [95% image-bootstrap CI].

| comparison | scope | Δrecall | Δconf_long | D(0.25) | D(0.5) |
|---|---|---|---|---|---|
| H29-only vs SM | dev | -0.0057 | -0.0981 | +0.0188 [+0.0099, +0.0252] ✓ | +0.0433 [+0.0242, +0.0548] ✓ |
| H29-only vs SM | the 15 | +0.0000 | -0.0232 | +0.0058 [+0.0009, +0.0131] ✓ | +0.0116 [+0.0019, +0.0262] ✓ |
| H29-only vs SM | pooled | -0.0025 | -0.0514 | +0.0104 [+0.0045, +0.0167] ✓ | +0.0232 [+0.0105, +0.0363] ✓ |
| SM + rule (veto M or R) vs SM | dev | -0.0137 | -0.1098 | +0.0137 [-0.0040, +0.0293] | +0.0412 [+0.0169, +0.0635] ✓ |
| SM + rule (veto M or R) vs SM | the 15 | -0.0488 | -0.2601 | +0.0162 [-0.0629, +0.0673] | +0.0813 [-0.0275, +0.1531] |
| SM + rule (veto M or R) vs SM | pooled | -0.0335 | -0.2034 | +0.0174 [-0.0283, +0.0512] | +0.0682 [+0.0057, +0.1225] ✓ |
| H29 + rule (veto M or R) vs SM | dev | -0.0159 | -0.1642 | +0.0251 [+0.0157, +0.0345] ✓ | +0.0662 [+0.0547, +0.0822] ✓ |
| H29 + rule (veto M or R) vs SM | the 15 | -0.0488 | -0.2782 | +0.0208 [-0.0598, +0.0736] | +0.0903 [-0.0223, +0.1666] |
| H29 + rule (veto M or R) vs SM | pooled | -0.0344 | -0.2352 | +0.0244 [-0.0201, +0.0581] | +0.0832 [+0.0194, +0.1361] ✓ |
| H29 + rule (veto M or R) vs H29-only | dev | -0.0102 | -0.0661 | +0.0063 [-0.0049, +0.0201] | +0.0229 [+0.0079, +0.0445] ✓ |
| H29 + rule (veto M or R) vs H29-only | the 15 | -0.0488 | -0.2551 | +0.0150 [-0.0673, +0.0693] | +0.0787 [-0.0364, +0.1588] |
| H29 + rule (veto M or R) vs H29-only | pooled | -0.0319 | -0.1838 | +0.0140 [-0.0326, +0.0512] | +0.0599 [-0.0070, +0.1214] |
| SM + rule (veto M only) vs SM | dev | -0.0253 | -0.1098 | +0.0022 [-0.0345, +0.0293] | +0.0296 [-0.0122, +0.0635] |
| SM + rule (veto M only) vs SM | the 15 | -0.0506 | -0.2601 | +0.0144 [-0.0650, +0.0649] | +0.0794 [-0.0275, +0.1508] |
| SM + rule (veto M only) vs SM | pooled | -0.0396 | -0.2034 | +0.0113 [-0.0347, +0.0478] | +0.0621 [-0.0016, +0.1195] |
| H29 + rule (veto M only) vs SM | dev | -0.0291 | -0.1642 | +0.0119 [-0.0136, +0.0308] | +0.0529 [+0.0303, +0.0763] ✓ |
| H29 + rule (veto M only) vs SM | the 15 | -0.0506 | -0.2683 | +0.0164 [-0.0639, +0.0673] | +0.0835 [-0.0229, +0.1534] |
| H29 + rule (veto M only) vs SM | pooled | -0.0413 | -0.2290 | +0.0160 [-0.0282, +0.0496] | +0.0732 [+0.0121, +0.1243] ✓ |
| H29 + rule (veto M only) vs H29-only | dev | -0.0234 | -0.0661 | -0.0069 [-0.0326, +0.0133] | +0.0096 [-0.0176, +0.0357] |
| H29 + rule (veto M only) vs H29-only | the 15 | -0.0506 | -0.2451 | +0.0106 [-0.0692, +0.0618] | +0.0719 [-0.0368, +0.1461] |
| H29 + rule (veto M only) vs H29-only | pooled | -0.0388 | -0.1776 | +0.0056 [-0.0406, +0.0419] | +0.0500 [-0.0139, +0.1085] |
| SM + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | dev | -0.0386 | -0.2223 | +0.0170 [-0.0132, +0.0376] | +0.0726 [+0.0369, +0.1034] ✓ |
| SM + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | the 15 | -0.1180 | -0.2982 | -0.0434 [-0.1430, +0.0316] | +0.0312 [-0.0900, +0.1235] |
| SM + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | pooled | -0.0833 | -0.2696 | -0.0159 [-0.0735, +0.0311] | +0.0515 [-0.0193, +0.1124] |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | dev | -0.0450 | -0.2505 | +0.0176 [-0.0068, +0.0317] | +0.0802 [+0.0589, +0.0986] ✓ |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | the 15 | -0.1343 | -0.2122 | -0.0813 [-0.1716, -0.0130] | -0.0282 [-0.1227, +0.0557] |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs SM | pooled | -0.0954 | -0.2266 | -0.0387 [-0.0911, +0.0076] | +0.0180 [-0.0414, +0.0725] |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs H29-only | dev | -0.0393 | -0.1524 | -0.0012 [-0.0307, +0.0186] | +0.0369 [+0.0089, +0.0674] ✓ |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs H29-only | the 15 | -0.1343 | -0.1890 | -0.0871 [-0.1767, -0.0180] | -0.0398 [-0.1381, +0.0453] |
| H29 + rule (veto M or R) × H27 where ≥ 3 calibration contours vs H29-only | pooled | -0.0929 | -0.1752 | -0.0491 [-0.1026, -0.0037] | -0.0053 [-0.0629, +0.0486] |

Chosen (t, w) per left-out image (rule, veto M or R): SM base ui_070 (1.5, 2), ui_075 (1.5, 2), ui_076 (1.5, 2), ui_079 (1.5, 2), ui_080 (1.5, 2), ui_082 (1.5, 2), ui_083 (1.5, 2), ui_084 (1.5, 2), ui_088 (1.5, 2), ui_090 (1.5, 2), la_039 (1.5, 2), la_079 (1.5, 2), la_101 (1.5, 2), la_103 (1.5, 2), la_112 (1.5, 2), an_023 (1.5, 2), an_096 (1, 0.5), an_047 (2, 2), an_068 (1.5, 2), an_076 (1.5, 2), an_099 (1.5, 2), hi_003 (1.5, 2), hi_046 (1.5, 2), al_017 (1.5, 2), al_076 (1.5, 2)

### Recall cost by |dpar| bin and colour-blind harm removed (rule with veto M or R; weight form)

Recall cost = |s|-weighted share of the bin's i+b pairs relaxed by the reference but not by the arm. CB harm removed = |s|-weighted share of P-COLOURBLIND pairs harmful (weight rule) under the reference that are not harmful under the arm; all-m harm before → after.

| arm vs reference | scope | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i+b cost total | CB harm removed | all-m weight harm |
|---|---|---|---|---|---|---|---|---|---|
| SM + rule vs SM | dev | 0.000 | 0.000 | 0.014 | 0.017 | 0.000 | 0.014 | 0.07 (19 harmful) | 0.269 → 0.157 |
| SM + rule vs SM | the 15 | 0.154 | 0.048 | 0.043 | 0.018 | 0.104 | 0.049 | 0.38 (43 harmful) | 0.417 → 0.206 |
| SM + rule vs SM | pooled | 0.139 | 0.032 | 0.030 | 0.018 | 0.076 | 0.033 | 0.33 (62 harmful) | 0.361 → 0.188 |
| H29 + rule vs SM | dev | 0.098 | 0.000 | 0.021 | 0.014 | 0.019 | 0.016 | 0.07 (19 harmful) | 0.269 → 0.146 |
| H29 + rule vs SM | the 15 | 0.154 | 0.048 | 0.043 | 0.018 | 0.104 | 0.049 | 0.38 (43 harmful) | 0.417 → 0.199 |
| H29 + rule vs SM | pooled | 0.148 | 0.032 | 0.033 | 0.016 | 0.081 | 0.034 | 0.33 (62 harmful) | 0.361 → 0.179 |
| H29 + rule vs H29-only | dev | 0.000 | 0.000 | 0.010 | 0.011 | 0.019 | 0.010 | 0.07 (19 harmful) | 0.233 → 0.146 |
| H29 + rule vs H29-only | the 15 | 0.154 | 0.048 | 0.043 | 0.018 | 0.104 | 0.049 | 0.38 (43 harmful) | 0.394 → 0.199 |
| H29 + rule vs H29-only | pooled | 0.139 | 0.032 | 0.028 | 0.014 | 0.081 | 0.032 | 0.33 (62 harmful) | 0.333 → 0.179 |

### Per image (rule with veto M or R): contribution to the pooled Δ (share of all i+b / all m |s|), pairs lost / un-relaxed

| image | SM + rule vs SM: Δrecall / Δconf_long | i+b lost / m un-relaxed | H29 + rule vs H29-only: Δrecall / Δconf_long | i+b lost / m un-relaxed | ISD-to-neutral angle (median) |
|---|---|---|---|---|---|
| taiwei_cui_070 | +0.0000 / -0.0011 | 0 / 2 | +0.0000 / -0.0011 | 0 / 1 | 2.4 |
| taiwei_cui_075 | +0.0000 / -0.0108 | 0 / 10 | -0.0006 / -0.0028 | 1 / 6 | 6.5 |
| taiwei_cui_076 | +0.0000 / -0.0051 | 0 / 7 | +0.0000 / -0.0051 | 0 / 7 | 6.2 |
| taiwei_cui_079 | -0.0012 / -0.0016 | 1 / 1 | +0.0000 / +0.0000 | 0 / 0 | 2.3 |
| taiwei_cui_080 | +0.0000 / -0.0021 | 0 / 2 | +0.0000 / -0.0021 | 0 / 2 | 8.8 |
| taiwei_cui_082 | +0.0000 / -0.0005 | 0 / 1 | +0.0000 / -0.0005 | 0 / 1 | 5.0 |
| taiwei_cui_083 | +0.0000 / -0.0054 | 0 / 9 | +0.0000 / -0.0012 | 0 / 5 | 11.1 |
| taiwei_cui_084 | -0.0033 / -0.0040 | 6 / 8 | -0.0023 / -0.0040 | 5 / 8 | 7.2 |
| taiwei_cui_088 | -0.0015 / -0.0089 | 1 / 19 | -0.0015 / -0.0062 | 1 / 16 | 9.9 |
| taiwei_cui_090 | +0.0000 / -0.0019 | 0 / 6 | +0.0000 / -0.0019 | 0 / 5 | 9.0 |
| acharya_mrudula_039 | -0.0009 / -0.0370 | 1 / 16 | -0.0009 / -0.0370 | 1 / 16 | 4.4 |
| acharya_mrudula_079 | +0.0000 / -0.0142 | 0 / 16 | +0.0000 / -0.0101 | 0 / 14 | 7.9 |
| acharya_mrudula_101 | +0.0000 / -0.0072 | 0 / 4 | +0.0000 / -0.0072 | 0 / 3 | 4.5 |
| acharya_mrudula_103 | +0.0000 / -0.0065 | 0 / 5 | +0.0000 / -0.0065 | 0 / 5 | 6.1 |
| acharya_mrudula_112 | +0.0000 / -0.0016 | 0 / 1 | +0.0000 / -0.0016 | 0 / 1 | 4.0 |
| amir_adnan_023 | -0.0008 / -0.0056 | 2 / 7 | -0.0008 / -0.0021 | 2 / 5 | 6.3 |
| amir_adnan_096 | -0.0079 / +0.0000 | 4 / 0 | -0.0079 / +0.0000 | 4 / 0 | 3.0 |
| baskar_akilan_047 | -0.0014 / -0.0729 | 1 / 28 | -0.0014 / -0.0791 | 1 / 30 | 3.8 |
| baskar_akilan_068 | +0.0000 / -0.0017 | 0 / 2 | +0.0000 / -0.0017 | 0 / 2 | 2.1 |
| baskar_akilan_076 | +0.0000 / -0.0050 | 0 / 4 | +0.0000 / -0.0050 | 0 / 4 | 5.8 |
| baskar_akilan_099 | +0.0000 / -0.0057 | 0 / 3 | +0.0000 / -0.0039 | 0 / 2 | 5.6 |
| gade_surabhi_003 | +0.0000 / -0.0025 | 0 / 5 | +0.0000 / -0.0025 | 0 / 4 | 8.3 |
| gade_surabhi_046 | -0.0014 / +0.0000 | 4 / 0 | -0.0014 / +0.0000 | 4 / 0 | 2.9 |
| visaria_keval_017 | -0.0010 / +0.0000 | 1 / 1 | -0.0010 / +0.0000 | 1 / 1 | 2.8 |
| visaria_keval_076 | -0.0139 / -0.0020 | 16 / 4 | -0.0139 / -0.0020 | 16 / 4 | 6.6 |

## Reading (2026-11-11; development data, descriptive; nothing frozen)

- **1. Calibration.**
  - s_cal is centred better than s75 (median ratio to the oracle 0.95 vs 0.88), but it spreads more (0.34–2.04).
  - Two images have no calibration contours.
  - H27 and H28 stay weak with s_cal: pooled AUC 0.60 and 0.57. H28 rises on dev (0.72) but not on the 15 (0.51).
  - No reason to carry the magnitude cues.
- **2. Extended continuation** raises i-pair coverage from 10% to 12%. The new type R adds 49 pairs; colour-blind pairs
  stay at 2 / 97 and b at 8%. As a veto it is specific but covers few pairs.
- **3. Texture on bands.**
  - b1, b2 and b1c fall below 0.6 and are dropped.
  - b2c (chroma gradient χ²) is 0.606 pooled, so it passes the rule literally. But its CI is [0.43, 0.71], it is
    inverted on dev (0.46), and it is undefined nowhere.
  - **[flag]** Lean: drop it too.
- **4. Structured rule** (contour-level z, veto M or R, (t, w) by leave-one-image-out).
  - **The parameters are stable but on the grid edge:** (t, w) = (1.5, 2) on 23 of 25 folds, and w = 2 is the grid
    maximum. A softer gate might do better. **[flag]**
  - **H29 + rule vs step − material, pooled:** D(0.25) +0.024 [−0.020, +0.058]; D(0.5) +0.083 [+0.019, +0.136]
    passes.
    - Δrecall −0.034, Δconf_long −0.235.
    - All-m weight harm 0.361 → 0.179.
    - It removes 0.33 of the colour-blind weight-rule harm: 0.07 on dev, 0.38 on the 15.
  - **H29 + rule vs H29-only, pooled:** D(0.25) +0.014 [−0.033, +0.051]; D(0.5) +0.060 [−0.007, +0.121].
  - **The CIs are wide because both effects are concentrated.**
    - Recall cost sits mainly in visaria_keval_076: 16 i+b pairs lost, −0.014 of the pooled −0.034. Next is
      amir_adnan_096 (ISD 3° from neutral): 4 pairs.
    - Confusion gains sit mainly in baskar_akilan_047 (28 m pairs, −0.073) and acharya_mrudula_039 (16 pairs, −0.037).
  - **Recall cost by step size:** 0.15 in the weakest bin (|dpar| 0–1) and 0.08 in the strongest (> 4), the latter
    from visaria_keval_076 and amir_adnan_096. About 0.02–0.03 in between.
  - **The H27 variant hurts** on the 15 (D(0.25) −0.04 to −0.09) and is dropped.
  - **The veto matters:** with type M only, D(0.25) drops to +0.016 (H29 base vs SM) and the recall cost rises.
- **Lean for the rule step:**
  - Build on contour-level z with the M-or-R veto, and widen the w grid.
  - Inspect visaria_keval_076 and amir_adnan_096 (strong shadows judged neutral) before any freeze. Both images were
    in the 15 and are development data now.
  - A fresh-set power estimate would use this bundle's pooled D(0.25) (+0.024), halved.
