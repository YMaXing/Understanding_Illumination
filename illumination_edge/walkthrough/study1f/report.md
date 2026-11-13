# Study 1f: frozen V2 gate vs a z-free control (25 development images; descriptive)

Definitions: `study1f.py` docstring. Control constant m_c = **0.563** = the pooled median V2 m over 868 non-vetoed H29 contours with a defined z (those relaxing any edge zone). Check: bundle cells vs bundle_v2.cells_form, mismatches 0. Nothing is fitted, so the full-data D is reported (no LOIO).

## Decision statistics (weight form; image-bootstrap CI; LOO range)

| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |
|---|---|---|---|---|---|---|
| H29 alone | step − material | dev | -0.0057 | -0.0981 | +0.0188 [+0.0099, +0.0252] ✓; +0.0165 to +0.0206 | +0.0433 [+0.0242, +0.0548] ✓; +0.0394 to +0.0472 |
| H29 alone | step − material | the 15 | +0.0000 | -0.0232 | +0.0058 [+0.0009, +0.0131] ✓; +0.0035 to +0.0076 | +0.0116 [+0.0019, +0.0262] ✓; +0.0069 to +0.0153 |
| H29 alone | step − material | pooled | -0.0025 | -0.0514 | +0.0104 [+0.0045, +0.0167] ✓; +0.0087 to +0.0124 | +0.0232 [+0.0105, +0.0363] ✓; +0.0199 to +0.0276 |
| bundle (frozen V2, t 1, w 6) | step − material | dev | -0.0229 | -0.2053 | +0.0284 [+0.0160, +0.0390] ✓; +0.0257 to +0.0330 | +0.0797 [+0.0667, +0.0900] ✓; +0.0765 to +0.0824 |
| bundle (frozen V2, t 1, w 6) | step − material | the 15 | -0.0457 | -0.3372 | +0.0386 [-0.0152, +0.0771]; +0.0194 to +0.0499 | +0.1229 [+0.0237, +0.1903] ✓; +0.0821 to +0.1377 |
| bundle (frozen V2, t 1, w 6) | step − material | pooled | -0.0358 | -0.2874 | +0.0361 [+0.0034, +0.0643] ✓; +0.0240 to +0.0428 | +0.1079 [+0.0489, +0.1620] ✓; +0.0816 to +0.1163 |
| bundle (frozen V2, t 1, w 6) | H29 alone | dev | -0.0172 | -0.1072 | +0.0096 [-0.0040, +0.0221]; +0.0060 to +0.0139 | +0.0364 [+0.0248, +0.0534] ✓; +0.0316 to +0.0410 |
| bundle (frozen V2, t 1, w 6) | H29 alone | the 15 | -0.0457 | -0.3140 | +0.0328 [-0.0226, +0.0721]; +0.0118 to +0.0438 | +0.1113 [+0.0081, +0.1839] ✓; +0.0668 to +0.1255 |
| bundle (frozen V2, t 1, w 6) | H29 alone | pooled | -0.0333 | -0.2360 | +0.0257 [-0.0098, +0.0569]; +0.0115 to +0.0322 | +0.0847 [+0.0212, +0.1470] ✓; +0.0540 to +0.0925 |
| control (z-free, m = 0.563) | step − material | dev | -0.0068 | -0.1246 | +0.0244 [+0.0118, +0.0316] ✓; +0.0207 to +0.0267 | +0.0555 [+0.0283, +0.0698] ✓; +0.0485 to +0.0605 |
| control (z-free, m = 0.563) | step − material | the 15 | -0.0041 | -0.0409 | +0.0061 [-0.0027, +0.0189]; +0.0020 to +0.0087 | +0.0163 [+0.0010, +0.0403] ✓; +0.0084 to +0.0222 |
| control (z-free, m = 0.563) | step − material | pooled | -0.0053 | -0.0725 | +0.0129 [+0.0042, +0.0226] ✓; +0.0104 to +0.0156 | +0.0310 [+0.0134, +0.0501] ✓; +0.0261 to +0.0370 |
| control (z-free, m = 0.563) | H29 alone | dev | -0.0010 | -0.0265 | +0.0056 [+0.0005, +0.0090] ✓; +0.0035 to +0.0065 | +0.0122 [+0.0011, +0.0193] ✓; +0.0081 to +0.0142 |
| control (z-free, m = 0.563) | H29 alone | the 15 | -0.0041 | -0.0177 | +0.0003 [-0.0050, +0.0072]; -0.0015 to +0.0021 | +0.0048 [-0.0030, +0.0168]; +0.0015 to +0.0069 |
| control (z-free, m = 0.563) | H29 alone | pooled | -0.0028 | -0.0211 | +0.0025 [-0.0016, +0.0069]; +0.0015 to +0.0036 | +0.0078 [+0.0012, +0.0156] ✓; +0.0059 to +0.0094 |
| steep V2 reference (t 1, w 1) | step − material | dev | -0.0158 | -0.1435 | +0.0201 [+0.0087, +0.0328] ✓; +0.0177 to +0.0254 | +0.0560 [+0.0376, +0.0755] ✓; +0.0515 to +0.0614 |
| steep V2 reference (t 1, w 1) | step − material | the 15 | -0.0121 | -0.1220 | +0.0185 [+0.0021, +0.0385] ✓; +0.0108 to +0.0245 | +0.0490 [+0.0169, +0.0898] ✓; +0.0327 to +0.0629 |
| steep V2 reference (t 1, w 1) | step − material | pooled | -0.0137 | -0.1301 | +0.0189 [+0.0080, +0.0322] ✓; +0.0144 to +0.0225 | +0.0514 [+0.0300, +0.0774] ✓; +0.0420 to +0.0598 |
| steep V2 reference (t 1, w 1) | H29 alone | dev | -0.0100 | -0.0455 | +0.0013 [-0.0113, +0.0158]; -0.0012 to +0.0073 | +0.0127 [-0.0040, +0.0366]; +0.0078 to +0.0205 |
| steep V2 reference (t 1, w 1) | H29 alone | the 15 | -0.0121 | -0.0988 | +0.0127 [-0.0031, +0.0329]; +0.0042 to +0.0168 | +0.0374 [+0.0080, +0.0792] ✓; +0.0195 to +0.0476 |
| steep V2 reference (t 1, w 1) | H29 alone | pooled | -0.0112 | -0.0787 | +0.0085 [-0.0026, +0.0225]; +0.0031 to +0.0113 | +0.0282 [+0.0085, +0.0554] ✓; +0.0168 to +0.0322 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | dev | -0.0057 | -0.1116 | +0.0222 [+0.0147, +0.0285] ✓; +0.0204 to +0.0243 | +0.0501 [+0.0330, +0.0619] ✓; +0.0459 to +0.0545 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | the 15 | +0.0000 | -0.0448 | +0.0112 [+0.0049, +0.0203] ✓; +0.0093 to +0.0148 | +0.0224 [+0.0097, +0.0406] ✓; +0.0186 to +0.0295 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | pooled | -0.0025 | -0.0700 | +0.0150 [+0.0085, +0.0221] ✓; +0.0138 to +0.0179 | +0.0325 [+0.0187, +0.0473] ✓; +0.0298 to +0.0385 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | dev | +0.0000 | -0.0135 | +0.0034 [+0.0009, +0.0072] ✓; +0.0024 to +0.0045 | +0.0068 [+0.0018, +0.0143] ✓; +0.0048 to +0.0090 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | the 15 | +0.0000 | -0.0216 | +0.0054 [+0.0010, +0.0128] ✓; +0.0033 to +0.0071 | +0.0108 [+0.0020, +0.0255] ✓; +0.0067 to +0.0142 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | pooled | +0.0000 | -0.0186 | +0.0046 [+0.0018, +0.0090] ✓; +0.0034 to +0.0055 | +0.0093 [+0.0036, +0.0180] ✓; +0.0067 to +0.0109 |

## Colour-blind harm removed and recall cost (pooled; vs step − material; weight form)

| arm | CB weight-rule harm removed | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | width 0–2 | width 2–4 | width 4–8 | i+b total |
|---|---|---|---|---|---|---|---|---|---|---|
| H29 alone | 0.00 (62) | 0.010 | 0.000 | 0.005 | 0.001 | 0.000 | 0.007 | 0.003 | 0.002 | 0.002 |
| bundle (frozen V2, t 1, w 6) | 0.50 (62) | 0.127 | 0.077 | 0.026 | 0.019 | 0.069 | 0.027 | 0.033 | 0.032 | 0.036 |
| control (z-free, m = 0.563) | 0.00 (62) | 0.053 | 0.000 | 0.005 | 0.005 | 0.000 | 0.007 | 0.004 | 0.005 | 0.005 |
| steep V2 reference (t 1, w 1) | 0.20 (62) | 0.061 | 0.040 | 0.017 | 0.007 | 0.000 | 0.027 | 0.013 | 0.009 | 0.014 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | 0.02 (62) | 0.010 | 0.000 | 0.005 | 0.001 | 0.000 | 0.007 | 0.003 | 0.002 | 0.002 |

## Continuous metric: mean relaxation (1 − w_illum) over the edge zone, |s|-weighted (pooled; no 0.5 threshold)

Retained = arm / step − material. Selective discrimination = colour-blind retained ≪ i+b retained.

| arm | i+b (n 1051): mean / retained | P-COLOURBLIND m (n 108): mean / retained | other m (n 810): mean / retained | CB retained ÷ i+b retained |
|---|---|---|---|---|
| step − material | 0.871 / 1.00 | 0.902 / 1.00 | 0.464 / 1.00 | 1.00 |
| H29 alone | 0.870 / 1.00 | 0.902 / 1.00 | 0.394 / 0.85 | 1.00 |
| bundle (frozen V2, t 1, w 6) | 0.561 / 0.64 | 0.500 / 0.55 | 0.229 / 0.49 | 0.86 |
| control (z-free, m = 0.563) | 0.546 / 0.63 | 0.523 / 0.58 | 0.242 / 0.52 | 0.93 |
| steep V2 reference (t 1, w 1) | 0.753 / 0.86 | 0.612 / 0.68 | 0.259 / 0.56 | 0.78 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | 0.870 / 1.00 | 0.888 / 0.98 | 0.380 / 0.82 | 0.99 |

dev: retained (i+b / P-COLOURBLIND m / other m): H29 alone 1.00 / 1.00 / 0.75; bundle 0.64 / 0.58 / 0.47; control 0.63 / 0.59 / 0.49; steep V2 reference 0.86 / 0.72 / 0.53; confident gate 1.00 / 1.00 / 0.73

the 15: retained (i+b / P-COLOURBLIND m / other m): H29 alone 1.00 / 1.00 / 0.90; bundle 0.65 / 0.55 / 0.51; control 0.63 / 0.58 / 0.54; steep V2 reference 0.87 / 0.67 / 0.57; confident gate 1.00 / 0.98 / 0.87

## Continuous D(λ) = Δ mean relaxation (i+b) − λ · Δ mean relaxation (m, contours ≥ 16 px); and pass/fail D for comparison

Image bootstrap (2000, seed 0). Break-even λ = the λ at which D = 0 (D > 0 for larger λ).

| arm | vs | scope | continuous Δ(i+b) / Δ(m long) | continuous D(0.25) | continuous D(0.5) | break-even λ (continuous) | pass/fail D(0.25) | break-even λ (pass/fail) |
|---|---|---|---|---|---|---|---|---|
| H29 alone | step − material | dev | -0.0039 / -0.0754 | +0.0150 [+0.0072, +0.0193] ✓ | +0.0338 [+0.0166, +0.0428] ✓ | 0.05 | +0.0188 [+0.0099, +0.0252] ✓ | 0.06 |
| H29 alone | step − material | the 15 | -0.0000 / -0.0245 | +0.0061 [+0.0009, +0.0140] ✓ | +0.0122 [+0.0019, +0.0280] ✓ | 0.00 | +0.0058 [+0.0009, +0.0131] ✓ | any λ ≥ 0 |
| H29 alone | step − material | pooled | -0.0017 / -0.0437 | +0.0092 [+0.0041, +0.0152] ✓ | +0.0202 [+0.0091, +0.0320] ✓ | 0.04 | +0.0104 [+0.0045, +0.0167] ✓ | 0.05 |
| bundle (frozen V2, t 1, w 6) | step − material | dev | -0.3034 / -0.1467 | -0.2668 [-0.3149, -0.2232] | -0.2301 [-0.2796, -0.1841] | 2.07 | +0.0284 [+0.0160, +0.0390] ✓ | 0.11 |
| bundle (frozen V2, t 1, w 6) | step − material | the 15 | -0.3149 / -0.2504 | -0.2523 [-0.2844, -0.2266] | -0.1897 [-0.2386, -0.1544] | 1.26 | +0.0386 [-0.0152, +0.0771] | 0.14 |
| bundle (frozen V2, t 1, w 6) | step − material | pooled | -0.3099 / -0.2113 | -0.2571 [-0.2859, -0.2330] | -0.2043 [-0.2435, -0.1705] | 1.47 | +0.0361 [+0.0034, +0.0643] ✓ | 0.12 |
| bundle (frozen V2, t 1, w 6) | H29 alone | dev | -0.2996 / -0.0713 | -0.2817 [-0.3291, -0.2375] | -0.2639 [-0.3108, -0.2164] | 4.20 | +0.0096 [-0.0040, +0.0221] | 0.16 |
| bundle (frozen V2, t 1, w 6) | H29 alone | the 15 | -0.3149 / -0.2259 | -0.2584 [-0.2942, -0.2304] | -0.2020 [-0.2591, -0.1604] | 1.39 | +0.0328 [-0.0226, +0.0721] | 0.15 |
| bundle (frozen V2, t 1, w 6) | H29 alone | pooled | -0.3082 / -0.1676 | -0.2663 [-0.2982, -0.2395] | -0.2244 [-0.2694, -0.1839] | 1.84 | +0.0257 [-0.0098, +0.0569] | 0.14 |
| control (z-free, m = 0.563) | step − material | dev | -0.3127 / -0.1447 | -0.2765 [-0.3229, -0.2361] | -0.2404 [-0.2869, -0.1984] | 2.16 | +0.0244 [+0.0118, +0.0316] ✓ | 0.05 |
| control (z-free, m = 0.563) | step − material | the 15 | -0.3349 / -0.2351 | -0.2761 [-0.3012, -0.2560] | -0.2173 [-0.2580, -0.1847] | 1.42 | +0.0061 [-0.0027, +0.0189] | 0.10 |
| control (z-free, m = 0.563) | step − material | pooled | -0.3252 / -0.2010 | -0.2749 [-0.3003, -0.2529] | -0.2247 [-0.2595, -0.1952] | 1.62 | +0.0129 [+0.0042, +0.0226] ✓ | 0.07 |
| control (z-free, m = 0.563) | H29 alone | dev | -0.3088 / -0.0693 | -0.2915 [-0.3380, -0.2503] | -0.2742 [-0.3192, -0.2319] | 4.46 | +0.0056 [+0.0005, +0.0090] ✓ | 0.04 |
| control (z-free, m = 0.563) | H29 alone | the 15 | -0.3349 / -0.2106 | -0.2822 [-0.3121, -0.2589] | -0.2295 [-0.2785, -0.1894] | 1.59 | +0.0003 [-0.0050, +0.0072] | 0.23 |
| control (z-free, m = 0.563) | H29 alone | pooled | -0.3235 / -0.1573 | -0.2842 [-0.3124, -0.2599] | -0.2448 [-0.2847, -0.2086] | 2.06 | +0.0025 [-0.0016, +0.0069] | 0.13 |
| steep V2 reference (t 1, w 1) | step − material | dev | -0.1192 / -0.1246 | -0.0881 [-0.1174, -0.0529] | -0.0569 [-0.0856, -0.0214] | 0.96 | +0.0201 [+0.0087, +0.0328] ✓ | 0.11 |
| steep V2 reference (t 1, w 1) | step − material | the 15 | -0.1179 / -0.1953 | -0.0690 [-0.1007, -0.0456] | -0.0202 [-0.0680, +0.0100] | 0.60 | +0.0185 [+0.0021, +0.0385] ✓ | 0.10 |
| steep V2 reference (t 1, w 1) | step − material | pooled | -0.1185 / -0.1686 | -0.0763 [-0.0982, -0.0548] | -0.0341 [-0.0647, -0.0065] | 0.70 | +0.0189 [+0.0080, +0.0322] ✓ | 0.11 |
| steep V2 reference (t 1, w 1) | H29 alone | dev | -0.1154 / -0.0492 | -0.1031 [-0.1328, -0.0674] | -0.0908 [-0.1197, -0.0534] | 2.34 | +0.0013 [-0.0113, +0.0158] | 0.22 |
| steep V2 reference (t 1, w 1) | H29 alone | the 15 | -0.1179 / -0.1708 | -0.0752 [-0.1085, -0.0516] | -0.0325 [-0.0871, +0.0018] | 0.69 | +0.0127 [-0.0031, +0.0329] | 0.12 |
| steep V2 reference (t 1, w 1) | H29 alone | pooled | -0.1168 / -0.1249 | -0.0855 [-0.1093, -0.0628] | -0.0543 [-0.0904, -0.0198] | 0.93 | +0.0085 [-0.0026, +0.0225] | 0.14 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | dev | -0.0039 / -0.0818 | +0.0166 [+0.0090, +0.0211] ✓ | +0.0370 [+0.0209, +0.0463] ✓ | 0.05 | +0.0222 [+0.0147, +0.0285] ✓ | 0.05 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | the 15 | -0.0000 / -0.0425 | +0.0106 [+0.0045, +0.0194] ✓ | +0.0213 [+0.0090, +0.0387] ✓ | 0.00 | +0.0112 [+0.0049, +0.0203] ✓ | any λ ≥ 0 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | step − material | pooled | -0.0017 / -0.0574 | +0.0126 [+0.0073, +0.0187] ✓ | +0.0270 [+0.0157, +0.0392] ✓ | 0.03 | +0.0150 [+0.0085, +0.0221] ✓ | 0.04 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | dev | +0.0000 / -0.0064 | +0.0016 [+0.0003, +0.0040] ✓ | +0.0032 [+0.0007, +0.0080] ✓ | any λ ≥ 0 | +0.0034 [+0.0009, +0.0072] ✓ | any λ ≥ 0 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | the 15 | +0.0000 / -0.0180 | +0.0045 [+0.0009, +0.0102] ✓ | +0.0090 [+0.0018, +0.0203] ✓ | any λ ≥ 0 | +0.0054 [+0.0010, +0.0128] ✓ | any λ ≥ 0 |
| confident gate (post hoc; z >= 2 on >= 16 px -> m 0) | H29 alone | pooled | +0.0000 / -0.0137 | +0.0034 [+0.0011, +0.0070] ✓ | +0.0068 [+0.0022, +0.0140] ✓ | any λ ≥ 0 | +0.0046 [+0.0018, +0.0090] ✓ | any λ ≥ 0 |

## Reading (2026-11-12; 25 development images; descriptive)

- **Control constant m_c = 0.563**, the pooled median V2 m over 868 non-vetoed H29 contours that relax an edge zone.
- **Under the 0.5-threshold metrics, z matters.**
  - Bundle vs step − material: D(0.25) +0.036 [+0.003, +0.064], with 0.50 of the colour-blind harm removed.
  - z-free control: +0.013 [+0.004, +0.023], with **0.00** of the colour-blind harm removed.
  - Why: m_c = 0.563 is just above the 0.526 needed to keep the plateau pixels relaxed, so the control mostly trims
    the band edges. V2 drops m below 0.526 when z ≳ 0.6, which removes relaxation outright on neutral-leaning contours.
  - So V2's thresholded gain comes from m crossing about 0.53 near z ≈ 0.6, a threshold effect of the z score.
- **Under the continuous metric (what a smoothness loss sees), V2 is barely more selective than a blanket halving.**
  - The bundle retains 0.64 of the i+b relaxation and 0.55 of the colour-blind relaxation (ratio 0.86).
  - The control retains 0.63 and 0.58 (ratio 0.93).
  - Both cut relaxation on real shadow edges by about a third. This is the "blanket halving" in a continuous loss.
- **The steep reference (w = 1) is more selective on the continuous metric:** i+b retained 0.86, colour-blind 0.68
  (ratio 0.78).
  - Its thresholded gain is smaller: D(0.25) +0.019 [+0.008, +0.032] vs step − material; colour-blind harm removed
    0.20.
  - Its recall cost is lower: 0.014 against the bundle's 0.036.
- **Interpretation of the frozen bundle:**
  - Its development-set D comes from the z score acting as a soft threshold near z ≈ 0.6.
  - Its continuous effect is mostly a blanket reduction of relaxation (−36 % on shadow edges, −45 % on colour-blind
    edges).
  - For a loss that uses w_illum continuously, that is a large recall-side cost, not shown by the 0.5-threshold
    metrics.
  - **[flag, owner]** This argues for judging any gate, and the downstream loss pilot, on the continuous metric too.
    A steeper gate is the more selective one.

## Reading, round 2 (2026-11-12): continuous D(λ), confident gate, H29 power

**Metric rule (owner):** for arms that rescale weights (gates, soft-map width, relaxation strength) the continuous
D(λ) is primary; pass/fail stays primary for mask changes (H29).

- **Break-even λ, pooled, vs step − material** (continuous / pass/fail):
  - H29 alone 0.04 / 0.05;
  - bundle **1.47** / 0.12;
  - control 1.62 / 0.07;
  - steep 0.70 / 0.11;
  - confident gate 0.03 / 0.04.
- **Continuous D(0.25), pooled, vs step − material:**
  - H29 +0.009 [+0.004, +0.015];
  - bundle −0.257 [−0.286, −0.233];
  - control −0.275 [−0.300, −0.253];
  - steep −0.076 [−0.098, −0.055];
  - confident gate +0.013 [+0.007, +0.019].
- **Every rescaling gate fails the continuous criterion at λ 0.25 and 0.5.** It sheds about 3× more i+b relaxation
  than long-contour m relaxation: bundle Δ −0.310 vs −0.211.
- **Confident gate (post hoc, unfitted):** it selects 15 of 868 non-vetoed H29 contours (z ≥ 2, ≥ 16 px).
  - Recall cost: identical to H29 alone in every |dpar| and width bin (i+b total 0.002 vs step − material); Δ(i+b)
    relaxation vs H29 is 0.000.
  - Gain vs H29 alone, pooled: continuous D(0.25) +0.003 [+0.001, +0.007], pass/fail +0.005 [+0.002, +0.009], positive
    in both subsets.
  - **But it is not a colour-blind fix.** Colour-blind harm removed 0.02 (62 pairs); colour-blind relaxation retained
    0.98. The gain comes from other m pairs: retained 0.85 → 0.82.
  - Why: the contours that harm colour-blind pairs are mostly not confidently neutral by z (median z 0.21,
    10–90 % −2.34 to 1.47). Of 64 harming contour incidences, 54 have z < 2, 4 are short and only 4 are selected.
  - **[flag]** So the V2 z score carries little confident signal on the colour-blind edges. The bundle's 0.50 of harm
    removed came from m dipping just below 0.53 at z ≈ 0.6, not from confident detection.
- **H29 alone, fresh-set power** (`power_h29.md`; 20 i + 20 m per image; P(lower 95 % bound of D(0.25) > 0)):

  | N | pass/fail, 25-image effect | continuous, 25-image effect | pass/fail, shifted to the 15-image effect | continuous, shifted to the 15-image effect |
  |---|---|---|---|---|
  | 20 | 0.78 | 0.90 | 0.21 | 0.33 |
  | 40 | 0.97 | 0.99 | 0.39 | 0.62 |
  | 60 | 1.00 | 1.00 | 0.56 | 0.81 |
  | 80 | 1.00 | 1.00 | 0.68 | 0.90 |

  - **[flag, lean: plan on the shifted rows]** The requested 25-image effect includes dev v2, H29's selection set
    (dev D(0.25) +0.019 vs +0.006 on the 15).
  - The shifted rows (15-image effect, 25-image spread) follow the rule against resampling the selection set
    unadjusted.
  - H29 is a mask change, so pass/fail is primary: N = 80 gives 0.68 power at the 15-image effect.
