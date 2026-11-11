# Step 1 tables (QUEUE.md A-C; descriptive)

Counts with (unweighted share / |s(4)|-weighted share). dev = 10 original dev images, v2 snapshot (development set); held-out = the 15 scored images (spent). Every number is computed from `outputs/walkthrough/desc_<set>.json`.

## dev: all

### A1. Recall misses split (i/b not hit)

| split | count (share of misses: unweighted / weighted) |
|---|---|
| removed by material subtraction | 59 (0.78 / 0.81) |
| fired nearby, gap or offset (1-3 px) | 7 (0.09 / 0.09) |
| did not fire (> 3 px) | 10 (0.13 / 0.10) |

### A2. Thin-band descriptors (i/b pairs)

| | hits | misses |
|---|---|---|
| band width w (erf fit), median [IQR] | 22.1 [11.9, 31.2] (n 378) | 4.5 [3.7, 18.3] (n 75) |
| \|s(8)\|/\|s(2)\|, median [IQR] | 1.0 [0.8, 1.2] (n 378) | 0.5 [0.4, 0.9] (n 76) |
| thin at ratio < 0.3 | 27 (0.07 / 0.06) | 8 (0.11 / 0.08) |
| thin at ratio < 0.4 | 35 (0.09 / 0.08) | 22 (0.29 / 0.21) |
| thin at ratio < 0.5 | 48 (0.13 / 0.10) | 40 (0.53 / 0.40) |
| w < 2 sigma* = 8 px | 71 (0.19 / 0.13) | 52 (0.68 / 0.54) |
| thin (classifier rule) | 51 (0.13 / 0.10) | 51 (0.67 / 0.52) |
| polarity dark band / bright band / step | 74 / 15 / 289 | 50 / 2 / 24 |
| paired-edge flag | 22 (0.06 / 0.04) | 27 (0.36 / 0.30) |

Misses: thin x split

| split | thin (rule) | w < 8 px | median w |
|---|---|---|---|
| removed by material subtraction | 38 (0.64 / 0.50) | 39 (0.66 / 0.51) | 4.5 [3.7, 23.1] (n 59) |
| fired nearby, gap or offset (1-3 px) | 5 (0.71 / 0.73) | 6 (0.86 / 0.86) | 5.5 [4.1, 6.2] (n 7) |
| did not fire (> 3 px) | 8 (0.80 / 0.50) | 7 (0.70 / 0.48) | 4.4 [3.5, 5.2] (n 9) |

### B3/B5. Harm (share of all m pairs)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 454 | 0.833 / 0.885 | 417 | 0.453 / 0.538 | 0.254 / 0.307 | 0.122 / 0.150 | 0.134 / 0.173 | 0.211 / 0.269 |

Standalone boundary confusion (no geometric cover) 106 (0.25 / 0.31) vs harm now: zone 51 (0.12 / 0.15), strict 56 (0.13 / 0.17), weight-based 88 (0.21 / 0.27); latent (at the boundary, covered by geometry) 55 (0.13 / 0.16).

### B4. Geometry relaxes the m boundary (geom w < 0.5 within 2 px of the located boundary), by channel

| | all m pairs | m confused at the boundary |
|---|---|---|
| any channel | 229 (0.55 / 0.53) | 55 (0.52 / 0.51) |
| depth | 99 (0.24 / 0.20) | 16 (0.15 / 0.13) |
| fold | 100 (0.24 / 0.21) | 20 (0.19 / 0.18) |
| laplacian | 219 (0.53 / 0.50) | 51 (0.48 / 0.48) |
| laplacian only | 71 (0.17 / 0.19) | 23 (0.22 / 0.24) |

### B6. Detector-based class (pair chroma gap / floor) x angle class, m confusions at the boundary

| | dark/noisy | lightness-like | chromatic |
|---|---|---|---|
| no chroma evidence | 4 | 29 | 2 |
| weak evidence | 1 | 15 | 0 |
| evidence present | 6 | 18 | 31 |

Same with the detector's own fine D at the boundary (lo 2 / hi 4): no chroma evidence 20; weak evidence 19; evidence present 67.

### B7. Subtraction-failure class (m confusions at the boundary; order o, i, ii, iii, iv)

| class | count (share / weighted) | harmful (zone) |
|---|---|---|
| (o) saturation | 6 (0.06 / 0.12) | 2 |
| (i) no chroma evidence | 31 (0.29 / 0.26) | 18 |
| (ii) coarse gating | 42 (0.40 / 0.37) | 18 |
| (iii) offset | 13 (0.12 / 0.14) | 6 |
| (iv) other | 14 (0.13 / 0.12) | 7 |

(ii) band width median [IQR]: 24.7 [11.2, 129.5] (n 41). Offset distribution, all at-boundary confusions with a material edge within 8 px: 0-2 px 0, 2-3 px 18, 3-4 px 3, 4-5 px 6, 5-8 px 12.

### B8. Subtraction radius 2 / 3 / 4 px and orientation-aware (parallel material contour within 4 px, < 20 deg)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| radius 2 (frozen) | 454 | 0.833 / 0.885 | 417 | 0.453 / 0.538 | 0.254 / 0.307 | 0.122 / 0.150 | 0.134 / 0.173 | 0.211 / 0.269 |
| radius 3 | 454 | 0.808 / 0.869 | 417 | 0.396 / 0.472 | 0.221 / 0.256 | 0.113 / 0.133 | 0.122 / 0.147 | 0.180 / 0.213 |
| radius 4 | 454 | 0.789 / 0.855 | 417 | 0.343 / 0.416 | 0.209 / 0.240 | 0.101 / 0.118 | 0.110 / 0.131 | 0.153 / 0.190 |
| radius 2 + parallel within 4 px | 454 | 0.793 / 0.858 | 417 | 0.365 / 0.440 | 0.216 / 0.249 | 0.106 / 0.122 | 0.115 / 0.135 | 0.173 / 0.214 |

### C9. Confusion three ways

| m set | n | any-m confusion | boundary confusion | harmful zone | harmful strict |
|---|---|---|---|---|---|
| all m pairs | 417 | 189 (0.45 / 0.54) | 106 (0.25 / 0.31) | 51 (0.12 / 0.15) | 56 (0.13 / 0.17) |
| patch_ok only | 49 | 24 (0.49 / 0.45) | 15 (0.31 / 0.26) | 7 (0.14 / 0.13) | 7 (0.14 / 0.13) |
| detections inside patches excluded | 417 | 154 (0.37 / 0.45) | 102 (0.24 / 0.30) | 50 (0.12 / 0.15) | 55 (0.13 / 0.17) |

### C10-C12. Metrics with and without cluttered / far-field / saturation-touching pairs

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 454 | 0.833 / 0.885 | 417 | 0.453 / 0.538 | 0.254 / 0.307 | 0.122 / 0.150 | 0.134 / 0.173 | 0.211 / 0.269 |
| without cluttered (top decile raw-step density) | 410 | 0.839 / 0.888 | 373 | 0.418 / 0.492 | 0.228 / 0.278 | 0.123 / 0.152 | 0.137 / 0.179 | 0.209 / 0.268 |
| without far field (depth pct >= 90) | 419 | 0.835 / 0.890 | 355 | 0.462 / 0.547 | 0.259 / 0.319 | 0.141 / 0.170 | 0.152 / 0.193 | 0.239 / 0.302 |
| without far field (depth pct >= 80) | 335 | 0.845 / 0.900 | 323 | 0.467 / 0.554 | 0.260 / 0.322 | 0.139 / 0.168 | 0.152 / 0.193 | 0.241 / 0.304 |
| without saturation-touching | 450 | 0.836 / 0.890 | 403 | 0.449 / 0.538 | 0.248 / 0.297 | 0.122 / 0.145 | 0.129 / 0.154 | 0.208 / 0.259 |
| only cluttered | 44 | 0.773 / 0.846 | 44 | 0.750 / 0.784 | 0.477 / 0.460 | 0.114 / 0.144 | 0.114 / 0.144 | 0.227 / 0.276 |
| only far field (>= 90) | 35 | 0.800 / 0.818 | 62 | 0.403 / 0.485 | 0.226 / 0.242 | 0.016 / 0.042 | 0.032 / 0.065 | 0.048 / 0.089 |
| only saturation-touching | 4 | 0.500 / 0.493 | 14 | 0.571 / 0.538 | 0.429 / 0.416 | 0.143 / 0.205 | 0.286 / 0.381 | 0.286 / 0.381 |

Pairs without an export QC angle: 5; of these saturation-touching 5, with a patch >= 50% saturated 5. Saturation-touching pairs with an angle: 13.

## dev: without 084

### A1. Recall misses split (i/b not hit)

| split | count (share of misses: unweighted / weighted) |
|---|---|
| removed by material subtraction | 12 (0.43 / 0.55) |
| fired nearby, gap or offset (1-3 px) | 6 (0.21 / 0.20) |
| did not fire (> 3 px) | 10 (0.36 / 0.25) |

### A2. Thin-band descriptors (i/b pairs)

| | hits | misses |
|---|---|---|
| band width w (erf fit), median [IQR] | 25.0 [13.9, 34.0] (n 325) | 17.4 [4.9, 25.6] (n 27) |
| \|s(8)\|/\|s(2)\|, median [IQR] | 1.1 [0.9, 1.2] (n 325) | 0.9 [0.2, 1.1] (n 28) |
| thin at ratio < 0.3 | 16 (0.05 / 0.04) | 8 (0.29 / 0.20) |
| thin at ratio < 0.4 | 20 (0.06 / 0.05) | 11 (0.39 / 0.26) |
| thin at ratio < 0.5 | 27 (0.08 / 0.06) | 11 (0.39 / 0.26) |
| w < 2 sigma* = 8 px | 45 (0.14 / 0.09) | 12 (0.43 / 0.29) |
| thin (classifier rule) | 27 (0.08 / 0.06) | 12 (0.43 / 0.27) |
| polarity dark band / bright band / step | 42 / 15 / 268 | 10 / 2 / 16 |
| paired-edge flag | 17 (0.05 / 0.04) | 0 (0.00 / 0.00) |

Misses: thin x split

| split | thin (rule) | w < 8 px | median w |
|---|---|---|---|
| removed by material subtraction | 0 (0.00 / 0.00) | 0 (0.00 / 0.00) | 25.6 [23.5, 27.1] (n 12) |
| fired nearby, gap or offset (1-3 px) | 4 (0.67 / 0.70) | 5 (0.83 / 0.85) | 5.7 [5.1, 6.3] (n 6) |
| did not fire (> 3 px) | 8 (0.80 / 0.50) | 7 (0.70 / 0.48) | 4.4 [3.5, 5.2] (n 9) |

### B3/B5. Harm (share of all m pairs)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 353 | 0.921 / 0.943 | 317 | 0.445 / 0.536 | 0.278 / 0.319 | 0.155 / 0.179 | 0.170 / 0.208 | 0.265 / 0.324 |

Standalone boundary confusion (no geometric cover) 88 (0.28 / 0.32) vs harm now: zone 49 (0.15 / 0.18), strict 54 (0.17 / 0.21), weight-based 84 (0.26 / 0.32); latent (at the boundary, covered by geometry) 39 (0.12 / 0.14).

### B4. Geometry relaxes the m boundary (geom w < 0.5 within 2 px of the located boundary), by channel

| | all m pairs | m confused at the boundary |
|---|---|---|
| any channel | 139 (0.44 / 0.44) | 39 (0.44 / 0.44) |
| depth | 41 (0.13 / 0.11) | 9 (0.10 / 0.09) |
| fold | 64 (0.20 / 0.20) | 19 (0.22 / 0.20) |
| laplacian | 133 (0.42 / 0.42) | 36 (0.41 / 0.41) |
| laplacian only | 55 (0.17 / 0.19) | 15 (0.17 / 0.19) |

### B6. Detector-based class (pair chroma gap / floor) x angle class, m confusions at the boundary

| | dark/noisy | lightness-like | chromatic |
|---|---|---|---|
| no chroma evidence | 4 | 29 | 2 |
| weak evidence | 1 | 14 | 0 |
| evidence present | 4 | 16 | 18 |

Same with the detector's own fine D at the boundary (lo 2 / hi 4): no chroma evidence 20; weak evidence 16; evidence present 52.

### B7. Subtraction-failure class (m confusions at the boundary; order o, i, ii, iii, iv)

| class | count (share / weighted) | harmful (zone) |
|---|---|---|
| (o) saturation | 6 (0.07 / 0.14) | 2 |
| (i) no chroma evidence | 31 (0.35 / 0.32) | 18 |
| (ii) coarse gating | 29 (0.33 / 0.28) | 18 |
| (iii) offset | 12 (0.14 / 0.16) | 6 |
| (iv) other | 10 (0.11 / 0.10) | 5 |

(ii) band width median [IQR]: 14.4 [8.8, 129.5] (n 29). Offset distribution, all at-boundary confusions with a material edge within 8 px: 0-2 px 0, 2-3 px 17, 3-4 px 3, 4-5 px 6, 5-8 px 5.

### B8. Subtraction radius 2 / 3 / 4 px and orientation-aware (parallel material contour within 4 px, < 20 deg)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| radius 2 (frozen) | 353 | 0.921 / 0.943 | 317 | 0.445 / 0.536 | 0.278 / 0.319 | 0.155 / 0.179 | 0.170 / 0.208 | 0.265 / 0.324 |
| radius 3 | 353 | 0.912 / 0.935 | 317 | 0.391 / 0.470 | 0.237 / 0.257 | 0.142 / 0.158 | 0.155 / 0.174 | 0.227 / 0.256 |
| radius 4 | 353 | 0.904 / 0.929 | 317 | 0.347 / 0.414 | 0.221 / 0.237 | 0.126 / 0.138 | 0.139 / 0.155 | 0.192 / 0.228 |
| radius 2 + parallel within 4 px | 353 | 0.909 / 0.933 | 317 | 0.375 / 0.443 | 0.230 / 0.248 | 0.132 / 0.143 | 0.145 / 0.160 | 0.215 / 0.254 |

### C9. Confusion three ways

| m set | n | any-m confusion | boundary confusion | harmful zone | harmful strict |
|---|---|---|---|---|---|
| all m pairs | 317 | 141 (0.44 / 0.54) | 88 (0.28 / 0.32) | 49 (0.15 / 0.18) | 54 (0.17 / 0.21) |
| patch_ok only | 44 | 22 (0.50 / 0.45) | 15 (0.34 / 0.27) | 7 (0.16 / 0.13) | 7 (0.16 / 0.13) |
| detections inside patches excluded | 317 | 122 (0.38 / 0.47) | 84 (0.26 / 0.31) | 48 (0.15 / 0.18) | 53 (0.17 / 0.21) |

### C10-C12. Metrics with and without cluttered / far-field / saturation-touching pairs

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 353 | 0.921 / 0.943 | 317 | 0.445 / 0.536 | 0.278 / 0.319 | 0.155 / 0.179 | 0.170 / 0.208 | 0.265 / 0.324 |
| without cluttered (top decile raw-step density) | 321 | 0.916 / 0.939 | 293 | 0.423 / 0.506 | 0.270 / 0.316 | 0.154 / 0.180 | 0.171 / 0.213 | 0.256 / 0.318 |
| without far field (depth pct >= 90) | 324 | 0.923 / 0.943 | 279 | 0.444 / 0.533 | 0.280 / 0.327 | 0.172 / 0.197 | 0.186 / 0.226 | 0.290 / 0.354 |
| without far field (depth pct >= 80) | 264 | 0.924 / 0.944 | 257 | 0.440 / 0.529 | 0.276 / 0.326 | 0.167 / 0.193 | 0.183 / 0.224 | 0.292 / 0.358 |
| without saturation-touching | 349 | 0.926 / 0.950 | 304 | 0.441 / 0.537 | 0.270 / 0.307 | 0.155 / 0.175 | 0.164 / 0.187 | 0.263 / 0.316 |
| only cluttered | 32 | 0.969 / 0.979 | 24 | 0.708 / 0.731 | 0.375 / 0.341 | 0.167 / 0.173 | 0.167 / 0.173 | 0.375 / 0.365 |
| only far field (>= 90) | 29 | 0.897 / 0.933 | 38 | 0.447 / 0.556 | 0.263 / 0.270 | 0.026 / 0.061 | 0.053 / 0.093 | 0.079 / 0.128 |
| only saturation-touching | 4 | 0.500 / 0.493 | 13 | 0.538 / 0.527 | 0.462 / 0.426 | 0.154 / 0.209 | 0.308 / 0.390 | 0.308 / 0.390 |

Pairs without an export QC angle: 5; of these saturation-touching 5, with a patch >= 50% saturated 5. Saturation-touching pairs with an angle: 12.

### C12. Share of step - material illumination pixels within 2 px of saturated pixels (dev)

| image | illum px | share near saturation |
|---|---|---|
| taiwei_cui_070 | 5402 | 0.000 |
| taiwei_cui_075 | 23171 | 0.004 |
| taiwei_cui_076 | 19694 | 0.001 |
| taiwei_cui_079 | 22965 | 0.002 |
| taiwei_cui_080 | 31271 | 0.000 |
| taiwei_cui_082 | 19924 | 0.001 |
| taiwei_cui_083 | 12707 | 0.000 |
| taiwei_cui_084 | 11958 | 0.000 |
| taiwei_cui_088 | 10104 | 0.000 |
| taiwei_cui_090 | 20094 | 0.000 |

## heldout: all

### A1. Recall misses split (i/b not hit)

| split | count (share of misses: unweighted / weighted) |
|---|---|
| removed by material subtraction | 13 (0.26 / 0.45) |
| fired nearby, gap or offset (1-3 px) | 17 (0.34 / 0.35) |
| did not fire (> 3 px) | 20 (0.40 / 0.20) |

### A2. Thin-band descriptors (i/b pairs)

| | hits | misses |
|---|---|---|
| band width w (erf fit), median [IQR] | 22.8 [12.1, 29.8] (n 546) | 7.5 [5.1, 74.4] (n 47) |
| \|s(8)\|/\|s(2)\|, median [IQR] | 1.1 [0.8, 1.4] (n 547) | 0.4 [0.2, 1.1] (n 50) |
| thin at ratio < 0.3 | 19 (0.03 / 0.02) | 14 (0.28 / 0.23) |
| thin at ratio < 0.4 | 34 (0.06 / 0.04) | 22 (0.44 / 0.40) |
| thin at ratio < 0.5 | 60 (0.11 / 0.08) | 28 (0.56 / 0.53) |
| w < 2 sigma* = 8 px | 93 (0.17 / 0.11) | 24 (0.48 / 0.39) |
| thin (classifier rule) | 50 (0.09 / 0.06) | 28 (0.56 / 0.50) |
| polarity dark band / bright band / step | 86 / 26 / 435 | 22 / 2 / 26 |
| paired-edge flag | 37 (0.07 / 0.06) | 0 (0.00 / 0.00) |

Misses: thin x split

| split | thin (rule) | w < 8 px | median w |
|---|---|---|---|
| removed by material subtraction | 2 (0.15 / 0.19) | 0 (0.00 / 0.00) | 20.0 [15.0, 129.2] (n 11) |
| fired nearby, gap or offset (1-3 px) | 15 (0.88 / 0.82) | 14 (0.82 / 0.78) | 5.9 [5.0, 6.7] (n 17) |
| did not fire (> 3 px) | 11 (0.55 / 0.67) | 10 (0.50 / 0.57) | 7.2 [4.8, 127.2] (n 19) |

### B3/B5. Harm (share of all m pairs)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 597 | 0.916 / 0.944 | 501 | 0.551 / 0.740 | 0.371 / 0.560 | 0.176 / 0.248 | 0.192 / 0.271 | 0.315 / 0.417 |

Standalone boundary confusion (no geometric cover) 186 (0.37 / 0.56) vs harm now: zone 88 (0.18 / 0.25), strict 96 (0.19 / 0.27), weight-based 158 (0.32 / 0.42); latent (at the boundary, covered by geometry) 98 (0.20 / 0.31).

### B4. Geometry relaxes the m boundary (geom w < 0.5 within 2 px of the located boundary), by channel

| | all m pairs | m confused at the boundary |
|---|---|---|
| any channel | 193 (0.39 / 0.47) | 98 (0.53 / 0.56) |
| depth | 9 (0.02 / 0.02) | 2 (0.01 / 0.01) |
| fold | 79 (0.16 / 0.21) | 43 (0.23 / 0.25) |
| laplacian | 183 (0.37 / 0.44) | 95 (0.51 / 0.54) |
| laplacian only | 107 (0.21 / 0.24) | 53 (0.28 / 0.29) |

### B6. Detector-based class (pair chroma gap / floor) x angle class, m confusions at the boundary

| | dark/noisy | lightness-like | chromatic |
|---|---|---|---|
| no chroma evidence | 3 | 121 | 0 |
| weak evidence | 2 | 20 | 0 |
| evidence present | 4 | 19 | 17 |

Same with the detector's own fine D at the boundary (lo 2 / hi 4): no chroma evidence 74; weak evidence 57; evidence present 55.

### B7. Subtraction-failure class (m confusions at the boundary; order o, i, ii, iii, iv)

| class | count (share / weighted) | harmful (zone) |
|---|---|---|
| (o) saturation | 2 (0.01 / 0.02) | 0 |
| (i) no chroma evidence | 123 (0.66 / 0.72) | 54 |
| (ii) coarse gating | 16 (0.09 / 0.08) | 6 |
| (iii) offset | 21 (0.11 / 0.10) | 12 |
| (iv) other | 24 (0.13 / 0.09) | 16 |

(ii) band width median [IQR]: 17.6 [8.9, 52.8] (n 16). Offset distribution, all at-boundary confusions with a material edge within 8 px: 0-2 px 0, 2-3 px 18, 3-4 px 3, 4-5 px 6, 5-8 px 10.

### B8. Subtraction radius 2 / 3 / 4 px and orientation-aware (parallel material contour within 4 px, < 20 deg)

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| radius 2 (frozen) | 597 | 0.916 / 0.944 | 501 | 0.551 / 0.740 | 0.371 / 0.560 | 0.176 / 0.248 | 0.192 / 0.271 | 0.315 / 0.417 |
| radius 3 | 597 | 0.899 / 0.927 | 501 | 0.507 / 0.693 | 0.337 / 0.514 | 0.156 / 0.219 | 0.172 / 0.242 | 0.267 / 0.363 |
| radius 4 | 597 | 0.893 / 0.918 | 501 | 0.485 / 0.669 | 0.333 / 0.507 | 0.152 / 0.212 | 0.168 / 0.235 | 0.250 / 0.343 |
| radius 2 + parallel within 4 px | 597 | 0.901 / 0.926 | 501 | 0.501 / 0.688 | 0.341 / 0.517 | 0.158 / 0.219 | 0.174 / 0.242 | 0.259 / 0.357 |

### C9. Confusion three ways

| m set | n | any-m confusion | boundary confusion | harmful zone | harmful strict |
|---|---|---|---|---|---|
| all m pairs | 501 | 276 (0.55 / 0.74) | 186 (0.37 / 0.56) | 88 (0.18 / 0.25) | 96 (0.19 / 0.27) |
| patch_ok only | 28 | 16 (0.57 / 0.71) | 7 (0.25 / 0.41) | 2 (0.07 / 0.07) | 2 (0.07 / 0.07) |
| detections inside patches excluded | 501 | 245 (0.49 / 0.69) | 168 (0.34 / 0.52) | 78 (0.16 / 0.23) | 85 (0.17 / 0.25) |

### C10-C12. Metrics with and without cluttered / far-field / saturation-touching pairs

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| all | 597 | 0.916 / 0.944 | 501 | 0.551 / 0.740 | 0.371 / 0.560 | 0.176 / 0.248 | 0.192 / 0.271 | 0.315 / 0.417 |
| without cluttered (top decile raw-step density) | 546 | 0.923 / 0.951 | 442 | 0.505 / 0.705 | 0.330 / 0.515 | 0.167 / 0.242 | 0.183 / 0.266 | 0.312 / 0.422 |
| without far field (depth pct >= 90) | 540 | 0.922 / 0.945 | 436 | 0.541 / 0.740 | 0.358 / 0.550 | 0.179 / 0.265 | 0.193 / 0.286 | 0.319 / 0.440 |
| without far field (depth pct >= 80) | 484 | 0.924 / 0.944 | 383 | 0.548 / 0.740 | 0.360 / 0.543 | 0.180 / 0.269 | 0.196 / 0.293 | 0.319 / 0.438 |
| without saturation-touching | 595 | 0.916 / 0.944 | 492 | 0.555 / 0.747 | 0.374 / 0.564 | 0.179 / 0.256 | 0.193 / 0.275 | 0.317 / 0.423 |
| only cluttered | 51 | 0.843 / 0.869 | 59 | 0.898 / 0.908 | 0.678 / 0.778 | 0.237 / 0.277 | 0.254 / 0.296 | 0.339 / 0.393 |
| only far field (>= 90) | 57 | 0.860 / 0.931 | 65 | 0.615 / 0.739 | 0.462 / 0.629 | 0.154 / 0.138 | 0.185 / 0.175 | 0.292 / 0.260 |
| only saturation-touching | 2 | 1.000 / 1.000 | 9 | 0.333 / 0.514 | 0.222 / 0.426 | 0.000 / 0.000 | 0.111 / 0.155 | 0.222 / 0.195 |

Pairs without an export QC angle: 0; of these saturation-touching 0, with a patch >= 50% saturated 0. Saturation-touching pairs with an angle: 11.

### C12. Share of step - material illumination pixels within 2 px of saturated pixels (heldout)

| image | illum px | share near saturation |
|---|---|---|
| baskar_akilan_099 | 11767 | 0.000 |
| baskar_akilan_068 | 19499 | 0.001 |
| acharya_mrudula_103 | 25854 | 0.000 |
| acharya_mrudula_112 | 9368 | 0.000 |
| visaria_keval_076 | 23378 | 0.002 |
| acharya_mrudula_079 | 20424 | 0.000 |
| gade_surabhi_046 | 16588 | 0.007 |
| gade_surabhi_003 | 24622 | 0.000 |
| acharya_mrudula_039 | 42978 | 0.000 |
| acharya_mrudula_101 | 19110 | 0.000 |
| baskar_akilan_047 | 20236 | 0.001 |
| baskar_akilan_076 | 12584 | 0.002 |
| visaria_keval_017 | 33522 | 0.000 |
| amir_adnan_023 | 15846 | 0.001 |
| amir_adnan_096 | 6561 | 0.000 |

