# Semantic class boundaries as material edges: configuration 3 re-solved (SAM 3 label maps; val 19; information only)

Success criterion (fixed before any solve): lightness-like m passes +10 or more pooled, shadow passes down by 2 or fewer, total passes (i + m + d_R) up.

## Pooled passes and criterion

| arm | i | m | m lightness-like | d_R | all three | Δ m light | Δ i | Δ all | criterion |
|---|---|---|---|---|---|---|---|---|---|
| stored | 400 | 201 | 84 | 148 | 749 | - | - | - | - |
| cls_t0.3_split | 398 | 214 | 94 | 147 | 759 | +10 | -2 | +10 | PASS |
| cls_t0.3_split_edge | 379 | 218 | 95 | 145 | 742 | +11 | -21 | -7 | FAIL |
| cls_t0.5_split | 398 | 209 | 92 | 148 | 755 | +8 | -2 | +6 | FAIL |
| cls_t0.5_split_edge | 381 | 213 | 93 | 149 | 743 | +9 | -19 | -6 | FAIL |

## Same images only (solved images of each arm vs the stored solve on those images)

| arm | images solved | unsolved (stored counted above) | Δ i | Δ m | Δ m light | Δ d_R | solved at R_PAD 1024 |
|---|---|---|---|---|---|---|---|
| cls_t0.3_split | 19 | - | -2 | +13 | +10 | -1 | adke_neel_074, amir_adnan_023, amir_adnan_037, baskar_akilan_004, baskar_akilan_005, baskar_akilan_056, baskar_akilan_072, gade_surabhi_008, gade_surabhi_013, gade_surabhi_046, visaria_keval_017, visaria_keval_036, visaria_keval_069, visaria_keval_074 |
| cls_t0.3_split_edge | 19 | - | -21 | +17 | +11 | -3 | adke_neel_074, adke_neel_083, amir_adnan_023, amir_adnan_037, baskar_akilan_004, baskar_akilan_005, baskar_akilan_056, baskar_akilan_072, gade_surabhi_008, gade_surabhi_013, gade_surabhi_046, visaria_keval_017, visaria_keval_036, visaria_keval_069, visaria_keval_074 |
| cls_t0.5_split | 18 | - | -2 | +8 | +8 | +0 | adke_neel_074, adke_neel_083, amir_adnan_023, amir_adnan_037, baskar_akilan_004, baskar_akilan_056, baskar_akilan_072, gade_surabhi_008, gade_surabhi_013, gade_surabhi_046, visaria_keval_017, visaria_keval_036, visaria_keval_069, visaria_keval_074 |
| cls_t0.5_split_edge | 18 | - | -19 | +12 | +9 | +1 | adke_neel_074, adke_neel_083, amir_adnan_023, amir_adnan_037, baskar_akilan_004, baskar_akilan_056, baskar_akilan_072, gade_surabhi_008, gade_surabhi_013, gade_surabhi_046, visaria_keval_017, visaria_keval_036, visaria_keval_069, visaria_keval_074 |

R_PAD 1024 parity (stored adke_neel_026 inputs re-solved at R_PAD 1024): max |Δ log R| 1.81e-05, max |Δ log L| 1.86e-05, pair calls changed 0.

Eligible pairs: i 466, m 442 (lightness-like 267), d_R 209.

## Per image passes (i / m / m lightness-like / d_R)

| image | stored | cls_t0.3_split | cls_t0.3_split_edge | cls_t0.5_split | cls_t0.5_split_edge |
|---|---|---|---|---|---|
| acharya_mrudula_039 | 28/5/4/12 | 28/5/4/11 | 27/5/4/10 | 28/4/3/11 | 27/4/3/9 |
| acharya_mrudula_079 | 40/21/16/4 | 40/27/21/7 | 37/28/21/7 | 39/25/21/7 | 37/25/20/9 |
| acharya_mrudula_094 | 23/3/3/10 | 23/3/3/10 | 15/3/3/10 | 23/3/3/10 | 15/3/3/10 |
| adke_neel_026 | 35/6/2/12 | 35/6/2/12 | 34/6/2/12 | 35/6/2/12 | 34/6/2/12 |
| adke_neel_074 | 6/1/0/3 | 6/1/0/3 | 6/1/0/4 | 6/1/0/3 | 6/1/0/4 |
| adke_neel_083 | 17/4/4/6 | 17/4/4/6 | 17/4/4/6 | 17/4/4/6 | 17/4/4/6 |
| amir_adnan_023 | 28/6/3/6 | 28/7/5/5 | 27/9/6/4 | 28/6/4/5 | 27/7/5/4 |
| amir_adnan_037 | 21/17/5/7 | 21/17/5/7 | 21/19/6/7 | 21/17/6/7 | 21/19/7/7 |
| baskar_akilan_004 | 8/2/1/11 | 8/2/1/11 | 6/3/2/11 | 8/2/1/11 | 6/3/2/11 |
| baskar_akilan_005 | 27/36/0/6 | 26/36/0/6 | 26/36/0/5 | 27/36/0/6 (r) | 27/36/0/6 (r) |
| baskar_akilan_056 | 0/3/2/6 | 0/3/2/6 | 0/3/2/6 | 0/3/2/6 | 0/3/2/6 |
| baskar_akilan_072 | 21/8/7/7 | 21/9/8/7 | 21/8/7/7 | 21/9/8/7 | 21/7/6/7 |
| gade_surabhi_008 | 25/10/6/11 | 26/8/4/10 | 27/7/4/11 | 26/8/4/10 | 27/10/6/11 |
| gade_surabhi_013 | 13/5/2/7 | 14/5/2/5 | 13/5/2/6 | 14/5/2/6 | 13/5/2/7 |
| gade_surabhi_046 | 14/6/0/9 | 14/6/0/9 | 14/6/0/10 | 14/6/0/9 | 14/6/0/10 |
| visaria_keval_017 | 34/14/3/12 | 33/15/4/12 | 30/17/5/11 | 33/14/3/12 | 31/16/4/11 |
| visaria_keval_036 | 28/20/15/10 | 27/20/15/9 | 28/19/14/9 | 27/20/15/9 | 28/19/14/9 |
| visaria_keval_069 | 27/24/9/1 | 26/30/12/3 | 25/29/11/1 | 26/30/12/3 | 25/29/11/2 |
| visaria_keval_074 | 5/10/2/8 | 5/10/2/8 | 5/10/2/8 | 5/10/2/8 | 5/10/2/8 |

(r) = reused: the stored solve (split map unchanged) or, for split_edge, the split solve (w unchanged).

## A4 Part 2 measures (L share of the inside - ring darkening; R offset vs ring)

| object | stored | cls_t0.3_split | cls_t0.3_split_edge | cls_t0.5_split | cls_t0.5_split_edge |
|---|---|---|---|---|---|
| amir_adnan_037/blue_car | 0.41; -0.77 | -0.15; -1.90 | -0.16; -1.64 | -0.22; -1.97 | -0.18; -1.67 |
| amir_adnan_037/silver_car | 1.05; -0.19 | 0.38; -0.86 | 0.22; -1.11 | 0.51; -0.76 | 0.39; -0.94 |
| acharya_mrudula_079/red_car | 0.02; -0.54 | 0.02; -0.55 | 0.03; -0.57 | 0.02; -0.55 | 0.03; -0.57 |
| acharya_mrudula_079/hydrant | 0.35; -1.43 | 0.35; -1.46 | 0.32; -1.34 | 0.33; -1.51 | 0.32; -1.35 |
| baskar_akilan_004/orange_object | - | - | - | - | - |
| gade_surabhi_008/dark_grey_car | 1.21; +0.53 | 0.84; -0.27 | 0.68; -0.39 | 1.04; -0.02 | 1.00; +0.00 |
| gade_surabhi_008/dark_bin | 0.99; -0.07 | 0.97; -0.36 | 0.79; -0.79 | 0.94; -0.48 | 0.82; -0.84 |
| gade_surabhi_013/blue_car_hood | 0.66; -0.49 | 0.87; -0.20 | 0.75; -0.38 | 0.75; -0.36 | 0.69; -0.47 |
| gade_surabhi_013/white_car_door | - | - | - | - | - |
| gade_surabhi_013/white_car_rear_wheel | 1.05; +0.01 | 0.84; -0.54 | 0.55; -0.97 | 0.85; -0.51 | 0.56; -0.94 |

## Final relative gap (iterations) per solve; tolerance 1e-3, cap 20,000

| image | stored | cls_t0.3_split | cls_t0.3_split_edge | cls_t0.5_split | cls_t0.5_split_edge |
|---|---|---|---|---|---|
| acharya_mrudula_039 | 0.0314 (20000) | 0.0275 (20000) | 0.0193 (20000) | 0.0269 (20000) | 0.0264 (20000) |
| acharya_mrudula_079 | 0.0033 (20000) | 0.0089 (20000) | 0.0018 (20000) | 0.0090 (20000) | 0.0025 (20000) |
| acharya_mrudula_094 | 0.0749 (20000) | 0.0385 (20000) | 0.0319 (20000) | 0.0385 (20000) | 0.0319 (20000) |
| adke_neel_026 | 0.0951 (20000) | 0.0957 (20000) | 0.0939 (20000) | 0.0957 (20000) | 0.0939 (20000) |
| adke_neel_074 | 0.0016 (20000) | 0.0013 (20000) | 0.0014 (20000) | 0.0013 (20000) | 0.0014 (20000) |
| adke_neel_083 | 0.0016 (20000) | 0.0015 (20000) | 0.0014 (20000) | 0.0015 (20000) | 0.0014 (20000) |
| amir_adnan_023 | 0.0022 (20000) | 0.0023 (20000) | 0.0018 (20000) | 0.0023 (20000) | 0.0018 (20000) |
| amir_adnan_037 | 0.0502 (20000) | 0.0561 (20000) | 0.0457 (20000) | 0.0511 (20000) | 0.0447 (20000) |
| baskar_akilan_004 | 0.0615 (20000) | 0.0405 (20000) | 0.0346 (20000) | 0.0412 (20000) | 0.0356 (20000) |
| baskar_akilan_005 | 0.1905 (20000) | 0.0820 (20000) | 0.0769 (20000) | 0.1905 (20000) r | 0.1905 (20000) r |
| baskar_akilan_056 | 0.0039 (20000) | 0.0049 (20000) | 0.0032 (20000) | 0.0034 (20000) | 0.0030 (20000) |
| baskar_akilan_072 | 0.0303 (20000) | 0.0238 (20000) | 0.0271 (20000) | 0.0237 (20000) | 0.0259 (20000) |
| gade_surabhi_008 | 0.0136 (20000) | 0.0129 (20000) | 0.0086 (20000) | 0.0140 (20000) | 0.0103 (20000) |
| gade_surabhi_013 | 0.0332 (20000) | 0.0336 (20000) | 0.0223 (20000) | 0.0340 (20000) | 0.0227 (20000) |
| gade_surabhi_046 | 0.0145 (20000) | 0.0141 (20000) | 0.0127 (20000) | 0.0141 (20000) | 0.0127 (20000) |
| visaria_keval_017 | 0.0534 (20000) | 0.0494 (20000) | 0.0436 (20000) | 0.0573 (20000) | 0.0502 (20000) |
| visaria_keval_036 | 0.0010 (20000) | 0.0010 (20000) | 0.0010 (20000, conv) | 0.0010 (20000) | 0.0010 (20000, conv) |
| visaria_keval_069 | 0.0069 (20000) | 0.0078 (20000) | 0.0074 (20000) | 0.0079 (20000) | 0.0075 (20000) |
| visaria_keval_074 | 0.0215 (20000) | 0.0193 (20000) | 0.0177 (20000) | 0.0187 (20000) | 0.0183 (20000) |
