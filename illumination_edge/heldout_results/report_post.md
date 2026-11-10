# Held-out post-scoring analyses (descriptive; computed from report.json, no re-scoring)

Consistency with the frozen scorer's report: identical (D(0.25) -0.000440 vs -0.000440; CI [-0.0146, 0.0095] vs [-0.0146, 0.0095]).

## Absolute primary metrics (|s|-weighted, sigma* = 4; image bootstrap 2000, seed 0)

| method | i+b recall [CI] | m-confusion, contours >= 16 px [CI] | any-m confusion [CI] |
|---|---|---|---|
| step_minus_material | 0.944 [0.9183, 0.9679] | 0.637 [0.4417, 0.7819] | 0.740 [0.589, 0.8491] |
| challenger_bc_s4 | 0.956 [0.9332, 0.9771] | 0.686 [0.5116, 0.8164] | 0.771 [0.625, 0.8729] |

Paired, challenger - baseline: delta_recall +0.0120 [0.0, 0.0297]; delta_confusion_long +0.0496 [0.0099, 0.1158]; delta any-m confusion +0.0310 [-0.0003, 0.0816]; D(0.25) -0.0004 [-0.0146, 0.0095]; D(0.5) -0.0128 [-0.0406, 0.0014].

## Leave-one-image-out ranges (descriptive; 15 subsets of 14 images)

| quantity | all 15 | LOO min (image left out) | LOO max (image left out) |
|---|---|---|---|
| D(0.25) | -0.0004 | -0.0033 (amir_adnan_096) | +0.0044 (gade_surabhi_003) |
| D(0.5) | -0.0128 | -0.0189 (baskar_akilan_047) | -0.0039 (gade_surabhi_003) |
| d_rec | +0.0120 | +0.0052 (amir_adnan_096) | +0.0138 (baskar_akilan_047) |
| d_conf_long | +0.0496 | +0.0332 (gade_surabhi_003) | +0.0654 (baskar_akilan_047) |
| base_rec | +0.9438 | +0.9350 (baskar_akilan_047) | +0.9510 (visaria_keval_017) |
| chal_rec | +0.9558 | +0.9488 (baskar_akilan_047) | +0.9626 (visaria_keval_017) |
| base_conf_long | +0.6366 | +0.5341 (baskar_akilan_047) | +0.6564 (amir_adnan_023) |
| chal_conf_long | +0.6862 | +0.5995 (baskar_akilan_047) | +0.7093 (amir_adnan_023) |

Bootstrap lower bound of D on each 14-image subset (2000 draws, seed 0): D(0.25) lower bound > 0 in 0 / 15 subsets, D(0.5) in 0 / 15. Range of the D(0.25) lower bound: [-0.0183, -0.0034]. Descriptive only; the decision uses all 15 images.

## Per-image results (|s|-weighted, sigma* = 4)

| image | i/b pairs | m pairs | sum |s| i/b | sum |s| m | recall base | recall chal | conf_long base | conf_long chal | any-m conf base | any-m conf chal | D(0.25) on this image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baskar_akilan_099 | 19 | 21 | 17.09 | 14.51 | 1.000 | 1.000 | 0.714 | 0.714 | 0.762 | 0.762 | +0.0000 |
| baskar_akilan_068 | 66 | 46 | 88.35 | 31.32 | 0.953 | 0.979 | 0.528 | 0.612 | 0.693 | 0.768 | +0.0046 |
| acharya_mrudula_103 | 31 | 31 | 39.50 | 25.06 | 0.884 | 0.884 | 0.584 | 0.699 | 0.657 | 0.745 | -0.0286 |
| acharya_mrudula_112 | 18 | 16 | 28.49 | 8.32 | 1.000 | 1.000 | 0.531 | 0.531 | 0.688 | 0.688 | +0.0000 |
| visaria_keval_076 | 71 | 54 | 72.51 | 23.18 | 0.945 | 0.945 | 0.322 | 0.338 | 0.341 | 0.338 | -0.0040 |
| acharya_mrudula_079 | 51 | 49 | 57.70 | 32.43 | 0.923 | 0.923 | 0.417 | 0.417 | 0.568 | 0.547 | +0.0000 |
| gade_surabhi_046 | 22 | 15 | 13.92 | 10.67 | 0.930 | 0.930 | 0.717 | 0.717 | 0.717 | 0.717 | +0.0000 |
| gade_surabhi_003 | 30 | 31 | 45.77 | 23.74 | 0.920 | 0.920 | 0.459 | 0.785 | 0.572 | 0.898 | -0.0816 |
| acharya_mrudula_039 | 35 | 33 | 49.18 | 52.59 | 0.978 | 0.978 | 0.862 | 0.862 | 0.968 | 0.968 | +0.0000 |
| acharya_mrudula_101 | 36 | 34 | 49.77 | 29.15 | 1.000 | 1.000 | 0.501 | 0.501 | 0.636 | 0.611 | +0.0000 |
| baskar_akilan_047 | 64 | 64 | 103.26 | 102.92 | 1.000 | 1.000 | 0.957 | 0.957 | 0.959 | 0.959 | +0.0000 |
| baskar_akilan_076 | 15 | 15 | 13.06 | 13.23 | 0.983 | 0.983 | 0.789 | 0.827 | 0.827 | 0.827 | -0.0095 |
| visaria_keval_017 | 73 | 42 | 105.10 | 21.70 | 0.899 | 0.914 | 0.307 | 0.307 | 0.545 | 0.545 | +0.0142 |
| amir_adnan_023 | 48 | 35 | 39.77 | 27.12 | 0.908 | 0.908 | 0.347 | 0.347 | 0.606 | 0.590 | +0.0000 |
| amir_adnan_096 | 18 | 15 | 35.31 | 8.82 | 0.849 | 1.000 | 0.000 | 0.787 | 0.503 | 0.822 | -0.0463 |

## Dev vs held-out (dev = v2 development set, used to design and select the methods: NOT unbiased)

| quantity | dev, 10 images (not unbiased) | dev without 084 (not unbiased) | held-out, 15 images (unbiased) |
|---|---|---|---|
| step_minus_material i+b recall | 0.885 [0.776, 0.9672] | 0.943 [0.8957, 0.9756] | 0.944 [0.9183, 0.9679] |
| challenger_bc_s4 i+b recall | 0.917 [0.8324, 0.983] | 0.961 [0.9186, 0.9886] | 0.956 [0.9332, 0.9771] |
| step_minus_material conf_long | 0.365 [0.2917, 0.4546] | 0.356 [0.2745, 0.4735] | 0.637 [0.4417, 0.7819] |
| challenger_bc_s4 conf_long | 0.404 [0.3249, 0.486] | 0.393 [0.3048, 0.5011] | 0.686 [0.5116, 0.8164] |
| step_minus_material any-m conf | 0.538 [0.4694, 0.6056] | 0.536 [0.4539, 0.6221] | 0.740 [0.589, 0.8491] |
| challenger_bc_s4 any-m conf | 0.557 [0.4769, 0.6171] | 0.552 [0.4619, 0.6293] | 0.771 [0.625, 0.8729] |
| delta_recall | +0.0322 [0.0029, 0.0629] | +0.0187 [0.0, 0.0498] | +0.0120 [0.0, 0.0297] |
| delta_confusion_long | +0.0391 [0.016, 0.0577] | +0.0376 [0.0079, 0.0594] | +0.0496 [0.0099, 0.1158] |
| D(0.25) | +0.0224 [-0.0047, 0.0502] | +0.0093 [-0.0075, 0.0348] | -0.0004 [-0.0146, 0.0095] |
| D(0.5) | +0.0126 [-0.0128, 0.0383] | -0.0001 [-0.017, 0.0215] | -0.0128 [-0.0406, 0.0014] |

