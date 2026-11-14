# Study 1g: ViT ISD at full resolution vs resize-to-512 (25 development images; side check, descriptive)

Method: `study1g_isd.py` docstring. Detections fixed; only the ISD map changes. Check: the project-map recompute reproduces the stored Study 1b z on all pairs (mismatches 0).

## Per-image calibrated ISD scatter (study1d.calibrate; extended-continuation step − material contours)

| image | set | size | regenerated 512 vs project map: max angle (°) | full vs 512: median / p90 angle (°) | 512: contours, bias θ1, q68, σ_ISD (°) | full: contours, bias θ1, q68, σ_ISD (°) |
|---|---|---|---|---|---|---|
| taiwei_cui_070 | dev | 1023×768 | 0.000 | 0.07 / 0.16 | 1 (pooled), +1.47, 3.01, 2.97 | 1 (pooled), +1.14, 2.99, 2.94 |
| taiwei_cui_075 | dev | 1023×768 | 0.000 | 0.26 / 0.58 | 5, -0.20, 7.22, 7.01 | 5, +0.03, 7.30, 7.10 |
| taiwei_cui_076 | dev | 768×1023 | 0.000 | 0.33 / 0.77 | 21, +1.65, 2.78, 2.74 | 21, +1.12, 2.94, 2.90 |
| taiwei_cui_079 | dev | 768×1023 | 0.000 | 0.86 / 1.79 | 4, +0.37, 1.99, 1.55 | 4, +0.51, 4.94, 4.78 |
| taiwei_cui_080 | dev | 768×1023 | 0.000 | 0.42 / 0.78 | 7, +1.77, 3.76, 3.70 | 7, +1.64, 4.04, 3.99 |
| taiwei_cui_082 | dev | 768×1023 | 0.000 | 0.20 / 0.87 | 6, +1.53, 5.52, 5.51 | 6, +2.21, 5.64, 5.63 |
| taiwei_cui_083 | dev | 768×1023 | 0.000 | 0.41 / 0.63 | 33, -0.33, 2.50, 2.45 | 33, +0.01, 2.37, 2.33 |
| taiwei_cui_084 | dev | 1023×768 | 0.000 | 0.47 / 0.78 | 14, +6.32, 6.37, 6.36 | 14, +5.92, 6.51, 6.50 |
| taiwei_cui_088 | dev | 1023×768 | 0.000 | 0.29 / 0.57 | 1 (pooled), +1.47, 3.01, 2.97 | 1 (pooled), +1.14, 2.99, 2.94 |
| taiwei_cui_090 | dev | 1023×768 | 0.000 | 0.61 / 2.50 | 18, -1.02, 5.42, 5.36 | 18, -1.72, 5.91, 5.85 |
| acharya_mrudula_039 | 15 | 768×1023 | 0.000 | 0.53 / 0.80 | 9, +2.39, 1.54, 1.42 | 9, +1.74, 1.51, 1.39 |
| acharya_mrudula_079 | 15 | 768×1023 | 0.000 | 0.15 / 0.19 | 2 (pooled), +1.47, 3.01, 2.97 | 2 (pooled), +1.14, 2.99, 2.94 |
| acharya_mrudula_101 | 15 | 768×1023 | 0.000 | 0.46 / 0.64 | 6, +1.41, 2.15, 2.13 | 6, +1.87, 2.05, 2.02 |
| acharya_mrudula_103 | 15 | 768×1023 | 0.000 | 0.19 / 0.67 | 5, +2.97, 1.30, 1.05 | 5, +2.45, 1.12, 0.81 |
| acharya_mrudula_112 | 15 | 768×1023 | 0.000 | 0.15 / 0.22 | 1 (pooled), +1.47, 3.01, 2.97 | 1 (pooled), +1.14, 2.99, 2.94 |
| amir_adnan_023 | 15 | 768×1023 | 0.000 | 0.98 / 2.38 | 8, +2.12, 1.00, 0.95 | 8, +1.16, 1.20, 1.16 |
| amir_adnan_096 | 15 | 768×1023 | 0.000 | 0.52 / 0.61 | 2 (pooled), +1.47, 3.01, 2.97 | 2 (pooled), +1.14, 2.99, 2.94 |
| baskar_akilan_047 | 15 | 768×1023 | 0.000 | 0.08 / 0.18 | 13, +2.82, 2.33, 2.31 | 13, +2.84, 2.35, 2.34 |
| baskar_akilan_068 | 15 | 768×1023 | 0.000 | 0.12 / 0.24 | 10, -0.58, 2.50, 2.38 | 10, -0.60, 2.42, 2.30 |
| baskar_akilan_076 | 15 | 768×1023 | 0.000 | 0.92 / 1.09 | 4, +3.09, 1.92, 1.90 | 4, +2.11, 1.92, 1.90 |
| baskar_akilan_099 | 15 | 768×1023 | 0.000 | 0.51 / 0.60 | 6, +1.84, 2.59, 2.50 | 6, +2.27, 2.43, 2.34 |
| gade_surabhi_003 | 15 | 768×1020 | 0.000 | 0.30 / 0.76 | 12, -0.33, 3.21, 3.18 | 12, -0.89, 3.21, 3.18 |
| gade_surabhi_046 | 15 | 768×1020 | 0.000 | 0.65 / 0.85 | 20, +0.14, 4.11, 4.05 | 20, +0.79, 3.61, 3.54 |
| visaria_keval_017 | 15 | 768×1365 | 0.000 | 0.52 / 2.91 | 19, -0.86, 0.91, 0.84 | 19, -0.23, 1.31, 1.26 |
| visaria_keval_076 | 15 | 768×1365 | 0.000 | 0.14 / 0.28 | 16, -0.26, 5.38, 5.36 | 16, -0.15, 5.51, 5.49 |

**r512_project:** pooled bias θ1 +1.47°, q68 3.01°, σ_ISD 2.97°; per-image σ_ISD median 2.48° (range 0.84–7.01°, 20 images calibrated on their own contours).

**full:** pooled bias θ1 +1.14°, q68 2.99°, σ_ISD 2.94°; per-image σ_ISD median 2.62° (range 0.81–7.10°, 20 images calibrated on their own contours).

## z AUC, i vs P-COLOURBLIND m (sat_touch excluded; image-bootstrap 95 % CI; n+ / n−)

| map | cue | dev: with WEAK | the 15: with WEAK | pooled: with WEAK | pooled: without WEAK |
|---|---|---|---|---|---|
| resize-512 (project) | z (Study 1b, constant 1.8°) | 0.705 [0.524, 0.908] (26 / 423) | 0.774 [0.589, 0.859] (81 / 498) | 0.761 [0.641, 0.854] (107 / 921) | 0.743 [0.612, 0.845] (91 / 921) |
| resize-512 (project) | z with per-image σ_ISD | 0.664 [0.469, 0.873] (26 / 423) | 0.757 [0.556, 0.857] (81 / 498) | 0.725 [0.573, 0.827] (107 / 921) | 0.701 [0.522, 0.815] (91 / 921) |
| resize-512 (project) | p | 0.683 [0.494, 0.863] (26 / 423) | 0.773 [0.610, 0.849] (81 / 498) | 0.733 [0.591, 0.832] (107 / 921) | 0.712 [0.552, 0.824] (91 / 921) |
| full resolution | z (Study 1b, constant 1.8°) | 0.690 [0.510, 0.887] (26 / 423) | 0.783 [0.605, 0.869] (81 / 498) | 0.760 [0.629, 0.857] (107 / 921) | 0.741 [0.601, 0.846] (91 / 921) |
| full resolution | z with per-image σ_ISD | 0.631 [0.446, 0.826] (26 / 423) | 0.767 [0.560, 0.873] (81 / 498) | 0.720 [0.552, 0.830] (107 / 921) | 0.695 [0.504, 0.817] (91 / 921) |
| full resolution | p | 0.613 [0.411, 0.840] (26 / 423) | 0.791 [0.649, 0.863] (81 / 498) | 0.725 [0.561, 0.833] (107 / 921) | 0.702 [0.529, 0.818] (91 / 921) |

Paired AUC difference (full − 512), pooled with WEAK, same image draws (2000, seed 0):

- z (1.8°): -0.002 [-0.027, +0.014] (107 / 921 pairs defined under both maps)
- z (per-image σ): -0.004 [-0.039, +0.018] (107 / 921 pairs defined under both maps)

## Reading (2026-11-13; 25 development images; side check, descriptive)

**Full-resolution ISD does not change the calibrated scatter or z's discrimination. Keep the resize-to-512 maps.**

- **Reproducibility:** the regenerated 512 maps match the maps the project uses to within 2e-6° on every image, so the
  comparison differs only in resolution.
- **Map difference:** full resolution vs 512 differs by a median of 0.07–0.98° per image (p90 0.16–2.91°).
- **Calibrated ISD scatter** (σ_ISD, own noise removed):
  - per-image median 2.48° at 512 vs 2.62° at full resolution;
  - pooled 2.97° vs 2.94°;
  - the same calibration contours on every image.
  - Larger per-image changes: taiwei_cui_079 1.55 → 4.78°, visaria_keval_017 0.84 → 1.26°, acharya_mrudula_103
    1.05 → 0.81°. Each rests on 4–19 contours.
- **z AUC, i vs P-COLOURBLIND m, pooled, paired difference full − 512 on the same pairs:**
  - z (1.8°): 0.761 → 0.760, Δ −0.002 [−0.027, +0.014];
  - z with per-image σ_ISD: 0.725 → 0.720, Δ −0.004 [−0.039, +0.018].
  - On the 15 the full-resolution z is marginally higher (0.783 vs 0.774); on dev it is lower (0.690 vs 0.705). Both
    are well inside the CIs.
- **Scope:** detections were held fixed (frozen masks), so this isolates the ISD map. A detector re-run on
  full-resolution maps was not done and not asked for.
