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
