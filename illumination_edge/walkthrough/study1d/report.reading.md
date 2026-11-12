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
