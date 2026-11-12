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
