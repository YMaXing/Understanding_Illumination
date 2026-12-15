# L-step flag on relaxed edges (lstep_p25): pixel-level check (report only, 2026-12-14)

Owner go for item 2b of illumination_edge/docs/iteration_screens_2026-12-14.md. **Registered before computation**
(DECISIONS.md, "REGISTRATION: L-step flag on relaxed edges", commit d64018c). Report only; nothing adopted. No test
image or test annotation was read.

**Outcome:** the gate fails for both arms on val 19, so **no two-round solve was run**.

| Arm | Val 19, flag − control, failing-m net (points) [95% CI] | Gate |
|---|---|---|
| Configuration 3 | +0.59 [−4.41, +4.44] | fail |
| c | −0.76 [−8.03, +6.68] | fail |

## The rule, as registered

- **Reference steps:** the image's confident-shadow L steps (bundle graph step nodes with p_illum ≥ 0.9 and w ≤ 0.1;
  |Δℓ| at ±6 px along the smoothed-image normal, 3×3 valid medians; kept when ≥ 0.2). Threshold t = their 25th
  percentile. ℓ = mean over channels of the round-1 log L.
- **Flag:** a ceiling_contour k = 7 edge centre with arm relaxation ≥ 0.5 whose |Δℓ|, measured the same way, is below
  t.
- **Removal:** relaxation set to 0 within 5 px of a flagged centre, where it is strictly nearer than any unflagged
  centre (as c_fuse); w′ = configuration 3's shaping of the new R.
- **Readout:** the pair's relaxation along its A–B segment, before and after. Net = failing m caught / all m − i lost
  / all i. Level control: w^p matched on lost i (ties broken at random, in expectation). Image bootstrap, 2,000
  resamples.
- **Post hoc:** the direction and the 25th percentile were chosen on train 60, so train is in-sample. Val is the clean
  check.
- **Correction:** the registration named the 084 image wrongly (acharya_mrudula_084; it is taiwei_cui_084). This was
  corrected in the entry before any image was computed.

**Checks:**
- **Weights:** w from the registered R equals each arm's bundle w exactly on all 80 images.
- **Pair relaxations:** the round-1 values equal iter_pairs.py's exactly.
- **Coverage:** every image has at least 20 reference steps, and every pair has a grade.

## Results at the registered 25th percentile

Counts are pairs. Nets are in points (rates over all m and all i of the set). "Caught m (failing)" counts all
relaxed m un-relaxed, with the failing ones in brackets.

| Arm | Set | Caught m (failing) | Control m (failing) | Lost i (failing / weak band) | Net, failing m | Control | **Flag − control** | Flag − control, all m |
|---|---|---|---|---|---|---|---|---|
| Configuration 3 | train 60 | 430 (120) | 125.9 (59.0) | 92 (50 / 1) | +2.02 [−0.30, +4.27] | −1.07 | **+3.08 [+0.89, +5.27]** | +15.36 [+11.66, +19.02] |
| Configuration 3 | val 19 | 98 (22) | 40.1 (18.9) | 28 (13 / 1) | −1.82 [−6.83, +2.46] | −2.41 | **+0.59 [−4.41, +4.44]** | +10.98 [+4.48, +16.97] |
| Configuration 3 | 084 | 41 (4) | 28.8 (6.5) | 35 (35 / 0) | −32.08 | −29.62 | −2.47 | +12.17 |
| c | train 60 | 446 (149) | 329.0 (125.0) | 124 (59 / 34) | +2.07 [−0.43, +4.64] | +0.86 | **+1.21 [−1.79, +4.08]** | +5.91 [+1.75, +9.99] |
| c | val 19 | 115 (47) | 120.0 (51.0) | 41 (21 / 11) | +0.14 [−6.29, +6.25] | +0.90 | **−0.76 [−8.03, +6.68]** | −0.95 [−8.27, +5.93] |
| c | 084 | 32 (2) | 11.0 (0.0) | 13 (13 / 5) | −11.40 | −13.40 | +2.00 | +21.00 |

**Other percentiles (reported, not used for the decision):** flag − control, failing-m net, points [CI].

| Arm | Set | P10 | P25 | P40 |
|---|---|---|---|---|
| Configuration 3 | train 60 | −0.29 [−1.88, +1.09] | +3.08 [+0.89, +5.27] | +6.52 [+3.76, +9.17] |
| Configuration 3 | val 19 | +0.05 [−2.32, +2.83] | +0.59 [−4.41, +4.44] | +1.77 [−5.07, +6.85] |
| c | train 60 | +0.20 [−1.43, +1.68] | +1.21 [−1.79, +4.08] | +1.21 [−3.58, +5.91] |
| c | val 19 | −0.57 [−5.28, +4.30] | −0.76 [−8.03, +6.68] | −2.28 [−13.37, +10.18] |

**039:**
- Configuration 3: 2 of its 25 failing m are caught and 1 shadow pair is lost.
- c: 0 of 26 caught, 0 lost.

## Reading

- **Val does not confirm.** On val 19, the flag catches about as many failing material pairs as the level control
  that loses the same shadow pairs. Configuration 3: 22 failing m caught against 18.9 for the control. c: 47 against
  51. Both CIs are wide and centred near 0.
- **The pixel-level version is weaker than the pair-level screen even in-sample.**
  - Configuration 3: +3.08 on train 60, against +7.19 at pair level.
  - c: +1.21 on train 60, with its CI spanning 0, against +3.80 at pair level.
- **The flag is broad at pixel level.** At P25 it flags about half of all relaxed centres:
  - configuration 3: 864,325 of 1,784,546 on train, 279,276 of 575,450 on val 19;
  - c: 648,484 of 1,115,953 on train, 209,680 of 394,089 on val 19.

  The reference steps are strong steps (|Δℓ| ≥ 0.2), so their 25th percentile lies above many ordinary relaxed
  centres, shadow ones included.
- **The all-m net looks good for configuration 3** (val +10.98 [+4.48, +16.97]), but it is the same circularity seen
  in 2b. Most material pairs caught already pass, so un-relaxing them changes no outcome. The registered decision
  quantity counts failing m only.
- **Concentration on val:** the failing m caught fall on 11 images (configuration 3) and 15 images (c). The top five
  images hold 73% and 70% of them, against 42% and 38% on train.
- **084:** for configuration 3, the flag loses 35 of 92 relaxed shadow pairs, all already failing. For c it loses
  13 of 76.

## Weak-band shadow pairs lost (round-1 relaxation 0.5–0.8), at P25

"Passing" marks a pair that passes in round 1, which un-relaxing could make fail. Every other pair here already fails.

- **Configuration 3** (only 12 relaxed train and 2 relaxed val shadow pairs are in the weak band; its relaxation sits
  at the 0.95 floor):
  - train: amir_adnan_080 0.58;
  - val 19: gade_surabhi_008 0.58 (passing).
- **c, train 60:** 34 lost of 223 weak-band relaxed shadow pairs; 8 of the 34 are passing.
  - acharya_mrudula_048: 0.71, 0.80
  - acharya_mrudula_076: 0.71
  - acharya_mrudula_103: 0.62
  - adke_neel_099: 0.58 (passing)
  - amir_adnan_071: 0.73 (passing), 0.75 (passing)
  - baskar_akilan_013: 0.80 (passing), 0.78, 0.72
  - baskar_akilan_030: 0.64, 0.65
  - gade_surabhi_003: 0.69, 0.60
  - taiwei_cui_076: 0.80
  - taiwei_cui_079: 0.57, 0.72, 0.52
  - taiwei_cui_083: 0.70, 0.73
  - taiwei_cui_088: 0.59 (passing)
  - taiwei_cui_089: 0.60
  - taiwei_cui_105: 0.71 (passing), 0.58, 0.59, 0.76
  - visaria_keval_018: 0.59, 0.75, 0.72, 0.80 (passing)
  - visaria_keval_025: 0.72 (passing)
  - visaria_keval_037: 0.79
  - visaria_keval_076: 0.68
  - visaria_keval_094: 0.77
- **c, val 19:** 11 lost of 49 weak-band relaxed shadow pairs; 4 of the 11 are passing.
  - adke_neel_074: 0.61 (passing), 0.64 (passing)
  - gade_surabhi_013: 0.69 (passing)
  - gade_surabhi_046: 0.77 (passing)
  - visaria_keval_017: 0.70
  - visaria_keval_036: 0.78, 0.79, 0.76
  - visaria_keval_069: 0.70, 0.64, 0.61
- **c, 084:** taiwei_cui_084: 0.56, 0.64, 0.58, 0.52, 0.71 (all failing).

## Step 3 (two-round solve)

Not run. The registered gate required the val 19 flag − control net above 0 with its CI lower bound above 0, for an
arm. Neither arm meets it. No weights were exported, no bundle was built and no GPU time was used.

## Files

- **Code:** illumination_edge/lstep_run.py (branch contour-on-d):
  - `run` computes the per-image flags, w′ and pair relaxations;
  - `report` computes the readouts.
- **Outputs:** illumination_edge/outputs/contour_on_d/lstep/ (git-ignored): results.json, tables.md, and
  images/<stem>.json and .npz (flagged centres, |Δℓ|, |ΔR|, normals). They are listed with SHA-256 in that folder's
  SHA256SUMS, and the main ones are also in the DECISIONS.md entry.
