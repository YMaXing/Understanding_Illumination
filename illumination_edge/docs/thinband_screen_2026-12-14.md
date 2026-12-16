# Thin-bright-band cue on arm c: report-only pair-level screen (2026-12-14)

**Report only.** It is not registered, not part of any pooled rule, and nothing is adopted.

- **Images:** the 60 train images for the screen; acharya_mrudula_039 (val) as a diagnostic. No test image or
  annotation was read. No solves. OpenCV + numpy on image data.
- **Code:** illumination_edge/thinband_run.py (branch contour-on-d). Outputs:
  illumination_edge/outputs/contour_on_d/thinband/ (git-ignored):
  - results.json `acf86d6efe77384fe7f7d11f0cb668ac8b2a5e9556aec9ec86212b8ef1a44692`;
  - rows.json `0bc739ac7b19db36e8a4029db7757eb2bb20f5e0e507f468699f2741e3f325fd`;
  - info.json `c0bfb8a28497b88ad819da65952a185f26ffd0b9bc15b36e701ea29fac7800ae`.
- **Check:** c's pair relaxations equal round 9's rows exactly (max |diff| 0).

## The cue as implemented

- **Thin bright band:** a ceiling contour dense k = 7 edge centre (label-free; manifest-checked) whose stored b(t)
  profile is classed as a bright band. That means β ≥ 0.5 and polarity +1: two opposite-polarity walls across the
  profile, with the band brighter than both flanks. Its half-maximum width must be ≤ W (finite, not censored).
- **Along-band length:**
  - band centres are linked with contour_vote (ω 40°, g 2), so both walls of a band may join one component;
  - a component with ≥ L centres qualifies.
- **Arm:** every c-relaxed centre (1 − w_c ≥ 0.5) that is a qualifying band centre is called material. R_c is set to 0
  within 5 px, strictly nearer it than the other c-relaxed centres (exact distances; as c_fuse).
- **Random level control:**
  - in each image, the same number of c-relaxed centres, drawn at random (10 draws, seeded by the image name), are
    un-relaxed the same way;
  - a pair's control value is the share of draws that un-relax it.
  - Arm − control is paired over images.
- **Counts and rates:**
  - caught m = m pairs c relaxes (≥ 0.5) that the arm un-relaxes; lost i likewise;
  - net = caught m rate − lost i rate, with rates over all 1,980 m / 2,275 i train pairs, in points;
  - 95% image-bootstrap CIs (2000 resamples, rng 0).

## 1. Against c alone, with the random control (train, 60)

| W, L | centres un-relaxed | caught m | lost i | net [95% CI] | control m / i (mean) | control net | arm − control [CI] |
|---|---|---|---|---|---|---|---|
| 4, 20 | 25,295 | 7 | 0 | +0.35 [+0.11, +0.64] | 3.1 / 1.1 | +0.11 | +0.25 [−0.01, +0.56] |
| 4, 40 | 15,433 | 4 | 0 | +0.20 [+0.00, +0.47] | 1.4 / 0.7 | +0.04 | +0.16 [−0.04, +0.44] |
| 4, 80 | 9,530 | 2 | 0 | +0.10 [+0.00, +0.34] | 1.0 / 0.5 | +0.03 | +0.07 [−0.05, +0.32] |
| 8, 20 | 75,232 | 29 | 11 | +0.98 [+0.11, +1.84] | 8.6 / 3.0 | +0.30 | +0.68 [−0.11, +1.45] |
| 8, 40 | 43,119 | 20 | 9 | +0.61 [−0.12, +1.29] | 4.6 / 2.5 | +0.12 | +0.49 [−0.24, +1.16] |
| 8, 80 | 22,993 | 9 | 9 | +0.06 [−0.54, +0.58] | 1.7 / 1.6 | +0.02 | +0.04 [−0.56, +0.56] |
| **12, 20** | 91,374 | 40 | 16 | **+1.32 [+0.30, +2.29]** | 8.3 / 5.6 | +0.17 | **+1.14 [+0.16, +2.10]** |
| 12, 40 | 54,108 | 32 | 11 | +1.13 [+0.05, +2.19] | 6.6 / 3.7 | +0.17 | +0.96 [−0.10, +1.98] |
| 12, 80 | 28,852 | 18 | 10 | +0.47 [−0.35, +1.36] | 3.7 / 1.0 | +0.14 | +0.33 [−0.48, +1.22] |
| **16, 20** | 92,687 | 41 | 16 | **+1.37 [+0.36, +2.34]** | 11.0 / 3.5 | +0.40 | **+0.97 [+0.06, +1.85]** |
| 16, 40 | 55,028 | 32 | 11 | +1.13 [+0.05, +2.19] | 7.1 / 2.1 | +0.27 | +0.87 [−0.15, +1.85] |
| 16, 80 | 29,453 | 18 | 10 | +0.47 [−0.35, +1.36] | 3.2 / 1.8 | +0.08 | +0.39 [−0.41, +1.23] |

- **Small effect.** Even the largest settings un-relax about 90,000 centres but change only 41 m and 16 i pairs.
  Removing relaxation at some band centres rarely clears a pair's whole segment band.
- **Against the random control,** only W 12 / L 20 and W 16 / L 20 have arm − control CIs above 0.

## 2. Incremental to c_fuse_q02 (only pairs that q02 did not un-relax)

| W, L | caught m | lost i | net [95% CI] | arm − control [CI] |
|---|---|---|---|---|
| 4, 20 | 2 | 0 | +0.10 [+0.00, +0.25] | +0.05 [−0.10, +0.22] |
| 4, 40 / 4, 80 | 0 | 0 | 0.00 | −0.01 / −0.02 |
| 8, 20 | 16 | 10 | +0.37 [−0.19, +0.96] | +0.23 [−0.32, +0.80] |
| 8, 40 | 11 | 8 | +0.20 [−0.34, +0.70] | +0.17 [−0.37, +0.66] |
| 8, 80 | 5 | 8 | −0.10 [−0.56, +0.31] | −0.07 [−0.53, +0.34] |
| 12, 20 | 21 | 15 | +0.40 [−0.23, +1.05] | +0.37 [−0.28, +1.03] |
| 12, 40 | 15 | 10 | +0.32 [−0.35, +0.97] | +0.28 [−0.41, +0.98] |
| 12, 80 | 7 | 9 | −0.04 [−0.55, +0.45] | −0.10 [−0.60, +0.38] |
| 16, 20 | 22 | 15 | +0.45 [−0.20, +1.09] | +0.22 [−0.41, +0.87] |
| 16, 40 | 15 | 10 | +0.32 [−0.35, +0.97] | +0.20 [−0.47, +0.85] |
| 16, 80 | 7 | 9 | −0.04 [−0.55, +0.45] | −0.07 [−0.57, +0.42] |

- **Little is left over c_fuse_q02.** About half the material pairs the cue catches are already caught by q02. Almost
  all of its lost shadow pairs are new: 15 of 16 at W 12–16 / L 20. Every incremental CI spans 0.

## 3. Shadow pairs lost (union over the 12 settings: 16 pairs on 8 images)

The settings that lose each pair are given in brackets. "All W ≥ 8" means the 9 settings W 8–16 × L 20–80.

- **acharya_mrudula_048**
  - t=1794790078969 [6 settings, W ≥ 12]: a cast-shadow edge across a concrete slab, where a narrow sunlit strip lies
    between two shadow bands.
- **acharya_mrudula_076**
  - t=1794791814771 [W 12–16, L 20]: a shadow edge on a vertical pale post or downspout in front of brick. The post's lit
    face is a thin bright strip beside the shadow.
- **acharya_mrudula_101**
  - t=1794275656191 and t=1794275663056 [all W ≥ 8]: a shadow edge on a window ledge. A thin sunlit strip of the sill
    runs between shaded glass and frame.
- **baskar_akilan_013**
  - t=1794681417751, t=1794681425360, t=1794681436909, t=1794681460225 [all W ≥ 8]: a shadow edge on a curved yellow
    painted structure (play equipment). A thin sunlit yellow lip lies between the shaded panel and a dark groove.
  - t=1794681569547 [all W ≥ 8]: the shadow of a yellow tubular rail. The sunlit rail is itself a thin bright band next
    to the shadow edge.
- **taiwei_cui_083**
  - t=1794168414913 [5 settings, W 8–16, L ≤ 40]: a curved shadow on a concrete bollard. A thin sunlit crescent of the rim sits
    between the shadow and the shaded side.
- **taiwei_cui_105**
  - t=1794552861299 and t=1794552866777 [W 12–16, L 20]: a railing's shadow on a pale wall beside gravel. The thin
    sunlit slits between the bars' shadows are the bright bands.
  - t=1794554000375 and t=1794554012755 [W 8–16 or 12–16, L 20]: soft shadow bands on asphalt, from the same railing or
    fence, with narrow lit gaps between them.
- **visaria_keval_076**
  - t=1794270419402 and t=1794270423676 [all W ≥ 8]: a shadow edge on brick beside a white column. A thin sunlit sliver
    along the column's edge forms the band.

**In short:** the lost shadow pairs are sunlit slits and lips. Thin lit gaps between shadows (railing and fence slits,
soft shadow bars) and narrow lit rims beside a shadow (sill, rail, post, bollard, column edge) look exactly like a thin
bright material band.

## 4. Diagnostic on acharya_mrudula_039 (val)

- **No setting catches any of its 25 failing material pairs** (configuration 3, τ* 0.30; all 25 are relaxed by c).
- **None of its 33 c-relaxed shadow pairs is lost.**
- The window trim on 039 is not picked up as a thin bright band by the stored profile class at W ≤ 16. The failing
  edges there are mostly trim / siding and shutter edges, which round 4's diagnostic found to be steps or narrow dark
  grooves, not bright bands.

## Bottom line

- On its own, the cue is small and positive at the shortest lengths (L 20, W ≥ 12: about +1.3 points, and +1.0 to +1.1
  over a random control with CIs above 0).
- It adds nothing measurable to c_fuse_q02.
- Its shadow losses are sunlit slits and lips, so a version that caught more would mainly lose more of those.
- It does not reach 039's failures.
