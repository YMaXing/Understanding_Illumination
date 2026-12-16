# Geometry audit and iteration screens on first-round outputs (report only, 2026-12-14)

Owner request, contour/eval session. **Report only: not registered, nothing adopted, no solves.**
- Train 60 for the screens. acharya_mrudula_039 (val) is a diagnostic only.
- The val pairs are read for item 2d only, as the brief asks ("on val pairs and on 084's blue paint").
- No test image or test annotation was read. Every loader refuses a test stem.

**First-round outputs used:**
- **Configuration 3, train:** the stored 20k snapshot that pipeline_eval grades as a_cfg3.snapshot20k. log L =
  x0·n + x1·g, with n the a_cfg3 bundle's isd, and log R = ℓI − log L.
- **Configuration 3, val:** the e2e_cfg3 optimum (stage6's cfg3.batch20k).
- **Arm c:** runs/c_disc_conf.g_none.r_frozen.
- **ℓI** = log(max(I, 1)) of the canonical image. The solver's own log R equals ℓI − log L to within 7e-7.
- **Graded outcomes:** eligible and failing at τ* 0.30. Train from eval/stage1_rerank60/rows.json; 039 from
  eval/stage6/rows.json.
- **Rates and CIs:** rates are over all train pairs of the type (i 2,275, m 1,980). CIs come from the image bootstrap
  (2,000 resamples, rng 0), as in contour-on-d.

## Summary

| Item | Result | Two-round solve proposed? |
|---|---|---|
| 1. Depth-only split repair | Depth edges are watershed ridges in the frozen S1 units. Almost no group boundary is depth-only: 26–41 of 35,920 qualify, because the H29 material detector fires at 98% of the occlusion boundaries. The repair fixes 0–1 of 180 failing long-range pairs. | No |
| 2a. SAM 2.1 on solved R | Worse than SAM on the image on both counts. It splits more shadow pairs (configuration 3 38.9%, c 36.3%, vs 26.7% on the image) and separates fewer material pairs (62.6% / 65.2% vs 68.8%; c's failing lightness-like 58.4% vs 70.0%; 039's failing 8/25 and 10/26 vs 23/25 and 23/26). | No |
| 2b. L checks on relaxed edges | The bright side above the lit level never beats the level control. An L step **below** the image's confident-shadow range (P25) flags failing material pairs well above the level control on both arms: configuration 3 +142 m, net +7.19 [+4.92, +9.42]; c +75 m, +3.80 [+1.13, +6.57]. | **Yes:** proposed below, not run |
| 2c. Shadows left in R | Same-group, ISD-aligned R steps catch 12–25% of failing shadow pairs. They hit about as many passing material pairs, so the net is about 0 (every CI spans 0). It beats a random flag only because a random flag is harmful. | No |
| 2d. Local ISD from L steps | On val shadow pairs the stored ISD is already a median 1.5° from the pair's own step; the local estimate gains 0.3–0.45°. On 084's blue paint the stored ISD is 7.3° off and the local estimate is worse (14° and 75°). | No |

## 1. Geometry audit

**Which region builders use depth or fold edges** (pipeline-study bundles; file:line in codebase-pipeline):

| Region map | Depth occlusion edges | Fold edges |
|---|---|---|
| **r_frozen** (configuration 3; region_builder_v3, GAEC) | **Yes, at S1.** `edge_pipeline/tools/s1_worker.py:96-100` sets ridge = raw step ∪ H29 material ∪ geom_v1_1 `depth_edge_mask` (nearest-upsampled) to the surface maximum, so the S1 watershed lines follow occlusions. At S2, coverage is p_mat only (`depth_edges_bound_regions: false`, `regions.py:387-392`), so units cut only by an occlusion can merge back. The soft GAEC score's GBT has a depth feature (dZ; `shadow_score.py`). | No |
| **r_cand** | Yes: everything r_frozen has, plus S2 coverage of pixels within r_b 2 of an occlusion edge (`region_variants.py:83-108`, flag true in the source bundle). The pipeline-study bundle's provenance copy still says false. | No |
| r_candlink | As r_cand; linking adds none. | No |
| Group variants (split_*, v1–v4, lift, cap) | Only through their base map (cand coverage includes occlusion); the relabelling rules use no geometry. | No |

- **Geometry axis g_*:** weights only. `pipeline_bundles.py:152-171` sets w = clip(min(1 − 0.95R, T_geom), 0.05, 1).
  Region slots are identical across g_*.
- **Linking uses no geometry.** material_linking (χ, b, Sobel σ, orientation histogram), linking.py (D_mu, texture)
  and region_linking* have no depth, normal, fold or geometry term.
- **Checked here:** configuration 3's and arm c's group_ids are identical on all 61 images, and group_ids = region/s2.

**Definitions used (readings, flagged):**
- **Boundary (u, v):** the Γ_uv pixels of the region builder (gamma_triples).
- **Depth boundary:** at least 50% of its pixels within 2 px (r_b) of a depth_edge_mask pixel.
- **No material edge:** the share of its pixels within 4 px of an H29 material edge (`mat.edges_h29`) is 0
  (strict) or at most 0.1 (lenient).
- **Colour match:** the builder's own `region_distance` (the material detector's D_mu on the groups' median-core
  levels, α 0.06, floor 0.03, in-plane texture) ≤ 2.0, the detector's lo threshold (`veto_threshold`).
- **Pair ends:** the patch-majority group at each end.
- **Repair:** union-find over the qualifying boundaries.

**Counts (train 60; frozen regions; 14,960 groups; 35,920 boundaries):**
- **Depth boundaries:** 3,155. Fold boundaries (fold_w_net < 0.5, information): 3,304.
- **Depth-only boundaries:** 26 strict, 41 lenient.
- **Why so few:**
  - 98% of depth boundaries have an H29 material edge within 4 px. The median share of the boundary is 1.0: the
    detector fires at the occlusion itself.
  - Their median colour distance is 3.8, against the threshold of 2.0.

**Failing long-range (d_R) pairs:**

| | Configuration 3 | c |
|---|---|---|
| Failing d_R pairs | 180 | 167 |
| Ends in different groups | 179 | 167 |
| Segment crosses a depth boundary (any material or colour) | 64 | 59 |
| Crosses a depth-only boundary, strict / lenient | 1 / 3 | 0 / 1 |
| **Fixed by the repair** (ends now in one group), strict / lenient | **0 / 1** | **0 / 1** |
| Passing d_R pairs joined, strict / lenient | 0 / 0 | 0 / 0 |

**Pairs wrongly joined by the repair** (train, all types; strict / lenient):
- material: 0 / 1 of 1,252 that span two groups;
- shadow: 0 / 0;
- 039: none either way (0 of 3 failing d_R fixed; 0 m joined).

**Sensitivity (information): the depth condition alone, with looser material and colour conditions.**

| Material share ≤ | Colour ≤ | Boundaries | Failing d_R fixed (cfg3 / c) | m wrongly joined | i joined |
|---|---|---|---|---|---|
| 0.5 | 2 | 207 | 2 / 2 | 3 | 1 |
| any | 2 | 968 | 7 / 7 | 34 | 6 |
| any | 4 | 1,650 | 23 / 24 | 63 | 19 |
| any | any (all depth boundaries) | 3,155 | 48 / 49 | 192 | 81 |

- **Control without the depth condition** (no material edge and colour match only; lenient): it fixes 9 / 10 failing
  d_R and wrongly joins 60 m.
- **Reading:** occlusion boundaries mostly separate different materials, or the same material under a visible
  colour change. Re-joining across them joins material pairs about 4 times as often as it fixes a long-range pair.
  No two-round solve is proposed.

## 2a. SAM 2.1 on the tone-mapped solved R

**Setup:**
- **Input:** each arm's solved log R (train 60 + 039; 122 maps), tone-mapped as phase8i's `_png_one`: exp, scale by
  P99.5 of the channel max over valid pixels, clip, gamma 1/2.2.
- **Model:** SAM 2.1 base-plus, automatic masks with round 7's phase8i_sam.py settings (32×32 grid, IoU ≥ 0.8,
  stability ≥ 0.92, NMS 0.7, min area 100). CPU, 4 threads, about 40–70 s per map.
- **Pair readout:** each end's label is the majority SAM label in its patch (round 7's `patch_label`). A pair is
  split (i) or separated (m) when the two labels differ.
- **Comparison:** round 7's SAM on the image (rows `diff.bplus`), on the same pairs. Both / R only / image only are
  the paired counts.

**Train 60:**

| Population | n | R, cfg3 | R, c | Image | cfg3 both / R only / image only | c both / R only / image only |
|---|---|---|---|---|---|---|
| Shadow pairs, all (split, lower is better) | 2,275 | 38.9% | 36.3% | 26.7% | 395 / 489 / 212 | 412 / 413 / 195 |
| Shadow pairs, c-relaxed | 2,141 | 39.7% | 37.2% | 27.4% | 384 / 467 / 203 | 401 / 395 / 186 |
| Shadow pairs, failing (arm's own) | 414 / 399 | 56.0% | 48.4% | 24.9% / 26.3% | 77 / 155 / 26 | 74 / 119 / 31 |
| Shadow pairs, passing (arm's own) | 1,838 / 1,853 | 35.4% | 34.1% | 27.4% / 27.1% | 318 / 333 / 186 | 338 / 294 / 164 |
| Material pairs, all (separated, higher is better) | 1,980 | 62.6% | 65.2% | 68.8% | 1,087 / 152 / 276 | 1,154 / 137 / 209 |
| Material pairs, failing (arm's own) | 851 / 772 | 59.1% | 63.7% | 72.0% / 71.9% | 435 / 68 / 178 | 431 / 61 / 124 |
| Failing lightness-like (arm's own) | 628 / 594 | 51.6% | 58.4% | 70.2% / 70.0% | 283 / 41 / 158 | 306 / 41 / 110 |

**039 (diagnostic):**
- Failing material pairs separated: 8 of 25 (configuration 3) and 10 of 26 (c) on R, against 23 of 25 and 23 of 26 on
  the image.
- Shadow pairs split: 3 of 33 and 4 of 33 on R, against 0 of 33 on the image.

**Reading:**
- R is worse on both sides. It splits about 10 points more shadow pairs and separates 4–12 points fewer material
  pairs. The paired counts agree: more shadow pairs are split only on R than only on the image (489 vs 212; 413 vs
  195), and more material pairs are separated only on the image than only on R (276 vs 152; 209 vs 137).
- **Shadow left in R:** the extra shadow splits fall mostly on failing shadow pairs (56% and 48% split, against 35% and
  34% of passing ones). SAM sees the shadow the solve left in R. That is the 2c question, and SAM on R does not
  answer it better than 2c did, because it also splits a third of the passing shadow pairs.
- **Material separation drops** most where it matters, on the failing lightness-like pairs (−18.6 and −11.6 points)
  and on 039. The solve has already pulled these pairs together in R, so SAM on R inherits the error it was meant to
  catch.
- No CI is given. The paired discordant counts point the same way on every row, by roughly 1.5 to 2 to 1.
- No two-round solve is proposed.

## 2b. L checks on relaxed edges

**Measurements, at the pair's end patches:**
- **L level:** ℓ = mean over channels of log L.
- **Bright side:** max(ℓ_A, ℓ_B). **Step:** |ℓ_A − ℓ_B|.
- **Lit level:** P90 / P95 / P99 of ℓ over the image's valid pixels.
- **Confident shadow steps (label-free):**
  - nodes: the arm bundle's graph step nodes with p_illum ≥ 0.9 and w ≤ 0.1;
  - each node's |Δℓ| is measured at ±6 px along the smoothed log-I gradient (3 × 3 medians), keeping |Δℓ| ≥ 0.2;
  - the image's range is a pair of percentiles of those steps (≥ 20 nodes, else no flag).
- **Relaxed:** max(1 − w) ≥ 0.5 within 1 px of the A–B segment, with w the arm's own bundle weight.
  - Relaxed counts: configuration 3, 2,183 i and 1,195 m; c, 2,141 i and 1,051 m (as rounds 7–9).

**Level control:** the w^p control of earlier rounds, matched to lose exactly the flag's relaxed i in expectation.
- At a tied relaxation level, each tied pair is un-relaxed with the share that makes the expected loss exact.
- **Flagged:** for configuration 3, 2,163 of its 2,183 relaxed i pairs sit at the w floor (r = 0.95), so its control
  is effectively a random draw among saturated pairs.

**Why failing pairs are the readout.** Most relaxed material pairs that the checks flag already pass. A small L step
at a relaxed m pair means the solve already put the edge in R, so un-relaxing it gains nothing. The table therefore
gives "failing m", the m pairs a second round could fix.

**Train 60.** Lost i counts every flagged relaxed i. Net (failing) = failing m flagged / all m − flagged i / all i,
in points.

| Arm | Flag | m flagged (failing) | i flagged (failing) | Control failing m | Arm − control, failing m | Net (failing) | Arm − control net |
|---|---|---|---|---|---|---|---|
| cfg3 | bright > P95 | 149 (112) | 243 (47) | 109.2 | +2.8 | −5.01 [−8.59, −1.42] | +0.14 [−3.44, +3.81] |
| cfg3 | bright > P99 | 50 (35) | 61 (10) | 48.6 | −13.6 | −0.91 [−2.54, +0.52] | −0.69 [−2.60, +1.08] |
| cfg3 | step outside P10–P90 | 524 (126) | 822 (190) | 302.0 | −176.0 | −29.76 [−38.27, −22.10] | −8.90 [−17.15, −1.45] |
| cfg3 | step above P90 | 59 (58) | 773 (149) | 285.7 | −227.7 | −31.04 [−39.99, −23.01] | −11.52 [−20.14, −3.47] |
| cfg3 | step below P10 | 465 (68) | 49 (41) | 44.7 | +23.3 | +1.29 [−0.14, +2.67] | +1.18 [−0.41, +2.71] |
| **cfg3** | **step below P25** | 615 (**197**) | 80 (59) | 55.0 | **+142.0** | **+6.45 [+4.04, +8.87]** | **+7.19 [+4.92, +9.42]** |
| c | bright > P95 | 129 (85) | 246 (38) | 198.0 | −113.0 | −6.51 [−10.53, −2.80] | −5.72 [−11.37, −0.30] |
| c | bright > P99 | 36 (27) | 64 (12) | 54.0 | −27.0 | −1.45 [−3.13, −0.00] | −1.37 [−3.54, +0.69] |
| c | step outside P10–P90 | 548 (126) | 789 (169) | 381.0 | −255.0 | −28.30 [−36.65, −20.90] | −12.90 [−24.64, −2.45] |
| c | step above P90 | 52 (51) | 722 (111) | 365.0 | −314.0 | −29.16 [−37.54, −21.50] | −15.89 [−28.17, −4.73] |
| c | step below P10 | 496 (75) | 67 (58) | 57.0 | +18.0 | +0.85 [−0.76, +2.34] | +0.91 [−0.48, +2.16] |
| **c** | **step below P25** | 629 (**201**) | 125 (85) | 126.0 | **+75.0** | **+4.68 [+2.07, +7.35]** | **+3.80 [+1.13, +6.57]** |

- **Full grid** (P90 / P95 / P99 with margins 0 / 0.25; steps outside, above and below P5–P95, P10–P90 and P25–P75)
  is in report_lchk.json.
  - **Bright side above the lit level** never beats the control on failing m; on c every setting is below it.
  - **"Outside the range" and "above the range"** mostly flag shadow pairs: strong shadows have larger L steps at
    the pair ends than the ±6 px node measurement.
- **Step below P25, in more detail:**
  - **Flagged shadow pairs are mostly already failing:** 59 of 80 (configuration 3) and 85 of 125 (c).
  - **Spread:** the flags fall on 51 and 49 images; the top five images hold 37% and 40% of the flagged failing m
    (acharya_mrudula_076, taiwei_cui_097, taiwei_cui_088, acharya_mrudula_048, acharya_mrudula_113 or
    taiwei_cui_105).
  - **039:** 2 of its 25 (configuration 3) and 2 of its 26 (c) failing material pairs flagged; 1 and 0 of its 33
    relaxed shadow pairs.
- **In-sample, flagged:** the direction (below) and the percentile (P25) were picked after seeing 9 ratio variants and
  6 lit-level variants on the same 60 images.

## 2c. Shadows left in R

- **Detector, at the pair's end patches:** ΔR = log R_A − log R_B (3-vector) and the stored ISD n = unit(n_A + n_B).
  - Hit: the unsigned angle between ΔR and n ≤ θ, |ΔR| ≥ s, and (optionally) both ends in one frozen group.
  - Grid: θ 10 / 15 / 20 / 30°, s 0.1 / 0.2 / 0.3.
- **Readouts:** recall on failing shadow pairs; false hits on all material pairs, and separately on passing ones
  (those a second round with added relaxation could break).
- **Net:** failing i hit / all i − passing m hit / all m, in points.
- **Random control:** the same share of all i and m pairs flagged at random.
- **Single-group ceiling:** only 44% (configuration 3) and 41% (c) of failing shadow pairs have both ends in one
  frozen group, against 92% of passing ones.

| Arm | Setting | Failing i hit (recall) | m hit, all (rate) | Passing m hit | Net | Net − random |
|---|---|---|---|---|---|---|
| cfg3 | one group, 15°, 0.3 | 68 (16.4% [9.4, 25.3]) | 134 (6.8%) | 43 | +0.81 [−0.64, +2.43] | +1.95 [+0.50, +3.47] |
| cfg3 | one group, 30°, 0.1 | 89 (21.5%) | 350 (17.7%) | 69 | +0.42 [−1.05, +2.04] | +4.45 [+2.47, +6.53] |
| cfg3 | any group, 10°, 0.3 | 166 (40.1% [31.6, 49.0]) | 313 (15.8%) | 132 | +0.62 [−2.81, +3.70] | +2.74 [−0.33, +5.48] |
| cfg3 | any group, 20°, 0.2 | 238 (57.5%) | 739 (37.4%) | 333 | −6.39 [−11.06, −2.04] | −1.54 [−5.20, +1.76] |
| c | one group, 15°, 0.3 | 68 (17.0% [11.5, 24.2]) | 133 (6.7%) | 49 | +0.51 [−0.77, +1.81] | +1.93 [+0.68, +3.19] |
| c | one group, 30°, 0.1 | 98 (24.6%) | 360 (18.2%) | 81 | +0.21 [−1.22, +1.61] | +5.50 [+3.47, +7.55] |
| c | any group, 10°, 0.3 | 174 (43.6% [35.2, 51.3]) | 312 (15.8%) | 153 | −0.09 [−3.72, +3.22] | +2.68 [−0.47, +5.57] |
| c | any group, 20°, 0.2 | 258 (64.7%) | 744 (37.7%) | 385 | −8.14 [−13.55, −3.28] | −1.88 [−5.90, +1.80] |

- **Reading:**
  - Every single-group setting beats the random flag, but its net CI spans 0. It hits roughly two passing material
    pairs for every three failing shadow pairs (material pairs outnumber failing shadow pairs about 5 to 1), and
    with rates over all i and all m that nets to about 0.
  - ISD-aligned R steps are common at material edges: the median angle is 22° for m against 11–13° for failing i.
    Lightness steps lie close to the ISD outdoors.
  - Not proposed. The full grid is in report_rshadow.json.
- **039:** 1 of its 5 failing shadow pairs hit at one group / 15° / 0.3, with 0 of 33 material pairs. With any group
  at 10° / 0.3: 3 and 8 of 33 (configuration 3); 2 and 5 (c).

## 2d. Local ISD from confident L steps

- **Local ISD at a pair:** unit(mean of the unit lit-minus-dark log-I steps) at the arm's confident L-step nodes
  (as 2b) within 25 px of the pair midpoint; at least 5 nodes.
- **Stored ISD:** unit(n_A + n_B).
- **Pair's own step:** shadow pairs only, ℓI_A − ℓI_B, with unsigned angles because the lit end is not always A.
- **084's blue paint:** check084_groups' rule, ℓI_B − ℓI_R ≥ 0.8 (not grey), with the majority of both ends' patches
  on paint: 90 shadow pairs. That is the upper rail line and the lower rail band, 84 in the owner's grouping, plus 6.
  Two material pairs qualify, and neither has local nodes.

**Median angle in degrees [IQR] (n):**

| Arm | Pairs | Local vs stored | Pair vs stored | Pair vs local | Local closer to the pair |
|---|---|---|---|---|---|
| cfg3 | val shadow, all | 2.0 [0.9, 4.4] (545) | 1.8 [0.9, 4.1] (564) | 1.4 [0.6, 3.7] | 54% (median gain 0.16°) |
| cfg3 | val shadow, not 084 | 1.7 [0.9, 3.1] (462) | 1.5 [0.7, 3.1] | 1.1 [0.5, 2.8] | 60% (0.29°) |
| cfg3 | **084 blue paint, shadow** | **14.3 [7.4, 49.8] (76)** | **7.3 [4.2, 9.7] (90)** | 11.9 [4.2, 40.9] | 18% (−8.3°) |
| cfg3 | 084 other shadow | 1.8 (7) | 1.5 | 2.4 | 43% |
| cfg3 | val material | 6.2 [3.3, 12.4] (460) | | | |
| c | val shadow, all | 1.3 [0.8, 2.5] (381) | 1.8 [0.9, 4.1] (564) | 0.8 [0.4, 1.9] | 64% (0.40°) |
| c | val shadow, not 084 | 1.3 [0.7, 2.4] (361) | 1.5 [0.7, 3.1] | 0.7 [0.4, 1.7] | 66% (0.45°) |
| c | **084 blue paint, shadow** | **75.3 [75.0, 82.2] (13)** | 7.3 [4.2, 9.7] (90) | 68.6 | 0% (−60.6°) |
| c | val material | 3.0 [1.8, 5.4] (166) | | | |

**Node level on 084:**
- **Configuration 3:** 2,383 confident nodes on blue paint, median angle to the stored ISD 7.0° [4.1, 10.7]; 7,425
  elsewhere, 10.8°.
- **c:** 7 on blue paint (7.9°) and 562 elsewhere (5.2°). c relaxes almost nothing on the blue paint, so the few
  nodes near its pairs lie on other edges (the 75°).

**Reading:**
- Away from 084, the stored ISD is already within a median 1.5° of the val shadow steps. The local estimate moves it
  0.3–0.45° closer, which is negligible.
- On 084's blue paint the stored ISD is 7.3° off, consistent with the glossy-paint failure (a neutral reflection
  rotates the step). A local ISD from L steps does not recover it: the L steps there are themselves the solve's
  (configuration 3: 14°) or are missing (c).
- Not proposed.

## Proposed two-round solve (not run): 2b "L step below the image's confident-shadow P25"

- **Images:** the 12 screening images (screen12), both arms (configuration 3 and c): 24 solves, cap 20,000, cold
  start, the same solver settings as round 1.
- **Round-2 weight, label-free, pixel level:**
  1. Take the arm's round-1 graph step nodes with 1 − w ≥ 0.5.
  2. Measure each node's |Δℓ_L| at ±6 px along the smoothed log-I gradient, as in 2b.
  3. Flag a node when |Δℓ_L| is below the image's P25 of confident shadow steps (p_illum ≥ 0.9, w ≤ 0.1,
     |Δℓ| ≥ 0.2; at least 20 nodes).
  4. Un-relax (R = 0) within 5 px of flagged nodes, with c_fuse's exact attribution.
- **Step 0, before any GPU time (CPU, train 60):**
  - aggregate the pixel-level flags to pairs (segment hits);
  - check the pair-level result still beats the level control on failing m with the CI above 0 on both arms;
  - if it does not, stop.
- **Readouts:**
  - pipeline_eval S, ER_i and ER_m at τ* and 0.10, round 2 against round 1, with the paired image-bootstrap CI;
  - the pair-level changes of the flagged pairs;
  - the continuous-error guard (mean E of i, m, s_random, d_R) and Long-range.
- **Risks:**
  - The flagged shadow pairs (80 and 125, mostly already failing) could get worse in continuous error.
  - The pair-level flag reads the round-1 solution at the annotated ends; the pixel-level rule may be noisier.
  - The P25 choice is in-sample.
- **GPU time:** about 15 minutes of solves on the harness's ~103 images/h, plus about 110 s of compile per worker.

## Files

- **Code** (illumination_edge/, branch contour-on-d):
  - iter_common.py: loaders;
  - iter_geo.py: item 1;
  - iter_sam_prep.py: 2a input PNGs and jobs; SAM was run with codebase-prep-8a's phase8i_sam.py, read only, on CPU
    with 4 threads;
  - iter_pairs.py: per-pair and per-node measurements;
  - iter_report.py: all readouts.
- **Outputs:** illumination_edge/outputs/contour_on_d/iter/ (git-ignored), listed with SHA-256 in its SHA256SUMS. The
  SHA-256s are also in the DECISIONS.md entry.
