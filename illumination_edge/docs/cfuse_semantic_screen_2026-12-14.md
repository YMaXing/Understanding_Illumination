# c_fuse refitted with semantic inputs: report-only pair-level screen (2026-12-14)

Owner request; **report only, not registered, not part of the 18:00 rule, no solves**. Train 60 only; acharya_mrudula_039
(val) is a diagnostic only, through the all-60 refit. No test image or test annotation was read.

## Result

**The semantic inputs do not improve c_fuse.**
- **Out-of-fold AUC:** 0.897 against 0.907, a paired difference of −0.010 [−0.031, +0.009].
- **Net at the 2% threshold:** +0.88 points better than the current c_fuse, but the CI [−0.21, +2.02] includes 0.
- **At 5% and 10%:** slightly worse (−0.59, −0.41).
- **The model leans little on the new inputs:** 16.8% of the total gain, almost all from the top-1 and margin inputs;
  the class-pair families get none.
- **acharya_mrudula_039:** unchanged at 2% and 5%; one more failing pair caught at 10%.
- **No solve plan is proposed:** the condition (net better at 2% or 5% with the CI above 0) is not met.

## Setup (contour-on-d round 9, unchanged apart from the new inputs)

- **Code:** `training/tools/cfuse_sem_screen.py`. It imports `../codebase-contour-d/illumination_edge/fuse_run.py` read
  only, and runs in that worktree's environment (its `run.sh`).
- **Units:** the c-relaxed shadow and material pairs at their at7 points: 2,141 shadow and 1,051 material on the 60
  train images.
- **The 13 cues:** round 9's stored features.
- **The model:** fuse_run's GBT (shadow_score.fit_gbt, same hyperparameters, median imputation).
- **Folds and thresholds:** the 5-fold split by image (seed 0; checked equal to round 9's). Thresholds lose 2 / 5 / 10%
  of c-relaxed shadow units out of fold, computed for the refitted model.
- **Node maps and readouts:** fuse_run.map_one; contour_on_d.compare / paired. The level control is as round 9.
- **Consistency checks (all passed):**
  - the refit of the 13-cue model reproduces round 9's out-of-fold AUC exactly (0.90659);
  - the edge nodes and pair ids equal round 9's;
  - c's pair values equal round 9's.
- **New inputs, per model (Mask2Former and OneFormer, Swin-L ADE20K; maps from semseg_maps.py):** sampled at each
  c-relaxed edge node and pair point on both sides along the edge normal, at the side-based cues' offset (samp_run.side_mode:
  offset 5, patch 5 × 5).
  - **diff:** the side majority classes differ.
  - **Top-1 probability and margin:** the patch-mean top-1 probability and top-two margin of each side.
    - **Reading (mine), flagged:** entered as the min and max over the two sides, because side order is arbitrary.
  - **Class-pair family, one-hot:** same class, ground–ground, wall–object, object–object, other.
    - **Reading (mine), flagged:** "other" holds ground–wall, ground–object and wall–wall pairs.
    - **Groups:** ground = floor, road, grass, sidewalk, earth, field, sand, rug, path, dirt track, runway, land, carpet,
      water, sea, river, snow, stairs, stairway, step, mountain, hill, rock. Wall / structure = wall, building,
      ceiling, fence, column, house, skyscraper, railing, bannister, door, window(pane), tower, bridge, hovel, awning,
      screen / double door, pier, booth, stage. Object = the rest.

## 1. Out-of-fold AUC (paired over the same image resamples)

| Model | AUC [95% CI] |
|---|---|
| Current c_fuse (13 cues) | 0.907 [0.879, 0.936] |
| c_fuse + semantic inputs | 0.897 [0.859, 0.932] |
| Difference | −0.010 [−0.031, +0.009] |

## 2. Thresholds losing 2 / 5 / 10% of c-relaxed shadow pairs (points of all pairs; image-bootstrap CIs)

| Threshold | Model | material caught | shadow lost | net |
|---|---|---|---|---|
| 2% | current | 7.07 (140) | 0.40 (9) | 6.68 [4.65, 8.86] |
| 2% | + semantic | 8.08 (160) | 0.53 (12) | 7.55 [5.56, 9.86] |
| 5% | current | 12.47 (247) | 1.41 (32) | 11.07 [8.48, 14.07] |
| 5% | + semantic | 11.97 (237) | 1.49 (34) | 10.48 [8.13, 13.25] |
| 10% | current | 17.12 (339) | 2.90 (66) | 14.22 [10.93, 17.90] |
| 10% | + semantic | 17.02 (337) | 3.21 (73) | 13.81 [10.63, 17.52] |

**Paired comparisons (semantic − current; semantic − level control):**

| Threshold | Δ material caught vs current | Δ net vs current | net vs level control |
|---|---|---|---|
| 2% | +20 pairs, +1.01 [−0.16, +2.14] | **+0.88 [−0.21, +2.02]** | +6.77 [+4.73, +9.04] |
| 5% | −10, −0.51 [−1.60, +0.66] | −0.59 [−1.80, +0.81] | +7.02 [+4.41, +9.77] |
| 10% | −2, −0.10 [−1.68, +1.38] | −0.41 [−2.18, +1.52] | +6.77 [+3.29, +10.39] |

- Against the level control the refit, like the current c_fuse, is clearly ahead. Against the current c_fuse no
  difference is distinguishable from 0.

## 3. Which inputs the model leans on (share of GBT gain, all-60 fit)

- **Top overall (unchanged from round 9's cues):** step 0.155, relax_c 0.126, sam_bp_diff 0.123, cone_deg 0.109,
  alpha 0.074, conf 0.072, ceil_call 0.052.
- **New inputs, 16.8% of the gain in all:**
  - OneFormer margin_hi 0.028, top1_hi 0.025, top1_lo 0.021;
  - Mask2Former margin_hi 0.019, margin_lo 0.018, diff 0.012, top1_hi 0.011, top1_lo 0.011, fam_same 0.011;
  - OneFormer diff 0.005, margin_lo 0.003, fam_same 0.003;
  - every ground / wall / object family 0.000.
- **Reading:** the model uses the semantic models' confidence a little, and the class change across the edge hardly at
  all.

## 4. New catches (material pairs caught by the refit and not by the current c_fuse)

| Threshold | new catches | of which lightness-like (Phase 5) | catches lost against current |
|---|---|---|---|
| 2% | 40 | 30 | 20 |
| 5% | 35 | 28 | 45 |
| 10% | 45 | 36 | 47 |

- **Class pairs at the pair ends (t = 0 patch rule), 2% threshold:**
  - Mask2Former: same class 20; road / sidewalk 8, earth / grass 1, building / sand 1, earth / wall 1, road / wall 1.
  - OneFormer: same class 21; road / sidewalk 7, sidewalk / wall 1, earth / sidewalk 1, earth / wall 1.
  - About half the new catches have both ends in the same semantic class: they come from re-weighting the old cues, not
    from the semantic change.

## 5. acharya_mrudula_039 (all-60 refit)

| Threshold | failing material caught (of 25; all 25 c-relaxed) | current c_fuse | shadow pairs lost | current |
|---|---|---|---|---|
| 2% | 2 | 2 | 0 | 0 |
| 5% | 4 | 4 | 0 | 0 |
| 10% | 7 | 6 | 0 | 0 |

## Files

- **Code:** `training/tools/cfuse_sem_screen.py` (`feats`, then `run`).
- **Outputs** (`<Project>/pipeline_study/semseg/cfuse_sem/`; 65 files: feats/<stem>.npz, rows.json, results.json, logs).
  - Every file's SHA-256 is in `training/pipeline_study_sha/cfuse_sem.sha256`, whose own SHA-256 is
    `6fbad6f7ecc755bd309cc1154ff6f3d1901e1782b51157bd2ff94d3ff9863562`.
  - results.json `2187a40df1053ecabbee507e199e4b0179fd4719ef1320a8043758013af1001e`.
- **No DECISIONS.md entry yet:** another session's uncommitted entry is in that file.
