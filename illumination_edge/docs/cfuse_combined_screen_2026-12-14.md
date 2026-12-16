# c_fuse refitted with ADE20K, Vistas and DINOv3 inputs: report-only pair-level screen (2026-12-14, evening)

Owner request; **report only, not registered, no solves**. Train 60 only; acharya_mrudula_039 (val) is a diagnostic
only, through the all-60 refit. No other val image, and no test image or test annotation, was read.
- **DINOv3, not DINOv2:** DINOv3 ViT-H+/16 passed screen C, so by the pre-stated rule the refit uses its feature
  distance (`semseg/dinov3_vith16plus_s2`, 2× native, effective patch 8 px).
- **Same session as the ADE20K-only refit** (cfuse_sem, 3b97413): this run extends that script and reproduces its
  numbers.

## Result

**The combined refit beats the current c_fuse at both the 2% and the 5% threshold, with the CI above 0.**
- **Net against the current c_fuse (paired, points of all pairs):**
  - 2%: **+1.71 [+0.16, +3.44]**;
  - 5%: **+2.33 [+0.37, +4.29]**;
  - 10%: +2.43 [−0.08, +5.04], CI spans 0.
- **Out-of-fold AUC:** 0.919 against 0.907, a paired difference of +0.013 [−0.007, +0.033]. Against the ADE20K-only refit
  (0.897): +0.023 [+0.008, +0.035].
- **What it leans on:** the DINOv3 distance is the third most important input (10.8% of the gain), after step (15.8%)
  and c's relaxation (12.2%). The 31 new inputs together take 27.0%: DINOv3 10.8%, Vistas 7.1%, OneFormer 6.1%,
  Mask2Former 3.1%. The class-pair families get almost nothing (Vistas ground–ground 0.8%).
- **acharya_mrudula_039:** failing material pairs caught out of 25: 6 / 8 / 10 at 2 / 5 / 10%. The current c_fuse catches
  2 / 4 / 6; the ADE20K-only refit 2 / 4 / 7. Shadow pairs lost: 0 / 1 / 1 (current 0 / 0 / 0).
- **By the owner's condition, a solve plan for one new arm follows** (section 6).

## Setup (contour-on-d round 9 and the ADE20K-only refit, unchanged apart from the new inputs)

- **Code:** `training/tools/cfuse_comb_screen.py`. It imports `cfuse_sem_screen.py` and, through it,
  `../codebase-contour-d/illumination_edge/fuse_run.py` read only. It runs in that worktree's environment (its `run.sh`).
- **Units:** the c-relaxed shadow and material pairs at their at7 points: 2,141 shadow and 1,051 material on the 60
  train images.
- **The model:** fuse_run's GBT (shadow_score.fit_gbt), the same hyperparameters, median imputation.
- **Folds and thresholds:** the 5-fold split by image (seed 0). Thresholds lose 2 / 5 / 10% of c-relaxed shadow units,
  out of fold, computed for the refitted model.
- **Readouts:** fuse_run.map_one, contour_on_d.compare / paired, and the level control as in round 9.
- **Inputs:** 13 current cues + 31 new = 44. At each c-relaxed edge node and pair point, both sides are sampled along
  the edge normal at the side-based cues' offset (offset 5, patch 5 × 5).
  - **ADE20K, per model (Mask2Former, OneFormer):** exactly the ADE20K-only refit's 10 inputs each: diff, top-1 lo / hi,
    margin lo / hi, and the five class-pair family one-hots.
  - **Vistas (Mask2Former Swin-L v1.2, screen A's maps):** the same 10 inputs.
    - **Grouping (mine; fixed before any fit), flagged:**
      - **ground** = Curb, Curb Cut, Bike Lane, Crosswalk - Plain, Parking, Pedestrian Area, Rail Track, Road, Service
        Lane, Sidewalk, both Lane Markings, Mountain, Sand, Snow, Terrain, Water, Catch Basin, Manhole, Pothole;
      - **wall / structure** = Fence, Guard Rail, Barrier, Wall, Bridge, Building, Tunnel;
      - **object** = the rest, including Sky and Vegetation, as in the ADE20K grouping.
      - Markings, manholes, catch basins and curbs count as ground because they lie in the ground plane.
  - **DINOv3 (`dino_dist`):** 1 − cos between the two side features.
    - Each side feature is the mean over the side's 5 × 5 patch (clipped to the image) of the feature grid, sampled
      bilinearly at each pixel centre. This is screen C's end feature, with the side patch as the end.
- **Consistency checks (all passed):**
  - the 13-cue refit reproduces round 9's out-of-fold AUC exactly (0.90659);
  - the ADE20K-only refit reproduces cfuse_sem's out-of-fold AUC exactly (0.89684);
  - the ADE20K inputs equal cfuse_sem's stored inputs on every node and pair point of the 61 images;
  - the edge nodes, pair ids and c's pair values equal round 9's;
  - the vectorised DINOv3 side feature equals dino_screen.end_mean on 197 sampled centres, edges and corners included
    (max |Δ| 2.3e-7).

## 1. Out-of-fold AUC (paired over the same image resamples)

| Model | AUC [95% CI] |
|---|---|
| Current c_fuse (13 cues) | 0.907 [0.879, 0.936] |
| + ADE20K (cfuse_sem) | 0.897 [0.859, 0.932] |
| **+ ADE20K, Vistas, DINOv3** | **0.919 [0.888, 0.949]** |
| Combined − current | +0.013 [−0.007, +0.033] |
| Combined − ADE20K-only | +0.023 [+0.008, +0.035] |

## 2. Thresholds losing 2 / 5 / 10% of c-relaxed shadow pairs (points of all pairs; image-bootstrap CIs)

| Threshold | Model | material caught | shadow lost | net |
|---|---|---|---|---|
| 2% | current | 7.07 (140) | 0.40 (9) | 6.68 [4.65, 8.86] |
| 2% | + ADE20K | 8.08 (160) | 0.53 (12) | 7.55 [5.56, 9.86] |
| 2% | **combined** | **9.09 (180)** | 0.70 (16) | **8.39 [6.12, 10.95]** |
| 5% | current | 12.47 (247) | 1.41 (32) | 11.07 [8.48, 14.07] |
| 5% | + ADE20K | 11.97 (237) | 1.49 (34) | 10.48 [8.13, 13.25] |
| 5% | **combined** | **14.49 (287)** | 1.10 (25) | **13.40 [10.43, 16.92]** |
| 10% | current | 17.12 (339) | 2.90 (66) | 14.22 [10.93, 17.90] |
| 10% | + ADE20K | 17.02 (337) | 3.21 (73) | 13.81 [10.63, 17.52] |
| 10% | **combined** | **19.60 (388)** | 2.95 (67) | **16.65 [12.89, 20.81]** |

Paired net differences (points):

| Threshold | combined − current | combined − ADE20K-only | combined − level control (p) |
|---|---|---|---|
| 2% | **+1.71 [+0.16, +3.44]** | +0.83 [−0.30, +2.07] | +7.17 [+4.75, +9.76] (p 0.90) |
| 5% | **+2.33 [+0.37, +4.29]** | +2.92 [+1.44, +4.51] | +9.80 [+6.60, +13.13] (p 0.84) |
| 10% | +2.43 [−0.08, +5.04] | +2.84 [+0.85, +4.71] | +10.61 [+6.96, +14.84] (p 0.71) |

- **Material caught, combined − current:** +2.02 [+0.40, +3.69] at 2%, +2.02 [+0.05, +3.97] at 5%, +2.47 [+0.34, +4.69] at
  10%.
- **Thresholds (out of fold):** 0.798 / 0.651 / 0.458 against the current model's 0.826 / 0.645 / 0.479.
- **Shadow side:** at 2% the combined model loses 7 more shadow pairs than the current one (16 vs 9). At 5% it loses 7
  fewer (25 vs 32).

## 3. Feature importance (all-60 refit, share of total gain)

- **Top 10:** step 15.8%, relax_c 12.2%, **dino_dist 10.8%**, sam_bp_diff 10.2%, cone_deg 9.7%, conf 5.4%, alpha 5.3%,
  ceil_call 4.7%, soft 4.6%, **vistas_margin_hi 4.4%**.
- **New inputs by source:**

  | Source | Share |
  |---|---|
  | DINOv3 distance | 10.8% |
  | Vistas | 7.1% (margin hi 4.4%, top-1 hi 1.1%, ground–ground 0.8%) |
  | OneFormer | 6.1% (top-1 hi 2.4%, margin hi 2.0%) |
  | Mask2Former | 3.1% (margin lo 1.7%) |
  | All 31 new inputs | 27.0% (ADE20K-only refit: 16.8%) |

- **Unused:** every "diff" input is below 0.3%, and every family one-hot except Vistas ground–ground and same-class gets
  0%. The model uses each model's confidence, and DINOv3's continuous distance, more than its class decisions.

## 4. New catches (material pairs caught by the combined model but not the current c_fuse)

| Threshold | New catches | of which lightness-like | Catches lost against current |
|---|---|---|---|
| 2% | 64 | 50 | 24 |
| 5% | 83 | 68 | 43 |
| 10% | 90 | 73 | 41 |

**By class-pair family at the pair point** (each model's family, at the same side sampling as the inputs):

| Threshold | Model | same | ground–ground | wall–object | object–object | other |
|---|---|---|---|---|---|---|
| 2% | Vistas | 30 | **28** | 0 | 1 | 5 |
| 2% | Mask2Former | 42 | 14 | 1 | 0 | 7 |
| 2% | OneFormer | 46 | 13 | 1 | 0 | 4 |
| 5% | Vistas | 49 | **27** | 2 | 1 | 4 |
| 5% | Mask2Former | 57 | 15 | 3 | 2 | 6 |
| 5% | OneFormer | 61 | 15 | 2 | 1 | 4 |
| 10% | Vistas | 59 | **24** | 3 | 2 | 2 |
| 10% | Mask2Former | 60 | 14 | 3 | 2 | 11 |
| 10% | OneFormer | 65 | 14 | 4 | 2 | 5 |

- **Lightness-like new catches by Vistas family:** ground–ground 23 / 22 / 21 and same 22 / 40 / 46 at 2 / 5 / 10%.
- **Reading:** most new catches are either the same class on both sides (all three models) or ground–ground for Vistas.
  So DINOv3 and the models' confidences find them, not class changes, and Vistas's ground–ground are road markings,
  curbs and manholes in the ground plane.
- **Top class pairs at the pair ends** (screen A / screen ADE20K labels, tolerance 0):
  - **Vistas, 2%:** Lane Marking - General / Road 9, Curb / Road 4, Parking / Sidewalk 3, Curb / Sidewalk 2, Manhole /
    Sidewalk 2; same class 28.
  - **Vistas, 5%:** Road / Sidewalk 6, then Parking / Sidewalk, Lane Marking - General / Road, Manhole / Road and
    Manhole / Sidewalk 3 each; same class 45.
  - **Mask2Former ADE20K:** road / sidewalk 9 / 13 / 13 at 2 / 5 / 10%, then bannister / wall (6 at 10%); same class
    42 / 56 / 58.
  - **OneFormer ADE20K:** road / sidewalk 8 / 9 / 11; same class 45 / 59 / 65.

## 5. acharya_mrudula_039 (all-60 refit; val diagnostic)

| Threshold | Failing material caught (of 25): combined | current | ADE20K-only | Shadow lost: combined | current |
|---|---|---|---|---|---|
| 2% | **6** | 2 | 2 | 0 | 0 |
| 5% | **8** | 4 | 4 | 1 | 0 |
| 10% | **10** | 6 | 7 | 1 | 0 |

All 25 of 039's failing material pairs are c-relaxed.

## 6. Solve plan for one new arm (owner's condition met; nothing run)

- **Arm (proposed name `c_fcomb_q05`): the combined model at the 5% threshold.**
  - **Why 5% (my choice; flagged, made after seeing these numbers):**
    - it has the larger paired gain over the current c_fuse, +2.33 [+0.37, +4.29];
    - it gains significantly over the ADE20K-only refit too;
    - it loses fewer shadow pairs than the current q05 (25 vs 32). The current q05 and q10 were blocked at the optimum
      by the shadow mean E.
  - **Alternative:** q02 (+1.71 [+0.16, +3.44]) is closer to c_fuse_q02, the only current setting that passed every
    guard, but loses 7 more shadow pairs than it.
- **Weights:** as c_fuse_q0x: c's relaxation multiplied by the fused map at the q05 threshold, via fuse_run.map_one's
  node map, from the all-60 combined model.
  - Inputs: the 13 cues plus the 31 new inputs, from the maps that now cover all 80 images (train 60 + val 20; val
    added under the owner's go, 5ea46b5 / 0bba2b3).
  - Threshold: the out-of-fold 0.6507.
- **Everything else as c_fuse:** g_none, r_frozen, configuration 3's shaping, cap 20,000, continuation to 40,000 above
  G.
- **Solves: train 60 + val 20** (pooled 79 = train 60 + val without 084; 084 beside).
  - **GPU time:** about 40–45 min: about 20 s per solve, about 2 min of compile, plus about 4 min per batch of 40k
    continuations.
  - Well inside the Tuesday 10:00 AM cutoff (e1748bd).
- **Hand-off still needed before the CPU session can register and build (e1748bd):**
  - the all-60 combined model file and its thresholds;
  - an exporter extension so c_fuse's node map takes the 31 new inputs (fuse_run.node_map plus the cfuse_comb_screen
    feature functions);
  - a train verify: the exported R reproduces this screen's node probabilities.
- **Scoring:** as the c_fuse arms, against configuration 3, c and c_fuse_q02 / q05, under e1748bd's bar.
- **Test readiness:** if this arm became the final candidate, its test inputs need SAM 2.1, ADE20K, Vistas and DINOv3
  test maps. These are being made tonight under the split-guard override, image-only (pipeline_study/test20_sam,
  pipeline_study/test20_semseg).

## Files

- **Code:** `training/tools/cfuse_comb_screen.py` (`feats`, `run`, `selfcheck`).
- **Outputs:** `<Project>/pipeline_study/semseg/cfuse_comb/`: feats/<stem>.npz (61), rows.json, results.json; 63 files.
  - Every file's SHA-256 is in `training/pipeline_study_sha/cfuse_comb.sha256`, whose own SHA-256 is
    `95ad8478fb149699ab4e012b742f8a7b56a382b84eb52146dc5ce95abdb89fa2`.
  - results.json `de0b115f5944db4a00bcccf73aa5bbd9c2c6ce6d8f6d1bc207cd2f0b9a6ded6b`; rows.json
    `772d375ac39efd6699511da538b2f4fdf8bd76fbab1f57026c0a9026177cb8f5`.
