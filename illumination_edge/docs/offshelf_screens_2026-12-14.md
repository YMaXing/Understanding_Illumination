# Off-the-shelf models as material-edge evidence: screens A–C (report only, 2026-12-14)

Owner request; **report only, not registered, no solves**. Train 60 for the screens; acharya_mrudula_039 (val) is a
diagnostic only. No test image or test annotation was read.
- **Input:** the tone-mapped sRGB PNGs of the SAM 2.1 run.
- **Pairs and patch rule:** as semseg_screen and contour-on-d round 7, so every comparison is pair for pair: 2,275
  shadow (i) and 1,980 material (m) pairs on the 60 train images.
- **Lightness-like:** the Phase 5 definition.
- **c's failing material pairs:** c_disc_conf.g_none.r_frozen, eligible and failing at τ* 0.30.
- **Pass criterion (owner):** 5% or fewer of shadow pairs split or called different, and material separation among c's
  failing lightness-like pairs clearly above 0.

## A. Mapillary Vistas semantic segmentation: **PASSES**

**Verdict:** passes. 2.0% of shadow pairs are split, against SAM 2.1's 26.7%. 26.3% of c's failing lightness-like
material pairs are separated. (The ADE20K models of semseg_screen also meet this criterion: 3.8% / 24.9% and
2.4% / 20.5%.)

### Model

| Field | Value |
|---|---|
| Id | facebook/mask2former-swin-large-mapillary-vistas-semantic |
| Snapshot | 4772b6bf101d91f2534c106dc524d906aeb3c68a |
| Weight SHA-256 | model.safetensors 72721afb6894c0b1239b9259c428996d9ca0aecbebc4efb4a2deaae0403e2ea7 |
| Labels | Mapillary Vistas **v1.2, 65 classes** |
| Software | transformers 5.5.4, torch 2.14.1+cu130 |

- **Labels:** the only Vistas Mask2Former / OneFormer checkpoint on the Hugging Face Hub. No v2.0 (124-class)
  checkpoint is published there, and no OneFormer Vistas.
- **Resolution:** Mask2Former's Mapillary test setting (MIN_SIZE_TEST 2048, MAX_SIZE_TEST 2048), i.e. longest edge
  2048, aspect kept.
- **Per-pixel outputs:** produced as in semseg_maps.py (class, top-1 probability, top-two margin at full resolution),
  stored beside the bundles in `pipeline_study/semseg/m2f_swinL_vistas/`.

### 1–3. Shares at boundary tolerance t = 0 / 2 / 4 px (undetermined pairs in brackets)

| Population | n | SAM 2.1 | Vistas t0 / t2 / t4 | Mask2Former ADE t0 | OneFormer ADE t0 |
|---|---|---|---|---|---|
| **Shadow, all** | 2,275 | 26.7% | **2.0%** / 1.6% (31) / 1.1% (91) | 3.8% | 2.4% |
| Shadow, c-relaxed | 2,141 | 27.4% | 2.0% / 1.6% (30) / 1.0% (86) | 3.8% | 2.3% |
| Material, all | 1,980 | 68.8% | 24.9% / 24.0% (38) / 21.0% (148) | 20.5% | 18.6% |
| Material, c failing | 772 | 71.9% | 26.2% / 25.7% (13) / 21.5% (66) | 25.3% | 22.2% |
| Material, lightness-like | 1,068 | 67.3% | 26.3% / 25.4% (21) / 22.2% (73) | 21.9% | 18.4% |
| **Material, c failing and lightness-like** | 594 | 70.0% | **26.3%** / 25.9% (10) / 21.6% (47) | 24.9% | 20.5% |

**Top Vistas class pairs at t = 0:**
- **Shadow split:** Sidewalk / Vegetation 8, Building / Pedestrian Area 6, Terrain / Vegetation 4, Road / Terrain 3,
  Building / Pole 3, Curb / Pole 3.
- **Material separated, all:** Lane Marking – General / Road 55, Curb / Sidewalk 43, Manhole / Sidewalk 39, Curb / Road
  34, Building / Vegetation 18, Building / Sidewalk 17.
- **c failing:** Lane Marking – General / Road 31, Building / Sidewalk 12, Manhole / Sidewalk 11, Road / Sidewalk 10,
  Building / Vegetation 9, Pole / Sidewalk 9.
- **c failing and lightness-like:** Lane Marking – General / Road 29, Manhole / Sidewalk 11, Road / Sidewalk 10,
  Building / Sidewalk 9, Pole / Sidewalk 9.

**Lane-marking class pairs on their own** (at least one end a lane-marking class, ends differ):
- **Material:** 80 of 1,980 (4.0%): General / Road 55, General / Parking 13, Crosswalk / Road 6, Crosswalk / Manhole 4,
  General / Sidewalk 1, General / Pole 1.
- **Shadow:** 2 of 2,275 (0.09%): Crosswalk / Road 1, General / Road 1.
- **Reading:** Vistas's distinct gain over ADE20K is painted markings and street furniture (curbs, manholes) on ground
  surfaces, the lightness-like edges ADE20K lumps into "road" or "sidewalk".

### 4. acharya_mrudula_039

- **Failing material pairs separated:** 0 / 25 at every tolerance (SAM 2.1: 23).
- **Shadow pairs split:** 0 / 33.

### 5. Agreement (t = 0, train 60)

| Comparison | Shadow: both / first only / second only / neither | Material: both / first only / second only / neither |
|---|---|---|
| Mask2Former ADE vs Vistas | 3 / 83 / 43 / 2,146 | 244 / 162 / 250 / 1,324 |
| OneFormer ADE vs Vistas | 6 / 48 / 40 / 2,181 | 242 / 126 / 252 / 1,360 |
| Mask2Former ADE vs OneFormer ADE | 19 / 67 / 35 / 2,154 | 283 / 123 / 85 / 1,489 |

- **Union of the three models:** 7.0% of shadow pairs split (159), 35.4% of material pairs separated (701), and 39.1% of
  c's failing lightness-like pairs (232 of 594).
- Vistas disagrees with the ADE models more than they disagree with each other. Its separations add about 250 material
  pairs to either ADE model.

### 6. Run time

- **Per image:** median 0.88 s, mean 0.98 s, max 4.8 s (the first image, warm-up), at longest edge 2048.
- **Model load:** 102 s.

## B. Materialistic (Sharma et al., SIGGRAPH 2023): SKIPPED (owner: no licence)

- **Owner's instruction:** "Skip B (Materialistic): no licence."
- The official repository, https://github.com/prafull7/materialistic, has no licence file. Nothing was downloaded or run.

## C. DINO dense features: DINOv3 ViT-H+ **PASSES**; DINOv2 passes weakly; the refit uses **DINOv3**

- **Owner's protocol:**
  - per pair, the cosine distance between the two ends' mean patch features;
  - AUC (material vs shadow);
  - at the threshold that calls 5% or fewer of shadow pairs "different": material pairs separated (overall, c's
    failing, lightness-like, both), and acharya_mrudula_039's 25 failing material and 33 shadow pairs;
  - run time.
- **Owner's changes:** DINOv2 first (DINOv3 access was refused). Once access was granted: DINOv3 ViT-H+/16
  (web-image training), not the 7B and not the satellite checkpoints, at about 2× native resolution, side by side.
- **Pre-stated rule for the refit:** if DINOv3 passes, the refit uses DINOv3's feature distance, not DINOv2's;
  otherwise it uses DINOv2's if that passed.
- **Chance level, stated before the DINOv3 numbers:** at a threshold that calls about 5% of shadow pairs different,
  a distance carrying no information separates about the same share, 5%, of material pairs. A model therefore passes
  in two readings:
  - **literal:** the separation CI's lower end > 0 (the reading in dino_screen.py since the DINOv2 run);
  - **above chance:** the lower end > the shadow share called different (4.97% for both models here).

### Models

| Field | DINOv2 | DINOv3 |
|---|---|---|
| Id | facebook/dinov2-with-registers-giant | facebook/dinov3-vith16plus-pretrain-lvd1689m |
| Snapshot | 8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb | c807c9eeea853df70aec4069e6f56b28ddc82acc |
| Weight SHA-256 | model.safetensors c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051 | model.safetensors 3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d |
| Licence | Apache-2.0 (the Hub card's licence field; no separate licence file; README.md 4b5a58f8…) | DINOv3 License (gated; LICENSE.md 25d122eb…, README.md c5b22eca…) |
| Size | ViT-g/14, 1.14 B parameters, 40 layers, width 1536, 4 register tokens; float32 | ViT-H+/16, 0.84 B parameters, width 1280, 4 register tokens; float32 |
| Input | native (768 × 1019–1365), each side rounded to a multiple of 14 | **2× native**, each side rounded to a multiple of 16 (1536 × 2032–2736) |
| **Effective patch** | **14 px** | **8.0 px** (7.97–8.02 across images) |
| Features | semseg/dinov2_giant_reg/ | semseg/dinov3_vith16plus_s2/ |

- **2× fitted:** the GPU peak was 4.7 GB of 16 GB, so no fallback to 1.5× or 1× was needed.
- **Access:** the token on this machine was refused until 19:13, then got through for the ViT-7B and ViT-H+
  checkpoints. Only H+ was used. A partial 7B download (about 8 GB, unused) remains in the Hugging Face cache.
- **Features (both):**
  - the last layer's patch tokens, after the model's final layer norm, with the CLS and register tokens dropped;
  - no upsampling beyond the stated input size. The processor's centre crop was not used.
- **Image handling (both):**
  - OpenCV + numpy: read, RGB, /255, resize (bilinear), then the checkpoint's own mean / std.
  - The transformers env has no OpenCV. The training env's opencv-python 4.11 was appended read-only to the end of
    sys.path.
  - **Checked:** the preprocessed input is byte-identical in both envs (039 at native size, SHA-256 58f5a05c…).
- **End feature:** the mean, over the end's square patch (half-width r, clipped, as patch_label), of the feature grid
  sampled bilinearly at each pixel centre.
- **Pairs and populations:** exactly screen A's (screen_vistas/pairs.json, SHA-256 recorded in results.json): 2,275
  shadow and 1,980 material pairs on the train 60.
- **Reproduced:** the side-by-side run gives DINOv2 numbers identical to the committed screen_dinov2 results.

### Results (train 60)

**Threshold τ:**
- The (a + 1)-th largest train shadow distance, with a = ⌊0.05 · n⌋; "different" means distance > τ.
- DINOv2: τ = 0.635; 113 of 2,275 shadow pairs (4.97%) called different, and 107 of 2,141 c-relaxed ones (5.00%).
- DINOv3: τ = 0.334; 113 of 2,275 (4.97%), and 100 of 2,141 c-relaxed ones (4.67%).

AUC vs shadow [95% CI]:

| Population | n | DINOv2 | DINOv3 |
|---|---|---|---|
| Material, all | 1,980 | 0.546 [0.511, 0.590] | 0.624 [0.574, 0.674] |
| Material, c-relaxed | 1,051 | 0.579 [0.540, 0.629] | 0.680 [0.632, 0.726] |
| Material, c failing | 772 | 0.557 [0.516, 0.614] | 0.675 [0.628, 0.724] |
| Material, lightness-like | 1,068 | 0.537 [0.495, 0.590] | 0.629 [0.571, 0.686] |
| **Material, c failing and lightness-like** | 594 | 0.553 [0.512, 0.610] | **0.664 [0.609, 0.722]** |

Separated at τ [95% CI, τ re-derived per resample], with the 5-fold out-of-fold share:

| Population | DINOv2 | DINOv2 OOF | DINOv3 | DINOv3 OOF | Vistas (A) | SAM 2.1 |
|---|---|---|---|---|---|---|
| Material, all | 8.1% (160) [5.5, 11.9] | 8.0% | 17.3% (342) [13.0, 23.2] | 17.3% | 24.9% | 68.8% |
| Material, c-relaxed | 10.5% (110) [7.1, 15.5] | 10.7% | 20.6% (216) [15.7, 27.8] | 20.2% | | |
| Material, c failing | 10.5% (81) [6.7, 15.5] | 10.2% | 20.7% (160) [15.9, 28.4] | 20.1% | 26.2% | 71.9% |
| Material, lightness-like | 9.4% (100) [6.0, 13.5] | 9.2% | 15.6% (167) [12.1, 22.1] | 15.4% | 26.3% | 67.3% |
| **Material, c failing and lightness-like** | 11.1% (66) [7.0, 16.6] | 11.1% | **18.9% (112) [13.9, 27.4]** | 18.0% | 26.3% | 70.0% |
| Shadow, all (called different) | **4.97%** | 5.14% | **4.97%** | 5.27% | 2.0% split | 26.7% |

- **Bootstrap:** the CIs are 95% image bootstrap (2,000 resamples, seed 0).
- **Out-of-fold:** a 5-fold image cross-fit (seed 0); τ is set on four folds' shadow pairs and applied to the fifth.
- **Distributions** (sheet: semseg/screen_dino_v2v3/hist.png):
  - DINOv2: shadow median 0.287, P95 0.633; material median 0.329, P95 0.683. The two nearly coincide.
  - DINOv3: shadow median 0.107, P95 0.333; material median 0.159, P95 0.493; c failing and lightness-like median
    0.176, P95 0.529. Material has a clearly heavier right tail.

**Overlap with Vistas (A), c failing lightness-like (594 pairs, Vistas 156):**
- DINOv2: 66 separated; 28 by both, 38 by DINOv2 alone; union 194 (32.7%).
- DINOv3: 112 separated; 51 by both, 61 by DINOv3 alone; union 217 (36.5%, against Vistas alone 26.3%).
- On shadow pairs, 2 are flagged by both Vistas and either DINO model; each union calls 157 of 2,275 (6.9%).

**acharya_mrudula_039 (val diagnostic, at each model's train τ):**

| | DINOv2 | DINOv3 |
|---|---|---|
| Failing material separated (of 25) | 7 | **15** |
| Shadow called different (of 33) | 0 | 0 |
| AUC, failing material vs shadow, this image | 0.94 | 0.98 |
| Medians (failing material / shadow) | 0.54 / 0.13 | 0.35 / 0.07 |
| Shadow maximum (τ) | 0.50 (0.635) | 0.14 (0.334) |

Vistas and the ADE models separate 0 of these 25; SAM 2.1 separates 23.

**Run time:**

| | DINOv2 | DINOv3 |
|---|---|---|
| Features per image (median / mean / max) | 1.13 / 1.22 / 1.99 s | 4.14 / 4.69 / 11.77 s |
| GPU peak | 4.9 GB | 4.7 GB |
| Model load | 661 s (slow reads of the env on F:) | 207 s |
| Pair scoring (CPU, incl. grid load and hash check) | 2.95 ms per query | 5.76 ms per query |

### Verdict

**DINOv3 ViT-H+ passes, in both readings.**
- **Shadow side:** 4.97% of shadow pairs called different, ≤ 5% by construction; out-of-fold 5.27%.
- **Material side:** c failing lightness-like separation 18.9% [13.9, 27.4]. The lower end exceeds 0 (literal) and the
  4.97% chance level (above chance) by a wide margin. Out-of-fold it is 18.0%.
- **Context:** AUC 0.66 on that population, against DINOv2's 0.55. It separates about 70% as many of those pairs as
  Vistas (112 vs 156), 61 of them not separated by Vistas, and 15 of 039's 25, which no semantic model separates.

**DINOv2 passes, weakly** (unchanged): 11.1% [7.0, 16.6]; above chance only narrowly. The chance reading was added
after its numbers and is flagged as such; for DINOv3 it was stated before.

**Resolution confound:** DINOv3 ran at an 8 px effective patch, DINOv2 at 14 px. The comparison is of the two runs as
specified, not of the backbones at matched resolution.

**Refit, by the pre-stated rule:** DINOv3 passed, so the combined refit uses **DINOv3 ViT-H+'s** feature distance
(semseg/dinov3_vith16plus_s2/, end features and cosine distance as above). DINOv2's is not used. The CPU session has
been told.

## Files

- **Code:** `training/tools/semseg_maps.py --model vistas`; `training/tools/semseg_screen.py --models m2f oneformer
  vistas --out-name screen_vistas --no-sheet`.
- **Outputs** (`<Project>/pipeline_study/semseg/m2f_swinL_vistas/` and `…/screen_vistas/`; 125 files).
  - Every file's SHA-256 is in `training/pipeline_study_sha/semseg_vistas.sha256`, whose own SHA-256 is
    `943ea1be2d1ad86cbbf0fa344f584e8884b2e4f229578f8d75fab9059ad36cc4`.
  - screen_vistas/results.json `18bc448a655055d19a1ed7e69e06cea4b7af3ee90f180eed5218b4366faa1745`;
  - m2f_swinL_vistas/model.json `91a6a1f301272b6a05bd010c32aa2bcba2f65937d9859f279dc079f18de8857f`.
- **C, code:** `training/tools/dino_feats.py --model dinov2` and `--model dinov3_hplus --scale 2` (transformers env);
  `training/tools/dino_screen.py --models dinov2 --out-name screen_dinov2`, then `--models dinov2 dinov3_hplus --tags
  dinov3_hplus=dinov3_vith16plus_s2 --out-name screen_dino_v2v3` (training/run_cpu.sh).
- **C, outputs** (`<Project>/pipeline_study/semseg/dinov2_giant_reg/` features (61 fp16 grids, per-stem JSON with
  input and feature hashes, model.json) and `…/screen_dinov2/` (results.json, scores.json, hist.png); 126 files).
  - Every file's SHA-256 is in `training/pipeline_study_sha/dino_screen_v2.sha256`, whose own SHA-256 is
    `9ae77f430f8e4b521ed409af5e6100057e4342ab5ddc523bd4f94f55efdbf019`.
  - screen_dinov2/results.json `acd75291547db4e13ef5f5623a9081c188f786a0da16cc9c9d0259e54469ed1c`;
  - dinov2_giant_reg/model.json `c4e6c2b099e3c8cd92f139cf36ed8ecd41a6f7bd66aceaf53aae0ada7bc99e7c`.
- **C, DINOv3 outputs** (`<Project>/pipeline_study/semseg/dinov3_vith16plus_s2/` features (61 fp16 grids, per-stem
  JSON with input and feature hashes, model.json) and `…/screen_dino_v2v3/` (results.json, scores.json, hist.png);
  126 files).
  - Every file's SHA-256 is in `training/pipeline_study_sha/dino_screen_v3.sha256`, whose own SHA-256 is
    `c7290bbd8626cc3b2bc1da19974cc4d96c1b31a6e8c9d9df3aa7bd3b05fda9fb`.
  - screen_dino_v2v3/results.json `9db3bb648ce20a608c8ccf213ddd9117b270c551c98e511e0877c1e2bb35a834`;
  - dinov3_vith16plus_s2/model.json `260cdf3f8c4da1c8892b31293620abc5b28a81518a7ba54e0c3f79832ff39a8c`.
- **No DECISIONS.md entry yet:** another session's uncommitted entry is in that file.
