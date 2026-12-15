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

## B. Materialistic (Sharma et al., SIGGRAPH 2023): NOT RUN, owner decision needed

- **Code and licence:** the official code is https://github.com/prafull7/materialistic. **The repository has no licence
  file**, so no use rights are granted for its code or its checkpoint (a Google Drive link in the README).
- **Environment:** it pins Python 3.9, torch 1.12.1 and CUDA 11.3, which predate support for this GPU (RTX 4090), so it
  would need a new conda environment.
- **Resolution:** its demo runs on 512 × 512 centre crops.
- **Status:** held for the owner (proceed or skip). No verdict.

## C. DINOv3 dense features: NOT RUN, owner decision needed

- **Access:** every DINOv3 checkpoint on the Hub (facebook/dinov3-vit7b16, vith16plus, vitl16 -pretrain-lvd1689m) is
  **gated**, and this account's token has no access (GatedRepoError). Access needs the owner to accept Meta's licence
  on the Hub.
- transformers 5.5.4 supports DINOv3, so the run itself is ready once access is granted. DINOv2 (not gated) is the
  alternative if the owner prefers.
- **Status:** held. No verdict.

## Files

- **Code:** `training/tools/semseg_maps.py --model vistas`; `training/tools/semseg_screen.py --models m2f oneformer
  vistas --out-name screen_vistas --no-sheet`.
- **Outputs** (`<Project>/pipeline_study/semseg/m2f_swinL_vistas/` and `…/screen_vistas/`; 125 files).
  - Every file's SHA-256 is in `training/pipeline_study_sha/semseg_vistas.sha256`, whose own SHA-256 is
    `943ea1be2d1ad86cbbf0fa344f584e8884b2e4f229578f8d75fab9059ad36cc4`.
  - screen_vistas/results.json `18bc448a655055d19a1ed7e69e06cea4b7af3ee90f180eed5218b4366faa1745`;
  - m2f_swinL_vistas/model.json `91a6a1f301272b6a05bd010c32aa2bcba2f65937d9859f279dc079f18de8857f`.
- **No DECISIONS.md entry yet:** another session's uncommitted entry is in that file.
