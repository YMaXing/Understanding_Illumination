# ADE20K semantic segmentation as material-edge evidence: report-only screen (2026-12-14)

Owner request; **report only, not registered, no solves**. Train 60 for the screen. acharya_mrudula_039 (val) is a
diagnostic only. No test image or test annotation was read.

## Result

**Semantic classes almost never split a shadow pair, but they separate only about a quarter of the material pairs.**
- **Shadow pairs split:** 3.8% (Mask2Former) and 2.4% (OneFormer) of all 2,275, against SAM 2.1's 26.7%. On
  the c-relaxed subset, where SAM's 27.4% was measured: 3.8% and 2.3%.
- **Material pairs separated:** 20.5% and 18.6% overall, against SAM's 68.8%. Among arm c's failing material pairs:
  25.3% and 22.2% (SAM 71.9%).
- **acharya_mrudula_039:** neither model separates any of its 25 failing material pairs (SAM: 23), and neither splits
  any of its 33 shadow pairs.

## Models (the largest ADE20K semantic checkpoints that run here)

| Model | Hugging Face id | Snapshot | Weight SHA-256 |
|---|---|---|---|
| Mask2Former | facebook/mask2former-swin-large-ade-semantic | aa25c92404a40599614215e76514c79b427c7527 | model.safetensors b143c144341c15b4f20165cc6d2c9305fb1b66792f68a6e0e06d2b20dc063b14; pytorch_model.bin dba4b80c7f85372fa985e5b192d1bf7d726e971fdbeebb67dc8c5a96d4f6f873 |
| OneFormer | shi-labs/oneformer_ade20k_swin_large | 4a5bac8e64f82681a12db2e151a4c2f4ce6092b2 | pytorch_model.bin c0b2fe11dfecee6f2f1f315f466946e96f4e94813f3f6d660ff3747b83c28cc9 |

- **Why not the largest OneFormer:** shi-labs/oneformer_ade20k_dinat_large is larger, but it needs the NATTEN
  library, which the isolated env lacks. Nothing was installed into it.
- **Software:** transformers 5.5.4, torch 2.14.1+cu130, on an RTX 4090 Laptop (16 GB). Run in
  ../codebase-prep-8a/segmodel/.venv, read only.
- **Input:** the tone-mapped sRGB PNGs of the SAM 2.1 run (codebase-prep-8a edge_pipeline/outputs/phase8i/sam/png).
- **Resolution:** shortest edge 640, aspect kept (longest edge at most 2560): the ADE20K Swin-L test setting of both
  papers. Mask2Former's Hugging Face processor default (a fixed 384 × 384 square) would distort the aspect ratio; it
  is recorded in model.json and was not used.
- **Logits to full size:** per query, mask logits cropped to the unpadded image and upsampled bilinearly to the full
  image size, then the sigmoid. Class softmax without the no-object class; the semantic score is Σ_q p(c | q) ·
  σ(mask_q). p_c is the score normalised over the 150 classes.
- **Stored per image:** the class map (uint8), the top-1 probability and the top-two margin (float16), at full
  resolution.
- **Storage (deviation, flagged):** "in the bundles" was read as beside them. The pipeline-study bundles' content hashes
  are pinned by manifests, and writing into them would break every manifest. The maps are in
  `<Project>/pipeline_study/semseg/m2f_swinL_ade/` and `…/oneformer_swinL_ade/`.

## Method (as contour-on-d round 7, the SAM 2.1 screen, so the 27% is comparable)

- **Pairs:** types i (shadow) and m (material) in metrics/annotations at tag annotations-v1.1: 2,275 shadow and 1,980
  material pairs on the 60 train images.
- **End label:** the majority class in the square patch of half-width r around the rounded endpoint (round 7's
  patch_label). A pair is separated (material) or split (shadow) when its two ends' labels differ.
- **SAM 2.1 base-plus:** its flags are round 7's own, on the same pairs. The 27.4% is reproduced from round 7's rows
  (c-relaxed subset, n 2,141); 26.7% over all shadow pairs.
- **Subsets:**
  - **c-relaxed:** round 7's d ≥ 0.5.
  - **c's failing material pairs:** c_disc_conf.g_none.r_frozen, eligible and failing at τ* 0.30 (eval/stage1_rerank60
    rows).
  - **Lightness-like:** the pipeline's existing definition, Phase 5 sizing records cls "lightness".
- **Boundary tolerance t (reading, flagged):** patch pixels within t px (Chebyshev) of a class boundary are left out of
  an end's vote. t = 0 is round 7's rule. An end with nothing left is undetermined and is counted apart.

## 1–3. Shares at t = 0 / 2 / 4 px (undetermined pairs in brackets), with SAM 2.1 beside

| Population | n | SAM 2.1 | Mask2Former t0 / t2 / t4 | OneFormer t0 / t2 / t4 |
|---|---|---|---|---|
| **Shadow, all** | 2,275 | 26.7% | **3.8%** / 3.2% (21) / 2.0% (79) | **2.4%** / 2.0% (18) / 1.4% (51) |
| **Shadow, c-relaxed** | 2,141 | **27.4%** | 3.8% / 3.4% (17) / 2.1% (72) | 2.3% / 2.0% (16) / 1.5% (44) |
| Material, all | 1,980 | 68.8% | 20.5% / 20.0% (28) / 18.2% (120) | 18.6% / 18.1% (20) / 16.5% (89) |
| Material, c-relaxed | 1,051 | 72.7% | 23.9% / 23.3% (7) / 22.1% (49) | 21.6% / 21.2% (7) / 19.7% (42) |
| Material, c failing | 772 | 71.9% | 25.3% / 24.9% (9) / 23.9% (40) | 22.2% / 21.6% (5) / 20.0% (36) |
| Material, lightness-like | 1,068 | 67.3% | 21.9% / 21.4% (12) / 19.7% (68) | 18.4% / 17.8% (10) / 16.4% (45) |
| Material, c failing and lightness-like | 594 | 70.0% | 24.9% / 24.6% (8) / 23.5% (32) | 20.5% / 20.0% (4) / 18.5% (27) |

**Top class pairs at t = 0:**
- **Shadow pairs split:**
  - Mask2Former: earth / road 24, road / sidewalk 18, wall / water 10, car / road 6, sculpture / sidewalk 5.
  - OneFormer: road / sidewalk 14, building / sidewalk 7, sidewalk / trash can 5, car / road 4, building / sconce 4.
  - Mostly ground-cover boundaries that a cast shadow crosses.
- **Material pairs separated, all:**
  - Mask2Former: road / sidewalk 56, earth / rock 27, earth / road 19, building / sidewalk 18, earth / sidewalk 15,
    door / wall 13.
  - OneFormer: road / sidewalk 57, earth / rock 16, grass / sidewalk 15, road / rock 15, earth / wall 12.
- **c's failing material pairs separated:**
  - Mask2Former: road / sidewalk 25, building / sidewalk 10, stairs / wall 9, bannister / wall 9, earth / road 9.
  - OneFormer: road / sidewalk 23, floor / wall 10, stairway / wall 10, box / sidewalk 7, earth / plant 6.
- **Lightness-like, c failing:**
  - Mask2Former: road / sidewalk 25, building / sidewalk 10, stairs / wall 9, bannister / wall 9.
  - OneFormer: road / sidewalk 20, stairway / wall 10, box / sidewalk 7, floor / wall 7.
- The full lists are in results.json.

## 4. acharya_mrudula_039 (val, diagnostic)

- **Failing material pairs:** 25 (configuration 3, τ* 0.30, stage6 rows). Separated: **0 / 25** by Mask2Former and
  **0 / 25** by OneFormer at every tolerance; SAM 2.1 separates 23.
- **Shadow pairs:** 33. Split: 0 / 33 by both models; SAM 2.1 splits 0.
- **Reading:** the failing material edges of 039 lie inside a single semantic class (see the sheet). Semantics adds
  nothing there; SAM's part-level segments do.

## 5. Agreement between the two models (t = 0, train 60)

| | both split | Mask2Former only | OneFormer only | neither |
|---|---|---|---|---|
| Shadow pairs (2,275) | 19 | 67 | 35 | 2,154 |
| Material pairs (1,980) | 283 | 123 | 85 | 1,489 |

- **The union** splits 121 shadow pairs (5.3%) and separates 491 material pairs (24.8%).

## 6. Run time per image (inference + up-sampling + scoring, GPU)

- **Mask2Former:** median 0.37 s, mean 0.48 s, max 4.1 s (the first image, warm-up). Model load 124 s.
- **OneFormer:** median 0.32 s, mean 0.44 s, max 2.8 s. Model load 101 s.

## Picture sheet

`<Project>/pipeline_study/semseg/screen/sheet/index.html`
- **Images:** acharya_mrudula_039, then the three train images where the models separate the most material pairs
  (taiwei_cui_088, taiwei_cui_089, visaria_keval_093), then the three where they split the most shadow pairs
  (taiwei_cui_105, adke_neel_085, taiwei_cui_070).
- **Per image:** the input; each model's class map with class boundaries and a legend; the pairs.
  - Red = the two ends get different classes, green = the same class.
  - Squares are material-pair ends, circles shadow-pair ends.

## Files

- **Code:**
  - `training/tools/semseg_maps.py`: maps, GPU, the isolated transformers env;
  - `training/tools/semseg_screen.py`: pair statistics and the sheet, `training/run_cpu.sh`.
- **Outputs** (`<Project>/pipeline_study/semseg/`; 270 files): the maps and per-image JSON for both models, model.json,
  `screen/results.json`, `screen/pairs.json` and `screen/sheet/`.
  - Every file's SHA-256 is in `training/pipeline_study_sha/semseg_screen.sha256`, whose own SHA-256 is
    `3a4de6d9c5f97826e3ec8d43a4938ae0efe5343ecd6a41b05deb9b9f6fea104e`.
  - results.json `44e95967df6373a4ec8cff2c38cf9fee872e9727fd8c0a90f80d1fe93cfecb1b`;
  - sheet/index.html `19fb3c3200ef86cd732c1b3f82f888060af23bb25d9f44a087df4e8bb22adde5`;
  - m2f model.json `f1389638659a627d378ecea564bb1e0b88ac335541fc853a2952f5ffd7150aa7`;
  - oneformer model.json `c2c782e0db82a4e9d581fd3996a9100aeab540e32c44aeba07cdfe8e7518c407`.
- **No DECISIONS.md entry yet:** another session's uncommitted entry is in the training checkout's DECISIONS.md, so
  this report stands alone; an entry is added once that file is clear.
