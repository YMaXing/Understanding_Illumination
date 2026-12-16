# Methods fact sheet (Understanding Illumination)

Compiled 2026-11-20 from the repo at commit `adac881` (branch `study1`). Paths are relative to the repo root. `GD` = `geometry/dedicated`, `IB` = `geometry/dedicated/illum_baseline`. `[not found]` means not in the repo. "⚠" marks a contradiction between repo files.

---

## 1. Data

**Split file**
- `metrics/splits/split100.json` (registered as `paths.split_assignment`, `metrics/config.yaml:13`).
- Corrected 2026-12-13 to match `split100.json` (the authority); see `illumination_edge/DECISIONS.md`, "methods_facts.md split correction". The earlier text described the first assignment of 2026-11-18, which `split100.json` keeps only in `history`.
- `seed: 20261118`, fractions 0.6/0.2/0.2, totals train 60 / val 20 / test 20, `assigned_at 2026-11-23T23:29:44+00:00`.
- `no_test_groups: [dev, glossy_dev]`; pool totals: glossy 13/4/4, non-glossy 47/16/16 (train/val/test).
- Generator: `metrics/tools/assign_splits.py` (`allocate()` :40, `main()` :67). The method, as `split100.json` `method` records it:
  - Strata = (annotator group, glossy pool, test policy). Provenance groups in `no_test_groups` get no test images (owner rulings 2026-11-23).
  - Per pool, per stratum, the ideal counts are floored and the remaining units go to the (stratum, split) cells with the largest fractional parts, subject to each stratum's size and the pool's totals. Ideal: n·(0.6, 0.2, 0.2); a no-test stratum's ideal is n·(0.75, 0.25, 0) with its test cell closed.
  - Within an (annotator group, glossy pool) stratum, stems are sorted by name, permuted with `numpy default_rng(seed + stratum index)`, and a test-policy sub-stratum takes them in the order train, val, test.

| Stratum (annotator group / pool / test policy) | n | train | val | test |
|---|---|---|---|---|
| A / glossy / no test | 12 | 9 | 3 | 0 |
| A / glossy / test allowed | 9 | 4 | 1 | 4 |
| A / non-glossy / no test | 25 | 19 | 6 | 0 |
| B / non-glossy / test allowed | 54 | 28 | 10 | 16 |

- Group A = `[dev_v2, heldout, glossy_dev, glossy_confirm]` (46 images); group B = `[draw54]` (`metrics/config.yaml:147-148`).
- Glossy pool: `metrics/reference/glossy_pool.json` (n = 40).
- By provenance (train/val/test, counted from `split100.json` `images`): dev 19/6/0, glossy_dev 9/3/0, glossy_confirm 4/1/4, draw54 28/10/16.

**The 25 dev images**
- Dev group = `dev_v2` (10) + `heldout` (15): `metrics/config.yaml:142` (`provenance_groups.dev`); stem lists at `image_sets`, `metrics/config.yaml:186-190`; `metrics/DESIGN.md:336-337`.
- In `split100.json` these 25 images are exactly stratum A / non-glossy / no test.
- Split of each image (from `split100.json`, assigned 2026-11-23; re-checked by script 2026-12-13):

| image | split | image | split | image | split |
|---|---|---|---|---|---|
| taiwei_cui_070 | train | acharya_mrudula_039 | val | baskar_akilan_068 | train |
| taiwei_cui_075 | train | acharya_mrudula_079 | val | baskar_akilan_076 | train |
| taiwei_cui_076 | train | acharya_mrudula_101 | train | baskar_akilan_099 | train |
| taiwei_cui_079 | train | acharya_mrudula_103 | train | gade_surabhi_003 | train |
| taiwei_cui_080 | train | acharya_mrudula_112 | train | gade_surabhi_046 | val |
| taiwei_cui_082 | train | amir_adnan_023 | val | visaria_keval_017 | val |
| taiwei_cui_083 | train | amir_adnan_096 | train | visaria_keval_076 | train |
| taiwei_cui_084 | val | baskar_akilan_047 | train | | |
| taiwei_cui_088 | train | | | | |
| taiwei_cui_090 | train | | | | |

- Totals: train 19, val 6, test 0.

**Image format**
- 3-channel 16-bit RGB TIFF, LZW (compression 5, predictor 2), no Orientation tag (inspected `image_data/val_set/taiwei_cui_070.tif`).
- Pool: `image_data/val_set`, 503 `.tif` files (`metrics/config.yaml:19`).
- Linear: "uint16 linear RGB" (`illumination_edge/common.py:40-45`, `load_rgb`; `metrics/config.yaml:22`); "Linear raw" (`IB/preprocess.py:1`).
- Already black-subtracted and white-balanced: `black_level: 0`, `white_balance: none` (`GD/configs/candidate_geom_v1_1.yaml`, `preprocess`).
- Log image: ℓI = `log(max(I, 1))` (`illumination_edge/common.py:75-76`, `log_rgb`).
- Valid pixel: all channels in (0, 65000) (`metrics/config.yaml:34-37`, `eps_dn` / `sat_dn`).

**Resolution**
- The short side is always 768. Counts from the `height`/`width` fields of the 100 files in `metrics/annotations/*.json`:
  - 1023×768: 50
  - 1020×768: 18
  - 1365×768: 13
  - 768×1023: 12
  - 768×1020: 3
  - 1019×768: 3
  - 1362×768: 1
- ⚠ `metrics/SPEC_v1.md:208` says only "1023×768 or 768×1023".

**Selection criteria**
- draw54: `metrics/tools/draw_images.py` (docstring :2-13, `main()` :40-52); record in `metrics/splits/draw54.json`.
  - Eligible = val_set TIFFs minus: images already annotated (46), the glossy pool (40), held-out protocol span 17–109 (93), `acharya_mrudula_068` (held-out protocol exclusion), and `visaria_keval_087` (dropped as too hard).
  - That leaves 347 of 503. Then `default_rng(20261118).permutation` over the sorted stems, first 54.
  - "no hand-picking" (`metrics/DESIGN.md:372-373`).
  - `reflective_advisory` on 11 draw54 images is a stratum only; the split is not redrawn (`metrics/DESIGN.md:406-407`).
- Held-out 15: random draw, seed 20261109, from 492 eligible (503 minus the 10 dev stems minus `acharya_mrudula_068`); the first 15 non-excluded images in draw order (`illumination_edge/DECISIONS.md:1537-1546`; `illumination_edge/heldout_frozen/sample.json`).
- Glossy 40: hand-picked; "all the glossy images in the ~500-image dataset (prevalence about 8 %)" (`illumination_edge/DECISIONS.md:2991-2992`).
  - glossy_dev = 12 (`DECISIONS.md:2337`).
  - glossy_confirm = 9 independent images after scene-cluster exclusions (`DECISIONS.md:2995-3003`).
- dev_v2 (the 10 taiwei_cui frames): selection procedure [not found].

---

## 2. Depth (Depth Anything 3)

**Model**
- `da3.model_id: depth-anything/DA3METRIC-LARGE` (`GD/configs/candidate_geom_v1_1.yaml:38`; `IB/config.py:60`, `DA3Cfg.model_id`).
- Loaded with `DepthAnything3.from_pretrained` (`IB/depth.py:23`, `DepthEstimator.__init__`).
- Metric conversion: Z = f_n · D / `canonical_focal` (300.0).
  - Sources: `IB/stage_a.py:245` (`_save`); `IB/geom/depth.py:628`.
  - f_n is per image, from GeoCalib (`geocalib.weights: pinhole`, `focal.mode: per_image`).
- ⚠ The untracked scratch scripts `DA3/Depth-Anything-3/minimal_inference.py:13` and `test.py:3` use DA3MONO-LARGE; the pipeline does not use them.

**Network input**
- Linear raw is converted to sRGB uint8 (`IB/preprocess.py`): `exposure_percentile: 99.0`, `exposure_target: 0.9`, `exposure_gain_max: 64.0` (yaml `preprocess`).
- It is then resized with `network.long_side: 504`, `multiple: 14`, `resize_interp: area`, i.e. `cv2.INTER_AREA` (`IB/stage_a.py:33, 98-102`, `prepare`; `IB/geometry.py:6-10`, `network_size`).
- Result: 504×378 or 378×504.

**Inference settings**
- `process_res: 504`, `process_res_method: upper_bound_resize`, a verified no-op at 504×378 (yaml:39-40; `GD/docs/api_notes.md:39-46`).
- An assert raises if DA3 resizes the input (`IB/depth.py:46-48`).
- `batch_size: 1`; bf16 autocast on CUDA (`IB/depth.py:57`); `tta: none` (`IB/config.py:65`).
- No confidence output for this model (`GD/docs/api_notes.md:73`).

**Upsampling**
- Depth is never upsampled. D and all channels are computed at network resolution (`IB/stage_a.py:4, 250`).
- Only the final weight is upsampled:
  - `cv2.resize(w_net, size_up, INTER_LINEAR)`, bilinear with half-pixel centres;
  - then clip to [w_min, 1];
  - then conversion to the stored TIFF frame.
  - Code: `IB/outputs.py:15-26`, `upsample_weights` / `deliverable_w`; called at `IB/stage_b.py:239-240`.

---

## 3. ISD maps

**Network and checkpoint**
- Network: `ViT_Patch2Patch_ver3`, configured `img_size=512, patch_size=16, in_ch=3, out_ch=3, embed_dim=768, depth=12, heads=8` (`log_chromaticity/model/model_utils.py:24-33`, `load_model("vit")`).
  - Architecture: conv patch embedding, learned positional embedding, TransformerEncoder, PixelShuffle decoder (`log_chromaticity/model/map_ViT_models.py:235-275`).
- Checkpoint: `log_chromaticity/model/vit_12_linear.pth` (`model_utils.py:34`).
  - Loaded with `torch.load(...)["model_state_dict"]` (`model_utils.py:75-82`, `ISDMapEstimator.__init__`).
  - Not tracked in git ("NOT in the repo, obtain separately", `log_chromaticity/README.md:32`).
  - Training provenance (who trained it, on what data): [not found].

**Input and output**
- Input: linear RGB in [0,1] (`predict()` calls `_preprocess_image(..., log=False)`, `model_utils.py:177`).
  - ⚠ The docstring says "log-space tensor" (`model_utils.py:115-146`).
- Output: L2-normalised per pixel (`model_utils.py:183-185`).

**Resolution**
- The image is resized to 512×512 with `INTER_AREA`, the ViT runs, and the output is resized back to full resolution with `INTER_LINEAR` and re-normalised (`log_chromaticity/make_isd_and_logchroma.py:54-62`, `predict_isd`).
- The project uses the resize-512 maps (`illumination_edge/common.py:23`, `ISD_DIR`; `illumination_edge/DECISIONS.md:84`).
- Study 1g compared full-resolution and resize-512 maps:
  - median angle 0.07–0.86° per image, p95 ≤ 3.1°, max 5.3° (`DECISIONS.md:82-83`);
  - conclusion: "Keep the resize-to-512 maps" (`illumination_edge/walkthrough/study1g/report.md:57`).

**File and loading**
- File: `<stem>_isd.tiff`, float32, 3 channels, unit ISD × 65535, R,G,B order under cv2 I/O (`make_isd_and_logchroma.py:12-14, 109-111`; `log_chromaticity/README.md:252`).
  - tifffile reads the same file as B,G,R (`README.md:258-260`).
- Loading:
  - `illumination_edge/common.py:55-68` (`load_isd`): `cv2.imread(IMREAD_UNCHANGED)`, then `unit()` = L2-normalise and flip the sign so the components sum positive.
  - The frozen detector runners read the raw TIFF (`glossy_h35sb.py:115`; `export_weights.py:76`) and normalise per pixel inside `material_edges.py:127-128`.

---

## 4. geom_v1_1 (geometric-edge weight)

**Config**
- `GD/configs/candidate_geom_v1_1.yaml`. `GD/configs/default.yaml` is identical except for the header comment, and the CLI default is `IB/__init__.py:6`.
- There is no config inheritance. Keys not set in the file take the dataclass defaults in `IB/config.py` (`_build` :304-321, `load_config` :533-543).
  - ⚠ The yaml header "Everything else as candidate_geom_v1.yaml" describes history only.
- `geometry.channels: [depth, fold, laplacian]`, `combine: min` (yaml:71-73).
- Everything runs at network resolution (long side 504) and from depth only; the RGB image is never used for w (`GD/docs/smoothness_weight.md:44-45`).

**Shared steps**
- Sky mask: threshold 0.5, open/close disk r = 1, drop parts < 50 px (yaml `sky`; `IB/detector.py:127-140`, `sky_mask`).
- Disparity ρ = 1/D, with `rho_floor = 0.5·P1(ρ)` (`IB/detector.py:224-249`, `prepare_disparity`).
- Trilateral (tangent-plane bilateral) prefilter gives ρ_f: `tri_sigma_s 3.0`, `tri_sigma_r 0.01`, `tri_sigma_g 3.0` (`IB/detector.py:192-209`, `trilateral`).
- Dense normals: edge-aware weighted least-squares plane fit on ρ_f (`IB/geom/planefit.py`; `IB/geom/normals.py`).

**Depth channel** (`IB/geom/candidates.py`, `depth_field` / `depth_candidates`; `IB/geom/depth.py:548-745`, `DepthChannel.run`)
1. Gaussian-derivative Hessian of ρ_f at σ = 1.25 (truncate 4), giving q = nᵀHn / max(ρ_s, ρ_floor).
2. Candidates are zero crossings of q that pass:
   - two-sided lobe height > `k_h 3.0`·s_q;
   - lobe separation within [2.0, 3.23] px;
   - centring ≤ 0.4·separation;
   - gradient floor `k_g 3.0`.
3. Jump: two-sided plane fits at skip k_c = max(11, ⌈2σ_w⌉+1), m = 8.
4. Gates: Δρ > 0; significance z > 3.29 under the additive null (`lambda_n 104.6`); relative jump r > `tau_low 0.02`.
5. Contours: linked within 3 px; kept if ≥ 5 px and max r > `tau_high 0.04`.
6. Magnitude: ΔZ = (f_n/300)(1/ρ̂₋ − 1/ρ̂₊), smoothed by a running median of 5 along the contour; sky edges give ΔZ = ∞.
7. Weight: **w_c = max(0.05, ΔZ0/(ΔZ+ΔZ0))**, with `dZ0 0.10` m (`IB/geom/depth.py:644-646`; `GD/docs/smoothness_weight.md:117-122`).
8. Rasterized as the min over disks of radius max(2, ⌈σ_wc⌉+1), 1 elsewhere.
9. The sky-boundary ring (2 px) near accepted sky edges is set to 0.05 (`sky_band: depth_and_mask`).

**Fold channel** (`IB/geom/fold.py:166-479`, `FoldChannel.run`)
1. Candidates: structure tensor of the normals n̂ (σ_d 1.0, σ_T 1.5), NMS, and r_n > 3 × median.
2. Rounding width from the 10–90 % normal-angle profile, clamped to [2, 12] px; skip k1 = max(6, ⌈width/2⌉+2).
3. Two-sided plane fits.
4. Gate: multiplicative null, T > λ̂·2 ln(1/1e-3).
5. Capped curvature veto (`veto_curv_coef 0.4`, `veto_curv_max 0.8`).
6. Components ≥ 5 px.
7. Crease rescue (`laplacian_corroborated`): Δθ ≥ 8°, components ≥ 10 px, ≥ 70 % of members with |L/ρ_f| > 3ŝ_L of the majority sign.
8. Magnitude J = sin(min(Δθ, π/2)).
9. Weight: **w_c = max(0.05, J0/(max(J−J_min, 0)+J0))**, with J_min 0.0872 (sin 5°) and J0 0.25 (`fold.py:350`; `smoothness_weight.md:169-173`). This gives w < 0.5 above about 20°.
10. `site: hessian_peak`: the band centre moves to the sub-pixel Hessian peak within ±4 px. This is the only change from geom_v1 (yaml header :1-5; `fold.py:551-650`).
11. Rasterized as the min over disks of radius max(2, ⌈width/2⌉), 1 elsewhere.

**Laplacian channel** (`IB/geom/laplacian.py:15-26`, wrapping `IB/detector.py:254-341`, `compute_weights`)
1. q = |LoG_1.25(ρ_f)| / max(ρ_σ, ρ_floor); q = 0 inside the sky.
2. Scale-ratio veto: q′ = min(q, g·|L_σ − L_4σ|/ρ), with g = 1/(1−1/4) (`scale_band_mode: veto`, `band_factor 4.0`).
3. Noise scale ŝ = median(q)/0.6745 (`tri_shat: filtered`). Then τ = `k_tau 3.0`·ŝ and ε = `k_eps 3.0`·ŝ.
4. q_pool = grey dilation of max(q′−τ, 0) over a disk of radius `laplacian.pool_radius: 2`.
5. Weight: **w_lap = max(0.05, ε/(q_pool+ε))**, with w = 1 where q_pool = 0. This gives 0.5 at q′ = 2τ and 0.05 at q′ = 20τ.

**Fusion and output**
- Fusion: **w_net = min(w_depth, w_fold, w_lap)**, elementwise. `np.minimum.reduce`; any other mode raises (`IB/geom/channels.py:40-48`, `combine`; called at `IB/stage_b.py:231`).
- Output: `w` = bilinear upsample of w_net to full resolution, clip to [0.05, 1], stored frame, float16 (`IB/stage_b.py:239-248`).
- Written to `<out>/stage_b/geom_v1_1/<stem>.npz`, key `w`. The same file also holds `w_net` and the per-channel `*_w_net` and `*_strength`.
- Range and convention: **[0.05, 1]. 1 = smooth surface (smoothness applies in full); low (→ 0.05) = geometric edge (depth step, fold, crease).** It is a smoothness weight, not an edge probability (`GD/docs/geometric_edges.md:16-19`; `GD/README.md:6-7`).
- A binary geometric edge in downstream code is `w < 0.5` (`metrics/config.yaml:111`, `edge_thr`).
- ⚠ Stale docs:
  - `GD/docs/depth_channel.md:461` says the depth null defaults to multiplicative; the code default is additive, and the yaml sets additive explicitly.
  - `GD/docs/geometric_edges.md:116-123` (fold at the NMS ridge) predates `hessian_peak`.

---

## 5. Material detector (`log_chromaticity/material_edges.py`, `detect`)

**Feature space**
- Log RGB, p = log(max(I,1)), mean-centred over valid pixels (:116-118). Valid = all channels in (0, 65000).
- Not the projected log-chroma image: `log_chroma_utils` is not used by the detector.

**ISD handling**
- Per-pixel unit ISD u = isd/|isd| (:127-128).
- The projection onto the plane orthogonal to u is implicit (no plane basis). For the oriented half-disk means m_L and m_R, with dm = m_L − m_R:
  - dpar = u·dm;
  - dperp = √(|dm|² − dpar²) (:141-142).
- At the coarse scale the ISD is resized to half resolution with `INTER_AREA` (:185).

**Distance** (`boundary_strength`, :141-152)
- D_mu = max(0, dperp − α|dpar|) / √(floor² + (T_L+T_R)/4).
  - T_s = tr S_s − uᵀS_s u − noise, the in-plane scatter of each half-disk.
- D_tex = 0.5·|log((T_L/2 + floor²)/(T_R/2 + floor²))|.
- D = hypot(D_mu, D_tex), maximised over 8 orientations.
- Half-disk means are weighted by inverse noise variance (`estimate_noise`, :46-65, 120-125).

**Parameters** (`detect` defaults, :174-175)
- `alpha=0.06`, `floor=0.03`, `fine_radius=4.0`, `coarse_radius=6.0`, `lo=2.0`, `hi=4.0`, `snap=3`, `min_len=10`, `n_orient=8`.
- Guard band 1.5 (fine) / 1.0 (coarse).

**Edge extraction** (:182-197)
1. Coarse pass at half resolution: NMS plus hysteresis lo 2 / hi 4 on 8-connected components, min length 10 (`thin_edges`, :157-171).
2. The coarse edges are dilated by a 7×7 box to give a support mask.
3. Fine pass: NMS at threshold lo (2), ANDed with the support.
4. 8-connected pieces < 10 px are dropped.

**H29 variant** (used by the default, `illumination_edge/candidates_v2.py:38, 60-79`, `material_h29`)
- The coarse-support requirement is waived where fine strength (rounded to float16) ≥ `h29_fine_skip 8.0` (= 2·hi). Pieces ≥ 10 px are kept.

**Material regions**
- The detector outputs thin edges only; no region, flood-fill or contour extraction [not found].
- The only region construction in the default pipeline is H35-SB's "surfaces" (item 7). They come from geom_v1_1 regions × chroma clusters, not from material edges.

**Output**
- Library dict: `edges` (bool), `strength` (float32), `coarse_edges`, `fine_strength`, `coarse_strength`, `valid` (:199-201).
- CLI files: `<stem>_medges.png` (uint8 0/255), `<stem>_mstrength.tiff` (float32) (:237-242).
- In the frozen runners: `material` (bool) inside the npz (`illumination_edge/glossy_h35sb.py:121`).
- ⚠ `illumination_edge/frozen/step_minus_material/README.md:5` says "hysteresis 2/4"; that holds only for the coarse pass (the fine pass is 2/2).

---

## 6. Raw step detector (`edges/step_edges.py`, `detect_step`)

**Parameters** (`StepConfig`, :41-54; same values in `illumination_edge/frozen/step_minus_material/params.json:2-21`)
- `channels="luma"` (Rec.709 0.2126/0.7152/0.0722) and `domain="log"`.
- `eps_rel=1e-3`, so log(I + eps) with eps = 1e-3·p99.
- `sat_frac=0.98`: a pixel with any channel ≥ 0.98·max is invalid.
- `sigmas=(2,4,8,16)`, `r_hi=1.5`, `r_lo=1.25`, `r_step=1.4`, `d_mult=3.0`, `a_min=4.0`, `persistence=False`.
- Preprocessing code: `edges/canny_edges.py:161-213`.

**Algorithm** (`_accept` :141-160; `detect_step` :168-231; `edges/README.md:212-237`)
1. Per σ, Canny on log-luma with absolute thresholds k·ln(r_lo) and k·ln(r_hi), k = 8/(σ√(2π)).
2. Step test: a = max(σ, 4), d = 3a. Keep the pixel iff |S_a(p + d·n) − S_a(p − d·n)| ≥ ln 1.4. S_a is the mask-normalised Gaussian-smoothed log-luma, sampled bilinearly.
3. Fine-to-coarse fill: a pixel from a coarser σ is kept only if it is more than σ from every pixel already kept (:201-203).

**Run and output**
- Invoked as `edges.run_canny_batch --detector step` with no tuning flags (`illumination_edge/candidates.py:170-171`).
- Output: `<stem>.npz` with `coords`, `magnitude`, `orientation`, `valid`, `scale`, `step_contrast`, `meta` (`edges/io.py:3-6`).
- Read as the bool map `illum` (`illumination_edge/export_weights.py:77`).

---

## 7. Default illumination detector: H29 + H35-SB (`illumination_edge/frozen/h29_h35sb/`)

**Status**
- "working default detector = H29 + H35-SB (owner; engineering decision, NOT a validated adoption)" (`illumination_edge/DECISIONS.md:2937-2939`, 2026-11-15).
- After the failed blind confirmation: "working default by owner judgement; failed blind confirmation; not validated" (`DECISIONS.md:3155-3158`; `illumination_edge/export_weights.py:62-63`, `DEFAULT_STATUS`).
- The validated reference is `step_minus_material` (`illumination_edge/frozen/README.md:5-7`).
- Alias: `ALIASES = {"default": "h29_h35sb", "sm": "step_minus_material"}` (`export_weights.py:60-61`).
- The frozen `code/` copies match the live files by SHA-256 (`frozen/h29_h35sb/MANIFEST.json`).
- ⚠ `frozen/h29_h35sb/README.md:3`, `glossy_h35sb.py:3-4` and `params.json` `selected` still say "candidate for the glossy test only". They predate the 2026-11-15 decision and are hash-locked.

**Step − material**
- `illum = raw & ~(dist_to(material) <= remove_px)`, with `remove_px = 2.0`.
- `dist_to` is a Euclidean distance transform (`cv2.distanceTransform`, `DIST_L2`), not a dilation (`illumination_edge/common.py:170-174`).
- Code: `illumination_edge/glossy_h35sb.py:93, 96` (`run_image`); `candidates_v2.py:89`; definition in `frozen/step_minus_material/README.md:3-6`.

**H29** (`candidates_v2.py:8-11, 60-79`; `walkthrough/step3/H29.md:1-3`)
- In plain words: material edges as in item 5, except that the coarse "is there a boundary here" check is skipped where fine strength is already high (≥ 8). This yields more material edges, so more step edges are removed.
- Parameters: `lo 2.0`, `hi 4.0`, `h29_fine_skip 8.0`, `h29_float16 True`, `min_len 10`, `remove_px 2.0` (`candidates_v2.py:38`).

**H35-SB** (`glossy_h35sb.py:10-18`, `release_sb` :57-72, `sb_material` :75-82; model in `walkthrough_h35.py:13-27, 73-155, 206-215`; values in `frozen/h29_h35sb/params.json`)
- In plain words: before the subtraction, some material-edge pixels next to raw step edges are released (no longer treated as material). A pixel is released when one neutral (grey) additive offset S, shared by its whole surface, makes its colour step consistent with a pure shadow along the ISD. This models gloss or sheen, which adds a neutral offset.
- Candidates: material pixels within `candidates_px 2.0` of a raw step pixel. They use fine half-disk statistics (radius 4, guard 1.5; `major_edges.py:170`, `me_stats`).
- Surfaces: geom regions × lit-side in-plane chroma cluster (`chroma_r 0.05`).
  - Geom regions = 4-connected components of geom_v1_1 `w ≥ 0.5` with area ≥ 0.005 of the image; other pixels go to the nearest region (`illumination_edge/make_benchmark.py:215-227`, `geom_regions`).
- S, neutral and one per surface (`shared_s true`, `neutral true`):
  - S = argmin over an `n_grid 40` grid of mean(min(D_i(S), `clip 8.0`)).
  - The corrected step is dm + log((A−S)/(B−S)) − log(A/B), and D is recomputed with α 0.06, floor 0.03.
- Bound: S ≤ the 5th percentile (`bound_pct 5.0`), over the surface's candidate pixels, of 0.95·min(A,B) in the smallest channel.
  - The original H35 instead bounded S by the darkest 5×5 mean in the region (`candidates_v2.py:14-16`).
- Release rule: S > 0, D(S) < `tau 2.0`, and direction cosine ≥ `cos 0.5`. Afterwards, material pieces < `min_len 10` px are dropped.
- Then `illum = raw & ~(dist_to(released material) ≤ 2.0)`.

**Final output**
- Exporter: `illumination_edge/export_weights.py` (`_one` :68-104) writes `<out>/default/<stem>.npz` with:
  - `illum` (bool, thin illumination-edge pixels);
  - `w_illum` (float32);
  - `w_union` (float32);
  - `soft_r0`, `soft_sigma`, `arm`; plus `meta.json`.
- Frozen runner: `<out>/<arm>/<stem>.npz` with `illum`, `material`, `w_illum` (`glossy_h35sb.py:19-21, 121`).
- w_illum is given in item 8.

**Phase 4** (`frozen/phase4/README.md:3-9`; `illumination_edge/illum_edges.py:1-30`)
- A pixel-level detector scoring E = |Δ∥|/σ∥ along the ISD from 3-scale half-disk log-RGB statistics, with texture tests and a neutral test that gives an ambiguous class.
- Tuned on synthetic data only. Frozen, not chosen.

**Variant C** (`frozen/variant_c/README.md:3-15`)
- Phase 4 plus a contour stage: a veto (length < 10, residual > 0.1, direction spread > 5°), a coincident carry (runs ≤ 50 px, ISD within 7°), and an ambiguous class.
- Tuned on synthetic data with only 10 feasible configurations. Frozen, not chosen.

---

## 8. Edge weights w(x)

**Illumination term** (`illumination_edge/candidates_v2.py:51-57`, `w_illum`)
- d = Euclidean distance to the nearest `illum` pixel.
- soft = exp(−max(d − r0, 0)² / (2σ²)) if d ≤ r0 + 3σ, else 0.
- **w_illum = 1 − (1 − 0.05)·soft**; w_illum ≡ 1 if there are no illumination pixels.
- Default arm width: r0 = 2 px, σ = 1 px (`export_weights.py:56-57`, `ARMS`; `frozen/h29_h35sb/params.json` `soft`).
  - Override with `--soft-r0` / `--soft-sigma`.
  - The width is documented as a loss hyperparameter that must be reported (`export_weights.py:31-35`).

**Combination**
- **w_union = clip(min(w_geom, w_illum), 0.05, 1)**, with w_geom = geom_v1_1 `w`.
- Code: `illumination_edge/export_weights.py:90-91, 98-99` (`_one`); `W_MIN = 0.05` at :65.
- The same formula is re-checked in `loss/unified_weight.py:150-152` (`render`; docstring :4) and documented at `metrics/config.yaml:115` (`maps.smoothness_weight`).
- Material edges are deliberately not relaxed (`loss/unified_weight.py:11`).
- **Exponent: none.** The combination is a plain elementwise min and clip; no exponent is implemented [not found].
- Range [0.05, 1]: 1 = full smoothness, 0.05 = relaxed. Full resolution, stored TIFF frame (`loss/unified_weight.py:25-26`).
- ⚠ `illumination_edge/REPORT.md:54` omits the clip; the code and `REPORT.md:371` include it.

**Driver and runs**
- `loss/unified_weight.py` runs the stages in order: geometry, ISD, raw step, weights (`ensure_*`, :84-123).
- `metrics/tools/build_maps.sh` calls it, default output `loss/outputs/split100`.
- The existing dev run is `loss/outputs/dev/stats.json` (arm `h29_h35sb`, r0 2, σ 1, w_min 0.05).

**Pairwise form** (`IB/outputs.py:33-36`, `pair_weights`)
- w_x = min(w[:, :-1], w[:, 1:]) and w_y = min(w[:-1, :], w[1:, :]).

---

## 9. Pair annotation

**Tool**
- Current: `metrics/annotate/` (`index.html`, `app.js`, `lib.js`, `server.py`, `prepare.py`, `merge.py`; launched by `run.sh`). Guide: `metrics/docs/ANNOTATION_GUIDE.md` (`metrics/DESIGN.md:237-238`).
- Legacy: `illumination_edge/annotate_pairs.py` and `annotate_pairs_v5.py` (frozen, `frozen/SCORER_v4.json`). The 46 group-A images' i/m/b pairs were made with these and converted by `metrics/migrate_v0.py`.
- `point-annotator/` is a separate tool for point groups saved as CSV; it is not used for pairs.

**Pair types** (`metrics/schema/pairs.schema.json:181-188`; definitions `metrics/DESIGN.md:47-53`)

| code | crosses | material | illumination | must stay flat |
|---|---|---|---|---|
| i | one illumination edge | same | different | R |
| m | one material edge | different | same | L |
| b | one edge that is both | different | different | neither |
| s | no edge | same | same | R |
| d | anything (distant) | labelled | labelled | R if same material; L if same illumination |

- Lit–lit, dark–dark and same-material are attributes, not type codes:
  - s has `lighting ∈ {lit, shadow}` (lit–lit vs dark–dark) and `pool ∈ {random, targeted}`.
  - d has `material` and `illumination`, each ∈ {same, different, unsure}. "Same-material" = d with material = same.
  - i has `lit_end ∈ {A, B}`.
  - Source: `pairs.schema.json:221-256, 278-413`.
- Pair counts (all on the 46 group-A images, annotator `yueren`): i 2312, m 2309, s (random) 575, d 401, b 390, targeted s 0.
  - The draw54 files currently have no pairs.

**Placement rules** (`metrics/DESIGN.md:63-71`; `metrics/docs/ANNOTATION_GUIDE.md:180-249`)
- Near pairs (i/m/b) cross exactly one boundary; s pairs cross none. Patches must not touch the crossed boundary.
- m and s pairs must not cross a depth step or fold.
- Avoid fine patterns, specular highlights, and saturated or near-black patches.
- i: one end fully lit, the other fully in shadow, off the penumbra.
- Lengths:
  - `near_max_px: 80`, `distant_min_px: 150` (`metrics/config.yaml:82-86`).
  - These are tool warnings plus a `length_out_of_range` flag only; pairs of 80–150 px are scored as near (`DESIGN.md:220-222`; `metrics/annotate/lib.js:79-82`).
- Random s:
  - Seed point uniform over valid pixels, from `random.Random(f"{seed_base}:{stem}:{idx}")` with `seed_base "20261118"` (`metrics/annotate/server.py:272-280`).
  - The annotator accepts it, nudges it ≤ 10 px, or rejects it with a reason; the partner goes 20–80 px away (`metrics/config.yaml:214-216`).
- d: ≥ 150 px; at least half should be same material in different light (`ANNOTATION_GUIDE.md:245-249`).
- Patches: square (2r+1)², `default_r 4`, `min_valid_frac 0.70` (`metrics/config.yaml:41-43`).
- Per-image targets: i 33, m 33, b 3, random s 12–15, d 12–15. The i/m/b numbers are the medians over the 25 dev images (`metrics/config.yaml:219-229`).
- ⚠ Guide inconsistencies:
  - `ANNOTATION_GUIDE.md` §4a says "about 37 / 37 / 5", against the table's 33 / 33 / 3.
  - The old guides (`illumination_edge/ANNOTATION_GUIDE.md:71, 89-92`: "A is lit", "within ~30 px") differ from the current rules. The migrated pairs followed those old rules.

**File format**
- One JSON file per image, `metrics/annotations/<stem>.json`, schema 1.2 (`pairs.schema.json:23-25`; `metrics/config.yaml:6`).
- Top level: `schema_version`, `image`, `set`, `split`, `seen_in_training`, `assigned_to`, `image_pixel_sha256`, `width`, `height`, `pairs`, `s_seed_log`, `legacy`.
- Pair fields: `id`, `image`, `type`, `A`/`B` `{x, y, r}`, `confidence` (sure/unsure), `used_in_loss`, `overlay_seen`, `annotator`, `created`, `note`, `schema_version`, plus the type-specific fields above.
- Coordinates: x = column, y = row, 0-based, in the stored full-resolution TIFF frame (`pairs.schema.json:5`).
- Example (`metrics/annotations/acharya_mrudula_039.json:4332`):
  `{"id":"t=1795058283091","type":"s","A":{"x":211,"y":457,"r":2},"B":{"x":241,"y":455,"r":2},"confidence":"sure","used_in_loss":false,"lighting":"lit","pool":"random",...}`

---

## 10. Metrics (`metrics/`; spec `SPEC_v1.md`, amended by the deltas in `DESIGN.md:197-436`, which win on conflict per `DESIGN.md:3-4`)

**R and L**
- R = reflectance and L = illumination/shading, in log space: ℓL = ℓI − ℓR (`SPEC_v1.md:15, 26, 208`).
- Implemented as P(ℓL) = P(ℓI) − P(ℓR) (`metrics/core/pair_metrics.py:74-76`).
- "R metrics" and "L metrics" name which factor wrongly absorbed a change (`SPEC_v1.md:15`).

**Primitives**
- Channel norm ‖v‖ = √(mean_c v_c²) (`metrics/core/profiles.py:99-100`, `channel_norm`).
- Patch value P = per-channel median over the valid pixels of the square patch; invalid if valid fraction < 0.70 (`metrics/core/patches.py:36-52`, `patch_stats`).
- Endpoint difference ΔℓX = P_B(ℓX) − P_A(ℓX).
- Path profile p_X(t): samples ≤ 1 px apart along A→B, band ±1 px with the per-channel median across the band, Gaussian smoothing σ_t 1.5 px (3 px if textured) (`profiles.py:120-161`; `metrics/config.yaml:74-79`).
- Excursion H_X = max_t of the distance from p_X(t) to the segment [P_A, P_B] (`profiles.py:164-174`, `excursion`).
- Split fraction α = (ΔℓL·ΔℓI)/(ΔℓI·ΔℓI) (`pair_metrics.py:79`). Undefined if ‖ΔℓI‖ < 2τ.

**Quantities per pair kind** (`pair_metrics.py:28-51, 90-93`, `kind_of`)

| kind | E (endpoint error) | H (profile excursion) |
|---|---|---|
| i | ‖ΔℓR‖ | H_R |
| m | ‖ΔℓL‖ | H_L |
| s_random / s_targeted | ‖ΔℓR‖ | H_R |
| d_R (d, material same) | ‖ΔℓR‖ | — |
| d_L (d, illum same, material different) | ‖ΔℓL‖ | — |
| b | none; `both_step` = ‖ΔℓR‖ > τ and ‖ΔℓL‖ > τ | — |

**Thresholded metrics** (`pair_metrics.py:145-180`, `judge`)
- τ = 0.10; sweep [0.05, 0.10, 0.20] (`metrics/config.yaml:48-50`).
- Plain pass: E ≤ τ and H ≤ τ.
- Widened pass (headline, `out["pass"] = pass_wide`):
  - For R-flat kinds (i, s, d_R): E ≤ max(τ, 2.5·se_tex) and H_R ≤ max(τ, H_I).
  - m and d_L keep plain τ.
  - se_tex is the MAD-based SE of ℓI over both patches (`patches.py:65-67`, `combined_se`; `k_tex 2.5`, `metrics/config.yaml:65`).
- Failing i/m pairs are binned on α (i) or 1−α (m): reversed / full_leak (< 0.2) / partial / overshoot (`_bin`, :120-130).
- Exclusions: `low_snr` (sensor-noise SE > τ/3), `invalid`, `unsure`, `low_contrast` (i/m with ‖ΔℓI‖ ≤ τ). Non-headline kinds: b, targeted s, d_L, d_unscored.
- ⚠ k_tex: `DESIGN.md:261` (Checkpoint 1) says 2; Checkpoint 2 and `metrics/config.yaml:65` say 2.5.
- ⚠ The SPEC §4 plain rule differs from the code's widened headline.

**Continuous metrics**
- leaked_frac = E/‖ΔℓI‖ for i and m (`pair_metrics.py:111`).
- Mean and median of E and H per kind, plus mean leaked_frac (`metrics/core/aggregate.py:127-139`, `companions`).

**Per-type weighting and headline** (`aggregate.py:28-43`, `kind_rate` / `headline`)
- ER_kind = fraction of eligible pairs that fail, micro-averaged over pairs across images.
- Split = (ER_i + ER_m)/2, so i and m are weighted equally.
- Leak = ER_s_random.
- Long-range = ER_d_R.
- Optional composite = mean of the three; never reported alone.
- No other per-type weights [not found].
- Note: `illumination_edge/HELDOUT_PROTOCOL.md:143` defines an older evaluation importance weight (|s(4)| and s(4)², `illumination_edge/importance.py`). It belongs to the earlier detector benchmark, not to `metrics/`.

**Aggregation and uncertainty**
- Per split, never pooled: `report_splits: [train, val]`; test only with `--test` (`metrics/config.yaml:138-139`; `metrics/run_metrics.py:166, 175`).
- `used_in_loss` pairs are reported in separate "supervised fit" blocks.
- CI: cluster bootstrap over images, `bootstrap_n 2000`, seed 20261118, percentile 2.5/97.5 (`aggregate.py:87-114`; `metrics/config.yaml:149-150`).

**Dense diagnostics** (`metrics/core/dense.py:21-94`; never headline)
- D1 = mean ‖∇ℓL‖ where w ≥ 0.9.
- D2 = Σ‖∇ℓR‖/Σ‖∇ℓI‖ on illumination-edge pixels.
- D3 = Σ‖∇ℓL‖/Σ‖∇ℓI‖ on material-edge pixels off geometric edges and > 2 px from illumination pixels.
- D4, A1, A2 return "n/a: no region source".

**Baselines** (`metrics/core/baselines.py:244-260`)
- all_R: ℓR = ℓI.
- all_L: ℓR = 0.
- blur_L: ℓR = ℓI − G_8 * ℓI.

---

## 11. Losses

**Implementation**
- No loss code exists [not found]. "No training repo exists yet" / "No network exists" (`metrics/DESIGN.md:201, 208`).

**Smoothness loss (design notes only)**
- Σ w_x |∂_x I|^p + Σ w_y |∂_y I|^p (`GD/docs/smoothness_weight.md:236`; `GD/README.md:117`; `GD/docs/geometric_edges.md:61`).
- Value of p: [not found].
- Example form with p = 2, mean-reduced: `(w_x * (I[:,1:]-I[:,:-1])**2).mean() + (w_y * (I[1:]-I[:-1])**2).mean()` (`GD/docs/pipeline_tri_veto4.md:427-428`).
- Rule: "Multiply the neighbour differences by the weight; never divide by it" (`smoothness_weight.md:246`).

**Material anchor loss**
- Formula: [not found].
- Indirect references only:
  - "q-percentile anchor check" (`SPEC_v1.md:18`);
  - "q ∈ {0.90, 0.95}, matching the material loss" (`SPEC_v1.md:163`);
  - A2 "checks the material loss's own assumption" (`SPEC_v1.md:152`);
  - `anchor_q: [0.90, 0.95]` (`metrics/config.yaml:125`).
- The diagnostics A1/A2 (`SPEC_v1.md:160-161`) imply comparing b(P_lit(ℓR)) with the q-percentile of b(ℓR) over the lit patch's material region (b = channel mean). They are not implemented (`dense.py:91-93`).
- Pair-annotation loss: planned only (`SPEC_v1.md:78`; `DESIGN.md:381`); formula [not found].
