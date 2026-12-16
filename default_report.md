# Audit: the default illumination detector (H29 + H35-SB on step − material)

> This audit changed no code. The only thing run was a read-only script on image 084, to get the value ranges for [section 4](#4-continuous-edge-strength-maps-that-could-be-exposed). The script is at `/tmp/claude-1000/s/118423874908/scratchpad/ranges_step.py`.

## Contents

1. [Step detector algorithm](#1-step-detector-algorithm-edgesstep_edgespy)
2. [Hard operations on the step path](#2-hard-operations-on-the-step-path-tiff--raw)
3. [Material detector and add-on rules](#3a-material-detector-log_chromaticitymaterial_edgespy-as-called-by-h29)
   - [3a. Material detector](#3a-material-detector-log_chromaticitymaterial_edgespy-as-called-by-h29)
   - [3b. H29 rule](#3b-h29-rule-illumination_edgecandidates_v2py60-79)
   - [3c. H35-SB rule](#3c-h35-sb-rule-glossy_h35sbpy57-82--walkthrough_h35py)
   - [3d. Set difference](#3d-set-difference)
4. [Continuous edge-strength maps that could be exposed](#4-continuous-edge-strength-maps-that-could-be-exposed)

---

## What "default" means here

`export_weights.ALIASES["default"] = "h29_h35sb"` (`illumination_edge/export_weights.py:60-61`).

The default output is `glossy_h35sb.run_image` → the `h29_h35sb` arm (`glossy_h35sb.py:85-98`), which combines:

- **step**: the raw step mask `raw`, from `edges/step_edges.py`.
- **material**: the H29 material edges.
- **two add-on rules**:
  - **H29**: skip the coarse check where fine strength is high.
  - **H35-SB**: release some material pixels before subtracting.

### Step wrappers in `illumination_edge/`

| File and lines | What it does |
|---|---|
| `candidates.py:159-172` (`step_batch`) | Shells out to `edges.run_canny_batch --detector step` with all defaults. |
| `candidates.py:175-182` (`step_contrast`) | Turns coords back into a bool mask plus a dense contrast map. |
| `candidates.py:268-269` | Saves that mask as `step_raw/<stem>.npz["illum"]`. |

The frozen runner only loads that bool mask (`glossy_h35sb.py:116`; `export_weights.py:77`). `loss/unified_weight.py:105-113` (`ensure_raw`) drives the same path.

---

## 1. Step detector algorithm (`edges/step_edges.py`)

- **Input and colour space**: the TIFF is read with `tifffile` in stored RGB order (`canny_edges.py:121-153`). It becomes one plane of linear Rec.709 luma (`canny_edges.py:195`).
- **Domain**: log, `L = log(max(Y,0) + 1e-3·p99(Y))` (`:206-212`). There is no chroma and no ISD anywhere in this detector.
- **Per scale**: for each σ ∈ {2, 4, 8, 16}, skimage Canny runs on `L`. It uses a mask-normalised Gaussian, Sobel, bilinear NMS and hysteresis, with absolute thresholds `k·ln 1.25` and `k·ln 1.5`, where `k = 8/(σ√2π)`. That makes the thresholds log-ratio thresholds that are the same at every scale (`step_edges.py:142-144`).
- **Step test**: each Canny pixel is kept if `|S_a(p + d·n) − S_a(p − d·n)| ≥ ln 1.4`. Here `a = max(σ, 4)`, `d = 3a`, and `S_a` is the Gaussian-smoothed `L` at scale `a`, sampled bilinearly (`:150-156`).
- **Fine-to-coarse merge**: a pixel from a coarser σ is kept only if it is more than σ px from every pixel already kept (`:201-203`).

---

## 2. Hard operations on the step path (TIFF → raw)

| # | Operation | Value | How it was chosen | Where |
|---|---|---|---|---|
| S1 | Validity mask | any channel ≥ 0.98·65535 (≈ 64224) is invalid | detector default | `canny_edges.py:165`, `:176` |
| S2 | p99 for eps, then log | eps = 1e-3·p99 over valid pixels | default | `canny_edges.py:204-212` |
| S3 | Mask erosion inside Canny | 3×3, `border_value=0`: no edges within 1 px of an invalid pixel or the image border | skimage internal | `skimage/feature/_canny.py:79-80` (v0.26.0) |
| S4 | NMS, with the low threshold applied inside it | low = k·ln 1.25 | prototype default | `step_edges.py:143-144`; `_canny.py:242-244` |
| S5 | Hysteresis, 8-connected | high = k·ln 1.5 | prototype default | `_canny.py:250-260` |
| S6 | Step-test threshold | ≥ ln 1.4 ≈ 0.336 | prototype default | `step_edges.py:156` |
| S7 | Fine-to-coarse exclusion | Euclidean distance > σ to pixels already kept | design | `step_edges.py:201-203` |
| S8 | Sparse coords → bool mask | — | — | `candidates.py:180-182` |

**How the step values were chosen.** They are the prototype's defaults (`prototype_ref/stepdet.py:6`). They were set on 26 `edges/eval` prototype boundaries, and none was tuned on this project (`frozen/step_minus_material/README.md:8-9`).

**k is slightly off at σ = 2.** `k` is the asymptotic Sobel peak, which is 7.2% too high at σ = 2. The effective ratios there are about 1.27 and 1.545 rather than 1.25 and 1.5 (`edges/README.md:224-227`).

**Not used in the default:** quantile thresholds, morphology, pruning by length or connected component, and persistence (`persistence=False`).

---

## 3a. Material detector (`log_chromaticity/material_edges.py`, as called by H29)

**What it computes.** Pixels are converted to log RGB and mean-centred. Two half-disks per orientation, with a guard band, give noise-weighted mean differences. That difference is split into a part along the ISD and a part in the plane orthogonal to it. This gives the boundary strength `D = hypot(D_mu, D_tex)`, maximised over 8 orientations (`:107-154`). It is the only stage that uses the ISD (`:127-128`, `:141-142`).

| # | Operation | Value | Where |
|---|---|---|---|
| M1 | Noise fit | mask 5 < μ < 65000; 30 geometric bins; only bins with > 2000 px; 5th percentile of local variance; NNLS (non-negative); r² floored at 1.0 | `:54-64` |
| M2 | Validity | 0 < I < 65000 in every channel; log clamped at I ≥ 1 | `:116-117` |
| M3 | Clamps | the in-plane gap, `T_L`/`T_R` and `(dperp − α\|dpar\|)` are each clamped at 0 | `:142`, `:144-146` |
| M4 | Argmax over 8 orientations | — | `:150-151` |
| M5 | Strength zeroed at invalid pixels | — | `:153` |
| M6 | Coarse pass: half-resolution `INTER_AREA` resize, then upsample | — | `:184-190` |
| M7 | Coarse NMS + hysteresis, 8-connected, strict `>` | lo 2 / hi 4 | `thin_edges` `:162-167`, called at `:192` |
| M8 | Coarse minimum length | ≥ 10 px | `:168-169` |
| M9 | Support mask: dilation of the coarse edges | 7×7 box | `candidates_v2.py:66` (the detector's own at `:193`) |

The material defaults (α 0.06, floor 0.03, lo 2, hi 4, min_len 10, snap 3) were not tuned on this project (`frozen/step_minus_material/README.md:8`).

The detector's own fine pass (`:194-197`) yields `mat0`. That mask is used only by the `sm` arm, never by the default.

---

## 3b. H29 rule (`illumination_edge/candidates_v2.py:60-79`)

| # | Operation | Value | Where |
|---|---|---|---|
| H1 | Fine NMS (recomputed here), strict `>` | > 2.0 (= lo) | `:70-73` |
| H2 | float16 rounding of fine strength | kept to reproduce the Step-3 cache bit for bit | `:74` |
| H3 | Coarse-check skip | support OR fine strength ≥ 8.0 (= 2·hi) | `:75` |
| H4 | 8-connected components, keep pieces ≥ 10 px | — | `:76-79` |

There is no fine hysteresis: the fine pass is effectively 2/2. The 8.0 cut was set as 2·hi, and H29 was adopted on dev v2 evidence (`DECISIONS.md:1830`, `:1858`).

---

## 3c. H35-SB rule (`glossy_h35sb.py:57-82` + `walkthrough_h35.py`)

| # | Operation | Value | Where |
|---|---|---|---|
| R1 | Candidate pixels | material pixels within distance ≤ 2.0 of a raw step pixel | `glossy_h35sb.py:78` |
| R2 | Statistics at the strongest orientation only | argmax over 8 orientations; valid 0 < I < 65000 | `major_edges.py:174`, `:208-215` |
| R3 | Clamp of the linear side means A, B | ≥ 1e-3 | `walkthrough_h35.py:76` |
| R4 | Geom regions | geom w ≥ 0.5; 4-connected components; area ≥ 0.005·HW; other pixels take the nearest kept label | `make_benchmark.py:218-226` |
| R5 | Lit-side choice | mean log A ≥ mean log B | `walkthrough_h35.py:108` |
| R6 | Greedy chroma clusters (hard membership) | radius 0.05 | `walkthrough_h35.py:112-126` |
| R7 | Bound on S | 5th percentile of 0.95·min(A,B) in the smallest channel | `glossy_h35sb.py:62` |
| R8 | Validity of each S value | S < 0.95·min(A,B) in every channel, otherwise D = ∞ | `walkthrough_h35.py:89`, `:96` |
| R9 | Grid argmin of the clipped mean | 40 values; clip 8 | `glossy_h35sb.py:63-66` |
| R10 | Release test | S > 0 AND D(S) < 2.0 AND cosine ≥ 0.5 | `glossy_h35sb.py:68-70` |
| R11 | Minimum piece length after release, 8-connected | ≥ 10 px | `walkthrough_h35.py:209-213` |

**How the H35-SB values were chosen.** `tau` 2.0 is the detector's lo. `COS`, `CHROMA_R`, `NS` and `CLIP` were fixed in the H35 design (`walkthrough_h35.py:62`). Only the bound variant (SB versus RP) was selected, by a pre-declared rule on the glossy dev subset, with no tuning (`DECISIONS.md:2755-2783`). DECISIONS flags that this selection rests on 2 images.

**On R11.** H29 pieces are already ≥ 10 px, so in practice R11 only drops fragments created by the release.

---

## 3d. Set difference

- `illum = raw & ~(dist_to(m1) <= 2.0)` (`glossy_h35sb.py:96`).
- `dist_to` is `cv2.distanceTransform`, `DIST_L2`, `DIST_MASK_PRECISE`. If the material mask is empty it returns `inf`, so nothing is removed (`common.py:170-174`).
- The 2-px radius is a frozen definition, never tuned (`params.json` `remove_px`).
- After the difference, `w_illum` (`candidates_v2.py:51-57`) and `w_union` (`export_weights.py:90-91`) are smooth functions of the hard `illum` mask. They add no new thresholds except the cutoff at `d ≤ r0 + 3σ` and the clip to `[0.05, 1]`.

---

## 4. Continuous edge-strength maps that could be exposed

Ranges below are from `taiwei_cui_084`.

### Step detector maps

**Sobel magnitude of the smoothed log luma, per σ (`mag`)**

- **Where:** `canny_edges.py:231`, returned to `step_edges.py:145`.
- **Range / units:** log-luma gradient. Raw values shrink with σ (σ=2: median 0.12, max 4.1; σ=16: median 0.05, max 0.49). `mag/k` is in log-ratio units and comparable across σ: median 0.07–0.24, p99 1.4–1.8, max ≈ 2.6. Thresholds in these units: 0.223 / 0.405.
- **Currently:** a local in `_accept`; only sampled at kept pixels (`:158`). skimage computes the same array internally (`_canny.py:229-233`).

**Two-sided step contrast `dc`**

- **Where:** `step_edges.py:153-155`.
- **Range / units:** log units ≥ 0; ≥ 0.336 where kept.
- **Currently:** computed only at Canny pixels. Saved sparse as `step_contrast`, made dense with zero elsewhere in `candidates.py:177-181`. A dense version would mean evaluating it at every pixel along the per-pixel Sobel normal.

### Material detector maps

**Fine D (`strength` / `fine_strength`)**

- **Where:** `material_edges.py:149-154`, `:200`; recomputed as `S` at `candidates_v2.py:64`, `:67`.
- **Range / units:** dimensionless (normalised by noise and texture), 0 at invalid pixels; valid median 2.3, p99 22, max 112; on edges median 8.4. Thresholds 2 / 4 / 8.
- **Currently:** in memory; not saved by the frozen runner (only the material bool).

**`dmu` (in-plane gap) and `dpar` (along-ISD gap) at the best orientation**

- **Where:** `material_edges.py:152-154`.
- **Range / units:** log units ≥ 0.
- **Currently:** returned by `boundary_strength`, unused downstream.

**Coarse D, upsampled (`coarse_strength`)**

- **Where:** `material_edges.py:189`, `:200`.
- **Range / units:** median 1.6, p99 14, max 37.
- **Currently:** in memory.

**Support-gated D (`strength`)**

- **Where:** `material_edges.py:198`.
- **Range / units:** fine D inside the 7×7 support, 0 elsewhere (partly hard).
- **Currently:** written as `_mstrength.tiff` by the material CLI only.

### H35-SB and distance maps

**H35-SB `D(S*)` and direction cosine**

- **Where:** `glossy_h35sb.py:65-67`, `:70`; `walkthrough_h35.py:86-96`, `:200-203`.
- **Range / units:** D ≥ 0 (∞ where S is invalid); cosine in [−1, 1].
- **Currently:** sparse, at candidate pixels only, so not a dense map.

**Distance to the released material**

- **Where:** `common.py:174`.
- **Range / units:** px, [0, ∞).
- **Currently:** continuous in position, but built from a binary mask.

### Takeaway

The two real dense strength fields are the per-σ step `mag/k` and the material fine D. Step contrast is the closest thing to the actual "is this an illumination step" score, but today it exists only at pixels that already passed Canny and the step test. Both H35-SB quantities are per-candidate and sparse.

---

*Baked for 4m 21s · done 11:38 AM*

**Recap:** the read-only audit of the default illumination detector (step, material, H29, H35-SB and the set difference) is finished. Next step is to decide which continuous map to expose: the step detector's per-scale gradient magnitude (`mag/k`) or the material detector's fine strength D.
