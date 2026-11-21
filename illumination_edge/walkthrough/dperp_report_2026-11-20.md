# d⊥ cue for the material detector (Maxwell, 2026-11-20)

Study 1 rule track, reopened by owner decision (DECISIONS.md, 2026-11-20). Definitions fixed at commit `6712b80`
(`dperp/defs.py`). The data are the 46 annotated images with their current frozen labels.

**Blinding:** the owner's precision review is in progress, so this report gives aggregates only. Per-pair values are
only in `outputs/dperp/pairs.csv`.

## Phase 0: audit and setup

### 0.1 What the current material detector thresholds

The detector is `log_chromaticity/material_edges.py`, the base of H29 and H35-SB.

**Statistic** (`boundary_strength`, lines 141–149), for each pixel and each of 8 orientations:
- Two half-disks give noise-weighted log-RGB means m_L and m_R, and dm = m_L − m_R.
  - Fine pass: radius 4, guard 1.5.
  - Coarse pass: half resolution, radius 6, guard 1.0.
- dpar = û·dm (line 141).
- **dmu = √(|dm|² − dpar²)** (line 142). This is exactly an ISD-plane distance, d⊥, of the half-disk means.
- gap = max(0, dmu − α|dpar|) with α = 0.06 (line 146). This is a shadow-leak allowance.
- **D_mu = gap / √(0.03² + (T_L + T_R)/4)** (line 147). T_s is the in-plane texture variance minus the expected noise.
- D_tex = ½|ln((T_L/2 + 0.03²)/(T_R/2 + 0.03²))| (line 148).
- **D = hypot(D_mu, D_tex)**, taking the maximum over orientations (line 149).

**Thresholds:**
- **step − material** (`detect`, lines 174–201): fine D after non-maximum suppression > lo = 2, inside a 7×7-dilated
  support of the coarse edges (coarse D hysteresis lo 2 / hi 4, min_len 10); pieces < 10 px are dropped.
- **H29** (`candidates_v2.material_h29`, lines 60–79): the same, except the coarse support is skipped where fine
  D ≥ 8.
- **H35-SB** (`glossy_h35sb.py`) then releases material pixels whose surface-neutral D(S) < 2.

**Classification of the statistic.**
- It is none of a pure angle to the ISD, a neutral-axis-projected log-chromaticity distance, or a raw ISD-plane
  distance.
- It is an **ISD-plane distance with a shadow-leak allowance, divided by a texture-plus-floor scale**, combined with a
  texture-contrast term.
- On untextured surfaces (T ≈ 0), D ≥ 2 reduces to **d⊥ − 0.06|d∥| ≥ 0.06** in log-RGB units. So the detector already
  applies an absolute d⊥ threshold there, of 0.06 plus a term proportional to |d∥|.

**How the ISD enters:**
- The ISD is a **per-pixel map**: the ViT map `<stem>_isd.tiff`, normalised per pixel. The task text says "per-image
  ISD unit vector", but there is no per-image vector anywhere in the pipeline.
- û for the d⊥ cue therefore samples the same map at the located edge point (DECISIONS.md, 2026-11-20).

**d⊥ is already computed explicitly** in two places:
- Inside the detector, as `dmu` (half-disk means). The detector returns its best-orientation value as `dmu`.
- In the annotation export, as QC field `dperp`: the patch-median log-RGB difference against the midpoint ISD
  (`annotate_pairs.py:209`). It is used only for the lightness-like grouping angle.

The new S_A differs from the detector's statistic in four ways:
- Δ is the σ-4 step at te ± 8 px, not half-disk means.
- There is no α|d∥| allowance.
- There is no texture normalisation.
- There is no D_tex term.

### 0.2 Noise model and ε_img

**A per-image noise model exists.** Read + shot per channel, var I_c = g_c I_c + r2_c, fitted from flat-patch local
variance floors. There are two fits on the same floor points:
- `material_edges.estimate_noise` (NNLS), used inside the detector;
- `common.estimate_noise_robust` (log-space, one-sided trimming), used by the pair-level code (s(4) standard
  errors, σ_dark).

σ_log uses the robust fit, propagated to scale 4 exactly as `importance.pair_s`'s standard error (definition in
DECISIONS.md). Per-image fit parameters are in `outputs/dperp/noise_params.json`.

**σ_log at scale 4 is tiny relative to d⊥.**
- Pooled over all pairs: σ_log 5th / 50th / 95th / 99th percentiles are 0.0002 / 0.0012 / 0.0039 / 0.0056.
- d⊥ 5th / 50th / 95th percentiles are 0.014 / 0.099 / 0.76.
- Only 0.5% of pairs have d⊥ < 3σ_log.
- Per image, the median d⊥/σ_log runs from 24 to 2,332.

Consequences:
- **S_B is essentially d⊥ rescaled per image and per intensity.** Sensor noise is not what separates shadows from
  materials at scale 4.
- **[flag]** The white-noise propagation underestimates the scale-4 noise, because noise is spatially correlated
  (Study 1 Phase 0: 5×5 / 3×3 variance ratio 1.25–1.48). Correcting it would change σ_log by a per-image factor of
  order 1, which cannot close a gap of 24–2,000×.
- The practical d⊥ floor will come from ISD error and texture. Phase 1 measures it on flat-patch / same-material
  pairs.

**ε_img (Study 1d σ_ISD).**
- The 25-image run reproduces `outputs/study1d/best.json` exactly.
- Pooled over the 46 it is **3.32°**, against 2.97° over the 25. The pooled value is used for **8 images** with fewer
  than 3 calibration contours (marked "pooled" in the table).
- Range 0.84°–8.87°. Glossy images reach the highest values (taiwei_cui_097 8.87°, visaria_keval_069 8.42°).

| set | image | calibration contours | ε_img (°) | source | median σ_log | median d⊥ (all pairs) |
|---|---|---|---|---|---|---|
| dev | taiwei_cui_070 | 1 | 3.32 | pooled | 0.0023 | 0.078 |
| dev | taiwei_cui_075 | 5 | 7.01 | image | 0.0022 | 0.260 |
| dev | taiwei_cui_076 | 21 | 2.74 | image | 0.0010 | 0.067 |
| dev | taiwei_cui_079 | 4 | 1.55 | image | 0.0025 | 0.101 |
| dev | taiwei_cui_080 | 7 | 3.70 | image | 0.0021 | 0.220 |
| dev | taiwei_cui_082 | 6 | 5.51 | image | 0.0016 | 0.040 |
| dev | taiwei_cui_083 | 33 | 2.45 | image | 0.0020 | 0.100 |
| dev | taiwei_cui_084 | 14 | 6.36 | image | 0.0018 | 0.509 |
| dev | taiwei_cui_088 | 1 | 3.32 | pooled | 0.0024 | 0.093 |
| dev | taiwei_cui_090 | 18 | 5.36 | image | 0.0016 | 0.110 |
| glossy | acharya_mrudula_072 | 6 | 3.21 | image | 0.0005 | 0.093 |
| glossy | acharya_mrudula_113 | 7 | 1.36 | image | 0.0009 | 0.069 |
| glossy | adke_neel_037 | 2 | 3.32 | pooled | 0.0007 | 1.836 |
| glossy | baskar_akilan_005 | 4 | 1.67 | image | 0.0005 | 0.347 |
| glossy | baskar_akilan_013 | 9 | 2.68 | image | 0.0005 | 0.089 |
| glossy | baskar_akilan_030 | 4 | 1.61 | image | 0.0013 | 0.329 |
| glossy | gade_surabhi_013 | 10 | 4.82 | image | 0.0019 | 0.079 |
| glossy | taiwei_cui_097 | 5 | 8.87 | image | 0.0027 | 0.079 |
| glossy | taiwei_cui_100 | 6 | 2.93 | image | 0.0027 | 0.166 |
| glossy | taiwei_cui_105 | 11 | 6.92 | image | 0.0019 | 0.059 |
| glossy | visaria_keval_025 | 12 | 5.12 | image | 0.0033 | 0.194 |
| glossy | visaria_keval_036 | 10 | 5.01 | image | 0.0020 | 0.104 |
| glossy_confirm | acharya_mrudula_048 | 1 | 3.32 | pooled | 0.0002 | 0.119 |
| glossy_confirm | acharya_mrudula_076 | 10 | 4.45 | image | 0.0004 | 0.129 |
| glossy_confirm | adke_neel_006 | 10 | 5.01 | image | 0.0010 | 0.080 |
| glossy_confirm | adke_neel_007 | 4 | 2.32 | image | 0.0009 | 0.068 |
| glossy_confirm | amir_adnan_044 | 1 | 3.32 | pooled | 0.0011 | 0.105 |
| glossy_confirm | taiwei_cui_089 | 3 | 1.76 | image | 0.0014 | 0.171 |
| glossy_confirm | visaria_keval_042 | 13 | 3.23 | image | 0.0009 | 0.059 |
| glossy_confirm | visaria_keval_069 | 12 | 8.42 | image | 0.0009 | 0.169 |
| glossy_confirm | visaria_keval_094 | 9 | 4.51 | image | 0.0037 | 0.093 |
| heldout | acharya_mrudula_039 | 9 | 1.42 | image | 0.0004 | 0.114 |
| heldout | acharya_mrudula_079 | 2 | 3.32 | pooled | 0.0012 | 0.063 |
| heldout | acharya_mrudula_101 | 6 | 2.13 | image | 0.0005 | 0.049 |
| heldout | acharya_mrudula_103 | 5 | 1.05 | image | 0.0006 | 0.069 |
| heldout | acharya_mrudula_112 | 1 | 3.32 | pooled | 0.0002 | 0.043 |
| heldout | amir_adnan_023 | 8 | 0.95 | image | 0.0016 | 0.091 |
| heldout | amir_adnan_096 | 2 | 3.32 | pooled | 0.0016 | 0.126 |
| heldout | baskar_akilan_047 | 13 | 2.31 | image | 0.0006 | 0.064 |
| heldout | baskar_akilan_068 | 10 | 2.38 | image | 0.0006 | 0.047 |
| heldout | baskar_akilan_076 | 4 | 1.90 | image | 0.0007 | 0.074 |
| heldout | baskar_akilan_099 | 6 | 2.50 | image | 0.0017 | 0.117 |
| heldout | gade_surabhi_003 | 12 | 3.18 | image | 0.0008 | 0.159 |
| heldout | gade_surabhi_046 | 20 | 4.05 | image | 0.0008 | 0.056 |
| heldout | visaria_keval_017 | 19 | 0.84 | image | 0.0017 | 0.122 |
| heldout | visaria_keval_076 | 16 | 5.36 | image | 0.0023 | 0.113 |

### 0.3 Parity: the working default (frozen/h29_h35sb) on the 46

The frozen runner's own code (`glossy_h35sb.run_image`, after `check_frozen`) was run on each image's frozen inputs.
Output is in `outputs/dperp/default/`.

| check | result |
|---|---|
| step − material base equals the frozen detector (illum, material) | 46 / 46 images |
| h29_h35sb masks equal the stored masks (dev + the 15: `dev25_h35sb`; glossy confirmation: `glossy_confirm_run`) | 34 / 34 images |
| per-pair cells equal the stored cells (`dev25_h35sb`, `glossy_h35var`) | 3,397 compared, 0 mismatches |
| centre hits equal the stored ones (`dev25_h35sb`) | 1,969 compared, 0 mismatches |

The glossy confirmation 9 have no stored per-pair cells, but their masks are equal, so their cells are identical by
construction.

**Recall and confusion of the working default.** Each cell is |s(4)|-weighted / unweighted, over all pairs with
frozen labels.
- Weight form = pass/fail: an edge-zone pixel with w_illum < 0.5. For m pairs it counts only when the nearest
  detection is on a contour ≥ 16 px.
- Continuous form = mean edge-zone relaxation.
- Centre form = a detection within 1 px of the segment.

| scope | images | i / b / m (m lightness / chromatic) | recall, weight form | conf_long, weight form | recall, centre | confusion, centre | relax i+b, continuous | relax m long, continuous |
|---|---|---|---|---|---|---|---|---|
| dev | 10 | 426 / 28 / 417 (163 / 250) | 0.951 / 0.934 | 0.253 / 0.230 | 0.931 / 0.905 | 0.459 / 0.398 | 0.886 / 0.861 | 0.178 / 0.166 |
| the 15 | 15 | 500 / 97 / 501 (319 / 182) | 0.961 / 0.940 | 0.568 / 0.375 | 0.947 / 0.920 | 0.718 / 0.537 | 0.896 / 0.870 | 0.495 / 0.314 |
| glossy dev 12 | 12 | 671 / 168 / 589 (315 / 274) | 0.941 / 0.908 | 0.289 / 0.231 | 0.933 / 0.905 | 0.431 / 0.353 | 0.872 / 0.834 | 0.251 / 0.198 |
| glossy confirm 9 | 9 | 715 / 96 / 803 (394 / 409) | 0.883 / 0.879 | 0.364 / 0.245 | 0.890 / 0.878 | 0.579 / 0.457 | 0.812 / 0.800 | 0.296 / 0.192 |
| non-glossy 25 | 25 | 926 / 125 / 918 (482 / 432) | 0.956 / 0.937 | 0.449 / 0.309 | 0.940 / 0.913 | 0.621 / 0.474 | 0.891 / 0.866 | 0.375 / 0.247 |
| glossy 21 | 21 | 1386 / 264 / 1392 (709 / 683) | 0.912 / 0.894 | 0.334 / 0.239 | 0.912 / 0.892 | 0.520 / 0.413 | 0.842 / 0.817 | 0.278 / 0.195 |
| all 46 | 46 | 2312 / 389 / 2310 (1191 / 1115) | 0.929 / 0.911 | 0.383 / 0.267 | 0.923 / 0.900 | 0.563 / 0.437 | 0.861 / 0.836 | 0.319 / 0.215 |

### 0.4 Flags and choices before Phase 1

1. **û is per-pixel.** See 0.1. The chosen definition samples the detector's own map at the edge point.
2. **"The same vector the z / s(4) code computes": these are two different code paths.**
   - s(4) (`importance.pair_s`): σ-4 log luma at te ± 8 px along the A–B segment. Δ follows this path; mean(Δ) =
     s(4) is checked on all 5,011 pairs.
   - z (Study 1b (a)): built on patch-mean log-RGB vectors and a neutral-position cue. It exists only for the 25
     non-glossy images (`outputs/study1b/cues.json`).
   - For Phase 1, I will compute z for the 21 glossy images with `study1b_cues._one`, unchanged, and check it
     reproduces cues.json on the 25.
3. **"The current material statistic" per pair.** I propose the descriptor `fine_D`: the maximum fine-pass D over the
   pair's edge zone (`walkthrough.py:571`). It exists for all 5,011 pairs and is what the detector thresholds at
   lo = 2.
   - It ignores coarse gating, the H29 skip and H35-SB. Those act only in Phase 2.
4. **σ_log and S_B.** Sensor noise is 24–2,300× below d⊥ (see 0.2), so S_B mostly re-weights images and
   intensities. S_C's denominator is dominated by |d∥| sin ε_img wherever |d∥| ≳ 0.05.
5. **The lightness-like stratum is defined by an angle.** It uses the export's ISD angle ≤ 15°, which is a patch-based
   version of θ.
   - Within the lightness-like stratum, θ and d⊥/|d∥| are range-restricted by construction.
   - Any lightness-vs-chromatic contrast for θ is partly circular. I will mark it so in Phase 1.
6. **One image with an outlying d⊥ level:** glossy adke_neel_037. Its median d⊥ over all pairs is 1.84, against
   0.04–0.51 elsewhere, and its ε_img is the pooled value (2 calibration contours). The image's ISD map is the likely
   cause. Phase 1 reports it in the per-image and glossy breakdowns; nothing is dropped.
7. **The glossy confirmation 9 are spent.** They are used here as development data, so the ~54-image fresh set in
   Phase 3 is the only confirmation.
8. **Phase 2 "channel in the material detector".** `../log_chromaticity` and `frozen/` are read-only, so the
   flag-gated channel will be a copy in `dperp/`. Its default-off path must reproduce the frozen masks bit for bit
   (the same parity as 0.3) before any arm is run.
