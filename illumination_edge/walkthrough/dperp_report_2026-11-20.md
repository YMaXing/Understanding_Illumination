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

## Phase 1: pair-level discriminability

### 1.0 Reading (pooled, |s(4)|-weighted primary; 95% image-bootstrap CIs)

- **S_A (Maxwell's absolute d⊥) separates material from shadow worse than the current statistic.**
  - AUC 0.753 vs 0.809: ΔAUC −0.056 [−0.100, −0.013]. pAUC (i/b flag rate ≤ 0.2) Δ −0.139 [−0.223, −0.035].
  - At the matched operating point, it catches −0.043 [−0.096, +0.016] fewer m pairs.
  - Unweighted, the gap is larger: ΔAUC −0.114 [−0.152, −0.080].
  - **The deficit is not an aggregation artefact.** The current statistic measured at the crossing pixel alone (a
    single value, as S_A is) is slightly better than its zone maximum: +0.007 [−0.005, +0.020] weighted; +0.011
    [+0.001, +0.020] unweighted.
- **Removing the shadow allowance does not help at pair level.**
  - D(0.03): ΔAUC +0.003 [−0.020, +0.032] weighted; −0.019 [−0.033, −0.002] unweighted.
  - D(0): −0.024 [−0.060, +0.016] weighted; −0.065 [−0.088, −0.039] unweighted.
  - D_mu(0) without D_tex is indistinguishable from D(0) (texture-contrast term contributes almost nothing here).
  - Raw half-disk d⊥ is close to D(0) in AUC, but worse in pAUC: −0.068 [−0.112, −0.022].
- **θ (the angle variant on the same Δ) is the only statistic at or above the current one.**
  - Weighted: ΔAUC +0.018 [−0.010, +0.047]. Unweighted: +0.029 [−0.000, +0.057].
  - Matched catch: +0.027 [−0.013, +0.078]. None of these excludes 0.
  - S_C (diagnostic) is between S_A and θ, as expected: it tends towards an angle at large |d∥|.
- **z (Study 1b) is the weakest:** ΔAUC −0.066 [−0.145, −0.001] vs the current statistic.
  - Every other statistic has a higher point AUC than z, but only the D(0.06) variants, D(0.03) and θ exclude 0.
  - S_A is level with z: +0.011 [−0.035, +0.065].
- **The ISD choice is immaterial.** With the zone-median ISD, S_A, S_C and θ change by ≤ 0.001 in every metric.
- **adke_neel_037 is immaterial.** Without it, every pooled difference moves by ≤ 0.004.
  - Its ISD lies 7.2° from the pooled ISD (other images: median 2.1°, max 6.0°), and 12.9° from neutral (others
    1.3–11.9°).
  - Working-default recall on it: weight form 0.819, centre 0.834, continuous 0.739.
- **Strata (descriptive).**
  - Lightness-like m vs i+b: every statistic is weak (weighted AUC 0.69–0.76; S_A 0.687, current 0.731, θ 0.756).
  - Chromatic m: current 0.946, θ 0.949, S_A 0.867.
  - The within-stratum θ / S_A / S_C contrasts are partly circular.
- **Recall risk.**
  - At fine-pass level, D(0.06) > 2 already flags 0.43 of i/b pairs. The coarse gate and NMS are what keep pipeline
    recall at 0.93.
  - D(0) > 2 flags 0.82 / 0.86 / 0.93 of i/b pairs across the |d∥| tertiles, against 0.48 / 0.38 / 0.45 for D(0.06).
    So the α = 0 arm in Phase 2 depends almost entirely on the coarse gate to keep recall, and the loss will
    concentrate on strong shadows.
- **d⊥ floor.** On flat segments with no step edge, d⊥ p50 / p90 / p99 = 0.018 / 0.086 / 0.278. S_A's matched
  threshold (0.0886) sits at the flat-surface p90: 9.6% of edge-free segments exceed it.
- **[flag] Placement of Δ on m pairs.**
  - On 43% of m pairs, the s(4) edge te lies more than 2 px from the located material boundary. On these, Δ (fixed
    at te by definition) is measured where the luma step is, not where the material changes.
  - The D statistics use the zone around edge_pos.
  - This may understate S_A on m pairs. A label-free sensitivity variant would take S_A as the maximum of the same
    Δ-based d⊥ over positions along the whole segment. It is not run; owner's call.

### 1.1 Tables

Common pair set: 5011 of 5011 pairs (dropped, by statistic: none). Positives = m pairs (material), negatives = i ∪ b pairs (relaxation). All CIs are 95% image-bootstrap intervals (2000 draws, seed 0); t* is re-solved in every replicate. Weighted = |s(4)| weights.

**Pooled, |s(4)|-weighted (primary)** — 2310 m vs 2701 negatives on 46 images. D(0.06) > 2 flags 0.432 of the negatives and catches 0.841 [0.771, 0.910] of m.

| statistic | AUC | ΔAUC vs D(0.06) | ΔAUC vs z | pAUC (FPR ≤ 0.2) | ΔpAUC vs D(0.06) | t* | m catch at t* | Δcatch vs D(0.06) > 2 |
|---|---|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.809 [0.764, 0.861] | — | +0.066 [+0.001, +0.145] | 0.501 [0.425, 0.595] | — | 1.996 (FPR 0.432) | 0.841 [0.771, 0.910] | +0.000 [+0.000, +0.002] |
| D(0.06) at the crossing pixel | 0.816 [0.764, 0.867] | +0.007 [-0.005, +0.020] | +0.074 [+0.003, +0.154] | 0.522 [0.449, 0.613] | +0.021 [+0.005, +0.040] | 1.075 (FPR 0.432) | 0.855 [0.784, 0.914] | +0.014 [-0.001, +0.028] |
| D(0.03) | 0.812 [0.778, 0.853] | +0.003 [-0.020, +0.032] | +0.070 [+0.017, +0.136] | 0.481 [0.411, 0.576] | -0.020 [-0.042, +0.012] | 3.152 (FPR 0.432) | 0.840 [0.794, 0.892] | -0.001 [-0.037, +0.048] |
| D(0) | 0.785 [0.749, 0.824] | -0.024 [-0.060, +0.016] | +0.042 [-0.010, +0.107] | 0.455 [0.392, 0.536] | -0.046 [-0.088, +0.007] | 4.898 (FPR 0.432) | 0.816 [0.769, 0.862] | -0.025 [-0.077, +0.038] |
| D_mu(0), no D_tex | 0.784 [0.748, 0.823] | -0.024 [-0.061, +0.016] | +0.042 [-0.011, +0.107] | 0.454 [0.392, 0.536] | -0.046 [-0.088, +0.007] | 4.897 (FPR 0.432) | 0.815 [0.768, 0.862] | -0.026 [-0.078, +0.037] |
| raw d⊥ (half-disk dmu) | 0.783 [0.745, 0.826] | -0.025 [-0.058, +0.009] | +0.041 [-0.018, +0.113] | 0.433 [0.366, 0.522] | -0.068 [-0.112, -0.022] | 0.1621 (FPR 0.432) | 0.824 [0.771, 0.875] | -0.017 [-0.064, +0.035] |
| S_A = d⊥ (scale-4 step) | 0.753 [0.702, 0.803] | -0.056 [-0.100, -0.013] | +0.011 [-0.035, +0.065] | 0.362 [0.262, 0.492] | -0.139 [-0.223, -0.035] | 0.08856 (FPR 0.432) | 0.798 [0.744, 0.847] | -0.043 [-0.096, +0.016] |
| S_C (diagnostic) | 0.797 [0.742, 0.855] | -0.011 [-0.057, +0.036] | +0.055 [-0.002, +0.119] | 0.426 [0.329, 0.558] | -0.075 [-0.163, +0.027] | 0.6704 (FPR 0.432) | 0.855 [0.782, 0.919] | +0.014 [-0.055, +0.085] |
| θ | 0.827 [0.780, 0.877] | +0.018 [-0.010, +0.047] | +0.084 [+0.026, +0.157] | 0.515 [0.413, 0.629] | +0.015 [-0.055, +0.076] | 0.03646 (FPR 0.432) | 0.868 [0.813, 0.925] | +0.027 [-0.013, +0.078] |
| z (Study 1b) | 0.743 [0.668, 0.800] | -0.066 [-0.145, -0.001] | — | 0.406 [0.280, 0.534] | -0.095 [-0.218, +0.022] | -0.9771 (FPR 0.432) | 0.765 [0.701, 0.831] | -0.076 [-0.172, +0.020] |
| S_A, zone-median ISD | 0.753 [0.702, 0.803] | -0.056 [-0.101, -0.013] | +0.010 [-0.035, +0.065] | 0.362 [0.262, 0.492] | -0.139 [-0.223, -0.035] | 0.08859 (FPR 0.432) | 0.798 [0.744, 0.848] | -0.044 [-0.096, +0.017] |
| S_C, zone-median ISD | 0.797 [0.742, 0.855] | -0.011 [-0.057, +0.036] | +0.055 [-0.002, +0.119] | 0.426 [0.329, 0.557] | -0.075 [-0.162, +0.027] | 0.6705 (FPR 0.432) | 0.855 [0.782, 0.919] | +0.013 [-0.055, +0.085] |
| θ, zone-median ISD | 0.827 [0.780, 0.877] | +0.018 [-0.010, +0.047] | +0.084 [+0.026, +0.157] | 0.516 [0.413, 0.629] | +0.015 [-0.055, +0.076] | 0.03642 (FPR 0.432) | 0.869 [0.813, 0.925] | +0.028 [-0.012, +0.079] |

**Pooled, unweighted** — 2310 m vs 2701 negatives on 46 images. D(0.06) > 2 flags 0.425 of the negatives and catches 0.839 [0.782, 0.894] of m.

| statistic | AUC | ΔAUC vs D(0.06) | ΔAUC vs z | pAUC (FPR ≤ 0.2) | ΔpAUC vs D(0.06) | t* | m catch at t* | Δcatch vs D(0.06) > 2 |
|---|---|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.812 [0.775, 0.850] | — | +0.120 [+0.061, +0.184] | 0.503 [0.443, 0.573] | — | 1.996 (FPR 0.425) | 0.839 [0.782, 0.894] | +0.000 [+0.000, +0.001] |
| D(0.06) at the crossing pixel | 0.823 [0.786, 0.858] | +0.011 [+0.001, +0.020] | +0.131 [+0.073, +0.193] | 0.527 [0.467, 0.593] | +0.024 [+0.006, +0.042] | 1.121 (FPR 0.425) | 0.855 [0.803, 0.904] | +0.017 [+0.004, +0.031] |
| D(0.03) | 0.793 [0.754, 0.833] | -0.019 [-0.033, -0.002] | +0.101 [+0.043, +0.161] | 0.468 [0.407, 0.540] | -0.035 [-0.049, -0.019] | 3.022 (FPR 0.425) | 0.811 [0.753, 0.867] | -0.028 [-0.049, -0.001] |
| D(0) | 0.748 [0.703, 0.791] | -0.065 [-0.088, -0.039] | +0.055 [-0.009, +0.118] | 0.424 [0.367, 0.492] | -0.079 [-0.106, -0.051] | 4.61 (FPR 0.425) | 0.757 [0.696, 0.815] | -0.082 [-0.113, -0.046] |
| D_mu(0), no D_tex | 0.747 [0.702, 0.791] | -0.065 [-0.088, -0.039] | +0.055 [-0.009, +0.117] | 0.424 [0.367, 0.492] | -0.079 [-0.106, -0.051] | 4.601 (FPR 0.425) | 0.756 [0.695, 0.815] | -0.082 [-0.114, -0.047] |
| raw d⊥ (half-disk dmu) | 0.748 [0.697, 0.797] | -0.064 [-0.094, -0.037] | +0.056 [-0.014, +0.124] | 0.393 [0.324, 0.476] | -0.110 [-0.149, -0.067] | 0.1529 (FPR 0.425) | 0.774 [0.708, 0.834] | -0.064 [-0.096, -0.033] |
| S_A = d⊥ (scale-4 step) | 0.698 [0.644, 0.749] | -0.114 [-0.152, -0.080] | +0.006 [-0.046, +0.059] | 0.314 [0.202, 0.426] | -0.189 [-0.284, -0.104] | 0.08305 (FPR 0.425) | 0.719 [0.649, 0.783] | -0.119 [-0.166, -0.080] |
| S_C (diagnostic) | 0.816 [0.770, 0.858] | +0.004 [-0.031, +0.039] | +0.124 [+0.068, +0.180] | 0.479 [0.369, 0.588] | -0.024 [-0.115, +0.069] | 0.777 (FPR 0.425) | 0.861 [0.797, 0.910] | +0.023 [-0.031, +0.073] |
| θ | 0.841 [0.800, 0.880] | +0.029 [-0.000, +0.057] | +0.149 [+0.099, +0.206] | 0.545 [0.401, 0.655] | +0.042 [-0.076, +0.124] | 0.04291 (FPR 0.425) | 0.878 [0.825, 0.920] | +0.039 [-0.002, +0.073] |
| z (Study 1b) | 0.692 [0.628, 0.748] | -0.120 [-0.184, -0.061] | — | 0.367 [0.263, 0.472] | -0.136 [-0.231, -0.043] | -0.9838 (FPR 0.425) | 0.703 [0.636, 0.772] | -0.136 [-0.209, -0.058] |
| S_A, zone-median ISD | 0.698 [0.644, 0.749] | -0.114 [-0.152, -0.080] | +0.006 [-0.046, +0.059] | 0.314 [0.202, 0.427] | -0.189 [-0.284, -0.104] | 0.08303 (FPR 0.425) | 0.719 [0.648, 0.783] | -0.120 [-0.166, -0.080] |
| S_C, zone-median ISD | 0.816 [0.770, 0.858] | +0.004 [-0.031, +0.039] | +0.124 [+0.068, +0.180] | 0.479 [0.369, 0.588] | -0.024 [-0.115, +0.069] | 0.777 (FPR 0.425) | 0.861 [0.796, 0.910] | +0.022 [-0.031, +0.072] |
| θ, zone-median ISD | 0.841 [0.800, 0.880] | +0.029 [-0.000, +0.057] | +0.149 [+0.099, +0.206] | 0.545 [0.402, 0.655] | +0.042 [-0.075, +0.124] | 0.0429 (FPR 0.425) | 0.877 [0.824, 0.921] | +0.039 [-0.002, +0.073] |

**Pooled, |s(4)|-weighted, without adke_neel_037 (sensitivity only)** — 2278 m vs 2686 negatives on 45 images. D(0.06) > 2 flags 0.432 of the negatives and catches 0.838 [0.767, 0.905] of m.

| statistic | AUC | ΔAUC vs D(0.06) | ΔAUC vs z | pAUC (FPR ≤ 0.2) | ΔpAUC vs D(0.06) | t* | m catch at t* | Δcatch vs D(0.06) > 2 |
|---|---|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.805 [0.759, 0.854] | — | +0.067 [-0.002, +0.144] | 0.491 [0.419, 0.580] | — | 1.996 (FPR 0.432) | 0.838 [0.767, 0.906] | +0.000 [+0.000, +0.002] |
| D(0.06) at the crossing pixel | 0.813 [0.760, 0.861] | +0.008 [-0.006, +0.020] | +0.075 [-0.001, +0.151] | 0.512 [0.440, 0.598] | +0.022 [+0.006, +0.040] | 1.074 (FPR 0.432) | 0.852 [0.783, 0.911] | +0.014 [-0.002, +0.028] |
| D(0.03) | 0.809 [0.773, 0.847] | +0.003 [-0.020, +0.032] | +0.071 [+0.016, +0.133] | 0.470 [0.402, 0.559] | -0.021 [-0.042, +0.013] | 3.153 (FPR 0.431) | 0.837 [0.788, 0.888] | -0.001 [-0.038, +0.050] |
| D(0) | 0.781 [0.744, 0.820] | -0.025 [-0.062, +0.016] | +0.043 [-0.011, +0.104] | 0.444 [0.384, 0.525] | -0.047 [-0.089, +0.005] | 4.901 (FPR 0.432) | 0.812 [0.760, 0.858] | -0.026 [-0.080, +0.038] |
| D_mu(0), no D_tex | 0.780 [0.744, 0.819] | -0.025 [-0.062, +0.015] | +0.042 [-0.011, +0.103] | 0.444 [0.384, 0.525] | -0.047 [-0.089, +0.005] | 4.898 (FPR 0.432) | 0.811 [0.759, 0.857] | -0.027 [-0.081, +0.038] |
| raw d⊥ (half-disk dmu) | 0.779 [0.739, 0.821] | -0.026 [-0.061, +0.010] | +0.041 [-0.021, +0.109] | 0.421 [0.357, 0.508] | -0.070 [-0.116, -0.023] | 0.1622 (FPR 0.432) | 0.820 [0.762, 0.870] | -0.018 [-0.067, +0.038] |
| S_A = d⊥ (scale-4 step) | 0.748 [0.699, 0.798] | -0.057 [-0.100, -0.013] | +0.011 [-0.036, +0.062] | 0.349 [0.250, 0.486] | -0.141 [-0.226, -0.035] | 0.08856 (FPR 0.432) | 0.794 [0.737, 0.844] | -0.044 [-0.097, +0.019] |
| S_C (diagnostic) | 0.794 [0.735, 0.849] | -0.011 [-0.059, +0.036] | +0.056 [-0.001, +0.117] | 0.416 [0.313, 0.542] | -0.074 [-0.165, +0.028] | 0.6704 (FPR 0.432) | 0.852 [0.776, 0.916] | +0.014 [-0.056, +0.089] |
| θ | 0.824 [0.775, 0.873] | +0.019 [-0.011, +0.048] | +0.086 [+0.025, +0.157] | 0.507 [0.407, 0.615] | +0.017 [-0.052, +0.084] | 0.03638 (FPR 0.432) | 0.867 [0.806, 0.923] | +0.029 [-0.012, +0.080] |
| z (Study 1b) | 0.738 [0.670, 0.795] | -0.067 [-0.144, +0.002] | — | 0.396 [0.274, 0.523] | -0.095 [-0.211, +0.028] | -0.9771 (FPR 0.432) | 0.760 [0.701, 0.829] | -0.078 [-0.172, +0.029] |
| S_A, zone-median ISD | 0.748 [0.699, 0.798] | -0.057 [-0.100, -0.013] | +0.011 [-0.037, +0.062] | 0.349 [0.250, 0.486] | -0.141 [-0.226, -0.035] | 0.08859 (FPR 0.432) | 0.793 [0.737, 0.844] | -0.044 [-0.096, +0.019] |
| S_C, zone-median ISD | 0.794 [0.735, 0.849] | -0.011 [-0.059, +0.036] | +0.056 [-0.001, +0.117] | 0.417 [0.313, 0.542] | -0.074 [-0.164, +0.028] | 0.6703 (FPR 0.432) | 0.852 [0.776, 0.915] | +0.014 [-0.056, +0.089] |
| θ, zone-median ISD | 0.824 [0.775, 0.873] | +0.019 [-0.011, +0.048] | +0.086 [+0.025, +0.157] | 0.508 [0.407, 0.615] | +0.017 [-0.052, +0.084] | 0.0363 (FPR 0.432) | 0.867 [0.806, 0.923] | +0.029 [-0.011, +0.080] |

**Pooled, unweighted, without adke_neel_037 (sensitivity only)** — 2278 m vs 2686 negatives on 45 images. D(0.06) > 2 flags 0.425 of the negatives and catches 0.836 [0.778, 0.892] of m.

| statistic | AUC | ΔAUC vs D(0.06) | ΔAUC vs z | pAUC (FPR ≤ 0.2) | ΔpAUC vs D(0.06) | t* | m catch at t* | Δcatch vs D(0.06) > 2 |
|---|---|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.810 [0.773, 0.846] | — | +0.122 [+0.063, +0.181] | 0.496 [0.435, 0.562] | — | 1.996 (FPR 0.425) | 0.836 [0.778, 0.892] | +0.000 [+0.000, +0.001] |
| D(0.06) at the crossing pixel | 0.821 [0.784, 0.856] | +0.011 [+0.001, +0.021] | +0.133 [+0.074, +0.192] | 0.520 [0.459, 0.587] | +0.024 [+0.006, +0.042] | 1.115 (FPR 0.425) | 0.855 [0.801, 0.902] | +0.018 [+0.003, +0.032] |
| D(0.03) | 0.790 [0.750, 0.830] | -0.019 [-0.033, -0.004] | +0.103 [+0.044, +0.161] | 0.460 [0.399, 0.529] | -0.036 [-0.050, -0.019] | 3.033 (FPR 0.425) | 0.807 [0.749, 0.865] | -0.029 [-0.050, -0.002] |
| D(0) | 0.744 [0.698, 0.789] | -0.066 [-0.089, -0.041] | +0.056 [-0.007, +0.118] | 0.415 [0.359, 0.481] | -0.081 [-0.107, -0.051] | 4.623 (FPR 0.425) | 0.753 [0.691, 0.812] | -0.083 [-0.116, -0.047] |
| D_mu(0), no D_tex | 0.743 [0.698, 0.788] | -0.067 [-0.090, -0.041] | +0.055 [-0.007, +0.118] | 0.415 [0.359, 0.481] | -0.081 [-0.107, -0.051] | 4.613 (FPR 0.425) | 0.753 [0.691, 0.812] | -0.083 [-0.116, -0.048] |
| raw d⊥ (half-disk dmu) | 0.744 [0.688, 0.793] | -0.066 [-0.096, -0.039] | +0.056 [-0.014, +0.122] | 0.383 [0.317, 0.463] | -0.113 [-0.153, -0.069] | 0.1531 (FPR 0.425) | 0.771 [0.704, 0.828] | -0.065 [-0.097, -0.035] |
| S_A = d⊥ (scale-4 step) | 0.694 [0.640, 0.745] | -0.116 [-0.155, -0.080] | +0.006 [-0.046, +0.054] | 0.304 [0.195, 0.420] | -0.191 [-0.283, -0.101] | 0.08314 (FPR 0.425) | 0.715 [0.646, 0.777] | -0.121 [-0.167, -0.079] |
| S_C (diagnostic) | 0.815 [0.769, 0.857] | +0.005 [-0.034, +0.038] | +0.127 [+0.072, +0.184] | 0.473 [0.366, 0.581] | -0.023 [-0.113, +0.067] | 0.7707 (FPR 0.425) | 0.860 [0.794, 0.908] | +0.024 [-0.032, +0.076] |
| θ | 0.840 [0.798, 0.879] | +0.031 [+0.001, +0.057] | +0.153 [+0.101, +0.208] | 0.541 [0.402, 0.651] | +0.046 [-0.066, +0.130] | 0.04269 (FPR 0.425) | 0.877 [0.822, 0.919] | +0.040 [-0.004, +0.075] |
| z (Study 1b) | 0.688 [0.627, 0.744] | -0.122 [-0.181, -0.063] | — | 0.360 [0.264, 0.468] | -0.136 [-0.224, -0.041] | -0.9748 (FPR 0.425) | 0.698 [0.635, 0.766] | -0.139 [-0.208, -0.056] |
| S_A, zone-median ISD | 0.694 [0.640, 0.745] | -0.116 [-0.155, -0.080] | +0.006 [-0.046, +0.054] | 0.305 [0.195, 0.420] | -0.191 [-0.283, -0.101] | 0.08325 (FPR 0.425) | 0.714 [0.645, 0.777] | -0.122 [-0.167, -0.080] |
| S_C, zone-median ISD | 0.815 [0.769, 0.857] | +0.005 [-0.034, +0.038] | +0.127 [+0.072, +0.185] | 0.473 [0.366, 0.581] | -0.023 [-0.113, +0.067] | 0.7713 (FPR 0.425) | 0.860 [0.794, 0.908] | +0.024 [-0.032, +0.076] |
| θ, zone-median ISD | 0.840 [0.798, 0.879] | +0.031 [+0.002, +0.057] | +0.153 [+0.101, +0.208] | 0.541 [0.402, 0.651] | +0.046 [-0.066, +0.130] | 0.04271 (FPR 0.425) | 0.875 [0.822, 0.919] | +0.039 [-0.002, +0.075] |

**Strata (descriptive).** Each cell = AUC / pAUC / m catch at t* (point estimates; CIs in `outputs/dperp/p1_results.json`). **Within the lightness-like and chromatic strata, contrasts of θ, S_A and S_C are partly circular** (the strata are defined by the export's ISD angle).

| scope | form | n m / neg | D(0.06) = stored fine_D (current) | D(0.06) at the crossing pixel | D(0.03) | D(0) | D_mu(0), no D_tex | raw d⊥ (half-disk dmu) | S_A = d⊥ (scale-4 step) | S_C (diagnostic) | θ | z (Study 1b) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m lightness-like vs i+b | weighted | 1191 / 2701 | 0.731 / 0.333 / 0.765 | 0.741 / 0.366 / 0.780 | 0.746 / 0.333 / 0.771 | 0.720 / 0.331 / 0.746 | 0.720 / 0.331 / 0.745 | 0.710 / 0.282 / 0.750 | 0.687 / 0.226 / 0.729 | 0.727 / 0.256 / 0.795 | 0.756 / 0.336 / 0.808 | 0.751 / 0.360 / 0.780 |
| m lightness-like vs i+b | unweighted | 1191 / 2701 | 0.705 / 0.285 / 0.726 | 0.721 / 0.319 / 0.746 | 0.691 / 0.273 / 0.694 | 0.640 / 0.255 / 0.626 | 0.639 / 0.255 / 0.626 | 0.635 / 0.210 / 0.640 | 0.593 / 0.166 / 0.589 | 0.717 / 0.250 / 0.764 | 0.749 / 0.323 / 0.789 | 0.704 / 0.305 / 0.720 |
| m chromatic vs i+b | weighted | 1115 / 2701 | 0.946 / 0.798 / 0.974 | 0.949 / 0.802 / 0.985 | 0.928 / 0.741 / 0.961 | 0.897 / 0.672 / 0.936 | 0.897 / 0.672 / 0.935 | 0.910 / 0.695 / 0.952 | 0.867 / 0.594 / 0.916 | 0.924 / 0.736 / 0.960 | 0.949 / 0.830 / 0.973 | 0.725 / 0.482 / 0.734 |
| m chromatic vs i+b | unweighted | 1115 / 2701 | 0.926 / 0.735 / 0.958 | 0.933 / 0.750 / 0.971 | 0.903 / 0.675 / 0.935 | 0.862 / 0.603 / 0.896 | 0.862 / 0.603 / 0.895 | 0.868 / 0.587 / 0.917 | 0.810 / 0.470 / 0.857 | 0.923 / 0.725 / 0.965 | 0.940 / 0.783 / 0.972 | 0.679 / 0.431 / 0.683 |
| glossy images | weighted | 1392 / 1650 | 0.822 / 0.519 / 0.870 | 0.830 / 0.534 / 0.883 | 0.804 / 0.487 / 0.836 | 0.768 / 0.447 / 0.795 | 0.767 / 0.447 / 0.793 | 0.771 / 0.429 / 0.808 | 0.746 / 0.367 / 0.796 | 0.794 / 0.463 / 0.843 | 0.839 / 0.574 / 0.871 | 0.717 / 0.352 / 0.743 |
| glossy images | unweighted | 1392 / 1650 | 0.810 / 0.508 / 0.842 | 0.820 / 0.516 / 0.862 | 0.780 / 0.469 / 0.787 | 0.729 / 0.421 / 0.731 | 0.729 / 0.421 / 0.731 | 0.735 / 0.394 / 0.759 | 0.695 / 0.340 / 0.715 | 0.821 / 0.529 / 0.855 | 0.853 / 0.606 / 0.881 | 0.678 / 0.326 / 0.689 |
| non-glossy images | weighted | 918 / 1051 | 0.798 / 0.476 / 0.805 | 0.805 / 0.514 / 0.817 | 0.829 / 0.485 / 0.865 | 0.812 / 0.480 / 0.845 | 0.812 / 0.480 / 0.845 | 0.809 / 0.464 / 0.842 | 0.764 / 0.359 / 0.801 | 0.799 / 0.367 / 0.880 | 0.811 / 0.434 / 0.864 | 0.786 / 0.525 / 0.799 |
| non-glossy images | unweighted | 918 / 1051 | 0.815 / 0.496 / 0.834 | 0.829 / 0.545 / 0.851 | 0.813 / 0.467 / 0.850 | 0.775 / 0.429 / 0.795 | 0.775 / 0.428 / 0.796 | 0.769 / 0.396 / 0.795 | 0.702 / 0.268 / 0.729 | 0.807 / 0.403 / 0.866 | 0.824 / 0.456 / 0.874 | 0.718 / 0.446 / 0.721 |
| i-only positives (m vs i) | weighted | 2310 / 2312 | 0.833 / 0.556 / 0.841 | 0.834 / 0.567 / 0.851 | 0.837 / 0.546 / 0.839 | 0.808 / 0.519 / 0.812 | 0.807 / 0.519 / 0.810 | 0.813 / 0.513 / 0.828 | 0.771 / 0.399 / 0.789 | 0.809 / 0.450 / 0.835 | 0.838 / 0.537 / 0.860 | 0.748 / 0.435 / 0.747 |
| i-only positives (m vs i) | unweighted | 2310 / 2312 | 0.835 / 0.555 / 0.839 | 0.840 / 0.565 / 0.852 | 0.816 / 0.523 / 0.807 | 0.769 / 0.475 / 0.755 | 0.768 / 0.475 / 0.755 | 0.777 / 0.466 / 0.776 | 0.713 / 0.343 / 0.703 | 0.823 / 0.494 / 0.839 | 0.849 / 0.562 / 0.863 | 0.694 / 0.387 / 0.681 |

**Recall risk: i/b pairs by |d∥| tertile** (cuts 1.746, 2.714; S_A threshold = pooled weighted t* 0.0886). Shares are |s(4)|-weighted shares of i/b pairs flagged as material.

| tertile | |d∥| range | n | S_A p50 / p90 | D(0.06) > 2 | D(0.03) > 2 | D(0) > 2 | S_A > t* |
|---|---|---|---|---|---|---|---|
| 1 | 0.000–1.746 | 900 | 0.062 / 0.252 | 0.478 | 0.646 | 0.816 | 0.373 |
| 2 | 1.746–2.714 | 900 | 0.075 / 0.211 | 0.383 | 0.585 | 0.858 | 0.406 |
| 3 | 2.714–∞ | 901 | 0.076 / 0.312 | 0.449 | 0.658 | 0.933 | 0.469 |

**d⊥ floor on flat segments** (4600 random segments on 46 images, no raw-step pixel within 6 px): d⊥ p50 / p90 / p99 = 0.0180 / 0.0859 / 0.2780 (without adke_neel_037: 0.0179 / 0.0862 / 0.2780); |d∥| p50 / p90 = 0.1166 / 0.3470; per-image median d⊥ 0.0028–0.0543; share of flat segments above the S_A t*: 0.096.

**adke_neel_037.** Median ISD 0.727, 0.550, 0.411 vs the other 45 images' pooled median 0.639, 0.593, 0.490: 7.2° apart (other images: median 2.1°, max 6.0°). Angle to neutral 12.9° (other images 1.3–11.9°). Pairs i / b / m = 15 / 0 / 32. Working-default recall (|s(4)|-weighted): weight form 0.819, centre form 0.834, continuous 0.739.

m pairs whose s(4) edge te lies > 2 px from the located material boundary (edge_pos): 0.430.


## Phase 1 addendum (owner's Phase 1 review): placement, pointwise comparison, strata

Label-free, all pair types alike (`dperp/p1b.py`):
- **S_A_seg** = the maximum over positions along the A–B segment of d⊥ of the scale-4 step.
- **D(0.06) segment max** = the maximum of the fine-pass D(0.06) over the whole segment band.
- Check: each segment maximum is ≥ its zone or point counterpart on all 5,011 pairs.

### Reading

- **Placement is not the explanation.** Pooled weighted AUC: S_A_seg 0.751 vs S_A 0.753.
  - S_A_seg vs the current zone max: −0.057 [−0.098, −0.021].
  - Given the same segment treatment, the current statistic loses much more than S_A does: D(0.06) segment max is
    −0.076 [−0.101, −0.051] vs its zone max.
  - On the like-for-like comparison, S_A_seg vs D(0.06) segment max is +0.018 [−0.033, +0.070] (weighted) and
    −0.027 [−0.061, +0.006] (unweighted). Neither CI excludes 0.
- **Pointwise (item 2), pooled weighted.**
  - S_A's point-estimate ROC lies below D(0.06)'s at every one of the 201 FPR grid points. The difference runs from
    −0.176 to −0.001, and the curves never cross.
  - At the six flag rates, every point difference is negative: −0.133, −0.132, −0.163, −0.171, −0.134, −0.081 at
    1 / 2 / 5 / 10 / 15 / 20%.
  - The 95% CI excludes 0 at 1–10%, but not at 15% (upper +0.004) or 20% (upper +0.028).
  - Unweighted, every one of the six CIs excludes 0.
  - So "S_A is below D(0.06) at every threshold" holds for the point estimates. It is significant only up to a 10%
    i/b flag rate (weighted).
  - S_A_seg behaves the same way: negative at every flag rate, with CIs excluding 0 at 1–15%.
- **θ crosses D(0.06).**
  - The point-estimate ROC curves cross at FPR 0.025, 0.195, 0.220, 0.875, 0.890 and 0.910.
  - θ is below D(0.06) under 2.5% FPR (1%: −0.132 [−0.195, +0.140]) and above it from 5% to about 20% (5%: +0.034,
    10%: +0.053, 15%: +0.020; all CIs include 0).
  - Unweighted, θ is above D(0.06) at 15% (+0.070 [+0.003, +0.116]) and 20% (+0.055 [+0.008, +0.110]).
  - The pointwise band of θ − D(0.06) lies entirely above 0 only at FPR 0.600–0.620.
- **Strata.** Partly circular for θ, S_A and S_C.
  - **Chromatic m.** Weighted AUC: current 0.946, S_A 0.867 (−0.079 [−0.117, −0.046]), S_A_seg 0.894 (−0.052
    [−0.085, −0.025]), θ 0.949 (+0.003 [−0.022, +0.025]). S_A is negative at all six flag rates, and every CI
    excludes 0.
  - **Lightness-like m.** Weighted AUC: current 0.731, S_A 0.687 (−0.044 [−0.101, +0.008]), S_A_seg 0.669 (−0.062
    [−0.113, −0.015]), θ 0.756 (+0.026 [−0.016, +0.064]). Unweighted: S_A −0.113 [−0.154, −0.073], θ +0.044
    [+0.006, +0.079].
  - On lightness-like m, S_A is negative at all six flag rates. The CI excludes 0 at 1–5% weighted and at all six
    unweighted.

![ROC curves, pooled, |s(4)|-weighted](../outputs/dperp/fig/roc_pooled_w.png)

*Figure: pooled |s(4)|-weighted ROC curves (m vs i/b) with pointwise 95% image-bootstrap bands
(`outputs/dperp/fig/roc_pooled_w.png`; untracked, regenerate with `dperp/plots.py roc`). Left: full range. Middle:
i/b flag rate 0–20%, with the six pointwise rates marked. Right: each statistic minus D(0.06), with the band of the
difference.*

### Tables
#### pooled, |s(4)|-weighted — 2310 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.809 [0.764, 0.861] | — | +0.076 [+0.051, +0.101] | 0.501 [0.425, 0.595] | — | +0.114 [+0.075, +0.164] |
| D(0.06), segment max | 0.733 [0.672, 0.797] | -0.076 [-0.101, -0.051] | — | 0.387 [0.313, 0.471] | -0.114 [-0.164, -0.075] | — |
| D(0.06) at the crossing pixel | 0.816 [0.764, 0.867] | +0.007 [-0.005, +0.020] | +0.083 [+0.055, +0.112] | 0.522 [0.449, 0.613] | +0.021 [+0.005, +0.040] | +0.135 [+0.088, +0.187] |
| S_A = d⊥ (scale-4 step) | 0.753 [0.702, 0.803] | -0.056 [-0.100, -0.013] | +0.020 [-0.039, +0.082] | 0.362 [0.262, 0.492] | -0.139 [-0.223, -0.035] | -0.025 [-0.103, +0.085] |
| S_A_seg = max d⊥ along the segment | 0.751 [0.700, 0.805] | -0.057 [-0.098, -0.021] | +0.018 [-0.033, +0.070] | 0.336 [0.256, 0.456] | -0.165 [-0.228, -0.080] | -0.050 [-0.103, +0.039] |
| θ | 0.827 [0.780, 0.877] | +0.018 [-0.010, +0.047] | +0.093 [+0.050, +0.142] | 0.515 [0.413, 0.629] | +0.015 [-0.055, +0.076] | +0.129 [+0.067, +0.206] |
| D(0.03) | 0.812 [0.778, 0.853] | +0.003 [-0.020, +0.032] | +0.079 [+0.040, +0.126] | 0.481 [0.411, 0.576] | -0.020 [-0.042, +0.012] | +0.094 [+0.050, +0.146] |
| D(0) | 0.785 [0.749, 0.824] | -0.024 [-0.060, +0.016] | +0.052 [+0.004, +0.108] | 0.455 [0.392, 0.536] | -0.046 [-0.088, +0.007] | +0.068 [+0.020, +0.127] |
| z (Study 1b) | 0.743 [0.668, 0.800] | -0.066 [-0.145, -0.001] | +0.009 [-0.086, +0.094] | 0.406 [0.280, 0.534] | -0.095 [-0.218, +0.022] | +0.019 [-0.122, +0.151] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.198 [0.148, 0.296] (t 16.56, FPR 0.010) | 0.064 [0.024, 0.202] (t 0.9981, FPR 0.010); Δ -0.133 [-0.202, -0.025] | 0.051 [0.021, 0.185] (t 1.183, FPR 0.010); Δ -0.147 [-0.213, -0.033] | 0.065 [0.031, 0.348] (t 0.6342, FPR 0.010); Δ -0.132 [-0.195, +0.140] | 0.105 [0.041, 0.204] (t 24.41, FPR 0.010); Δ -0.093 [-0.189, -0.009] |
| 2% | 0.264 [0.190, 0.378] (t 13.16, FPR 0.020) | 0.132 [0.044, 0.273] (t 0.6718, FPR 0.020); Δ -0.132 [-0.237, -0.012] | 0.142 [0.041, 0.255] (t 0.7292, FPR 0.020); Δ -0.122 [-0.243, -0.028] | 0.254 [0.046, 0.434] (t 0.2758, FPR 0.020); Δ -0.011 [-0.235, +0.153] | 0.167 [0.077, 0.271] (t 19.38, FPR 0.020); Δ -0.097 [-0.196, -0.021] |
| 5% | 0.409 [0.331, 0.510] (t 8.633, FPR 0.049) | 0.246 [0.144, 0.395] (t 0.4291, FPR 0.049); Δ -0.163 [-0.252, -0.057] | 0.256 [0.149, 0.349] (t 0.4896, FPR 0.050); Δ -0.153 [-0.252, -0.090] | 0.443 [0.251, 0.559] (t 0.1483, FPR 0.050); Δ +0.034 [-0.144, +0.125] | 0.294 [0.201, 0.397] (t 13.09, FPR 0.050); Δ -0.115 [-0.199, -0.050] |
| 10% | 0.537 [0.456, 0.652] (t 6.227, FPR 0.099) | 0.366 [0.271, 0.545] (t 0.2959, FPR 0.100); Δ -0.171 [-0.252, -0.033] | 0.347 [0.268, 0.485] (t 0.3681, FPR 0.100); Δ -0.190 [-0.259, -0.104] | 0.589 [0.475, 0.701] (t 0.1015, FPR 0.100); Δ +0.053 [-0.023, +0.104] | 0.433 [0.341, 0.520] (t 9.164, FPR 0.100); Δ -0.104 [-0.185, -0.059] |
| 15% | 0.623 [0.533, 0.726] (t 4.68, FPR 0.149) | 0.489 [0.353, 0.640] (t 0.2278, FPR 0.150); Δ -0.134 [-0.252, +0.004] | 0.444 [0.347, 0.600] (t 0.2963, FPR 0.150); Δ -0.179 [-0.261, -0.051] | 0.643 [0.546, 0.751] (t 0.08355, FPR 0.150); Δ +0.020 [-0.029, +0.072] | 0.494 [0.415, 0.598] (t 7.77, FPR 0.149); Δ -0.129 [-0.181, -0.070] |
| 20% | 0.680 [0.583, 0.776] (t 3.809, FPR 0.200) | 0.599 [0.436, 0.701] (t 0.1754, FPR 0.199); Δ -0.081 [-0.218, +0.028] | 0.551 [0.417, 0.698] (t 0.2449, FPR 0.200); Δ -0.129 [-0.237, +0.002] | 0.675 [0.584, 0.796] (t 0.07228, FPR 0.200); Δ -0.006 [-0.045, +0.069] | 0.560 [0.469, 0.660] (t 6.727, FPR 0.200); Δ -0.120 [-0.169, -0.067] |

#### pooled, unweighted — 2310 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.812 [0.775, 0.850] | — | +0.078 [+0.059, +0.097] | 0.503 [0.443, 0.573] | — | +0.137 [+0.093, +0.191] |
| D(0.06), segment max | 0.734 [0.684, 0.785] | -0.078 [-0.097, -0.059] | — | 0.366 [0.281, 0.455] | -0.137 [-0.191, -0.093] | — |
| D(0.06) at the crossing pixel | 0.823 [0.786, 0.858] | +0.011 [+0.001, +0.020] | +0.089 [+0.065, +0.113] | 0.527 [0.467, 0.593] | +0.024 [+0.006, +0.042] | +0.161 [+0.106, +0.226] |
| S_A = d⊥ (scale-4 step) | 0.698 [0.644, 0.749] | -0.114 [-0.152, -0.080] | -0.036 [-0.073, -0.000] | 0.314 [0.202, 0.426] | -0.189 [-0.284, -0.104] | -0.052 [-0.117, +0.020] |
| S_A_seg = max d⊥ along the segment | 0.707 [0.651, 0.763] | -0.105 [-0.142, -0.071] | -0.027 [-0.061, +0.006] | 0.295 [0.200, 0.407] | -0.208 [-0.287, -0.127] | -0.071 [-0.121, -0.006] |
| θ | 0.841 [0.800, 0.880] | +0.029 [-0.000, +0.057] | +0.107 [+0.072, +0.147] | 0.545 [0.401, 0.655] | +0.042 [-0.076, +0.124] | +0.180 [+0.103, +0.252] |
| D(0.03) | 0.793 [0.754, 0.833] | -0.019 [-0.033, -0.002] | +0.059 [+0.038, +0.082] | 0.468 [0.407, 0.540] | -0.035 [-0.049, -0.019] | +0.102 [+0.059, +0.150] |
| D(0) | 0.748 [0.703, 0.791] | -0.065 [-0.088, -0.039] | +0.013 [-0.011, +0.041] | 0.424 [0.367, 0.492] | -0.079 [-0.106, -0.051] | +0.058 [+0.011, +0.104] |
| z (Study 1b) | 0.692 [0.628, 0.748] | -0.120 [-0.184, -0.061] | -0.042 [-0.112, +0.025] | 0.367 [0.263, 0.472] | -0.136 [-0.231, -0.043] | +0.001 [-0.117, +0.108] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.206 [0.151, 0.272] (t 15.6, FPR 0.010) | 0.035 [0.014, 0.169] (t 1.078, FPR 0.010); Δ -0.171 [-0.211, -0.046] | 0.035 [0.013, 0.154] (t 1.211, FPR 0.010); Δ -0.171 [-0.213, -0.053] | 0.087 [0.064, 0.375] (t 0.7402, FPR 0.010); Δ -0.119 [-0.148, +0.165] | 0.054 [0.032, 0.190] (t 31.7, FPR 0.010); Δ -0.152 [-0.194, -0.025] |
| 2% | 0.267 [0.207, 0.341] (t 12.23, FPR 0.020) | 0.070 [0.020, 0.222] (t 0.8374, FPR 0.020); Δ -0.197 [-0.262, -0.057] | 0.074 [0.023, 0.209] (t 0.9199, FPR 0.020); Δ -0.193 [-0.260, -0.066] | 0.139 [0.079, 0.474] (t 0.5866, FPR 0.020); Δ -0.128 [-0.202, +0.192] | 0.120 [0.049, 0.250] (t 21.53, FPR 0.020); Δ -0.147 [-0.228, -0.048] |
| 5% | 0.391 [0.336, 0.483] (t 8.539, FPR 0.050) | 0.197 [0.066, 0.328] (t 0.4147, FPR 0.050); Δ -0.194 [-0.323, -0.088] | 0.198 [0.077, 0.297] (t 0.5042, FPR 0.050); Δ -0.194 [-0.311, -0.114] | 0.465 [0.118, 0.597] (t 0.2009, FPR 0.050); Δ +0.074 [-0.263, +0.180] | 0.258 [0.139, 0.361] (t 13.65, FPR 0.050); Δ -0.133 [-0.248, -0.066] |
| 10% | 0.547 [0.473, 0.635] (t 5.84, FPR 0.100) | 0.326 [0.197, 0.472] (t 0.2637, FPR 0.100); Δ -0.221 [-0.324, -0.113] | 0.308 [0.200, 0.428] (t 0.3393, FPR 0.100); Δ -0.239 [-0.329, -0.158] | 0.611 [0.454, 0.713] (t 0.1304, FPR 0.100); Δ +0.065 [-0.057, +0.133] | 0.406 [0.288, 0.493] (t 9.312, FPR 0.100); Δ -0.140 [-0.224, -0.094] |
| 15% | 0.630 [0.557, 0.710] (t 4.504, FPR 0.150) | 0.452 [0.305, 0.552] (t 0.1946, FPR 0.150); Δ -0.178 [-0.298, -0.099] | 0.406 [0.300, 0.545] (t 0.2699, FPR 0.150); Δ -0.223 [-0.313, -0.123] | 0.700 [0.608, 0.771] (t 0.09994, FPR 0.150); Δ +0.070 [+0.003, +0.116] | 0.494 [0.409, 0.583] (t 7.539, FPR 0.150); Δ -0.135 [-0.187, -0.093] |
| 20% | 0.691 [0.614, 0.759] (t 3.672, FPR 0.200) | 0.532 [0.405, 0.616] (t 0.1572, FPR 0.200); Δ -0.158 [-0.257, -0.087] | 0.519 [0.386, 0.633] (t 0.2172, FPR 0.200); Δ -0.172 [-0.277, -0.082] | 0.745 [0.679, 0.807] (t 0.08186, FPR 0.200); Δ +0.055 [+0.008, +0.110] | 0.563 [0.483, 0.654] (t 6.496, FPR 0.200); Δ -0.128 [-0.160, -0.079] |

#### chromatic m, |s(4)|-weighted — 1115 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.946 [0.928, 0.962] | — | +0.038 [+0.025, +0.055] | 0.798 [0.732, 0.861] | — | +0.126 [+0.077, +0.185] |
| D(0.06), segment max | 0.907 [0.877, 0.933] | -0.038 [-0.055, -0.025] | — | 0.672 [0.568, 0.771] | -0.126 [-0.185, -0.077] | — |
| D(0.06) at the crossing pixel | 0.949 [0.931, 0.966] | +0.003 [-0.000, +0.007] | +0.042 [+0.027, +0.061] | 0.802 [0.733, 0.866] | +0.004 [-0.009, +0.017] | +0.130 [+0.077, +0.192] |
| S_A = d⊥ (scale-4 step) | 0.867 [0.817, 0.910] | -0.079 [-0.117, -0.046] | -0.040 [-0.071, -0.008] | 0.594 [0.460, 0.732] | -0.204 [-0.306, -0.100] | -0.078 [-0.153, +0.024] |
| S_A_seg = max d⊥ along the segment | 0.894 [0.851, 0.930] | -0.052 [-0.085, -0.025] | -0.014 [-0.041, +0.013] | 0.609 [0.483, 0.735] | -0.189 [-0.275, -0.098] | -0.064 [-0.122, +0.019] |
| θ | 0.949 [0.919, 0.972] | +0.003 [-0.022, +0.025] | +0.042 [+0.020, +0.069] | 0.830 [0.699, 0.910] | +0.032 [-0.082, +0.126] | +0.157 [+0.076, +0.251] |
| D(0.03) | 0.928 [0.904, 0.950] | -0.017 [-0.025, -0.011] | +0.021 [+0.010, +0.034] | 0.741 [0.660, 0.819] | -0.057 [-0.074, -0.038] | +0.068 [+0.022, +0.126] |
| D(0) | 0.897 [0.866, 0.926] | -0.049 [-0.064, -0.034] | -0.010 [-0.023, +0.003] | 0.672 [0.583, 0.762] | -0.126 [-0.157, -0.092] | -0.000 [-0.052, +0.059] |
| z (Study 1b) | 0.725 [0.639, 0.804] | -0.221 [-0.303, -0.147] | -0.182 [-0.267, -0.108] | 0.482 [0.338, 0.624] | -0.315 [-0.458, -0.179] | -0.190 [-0.356, -0.033] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.447 [0.356, 0.619] (t 16.56, FPR 0.010) | 0.172 [0.068, 0.470] (t 0.9981, FPR 0.010); Δ -0.275 [-0.398, -0.042] | 0.141 [0.057, 0.452] (t 1.183, FPR 0.010); Δ -0.306 [-0.425, -0.037] | 0.181 [0.089, 0.807] (t 0.6342, FPR 0.010); Δ -0.266 [-0.391, +0.375] | 0.265 [0.101, 0.468] (t 24.41, FPR 0.010); Δ -0.182 [-0.366, -0.028] |
| 2% | 0.576 [0.438, 0.712] (t 13.16, FPR 0.020) | 0.326 [0.113, 0.565] (t 0.6718, FPR 0.020); Δ -0.249 [-0.450, -0.037] | 0.357 [0.107, 0.566] (t 0.7292, FPR 0.020); Δ -0.219 [-0.456, -0.048] | 0.665 [0.123, 0.859] (t 0.2758, FPR 0.020); Δ +0.089 [-0.445, +0.337] | 0.384 [0.191, 0.586] (t 19.38, FPR 0.020); Δ -0.191 [-0.358, -0.052] |
| 5% | 0.733 [0.626, 0.828] (t 8.633, FPR 0.049) | 0.514 [0.319, 0.683] (t 0.4291, FPR 0.049); Δ -0.219 [-0.380, -0.085] | 0.545 [0.354, 0.679] (t 0.4896, FPR 0.050); Δ -0.187 [-0.348, -0.081] | 0.857 [0.626, 0.908] (t 0.1483, FPR 0.050); Δ +0.124 [-0.088, +0.228] | 0.592 [0.427, 0.734] (t 13.09, FPR 0.050); Δ -0.140 [-0.267, -0.054] |
| 10% | 0.849 [0.773, 0.917] (t 6.227, FPR 0.099) | 0.641 [0.505, 0.774] (t 0.2959, FPR 0.100); Δ -0.209 [-0.312, -0.113] | 0.649 [0.535, 0.788] (t 0.3681, FPR 0.100); Δ -0.200 [-0.289, -0.102] | 0.900 [0.842, 0.939] (t 0.1015, FPR 0.100); Δ +0.051 [-0.021, +0.125] | 0.743 [0.630, 0.822] (t 9.164, FPR 0.100); Δ -0.106 [-0.190, -0.059] |
| 15% | 0.910 [0.867, 0.946] (t 4.68, FPR 0.149) | 0.715 [0.595, 0.843] (t 0.2278, FPR 0.150); Δ -0.195 [-0.288, -0.091] | 0.739 [0.621, 0.853] (t 0.2963, FPR 0.150); Δ -0.171 [-0.264, -0.079] | 0.925 [0.885, 0.957] (t 0.08355, FPR 0.150); Δ +0.015 [-0.026, +0.057] | 0.802 [0.729, 0.879] (t 7.77, FPR 0.149); Δ -0.109 [-0.159, -0.054] |
| 20% | 0.938 [0.905, 0.962] (t 3.809, FPR 0.200) | 0.798 [0.671, 0.875] (t 0.1754, FPR 0.199); Δ -0.140 [-0.245, -0.074] | 0.810 [0.696, 0.909] (t 0.2449, FPR 0.200); Δ -0.128 [-0.224, -0.042] | 0.939 [0.908, 0.969] (t 0.07228, FPR 0.200); Δ +0.001 [-0.027, +0.034] | 0.868 [0.793, 0.918] (t 6.727, FPR 0.200); Δ -0.070 [-0.125, -0.036] |

#### chromatic m, unweighted — 1115 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.926 [0.904, 0.947] | — | +0.052 [+0.034, +0.073] | 0.735 [0.673, 0.801] | — | +0.165 [+0.100, +0.243] |
| D(0.06), segment max | 0.874 [0.836, 0.910] | -0.052 [-0.073, -0.034] | — | 0.571 [0.449, 0.689] | -0.165 [-0.243, -0.100] | — |
| D(0.06) at the crossing pixel | 0.933 [0.912, 0.952] | +0.007 [+0.002, +0.011] | +0.059 [+0.037, +0.083] | 0.750 [0.688, 0.817] | +0.014 [-0.004, +0.033] | +0.179 [+0.106, +0.269] |
| S_A = d⊥ (scale-4 step) | 0.810 [0.751, 0.861] | -0.116 [-0.160, -0.077] | -0.064 [-0.101, -0.029] | 0.470 [0.316, 0.618] | -0.265 [-0.387, -0.152] | -0.100 [-0.169, -0.012] |
| S_A_seg = max d⊥ along the segment | 0.839 [0.785, 0.887] | -0.086 [-0.127, -0.051] | -0.034 [-0.066, -0.005] | 0.468 [0.326, 0.617] | -0.268 [-0.373, -0.160] | -0.103 [-0.164, -0.021] |
| θ | 0.940 [0.902, 0.967] | +0.014 [-0.017, +0.039] | +0.066 [+0.042, +0.097] | 0.783 [0.607, 0.888] | +0.047 [-0.100, +0.155] | +0.212 [+0.126, +0.302] |
| D(0.03) | 0.903 [0.875, 0.929] | -0.023 [-0.030, -0.017] | +0.029 [+0.014, +0.046] | 0.675 [0.606, 0.752] | -0.060 [-0.074, -0.044] | +0.104 [+0.043, +0.179] |
| D(0) | 0.862 [0.827, 0.897] | -0.064 [-0.080, -0.048] | -0.011 [-0.028, +0.008] | 0.603 [0.531, 0.685] | -0.132 [-0.158, -0.104] | +0.032 [-0.034, +0.110] |
| z (Study 1b) | 0.679 [0.591, 0.762] | -0.247 [-0.329, -0.167] | -0.195 [-0.273, -0.118] | 0.431 [0.309, 0.553] | -0.304 [-0.427, -0.184] | -0.139 [-0.292, -0.000] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.377 [0.290, 0.491] (t 15.6, FPR 0.010) | 0.072 [0.027, 0.328] (t 1.078, FPR 0.010); Δ -0.305 [-0.372, -0.084] | 0.072 [0.025, 0.306] (t 1.211, FPR 0.010); Δ -0.305 [-0.379, -0.088] | 0.173 [0.129, 0.727] (t 0.7402, FPR 0.010); Δ -0.204 [-0.259, +0.347] | 0.107 [0.063, 0.353] (t 31.7, FPR 0.010); Δ -0.270 [-0.341, -0.046] |
| 2% | 0.476 [0.376, 0.587] (t 12.23, FPR 0.020) | 0.142 [0.040, 0.405] (t 0.8374, FPR 0.020); Δ -0.335 [-0.442, -0.106] | 0.149 [0.045, 0.401] (t 0.9199, FPR 0.020); Δ -0.327 [-0.440, -0.106] | 0.274 [0.156, 0.819] (t 0.5866, FPR 0.020); Δ -0.203 [-0.327, +0.356] | 0.228 [0.092, 0.457] (t 21.53, FPR 0.020); Δ -0.248 [-0.384, -0.084] |
| 5% | 0.634 [0.551, 0.751] (t 8.539, FPR 0.050) | 0.354 [0.123, 0.535] (t 0.4147, FPR 0.050); Δ -0.280 [-0.486, -0.140] | 0.362 [0.150, 0.521] (t 0.5042, FPR 0.050); Δ -0.272 [-0.460, -0.154] | 0.797 [0.221, 0.891] (t 0.2009, FPR 0.050); Δ +0.163 [-0.387, +0.272] | 0.456 [0.248, 0.606] (t 13.65, FPR 0.050); Δ -0.178 [-0.357, -0.090] |
| 10% | 0.804 [0.730, 0.875] (t 5.84, FPR 0.100) | 0.511 [0.332, 0.671] (t 0.2637, FPR 0.100); Δ -0.292 [-0.425, -0.173] | 0.507 [0.344, 0.662] (t 0.3393, FPR 0.100); Δ -0.297 [-0.417, -0.186] | 0.881 [0.764, 0.927] (t 0.1304, FPR 0.100); Δ +0.077 [-0.006, +0.141] | 0.632 [0.479, 0.743] (t 9.312, FPR 0.100); Δ -0.171 [-0.276, -0.109] |
| 15% | 0.867 [0.819, 0.918] (t 4.504, FPR 0.150) | 0.638 [0.459, 0.752] (t 0.1946, FPR 0.150); Δ -0.230 [-0.370, -0.144] | 0.620 [0.468, 0.765] (t 0.2699, FPR 0.150); Δ -0.248 [-0.370, -0.134] | 0.914 [0.865, 0.947] (t 0.09994, FPR 0.150); Δ +0.047 [+0.002, +0.084] | 0.740 [0.634, 0.832] (t 7.539, FPR 0.150); Δ -0.127 [-0.200, -0.075] |
| 20% | 0.903 [0.860, 0.939] (t 3.672, FPR 0.200) | 0.713 [0.576, 0.801] (t 0.1572, FPR 0.200); Δ -0.190 [-0.301, -0.119] | 0.725 [0.575, 0.840] (t 0.2172, FPR 0.200); Δ -0.178 [-0.300, -0.083] | 0.932 [0.901, 0.961] (t 0.08186, FPR 0.200); Δ +0.029 [-0.002, +0.063] | 0.810 [0.733, 0.887] (t 6.496, FPR 0.200); Δ -0.093 [-0.138, -0.046] |

#### lightness-like m, |s(4)|-weighted — 1191 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.731 [0.669, 0.800] | — | +0.096 [+0.064, +0.128] | 0.333 [0.249, 0.446] | — | +0.106 [+0.068, +0.156] |
| D(0.06), segment max | 0.634 [0.560, 0.721] | -0.096 [-0.128, -0.064] | — | 0.227 [0.153, 0.317] | -0.106 [-0.156, -0.068] | — |
| D(0.06) at the crossing pixel | 0.741 [0.672, 0.812] | +0.010 [-0.009, +0.029] | +0.106 [+0.066, +0.148] | 0.366 [0.283, 0.475] | +0.033 [+0.015, +0.058] | +0.139 [+0.089, +0.201] |
| S_A = d⊥ (scale-4 step) | 0.687 [0.614, 0.750] | -0.044 [-0.101, +0.008] | +0.052 [-0.030, +0.129] | 0.226 [0.123, 0.380] | -0.107 [-0.186, +0.003] | -0.001 [-0.088, +0.123] |
| S_A_seg = max d⊥ along the segment | 0.669 [0.596, 0.741] | -0.062 [-0.113, -0.015] | +0.035 [-0.035, +0.102] | 0.178 [0.098, 0.316] | -0.155 [-0.214, -0.066] | -0.048 [-0.108, +0.052] |
| θ | 0.756 [0.693, 0.826] | +0.026 [-0.016, +0.064] | +0.122 [+0.056, +0.184] | 0.336 [0.232, 0.470] | +0.003 [-0.054, +0.068] | +0.110 [+0.047, +0.199] |
| D(0.03) | 0.746 [0.691, 0.800] | +0.015 [-0.020, +0.052] | +0.112 [+0.054, +0.172] | 0.333 [0.250, 0.445] | -0.000 [-0.025, +0.039] | +0.106 [+0.059, +0.170] |
| D(0) | 0.720 [0.662, 0.776] | -0.010 [-0.065, +0.043] | +0.086 [+0.015, +0.160] | 0.331 [0.252, 0.428] | -0.002 [-0.053, +0.060] | +0.104 [+0.049, +0.173] |
| z (Study 1b) | 0.751 [0.675, 0.809] | +0.020 [-0.070, +0.096] | +0.116 [+0.003, +0.215] | 0.360 [0.233, 0.495] | +0.027 [-0.094, +0.144] | +0.133 [-0.008, +0.273] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.059 [0.035, 0.111] (t 16.56, FPR 0.010) | 0.004 [0.000, 0.056] (t 0.9981, FPR 0.010); Δ -0.055 [-0.093, -0.011] | 0.001 [0.000, 0.040] (t 1.183, FPR 0.010); Δ -0.058 [-0.101, -0.023] | 0.001 [0.000, 0.092] (t 0.6342, FPR 0.010); Δ -0.058 [-0.098, +0.028] | 0.016 [0.003, 0.068] (t 24.41, FPR 0.010); Δ -0.043 [-0.091, +0.003] |
| 2% | 0.091 [0.057, 0.183] (t 13.16, FPR 0.020) | 0.022 [0.000, 0.112] (t 0.6718, FPR 0.020); Δ -0.069 [-0.129, -0.002] | 0.019 [0.000, 0.088] (t 0.7292, FPR 0.020); Δ -0.072 [-0.138, -0.019] | 0.024 [0.000, 0.189] (t 0.2758, FPR 0.020); Δ -0.067 [-0.130, +0.075] | 0.046 [0.008, 0.108] (t 19.38, FPR 0.020); Δ -0.045 [-0.113, -0.004] |
| 5% | 0.228 [0.155, 0.340] (t 8.633, FPR 0.049) | 0.088 [0.029, 0.244] (t 0.4291, FPR 0.049); Δ -0.139 [-0.196, -0.036] | 0.086 [0.021, 0.175] (t 0.4896, FPR 0.050); Δ -0.141 [-0.218, -0.086] | 0.211 [0.031, 0.365] (t 0.1483, FPR 0.050); Δ -0.017 [-0.177, +0.094] | 0.126 [0.058, 0.223] (t 13.09, FPR 0.050); Δ -0.101 [-0.176, -0.040] |
| 10% | 0.359 [0.262, 0.500] (t 6.227, FPR 0.099) | 0.206 [0.113, 0.433] (t 0.2959, FPR 0.100); Δ -0.153 [-0.228, +0.009] | 0.171 [0.085, 0.329] (t 0.3681, FPR 0.100); Δ -0.188 [-0.264, -0.098] | 0.411 [0.256, 0.559] (t 0.1015, FPR 0.100); Δ +0.052 [-0.048, +0.118] | 0.260 [0.161, 0.364] (t 9.164, FPR 0.100); Δ -0.099 [-0.189, -0.051] |
| 15% | 0.460 [0.341, 0.596] (t 4.68, FPR 0.149) | 0.357 [0.186, 0.543] (t 0.2278, FPR 0.150); Δ -0.103 [-0.241, +0.060] | 0.273 [0.155, 0.478] (t 0.2963, FPR 0.150); Δ -0.187 [-0.277, -0.029] | 0.481 [0.358, 0.627] (t 0.08355, FPR 0.150); Δ +0.021 [-0.046, +0.096] | 0.321 [0.231, 0.448] (t 7.77, FPR 0.149); Δ -0.139 [-0.205, -0.067] |
| 20% | 0.534 [0.409, 0.661] (t 3.809, FPR 0.200) | 0.484 [0.274, 0.621] (t 0.1754, FPR 0.199); Δ -0.051 [-0.213, +0.084] | 0.401 [0.222, 0.587] (t 0.2449, FPR 0.200); Δ -0.133 [-0.262, +0.031] | 0.523 [0.406, 0.691] (t 0.07228, FPR 0.200); Δ -0.012 [-0.068, +0.100] | 0.385 [0.280, 0.516] (t 6.727, FPR 0.200); Δ -0.149 [-0.209, -0.075] |

#### lightness-like m, unweighted — 1191 m vs 2701 i/b on 46 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.705 [0.653, 0.762] | — | +0.101 [+0.078, +0.126] | 0.285 [0.213, 0.375] | — | +0.111 [+0.079, +0.149] |
| D(0.06), segment max | 0.604 [0.540, 0.674] | -0.101 [-0.126, -0.078] | — | 0.174 [0.104, 0.258] | -0.111 [-0.149, -0.079] | — |
| D(0.06) at the crossing pixel | 0.721 [0.669, 0.774] | +0.015 [-0.001, +0.031] | +0.116 [+0.085, +0.150] | 0.319 [0.252, 0.402] | +0.033 [+0.011, +0.057] | +0.144 [+0.097, +0.191] |
| S_A = d⊥ (scale-4 step) | 0.593 [0.523, 0.662] | -0.113 [-0.154, -0.073] | -0.011 [-0.062, +0.036] | 0.166 [0.070, 0.273] | -0.120 [-0.185, -0.052] | -0.009 [-0.075, +0.063] |
| S_A_seg = max d⊥ along the segment | 0.583 [0.507, 0.661] | -0.123 [-0.168, -0.081] | -0.021 [-0.067, +0.022] | 0.131 [0.055, 0.236] | -0.154 [-0.208, -0.096] | -0.043 [-0.092, +0.019] |
| θ | 0.749 [0.687, 0.805] | +0.044 [+0.006, +0.079] | +0.145 [+0.093, +0.199] | 0.323 [0.184, 0.445] | +0.038 [-0.057, +0.118] | +0.149 [+0.064, +0.233] |
| D(0.03) | 0.691 [0.634, 0.749] | -0.015 [-0.037, +0.011] | +0.087 [+0.056, +0.122] | 0.273 [0.202, 0.360] | -0.012 [-0.029, +0.006] | +0.099 [+0.063, +0.137] |
| D(0) | 0.640 [0.578, 0.704] | -0.066 [-0.103, -0.025] | +0.036 [-0.003, +0.081] | 0.255 [0.187, 0.336] | -0.030 [-0.065, +0.003] | +0.081 [+0.040, +0.121] |
| z (Study 1b) | 0.704 [0.649, 0.755] | -0.001 [-0.064, +0.051] | +0.100 [+0.021, +0.167] | 0.305 [0.213, 0.407] | +0.020 [-0.068, +0.103] | +0.131 [+0.026, +0.234] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.046 [0.024, 0.073] (t 15.6, FPR 0.010) | 0.001 [0.000, 0.031] (t 1.078, FPR 0.010); Δ -0.045 [-0.062, -0.011] | 0.001 [0.000, 0.024] (t 1.211, FPR 0.010); Δ -0.045 [-0.064, -0.017] | 0.007 [0.003, 0.067] (t 0.7402, FPR 0.010); Δ -0.039 [-0.055, +0.017] | 0.004 [0.002, 0.048] (t 31.7, FPR 0.010); Δ -0.042 [-0.059, -0.004] |
| 2% | 0.071 [0.042, 0.121] (t 12.23, FPR 0.020) | 0.003 [0.000, 0.063] (t 0.8374, FPR 0.020); Δ -0.068 [-0.099, -0.018] | 0.003 [0.000, 0.046] (t 0.9199, FPR 0.020); Δ -0.068 [-0.102, -0.027] | 0.013 [0.003, 0.165] (t 0.5866, FPR 0.020); Δ -0.058 [-0.090, +0.072] | 0.019 [0.004, 0.076] (t 21.53, FPR 0.020); Δ -0.052 [-0.085, -0.015] |
| 5% | 0.165 [0.116, 0.254] (t 8.539, FPR 0.050) | 0.048 [0.001, 0.162] (t 0.4147, FPR 0.050); Δ -0.117 [-0.173, -0.039] | 0.042 [0.002, 0.113] (t 0.5042, FPR 0.050); Δ -0.123 [-0.181, -0.073] | 0.155 [0.008, 0.330] (t 0.2009, FPR 0.050); Δ -0.009 [-0.149, +0.127] | 0.075 [0.021, 0.164] (t 13.65, FPR 0.050); Δ -0.090 [-0.139, -0.041] |
| 10% | 0.306 [0.221, 0.421] (t 5.84, FPR 0.100) | 0.149 [0.044, 0.308] (t 0.2637, FPR 0.100); Δ -0.156 [-0.234, -0.054] | 0.119 [0.037, 0.238] (t 0.3393, FPR 0.100); Δ -0.186 [-0.260, -0.122] | 0.359 [0.137, 0.520] (t 0.1304, FPR 0.100); Δ +0.053 [-0.120, +0.157] | 0.196 [0.084, 0.284] (t 9.312, FPR 0.100); Δ -0.110 [-0.191, -0.070] |
| 15% | 0.407 [0.310, 0.528] (t 4.504, FPR 0.150) | 0.275 [0.124, 0.399] (t 0.1946, FPR 0.150); Δ -0.132 [-0.241, -0.048] | 0.205 [0.099, 0.370] (t 0.2699, FPR 0.150); Δ -0.202 [-0.277, -0.100] | 0.498 [0.337, 0.617] (t 0.09994, FPR 0.150); Δ +0.091 [-0.014, +0.165] | 0.264 [0.178, 0.369] (t 7.539, FPR 0.150); Δ -0.143 [-0.204, -0.089] |
| 20% | 0.492 [0.381, 0.596] (t 3.672, FPR 0.200) | 0.362 [0.218, 0.467] (t 0.1572, FPR 0.200); Δ -0.130 [-0.227, -0.044] | 0.324 [0.163, 0.468] (t 0.2172, FPR 0.200); Δ -0.168 [-0.262, -0.070] | 0.570 [0.457, 0.676] (t 0.08186, FPR 0.200); Δ +0.078 [-0.001, +0.163] | 0.331 [0.241, 0.454] (t 6.496, FPR 0.200); Δ -0.161 [-0.198, -0.095] |

#### pooled without adke_neel_037, |s(4)|-weighted — 2278 m vs 2686 i/b on 45 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.805 [0.759, 0.854] | — | +0.077 [+0.054, +0.102] | 0.491 [0.419, 0.580] | — | +0.116 [+0.077, +0.165] |
| D(0.06), segment max | 0.728 [0.669, 0.791] | -0.077 [-0.102, -0.054] | — | 0.375 [0.309, 0.453] | -0.116 [-0.165, -0.077] | — |
| D(0.06) at the crossing pixel | 0.813 [0.760, 0.861] | +0.008 [-0.006, +0.020] | +0.085 [+0.057, +0.113] | 0.512 [0.440, 0.598] | +0.022 [+0.006, +0.040] | +0.137 [+0.089, +0.192] |
| S_A = d⊥ (scale-4 step) | 0.748 [0.699, 0.798] | -0.057 [-0.100, -0.013] | +0.020 [-0.036, +0.080] | 0.349 [0.250, 0.486] | -0.141 [-0.226, -0.035] | -0.026 [-0.104, +0.089] |
| S_A_seg = max d⊥ along the segment | 0.747 [0.694, 0.799] | -0.058 [-0.099, -0.021] | +0.019 [-0.030, +0.070] | 0.324 [0.246, 0.447] | -0.167 [-0.231, -0.082] | -0.051 [-0.105, +0.041] |
| θ | 0.824 [0.775, 0.873] | +0.019 [-0.011, +0.048] | +0.096 [+0.051, +0.143] | 0.507 [0.407, 0.615] | +0.017 [-0.052, +0.084] | +0.132 [+0.071, +0.210] |
| D(0.03) | 0.809 [0.773, 0.847] | +0.003 [-0.020, +0.032] | +0.081 [+0.042, +0.127] | 0.470 [0.402, 0.559] | -0.021 [-0.042, +0.013] | +0.095 [+0.051, +0.148] |
| D(0) | 0.781 [0.744, 0.820] | -0.025 [-0.062, +0.016] | +0.053 [+0.004, +0.108] | 0.444 [0.384, 0.525] | -0.047 [-0.089, +0.005] | +0.069 [+0.020, +0.131] |
| z (Study 1b) | 0.738 [0.670, 0.795] | -0.067 [-0.144, +0.002] | +0.010 [-0.083, +0.099] | 0.396 [0.274, 0.523] | -0.095 [-0.211, +0.028] | +0.021 [-0.115, +0.160] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.185 [0.137, 0.269] (t 16.56, FPR 0.010) | 0.046 [0.020, 0.176] (t 0.9981, FPR 0.010); Δ -0.139 [-0.205, -0.024] | 0.036 [0.018, 0.153] (t 1.183, FPR 0.010); Δ -0.150 [-0.214, -0.034] | 0.051 [0.028, 0.329] (t 0.6342, FPR 0.010); Δ -0.135 [-0.199, +0.143] | 0.093 [0.037, 0.178] (t 24.41, FPR 0.010); Δ -0.092 [-0.181, -0.010] |
| 2% | 0.248 [0.183, 0.344] (t 13.2, FPR 0.020) | 0.115 [0.036, 0.243] (t 0.6718, FPR 0.020); Δ -0.133 [-0.242, -0.015] | 0.124 [0.035, 0.226] (t 0.7292, FPR 0.020); Δ -0.124 [-0.247, -0.027] | 0.239 [0.040, 0.425] (t 0.2758, FPR 0.020); Δ -0.009 [-0.243, +0.162] | 0.154 [0.076, 0.248] (t 19.38, FPR 0.020); Δ -0.094 [-0.190, -0.023] |
| 5% | 0.397 [0.324, 0.494] (t 8.633, FPR 0.050) | 0.231 [0.138, 0.379] (t 0.4291, FPR 0.050); Δ -0.165 [-0.248, -0.057] | 0.242 [0.143, 0.333] (t 0.4866, FPR 0.049); Δ -0.154 [-0.249, -0.089] | 0.433 [0.266, 0.555] (t 0.1482, FPR 0.050); Δ +0.036 [-0.127, +0.136] | 0.280 [0.193, 0.375] (t 13.09, FPR 0.050); Δ -0.117 [-0.195, -0.054] |
| 10% | 0.527 [0.448, 0.637] (t 6.227, FPR 0.100) | 0.354 [0.263, 0.541] (t 0.2959, FPR 0.100); Δ -0.173 [-0.254, -0.029] | 0.334 [0.257, 0.472] (t 0.368, FPR 0.100); Δ -0.194 [-0.263, -0.106] | 0.583 [0.475, 0.690] (t 0.1012, FPR 0.100); Δ +0.056 [-0.022, +0.109] | 0.420 [0.336, 0.499] (t 9.188, FPR 0.100); Δ -0.107 [-0.187, -0.062] |
| 15% | 0.615 [0.524, 0.713] (t 4.68, FPR 0.149) | 0.485 [0.339, 0.634] (t 0.2269, FPR 0.150); Δ -0.130 [-0.251, +0.008] | 0.433 [0.333, 0.599] (t 0.2951, FPR 0.150); Δ -0.182 [-0.262, -0.043] | 0.637 [0.538, 0.743] (t 0.08331, FPR 0.150); Δ +0.021 [-0.029, +0.073] | 0.484 [0.412, 0.580] (t 7.77, FPR 0.150); Δ -0.131 [-0.184, -0.071] |
| 20% | 0.674 [0.579, 0.764] (t 3.809, FPR 0.200) | 0.593 [0.423, 0.697] (t 0.1749, FPR 0.200); Δ -0.080 [-0.219, +0.027] | 0.542 [0.400, 0.692] (t 0.2447, FPR 0.200); Δ -0.132 [-0.240, +0.004] | 0.669 [0.576, 0.787] (t 0.072, FPR 0.199); Δ -0.005 [-0.044, +0.078] | 0.551 [0.463, 0.650] (t 6.73, FPR 0.200); Δ -0.122 [-0.171, -0.071] |

#### pooled without adke_neel_037, unweighted — 2278 m vs 2686 i/b on 45 images

| statistic | AUC | ΔAUC vs D(0.06) zone max | ΔAUC vs D(0.06) segment max | pAUC | ΔpAUC vs zone max | ΔpAUC vs segment max |
|---|---|---|---|---|---|---|
| D(0.06) = stored fine_D (current) | 0.810 [0.773, 0.846] | — | +0.079 [+0.062, +0.098] | 0.496 [0.435, 0.562] | — | +0.139 [+0.096, +0.189] |
| D(0.06), segment max | 0.731 [0.681, 0.780] | -0.079 [-0.098, -0.062] | — | 0.357 [0.275, 0.442] | -0.139 [-0.189, -0.096] | — |
| D(0.06) at the crossing pixel | 0.821 [0.784, 0.856] | +0.011 [+0.001, +0.021] | +0.090 [+0.067, +0.115] | 0.520 [0.459, 0.587] | +0.024 [+0.006, +0.042] | +0.163 [+0.109, +0.224] |
| S_A = d⊥ (scale-4 step) | 0.694 [0.640, 0.745] | -0.116 [-0.155, -0.080] | -0.037 [-0.072, +0.000] | 0.304 [0.195, 0.420] | -0.191 [-0.283, -0.101] | -0.052 [-0.118, +0.025] |
| S_A_seg = max d⊥ along the segment | 0.704 [0.645, 0.758] | -0.106 [-0.145, -0.071] | -0.027 [-0.061, +0.006] | 0.286 [0.195, 0.398] | -0.209 [-0.283, -0.125] | -0.071 [-0.119, +0.002] |
| θ | 0.840 [0.798, 0.879] | +0.031 [+0.001, +0.057] | +0.110 [+0.074, +0.147] | 0.541 [0.402, 0.651] | +0.046 [-0.066, +0.130] | +0.185 [+0.110, +0.258] |
| D(0.03) | 0.790 [0.750, 0.830] | -0.019 [-0.033, -0.004] | +0.059 [+0.039, +0.082] | 0.460 [0.399, 0.529] | -0.036 [-0.050, -0.019] | +0.103 [+0.060, +0.148] |
| D(0) | 0.744 [0.698, 0.789] | -0.066 [-0.089, -0.041] | +0.013 [-0.012, +0.040] | 0.415 [0.359, 0.481] | -0.081 [-0.107, -0.051] | +0.058 [+0.013, +0.105] |
| z (Study 1b) | 0.688 [0.627, 0.744] | -0.122 [-0.181, -0.063] | -0.043 [-0.110, +0.024] | 0.360 [0.264, 0.468] | -0.136 [-0.224, -0.041] | +0.003 [-0.108, +0.114] |

Pointwise m catch at matched i/b flag rates (95% image-bootstrap CIs; threshold re-solved per replicate):

| i/b flag rate | D(0.06) = stored fine_D (current): m catch | S_A = d⊥ (scale-4 step): m catch (Δ vs D(0.06)) | S_A_seg = max d⊥ along the segment: m catch (Δ vs D(0.06)) | θ: m catch (Δ vs D(0.06)) | D(0.06), segment max: m catch (Δ vs D(0.06)) |
|---|---|---|---|---|---|
| 1% | 0.195 [0.141, 0.251] (t 15.78, FPR 0.010) | 0.022 [0.011, 0.146] (t 1.078, FPR 0.010); Δ -0.173 [-0.214, -0.046] | 0.023 [0.011, 0.134] (t 1.215, FPR 0.010); Δ -0.172 [-0.216, -0.053] | 0.076 [0.060, 0.361] (t 0.7418, FPR 0.010); Δ -0.119 [-0.151, +0.171] | 0.046 [0.029, 0.167] (t 32.12, FPR 0.010); Δ -0.149 [-0.189, -0.024] |
| 2% | 0.255 [0.200, 0.323] (t 12.33, FPR 0.020) | 0.058 [0.016, 0.196] (t 0.8381, FPR 0.020); Δ -0.198 [-0.264, -0.056] | 0.059 [0.019, 0.189] (t 0.9264, FPR 0.020); Δ -0.196 [-0.262, -0.066] | 0.128 [0.074, 0.467] (t 0.5893, FPR 0.020); Δ -0.127 [-0.197, +0.199] | 0.107 [0.045, 0.231] (t 21.89, FPR 0.020); Δ -0.148 [-0.226, -0.049] |
| 5% | 0.382 [0.327, 0.473] (t 8.562, FPR 0.050) | 0.187 [0.058, 0.316] (t 0.4157, FPR 0.050); Δ -0.196 [-0.319, -0.088] | 0.189 [0.071, 0.282] (t 0.4987, FPR 0.050); Δ -0.194 [-0.309, -0.114] | 0.457 [0.112, 0.595] (t 0.2021, FPR 0.050); Δ +0.074 [-0.261, +0.188] | 0.246 [0.134, 0.347] (t 13.72, FPR 0.050); Δ -0.137 [-0.238, -0.067] |
| 10% | 0.540 [0.466, 0.626] (t 5.859, FPR 0.099) | 0.314 [0.198, 0.465] (t 0.2654, FPR 0.100); Δ -0.226 [-0.322, -0.111] | 0.299 [0.198, 0.419] (t 0.3383, FPR 0.100); Δ -0.241 [-0.324, -0.153] | 0.608 [0.463, 0.713] (t 0.1296, FPR 0.100); Δ +0.068 [-0.043, +0.143] | 0.397 [0.283, 0.478] (t 9.367, FPR 0.100); Δ -0.142 [-0.223, -0.095] |
| 15% | 0.625 [0.552, 0.704] (t 4.508, FPR 0.150) | 0.444 [0.298, 0.550] (t 0.1946, FPR 0.150); Δ -0.181 [-0.299, -0.095] | 0.400 [0.295, 0.540] (t 0.2686, FPR 0.150); Δ -0.225 [-0.311, -0.119] | 0.698 [0.607, 0.768] (t 0.09871, FPR 0.150); Δ +0.074 [+0.010, +0.125] | 0.485 [0.400, 0.572] (t 7.582, FPR 0.150); Δ -0.140 [-0.188, -0.096] |
| 20% | 0.687 [0.609, 0.754] (t 3.672, FPR 0.200) | 0.528 [0.403, 0.610] (t 0.1567, FPR 0.200); Δ -0.158 [-0.255, -0.084] | 0.512 [0.375, 0.630] (t 0.2166, FPR 0.200); Δ -0.174 [-0.277, -0.080] | 0.744 [0.677, 0.808] (t 0.08142, FPR 0.200); Δ +0.058 [+0.011, +0.115] | 0.556 [0.476, 0.646] (t 6.5, FPR 0.200); Δ -0.130 [-0.164, -0.084] |

#### ROC crossings (pooled, |s(4)|-weighted; FPR grid 0.005; point-estimate curves)

- **S_A = d⊥ (scale-4 step) − D(0.06):** crossings at FPR none; difference range -0.176 to -0.001; pointwise band entirely above 0 at FPR none; entirely below 0 at FPR 0.005–0.140, 0.610, 0.620–0.990 (104 of 201 grid points).
- **S_A_seg = max d⊥ along the segment − D(0.06):** crossings at FPR none; difference range -0.200 to -0.000; pointwise band entirely above 0 at FPR none; entirely below 0 at FPR 0.005–0.195, 0.585–0.905, 0.920 (105 of 201 grid points).
- **θ − D(0.06):** crossings at FPR 0.025, 0.195, 0.220, 0.875, 0.890, 0.910; difference range -0.133 to +0.061; pointwise band entirely above 0 at FPR 0.600–0.620 (5 of 201 grid points); entirely below 0 at FPR none.

## Phase 2: detector level

The incumbent-allowance arms (2.1) are run by `dperp/p2.py`:
- Base material: `study1/material_u1.material_h29(img, isd, α)`, with α replaced in both the fine and the coarse pass.
- Then the working default's own steps: frozen H35-SB (its α stays 0.06), subtraction at 2 px, soft map 2 / 1.
- **Parity:** the α = 0.06 arm equals the working default on all 46 images (illumination, material and base
  material).
- Metrics are measured against the working default, |s(4)|-weighted, with a 95% image bootstrap. Pass/fail is
  primary; continuous is the required secondary.

### 2.1 Incumbent shadow-allowance ablation (not a test of Maxwell's cue)

Owner ruling (Phase 2 review): Maxwell's cue is the absolute ISD-perpendicular distance d⊥ alone (S_A), and α is irrelevant to it. These two arms vary the incumbent detector's shadow allowance α (both passes, existing thresholds) against the working default. Pre-specified outcome:

- **α = 0:** pass/fail D(0.25) −0.072 [−0.107, −0.042] — **not adopted** at λ = 0.25.
- **α = 0.03:** pass/fail D(0.25) −0.009 [−0.026, +0.008] — **not adopted** at λ = 0.25.

Per-arm data: `outputs/dperp/p2_a0.json`, `outputs/dperp/p2_a003.json`.

### 2.2 Exploratory grids as first shown (superseded by the Phase 2 review: see 2.3)

**θ as a channel is post hoc, selected from Phase 1, and not adoption-eligible on dev alone.**

**Grids.** Each threshold is where 1 / 2 / 5 / 10 / 15 / 20% of the |s(4)|-weighted i/b pairs exceed the statistic,
pooled over the 46, in absolute units (`outputs/dperp/p2_grids.json`).

| i/b rate | S_A (log-RGB) | θ (rad) | current D(0.06) (re-tuned baseline) |
|---|---|---|---|
| 1% | 0.99812 | 0.63421 | 16.562 |
| 2% | 0.67179 | 0.27579 | 13.164 |
| 5% | 0.42905 | 0.14834 | 8.6328 |
| 10% | 0.29592 | 0.10154 | 6.2266 |
| 15% | 0.22779 | 0.083549 | 4.6797 |
| 20% | 0.17543 | 0.072277 | 3.8086 |
| *(frozen)* | — | — | *2 (flags 43.2% of i/b pairs at pair level)* |

**Proposed channel definitions** (owner to confirm):
- **Per-pixel statistic**, on raw step pixels x:
  - n(x) = the unit normal of the σ-4 log-luma gradient;
  - Δ(x) = the σ-4 log channels at x + 8n minus x − 8n (the same sampler and scale as the pair Δ);
  - û(x) = the ISD map at x;
  - S_A(x) = d⊥, θ(x) = atan2(d⊥, |d∥|).
- **REPLACE:** base material = {raw pixels with S(x) > t}, with 8-connected pieces < 10 px dropped (the detector's
  min_len). **OR:** base material = H29 material ∪ that set. Then the working default's frozen H35-SB, subtraction
  at 2 px, and the soft map.
- **Re-tuned current:** H29 with its fine-pass threshold (fine D after NMS > lo) set to t. The coarse gate and the H29
  skip are unchanged.
- **Selection:** leave-one-image-out over the 6 grid values per family, by pooled pass/fail D(0.25) vs the working
  default on the other 45. The out-of-sample D(0.25) is pooled over the held-out images. A nested image bootstrap
  (2000 draws) redoes the selection in every replicate.
- **Cost:** 5 families × 6 thresholds = 30 arm runs (+1 if t = 2 is added), about an hour.

**Flags for the owner:**
1. **The re-tuned grid never contains the frozen point.** At pair level the frozen threshold 2 flags 43% of i/b
   pairs, so the 1–20% grid (3.8–16.6) is entirely stricter: every grid arm has less material than the frozen
   default. Proposal: add t = 2 as a seventh grid member of that family only, so LOIO can choose the frozen
   threshold.
2. **Pair-level rates are not pipeline rates.** The frozen detector flags 43% of i/b pairs at fine level, but the
   pipeline loses only 7% recall, because the coarse gate, NMS and length do the rest. REPLACE channels have no
   coarse gate, so their pipeline recall cost should be close to their pair rate.

### 2.3 Maxwell's cue as a detector channel (owner's Phase 2 review)

Design: `dperp/p2x.py` docstring and DECISIONS.md 2026-11-20 (Phase 2 review), both recorded before the run.
- The extended grids (|s(4)|-weighted i/b pair rates 1–43%) were shown before the run.
- **Parity:** the re-tuned family at t = 2 equals the working default on all 46 images (material and illumination).
- **Selection:** leave-one-image-out (LOIO) by pass/fail D(0.25). The out-of-sample D comes from a nested image
  bootstrap (2000 draws, selection redone per replicate).
- **"Selected on dev"** marks the threshold picked on all 46 images.

#### Reading

- **Primary: S_A REPLACE is not adopted.**
  - Out-of-sample pass/fail D(0.25) **−0.022 [−0.044, −0.002]**; D(0.5) −0.085 [−0.112, −0.066]. Continuous
    D(0.25) −0.017 [−0.038, +0.002].
  - LOIO picks the 20% grid point (t = 0.175) for all 46 held-out images.
  - Against the re-tuned current statistic: −0.007 [−0.043, +0.007].
  - In-sample, D(0.25) is negative at all 8 grid points. The CI excludes 0 at 7 of them (at 20% the upper bound is
    +0.0005).
- **Secondary: S_A OR is not adopted.**
  - Out-of-sample D(0.25) **−0.003 [−0.007, +0.002]**; D(0.5) −0.002 [−0.006, +0.005]. LOIO picks 10% for 41 of 46
    images.
  - Against the re-tuned current: +0.012 [−0.013, +0.015].
  - In-sample, D(0.25) lies between −0.0004 and −0.0075 at every grid point. The CI excludes 0 only at 43%.
- **Fair baseline: the re-tuned current statistic is not adopted either.**
  - Out-of-sample D(0.25) −0.014 [−0.017, +0.011]. LOIO picks the 5% point (t = 8.63) for 38 of 46 images.
  - In-sample, every grid point has D(0.25) within ±0.002 of 0, except the strictest two (−0.014, −0.010).
  - The frozen t = 2 (D = 0 by construction) is never selected.
- **θ (exploratory, post hoc from Phase 1, not adoption-eligible on dev alone).**
  - REPLACE out-of-sample −0.024 [−0.046, −0.004]. OR −0.002 [−0.003, +0.003].
  - In-sample, θ OR at 2% (t = 0.276) is the only grid arm of any family whose D(0.25) lower bound is above 0:
    +0.0009 [+0.0003, +0.0017]; D(0.5) +0.0018 [+0.0005, +0.0033]. θ OR at 10% also has a D(0.5) lower bound
    above 0: +0.0037 [+0.0003, +0.0072].
  - That arm is post hoc, in-sample and tiny, and it is not supported out of sample.
- **Why REPLACE fails: material volume.**
  - The pair-calibrated grid puts the S_A channel at 11k–144k base-material pixels over the 46 images, against
    882k for H29 (1–16%). θ is at 7k–158k.
  - So REPLACE mostly removes material. Recall rises (+0.04) but long-contour confusion rises far more (+0.25).
  - The confusion rises on both strata: lightness-like +0.20 to +0.27, chromatic +0.33 to +0.44.
  - The coarse confirmation is not misaligned. On taiwei_cui_083, 12% of S_A fine ridge pixels lie within 3 px of
    its coarse edges, against 15.5% of the incumbent's fine candidates.
  - S_A simply produces far fewer ridges above these thresholds (21k vs 95k fine-ridge pixels on that image), and has
    no D ≥ 8 skip to bypass the coarse gate.
  - Reaching H29's volume would need t below the lowest grid point (0.089), which is about the flat-surface d⊥ p90
    (0.086, Phase 1).
  - **[flag]** The test answers "S_A as default channel" only within the grid's volume range. A volume-matched
    point (t such that S_A REPLACE base material equals H29's) is not in the grid. That is the owner's call; not run.
- **[note] OR mode is not strictly monotone.** H35-SB runs on the union, so adding material changes its surface fits.
  For example, θ OR at 1% has Δrecall +0.0006.
- **adke_neel_037 changes nothing:** D(0.25) without it moves by ≤ 0.001 for every arm.
- **Breakdowns** (tables below): Δconfusion lightness-like vs chromatic, glossy vs non-glossy, recall by |d∥| tertile,
  and images with D(0.25) < 0, per arm; per image for the dev-selected arm of each S_A family and the baseline.

![D(0.25) and D(0.5) vs threshold](../outputs/dperp/fig/d025_vs_threshold.png)

*Figure: in-sample pass/fail D(0.25) and D(0.5) vs the working default for every grid arm, with 95%
image-bootstrap bands (`outputs/dperp/fig/d025_vs_threshold.png`; untracked, regenerate with `dperp/plots.py curves`).*

#### Out-of-sample (leave-one-image-out selection by pass/fail D(0.25); nested image bootstrap, 2000 draws)

| family | form | Δrecall | Δconfusion | D(0.25) | D(0.5) | D(0.25) − re-tuned | D(0.5) − re-tuned | outcome vs working default |
|---|---|---|---|---|---|---|---|---|
| S_A REPLACE (primary test of Maxwell's cue) | pass/fail | +0.0416 [+0.0147, +0.0747] | +0.2539 [+0.1977, +0.3313] | -0.0218 [-0.0440, -0.0020] | -0.0853 [-0.1122, -0.0659] | -0.0074 [-0.0434, +0.0073] | -0.0497 [-0.1069, -0.0304] | not adopted |
| S_A REPLACE (primary test of Maxwell's cue) | continuous | +0.0405 [+0.0152, +0.0708] | +0.2296 [+0.1773, +0.3015] | -0.0169 [-0.0379, +0.0020] | -0.0743 [-0.1012, -0.0560] | -0.0066 [-0.0376, +0.0064] | -0.0453 [-0.0948, -0.0271] | (secondary) |
| S_A OR (secondary: S_A added as a channel) | pass/fail | -0.0033 [-0.0078, +0.0000] | -0.0030 [-0.0165, +0.0000] | -0.0026 [-0.0069, +0.0018] | -0.0018 [-0.0063, +0.0054] | +0.0119 [-0.0134, +0.0149] | +0.0338 [-0.0034, +0.0443] | not adopted |
| S_A OR (secondary: S_A added as a channel) | continuous | -0.0033 [-0.0088, -0.0003] | -0.0029 [-0.0152, +0.0000] | -0.0026 [-0.0078, +0.0009] | -0.0019 [-0.0072, +0.0041] | +0.0078 [-0.0138, +0.0106] | +0.0272 [-0.0040, +0.0353] | (secondary) |
| θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone) | pass/fail | +0.0452 [+0.0162, +0.0780] | +0.2772 [+0.2122, +0.3502] | -0.0241 [-0.0463, -0.0041] | -0.0933 [-0.1192, -0.0726] | -0.0096 [-0.0455, +0.0043] | -0.0577 [-0.1140, -0.0394] | not adopted |
| θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone) | continuous | +0.0459 [+0.0179, +0.0766] | +0.2578 [+0.1959, +0.3251] | -0.0185 [-0.0406, +0.0013] | -0.0830 [-0.1088, -0.0627] | -0.0081 [-0.0401, +0.0058] | -0.0539 [-0.1038, -0.0355] | (secondary) |
| θ OR (exploratory, post hoc; not adoption-eligible on dev alone) | pass/fail | -0.0029 [-0.0045, +0.0000] | -0.0051 [-0.0164, +0.0000] | -0.0016 [-0.0032, +0.0029] | -0.0003 [-0.0025, +0.0067] | +0.0129 [-0.0119, +0.0167] | +0.0353 [-0.0012, +0.0460] | not adopted |
| θ OR (exploratory, post hoc; not adoption-eligible on dev alone) | continuous | -0.0024 [-0.0042, +0.0003] | -0.0033 [-0.0123, +0.0000] | -0.0016 [-0.0031, +0.0018] | -0.0008 [-0.0024, +0.0045] | +0.0088 [-0.0122, +0.0124] | +0.0283 [-0.0014, +0.0385] | (secondary) |
| Re-tuned current D(0.06), H29 fine threshold only (fair baseline) | pass/fail | +0.0067 [+0.0000, +0.0362] | +0.0847 [+0.0000, +0.1245] | -0.0145 [-0.0170, +0.0110] | -0.0356 [-0.0447, +0.0010] | — | — | not adopted |
| Re-tuned current D(0.06), H29 fine threshold only (fair baseline) | continuous | +0.0083 [+0.0000, +0.0349] | +0.0748 [+0.0000, +0.1122] | -0.0104 [-0.0127, +0.0113] | -0.0291 [-0.0370, +0.0008] | — | — | (secondary) |

Selections (LOIO: how often each grid point was chosen for a held-out image; full-46: the threshold chosen on all 46, **selected on dev**):

- **S_A REPLACE (primary test of Maxwell's cue):** LOIO picks 20% (t 0.1754): 46. Full-46 pick: 20% rate, t = 0.17543 (selected on dev).
- **S_A OR (secondary: S_A added as a channel):** LOIO picks 1% (t 0.9981): 2, 10% (t 0.2959): 41, 20% (t 0.1754): 3. Full-46 pick: 10% rate, t = 0.29592 (selected on dev).
- **θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone):** LOIO picks 5% (t 0.1483): 46. Full-46 pick: 5% rate, t = 0.14834 (selected on dev).
- **θ OR (exploratory, post hoc; not adoption-eligible on dev alone):** LOIO picks 2% (t 0.2758): 41, 5% (t 0.1483): 1, 10% (t 0.1015): 4. Full-46 pick: 2% rate, t = 0.27579 (selected on dev).
- **Re-tuned current D(0.06), H29 fine threshold only (fair baseline):** LOIO picks 5% (t 8.633): 38, 15% (t 4.68): 6, 20% (t 3.809): 1, 30% (t 2.828): 1. Full-46 pick: 5% rate, t = 8.6328 (selected on dev).

#### D(0.25) vs threshold (in-sample, every grid arm vs the working default; |s(4)|-weighted; 95% image bootstrap)

**S_A REPLACE (primary test of Maxwell's cue)**

| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |
|---|---|---|---|---|---|---|---|
| 1% | 0.99812 | +0.0486 [+0.0228, +0.0818] | +0.3323 [+0.2610, +0.4085] | -0.0345 [-0.0579, -0.0110] | -0.1175 [-0.1491, -0.0895] | -0.0266 [-0.0494, -0.0033] | -0.0343 [-0.0579, -0.0106] |
| 2% | 0.67179 | +0.0481 [+0.0223, +0.0812] | +0.3132 [+0.2449, +0.3871] | -0.0302 [-0.0529, -0.0074] | -0.1085 [-0.1371, -0.0820] | -0.0234 [-0.0456, -0.0003] | -0.0300 [-0.0527, -0.0076] |
| 5% | 0.42905 | +0.0460 [+0.0205, +0.0792] | +0.2868 [+0.2237, +0.3611] | -0.0257 [-0.0465, -0.0033] | -0.0974 [-0.1232, -0.0736] | -0.0197 [-0.0394, +0.0008] | -0.0253 [-0.0463, -0.0029] |
| 10% | 0.29592 | +0.0447 [+0.0188, +0.0780] | +0.2718 [+0.2104, +0.3439] | -0.0233 [-0.0441, -0.0006] | -0.0912 [-0.1165, -0.0681] | -0.0177 [-0.0369, +0.0023] | -0.0228 [-0.0437, -0.0004] |
| 15% | 0.22779 | +0.0421 [+0.0164, +0.0758] | +0.2635 [+0.2031, +0.3355] | -0.0238 [-0.0441, -0.0018] | -0.0897 [-0.1134, -0.0671] | -0.0183 [-0.0378, +0.0016] | -0.0233 [-0.0435, -0.0014] |
| 20% | 0.17543 | +0.0416 [+0.0158, +0.0754] | +0.2539 [+0.1927, +0.3264] | -0.0218 [-0.0420, +0.0005] | -0.0853 [-0.1096, -0.0622] | -0.0169 [-0.0365, +0.0036] | -0.0213 [-0.0412, +0.0003] |
| 30% | 0.12467 | +0.0366 [+0.0096, +0.0713] | +0.2455 [+0.1799, +0.3207] | -0.0247 [-0.0468, -0.0004] | -0.0861 [-0.1130, -0.0607] | -0.0205 [-0.0420, +0.0020] | -0.0241 [-0.0471, -0.0014] |
| 43% | 0.089221 | +0.0321 [+0.0043, +0.0667] | +0.2420 [+0.1753, +0.3182] | -0.0284 [-0.0513, -0.0045] | -0.0889 [-0.1162, -0.0632] | -0.0255 [-0.0486, -0.0030] | -0.0278 [-0.0512, -0.0035] |

**S_A OR (secondary: S_A added as a channel)**

| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |
|---|---|---|---|---|---|---|---|
| 1% | 0.99812 | -0.0009 [-0.0023, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0011 [-0.0033, +0.0003] | -0.0009 [-0.0023, +0.0000] |
| 2% | 0.67179 | -0.0016 [-0.0036, +0.0000] | -0.0009 [-0.0027, +0.0000] | -0.0014 [-0.0033, +0.0001] | -0.0012 [-0.0030, +0.0004] | -0.0013 [-0.0029, -0.0000] | -0.0014 [-0.0033, +0.0002] |
| 5% | 0.42905 | -0.0018 [-0.0038, -0.0001] | -0.0018 [-0.0049, +0.0000] | -0.0014 [-0.0034, +0.0005] | -0.0009 [-0.0031, +0.0014] | -0.0013 [-0.0030, +0.0003] | -0.0014 [-0.0034, +0.0005] |
| 10% | 0.29592 | -0.0011 [-0.0030, +0.0002] | -0.0029 [-0.0066, +0.0000] | -0.0004 [-0.0024, +0.0013] | +0.0003 [-0.0021, +0.0027] | -0.0003 [-0.0018, +0.0010] | -0.0004 [-0.0024, +0.0013] |
| 15% | 0.22779 | -0.0019 [-0.0043, +0.0002] | -0.0034 [-0.0063, -0.0010] | -0.0011 [-0.0036, +0.0013] | -0.0002 [-0.0030, +0.0026] | -0.0012 [-0.0038, +0.0012] | -0.0011 [-0.0038, +0.0011] |
| 20% | 0.17543 | -0.0024 [-0.0047, -0.0004] | -0.0074 [-0.0122, -0.0032] | -0.0006 [-0.0030, +0.0016] | +0.0013 [-0.0016, +0.0042] | -0.0011 [-0.0037, +0.0014] | -0.0006 [-0.0031, +0.0016] |
| 30% | 0.12467 | -0.0059 [-0.0102, -0.0018] | -0.0149 [-0.0269, -0.0056] | -0.0022 [-0.0074, +0.0029] | +0.0015 [-0.0051, +0.0085] | -0.0035 [-0.0091, +0.0010] | -0.0021 [-0.0072, +0.0029] |
| 43% | 0.089221 | -0.0119 [-0.0176, -0.0072] | -0.0176 [-0.0299, -0.0073] | -0.0075 [-0.0143, -0.0018] | -0.0031 [-0.0114, +0.0049] | -0.0095 [-0.0172, -0.0035] | -0.0075 [-0.0141, -0.0018] |

**θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone)**

| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |
|---|---|---|---|---|---|---|---|
| 1% | 0.63421 | +0.0486 [+0.0228, +0.0818] | +0.3403 [+0.2671, +0.4160] | -0.0364 [-0.0592, -0.0141] | -0.1215 [-0.1525, -0.0930] | -0.0289 [-0.0509, -0.0068] | -0.0354 [-0.0581, -0.0129] |
| 2% | 0.27579 | +0.0486 [+0.0228, +0.0818] | +0.3059 [+0.2387, +0.3802] | -0.0279 [-0.0494, -0.0063] | -0.1043 [-0.1317, -0.0795] | -0.0214 [-0.0428, +0.0004] | -0.0277 [-0.0496, -0.0055] |
| 5% | 0.14834 | +0.0452 [+0.0195, +0.0789] | +0.2772 [+0.2128, +0.3490] | -0.0241 [-0.0443, -0.0031] | -0.0933 [-0.1164, -0.0715] | -0.0185 [-0.0384, +0.0021] | -0.0237 [-0.0436, -0.0031] |
| 10% | 0.10154 | +0.0415 [+0.0157, +0.0746] | +0.2678 [+0.2041, +0.3406] | -0.0254 [-0.0442, -0.0054] | -0.0924 [-0.1150, -0.0714] | -0.0199 [-0.0392, +0.0003] | -0.0251 [-0.0440, -0.0052] |
| 15% | 0.083549 | +0.0319 [+0.0095, +0.0580] | +0.2641 [+0.2023, +0.3350] | -0.0341 [-0.0515, -0.0183] | -0.1002 [-0.1238, -0.0781] | -0.0300 [-0.0472, -0.0141] | -0.0338 [-0.0510, -0.0169] |
| 20% | 0.072277 | +0.0231 [-0.0001, +0.0486] | +0.2607 [+0.1997, +0.3317] | -0.0420 [-0.0621, -0.0258] | -0.1072 [-0.1335, -0.0837] | -0.0372 [-0.0559, -0.0216] | -0.0417 [-0.0613, -0.0245] |
| 30% | 0.052046 | +0.0094 [-0.0188, +0.0365] | +0.2540 [+0.1936, +0.3237] | -0.0541 [-0.0813, -0.0347] | -0.1176 [-0.1498, -0.0908] | -0.0513 [-0.0764, -0.0323] | -0.0538 [-0.0798, -0.0330] |
| 43% | 0.036653 | -0.0110 [-0.0442, +0.0174] | +0.2448 [+0.1831, +0.3138] | -0.0722 [-0.1041, -0.0472] | -0.1334 [-0.1711, -0.1019] | -0.0700 [-0.1005, -0.0458] | -0.0719 [-0.1040, -0.0470] |

**θ OR (exploratory, post hoc; not adoption-eligible on dev alone)**

| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |
|---|---|---|---|---|---|---|---|
| 1% | 0.63421 | +0.0006 [+0.0000, +0.0019] | +0.0000 [+0.0000, +0.0000] | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] | +0.0005 [-0.0002, +0.0012] | +0.0006 [+0.0000, +0.0019] |
| 2% | 0.27579 | +0.0000 [+0.0000, +0.0000] | -0.0036 [-0.0066, -0.0011] | +0.0009 [+0.0003, +0.0017] | +0.0018 [+0.0005, +0.0033] | +0.0006 [+0.0001, +0.0011] | +0.0009 [+0.0003, +0.0017] |
| 5% | 0.14834 | -0.0012 [-0.0034, +0.0006] | -0.0071 [-0.0113, -0.0037] | +0.0006 [-0.0016, +0.0024] | +0.0023 [-0.0001, +0.0048] | +0.0002 [-0.0016, +0.0016] | +0.0006 [-0.0015, +0.0025] |
| 10% | 0.10154 | -0.0025 [-0.0055, -0.0005] | -0.0124 [-0.0191, -0.0072] | +0.0006 [-0.0025, +0.0030] | +0.0037 [+0.0003, +0.0072] | -0.0004 [-0.0034, +0.0019] | +0.0007 [-0.0023, +0.0032] |
| 15% | 0.083549 | -0.0083 [-0.0161, -0.0030] | -0.0137 [-0.0202, -0.0082] | -0.0049 [-0.0126, +0.0007] | -0.0014 [-0.0091, +0.0047] | -0.0068 [-0.0147, -0.0013] | -0.0048 [-0.0123, +0.0009] |
| 20% | 0.072277 | -0.0122 [-0.0255, -0.0034] | -0.0151 [-0.0222, -0.0094] | -0.0084 [-0.0214, +0.0002] | -0.0046 [-0.0173, +0.0044] | -0.0102 [-0.0222, -0.0021] | -0.0083 [-0.0215, +0.0007] |
| 30% | 0.052046 | -0.0253 [-0.0458, -0.0115] | -0.0199 [-0.0286, -0.0127] | -0.0204 [-0.0408, -0.0068] | -0.0154 [-0.0360, -0.0018] | -0.0237 [-0.0434, -0.0100] | -0.0203 [-0.0405, -0.0069] |
| 43% | 0.036653 | -0.0421 [-0.0689, -0.0224] | -0.0281 [-0.0389, -0.0189] | -0.0351 [-0.0618, -0.0155] | -0.0281 [-0.0550, -0.0084] | -0.0396 [-0.0653, -0.0208] | -0.0350 [-0.0633, -0.0158] |

**Re-tuned current D(0.06), H29 fine threshold only (fair baseline)**

| i/b rate | t | Δrecall p/f | Δconf p/f | D(0.25) p/f | D(0.5) p/f | D(0.25) continuous | D(0.25) p/f without 037 |
|---|---|---|---|---|---|---|---|
| 1% | 16.562 | +0.0459 [+0.0216, +0.0764] | +0.2397 [+0.1788, +0.3148] | -0.0140 [-0.0382, +0.0110] | -0.0739 [-0.1081, -0.0430] | -0.0083 [-0.0312, +0.0152] | -0.0141 [-0.0393, +0.0105] |
| 2% | 13.164 | +0.0403 [+0.0194, +0.0654] | +0.2011 [+0.1426, +0.2706] | -0.0100 [-0.0331, +0.0128] | -0.0602 [-0.0941, -0.0299] | -0.0035 [-0.0249, +0.0184] | -0.0106 [-0.0340, +0.0127] |
| 5% | 8.6328 | +0.0271 [+0.0128, +0.0442] | +0.1006 [+0.0717, +0.1337] | +0.0020 [-0.0137, +0.0209] | -0.0232 [-0.0436, -0.0010] | +0.0040 [-0.0103, +0.0214] | +0.0015 [-0.0145, +0.0198] |
| 10% | 6.2266 | +0.0129 [+0.0043, +0.0246] | +0.0502 [+0.0345, +0.0679] | +0.0003 [-0.0090, +0.0128] | -0.0122 [-0.0243, +0.0018] | +0.0026 [-0.0064, +0.0142] | +0.0001 [-0.0094, +0.0115] |
| 15% | 4.6797 | +0.0081 [+0.0027, +0.0151] | +0.0268 [+0.0150, +0.0397] | +0.0014 [-0.0054, +0.0093] | -0.0053 [-0.0143, +0.0043] | +0.0013 [-0.0045, +0.0084] | +0.0012 [-0.0056, +0.0088] |
| 20% | 3.8086 | +0.0028 [+0.0008, +0.0053] | +0.0101 [+0.0033, +0.0179] | +0.0003 [-0.0022, +0.0033] | -0.0022 [-0.0063, +0.0019] | +0.0007 [-0.0015, +0.0032] | +0.0002 [-0.0023, +0.0031] |
| 30% | 2.8281 | +0.0020 [+0.0005, +0.0041] | +0.0047 [+0.0018, +0.0079] | +0.0008 [-0.0010, +0.0031] | -0.0003 [-0.0028, +0.0023] | +0.0007 [-0.0008, +0.0025] | +0.0008 [-0.0011, +0.0029] |
| 43% | 2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

#### Breakdowns per arm (pass/fail, point estimates; CIs in `outputs/dperp/p2x_results.json`)

**S_A REPLACE (primary test of Maxwell's cue)**

| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |
|---|---|---|---|---|---|---|---|
| 1% | +0.272 | +0.436 | -0.0260 | -0.0494 | +0.035 / +0.025 / +0.069 | +0.272 / +0.441 | 36 of 46 |
| 2% | +0.268 | +0.390 | -0.0212 | -0.0462 | +0.035 / +0.025 / +0.067 | +0.268 / +0.393 | 37 of 46 |
| 5% | +0.248 | +0.360 | -0.0179 | -0.0401 | +0.035 / +0.025 / +0.063 | +0.248 / +0.361 | 36 of 46 |
| 10% | +0.234 | +0.344 | -0.0168 | -0.0359 | +0.034 / +0.023 / +0.062 | +0.234 / +0.344 | 36 of 46 |
| 15% | +0.225 | +0.337 | -0.0187 | -0.0342 | +0.028 / +0.021 / +0.061 | +0.225 / +0.336 | 36 of 46 |
| 20% | +0.213 | +0.331 | -0.0177 | -0.0309 | +0.025 / +0.021 / +0.061 | +0.213 / +0.330 | 35 of 46 |
| 30% | +0.202 | +0.327 | -0.0211 | -0.0334 | +0.018 / +0.019 / +0.054 | +0.202 / +0.326 | 36 of 46 |
| 43% | +0.196 | +0.327 | -0.0250 | -0.0370 | +0.013 / +0.010 / +0.053 | +0.196 / +0.326 | 36 of 46 |

**S_A OR (secondary: S_A added as a channel)**

| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |
|---|---|---|---|---|---|---|---|
| 1% | +0.000 | +0.000 | -0.0008 | -0.0010 | -0.002 / +0.000 / -0.001 | +0.000 / +0.000 | 2 of 46 |
| 2% | +0.000 | -0.003 | -0.0008 | -0.0024 | -0.002 / -0.002 / -0.001 | +0.000 / -0.003 | 3 of 46 |
| 5% | -0.002 | -0.002 | -0.0016 | -0.0010 | -0.002 / -0.001 / -0.002 | -0.002 / -0.002 | 4 of 46 |
| 10% | -0.003 | -0.002 | -0.0003 | -0.0006 | -0.001 / -0.001 / -0.001 | -0.003 / -0.002 | 2 of 46 |
| 15% | -0.003 | -0.005 | -0.0009 | -0.0012 | -0.001 / -0.001 / -0.003 | -0.003 / -0.005 | 3 of 46 |
| 20% | -0.008 | -0.007 | -0.0012 | +0.0004 | -0.004 / -0.001 / -0.003 | -0.008 / -0.007 | 4 of 46 |
| 30% | -0.019 | -0.009 | -0.0031 | -0.0012 | -0.008 / -0.003 / -0.007 | -0.019 / -0.009 | 12 of 46 |
| 43% | -0.022 | -0.009 | -0.0091 | -0.0057 | -0.012 / -0.012 / -0.012 | -0.022 / -0.010 | 19 of 46 |

**θ REPLACE (exploratory, post hoc; not adoption-eligible on dev alone)**

| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |
|---|---|---|---|---|---|---|---|
| 1% | +0.275 | +0.454 | -0.0295 | -0.0494 | +0.035 / +0.025 / +0.069 | +0.275 / +0.450 | 37 of 46 |
| 2% | +0.275 | +0.358 | -0.0196 | -0.0426 | +0.035 / +0.025 / +0.069 | +0.275 / +0.360 | 37 of 46 |
| 5% | +0.242 | +0.335 | -0.0152 | -0.0402 | +0.029 / +0.021 / +0.066 | +0.242 / +0.336 | 37 of 46 |
| 10% | +0.230 | +0.335 | -0.0186 | -0.0386 | +0.020 / +0.022 / +0.062 | +0.230 / +0.336 | 37 of 46 |
| 15% | +0.226 | +0.331 | -0.0324 | -0.0390 | +0.007 / +0.020 / +0.048 | +0.226 / +0.331 | 38 of 46 |
| 20% | +0.222 | +0.330 | -0.0438 | -0.0414 | +0.000 / +0.019 / +0.034 | +0.222 / +0.330 | 38 of 46 |
| 30% | +0.211 | +0.329 | -0.0568 | -0.0521 | -0.005 / -0.001 / +0.021 | +0.211 / +0.330 | 40 of 46 |
| 43% | +0.197 | +0.329 | -0.0794 | -0.0630 | -0.020 / -0.018 / -0.004 | +0.197 / +0.330 | 41 of 46 |

**θ OR (exploratory, post hoc; not adoption-eligible on dev alone)**

| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |
|---|---|---|---|---|---|---|---|
| 1% | +0.000 | +0.000 | +0.0000 | +0.0015 | +0.001 / +0.001 / +0.000 | +0.000 / +0.000 | 0 of 46 |
| 2% | +0.000 | -0.010 | +0.0009 | +0.0009 | +0.000 / +0.000 / +0.000 | +0.000 / -0.011 | 0 of 46 |
| 5% | -0.002 | -0.016 | +0.0000 | +0.0014 | +0.000 / -0.000 / -0.002 | -0.002 / -0.017 | 3 of 46 |
| 10% | -0.010 | -0.016 | +0.0002 | +0.0011 | -0.008 / -0.001 / -0.001 | -0.010 / -0.017 | 5 of 46 |
| 15% | -0.013 | -0.015 | -0.0080 | +0.0001 | -0.020 / -0.004 / -0.007 | -0.013 / -0.016 | 10 of 46 |
| 20% | -0.014 | -0.017 | -0.0133 | -0.0006 | -0.027 / -0.003 / -0.013 | -0.014 / -0.018 | 12 of 46 |
| 30% | -0.021 | -0.017 | -0.0257 | -0.0122 | -0.033 / -0.022 / -0.025 | -0.021 / -0.018 | 23 of 46 |
| 43% | -0.034 | -0.017 | -0.0432 | -0.0225 | -0.046 / -0.037 / -0.044 | -0.034 / -0.018 | 27 of 46 |

**Re-tuned current D(0.06), H29 fine threshold only (fair baseline)**

| i/b rate | Δconf lightness-like | Δconf chromatic | D(0.25) glossy 21 | D(0.25) non-glossy 25 | Δrecall by |d∥| tertile T1 / T2 / T3 | Δconf lightness / chromatic without 037 | images with D(0.25) < 0 |
|---|---|---|---|---|---|---|---|
| 1% | +0.241 | +0.233 | -0.0009 | -0.0352 | +0.030 / +0.024 / +0.066 | +0.241 / +0.235 | 35 of 46 |
| 2% | +0.214 | +0.173 | +0.0020 | -0.0293 | +0.030 / +0.020 / +0.057 | +0.214 / +0.179 | 33 of 46 |
| 5% | +0.108 | +0.084 | +0.0092 | -0.0096 | +0.020 / +0.013 / +0.039 | +0.108 / +0.089 | 28 of 46 |
| 10% | +0.056 | +0.036 | +0.0025 | -0.0027 | +0.018 / +0.007 / +0.015 | +0.056 / +0.038 | 25 of 46 |
| 15% | +0.034 | +0.010 | -0.0007 | +0.0044 | +0.013 / +0.007 / +0.007 | +0.034 / +0.011 | 17 of 46 |
| 20% | +0.014 | +0.003 | -0.0015 | +0.0028 | +0.004 / +0.005 / +0.001 | +0.014 / +0.003 | 11 of 46 |
| 30% | +0.006 | +0.002 | +0.0003 | +0.0017 | +0.001 / +0.002 / +0.002 | +0.006 / +0.002 | 8 of 46 |
| 43% | +0.000 | +0.000 | +0.0000 | +0.0000 | +0.000 / +0.000 / +0.000 | +0.000 / +0.000 | 0 of 46 |

#### By image: the full-46 selected arm of each S_A family (pass/fail D(0.25), point estimates)

| set | image | sa_rep (20%) | sa_or (10%) | dre (5%) |
|---|---|---|---|---|
| dev | taiwei_cui_070 | -0.080 | +0.000 | -0.031 |
| dev | taiwei_cui_075 | +0.082 | +0.007 | -0.028 |
| dev | taiwei_cui_076 | -0.090 | +0.000 | +0.000 |
| dev | taiwei_cui_079 | -0.051 | +0.000 | -0.002 |
| dev | taiwei_cui_080 | -0.026 | +0.000 | -0.040 |
| dev | taiwei_cui_082 | +0.000 | +0.000 | +0.000 |
| dev | taiwei_cui_083 | -0.036 | +0.000 | -0.018 |
| dev | taiwei_cui_084 | -0.017 | +0.003 | +0.009 |
| dev | taiwei_cui_088 | -0.086 | -0.035 | -0.027 |
| dev | taiwei_cui_090 | -0.103 | +0.000 | -0.068 |
| glossy | acharya_mrudula_072 | -0.007 | +0.000 | +0.159 |
| glossy | acharya_mrudula_113 | -0.043 | +0.000 | -0.010 |
| glossy | adke_neel_037 | -0.087 | +0.000 | +0.000 |
| glossy | baskar_akilan_005 | -0.033 | +0.000 | +0.000 |
| glossy | baskar_akilan_013 | -0.036 | +0.000 | +0.000 |
| glossy | baskar_akilan_030 | +0.002 | +0.000 | +0.135 |
| glossy | gade_surabhi_013 | -0.067 | +0.000 | -0.039 |
| glossy | taiwei_cui_097 | -0.007 | +0.000 | -0.011 |
| glossy | taiwei_cui_100 | -0.052 | +0.000 | -0.020 |
| glossy | taiwei_cui_105 | -0.044 | -0.010 | -0.025 |
| glossy | visaria_keval_025 | -0.123 | +0.000 | -0.057 |
| glossy | visaria_keval_036 | -0.058 | +0.017 | -0.004 |
| glossy_confirm | acharya_mrudula_048 | +0.074 | +0.000 | +0.025 |
| glossy_confirm | acharya_mrudula_076 | -0.024 | +0.000 | +0.015 |
| glossy_confirm | adke_neel_006 | -0.016 | +0.000 | -0.015 |
| glossy_confirm | adke_neel_007 | +0.020 | +0.000 | +0.049 |
| glossy_confirm | amir_adnan_044 | +0.115 | +0.000 | +0.031 |
| glossy_confirm | taiwei_cui_089 | -0.045 | +0.008 | -0.030 |
| glossy_confirm | visaria_keval_042 | -0.047 | +0.000 | -0.003 |
| glossy_confirm | visaria_keval_069 | +0.005 | +0.000 | +0.017 |
| glossy_confirm | visaria_keval_094 | -0.022 | +0.000 | -0.043 |
| heldout | acharya_mrudula_039 | +0.004 | +0.000 | -0.005 |
| heldout | acharya_mrudula_079 | -0.092 | +0.000 | -0.022 |
| heldout | acharya_mrudula_101 | +0.012 | +0.000 | +0.069 |
| heldout | acharya_mrudula_103 | -0.044 | +0.000 | -0.047 |
| heldout | acharya_mrudula_112 | -0.023 | +0.000 | -0.023 |
| heldout | amir_adnan_023 | -0.117 | +0.000 | -0.043 |
| heldout | amir_adnan_096 | -0.012 | +0.000 | +0.057 |
| heldout | baskar_akilan_047 | -0.002 | +0.000 | -0.002 |
| heldout | baskar_akilan_068 | -0.075 | +0.000 | -0.028 |
| heldout | baskar_akilan_076 | -0.057 | +0.000 | -0.054 |
| heldout | baskar_akilan_099 | -0.030 | +0.000 | -0.030 |
| heldout | gade_surabhi_003 | -0.024 | +0.000 | +0.000 |
| heldout | gade_surabhi_046 | +0.000 | +0.000 | +0.000 |
| heldout | visaria_keval_017 | +0.026 | +0.000 | +0.011 |
| heldout | visaria_keval_076 | -0.080 | +0.000 | -0.079 |

### 2.4 Like-for-like pointwise comparison (pair level; owner's Phase 2 review item 5)

S_A_seg vs D(0.06) segment max (both maximised along the whole segment), alongside S_A vs D(0.06) zone max. The i/b
flag rates are 1–43%, with thresholds re-solved per replicate and 95% image-bootstrap CIs (`dperp/p1c.py`).

Summary: "below" means the pointwise CI lies entirely below 0. No comparison has any CI entirely above 0.

| scope | segment form (S_A_seg − D seg max) | zone form (S_A − D zone max) |
|---|---|---|
| pooled, weighted | no CI excludes 0 (8 of 8 include 0); point estimates negative at 6 of 8 (positive at 30%, 43%) | below at 4 of 8 (1–10%); point estimates negative at 8 of 8 |
| pooled, unweighted | below at 3 of 8; negative at 8 of 8 | below at every rate |
| chromatic m, weighted | no CI excludes 0; negative at 7 of 8 | below at every rate |
| chromatic m, unweighted | below at 3 of 8; negative at 8 of 8 | below at every rate |
| lightness-like m, weighted | no CI excludes 0; negative at 5 of 8 | below at 3 of 8; negative at 8 of 8 |
| lightness-like m, unweighted | below at 1 of 8; negative at 6 of 8 | below at every rate |

- **Segment form:** never negative at every threshold, and never significantly positive.
- **Zone form:** negative at every threshold (every CI below 0) in 4 of the 6 scopes. In the other two (pooled
  weighted, lightness-like weighted) only the point estimates are negative everywhere.
- θ, S_A and S_C strata contrasts are partly circular.

#### pooled, |s(4)|-weighted — 2310 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.051 [0.021, 0.185] | 0.105 [0.041, 0.204] | -0.054 [-0.072, +0.030] | 0.064 [0.024, 0.202] | 0.198 [0.148, 0.296] | -0.133 [-0.202, -0.025] |
| 2% | 0.142 [0.041, 0.255] | 0.167 [0.077, 0.271] | -0.025 [-0.079, +0.037] | 0.132 [0.044, 0.273] | 0.264 [0.190, 0.378] | -0.132 [-0.237, -0.012] |
| 5% | 0.256 [0.149, 0.349] | 0.294 [0.201, 0.397] | -0.038 [-0.097, +0.026] | 0.246 [0.144, 0.395] | 0.409 [0.331, 0.510] | -0.163 [-0.252, -0.057] |
| 10% | 0.347 [0.268, 0.485] | 0.433 [0.341, 0.520] | -0.086 [-0.142, +0.034] | 0.366 [0.271, 0.545] | 0.537 [0.456, 0.652] | -0.171 [-0.252, -0.033] |
| 15% | 0.444 [0.347, 0.600] | 0.494 [0.415, 0.598] | -0.050 [-0.147, +0.088] | 0.489 [0.353, 0.640] | 0.623 [0.533, 0.726] | -0.134 [-0.252, +0.004] |
| 20% | 0.551 [0.417, 0.698] | 0.560 [0.469, 0.660] | -0.009 [-0.140, +0.121] | 0.599 [0.436, 0.701] | 0.680 [0.583, 0.776] | -0.081 [-0.218, +0.028] |
| 30% | 0.714 [0.583, 0.799] | 0.655 [0.557, 0.754] | +0.059 [-0.075, +0.153] | 0.717 [0.616, 0.785] | 0.755 [0.667, 0.842] | -0.038 [-0.129, +0.040] |
| 43% | 0.812 [0.746, 0.867] | 0.737 [0.645, 0.835] | +0.075 [-0.006, +0.155] | 0.796 [0.737, 0.846] | 0.839 [0.776, 0.904] | -0.043 [-0.098, +0.017] |

Segment form: mixed: CI below 0 at 0, above 0 at 0, includes 0 at 8 of 8 rates; point estimates negative at 6 of 8. Zone form: mixed: CI below 0 at 4, above 0 at 0, includes 0 at 4 of 8 rates; point estimates negative at 8 of 8.

#### pooled, unweighted — 2310 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.035 [0.013, 0.154] | 0.054 [0.032, 0.190] | -0.019 [-0.060, +0.009] | 0.035 [0.014, 0.169] | 0.206 [0.151, 0.272] | -0.171 [-0.211, -0.046] |
| 2% | 0.074 [0.023, 0.209] | 0.120 [0.049, 0.250] | -0.046 [-0.071, -0.000] | 0.070 [0.020, 0.222] | 0.267 [0.207, 0.341] | -0.197 [-0.262, -0.057] |
| 5% | 0.198 [0.077, 0.297] | 0.258 [0.139, 0.361] | -0.061 [-0.110, -0.013] | 0.197 [0.066, 0.328] | 0.391 [0.336, 0.483] | -0.194 [-0.323, -0.088] |
| 10% | 0.308 [0.200, 0.428] | 0.406 [0.288, 0.493] | -0.099 [-0.158, -0.011] | 0.326 [0.197, 0.472] | 0.547 [0.473, 0.635] | -0.221 [-0.324, -0.113] |
| 15% | 0.406 [0.300, 0.545] | 0.494 [0.409, 0.583] | -0.088 [-0.171, +0.023] | 0.452 [0.305, 0.552] | 0.630 [0.557, 0.710] | -0.178 [-0.298, -0.099] |
| 20% | 0.519 [0.386, 0.633] | 0.563 [0.483, 0.654] | -0.044 [-0.163, +0.039] | 0.532 [0.405, 0.616] | 0.691 [0.614, 0.759] | -0.158 [-0.257, -0.087] |
| 30% | 0.661 [0.568, 0.740] | 0.668 [0.584, 0.748] | -0.007 [-0.091, +0.052] | 0.637 [0.568, 0.701] | 0.767 [0.699, 0.832] | -0.130 [-0.183, -0.081] |
| 43% | 0.751 [0.686, 0.812] | 0.755 [0.677, 0.823] | -0.003 [-0.047, +0.044] | 0.719 [0.656, 0.778] | 0.842 [0.790, 0.891] | -0.122 [-0.167, -0.080] |

Segment form: mixed: CI below 0 at 3, above 0 at 0, includes 0 at 5 of 8 rates; point estimates negative at 8 of 8. Zone form: negative at every threshold (every CI below 0).

#### chromatic m, |s(4)|-weighted — 1115 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.141 [0.057, 0.452] | 0.265 [0.101, 0.468] | -0.124 [-0.159, +0.081] | 0.172 [0.068, 0.470] | 0.447 [0.356, 0.619] | -0.275 [-0.398, -0.042] |
| 2% | 0.357 [0.107, 0.566] | 0.384 [0.191, 0.586] | -0.027 [-0.155, +0.076] | 0.326 [0.113, 0.565] | 0.576 [0.438, 0.712] | -0.249 [-0.450, -0.037] |
| 5% | 0.545 [0.354, 0.679] | 0.592 [0.427, 0.734] | -0.047 [-0.132, +0.047] | 0.514 [0.319, 0.683] | 0.733 [0.626, 0.828] | -0.219 [-0.380, -0.085] |
| 10% | 0.649 [0.535, 0.788] | 0.743 [0.630, 0.822] | -0.094 [-0.160, +0.025] | 0.641 [0.505, 0.774] | 0.849 [0.773, 0.917] | -0.209 [-0.312, -0.113] |
| 15% | 0.739 [0.621, 0.853] | 0.802 [0.729, 0.879] | -0.063 [-0.161, +0.033] | 0.715 [0.595, 0.843] | 0.910 [0.867, 0.946] | -0.195 [-0.288, -0.091] |
| 20% | 0.810 [0.696, 0.909] | 0.868 [0.793, 0.918] | -0.058 [-0.147, +0.037] | 0.798 [0.671, 0.875] | 0.938 [0.905, 0.962] | -0.140 [-0.245, -0.074] |
| 30% | 0.913 [0.823, 0.958] | 0.927 [0.882, 0.953] | -0.014 [-0.086, +0.030] | 0.869 [0.794, 0.917] | 0.961 [0.939, 0.978] | -0.092 [-0.155, -0.051] |
| 43% | 0.965 [0.928, 0.982] | 0.957 [0.929, 0.974] | +0.007 [-0.014, +0.028] | 0.916 [0.869, 0.949] | 0.974 [0.958, 0.989] | -0.058 [-0.096, -0.032] |

Segment form: mixed: CI below 0 at 0, above 0 at 0, includes 0 at 8 of 8 rates; point estimates negative at 7 of 8. Zone form: negative at every threshold (every CI below 0).

#### chromatic m, unweighted — 1115 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.072 [0.025, 0.306] | 0.107 [0.063, 0.353] | -0.035 [-0.100, +0.020] | 0.072 [0.027, 0.328] | 0.377 [0.290, 0.491] | -0.305 [-0.372, -0.084] |
| 2% | 0.149 [0.045, 0.401] | 0.228 [0.092, 0.457] | -0.079 [-0.119, +0.004] | 0.142 [0.040, 0.405] | 0.476 [0.376, 0.587] | -0.335 [-0.442, -0.106] |
| 5% | 0.362 [0.150, 0.521] | 0.456 [0.248, 0.606] | -0.093 [-0.159, -0.015] | 0.354 [0.123, 0.535] | 0.634 [0.551, 0.751] | -0.280 [-0.486, -0.140] |
| 10% | 0.507 [0.344, 0.662] | 0.632 [0.479, 0.743] | -0.126 [-0.212, -0.017] | 0.511 [0.332, 0.671] | 0.804 [0.730, 0.875] | -0.292 [-0.425, -0.173] |
| 15% | 0.620 [0.468, 0.765] | 0.740 [0.634, 0.832] | -0.120 [-0.224, -0.007] | 0.638 [0.459, 0.752] | 0.867 [0.819, 0.918] | -0.230 [-0.370, -0.144] |
| 20% | 0.725 [0.575, 0.840] | 0.810 [0.733, 0.887] | -0.085 [-0.201, +0.005] | 0.713 [0.576, 0.801] | 0.903 [0.860, 0.939] | -0.190 [-0.301, -0.119] |
| 30% | 0.854 [0.757, 0.918] | 0.890 [0.834, 0.934] | -0.036 [-0.109, +0.010] | 0.803 [0.718, 0.864] | 0.938 [0.901, 0.968] | -0.135 [-0.194, -0.090] |
| 43% | 0.917 [0.865, 0.957] | 0.932 [0.892, 0.962] | -0.015 [-0.043, +0.013] | 0.857 [0.791, 0.910] | 0.960 [0.932, 0.983] | -0.102 [-0.152, -0.062] |

Segment form: mixed: CI below 0 at 3, above 0 at 0, includes 0 at 5 of 8 rates; point estimates negative at 8 of 8. Zone form: negative at every threshold (every CI below 0).

#### lightness-like m, |s(4)|-weighted — 1191 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.001 [0.000, 0.040] | 0.016 [0.003, 0.068] | -0.015 [-0.045, +0.004] | 0.004 [0.000, 0.056] | 0.059 [0.035, 0.111] | -0.055 [-0.093, -0.011] |
| 2% | 0.019 [0.000, 0.088] | 0.046 [0.008, 0.108] | -0.026 [-0.061, +0.018] | 0.022 [0.000, 0.112] | 0.091 [0.057, 0.183] | -0.069 [-0.129, -0.002] |
| 5% | 0.086 [0.021, 0.175] | 0.126 [0.058, 0.223] | -0.040 [-0.099, +0.014] | 0.088 [0.029, 0.244] | 0.228 [0.155, 0.340] | -0.139 [-0.196, -0.036] |
| 10% | 0.171 [0.085, 0.329] | 0.260 [0.161, 0.364] | -0.089 [-0.153, +0.035] | 0.206 [0.113, 0.433] | 0.359 [0.262, 0.500] | -0.153 [-0.228, +0.009] |
| 15% | 0.273 [0.155, 0.478] | 0.321 [0.231, 0.448] | -0.048 [-0.156, +0.123] | 0.357 [0.186, 0.543] | 0.460 [0.341, 0.596] | -0.103 [-0.241, +0.060] |
| 20% | 0.401 [0.222, 0.587] | 0.385 [0.280, 0.516] | +0.016 [-0.144, +0.176] | 0.484 [0.274, 0.621] | 0.534 [0.409, 0.661] | -0.051 [-0.213, +0.084] |
| 30% | 0.600 [0.416, 0.717] | 0.501 [0.377, 0.642] | +0.099 [-0.075, +0.213] | 0.628 [0.483, 0.721] | 0.637 [0.519, 0.762] | -0.008 [-0.128, +0.094] |
| 43% | 0.725 [0.619, 0.805] | 0.613 [0.491, 0.748] | +0.112 [-0.007, +0.219] | 0.726 [0.632, 0.798] | 0.761 [0.669, 0.854] | -0.035 [-0.116, +0.050] |

Segment form: mixed: CI below 0 at 0, above 0 at 0, includes 0 at 8 of 8 rates; point estimates negative at 5 of 8. Zone form: mixed: CI below 0 at 3, above 0 at 0, includes 0 at 5 of 8 rates; point estimates negative at 8 of 8.

#### lightness-like m, unweighted — 1191 m vs 2701 i/b on 46 images

| i/b flag rate | S_A_seg catch | D(0.06) seg-max catch | Δ segment form | S_A catch | D(0.06) zone-max catch | Δ zone form |
|---|---|---|---|---|---|---|
| 1% | 0.001 [0.000, 0.024] | 0.004 [0.002, 0.048] | -0.003 [-0.033, +0.002] | 0.001 [0.000, 0.031] | 0.046 [0.024, 0.073] | -0.045 [-0.062, -0.011] |
| 2% | 0.003 [0.000, 0.046] | 0.019 [0.004, 0.076] | -0.016 [-0.043, +0.000] | 0.003 [0.000, 0.063] | 0.071 [0.042, 0.121] | -0.068 [-0.099, -0.018] |
| 5% | 0.042 [0.002, 0.113] | 0.075 [0.021, 0.164] | -0.033 [-0.083, -0.002] | 0.048 [0.001, 0.162] | 0.165 [0.116, 0.254] | -0.117 [-0.173, -0.039] |
| 10% | 0.119 [0.037, 0.238] | 0.196 [0.084, 0.284] | -0.076 [-0.131, +0.008] | 0.149 [0.044, 0.308] | 0.306 [0.221, 0.421] | -0.156 [-0.234, -0.054] |
| 15% | 0.205 [0.099, 0.370] | 0.264 [0.178, 0.369] | -0.060 [-0.142, +0.060] | 0.275 [0.124, 0.399] | 0.407 [0.310, 0.528] | -0.132 [-0.241, -0.048] |
| 20% | 0.324 [0.163, 0.468] | 0.331 [0.241, 0.454] | -0.007 [-0.140, +0.086] | 0.362 [0.218, 0.467] | 0.492 [0.381, 0.596] | -0.130 [-0.227, -0.044] |
| 30% | 0.479 [0.346, 0.591] | 0.461 [0.355, 0.577] | +0.018 [-0.094, +0.095] | 0.480 [0.387, 0.569] | 0.605 [0.504, 0.709] | -0.125 [-0.203, -0.054] |
| 43% | 0.595 [0.502, 0.685] | 0.589 [0.485, 0.693] | +0.007 [-0.065, +0.080] | 0.589 [0.500, 0.673] | 0.730 [0.650, 0.809] | -0.141 [-0.209, -0.081] |

Segment form: mixed: CI below 0 at 1, above 0 at 0, includes 0 at 7 of 8 rates; point estimates negative at 6 of 8. Zone form: negative at every threshold (every CI below 0).


### 2.5 Phase 2 follow-up (owner): catch-and-price, λ-free reporting, per-stratum pointwise

Aggregates only (counts and shares); the precision review stays blind. Code: `dperp/p2y.py`. CIs are 95%
image-bootstrap intervals (2000 draws, seed 0).

#### Reading

- **Volume-matched REPLACE point: not reachable.**
  - With the specified channel (fine S_A > t confirmed by coarse S_A > t), S_A REPLACE's base material cannot reach
    H29's 882,184 px. It is 211,363 px even at t = 0.002.
  - The cap is the coarse confirmation. Without it, fine S_A ridges alone total 875,624 px at t = 0.089 (the 43%
    grid point, matching H29) and 1.66 M at t = 0.002.
  - H29 passes the same gate through its D ≥ 8 skip.
  - **Reported instead: the maximum-volume point, t = 0.002.** It is post hoc sensitivity, not adoption-eligible.
    - Pass/fail D(0.25) −0.031 [−0.054, −0.007].
    - Δrecall +0.029 [−0.000, +0.064], Δconfusion +0.238 [+0.171, +0.315].
- **What S_A REPLACE catches and costs** (pass/fail, every grid point and the max-volume point).
  - It newly catches 3–25 lightness-like and 1–8 chromatic m pairs, against 197–238 lightness-like and 252–331
    chromatic m pairs newly lost (relaxed again).
  - Δconfusion: lightness-like +0.19 to +0.27, chromatic +0.33 to +0.44 (every CI above 0).
  - The i/b side gains: 87–88 i/b pairs are newly relaxed at the 20% point and the max-volume point.
    - Δrecall +0.042 [+0.016, +0.075] at 20%, most of it in the strongest |d∥| tertile: T3 +0.061 [+0.014, +0.120].
    - Glossy +0.055, non-glossy +0.020.
    - At the max-volume point, 40 i/b pairs are also newly un-relaxed.
  - Exchange rate at 20%: +5.1 [+3.5, +10.6] lightness-like and +7.9 [+4.3, +20.5] chromatic confusion share per
    unit of recall share.
- **What S_A OR catches and costs.**
  - **OR check:** pass/fail newly lost m pairs = 0 at every grid point, both strata. Continuous: at most 1 chromatic
    pair, with a share ≈ 0.
  - It newly catches 0–15 lightness-like (0–2.2% of the stratum weight) and 0–9 chromatic m pairs. The CI excludes 0
    from 20% (lightness-like) and from 15% (chromatic).
  - The price is small: at the LOIO-chosen 10% point, 5 i/b pairs are newly un-relaxed and 2 newly relaxed
    (Δrecall −0.0011 [−0.0030, +0.0002]).
  - The exchange-rate CIs span 0 there, because Δrecall's CI does.
- **λ-free.**
  - Total weights: **W_ib = 3,518.7** (2,701 i/b pairs) and **W_m = 1,605.8** (2,310 m pairs).
  - A per-boundary cost ratio κ (one unit of |s(4)|-weighted m confusion costs κ units of i/b relaxation) converts as
    λ = κ · W_m / W_ib = 0.456 κ. The recorded λ = 0.25 corresponds to κ ≈ 0.55.
  - Break-even λ (pass/fail; direction in brackets):

    | arm | break-even λ | D > 0 when |
    |---|---|---|
    | incumbent ablation α = 0 | 0.64 [0.43, 1.07] | λ above it |
    | incumbent ablation α = 0.03 | 0.35 [0.19, 0.66] | λ above it |
    | S_A REPLACE at 20% | 0.16 [0.07, 0.25] | λ below it |
    | S_A REPLACE max-volume | 0.12 [−0.00, 0.22] | λ below it |
    | S_A OR at 10% | 0.39 [−0.08, 2.11] | λ above it; same-sign share 0.84, so the ratio is unstable |
    | re-tuned D(0.06) at 5% | 0.27 [0.13, 0.49] | λ below it |
    | θ OR at 2% (post hoc) | — | every λ > 0 (Δrecall exactly 0, Δconfusion −0.0036) |

  - λ = 0.25 stays the recorded primary, and **no arm is re-decided here.** The D(λ) table gives every arm's
    D(0 / 0.25 / 0.5 / 1 / 1.5 / 2) with CIs.
- **Per-stratum pointwise (item 3):** the tables for the lightness-like and chromatic strata, weighted and unweighted,
  zone form and segment form, rates 1–43% with 95% CIs, are in §2.4 in full.

#### Volume-matched REPLACE point

- S_A REPLACE base material over the 46 at the smallest grid value t = 0.002: **211,363 px**, against H29's 882,184 (at the 43% grid point t = 0.089: 143,978). **H29's volume is not reachable** with the specified channel (fine S_A > t confirmed by coarse S_A > t).
- The cap is the coarse confirmation: without it, fine S_A ridge pixels > t in pieces ≥ 10 px total 1,663,653 at t=0.002, 875,624 at t=0.089221, 567,394 at t=0.17543. H29 escapes the same gate through its D ≥ 8 skip.
- In its place the **maximum-volume point** t = 0.002 (base 211,363 px, illumination 1,106,710 px) is reported below: post hoc sensitivity, not adoption-eligible.

#### Catch-and-price vs the working default (S_A OR and REPLACE at every grid point, plus the max-volume point)

OR check: newly lost m pairs should be ≈ 0 (OR only adds material; H35-SB runs on the union, so small non-monotone effects are possible).

**pass/fail: material side (m pairs).** Caught = relaxed under the default, not under the arm; lost = the reverse. Shares are of the stratum's |s(4)| weight; Δconfusion = lost − caught.

| arm | t | lightness-like: caught n / share | lost n / share | Δconf | chromatic: caught n / share | lost n / share | Δconf |
|---|---|---|---|---|---|---|---|
| S_A OR 1% | 0.9981 | 0 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] | 0 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] |
| S_A OR 2% | 0.6718 | 0 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] | 2 / 0.0026 [0.0000, 0.0073] | 0 / 0.0000 [0.0000, 0.0000] | -0.0026 [-0.0073, +0.0000] |
| S_A OR 5% | 0.4291 | 1 / 0.0018 [0.0000, 0.0061] | 0 / 0.0000 [0.0000, 0.0000] | -0.0018 [-0.0061, +0.0000] | 1 / 0.0019 [0.0000, 0.0064] | 0 / 0.0000 [0.0000, 0.0000] | -0.0019 [-0.0064, +0.0000] |
| S_A OR 10% | 0.2959 | 2 / 0.0035 [0.0000, 0.0090] | 0 / 0.0000 [0.0000, 0.0000] | -0.0035 [-0.0090, +0.0000] | 1 / 0.0019 [0.0000, 0.0064] | 0 / 0.0000 [0.0000, 0.0000] | -0.0019 [-0.0064, +0.0000] |
| S_A OR 15% | 0.2278 | 2 / 0.0025 [0.0000, 0.0069] | 0 / 0.0000 [0.0000, 0.0000] | -0.0025 [-0.0069, +0.0000] | 5 / 0.0051 [0.0008, 0.0099] | 0 / 0.0000 [0.0000, 0.0000] | -0.0051 [-0.0099, -0.0008] |
| S_A OR 20% | 0.1754 | 5 / 0.0078 [0.0022, 0.0152] | 0 / 0.0000 [0.0000, 0.0000] | -0.0078 [-0.0152, -0.0022] | 7 / 0.0067 [0.0022, 0.0117] | 0 / 0.0000 [0.0000, 0.0000] | -0.0067 [-0.0117, -0.0022] |
| S_A OR 30% | 0.1247 | 10 / 0.0186 [0.0050, 0.0359] | 0 / 0.0000 [0.0000, 0.0000] | -0.0186 [-0.0359, -0.0050] | 8 / 0.0087 [0.0024, 0.0160] | 0 / 0.0000 [0.0000, 0.0000] | -0.0087 [-0.0160, -0.0024] |
| S_A OR 43% | 0.08922 | 15 / 0.0224 [0.0073, 0.0399] | 0 / 0.0000 [0.0000, 0.0000] | -0.0224 [-0.0399, -0.0073] | 9 / 0.0094 [0.0031, 0.0165] | 0 / 0.0000 [0.0000, 0.0000] | -0.0094 [-0.0165, -0.0031] |
| S_A REPLACE 1% | 0.9981 | 3 / 0.0019 [0.0000, 0.0049] | 238 / 0.2743 [0.1786, 0.3935] | +0.2724 [+0.1770, +0.3913] | 1 / 0.0007 [0.0000, 0.0025] | 331 / 0.4363 [0.3863, 0.4852] | +0.4356 [+0.3854, +0.4841] |
| S_A REPLACE 2% | 0.6718 | 3 / 0.0019 [0.0000, 0.0049] | 236 / 0.2697 [0.1730, 0.3903] | +0.2678 [+0.1716, +0.3883] | 2 / 0.0027 [0.0000, 0.0072] | 296 / 0.3929 [0.3454, 0.4369] | +0.3902 [+0.3417, +0.4352] |
| S_A REPLACE 5% | 0.4291 | 3 / 0.0019 [0.0000, 0.0049] | 226 / 0.2499 [0.1637, 0.3658] | +0.2480 [+0.1608, +0.3635] | 2 / 0.0027 [0.0000, 0.0072] | 279 / 0.3631 [0.3109, 0.4127] | +0.3605 [+0.3070, +0.4117] |
| S_A REPLACE 10% | 0.2959 | 3 / 0.0019 [0.0000, 0.0049] | 216 / 0.2355 [0.1523, 0.3471] | +0.2336 [+0.1512, +0.3449] | 2 / 0.0027 [0.0000, 0.0072] | 265 / 0.3468 [0.2922, 0.3953] | +0.3442 [+0.2876, +0.3940] |
| S_A REPLACE 15% | 0.2278 | 4 / 0.0027 [0.0001, 0.0060] | 208 / 0.2274 [0.1460, 0.3377] | +0.2248 [+0.1438, +0.3348] | 5 / 0.0051 [0.0013, 0.0098] | 259 / 0.3418 [0.2882, 0.3912] | +0.3367 [+0.2807, +0.3870] |
| S_A REPLACE 20% | 0.1754 | 7 / 0.0080 [0.0021, 0.0153] | 200 / 0.2210 [0.1399, 0.3312] | +0.2130 [+0.1325, +0.3235] | 7 / 0.0067 [0.0025, 0.0116] | 254 / 0.3372 [0.2832, 0.3858] | +0.3306 [+0.2737, +0.3811] |
| S_A REPLACE 30% | 0.1247 | 11 / 0.0174 [0.0037, 0.0347] | 198 / 0.2191 [0.1381, 0.3294] | +0.2018 [+0.1172, +0.3170] | 8 / 0.0087 [0.0026, 0.0164] | 252 / 0.3357 [0.2823, 0.3839] | +0.3270 [+0.2701, +0.3777] |
| S_A REPLACE 43% | 0.08922 | 16 / 0.0218 [0.0064, 0.0398] | 197 / 0.2182 [0.1373, 0.3289] | +0.1964 [+0.1079, +0.3138] | 8 / 0.0087 [0.0026, 0.0164] | 252 / 0.3357 [0.2823, 0.3839] | +0.3270 [+0.2701, +0.3777] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | 0.002 | 25 / 0.0284 [0.0130, 0.0451] | 197 / 0.2182 [0.1373, 0.3289] | +0.1898 [+0.1025, +0.3092] | 8 / 0.0087 [0.0026, 0.0164] | 252 / 0.3357 [0.2823, 0.3839] | +0.3270 [+0.2701, +0.3777] |

**pass/fail: price (i/b pairs).** Un-relaxed = relaxed under the default, not under the arm; newly relaxed = the reverse; Δrecall = newly relaxed − un-relaxed (shares of the scope's |s(4)| weight).

| arm | all i/b: un-relaxed n / share | newly relaxed n / share | Δrecall | T1 Δrecall | T2 Δrecall | T3 Δrecall | glossy Δrecall | non-glossy Δrecall |
|---|---|---|---|---|---|---|---|---|
| S_A OR 1% | 3 / 0.0009 [0.0000, 0.0023] | 0 / 0.0000 [0.0000, 0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0023 [-0.0074, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0010 [-0.0030, +0.0000] | -0.0008 [-0.0028, +0.0000] | -0.0010 [-0.0031, +0.0000] |
| S_A OR 2% | 5 / 0.0016 [0.0000, 0.0036] | 0 / 0.0000 [0.0000, 0.0000] | -0.0016 [-0.0036, +0.0000] | -0.0023 [-0.0074, +0.0000] | -0.0021 [-0.0057, +0.0000] | -0.0011 [-0.0043, +0.0000] | -0.0011 [-0.0032, +0.0000] | -0.0025 [-0.0065, +0.0000] |
| S_A OR 5% | 6 / 0.0022 [0.0005, 0.0042] | 1 / 0.0003 [0.0000, 0.0011] | -0.0018 [-0.0038, -0.0001] | -0.0023 [-0.0074, +0.0000] | -0.0010 [-0.0050, +0.0032] | -0.0022 [-0.0056, +0.0000] | -0.0019 [-0.0043, +0.0000] | -0.0016 [-0.0055, +0.0000] |
| S_A OR 10% | 5 / 0.0016 [0.0000, 0.0036] | 2 / 0.0005 [0.0000, 0.0016] | -0.0011 [-0.0030, +0.0002] | -0.0014 [-0.0046, +0.0000] | -0.0010 [-0.0050, +0.0032] | -0.0011 [-0.0043, +0.0000] | -0.0011 [-0.0032, +0.0000] | -0.0012 [-0.0053, +0.0007] |
| S_A OR 15% | 6 / 0.0026 [0.0004, 0.0048] | 2 / 0.0006 [0.0000, 0.0016] | -0.0019 [-0.0043, +0.0002] | -0.0008 [-0.0067, +0.0041] | -0.0010 [-0.0050, +0.0032] | -0.0029 [-0.0072, +0.0000] | -0.0021 [-0.0054, +0.0009] | -0.0016 [-0.0055, +0.0000] |
| S_A OR 20% | 7 / 0.0028 [0.0006, 0.0051] | 1 / 0.0003 [0.0000, 0.0011] | -0.0024 [-0.0047, -0.0004] | -0.0036 [-0.0092, +0.0000] | -0.0010 [-0.0050, +0.0032] | -0.0029 [-0.0072, +0.0000] | -0.0029 [-0.0061, +0.0000] | -0.0016 [-0.0055, +0.0000] |
| S_A OR 30% | 19 / 0.0071 [0.0037, 0.0110] | 4 / 0.0012 [0.0000, 0.0031] | -0.0059 [-0.0102, -0.0018] | -0.0079 [-0.0177, -0.0013] | -0.0032 [-0.0081, +0.0016] | -0.0070 [-0.0149, +0.0001] | -0.0049 [-0.0089, -0.0005] | -0.0076 [-0.0165, -0.0000] |
| S_A OR 43% | 36 / 0.0127 [0.0082, 0.0184] | 3 / 0.0008 [0.0000, 0.0020] | -0.0119 [-0.0176, -0.0072] | -0.0124 [-0.0270, -0.0025] | -0.0115 [-0.0209, -0.0033] | -0.0120 [-0.0200, -0.0045] | -0.0108 [-0.0179, -0.0053] | -0.0137 [-0.0245, -0.0051] |
| S_A REPLACE 1% | 0 / 0.0000 [0.0000, 0.0000] | 102 / 0.0486 [0.0228, 0.0818] | +0.0486 [+0.0228, +0.0818] | +0.0351 [+0.0163, +0.0628] | +0.0247 [+0.0108, +0.0441] | +0.0686 [+0.0224, +0.1255] | +0.0622 [+0.0202, +0.1151] | +0.0267 [+0.0127, +0.0439] |
| S_A REPLACE 2% | 1 / 0.0006 [0.0000, 0.0022] | 102 / 0.0486 [0.0228, 0.0818] | +0.0481 [+0.0223, +0.0812] | +0.0351 [+0.0163, +0.0628] | +0.0247 [+0.0108, +0.0441] | +0.0674 [+0.0204, +0.1244] | +0.0622 [+0.0202, +0.1151] | +0.0252 [+0.0118, +0.0418] |
| S_A REPLACE 5% | 1 / 0.0006 [0.0000, 0.0022] | 99 / 0.0466 [0.0215, 0.0795] | +0.0460 [+0.0205, +0.0792] | +0.0351 [+0.0163, +0.0628] | +0.0247 [+0.0108, +0.0441] | +0.0634 [+0.0172, +0.1213] | +0.0611 [+0.0202, +0.1133] | +0.0217 [+0.0077, +0.0380] |
| S_A REPLACE 10% | 1 / 0.0006 [0.0000, 0.0022] | 95 / 0.0453 [0.0197, 0.0785] | +0.0447 [+0.0188, +0.0780] | +0.0341 [+0.0146, +0.0609] | +0.0228 [+0.0097, +0.0412] | +0.0624 [+0.0156, +0.1204] | +0.0597 [+0.0179, +0.1118] | +0.0205 [+0.0064, +0.0368] |
| S_A REPLACE 15% | 2 / 0.0015 [0.0000, 0.0038] | 89 / 0.0436 [0.0181, 0.0769] | +0.0421 [+0.0164, +0.0758] | +0.0279 [+0.0136, +0.0471] | +0.0208 [+0.0082, +0.0382] | +0.0606 [+0.0139, +0.1196] | +0.0555 [+0.0135, +0.1072] | +0.0205 [+0.0064, +0.0368] |
| S_A REPLACE 20% | 3 / 0.0017 [0.0000, 0.0040] | 88 / 0.0434 [0.0178, 0.0767] | +0.0416 [+0.0158, +0.0754] | +0.0252 [+0.0108, +0.0442] | +0.0208 [+0.0082, +0.0382] | +0.0606 [+0.0139, +0.1196] | +0.0551 [+0.0128, +0.1068] | +0.0199 [+0.0060, +0.0359] |
| S_A REPLACE 30% | 16 / 0.0066 [0.0033, 0.0106] | 87 / 0.0432 [0.0176, 0.0766] | +0.0366 [+0.0096, +0.0713] | +0.0182 [+0.0020, +0.0373] | +0.0186 [+0.0054, +0.0361] | +0.0544 [+0.0058, +0.1140] | +0.0513 [+0.0090, +0.1038] | +0.0130 [-0.0060, +0.0333] |
| S_A REPLACE 43% | 31 / 0.0111 [0.0066, 0.0171] | 87 / 0.0432 [0.0176, 0.0766] | +0.0321 [+0.0043, +0.0667] | +0.0132 [-0.0044, +0.0323] | +0.0103 [-0.0057, +0.0292] | +0.0525 [+0.0037, +0.1125] | +0.0474 [+0.0039, +0.0995] | +0.0074 [-0.0127, +0.0286] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | 40 / 0.0147 [0.0093, 0.0215] | 87 / 0.0432 [0.0176, 0.0766] | +0.0286 [-0.0003, +0.0636] | +0.0109 [-0.0072, +0.0308] | +0.0070 [-0.0089, +0.0274] | +0.0484 [-0.0015, +0.1078] | +0.0422 [-0.0030, +0.0954] | +0.0066 [-0.0137, +0.0280] |

**pass/fail: exchange rate per stratum** = Δconfusion_stratum / Δrecall (both as shares; percentile CI of the ratio — unbounded when Δrecall's CI spans 0).

| arm | lightness-like | chromatic |
|---|---|---|
| S_A OR 1% | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| S_A OR 2% | -0.00 [+0.00, -0.00] | +1.60 [+0.00, +7.90] |
| S_A OR 5% | +0.98 [+0.00, +10.76] | +1.05 [+0.00, +9.22] |
| S_A OR 10% | +3.05 [-35.03, +14.07] | +1.66 [-17.44, +9.37] |
| S_A OR 15% | +1.29 [-6.75, +10.76] | +2.63 [-12.70, +20.29] |
| S_A OR 20% | +3.22 [+0.91, +17.67] | +2.75 [+0.67, +17.23] |
| S_A OR 30% | +3.13 [+0.73, +10.98] | +1.47 [+0.34, +6.18] |
| S_A OR 43% | +1.88 [+0.52, +4.07] | +0.79 [+0.24, +1.79] |
| S_A REPLACE 1% | +5.60 [+3.81, +10.90] | +8.96 [+5.31, +19.38] |
| S_A REPLACE 2% | +5.57 [+3.76, +10.92] | +8.12 [+4.74, +17.22] |
| S_A REPLACE 5% | +5.39 [+3.72, +10.33] | +7.83 [+4.44, +17.28] |
| S_A REPLACE 10% | +5.23 [+3.62, +10.29] | +7.70 [+4.34, +17.92] |
| S_A REPLACE 15% | +5.34 [+3.64, +11.13] | +8.00 [+4.36, +19.98] |
| S_A REPLACE 20% | +5.12 [+3.49, +10.63] | +7.94 [+4.30, +20.46] |
| S_A REPLACE 30% | +5.51 [+3.45, +15.99] | +8.93 [+4.49, +31.25] |
| S_A REPLACE 43% | +6.11 [+3.41, +25.09] | +10.18 [+4.57, +56.29] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | +6.64 [-10.06, +37.61] | +11.45 [-26.69, +89.34] |

**continuous: material side (m pairs).** Caught = relaxed under the default, not under the arm; lost = the reverse. Shares are of the stratum's |s(4)| weight; Δconfusion = lost − caught.

| arm | t | lightness-like: caught n / share | lost n / share | Δconf | chromatic: caught n / share | lost n / share | Δconf |
|---|---|---|---|---|---|---|---|
| S_A OR 1% | 0.9981 | 0 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] | 0 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | +0.0000 [+0.0000, +0.0000] |
| S_A OR 2% | 0.6718 | 1 / 0.0000 [0.0000, 0.0000] | 0 / 0.0000 [0.0000, 0.0000] | -0.0000 [-0.0000, +0.0000] | 2 / 0.0013 [0.0000, 0.0033] | 1 / 0.0000 [0.0000, 0.0000] | -0.0013 [-0.0033, +0.0000] |
| S_A OR 5% | 0.4291 | 1 / 0.0017 [0.0000, 0.0058] | 0 / 0.0000 [0.0000, 0.0000] | -0.0017 [-0.0058, +0.0000] | 2 / 0.0008 [0.0000, 0.0027] | 1 / 0.0000 [0.0000, 0.0000] | -0.0008 [-0.0027, +0.0000] |
| S_A OR 10% | 0.2959 | 4 / 0.0039 [0.0000, 0.0090] | 0 / 0.0000 [0.0000, 0.0000] | -0.0039 [-0.0090, -0.0000] | 6 / 0.0010 [0.0000, 0.0029] | 1 / 0.0000 [0.0000, 0.0000] | -0.0009 [-0.0029, -0.0000] |
| S_A OR 15% | 0.2278 | 5 / 0.0053 [0.0000, 0.0112] | 0 / 0.0000 [0.0000, 0.0000] | -0.0053 [-0.0112, -0.0000] | 11 / 0.0034 [0.0005, 0.0062] | 1 / 0.0000 [0.0000, 0.0000] | -0.0034 [-0.0062, -0.0005] |
| S_A OR 20% | 0.1754 | 11 / 0.0113 [0.0043, 0.0195] | 0 / 0.0000 [0.0000, 0.0000] | -0.0113 [-0.0195, -0.0043] | 13 / 0.0046 [0.0016, 0.0077] | 1 / 0.0000 [0.0000, 0.0000] | -0.0046 [-0.0077, -0.0016] |
| S_A OR 30% | 0.1247 | 17 / 0.0194 [0.0077, 0.0319] | 0 / 0.0000 [0.0000, 0.0000] | -0.0194 [-0.0319, -0.0077] | 14 / 0.0053 [0.0017, 0.0093] | 2 / 0.0000 [0.0000, 0.0002] | -0.0052 [-0.0093, -0.0016] |
| S_A OR 43% | 0.08922 | 26 / 0.0236 [0.0100, 0.0369] | 0 / 0.0000 [0.0000, 0.0000] | -0.0236 [-0.0369, -0.0100] | 15 / 0.0057 [0.0020, 0.0096] | 2 / 0.0000 [0.0000, 0.0001] | -0.0057 [-0.0096, -0.0020] |
| S_A REPLACE 1% | 0.9981 | 8 / 0.0007 [0.0000, 0.0014] | 269 / 0.2547 [0.1664, 0.3655] | +0.2541 [+0.1661, +0.3649] | 8 / 0.0006 [0.0000, 0.0013] | 370 / 0.3934 [0.3416, 0.4435] | +0.3928 [+0.3408, +0.4427] |
| S_A REPLACE 2% | 0.6718 | 8 / 0.0007 [0.0000, 0.0014] | 266 / 0.2504 [0.1616, 0.3618] | +0.2497 [+0.1613, +0.3612] | 9 / 0.0014 [0.0002, 0.0032] | 336 / 0.3544 [0.3029, 0.4056] | +0.3530 [+0.3007, +0.4047] |
| S_A REPLACE 5% | 0.4291 | 9 / 0.0020 [0.0002, 0.0050] | 255 / 0.2298 [0.1503, 0.3368] | +0.2278 [+0.1485, +0.3363] | 9 / 0.0014 [0.0002, 0.0032] | 319 / 0.3263 [0.2690, 0.3825] | +0.3248 [+0.2673, +0.3822] |
| S_A REPLACE 10% | 0.2959 | 10 / 0.0031 [0.0004, 0.0070] | 245 / 0.2176 [0.1413, 0.3216] | +0.2146 [+0.1392, +0.3191] | 12 / 0.0015 [0.0002, 0.0033] | 306 / 0.3135 [0.2555, 0.3701] | +0.3120 [+0.2528, +0.3691] |
| S_A REPLACE 15% | 0.2278 | 12 / 0.0061 [0.0008, 0.0121] | 239 / 0.2104 [0.1358, 0.3132] | +0.2044 [+0.1292, +0.3096] | 16 / 0.0037 [0.0010, 0.0067] | 299 / 0.3084 [0.2489, 0.3654] | +0.3047 [+0.2446, +0.3624] |
| S_A REPLACE 20% | 0.1754 | 19 / 0.0121 [0.0049, 0.0205] | 230 / 0.2045 [0.1290, 0.3069] | +0.1924 [+0.1173, +0.2974] | 19 / 0.0051 [0.0021, 0.0082] | 294 / 0.3044 [0.2442, 0.3617] | +0.2993 [+0.2385, +0.3579] |
| S_A REPLACE 30% | 0.1247 | 24 / 0.0191 [0.0074, 0.0317] | 228 / 0.2027 [0.1280, 0.3060] | +0.1837 [+0.1052, +0.2906] | 20 / 0.0057 [0.0021, 0.0099] | 292 / 0.3030 [0.2432, 0.3600] | +0.2973 [+0.2362, +0.3558] |
| S_A REPLACE 43% | 0.08922 | 33 / 0.0238 [0.0104, 0.0368] | 227 / 0.2022 [0.1280, 0.3060] | +0.1785 [+0.0982, +0.2878] | 20 / 0.0057 [0.0021, 0.0099] | 292 / 0.3030 [0.2432, 0.3600] | +0.2973 [+0.2362, +0.3558] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | 0.002 | 47 / 0.0306 [0.0162, 0.0439] | 227 / 0.2022 [0.1280, 0.3060] | +0.1716 [+0.0903, +0.2832] | 20 / 0.0057 [0.0021, 0.0099] | 292 / 0.3030 [0.2432, 0.3600] | +0.2973 [+0.2362, +0.3558] |

**continuous: price (i/b pairs).** Un-relaxed = relaxed under the default, not under the arm; newly relaxed = the reverse; Δrecall = newly relaxed − un-relaxed (shares of the scope's |s(4)| weight).

| arm | all i/b: un-relaxed n / share | newly relaxed n / share | Δrecall | T1 Δrecall | T2 Δrecall | T3 Δrecall | glossy Δrecall | non-glossy Δrecall |
|---|---|---|---|---|---|---|---|---|
| S_A OR 1% | 12 / 0.0012 [0.0000, 0.0034] | 2 / 0.0002 [0.0000, 0.0005] | -0.0011 [-0.0033, +0.0003] | -0.0046 [-0.0147, +0.0000] | +0.0004 [+0.0000, +0.0014] | -0.0009 [-0.0027, +0.0000] | -0.0005 [-0.0022, +0.0007] | -0.0020 [-0.0062, +0.0000] |
| S_A OR 2% | 13 / 0.0015 [0.0003, 0.0031] | 3 / 0.0002 [0.0000, 0.0005] | -0.0014 [-0.0030, -0.0001] | -0.0031 [-0.0099, +0.0000] | -0.0010 [-0.0032, +0.0010] | -0.0011 [-0.0035, +0.0000] | -0.0005 [-0.0017, +0.0006] | -0.0028 [-0.0065, +0.0000] |
| S_A OR 5% | 16 / 0.0020 [0.0005, 0.0040] | 3 / 0.0004 [0.0000, 0.0012] | -0.0016 [-0.0033, -0.0001] | -0.0031 [-0.0099, +0.0000] | -0.0001 [-0.0027, +0.0030] | -0.0021 [-0.0050, +0.0000] | -0.0013 [-0.0035, +0.0005] | -0.0021 [-0.0052, -0.0000] |
| S_A OR 10% | 18 / 0.0016 [0.0004, 0.0032] | 5 / 0.0006 [0.0000, 0.0016] | -0.0010 [-0.0024, +0.0000] | -0.0023 [-0.0074, +0.0000] | -0.0003 [-0.0028, +0.0028] | -0.0010 [-0.0034, +0.0001] | -0.0005 [-0.0017, +0.0006] | -0.0019 [-0.0049, -0.0002] |
| S_A OR 15% | 21 / 0.0030 [0.0009, 0.0055] | 4 / 0.0007 [0.0000, 0.0016] | -0.0023 [-0.0046, -0.0004] | -0.0044 [-0.0152, +0.0030] | -0.0004 [-0.0031, +0.0027] | -0.0029 [-0.0065, -0.0001] | -0.0019 [-0.0050, +0.0008] | -0.0030 [-0.0064, -0.0002] |
| S_A OR 20% | 31 / 0.0038 [0.0016, 0.0063] | 2 / 0.0004 [0.0000, 0.0011] | -0.0034 [-0.0056, -0.0012] | -0.0066 [-0.0167, +0.0000] | -0.0005 [-0.0032, +0.0025] | -0.0041 [-0.0076, -0.0007] | -0.0029 [-0.0060, -0.0002] | -0.0042 [-0.0076, -0.0009] |
| S_A OR 30% | 47 / 0.0080 [0.0041, 0.0131] | 7 / 0.0009 [0.0001, 0.0023] | -0.0071 [-0.0121, -0.0032] | -0.0117 [-0.0259, -0.0021] | -0.0026 [-0.0059, +0.0010] | -0.0084 [-0.0169, -0.0018] | -0.0054 [-0.0098, -0.0021] | -0.0098 [-0.0196, -0.0024] |
| S_A OR 43% | 75 / 0.0147 [0.0094, 0.0216] | 6 / 0.0009 [0.0001, 0.0020] | -0.0138 [-0.0209, -0.0085] | -0.0159 [-0.0337, -0.0040] | -0.0131 [-0.0219, -0.0055] | -0.0135 [-0.0233, -0.0052] | -0.0122 [-0.0211, -0.0056] | -0.0163 [-0.0273, -0.0074] |
| S_A REPLACE 1% | 3 / 0.0001 [0.0000, 0.0002] | 183 / 0.0497 [0.0244, 0.0813] | +0.0497 [+0.0243, +0.0813] | +0.0375 [+0.0178, +0.0652] | +0.0264 [+0.0128, +0.0459] | +0.0688 [+0.0229, +0.1245] | +0.0634 [+0.0225, +0.1138] | +0.0275 [+0.0135, +0.0446] |
| S_A REPLACE 2% | 4 / 0.0005 [0.0000, 0.0017] | 181 / 0.0491 [0.0238, 0.0811] | +0.0486 [+0.0232, +0.0804] | +0.0375 [+0.0178, +0.0652] | +0.0264 [+0.0128, +0.0459] | +0.0667 [+0.0202, +0.1224] | +0.0633 [+0.0225, +0.1135] | +0.0250 [+0.0118, +0.0405] |
| S_A REPLACE 5% | 4 / 0.0005 [0.0000, 0.0017] | 178 / 0.0462 [0.0220, 0.0763] | +0.0457 [+0.0214, +0.0760] | +0.0365 [+0.0174, +0.0635] | +0.0258 [+0.0125, +0.0453] | +0.0616 [+0.0174, +0.1149] | +0.0604 [+0.0224, +0.1086] | +0.0219 [+0.0087, +0.0370] |
| S_A REPLACE 10% | 7 / 0.0006 [0.0000, 0.0018] | 175 / 0.0449 [0.0206, 0.0751] | +0.0444 [+0.0199, +0.0749] | +0.0355 [+0.0162, +0.0618] | +0.0238 [+0.0112, +0.0417] | +0.0606 [+0.0166, +0.1144] | +0.0591 [+0.0204, +0.1068] | +0.0206 [+0.0072, +0.0354] |
| S_A REPLACE 15% | 10 / 0.0017 [0.0002, 0.0037] | 169 / 0.0431 [0.0187, 0.0732] | +0.0414 [+0.0173, +0.0722] | +0.0273 [+0.0122, +0.0465] | +0.0217 [+0.0099, +0.0384] | +0.0589 [+0.0149, +0.1132] | +0.0545 [+0.0152, +0.1017] | +0.0205 [+0.0072, +0.0352] |
| S_A REPLACE 20% | 17 / 0.0025 [0.0006, 0.0048] | 169 / 0.0429 [0.0184, 0.0731] | +0.0405 [+0.0159, +0.0717] | +0.0248 [+0.0093, +0.0434] | +0.0216 [+0.0097, +0.0383] | +0.0579 [+0.0133, +0.1124] | +0.0540 [+0.0146, +0.1013] | +0.0186 [+0.0044, +0.0343] |
| S_A REPLACE 30% | 38 / 0.0073 [0.0036, 0.0122] | 168 / 0.0427 [0.0183, 0.0729] | +0.0354 [+0.0097, +0.0672] | +0.0168 [-0.0027, +0.0366] | +0.0191 [+0.0064, +0.0356] | +0.0522 [+0.0050, +0.1084] | +0.0501 [+0.0106, +0.0971] | +0.0116 [-0.0073, +0.0314] |
| S_A REPLACE 43% | 66 / 0.0132 [0.0080, 0.0203] | 168 / 0.0427 [0.0183, 0.0729] | +0.0295 [+0.0019, +0.0617] | +0.0118 [-0.0092, +0.0317] | +0.0086 [-0.0075, +0.0278] | +0.0489 [+0.0010, +0.1059] | +0.0444 [+0.0031, +0.0928] | +0.0053 [-0.0149, +0.0257] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | 111 / 0.0189 [0.0129, 0.0269] | 168 / 0.0427 [0.0183, 0.0729] | +0.0237 [-0.0046, +0.0568] | +0.0073 [-0.0139, +0.0274] | +0.0026 [-0.0138, +0.0236] | +0.0430 [-0.0061, +0.0999] | +0.0370 [-0.0066, +0.0872] | +0.0024 [-0.0175, +0.0232] |

**continuous: exchange rate per stratum** = Δconfusion_stratum / Δrecall (both as shares; percentile CI of the ratio — unbounded when Δrecall's CI spans 0).

| arm | lightness-like | chromatic |
|---|---|---|
| S_A OR 1% | -0.00 [-0.00, +0.00] | -0.00 [-0.00, +0.00] |
| S_A OR 2% | +0.00 [-0.00, +0.00] | +0.92 [-0.00, +5.29] |
| S_A OR 5% | +1.05 [-0.00, +8.87] | +0.51 [-0.01, +4.05] |
| S_A OR 10% | +3.90 [-1.32, +31.14] | +0.94 [-0.23, +9.09] |
| S_A OR 15% | +2.25 [+0.00, +13.81] | +1.45 [+0.17, +7.97] |
| S_A OR 20% | +3.36 [+1.16, +10.33] | +1.38 [+0.44, +3.96] |
| S_A OR 30% | +2.75 [+0.98, +7.18] | +0.74 [+0.21, +1.98] |
| S_A OR 43% | +1.71 [+0.65, +3.36] | +0.42 [+0.14, +0.88] |
| S_A REPLACE 1% | +5.12 [+3.49, +9.18] | +7.91 [+4.75, +16.13] |
| S_A REPLACE 2% | +5.14 [+3.48, +9.50] | +7.26 [+4.26, +15.24] |
| S_A REPLACE 5% | +4.99 [+3.49, +8.81] | +7.11 [+4.08, +15.02] |
| S_A REPLACE 10% | +4.83 [+3.38, +8.76] | +7.03 [+3.99, +15.53] |
| S_A REPLACE 15% | +4.93 [+3.36, +9.65] | +7.35 [+4.02, +18.23] |
| S_A REPLACE 20% | +4.75 [+3.24, +9.45] | +7.40 [+4.01, +19.04] |
| S_A REPLACE 30% | +5.19 [+3.24, +14.74] | +8.40 [+4.21, +28.88] |
| S_A REPLACE 43% | +6.06 [+3.25, +33.65] | +10.09 [+4.28, +68.46] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | +7.23 [-37.46, +49.02] | +12.52 [-86.70, +105.51] |

#### λ-free reporting (every Phase 2 arm)

Total |s(4)| weights over the 46: **W_ib = 3518.7** (2701 i/b pairs), **W_m = 1605.8** (2310 m pairs). Δrecall and Δconfusion are shares of these totals, so a per-boundary cost ratio κ (one unit of |s(4)|-weighted m confusion costs κ units of i/b relaxation) corresponds to λ = κ · W_m / W_ib = κ × 0.4564. λ = 0.25 stays the recorded primary; no arm is re-decided here.

Break-even λ = Δrecall / Δconfusion. Direction: if both deltas are negative (the arm buys confusion reduction with recall), D(λ) > 0 for λ above it; if both are positive (the arm buys recall with confusion), D(λ) > 0 for λ below it. 'same-sign' = share of bootstrap replicates in which the two deltas share a sign (the ratio's CI is only meaningful when it is near 1).

**pass/fail**

| arm | Δrecall | Δconfusion | break-even λ | D > 0 when | same-sign | D(0) | D(0.25) | D(0.5) | D(1) | D(1.5) | D(2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| incumbent allowance ablation α = 0 | -0.1180 [-0.1454, -0.0937] | -0.1834 [-0.2590, -0.1167] | 0.64 [0.43, 1.07] | λ > BE | 1.00 | -0.1180 [-0.1454, -0.0937] | -0.0722 [-0.1065, -0.0419] | -0.0263 [-0.0717, +0.0191] | +0.0653 [-0.0096, +0.1458] | +0.1570 [+0.0520, +0.2732] | +0.2487 [+0.1121, +0.4016] |
| incumbent allowance ablation α = 0.03 | -0.0319 [-0.0441, -0.0215] | -0.0908 [-0.1321, -0.0543] | 0.35 [0.19, 0.66] | λ > BE | 1.00 | -0.0319 [-0.0441, -0.0215] | -0.0091 [-0.0256, +0.0075] | +0.0136 [-0.0100, +0.0390] | +0.0590 [+0.0196, +0.1043] | +0.1044 [+0.0474, +0.1709] | +0.1498 [+0.0743, +0.2365] |
| S_A REPLACE 1% | +0.0486 [+0.0228, +0.0818] | +0.3323 [+0.2610, +0.4085] | 0.15 [0.07, 0.22] | λ < BE | 1.00 | +0.0486 [+0.0228, +0.0818] | -0.0345 [-0.0579, -0.0110] | -0.1175 [-0.1491, -0.0895] | -0.2837 [-0.3464, -0.2256] | -0.4499 [-0.5472, -0.3580] | -0.6160 [-0.7514, -0.4877] |
| S_A REPLACE 2% | +0.0481 [+0.0223, +0.0812] | +0.3132 [+0.2449, +0.3871] | 0.15 [0.08, 0.23] | λ < BE | 1.00 | +0.0481 [+0.0223, +0.0812] | -0.0302 [-0.0529, -0.0074] | -0.1085 [-0.1371, -0.0820] | -0.2651 [-0.3236, -0.2100] | -0.4217 [-0.5138, -0.3336] | -0.5783 [-0.7084, -0.4565] |
| S_A REPLACE 5% | +0.0460 [+0.0205, +0.0792] | +0.2868 [+0.2237, +0.3611] | 0.16 [0.08, 0.24] | λ < BE | 1.00 | +0.0460 [+0.0205, +0.0792] | -0.0257 [-0.0465, -0.0033] | -0.0974 [-0.1232, -0.0736] | -0.2408 [-0.2952, -0.1908] | -0.3842 [-0.4743, -0.3048] | -0.5276 [-0.6510, -0.4168] |
| S_A REPLACE 10% | +0.0447 [+0.0188, +0.0780] | +0.2718 [+0.2104, +0.3439] | 0.16 [0.08, 0.25] | λ < BE | 1.00 | +0.0447 [+0.0188, +0.0780] | -0.0233 [-0.0441, -0.0006] | -0.0912 [-0.1165, -0.0681] | -0.2271 [-0.2781, -0.1798] | -0.3631 [-0.4468, -0.2879] | -0.4990 [-0.6169, -0.3944] |
| S_A REPLACE 15% | +0.0421 [+0.0164, +0.0758] | +0.2635 [+0.2031, +0.3355] | 0.16 [0.07, 0.24] | λ < BE | 1.00 | +0.0421 [+0.0164, +0.0758] | -0.0238 [-0.0441, -0.0018] | -0.0897 [-0.1134, -0.0671] | -0.2215 [-0.2709, -0.1762] | -0.3532 [-0.4371, -0.2798] | -0.4850 [-0.6027, -0.3818] |
| S_A REPLACE 20% | +0.0416 [+0.0158, +0.0754] | +0.2539 [+0.1927, +0.3264] | 0.16 [0.07, 0.25] | λ < BE | 1.00 | +0.0416 [+0.0158, +0.0754] | -0.0218 [-0.0420, +0.0005] | -0.0853 [-0.1096, -0.0622] | -0.2123 [-0.2624, -0.1665] | -0.3392 [-0.4244, -0.2645] | -0.4662 [-0.5871, -0.3620] |
| S_A REPLACE 30% | +0.0366 [+0.0096, +0.0713] | +0.2455 [+0.1799, +0.3207] | 0.15 [0.05, 0.25] | λ < BE | 1.00 | +0.0366 [+0.0096, +0.0713] | -0.0247 [-0.0468, -0.0004] | -0.0861 [-0.1130, -0.0607] | -0.2088 [-0.2634, -0.1575] | -0.3316 [-0.4216, -0.2492] | -0.4543 [-0.5796, -0.3398] |
| S_A REPLACE 43% | +0.0321 [+0.0043, +0.0667] | +0.2420 [+0.1753, +0.3182] | 0.13 [0.02, 0.23] | λ < BE | 0.99 | +0.0321 [+0.0043, +0.0667] | -0.0284 [-0.0513, -0.0045] | -0.0889 [-0.1162, -0.0632] | -0.2099 [-0.2641, -0.1565] | -0.3309 [-0.4200, -0.2462] | -0.4519 [-0.5779, -0.3368] |
| S_A OR 1% | -0.0009 [-0.0023, +0.0000] | +0.0000 [+0.0000, +0.0000] | — | never | 0.14 | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] | -0.0009 [-0.0023, +0.0000] |
| S_A OR 2% | -0.0016 [-0.0036, +0.0000] | -0.0009 [-0.0027, +0.0000] | 1.75 [-0.00, 8.63] | λ > BE | 0.87 | -0.0016 [-0.0036, +0.0000] | -0.0014 [-0.0033, +0.0001] | -0.0012 [-0.0030, +0.0004] | -0.0007 [-0.0026, +0.0014] | -0.0002 [-0.0023, +0.0026] | +0.0002 [-0.0022, +0.0038] |
| S_A OR 5% | -0.0018 [-0.0038, -0.0001] | -0.0018 [-0.0049, +0.0000] | 1.00 [0.02, 3.86] | λ > BE | 0.88 | -0.0018 [-0.0038, -0.0001] | -0.0014 [-0.0034, +0.0005] | -0.0009 [-0.0031, +0.0014] | -0.0000 [-0.0028, +0.0035] | +0.0009 [-0.0027, +0.0057] | +0.0018 [-0.0026, +0.0080] |
| S_A OR 10% | -0.0011 [-0.0030, +0.0002] | -0.0029 [-0.0066, +0.0000] | 0.39 [-0.08, 2.11] | λ > BE | 0.84 | -0.0011 [-0.0030, +0.0002] | -0.0004 [-0.0024, +0.0013] | +0.0003 [-0.0021, +0.0027] | +0.0018 [-0.0016, +0.0057] | +0.0032 [-0.0013, +0.0089] | +0.0047 [-0.0011, +0.0121] |
| S_A OR 15% | -0.0019 [-0.0043, +0.0002] | -0.0034 [-0.0063, -0.0010] | 0.57 [-0.06, 2.64] | λ > BE | 0.95 | -0.0019 [-0.0043, +0.0002] | -0.0011 [-0.0036, +0.0013] | -0.0002 [-0.0030, +0.0026] | +0.0015 [-0.0022, +0.0053] | +0.0032 [-0.0015, +0.0082] | +0.0049 [-0.0009, +0.0113] |
| S_A OR 20% | -0.0024 [-0.0047, -0.0004] | -0.0074 [-0.0122, -0.0032] | 0.33 [0.05, 0.86] | λ > BE | 1.00 | -0.0024 [-0.0047, -0.0004] | -0.0006 [-0.0030, +0.0016] | +0.0013 [-0.0016, +0.0042] | +0.0049 [+0.0005, +0.0100] | +0.0086 [+0.0024, +0.0162] | +0.0123 [+0.0041, +0.0223] |
| S_A OR 30% | -0.0059 [-0.0102, -0.0018] | -0.0149 [-0.0269, -0.0056] | 0.40 [0.11, 1.20] | λ > BE | 1.00 | -0.0059 [-0.0102, -0.0018] | -0.0022 [-0.0074, +0.0029] | +0.0015 [-0.0051, +0.0085] | +0.0090 [-0.0013, +0.0212] | +0.0164 [+0.0019, +0.0346] | +0.0239 [+0.0051, +0.0482] |
| S_A OR 43% | -0.0119 [-0.0176, -0.0072] | -0.0176 [-0.0299, -0.0073] | 0.68 [0.32, 1.82] | λ > BE | 1.00 | -0.0119 [-0.0176, -0.0072] | -0.0075 [-0.0143, -0.0018] | -0.0031 [-0.0114, +0.0049] | +0.0057 [-0.0065, +0.0186] | +0.0145 [-0.0024, +0.0333] | +0.0233 [+0.0015, +0.0486] |
| θ REPLACE 1% | +0.0486 [+0.0228, +0.0818] | +0.3403 [+0.2671, +0.4160] | 0.14 [0.07, 0.21] | λ < BE | 1.00 | +0.0486 [+0.0228, +0.0818] | -0.0364 [-0.0592, -0.0141] | -0.1215 [-0.1525, -0.0930] | -0.2916 [-0.3534, -0.2316] | -0.4618 [-0.5569, -0.3669] | -0.6319 [-0.7650, -0.5020] |
| θ REPLACE 2% | +0.0486 [+0.0228, +0.0818] | +0.3059 [+0.2387, +0.3802] | 0.16 [0.08, 0.23] | λ < BE | 1.00 | +0.0486 [+0.0228, +0.0818] | -0.0279 [-0.0494, -0.0063] | -0.1043 [-0.1317, -0.0795] | -0.2573 [-0.3129, -0.2034] | -0.4103 [-0.5023, -0.3239] | -0.5632 [-0.6919, -0.4441] |
| θ REPLACE 5% | +0.0452 [+0.0195, +0.0789] | +0.2772 [+0.2128, +0.3490] | 0.16 [0.08, 0.24] | λ < BE | 1.00 | +0.0452 [+0.0195, +0.0789] | -0.0241 [-0.0443, -0.0031] | -0.0933 [-0.1164, -0.0715] | -0.2319 [-0.2828, -0.1841] | -0.3705 [-0.4541, -0.2925] | -0.5091 [-0.6287, -0.4006] |
| θ REPLACE 10% | +0.0415 [+0.0157, +0.0746] | +0.2678 [+0.2041, +0.3406] | 0.16 [0.07, 0.23] | λ < BE | 1.00 | +0.0415 [+0.0157, +0.0746] | -0.0254 [-0.0442, -0.0054] | -0.0924 [-0.1150, -0.0714] | -0.2263 [-0.2766, -0.1788] | -0.3602 [-0.4455, -0.2828] | -0.4941 [-0.6155, -0.3855] |
| θ REPLACE 15% | +0.0319 [+0.0095, +0.0580] | +0.2641 [+0.2023, +0.3350] | 0.12 [0.04, 0.19] | λ < BE | 1.00 | +0.0319 [+0.0095, +0.0580] | -0.0341 [-0.0515, -0.0183] | -0.1002 [-0.1238, -0.0781] | -0.2322 [-0.2849, -0.1835] | -0.3643 [-0.4513, -0.2850] | -0.4963 [-0.6177, -0.3872] |
| θ REPLACE 20% | +0.0231 [-0.0001, +0.0486] | +0.2607 [+0.1997, +0.3317] | 0.09 [-0.00, 0.16] | λ < BE | 0.97 | +0.0231 [-0.0001, +0.0486] | -0.0420 [-0.0621, -0.0258] | -0.1072 [-0.1335, -0.0837] | -0.2376 [-0.2933, -0.1860] | -0.3680 [-0.4571, -0.2864] | -0.4983 [-0.6220, -0.3860] |
| θ REPLACE 30% | +0.0094 [-0.0188, +0.0365] | +0.2540 [+0.1936, +0.3237] | 0.04 [-0.08, 0.12] | λ < BE | 0.75 | +0.0094 [-0.0188, +0.0365] | -0.0541 [-0.0813, -0.0347] | -0.1176 [-0.1498, -0.0908] | -0.2446 [-0.3019, -0.1915] | -0.3716 [-0.4614, -0.2902] | -0.4986 [-0.6218, -0.3879] |
| θ REPLACE 43% | -0.0110 [-0.0442, +0.0174] | +0.2448 [+0.1831, +0.3138] | -0.05 [-0.21, 0.06] | never | 0.24 | -0.0110 [-0.0442, +0.0174] | -0.0722 [-0.1041, -0.0472] | -0.1334 [-0.1711, -0.1019] | -0.2559 [-0.3176, -0.1984] | -0.3783 [-0.4717, -0.2925] | -0.5007 [-0.6289, -0.3851] |
| θ OR 1% | +0.0006 [+0.0000, +0.0019] | +0.0000 [+0.0000, +0.0000] | — | always | 0.37 | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] | +0.0006 [+0.0000, +0.0019] |
| θ OR 2% | +0.0000 [+0.0000, +0.0000] | -0.0036 [-0.0066, -0.0011] | -0.00 [-0.00, 0.00] | always | 0.00 | +0.0000 [+0.0000, +0.0000] | +0.0009 [+0.0003, +0.0017] | +0.0018 [+0.0005, +0.0033] | +0.0036 [+0.0011, +0.0066] | +0.0054 [+0.0016, +0.0099] | +0.0072 [+0.0021, +0.0132] |
| θ OR 5% | -0.0012 [-0.0034, +0.0006] | -0.0071 [-0.0113, -0.0037] | 0.17 [-0.09, 0.53] | λ > BE | 0.90 | -0.0012 [-0.0034, +0.0006] | +0.0006 [-0.0016, +0.0024] | +0.0023 [-0.0001, +0.0048] | +0.0059 [+0.0022, +0.0101] | +0.0095 [+0.0042, +0.0157] | +0.0130 [+0.0061, +0.0212] |
| θ OR 10% | -0.0025 [-0.0055, -0.0005] | -0.0124 [-0.0191, -0.0072] | 0.20 [0.04, 0.47] | λ > BE | 1.00 | -0.0025 [-0.0055, -0.0005] | +0.0006 [-0.0025, +0.0030] | +0.0037 [+0.0003, +0.0072] | +0.0099 [+0.0047, +0.0164] | +0.0161 [+0.0084, +0.0258] | +0.0223 [+0.0122, +0.0353] |
| θ OR 15% | -0.0083 [-0.0161, -0.0030] | -0.0137 [-0.0202, -0.0082] | 0.60 [0.21, 1.29] | λ > BE | 1.00 | -0.0083 [-0.0161, -0.0030] | -0.0049 [-0.0126, +0.0007] | -0.0014 [-0.0091, +0.0047] | +0.0054 [-0.0033, +0.0137] | +0.0122 [+0.0022, +0.0233] | +0.0191 [+0.0068, +0.0327] |
| θ OR 20% | -0.0122 [-0.0255, -0.0034] | -0.0151 [-0.0222, -0.0094] | 0.80 [0.23, 1.81] | λ > BE | 1.00 | -0.0122 [-0.0255, -0.0034] | -0.0084 [-0.0214, +0.0002] | -0.0046 [-0.0173, +0.0044] | +0.0030 [-0.0102, +0.0135] | +0.0105 [-0.0039, +0.0232] | +0.0181 [+0.0024, +0.0332] |
| θ OR 30% | -0.0253 [-0.0458, -0.0115] | -0.0199 [-0.0286, -0.0127] | 1.28 [0.58, 2.49] | λ > BE | 1.00 | -0.0253 [-0.0458, -0.0115] | -0.0204 [-0.0408, -0.0068] | -0.0154 [-0.0360, -0.0018] | -0.0055 [-0.0262, +0.0097] | +0.0045 [-0.0177, +0.0217] | +0.0144 [-0.0085, +0.0342] |
| θ OR 43% | -0.0421 [-0.0689, -0.0224] | -0.0281 [-0.0389, -0.0189] | 1.50 [0.77, 2.70] | λ > BE | 1.00 | -0.0421 [-0.0689, -0.0224] | -0.0351 [-0.0618, -0.0155] | -0.0281 [-0.0550, -0.0084] | -0.0140 [-0.0416, +0.0076] | +0.0000 [-0.0282, +0.0243] | +0.0141 [-0.0157, +0.0420] |
| re-tuned D(0.06) 1% | +0.0459 [+0.0216, +0.0764] | +0.2397 [+0.1788, +0.3148] | 0.19 [0.09, 0.30] | λ < BE | 1.00 | +0.0459 [+0.0216, +0.0764] | -0.0140 [-0.0382, +0.0110] | -0.0739 [-0.1081, -0.0430] | -0.1938 [-0.2591, -0.1358] | -0.3136 [-0.4139, -0.2273] | -0.4335 [-0.5707, -0.3157] |
| re-tuned D(0.06) 2% | +0.0403 [+0.0194, +0.0654] | +0.2011 [+0.1426, +0.2706] | 0.20 [0.10, 0.32] | λ < BE | 1.00 | +0.0403 [+0.0194, +0.0654] | -0.0100 [-0.0331, +0.0128] | -0.0602 [-0.0941, -0.0299] | -0.1608 [-0.2246, -0.1054] | -0.2613 [-0.3567, -0.1778] | -0.3619 [-0.4915, -0.2502] |
| re-tuned D(0.06) 5% | +0.0271 [+0.0128, +0.0442] | +0.1006 [+0.0717, +0.1337] | 0.27 [0.13, 0.49] | λ < BE | 1.00 | +0.0271 [+0.0128, +0.0442] | +0.0020 [-0.0137, +0.0209] | -0.0232 [-0.0436, -0.0010] | -0.0735 [-0.1078, -0.0404] | -0.1238 [-0.1737, -0.0786] | -0.1741 [-0.2400, -0.1146] |
| re-tuned D(0.06) 10% | +0.0129 [+0.0043, +0.0246] | +0.0502 [+0.0345, +0.0679] | 0.26 [0.09, 0.54] | λ < BE | 1.00 | +0.0129 [+0.0043, +0.0246] | +0.0003 [-0.0090, +0.0128] | -0.0122 [-0.0243, +0.0018] | -0.0373 [-0.0573, -0.0177] | -0.0624 [-0.0907, -0.0359] | -0.0875 [-0.1241, -0.0543] |
| re-tuned D(0.06) 15% | +0.0081 [+0.0027, +0.0151] | +0.0268 [+0.0150, +0.0397] | 0.30 [0.09, 0.74] | λ < BE | 1.00 | +0.0081 [+0.0027, +0.0151] | +0.0014 [-0.0054, +0.0093] | -0.0053 [-0.0143, +0.0043] | -0.0187 [-0.0335, -0.0044] | -0.0321 [-0.0533, -0.0128] | -0.0455 [-0.0731, -0.0204] |
| re-tuned D(0.06) 20% | +0.0028 [+0.0008, +0.0053] | +0.0101 [+0.0033, +0.0179] | 0.28 [0.09, 0.91] | λ < BE | 1.00 | +0.0028 [+0.0008, +0.0053] | +0.0003 [-0.0022, +0.0033] | -0.0022 [-0.0063, +0.0019] | -0.0073 [-0.0149, -0.0004] | -0.0123 [-0.0239, -0.0022] | -0.0174 [-0.0329, -0.0038] |
| re-tuned D(0.06) 30% | +0.0020 [+0.0005, +0.0041] | +0.0047 [+0.0018, +0.0079] | 0.43 [0.09, 1.53] | λ < BE | 0.99 | +0.0020 [+0.0005, +0.0041] | +0.0008 [-0.0010, +0.0031] | -0.0003 [-0.0028, +0.0023] | -0.0027 [-0.0065, +0.0011] | -0.0050 [-0.0102, +0.0001] | -0.0074 [-0.0142, -0.0010] |
| re-tuned D(0.06) 43% | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | — | — | 1.00 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | +0.0286 [-0.0003, +0.0636] | +0.2378 [+0.1712, +0.3149] | 0.12 [-0.00, 0.22] | λ < BE | 0.97 | +0.0286 [-0.0003, +0.0636] | -0.0309 [-0.0542, -0.0068] | -0.0904 [-0.1175, -0.0652] | -0.2093 [-0.2638, -0.1576] | -0.3282 [-0.4190, -0.2452] | -0.4471 [-0.5730, -0.3334] |

**continuous**

| arm | Δrecall | Δconfusion | break-even λ | D > 0 when | same-sign | D(0) | D(0.25) | D(0.5) | D(1) | D(1.5) | D(2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| incumbent allowance ablation α = 0 | -0.1283 [-0.1568, -0.1033] | -0.1762 [-0.2595, -0.1059] | 0.73 [0.46, 1.26] | λ > BE | 1.00 | -0.1283 [-0.1568, -0.1033] | -0.0842 [-0.1185, -0.0513] | -0.0402 [-0.0868, +0.0100] | +0.0479 [-0.0297, +0.1378] | +0.1360 [+0.0269, +0.2653] | +0.2240 [+0.0801, +0.3956] |
| incumbent allowance ablation α = 0.03 | -0.0343 [-0.0462, -0.0242] | -0.0892 [-0.1316, -0.0512] | 0.38 [0.21, 0.72] | λ > BE | 1.00 | -0.0343 [-0.0462, -0.0242] | -0.0120 [-0.0284, +0.0051] | +0.0103 [-0.0130, +0.0364] | +0.0549 [+0.0153, +0.1022] | +0.0995 [+0.0417, +0.1680] | +0.1441 [+0.0676, +0.2337] |
| S_A REPLACE 1% | +0.0497 [+0.0243, +0.0813] | +0.3052 [+0.2393, +0.3771] | 0.16 [0.09, 0.24] | λ < BE | 1.00 | +0.0497 [+0.0243, +0.0813] | -0.0266 [-0.0494, -0.0033] | -0.1029 [-0.1328, -0.0768] | -0.2555 [-0.3146, -0.2018] | -0.4081 [-0.4996, -0.3245] | -0.5607 [-0.6855, -0.4445] |
| S_A REPLACE 2% | +0.0486 [+0.0232, +0.0804] | +0.2882 [+0.2254, +0.3565] | 0.17 [0.09, 0.25] | λ < BE | 1.00 | +0.0486 [+0.0232, +0.0804] | -0.0234 [-0.0456, -0.0003] | -0.0955 [-0.1232, -0.0702] | -0.2395 [-0.2961, -0.1883] | -0.3836 [-0.4722, -0.3043] | -0.5277 [-0.6483, -0.4176] |
| S_A REPLACE 5% | +0.0457 [+0.0214, +0.0760] | +0.2612 [+0.2031, +0.3278] | 0.17 [0.09, 0.25] | λ < BE | 1.00 | +0.0457 [+0.0214, +0.0760] | -0.0197 [-0.0394, +0.0008] | -0.0850 [-0.1098, -0.0630] | -0.2156 [-0.2647, -0.1698] | -0.3462 [-0.4264, -0.2720] | -0.4768 [-0.5889, -0.3744] |
| S_A REPLACE 10% | +0.0444 [+0.0199, +0.0749] | +0.2482 [+0.1918, +0.3140] | 0.18 [0.09, 0.26] | λ < BE | 1.00 | +0.0444 [+0.0199, +0.0749] | -0.0177 [-0.0369, +0.0023] | -0.0797 [-0.1033, -0.0586] | -0.2038 [-0.2504, -0.1608] | -0.3279 [-0.4044, -0.2584] | -0.4520 [-0.5614, -0.3564] |
| S_A REPLACE 15% | +0.0414 [+0.0173, +0.0722] | +0.2391 [+0.1845, +0.3055] | 0.17 [0.08, 0.26] | λ < BE | 1.00 | +0.0414 [+0.0173, +0.0722] | -0.0183 [-0.0378, +0.0016] | -0.0781 [-0.1013, -0.0572] | -0.1977 [-0.2441, -0.1549] | -0.3172 [-0.3944, -0.2490] | -0.4368 [-0.5450, -0.3419] |
| S_A REPLACE 20% | +0.0405 [+0.0159, +0.0717] | +0.2296 [+0.1732, +0.2972] | 0.18 [0.08, 0.26] | λ < BE | 1.00 | +0.0405 [+0.0159, +0.0717] | -0.0169 [-0.0365, +0.0036] | -0.0743 [-0.0978, -0.0533] | -0.1891 [-0.2361, -0.1457] | -0.3040 [-0.3840, -0.2346] | -0.4188 [-0.5309, -0.3217] |
| S_A REPLACE 30% | +0.0354 [+0.0097, +0.0672] | +0.2233 [+0.1630, +0.2924] | 0.16 [0.05, 0.26] | λ < BE | 1.00 | +0.0354 [+0.0097, +0.0672] | -0.0205 [-0.0420, +0.0020] | -0.0763 [-0.1025, -0.0528] | -0.1879 [-0.2383, -0.1401] | -0.2996 [-0.3818, -0.2237] | -0.4113 [-0.5277, -0.3072] |
| S_A REPLACE 43% | +0.0295 [+0.0019, +0.0617] | +0.2200 [+0.1579, +0.2897] | 0.13 [0.01, 0.24] | λ < BE | 0.99 | +0.0295 [+0.0019, +0.0617] | -0.0255 [-0.0486, -0.0030] | -0.0806 [-0.1072, -0.0567] | -0.1906 [-0.2412, -0.1414] | -0.3006 [-0.3839, -0.2241] | -0.4106 [-0.5271, -0.3035] |
| S_A OR 1% | -0.0011 [-0.0033, +0.0003] | +0.0000 [+0.0000, +0.0000] | — | never | 0.04 | -0.0011 [-0.0033, +0.0003] | -0.0011 [-0.0033, +0.0003] | -0.0011 [-0.0033, +0.0003] | -0.0011 [-0.0033, +0.0003] | -0.0011 [-0.0033, +0.0003] | -0.0011 [-0.0033, +0.0003] |
| S_A OR 2% | -0.0014 [-0.0030, -0.0001] | -0.0005 [-0.0013, +0.0000] | 3.03 [0.30, 11.32] | λ > BE | 0.86 | -0.0014 [-0.0030, -0.0001] | -0.0013 [-0.0029, -0.0000] | -0.0012 [-0.0027, +0.0001] | -0.0009 [-0.0024, +0.0004] | -0.0007 [-0.0023, +0.0008] | -0.0005 [-0.0021, +0.0013] |
| S_A OR 5% | -0.0016 [-0.0033, -0.0001] | -0.0014 [-0.0039, +0.0000] | 1.17 [-311.43, 167.37] | λ > BE | 0.94 | -0.0016 [-0.0033, -0.0001] | -0.0013 [-0.0030, +0.0003] | -0.0009 [-0.0029, +0.0011] | -0.0002 [-0.0026, +0.0028] | +0.0004 [-0.0025, +0.0046] | +0.0011 [-0.0024, +0.0066] |
| S_A OR 10% | -0.0010 [-0.0024, +0.0000] | -0.0028 [-0.0060, -0.0004] | 0.36 [-0.00, 3.04] | λ > BE | 0.97 | -0.0010 [-0.0024, +0.0000] | -0.0003 [-0.0018, +0.0010] | +0.0004 [-0.0015, +0.0023] | +0.0018 [-0.0010, +0.0051] | +0.0033 [-0.0007, +0.0081] | +0.0047 [-0.0005, +0.0111] |
| S_A OR 15% | -0.0023 [-0.0046, -0.0004] | -0.0046 [-0.0085, -0.0010] | 0.51 [0.07, 3.05] | λ > BE | 0.99 | -0.0023 [-0.0046, -0.0004] | -0.0012 [-0.0038, +0.0012] | -0.0001 [-0.0031, +0.0030] | +0.0022 [-0.0024, +0.0070] | +0.0045 [-0.0017, +0.0111] | +0.0068 [-0.0011, +0.0154] |
| S_A OR 20% | -0.0034 [-0.0056, -0.0012] | -0.0088 [-0.0143, -0.0040] | 0.38 [0.13, 0.97] | λ > BE | 1.00 | -0.0034 [-0.0056, -0.0012] | -0.0011 [-0.0037, +0.0014] | +0.0011 [-0.0023, +0.0044] | +0.0055 [+0.0002, +0.0111] | +0.0099 [+0.0023, +0.0180] | +0.0143 [+0.0043, +0.0251] |
| S_A OR 30% | -0.0071 [-0.0121, -0.0032] | -0.0142 [-0.0230, -0.0065] | 0.50 [0.20, 1.27] | λ > BE | 1.00 | -0.0071 [-0.0121, -0.0032] | -0.0035 [-0.0091, +0.0010] | +0.0000 [-0.0065, +0.0060] | +0.0072 [-0.0020, +0.0170] | +0.0143 [+0.0018, +0.0282] | +0.0214 [+0.0053, +0.0397] |
| S_A OR 43% | -0.0138 [-0.0209, -0.0085] | -0.0171 [-0.0265, -0.0081] | 0.81 [0.41, 1.99] | λ > BE | 1.00 | -0.0138 [-0.0209, -0.0085] | -0.0095 [-0.0172, -0.0035] | -0.0053 [-0.0144, +0.0020] | +0.0033 [-0.0088, +0.0143] | +0.0118 [-0.0042, +0.0267] | +0.0203 [+0.0001, +0.0398] |
| θ REPLACE 1% | +0.0497 [+0.0244, +0.0813] | +0.3145 [+0.2464, +0.3849] | 0.16 [0.08, 0.23] | λ < BE | 1.00 | +0.0497 [+0.0244, +0.0813] | -0.0289 [-0.0509, -0.0068] | -0.1075 [-0.1358, -0.0816] | -0.2647 [-0.3221, -0.2101] | -0.4220 [-0.5129, -0.3350] | -0.5792 [-0.7040, -0.4592] |
| θ REPLACE 2% | +0.0496 [+0.0243, +0.0811] | +0.2838 [+0.2208, +0.3536] | 0.17 [0.09, 0.25] | λ < BE | 1.00 | +0.0496 [+0.0243, +0.0811] | -0.0214 [-0.0428, +0.0004] | -0.0923 [-0.1192, -0.0678] | -0.2342 [-0.2878, -0.1836] | -0.3761 [-0.4633, -0.2959] | -0.5180 [-0.6385, -0.4061] |
| θ REPLACE 5% | +0.0459 [+0.0207, +0.0778] | +0.2578 [+0.1986, +0.3244] | 0.18 [0.09, 0.26] | λ < BE | 1.00 | +0.0459 [+0.0207, +0.0778] | -0.0185 [-0.0384, +0.0021] | -0.0830 [-0.1064, -0.0616] | -0.2119 [-0.2594, -0.1679] | -0.3408 [-0.4197, -0.2683] | -0.4697 [-0.5805, -0.3678] |
| θ REPLACE 10% | +0.0421 [+0.0172, +0.0734] | +0.2482 [+0.1898, +0.3160] | 0.17 [0.08, 0.25] | λ < BE | 1.00 | +0.0421 [+0.0172, +0.0734] | -0.0199 [-0.0392, +0.0003] | -0.0820 [-0.1034, -0.0619] | -0.2061 [-0.2523, -0.1621] | -0.3302 [-0.4084, -0.2583] | -0.4543 [-0.5639, -0.3534] |
| θ REPLACE 15% | +0.0313 [+0.0090, +0.0568] | +0.2450 [+0.1874, +0.3099] | 0.13 [0.04, 0.20] | λ < BE | 1.00 | +0.0313 [+0.0090, +0.0568] | -0.0300 [-0.0472, -0.0141] | -0.0913 [-0.1137, -0.0705] | -0.2138 [-0.2610, -0.1691] | -0.3363 [-0.4147, -0.2633] | -0.4588 [-0.5672, -0.3571] |
| θ REPLACE 20% | +0.0234 [+0.0011, +0.0478] | +0.2423 [+0.1855, +0.3067] | 0.10 [0.00, 0.17] | λ < BE | 0.98 | +0.0234 [+0.0011, +0.0478] | -0.0372 [-0.0559, -0.0216] | -0.0978 [-0.1214, -0.0761] | -0.2189 [-0.2686, -0.1720] | -0.3401 [-0.4188, -0.2644] | -0.4612 [-0.5719, -0.3575] |
| θ REPLACE 30% | +0.0078 [-0.0200, +0.0337] | +0.2361 [+0.1794, +0.2986] | 0.03 [-0.09, 0.12] | λ < BE | 0.71 | +0.0078 [-0.0200, +0.0337] | -0.0513 [-0.0764, -0.0323] | -0.1103 [-0.1395, -0.0853] | -0.2283 [-0.2803, -0.1793] | -0.3464 [-0.4255, -0.2708] | -0.4644 [-0.5728, -0.3619] |
| θ REPLACE 43% | -0.0132 [-0.0461, +0.0144] | +0.2275 [+0.1692, +0.2903] | -0.06 [-0.23, 0.06] | never | 0.18 | -0.0132 [-0.0461, +0.0144] | -0.0700 [-0.1005, -0.0458] | -0.1269 [-0.1620, -0.0972] | -0.2407 [-0.2972, -0.1880] | -0.3544 [-0.4379, -0.2737] | -0.4682 [-0.5798, -0.3592] |
| θ OR 1% | +0.0003 [-0.0002, +0.0011] | -0.0005 [-0.0016, +0.0000] | -0.68 [-2.23, 0.38] | always | 0.12 | +0.0003 [-0.0002, +0.0011] | +0.0005 [-0.0002, +0.0012] | +0.0006 [-0.0002, +0.0015] | +0.0008 [-0.0002, +0.0020] | +0.0011 [-0.0002, +0.0028] | +0.0013 [-0.0002, +0.0035] |
| θ OR 2% | +0.0000 [-0.0003, +0.0004] | -0.0022 [-0.0041, -0.0005] | -0.01 [-0.24, 0.19] | always | 0.47 | +0.0000 [-0.0003, +0.0004] | +0.0006 [+0.0001, +0.0011] | +0.0011 [+0.0002, +0.0021] | +0.0022 [+0.0005, +0.0041] | +0.0033 [+0.0008, +0.0061] | +0.0043 [+0.0010, +0.0082] |
| θ OR 5% | -0.0009 [-0.0026, +0.0005] | -0.0042 [-0.0066, -0.0020] | 0.20 [-0.14, 0.70] | λ > BE | 0.88 | -0.0009 [-0.0026, +0.0005] | +0.0002 [-0.0016, +0.0016] | +0.0012 [-0.0006, +0.0028] | +0.0033 [+0.0009, +0.0058] | +0.0054 [+0.0020, +0.0090] | +0.0075 [+0.0030, +0.0121] |
| θ OR 10% | -0.0027 [-0.0057, -0.0007] | -0.0092 [-0.0144, -0.0051] | 0.30 [0.07, 0.71] | λ > BE | 1.00 | -0.0027 [-0.0057, -0.0007] | -0.0004 [-0.0034, +0.0019] | +0.0019 [-0.0014, +0.0048] | +0.0064 [+0.0020, +0.0117] | +0.0110 [+0.0049, +0.0189] | +0.0156 [+0.0076, +0.0261] |
| θ OR 15% | -0.0093 [-0.0174, -0.0038] | -0.0101 [-0.0153, -0.0059] | 0.92 [0.37, 1.98] | λ > BE | 1.00 | -0.0093 [-0.0174, -0.0038] | -0.0068 [-0.0147, -0.0013] | -0.0043 [-0.0122, +0.0015] | +0.0008 [-0.0079, +0.0079] | +0.0058 [-0.0034, +0.0150] | +0.0109 [+0.0002, +0.0224] |
| θ OR 20% | -0.0130 [-0.0254, -0.0048] | -0.0113 [-0.0169, -0.0066] | 1.15 [0.42, 2.50] | λ > BE | 1.00 | -0.0130 [-0.0254, -0.0048] | -0.0102 [-0.0222, -0.0021] | -0.0074 [-0.0193, +0.0010] | -0.0017 [-0.0139, +0.0075] | +0.0039 [-0.0093, +0.0149] | +0.0095 [-0.0046, +0.0225] |
| θ OR 30% | -0.0275 [-0.0474, -0.0137] | -0.0155 [-0.0225, -0.0098] | 1.77 [0.85, 3.41] | λ > BE | 1.00 | -0.0275 [-0.0474, -0.0137] | -0.0237 [-0.0434, -0.0100] | -0.0198 [-0.0396, -0.0060] | -0.0120 [-0.0323, +0.0027] | -0.0042 [-0.0248, +0.0118] | +0.0035 [-0.0184, +0.0218] |
| θ OR 43% | -0.0452 [-0.0711, -0.0261] | -0.0225 [-0.0318, -0.0147] | 2.01 [1.08, 3.55] | λ > BE | 1.00 | -0.0452 [-0.0711, -0.0261] | -0.0396 [-0.0653, -0.0208] | -0.0340 [-0.0597, -0.0150] | -0.0227 [-0.0491, -0.0023] | -0.0115 [-0.0382, +0.0113] | -0.0003 [-0.0282, +0.0254] |
| re-tuned D(0.06) 1% | +0.0462 [+0.0231, +0.0747] | +0.2178 [+0.1633, +0.2875] | 0.21 [0.11, 0.32] | λ < BE | 1.00 | +0.0462 [+0.0231, +0.0747] | -0.0083 [-0.0312, +0.0152] | -0.0628 [-0.0949, -0.0333] | -0.1717 [-0.2317, -0.1209] | -0.2806 [-0.3745, -0.2032] | -0.3895 [-0.5169, -0.2862] |
| re-tuned D(0.06) 2% | +0.0413 [+0.0209, +0.0656] | +0.1793 [+0.1276, +0.2444] | 0.23 [0.12, 0.37] | λ < BE | 1.00 | +0.0413 [+0.0209, +0.0656] | -0.0035 [-0.0249, +0.0184] | -0.0483 [-0.0798, -0.0197] | -0.1380 [-0.1961, -0.0888] | -0.2276 [-0.3159, -0.1540] | -0.3172 [-0.4376, -0.2174] |
| re-tuned D(0.06) 5% | +0.0262 [+0.0129, +0.0425] | +0.0891 [+0.0638, +0.1177] | 0.29 [0.15, 0.52] | λ < BE | 1.00 | +0.0262 [+0.0129, +0.0425] | +0.0040 [-0.0103, +0.0214] | -0.0183 [-0.0362, +0.0015] | -0.0628 [-0.0926, -0.0346] | -0.1073 [-0.1500, -0.0688] | -0.1519 [-0.2087, -0.1018] |
| re-tuned D(0.06) 10% | +0.0135 [+0.0056, +0.0243] | +0.0438 [+0.0300, +0.0600] | 0.31 [0.12, 0.63] | λ < BE | 1.00 | +0.0135 [+0.0056, +0.0243] | +0.0026 [-0.0064, +0.0142] | -0.0084 [-0.0201, +0.0046] | -0.0303 [-0.0489, -0.0125] | -0.0522 [-0.0784, -0.0287] | -0.0741 [-0.1081, -0.0447] |
| re-tuned D(0.06) 15% | +0.0074 [+0.0028, +0.0136] | +0.0246 [+0.0140, +0.0363] | 0.30 [0.11, 0.72] | λ < BE | 1.00 | +0.0074 [+0.0028, +0.0136] | +0.0013 [-0.0045, +0.0084] | -0.0049 [-0.0127, +0.0038] | -0.0172 [-0.0303, -0.0043] | -0.0295 [-0.0483, -0.0119] | -0.0418 [-0.0666, -0.0193] |
| re-tuned D(0.06) 20% | +0.0029 [+0.0011, +0.0051] | +0.0087 [+0.0033, +0.0155] | 0.33 [0.13, 0.95] | λ < BE | 1.00 | +0.0029 [+0.0011, +0.0051] | +0.0007 [-0.0015, +0.0032] | -0.0015 [-0.0050, +0.0020] | -0.0058 [-0.0126, -0.0002] | -0.0102 [-0.0202, -0.0019] | -0.0145 [-0.0278, -0.0035] |
| re-tuned D(0.06) 30% | +0.0016 [+0.0003, +0.0033] | +0.0038 [+0.0014, +0.0064] | 0.42 [0.08, 1.48] | λ < BE | 1.00 | +0.0016 [+0.0003, +0.0033] | +0.0007 [-0.0008, +0.0025] | -0.0003 [-0.0022, +0.0019] | -0.0022 [-0.0053, +0.0008] | -0.0041 [-0.0083, -0.0000] | -0.0060 [-0.0114, -0.0008] |
| re-tuned D(0.06) 43% | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | — | — | 1.00 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| S_A REPLACE, max-volume t = 0.002 (post hoc sensitivity, not adoption-eligible) | +0.0237 [-0.0046, +0.0568] | +0.2157 [+0.1554, +0.2862] | 0.11 [-0.03, 0.22] | λ < BE | 0.94 | +0.0237 [-0.0046, +0.0568] | -0.0302 [-0.0536, -0.0073] | -0.0841 [-0.1104, -0.0601] | -0.1919 [-0.2422, -0.1441] | -0.2998 [-0.3830, -0.2228] | -0.4076 [-0.5261, -0.3015] |

![D(λ) vs λ](../outputs/dperp/fig/d_lambda.png)

*Figure: pass/fail D(λ) vs λ ∈ [0, 2] for every Phase 2 arm, one panel per arm (rows = families), pointwise 95% image-bootstrap bands; dashed line λ = 0.25 (`outputs/dperp/fig/d_lambda.png`; untracked, regenerate with `dperp/plots.py dlam`).*


## Closing summary (owner decision, 2026-11-20)

**Maxwell's absolute d⊥ cue (S_A) is not adopted**, neither as the default material channel nor as an added channel.
The material detector stays the working default (H29 + H35-SB). The skip-analogue REPLACE arm was not run, by owner
decision.

**Frozen records** (`frozen_drafts/dperp/`, all "not adopted"; `dperp/freeze.py verify` reproduces each one bit for
bit on all 46 images):
- S_A REPLACE, t = 0.175;
- S_A OR, t = 0.296;
- θ OR at the 2% point, t = 0.276 (post hoc, not supported out of sample).

There is no power estimate, and the ~54 fresh images were not spent.

**Results:**

| question | result |
|---|---|
| Does the detector already use d⊥? | Yes. It thresholds (d⊥ − 0.06 \|d∥\|) / √(0.03² + texture), and the 0.06 shadow allowance is an angle of 3.4° (atan 0.06). On untextured surfaces this is d⊥ ≥ 0.06 + 0.06 \|d∥\|. |
| Pair level, pure d⊥ vs the incumbent | Below. AUC 0.753 vs 0.809, ΔAUC −0.056 [−0.100, −0.013]. |
| Pair level, like for like (both maximised along the segment) | Level. +0.018 [−0.033, +0.070]; no weighted pointwise CI excludes 0. |
| S_A REPLACE (default channel), out of sample | D(0.25) −0.022 [−0.044, −0.002]. Break-even λ 0.16 [0.07, 0.25]; D > 0 only below it. Releases 197–238 lightness-like and 252–331 chromatic material pairs into the illumination map. |
| S_A OR (added channel), out of sample | D(0.25) −0.003 [−0.007, +0.002]. Break-even λ 0.39 [−0.08, 2.11], unstable. Adds at most 15 lightness-like and 9 chromatic material pairs, and loses none. |
| Caveat on REPLACE | It was tested with a fine + coarse S_A gate and no skip analogue. Its material volume is capped at 211k px against H29's 882k. |
| Incumbent shadow-allowance ablation (not Maxwell's cue) | α = 0 and α = 0.03 not adopted at λ = 0.25. Break-even λ 0.64 [0.43, 1.07] and 0.35 [0.19, 0.66]. Conversion: λ = 0.456 κ, so λ = 0.25 ≈ κ 0.55. |
| θ | Post hoc, not supported out of sample. |

**Paragraph for Prof. Maxwell.**

Our material detector already thresholds the ISD-perpendicular distance d⊥: it asks whether the log-RGB difference
across a boundary leaves the illuminant direction by more than a shadow could. It does so with an angular shadow
allowance, so a boundary counts as material only if d⊥ exceeds 0.06 |d∥| plus a floor. That allowance is an angle of
3.4° (atan 0.06), about the 3.3° scatter we measure in the per-pixel ISD.

We tested your cue, d⊥ alone with no allowance, on the 46 annotated images.
- **Per boundary pair**, it separates material from shadow edges worse than the current
  statistic (AUC 0.753 vs 0.809). Measured the same way along the pair segment the two
  are level, but only because the current statistic degrades more under that treatment.
- **Chromatic material boundaries**, the case your argument targets, show the largest
  deficit: AUC 0.867 vs 0.946, worse at every operating point. The angle to the ISD on
  the same step matches the current statistic there (0.949). A likely reason is the
  mirror image of angle dilution: d⊥ = |Δ| sin θ shrinks for low-contrast material
  edges, which on these images seem to outweigh high-contrast pairs whose angle is
  diluted. We have not tested this split directly.
- **Lightness-like boundaries** (step within 15° of the ISD; white paint on asphalt
  belongs here, being a near-neutral step) are weak for every photometric statistic
  (AUC 0.67–0.76), and d⊥ is below the current one (0.687 vs 0.731). Geometry limits
  any form of the cue here: a lightness-only step has d⊥ = L·sin(ISD angle from
  neutral, typically 3–6°), while a shadow's ISD-error part is M·sin ε with ε up to
  about 3.3°. Both scale with step size, so absolute and angular forms rest on the same
  angle-vs-ε separation.
- **As an extra channel** added to the current detector, it newly catches at most about
  15 lightness-like and 9 chromatic material boundaries; the net effect is
  indistinguishable from zero.
- **As the only material statistic**, it lets hundreds of material boundaries back into
  the illumination map, gaining some recall on deep shadows but losing overall. This was
  tested with a two-scale confirmation and no strong-edge bypass, which caps its material
  volume at about a quarter of the current detector's.

A shadow's d⊥ is not zero, and has two parts. For a typical shadow (i pairs) it sits at a roughly depth-independent
floor: median 0.055–0.079 across depth quintiles (r = 0.09 pooled, 0.12 within images), comparable to the 90th
percentile on flat, edge-free surfaces (0.086). On top of that, ISD error adds a depth-dependent part, but on shadows
alone it shows only in the deepest fifth: the 75th percentile stays at 0.11–0.12 through the first four depth
quintiles and reaches 0.18 in the deepest. The measured per-image ISD scatter (ε ≈ 3.3°) bounds this part rather than
being typical: 67% of shadow pairs sit below |d∥|·sin ε. On untextured surfaces the incumbent's threshold already has
this two-part form, d⊥ ≥ 0.06 + 0.06|d∥|: a constant floor plus a proportional allowance at an angle of 3.4°, about ε.
In the allowance ablation (not Maxwell's cue), removing the proportional term costs recall most on the deepest shadow
pairs (−0.077, −0.104, −0.141 by tertile; recall uses i/b pairs). Shadows and lightness-like material boundaries
therefore overlap in d⊥ (weighted medians 0.071 vs 0.170; 17% vs 49% above 0.175) and separate mainly by angle (median
1.7° vs 4.5°).

So the absolute cue on its own does not beat the allowance-based statistic we already
use. The colour-blind (lightness-like) material boundaries remain the open problem:
every photometric statistic we tried, including d⊥, reaches at most AUC 0.76 on them
(|s(4)|-weighted).

**Study 1 status.** The d⊥ reopening is closed. The rule track is paused again, and the precision review (dev
sub-deck) resumes where it stopped.

## Descriptive: d⊥ by class (owner query, read-only)

Aggregates only, pooled over the 46 images; nothing here changes a decision. Code: `dperp/desc_class.py`. Full tables
(weighted and unweighted p5–p95, means with CIs, all four scopes) are in `outputs/dperp/class_section.md` and
`outputs/dperp/class_stats.json`.
- **Weights:** weighted = |s(4)|. CIs are 95% image-bootstrap intervals (2000 draws, seed 0).
- **Classes:** lightness-like / chromatic m = the export's ISD angle ≤ 15° / > 15°.

**Three measurements of d⊥ (with their |d∥|):**
- **S_A:** the scale-4 step at te ± 8 px, as in `pairs.csv`.
- **Half-disk at crossing:** the detector's fine-pass dmu and |dpar| at the crossing pixel. This is the pixel of the
  stored D(0.06)-at-crossing; the detector's D there matches it on all 5,011 pairs.
- **Export patch:** the annotation export's patch-median dperp / dpar. These are undefined on 1 b and 4 m pairs, which
  are dropped for this measurement only.

| measurement | class | n | d⊥ w median | d⊥ w mean | d⊥ u mean | w share > 0.06 / 0.089 / 0.175 / 0.296 | \|d∥\| w median | w median angle ° |
|---|---|---|---|---|---|---|---|---|
| S_A | i | 2312 | 0.071 [0.061, 0.085] | 0.118 [0.086, 0.162] | 0.117 [0.081, 0.178] | 0.57 / 0.40 / 0.17 / 0.08 | 2.71 | 1.7 |
| S_A | b | 389 | 0.120 [0.086, 0.176] | 0.189 [0.136, 0.263] | 0.165 [0.121, 0.233] | 0.73 / 0.61 / 0.35 / 0.19 | 2.85 | 2.3 |
| S_A | i∪b | 2701 | 0.076 [0.065, 0.092] | 0.129 [0.097, 0.172] | 0.124 [0.090, 0.179] | 0.59 / 0.43 / 0.20 / 0.10 | 2.73 | 1.8 |
| S_A | m (all) | 2310 | 0.224 [0.186, 0.262] | 0.346 [0.277, 0.437] | 0.283 [0.223, 0.353] | 0.87 / 0.80 / 0.60 / 0.37 | 1.70 | 7.3 |
| S_A | lightness-like m | 1191 | 0.170 [0.139, 0.213] | 0.207 [0.173, 0.246] | 0.149 [0.128, 0.172] | 0.82 / 0.73 / 0.49 / 0.21 | 2.15 | 4.5 |
| S_A | chromatic m | 1115 | 0.451 [0.335, 0.592] | 0.588 [0.454, 0.759] | 0.425 [0.324, 0.552] | 0.95 / 0.92 / 0.80 / 0.64 | 1.21 | 19.0 |
| half-disk at crossing | i | 2312 | 0.045 [0.034, 0.063] | 0.092 [0.070, 0.115] | 0.087 [0.068, 0.108] | 0.42 / 0.32 / 0.16 / 0.07 | 0.28 | 7.0 |
| half-disk at crossing | b | 389 | 0.128 [0.093, 0.173] | 0.209 [0.160, 0.276] | 0.196 [0.161, 0.243] | 0.70 / 0.59 / 0.39 / 0.25 | 1.05 | 8.1 |
| half-disk at crossing | i∪b | 2701 | 0.051 [0.039, 0.074] | 0.109 [0.085, 0.135] | 0.103 [0.083, 0.123] | 0.46 / 0.36 / 0.19 / 0.10 | 0.34 | 7.1 |
| half-disk at crossing | m (all) | 2310 | 0.286 [0.234, 0.352] | 0.424 [0.341, 0.518] | 0.376 [0.307, 0.452] | 0.86 / 0.81 / 0.69 / 0.48 | 1.15 | 13.2 |
| half-disk at crossing | lightness-like m | 1191 | 0.211 [0.162, 0.266] | 0.252 [0.205, 0.307] | 0.200 [0.171, 0.235] | 0.79 / 0.72 / 0.57 / 0.32 | 1.25 | 8.2 |
| half-disk at crossing | chromatic m | 1115 | 0.614 [0.473, 0.733] | 0.728 [0.588, 0.883] | 0.563 [0.454, 0.684] | 0.98 / 0.96 / 0.90 / 0.75 | 1.06 | 29.5 |
| export patch | i | 2312 | 0.083 [0.072, 0.102] | 0.131 [0.104, 0.166] | 0.128 [0.103, 0.159] | 0.64 / 0.48 / 0.21 / 0.11 | 3.21 | 1.6 |
| export patch | b | 388 | 0.167 [0.121, 0.222] | 0.236 [0.173, 0.329] | 0.220 [0.165, 0.307] | 0.81 / 0.71 / 0.48 / 0.25 | 3.03 | 3.0 |
| export patch | i∪b | 2700 | 0.091 [0.077, 0.112] | 0.147 [0.117, 0.186] | 0.141 [0.116, 0.175] | 0.67 / 0.51 / 0.25 / 0.13 | 3.20 | 1.8 |
| export patch | m (all) | 2306 | 0.274 [0.232, 0.343] | 0.441 [0.356, 0.548] | 0.383 [0.308, 0.467] | 0.88 / 0.82 / 0.69 / 0.47 | 1.78 | 9.1 |
| export patch | lightness-like m | 1191 | 0.199 [0.161, 0.234] | 0.240 [0.199, 0.291] | 0.175 [0.150, 0.204] | 0.82 / 0.75 / 0.56 / 0.28 | 2.31 | 5.3 |
| export patch | chromatic m | 1115 | 0.649 [0.519, 0.797] | 0.798 [0.638, 0.982] | 0.606 [0.487, 0.741] | 0.98 / 0.96 / 0.92 / 0.80 | 1.06 | 29.4 |

**S_A by scope** (weighted median with CI; weighted share > 0.175):

| class | all 46 | without adke_neel_037 | glossy 21 | non-glossy 25 |
|---|---|---|---|---|
| i | 0.071 [0.061, 0.085]; 0.17 | 0.071 [0.060, 0.084]; 0.17 | 0.074 [0.062, 0.096]; 0.19 | 0.066 [0.050, 0.090]; 0.15 |
| b | 0.120 [0.086, 0.176]; 0.35 | 0.120 [0.084, 0.172]; 0.35 | 0.120 [0.078, 0.190]; 0.34 | 0.137 [0.080, 0.240]; 0.39 |
| i∪b | 0.076 [0.065, 0.092]; 0.20 | 0.076 [0.065, 0.091]; 0.20 | 0.078 [0.067, 0.105]; 0.21 | 0.071 [0.054, 0.094]; 0.18 |
| m (all) | 0.224 [0.186, 0.262]; 0.60 | 0.218 [0.182, 0.255]; 0.59 | 0.223 [0.175, 0.282]; 0.60 | 0.224 [0.174, 0.291]; 0.60 |
| lightness-like m | 0.170 [0.139, 0.213]; 0.49 | 0.170 [0.138, 0.215]; 0.49 | 0.167 [0.122, 0.217]; 0.48 | 0.175 [0.135, 0.241]; 0.50 |
| chromatic m | 0.451 [0.335, 0.592]; 0.80 | 0.415 [0.327, 0.520]; 0.79 | 0.488 [0.283, 0.701]; 0.80 | 0.401 [0.347, 0.521]; 0.80 |

**Flat-segment floor** (S_A on 4,600 edge-free segments, unweighted):
- p5 / p10 / p25 / p50 / p75 / p90 / p95 = 0.003 / 0.004 / 0.009 / 0.018 / 0.040 / 0.086 / 0.135;
- shares above 0.06 / 0.089 / 0.175 / 0.296 = 0.15 / 0.10 / 0.03 / 0.01.

![d⊥ by class](../outputs/dperp/fig/dperp_by_class.png)

*Figure: |s(4)|-weighted ECDFs of S_A for i, b, lightness-like m and chromatic m, with the unweighted flat-segment floor
(dashed); log x-axis; markers at 0.089 (flat p90), 0.175 (S_A REPLACE pick) and 0.296 (S_A OR pick)
(`outputs/dperp/fig/dperp_by_class.png`; untracked, regenerate with `dperp/plots.py cls`).*

**Owner ruling (2026-11-20):** every descriptive or mechanism statement about shadows uses i pairs only. Recall and
D(λ) keep their frozen i/b definition, and the Phase 2 outcomes stand. Below, every shadow figure is labelled i or
i/b.

**Reading (descriptive):**
- **Shadows (i) and lightness-like material overlap most.** S_A weighted medians are 0.071 for i, 0.120 for b, 0.170
  for lightness-like m and 0.451 for chromatic m.
  - At the REPLACE pick (0.175), 17% of i pairs are above, against 49% of lightness-like and 80% of chromatic m.
  - At the flat-surface p90 (0.089), 40% of i pairs are already above.
  - Weighted shares above 0.089 / 0.175 / 0.296: i 0.40 / 0.17 / 0.08; b 0.61 / 0.35 / 0.19; i/b 0.43 / 0.20 / 0.10.
- **The class separation is mostly in angle, not magnitude.** Weighted median angle d⊥/|d∥|: i 1.7°, b 2.3°,
  lightness-like m 4.5°, chromatic m 19.0°. Meanwhile |d∥| is larger for shadows (i: median 2.71; i/b 2.73) than
  for lightness-like m (2.15).
- **The half-disk values at the crossing measure something different.** They are the detector's d⊥ and d∥ at its
  best-D orientation, not across the step. For shadow (i) pairs that orientation often runs along the edge, because
  the allowance penalises the across-edge orientation. Hence the small |d∥| for i (median 0.28) and the larger angle.
  Compare those values only within this measurement.
- **The export patch medians** read slightly higher than S_A, both d⊥ and |d∥|: the patches sit at the segment ends,
  not ±8 px from the edge after σ-4 smoothing.
- **Without adke_neel_037** the chromatic-m median moves most (0.451 → 0.415); that image's 32 m pairs are all
  chromatic. The other class medians move by ≤ 0.006.
- **Glossy and non-glossy images** have the same class medians within their CIs.

### Shadows on i pairs only (owner ruling), alongside i/b and b

Code: `dperp/ionly.py` (`outputs/dperp/ionly.json`). The constructions are unchanged from the originals:
- **Recall risk:** Phase 1's table. |d∥| tertiles of the population; flag shares |s(4)|-weighted; S_A t* = 0.0886
  (Phase 1 pooled).
- **Depth quintiles:** the Maxwell paragraph's figures, unweighted. |d∥| quintiles of the population; within-image
  Spearman over images with ≥ 10 pairs of the population; ε_img from Study 1d.

These are descriptive. The recall and D(λ) results keep the i/b definition.

**Recall risk by |d∥| tertile:**

| population | tertile | \|d∥\| range | n | S_A p50 / p90 | D(0.06) > 2 | D(0.03) > 2 | D(0) > 2 | S_A > t* |
|---|---|---|---|---|---|---|---|---|
| i/b | 1 | 0.000–1.746 | 900 | 0.062 / 0.252 | 0.478 | 0.646 | 0.816 | 0.373 |
| i/b | 2 | 1.746–2.714 | 900 | 0.075 / 0.211 | 0.383 | 0.585 | 0.858 | 0.406 |
| i/b | 3 | 2.714–∞ | 901 | 0.076 / 0.312 | 0.449 | 0.658 | 0.933 | 0.469 |
| **i** | 1 | 0.000–1.730 | 771 | 0.061 / 0.244 | 0.430 | 0.612 | 0.798 | 0.364 |
| **i** | 2 | 1.730–2.705 | 770 | 0.073 / 0.191 | 0.345 | 0.546 | 0.837 | 0.401 |
| **i** | 3 | 2.705–∞ | 771 | 0.068 / 0.278 | 0.388 | 0.612 | 0.921 | 0.414 |
| b | 1 | 0.000–1.782 | 130 | 0.076 / 0.300 | 0.759 | 0.853 | 0.929 | 0.435 |
| b | 2 | 1.782–2.783 | 129 | 0.086 / 0.307 | 0.636 | 0.832 | 0.986 | 0.460 |
| b | 3 | 2.783–∞ | 130 | 0.157 / 0.446 | 0.763 | 0.892 | 0.994 | 0.750 |

**Depth quintiles (S_A, unweighted):**

| population | quintile | \|d∥\| range | n | S_A p50 | S_A p75 | S_A p90 | \|d∥\| sin ε p50 |
|---|---|---|---|---|---|---|---|
| i/b | 1 | 0.01–1.30 | 540 | 0.059 | 0.112 | 0.316 | 0.058 |
| i/b | 2 | 1.30–1.95 | 540 | 0.072 | 0.123 | 0.235 | 0.096 |
| i/b | 3 | 1.95–2.50 | 540 | 0.073 | 0.126 | 0.198 | 0.123 |
| i/b | 4 | 2.50–3.16 | 540 | 0.062 | 0.109 | 0.215 | 0.163 |
| i/b | 5 | 3.16–6.57 | 541 | 0.092 | 0.205 | 0.351 | 0.191 |
| **i** | 1 | 0.01–1.30 | 463 | 0.055 | 0.107 | 0.305 | 0.054 |
| **i** | 2 | 1.30–1.94 | 462 | 0.071 | 0.120 | 0.216 | 0.095 |
| **i** | 3 | 1.94–2.49 | 462 | 0.070 | 0.119 | 0.190 | 0.120 |
| **i** | 4 | 2.49–3.15 | 462 | 0.059 | 0.105 | 0.184 | 0.161 |
| **i** | 5 | 3.15–6.36 | 463 | 0.079 | 0.178 | 0.327 | 0.187 |
| b | 1 | 0.16–1.34 | 78 | 0.075 | 0.166 | 0.328 | 0.089 |
| b | 2 | 1.34–1.98 | 78 | 0.080 | 0.162 | 0.273 | 0.134 |
| b | 3 | 1.98–2.58 | 77 | 0.074 | 0.160 | 0.310 | 0.240 |
| b | 4 | 2.58–3.25 | 78 | 0.111 | 0.226 | 0.311 | 0.228 |
| b | 5 | 3.25–6.57 | 78 | 0.183 | 0.353 | 0.574 | 0.233 |

| population | n | Spearman(S_A, \|d∥\|) pooled | within-image median (images; share > 0) | share S_A ≤ \|d∥\| sin ε_img (≤ 2×) |
|---|---|---|---|---|
| i/b | 2701 | 0.118 | 0.094 (46; 0.63) | 0.654 (0.843) |
| **i** | 2312 | 0.088 | 0.121 (46; 0.67) | 0.670 (0.853) |
| b | 389 | 0.273 | 0.132 (12; 0.50) | 0.563 (0.784) |

**b share per |d∥| quintile of i/b** (the i/b cuts): 0.143 / 0.139 / 0.137 / 0.139 / 0.163 unweighted;
0.148 / 0.140 / 0.134 / 0.140 / 0.175 |s(4)|-weighted.

**Does the two-part description hold on i alone?** Qualitatively yes, quantitatively weaker.
- **The floor holds.** The i median is 0.055–0.079 across depth quintiles, with no trend, about the flat-surface p90
  (0.086).
- **The depth-proportional part is weaker and confined to the deepest fifth.**
  - On i alone, p75 is flat at 0.105–0.120 through quintiles 1–4 and reaches 0.178 only in quintile 5. The i/b
    figure was 0.11 → 0.21.
  - The pooled correlation falls (0.088 vs 0.118). The within-image correlation rises (0.121 vs 0.094).
- **Part of the i/b deep tail came from b pairs.** They are depth-dependent (p75 0.166 → 0.353, Spearman 0.273) and
  slightly over-represented in the deepest i/b quintile (b share 0.163 vs 0.137–0.143).
- **The ε bound holds on i:** 67% of i pairs sit below |d∥|·sin ε_img.
- **The allowance-ablation recall loss by tertile** (−0.077 / −0.104 / −0.141) is a recall result and keeps its i/b
  definition.
- **The Maxwell paragraph's figures were i/b.** The paragraph now uses the i-only figures (owner-approved, 2026-11-20).

### Gap check for reviving Maxwell's cue (owner; criterion recorded in DECISIONS.md before computing)

**Criterion.** A gap exists for a class if the |s(4)|-weighted 90th percentile of S_A on i pairs lies below the
weighted 10th percentile of S_A on that class's precision-failure m pairs, with the 95% image-bootstrap CI of
(p10_fail − p90_i) above 0.
- Precision-failure m pairs are the m pairs the working default relaxes (pass/fail confusion definition).
- The failure status is used only in aggregate; the precision review stays blind. No detector runs.
- Code: `dperp/gapcheck.py` (`outputs/dperp/gapcheck.json`).

**Result: no class meets the criterion; the d⊥ study stays closed.**

**S_A (criterion):**

| class | n (images) | w p5 / p10 / p25 / p50 / p75 / p90 / p95 | p10_class − p90_i [95% CI] | gap? | best t at i ≤ 5%: t, i share, class share | at i ≤ 10% |
|---|---|---|---|---|---|---|
| i | 2312 (46) | 0.012 / 0.019 / 0.036 / 0.071 / 0.129 / 0.265 / 0.388 | (p90_i = 0.265) | — | — | — |
| failures, lightness-like | 522 (43) | 0.021 / 0.033 / 0.069 / 0.136 / 0.212 / 0.281 / 0.344 | −0.232 [−0.358, −0.138] | no | 0.390, 0.050, 0.025 | 0.269, 0.098, 0.123 |
| failures, chromatic | 95 (26) | 0.043 / 0.095 / 0.157 / 0.397 / 0.695 / 1.054 / 1.175 | −0.169 [−0.304, −0.062] | no | 0.390, 0.050, 0.505 | 0.269, 0.098, 0.630 |
| failures, all | 617 (44) | 0.022 / 0.034 / 0.075 / 0.142 / 0.231 / 0.339 / 0.488 | −0.231 [−0.356, −0.137] | no | 0.390, 0.050, 0.074 | 0.269, 0.098, 0.174 |
| all m, lightness-like (reference) | 1191 (45) | 0.021 / 0.035 / 0.080 / 0.170 / 0.273 / 0.413 / 0.569 | −0.230 [−0.355, −0.136] | no | 0.390, 0.050, 0.122 | 0.269, 0.098, 0.257 |
| all m, chromatic (reference) | 1115 (45) | 0.056 / 0.102 / 0.207 / 0.451 / 0.811 / 1.224 / 1.834 | −0.163 [−0.283, −0.066] | no | 0.390, 0.050, 0.548 | 0.269, 0.098, 0.670 |

**θ (rad; descriptive only):**

| class | n (images) | w p5 / p10 / p25 / p50 / p75 / p90 / p95 | p10_class − p90_i [95% CI] | gap? | best t at i ≤ 5%: t, i share, class share | at i ≤ 10% |
|---|---|---|---|---|---|---|
| i | 2312 (46) | 0.004 / 0.007 / 0.014 / 0.029 / 0.056 / 0.095 / 0.135 | (p90_i = 0.095) | — | — | — |
| failures, lightness-like | 522 (43) | 0.012 / 0.019 / 0.035 / 0.054 / 0.088 / 0.127 / 0.160 | −0.076 [−0.109, −0.054] | no | 0.135, 0.050, 0.076 | 0.096, 0.099, 0.214 |
| failures, chromatic | 95 (26) | 0.020 / 0.060 / 0.153 / 0.304 / 0.430 / 0.665 / 0.834 | −0.036 [−0.095, +0.040] | no | 0.135, 0.050, 0.781 | 0.096, 0.099, 0.817 |
| failures, all | 617 (44) | 0.012 / 0.020 / 0.036 / 0.058 / 0.105 / 0.175 / 0.312 | −0.075 [−0.109, −0.054] | no | 0.135, 0.050, 0.147 | 0.096, 0.099, 0.275 |
| all m, lightness-like (reference) | 1191 (45) | 0.016 / 0.025 / 0.044 / 0.078 / 0.137 / 0.198 / 0.235 | −0.070 [−0.103, −0.050] | no | 0.135, 0.050, 0.252 | 0.096, 0.099, 0.428 |
| all m, chromatic (reference) | 1115 (45) | 0.065 / 0.101 / 0.236 / 0.331 / 0.521 / 0.837 / 0.959 | +0.006 [−0.034, +0.055] | no | 0.135, 0.050, 0.865 | 0.096, 0.099, 0.906 |

![gap check](../outputs/dperp/fig/gap_check.png)

*Figure: |s(4)|-weighted ECDFs of S_A for i pairs and the precision-failure m classes; log x-axis; markers at 0.089 /
0.175 / 0.296; grid lines at 0.1 and 0.9 (`outputs/dperp/fig/gap_check.png`; untracked, regenerate with
`dperp/plots.py gap`).*

**Reading:**
- **Lightness-like failures sit inside the shadow distribution.** Their weighted median S_A is 0.136, below that of
  all lightness-like m (0.170): the working default misses the low-d⊥ ones.
  - Their p10 (0.033) is far below the i p90 (0.265).
  - At an i share ≤ 5% (t = 0.390) S_A would catch 2.5% of them; at ≤ 10% (t = 0.269), 12.3%.
- **Chromatic failures (95 pairs on 26 images) lie higher**, with median 0.397. A threshold at i ≤ 5% would catch
  half of them. But their low tail reaches the shadow range (p10 0.095), so the criterion fails here too:
  −0.169 [−0.304, −0.062].
- **θ, descriptive:**
  - On chromatic failures, θ comes close to separating them from shadows (p10 − p90_i = −0.036 [−0.095, +0.040];
    78% caught at i ≤ 5%), but on only 95 pairs.
  - On lightness-like failures θ does not separate (−0.076 [−0.109, −0.054]).

## Discovery: cues beyond d⊥ (discovery, not adoption-eligible)

Read-only, pair level, the 46 development images, aggregates only; the precision review stays blind. No detector
change and no rule; everything in this section is **discovery, not adoption-eligible**. Code:
`dperp/discovery.py` (definitions in its docstring; `outputs/dperp/discovery.json`).

### Prior tests (searched before computing)

- **Edge sharpness / transition width: tested once.** This was H30 in Step 3 (4), 2026-11-11
  (`walkthrough/step3/cues.md`; dev v2 only, saturated pairs excluded).
  - The 10–90% width gave AUC 0.674 [0.505, 0.812] for lightness-like m vs i, and 0.607 [0.428, 0.766] for
    P-COLOURBLIND confusions vs i. Median widths were 2.5–2.8 px vs 3.5 px.
  - Verdict then: "weak; CIs reach 0.5; not a usable cue alone".
- **Related, not the same:**
  - H31 thin-band polarity: strong among thin pairs only.
  - The Phase 4 contour veto, including step / direction consistency: contour-level and luma-based; it gained
    nothing on real pairs (2026-11-09).
- **Chroma coherence along a boundary: not tested before.**
- **"Diagnostic 2c":** not found in the prompts, DECISIONS.md or `walkthrough/`, so not run before.
  - **[flag]** The offset-profile definition below is mine. It uses the half-disk means at a fixed radius of 12 px
    with the gap (guard band) at 1.5 vs 8 px, normal = the pair direction.

### Cues

All measured at the crossing, with normal = the pair direction:
1. **Sharpness r** = |s(2)| / |s(8)| (stored), and the **10–90% width** of the along-ISD profile (±12 px).
2. **Coherence of the ISD-perpendicular component:**
   - (a) the correlation across the normal between the ISD-perpendicular profile (projected on its own net change)
     and the along-ISD profile, signed so that > 0 means co-located transitions;
   - (b) the mean resultant length R of the in-plane step direction over raw-contour pixels within 10 px of the
     crossing.
3. **Offset ratio** d⊥(gap 8) / d⊥(gap 1.5).
4. **θ** on the scale-4 step, as reference.

**Defined pairs:**
- The width is undefined when the along-ISD step is < 0.05: 235 pairs (31 i, 5 b, 199 m).
- R needs a raw step contour within 3 px of the crossing and ≥ 5 contour pixels. It is defined on 2,102 i, 348 b and
  only 1,263 of 2,310 m pairs. **[flag]** This is a selection: R is measured only where the step detector fired
  near the crossing.
- The offset ratio is undefined on 7 pairs.

**AUC = P(cue on the m pair > cue on the i pair)**, |s(4)|-weighted / unweighted, 95% image-bootstrap CI. Below 0.5
means the m pairs sit lower (for those cues, 1 − AUC is the separation).

| cue | lightness-like m vs i (w) | (u) | chromatic m vs i (w) | (u) | failure lightness-like m vs i (w) | (u) |
|---|---|---|---|---|---|---|
| sharpness r = \|s(2)\| / \|s(8)\| | 0.590 [0.533, 0.652] | 0.574 [0.516, 0.637] | 0.572 [0.509, 0.636] | 0.541 [0.483, 0.607] | 0.584 [0.519, 0.652] | 0.560 [0.495, 0.629] |
| 10–90% along-ISD width (px) | 0.422 [0.363, 0.479] | 0.417 [0.365, 0.461] | 0.466 [0.393, 0.534] | 0.471 [0.407, 0.528] | 0.421 [0.347, 0.491] | 0.385 [0.326, 0.442] |
| profile-shape correlation | 0.625 [0.560, 0.681] | 0.544 [0.499, 0.589] | 0.621 [0.558, 0.691] | 0.539 [0.487, 0.595] | 0.621 [0.526, 0.700] | 0.574 [0.510, 0.635] |
| along-edge Δ⊥ consistency R | 0.658 [0.596, 0.713] | 0.615 [0.556, 0.666] | 0.792 [0.715, 0.854] | 0.761 [0.672, 0.831] | 0.625 [0.531, 0.698] | 0.577 [0.502, 0.643] |
| offset ratio d⊥(gap 8) / d⊥(gap 1.5) | 0.430 [0.401, 0.458] | 0.421 [0.391, 0.448] | 0.437 [0.395, 0.476] | 0.439 [0.391, 0.484] | 0.417 [0.376, 0.456] | 0.408 [0.373, 0.445] |
| θ (reference) | 0.773 [0.704, 0.842] | 0.762 [0.696, 0.823] | 0.952 [0.919, 0.976] | 0.942 [0.899, 0.972] | 0.695 [0.611, 0.781] | 0.674 [0.596, 0.753] |

Without adke_neel_037, every AUC moves by ≤ 0.019 (largest: R and profile-shape correlation on chromatic m). The
full table is in `outputs/dperp/discovery.json`.

**Spearman correlation with θ** (unweighted; does the cue add information beyond the angle?):

| cue | within lightness-like m (n) | within i (n) |
|---|---|---|
| sharpness r | +0.097 (1191) | +0.023 (2312) |
| 10–90% width | −0.054 (1123) | +0.033 (2281) |
| profile-shape correlation | +0.249 (1191) | +0.507 (2312) |
| along-edge consistency R | +0.352 (778) | +0.545 (2102) |
| offset ratio | +0.024 (1191) | +0.060 (2308) |

**Cue 1 by |s(4)| tertile** (contrast confound; cuts 0.778 and 1.408 over i ∪ lightness-like m; weighted AUC):

| cue | tertile | lightness-like m vs i | chromatic m vs i | failure lightness-like m vs i |
|---|---|---|---|---|
| sharpness r | T1 | 0.509 [0.404, 0.643] | 0.484 [0.394, 0.606] | 0.496 [0.381, 0.633] |
| sharpness r | T2 | 0.509 [0.439, 0.591] | 0.535 [0.442, 0.622] | 0.512 [0.429, 0.604] |
| sharpness r | T3 | 0.640 [0.551, 0.720] | 0.568 [0.406, 0.690] | 0.627 [0.505, 0.723] |
| 10–90% width | T1 | 0.396 [0.304, 0.467] | 0.471 [0.355, 0.570] | 0.349 [0.252, 0.432] |
| 10–90% width | T2 | 0.402 [0.337, 0.458] | 0.441 [0.363, 0.523] | 0.379 [0.306, 0.458] |
| 10–90% width | T3 | 0.455 [0.348, 0.572] | 0.469 [0.312, 0.669] | 0.496 [0.370, 0.637] |

### Reading (discovery, not adoption-eligible)

- **No cue reaches θ.** On lightness-like m vs i, θ gives 0.773, and 0.695 on lightness-like failures. The best new
  cue is along-edge consistency R, at 0.658 and 0.625.
- **Sharpness is weak and mostly contrast.**
  - r gives 0.59 overall; within |s(4)| tertiles it falls to 0.51 / 0.51 / 0.64.
  - The 10–90% width separates in the expected direction (material edges narrower): 1 − AUC is 0.58 overall and
    0.60–0.65 on lightness-like failures in the low-contrast tertile.
  - This matches H30 (0.61–0.67). It is nearly independent of θ (|ρ| ≤ 0.05), but too weak alone.
- **The offset ratio is weak** (1 − AUC 0.57–0.59) and independent of θ (ρ ≤ 0.06). Material steps keep their d⊥
  at a larger gap less than shadows do (median ratio lower on m).
- **The coherence cues carry signal that is largely the angle.**
  - Profile-shape correlation and R correlate with θ within i (ρ 0.51 and 0.55) and within lightness-like m (0.25
    and 0.35).
  - R is strongest on chromatic m (0.79), where θ is already 0.95.
  - R is defined on only 55% of m pairs (a selection on step-edge presence).
- **What might add beyond θ:** only the low-correlation cues, the width and the offset ratio, and each alone is at
  AUC ≈ 0.58–0.65. A joint model is not fitted here; a discovery-only check would be one.
