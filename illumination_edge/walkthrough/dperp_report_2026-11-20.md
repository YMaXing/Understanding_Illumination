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

Arms are run by `dperp/p2.py`:
- Base material: `study1/material_u1.material_h29(img, isd, α)`, with α replaced in both the fine and the coarse pass.
- Then the working default's own steps: frozen H35-SB (its α stays 0.06), subtraction at 2 px, soft map 2 / 1.
- **Parity:** the α = 0.06 arm equals the working default on all 46 images (illumination, material and base
  material).
- Metrics are measured against the working default, |s(4)|-weighted, with a 95% image bootstrap. Pass/fail is
  primary; continuous is the required secondary.

### 2.1 Pre-specified arms: both not adopted

- **PRIMARY, α = 0** (Maxwell's minimal change): pass/fail **D(0.25) −0.072 [−0.107, −0.042]**, D(0.5) −0.026
  [−0.072, +0.019]. Continuous D(0.25) −0.084 [−0.119, −0.051]. **Not adopted.**
  - It removes 22% of the illumination pixels (871,558 → 679,035) and grows base material by 45%.
  - Recall falls by 0.118 [−0.145, −0.094]; long-contour confusion falls by 0.183 [−0.259, −0.117]. The break-even
    λ is 0.64.
  - **The confusion gain is almost all on lightness-like m:** 0.542 → 0.264 (−0.278 [−0.369, −0.182]), against
    −0.019 on chromatic m.
  - **The recall loss grows with shadow strength:** by |d∥| tertile, Δrecall is −0.077, −0.104 and −0.141 (all CIs
    exclude 0).
  - Glossy 21: D(0.25) −0.099 [−0.144, −0.064]. Non-glossy 25: −0.033 [−0.083, +0.015].
  - D(0.25) is negative on 34 of the 46 images.
- **SECONDARY, α = 0.03:** pass/fail **D(0.25) −0.009 [−0.026, +0.008]**, D(0.5) +0.014 [−0.010, +0.039].
  **Not adopted.**
  - Recall −0.032 [−0.044, −0.021]; confusion −0.091 [−0.132, −0.054]; break-even λ 0.35.
  - Lightness-like m confusion falls by 0.138 [−0.188, −0.085].
  - Non-glossy 25: D(0.25) +0.012 [−0.014, +0.037], D(0.5) +0.046 [+0.004, +0.085]. Glossy 21: D(0.25) −0.024
    [−0.045, −0.006].
  - D(0.25) is negative on 22 of the 46 images.
- **adke_neel_037 changes nothing:** every pooled number moves by ≤ 0.004.
- **Reading.** Removing the allowance is a real colour-blind lever: it roughly halves lightness-like confusion at
  α = 0. But it costs recall in proportion, concentrated on strong shadows. At λ = 0.25 the trade is negative at
  α = 0 and break-even at α = 0.03.


### 2.1 tables

#### PRIMARY (pre-specified): α = 0 in both passes, existing thresholds, vs the working default

| scope | form | recall default → arm | conf_long default → arm | Δrecall | Δconfusion | D(0.25) | D(0.5) | break-even λ | outcome |
|---|---|---|---|---|---|---|---|---|---|
| pooled 46 | pass/fail | 0.9292 → 0.8112 | 0.3830 → 0.1996 | -0.1180 [-0.1454, -0.0937] | -0.1834 [-0.2590, -0.1167] | -0.0722 [-0.1065, -0.0419] | -0.0263 [-0.0717, +0.0191] | 0.64 | not adopted |
| pooled 46 | continuous | 0.8611 → 0.7329 | 0.3195 → 0.1433 | -0.1283 [-0.1568, -0.1033] | -0.1762 [-0.2595, -0.1059] | -0.0842 [-0.1185, -0.0513] | -0.0402 [-0.0868, +0.0100] | 0.73 | not adopted |
| without adke_neel_037 (sensitivity) | pass/fail | 0.9294 → 0.8111 | 0.3908 → 0.2037 | -0.1183 [-0.1442, -0.0934] | -0.1872 [-0.2607, -0.1191] | -0.0715 [-0.1040, -0.0382] | -0.0247 [-0.0704, +0.0200] | 0.63 | not adopted |
| without adke_neel_037 (sensitivity) | continuous | 0.8614 → 0.7330 | 0.3260 → 0.1463 | -0.1284 [-0.1544, -0.1021] | -0.1798 [-0.2615, -0.1078] | -0.0834 [-0.1181, -0.0484] | -0.0385 [-0.0857, +0.0116] | 0.71 | not adopted |
| glossy 21 | pass/fail | 0.9123 → 0.7786 | 0.3340 → 0.1933 | -0.1337 [-0.1760, -0.0993] | -0.1407 [-0.1867, -0.0899] | -0.0985 [-0.1441, -0.0640] | -0.0633 [-0.1132, -0.0256] | 0.95 | not adopted |
| glossy 21 | continuous | 0.8424 → 0.7000 | 0.2782 → 0.1502 | -0.1424 [-0.1848, -0.1056] | -0.1280 [-0.1716, -0.0817] | -0.1104 [-0.1548, -0.0745] | -0.0784 [-0.1271, -0.0401] | 1.11 | not adopted |
| non-glossy 25 | pass/fail | 0.9565 → 0.8637 | 0.4493 → 0.2081 | -0.0928 [-0.1235, -0.0618] | -0.2412 [-0.3765, -0.1068] | -0.0325 [-0.0833, +0.0149] | +0.0278 [-0.0504, +0.1065] | 0.38 | not adopted |
| non-glossy 25 | continuous | 0.8914 → 0.7859 | 0.3754 → 0.1340 | -0.1055 [-0.1366, -0.0752] | -0.2413 [-0.3923, -0.0978] | -0.0452 [-0.0983, +0.0070] | +0.0152 [-0.0701, +0.1023] | 0.44 | not adopted |

Δconfusion by m stratum (|s(4)|-weighted):

| m stratum | scope | form | n | conf default → arm | Δconfusion |
|---|---|---|---|---|---|
| lightness | all 46 | pass/fail | 1191 | 0.5417 → 0.2637 | -0.2779 [-0.3687, -0.1823] |
| lightness | all 46 | continuous | 1191 | 0.4708 → 0.2013 | -0.2695 [-0.3739, -0.1690] |
| chromatic | all 46 | pass/fail | 1115 | 0.1076 → 0.0890 | -0.0186 [-0.0318, -0.0083] |
| chromatic | all 46 | continuous | 1115 | 0.0562 → 0.0428 | -0.0134 [-0.0251, -0.0045] |
| lightness | without 037 | pass/fail | 1191 | 0.5417 → 0.2637 | -0.2779 [-0.3655, -0.1811] |
| lightness | without 037 | continuous | 1191 | 0.4708 → 0.2013 | -0.2695 [-0.3716, -0.1663] |
| chromatic | without 037 | pass/fail | 1083 | 0.1140 → 0.0943 | -0.0197 [-0.0342, -0.0089] |
| chromatic | without 037 | continuous | 1083 | 0.0595 → 0.0454 | -0.0142 [-0.0273, -0.0049] |

Recall by |d∥| tertile of i/b pairs (cuts 1.746, 2.714):

| tertile | scope | form | n | recall default → arm | Δrecall |
|---|---|---|---|---|---|
| T1 | all 46 | pass/fail | 900 | 0.8782 → 0.8010 | -0.0772 [-0.1190, -0.0453] |
| T1 | all 46 | continuous | 900 | 0.7807 → 0.6946 | -0.0861 [-0.1330, -0.0506] |
| T2 | all 46 | pass/fail | 900 | 0.9669 → 0.8624 | -0.1044 [-0.1565, -0.0656] |
| T2 | all 46 | continuous | 900 | 0.8983 → 0.7866 | -0.1117 [-0.1625, -0.0743] |
| T3 | all 46 | pass/fail | 901 | 0.9220 → 0.7815 | -0.1405 [-0.1681, -0.1139] |
| T3 | all 46 | continuous | 901 | 0.8642 → 0.7110 | -0.1531 [-0.1779, -0.1264] |
| T1 | without 037 | pass/fail | 886 | 0.8791 → 0.8011 | -0.0780 [-0.1184, -0.0456] |
| T1 | without 037 | continuous | 886 | 0.7815 → 0.6954 | -0.0861 [-0.1315, -0.0499] |
| T2 | without 037 | pass/fail | 899 | 0.9668 → 0.8623 | -0.1045 [-0.1585, -0.0661] |
| T2 | without 037 | continuous | 899 | 0.8983 → 0.7865 | -0.1118 [-0.1643, -0.0728] |
| T3 | without 037 | pass/fail | 901 | 0.9220 → 0.7815 | -0.1405 [-0.1681, -0.1139] |
| T3 | without 037 | continuous | 901 | 0.8642 → 0.7110 | -0.1531 [-0.1779, -0.1264] |

Per image (point estimates, pass/fail form; continuous in the JSON):

| set | image | Δrecall | Δconfusion | D(0.25) |
|---|---|---|---|---|
| dev | taiwei_cui_070 | -0.154 | -0.120 | -0.124 |
| dev | taiwei_cui_075 | -0.025 | -0.079 | -0.005 |
| dev | taiwei_cui_076 | +0.000 | +0.000 | +0.000 |
| dev | taiwei_cui_079 | -0.032 | -0.143 | +0.003 |
| dev | taiwei_cui_080 | +0.000 | -0.125 | +0.031 |
| dev | taiwei_cui_082 | -0.079 | -0.295 | -0.005 |
| dev | taiwei_cui_083 | -0.141 | -0.151 | -0.104 |
| dev | taiwei_cui_084 | +0.000 | -0.061 | +0.015 |
| dev | taiwei_cui_088 | -0.120 | -0.142 | -0.085 |
| dev | taiwei_cui_090 | -0.141 | -0.015 | -0.137 |
| glossy | acharya_mrudula_072 | -0.486 | +0.000 | -0.486 |
| glossy | acharya_mrudula_113 | -0.171 | -0.258 | -0.106 |
| glossy | adke_neel_037 | +0.000 | +0.000 | +0.000 |
| glossy | baskar_akilan_005 | -0.085 | +0.000 | -0.085 |
| glossy | baskar_akilan_013 | -0.287 | +0.000 | -0.287 |
| glossy | baskar_akilan_030 | -0.143 | -0.085 | -0.122 |
| glossy | gade_surabhi_013 | -0.138 | -0.278 | -0.069 |
| glossy | taiwei_cui_097 | +0.000 | -0.162 | +0.041 |
| glossy | taiwei_cui_100 | -0.179 | -0.032 | -0.171 |
| glossy | taiwei_cui_105 | -0.040 | -0.017 | -0.036 |
| glossy | visaria_keval_025 | -0.303 | -0.069 | -0.286 |
| glossy | visaria_keval_036 | -0.175 | -0.131 | -0.142 |
| glossy_confirm | acharya_mrudula_048 | -0.145 | -0.159 | -0.105 |
| glossy_confirm | acharya_mrudula_076 | -0.154 | -0.273 | -0.086 |
| glossy_confirm | adke_neel_006 | -0.097 | -0.203 | -0.046 |
| glossy_confirm | adke_neel_007 | -0.028 | -0.139 | +0.007 |
| glossy_confirm | amir_adnan_044 | -0.092 | -0.070 | -0.074 |
| glossy_confirm | taiwei_cui_089 | -0.092 | +0.000 | -0.092 |
| glossy_confirm | visaria_keval_042 | -0.081 | -0.232 | -0.023 |
| glossy_confirm | visaria_keval_069 | -0.047 | -0.013 | -0.044 |
| glossy_confirm | visaria_keval_094 | -0.185 | -0.180 | -0.140 |
| heldout | acharya_mrudula_039 | -0.106 | -0.605 | +0.045 |
| heldout | acharya_mrudula_079 | -0.040 | -0.131 | -0.007 |
| heldout | acharya_mrudula_101 | +0.000 | -0.347 | +0.087 |
| heldout | acharya_mrudula_103 | +0.000 | -0.101 | +0.025 |
| heldout | acharya_mrudula_112 | -0.137 | -0.133 | -0.104 |
| heldout | amir_adnan_023 | -0.128 | -0.109 | -0.101 |
| heldout | amir_adnan_096 | -0.219 | -0.088 | -0.197 |
| heldout | baskar_akilan_047 | -0.044 | -0.659 | +0.121 |
| heldout | baskar_akilan_068 | -0.041 | -0.062 | -0.025 |
| heldout | baskar_akilan_076 | -0.161 | -0.283 | -0.091 |
| heldout | baskar_akilan_099 | -0.123 | -0.434 | -0.015 |
| heldout | gade_surabhi_003 | -0.124 | -0.090 | -0.102 |
| heldout | gade_surabhi_046 | +0.000 | -0.084 | +0.021 |
| heldout | visaria_keval_017 | -0.193 | -0.215 | -0.139 |
| heldout | visaria_keval_076 | -0.199 | -0.022 | -0.194 |

Images with negative pass/fail D(0.25): 34 of 46.

#### SECONDARY (pre-specified): α = 0.03 in both passes, existing thresholds, vs the working default

| scope | form | recall default → arm | conf_long default → arm | Δrecall | Δconfusion | D(0.25) | D(0.5) | break-even λ | outcome |
|---|---|---|---|---|---|---|---|---|---|
| pooled 46 | pass/fail | 0.9292 → 0.8973 | 0.3830 → 0.2921 | -0.0319 [-0.0441, -0.0215] | -0.0908 [-0.1321, -0.0543] | -0.0091 [-0.0256, +0.0075] | +0.0136 [-0.0100, +0.0390] | 0.35 | not adopted |
| pooled 46 | continuous | 0.8611 → 0.8268 | 0.3195 → 0.2302 | -0.0343 [-0.0462, -0.0242] | -0.0892 [-0.1316, -0.0512] | -0.0120 [-0.0284, +0.0051] | +0.0103 [-0.0130, +0.0364] | 0.38 | not adopted |
| without adke_neel_037 (sensitivity) | pass/fail | 0.9294 → 0.8975 | 0.3908 → 0.2981 | -0.0319 [-0.0438, -0.0208] | -0.0927 [-0.1345, -0.0551] | -0.0087 [-0.0261, +0.0082] | +0.0144 [-0.0100, +0.0400] | 0.34 | not adopted |
| without adke_neel_037 (sensitivity) | continuous | 0.8614 → 0.8270 | 0.3260 → 0.2350 | -0.0344 [-0.0458, -0.0236] | -0.0911 [-0.1342, -0.0526] | -0.0116 [-0.0284, +0.0050] | +0.0111 [-0.0132, +0.0368] | 0.38 | not adopted |
| glossy 21 | pass/fail | 0.9123 → 0.8746 | 0.3340 → 0.2773 | -0.0377 [-0.0561, -0.0221] | -0.0567 [-0.0853, -0.0269] | -0.0235 [-0.0448, -0.0055] | -0.0093 [-0.0357, +0.0133] | 0.66 | not adopted |
| glossy 21 | continuous | 0.8424 → 0.8020 | 0.2782 → 0.2256 | -0.0404 [-0.0583, -0.0256] | -0.0526 [-0.0790, -0.0248] | -0.0273 [-0.0475, -0.0110] | -0.0141 [-0.0381, +0.0061] | 0.77 | not adopted |
| non-glossy 25 | pass/fail | 0.9565 → 0.9340 | 0.4493 → 0.3123 | -0.0224 [-0.0376, -0.0083] | -0.1370 [-0.2041, -0.0647] | +0.0118 [-0.0136, +0.0370] | +0.0461 [+0.0043, +0.0854] | 0.16 | not adopted |
| non-glossy 25 | continuous | 0.8914 → 0.8669 | 0.3754 → 0.2365 | -0.0245 [-0.0390, -0.0105] | -0.1388 [-0.2115, -0.0631] | +0.0102 [-0.0162, +0.0367] | +0.0449 [+0.0012, +0.0875] | 0.18 | not adopted |

Δconfusion by m stratum (|s(4)|-weighted):

| m stratum | scope | form | n | conf default → arm | Δconfusion |
|---|---|---|---|---|---|
| lightness | all 46 | pass/fail | 1191 | 0.5417 → 0.4038 | -0.1379 [-0.1880, -0.0850] |
| lightness | all 46 | continuous | 1191 | 0.4708 → 0.3339 | -0.1369 [-0.1904, -0.0822] |
| chromatic | all 46 | pass/fail | 1115 | 0.1076 → 0.0989 | -0.0088 [-0.0177, +0.0025] |
| chromatic | all 46 | continuous | 1115 | 0.0562 → 0.0500 | -0.0061 [-0.0135, +0.0037] |
| lightness | without 037 | pass/fail | 1191 | 0.5417 → 0.4038 | -0.1379 [-0.1877, -0.0847] |
| lightness | without 037 | continuous | 1191 | 0.4708 → 0.3339 | -0.1369 [-0.1896, -0.0818] |
| chromatic | without 037 | pass/fail | 1083 | 0.1140 → 0.1047 | -0.0093 [-0.0190, +0.0029] |
| chromatic | without 037 | continuous | 1083 | 0.0595 → 0.0530 | -0.0065 [-0.0153, +0.0040] |

Recall by |d∥| tertile of i/b pairs (cuts 1.746, 2.714):

| tertile | scope | form | n | recall default → arm | Δrecall |
|---|---|---|---|---|---|
| T1 | all 46 | pass/fail | 900 | 0.8782 → 0.8561 | -0.0221 [-0.0422, -0.0068] |
| T1 | all 46 | continuous | 900 | 0.7807 → 0.7539 | -0.0268 [-0.0468, -0.0115] |
| T2 | all 46 | pass/fail | 900 | 0.9669 → 0.9415 | -0.0254 [-0.0394, -0.0139] |
| T2 | all 46 | continuous | 900 | 0.8983 → 0.8742 | -0.0241 [-0.0368, -0.0134] |
| T3 | all 46 | pass/fail | 901 | 0.9220 → 0.8827 | -0.0393 [-0.0549, -0.0250] |
| T3 | all 46 | continuous | 901 | 0.8642 → 0.8207 | -0.0435 [-0.0577, -0.0305] |
| T1 | without 037 | pass/fail | 886 | 0.8791 → 0.8567 | -0.0223 [-0.0417, -0.0073] |
| T1 | without 037 | continuous | 886 | 0.7815 → 0.7544 | -0.0271 [-0.0468, -0.0120] |
| T2 | without 037 | pass/fail | 899 | 0.9668 → 0.9414 | -0.0254 [-0.0387, -0.0134] |
| T2 | without 037 | continuous | 899 | 0.8983 → 0.8742 | -0.0241 [-0.0367, -0.0130] |
| T3 | without 037 | pass/fail | 901 | 0.9220 → 0.8827 | -0.0393 [-0.0549, -0.0250] |
| T3 | without 037 | continuous | 901 | 0.8642 → 0.8207 | -0.0435 [-0.0577, -0.0305] |

Per image (point estimates, pass/fail form; continuous in the JSON):

| set | image | Δrecall | Δconfusion | D(0.25) |
|---|---|---|---|---|
| dev | taiwei_cui_070 | +0.000 | -0.120 | +0.030 |
| dev | taiwei_cui_075 | -0.025 | -0.039 | -0.015 |
| dev | taiwei_cui_076 | +0.000 | +0.000 | +0.000 |
| dev | taiwei_cui_079 | -0.014 | -0.104 | +0.012 |
| dev | taiwei_cui_080 | +0.000 | +0.000 | +0.000 |
| dev | taiwei_cui_082 | +0.000 | -0.295 | +0.074 |
| dev | taiwei_cui_083 | -0.017 | -0.046 | -0.006 |
| dev | taiwei_cui_084 | +0.006 | -0.041 | +0.016 |
| dev | taiwei_cui_088 | -0.035 | -0.088 | -0.013 |
| dev | taiwei_cui_090 | -0.028 | +0.000 | -0.028 |
| glossy | acharya_mrudula_072 | -0.108 | +0.000 | -0.108 |
| glossy | acharya_mrudula_113 | -0.024 | -0.214 | +0.029 |
| glossy | adke_neel_037 | +0.000 | +0.000 | +0.000 |
| glossy | baskar_akilan_005 | +0.000 | +0.000 | +0.000 |
| glossy | baskar_akilan_013 | -0.039 | -0.058 | -0.025 |
| glossy | baskar_akilan_030 | -0.046 | -0.012 | -0.043 |
| glossy | gade_surabhi_013 | -0.046 | -0.024 | -0.040 |
| glossy | taiwei_cui_097 | +0.000 | +0.000 | +0.000 |
| glossy | taiwei_cui_100 | -0.083 | -0.032 | -0.075 |
| glossy | taiwei_cui_105 | -0.010 | +0.000 | -0.010 |
| glossy | visaria_keval_025 | -0.176 | -0.016 | -0.172 |
| glossy | visaria_keval_036 | +0.009 | -0.158 | +0.049 |
| glossy_confirm | acharya_mrudula_048 | -0.016 | -0.105 | +0.010 |
| glossy_confirm | acharya_mrudula_076 | -0.075 | -0.103 | -0.049 |
| glossy_confirm | adke_neel_006 | -0.069 | -0.040 | -0.059 |
| glossy_confirm | adke_neel_007 | -0.012 | -0.114 | +0.016 |
| glossy_confirm | amir_adnan_044 | -0.064 | -0.017 | -0.060 |
| glossy_confirm | taiwei_cui_089 | -0.071 | +0.000 | -0.071 |
| glossy_confirm | visaria_keval_042 | +0.000 | -0.014 | +0.004 |
| glossy_confirm | visaria_keval_069 | -0.035 | -0.005 | -0.034 |
| glossy_confirm | visaria_keval_094 | -0.071 | -0.004 | -0.070 |
| heldout | acharya_mrudula_039 | +0.000 | -0.309 | +0.077 |
| heldout | acharya_mrudula_079 | -0.040 | -0.075 | -0.021 |
| heldout | acharya_mrudula_101 | +0.000 | -0.268 | +0.067 |
| heldout | acharya_mrudula_103 | +0.000 | -0.154 | +0.038 |
| heldout | acharya_mrudula_112 | +0.000 | -0.133 | +0.033 |
| heldout | amir_adnan_023 | -0.053 | -0.081 | -0.032 |
| heldout | amir_adnan_096 | +0.000 | -0.088 | +0.022 |
| heldout | baskar_akilan_047 | +0.000 | -0.322 | +0.081 |
| heldout | baskar_akilan_068 | -0.015 | +0.068 | -0.032 |
| heldout | baskar_akilan_076 | +0.000 | -0.283 | +0.071 |
| heldout | baskar_akilan_099 | +0.000 | -0.471 | +0.118 |
| heldout | gade_surabhi_003 | +0.000 | +0.000 | +0.000 |
| heldout | gade_surabhi_046 | +0.000 | -0.084 | +0.021 |
| heldout | visaria_keval_017 | -0.088 | -0.131 | -0.055 |
| heldout | visaria_keval_076 | -0.102 | -0.022 | -0.096 |

Images with negative pass/fail D(0.25): 22 of 46.


### 2.2 Exploratory channels: grids and design (awaiting owner approval; nothing run)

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
