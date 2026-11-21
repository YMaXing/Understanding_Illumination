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

