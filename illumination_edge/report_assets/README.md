# Report assets: figures and tables for Monday's presentation and Wednesday's report

Generated on branch **report-assets** (worktree ../codebase-report, cut from sobel-base 1f7c5c2), scripts in `illumination_edge/report_assets/` (commit 151e5b3 or later). Every number is read from a registered results entry's stored outputs (DECISIONS.md) or re-plotted from stored per-pair values. Part I is the only new computation, registered in 5c6eb69 before it ran. No test image was read. The frozen default, caches, loss, weights and optimum were not touched.

## Layout

- `slides/<name>.png`: 1920 × 1080 px, fonts ≥ 14 pt at that size.
- `report/<name>.png`: the same figure at 300 dpi (7.2 × 4.05 in).
- `tables/<name>.md` and `.csv`: every table in both formats; `tables/E1_curves_rho.csv` holds the ρ curves.
- `sources/part_<X>.json`: per part, every file read with its path, SHA-256, results commit and hash check, plus captions, mismatches and 084 flags. `sources/E_readouts.json` and `sources/I_calibration_results.json` hold the computed readouts.

## Conventions

- **Scopes:** val without taiwei_cui_084 is the decision scope and is always shown, with val including 084 beside it. In point plots, val without 084 is filled, val with 084 is open and train is light grey. The 42 and the 38 are given where the source has them.
- **Weight-arm colours** (identical in every figure; Okabe–Ito plus dark grey; each arm also has its own marker and line style, because the worst deuteranope pair, green and pink, is OKLab ΔE 7.6):

  - configuration 3: `#4D4D4D`, marker `s`
  - discrete candidate: `#0072B2`, marker `o`
  - discrete + confidence: `#E69F00`, marker `^`
  - soft step + confidence: `#009E73`, marker `D`
  - Sobel continuous: `#CC79A7`, marker `v`
  - discrete candidate + ceiling contour: `#D55E00`, marker `P`

- Non-arm ordered categories (k, n, tercile, run) use a brown ramp, so they never borrow an arm's hue.
- **Configuration 3** (the GPU session's registration, branch training, 2026-12-12): log L = a·n + b·g (g the grey axis); smoothness = Charbonnier (ε 1e-3) on 4-neighbour differences of log L, jointly over the three channels; link weight min(w_p, w_q), floor 0.05, normalised by the weight sum; primal–dual solver, gap 1e-3 or the 20,000 cap.
- Plain names only: e.g. "discrete + confidence" = confidence_sub `disc_capveto_D4_s1.0_coarse_sd3`, the pipeline study's arm c. Each table names the stored column it reads.

## Resources

32 cores. Load average 4.9 / 7.3 / 9.2 (1 / 5 / 15 min) at the first session's start, 5.4 at the peak of the Retinex build. At most 2 worker processes throughout. Nothing was written to another session's worktree or branch. Writes outside report_assets/: only pipeline_study/manifests/calibration.json, as asked. Val comparison page: 32 cores, load 1.4 before the build, one process.

## Mismatches between stored values and results entries

- 164 source reads; 68 carry a SHA-256 (or prefix) quoted in their results entry or pinned manifest, and 68 of those match.
- No stored value disagrees with the number quoted in its results entry. Every quoted number checked by the scripts matched to its quoted precision; the checks are the `P.check` lines in each part script.
- **The brief, not a results entry:** it gave the discrete candidate's train i recall at ρ 0.5 as 96.6 %; the stored train value is 92.79 % (96.6 % is its val-without-084 value). Owner ruling: train 92.79 % is the target; the 96.6 % fits are kept in calibration.json, labelled secondary and unused.

### Notes on definitions (not mismatches)

- Part B: alpha_img (alpha run) = angle(component-wise median map ISD, grey): median 6.12°, range 1.05–12.94°. The Sobel-base entry's 0.9–12.8° / median 6.0° is the angle of each image's mean ISD (a different estimator), so it is not compared. The signed-lightness run's tercile cut 7.19° comes from per-image median per-pixel α (stored cuts 4.703° / 7.191°), the alpha run's 7.20° from α_img (4.699° / 7.198°): two definitions, not a mismatch.
- Part E: Soft step + confidence is the pipeline-study arm d column c_w0.1_capveto_D3_sd3 (the one configuration that held on AUC against the candidate); the 8c426ab entry's headline 'top arm' is capveto D4 (val without 084 AUC 0.832, ρ 0.5 87.8 / 38.7).
- Part E: Discrete candidate + ceiling contour: AUC, CI, ρ curves and thin-shadow share are computed here from the stored per-pair max relaxation (pipeline_study weights/f_cand_ceiling/export_pairs.json, SHA-256 d17735516a…, pinned in 6ade659) with the continuous screen's own AUC / bootstrap code; no results entry reports them. Arms a–e reproduce their stored AUC, CI and ρ readouts exactly with the same code.
- Part I: calibration.json written: /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/manifests/calibration.json (SHA-256 74edca10e47240b2b8ad94c3af42d0ac6683d6b6f9b80c764097ea6fcfd18fdb).
- Part I_seg: Sobel bundle gate: {'n_pairs': 5488, 'max_abs_dev': 7.748603814139443e-08, 'passes': True}
- Part J: screen12 parity: configuration 3 (batch_cfg3) train S 32.750 vs Stage 1 a_cfg3 32.750.

## Where val with 084 changes the reading

- **C1_negative_tests_summary** (Part C): Oracle ISD correction: tol 4 + cap with fixed maps holds without 084 (+5.5 [+0.2, +10.2]) but not with it (−0.3 [−10.1, +9.0]).
- **C1_negative_tests_forest** (Part C): Oracle panel: (d) holds without 084 (+5.5) but not with 084 (−0.3).
- **D3_single_stage_relaxations** (Part D): Tolerance 3 / 4 px: the i-recall cost on val is −3.0 / −6.6 with 084 but −0.9 / −2.4 without it.
- **D4_thin_veto_comparison** (Part D): Tolerance 4 + cap holds without 084 but not with it; the stage-A veto and G3 hold in both.
- **D4_thin_veto_comparison** (Part D): Tolerance 4 + cap holds without 084 but not with it.
- **H1_region_arms** (Part H): Depth bounds alone hold without 084 (+2.2 [+0.3, +4.7]) but not with it (+1.5 [−0.2, +4.0]).
- **H1_region_arms** (Part H): Depth bounds alone hold without 084 but not with it.

Everywhere else the reading is the same with and without 084 (the size can differ).

## Calibration p values (Part I; pipeline_study/manifests/calibration.json; Stage 5 uses the primary p; nothing adopted)

| arm | primary p (train 92.79 %) | val w/o 084 i recall at p | val i recall at p | Δ m FR vs candidate, train (pp) | Δ m FR vs candidate, val w/o 084 (pp) |
|---|---|---|---|---|---|
| discrete + confidence | 0.8208 | 98.1 % | 92.7 % | +0.7 [−1.5, +2.5] | +4.0 [−0.2, +8.4] |
| soft step + confidence | 1.2802 | 94.0 % | 90.1 % | −6.9 [−11.5, −2.7] | −3.6 [−8.1, +0.6] |
| Sobel continuous (pair-run weight) | 2.7726 | 97.2 % | 88.7 % | +8.7 [+4.2, +13.8] | +10.1 [+1.1, +20.6] |
| Sobel continuous (bundle weight) | 2.9383 | 97.2 % | 88.7 % | +8.7 [+4.2, +13.8] | +10.1 [+1.1, +20.6] |

Sobel continuous: the bundle-weight fit (p 2.9383) differs from the pair-run fit (2.7726) by +0.1657 > 0.01, so it replaces the pair-run fit in calibration.json. The same pairs cross ρ 0.5 under both, so the readouts are identical. Discrete candidate: i recall val w/o 084 96.6 %, val 92.9 %. calibration.json SHA-256 `74edca10e47240b2b8ad94c3af42d0ac6683d6b6f9b80c764097ea6fcfd18fdb`.

## Retinex baseline rows (Part J)

- Retrieved: classic Retinex (metrics/core/retinex.classic_retinex, threshold 0.005, metrics-v1 65f8c5c) and colour Retinex (training/training/retinex.py, MIT form, T_Y 0.05 / T_ρ 0.005; Phase 7, 25130fe / 450678f); earlier only grades were stored (training/outputs/phase7/refs.json: Split train / val trivial 0.4996 / 0.5000, classic 0.4996 / 0.5000, colour 0.507 / 0.519).
- Rebuilt (registered 5507635, amendment be28ee1) with saved maps in report_assets/retinex/runs/: Phase 7 code unchanged except a numpy DCT backend (OpenCV + numpy only on image data). Scored by the pipeline-study evaluation tool, read-only and unchanged.
- Selected on train S: classic retinex_classic_t0.08, colour retinex_colour_y0.05_r0.02. Tables J1–J4, figure J1.
- Detector variant (colour-Retinex link map, pair level): beats the discrete candidate: no (table J5).
- Baseline rows only: never arms of the study; nothing goes to the GPU.

## Figures and tables

### A. Continuous Sobel base

**A1_sobel_peak_fwhm_vs_penumbra** (figure)
- Files: `slides/A1_sobel_peak_fwhm_vs_penumbra.png`, `report/A1_sobel_peak_fwhm_vs_penumbra.png`
- Caption: Blurred unit step: peak |v| falls about as 1/w (k = 9: 0.273 at w 0 → 0.062 at w 16 log/px) and the FWHM tracks the penumbra once w ≥ 4 px (k = 9: 5.01 px at w 4, 15.08 px at w 16); the kernel floor for a sharp step is 2 / 3 / 3.5 px for k = 3 / 7 / 9.
- Sources: `codebase-sobel/illumination_edge/outputs/sobel_base/synth.json` (18a5fdd; sha256 ec7ec34a27ff…; hash ✓)

**A1_sobel_peak_fwhm_table** (table)
- Files: `tables/A1_sobel_peak_fwhm_table.md`, `tables/A1_sobel_peak_fwhm_table.csv`
- Caption: The numbers behind A1: peak / FWHM per k and penumbra w.
- Sources: `codebase-sobel/illumination_edge/outputs/sobel_base/synth.json` (18a5fdd; sha256 ec7ec34a27ff…; hash ✓)

**A2_sobel_anisotropy** (table)
- Files: `tables/A2_sobel_anisotropy.md`, `tables/A2_sobel_anisotropy.csv`
- Caption: Anisotropy: the ramp reads 1.0000 at every angle; a sharp step peaks 7.5 / 6.1 % high at 22.5° / 45° for k = 3 but only 2.1 / 1.6 % for k = 9; blurred steps (w 2–4) are within 1 % for k = 7 and 9.
- Sources: `codebase-sobel/illumination_edge/outputs/sobel_base/synth.json` (18a5fdd; sha256 ec7ec34a27ff…; hash ✓)

**A3_sobel_vmag_panels_070_075_084** (figure)
- Files: `slides/A3_sobel_vmag_panels_070_075_084.png`, `report/A3_sobel_vmag_panels_070_075_084.png`
- Caption: |v| at k = 9 for 070, 075 and 084 beside the image (colour limit = the stored panel vmax: 0.65 / 1.12 / 0.87 log/px; median |v| 0.035 / 0.066 / 0.044). Above the median, cosθ is near 1 almost everywhere, so magnitude alone does not separate shadows from material.
- Sources: `codebase-sobel/edge_pipeline/outputs/sobel_base/k9/taiwei_cui_070.npz` (18a5fdd; sha256 724808ee8d8e…; hash ✓); `codebase-sobel/edge_pipeline/outputs/sobel_base/k9/taiwei_cui_075.npz` (18a5fdd; sha256 519a93f3d285…; hash ✓); `codebase-sobel/edge_pipeline/outputs/sobel_base/k9/taiwei_cui_084.npz` (18a5fdd; sha256 26b94902f7c8…; hash ✓); `codebase-sobel/illumination_edge/outputs/sobel_base/panels/panels.json` (18a5fdd; sha256 d2bcb65fc4f2…; hash ✓)

### B. Colour limits

**B1_alpha_histogram** (figure)
- Files: `slides/B1_alpha_histogram.png`, `report/B1_alpha_histogram.png`
- Caption: Per-image ISD-to-grey angle α over the 80 train + val images: median 6.1°, range 1.1–12.9°; 17 images lie at α ≤ 3.43° (16 below the 3.1° floor); tercile cuts 4.70° / 7.20°.
- Sources: `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓)

**B2_material_blind_spot_vs_alpha** (figure)
- Files: `slides/B2_material_blind_spot_vs_alpha.png`, `report/B2_material_blind_spot_vs_alpha.png`
- Caption: The material detector's blind spot: a pure lightness edge scores c (sin α − 0.06 cos α) / 0.03 with no texture, so it is invisible at any contrast for α ≤ 3.43° (17 of 80 images) and needs c > 1.34 log units to pass lo = 2 at α = 6°; the image α distribution is drawn underneath.
- Sources: `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓); METRICS.md 'Three uses of the ISD-to-grey angle α' item 0 (formula)

**B3_alpha_groups** (table)
- Files: `tables/B3_alpha_groups.md`, `tables/B3_alpha_groups.csv`
- Caption: By α tercile (< 4.70°, 4.70–7.20°, ≥ 7.20°): m false relaxation 56.4 / 47.3 / 38.5 % and colour AUC 0.796 / 0.807 / 0.876 (all 80); by physics group (< 3.1°, 3.1–6°, ≥ 6°) 49.0 / 59.6 / 40.4 % and 0.758 / 0.818 / 0.858. Spearman(α, m false relaxation) −0.30 [−0.50, −0.09] on all 80, −0.43 in the 42, −0.24 (CI spans 0) in the 38.
- Sources: `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓)

**B3_alpha_tercile_mfr_auc** (figure)
- Files: `slides/B3_alpha_tercile_mfr_auc.png`, `report/B3_alpha_tercile_mfr_auc.png`
- Caption: By α tercile, the frozen default's m false relaxation falls 56.4 → 47.3 → 38.5 % while the colour AUC rises 0.796 → 0.807 → 0.876 (all 80; val only 0.805 / 0.820 / 0.870).
- Sources: `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓)

### C. The six registered negative tests

**C1_negative_tests_summary** (table)
- Files: `tables/C1_negative_tests_summary.md`, `tables/C1_negative_tests_summary.csv`
- Caption: The six negative tests: profile cues (softness AUC 0.712 val w/o 084), profile rerun (+0.017 [−0.010, +0.047]), signed lightness (+0.007 [−0.000, +0.014]), ISD recalibration (−0.256 [−0.369, −0.134]) and texture (+0.003 [−0.002, +0.010]), shadow-selective ISD (+0.002 [−0.001, +0.006]), oracle ISD correction (net val with 084 −0.3 [−10.1, +9.0] pp); none adds a measurable gain, all val without 084 first with val with 084 beside it.
- Sources: `codebase-sobel/illumination_edge/outputs/edge_profile/results.json` (adeba50; sha256 75678ab95910…; hash ✓); `codebase-sobel/illumination_edge/outputs/edge_profile_v2/results.json` (180b2db; sha256 cdfd40f5d2b9…; hash ✓); `codebase-sobel/illumination_edge/outputs/signed_lightness/results.json` (7d8b8a6; sha256 569904972d8a…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_texture/results.json` (81eb8b2; sha256 9b81bf4956dc…; hash ✓); `codebase-sobel/illumination_edge/outputs/shadow_isd/results.json` (b139487; sha256 03a777ac0237…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_oracle/results.json` (7b03324; sha256 2fb235cbca49…; hash ✓)
- **084 flag:** Oracle ISD correction: tol 4 + cap with fixed maps holds without 084 (+5.5 [+0.2, +10.2]) but not with it (−0.3 [−10.1, +9.0]).

**C2_negative_tests_takeaways** (table)
- Files: `tables/C2_negative_tests_takeaways.md`, `tables/C2_negative_tests_takeaways.csv`
- Caption: One-line takeaway per negative test (slide-ready).
- Sources: `codebase-sobel/illumination_edge/outputs/edge_profile/results.json` (adeba50; sha256 75678ab95910…; hash ✓); `codebase-sobel/illumination_edge/outputs/edge_profile_v2/results.json` (180b2db; sha256 cdfd40f5d2b9…; hash ✓); `codebase-sobel/illumination_edge/outputs/signed_lightness/results.json` (7d8b8a6; sha256 569904972d8a…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_texture/results.json` (81eb8b2; sha256 9b81bf4956dc…; hash ✓); `codebase-sobel/illumination_edge/outputs/shadow_isd/results.json` (b139487; sha256 03a777ac0237…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_oracle/results.json` (7b03324; sha256 2fb235cbca49…; hash ✓)

**C1_negative_tests_forest** (figure)
- Files: `slides/C1_negative_tests_forest.png`, `report/C1_negative_tests_forest.png`
- Caption: Forest plot of the negative tests' deltas (val without 084 filled, val with 084 open): profile rerun, signed lightness, texture and shadow-selective ISD sit at 0.002–0.017 with CIs spanning 0; ISD recalibration is −0.19 to −0.26; the oracle fix under tol 4 + cap is −3.6 [−7.2, +0.0] pp on val.
- Sources: `codebase-sobel/illumination_edge/outputs/edge_profile_v2/results.json` (180b2db; sha256 cdfd40f5d2b9…; hash ✓); `codebase-sobel/illumination_edge/outputs/signed_lightness/results.json` (7d8b8a6; sha256 569904972d8a…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_texture/results.json` (81eb8b2; sha256 9b81bf4956dc…; hash ✓); `codebase-sobel/illumination_edge/outputs/shadow_isd/results.json` (b139487; sha256 03a777ac0237…; hash ✓); `codebase-sobel/illumination_edge/outputs/isd_oracle/results.json` (7b03324; sha256 2fb235cbca49…; hash ✓)
- **084 flag:** Oracle panel: (d) holds without 084 (+5.5) but not with 084 (−0.3).

### D. Material detector

**D1_cone_sweep_tradeoff** (figure)
- Files: `slides/D1_cone_sweep_tradeoff.png`, `report/D1_cone_sweep_tradeoff.png`
- Caption: Cone sweep: narrowing φ from 3.43° trades i recall for m false relaxation at about 1 : 2 at φ 2–2.5° (val without 084 −1.5 / −3.6 pp at 2.0°, −0.2 / −2.5 at 2.5°) and about 1 : 1 at φ 1° (−5.1 / −4.9); train lies on the same curve.
- Sources: `codebase-sobel/illumination_edge/outputs/cone_sweep/results.json` (5fb5395; sha256 e6eaa37eb411…; hash ✓)

**D1_cone_sweep_table** (table)
- Files: `tables/D1_cone_sweep_table.md`, `tables/D1_cone_sweep_table.csv`
- Caption: Cone sweep numbers behind D1, all five scopes.
- Sources: `codebase-sobel/illumination_edge/outputs/cone_sweep/results.json` (5fb5395; sha256 e6eaa37eb411…; hash ✓)

**D2_missed_m_stage_attribution** (figure)
- Files: `slides/D2_missed_m_stage_attribution.png`, `report/D2_missed_m_stage_attribution.png`
- Caption: Missed m pairs (all 80, n = 1,209): 48.1 % stop below threshold / without coarse support (stage 3) and 42.6 % have material more than 2 px from the relaxing step (stage 7); the strict subset is 62.4 / 30.8 %, the 42 leans to stage 3 (52.2 %) and the 38 to stage 7 (54.1 %).
- Sources: `codebase-sobel/illumination_edge/outputs/material_trace/results.json` (019e143; sha256 39e7e1d4a29e…; hash ✓)

**D2_missed_m_stage_attribution** (table)
- Files: `tables/D2_missed_m_stage_attribution.md`, `tables/D2_missed_m_stage_attribution.csv`
- Caption: Stage attribution numbers behind D2.
- Sources: `codebase-sobel/illumination_edge/outputs/material_trace/results.json` (019e143; sha256 39e7e1d4a29e…; hash ✓)

**D3_single_stage_relaxations** (table)
- Files: `tables/D3_single_stage_relaxations.md`, `tables/D3_single_stage_relaxations.csv`
- Caption: Single-stage relaxations: the subtraction tolerance is the largest lever (4 px: train −2.6 / −7.5 pp, val without 084 −2.4 / −8.5, val with 084 −6.6 / −9.4, Δ i recall / Δ m false relaxation); the texture cap at the median gives −0.6 / −2.6 (train) and recovers 17.9 % of misses; minimum length moves ≤ 0.4.
- Sources: `codebase-sobel/illumination_edge/outputs/material_trace/results.json` (019e143; sha256 39e7e1d4a29e…; hash ✓)
- **084 flag:** Tolerance 3 / 4 px: the i-recall cost on val is −3.0 / −6.6 with 084 but −0.9 / −2.4 without it.

**D4_thin_veto_comparison** (table)
- Files: `tables/D4_thin_veto_comparison.md`, `tables/D4_thin_veto_comparison.csv`
- Caption: Thin-veto comparison: tolerance 4 + cap nets +8.5 train / +9.0 val without 084 / +3.3 val with 084 (not holding) and erases 32.3 % of val thin shadows; adding the stage-A veto gives +8.2 / +7.8 / +6.6 (holds with and without 084, erasure 17.7 %); the dark-thin-band guard G3 gives +5.7 / +4.9 / +6.5 (erasure 7.9 %).
- Sources: `codebase-sobel/illumination_edge/outputs/thin_veto/results.json` (f85d274; sha256 ca6a48498ec8…; hash ✓)
- **084 flag:** Tolerance 4 + cap holds without 084 but not with it; the stage-A veto and G3 hold in both.

**D4_thin_veto_comparison** (figure)
- Files: `slides/D4_thin_veto_comparison.png`, `report/D4_thin_veto_comparison.png`
- Caption: Thin-veto comparison with and without 084: tolerance 4 + cap +9.0 [+6.1, +11.6] without 084 but +3.3 [−6.0, +10.8] with it (32.3 % of val thin shadows erased, mostly 084); + stage-A veto +7.8 / +6.6 (17.7 %); + dark-thin-band guard +4.9 / +6.5 (7.9 %).
- Sources: `codebase-sobel/illumination_edge/outputs/thin_veto/results.json` (f85d274; sha256 ca6a48498ec8…; hash ✓)
- **084 flag:** Tolerance 4 + cap holds without 084 but not with it.

### E. Smoothness-weight candidates at pair level

**E1_pair_level_auc** (table)
- Files: `tables/E1_pair_level_auc.md`, `tables/E1_pair_level_auc.csv`
- Caption: i-vs-m AUC, val without 084 / val with 084: configuration 3 0.699 / 0.695, discrete candidate 0.767 / 0.759, discrete + confidence 0.866 / 0.833, soft step + confidence 0.835 / 0.828, Sobel continuous 0.828 / 0.790, discrete candidate + ceiling contour 0.787 / 0.781; plus i recall / m false relaxation / thin-shadow recall at ρ 0.5 (discrete candidate 96.6 / 46.9 / 94.6 without 084).
- Sources: `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/results.json` (919a1d3; sha256 66c5a1274281…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/results.json` (8c426ab; sha256 667bd5024d90…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓)

**E1_recall_vs_false_relaxation_curves** (figure)
- Files: `slides/E1_recall_vs_false_relaxation_curves.png`, `report/E1_recall_vs_false_relaxation_curves.png`
- Caption: i recall against m false relaxation over ρ for the six arms, val without 084 and val with 084 as two panels; markers at ρ = 0.5, ring = the discrete candidate's operating point (96.6 % i / 46.9 % m without 084; 92.9 / 45.1 with 084). The continuous arms reach lower false relaxation only at lower recall.
- Sources: `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/results.json` (919a1d3; sha256 66c5a1274281…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/results.json` (8c426ab; sha256 667bd5024d90…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓)

**E2_pair_level_auc_by_arm** (figure)
- Files: `slides/E2_pair_level_auc_by_arm.png`, `report/E2_pair_level_auc_by_arm.png`
- Caption: AUC by arm with CIs, train / val without 084 / val with 084: configuration 3 0.697 / 0.699 / 0.695; discrete candidate 0.747 / 0.767 / 0.759; discrete + confidence 0.829 / 0.866 / 0.833; soft step + confidence 0.858 / 0.835 / 0.828; Sobel continuous 0.834 / 0.828 / 0.790; discrete candidate + ceiling contour 0.769 / 0.787 / 0.781.
- Sources: `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/results.json` (919a1d3; sha256 66c5a1274281…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/results.json` (8c426ab; sha256 667bd5024d90…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓)

**E1_curves_rho** (table)
- Files: `tables/E1_curves_rho.csv`
- Caption: The ρ curves of E1 as CSV (arm, scope, ρ, i recall, m false relaxation; train included).
- Sources: `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/results.json` (919a1d3; sha256 66c5a1274281…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/results.json` (8c426ab; sha256 667bd5024d90…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓)

### F. Alignment

**F1_cos_n_falloff** (figure)
- Files: `slides/F1_cos_n_falloff.png`, `report/F1_cos_n_falloff.png`
- Caption: Alignment weight cosⁿθ for n = 30, 100, 460: half weight at 12.3°, 6.7° and 3.1°; at the median image α (6.1°), where a pure lightness edge sits, the weight is 0.84 / 0.57 / 0.07.
- Sources: analytic; `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓)

**F2_softened_alignment_trend** (table)
- Files: `tables/F2_softened_alignment_trend.md`, `tables/F2_softened_alignment_trend.csv`
- Caption: Softened alignment: AUC falls as alignment softens (val without 084 0.828 at n 460, 0.824 at 100, 0.813 at 30, 0.803 at 10, 0.791 with none; val with 084 0.767 → 0.717); 084's rail i relaxation rises 0.06 → 0.44 but rail m rises 0.26 → 0.74.
- Sources: `codebase-confsub/illumination_edge/outputs/soft_align/results.json` (916cdac; sha256 57a7b9d4d8a7…; hash ✓)

**F2_softened_alignment_trend** (figure)
- Files: `slides/F2_softened_alignment_trend.png`, `report/F2_softened_alignment_trend.png`
- Caption: Softened-alignment trend: AUC against n (val without 084 0.791 → 0.828 from none to 460; val with 084 0.717 → 0.767; train 0.799 → 0.834) and 084's upper-rail mean max relaxation (i 0.44 → 0.06, m 0.74 → 0.26); discrete + confidence (0.866) and the previous continuous reference (0.828) as lines.
- Sources: `codebase-confsub/illumination_edge/outputs/soft_align/results.json` (916cdac; sha256 57a7b9d4d8a7…; hash ✓)

### G. Illumination ceiling

**G1_ceiling_missed_m_vs_i_called** (figure)
- Files: `slides/G1_ceiling_missed_m_vs_i_called.png`, `report/G1_ceiling_missed_m_vs_i_called.png`
- Caption: Ceiling settings at the pair points, train and val without 084: the first run's top setting catches 26.5 % of missed m but calls 18.2 % of i (train; 23.2 / 12.4 % without 084); v2's chosen A/B/C catch 20.9–22.1 % at 3.8–4.8 % i (14.4–16.0 / 3.4–4.1 %); contour voting's top three catch 26.7–29.8 % at 5.6–7.3 % i (21.5–23.2 / 3.4–4.3 %).
- Sources: `codebase-sobel/illumination_edge/outputs/ceiling/stage1.json` (d460002; sha256 e50d8fa94d7f…; hash ✓); `codebase-sobel/illumination_edge/outputs/ceiling2/stage1.json` (1f7c5c2; sha256 90270cca87cb…; hash ✓); `codebase-contour/illumination_edge/outputs/ceiling_contour/stage1.json` (b95ffba; sha256 cbb6cd8a7098…; hash ✓)

**G1_ceiling_pair_calls** (table)
- Files: `tables/G1_ceiling_pair_calls.md`, `tables/G1_ceiling_pair_calls.csv`
- Caption: Numbers behind G1 for the chosen / top settings, three scopes.
- Sources: `codebase-sobel/illumination_edge/outputs/ceiling/stage1.json` (d460002; sha256 e50d8fa94d7f…; hash ✓); `codebase-sobel/illumination_edge/outputs/ceiling2/stage1.json` (1f7c5c2; sha256 90270cca87cb…; hash ✓); `codebase-contour/illumination_edge/outputs/ceiling_contour/stage1.json` (b95ffba; sha256 cbb6cd8a7098…; hash ✓)

**G2_ceiling_subtraction_nets** (table)
- Files: `tables/G2_ceiling_subtraction_nets.md`, `tables/G2_ceiling_subtraction_nets.csv`
- Caption: Dense subtraction nets against the discrete candidate (train / val without 084 / val): first run −6.6 to −7.3 / −3.6 to −4.9 / −4.5 to −5.7; second iteration +0.8 to +2.3 / −0.4 to +0.9 / −0.6 to +0.5 (none holds); contour voting +3.5 to +3.9 / +3.0 to +3.3 / +2.9 to +3.1 (C and B hold).
- Sources: `codebase-sobel/illumination_edge/outputs/ceiling/results2.json` (d460002; sha256 b38a72b94902…; hash ✓); `codebase-sobel/illumination_edge/outputs/ceiling2/results2.json` (1f7c5c2; sha256 5d09755e83c9…; hash ✓); `codebase-contour/illumination_edge/outputs/ceiling_contour/results_sub.json` (b95ffba; sha256 6a6b9df06b26…; hash ✓)

**G2_ceiling_subtraction_nets** (figure)
- Files: `slides/G2_ceiling_subtraction_nets.png`, `report/G2_ceiling_subtraction_nets.png`
- Caption: Forest plot of the dense subtraction nets (train light, val without 084 filled, val with 084 open): the first run loses (−7.0 train for m2 0.2), the second iteration's ridge masks sit near zero, contour voting gains +3.0 to +3.3 without 084.
- Sources: `codebase-sobel/illumination_edge/outputs/ceiling/results2.json` (d460002; sha256 b38a72b94902…; hash ✓); `codebase-sobel/illumination_edge/outputs/ceiling2/results2.json` (1f7c5c2; sha256 5d09755e83c9…; hash ✓); `codebase-contour/illumination_edge/outputs/ceiling_contour/results_sub.json` (b95ffba; sha256 6a6b9df06b26…; hash ✓)

**G3_075_painted_lines_stripe_filling** (figure)
- Files: `slides/G3_075_painted_lines_stripe_filling.png`, `report/G3_075_painted_lines_stripe_filling.png`
- Caption: 075 painted lines, crop of the image, the voted ceiling mask C, the stripe fill, and the regions before (candidate) and after (C + stripes, A_s 50): the line becomes a region of its own after stripe filling.
- Sources: `codebase-contour/illumination_edge/outputs/ceiling_contour/masks/C_w40_g0_v0.3_L10/taiwei_cui_075.npz` (b95ffba; sha256 d50cdbb72b99…; hash ✓); `codebase-contour/illumination_edge/outputs/ceiling_contour/stripes/taiwei_cui_075.npz` (b95ffba; sha256 5a0f54df5929…; hash ✓); `codebase-contour/edge_pipeline/outputs/ceiling_contour_regions/maps/taiwei_cui_075.npz` (b95ffba; sha256 895ac15e64cf…; hash ✓)

### H. Regions and linking

**H1_region_arms** (table)
- Files: `tables/H1_region_arms.md`, `tables/H1_region_arms.csv`
- Caption: Region arms (train / val without 084 / val with 084): α rule +2.1 / +3.6 / +3.1, depth bounds +2.1 / +2.2 / +1.5, combined +3.3 / +6.7 / +5.3 (holds); on top of the candidate, concave folds +1.4 / −0.7 / −0.4, all folds −0.0 / −4.0, Laplacian −1.3 / −8.2 (none holds).
- Sources: `codebase-sobel/edge_pipeline/outputs/combined_region/results.json` (7976088; sha256 0776bc1c5b33…; hash ✓); `codebase-sobel/edge_pipeline/outputs/fold_regions/results.json` (aad7c0b; sha256 d27882e6908c…; hash ✓)
- **084 flag:** Depth bounds alone hold without 084 (+2.2 [+0.3, +4.7]) but not with it (+1.5 [−0.2, +4.0]).

**H1_region_arms** (figure)
- Files: `slides/H1_region_arms.png`, `report/H1_region_arms.png`
- Caption: Region arms with CIs: the combined α rule + depth bounds nets +6.7 [+2.0, +13.2] without 084 and +5.3 [+1.1, +10.9] with it; folds on top of the candidate do not hold (concave −0.7, all folds −4.0, Laplacian −8.2 without 084).
- Sources: `codebase-sobel/edge_pipeline/outputs/combined_region/results.json` (7976088; sha256 0776bc1c5b33…; hash ✓); `codebase-sobel/edge_pipeline/outputs/fold_regions/results.json` (aad7c0b; sha256 d27882e6908c…; hash ✓)
- **084 flag:** Depth bounds alone hold without 084 but not with it.

**H2_linking_tiers** (table)
- Files: `tables/H2_linking_tiers.md`, `tables/H2_linking_tiers.csv`
- Caption: Linking: tier 2 (δχ 0.06, δt none, A_min 200) scores +6.3 / +9.0 [+3.4, +14.9] / +8.2 (train / val without 084 / val) and holds; tier 1's best (δχ 0.08, δb 0.4) +5.4 / +3.1 [−0.5, +7.0] does not; the winner raises same-material together by +10.2 / +13.9 but separates m + b 4.0 / 4.9 less (net −1.8 / −0.1), falsely links 20/590, 36/740, 41/1048 m + b pairs by α tercile (train) and moves the anchor of half the regions.
- Sources: `codebase-linking/edge_pipeline/outputs/region_linking2/branchA/results.json` (6ed5b16; sha256 796c87c68477…; hash ✓)

**H2_linking_tiers** (figure)
- Files: `slides/H2_linking_tiers.png`, `report/H2_linking_tiers.png`
- Caption: Linking tier 1 against tier 2: score with CIs (tier 2 +9.0 [+3.4, +14.9] without 084), the winner's components without 084 (same-material +13.9, m + b −4.9, i +4.1) and false links by α tercile (all 80: tier 1 15 / 28 / 40, tier 2 34 / 43 / 57).
- Sources: `codebase-linking/edge_pipeline/outputs/region_linking2/branchA/results.json` (6ed5b16; sha256 796c87c68477…; hash ✓)

**H3_linking_good_and_false_link** (figure)
- Files: `slides/H3_linking_good_and_false_link.png`, `report/H3_linking_good_and_false_link.png`
- Caption: Crops of one good link (taiwei_cui_083, a same-material pair whose slabs are joined across a joint) and one false link (adke_neel_083, an annotated m pair now in one group): both slab groups span lit and shaded pavement.
- Sources: `codebase-linking/edge_pipeline/outputs/region_linking2/branchA/crops/c0.06_bnone_tnone_ave_a200/taiwei_cui_083_t1795404840709_d_same.png` (6ed5b16 (crops listed in the results entry; no per-file hash registered); sha256 738c08698e7d…; no registered hash); `codebase-linking/edge_pipeline/outputs/region_linking2/branchA/crops/c0.06_bnone_tnone_ave_a200/adke_neel_083_t1795133782811_m.png` (6ed5b16 (crops listed in the results entry; no per-file hash registered); sha256 d05a16f7805d…; no registered hash)

### I. Calibration prep (new; registered before computing)

**I1_calibration_p** (table)
- Files: `tables/I1_calibration_p.md`, `tables/I1_calibration_p.csv`
- Caption: Primary calibration p per arm: discrete + confidence p = 0.821 (val w/o 084 i recall 98.1 %, Δ m FR vs candidate train +0.7 / val w/o 084 +4.0 pp); soft step + confidence p = 1.280 (val w/o 084 i recall 94.0 %, Δ m FR vs candidate train -6.9 / val w/o 084 -3.6 pp); Sobel continuous (pair-run weight) p = 2.773 (val w/o 084 i recall 97.2 %, Δ m FR vs candidate train +8.7 / val w/o 084 +10.1 pp); Sobel continuous (bundle weight) p = 2.938 (val w/o 084 i recall 97.2 %, Δ m FR vs candidate train +8.7 / val w/o 084 +10.1 pp).
- Sources: `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_meta.json` (78806a2; sha256 a42d585f0b24…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/edge_profile/results.json` (adeba50; sha256 75678ab95910…; hash ✓); `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓); `report_assets/sources/pair_segments.npz` (report-assets pair_segments.py (gate in pair_segments_gate.json); sha256 e855dbae0f6e…; no registered hash)

**I2_calibration_secondary_unused** (table)
- Files: `tables/I2_calibration_secondary_unused.md`, `tables/I2_calibration_secondary_unused.csv`
- Caption: Secondary (unused) fits to 96.6 % and the unshaped arms, for the record.
- Sources: `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_meta.json` (78806a2; sha256 a42d585f0b24…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/edge_profile/results.json` (adeba50; sha256 75678ab95910…; hash ✓); `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓); `report_assets/sources/pair_segments.npz` (report-assets pair_segments.py (gate in pair_segments_gate.json); sha256 e855dbae0f6e…; no registered hash)

**I1_calibration_recall_vs_p** (figure)
- Files: `slides/I1_calibration_recall_vs_p.png`, `report/I1_calibration_recall_vs_p.png`
- Caption: Train i recall at ρ 0.5 against p for the three arms, with the primary target (92.79 %, used by Stage 5) and the brief's erroneous 96.6 % (secondary fits, unused): discrete + confidence p 0.821 / 1.715; soft step + confidence p 1.280 / 1.965; Sobel continuous p 2.773 / 4.000 (bound).
- Sources: `report_assets/sources/I_calibration_results.json` (report-assets (part_i_calibration.py output); sha256 a9a0c5f62f8b…; no registered hash)

### J. Retinex baseline rows and the two trivial rows (baseline only; registered before computing)

**J1_baseline_rows_all80** (table)
- Files: `tables/J1_baseline_rows_all80_main.md`, `tables/J1_baseline_rows_all80_main.csv`, `tables/J1_baseline_rows_all80_sets.md`, `tables/J1_baseline_rows_all80_sets.csv`
- Caption: All 80 images, val without 084 split / leak / long-range (points): configuration 3 34.3 / 5.8 / 29.2; all-R (log R = log I) 50.0 / 9.2 / 77.0; all-L (log R = 0) 50.0 / 0.0 / 0.0; classic Retinex, threshold 0.08 (selected on train) 50.2 / 7.9 / 72.7; colour Retinex, T_Y 0.05 / T_ρ 0.02 (selected on train) 50.5 / 8.6 / 73.7; classic Retinex, threshold 0.005 (Phase 7 setting) 50.0 / 12.7 / 77.0; colour Retinex, T_Y 0.05 / T_ρ 0.005 (Phase 7 setting) 50.3 / 10.3 / 74.6; i / m failure rates beside split show Retinex is all-R-like (selected classic 97.4 / 2.9 %, colour 99.8 / 1.1 %, against configuration 3's 14.2 / 54.5 %); with val with 084, train, the 42, the 38 and glossy beside it and paired Δ against configuration 3.
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash)

**J2_baseline_rows_screen12** (table)
- Files: `tables/J2_baseline_rows_screen12_main.md`, `tables/J2_baseline_rows_screen12_main.csv`, `tables/J2_baseline_rows_screen12_sets.md`, `tables/J2_baseline_rows_screen12_sets.csv`
- Caption: The 12 screening images, train split / leak / long-range: configuration 3 32.8 / 9.9 / 25.0; all-R (log R = log I) 50.0 / 15.5 / 77.0; all-L (log R = 0) 50.0 / 0.0 / 0.0; classic Retinex, threshold 0.08 (selected on train) 51.5 / 14.1 / 75.0; colour Retinex, T_Y 0.05 / T_ρ 0.02 (selected on train) 49.9 / 17.4 / 77.0; classic Retinex, threshold 0.005 (Phase 7 setting) 50.0 / 17.8 / 77.0; colour Retinex, T_Y 0.05 / T_ρ 0.005 (Phase 7 setting) 49.9 / 16.4 / 77.7. Parity: configuration 3's train S here 32.75 against Stage 1's stored 32.75.
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash); `pipeline_study/eval/stage1/results.json` (training (GPU) / pipeline-study Stage 1 eval; sha256 f7be5b4edf2b…; no registered hash)

**J3_retinex_grid_selection** (table)
- Files: `tables/J3_retinex_grid_selection.md`, `tables/J3_retinex_grid_selection.csv`
- Caption: Retinex grid selection on train S: classic picks retinex_classic_t0.08, colour picks retinex_colour_y0.05_r0.02.
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash)

**J4_phase7_connection** (table)
- Files: `tables/J4_phase7_connection.md`, `tables/J4_phase7_connection.csv`
- Caption: At the Phase 7 thresholds the rebuilt rows reproduce the old Phase 7 Split exactly at τ 0.10 (all-R / classic 0.4996 / 0.5000, colour 0.5068 / 0.5190, train / val); at τ* 0.30 colour Retinex reads 0.4956 / 0.5028.
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash); `codebase/training/outputs/phase7/refs.json` (450678f (Phase 7 results); sha256 c831499ecb8d…; no registered hash)

**J1_baseline_rows_all80** (figure)
- Files: `slides/J1_baseline_rows_all80.png`, `report/J1_baseline_rows_all80.png`
- Caption: Split, leak and long-range errors with CIs for configuration 3, all-R, all-L and the Retinex rows on all 80 images (train, val without 084, val with 084).
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash)

**J5_colour_retinex_detector** (table)
- Files: `tables/J5_colour_retinex_detector.md`, `tables/J5_colour_retinex_detector.csv`
- Caption: Colour-Retinex detector variant (retinex_colour_y0.05_r0.02): AUC val without 084 0.571 (Δ vs candidate -0.196), matched m false relaxation 87.3 % (Δ +40.4 pp); beats the candidate: no.
- Sources: `report_assets/retinex/eval/all80/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 924b5b2f26bb…; no registered hash); `report_assets/retinex/eval/screen12/results.json` (report-assets retinex_eval.py (pipeline_eval, read-only); sha256 abcc6f9b6beb…; no registered hash); `report_assets/retinex/eval/selection.json` (report-assets retinex_eval.py; sha256 15508e1998fa…; no registered hash); `report_assets/retinex/pair_edge_links.npz` (report-assets retinex_rebuild.py pairs; sha256 3e829c8f5895…; no registered hash)

## Monday slides: ablations (rerunnable)

- `slides_ablation1.py [--eval DIR --tag N]`: three panels: ΔS against configuration 3 (smooth d / e vs discrete b / c / f), each arm's ΔS split into Δ shadow (ER_i) and Δ material (ER_m) failure rate, and the controlled pairs (d − c, e − b) per scope from the evaluation output's `compare` block; plus per-scope bars (the 42 vs the 38). Both versions kept: _12img (Stage 1 screen, arms b–f; controlled pairs not in that output) and _60img (re-rank, pipeline-study febbf31; arms c–f, b has only its 12-image result; d − c train −1.70 [−3.09, −0.37], the 42 −0.68, the 38 −3.33; every plotted number checked against the febbf31 entry).
- `slides_panel_054.py`: adke_neel_054 input and the weight maps of arms a–f (f appears when its bundle exists), one colour scale, crop on the cast shadow.
- `slides_ablation2.py --eval <eval folder> --weights d c e --gap-threshold G --gap-source <entry>`: three panels per loss term × weight (S, shadow failure rate ER_i, material failure rate ER_m; configuration 3 as lines). Hollow = unranked under the Stage 2 stability rule (517cd6f), read from the evaluation's stage2_rank.json; labels give ΔS (2× − stop) and the median gap at G / at 2×; tolerance-rule blocks are noted per column; the Laplacian is marked not identifiable; arm e is labelled the requested reference arm. Run on eval/stage2_all (f9cf5ad, 679c629) with the registered G = 0.0374725623221707 (amendments 5–6; the rounded 0.03747 sits just below the largest stop-at-G gap, 0.0374714); every plotted S, stability change and ΔER_i / ΔER_m matches the two results entries.

- `slides_stage34.py stage3|stage4 --eval <folder> [--expect expect.json] [--tag N]`: ready for Stages 3 and 4 (registered 5b42734, ranking script 9a0aac4). Per geometry option (Stage 3) or region arm (Stage 4): S, shadow and material failure rate for d first derivative and d + mix, configuration 3 as a line, hollow = unranked and 'blocked' from the stage's *_rank.json, the geometry pre-screen under each option; Stage 4 adds long-range on glossy vs non-glossy images of the 42 and marks the winners. Checks: the rank file's S against results.json; --expect takes the numbers from the stage's results entry. Stage 3 run on eval/stage3 (pipeline-study f494de3; 2 × 2 layout): a fourth panel puts each option's pre-screen prediction (m pairs newly relaxed at ρ 0.5: depth 5.3, depth + folds 13.4, full 27.5 %) beside the measured ΔER_m against geometry none (first derivative +0.8 / +2.6 / +7.1, mix +1.1 / +3.0 / +6.8 points); every S, ΔER_m, pre-screen share and the carry match the entry. Stage 4 not yet run.
- `slides_mix60.py --eval <folder>`: the loss term for d (mix vs first derivative) per scope in the Stage 2 format. 12-image version drawn from eval/stage2_all (checked against f9cf5ad, paired ΔS +0.74 [−1.02, +3.16]); the 60-image version is drawn from the re-rank's folder when it is committed (file names end in _12img / _60img).
- `slides_gloss.py`: from the reflection session's follow-ups (read-only; bf3f69f): split and long-range error, glossy vs non-glossy of the 42, and d-pair failure by region group with the share split across groups (76 % vs 60 %); plus the labelled comparison (e8fb6a3, reflection_labels/step1.json): visible-reflection yes rate in failing vs passing pairs, d +0.0 [−10.0, +9.8], i +0.5 [−6.6, +7.6], m +7.7 [+1.4, +12.8] (unsure as no), and the line: gloss's long-range penalty runs through depth-separated pieces and ISD drift, not visible reflections. All numbers checked against bf3f69f and e8fb6a3.
- `slides_baselines.py`: configuration 3, all-R, all-L and the selected classic / colour Retinex on val without 084: split error with shadow and material failure rates side by side; checked against the Retinex results entry.

**AB1_forest_dS_12img** (figure)
- Files: `slides/AB1_forest_dS_12img.png`, `report/AB1_forest_dS_12img.png`
- Caption: Ablation 1 (12 images): ΔS against configuration 3 (S 32.75) with paired CIs, ordered by S: d soft step + confidence -5.44; e Sobel continuous -4.08; f discrete candidate + ceiling contour -2.72; c discrete + confidence -2.40; b discrete candidate -1.00; split into Δ shadow / Δ material failure rate (points): d -4.86 / -6.02; e -3.64 / -4.51; f +0.20 / -5.64; c -1.42 / -3.38; b +1.01 / -3.01. Controlled pairs pending.
- Sources: `pipeline_study/eval/stage1/results.json`; `pipeline_study/eval/stage1/tables.md`

**AB1_scopes_dS_12img** (figure)
- Files: `slides/AB1_scopes_dS_12img.png`, `report/AB1_scopes_dS_12img.png`
- Caption: ΔS against configuration 3 per scope (12 images), the 42 vs the 38: d -0.85 / -10.73; e +1.03 / -10.51; f -0.93 / -5.41; c -0.97 / -3.58; b +0.07 / -2.48.
- Sources: `pipeline_study/eval/stage1/results.json`

**AB1_forest_dS_60img** (figure)
- Files: `slides/AB1_forest_dS_60img.png`, `report/AB1_forest_dS_60img.png`
- Caption: Ablation 1 (60 images): ΔS against configuration 3 (S 36.84) with paired CIs, ordered by S: d soft step + confidence -4.60; e Sobel continuous -3.66; c discrete + confidence -2.90; f discrete candidate + ceiling contour -2.28; split into Δ shadow / Δ material failure rate (points): d -0.36 / -8.84; e +1.51 / -8.84; c -0.67 / -5.13; f +0.31 / -4.87. Controlled pair d − c: train -1.70 [-3.09, -0.37]; the 42 -0.68 [-2.00, +0.75]; the 38 -3.33 [-5.73, -0.94]
- Sources: `pipeline_study/eval/stage1_rerank60/results.json`; `pipeline_study/eval/stage1_rerank60/tables.md`

**AB1_scopes_dS_60img** (figure)
- Files: `slides/AB1_scopes_dS_60img.png`, `report/AB1_scopes_dS_60img.png`
- Caption: ΔS against configuration 3 per scope (60 images), the 42 vs the 38: d -3.28 / -7.17; e -2.17 / -6.92; c -2.60 / -3.84; f -2.00 / -2.73.
- Sources: `pipeline_study/eval/stage1_rerank60/results.json`

**AB1_forest_dS_12img** (figure)
- Files: `slides/AB1_forest_dS_12img.png`, `report/AB1_forest_dS_12img.png`
- Caption: Ablation 1 (12 images): ΔS against configuration 3 (S 32.75) with paired CIs, ordered by S: d soft step + confidence -5.44; e Sobel continuous -4.08; f discrete candidate + ceiling contour -2.72; c discrete + confidence -2.40; b discrete candidate -1.00. Controlled pairs pending.
- Sources: `pipeline_study/eval/stage1/results.json`; `pipeline_study/eval/stage1/tables.md`

**AB1_scopes_dS_12img** (figure)
- Files: `slides/AB1_scopes_dS_12img.png`, `report/AB1_scopes_dS_12img.png`
- Caption: ΔS against configuration 3 per scope (12 images), the 42 vs the 38: d -0.85 / -10.73; e +1.03 / -10.51; f -0.93 / -5.41; c -0.97 / -3.58; b +0.07 / -2.48.
- Sources: `pipeline_study/eval/stage1/results.json`

**AB2_loss_terms_stage2** (figure)
- Files: `slides/AB2_loss_terms_stage2.png`, `report/AB2_loss_terms_stage2.png`
- Caption: Ablation 2 (12 images): configuration 3 S 32.75, ER_i 17.0 %, ER_m 48.5 %; soft step + confidence / first: S 27.31, ER_i 12.1 %, ER_m 42.5 %; discrete + confidence / first: S 30.35, ER_i 15.6 %, ER_m 45.1 %; Sobel continuous: reference arm, requested (blocked at Stage 1 by the shadow-pair guard) / first: S 28.67, ER_i 13.4 %, ER_m 44.0 % (blocked: stage1_guard); soft step + confidence / hessian: S 36.55, ER_i 7.7 %, ER_m 65.4 % (blocked: meanE_m, leakfrac_m); soft step + confidence / mix: S 28.05, ER_i 9.1 %, ER_m 47.0 %; soft step + confidence / laplacian: S 37.52, ER_i 8.5 %, ER_m 66.5 % (blocked: meanE_m, leakfrac_m); discrete + confidence / hessian: S 37.45, ER_i 9.1 %, ER_m 65.8 % (blocked: meanE_m, leakfrac_m); discrete + confidence / mix: S 30.93, ER_i 10.7 %, ER_m 51.1 %; discrete + confidence / laplacian: S 38.78, ER_i 9.5 %, ER_m 68.0 % (unranked, ΔS +0.65); Sobel continuous: reference arm, requested (blocked at Stage 1 by the shadow-pair guard) / hessian: S 36.83, ER_i 7.5 %, ER_m 66.2 % (blocked: meanE_m, leakfrac_m); Sobel continuous: reference arm, requested (blocked at Stage 1 by the shadow-pair guard) / mix: S 29.40, ER_i 9.9 %, ER_m 48.9 %; Sobel continuous: reference arm, requested (blocked at Stage 1 by the shadow-pair guard) / laplacian: S 36.05, ER_i 6.7 %, ER_m 65.4 % (unranked, ΔS -0.58). The Laplacian is marked not identifiable.
- Sources: `pipeline_study/eval/stage2_all/results.json`; `pipeline_study/eval/stage2_all/stage2_rank.json`

**BL1_baselines_val_wo084** (figure)
- Files: `slides/BL1_baselines_val_wo084.png`, `report/BL1_baselines_val_wo084.png`
- Caption: Baselines on val without 084, split / shadow failure / material failure: configuration 3 34.3 / 14.2 % / 54.5 %; all-R 50.0 / 100.0 % / 0.0 %; all-L 50.0 / 0.0 % / 100.0 %; classic Retinex 50.2 / 97.4 % / 2.9 %; colour Retinex 50.5 / 99.8 % / 1.1 %. Retinex is all-R-like: nearly every shadow pair fails and almost no material pair does.
- Sources: `report_assets/retinex/eval/all80/results.json`

**GL1_gloss_within42** (figure)
- Files: `slides/GL1_gloss_within42.png`, `report/GL1_gloss_within42.png`
- Caption: Gloss within the 42 (configuration 3, τ*): split error glossy vs non-glossy 30.5 vs 41.8 (val without 084; Δ −11.3 [−31.7, +4.7]) and −1.2 [−10.4, +7.6] pooled; long-range +3.8 [−29.4, +38.1] (val without 084) but +15.4 [+3.4, +27.9] pooled. d pairs fail almost only across region groups: glossy 0.0 % (0 / 49) same group vs 57.0 % different; non-glossy 1.6 % (2 / 127) vs 46.5 %; glossy images split more d pairs across groups (172 / 226, 76 %) than non-glossy (200 / 335, 60 %). Labelled reflections (17 glossy images, unsure as no): failing vs passing yes rate d 8.7 vs 8.7 % (+0.0 [−10.0, +9.8]), i 5.6 vs 5.1 % (+0.5 [−6.6, +7.6]), m 16.3 vs 8.7 % (+7.7 [+1.4, +12.8]). Gloss's long-range penalty runs through depth-separated pieces and ISD drift, not visible reflections.
- Sources: `codebase-reflection/training/outputs/reflection_sizing/followups/followups.json`; `codebase-reflection/training/outputs/reflection_labels/step1.json`

**AB2_mix_vs_first_12img** (figure)
- Files: `slides/AB2_mix_vs_first_12img.png`, `report/AB2_mix_vs_first_12img.png`
- Caption: Loss term for d (12 train images), S / ER_i / ER_m per scope: d first derivative train: 27.31 / 12.1 % / 42.5 %; d first derivative the42: 27.29 / 15.2 % / 39.3 %; d first derivative the38: 31.49 / 8.4 % / 54.5 %; d + mix train: 28.05 / 9.1 % / 47.0 %; d + mix the42: 26.85 / 11.5 % / 42.2 %; d + mix the38: 35.84 / 6.2 % / 65.5 %.
- Sources: `pipeline_study/eval/stage2_all/results.json`

**AB1_panel_adke_neel_054** (figure)
- Files: `slides/AB1_panel_adke_neel_054.png`, `report/AB1_panel_adke_neel_054.png`
- Caption: adke_neel_054: input and the smoothness weight maps of arms a, b, c, d, e, f on one colour scale (0.05–1), with a crop on the cast shadow crossing the tactile paving (x 150–450, y 330–630).
- Sources: `pipeline_study/bundles/a_cfg3.g_none.r_frozen/adke_neel_054.npz`; `pipeline_study/bundles/b_disc_cand.g_none.r_frozen/adke_neel_054.npz`; `pipeline_study/bundles/c_disc_conf.g_none.r_frozen/adke_neel_054.npz`; `pipeline_study/bundles/d_soft_conf.g_none.r_frozen/adke_neel_054.npz`; `pipeline_study/bundles/e_sobel_cont.g_none.r_frozen/adke_neel_054.npz`; `pipeline_study/bundles/ceiling_contour_weight/adke_neel_054.npz`

**AB3_stage3_geometry_12img** (figure)
- Files: `slides/AB3_stage3_geometry_12img.png`, `report/AB3_stage3_geometry_12img.png`
- Caption: Stage 3 (12 images): d first derivative / none: S 27.31, ER_i 12.1 %, ER_m 42.5 %; d first derivative / depth: S 27.39, ER_i 11.5 %, ER_m 43.2 %; d first derivative / depthfold: S 28.33, ER_i 11.5 %, ER_m 45.1 %; d first derivative / full: S 29.87, ER_i 10.1 %, ER_m 49.6 %; d + mix / none: S 28.05, ER_i 9.1 %, ER_m 47.0 %; d + mix / depth: S 28.41, ER_i 8.7 %, ER_m 48.1 %; d + mix / depthfold: S 29.55, ER_i 9.1 %, ER_m 50.0 %; d + mix / full: S 30.32, ER_i 6.9 %, ER_m 53.8 % (blocked: leakfrac_m). Carry: d_soft_conf.g_none.r_frozen, d_soft_conf.g_depth.r_frozen.
- Sources: `pipeline_study/eval/stage3/results.json`

## Val comparison page (Stage 6), for Prof. Maxwell

- `val_page.py [--long 800 --quality 80]` (da3 env, read-only on pipeline_study): one self-contained HTML file, `val_page/val_comparison_stage6.html`. The 20 val images (development data since Stage 6; no test image), taiwei_cui_084 marked. Per image: the tone-mapped input with the shadow / material pairs as an inline-SVG overlay (switchable: d vs configuration 3, c vs configuration 3, configuration 3's own calls, none; filled = newly failing, white = newly passing), then R, L and the relaxation 1 − w for configuration 3 (stored 20k val solves, batch_cfg3), d and c (the solves Stage 6 scored: 20k, or 40k where the stability rule continued the image). R and L share one display divisor per image across the three arms (the 99.5th percentile of the pooled exp(log R), resp. exp(log L)); 1 − w on one fixed scale [0, 0.95]. Under each row: per-image S, ER_i, ER_m and the changed calls. At the top: the Stage 6 summary with CIs (val without 084 and val), the arms, and the two-sentence diagnosis.
- Size 17.1 MB (JPEG q 80, long side 800 px, base64 in the page). Checks: every quoted number against the Stage 6 entry (87f7ae3), the diagnostics (d807f41) and the strength checks (64317e3); per-image S counted from rows.json equals the stored per-image S; eligibility identical across arms; 0 mismatches. Sources and SHA-256 in `sources/part_val_page.json`.
- `val_page_cfuse.py` (da3 env, read-only on pipeline_study): a copy of `val_page.py` plus a fourth arm, written to `val_page/val_comparison_stage6_cfuse.html`. The original page and script are unchanged.
  - **Fourth arm:** c_fuse_q02.g_none.r_frozen (cue fusion on c; pipeline-study 471aaf2), with R, L, 1 − w and per-image S / ER_i / ER_m. Each comes with its change against configuration 3 and against c, plus the calls changed against both.
  - **Its 40k images:** the solves eval/cfuse_val scored, including the 40k continuation on its 4 continued val images (acharya_mrudula_094, adke_neel_026, baskar_akilan_004, baskar_akilan_005). The other two of the six continued images are train images.
  - **Summary rows:** from eval/cfuse_val (configuration 3 and c rows identical to Stage 6's, checked) and the paired c_fuse_q02 − c from eval/cfuse.
  - **Display:** the R / L divisors stay those of the three original arms. All 200 original images, 60 overlays and 60 per-arm table rows are byte-identical to the original page.
  - **Size and checks:** 21.8 MB; 0 mismatches. Sources in `sources/part_val_page_cfuse.json`.

### Per-image exports (val comparison page)

- `val_pairs_measure.py` (metrics env, run from codebase-pipeline/training with uv): re-runs the evaluator read-only on the Stage 6 val solves (configuration 3, d, c) and keeps every pair's full record (‖Δ log R‖, ‖Δ log L‖, patch centres). Gate: E, ‖Δ log I‖, split fraction and eligible / fail at τ 0.10 and 0.30 reproduce rows.json on all 5,667 pair × arm rows, else nothing is written. Output `val_page/pairs_measured.json`.
- `val_exports.py` (da3): `val_page/per_image/<image>_row.jpg` (the page's row as one composite, numbers printed on it) and `<image>_pairs.csv` (every annotated pair: type, patch centres, per arm call at τ* 0.30, R and L difference, stored relaxation from the Stage 0 export, disagreement with configuration 3); `COLUMNS.md` defines the columns. 1,889 pairs over the 20 val images.

## Region trade-off (report and email)

- `region_tradeoff_data.py` (metrics env): ΔS and Δlong-range against d with frozen regions, paired 95% CIs, for every region / linking arm on the 12 screening images (twelve hard-link variants, four hard links with the lift-only merge guard, two symmetric soft links, region candidate, candidate + linking), with pipeline_eval.paired on each stage's stored rows.json; on the 12 and on the 11 without taiwei_cui_075. 52 checks against the stored rank / compare blocks pass. Extra eval folders (the re-issued lift-only soft-link arms, once scored) are passed by name. Output `sources/region_tradeoff.json`.
- `region_tradeoff.py` (da3): `REG_tradeoff_12img` and `REG_tradeoff_12img_without_075` (slides and report): ΔS against Δlong-range, error bars = paired CIs, shaded = the registered acceptance region (long-range improves, ΔS ≤ +0.5), numbered points with a key of plain names. On the 12 no arm is inside; without 075, candidate + linking (Stage 4) is inside at point estimates (+0.11, −3.05; information only).

## Val pair review (review/val_pairs/)

- `review_val_pairs.py` (metrics env): evaluator re-grade of the Stage 6 val solves keeping every thresholded quantity (pairs_full.json; equal to rows.json on 5,667 rows); step2_adke_neel_074.md (per pair and arm: the quantities and the rule line that returns fail); step4_counts.md (failing shadow results with R_diff < τ).
- `val_exports.py --csv-only`: the val pair CSVs with E / E_tol / H / H_tol / failed_test per arm, se_tex and H_I, and signed per-channel d_logR, d_logL, d_logI (B − A); written to val_page/per_image/ and review/val_pairs/.
- `review_crops.py step4b`: newly failing shadow pairs by failed test, with the profile-only margins (step4b_newfail_by_test.md).
- `review_val_profiles.py <stems>` (metrics env) then `review_crops.py crops <stems>`: crop sheets <image>_crops_NN.png (pairs needing review; input, R, L, 1 − w per arm from the full-resolution solves, nearest-neighbour, segment, band and patches drawn; the evaluator's profiles with H against tolerance). Done: adke_neel_074, acharya_mrudula_039.

## Continuous-Sobel (arm e) comparison pages, for Prof. Maxwell (e_page/)

- `e_page_arms.py`: the arm registry shared by both scripts: configuration 3, e (e_sobel_cont.g_none.r_frozen), c, c_fuse_q02, e_conf and e_cand. The last two were reserved columns ("solves pending") until their solves were scored (registered 00a702c, scored dcd06b7); they now read eval/e2_val and eval/e2_train, whose configuration 3, c and e rows are checked identical to the ones the pages use. Colours: e_conf #F0E442, e_cand #44AA99 (all arm pairs ≥ 12.6 OKLab ΔE under simulated protan / deutan / tritan vision, ≥ 15.6 for normal vision; names are printed beside every swatch).
- `e_page_data.py` (metrics env, run from codebase-pipeline/training with uv): pooled S, ER_i, ER_m and paired differences against configuration 3 and against c, using pipeline_eval's scope_block on the stored rows. Val: eval/stage6 (configuration 3, info.e_long, info.c_long) and eval/cfuse_val (c_fuse_q02), for val without 084 and val. Train: eval/stage1_rerank60 (e) and eval/cfuse_train (configuration 3, c, c_fuse_q02), for train 60, the 42 and the 38. Differences against e come from a second scope_block call with e as the reference. 346 checks: every stored S, CI and Δ against configuration 3, c_fuse_q02 − c against eval/cfuse, every e2 pair (e, e_conf, e_cand against configuration 3, c and e: ΔS, ΔER_i, ΔER_m) against eval/e2, per-image S, row identity across folders, the printed numbers of entries 87f7ae3, febbf31, 471aaf2 and dcd06b7, SHA-256 of every eval file against its entry, and eval/e2/tables.md's three tables against the computed numbers and eval/e2's relaxation block. 345 pass; the one failure is the known 471aaf2 lower bound (−5.01 printed, −5.06 stored). Output `sources/e_page_summary.json`.
- `e_pages.py` (da3): `e_comparison_val.html` (20 val images, 084 marked outside the decision scope), then `e_comparison_train_{1,2,3}of3.html` (60 train images, 20 per file, marked as the selection set). Same generator, layout and display mapping as val_page_cfuse.py. A box at the top states what arm e contains (base detector, material subtraction, weight, geometry, regions, loss). The box also states what e_conf and e_cand change and their registered reading. Solves are the scored ones; e uses its .cap40k solve on the 3 val images Stage 6 continued, and no train image has one; e_conf and e_cand use theirs on the same 3 val images and on amir_adnan_096 (train). Below the pooled summary, the registered eval/e2/tables.md tables (summary with the 42 and the 38 as separate pooled rows, shadow pairs by relaxation band, and the paired differences in a collapsed block) with plain names, decision scope first. Per-row tables compare e_conf and e_cand with configuration 3 and with e. R / L divisors come from configuration 3, e and c, so adding the columns did not change any panel. 0 mismatches. Sources in `sources/part_e_pages.json`.
## Reproduce

From `illumination_edge/report_assets/` (single process each; figures in the `da3` env, which has matplotlib and OpenCV; the calibration in the metrics env, numpy only):

```
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_a.py   # ... part_h.py
env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python part_i_calibration.py
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_i_figure.py
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python build_readme.py "<resources line>"
```
