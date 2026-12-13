# Report assets: figures and tables for Monday's presentation and Wednesday's report

Generated on branch **report-assets** (worktree ../codebase-report, cut from sobel-base 1f7c5c2), scripts in `illumination_edge/report_assets/` (commit 4f651ec or later). Every number is read from a registered results entry's stored outputs (DECISIONS.md) or re-plotted from stored per-pair values. Part I is the only new computation, registered in 5c6eb69 before it ran. No test image was read. The frozen default, caches, loss, weights and optimum were not touched.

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
- Plain names only: e.g. "discrete + confidence" = confidence_sub `disc_capveto_D4_s1.0_coarse_sd3`, the pipeline study's arm c. Each table names the stored column it reads.

## Resources

32 cores. Load average 4.9 / 7.3 / 9.2 (1 / 5 / 15 min) at the start, 1.3 / 2.0 / 3.3 at the end. Every script ran as a single process (limit 2). Nothing was written to another session's worktree or branch. The one write outside report_assets/ is pipeline_study/manifests/calibration.json, as the brief asks.

## Mismatches between stored values and results entries

- 63 source reads; 56 carry a SHA-256 (or prefix) quoted in their results entry or pinned manifest, and 56 of those match.
- No stored value disagrees with the number quoted in its results entry. Every quoted number checked by the scripts matched to its quoted precision; the checks are the `P.check` lines in each part script.
- **The brief, not a results entry:** it gives the discrete candidate's train i recall at ρ 0.5 as 96.6 %. The stored train value is 92.79 %; 96.6 % (96.57 %) is its val-without-084 value. Part I therefore fits both, labelled (primary = train 92.79 %, secondary = 96.6 %), and picks neither for Stage 5.

### Notes on definitions (not mismatches)

- Part B: alpha_img (alpha run) = angle(component-wise median map ISD, grey): median 6.12°, range 1.05–12.94°. The Sobel-base entry's 0.9–12.8° / median 6.0° is the angle of each image's mean ISD (a different estimator), so it is not compared. The signed-lightness run's tercile cut 7.19° comes from per-image median per-pixel α (stored cuts 4.703° / 7.191°), the alpha run's 7.20° from α_img (4.699° / 7.198°): two definitions, not a mismatch.
- Part E: Soft step + confidence is the pipeline-study arm d column c_w0.1_capveto_D3_sd3 (the one configuration that held on AUC against the candidate); the 8c426ab entry's headline 'top arm' is capveto D4 (val without 084 AUC 0.832, ρ 0.5 87.8 / 38.7).
- Part E: Discrete candidate + ceiling contour: AUC, CI, ρ curves and thin-shadow share are computed here from the stored per-pair max relaxation (pipeline_study weights/f_cand_ceiling/export_pairs.json, SHA-256 d17735516a…, pinned in 6ade659) with the continuous screen's own AUC / bootstrap code; no results entry reports them. Arms a–e reproduce their stored AUC, CI and ρ readouts exactly with the same code.
- Part I: calibration.json written: /mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/pipeline_study/manifests/calibration.json (SHA-256 fc561f276a046d9eb7992eaac83512532b0726001209d068dea56b8007e8febf).

## Where val with 084 changes the reading

- **C1_negative_tests_summary** (Part C): Oracle ISD correction: tol 4 + cap with fixed maps holds without 084 (+5.5 [+0.2, +10.2]) but not with it (−0.3 [−10.1, +9.0]).
- **C1_negative_tests_forest** (Part C): Oracle panel: (d) holds without 084 (+5.5) but not with 084 (−0.3).
- **D3_single_stage_relaxations** (Part D): Tolerance 3 / 4 px: the i-recall cost on val is −3.0 / −6.6 with 084 but −0.9 / −2.4 without it.
- **D4_thin_veto_comparison** (Part D): Tolerance 4 + cap holds without 084 but not with it; the stage-A veto and G3 hold in both.
- **D4_thin_veto_comparison** (Part D): Tolerance 4 + cap holds without 084 but not with it.
- **H1_region_arms** (Part H): Depth bounds alone hold without 084 (+2.2 [+0.3, +4.7]) but not with it (+1.5 [−0.2, +4.0]).
- **H1_region_arms** (Part H): Depth bounds alone hold without 084 but not with it.

Everywhere else the reading is the same with and without 084 (the size can differ).

## Calibration p values (Part I; written to pipeline_study/manifests/calibration.json, nothing adopted)

| arm | p (primary: train 92.79 %) | train m FR at p | val w/o 084 m FR at p | val m FR at p | p (secondary: 96.6 %) |
|---|---|---|---|---|---|
| discrete + confidence | 0.8208 | 48.1 % | 50.9 % | 49.0 % | 1.7148 |
| soft step + confidence | 1.2802 | 40.6 % | 43.3 % | 39.1 % | 1.9647 |
| Sobel continuous | 2.7726 | 56.2 % | 56.9 % | 53.6 % | 4.0000 (bound 4; train recall reaches only 94.86 %) |

Discrete candidate for reference: train m FR 47.5 %, val without 084 46.9 %, val 45.1 %. calibration.json SHA-256 `fc561f276a046d9eb7992eaac83512532b0726001209d068dea56b8007e8febf`.

## Retinex baseline: retrieved, not added (no cached outputs)

- **What exists:** two Retinex forms, both evaluation-only reference rows (Phase 6 ruling 5: never used in training).
  - **Classic Retinex:** `metrics/core/retinex.classic_retinex`. Small log-I gradients go to L and the rest to R, then a Poisson reintegration; threshold 0.005, channel_norm.
    - Picked on train in metrics Checkpoint 8 (3f0d15a) and re-swept on the frozen annotations-v1.1 (65f8c5c); the pick is unchanged.
    - Sweep in `metrics/reference/retinex_sweep.json`: no threshold reaches a mid-range Split; the minimum is the all-R end.
  - **Colour Retinex, the MIT intrinsic-images form** (the "detector variant"): `training/training/retinex.py`, built in Phase 7 (registration 25130fe, results 450678f, branch training).
    - A 4-neighbour log-I link goes to R iff |ΔℓY| > T_Y or ‖Δρ‖₂ > T_ρ; ℓR_Y comes from a Neumann Poisson solve; ℓL is grey.
    - Grid T_Y {0.05, 0.1, 0.2, 0.4} × T_ρ {0.005, 0.01, 0.02, 0.04, ∞}; selected T_Y 0.05 / T_ρ 0.005 (the grid's most-to-R corner).
    - Definitions: METRICS.md "Phase 7", Part D.
- **Earlier results** (DECISIONS 2026-11-27 Phase 7 results; `training/outputs/phase7/refs.json`):
  - Split, train / val: trivial 0.4996 / 0.5000; classic Retinex 0.4996 / 0.5000; colour Retinex 0.5068 [0.4989, 0.5140] / 0.5190 [0.5045, 0.5440].
  - All 20 colour configurations are worse than trivial on train.
  - On the Phase 7d region-correct subset, colour Retinex scores 0.504 [0.493, 0.515].
- **Why it was not added:** both forms ran in process inside the grader (`training/tools/grade_refs.py`, `metrics/tools/retinex_sweep.py`), and only grades were written.
  - No reflectance / illumination maps are cached.
  - No colour-Retinex link (edge) map is cached.
  - The only stored R / L values are samples along pair profiles (`metrics/runs/baselines_*/profiles.npz`), from the pre-split 100-image baseline runs.
  - The pipeline-study evaluation tool needs full log R / log L maps, and the pair-level AUC needs an edge or relaxation map.
  - As instructed, the addition stops here: nothing was rebuilt or registered, and no baseline row or detector AUC was computed.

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
- Caption: i-vs-m AUC, val without 084 / val with 084: configuration 3 configuration 3 0.699 / 0.695, discrete candidate 0.767 / 0.759, discrete + confidence 0.866 / 0.833, soft step + confidence 0.835 / 0.828, Sobel continuous 0.828 / 0.790, discrete candidate + ceiling contour 0.787 / 0.781; plus i recall / m false relaxation / thin-shadow recall at ρ 0.5 (discrete candidate 96.6 / 46.9 / 94.6 without 084).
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
- Caption: Calibration p per arm: discrete + confidence p = 0.821 (train m FR 48.1 %, val w/o 084 50.9 %); soft step + confidence p = 1.280 (train m FR 40.6 %, val w/o 084 43.3 %); Sobel continuous p = 2.773 (train m FR 56.2 %, val w/o 084 56.9 %), against the candidate's 47.5 / 46.9 %; the secondary fit to the quoted 96.6 % is beside it.
- Sources: `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_meta.json` (78806a2; sha256 a42d585f0b24…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/pair_values.npz` (78806a2; sha256 032329030aaf…; hash ✓); `codebase-confsub/illumination_edge/outputs/confidence_sub/pair_values.npz` (919a1d3; sha256 a50c87a74cb6…; hash ✓); `codebase-confsub/illumination_edge/outputs/soft_step_conf/pair_values.npz` (8c426ab; sha256 87257842b57a…; hash ✓); `codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/f_cand_ceiling/export_pairs.json` (6ade659; sha256 d17735516a20…; hash ✓); `codebase-sobel/illumination_edge/outputs/edge_profile/results.json` (adeba50; sha256 75678ab95910…; hash ✓); `codebase-sobel/illumination_edge/outputs/alpha/results.json` (5b2e5a7; sha256 203f6090c8f4…; hash ✓); `codebase-sobel/illumination_edge/outputs/continuous_screen/results.json` (78806a2; sha256 2c866666fd48…; hash ✓)

**I1_calibration_recall_vs_p** (figure)
- Files: `slides/I1_calibration_recall_vs_p.png`, `report/I1_calibration_recall_vs_p.png`
- Caption: Train i recall at ρ 0.5 against p for the three arms, with the primary target (92.79 %) and the quoted 96.6 %: discrete + confidence p 0.821 / 1.715; soft step + confidence p 1.280 / 1.965; Sobel continuous p 2.773 / 4.000 (bound).
- Sources: `report_assets/sources/I_calibration_results.json` (report-assets (part_i_calibration.py output); sha256 2f15b855ff0d…; no registered hash)

## Reproduce

From `illumination_edge/report_assets/` (single process each; figures in the `da3` env, which has matplotlib and OpenCV; the calibration in the metrics env, numpy only):

```
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_a.py   # ... part_h.py
env -u PYTHONPATH ../../../codebase/metrics/.venv/bin/python part_i_calibration.py
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python part_i_figure.py
env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python build_readme.py "<resources line>"
```
