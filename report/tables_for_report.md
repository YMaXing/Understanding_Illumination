# Tables for the final report (Methods and Results): numbers from committed files only

This file collects every number, table and figure reference the report's Methods and Results need, each with its source
file, short commit hash and date. Results were read only: no solves, no pipeline-code changes, no edits to DECISIONS.md
or METRICS.md. Nothing on the test images was opened, computed or summarised; image and pair counts are the only
exception, and test tables are placeholders (item V). Compiled 2026-12-15 on branch report-assets.

## Branch heads read (every git source was read at these exact commits)

| branch / tag | commit | commit date | used for |
|---|---|---|---|
| pipeline-study | d05f4ac | 2026-12-15 08:31 | arms, registered settings, stages 1–6, cue fusion solves, combined refit solves, Sobel family, pooled rule, deviation, test protocol |
| report-assets | 4b68b92 | 2026-12-15 08:18 | report assets, figures, val pair review, 084 script, material-term diagnostics |
| training | 35c2973 | 2026-12-14 21:53 | off-the-shelf screens (ADE20K, Vistas, DINOv2, DINOv3), combined refit screen, G (GPU record) |
| contour-on-d | 872c20d | 2026-12-14 20:49 | single cues, cue fusion pair-level fit, cue_summary_for_report.md, iteration screens, lstep_check |
| reflection-sizing | a99ebab | 2026-12-13 15:34 | gloss, blind reflection labels, merge forensics, region-group long-range failures |
| three-layer | 7fc055c | 2026-12-13 15:40 | three-layer prototype |
| soft-link | bb0a536 | 2026-12-14 02:06 | soft linking, lit penalty |
| region-linking | 6ed5b16 | 2026-12-12 17:09 | pair-level linking screen |
| ceiling-contour | b95ffba | 2026-12-12 19:36 | ceiling contour subtraction |
| confidence-sub | 8c426ab | 2026-12-12 16:54 | thin-shadow readout (item J) |
| tag annotations-v1.1 | 90e30b7 | 2026-11-23 16:29 | split100.json and annotations (image and pair counts, test counts only) |

Other branches (sobel-base 1f7c5c2, cpu-solve b51721e, cbase-p1 0e4e310) were pinned but not needed.
The pooled-rule re-run under the 08:08 deviation (another session) is **not committed at d05f4ac**; item U3 is a
placeholder laid out to be filled in place.

## What counts as a source here

1. A file in git at a pinned commit: `path @ hash, date` (date of the file's last change at or before the pin).
2. A results file outside git (pipeline_study/eval/*, report_assets/*) only when its current SHA-256 equals a SHA-256
   recorded in a committed file (DECISIONS entry or committed manifest); cited with the recording commit. Files with no
   committed hash were not used as sources (each case is in the notes).
3. "derived": computed exactly from committed or hash-verified per-image / per-pair data by a script in
   `scripts/report_tables/` (this worktree). Each script reproduces the stored values it overlaps before anything else
   is used. Run with `env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_tables/<script>.py`.
   - C_data_counts.py: image and pair counts (tag annotations-v1.1).
   - D_pooled79_baselines.py: pooled-79 baseline point estimates.
   - I_pooled_splits.py: pooled-79 and the 42 / the 38 breakdowns of the validation comparisons.
   - J_partial_newfail.py: newly failing shadow pairs by relaxation band; weak-band shares.
   - Q_estep_vs_c.py: Sobel soft step grid against discrete + confidence (12 screening images).
   - R_gloss_by_arm.py, R_region_groups_by_arm.py: gloss and region-group breakdowns per arm.
   - S_isd084_rerun.py: re-run of the committed 084 script (b1e375d) into a scratch folder. **This recomputes from the
     val images rather than from stored per-pair data**; its three outputs are byte-identical to the uncommitted files in
     report_assets/review/isd084/. Item S therefore marks those values "derived (re-run)", and the cross-check marks
     them MISSING as committed values. Drop item S's numbers if a re-run does not meet the bar.
4. Never from slides, chat, memory or drafts (default_report.md, methods_facts.md and reports/ in the codebase worktree
   are untracked drafts and were not used).

## Readings and conventions to know before using the tables

- **Plain names** are used in all tables; internal ids appear only in the item A legend. "Soft step + confidence" is the
  arm the owner calls d; "discrete + confidence" is c; "Sobel continuous" is e. The Stage 1 arm f_cand_ceiling is
  "discrete candidate + ceiling contour"; c_ceil is "+ ceiling contour" (the brief used the second phrase for both).
- **Decision scope first:** val without taiwei_cui_084 (19) is listed before val (20) everywhere.
- **"The 42" / "the 38"** mean different image sets in different sources: in pipeline-study evaluations they are the
  train members only (32 / 28 images; 6 / 6 on the 12 screening images); in the Retinex evaluation and in the pooled
  derivations they include val (42 / 38, or 41 / 38 within the pooled 79). Each table says which.
- **Ablation 1 "Stage 2 (60 images)"** is read as the Stage 1 re-rank on all 60 train images (eval/stage1_rerank60).
  In the pipeline's own numbering, Stage 2 is the loss-term screen on the 12 images (item F).
- **Long-range** = d pairs with material "same" (the grader's d_R rule): 683 on train. The geometry pre-screen counts
  all 723 d pairs.
- **Stages 1–4 and the exploratory screens are train-only by registration**; their val / pooled cells are MISSING by design.
- **Precision:** as stored. Where a tables.md stores only 3-decimal fractions, shares are shown ×100 (one decimal).
- **The 14 Dec presentation cross-check** is the last section. Summary: one mismatch (Hessian with soft step, shadow
  failure 7.6 % presented vs 7.69 % stored); one wording mismatch ("32 of 42 partly relaxed": 32 is relaxed ≥ 0.5,
  partly relaxed [0.5, 0.9) is 27); several scope differences (diagnosis median over 36 val-20 pairs; the 70 % is train;
  gloss "d" is the long-range pair type, glossy images only; three-layer 92 % is of the synthetic specular layer S, in a
  failed test, not the summary score S; lift-only +3.7 to +9.6 is the soft-link arms, hard-link lift-only is +2.04 to
  +4.95); MISSING as committed values: the review's genuine / reflection material counts, the 084 ISD angles and red
  excess, the 084 line failures under soft step and discrete + confidence, and 039's material failure rate under soft
  step + confidence.

## MISSING (all items)

**A, B, U, V**

- U: pooled ΔS against configuration 3 for the 42 and the 38 (nearest: eval/pooled_rule/results.json; derivable only from ~10 hash-verified eval rows.json files, not done).
- U: guard magnitudes for every arm but the pick (results.json stores blocked_by lists only).
- U: per-split ΔS against configuration 3 in the rule output (only per-split S stored).
- U3: the final rule output after the deviation (not committed at d05f4ac; placeholders laid out).
- U2: solve completion of the four added arms (no commit up to d05f4ac records it).
- V: (resolved at assembly) test counts are in C1 / C2, from tag annotations-v1.1.
- V: final candidate's name (rule not re-applied at the pin).

**C–H**

- D: CIs for the pooled train + val without 084 (79) baseline rows (nearest file: report_assets/retinex/eval/all80/
  rows.json, SHA-256 06c3914be0fa…, no committed hash).
- C: no review of the annotations-v1.1 labels as a whole is recorded (nearest: DECISIONS.md @ d05f4ac / @ 4b68b92;
  only the 2026-11-09 blind m review and the 2026-11-24 precision review, both on earlier snapshots).
- E–H: val, val without 084 and pooled-79 breakdowns (never computed for Stages 1–4 / exploratory screens; train only
  by registration until Stage 6).
- G: the pre-screen's outputs (edge_pipeline/outputs/pipeline_study/geom_prescreen/) were not hash-checked; values are
  from the committed entry d1c024c.

**I, J, K, R, S, T**

- K: verdict × pair type × arm counts for the val failing-pair review, the verdict definitions, and whether "open" pairs were reviewed. Not in any committed file at the pins. Nearest: report_assets/README.md @ 4b68b92 "Val pair review"; DECISIONS @ 4b68b92 (bdf838c, df8e584); review/val_pairs/step4_counts.md (unverified, no verdicts).
- S: a committed DECISIONS entry or verdict for the 084 ISD diagnostic. None exists (code-only commit b1e375d). Values were taken from a byte-identical re-run of the committed script.
- R: glossy − non-glossy differences with CIs for soft step + confidence and discrete + confidence, and CIs for the per-arm region-group failure rates (only configuration 3's are stored).
- I: soft step + confidence − discrete + confidence on the 12 screening images (not stored; outside rule 6).

**L–Q**

- L: 039 shadow-pair losses for ceiling contour and ceiling contour + groove fix on discrete + confidence (n.r. in
  cue_summary and DECISIONS @ 872c20d rounds 4–5).
- L: ΔS vs configuration 3 for the solved soft step + confidence cue arms (α-gated ceiling contour, contour continuity,
  their level controls, local ratio test); nearest DECISIONS @ d05f4ac entries f2aabea, c1d0b24. No val solves exist for
  them (train only by design).
- L: AUC 0.72–0.83 of the local ratio test located only in cue_summary prose, not in the round 3 entry.
- N: none.
- O: out-of-fold thresholds of the ADE20K-only refit (cfuse_semantic_screen_2026-12-14.md gives none).
- P: CIs for screen 2a (none computed).
- Q: soft-step val / pooled results (not committed at d05f4ac); the 42 / the 38 for the soft-step grid; Sobel continuous
  − configuration 3 on the 12 screening images (in no committed table).

**Figures, cross-check**

- Recorded SHA-256 for every figure PNG in slides/ and report/ (none committed).
- Needed figures 1 (method schematic), 2 (pair-annotation examples), 5 (train vs val forest for soft step + confidence and discrete + confidence), 6 (partial-relaxation example), 8 (fusion results), 11 (three-layer prototype). Figures 7, 10 and 12 exist only as crop sheets, raw panels or an HTML page.
- Presentation numbers with no committed source: genuine material failing 145 / 142 / 137; reflection material failing 30 / 23 / 26; 084 median angles 8.8° / 12.3° / 3.0° / 1.5° / 1.5°; red log excess +0.61 / +0.24 / −0.003; 51 of 51 line pairs failing under soft step + confidence and discrete + confidence; acharya_mrudula_039's material failure under soft step + confidence.

## Inconsistencies (all items)

**A, B, U, V**

- None between sources for the same number. The 459d005 DECISIONS table and the hash-verified tables.md /
  results.json agree. G: CPU read "0.0375" (5d29938) vs GPU "0.0374725623221707" (8b8bf15) agree at the stated
  precision.
- Possible mismatch between registered text and code (uncertain, not confirmed): METRICS Phase 7c registers
  σ = s/√10, τ = 0.99/(L_f/2 + 10σ) with ‖K‖² ≤ 10. pd_fast.py / pd_param.py (the an_bg path used by every solve) use
  ‖K‖² = max(10, 10·b2 [+ b2]). They are equal only if b2 ≤ 1.
- Naming clash in the brief's plain names: "+ ceiling contour" is listed for c_ceil, but the owner's item A list
  ("the discrete candidate, + confidence, soft step + confidence, Sobel continuous, + ceiling contour") uses it for the
  Stage 1 arm f_cand_ceiling. This file uses "discrete candidate + ceiling contour" for f_cand_ceiling and
  "+ ceiling contour" for c_ceil.

**C–H**

- None between a committed entry and a hash-verified table. Explained differences, not conflicts:
  - first-derivative Δlong-range on 60: −1.76 [−4.00, +0.49] in the re-rank entry (febbf31) vs −1.91 in the loss-term
    entry (6c0b387); the latter scores amir_adnan_096 at 40k (d_long − 20k: −0.15 [−0.54, +0.00]).
  - "the 42" / "the 38" mean train-only members (32 / 28, or 6 / 6) in every pipeline-study eval but all train + val
    images (42 / 38) in the Retinex eval.
  - The pre-screen entry counts all d pairs on train (723); long-range d_R on train is 683 (C2) — different kinds, same
    labels.
  - Retinex results entry rounds to 1 decimal (e.g. Δ split +15.7 [+9.8, +22.8]); tables.md stores +15.66 [9.76, 22.81].

**I, J, K, R, S, T**

- J: Stage 6 diagnostic verdict "level, not suppression" (d807f41) vs the strength checks: partial relaxation is 70 % from the confidence factor (64317e3). The later entry records this as a correction of wording; no number conflicts.
- R: the reflection session uses configuration 3 at 40k (e2e_cfg3); the pipeline study uses 20k. Glossy cross-group long-range failures differ by one pair: 98 / 172 (40k) vs 97 / 172 (20k).
- S: the isd084 README says "the other 19 val images" but lists 18 per-image medians (baskar_akilan_056 has no shadow pairs).
- Brief vs data (I): the brief names stage2_dc / stage2_all as the train source, but those hold the 12 screening images only. The 60-image train rows are from stage1_rerank60 (and losscheck60 for the pooled rule).

**L–Q**

- Cue fusion q02 − configuration 3, train 60, ΔS CI lower bound: DECISIONS @ d05f4ac (471aaf2 entry) −5.01;
  eval/cfuse/tables.md and results.json (hash-verified) −5.06 (results.json −5.061399827647718).
- cue_summary_for_report.md @ 872c20d lists cue fusion + ADE20K (3b97413) as "the only other measurement made relative
  to c_fuse" and DINOv2 as the off-the-shelf C screen; both superseded later on branch training (DINOv3 0aa507a,
  combined refit bf6cca1). Not a numeric conflict; the summary is out of date for N and O.

**Figures, cross-check**

1. Soft step + Hessian shadow failure: the presentation says 7.6 %. Stored 0.07692 (7.69 %): stage2_all/results.json (hash ✓), README caption 7.7 %.
2. I1 figure: Sobel continuous plotted at p 2.77 (pair-run fit). Committed primary p 2.938 (bundle weight), report-assets DECISIONS 7c4eb85. Footnoted on the figure.
3. Cue fusion q02 − configuration 3, train lower bound: printed −5.01 in 471aaf2. The report-assets README (12177cd) records that the stored value is −5.06 ("the known 471aaf2 lower bound"). The stored file was not re-read here.
4. Diagnosis scope: "32 of 42" is val without 084. The median 0.730 is over the 36 relaxed pairs of all val (with 084). The 70 % confidence share is a train figure.
5. "d" in the gloss numbers is the long-range pair type under configuration 3, not the soft step arm. The 57 % vs 0 % holds on the 17 glossy images only; non-glossy is 46.5 % vs 1.6 %.
6. "S" in the three-layer claim is the synthetic specular layer's sum, not the summary score.
7. "Lift-only +3.7 to +9.6" matches the soft-link lift-only arms against their own base. The hard-link lift-only variants are +2.04 to +4.95 against frozen.
8. Texture continuity: the presentation gives AUC 0.60. Committed is the range 0.56–0.60.

## Names introduced beyond the arm legend

**A, B, U, V**

- "discrete candidate + ceiling contour" (f_cand_ceiling; the METRICS addendum's own name).
- "soft step + confidence, mixed loss" (d + mix); "soft step + confidence, candidate regions" (the region candidate).
- "region variant <folder name>"; "region variant V2, one ISD per image, candidate regions, δχ 0.10 / 0.15";
  "hard linking with lift-only merge guard, δ 0.1 / 0.2"; "size-capped hard linking".
- "soft link, symmetric, λ 1e-3"; "soft link, lift-only, gauge pin (retired)"; "soft link, lift-only (floor + ceiling), λ …"; "lit penalty, margin …, weight …".
- "soft step + confidence + α-gated ceiling contour" (d_ceil_a470); "soft step + confidence + contour continuity (L 20)" (d_cont_L20); "level control of …" (d_lvl_g, d_lvl_h); "soft step + confidence + local contour ratio test (t 0.8)" (d_ratio_lo08).
- "discrete + confidence + ceiling contour" / "discrete + confidence + level control" as long forms of "+ ceiling contour" / "+ level control".
- Sobel soft step names written "k 8" / "k 16" (the brief's pattern "k YY").

**C–H**

- "discrete candidate + ceiling contour" (pipeline arm f, run ceiling_contour_weight; distinct from the list's
  "+ ceiling contour" = c_ceil).
- "candidate regions" (r_cand), "candidate regions + linking" (r_candlink), "frozen regions" (r_frozen).
- Region variants: "V1 link, candidate, δχ 0.10, A_min 200" (v1_cand_c0.10_a200); "V1 link, candidate, δχ 0.08, A_min 50"
  (v1_cand_c0.08_a50); "V2 link, candidate / frozen, δχ 0.10" (v2_cand_… / v2_frozen_c0.10_a200_g0.7); "V2 link (one ISD
  per image), candidate, δχ 0.10 / 0.15" (v2b_cand_c0.10 / c0.15_a200_g0.7); "V3 tier-2 link, frozen, δχ 0.06"
  (v3_frozen_tier2_c0.06_a200); "split link, candidate / frozen, far 0.15 / 0.20" (split_*_far*); "V4 link, frozen"
  (v4_frozen); "… lift-only δ 0.1 / 0.2" (…_lift0.1 / 0.2).
- "soft link symmetric, V2 frozen links, λ 1e-3" (sl_v2f_sym_l1e-3); "soft link symmetric, V2 one-ISD links on candidate
  regions, λ 1e-3" (sl_v2b_sym_l1e-3); "soft link lift-only (floor + ceiling), <links>, λ x" (sl_<set>_liftfc_l<x>, lf_*).
- "never brighter than lit, margin m, λ x" (lit_p95_m<m>_l<x>).
- "mixed loss" written "mixed" in the loss column; "first-derivative" = first-derivative loss.
- "configuration 3 (20k snapshot)" for a_cfg3.snapshot20k.

**I, J, K, R, S, T**

- "pooled, the 42" / "pooled, the 38": the 42 / 38 images within the pooled 79 (41 and 38 images).
- "configuration 3 (40k)": configuration 3's 40k e2e solves used by the reflection session (vs the 20k solves used by the pipeline study).
- "information only (40k continuation)": configuration 3 with its 6 val solves above G continued to 40k (bd56149).
- "option A" / "option B": the three-layer prototype's round-1 options (mask out / × 10 smoothness on unrelaxed links in M).
- "weak band": soft step + confidence relaxation in [0.5, 0.8) on relaxed eligible shadow pairs.

**L–Q**

- "ceiling contour (voting, setting C)": the ceiling-contour branch's voted contour mask C_w40_g0_v0.3_L10.
- "α-gated ceiling contour on soft step + confidence" (d_ceil_a470, arm g); "contour continuity, L 20 on soft step +
  confidence" (d_cont_L20, arm h); "level control, α-gated ceiling contour" (d_lvl_g); "level control, contour
  continuity" (d_lvl_h); "local contour ratio test, t 0.8" (d_ratio_lo08).
- "ceiling contour + groove fix" (c_ceil2); "illumination floor" (c_floor); "texture continuity" (c_tex); "SAM 2.1
  contour rule" (c_sam); "SAM 2.1 per-point rule" (c_samp); "thin bright band" (thinband W16 L20).
- "L step below P25, pair level" (iteration screen 2b) and "L-step flag, pixel level" (lstep_p25).
- "ADE20K-only refit" (cfuse_sem); "combined refit" for the screen-level model (cfuse_comb) beside "combined refit
  q02 / q05" for the arms.
- "Sobel continuous, 4 px material tolerance" as given; "Sobel soft step r0 0.X, k YY" as given.

**Figures, cross-check**

- "soft step" / "discrete" in the cross-check claim column: short for soft step + confidence / discrete + confidence (the claim wording only).
- "line" (084): the upper rail line pair group; "blue wall": lower rail band + wall cast shadow (as in the isd084 README).
- "synthetic specular layer": S of the three-layer model I = R·L + S.

## A. Arm legend
Internal id -> plain name -> one-line definition -> where defined. Internal ids appear only in this legend.

**On ".cap40k":** a bundle id with the suffix `.cap40k` (e.g. runs/<bundle id>.cap40k, arms/<arm>.cap40k) is the same
arm's solve continued from 20,000 to 40,000 iterations when the 20k solve stopped above G. It is a continuation, not a
separate arm (DEC@ps, e.g. e_conf/e_cand entry: "A solve stopping above G = 0.03747 is continued to 40,000 into
runs/<bundle id>.cap40k, keeping the 20k solution."). Scored "with the 40k solution where one exists, as every arm"
(DEC@ps, 281aa4d entry).

**Bundle-id grammar:** `<weight arm>.g_<geometry>.r_<regions>[.l_<loss term>]` (MET@ps "Pipeline study, Stage 0" §6;
MET@tr "Pipeline study, GPU side" §4 amendment 2: "Variants other than first get `<bundle id>.l_<variant>`").

### A1. Smoothness-weight arms (Stage 1; all with configuration 3's shaping w = clip(0.05 + 0.95·(1 − clip(R,0,1)), 0.05, 1))

| internal id | plain name | definition (one line) | where defined |
|---|---|---|---|
| a_cfg3 (bundle a_cfg3.g_none.r_frozen; reference solves a_cfg3.snapshot20k on train, cfg3.batch20k on val) | configuration 3 | The default: frozen raw step − material (2 px, add-on rules) and the frozen band; R = policy.evaluate's R_i on the canonical configuration-3 bundle | MET@ps "Pipeline study, Stage 0" §1–§2; registered at ad1b70e (pipeline-study, 2026-12-12 19:08). Reference solves: DEC@ps 7c7e506 (snapshot20k), 196a811 table (batch20k) |
| b_disc_cand | discrete candidate | R = illum_relaxation_edt(F_cand, 2, 1), F_cand = thin_veto veto_w8_stageA illum (tolerance 4 px, normaliser cap at image median, stage-A dark-thin-band veto w 8) | MET@ps Stage 0 §2; ad1b70e, 2026-12-12 |
| c_disc_conf | discrete + confidence | R = k(dist_to(raw step)) × (1 − c_spread); c_spread = confidence_sub map (cap + veto, D0 4, s 1, coarse, σd 3) | MET@ps Stage 0 §2; ad1b70e, 2026-12-12 |
| d_soft_conf | soft step + confidence | R = s_soft(w 0.10) × (1 − c_spread) (cap + veto, D0 3, s 1, coarse, σd 3) | MET@ps Stage 0 §2; ad1b70e, 2026-12-12 |
| e_sobel_cont | Sobel continuous | R = m · cos⁴⁶⁰θ · (1 − exp(−d²/18)), Sobel k 9, magnitude gate σ 0.10, candidate m1 as soft mask σd 3; no cap before shaping | MET@ps Stage 0 §2; ad1b70e, 2026-12-12 |
| f_cand_ceiling (bundle id ceiling_contour_weight) | discrete candidate + ceiling contour | m1' = candidate m1 ∪ voted ceiling mask C (C_w40_g0_v0.3_L10); illum = raw & ~(dist_to(m1') ≤ 4); R = frozen band (r0 2, σ 1) on illum | MET@ps "Addendum: a sixth weight arm, f_cand_ceiling"; DEC@ps entry 6ade659 (2026-12-12 19:51), added after Stage 1's registration (correction entry: Stage 1 solving had begun, no result evaluated) |

### A2. Loss-term variants (Stage 2 onward; act on log L = a·n + b·g jointly over channels)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| (none; "first") | first-derivative loss | Configuration 3's term: Charbonnier ρ_ε (ε 1e-3) on 4-neighbour link differences of log L, link weight min(w_p, w_q), normalised by Σw | MET@tr "Pipeline study, GPU side" §1, §5; registered 7a18925 (training, 2026-12-12 18:48) |
| l_hessian | Hessian loss | Site value Σ_ch (L_xx² + 2·L_xy² + L_yy²) at interior pixels; site weight = min w over the 6-pixel stencil; Σ ω_p ρ_ε(k·D²_p log L) / Σ ω_p, k per image | MET@tr §5; 7a18925, 2026-12-12 |
| l_laplacian | Laplacian loss | L_xx + L_yy (5-point) joint over channels, same weighting and k; "reported but never carried" | MET@tr §5; carry exclusion DEC@ps 517cd6f (2026-12-12 23:18) |
| l_mix | mixed loss | γ·first + β·hessian, (γ, β) = (0.5, 0.5), hessian part with the same k; solved to gap ≤ G then continued to 2× (cap 200,000) | MET@tr §5; solver DEC@tr amendment 6, 2681644 (training, 2026-12-12 23:18) |

"d + mix" = soft step + confidence with the mixed loss (bundle d_soft_conf.g_none.r_frozen.l_mix).

### A3. Geometry variants (Stage 3; combined with the smoothness weight by min)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| g_none | no geometry | geometry weight 1 everywhere (configuration 3's setting) | MET@ps Stage 0 §4; ad1b70e, 2026-12-12 |
| g_depth | depth | upsample(depth_w_net) | same |
| g_depthfold | depth + folds | upsample(min(depth_w_net, fold_w_net)) | same |
| g_full | full geometry | stored full-resolution geom_v1_1 combined w (min of depth, fold, Laplacian; w_min 0.05) | same |

### A4. Region and linking variants (Stage 4 onward; on soft step + confidence, first-derivative loss, no geometry unless stated)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| r_frozen | frozen regions | configuration 3's group_ids and region slot unchanged | MET@ps Stage 0 §5; ad1b70e |
| r_cand (bundle d_soft_conf.g_none.r_cand = "the region candidate") | candidate regions | α rule plus depth bounds: region_sweep/phi1.5 if α_map < 4.7°, else phi3.43 (combined_region, branch A) | MET@ps Stage 0 §5; ad1b70e |
| r_candlink | candidate regions + linking | candidate regions + tier-2 linking winner (branch A: δχ 0.06, δt none, average, A_min 200) | MET@ps Stage 0 §5; ad1b70e |
| r_v1_cand_c0.10_a200, r_v1_cand_c0.08_a50, r_v2_cand_c0.10_a200_g0.7, r_v2_frozen_c0.10_a200_g0.7, r_v3_frozen_tier2_c0.06_a200, r_split_cand_far0.15, r_split_cand_far0.20, r_split_frozen_far0.15, r_split_frozen_far0.20, r_v4_frozen | region variant <folder name> (ten group-map variants; parameters as in the folder names) | the reflection session's group maps replacing group_ids on the frozen or candidate region slot | DEC@ps entry 33b5d49 (pipeline-study, 2026-12-13 11:58); maps from reflection-sizing 880d22c (not read here) |
| r_v2b_cand_c0.10_a200_g0.7, r_v2b_cand_c0.15_a200_g0.7 | region variant V2, one ISD per image, candidate regions, δχ 0.10 / 0.15 | late group-map variants (reflection-sizing ae61284, tools/chroma_v2b.py) | DEC@ps entry 8526258 (2026-12-13 12:22) |
| r_v2_frozen_c0.10_a200_g0.7_lift0.1 / _lift0.2, r_v2b_cand_c0.10_a200_g0.7_lift0.1 / _lift0.2 | hard linking with lift-only merge guard, δ 0.1 / 0.2 | hard-link group maps with a lift-only merge guard (reflection-sizing 80a3e6b) | DEC@ps entry b921992 (2026-12-13 14:44); built b4beb2d |
| (size-capped hard-link variants, four) | size-capped hard linking | built (3dc7ee9), cancelled before any solve (b921992); never solved or scored | DEC@ps 3dc7ee9, b921992 |
| sl_v2f_sym_l1e-3, sl_v2b_sym_l1e-3 | soft link, symmetric, λ 1e-3 (on frozen / candidate regions) | λ_link · Σ over linked anchor pairs of a joint 3-channel Charbonnier (ε 1e-3), w_gh = 1/max(deg_g, deg_h) | DEC@ps entry 4fe9431 (2026-12-13 19:04), pinned from soft-link 14781eb; under 86bb008 / 00f2a1b |
| sl_v2f_* / sl_v2b_* lift-only with gauge pin + floor (six: λ 3e-4, 1e-3, 1e-2) | soft link, lift-only, gauge pin (retired) | one-sided hinge toward partner's base anchor minus m 0.1, w_g = 1/deg_g, gauge pin, anchor floor; excluded, unconverged, never scored | DEC@ps 4fe9431 |
| sl_v2f_liftfc_l3e-4 / l1e-3 / l1e-2, sl_v2b_liftfc_l3e-4 / l1e-3 / l1e-2 | soft link, lift-only (floor + ceiling), λ 3e-4 / 1e-3 / 1e-2 | as the lift-only term with the gauge pin replaced by an anchor ceiling | DEC@ps entry 281aa4d (2026-12-14 08:36), from soft-link a28b0fe |
| lit_p95_m{0.1, 0.2}_l{0.3, 1, 3} (six) | lit penalty, margin 0.1 / 0.2, weight 0.3 / 1 / 3 | λ_lit · (1/N) Σ_p Σ_c ρ⁺(log L_c − (ℓ_lit,c + m)), gauge pin; ℓ_lit = per-image, per-channel 95th percentile of first-pass log L; on frozen regions | DEC@ps 4fe9431 (amends b921992 / 150a65a) |

### A5. Exploratory weight cues and controls on soft step + confidence (train only)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| d_ceil_a470 ("arm g") | soft step + confidence + α-gated ceiling contour | R = R_d on images with α_map > 4.70°; else R = 0 where R_b − R_f > 1e-6, else R_d | MET@ps "Contour on d, round 2 … Hand-off" (contour-on-d c49a563, merged 30ed4ed); registered DEC@ps 4744a0e (2026-12-13 15:29) |
| d_cont_L20 ("arm h") | soft step + confidence + contour continuity (L 20) | un-relax nodes of contour components with < 20 centres (5 px, exact distances) and relaxed points with no node within 5 px | same |
| d_lvl_g | level control of the α-gated ceiling contour | w = w_d^p, p = 0.7707843687845775, on images with α_map ≤ 4.70° | MET@ps "Contour on d, round 3 … Hand-off" (contour-on-d 617db66); registered DEC@ps 902d667 (2026-12-13 16:11) |
| d_lvl_h | level control of contour continuity | w = w_d^p, p = 0.6840504538480918, every image | same |
| d_ratio_lo08 | soft step + confidence + local contour ratio test (t 0.8) | each crossing with δ > 0.8 un-relaxes its curve's nodes within 15 px | same |

### A6. Exploratory arms on discrete + confidence (pooled rule arms unless stated)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| c_ceil | discrete + confidence + ceiling contour ("+ ceiling contour") | R = 0 where R_b − R_f > 1e-6, else R_c, every image | MET@ps "Contour on d, round 4 … Hand-off: c_ceil and c_lvl"; registered DEC@ps 23ca857 (2026-12-13 20:17), standing plan 490393b |
| c_lvl | discrete + confidence + level control ("+ level control") | w = w_c^p, p = 0.6521999335231207, every image | same section; registered DEC@ps 95fef91 (2026-12-13 20:25) |
| c_fuse_q02 / q05 / q10 | cue fusion q02 / q05 / q10 | GBT on 13 label-free cues at c-relaxed k = 7 centres; un-relax centres with P(material) ≥ t_q (q02 0.8259, q05 0.6454, q10 0.4792), R_c = 0 within 5 px; train images use fold models, val/test the all-60 refit | MET@ps "Contour on d, round 9 … Hand-off"; registered DEC@ps d33241c (2026-12-14 10:12) |
| c_fcomb_q02 / q05 | combined refit q02 / q05 | as cue fusion with the GBT refit on the 13 cues + 31 inputs (Mask2Former/OneFormer ADE20K, Mask2Former Vistas, DINOv3 ViT-H+ distance); thresholds q02 0.7983123929354636, q05 0.6506881702334761 | DEC@ps entry 74239df (2026-12-14 23:31); arm list bf091e9 (21:43); screen training bf6cca1 |
| c_ceil2, c_floor_* | (not run) | c_ceil2 built then cancelled by the owner before any solve (281aa4d); c_floor not built (5609a23) | DEC@ps 281aa4d, 5609a23 |
| d_nocone | (not run) | dropped, not pinned, not built | DEC@ps 9770ee4 |

### A7. Exploratory arms on Sobel continuous (outside the registered rule) and the four soft-step arms of the deviation

| internal id | plain name | definition | where defined |
|---|---|---|---|
| e_conf | Sobel continuous × (1 − confidence) | R = R_e · (1 − c_spread), arm d's confidence (D0 3) | DEC@ps entry 00a702c (2026-12-14 19:00) |
| e_cand | Sobel continuous, 4 px material tolerance | R = R_e,base · (1 − exp(−max(d − 4, 0)²/18)) | DEC@ps 00a702c |
| e_step_r03_k08 | Sobel soft step r0 0.3, k 8 | R = clip(0.95 · σ(k(r − r0)) / σ(k(0.95 − r0)), 0, 0.95), r = e's registered R; 12 screening images | DEC@ps entry 888b9a8 (2026-12-15 01:07) |
| e_step_r03_k16 | Sobel soft step r0 0.3, k 16 | same, r0 0.3, k 16 | same |
| e_step_r05_k08 | Sobel soft step r0 0.5, k 8 | same, r0 0.5, k 8; extended to the 80 by the deviation (one of the four 08:08 arms) | 888b9a8; extension DEC@ps 9a6d23a (2026-12-15 08:20), ee71882 |
| e_step_r05_k16 | Sobel soft step r0 0.5, k 16 | same, r0 0.5, k 16 | 888b9a8 |
| c_fuse_q02_step | cue fusion q02 + soft step | the r0 0.5, k 8 step applied to cue fusion q02's final R | DEC@ps 9a6d23a; builder c85e707 (2026-12-15 08:22) |
| c_fcomb_q02_step | combined refit q02 + soft step | same step on combined refit q02's R | same |
| c_fcomb_q05_step | combined refit q05 + soft step | same step on combined refit q05's R | same |

The four soft-step arms added at 08:08 on 2026-12-15 (deviation 9a6d23a) are e_step_r05_k08 (on the 80),
c_fuse_q02_step, c_fcomb_q02_step and c_fcomb_q05_step.

Sources:
- edge_pipeline/docs/METRICS.md @ d05f4ac, 2026-12-14 ("Pipeline study, Stage 0" §1–§6 and addenda; contour rounds 2, 3, 4, 9 hand-offs)
- edge_pipeline/docs/METRICS.md @ 35c2973, 2026-12-12 ("Pipeline study, GPU side" §1, §4, §5)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries ad1b70e, 6ade659, 33b5d49, 8526258, b921992, 4fe9431, 281aa4d, 4744a0e, 902d667, 23ca857, 95fef91, d33241c, 74239df, bf091e9, 00a702c, 888b9a8, 9a6d23a, c85e707, ee71882)
- illumination_edge/DECISIONS.md @ 35c2973 (amendment 6, 2681644, Stage 2 solver)
Notes:
- Commit hashes in "where defined" were matched from `git log --first-parent` subjects on pipeline-study and from the
  hashes the entries cite for each other. The -S search confirmed ad1b70e, 7ba22fc, 8bb7cd7, 196a811, 5d29938,
  517cd6f, 5b42734, e3ff0f4, 11b2899, bf091e9 and 81660a2.
- The pipeline_study/arms/*.json files (outside git) were not opened. Their SHA-256 prefixes are in the DECISIONS
  entries cited above.
- The ten region variants are defined by the reflection session (reflection-sizing 880d22c), which this section did
  not read. Their plain names just repeat the folder parameters.

## B. Registered settings (verbatim)
Each setting: quote, source (file @ pin, date of last change), registering commit.

| setting | verbatim text | source (registered at) |
|---|---|---|
| τ* | "**τ* = 0.30 was fixed from the noise floor alone.** Only the trivial row (log R = ℓI) was graded. No method has been scored at τ* or at any τ other than 0.10." … "**τ85 = 0.25, τ* = 0.30 (the 90% rule), τ95 = 0.40.**" | DEC@ps "2026-11-29: Phase 7l Part A: τ* = 0.30, fixed from the noise floor alone"; registered 2c26705 (2026-11-29 19:00) |
| τ* in the study | "Reported at τ* = 0.30 (the noise-floor threshold, DECISIONS 2026-11-29) and at τ 0.10." | MET@ps Stage 0 §8; ad1b70e (2026-12-12) |
| w floor | "T_illum = policy.transfer(R, γ 1, w_min 0.05) = 1 − 0.95·R on R clipped to [0, 1], that is 0.05 + 0.95·(1 − R)" … "**w = clip(min(T_illum, T_geom), 0.05, 1).**" … "the floor 0.05 is both w_min and the clip." | MET@ps Stage 0 §1; ad1b70e |
| link-weight rule | "The smoothness term is the Charbonnier ρ_ε on the 4-neighbour link differences of log L, jointly over the three channels, ε 1e-3, link weight w_ℓ = min(w_p, w_q), normalised by Σ w_ℓ; w = clip(1 − 0.95·R_i, 0.05, 1) (floor 0.05), geometry_term false." | MET@tr "Pipeline study, GPU side" §1; 7a18925 (training, 2026-12-12). Code: training/training/loss.py @ d05f4ac (last change fc183c0, 2026-11-28) line 6: "4-neighbour differences (links inside the image only); each link weighted by min(w_p, w_q); S = Σ w_link ρ / Σ w_link," |
| material-term form | "**Amended loss (rulings 2–3)**, in the original units: P(a, c) = S(a) + λ_m·M(a, c) + δ·Q(a) + η·mean(a²). M(a, c) = Σ_r Σ_{p eligible in r} Σ_ch ρ_q(ℓI − a·n − c_r)_p,ch / N_anchored, with ρ_q the exact pinball." Model: "rerun with a·n + grey (training/pd_param.ParamProblem kind an_bg; pd_fast.solve) … Predictions ℓI − (a·n + b·g), g = (1, 1, 1)/√3." As run: "Material term λ_m 1, q 0.95 pinball against per-region levels on the S2 group ids; δ 1e-4, η 1e-6." | MET@ps "Phase 7c" (registered 2026-11-27) and "Phase 7l" Part C; MET@tr GPU side §1 |
| anchor quantile | "q 0.95" (as above). Phase 7b definition of the order statistic: "a_r,c is the stop-gradient inverted-CDF q-quantile over region r's eligible pixels: the ⌈q·N⌉-th smallest value (1-based; index ⌈q·N⌉ − 1, floored at 0)" | MET@ps Phase 7b / 7c; code training/tools/phase7l_runs.py @ d05f4ac (b4ba081, 2026-11-29) line 27: `Q, S, DELTA, ETA, CAP = 0.95, 0.25, 1e-4, 1e-6, 40000` |
| anchor update schedule | "**Solver** (`training/training/pd_solver.py`): Condat–Vũ on N_anchored·P, jointly over (a, c̃)." … "Warm start: a = 0; c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; y = 0." The study's solve: "s 0.25, gap tolerance 1e-3 (pd_solver.TOL), cap 40,000, no block alternation (Phase 7e variant (i))." So the levels c are primal variables updated every iteration; no separate offset step. | MET@ps Phase 7c; Phase 7l Part C. Code: training/tools/e2e_solve.py @ d05f4ac (e77396e, 2026-12-01) line 56: `r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=cap, alt_every=None, snap=None)` (alt_every=None = no alternation) |
| λ_m | "It solves as tools/phase7l_runs.py does: an_bg, λ_m 1, q 0.95, δ 1e-4, η 1e-6, s 0.25, pd_solver.TOL 1e-3, cap 40,000, no alternation." How chosen: "Chosen: illum_only λ_m 1 (train Split at τ* 0.397)." | MET@ps "Phase 7m, Part M" item 1.8; DEC@ps Phase 7l results (72707e9, 2026-11-30). Code e2e_solve.py line 32: `LAM = 1.0` |
| Charbonnier ε | "ε 1e-3" (link-weight row above); "S is the unchanged smoothness (bundle w, min-of-pair links, Charbonnier ε 1e-3, normalised by Σw)." | MET@tr §1; MET@ps Phase 7f. Code training/training/loss.py line 25: `EPS = 1e-3` |
| neighbourhood | "4-neighbour link differences of log L" (smoothness links; see the link-weight row) | MET@tr §1. Code loss.py lines 40–41: `wx = torch.minimum(w[..., :, 1:], w[..., :, :-1])`, `wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])` |
| solver: Condat–Vũ step sizes | "Iteration: x⁺ = x − τ(∇f(x) + Kᵀy); y⁺ = prox_{σh*}(y + σK(2x⁺ − x)); with 1/τ − σ‖K‖² ≥ L_f/2, ‖K‖² ≤ 10. Step settings: σ = s/√10, τ = 0.99 / (L_f/2 + 10σ), for s ∈ {1, 0.25} (setting 1, setting 2)." Study: "s 0.25". | MET@ps Phase 7c (2026-11-27). Code training/training/pd_fast.py @ d05f4ac (06e0dfc, 2026-11-28) lines 214–215: `sigma = s / math.sqrt(Pf.normK2)`, `tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)`; pd_param.py line 81: `self.normK2 = max(NORM_K2, 8 * b2 + 2 * b2 + (b2 if self.mu else 0.0))`, NORM_K2 = 10.0 (pd_solver.py line 34). See note on ‖K‖² |
| solver: initialisation | "Warm start: a = 0; c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; y = 0." Stage 2: "the baseline solver with a cold start, exactly as in Stage 1. That means pd_terms.solve_conv mode "bound": the registered ‖K‖² bound, s 0.25, x = 0 and warm_c, duals 0." | MET@ps Phase 7c; DEC@tr amendment 6 (2681644, 2026-12-12 23:18). Code pd_fast.py: `x = torch.zeros(...)`, `ct = Pg.warm_c()`, duals zeros |
| solver: iteration cap | "**1. Frozen cap: 20,000.** … 20,000 is the smallest candidate whose median relative duality gap is under 1% (0.0071; it is 0.067 at 10,000)" … "(phase7l_runs; the gap stop 1e-3, checked every 1,000)". Continuation: "**Stability rule:** any first-derivative val solve that stops above G (0.03747) is continued to 40,000, keeping the 20k solution." Second-derivative terms: "until gap ≤ G … The same run then continues to 2·it_G, capped at 200,000." | MET@ps "Part M rulings" (2026-12-01); DEC@ps Stage 6 hand-off dc1959b (2026-12-13 13:35); DEC@tr 2681644. Code e2e_solve.py line 33: `FROZEN_CAP = 20000`; pd_solver.py line 38: `TOL = 1e-3` |
| convergence bar G | "**G = 0.0374725623221707**, from configuration 3 on baskar_akilan_051 (20,000 iterations)." How set: "**G:** the largest relative gap at stop among the 72 Stage 1 screen12 solves." … "**Flagged:** G is set by one image." CPU-side: "**G** = the largest gap at stop among the 72 Stage 1 solves (6 arms × screen12), as the GPU session registers it. My own read of the 72 solve records gives max gap_rel 0.0375 (a_cfg3 on baskar_akilan_051; 2 of 72 converged)." | DEC@tr amendment 5, 8b8bf15 (training, 2026-12-12 22:30); DEC@ps 5d29938 (2026-12-12 22:29). Registered after the Stage 1 solves (it is read from their gaps), before any Stage 2 solve |
| 2× check and tolerance | "**Rank on the 2× solutions,** and only term × weight combinations whose S moves by ≤ 0.5 points between the two solutions. That is \|S(2×) − S(at G)\| over the 12 screening images, S = 100 × Split at τ*." On 60: "mix: \|S(2×) − S(G)\| over the 60 ≤ 0.5; d first-derivative: \|S(with the 40k solution on the continued image) − S(20k)\| over the 60 ≤ 0.5." | DEC@ps 517cd6f (2026-12-12 23:18); MET@ps "Addendum: Stage 3 … loss-term re-rank on 60", 5b42734 (2026-12-13 08:32) |
| bootstrap | "**Uncertainty:** 95% image-bootstrap CIs (2000 resamples, numpy default_rng(0); ratios of per-image sums). Paired differences use the same resampled images for both arms and require identical eligible pairs." | MET@ps Stage 0 §8; ad1b70e. Code training/tools/pipeline_eval.py @ d05f4ac (6bfc8d8, 2026-12-15): `B, SEED = 2000, 0`; `idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))`; CI `np.percentile(x, [2.5, 97.5])` (percentile CI; method is code only, not in METRICS/DECISIONS) |
| guard rule | "**Tolerance rule (one rule for every guarded metric):** A guarded metric may worsen against its reference by up to 0.5 points. The arm is **blocked** only if the lower bound of the paired 95% CI of the worsening (arm − reference; higher is worse for every guarded metric) exceeds 0.5 points." … "**Confirmed by the owner (ruling, 2026-12-12, after the Stage 1 re-rank), for the rest of the study:** points = 100 × log units, the same scale as S. 0.5 points on a continuous error = 0.005 log units." Guarded set: "The continuous errors: mean E of i (‖ΔℓR‖), m (‖ΔℓL‖), s_random and d_R, and the mean leaked fraction E / ‖ΔℓI‖ of i and m, all at τ 0.10 eligibility." Stages 1–3: "guarded against configuration 3 under the tolerance rule: leak error and the continuous errors". Stage 4: "**a region arm qualifies** if its long-range error improves against the Stage 4 reference (paired CI entirely below 0) and it passes the tolerance rule on split error (and on the continuous errors)" | MET@ps addenda 8bb7cd7 (2026-12-12 20:06) and 7ba22fc (20:15); ruling DEC@ps (2026-12-12). Code pipeline_eval.py: `GUARD = ("meanE_i", "meanE_m", "meanE_s_random", "meanE_d_R", "leakfrac_i", "leakfrac_m")`, `MARGIN, MARGINS_INFO = 0.5, (0.25, 1.0)` |
| pooled selection rule | "**Eligible:** among arms with complete solves on the 79, the one with the lowest pooled S that passes the guards and the tolerance rule against configuration 3 on the pooled data. **If none beats configuration 3 by point estimate:** the final candidate is c, as the least-risk arm, for information." … "**Scoring:** pooled as pipeline_eval: failures summed over the 79 images / eligible pairs. S = 100 × (ER_i + ER_m) / 2. CI: paired image bootstrap over the 79 (2000, rng 0). Each arm's stage kind sets its guards and tolerance rule: the weights kind for weight and loss arms; the regions kind for the region candidate, where long-range must improve because regions differ, as registered." Restated unchanged at the deviation: "**The rule:** the lowest pooled S over the 79 (60 train + 19 val without taiwei_cui_084), among arms passing every guard and the tolerance rule (margin 0.5) against configuration 3. Weights kind; the regions kind for the region candidate, which must also improve long-range. Fallback c." | DEC@ps 196a811 (2026-12-13 16:23); amended for timing / arm list e3ff0f4, e1748bd (2026-12-14 17:09/17:11), bf091e9, 11b2899 (21:43/21:46); restated 9a6d23a (2026-12-15 08:20) |
| test protocol | "**Images:** the 20 test images of split100.json, no exclusions. **Arms:** configuration 3, the final candidate, d, c, d + mix and the region candidate. Each is solved under Stage 6's solver settings: Stage 1 solver, 20k cap, continued to 40k above G, d + mix as its .l_mix run. **Primary:** final candidate against configuration 3. Confirmed if ΔS < 0 with the paired 95% CI excluding 0. **Secondary, Holm-corrected (family-wise 0.05; four hypotheses):** d against c (S); d + mix against d (S); region candidate against frozen regions (that is, d): long-range error, and S. Each p is two-sided from the paired image bootstrap (2000, rng 0): 2 × min(share ≤ 0, share ≥ 0), floored at 1/2000. **Guards:** as in the stages (pipeline_eval stage kinds, tolerance rule against configuration 3). **Power note (owner):** 20 images give CIs of about ±2 points." Deviation restatement: "**The test protocol (196a811 as amended):** one look; the 20 test images, no exclusions. Primary: final candidate against configuration 3, confirmed if ΔS < 0 with the CI excluding 0. Secondary under Holm: d against c (S); d + mix against d (S); region candidate against d (long-range error, and S)." | DEC@ps 196a811 (2026-12-13 16:23); hold superseded 11b2899 (2026-12-14 21:46); restated 9a6d23a (2026-12-15 08:20). Script training/tools/test_look.py @ d05f4ac (81660a2, 2026-12-14): "H1 d − c (S); H2 d + mix − d (S); H3 region candidate − d, long-range error; H4 region candidate − d (S)" |

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (τ* entry; 5d29938; 517cd6f; dc1959b; 196a811; e3ff0f4/e1748bd; 11b2899; 9a6d23a; Phase 7l results)
- illumination_edge/DECISIONS.md @ 35c2973, 2026-12-14 (amendment 5, 8b8bf15; amendment 6, 2681644)
- edge_pipeline/docs/METRICS.md @ d05f4ac, 2026-12-14 (Phase 7b, 7c, 7l Part C, Part M, Part M rulings, Stage 0 §1/§8, addenda 8bb7cd7, 7ba22fc, 5b42734)
- edge_pipeline/docs/METRICS.md @ 35c2973, 2026-12-12 ("Pipeline study, GPU side" §1, §5)
- training/tools/e2e_solve.py, phase7l_runs.py, pipeline_eval.py, test_look.py; training/training/pd_fast.py, pd_param.py, pd_solver.py, loss.py @ d05f4ac (dates in the table)
Notes:
- Code only, not in METRICS/DECISIONS: the percentile CI method (np.percentile 2.5/97.5); NORM_K2 = 10.0 as a floor
  on ‖K‖² for an_bg (`max(NORM_K2, 10·b2 [+ b2])`). METRICS Phase 7c states σ = s/√10, τ = 0.99/(L_f/2 + 10σ). The
  code uses normK2 in place of 10. The two agree when the basis norm b2 ≤ 1; b2 was not checked here (uncertainty).
- Superseded registered values, quoted so they are not mistaken for the study's: Phase 7c's stop "G / P ≤ 1e-4
  (tentative), or at 20,000 iterations (tentative)" became the gap tolerance 1e-3 and cap 40,000 (Phase 7d/7l). Part M
  ruling 1 then set the cap to 20,000.
- The Stage 1 → 2 hand-off first used a gap ≤ 1e-3 bar (7c7e506). 5d29938 / 8b8bf15 replaced it with G because "the
  first-derivative term never reached the 1e-3 bar".

## C. Data

Image counts per split and group; pair counts by type per split and group, test included (counts only).

### C1. Images (split100.json at tag annotations-v1.1)

| scope | images | of which glossy |
|---|---|---|
| train | 60 | 13 |
| val | 20 | 4 |
| val without taiwei_cui_084 (decision scope) | 19 | 4 |
| test | 20 | 4 |
| pooled train + val without 084 | 79 | 17 |
| the 42 (Yueren's train/val images; annotator group A) | 42 (train 32, val 10) | 17 (train 13, val 4) |
| the 38 (teammate's train/val images; annotator group B) | 38 (train 28, val 10) | 0 |
| test, annotator group A | 4 | 4 |
| test, annotator group B | 16 | 0 |

Strata as recorded in split100.json: glossy/A/no-test 12 (9/3/0), glossy/A/test-allowed 9 (4/1/4), non-glossy/A/no-test
25 (19/6/0), non-glossy/B/test-allowed 54 (28/10/16) (train/val/test). Seed 20261118; assigned 2026-11-23T23:29:44Z.

### C2. Annotated pairs by type (annotations-v1.1; derived)

Shadow = type i; material = type m; long-range = d pairs with material "same" and illumination labelled (the grader's
d_R rule). Every i / m / d_R pair is confidence "sure" and not used_in_loss, so one column per type.

| scope | images | shadow (i) | material (m) | long-range (d_R) |
|---|---|---|---|---|
| train | 60 | 2,275 | 1,980 | 683 |
| val | 20 | 564 | 627 | 224 |
| val without 084 | 19 | 467 | 527 | 209 |
| test (counts only) | 20 | 787 | 656 | 213 |
| pooled train + val without 084 | 79 | 2,742 | 2,507 | 892 |
| train, the 42 | 32 | 1,511 | 1,534 | 438 |
| train, the 38 | 28 | 764 | 446 | 245 |
| val, the 42 | 10 | 389 | 451 | 125 |
| val, the 38 | 10 | 175 | 176 | 99 |
| the 42 (train + val) | 42 | 1,900 | 1,985 | 563 |
| the 38 (train + val) | 38 | 939 | 622 | 344 |
| train, glossy | 13 | 858 | 891 | 185 |
| val, glossy | 4 | 116 | 177 | 41 |
| test, glossy (counts only) | 4 | 412 | 324 | 61 |
| glossy (train + val) | 17 | 974 | 1,068 | 226 |

### C3. Pairs eligible for grading at τ* 0.30 (train / val only; the grader's exclusions applied)

| scope | shadow (i) | material (m) | long-range (d_R) | leak (s_random) |
|---|---|---|---|---|
| train (60) | 2,252 | 1,539 | 681 | 1,078 |
| val (20) | 563 | 528 | 224 | 312 |
| val without 084 (19) | 466 | 442 | 209 | 292 |
| pooled 79 (sum of the two above) | 2,718 | 1,981 | 890 | 1,370 |
| the 42 (train + val) | 1,880 | 1,578 | 561 | 844 |
| the 38 (train + val) | 935 | 489 | 344 | 546 |
| glossy (train + val) | 959 | 831 | 226 | 353 |
| test | not graded (rule: test never scored) | | | |

Total graded pairs on train at τ*: 5,550 (= 2,252 + 1,539 + 681 + 1,078), as the D-drift entry records.

### C4. Annotation-review outcomes recorded (both on pre-v1.1 label snapshots)

| review | items | outcome |
|---|---|---|
| Blind review of m pairs (frozen labels v1 → v2, 2026-11-09) | 100 listed pairs | keep 0.30, fix 0.47, relabel to b 0.01, relabel to i 0.00, delete 0.22; any error 0.70 [0.60, 0.78]; label error (delete or relabel) 0.23 [0.16, 0.32]; with the sky rule (95 pairs) label error 0.19 [0.12, 0.28]; errors similar across detector-call groups (chi-square p 0.63 / 0.78); recommendation: a full blind m review |
| Precision review, dev sub-deck (2026-11-24) | 84 blind items | no label errors (m → i 0/54, i → m 0/30; rule-of-three 95% upper bound ≈ 3.6% pooled; 5.6% / 10% per class) |

Sources:
- metrics/splits/split100.json @ annotations-v1.1 (commit 90e30b7; file last changed df28afb, 2026-11-23), SHA-256
  30730ae0bafc1f00e1d256bafbbbf1f9d0f88fb8ba43515f6bfa295f72f13cfe (image counts, strata, groups).
- metrics/annotations/<stem>.json @ annotations-v1.1 (90e30b7; last changed 9de5584, 2026-11-23; tag message: 100 files,
  10,455 pairs) (pair counts).
- edge_pipeline/tools/phase7l_linking.py @ d05f4ac, 2026-11-29 (d_kind: the d_R rule).
- report_assets/retinex/eval/all80/results.json (SHA-256 924b5b2f26bb matches illumination_edge/DECISIONS.md @ 4b68b92,
  entry "Retinex baseline rows", 7c4eb85) (eligible counts, field `n`, configuration-3 run).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: "Blind review returned; snapshot v2" (bed0b5a, 2026-11-09);
  "Precision review closed (owner)" (b3e6ec6, 2026-11-24); D-drift entry (1cd6e86) for 5,550.
Notes:
- derived: C2 by codebase-report/scripts/report_tables/C_data_counts.py (reads git only; inputs: split100.json SHA-256
  30730ae0…; the 100 annotation files, SHA-256 over their sorted per-file SHA-256 digests
  d1baad5199d51109b135d259e1ab42e83cfe9df3cdb6758e0e49ace98bbc94bd; tag commit 90e30b7dc38a…).
- The group definitions used: the 42 = annotator group A in train/val (9+3+4+1+19+6 = 42), the 38 = group B in
  train/val (28+10), glossy = glossy_pool; these reproduce 42 / 38 / 17 exactly.
- Test: only image and pair counts are given; no eligible counts exist for test.
- The two annotation reviews were on earlier label snapshots (frozen v1/v2 labels; Study 1 dev sub-deck), not on
  annotations-v1.1. No review of the v1.1 labels as a whole was found in DECISIONS.md (pipeline-study, report-assets).

## D. Baselines

All-in-R, all-in-L, the Retinex variants and configuration 3, graded by the pipeline-study evaluation tool.

### D1. Per scope (S [CI] / shadow % / material % / long-range)

| row | train (60) | val without 084 (19) | val (20) | pooled 79 (derived, no CI) |
|---|---|---|---|---|
| configuration 3 | 36.84 [32.56, 40.88] / 18.4 / 55.3 / 26.4 | 34.34 [27.19, 40.24] / 14.2 / 54.5 / 29.2 | 35.27 [28.72, 40.44] / 21.5 / 49.1 / 30.4 | 36.39 / 17.7 / 55.1 / 27.1 |
| all-in-R | 49.98 [49.93, 50.00] / 100.0 / 0.0 / 75.6 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.2 | 49.98 / 100.0 / 0.0 / 76.0 |
| all-in-L | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 / 0.0 / 100.0 / 0.0 |
| classic Retinex, threshold 0.08 (selected on train) | 49.40 [48.37, 50.38] / 97.4 / 1.4 / 72.4 | 50.18 [47.88, 53.09] / 97.4 / 2.9 / 72.7 | 50.17 [48.22, 52.53] / 97.9 / 2.5 / 73.2 | 49.58 / 97.4 / 1.8 / 72.5 |
| colour Retinex, T_Y 0.05 / T_ρ 0.02 (selected on train) | 49.25 [48.56, 49.81] / 98.5 / 0.0 / 74.2 | 50.46 [49.78, 51.52] / 99.8 / 1.1 / 73.7 | 50.38 [49.81, 51.29] / 99.8 / 0.9 / 74.1 | 49.48 / 98.7 / 0.3 / 74.0 |
| classic Retinex, threshold 0.005 (Phase 7 setting) | 49.98 [49.93, 50.00] / 100.0 / 0.0 / 75.6 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.2 | 49.98 / 100.0 / 0.0 / 76.0 |
| colour Retinex, T_Y 0.05 / T_ρ 0.005 (Phase 7 setting) | 49.56 [49.07, 49.93] / 99.1 / 0.0 / 75.3 | 50.34 [50.00, 51.18] / 100.0 / 0.7 / 74.6 | 50.28 [50.00, 51.05] / 100.0 / 0.6 / 75.0 | 49.71 / 99.3 / 0.2 / 75.2 |

### D2. Group breakdowns (S [CI] / shadow % / material % / long-range; train + val images)

| row | the 42 (42) | the 38 (38) | glossy (17) | non-glossy (63) |
|---|---|---|---|---|
| configuration 3 | 35.98 [31.50, 40.32] / 20.7 / 51.3 / 36.2 | 38.58 [34.21, 43.01] / 15.6 / 61.6 / 13.1 | 35.52 [27.56, 42.56] / 22.4 / 48.6 / 45.1 | 37.18 [33.85, 40.49] / 17.2 / 57.1 / 21.5 |
| all-in-R | 49.97 [49.91, 50.00] / 99.9 / 0.0 / 74.2 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 79.1 | 49.95 [49.82, 50.00] / 99.9 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 75.7 |
| all-in-L | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 |
| classic Retinex, 0.08 | 48.91 [47.73, 49.93] / 97.1 / 0.7 / 70.9 | 51.54 [49.61, 54.03] / 98.2 / 4.9 / 75.3 | 47.65 [45.54, 49.25] / 95.3 / 0.0 / 72.6 | 50.72 [49.77, 51.75] / 98.6 / 2.8 / 72.6 |
| colour Retinex, 0.05 / 0.02 | 49.23 [48.48, 49.86] / 98.5 / 0.0 / 72.4 | 50.19 [49.33, 51.21] / 99.4 / 1.0 / 77.0 | 48.59 [47.10, 49.71] / 97.2 / 0.0 / 73.5 | 49.99 [49.61, 50.40] / 99.6 / 0.4 / 74.4 |
| classic Retinex, 0.005 | 49.97 [49.91, 50.00] / 99.9 / 0.0 / 74.2 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 79.1 | 49.95 [49.82, 50.00] / 99.9 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 75.7 |
| colour Retinex, 0.05 / 0.005 | 49.49 [48.91, 49.95] / 99.0 / 0.0 / 73.8 | 50.25 [49.85, 51.03] / 99.9 / 0.6 / 77.6 | 49.06 [48.00, 49.90] / 98.1 / 0.0 / 76.1 | 50.07 [49.88, 50.38] / 99.9 / 0.2 / 75.0 |

### D3. ΔS against configuration 3 (paired; val without 084, then train)

| row | ΔS val without 084 [CI] | ΔS train [CI] | Registration |
|---|---|---|---|
| all-in-R | +15.66 [9.76, 22.81] | +13.14 [9.07, 17.43] | registered: 5507635 (2026-12-12 20:47) + be28ee1 (20:58, adds all-R / all-L); first result 7c4eb85 (2026-12-12 21:38) |
| all-in-L | +15.66 [9.76, 22.81] | +13.16 [9.12, 17.44] | as above |
| classic Retinex, 0.08 | +15.84 [9.85, 22.50] | +12.57 [8.54, 16.88] | as above (selection on train S registered in 5507635) |
| colour Retinex, 0.05 / 0.02 | +16.11 [10.03, 23.35] | +12.41 [8.30, 16.65] | as above |
| classic Retinex, 0.005 | +15.66 [9.76, 22.81] | +13.14 [9.07, 17.43] | as above |
| colour Retinex, 0.05 / 0.005 | +16.00 [9.92, 23.04] | +12.72 [8.62, 17.05] | as above |
| shadow % / material % breakdown of these rows | – | – | post hoc reporting addition: added to the results entry at 6d0eef9 (2026-12-12 22:31), after 7c4eb85; same stored results |

Sources:
- report_assets/retinex/eval/all80/tables.md (SHA-256 20432be5fbef matches illumination_edge/DECISIONS.md @ 4b68b92,
  entry "Retinex baseline rows: rebuilt with saved maps …", commit 7c4eb85, 2026-12-12) (every S, CI, rate, ΔS).
- report_assets/retinex/eval/all80/results.json (SHA-256 924b5b2f26bb, same entry) (pooled-79 inputs).
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15: registration entry "Calibration prep, amendment 1, and the
  Retinex baseline row" (5507635) and results entry (7c4eb85; selection rule and settings).
Notes:
- derived: pooled-79 column by codebase-report/scripts/report_tables/D_pooled79_baselines.py (input results.json
  SHA-256 924b5b2f26bb96acabe10347dd40c60e02aa322e998b46ebb7c813ad0117bc43; train and val-without-084 are disjoint,
  so the pooled ratio of sums is exact; fail counts recovered as integers and checked). Exact counts: configuration 3
  shadow 480/2718, material 1092/1981, long-range 241/890; all-R 2717/2718, 0/1981, 676/890; classic 0.08 2647/2718,
  35/1981, 645/890; colour 0.05/0.02 2683/2718, 5/1981, 659/890; classic 0.005 as all-R; colour 0.05/0.005
  2698/2718, 3/1981, 669/890. S shown at 2 decimals and rates at 1 decimal of a percent (the counts are exact).
- MISSING: CIs for the pooled 79 (needs per-image numerators; rows.json there has no committed hash; nearest file
  checked: report_assets/retinex/eval/all80/rows.json, SHA-256 06c3914be0fa…, not recorded anywhere).
- The full Retinex grid (classic × 7 thresholds, colour × 16 settings) is in the same tables.md; the two loosest
  settings mentioned in the entry: classic 0.16 train S 55.34 (91.8 / 18.8), colour T_Y 0.2 / T_ρ 0.02 train S 51.76
  (90.9 / 12.7); pooled-79 derived: 54.09 and 51.21.
- Configuration 3 here is Part M's 20k batch solve (batch_cfg3), which the entry says equals Stage 1's stored value on
  the 12 (32.75) and is interchangeable with the 20k snapshot used in items E–H (D-drift entry: 0 pairs changed).
- No Retinex row appears in pipeline-study DECISIONS.md @ d05f4ac (checked); the rows are report-assets only.

## E. Ablation 1, weights

Smoothness-weight arms (geometry none, frozen regions, first-derivative loss) against configuration 3.

Screening images (12; screen12): from the 42 — acharya_mrudula_101, acharya_mrudula_113 (glossy), acharya_mrudula_103,
taiwei_cui_075, taiwei_cui_083, taiwei_cui_100 (glossy); from the 38 — adke_neel_028, baskar_akilan_051,
acharya_mrudula_073, amir_adnan_005, amir_adnan_027, amir_adnan_071.

### E1. Stage 1, 12 screening images (train), all arms

| arm | S [CI] | ΔS vs configuration 3 [CI] | Δshadow [CI] | Δmaterial [CI] | leak guard: worsening [CI] | largest guard LB (metric) | guard status | carried |
|---|---|---|---|---|---|---|---|---|
| configuration 3 | 32.75 [27.20, 39.38] | – | – | – | – | – | reference | – |
| discrete candidate | 31.75 [26.00, 38.22] | −1.00 [−3.22, 0.77] | +1.0 [−1.1, +2.8] | −3.0 [−7.4, +1.2] | −1.88 [−4.67, +0.00] | −0.72 (leak-pair mean E −0.08 [−0.72, +0.50]) | not blocked | no |
| discrete + confidence | 30.35 [24.21, 36.72] | −2.40 [−5.65, −0.08] | −1.4 [−7.0, +2.2] | −3.4 [−7.1, +0.4] | −3.29 [−6.55, −0.90] | −1.49 (leak-pair mean E −0.68 [−1.49, +0.04]) | not blocked | no (4th) |
| soft step + confidence | 27.31 [22.25, 33.02] | −5.44 [−10.42, −1.26] | −4.9 [−14.5, +3.0] | −6.0 [−10.5, −1.8] | −1.41 [−4.91, +1.36] | −1.39 (leak-pair mean E −0.42 [−1.39, +0.37]) | not blocked | yes (1st) |
| Sobel continuous | 28.67 [22.23, 35.38] | −4.08 [−9.81, 1.18] | −3.6 [−14.3, +5.1] | −4.5 [−9.4, +0.4] | −1.41 [−4.32, +1.17] | −1.40 (leak-pair mean E −0.40 [−1.40, +0.43]) | not blocked | yes (2nd) |
| discrete candidate + ceiling contour | 30.03 [24.88, 35.87] | −2.72 [−5.50, −0.69] | +0.2 [−3.5, +3.2] | −5.6 [−10.9, −0.9] | −2.82 [−6.31, +0.00] | −1.10 (leak-pair mean E −0.27 [−1.10, +0.39]) | not blocked | no (1.36 behind 2nd) |

Breakdowns, Stage 1 (ΔS vs configuration 3 [CI]; S in brackets for configuration 3):

| arm | the 42, 6 images (configuration 3 28.14) | the 38, 6 images (configuration 3 42.22) | glossy, 2 (configuration 3 26.42) | non-glossy, 10 (configuration 3 35.14) |
|---|---|---|---|---|
| discrete candidate | +0.07 [−2.47, 1.81] | −2.48 [−5.25, −0.20] | +1.05 [1.01, 1.56] | −1.79 [−4.34, 0.32] |
| discrete + confidence | −0.97 [−4.31, 1.14] | −3.58 [−9.73, 0.74] | +0.45 [−0.46, 1.56] | −3.45 [−7.25, −0.46] |
| soft step + confidence | −0.85 [−3.57, 1.35] | −10.73 [−18.20, −4.12] | +1.95 [1.95, 2.60] | −8.29 [−13.02, −4.26] |
| Sobel continuous | +1.03 [−3.17, 4.32] | −10.51 [−19.36, −4.38] | +3.81 [0.85, 5.73] | −7.06 [−13.17, −1.66] |
| discrete candidate + ceiling contour | −0.93 [−3.05, 1.01] | −5.41 [−11.06, 1.01] | +0.01 [−0.44, 2.17] | −3.72 [−7.14, −1.11] |

### E2. Stage 2 of ablation 1 = the re-rank on all 60 train images (carried arms + arm with ceiling contour)

| arm | S [CI] | ΔS vs configuration 3 [CI] | Δshadow [CI] | Δmaterial [CI] | leak guard: worsening [CI] | largest guard: worsening [CI] | guard status | carried to the loss-term stage |
|---|---|---|---|---|---|---|---|---|
| configuration 3 (20k snapshot) | 36.84 [32.56, 40.88] | – | – | – | – | – | reference | – |
| soft step + confidence | 32.24 [27.45, 36.68] | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | −1.11 [−2.42, +0.00] | shadow mean E +2.28 [+0.16, +4.55] | not blocked (LB 0.16 ≤ 0.5) | yes |
| Sobel continuous | 33.18 [28.31, 37.92] | −3.66 [−5.98, −1.50] | +1.51 [−1.65, +4.40] | −8.84 [−12.02, −5.99] | −0.93 [−2.29, +0.27] | shadow mean E +2.76 [+0.78, +4.56] | BLOCKED (LB 0.78 > 0.5) | no |
| discrete + confidence | 33.94 [29.29, 38.46] | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | −1.86 [−3.21, −0.72] | shadow mean E +1.30 [−0.25, +2.79] | not blocked | yes |
| discrete candidate + ceiling contour | 34.56 [30.06, 38.84] | −2.28 [−3.63, −1.02] | +0.31 [−1.31, +1.96] | −4.87 [−7.25, −2.65] | −1.30 [−2.60, −0.25] | shadow mean E +2.22 [+0.92, +3.49] | BLOCKED (LB 0.92 > 0.5) | no |

Breakdowns, Stage 2 of ablation 1 (S; ΔS vs configuration 3 [CI]; Δshadow / Δmaterial in points):

| arm | the 42, 32 images (configuration 3 35.93) | the 38, 28 images (configuration 3 40.45) | glossy, 13 (configuration 3 36.43) | non-glossy, 47 (configuration 3 37.62) |
|---|---|---|---|---|
| soft step + confidence | 32.65; −3.28 [−6.18, −0.52]; +2.28 / −8.84 | 33.27; −7.17 [−10.07, −3.97]; −5.53 / −8.82 | 33.10; −3.33 [−7.91, 0.90]; +1.54 / −8.21 | 32.21; −5.41 [−7.82, −3.05]; −1.49 / −9.33 |
| Sobel continuous | 33.76; −2.17 [−4.85, 0.32]; +4.09 / −8.42 | 33.53; −6.92 [−9.98, −4.22]; −3.55 / −10.29 | 33.89; −2.55 [−6.46, 0.77]; +3.56 / −8.65 | 33.27; −4.35 [−7.16, −1.62]; +0.28 / −8.98 |
| discrete + confidence | 33.33; −2.60 [−4.80, −0.53]; −0.54 / −4.67 | 36.61; −3.84 [−6.09, −1.65]; −0.92 / −6.76 | 33.49; −2.94 [−6.55, 0.28]; −1.78 / −4.11 | 34.64; −2.98 [−4.60, −1.43]; +0.00 / −5.95 |
| discrete candidate + ceiling contour | 33.93; −2.00 [−3.60, −0.34]; +1.01 / −5.00 | 37.72; −2.73 [−4.96, −0.74]; −1.05 / −4.41 | 33.96; −2.48 [−5.01, 0.13]; +0.47 / −5.43 | 35.51; −2.11 [−3.55, −0.65]; +0.21 / −4.43 |

### E3. Soft step + confidence − discrete + confidence (paired, train)

| set | scope | ΔS [CI] | ΔS_eq [CI] | Δleak [CI] | Δlong-range [CI] | Registration |
|---|---|---|---|---|---|---|
| 60 | train (60) | −1.70 [−3.09, −0.37] | −0.63 [−1.43, +0.16] | +0.74 [+0.19, +1.37] | +0.15 [−1.17, +1.57] | registered 7c7e506 (2026-12-12 20:58); first result febbf31 (2026-12-12 23:26) |
| 60 | the 42 (32) | −0.68 [−2.00, +0.75] | −0.23 [−1.13, +0.65] | +0.91 [+0.17, +1.69] | −0.46 [−2.00, +1.28] | as above |
| 60 | the 38 (28) | −3.33 [−5.73, −0.94] | −1.24 [−2.68, +0.25] | +0.48 [−0.48, +1.41] | +1.22 [−0.82, +3.57] | as above |
| 60 | glossy (13) | −0.39 [−2.40, +1.69] | −0.29 [−1.69, +1.02] | +0.71 [+0.00, +2.19] | −1.08 [−3.03, +1.10] | as above |
| 60 | non-glossy (47) | −2.44 [−4.04, −0.85] | −0.88 [−1.89, +0.12] | +0.75 [+0.12, +1.47] | +0.60 [−1.11, +2.47] | as above |
| 12 | train (12), stored as discrete + confidence − soft step + confidence | +3.04 [0.14, 6.57] | +1.56 [−0.58, 4.02] | – | – | Stage 1 "vs best" table; paired comparison against the stage best registered 7ba22fc (2026-12-12 20:15); first result c62622c (20:41) |

### E4. Registration (ablation 1)

| comparison | registered | first result | status |
|---|---|---|---|
| Stage 1, arms a–e vs configuration 3; S; stage rule | ad1b70e, 2026-12-12 19:08 (Stage 0) | c62622c, 2026-12-12 20:41 | before |
| arm "discrete candidate + ceiling contour" | 6ade659, 2026-12-12 19:51 (after Stage 1's registration and after Stage 1 solving had begun; correction dea7630 19:51) | c62622c, 20:41 | before the result was evaluated |
| guards and tolerance rule (margin 0.5) | 8bb7cd7 20:06; 7ba22fc 20:15 | c62622c, 20:41 | before |
| 60-image re-rank (replaces the 12-image ranking), d − c comparison | 7c7e506, 2026-12-12 20:58; ΔER split 339a8a6 22:46 | febbf31, 2026-12-12 23:26 | before |
| reading "0.5 points = 0.005 log units" for mean E (decides that Sobel continuous is blocked) | registered as a reading in 7ba22fc 20:15; owner's confirmation b58df71 23:39 | febbf31, 23:26 | reading before; confirmation after the result |

Sources:
- pipeline_study/eval/stage1/tables.md (SHA-256 c0eadc1e8420 matches illumination_edge/DECISIONS.md @ d05f4ac, Stage 1
  results entry, c62622c) (E1, Stage 1 breakdowns, c − d on 12).
- pipeline_study/eval/stage1_rerank60/tables.md (SHA-256 777ae415476a matches DECISIONS.md @ d05f4ac, re-rank results
  entry, febbf31) (E2, E3).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: entries ad1b70e, 6ade659, dea7630, 8bb7cd7, 7ba22fc, c62622c,
  7c7e506, 339a8a6, febbf31, b58df71 (screen12 list, rules, carries, guard values).
Notes:
- Stage 1 Δshadow / Δmaterial are tables.md fractions ×100 (stored at 3 decimals); the 2-decimal versions for three
  arms exist in eval/stage2_all (same solves, reference = the 20k snapshot, which reproduces the fresh configuration-3
  solve on all 1,263 screen pairs): discrete + confidence −1.42 [−6.96, +2.18] / −3.38 [−7.14, +0.41]; soft step +
  confidence −4.86 [−14.53, +2.98] / −6.02 [−10.46, −1.75]; Sobel continuous −3.64 [−14.29, +5.13] / −4.51
  [−9.45, +0.41] (stage2_all/tables.md, SHA-256 89cdf0588a71 matches 679c629).
- The owner calls the 60-image re-rank "Stage 2"; in the pipeline study's own numbering Stage 2 is the loss-term
  screen (item F), and the re-rank is "Stage 1 re-rank on all 60 train images".
- Configuration 3 reference: Stage 1 used the GPU session's fresh 20k solve (a_cfg3.g_none.r_frozen); the re-rank used
  the stored 20k snapshot (a_cfg3.snapshot20k). Both give S 32.75 on the 12.

## F. Ablation 2, loss term

Smoothness term in log L: first derivative (Charbonnier on 4-neighbour differences, the default), Hessian, Laplacian,
and a first-derivative + second-derivative mix, for each carried weight arm and the Sobel reference arm.

### F1. Screen on the 12 screening images (train): S at the 2× solution, S at the stop-at-G solution

| weight arm | loss term | S (2×) [CI] | shadow % | material % | S at G | S(2×) − S(G) | stable (≤ 0.5) | ΔS vs configuration 3 [CI] | blocked by (largest guard worsening [CI]) | S the 42 (6) / the 38 (6) |
|---|---|---|---|---|---|---|---|---|---|---|
| configuration 3 | first-derivative (20k cap) | 32.75 [27.20, 39.38] | 17.0 | 48.5 | – | – | – | – | – | 28.14 / 42.22 |
| soft step + confidence | first-derivative (Stage 1 solve, 20k cap) | 27.31 [22.25, 33.02] | 12.1 | 42.5 | – | – | by definition | −5.44 [−10.42, −1.26] | none | 27.29 / 31.49 |
| soft step + confidence | Hessian | 36.55 [32.94, 41.83] | 7.7 | 65.4 | 36.55 | +0.00 | yes | +3.80 [−0.86, 8.43] | material mean E, material leaked fraction (leaked m +26.29 [+15.34, +45.34]) | 34.89 / 43.56 |
| soft step + confidence | mixed | 28.05 [23.64, 33.43] | 9.1 | 47.0 | 27.95 | +0.10 | yes | −4.70 [−8.98, −1.21] | none (leaked m +4.20 [−1.97, +11.84]) | 26.85 / 35.84 |
| soft step + confidence | Laplacian | 37.52 [33.71, 42.94] | 8.5 | 66.5 | 37.33 | +0.19 | yes | +4.77 [−0.69, 9.83] | material mean E, material leaked fraction (leaked m +30.46 [+17.78, +54.05]) | 36.86 / 43.58 |
| discrete + confidence | first-derivative (Stage 1 solve) | 30.35 [24.21, 36.72] | 15.6 | 45.1 | – | – | by definition | −2.40 [−5.65, −0.08] | none | 27.17 / 38.65 |
| discrete + confidence | Hessian | 37.45 [33.86, 42.68] | 9.1 | 65.8 | 37.07 | +0.38 | yes | +4.70 [0.43, 8.87] | material mean E, leaked m (+24.82 [+13.69, +44.62]) | 35.18 / 44.42 |
| discrete + confidence | mixed | 30.93 [25.73, 37.26] | 10.7 | 51.1 | 30.65 | +0.27 | yes | −1.82 [−4.08, 0.48] | none (leaked m +2.62 [−0.38, +5.26]) | 27.68 / 40.99 |
| discrete + confidence | Laplacian | 38.78 [35.34, 43.74] | 9.5 | 68.0 | 38.13 | +0.65 | NO | +6.03 [1.10, 10.41] | material mean E, leaked m (+28.91 [+15.87, +52.13]) | 37.11 / 44.89 |
| Sobel continuous | first-derivative (Stage 1 solve) | 28.67 [22.23, 35.38] | 13.4 | 44.0 | – | – | by definition | −4.08 [−9.81, 1.18] | blocked by the Stage 1 re-rank guard on 60 (shadow mean E +2.76 [+0.78, +4.56]) | 29.17 / 31.72 |
| Sobel continuous | Hessian | 36.83 [33.25, 41.89] | 7.5 | 66.2 | 37.02 | −0.19 | yes | +4.08 [−1.57, 9.11] | material mean E +9.48 [+5.11, +13.37], leaked m +26.72 [+15.67, +45.61] | 35.98 / 41.98 |
| Sobel continuous | mixed | 29.40 [23.91, 34.82] | 9.9 | 48.9 | 29.58 | −0.19 | yes | −3.35 [−8.30, 0.47] | none (leaked m +5.76 [−1.90, +15.39]) | 28.88 / 34.46 |
| Sobel continuous | Laplacian | 36.05 [32.13, 41.99] | 6.7 | 65.4 | 36.63 | −0.58 | NO | +3.30 [−2.70, 8.98] | material mean E +10.47 [+6.17, +14.31], leaked m +29.89 [+16.73, +53.30] | 34.89 / 42.44 |

G = 0.03747 (largest gap at stop among the 72 Stage 1 solves, as the GPU session registered it). Every second-derivative
combination had both saves on all 12 images; max gap at the G save 3.75e-2, at 2× 1.28e-2. Stage rule over stable,
unblocked combinations (Laplacian never carried): soft step + confidence first-derivative 27.31, + mixed 28.05 (carried);
Sobel continuous + mixed 29.40 is 1.35 behind (not carried).

Shadow residual (shadow-pair mean E, 100 × log units; Δ vs the same weight's first derivative [CI]) — the reason for the
stage: Hessian −3.53 [−5.52, −1.28] / −2.35 [−4.01, −0.76] / −2.87 [−4.87, −0.63]; mixed −2.17 [−3.43, −0.70] / −1.45
[−2.42, −0.44] / −1.74 [−2.84, −0.60]; Laplacian −3.68 [−5.71, −1.11] / −2.26 [−3.82, −0.50] / −3.05 [−5.33, −0.40]
(soft step + confidence / discrete + confidence / Sobel continuous).

### F2. Mixed loss vs first-derivative loss on all 60 train images (soft step + confidence)

| scope | ΔS (mixed − first derivative) [CI] | Δshadow [CI] | Δmaterial [CI] | Δ shadow mean E [CI] | Δleak [CI] | Δlong-range [CI] | ΔS_eq [CI] |
|---|---|---|---|---|---|---|---|
| train (60) | +1.22 [+0.27, +2.23] | −3.86 [−5.35, −2.43] | +6.30 [+4.65, +7.94] | −2.67 [−3.78, −1.63] | −0.46 [−1.44, +0.54] | −0.15 [−1.73, +1.30] | +0.46 [−0.20, +1.15] |
| the 42 (32) | +0.57 [−0.54, +1.69] | −4.62 [−6.57, −2.91] | +5.75 [+3.76, +7.64] | −3.62 [−5.17, −2.19] | −0.45 [−1.47, +0.59] | +0.23 [−1.87, +2.20] | +0.23 [−0.63, +1.15] |
| the 38 (28) | +2.93 [+1.00, +5.01] | −2.37 [−4.50, −0.43] | +8.24 [+5.41, +11.22] | −0.78 [−1.17, −0.41] | −0.48 [−2.48, +1.47] | −0.82 [−3.20, +1.28] | +1.14 [+0.06, +2.28] |
| glossy (13) | +0.20 [−1.64, +1.97] | −6.05 [−8.76, −3.58] | +6.45 [+3.11, +9.33] | −4.34 [−6.48, −2.29] | −0.71 [−2.62, +1.21] | +0.54 [−1.61, +2.98] | +0.06 [−1.26, +1.52] |
| non-glossy (47) | +1.81 [+0.70, +2.95] | −2.56 [−3.88, −1.34] | +6.18 [+4.62, +7.99] | −1.66 [−2.48, −0.98] | −0.38 [−1.51, +0.79] | −0.40 [−2.46, +1.44] | +0.71 [−0.01, +1.45] |

Absolute on the 60 (vs configuration 3, S 36.84): first derivative S 32.24, ΔS −4.60 [−6.89, −2.33], Δshadow −0.36
[−4.31, +3.37], Δmaterial −8.84 [−11.71, −6.33]; mixed S 33.46, ΔS −3.38 [−5.67, −1.05], Δshadow −4.22 [−7.84, −0.70],
Δmaterial −2.53 [−5.35, +0.13]. Stability on 60: mixed 2× − G −0.08 [−0.35, +0.13]; first derivative 40k − 20k (only
amir_adnan_096 continued) 0.00. Both unblocked. Decision: first derivative stays.

### F3. Registration (ablation 2)

| comparison | registered | first result | status |
|---|---|---|---|
| Stage 2 terms × carried weights on 12 (Hessian, Laplacian, mixed) | GPU session 427f0f4 (training, 2026-12-12 20:44); hand-off 7c7e506 20:58; G 5d29938 22:29; 2× / stability ranking 517cd6f 23:18; shadow-residual readout b58df71 23:39 | f9cf5ad, 2026-12-13 01:06 | before |
| Sobel continuous joins the loss-term screen | 3d95598, 2026-12-13 00:26 (after Stage 2 solving had started; before any result was read) | 679c629, 2026-12-13 01:46 | before |
| mixed vs first derivative on 60 | 5b42734, 2026-12-13 08:32 | 6c0b387, 2026-12-13 11:10 | before |

Sources:
- pipeline_study/eval/stage2_all/tables.md (SHA-256 89cdf0588a71) and stage2_rank.md (SHA-256 c5fd13e4e5da), both
  matching illumination_edge/DECISIONS.md @ d05f4ac, Stage 2 addendum entry (679c629) (F1).
- pipeline_study/eval/losscheck60/tables.md (SHA-256 5092a1e0dac3 matches DECISIONS.md @ d05f4ac, loss-term re-rank
  entry, 6c0b387) (F2).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: entries 5d29938, 517cd6f, b58df71, 3d95598, f9cf5ad, 679c629,
  5b42734, 6c0b387 (G, stability rule, carry, decision).
Notes:
- Shadow % and material % in F1 are tables.md fractions ×100 (3-decimal storage).
- The losscheck60 first-derivative run scored is "d_long" (40k on amir_adnan_096, 20k elsewhere); its S equals the 20k
  run's, but its long-range differs by −0.15 [−0.54, +0.00] (so the entry's Δlong-range for the first derivative is
  −1.91 where the re-rank's is −1.76).
- A superseded first evaluation (eval/losscheck60_superseded_overlap) was discarded unread; its results.json hash
  (bcda16cd0362) is recorded only on report-assets, not in the pipeline-study entry; not used.

## G. Ablation 3, geometry

Geometry weight combined with the smoothness weight by min; soft step + confidence; frozen regions; 12 screening images.

### G1. Against configuration 3 and against geometry none (train, 12)

| loss | geometry | S [CI] | ΔS vs configuration 3 [CI] | ΔS vs no geometry [CI] | Δshadow vs configuration 3 [CI] | Δmaterial vs configuration 3 [CI] | Δmaterial vs no geometry [CI] | guards: blocked by (largest LB) | pre-screen: newly relaxed material pairs, ρ 0.10 / 0.30 / 0.50 (%) | pre-screen new shadow pairs at ρ 0.50 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| first-derivative | no geometry | 27.31 [22.25, 33.02] | −5.44 [−10.42, −1.26] | – | −4.86 [−14.53, +2.98] | −6.02 [−10.46, −1.75] | – | none (leak-pair mean E −0.42 [−1.39, +0.37]) | – | – |
| first-derivative | depth | 27.39 [22.66, 32.76] | −5.36 [−9.80, −1.56] | +0.07 [−1.25, +1.96] | −5.47 [−15.05, +2.26] | −5.26 [−8.19, −2.11] | +0.75 [−1.97, +4.74] | none (leak-pair mean E −0.72 [−1.83, +0.30]) | 1.2 / 4.0 / 5.3 | 0.3 |
| first-derivative | depth + folds | 28.33 [23.40, 33.76] | −4.42 [−8.84, −0.84] | +1.01 [−0.44, +2.76] | −5.47 [−14.39, +1.87] | −3.38 [−7.27, +0.45] | +2.63 [+0.00, +5.50] | none (leak-pair mean E −0.47 [−1.51, +0.47]) | 2.1 / 8.6 / 13.4 | 1.4 |
| first-derivative | full geometry | 29.87 [25.57, 35.09] | −2.88 [−7.13, +1.17] | +2.56 [−0.20, +6.09] | −6.88 [−15.24, +0.18] | +1.13 [−3.67, +7.27] | +7.14 [+2.55, +12.99] | none (leak-pair mean E +0.39 [−0.84, +1.45]) | 4.7 / 17.8 / 27.5 | 2.9 |
| mixed | no geometry | 28.05 [23.64, 33.43] | −4.70 [−8.98, −1.21] | – | −7.89 [−17.28, +0.00] | −1.50 [−4.94, +2.96] | – | none (leaked m +4.20 [−1.97, +11.84]) | – | – |
| mixed | depth | 28.41 [24.02, 33.71] | −4.34 [−8.46, −0.87] | +0.36 [−0.99, +1.97] | −8.30 [−17.42, −0.52] | −0.38 [−3.37, +3.29] | +1.13 [−1.52, +4.04] | none (leaked m +4.95 [−1.50, +13.20]) | as depth | 0.3 |
| mixed | depth + folds | 29.55 [24.96, 34.77] | −3.20 [−7.12, +0.07] | +1.50 [+0.09, +3.13] | −7.89 [−17.07, −0.20] | +1.50 [−2.27, +6.15] | +3.01 [+0.25, +6.25] | none (leaked m +6.86 [−1.42, +17.20]) | as depth + folds | 1.4 |
| mixed | full geometry | 30.32 [25.77, 35.64] | −2.43 [−6.58, +1.16] | +2.27 [−0.59, +5.34] | −10.12 [−18.54, −3.19] | +5.26 [−0.79, +12.15] | +6.77 [+1.07, +12.82] | BLOCKED: material leaked fraction +9.91 [+1.36, +21.44] | as full geometry | 2.9 |

Stability of the mixed runs (S(2×) − S(G)): depth +0.10, depth + folds +0.48, full +0.07. Carry: first-derivative ×
no geometry and × depth. Pre-screen columns are for the soft step + confidence weight at pair level on the 60 train
images (share of the type's pairs newly relaxed beyond the weight alone); ΔAUC (i vs m) −0.044 / −0.060 / −0.175 and
Δ matched material false relaxation +0.048 / +0.111 / +0.225 for depth / depth + folds / full.

### G2. Breakdowns: ΔS vs no geometry [CI] (first-derivative; mixed)

| geometry | the 42 (6) | the 38 (6) | glossy (2) | non-glossy (10) |
|---|---|---|---|---|
| depth | −0.19 [−1.20, +0.95]; +0.10 [−1.00, +1.48] | +1.37 [−3.12, +7.35]; +0.91 [−3.03, +6.25] | −0.97 [−1.52, +0.00]; −0.75 [−1.04, +0.00] | +0.55 [−1.31, +3.04]; +0.82 [−1.08, +2.84] |
| depth + folds | +0.39 [−1.23, +2.22]; +1.18 [−0.25, +2.79] | +2.73 [−0.21, +6.25]; +2.73 [−0.21, +6.25] | −0.75 [−1.04, +0.00]; +0.00 [+0.00, +0.00] | +1.78 [−0.11, +3.59]; +2.20 [+0.36, +4.07] |
| full geometry | +0.56 [−1.97, +3.52]; +0.93 [−2.24, +3.97] | +7.49 [+1.03, +13.00]; +5.92 [+2.50, +9.09] | −1.42 [−3.12, +1.63]; −0.68 [−1.04, −0.68] | +4.25 [+1.28, +8.19]; +3.56 [−0.26, +6.75] |

Pre-screen by group (from the pre-screen entry): ΔAUC for full geometry −0.19 to −0.34 in the 38 vs −0.07 to −0.15 in
the 42 (across arms).

### G3. Registration (ablation 3)

| comparison | registered | first result | status |
|---|---|---|---|
| geometry options (depth, depth + folds, full) defined | ad1b70e, 2026-12-12 19:08 | – | – |
| Stage 3 design (carry × 4 geometries, rules) | 5b42734, 2026-12-13 08:32 | f494de3, 2026-12-13 09:35 | before |
| pair-level pre-screen | bb8bcb2, 2026-12-12 21:06 (METRICS.md addendum) | d1c024c, 2026-12-12 21:11 | before |

Sources:
- pipeline_study/eval/stage3/stage3_rank.md (SHA-256 d3614d034f1a), stage3/tables.md (SHA-256 5d38672703cb), both
  matching illumination_edge/DECISIONS.md @ d05f4ac, Stage 3 results entry (f494de3) (G1, G2).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: pre-screen entry (d1c024c; newly relaxed shares, ΔAUC, matched
  FR), Stage 3 entry (f494de3), registration 5b42734.
Notes:
- The pre-screen's own outputs (edge_pipeline/outputs/pipeline_study/geom_prescreen/) were not hash-checked; the
  numbers are taken from the committed entry.
- The pre-screen gives shares for all four weight arms (discrete + confidence, soft step + confidence, Sobel continuous,
  discrete candidate + ceiling contour); only the soft step + confidence row is shown, as it is the arm solved.

## H. Ablation 4, regions and linking

All on soft step + confidence, first-derivative loss, geometry none unless stated. Reference = frozen regions (the
same arm's frozen-region solve; S 27.31 on the 12, 32.24 on the 60). Guards against configuration 3.

### H1. Stage 4, 12 screening images

| geometry | region arm | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δmaterial vs frozen [CI] | guards (largest LB) | qualifies (long-range CI < 0 and ΔS LB ≤ 0.5) | ΔS the 42 / the 38 |
|---|---|---|---|---|---|---|---|---|
| no geometry | candidate regions | 24.31 [20.37, 28.01] | −3.01 [−6.22, −0.41] | +4.05 [−0.65, +7.94] | −6.02 [−12.72, −0.79] | pass (leak-pair mean E −0.02 [−1.12, +1.07]) | no | −2.32 [−5.22, +0.00] / −6.14 [−13.85, +0.24] |
| no geometry | candidate regions + linking | 28.43 [24.62, 32.04] | +1.11 [−2.89, +4.17] | −2.70 [−9.56, +2.96] | +2.63 [−6.41, +9.97] | pass (leak-pair mean E −1.00 [−2.14, −0.12]) | no | +2.47 [−0.77, +5.43] / −4.55 [−13.75, +2.98] |
| depth | candidate regions | 23.81 [20.02, 27.85] | −3.57 [−6.45, −1.19] | +3.38 [+0.71, +6.13] | −7.14 [−13.42, −2.18] | pass (leak-pair mean E −0.49 [−1.53, +0.48]) | no | −2.79 [−5.59, −0.59] / −7.05 [−11.13, −2.17] |
| depth | candidate regions + linking | 30.10 [26.09, 33.90] | +2.72 [−0.78, +5.66] | −6.08 [−12.90, +0.00] | +5.64 [−2.55, +12.59] | pass (leaked m +3.57 [−1.51, +8.09]) | no (upper bound exactly 0.00) | +3.66 [+0.77, +6.43] / −1.60 [−9.39, +6.67] |

Long-range on the 42's glossy (2) / non-glossy (4) images: frozen 48.1 / 27.1; candidate 55.6 / 30.5; candidate +
linking 33.3 / 23.7 (no geometry); depth: 44.4 / 27.1, 51.9 / 32.2, 33.3 / 20.3.

### H2. Region re-rank on all 60 train images

| region arm | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δshadow / Δmaterial vs frozen [CI] | guards | qualifies |
|---|---|---|---|---|---|---|
| candidate regions | 31.15 [26.37, 35.72] | −1.09 [−2.21, −0.12] | +3.52 [+0.60, +6.73] | +1.78 [+0.57, +3.14] / −3.96 [−5.81, −2.17] | BLOCKED: shadow mean E +3.86 [+1.38, +6.48], leaked i +2.30 [+0.50, +4.14] | no |
| candidate regions + linking | 34.57 [29.85, 38.93] | +2.33 [+1.25, +3.46] | −5.73 [−9.31, −2.04] | +0.04 [−0.99, +1.10] / +4.61 [+2.43, +7.00] | pass (leaked i +0.73 [−0.78, +2.28]) | no (ΔS LB 1.25 > 0.5) |

Breakdowns (ΔS; Δlong-range vs frozen [CI]): candidate — the 42 (32) −0.80 [−1.92, +0.22]; +4.36 [+0.24, +9.24]; the
38 (28) −2.09 [−4.80, +0.17]; +2.04 [+0.00, +4.40]; glossy (13) −0.96; +4.86 [−1.11, +12.71]; non-glossy (47) −1.19;
+3.02 [+0.19, +6.69]. Candidate + linking — the 42 +2.16 [+1.08, +3.26]; −7.34 [−12.53, −2.62]; the 38 +2.94
[−0.63, +5.99]; −2.86 [−8.14, +1.83]; glossy +1.61 [+0.44, +3.10]; −12.43 [−20.43, −5.18]; non-glossy +2.89 [+1.30,
+4.30]; −3.23 [−7.00, +0.64]. Long-range on the 42 glossy / non-glossy: frozen 42.2 / 25.1, candidate 47.0 / 29.1,
candidate + linking 29.7 / 21.5. Final region choice: frozen.

### H3. Hard-link region variants on the 12 (point-estimate screen: eligible if Δlong-range < 0, ΔS ≤ +0.5, not blocked)

| variant | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δmaterial [CI] | guards (largest LB) | eligible | ΔS the 42 / the 38 [CI] |
|---|---|---|---|---|---|---|---|
| V2 link (one ISD per image), candidate, δχ 0.10 | 29.63 [24.99, 34.42] | +2.31 [−1.74, +5.65] | −5.41 [−10.90, −0.63] | +5.64 [−2.76, +12.59] | pass (leaked m +6.88 [−0.27, +13.79]) | no | +4.32 [+1.23, +8.16] / −4.53 [−12.42, +2.21] |
| V3 tier-2 link, frozen, δχ 0.06 | 29.71 [23.87, 34.70] | +2.40 [−2.29, +5.55] | −3.38 [−8.45, +1.46] | +6.02 [−3.38, +12.74] | pass (leaked m +6.05 [−2.07, +12.89]) | no | +4.71 [+2.39, +7.60] / −6.81 [−15.88, +0.75] |
| V1 link, candidate, δχ 0.08, A_min 50 | 29.80 [24.49, 34.78] | +2.49 [−1.66, +5.13] | −6.08 [−11.51, −0.67] | +6.39 [−2.10, +12.55] | pass (leaked m +4.53 [−1.18, +8.78]) | no | +4.66 [+2.44, +6.72] / −5.43 [−14.66, +2.10] |
| V1 link, candidate, δχ 0.10, A_min 200 | 29.99 [25.14, 34.22] | +2.67 [−1.58, +6.11] | −6.08 [−12.50, −0.68] | +6.77 [−2.05, +14.63] | pass (leaked m +4.98 [−1.24, +9.25]) | no | +4.55 [+1.48, +7.80] / −3.15 [−12.69, +5.25] |
| V2 link (one ISD per image), candidate, δχ 0.15 | 30.58 [25.05, 35.80] | +3.27 [−1.19, +6.55] | −4.73 [−11.88, +1.47] | +7.14 [−1.32, +13.64] | pass (leaked m +6.80 [+0.08, +12.14]) | no | +5.87 [+3.06, +8.97] / −5.43 [−12.69, +1.56] |
| V2 link, frozen, δχ 0.10 | 30.84 [24.98, 35.98] | +3.53 [−1.74, +7.40] | −4.05 [−9.76, +2.08] | +8.27 [−2.47, +16.62] | pass (leaked m +8.51 [−0.93, +15.18]) | no | +5.71 [+2.41, +9.33] / −5.68 [−15.17, +1.89] |
| V2 link, candidate, δχ 0.10 | 31.12 [25.40, 36.12] | +3.80 [−1.43, +7.26] | −6.76 [−13.01, −1.38] | +9.02 [−1.28, +16.30] | pass (leak-pair mean E −0.52 [−1.50, +0.38]) | no | +6.50 [+3.45, +9.56] / −5.66 [−14.56, +1.68] |
| split link, candidate, far 0.15 | 31.23 [25.84, 35.82] | +3.92 [−1.03, +7.30] | −7.43 [−15.00, −0.77] | +8.65 [−1.43, +16.24] | pass (leaked m +6.91 [−1.47, +12.66]) | no | +6.82 [+4.29, +9.35] / −5.66 [−15.04, +2.99] |
| split link, candidate, far 0.20 | 31.67 [27.16, 35.98] | +4.35 [+1.22, +7.10] | −6.76 [−13.02, −0.77] | +10.53 [+4.09, +16.67] | pass (leaked m +7.85 [−0.19, +13.36]) | no | +5.84 [+3.59, +8.41] / −0.42 [−5.17, +5.97] |
| split link, frozen, far 0.15 | 32.16 [25.69, 38.06] | +4.84 [−0.02, +8.38] | −7.43 [−13.38, −2.10] | +10.90 [+1.12, +18.50] | pass (leaked m +8.88 [−0.56, +15.93]) | no | +6.89 [+3.90, +10.01] / −3.86 [−12.87, +4.26] |
| split link, frozen, far 0.20 | 32.82 [26.10, 38.67] | +5.51 [+0.54, +9.20] | −7.43 [−15.13, −0.70] | +12.03 [+2.14, +20.09] | pass (leaked m +9.62 [+0.21, +16.70]) | no | +8.02 [+4.80, +11.36] / −4.77 [−11.23, +1.25] |
| V4 link, frozen | 32.94 [26.84, 37.73] | +5.62 [+0.84, +9.25] | −5.41 [−10.18, −0.72] | +11.65 [+1.47, +19.63] | pass (leaked m +9.71 [+0.42, +16.00]) | no | +7.74 [+4.67, +11.39] / −3.41 [−11.60, +4.17] |

Hard link with a lift-only merge guard (4 variants, 12 images; in-sample for these designs):

| variant | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δmaterial [CI] | guards (largest LB) | eligible | ΔS the 42 / the 38 [CI] |
|---|---|---|---|---|---|---|---|
| V2 link (one ISD per image), candidate, lift-only δ 0.1 | 29.35 [24.79, 33.92] | +2.04 [−2.47, +6.02] | −4.73 [−9.55, +0.00] | +4.89 [−4.58, +12.98] | pass (leaked m +4.76 [+0.39, +8.53]) | no | +3.79 [+0.26, +7.61] / −3.62 [−14.01, +5.33] |
| V2 link (one ISD per image), candidate, lift-only δ 0.2 | 29.84 [24.51, 35.06] | +2.53 [−1.95, +5.95] | −3.38 [−8.50, +1.36] | +5.26 [−3.54, +12.41] | BLOCKED: material leaked fraction +6.41 [+0.67, +11.30] | no | +5.25 [+2.20, +8.78] / −5.66 [−15.06, +2.92] |
| V2 link, frozen, lift-only δ 0.1 | 31.23 [26.03, 35.91] | +3.92 [−0.15, +7.97] | −2.03 [−7.59, +4.73] | +8.65 [+0.00, +17.51] | pass (leak-pair mean E −0.48 [−1.65, +0.61]) | no | +5.13 [+2.09, +9.70] / −1.13 [−9.02, +5.45] |
| V2 link, frozen, lift-only δ 0.2 | 32.26 [26.01, 37.30] | +4.95 [−0.35, +9.16] | −6.76 [−11.28, −2.27] | +10.90 [+0.41, +20.26] | pass (leaked m +6.75 [−1.47, +12.64]) | no | +7.31 [+3.74, +11.57] / −4.77 [−12.82, +1.92] |

Without taiwei_cui_075 (11 images; information): ΔS +1.67 / +2.20 (V2 one-ISD candidate δ 0.1 / 0.2), +1.89 / +2.77
(V2 frozen δ 0.1 / 0.2).

### H4. Soft linking and the lit penalty on the 12

| arm | S [CI] | against | ΔS [CI] | Δlong-range [CI] | Δmaterial [CI] | guards (largest LB) | eligible |
|---|---|---|---|---|---|---|---|
| soft link symmetric, V2 frozen links, λ 1e-3 | 30.94 [25.16, 36.01] | frozen | +3.63 [−1.53, +7.43] | −4.05 [−9.76, +2.08] | +8.27 [−2.47, +16.62] | pass (leaked m +8.49 [−0.99, +15.17]) | no |
| soft link symmetric, V2 one-ISD links on candidate regions, λ 1e-3 | 29.73 [25.17, 34.42] | its base (candidate regions) | +5.42 [+2.87, +7.71] | −9.46 [−15.11, −4.52] | +11.65 [+7.77, +15.31] | pass (leaked m +6.79 [−0.36, +13.70]) | – |
| same | | frozen | +2.41 [−1.50, +5.65] | −5.41 [−10.90, −0.63] | +5.64 [−2.76, +12.59] | | no |
| soft link lift-only (floor + ceiling), V2 frozen links, λ 3e-4 | 31.16 [25.19, 36.42] | frozen (= its base) | +3.85 [+0.72, +7.84] | +2.70 [−2.63, +8.22] | +7.89 [+1.74, +15.85] | pass (leak-pair mean E −0.52 [−1.98, +1.11]) | no |
| soft link lift-only, V2 frozen links, λ 1e-3 | 32.88 [27.18, 37.82] | frozen | +5.57 [+2.69, +9.43] | +2.70 [−3.25, +8.51] | +10.53 [+3.88, +18.84] | BLOCKED: leaked m +11.01 [+2.48, +19.22] | no |
| soft link lift-only, V2 frozen links, λ 1e-2 | 33.65 [27.97, 38.31] | frozen | +6.33 [+2.51, +10.85] | +4.73 [+0.60, +9.40] | +11.65 [+3.04, +21.84] | BLOCKED: leaked m +13.67 [+4.63, +22.47] | no |
| soft link lift-only, V2 one-ISD links on candidate, λ 3e-4 | 27.98 [23.91, 32.20] | its base (candidate) | +3.67 [+0.66, +6.44] | −2.03 [−9.62, +5.65] | +7.14 [+1.14, +13.00] | pass (leak-pair mean E −0.39 [−1.46, +0.61]) | – |
| same | | frozen | +0.67 [−5.23, +5.57] | +2.03 [−4.49, +9.29] | +1.13 [−10.92, +11.30] | | no |
| soft link lift-only, V2 one-ISD links on candidate, λ 1e-3 | 32.04 [26.96, 37.37] | its base (candidate) | +7.74 [+2.54, +12.84] | −2.03 [−10.21, +6.02] | +14.66 [+4.15, +25.70] | BLOCKED: leaked m +10.54 [+2.26, +20.24] | – |
| same | | frozen | +4.73 [−2.95, +11.65] | +2.03 [−6.00, +10.20] | +8.65 [−7.02, +23.26] | | no |
| soft link lift-only, V2 one-ISD links on candidate, λ 1e-2 | 33.95 [27.83, 40.53] | its base (candidate) | +9.64 [+3.61, +15.84] | −2.03 [−11.49, +6.58] | +17.67 [+5.53, +30.77] | BLOCKED: leaked m +16.78 [+6.99, +27.53] | – |
| same | | frozen | +6.64 [−2.00, +14.52] | +2.03 [−7.14, +10.56] | +11.65 [−5.52, +28.10] | | no |
| never brighter than lit, margin 0.1, λ 0.3 | 28.17 [21.98, 34.88] | frozen | +0.85 [−1.70, +3.78] | −0.68 [−5.48, +4.11] | +1.50 [−3.64, +7.30] | pass | no (rule: ΔS < 0) |
| never brighter than lit, margin 0.1, λ 1 | 29.12 [22.96, 35.50] | frozen | +1.81 [−0.85, +4.50] | +0.00 [−5.00, +4.86] | +3.01 [−2.11, +8.41] | pass | no |
| never brighter than lit, margin 0.1, λ 3 | 29.12 [22.96, 35.50] | frozen | +1.81 [−0.85, +4.50] | +0.00 [−5.00, +4.86] | +3.01 [−2.11, +8.41] | pass | no |
| never brighter than lit, margin 0.2, λ 0.3 | 28.15 [22.11, 34.73] | frozen | +0.84 [−1.47, +3.70] | +0.00 [−6.10, +5.88] | +1.88 [−2.85, +7.72] | pass | no |
| never brighter than lit, margin 0.2, λ 1 | 28.82 [22.77, 35.38] | frozen | +1.50 [−1.02, +4.46] | −0.68 [−6.67, +5.59] | +3.01 [−1.98, +8.98] | pass | no |
| never brighter than lit, margin 0.2, λ 3 | 28.82 [22.77, 35.38] | frozen | +1.50 [−1.02, +4.46] | −0.68 [−6.67, +5.59] | +3.01 [−1.98, +8.98] | pass | no |

Breakdowns (ΔS against the stated reference; the 42 / the 38 [CI]): symmetric V2 frozen +5.71 [+2.41, +9.33] / −5.45
[−14.62, +1.89]; symmetric V2 one-ISD vs its base +6.64 [+3.43, +9.41] / +1.84 [−1.73, +7.45]; lift-only V2 frozen λ
3e-4 / 1e-3 / 1e-2: +4.74 / +5.92 / +7.06 and +0.69 / +3.39 / +2.71; lit margin 0.1: the 38 −1.82, the 42 +1.61 to
+2.93; margin 0.2: the 38 −0.69 / +0.22, the 42 +1.05 to +1.71. The first six lift-only settings (gauge pin + floor)
did not converge (relative gap 5–41 at 20k) and were never scored; the scored lift-only arms are the floor + ceiling
re-run. The exploratory carry is empty.

### H5. Merge forensics (12 screening images, the twelve hard-link variants' solves vs frozen; reflection-sizing)

| case | in merged groups | moved side lowered | lifted | unchanged | not merged |
|---|---|---|---|---|---|
| newly failing material pairs (438 with a base region and group, of 454) | 418 | 131 (31 %) | 156 (37 %) | 131 | 20 |
| newly passing long-range pairs (156) | 155 | 2 (1 %) | 95 (61 %) | 58 | – |

- Moved side goes down in 63 % of the 454 (median Δ log R −0.34); 390 of 454 moves are local. The cost sits on the 42
  (427 of 454 newly failing material pairs); taiwei_cui_075 alone 156 (34 %).
- Leaving a region (size-cap check): no harmful case leaves its merged group — unmerged 0/30 (V2 frozen) and 0/35 (V2
  one-ISD candidate) under caps 14 and 35; no longer lowered 1/13 (V2 frozen cap 14), 0/13 (cap 35), 0/4 (V2 one-ISD,
  both caps).
- Lift-only soft links: n_lowered = 0 on every image of every lift-only arm (by construction).

### H6. Upstream pair-level linking screen (region-linking branch; a different score, not S)

| setting (on candidate regions) | train score [CI] | val without 084 score [CI] | holds |
|---|---|---|---|
| tier 2, δχ 0.06, δt none, A_min 200 (winner) | +6.3 [+3.4, +9.2] | +9.0 [+3.4, +14.9] | yes (val +8.2; the 42 +7.2; the 38 +5.5) |
| tier 1 best, δχ 0.08, δb 0.4, δt none, A_min 200 | +5.4 [+2.5, +8.5] | +3.1 [−0.5, +7.0] | no |

Winner vs candidate without linking (val without 084): same-material together +13.9 [+7.9, +20.4], m + b separated −4.9
[−7.6, −2.7], net −0.1 [−3.2, +3.0].

### H7. Registration (ablation 4)

| comparison | registered | first result | status |
|---|---|---|---|
| Stage 4 (candidate, candidate + linking; long-range co-primary rule) | ad1b70e 2026-12-12 19:08 (arms); 7ba22fc 20:15 (rule); 5b42734 2026-12-13 08:32 | 977e04f, 2026-12-13 10:05 | before |
| region re-rank on 60 | b3547d2, 2026-12-13 11:22 | 5d3fa9a, 2026-12-13 12:11 | before |
| ten region variants on 12 | 33b5d49, 2026-12-13 11:58 | 123e158, 2026-12-13 13:34 | before |
| two late variants (V2 one ISD per image) | 8526258, 12:22 | 123e158, 13:34 | before |
| point-estimate screening rule (replaces the CI rule) | 9b6d98d, 12:24 (after A's 60-image result 5d3fa9a, which it cites; before any variant result) | 123e158, 13:34 | before (for the variants) |
| hard link + lift-only merge guard | 86bb008 14:10; 00f2a1b 14:24; b921992 14:44 | a271324, 2026-12-13 15:26 | before (designs from forensics on the same 12: in-sample) |
| soft link symmetric; lit penalty | 86bb008 14:10; 00f2a1b 14:24; 150a65a 15:33; soft-link session 14781eb 15:52; pinned 4fe9431 19:04 | e4c8d10, 2026-12-13 19:07 | before (4fe9431 is 3 min before the result, after the solves; it states "before any grade") |
| soft link lift-only, floor + ceiling re-run | soft-link a28b0fe 2026-12-13 21:03; 281aa4d 2026-12-14 08:36 | aec53e9, 2026-12-14 08:38 | before |
| merge forensics | b34cfd0 14:09 (forensics); b567926 14:24 (absorption check) | f77184f 14:12; 636322b 14:29 (reflection-sizing, 2026-12-13) | before |
| pair-level tier-1 / tier-2 linking screen | 63b4e9b, 2026-12-12 17:00 | 6ed5b16, 2026-12-12 17:09 | before |

Sources:
- pipeline_study/eval/stage4/tables.md (SHA-256 310997f5a1a7 matches illumination_edge/DECISIONS.md @ d05f4ac, Stage 4
  entry, 977e04f) (H1).
- pipeline_study/eval/regions60_A/tables.md (SHA-256 1db44b3b0ca5 matches DECISIONS.md @ d05f4ac, entry 5d3fa9a) (H2).
- pipeline_study/eval/regionvars12/tables.md (SHA-256 185bb50e255d matches entry 123e158) (H3).
- pipeline_study/eval/linkfix12/tables.md (SHA-256 e3b48fe5428c matches entry a271324) (H3, lift-only guard).
- pipeline_study/eval/softlink12/tables.md (SHA-256 7613e73bce7d) and lit12/tables.md (SHA-256 618484fe6b03), both
  matching entry e4c8d10 (H4).
- pipeline_study/eval/liftfc12/tables.md (SHA-256 07cc0006a76f matches entry aec53e9) (H4).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (rules, eligibility, glossy / non-glossy long-range, carries).
- illumination_edge/DECISIONS.md @ a99ebab (reflection-sizing), 2026-12-13: entries "Variant forensics on the solves"
  (f77184f) and "Absorption hypothesis does not hold" (636322b) (H5).
- illumination_edge/DECISIONS.md @ bb0a536 (soft-link), 2026-12-14: lift-only re-run and softlit12 solve entries
  (n_lowered = 0; unconverged pin + floor arms) (H4, H5).
- illumination_edge/DECISIONS.md @ 6ed5b16 (region-linking), 2026-12-12: "Linking extension, branch A" (H6).
Notes:
- "Hard-link variants" here = candidate + linking (Stage 4 / re-rank), the twelve group-map variants and the four
  lift-only merge-guard variants. The size-capped variants were built but cancelled before any solve (b921992); no
  scores exist.
- The lit-penalty arms are judged by "ΔS < 0 against frozen" (on frozen regions), not by the long-range rule.

## I. Validation: soft step + confidence vs configuration 3, discrete + confidence vs configuration 3, and soft step + confidence vs discrete + confidence

Paired ΔS / Δshadow / Δmaterial with CIs, per breakdown. Solves: configuration 3 = 20k snapshot (train) and 20k batch solves (val). The other two arms = first-derivative solves; solves that stopped above G were continued to 40k (val: soft step + confidence on 3 images, discrete + confidence on 4; train: soft step + confidence on amir_adnan_096, with S unchanged).

### I.1 Soft step + confidence − configuration 3

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 (decision scope) | 19 | +1.43 [−0.55, +3.34] | +5.58 [+2.11, +9.22] | −2.71 [−7.19, +1.65] | stage6 tables.md; DECISIONS 87f7ae3 | registered: b3547d2 (2026-12-13 11:22; criterion ΔS < 0 with the CI excluding 0; split and scopes reported beside); first result 87f7ae3 (2026-12-13 15:04) |
| val (20) | 20 | +1.01 [−0.82, +2.86] | +6.75 [+3.03, +9.93] | −4.73 [−9.13, +0.43] | same | same (b3547d2 → 87f7ae3) |
| val, the 42 (084 included) | 10 | +0.68 [−1.32, +2.87] | +9.02 [+4.69, +12.28] | −7.65 [−12.31, −1.38] | same | same |
| val, the 38 | 10 | +2.20 [−0.54, +5.51] | +1.71 [−1.51, +7.38] | +2.68 [−3.01, +8.00] | same | same |
| taiwei_cui_084 alone | 1 | −1.37 | +12.37 | −15.12 | same | same |
| train | 60 | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | stage1_rerank60 tables.md; DECISIONS febbf31 | registered: 7c7e506 (2026-12-12 20:58), split added 339a8a6 (2026-12-12 22:46); first result febbf31 (2026-12-12 23:26) |
| train, the 42 | 32 | −3.28 [−6.18, −0.52] | +2.28 [−2.00, +6.62] | −8.84 [−12.21, −5.63] | same | same (7c7e506 / 339a8a6 → febbf31) |
| train, the 38 | 28 | −7.17 [−10.07, −3.97] | −5.53 [−12.22, +0.90] | −8.82 [−13.10, −4.36] | same | same |
| pooled train + val without 084 | 79 | −3.40 [−5.37, −1.59] | +0.66 [−2.69, +3.77] (derived) | −7.47 [−9.86, −5.19] (derived) | ΔS: pooled_rule results.json, DECISIONS 459d005; split: derived | ΔS: registered 196a811 (2026-12-13 16:23) → result 459d005 (2026-12-15 01:12). Split: not registered (derived here, 2026-12-15) |
| pooled, the 42 | 41 | −2.49 [−4.95, −0.13] (derived) | +3.20 [−0.67, +6.87] (derived) | −8.18 [−11.05, −5.33] (derived) | derived | not registered (derived here) |
| pooled, the 38 | 38 | −4.74 [−7.52, −1.95] (derived) | −4.17 [−9.96, +1.06] (derived) | −5.32 [−9.37, −1.33] (derived) | derived | not registered (derived here) |

### I.2 Discrete + confidence − configuration 3

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 | 19 | −0.16 [−1.42, +1.02] | +1.72 [−0.63, +4.14] | −2.04 [−5.29, +1.00] | stage6 tables.md; DECISIONS 87f7ae3 (ΔS) | registered as an information row (ablation 1): b3547d2 (2026-12-13 11:22) → 87f7ae3 (2026-12-13 15:04) |
| val (20) | 20 | −0.28 [−1.35, +0.74] | +2.84 [+0.00, +5.39] | −3.41 [−6.57, +0.00] | stage6 tables.md | same |
| val, the 42 | 10 | −0.44 [−1.75, +0.89] | +4.12 [+0.28, +7.14] | −5.01 [−8.69, −0.58] | same | same |
| val, the 38 | 10 | +0.34 [−1.42, +2.07] | +0.00 [−1.45, +1.94] | +0.67 [−3.31, +4.84] | same | same |
| taiwei_cui_084 alone | 1 | −1.11 | +8.25 | −10.47 | same | same |
| train | 60 | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | stage1_rerank60 tables.md; DECISIONS febbf31 | 7c7e506 / 339a8a6 → febbf31 |
| train, the 42 | 32 | −2.60 [−4.80, −0.53] | −0.54 [−2.95, +1.64] | −4.67 [−7.65, −2.00] | same | same |
| train, the 38 | 28 | −3.84 [−6.09, −1.65] | −0.92 [−4.42, +1.88] | −6.76 [−10.71, −3.06] | same | same |
| pooled 79 | 79 | −2.35 [−3.77, −1.06] | −0.26 [−1.94, +1.27] (derived) | −4.44 [−6.43, −2.53] (derived) | ΔS: pooled_rule results.json, DECISIONS 459d005; split: derived | ΔS: 196a811 → 459d005. Split: not registered (derived) |
| pooled, the 42 | 41 | −2.21 [−4.11, −0.52] (derived) | +0.00 [−2.16, +1.96] (derived) | −4.42 [−7.05, −2.18] (derived) | derived | not registered (derived) |
| pooled, the 38 | 38 | −2.62 [−4.58, −0.87] (derived) | −0.75 [−3.65, +1.55] (derived) | −4.50 [−7.74, −1.23] (derived) | derived | not registered (derived) |

### I.3 Soft step + confidence − discrete + confidence (paired; "ablation 1")

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 | 19 | +1.59 [+0.47, +2.94] | +3.86 [+1.39, +6.93] | −0.68 [−2.50, +1.42] | stage6 tables.md; DECISIONS 87f7ae3 (ΔS); strength entry 64317e3 (split) | ΔS: registered b3547d2 (ablation 1, paired) → 87f7ae3. Split: reported in the stage6 tables at 87f7ae3 (Stage 6 registration names the split for the confirmation rows, not explicitly for ablation 1: unclear) |
| val (20) | 20 | +1.29 [+0.27, +2.64] | +3.91 [+1.66, +6.52] | −1.33 [−2.88, +0.77] | same | same |
| val, the 42 | 10 | +1.13 [+0.02, +2.80] | +4.90 [+2.39, +8.03] | −2.64 [−4.13, −0.34] | stage6 tables.md | same |
| val, the 38 | 10 | +1.86 [+0.36, +3.95] | +1.71 [−0.83, +5.61] | +2.01 [−0.75, +4.55] | same | same |
| taiwei_cui_084 alone | 1 | −0.26 | +4.12 | −4.65 | same | same |
| train | 60 | −1.70 [−3.09, −0.37] | +0.31 [−2.65, +3.09] | −3.70 [−5.02, −2.28] | ΔS: stage1_rerank60 tables.md, DECISIONS febbf31; split: strength entry 64317e3 ("raw d − c"), reproduced by the derived script | ΔS: registered 7c7e506 (d − c paired per scope) → febbf31. Split: registered 23f6e14 (2026-12-13 16:02) → 64317e3 (2026-12-13 16:10) |
| train, the 42 | 32 | −0.68 [−2.00, +0.75] | +2.82 [+0.08, +6.12] (derived) | −4.17 [−5.64, −2.63] (derived) | ΔS: febbf31; split derived | ΔS 7c7e506 → febbf31; split not registered (derived) |
| train, the 38 | 28 | −3.33 [−5.73, −0.94] | −4.61 [−9.16, +0.00] (derived) | −2.06 [−4.75, +0.55] (derived) | same | same |
| pooled 79 | 79 | −1.05 [−2.18, +0.07] (derived) | +0.92 [−1.50, +3.33] (derived) | −3.03 [−4.24, −1.80] (derived) | derived | not registered (derived here) |
| pooled, the 42 | 41 | −0.28 [−1.46, +0.96] (derived) | +3.20 [+0.72, +5.87] (derived) | −3.75 [−4.98, −2.38] (derived) | derived | not registered |
| pooled, the 38 | 38 | −2.12 [−4.07, −0.11] (derived) | −3.42 [−7.44, +0.36] (derived) | −0.82 [−3.06, +1.22] (derived) | derived | not registered |

### I.4 Information only (not the registered value): configuration 3 continued to 40k on val

Configuration 3's 6 val solves above G were continued to 40,000 iterations and re-scored with Stage 6's bootstrap (information only; no registered number changed). ΔS, registered value → value with configuration 3 continued:

| breakdown | soft step + confidence − configuration 3 | discrete + confidence − configuration 3 | soft step + confidence − discrete + confidence | configuration 3 S | Registration |
|---|---|---|---|---|---|
| val without 084 | +1.43 [−0.55, 3.34] → +1.32 [−0.84, 3.33] | −0.16 [−1.42, 1.02] → −0.27 [−1.68, 0.99] | +1.59 [0.47, 2.94], unchanged | 34.34 → 34.45 | information only; no registration (bd56149, 2026-12-14 21:27) |
| val (20) | +1.01 [−0.82, 2.86] → +0.92 [−1.07, 2.83] | −0.28 [−1.35, 0.74] → −0.37 [−1.60, 0.72] | +1.29 [0.27, 2.64], unchanged | 35.27 → 35.36 | same |

One call changes (a shadow pair on visaria_keval_017, pass → fail). Of the 6 continued solves, none met tolerance at 40k, and acharya_mrudula_094 stays above G.

### I.5 Screening set (12 train images; not a rule-6 breakdown; from stage2_dc / stage2_all)

| arm − configuration 3 (configuration 3 S 32.75) | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | Registration |
|---|---|---|---|---|
| soft step + confidence | −5.44 [−10.42, −1.26] | −4.86 [−14.53, +2.98] | −6.02 [−10.46, −1.75] | the Stage 1 screen's own registration was not traced here (unclear); these first-derivative rows are reused in Stage 2 (f9cf5ad) |
| discrete + confidence | −2.40 [−5.65, −0.08] | −1.42 [−6.96, +2.18] | −3.38 [−7.14, +0.41] | same |

Soft step + confidence − discrete + confidence on the 12: not stored (MISSING; derivable but not part of rule 6).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (pipeline-study): entries "Stage 6 (val confirmation): the final pipeline is NOT confirmed" (first committed 87f7ae3), "Stage 1 re-rank on all 60 train images: by S the order is d, e, c, f" (febbf31), "the pooled final-candidate rule is applied" (459d005), "strength checks on train" result (64317e3), Stage 2 entries (f9cf5ad and its addendum), registrations b3547d2, 7c7e506, 339a8a6, 196a811, 23f6e14.
- <Project>/pipeline_study/eval/stage6/tables.md (SHA-256 b16f476178ee… matches the prefix b16f476178ee742cbe42 in DECISIONS @ d05f4ac, entry 87f7ae3): "ΔS split" and "Paired comparison final.d_long − info.c_long" tables.
- <Project>/pipeline_study/eval/stage1_rerank60/tables.md (SHA-256 777ae415476a… matches 777ae415476ad9bd0994, entry febbf31): ΔS split and d − c paired.
- <Project>/pipeline_study/eval/pooled_rule/results.json (SHA-256 6e5e64f7c26a… matches the full hash in entry 459d005): pooled ΔS vs configuration 3.
- <Project>/pipeline_study/eval/stage2_all/tables.md (SHA-256 89cdf0588a71… matches 89cdf0588a71c5f5fdfe, Stage 2 addendum): screening rows.
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15 (report-assets): entry "Shared-region offsets in the input; configuration 3 continued to 40,000" (bd56149).

Notes:
- derived: codebase-report/scripts/report_tables/I_pooled_splits.py. It re-implements pipeline_eval's per_image / stats / paired, with the same bootstrap and pooled_rule.py's image order. Gate: it reproduces the stored pooled ΔS −3.40 [−5.37, −1.59], train d − c −1.70 [−3.09, −0.37], train 42 / 38 ΔS, and every val without 084 value above, exactly. Inputs (SHA-256): stage1_rerank60/rows.json b8c726ef5bd7e31b46d8d90b836bb041eb25b917d4e8aaab69e3b27586935275; losscheck60/rows.json 23ee889e5be2e4b5441c1e727eb36f02d89de72557366f32fc42a46650740837; stage6/rows.json ad5f1244ab888099d93d7eb7f3ba170129a832a141b0cc9e2131855fe211a448; stage1_rerank60/results.json 64087bd3e99c3f5aa01f6dd9f6f316fe5fec1a85d49d7e31588945090df999cc; stage6/results.json 0cbee1117ae97fe52dc580f03c756e9a204b07e588ca66cc9525e36bef55a41e (each matches its DECISIONS prefix).
- The pooled 42 has 41 images: 32 train + 9 val, because taiwei_cui_084 is one of the val 42.
- Train sources: the brief names stage2_dc / stage2_all as the train source, but those hold only the 12 screening images. The train-60 rows come from stage1_rerank60, the registered 60-image comparison that replaced the 12-image ranking. The pooled rule's train rows for soft step + confidence come from losscheck60 d_long (40k on amir_adnan_096), and its train S equals stage1_rerank60's (32.24).
- Inconsistencies: none between sources. The derived values equal every stored value they overlap.

## J. Diagnosis: newly failing shadow pairs under soft step + confidence vs configuration 3

Val diagnosis (val is development data from 8efa6d9 on). Newly failing = eligible at τ* 0.30, passes under configuration 3, fails under soft step + confidence.

### J.1 Newly failing shadow pairs, by cause (stage6_diag; relaxation = the pair readout, 0.95 · R at the max over the band)

| cause | soft step + confidence, val (20) | soft step + confidence, val without 084 | discrete + confidence on the same pairs, val (20) | discrete + confidence, val without 084 |
|---|---|---|---|---|
| newly failing, total | 55 | 42 | (same 55) | (same 42) |
| relaxed ≥ 0.5 (failed on the solve side) | 36 | 32 | 49 | 41 |
| suppressed by the confidence term, outside the cone | 9 | 4 | 5 | 1 |
| suppressed by the confidence term, inside the cone | 6 | 3 | 1 | 0 |
| weak soft step (soft step + confidence) / raw step missed (discrete + confidence) | 4 | 3 | 0 | 0 |
| partly relaxed, relaxation in [0.5, 0.9) (derived) | 31 | 27 | 34 | 26 |
| relaxation ≥ 0.9 (derived) | 5 | 5 | – | – |
| relaxation < 0.5 (derived) | 19 | 10 | – | – |

Registration: cause categories registered 8efa6d9 (2026-12-13 15:46) → result d807f41 (2026-12-13 15:52). The without-084 columns were added after the registration (stated as information only in d807f41). The [0.5, 0.9) band counts are not registered (derived here).

### J.2 Relaxation at the crossing, and where partial relaxation comes from

| quantity | value | source | Registration |
|---|---|---|---|
| soft step + confidence relaxation on the 36 relaxed newly failing pairs (val 20): median [q1, q3] | 0.730 [0.652, 0.827] | stage6_diag; d807f41 | supplementary, added after registration 8efa6d9 (post hoc, d807f41) |
| configuration 3 on the same 36 pairs: median [q1, q3] | 0.950 [0.950, 0.950] | same | same |
| mean relaxation of eligible shadow pairs: soft step + confidence, train / val / val without 084 | 0.794 / 0.732 / 0.764 | d807f41 | registered 8efa6d9 (item 4) → d807f41 |
| same, discrete + confidence | 0.865 / 0.850 / 0.891 | same | same |
| same, configuration 3 | 0.919 / 0.929 / 0.934 | same | same |
| pair-level shadow recall at ρ 0.5 (eligible): soft step + confidence, train (2252) / val (563) / val without 084 (466) | 88.8 % / 80.8 % / 85.8 % | same | same |
| same, discrete + confidence | 94.8 % / 94.8 % / 98.3 % | same | same |
| same, configuration 3 | 96.7 % / 97.7 % / 98.3 % | same | same |
| partly relaxed shadow pairs (relaxation in [0.5, 0.9)), train, soft step + confidence: n | 1059 | strength; 64317e3 | registered 23f6e14 (2026-12-13 16:02) → 64317e3 (2026-12-13 16:10) |
| sourced by the step / confidence inside the cone / cone alignment (confidence on an off-cone colour change): n (failure rate) | 319 (13.2 %) / 401 (24.2 %) / 339 (36.0 %) | same | same |
| share of partial relaxation from the confidence factor | 70 % (401 + 339 = 740 of 1059; the step sources 30.1 %) | same | same |
| partial pairs that the confidence factor alone / the step alone / both would hold below 0.9 | 765 / 392 / 179 | same | same |
| factor medians at the pair's argmax pixel: f_step / f_conf | 0.974 / 0.914 | same | same |

Source of a partial pair (registered in 23f6e14): the factor with the larger shortfall, −ln f_step against −ln f_conf, at the pair's argmax pixel. Cone alignment = the confidence factor on a pair whose colour change lies outside the material detector's ISD cone (θ = arccos(cos7) > 3.43°). Confidence suppression = the confidence factor on a pair inside the cone.

### J.3 Weak shadow bands: prevalence, train vs val

Definition: a weak band is relaxation in [0.5, 0.8) under soft step + confidence (pair readout), among the eligible shadow pairs (τ* 0.30) that soft step + confidence relaxes (≥ 0.5). The bands are those registered for the strength checks (23f6e14: < 0.5, 0.5–0.8, 0.8–0.9, ≥ 0.9). In stage6_diag the relaxed range is split 0.5–0.8 / 0.8–0.9 / 0.9–0.95.

| set | eligible shadow pairs relaxed (≥ 0.5) by soft step + confidence | in [0.5, 0.8) (weak) | share weak | failure rate 0.5–0.8 / 0.8–0.9 / 0.9–0.95 | Registration |
|---|---|---|---|---|---|
| train (60) | 2000 | 482 | 24.1 % (derived; entry: "24 %") | 33.4 / 17.3 / 6.3 % (n 482 / 577 / 941) | supplementary, added after registration 8efa6d9 (post hoc, d807f41) |
| val without 084 (19) | 400 | 132 | 33.0 % (derived; entry: "33 %") | 31.8 / 20.7 / 6.6 % (n 132 / 87 / 181) | same |
| val (20) | 455 | 164 | 36.0 % (derived) | 38.4 / 21.7 / 8.1 % (n 164 / 106 / 185) | same |

- Re-weighted to train's mix of strengths, val without 084 would fail at 16.7 %, against train's 16.0 % (d807f41).
- Related (confidence-sub 8c426ab; val without 084; the top soft step + confidence configuration there, capveto D4 σd 3 at w 0.10): thin-shadow shadow pairs relaxed 75.2 %, against 96.1 % for discrete + confidence and 94.6 % for the discrete candidate. Registration: 913fc5d (2026-12-12 16:41) → 8c426ab (2026-12-12 16:54); whether the thin-shadow readout itself was named in 913fc5d: unclear.

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: "Stage 6 diagnostics: registration" (8efa6d9); "Stage 6 diagnostics: d's val shadow loss is mostly on the solve side…" (d807f41); "strength checks on train: registration" (23f6e14) and result (64317e3), including its "Correction to the Stage 6 verdict".
- <Project>/pipeline_study/eval/stage6_diag/results.json (SHA-256 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048 matches the full hash in d807f41) and tables.md (645b1d39a439… matches).
- <Project>/pipeline_study/eval/strength/results.json (SHA-256 d0b5da9a1bef… matches the full hash in 64317e3); tables.md (948dc5ee4a4e… matches).
- illumination_edge/DECISIONS.md @ 8c426ab, 2026-12-12 (confidence-sub): "Soft step + confidence: it ties discrete + confidence on val without 084…".

Notes:
- derived: codebase-report/scripts/report_tables/J_partial_newfail.py. It computes the band counts of the 55 / 42 newly failing pairs from new_fail_cases, and the weak-band shares from supplementary_strength. Input: stage6_diag/results.json, SHA-256 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048.
- Inconsistencies: the Stage 6 diagnostic's verdict ("level, not suppression", d807f41) is qualified by the strength-check entry (64317e3): partial relaxation on train is 70 % from the confidence factor. The later entry records this itself as a correction ("suppression" in d807f41 meant suppression below 0.5). Both are reported; no value conflicts.

## K. Failing-pair review (val): verdict × pair type × arm

MISSING: no committed verdict counts (verdict × pair type × arm for configuration 3, discrete + confidence, soft step + confidence), no verdict definitions, and no "open" marks exist at any pinned commit. Whether the "open" pairs have since been reviewed therefore cannot be answered from committed sources. Nearest files checked:
- illumination_edge/report_assets/README.md @ 4b68b92, 2026-12-14, section "Val pair review (review/val_pairs/)". It lists steps 2–6 (evaluator re-grade, pair CSVs, newly failing shadow pairs by failed test, crop sheets "pairs needing review", done for adke_neel_074 and acharya_mrudula_039). No verdicts.
- DECISIONS @ 4b68b92: the only review entry is "Evaluator rule: three clauses documented in METRICS.md" (bdf838c). It has no verdicts.
- `git grep -i verdict` over report_assets @ 4b68b92: no hit. Every DECISIONS copy at the pins: no "failing-pair review" entry.
- <Project>/report_assets/review/val_pairs/step4_counts.md (0b07348cd13c…) and step4b_newfail_by_test.md (873dfd656896…): no committed hash, so not valid sources. They hold no verdicts either.

What is committed: failing pairs by type and arm (val, τ 0.30), from the straddle-sensitivity entry. The 084 column is derived by subtraction (val 20 − val without 084).

| pair type | arm | failing, val without 084 | failing, taiwei_cui_084 (derived) | failing, val (20) | eligible, val without 084 / 084 / val |
|---|---|---|---|---|---|
| shadow | configuration 3 | 66 | 55 | 121 | 466 / 97 / 563 |
| shadow | discrete + confidence | 74 | 63 | 137 | same |
| shadow | soft step + confidence | 92 | 67 | 159 | same |
| material | configuration 3 | 241 | 18 | 259 | 442 / 86 / 528 |
| material | discrete + confidence | 232 | 9 | 241 | same |
| material | soft step + confidence | 229 | 5 | 234 | same |
| shadow, newly failing vs configuration 3 | soft step + confidence | 42 | 13 | 55 | (stage6_diag, d807f41) |

Registration: counts only, not a comparison (information-only entry df8e584, 2026-12-14 19:27). Not registered.

Sources:
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15: "Straddle sensitivity of the registered val comparison" (df8e584). It gives failing shadow and material counts per arm on val 20 and without 084, and eligible counts (i 563 / 466, m 528 / 442). Its input review/val_pairs/pairs_full.json has SHA-256 6b9f597bce3c80c618a419d1e846260103b9b76bb325c440e2cdec48f0def153 (recorded there; current file matches).
- illumination_edge/DECISIONS.md @ d05f4ac: d807f41 (55 / 42 newly failing; 13 on 084).

Notes:
- MISSING: verdict × pair type × arm; verdict definitions; the status of "open" pairs. Nearest files: as listed above.
- Inconsistencies: none. The unverified step4_counts.md failing totals (66 / 92 / 74; 121 / 159 / 137) agree with df8e584.

## L. Single cues for lightness-like material edges

Every single cue screened for un-relaxing material edges that the smoothness weight wrongly relaxes (train 60, pair
level), with the level control where one was run, any solve, and the verdict.

### L1. Pair level (train 60)

| # | Cue (base arm) | What it uses | Caught material / lost shadow (pairs) | Net, points [95% CI] | Against level control | AUC (if measured) | Verdict | Registration |
|---|---|---|---|---|---|---|---|---|
| 1 | Ceiling contour (voting, setting C) subtracted from the discrete candidate | voted bright-band contours of the illumination ceiling; candidate's illumination mask minus the contour mask | n/a (different readout: missed material caught 26.7%, shadow called 5.6%, score +21.2 train) | subtraction net (pp, against the discrete candidate; = reduction in material false relaxation + change in shadow recall): train +3.9 [+1.0, +7.1]; val without 084 +3.3 [+0.8, +5.9]; val +3.1 | none run | none | Subtraction route passes its gate; region route fails (val without 084 −1.3 [−6.1, +4.1]); no solve result found (pipeline_eval.py @ d05f4ac excludes "ceiling_contour" bundles from every stage; its comment: region bundles not gated) | reg. 8e2cfb7 2026-12-12 18:29 → result b95ffba 2026-12-12 19:36 |
| 2 | Ceiling contour on soft step + confidence (round 1) | R = 0 where the ceiling-contour subtraction lowers the candidate's R | 95 / 70 | +1.72 [−0.31, +3.98] | none run | 0.8614 vs 0.8583, ΔAUC +0.0030 [−0.0100, +0.0185] | Fails its bar | reg. 56f068f 2026-12-13 14:07 → c341fd9 2026-12-13 14:12 |
| 3 | α-gated ceiling contour on soft step + confidence (α ≤ 4.70°) | as 2, only on images with α_map ≤ 4.70°; α gate chosen after round 1's tercile result (post hoc) | 48 / 24 | +1.37 [−0.11, +3.19] | +0.61 [−0.47, +2.33] (+12 material pairs; control 36 / 24, net +0.76 [−0.53, +2.19]) | ΔAUC +0.0081 [−0.0026, +0.0219] | Passed the screen; fails at the solve; not more than a level change | cue: reg. 2ff404f 2026-12-13 14:32 → c49a563 14:42; control: reg. 295b11d 15:29 → 617db66 15:39 (control defined after the cue's result) |
| 4 | Ceiling contour on discrete + confidence | as 2, on discrete + confidence, every image | 127 / 80 | +2.90 [+0.74, +5.24] | −4.55 [−7.52, −1.24] (−90 material pairs; control 217 / 80, net +7.44 [+4.87, +10.18]) | 0.8260 vs 0.8290, ΔAUC −0.0030 [−0.0158, +0.0101] | Passed the screen; dominated by its level control | reg. 4d761bb 2026-12-13 20:04 → a0e59d1 2026-12-13 20:15 |
| 5 | Ceiling contour + groove fix on discrete + confidence | as 4 plus the step rule on groove flanks (post hoc, after round 4's 039 diagnostic) | 148 / 90 | +3.52 [+0.60, +7.07] | −4.95 [−8.83, −0.33] (−98; control 246 caught) | n.r. | Passed the screen; dominated by its level control; built, then cancelled by the owner (not result-driven) | reg. 6ed912d 2026-12-13 20:51 → abf3e12 2026-12-13 23:38 |
| 6 | Illumination floor on discrete + confidence (q1, margin 0.1) | flank step above a label-free shadow depth from the discrete + confidence solve | 3 / 0 | +0.15 [+0.00, +0.44] | no control possible (no shadow pair lost) | n.r. | Passed the screen; barely fires; not built | reg. 6ed912d → abf3e12 (as 5) |
| 7 | Level control, α-gated ceiling contour (soft step + confidence) | plain power reduction w^p of the arm's relaxation, matched on lost shadow pairs | 36 / 24 | +0.76 [−0.53, +2.19] | (is the control) | n.r. | Reference | reg. 295b11d 2026-12-13 15:29 → 617db66 15:39 |
| 8 | Level control, contour continuity (soft step + confidence) | as 7 | 196 / 164 | +2.69 [−0.00, +5.35] | (is the control) | n.r. | Reference | reg. 295b11d → 617db66 |
| 9 | Level control on discrete + confidence (w_c^0.6522) | as 7, matched to row 4's 80 lost shadow pairs | 217 / 80 | +7.44 [+4.87, +10.18] | (is the control) | AUC unchanged | Reference; beats every single cue at pair level | reg. 4d761bb → a0e59d1 |
| 10 | Contour ratio test, sizing (round 1) | crossings of relaxed curves with material boundaries | sizing only: 62 of 662 wrongly relaxed material pairs on a crossing curve | 9.4% [4.0, 14.4] (bar 20%) | none | none | Fails sizing; not built | reg. 56f068f → c341fd9 |
| 11 | Contour ratio test, whole contour (round 2), best t 0.3 | 3-channel log-step difference across crossings; un-relax the whole curve | 93 / 201 | −4.14 [−7.60, −1.40] | none | n.r. | Fails | reg. 2ff404f → c49a563 |
| 12 | Local contour ratio test, t 0.8 (soft step + confidence) | as 11 within 15 px of the crossing; best of 12 settings (post hoc) | 9 / 3 | +0.32 [−0.09, +0.83] | a level control losing the same 3 shadow pairs catches 5 material pairs (counts only) | covered pairs only: 0.72–0.83 (cue_summary) | Passed the screen (tiny); fails at the solve | reg. 295b11d → 617db66 |
| 13 | Contour continuity, L 20 (soft step + confidence) | un-relax nodes on linked contours shorter than L; L 20 best of 4 (post hoc) | 210 / 164 | +3.40 [−0.15, +6.91] | +0.71 [−0.58, +2.30] (+14 material pairs) | ΔAUC −0.0054 [−0.0139, +0.0024] | Passed the screen; fails at the solve; not more than a level change | cue: reg. 2ff404f → c49a563; control: reg. 295b11d → 617db66 |
| 14 | Texture continuity on discrete + confidence (best: window 7, offset 3, p95) | orientation histogram and gradient energy across the edge | 26 / 30 | −0.01 [−1.04, +1.02] | −3.64 [−5.21, −2.14] (−72) | AUC of the dissimilarity 0.604 [0.559, 0.647] (range 0.56–0.60 over settings) | Fails | reg. 2238bcd 2026-12-14 08:47 → e85615b 08:55 |
| 15 | SAM 2.1 contour rule on discrete + confidence (s 0.8) | share of a contour's centres within 2 px of a SAM 2.1 base-plus segment boundary | 180 / 171 | +1.57 [−1.42, +4.21] | −10.86 [−15.54, −6.64] (−215) | patch level 0.726 [0.688, 0.764]; pair score 0.456 | Fails | reg. 87e9028 2026-12-14 09:07 → 6c7500d 09:09 |
| 16 | SAM 2.1 per-point rule on discrete + confidence (offset 5, patch 5, purity 0.7, both models) | SAM labels of each edge point's two side patches (post hoc design, after round 7) | 215 / 301 | −2.37 [−7.00, +1.89] | −304 material pairs (counts only) | 0.667 [0.631, 0.700] (0.62–0.67 over settings) | Fails: every setting has a negative net | reg. dac8acf 2026-12-14 09:19 → 1ab0b0a 09:24 |
| 17 | Thin bright band on discrete + confidence (W 16, L 20) | bright-band profile class with half-max width ≤ W, linked along the band to ≥ L centres; W / L best of a 12-cell grid (post hoc) | 41 / 16 | +1.37 [+0.36, +2.34] | against a random control (same number of centres): +0.97 [+0.06, +1.85]; incremental to cue fusion q02: +0.45 [−0.20, +1.09], vs control +0.22 [−0.41, +0.87] | n.r. | Small, positive alone; adds nothing measurable to cue fusion q02 | not registered; result c758cb3 2026-12-14 14:43 (post hoc) |
| 18 | L step below the image's confident-shadow P25, pair level (on configuration 3 / on discrete + confidence) | round-1 log L step at the pair ends vs the image's confident-shadow L steps; direction and P25 chosen among 15 variants (post hoc) | failing material flagged 197 / 201; shadow flagged 80 / 125 | failing-material net +6.45 [+4.04, +8.87] / +4.68 [+2.07, +7.35] | +7.19 [+4.92, +9.42] (+142 failing material) / +3.80 [+1.13, +6.57] (+75) | n.r. | Proposed for a two-round solve; became row 19 | not registered; result 16e288b 2026-12-14 19:15 (post hoc) |
| 19 | L-step flag, pixel level, P25 (on configuration 3 / on discrete + confidence) | row 18 at the k = 7 edge centres; un-relax within 5 px | train 60: caught 430 (120 failing) / lost 92; 446 (149) / 124. Val 19: 98 (22) / 28; 115 (47) / 41 | train failing-material net +2.02 [−0.30, +4.27] / +2.07 [−0.43, +4.64] | train: +3.08 [+0.89, +5.27] / +1.21 [−1.79, +4.08]; **val 19 gate: +0.59 [−4.41, +4.44] / −0.76 [−8.03, +6.68]** | n.r. | Fails the val gate for both arms; two-round solve not run | reg. d64018c 2026-12-14 20:34 → 10d97b8 20:41 (direction and P25 post hoc from row 18) |

Rates for rows 2–17: over all train material (1,980) and shadow (2,275) pairs. Rows 18–19 count only failing material
pairs as caught (failing at τ* 0.30). Row 1's net is the ceiling-contour branch's subtraction net (pp, reduction in
material false relaxation + change in shadow recall against the discrete candidate; val without 084: 5.9 − 2.6), not the same quantity as rows 2–17.

### L2. 039 diagnostic (val image acharya_mrudula_039; failing material pairs caught of 25 (configuration 3's failing set) or 26 (discrete + confidence's own); shadow pairs lost of 33)

| Cue | Material caught | Shadow lost |
|---|---|---|
| Ceiling contour on discrete + confidence | 2 | n.r. |
| Ceiling contour + groove fix | 2 | n.r. (2 more than row 4) |
| Illumination floor q1 | 0 | 0 |
| Texture continuity | 0–6 (most settings 1) | 0 |
| SAM 2.1 contour rule | 0 | 0 |
| SAM 2.1 per-point rule | 5 | 0 |
| Thin bright band | 0 | 0 |
| L step below P25, pair level (configuration 3 / discrete + confidence) | 2 / 2 | 1 / 0 |
| L-step flag, pixel level (configuration 3 / discrete + confidence) | 2 / 0 | 1 / 0 |
| Rounds 1–3 (soft step + confidence) | not read (train only) | not read |

### L3. Solved results of the single cues (pair-level passes that were built)

| Arm | Scope | ΔS vs base arm [95% CI] | ΔS vs configuration 3 [95% CI] | ΔER shadow / ΔER material vs base | Guards | Verdict | Registration |
|---|---|---|---|---|---|---|---|
| α-gated ceiling contour on soft step + confidence | train 60 | vs soft step + confidence −0.07 [−0.26, +0.14] | n.r. | +0.31 / −0.45 | not blocked | fails | reg. 4744a0e 2026-12-13 15:29 → f2aabea 2026-12-13 16:39 (final in c1d0b24 23:27) |
| contour continuity L 20 on soft step + confidence | train 60 | −0.06 [−0.55, +0.39] | n.r. | +1.11 / −1.23 | blocked: shadow mean E | fails | as above |
| level control for the α-gated ceiling contour | train 60 | −0.03 [−0.21, +0.15] | n.r. | +0.13 / −0.19 | not blocked | fails | reg. 902d667 2026-12-13 16:11 → c1d0b24 23:27 |
| level control for contour continuity | train 60 | +0.21 [−0.33, +0.74] | n.r. | +1.33 / −0.91 | blocked: shadow mean E | fails | as above |
| local contour ratio test t 0.8 | train 60 | +0.03 [−0.09, +0.16] | n.r. | +0.31 / −0.26 | not blocked | fails | as above |
| + ceiling contour (on discrete + confidence) | pooled 79 | vs discrete + confidence −0.04 [−0.60, +0.55] | −2.39 [−3.90, −0.97] | +0.77 / −0.86 | not blocked | ties discrete + confidence | reg. 23ca857 2026-12-13 20:17 → 20158c6 2026-12-14 00:57 |
| + ceiling contour | train 60 | −0.28 [−0.87, +0.33] | −3.18 [−5.01, −1.54] | n.r. | n.r. | | |
| + ceiling contour | val without 084 | +0.96 [−0.32, +2.98] | +0.80 [−0.85, +2.82] | n.r. | blocked: long-range mean E (as discrete + confidence) | worse on val | |
| + ceiling contour | val 20 | +0.79 | n.r. | n.r. | n.r. | | |
| + ceiling contour | pooled, the 42 / the 38 | +0.03 / +0.09 | n.r. | n.r. | n.r. | | |
| + level control (on discrete + confidence) | pooled 79 | −0.91 [−1.70, −0.12] | −3.26 [−4.83, −1.77] | +0.55 / −2.37 | blocked: shadow mean E (Δ mean E shadow vs discrete + confidence +1.12 [+0.56, +1.69]) | blocked | reg. 95fef91 2026-12-13 20:25 → 20158c6 2026-12-14 00:57 |
| + level control | train 60 | −1.27 [−2.17, −0.40] | −4.17 [−6.10, −2.42] | n.r. | n.r. | | |
| + level control | val without 084 | +0.70 [−0.84, +2.73] | +0.54 [−1.81, +3.09] | +3.22 / −1.81 | blocked: long-range mean E | worse on val | |
| + level control | val 20 | +0.84 | n.r. | n.r. | n.r. | | |
| + level control | pooled, the 42 / the 38 | −0.26 / −2.09 [−3.53, −0.71] | n.r. | n.r. | n.r. | | |

Sources:
- illumination_edge/docs/cue_summary_for_report.md @ 872c20d, 2026-12-14 (rows 2–19 of L1, L2; cross-checked)
- illumination_edge/DECISIONS.md @ 872c20d, 2026-12-14 (contour-on-d rounds 1–9 result entries, thin-band entry,
  iteration-screens entry, L-step registration and results entries: caught / lost counts, nets, controls, AUCs)
- illumination_edge/docs/thinband_screen_2026-12-14.md @ 872c20d, 2026-12-14 (row 17, random control and incremental)
- illumination_edge/docs/iteration_screens_2026-12-14.md @ 872c20d, 2026-12-14 (row 18)
- illumination_edge/docs/lstep_check_2026-12-14.md @ 872c20d, 2026-12-14 (row 19)
- illumination_edge/DECISIONS.md @ b95ffba, 2026-12-12 ("Ceiling contour integration results", row 1)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries "cue run complete on the 60 train images" (c1d0b24),
  "c_ceil and c_lvl at the optimum" (20158c6): L3)
- git log of contour-on-d / pipeline-study / ceiling-contour for registration and result commit times
Notes:
- Cross-check of cue_summary_for_report.md against the DECISIONS entries it cites: every net, CI, control difference,
  AUC and solve figure copied above matches the underlying entry. The pipeline-study entry 77dc8bc ("c_tex and c_samp
  standing plans are closed") also records that the summary's solve-level column was checked against 20158c6 and
  471aaf2.
- Row 12's AUC (0.72–0.83) is from cue_summary's prose ("The ratio test's AUC of 0.72–0.83 covered too few pairs");
  not re-located in the round 3 entry. Treat as from cue_summary only.
- Row 1 is not in cue_summary (it predates the contour-on-d line); its net is a different quantity (see the note
  under L1). Its "score" = missed material caught − shadow called, train.
- L2 for 039: the failing-set size (25 vs 26) differs by row as cue_summary states; rows 4–6 use 25.
- MISSING: lost-shadow counts for 039 under rows 4 and 5 ("n.r." in cue_summary; nearest file checked: DECISIONS @
  872c20d round 4 and round 5 entries). ΔS vs configuration 3 for the soft step + confidence cue arms in L3 (not in
  the c1d0b24 / f2aabea entries; nearest checked: DECISIONS @ d05f4ac, those entries). Val results for any
  soft step + confidence cue arm (train-only by design: none exists).
- Illumination ceiling iterations 1–2 (sobel-base, pre-contour) are not tabulated as separate rows; their point-call
  scores appear only as references in row 1's source entry (v2 point calls +18.1 / +17.3 / +17.2 train score).
- lstep_check is placed here (rows 18–19) and in P; it is not relevant to the Sobel family (Q).

## M. Cue fusion

Gradient-boosted trees over 13 label-free cues at relaxed edge points of discrete + confidence; un-relax points whose
P(material) is above a threshold set to lose 2 / 5 / 10% of relaxed train shadow pairs out of fold.

### M1. Definition and pair-level fit (train 60)

| Item | Value |
|---|---|
| 13 cues (at each relaxed k = 7 edge centre / training pair point) | 1. relaxation of discrete + confidence (1 − w); 2. cone alignment angle to the map ISD (degrees); 3. soft-step strength s_soft (w 0.10); 4. confidence factor R / k(d) (= 1 − the confidence spread where the raw step is in reach); 5. flank step magnitude; 6. image α (α_map); 7–10. SAM 2.1 side patches (offset 5, patch 5): "different majority label" for base-plus and for small, and the smaller side purity for each; 11–12. texture dissimilarity D (window 7, offset 3) and its abstain flag; 13. ceiling-contour call (setting C's voted mask within 2 px) |
| Training units | annotated shadow and material pairs relaxed (≥ 0.5) by discrete + confidence: 2,141 shadow, 1,051 material, at the k = 7 point |
| Model | depth-3 gradient-boosted trees (project numpy fit_gbt: 100 trees, learning rate 0.1, min leaf 20, λ 1, 32 quantile bins; NaN → training median). Logistic regression fitted beside (L2, C 1); the arm uses the model with higher pooled out-of-fold AUC |
| CV scheme | 5 folds by image (12 images each), numpy default_rng(0) permutation of the sorted train stems; each train image scored by the model fitted on the other four folds; val / test images use the all-60 refit |
| Out-of-fold AUC (material vs shadow), image-bootstrap CI | trees 0.907 [0.879, 0.936] (the arm's model); logistic 0.891 [0.858, 0.923] |
| Threshold definition | t_q = the (1 − q) quantile of out-of-fold P(material) over the relaxed train shadow pairs, so a share q of them score ≥ t_q; q ∈ {2%, 5%, 10%} |
| Thresholds | q02 0.8259; q05 0.6454; q10 0.4792 (full values in folds.json) |
| Rule | un-relax (R = 0) within 5 px of centres with P ≥ t_q, strictly nearer them than the other centres |
| Feature-set provenance | chosen on the same 60 train images after rounds 4–8 (in-sample; CV guards the fit, not the choice) |

| Setting | Caught material | Lost shadow | Net, points [95% CI] | Level control caught material (derived: arm − difference) | Arm − control: caught material; net | ΔAUC [CI] | Worst-case shadow guard: Δ ER shadow / Δ shadow mean E | 039 (of 25 / of 33) | Registration |
|---|---|---|---|---|---|---|---|---|---|
| cue fusion q02 | 140 | 9 | +6.68 [+4.65, +8.86] | 15 | +125; +6.31 [+4.32, +8.40] | +0.016 [+0.009, +0.023] | +0.27 [+0.00, +0.61] / +0.23 [+0.05, +0.46] | 2 / 0 | reg. METRICS.md "Contour on d, round 9", 37f6a00 2026-12-14 09:31 → 3160cd0 2026-12-14 09:50 (features post hoc) |
| cue fusion q05 | 247 | 32 | +11.07 [+8.48, +14.07] | 98 | +149; +7.53 [+4.75, +10.37] | +0.027 [+0.017, +0.037] | +0.98 [+0.36, +1.67] / +1.10 [+0.47, +1.83] | 4 / 0 | as q02 |
| cue fusion q10 | 339 | 66 | +14.22 [+10.93, +17.90] | 178 | +161; +8.13 [+5.01, +11.44] | +0.026 [+0.014, +0.039] | +1.95 [+0.86, +3.25] / +2.52 [+1.27, +3.91] | 6 / 0 | as q02 |

- Pair-level scopes at q02: the 42 +6.77, the 38 +6.33; α low +9.92, mid +4.66, high +6.07 (every scope and α tercile
  positive with CI above 0 at all three settings).
- Importances (all-60 trees): step 0.18, relaxation 0.15, SAM base-plus "different" 0.14, α 0.12, cone 0.12,
  confidence 0.09.

### M2. Solved results (Stage 1 first derivative, cap 20k, continued to 40k above G; 240 / 240 solves)

S of the references: see the second table. All CIs paired 95% image bootstrap (B 2,000, rng 0).

| arm | scope | S | ΔS vs configuration 3 | ΔS vs discrete + confidence | ΔER shadow vs configuration 3 | ΔER material vs configuration 3 | ΔER shadow vs discrete + confidence | ΔER material vs discrete + confidence | Δ mean E shadow vs configuration 3 | blocked by (vs configuration 3) |
|---|---|---|---|---|---|---|---|---|---|---|
| cue fusion q02 | train 60 | 33.62 | -3.22 [-5.06, -1.62] | -0.32 [-0.94, +0.30] | -0.13 [-2.07, +1.71] | -6.30 [-9.02, -3.89] | +0.53 [+0.06, +1.01] | -1.17 [-2.33, +0.06] | +1.35 [-0.14, +2.88] | none |
| cue fusion q02 | val without 084 (19) | 33.38 | -0.96 [-3.05, +0.80] | -0.80 [-1.91, +0.14] | +2.15 [-0.25, +4.49] | -4.07 [-9.00, +0.24] | +0.43 [-0.49, +1.51] | -2.04 [-4.26, +0.00] | +2.17 [-0.07, +4.21] | long-range mean E |
| cue fusion q02 | val 20 | 34.31 | -0.96 [-2.82, +0.55] | -0.67 [-1.72, +0.11] | +3.20 [+0.43, +5.57] | -5.11 [-9.26, -0.72] | +0.36 [-0.36, +1.30] | -1.70 [-3.77, +0.00] | +4.82 [+0.43, +9.10] | none |
| cue fusion q02 | pooled 79 | 33.62 | -2.77 [-4.26, -1.38] | -0.42 [-0.95, +0.17] | +0.26 [-1.49, +1.74] | -5.81 [-8.14, -3.67] | +0.52 [+0.09, +0.91] | -1.36 [-2.37, -0.25] | +1.49 [+0.24, +2.83] | none |
| cue fusion q02 | pooled 79, the 42 | 33.38 | -2.49 [-4.47, -0.71] | -0.28 [-0.95, +0.41] | +0.79 [-1.55, +2.74] | -5.76 [-8.66, -3.03] | +0.79 [+0.19, +1.36] | -1.34 [-2.56, +0.00] | +2.40 [+0.54, +4.09] | shadow mean E |
| cue fusion q02 | pooled 79, the 38 | 35.25 | -3.34 [-5.24, -1.52] | -0.72 [-1.51, +0.01] | -0.75 [-3.68, +1.48] | -5.93 [-9.09, -2.67] | +0.00 [-0.42, +0.44] | -1.43 [-2.98, -0.17] | -0.25 [-1.40, +0.91] | none |
| cue fusion q05 | train 60 | 33.10 | -3.74 [-5.65, -2.06] | -0.84 [-1.63, -0.06] | -0.27 [-2.23, +1.56] | -7.21 [-10.02, -4.77] | +0.40 [-0.31, +1.11] | -2.08 [-3.43, -0.70] | +1.73 [+0.15, +3.33] | none |
| cue fusion q05 | val without 084 (19) | 33.04 | -1.30 [-3.56, +0.45] | -1.14 [-2.57, +0.24] | +2.15 [-0.24, +4.41] | -4.75 [-9.41, -0.66] | +0.43 [-1.26, +2.28] | -2.71 [-4.94, -0.45] | +2.30 [-0.05, +4.42] | long-range mean E |
| cue fusion q05 | val 20 | 34.11 | -1.17 [-3.25, +0.29] | -0.88 [-2.23, +0.23] | +3.73 [+0.46, +6.62] | -6.06 [-10.11, -1.56] | +0.89 [-0.85, +2.50] | -2.65 [-4.61, -0.77] | +6.48 [+0.49, +13.09] | long-range mean E |
| cue fusion q05 | pooled 79 | 33.13 | -3.26 [-4.80, -1.86] | -0.91 [-1.58, -0.23] | +0.15 [-1.55, +1.60] | -6.66 [-9.01, -4.49] | +0.40 [-0.23, +1.07] | -2.22 [-3.36, -1.01] | +1.83 [+0.51, +3.26] | shadow mean E |
| cue fusion q05 | pooled 79, the 42 | 32.93 | -2.94 [-5.06, -1.10] | -0.73 [-1.56, +0.15] | +0.62 [-1.62, +2.69] | -6.50 [-9.45, -3.77] | +0.62 [-0.33, +1.57] | -2.08 [-3.37, -0.65] | +2.82 [+0.98, +4.68] | shadow mean E |
| cue fusion q05 | pooled 79, the 38 | 34.63 | -3.95 [-5.97, -2.13] | -1.33 [-2.48, -0.26] | -0.75 [-3.55, +1.35] | -7.16 [-10.63, -3.79] | +0.00 [-0.62, +0.70] | -2.66 [-4.90, -0.63] | -0.07 [-1.26, +1.19] | none |
| cue fusion q10 | train 60 | 32.98 | -3.86 [-5.91, -2.10] | -0.96 [-1.89, -0.03] | -0.04 [-2.21, +1.94] | -7.67 [-10.82, -4.87] | +0.62 [-0.18, +1.47] | -2.53 [-4.10, -0.84] | +2.19 [+0.43, +3.84] | none |
| cue fusion q10 | val without 084 (19) | 33.67 | -0.67 [-3.38, +1.67] | -0.51 [-2.55, +1.62] | +3.86 [+0.25, +8.04] | -5.20 [-10.12, -1.10] | +2.15 [-1.01, +6.38] | -3.17 [-5.44, -0.94] | +3.47 [+0.39, +6.37] | long-range mean E |
| cue fusion q10 | val 20 | 34.72 | -0.56 [-2.98, +1.40] | -0.27 [-2.09, +1.52] | +5.33 [+1.13, +9.14] | -6.44 [-10.54, -2.04] | +2.49 [-0.44, +5.84] | -3.03 [-4.95, -1.12] | +7.58 [+1.13, +14.14] | shadow mean E, long-range mean E, shadow leak fraction |
| cue fusion q10 | pooled 79 | 33.15 | -3.25 [-4.91, -1.70] | -0.90 [-1.72, -0.05] | +0.63 [-1.33, +2.41] | -7.12 [-9.71, -4.71] | +0.88 [+0.00, +1.90] | -2.68 [-3.96, -1.25] | +2.41 [+0.95, +3.87] | shadow mean E |
| cue fusion q10 | pooled 79, the 42 | 33.24 | -2.64 [-4.92, -0.65] | -0.43 [-1.43, +0.62] | +1.63 [-0.83, +4.08] | -6.90 [-10.27, -3.81] | +1.63 [+0.44, +3.05] | -2.48 [-3.98, -0.86] | +3.73 [+1.81, +5.56] | shadow mean E |
| cue fusion q10 | pooled 79, the 38 | 34.06 | -4.53 [-6.80, -2.55] | -1.90 [-3.37, -0.56] | -1.28 [-4.50, +1.26] | -7.77 [-11.33, -4.56] | -0.53 [-1.50, +0.46] | -3.27 [-5.88, -0.87] | -0.12 [-1.54, +1.33] | none |

| scope | configuration 3 S | discrete + confidence S | blocked (discrete + confidence) |
|---|---|---|---|
| train 60 | 36.84 | 33.94 | none |
| val without 084 (19) | 34.34 | 34.18 | long-range mean E |
| val 20 | 35.27 | 34.99 | long-range mean E |
| pooled 79 | 36.39 | 34.04 | none |
| pooled 79, the 42 | 35.87 | 33.66 | none |
| pooled 79, the 38 | 38.58 | 35.96 | none |

- Shadow pairs relaxed only 0.5–0.9 (pooled 79; share, failure rate): discrete + confidence 25.7%, 33.4%; q02 25.4%,
  34.6%; q05 25.1%, 33.7%; q10 24.6%, 34.4%. Share ≥ 0.9: 69.8%, 69.7%, 69.1%, 68.2%.
- Decisive guard (pooled 79 vs configuration 3, tolerance rule): q02 passes every guard (closest: shadow mean E +1.49
  [+0.24, +2.83], lower bound under 0.5); q05 and q10 blocked by shadow mean E (+1.83 [+0.51, +3.26], +2.41
  [+0.95, +3.87]).
- Pooled final-candidate rule (applied 01:10 Tuesday, 459d005): cue fusion q02 is the final candidate (lowest pooled S
  among arms passing every guard). Reopened at 08:08 by a recorded deviation (9a6d23a); not re-applied at d05f4ac.
- Registration (solved): reg. d33241c 2026-12-14 10:12 (arms; scoring "as c_ceil", pooled 79 and per split, guards)
  → result 471aaf2 2026-12-14 13:36. The pooled rule and guards: 196a811 2026-12-13 16:23; tolerance rule 7ba22fc
  2026-12-12 20:15. The 42 / the 38 rows: present in the committed tables; their registration is unclear (not named
  in d33241c).

Sources:
- edge_pipeline/docs/METRICS.md @ 872c20d, 2026-12-14 ("Contour on d, round 9": cues, model, CV, threshold rule)
- illumination_edge/DECISIONS.md @ 872c20d, 2026-12-14 (round 9 result entry: AUCs, table, scopes, importances)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries d33241c, 471aaf2, 459d005, 9a6d23a)
- pipeline_study/eval/cfuse/tables.md (SHA-256 b58ec043238d matches DECISIONS @ d05f4ac, entry 471aaf2): every row
  of the M2 table
- pipeline_study/eval/cfuse/results.json (SHA-256 08cfe69f6dc2 matches DECISIONS @ d05f4ac, entry 471aaf2): checked
  one CI (see Inconsistencies)
Notes:
- derived: "Level control caught material" = arm caught − (arm − control) from the round 9 table (subtraction only).
- Inconsistencies: cue fusion q02 − configuration 3, train 60: DECISIONS @ d05f4ac (471aaf2 entry) gives
  −3.22 [−5.01, −1.62]; eval/cfuse/tables.md and results.json give −3.22 [−5.06, −1.62]
  (results.json −5.061399827647718). The table above uses the hash-verified tables.md value.

## N. Off-the-shelf screens

Semantic segmentation (ADE20K, Mapillary Vistas) and dense self-supervised features (DINOv2, DINOv3) as label-free
material-edge evidence, pair for pair against SAM 2.1 (train 60: 2,275 shadow, 1,980 material pairs; 039 diagnostic).

| Model | Checkpoint (Hugging Face id; snapshot) | How it was used | Shadow pairs split / called different | Material separated: all / failing (discrete + confidence) / failing lightness-like (594) | Other pair-level | 039 (failing material of 25 / shadow of 33) | Verdict | Solved result | Registration |
|---|---|---|---|---|---|---|---|---|---|
| SAM 2.1 base-plus (reference) | (round 7 cached label maps) | majority segment label in each end's patch; pair split / separated if labels differ | 26.7% (relaxed by discrete + confidence: 27.4%) | 68.8% / 71.9% / 70.0% | patch AUC 0.726 | 23 / 0 | reference | via cue fusion (M) | n/a |
| Mask2Former Swin-L, ADE20K | facebook/mask2former-swin-large-ade-semantic; aa25c924… | shortest edge 640; class map at full size; end label = majority class in the patch (t = 0) | 3.8% (t 2: 3.2%, t 4: 2.0%) | 20.5% / 25.3% / 24.9% | – | 0 / 0 | passes the owner's criterion (as A; stated in the off-the-shelf report) | none directly; input to the combined refit (O) | not registered; report 69428bf 2026-12-14 17:02; criterion first written 3039e90 18:28 (after) |
| OneFormer Swin-L, ADE20K | shi-labs/oneformer_ade20k_swin_large; 4a5bac8e… | as above | 2.4% (t 2: 2.0%, t 4: 1.4%) | 18.6% / 22.2% / 20.5% | union of the two ADE models: 5.3% shadow, 24.8% material | 0 / 0 | passes the criterion (as above) | none directly; input to the combined refit | as above |
| Mask2Former Swin-L, Mapillary Vistas v1.2 (65 classes) | facebook/mask2former-swin-large-mapillary-vistas-semantic; 4772b6bf… | longest edge 2048; as above | 2.0% (t 2: 1.6%, t 4: 1.1%) | 24.9% / 26.2% / 26.3% | union of three models: 7.0% shadow, 35.4% material, 39.1% of failing lightness-like | 0 / 0 | passes | none directly; input to the combined refit | not registered; criterion and result in the same report commit 3039e90 2026-12-14 18:28 (post hoc) |
| DINOv2 ViT-g/14 with registers | facebook/dinov2-with-registers-giant; 8d0d49f7… | native resolution (14 px patch); last-layer patch tokens; cosine distance between the two ends' mean patch features; "different" if distance > τ (τ = 0.635, 5% of train shadow) | 4.97% called different (by construction; out of fold 5.14%) | 8.1% / 10.5% / 11.1% [7.0, 16.6] (out of fold 11.1%) | AUC (failing lightness-like vs shadow) 0.553 [0.512, 0.610]; all material 0.546 [0.511, 0.590] | 7 / 0 | passes weakly (chance reading added after its numbers) | none (not used: DINOv3 passed) | not registered; criterion 3039e90 18:28 → result 6b5481c 19:05 |
| DINOv3 ViT-H+/16 | facebook/dinov3-vith16plus-pretrain-lvd1689m; c807c9ee… | 2× native (effective patch 8 px); as DINOv2; τ = 0.334 | 4.97% (out of fold 5.27%) | 17.3% / 20.7% / 18.9% [13.9, 27.4] (out of fold 18.0%) | AUC (failing lightness-like) 0.664 [0.609, 0.722]; all material 0.624 [0.574, 0.674] | 15 / 0 | passes (literal and above-chance readings; chance level stated before its numbers) | via the combined refit: blocked (O) | not registered; chance level and the refit rule ("use DINOv3 if it passes") stated in 6b5481c 19:05 → result 0aa507a 2026-12-14 20:34 |
| Materialistic | – | – | – | – | – | – | skipped (owner: no licence) | – | – |
| ADE20K inputs added to cue fusion (both ADE models: diff, top-1 lo / hi, margin lo / hi, 5 class-pair families) | as the two ADE rows | refit of cue fusion's trees with 13 + 20 inputs, same folds and thresholds | at 2 / 5 / 10%: 12 / 34 / 73 lost (vs 9 / 32 / 66) | caught 160 / 237 / 337 (vs 140 / 247 / 339) | out-of-fold AUC 0.897 [0.859, 0.932] vs 0.907, Δ −0.010 [−0.031, +0.009]; net vs current cue fusion +0.88 [−0.21, +2.02] / −0.59 [−1.80, +0.81] / −0.41 [−2.18, +1.52] | 2 / 4 / 7 caught; 0 lost | does not improve cue fusion; no solve plan | none | not registered; result 3b97413 2026-12-14 17:20 |

- Run time per image: Mask2Former ADE median 0.37 s; OneFormer 0.32 s; Vistas 0.88 s; DINOv2 1.13 s; DINOv3 4.14 s.
- Owner's pass criterion (verbatim as recorded): "5% or fewer of shadow pairs split or called different, and material
  separation among c's failing lightness-like pairs clearly above 0".

Sources:
- illumination_edge/docs/semseg_screen_2026-12-14.md @ 35c2973, 2026-12-14 (ADE20K rows)
- illumination_edge/docs/offshelf_screens_2026-12-14.md @ 35c2973, 2026-12-14 (Vistas, DINOv2, DINOv3, Materialistic,
  criterion)
- illumination_edge/docs/cfuse_semantic_screen_2026-12-14.md @ 35c2973, 2026-12-14 (ADE20K-in-fusion row)
- illumination_edge/DECISIONS.md @ 872c20d, 2026-12-14 (round 7: SAM 2.1 reference)
Notes:
- No DECISIONS entry exists on branch training for these screens (each report says so); the reports are the committed
  sources. The pipeline-study DECISIONS @ d05f4ac (16066 "review of the GPU session's unreviewed work") states the
  DINOv3 screen "checks out".
- The underlying results.json files (pipeline_study/semseg/…) were not used; their SHA-256 lists are committed at
  training 35c2973 (training/pipeline_study_sha/*.sha256), not checked here because every number is in the committed
  reports.
- Resolution confound (DINOv3 at 8 px effective patch, DINOv2 at 14 px) as stated in the report.
- MISSING: none for the requested columns.

## O. Combined refit (cue fusion + ADE20K + Vistas + DINOv3 distance)

The cue-fusion trees refitted with 44 inputs (13 cues + 31 new); pair-level gain over cue fusion, then solved as two
arms (2% and 5% thresholds).

### O1. Pair level (train 60; 2,141 shadow / 1,051 material relaxed pairs; 5-fold image CV, seed 0)

| Model | Out-of-fold AUC [95% CI] | Threshold (2 / 5 / 10%) | Caught material (2 / 5 / 10%) | Lost shadow | Net, points [CI] at 2 / 5 / 10% |
|---|---|---|---|---|---|
| cue fusion (13 cues) | 0.907 [0.879, 0.936] | 0.826 / 0.645 / 0.479 | 140 / 247 / 339 | 9 / 32 / 66 | +6.68 [4.65, 8.86] / +11.07 [8.48, 14.07] / +14.22 [10.93, 17.90] |
| + ADE20K | 0.897 [0.859, 0.932] | n.r. | 160 / 237 / 337 | 12 / 34 / 73 | +7.55 [5.56, 9.86] / +10.48 [8.13, 13.25] / +13.81 [10.63, 17.52] |
| combined (+ ADE20K, Vistas, DINOv3) | 0.919 [0.888, 0.949] | 0.798 / 0.651 / 0.458 | 180 / 287 / 388 | 16 / 25 / 67 | +8.39 [6.12, 10.95] / +13.40 [10.43, 16.92] / +16.65 [12.89, 20.81] |

| Comparison (paired, points) | 2% | 5% | 10% | Registration |
|---|---|---|---|---|
| combined − cue fusion, net | **+1.71 [+0.16, +3.44]** | **+2.33 [+0.37, +4.29]** | +2.43 [−0.08, +5.04] | bar ("net at 2% or 5% beats current cue fusion, CI above 0") reg. e1748bd 2026-12-14 17:11 → result bf6cca1 2026-12-14 21:38: registered |
| combined − cue fusion, caught material | +2.02 [+0.40, +3.69] | +2.02 [+0.05, +3.97] | +2.47 [+0.34, +4.69] | as above (readout) |
| combined − ADE20K-only refit, net | +0.83 [−0.30, +2.07] | +2.92 [+1.44, +4.51] | +2.84 [+0.85, +4.71] | not registered |
| combined − level control (p), net | +7.17 [+4.75, +9.76] (p 0.90) | +9.80 [+6.60, +13.13] (p 0.84) | +10.61 [+6.96, +14.84] (p 0.71) | not registered |
| AUC: combined − cue fusion | +0.013 [−0.007, +0.033] | | | not registered |
| AUC: combined − ADE20K-only | +0.023 [+0.008, +0.035] | | | not registered |

- Gain share (all-60 refit): DINOv3 distance 10.8% (third input after step 15.8%, relaxation 12.2%); Vistas 7.1%;
  OneFormer 6.1%; Mask2Former 3.1%; all 31 new inputs 27.0%.
- 039 (failing material of 25 / shadow lost of 33) at 2 / 5 / 10%: combined 6 / 8 / 10 and 0 / 1 / 1; cue fusion
  2 / 4 / 6 and 0 / 0 / 0.

### O2. Solved results (160 / 160 solves; 12 continued to 40k)

| arm | scope | S | ΔS vs configuration 3 | ΔS vs discrete + confidence | ΔER shadow vs configuration 3 | ΔER material vs configuration 3 | ΔER shadow vs discrete + confidence | ΔER material vs discrete + confidence | Δ mean E shadow vs configuration 3 | blocked by (vs configuration 3) |
|---|---|---|---|---|---|---|---|---|---|---|
| combined refit q02 | train 60 | 33.38 | -3.46 [-5.25, -1.83] | -0.56 [-1.15, -0.01] | -0.22 [-2.09, +1.60] | -6.69 [-9.50, -4.38] | +0.44 [+0.00, +0.88] | -1.56 [-2.64, -0.47] | +1.64 [+0.22, +3.09] | none |
| combined refit q02 | val without 084 (19) | 33.50 | -0.84 [-2.59, +0.70] | -0.68 [-1.65, +0.27] | +1.93 [-0.60, +4.42] | -3.62 [-7.64, +0.22] | +0.21 [-0.96, +1.72] | -1.58 [-3.05, +0.00] | +2.03 [-0.15, +4.05] | long-range mean E |
| combined refit q02 | val 20 | 34.23 | -1.05 [-2.52, +0.37] | -0.76 [-1.53, +0.11] | +3.02 [+0.18, +5.51] | -5.11 [-8.81, -0.73] | +0.18 [-0.82, +1.51] | -1.70 [-2.83, -0.26] | +4.40 [+0.34, +8.20] | long-range mean E |
| combined refit q02 | pooled 79 | 33.46 | -2.93 [-4.42, -1.59] | -0.58 [-1.10, -0.09] | +0.15 [-1.58, +1.68] | -6.01 [-8.28, -3.89] | +0.40 [-0.00, +0.83] | -1.56 [-2.46, -0.63] | +1.71 [+0.54, +3.02] | shadow mean E |
| combined refit q02 | pooled 79, the 42 | 33.18 | -2.70 [-4.69, -0.98] | -0.48 [-1.07, +0.08] | +0.50 [-1.72, +2.48] | -5.90 [-8.78, -3.37] | +0.50 [-0.06, +1.13] | -1.47 [-2.47, -0.47] | +2.49 [+0.74, +4.14] | shadow mean E |
| combined refit q02 | pooled 79, the 38 | 35.15 | -3.44 [-5.48, -1.56] | -0.81 [-1.90, +0.11] | -0.53 [-3.28, +1.72] | -6.34 [-10.11, -2.76] | +0.21 [-0.30, +0.74] | -1.84 [-3.97, +0.00] | +0.21 [-0.96, +1.49] | none |
| combined refit q05 | train 60 | 33.09 | -3.75 [-5.54, -2.10] | -0.85 [-1.43, -0.30] | +0.04 [-1.94, +1.90] | -7.54 [-10.35, -5.13] | +0.71 [+0.09, +1.35] | -2.40 [-3.51, -1.29] | +2.06 [+0.53, +3.63] | shadow mean E |
| combined refit q05 | val without 084 (19) | 33.48 | -0.87 [-3.35, +1.06] | -0.71 [-2.27, +0.57] | +2.79 [+0.54, +5.13] | -4.52 [-9.27, -0.61] | +1.07 [-0.45, +2.83] | -2.49 [-4.72, -0.44] | +2.32 [+0.05, +4.47] | long-range mean E |
| combined refit q05 | val 20 | 34.20 | -1.07 [-3.15, +0.71] | -0.79 [-2.05, +0.37] | +3.73 [+1.15, +5.93] | -5.87 [-10.00, -1.49] | +0.89 [-0.40, +2.43] | -2.46 [-4.33, -0.71] | +5.29 [+0.55, +9.99] | shadow mean E, long-range mean E |
| combined refit q05 | pooled 79 | 33.22 | -3.18 [-4.68, -1.79] | -0.83 [-1.39, -0.31] | +0.52 [-1.24, +2.05] | -6.87 [-9.18, -4.75] | +0.77 [+0.21, +1.36] | -2.42 [-3.42, -1.44] | +2.10 [+0.84, +3.50] | shadow mean E |
| combined refit q05 | pooled 79, the 42 | 33.08 | -2.80 [-4.79, -0.98] | -0.58 [-1.17, +0.01] | +1.18 [-1.10, +3.22] | -6.77 [-9.71, -4.09] | +1.18 [+0.38, +2.03] | -2.35 [-3.39, -1.28] | +2.93 [+1.15, +4.65] | shadow mean E |
| combined refit q05 | pooled 79, the 38 | 34.63 | -3.95 [-6.19, -2.14] | -1.33 [-2.59, -0.14] | -0.75 [-3.81, +1.49] | -7.16 [-10.87, -3.76] | +0.00 [-0.67, +0.72] | -2.66 [-5.10, -0.43] | +0.51 [-0.92, +2.13] | none |

| scope | configuration 3 S | discrete + confidence S | blocked (discrete + confidence) |
|---|---|---|---|
| train 60 | 36.84 | 33.94 | none |
| val without 084 (19) | 34.34 | 34.18 | long-range mean E |
| val 20 | 35.27 | 34.99 | long-range mean E |
| pooled 79 | 36.39 | 34.04 | none |
| pooled 79, the 42 | 35.87 | 33.66 | none |
| pooled 79, the 38 | 38.58 | 35.96 | none |

- Against cue fusion q02 (point estimates only; no paired CI computed): pooled 79 −0.16 (combined q02), −0.40 (q05);
  val without 084 +0.12, +0.10.
- **Guard that blocked it (pooled 79 vs configuration 3, tolerance margin 0.5 on the lower CI bound): shadow mean E.**
  - combined refit q02: +1.71 [+0.54, +3.02], lower bound +0.54 (0.04 over the margin); every other guard passes.
  - combined refit q05: +2.10 [+0.84, +3.50], lower bound +0.84; information flag on shadow leak fraction +1.01
    [+0.10, +1.82] (under the margin).
  - For comparison: discrete + confidence +1.41 [+0.18, +2.72]; cue fusion q02 +1.49 [+0.24, +2.83] (both pass).
- Shadow pairs relaxed only 0.5–0.9 (pooled; share, failure rate): discrete + confidence 25.7%, 33.4%; q02 25.1%,
  34.3%; q05 24.9%, 34.4%.
- Registration (solved): arm list bf091e9 2026-12-14 21:43; arms registered 74239df 2026-12-14 23:31 (scoring as cue
  fusion, 471aaf2) → result 771faa6 2026-12-15 01:09. Thresholds q02 0.7983123929354636, q05 0.6506881702334761.
  The 42 / the 38 rows: registration unclear (as M).

Sources:
- illumination_edge/docs/cfuse_combined_screen_2026-12-14.md @ 35c2973, 2026-12-14 (O1)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries e1748bd, 069e6ff, bf091e9, 74239df, 771faa6)
- pipeline_study/eval/cfcomb/tables.md (SHA-256 bc07c0dc1096 matches DECISIONS @ d05f4ac, entry 771faa6): O2 table
Notes:
- The number +1.71 appears twice with different meanings: the pair-level net gain of combined q02 over cue fusion
  (+1.71 [+0.16, +3.44]) and the blocking guard Δ shadow mean E of combined q02 vs configuration 3 (+1.71 [+0.54,
  +3.02]). Not an inconsistency; worth a footnote in the report.
- The pair-level thresholds were chosen among three, and q05 was proposed by the GPU session after seeing the numbers;
  the owner registered both q02 and q05 (bf091e9).
- O1's "n.r." threshold for the ADE20K-only refit: nearest file checked cfuse_semantic_screen_2026-12-14.md.

## P. Iteration screens on first-round outputs

Report-only screens (not registered, no solves) of what a second round could use, on configuration 3's and discrete
+ confidence's first-round solutions (train 60; 039 diagnostic; val pairs only for 2d).

| Screen | What it tested | Result | Two-round solve? | Registration |
|---|---|---|---|---|
| 1. Depth-only split repair | re-join frozen groups across depth (occlusion) boundaries with no material edge within 4 px and colour within the detector threshold | 26 strict / 41 lenient of 35,920 boundaries qualify (98% of depth boundaries carry a material edge); fixes 0 / 1 of 180 (configuration 3) and 167 (discrete + confidence) failing long-range pairs; wrongly joins 0 / 1 material pairs. Re-joining every depth boundary: fixes 48 / 49, joins 192 material pairs | No | not registered; 16e288b 2026-12-14 19:15 |
| 2a. SAM 2.1 on the solved R | SAM 2.1 base-plus on tone-mapped solved log R vs SAM on the image | shadow pairs split 38.9% (configuration 3) / 36.3% (discrete + confidence) vs 26.7% on the image; material separated 62.6% / 65.2% vs 68.8%; failing lightness-like 51.6% / 58.4% vs 70.2% / 70.0%; 039: 8 / 25 and 10 / 26 vs 23 | No | not registered; 347b85d 2026-12-14 20:28 |
| 2b. L checks on relaxed edges | bright side above the lit level; L step outside / above / below the image's confident-shadow range | bright side never beats the level control; step below P25 flags failing material above the control: configuration 3 +142, net vs control +7.19 [+4.92, +9.42]; discrete + confidence +75, +3.80 [+1.13, +6.57] (direction and P25 post hoc among 15 variants) | Yes, proposed (became the L-step check) | not registered; 16e288b |
| 2c. Shadows left in R | ISD-aligned R step at the pair ends within one frozen group | catches 12–25% of failing shadow pairs but hits about as many passing material pairs; best (one group, 15°, 0.3): configuration 3 +0.81 [−0.64, +2.43], discrete + confidence +0.51 [−0.77, +1.81]; vs random +1.95 / +1.93 | No | not registered; 16e288b |
| 2d. Local ISD from confident L steps | local ISD at a pair from nearby confident L-step nodes vs the stored ISD | val shadow pairs: stored ISD a median 1.5° from the pair's own step (without 084); local estimate gains 0.3–0.45°. 084 blue paint: stored 7.3° off; local worse (14.3° configuration 3, 75.3° discrete + confidence) | No | not registered; 16e288b |
| L-step flag, pixel level (step 0 of the proposed two-round solve) | 2b's flag at edge centres, un-relax within 5 px; gate on val 19: flag − control failing-material net > 0 with CI lower bound > 0 | val 19: configuration 3 +0.59 [−4.41, +4.44], discrete + confidence −0.76 [−8.03, +6.68]; both fail. Train 60: +3.08 [+0.89, +5.27] / +1.21 [−1.79, +4.08] | Not run (gate failed) | reg. d64018c 2026-12-14 20:34 → 10d97b8 20:41 |

- Geometry audit (same report, information): depth occlusion edges enter frozen regions only at S1 (watershed ridges);
  candidate regions add S2 coverage near occlusions; no region builder uses fold edges; geometry options change weights
  only; linking uses no geometry.

Sources:
- illumination_edge/docs/iteration_screens_2026-12-14.md @ 872c20d, 2026-12-14 (last change 347b85d)
- illumination_edge/docs/lstep_check_2026-12-14.md @ 872c20d, 2026-12-14
- illumination_edge/DECISIONS.md @ 872c20d, 2026-12-14 (iteration-screens entry; L-step registration and results)
Notes:
- MISSING: CIs for 2a (the report gives none; paired discordant counts only).
- 2d reads val pairs (as the owner's brief for that item asked); every other screen is train 60 + 039.

## Q. Sobel family

Arm Sobel continuous (continuous 9 × 9 Sobel base relaxation with ISD alignment and a material factor) and its
exploratory variants. All outside the registered pooled rule except Sobel continuous itself, which is in the rule's arm
list.

### Q1. Sobel continuous, Sobel continuous × (1 − confidence), Sobel continuous, 4 px material tolerance: every scope

| arm | scope | S | ΔS vs configuration 3 | ΔS vs discrete + confidence | ΔER shadow vs configuration 3 | ΔER material vs configuration 3 | ΔER shadow vs discrete + confidence | ΔER material vs discrete + confidence | Δ mean E shadow vs configuration 3 | blocked by (vs configuration 3) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sobel continuous | train 60 | 33.18 | -3.66 [-5.98, -1.50] | -0.76 [-2.16, +0.64] | +1.51 [-1.65, +4.40] | -8.84 [-12.02, -5.99] | +2.18 [-0.41, +4.36] | -3.70 [-5.12, -2.20] | +2.76 [+0.78, +4.56] | shadow mean E |
| Sobel continuous | val without 084 (19) | 34.75 | +0.40 [-2.04, +2.91] | +0.56 [-1.62, +2.86] | +6.01 [+1.56, +11.02] | -5.20 [-8.91, -1.12] | +4.29 [+0.19, +9.01] | -3.17 [-5.07, -1.10] | +3.80 [-0.44, +8.27] | long-range mean E |
| Sobel continuous | val 20 | 36.06 | +0.79 [-1.74, +2.93] | +1.07 [-1.24, +3.00] | +7.64 [+2.59, +12.12] | -6.06 [-9.33, -2.23] | +4.80 [+0.74, +8.61] | -2.65 [-4.71, -0.93] | +7.46 [+0.47, +13.66] | long-range mean E |
| Sobel continuous | pooled 79 | 33.52 | -2.87 [-4.74, -1.05] | -0.52 [-1.73, +0.67] | +2.28 [-0.38, +4.93] | -8.03 [-10.55, -5.67] | +2.54 [+0.31, +4.61] | -3.58 [-4.78, -2.32] | +2.94 [+1.22, +4.79] | shadow mean E |
| Sobel continuous | pooled 79, the 42 | 34.10 | -1.77 [-4.09, +0.33] | +0.44 [-0.83, +1.74] | +4.77 [+2.17, +7.13] | -8.31 [-11.58, -5.26] | +4.77 [+2.66, +6.74] | -3.89 [-5.25, -2.36] | +4.57 [+2.26, +6.78] | shadow mean E, shadow leak fraction |
| Sobel continuous | pooled 79, the 38 | 33.78 | -4.81 [-7.45, -2.27] | -2.18 [-4.14, -0.07] | -2.46 [-7.51, +2.16] | -7.16 [-10.83, -3.48] | -1.71 [-4.97, +1.81] | -2.66 [-5.07, -0.41] | -0.19 [-2.18, +1.65] | none |
| Sobel continuous × (1 − confidence) | train 60 | 33.08 | -3.76 [-6.23, -1.40] | -0.86 [-2.34, +0.69] | +1.91 [-1.61, +5.31] | -9.42 [-12.59, -6.63] | +2.58 [-0.09, +5.06] | -4.29 [-5.85, -2.78] | +3.84 [+1.60, +5.84] | shadow mean E |
| Sobel continuous × (1 − confidence) | val without 084 (19) | 35.49 | +1.14 [-1.70, +4.03] | +1.30 [-1.33, +3.93] | +7.94 [+2.96, +13.49] | -5.66 [-9.47, -1.35] | +6.22 [+1.71, +11.65] | -3.62 [-5.69, -1.19] | +6.09 [+0.91, +11.28] | shadow mean E, long-range mean E |
| Sobel continuous × (1 − confidence) | val 20 | 36.49 | +1.21 [-1.46, +3.73] | +1.50 [-0.87, +3.76] | +9.06 [+3.90, +13.66] | -6.63 [-10.02, -2.56] | +6.22 [+1.90, +10.62] | -3.22 [-5.35, -1.26] | +10.01 [+1.95, +16.98] | shadow mean E, long-range mean E, shadow leak fraction |
| Sobel continuous × (1 − confidence) | pooled 79 | 33.57 | -2.82 [-4.81, -0.80] | -0.47 [-1.81, +0.82] | +2.94 [-0.03, +5.88] | -8.58 [-11.13, -6.14] | +3.20 [+0.89, +5.46] | -4.14 [-5.43, -2.88] | +4.22 [+2.21, +6.32] | shadow mean E, shadow leak fraction |
| Sobel continuous × (1 − confidence) | pooled 79, the 42 | 34.42 | -1.45 [-3.96, +0.94] | +0.76 [-0.60, +2.21] | +5.61 [+2.26, +8.73] | -8.51 [-11.69, -5.45] | +5.61 [+3.29, +8.06] | -4.09 [-5.55, -2.50] | +6.36 [+3.69, +8.78] | shadow mean E, shadow leak fraction |
| Sobel continuous × (1 − confidence) | pooled 79, the 38 | 33.12 | -5.47 [-8.22, -2.79] | -2.84 [-4.99, -0.64] | -2.14 [-7.17, +2.81] | -8.79 [-12.83, -4.87] | -1.39 [-4.65, +2.39] | -4.29 [-7.03, -1.93] | +0.13 [-2.02, +2.15] | none |
| Sobel continuous, 4 px material tolerance | train 60 | 32.98 | -3.86 [-6.34, -1.45] | -0.96 [-2.52, +0.69] | +1.78 [-1.83, +5.28] | -9.49 [-12.51, -6.81] | +2.44 [-0.29, +5.09] | -4.35 [-5.84, -2.75] | +4.26 [+1.85, +6.47] | shadow mean E, shadow leak fraction |
| Sobel continuous, 4 px material tolerance | val without 084 (19) | 35.92 | +1.58 [-1.67, +4.67] | +1.74 [-1.30, +4.78] | +8.58 [+2.79, +14.75] | -5.43 [-9.74, -0.87] | +6.87 [+1.44, +12.98] | -3.39 [-5.41, -1.12] | +5.91 [+0.76, +11.05] | shadow mean E, long-range mean E |
| Sobel continuous, 4 px material tolerance | val 20 | 36.94 | +1.66 [-1.43, +4.32] | +1.95 [-0.86, +4.37] | +9.77 [+3.88, +15.01] | -6.44 [-10.11, -2.06] | +6.93 [+1.95, +11.89] | -3.03 [-4.96, -1.23] | +9.87 [+1.91, +16.65] | shadow mean E, long-range mean E, shadow leak fraction |
| Sobel continuous, 4 px material tolerance | pooled 79 | 33.57 | -2.82 [-4.90, -0.78] | -0.47 [-1.87, +0.94] | +2.94 [-0.14, +6.04] | -8.58 [-11.13, -6.20] | +3.20 [+0.76, +5.62] | -4.14 [-5.45, -2.84] | +4.54 [+2.43, +6.74] | shadow mean E, shadow leak fraction |
| Sobel continuous, 4 px material tolerance | pooled 79, the 42 | 34.45 | -1.43 [-4.02, +1.10] | +0.78 [-0.71, +2.45] | +5.72 [+2.11, +9.29] | -8.58 [-11.67, -5.58] | +5.72 [+3.10, +8.51] | -4.16 [-5.56, -2.56] | +6.80 [+4.08, +9.37] | shadow mean E, shadow leak fraction |
| Sobel continuous, 4 px material tolerance | pooled 79, the 38 | 33.11 | -5.47 [-8.29, -2.81] | -2.85 [-5.00, -0.63] | -2.35 [-7.31, +2.32] | -8.59 [-12.56, -4.66] | -1.60 [-4.91, +2.02] | -4.09 [-6.78, -1.74] | +0.21 [-1.99, +2.27] | none |

| scope | configuration 3 S | discrete + confidence S | blocked (discrete + confidence) |
|---|---|---|---|
| train 60 | 36.84 | 33.94 | none |
| val without 084 (19) | 34.34 | 34.18 | long-range mean E |
| val 20 | 35.27 | 34.99 | long-range mean E |
| pooled 79 | 36.39 | 34.04 | none |
| pooled 79, the 42 | 35.87 | 33.66 | none |
| pooled 79, the 38 | 38.58 | 35.96 | none |

Against Sobel continuous (paired; S, ER shadow, ER material):

| Arm | Scope | ΔS vs Sobel continuous | ΔER shadow | ΔER material | Δ mean E shadow |
|---|---|---|---|---|---|
| Sobel continuous × (1 − confidence) | train 60 | -0.09 [-0.70, +0.49] | +0.40 [-0.50, +1.35] | -0.58 [-1.37, +0.06] | +1.08 [+0.68, +1.47] |
| Sobel continuous × (1 − confidence) | val without 084 (19) | +0.74 [-0.17, +1.82] | +1.93 [+0.93, +3.04] | -0.45 [-1.95, +1.24] | +2.29 [+0.55, +4.73] |
| Sobel continuous × (1 − confidence) | val 20 | +0.43 [-0.37, +1.54] | +1.42 [+0.36, +2.74] | -0.57 [-1.78, +0.88] | +2.55 [+0.84, +4.57] |
| Sobel continuous × (1 − confidence) | pooled 79 | +0.05 [-0.48, +0.55] | +0.66 [-0.18, +1.43] | -0.56 [-1.22, +0.00] | +1.28 [+0.84, +1.86] |
| Sobel continuous × (1 − confidence) | pooled 79, the 42 | +0.32 [-0.36, +0.98] | +0.84 [-0.33, +2.00] | -0.20 [-0.94, +0.50] | +1.78 [+1.14, +2.58] |
| Sobel continuous × (1 − confidence) | pooled 79, the 38 | -0.66 [-1.42, +0.01] | +0.32 [-0.41, +1.07] | -1.64 [-2.97, -0.43] | +0.32 [+0.08, +0.57] |
| Sobel continuous, 4 px material tolerance | train 60 | -0.19 [-0.92, +0.54] | +0.27 [-0.87, +1.41] | -0.65 [-1.50, +0.13] | +1.49 [+0.77, +2.27] |
| Sobel continuous, 4 px material tolerance | val without 084 (19) | +1.17 [-0.26, +2.59] | +2.58 [+0.75, +4.66] | -0.23 [-1.80, +1.53] | +2.11 [+0.76, +3.33] |
| Sobel continuous, 4 px material tolerance | val 20 | +0.88 [-0.25, +2.32] | +2.13 [+0.63, +4.23] | -0.38 [-1.67, +1.22] | +2.41 [+1.05, +3.50] |
| Sobel continuous, 4 px material tolerance | pooled 79 | +0.05 [-0.58, +0.68] | +0.66 [-0.36, +1.68] | -0.56 [-1.31, +0.11] | +1.60 [+0.96, +2.26] |
| Sobel continuous, 4 px material tolerance | pooled 79, the 42 | +0.34 [-0.49, +1.22] | +0.95 [-0.54, +2.52] | -0.27 [-1.06, +0.47] | +2.22 [+1.32, +3.10] |
| Sobel continuous, 4 px material tolerance | pooled 79, the 38 | -0.66 [-1.58, +0.11] | +0.11 [-0.44, +0.64] | -1.43 [-3.07, +0.00] | +0.40 [+0.10, +0.72] |

Shadow pairs by relaxation (share relaxed only 0.5–0.9, its failure rate; share ≥ 0.9, its failure rate):

| Scope | Sobel continuous | × (1 − confidence) | 4 px material tolerance |
|---|---|---|---|
| val without 084 (466) | 52.1%, 20.2%; 22.3%, 11.5% | 61.6%, 20.6%; 7.9%, 5.4% | 49.4%, 22.2%; 18.9%, 9.1% |
| pooled 79 (2,718) | 62.5%, 17.5%; 17.2%, 12.6% | 67.9%, 15.8%; 5.3%, 6.9% | 57.0%, 14.7%; 15.2%, 11.1% |

- Decision scope (val without 084), owner's scoring: neither variant beats Sobel continuous, discrete + confidence or
  configuration 3; both raise ER shadow against Sobel continuous (CIs above 0) and are blocked by shadow mean E and
  long-range mean E. Nothing adopted.
- 084 beside (ΔS vs configuration 3, one image): discrete + confidence −1.1, Sobel continuous +2.5, × (1 − confidence)
  +1.4, 4 px material tolerance +1.9.

Registration:
- Sobel continuous: arm registered for Stage 1 (pipeline-study, 2026-12-12) and Stage 2 (3d95598 2026-12-13 00:26); val
  confirmation registered b3547d2 2026-12-13 11:22 → first val result 87f7ae3 2026-12-13 15:04 (val without 084 S 34.75,
  ΔS vs configuration 3 +0.40 [−2.04, +2.91]); pooled 79 comparisons under the pooled rule 196a811 2026-12-13 16:23 →
  first pooled value of this arm committed dcd06b7 2026-12-14 20:43.
- The two variants: reg. 00a702c 2026-12-14 19:00 (scoring against configuration 3, Sobel continuous and discrete +
  confidence on val without 084, with train 60 and pooled 79 beside; guards; ER shadow / material) → result dcd06b7
  2026-12-14 20:43. Exploratory, outside the rule. Val 20 and the 42 / the 38 rows: not named in the registration
  (unclear).

### Q2. Sobel soft step grid (exploratory, outside the rule; 12 screening images, train only)

The full grid r' = 0.95 σ(k(r − r0)) / σ(k(0.95 − r0)), clipped to [0, 0.95], applied to Sobel continuous's relaxation r.
This screen is exploratory and outside the registered rule; 12 train images that earlier stages used to rank arms;
four settings, no multiplicity adjustment.

| Arm | S | ER shadow | ER material | ΔS vs Sobel continuous | ΔER shadow vs Sobel continuous | ΔER material vs Sobel continuous | ΔS vs configuration 3 | ΔER shadow / material vs configuration 3 | ΔS vs discrete + confidence (derived) | ΔER shadow / material vs discrete + confidence (derived) | Blocked (vs configuration 3) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| configuration 3 | 32.75 | 17.00 | 48.50 | | | | | | | | |
| discrete + confidence (derived) | 30.35 | n.c. | n.c. | | | | | | | | |
| Sobel continuous | 28.67 | 13.36 | 43.98 | | | | n.r. | n.r. | −1.68 [−6.01, +2.04] | −2.23 [−9.78, +4.31] / −1.13 [−3.42, +0.92] | none |
| Sobel soft step r0 0.3, k 8 | 27.92 | 10.73 | 45.11 | −0.75 [−1.85, +0.63] | −2.63 [−4.35, −0.96] | +1.13 [+0.00, +3.18] | −4.83 [−10.15, −0.27] | −6.28 [−15.95, +1.34] / −3.38 [−8.98, +2.76] | −2.43 [−6.03, +0.64] | −4.86 [−11.09, +0.61] / +0.00 [−3.03, +3.48] | none |
| Sobel soft step r0 0.3, k 16 | 27.52 | 9.92 | 45.11 | −1.16 [−2.69, +0.84] | −3.44 [−5.25, −1.72] | +1.13 [−1.51, +4.47] | −5.23 [−11.10, −0.26] | −7.09 [−16.94, +0.68] / −3.38 [−10.48, +4.24] | −2.83 [−6.65, +0.51] | −5.67 [−11.92, −0.18] / +0.00 [−4.17, +4.84] | none |
| Sobel soft step r0 0.5, k 8 | 27.30 | 11.74 | 42.86 | **−1.37 [−2.57, −0.28]** | −1.62 [−3.73, +0.23] | −1.13 [−2.67, +0.00] | −5.45 [−11.06, −0.70] | −5.26 [−14.86, +2.20] / −5.64 [−11.53, −0.41] | −3.05 [−6.99, +0.11] | −3.85 [−9.89, +1.42] / −2.26 [−5.53, +0.37] | none |
| Sobel soft step r0 0.5, k 16 | 27.49 | 11.74 | 43.23 | −1.19 [−2.50, +0.05] | −1.62 [−4.96, +1.42] | −0.75 [−2.38, +0.61] | −5.26 [−10.40, −1.15] | −5.26 [−14.15, +1.37] / −5.26 [−10.92, +0.00] | −2.86 [−6.35, −0.02] | −3.85 [−8.81, +0.92] / −1.88 [−5.05, +0.57] | none |

| Arm | Shadow relaxed only 0.5–0.9: share (n), failure rate | Shadow relaxed ≥ 0.9: share (n), failure rate | Material newly ≥ 0.5 vs Sobel continuous (of 266): n (share), failing setting / Sobel continuous |
|---|---|---|---|
| configuration 3 | 0.6% (3), 33.3% | 96.8% (478), 17.2% | – |
| Sobel continuous | 63.6% (314), 11.8% | 21.7% (107), 13.1% | – |
| r0 0.3, k 8 | 49.2% (243), 14.4% | 42.5% (210), 4.8% | 39 (14.7%), 18 / 18 |
| r0 0.3, k 16 | 15.4% (76), 19.7% | 76.5% (378), 6.9% | 43 (16.2%), 20 / 20 |
| r0 0.5, k 8 | 59.3% (293), 11.3% | 26.1% (129), 7.0% | 1 (0.4%), 1 / 1 |
| r0 0.5, k 16 | 32.0% (158), 14.6% | 53.6% (265), 7.5% | 2 (0.8%), 2 / 2 |

- Owner's criterion (ΔS vs Sobel continuous CI entirely below 0 and ΔER shadow vs Sobel continuous below 0): met by
  r0 0.5, k 8 only (its ΔER shadow CI includes 0). 6 of the 12 images have ΔS exactly 0 for that setting.
- Follow-up at d05f4ac: Sobel soft step r0 0.5, k 8 joined the final arm list by the deviation 9a6d23a (2026-12-15
  08:20); exported on the 80 and val-20 bundles built (e8e29d5 08:25); no val or pooled solve result is committed at
  d05f4ac.
- Registration: reg. 888b9a8 2026-12-15 01:07 (scoring vs Sobel continuous and configuration 3; criterion) → result
  756c4bd 2026-12-15 01:37. The comparison against discrete + confidence was never registered or committed: derived
  here, post hoc.

### Q3. lstep_check

Not part of the Sobel family: it flags edges of configuration 3 and discrete + confidence (see L rows 18–19 and P).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries 00a702c, dcd06b7, 888b9a8, 756c4bd, 9a6d23a, e8e29d5;
  Stage 6 87f7ae3)
- pipeline_study/eval/e2/tables.md (SHA-256 1285c1b56110 matches DECISIONS @ d05f4ac, entry dcd06b7): Q1 tables
- pipeline_study/eval/estep/tables.md (SHA-256 82d5e8b97843 matches DECISIONS @ d05f4ac, entry 756c4bd): Q2 tables
- training/tools/pipeline_eval.py @ d05f4ac, 2026-12-15 and edge_pipeline/configs/pipeline_study/imagesets.json @
  d05f4ac, 2026-12-12 (code and image order used by the derivation)
Notes:
- derived: Q2 columns "vs discrete + confidence" and the S of discrete + confidence on the 12 screening images.
  Script "<Project>/codebase-report/scripts/report_tables/Q_estep_vs_c.py" (runs pipeline_eval's own per_image / stats
  / ci / paired, read from git at d05f4ac, unchanged; B 2,000, default_rng(0)). Inputs: pipeline_study/eval/estep_train/
  rows.json SHA-256 404f1142a30354e46028ea5b33a8b0282e1286c55ca0c4ffe050c807a369a2fc; pipeline_study/eval/e2_train/
  rows.json SHA-256 3607f1edabdf6c1b974e0c51117b5a5260638c8545287120c23c8fae4bae41da (discrete + confidence = its train
  run "c_tr"); self-check pipeline_study/eval/estep/results.json SHA-256
  ee2840985d2170d7e46cf94159bede6e8ff7a5485b4250263cd3d74597d8c6fb. Self-check passed: the script reproduces every
  committed setting − Sobel continuous and setting − configuration 3 paired value and CI exactly; eligible pairs of
  discrete + confidence equal Sobel continuous's on these 12. Values rounded to 2 decimals from the script output.
- "n.c." = not computed (ER of discrete + confidence on screen12 alone not output by the script); "n.r." = Sobel
  continuous − configuration 3 on screen12 is not in estep tables (nearest: eval/estep/tables.md; e2_train covers 60).
- MISSING: any val or pooled result for the soft step (none committed at d05f4ac; nearest checked: DECISIONS @
  d05f4ac entries e8e29d5, f29d8cd). Breakdowns the 42 / the 38 for Q2 (not computed; 12 images only).

---

## R. Gloss

### R.1 Glossy vs non-glossy within the 42 (configuration 3; reflection-sizing; τ* 0.30)

These use configuration 3's 40k e2e solves. CIs: image bootstrap, 10,000 resamples, seed 0 (registration 4c024cd). Glossy minus non-glossy, unpaired (different images).

| breakdown | glossy / non-glossy images | split error glossy vs non-glossy | Δsplit (glossy − non-glossy) [CI] | Δlong-range [CI] | Registration |
|---|---|---|---|---|---|
| val without 084 | 4 / 5 | 30.5 vs 41.8 | −11.3 [−31.7, +4.7] | +3.8 [−29.4, +38.1] | registered f669522 (2026-12-12 22:39, METRICS "follow-ups 1–4") → result bf3f69f (2026-12-12 22:51) |
| train + val pooled (descriptive; in-sample for train) | 17 / 25 | – | −1.2 [−10.4, +7.6] | +15.4 [+3.4, +27.9] | same |

(Split error = 100 × (ER_i + ER_m) / 2 = S.)

### R.2 Per arm within the 42, glossy and non-glossy separately (derived; paired against configuration 3 20k; pipeline-study CIs)

| breakdown | images | n | soft step + confidence − configuration 3: ΔS / Δlong-range | discrete + confidence − configuration 3: ΔS / Δlong-range | soft step + confidence − discrete + confidence: ΔS / Δlong-range |
|---|---|---|---|---|---|
| val without 084 | the 42, glossy | 4 | +1.10 [−0.27, +1.91] / +4.88 [+0.00, +10.81] | +0.05 [−1.98, +1.77] / +4.88 [+0.00, +10.81] | +1.05 [+0.00, +2.36] / +0.00 [+0.00, +0.00] |
| val without 084 | the 42, non-glossy | 5 | +1.16 [−4.13, +5.13] / +2.90 [−1.59, +7.25] | −0.59 [−3.75, +1.91] / +1.45 [+0.00, +4.23] | +1.75 [−0.83, +4.93] / +1.45 [−3.12, +5.80] |
| val (20) | the 42, non-glossy (084 included) | 6 | +0.18 [−3.05, +4.33] / +2.38 [−2.47, +6.02] | −0.84 [−2.92, +1.20] / +2.38 [+0.00, +4.71] | +1.02 [−0.52, +3.84] / +0.00 [−4.76, +4.76] |
| train | the 42, glossy | 13 | −3.33 [−7.91, +0.90] / −3.78 [−8.03, +0.00] | −2.94 [−6.55, +0.28] / −2.70 [−7.69, +1.55] | −0.39 [−2.40, +1.69] / −1.08 [−3.03, +1.10] |
| train | the 42, non-glossy | 19 | −3.22 [−6.23, −0.44] / −1.99 [−5.17, +1.31] | −2.17 [−4.41, −0.10] / −1.59 [−4.35, +1.42] | −1.05 [−2.63, +0.80] / −0.40 [−2.59, +2.02] |
| pooled 79 | the 42, glossy | 17 | −2.70 [−6.76, +1.12] / −2.21 [−6.22, +1.33] | −2.56 [−5.67, +0.05] / −1.33 [−5.80, +2.42] | −0.14 [−1.95, +1.75] / −0.88 [−2.44, +0.91] |
| pooled 79 | the 42, non-glossy | 24 | −2.28 [−4.95, +0.17] / −0.94 [−3.77, +1.86] | −1.83 [−3.65, −0.02] / −0.94 [−3.31, +1.28] | −0.45 [−1.94, +1.14] / +0.00 [−2.04, +2.18] |

Registration: val 42-glossy / 42-non-glossy (with 084) ΔS against configuration 3 are stored in stage6 tables.md (registered b3547d2 → 87f7ae3). Train glossy (13) equals stage1_rerank60's glossy scope (all glossy images are in the 42; 7c7e506 → febbf31). The remaining cells are derived here and not registered.

### R.3 Long-range (d_R) failure rate by region group in configuration 3's material term (the 42's d pairs, train + val, 084 included; τ* 0.30)

| arm | images | same group: fail / eligible (%) | different groups: fail / eligible (%) | no group: fail / eligible | share of long-range failures across groups | Registration |
|---|---|---|---|---|---|---|
| configuration 3 (40k; reflection session) | glossy (17) | 0 / 49 (0.0 %) | 98 / 172 (57.0 %) | 5 / 5 | 98 / 103 (95.1 %) (derived) | rates: registered f669522 (addition to follow-up 3, "registered before computing it") → bf3f69f |
| configuration 3 (40k) | non-glossy of the 42 (25) | 2 / 127 (1.6 %) | 93 / 200 (46.5 %) | 6 / 8 | 93 / 101 (92.1 %) (derived) | same |
| configuration 3 (20k) | glossy | 0 / 49 (0.0 %) | 97 / 172 (56.4 %) | 5 / 5 | 97 / 102 (95.1 %) | derived, not registered |
| configuration 3 (20k) | non-glossy of the 42 | 2 / 127 (1.6 %) | 93 / 200 (46.5 %) | 6 / 8 | 93 / 101 (92.1 %) | derived |
| soft step + confidence | glossy | 0 / 49 (0.0 %) | 92 / 172 (53.5 %) | 5 / 5 | 92 / 97 (94.8 %) | derived |
| soft step + confidence | non-glossy of the 42 | 3 / 127 (2.4 %) | 88 / 200 (44.0 %) | 7 / 8 | 88 / 98 (89.8 %) | derived |
| discrete + confidence | glossy | 0 / 49 (0.0 %) | 94 / 172 (54.7 %) | 5 / 5 | 94 / 99 (94.9 %) | derived |
| discrete + confidence | non-glossy of the 42 | 3 / 127 (2.4 %) | 89 / 200 (44.5 %) | 7 / 8 | 89 / 99 (89.9 %) | derived |

- Stored difference with CI (configuration 3 40k, bf3f69f): same − different = −57.0 [−66.9, −47.1] (glossy) and −44.9 [−55.1, −33.6] (non-glossy). The same entry gives d pairs split across groups as 172 of 226 (76 %) on glossy and 200 of 335 (60 %) on non-glossy images.
- Other splits in the same table (configuration 3 40k, glossy / non-glossy, group − other): DMS46 flag +5.6 [−18.3, +26.9] / +4.5 [−7.2, +18.1]; one SAM 2.1 segment −18.3 [−42.7, +5.8] / +0.5 [−18.6, +19.3].

### R.4 Blind reflection labels

- **Count:** 1,442 items, each labelled once: yes 142, no 1,279, unsure 21. labels.csv SHA-256 a0a48be6b112eb4c43f0521e0a0fbfda7218737719165b62948d4a7f97865a36; labels_log.csv has 1,479 entries (relabels).
- **Kit:** every failing pair at τ* on the 17 glossy images under configuration 3 (shadow 214, material 404, long-range 103), plus as many passing pairs of each type. Passing pairs were drawn per type without replacement from eligible non-failing pairs; there was no shortfall. 52 labels made before the d-block-first amendment were carried over.
- **Protocol:**
  - One PNG per item, shown on the Phase 8i tone-mapped image.
  - A stdlib labelling server served items by number only and never read the mapping. The image / pair key was kept outside the kit folder (targeted_key.csv, `404876b53de5bad4`).
  - Blindness checks: no image name or pair id in any text file of the kit, no PNG text chunks, and the API returns item numbers and labels only.
  - Labels: yes / no / unsure. Labels were not read until the owner declared labelling done, and the labels.csv hash was logged first.
  - The comparison was registered in METRICS.md "Reflection labels: comparison, mechanism and gloss-robust chromaticity" (196e8d0, 2026-12-13 12:59), after labelling and before analysis. The failing-vs-passing comparison was already named in follow-up 4 (f669522).

| pair type | yes, failing | yes, passing | failing − passing, unsure as no [CI] | unsure as yes [CI] | Registration |
|---|---|---|---|---|---|
| long-range (d_R) | 9 / 103 (8.7 %) | 9 / 103 (8.7 %) | +0.0 [−10.0, +9.8] | +0.0 | registered f669522 (2026-12-12 22:39) and 196e8d0 (2026-12-13 12:59) → result e8fb6a3 (2026-12-13 13:06) |
| shadow (i) | 12 / 214 (5.6 %) | 11 / 214 (5.1 %) | +0.5 [−6.6, +7.6] | +0.5 | same |
| material (m) | 66 / 404 (16.3 %) | 35 / 404 (8.7 %) | +7.7 [+1.4, +12.8] | +6.9 [+0.1, +13.7] | same |
| all | 87 / 721 (12.1 %) | 55 / 721 (7.6 %) | +4.4 [−0.7, +9.3] | +4.0 [−1.3, +9.3] | same |

CI: 10,000-resample bootstrap (step 1 of e8fb6a3; seed 0 by registration 4c024cd). Arm: configuration 3 (40k), τ*, 17 glossy images. Without the 52 pre-amendment labels: long-range +0.8 [−9.9, +11.3], all +4.6.

Sources:
- illumination_edge/DECISIONS.md @ a99ebab, 2026-12-13 (reflection-sizing): entries "Reflection / gloss sizing registered before any computation" (4c024cd), "…follow-ups 1–4 registered before computing" (f669522), "…follow-ups 1–3: within the 42 glossy and non-glossy images fail alike…" (bf3f69f), "Reflection labels complete…" (e8fb6a3).
- illumination_edge/report_assets/README.md @ 4b68b92, 2026-12-14: GL1_gloss_within42 caption (same numbers; checked against bf3f69f and e8fb6a3 by slides_gloss.py, 4d15925).
- <Project>/codebase-reflection/training/outputs/reflection_sizing/followups/longrange_d_pairs.csv (SHA-256 f23284051a3e… matches the prefix f23284051a3efbc6f15d in DECISIONS @ a99ebab, bf3f69f); reflection_labels/step1.json (488ab971fc7a… matches 488ab971fc7ac32ed6d0, e8fb6a3).
- pipeline_study eval rows as in item I (hash-verified).

Notes:
- derived: codebase-report/scripts/report_tables/R_region_groups_by_arm.py (R.3). It reproduces bf3f69f's 0 / 49, 57.0 %, 2 / 127 and 46.5 % from the csv. Inputs: longrange_d_pairs.csv f23284051a3efbc6f15de9ef7786911379ced90f9ee897ae72434394f5d3bc4f, plus the three rows.json files listed in item I. Soft step + confidence and discrete + confidence use frozen regions, i.e. configuration 3's groups (Stage 6: "regions as configuration 3's").
- derived: codebase-report/scripts/report_tables/R_gloss_by_arm.py (R.2). Same inputs and bootstrap as I_pooled_splits.py. Gate: it reproduces the stored val 42-glossy (+1.10 [−0.27, +1.91]) and 42-non-glossy (+0.18 [−3.05, +4.33]) ΔS.
- The reflection session's numbers (R.1, R.3 first rows, R.4) use configuration 3 at 40k (e2e_cfg3). The pipeline-study numbers use its 20k solves. One glossy cross-group pair differs (98 vs 97 failing).
- MISSING: glossy − non-glossy differences with CIs for soft step + confidence and discrete + confidence; CIs for the per-arm region-group rates. Not stored; R.2 / R.3 give the per-group values instead. Nearest file: followups.json @ a99ebab (configuration 3 only).
- Inconsistencies: none found.

## S. taiwei_cui_084 (report_assets/review/isd084)

Shadow-step angle to the image's estimated ISD, by surface, against the other 19 val images. θ = angle between Δ = P_lit − P_dark (per-channel median log patch values) and n̂ (the normalised mean of the bundle ISD at both patches); 0° = the step lies along the ISD.

| pair group | shadow pairs | median θ (°) | IQR (°) | 10th–90th (°) |
|---|---|---|---|---|
| 084: the line (upper rail line) | 51 | 8.8 | 7.5–10.3 | 6.5–14.5 |
| 084: blue wall (lower rail band + wall cast shadow) | 39 | 3.7 | 1.8–5.0 | 0.9–10.7 |
| 084: lower rail band (part of the wall) | 33 | 3.0 | 1.6–4.6 | 0.8–5.1 |
| 084: wall cast shadow (part of the wall) | 6 | 12.3 | 10.8–15.4 | 10.3–16.4 |
| 084: stone stairs (steps) | 7 | 1.5 | 1.2–1.9 | 0.8–2.8 |
| 084: all shadow pairs | 97 | 6.9 | 3.3–9.4 | 1.4–12.9 |
| other 19 val images, pooled | 467 (466 eligible) | 1.5 | 0.7–3.1 | 0.4–5.3 |

Per-image median θ on the other images, 18 values because baskar_akilan_056 has no shadow pair: 0.5–5.9° (largest adke_neel_074 5.9°).

**Red-channel log excess** (dark-end residual after the ISD step: P_dark minus its prediction P_lit − (Δ·n̂) n̂; red excess = res_R − mean(res_G, res_B); median, IQR):

| set | pairs | dark/lit ratio R / G / B | pairs with ratio_R > ratio_G | residual R / G / B (median, log) | red excess (median, IQR) |
|---|---|---|---|---|---|
| 084: the line | 51 | 0.190 / 0.118 / 0.163 | 51 | +0.383 / −0.196 / −0.242 | +0.609 (+0.514 to +0.693) |
| 084: blue wall | 39 | 0.115 / 0.105 / 0.159 | 24 | +0.148 / −0.072 / −0.139 | +0.243 (+0.119 to +0.355) |
| 084: stone stairs | 7 | 0.152 / 0.201 / 0.300 | 0 | −0.027 / +0.016 / +0.046 | −0.047 (−0.110 to −0.031) |
| other 19 val images, pooled | 467 | 0.178 / 0.204 / 0.257 | 80 | −0.002 / +0.002 / −0.002 | −0.003 (−0.065 to +0.066) |

With the image's 0.1st-percentile DN (205 / 274 / 445) subtracted as a pedestal, ratio_R > ratio_G on: the line 48 of 51; lower rail band 0 of 33; wall cast shadow 3 of 6; steps 0 of 7; blue wall 3 of 39 (pedestal-subtracted wall ratios 0.077 / 0.095 / 0.150). The README says that whether the pedestal is a true offset or real dark content "is not known from the image alone".

**What was checked, and how** (no committed verdict text exists; these are the script's checks and their outcomes):

| possible cause | check | outcome |
|---|---|---|
| wrong patch statistic | Δ recomputed with the evaluator's own statistic (median log over valid pixels), gated against pairs_full.json stored patch medians on every val shadow pair | max abs diff 0.0e+00 |
| wrong surface assignment | patch colour per pair (blue paint if log B − log R ≥ 0.8) | the line, lower rail band and wall cast shadow: both ends on blue paint for all 51 / 33 / 6 pairs; steps: lit 0 / 7, dark 3 / 7 |
| blue clipping on the lit wall | lit wall patches with blue ≥ 65,000 DN (evaluator saturation) or ≥ 64,224 | 0 of 39 and 0 of 39; largest lit-patch blue 50,259 DN. Whole image: 75 of 541,013 blue-paint pixels ≥ 65,000 (167 ≥ 64,224) |
| noise floor on the dark side | per-channel median DN / noise SD (1.4826 · MAD of horizontal neighbour differences / √2) | dark side R / G / B 16.4 / 78.6 / 75.0; lit side 29.9 / 79.9 / 56.8 |
| sky-only shading | sky-only shading predicts ratio_R ≤ ratio_G ≤ ratio_B | violated on the line (51 / 51; 48 / 51 after pedestal) and on 24 / 39 wall pairs raw (3 / 39 after pedestal); holds on the stairs (0 / 7) |

**Shadow-pair failures per arm on 084** (τ 0.30; 97 eligible shadow pairs):

| arm | failing shadow pairs on 084 (derived: val 20 − val without 084) | of which on the line (51 eligible) | recall at ρ 0.5 on 084 (of 97) |
|---|---|---|---|
| configuration 3 | 55 | 48 | 92 |
| discrete + confidence | 63 | 51 | 76 |
| soft step + confidence | 67 | 51 | 55 (57 %) |

Also on 084: 13 of soft step + confidence's 55 newly failing val shadow pairs (d807f41). Stage 6 ΔER_i against configuration 3: soft step + confidence +12.37, discrete + confidence +8.25 (item I).

Registration: none. The diagnostic is report-only, with no registration and no DECISIONS entry (script b1e375d, 2026-12-14 14:51).

Sources:
- illumination_edge/report_assets/isd084_diag.py @ 4b68b92, 2026-12-14 (b1e375d): definitions (docstring) and the computation.
- <Project>/report_assets/review/isd084/README.md, numbers.json and pairs.csv: no committed SHA-256 exists, so these files alone are not valid sources. They are used here only as reproduced by the derived re-run (next note).
- illumination_edge/DECISIONS.md @ 4b68b92: df8e584 (val failing shadow counts per arm, for the 084 subtraction). @ d05f4ac: d807f41 (recall on 084: 55 / 76 / 92 of 97; 13 newly failing).

Notes:
- derived: codebase-report/scripts/report_tables/S_isd084_rerun.py. It re-ran isd084_diag.py and ra_common.py exactly as committed at 4b68b92 (code SHA-256 printed by the script), read-only, into the scratchpad (Part's writes disabled, DEST redirected). The three outputs are byte-identical to the existing files: numbers.json e1e4bd15017691ebbaae9df2f37e0929a31c02a5445b64fcf1ea4efa8bd1155f, pairs.csv 18ff414ec75288bda027836ef20d26666a0f976be9d9ca6cf26daa041cfbb93c, README.md b30c8a874effac7f56c95c875d8eb6521c49385cbfc5af7c2fde4f80bab65cf6. The values above are copied at the README's printed precision; numbers.json holds full precision. Inputs: val images and configuration 3 batch bundles (not hash-pinned in a committed file), annotations-v1.1 tag, and review/val_pairs/pairs_full.json (6b9f597b…, recorded in df8e584).
- derived (arithmetic): 084 failing = val 20 − val without 084 from df8e584 (121 − 66, 137 − 74, 159 − 92).
- MISSING: a committed statement of "what was ruled out". The task refers to a DECISIONS entry for isd084_diag.py; none exists at 4b68b92 or on any branch (`git log --all -S isd084` finds only b1e375d, a code-only commit). The "checked" table above describes the script's checks, not an owner verdict.
- Inconsistencies: the script header names "the other 19 val images", but its per-image list has 18 (baskar_akilan_056 has no shadow pairs). Its pooled count (467 pairs) matches the val without 084 shadow pairs (467 all, 466 eligible, d807f41).

## T. Three-layer prototype (I = R·L + S)

Prototype on the three-layer branch. It adds a non-negative specular layer S inside a mask M on top of the soft step + confidence model. CPU tests only; no GPU run and no real-image decomposition beyond a parity crop.

| item | round-1 model (registration d4bcb51) | amendment 2, option A (masked pixels left out of round 1's material term) | amendment 2, option B (round 1: × 10 smoothness on unrelaxed links inside M; relaxed = min(w_p, w_q) < 0.5) |
|---|---|---|---|
| synthetic scene | first scene (in tests/test_three_layer.py @ d4bcb51): regions with a coloured Gaussian blob S | 40 × 56, four regions with the same R colours, constant ISD; flat L (a 0.2, b −0.1) with a vertical cast shadow (columns 15–22, log L −0.7·n, crossing region 1 and masked region 3; weight 0.05 on 2 columns each side of each shadow edge); blob σ 2 px, peak 1500 / 1200 / 600, in region 3 at row 30, column 6 (9 px from the shadow); M = region 3 (linked) + top 6 rows of region 2 (not linked); noise N(0, 5²); λ_S 15 | same scene |
| body anchor | q 0.95 pinball (region solve level) | median of small-S pixels (per-channel median of log R over the group's pixels with Σ S ≤ the group's 50th percentile), pinball q 0.5 from round 2 | same |
| share of S recovered (Σ Ŝ / true Σ S) | ~1 % in round 1; Σ S 0.8k, 7.4k, 22k, 29k at K = 4; 48k after 10 rounds (fixed point about 58 %); truth 83k | 93.6 % (round 1), 92.5 % (2), 92.2 % (3, stop: S change 0.35 %); true Σ S 82,896 | 14.9 %, 46.9 %, 76.3 %, 87.7 % (rounds 1–4; stopped at K, change 15 %) |
| S relative L1 error R / G / B (tolerance ≤ 0.15) | 0.72 at K = 4 | 0.079 / 0.089 / 0.153 (fail) | 0.236 / 0.245 / 0.342 (fail) |
| S peak R / G / B (true 1500 / 1200 / 600) | – | 1475 / 1183 / 573 | 1405 / 1126 / 533 |
| where the missing S goes (blob pixels within 3σ) | into L (log L +0.064 at the blob after round 1; +0.026 at the fixed point) | 6,188 missing: 29 % in L, 68 % in R, 4 % noise and floor | 19,651 missing: 30 % in L, 69 % in R, 1 % |
| false S on the shadow (M ∩ shadow, 160 px; tolerance ≤ 1 % of pixels and ≤ 1 % of true Σ S) | – | S > 0 at 2 / 160 px (1.25 %: fail by count); values ≤ 0.2 raw; Σ S there 0.000 % of truth | 2 / 160 px (1.25 %: fail); values ≤ 1.1 raw; 0.002 % of truth |
| L step across the shadow inside M (tolerance 0.02 per channel) | – | within 0.0004 of truth (the shadow lands in L) | within 0.0004 |
| false S away from the blob (masked pixels > 4 blob σ away; tolerance ≤ 1 %) | – | 4.3 % (outside tolerance; not reached by the test, which stops at its first failing assert) | 4.5 % (same) |
| tests | 12 pass, 2 fail (S recovery; R / L rule in region 1, p99 0.157 against < 0.1) | 23 pass, 4 fail for A and B together: S test and shadow check, each for both options | (same run) |
| decision | "code and CPU tests pass" not met; GPU run not started | neither option passes: GPU prompt not updated; stopped | same |

Registration:
- Round-1 model and test tolerances: d4bcb51 (2026-12-13 13:43; tolerances in tests/test_three_layer.py committed with it) → result 045c12e (2026-12-13 13:54).
- Amendment 2 (options A / B, median body anchor, rebuilt scene, shadow check, decision rule): ae757cb (2026-12-13 14:16) → result 7fc055c (2026-12-13 15:40). Registered before the results.
- Precondition checked before amendment 2 (scene only): soft step + confidence alone, M empty, no S: R p99 ≤ 0.020 per region, L median 0.0007, p99 0.007. With the blob and M empty, the blob goes into L: L median error at the blob 0.177, p99 0.18.

Files:
- training/training/three_layer.py @ 7fc055c (last change ae757cb, 2026-12-13): the model.
- training/tools/three_layer.py @ 7fc055c (ae757cb, 2026-12-13): noise, masks, GPU run (`run --round1 A|B`).
- training/tests/test_three_layer.py @ 7fc055c (ae757cb, 2026-12-13): CPU tests and the synthetic scenes.
- Masks: training/outputs/three_layer/masks/user/manifest.json, SHA-256 4aa4b458a50e01365295de7d2277d062efa4fa16ab13faf47b21cd8be08d2b7e (13 user-assisted masks; gate: the picker manifest a32e62b8… is in reflection-sizing DECISIONS, ef7a1f2).
- No GPU outputs exist (training/outputs/three_layer/runs/ was never written).

Sources:
- illumination_edge/DECISIONS.md @ 7fc055c, 2026-12-13 (three-layer): entries "Three-layer prototype I = R·L + S: model, mask settings…" (d4bcb51), "Three-layer prototype: CPU tests (12 pass, 2 synthetic-recovery tests fail)…" (045c12e), "…amendment 2 (owner)…" (ae757cb), "…amendment 2 tests: neither A nor B passes (23 pass, 4 fail)…" (7fc055c).
- training/tests/test_three_layer.py @ d4bcb51 and @ 7fc055c: tolerance asserts (rel ≤ 0.15; ≤ 0.01 false-S share; L step < 0.02).

Notes:
- The first synthetic scene is defined only in the test file at d4bcb51, not in DECISIONS. Its details (region layout, blob size) are not copied here.
- Inconsistencies: none.

---

## U. Final selection
The pooled final-candidate rule on the 79 (60 train + 19 val without taiwei_cui_084).

### U1. The 01:10 rule output (2026-12-15, commit 459d005; kept in the record, superseded for the test hand-off by the deviation)
Configuration 3 pooled S 36.39. ΔS against configuration 3, paired image bootstrap over the 79, B 2000, rng 0, 95% percentile CI.

| arm | pooled S (79) | ΔS vs configuration 3 [95% CI] | kind | blocked by | passes |
|---|---|---|---|---|---|
| soft step + confidence, candidate regions | 31.64 | −4.76 [−6.89, −2.65] | regions | mean E i, leaked fraction i, long-range not improved | no |
| soft step + confidence | 32.99 | −3.40 [−5.37, −1.59] | weights | mean E i | no |
| + level control | 33.13 | −3.26 [−4.83, −1.77] | weights | mean E i | no |
| cue fusion q05 | 33.13 | −3.26 [−4.80, −1.86] | weights | mean E i | no |
| cue fusion q10 | 33.15 | −3.25 [−4.91, −1.70] | weights | mean E i | no |
| combined refit q05 | 33.22 | −3.18 [−4.68, −1.79] | weights | mean E i | no |
| combined refit q02 | 33.46 | −2.93 [−4.42, −1.59] | weights | mean E i | no |
| Sobel continuous | 33.52 | −2.87 [−4.74, −1.05] | weights | mean E i | no |
| **cue fusion q02** | **33.62** | **−2.77 [−4.26, −1.38]** | weights | none | **yes (pick)** |
| + ceiling contour | 34.00 | −2.39 [−3.90, −0.97] | weights | none | yes |
| discrete + confidence | 34.04 | −2.35 [−3.77, −1.06] | weights | none | yes |
| soft step + confidence, mixed loss | 34.16 | −2.24 [−4.31, −0.37] | weights | none | yes |

Pick: **cue fusion q02**. Recorded beside it in 459d005: "Against c, pooled 79: −0.42 [−0.95, +0.17] (471aaf2)." "Its
closest guard against configuration 3: mean E i +1.49 [+0.24, +2.83], lower bound under the 0.5 margin."

Per split S (information; same file). Breakdowns: train 60; val without 084 (19, the decision scope); val 20.

| arm | train (60) | val without 084 (19) | val (20) | pooled 79 |
|---|---|---|---|---|
| configuration 3 | 36.84 | 34.34 | 35.27 | 36.39 |
| soft step + confidence | 32.24 | 35.78 | 36.28 | 32.99 |
| discrete + confidence | 33.94 | 34.18 | 34.99 | 34.04 |
| Sobel continuous | 33.18 | 34.75 | 36.06 | 33.52 |
| soft step + confidence, mixed loss | 33.46 | 36.97 | 37.32 | 34.16 |
| soft step + confidence, candidate regions | 31.15 | 33.57 | 34.33 | 31.64 |
| + ceiling contour | 33.66 | 35.14 | 35.78 | 34.00 |
| + level control | 32.67 | 34.89 | 35.82 | 33.13 |
| cue fusion q02 | 33.62 | 33.38 | 34.31 | 33.62 |
| cue fusion q05 | 33.10 | 33.04 | 34.11 | 33.13 |
| cue fusion q10 | 32.98 | 33.67 | 34.72 | 33.15 |
| combined refit q02 | 33.38 | 33.50 | 34.23 | 33.46 |
| combined refit q05 | 33.09 | 33.48 | 34.20 | 33.22 |

The 42 / the 38 for these comparisons: MISSING (see notes).

Registration of the U1 comparisons:

| comparison | registration commit (date) | first result commit (date) | status |
|---|---|---|---|
| pooled rule, arms configuration 3, soft step + confidence, discrete + confidence, Sobel continuous, mixed loss, candidate regions | 196a811 (2026-12-13 16:23) | 459d005 (2026-12-15 01:12) for the rule output | registered before the pooled number. But the per-split train and val results for these six arms were committed earlier (Stage 1 re-rank, loss re-rank, regions60, Stage 6 val look 1, before 196a811). Pre-registered for the pooled number, not blind to its components |
| + ceiling contour, + level control | 23ca857 / 95fef91 (2026-12-13 20:17 / 20:25), under 196a811 | 20158c6 (2026-12-14 00:57) | registered before result |
| cue fusion q02/q05/q10 | d33241c (2026-12-14 10:12) | 471aaf2 (2026-12-14 13:36) | registered before result (feature set chosen in-sample on the 60 train images, as d33241c states) |
| combined refit q02/q05 | bf091e9 / 74239df (2026-12-14 21:43 / 23:31) | 771faa6 (2026-12-15 01:09) | registered before result (screen bf6cca1 in-sample on train) |
| the rule application itself | 196a811 as amended by e3ff0f4, e1748bd, bf091e9, 11b2899 | 459d005 (2026-12-15 01:12) | registered before result |

### U2. The 08:08 deviation (verbatim heading and key paragraphs; commit 9a6d23a, 2026-12-15 08:20:36 −0800; owner's decision at 08:08)

> ## 2026-12-15: DEVIATION: final-candidate selection reopened after the pooled rule was applied; four step arms join; ready/test.json (15ffaf8) superseded; new cutoff 5:00 PM Pacific today (owner; REGISTRATION of the deviation and the arm list, before any of the four arms is built or scored; amends 459d005, bf091e9, 11b2899; branch pipeline-study)
>
> - **What happened:**
>   - The pooled rule was applied at 01:10 Tuesday (459d005). Its final candidate was c_fuse_q02.
>   - **At 08:08 Tuesday, Yueren reopened selection to test four more arms.** This is a deviation from the registered
>     end-of-study protocol, in which the 01:10 application fixed the candidate.
>   - **The test split has not been touched:**
>     - no test solve has run (owner's hold, 6bfc8d8);
>     - no test row has been graded; the marker pipeline_study/eval/TEST_LOOK_STARTED does not exist;
>     - no test annotation has been read.
>     - The only test work is the image-only front end and c_fuse_q02's test inputs (677e2ac).
> - **Kept in the record, not edited:**
>   - the 01:10 result (459d005; eval/pooled_rule/results.json 6e5e64f7…, tables.md bb85063e…);
>   - ready/test.json (15ffaf8, d599ea4d…).
> - **ready/test.json (15ffaf8) is superseded.** No solve may be taken from it. A new ready/test.json is written only after
>   the rule is re-applied; the file stays on disk as written, for the record.
>   - Before the re-run, pooled_rule.py's outputs from 01:10 are renamed, not overwritten (first-pass outputs kept).
> - **The test hold stays** until the rule is re-applied.
>   - After that, the GPU session takes the owner's go for the test solves in its chat (as relayed at 08:18).
> - **Unchanged:**
>   - **The rule:** the lowest pooled S over the 79 (60 train + 19 val without taiwei_cui_084), among arms passing every
>     guard and the tolerance rule (margin 0.5) against configuration 3. Weights kind; the regions kind for the region
>     candidate, which must also improve long-range. Fallback c.
>   - **The test protocol (196a811 as amended):** one look; the 20 test images, no exclusions. Primary: final candidate
>     against configuration 3, confirmed if ΔS < 0 with the CI excluding 0. Secondary under Holm: d against c (S); d + mix
>     against d (S); region candidate against d (long-range error, and S).
> - **Arm list (final; no further additions):**
>   - **the current eleven:** configuration 3, d, c, e, d + mix, the region candidate, c_ceil, c_lvl, c_fuse_q02,
>     c_fuse_q05, c_fuse_q10;
>   - **c_fcomb_q02 and c_fcomb_q05;**
>   - **four new arms:** e_step_r05_k08, c_fuse_q02_step, c_fcomb_q02_step, c_fcomb_q05_step.
>   - Of these 17, configuration 3 is the reference. The rule chooses among the other 16.
> - **The four new arms (owner):** each uses the soft step exactly as registered for e_step (888b9a8), with r0 = 0.5 and
>   k = 8: R = clip(0.95 · σ(8(r − 0.5)) / σ(8 · 0.45), 0, 0.95), float64 from the base R, stored float32.
>   - **Values chosen on the 12-image e_step screen** (756c4bd), before any result for these arms.
>   - **The step is applied to each arm's final relaxation map, after its fusion un-relaxation.** […]
> - **Scoring:** as c_fuse and c_fcomb (471aaf2, 771faa6). Each new arm against c and configuration 3, pooled 79 and per
>   split, with the ER_i / ER_m split, the guards and tolerance, and the partial-relaxation share. Beside them, each step
>   arm against its base arm (information). pooled_rule.py gains the four rows.
> - **New cutoff:** the rule re-runs once all eligible arms are scored, or at **5:00 PM Pacific today (Tuesday)**, whichever
>   comes first. Any arm without complete pooled solves by then is out.
> - **This is the final reopening (owner).**

([…] marks omitted sub-bullets: per-arm base manifests, the 0.95 cap property, per-image gates, image sets, queue. They
are in DEC@ps lines 16698–16774.)

The four added arms and their state at the pin d05f4ac:

| arm | base | built / pinned | solves at pin |
|---|---|---|---|
| Sobel soft step r0 0.5, k 8 | Sobel continuous | 80 exported, re-pinned 567286a2… (e8e29d5, 08:25); 12 screening solves reused (756c4bd); val-20 bundles; 48 train bundles (f29d8cd) | not recorded as complete in any commit up to d05f4ac |
| cue fusion q02 + soft step | cue fusion q02 | pinned 6d90515c… ; 80 bundles (f29d8cd, 08:30) | none recorded |
| combined refit q02 + soft step | combined refit q02 | pinned b06787a7… ; 80 bundles | none recorded |
| combined refit q05 + soft step | combined refit q05 | pinned 6252fd86… ; 80 bundles | none recorded |

Registration: all four registered in 9a6d23a (2026-12-15 08:20), before build or score (c85e707 08:22 builder;
ee71882 08:21 extension). First result commit: none at d05f4ac. The step values (r0 0.5, k 8) were chosen on the
12-image screen (756c4bd, 01:37), which was in-sample for the Sobel soft step arm.

### U3. Final rule output (re-application under 9a6d23a): NOT COMMITTED at d05f4ac. Placeholder table
d05f4ac's message says: "pooled_rule.py gains the four step arms' rows (deviation 9a6d23a; eval step4_train /
step4_val); --check only, the rule not re-run". On disk, pipeline_study/eval/pooled_rule/ holds only the 01:10
results.json (SHA-256 6e5e64f7c26a… matches 459d005) and tables.md (bb85063efbab… matches 459d005). A later pass fills
the table below in place: same columns as U1, configuration 3 first, then the 16 eligible arms in pooled_rule.py's ARMS
order.

Configuration 3 pooled S: [FILL]. Rule commit: [FILL hash, time]. Results SHA-256: [FILL] (must match a committed entry).

| arm | pooled S (79) | ΔS vs configuration 3 [95% CI] | kind | blocked by | passes | complete on 79 |
|---|---|---|---|---|---|---|
| configuration 3 (reference) | [FILL] | — | — | — | — | [FILL] |
| soft step + confidence | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| discrete + confidence | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| Sobel continuous | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| soft step + confidence, mixed loss | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| soft step + confidence, candidate regions | [FILL] | [FILL] | regions | [FILL] | [FILL] | [FILL] |
| + ceiling contour | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| + level control | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| cue fusion q02 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| cue fusion q05 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| cue fusion q10 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| combined refit q02 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| combined refit q05 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| Sobel soft step r0 0.5, k 8 | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| cue fusion q02 + soft step | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| combined refit q02 + soft step | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |
| combined refit q05 + soft step | [FILL] | [FILL] | weights | [FILL] | [FILL] | [FILL] |

Final candidate: [FILL]. Against discrete + confidence, pooled 79: [FILL]. Closest guard against configuration 3:
[FILL].

Per split S (information), to fill in place:

| arm | train (60) | val without 084 (19) | val (20) | the 42 | the 38 |
|---|---|---|---|---|---|
| (17 rows, same order as above) | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] |

Step arms against their base arms (information; registered in 9a6d23a "Scoring"):

| step arm | base | ΔS (step − base), pooled 79 [95% CI] | ΔER_i | ΔER_m |
|---|---|---|---|---|
| Sobel soft step r0 0.5, k 8 | Sobel continuous | [FILL] | [FILL] | [FILL] |
| cue fusion q02 + soft step | cue fusion q02 | [FILL] | [FILL] | [FILL] |
| combined refit q02 + soft step | combined refit q02 | [FILL] | [FILL] | [FILL] |
| combined refit q05 + soft step | combined refit q05 | [FILL] | [FILL] | [FILL] |

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (459d005 entry lines 16479–16545; 9a6d23a entry lines 16698–16774; ee71882, c85e707, e8e29d5, f29d8cd entries)
- <Project>/pipeline_study/eval/pooled_rule/results.json (SHA-256 6e5e64f7c26a matches illumination_edge/DECISIONS.md @ d05f4ac, entry 459d005): S, ΔS, CI, kind, blocked_by, passes, per-split S
- <Project>/pipeline_study/eval/pooled_rule/tables.md (SHA-256 bb85063efbab matches the same entry)
- training/tools/pooled_rule.py @ d05f4ac, 2026-12-15 (ARMS table incl. the four step arms; rule docstring)
- git log d05f4ac (commit messages of 9a6d23a, d05f4ac)
Notes:
- MISSING: pooled ΔS against configuration 3 for the 42 and the 38 separately (nearest files checked:
  eval/pooled_rule/results.json, which has only train60 / val_without_084 / val20 S; DECISIONS 459d005 entry). Exact
  derivation needs ~10 eval/<x>/rows.json files (stage1_rerank60, losscheck60, regions60_A, stage6, cceil_*,
  cfuse_*, cfcomb_*), each hash-verified against its DECISIONS entry. Not done here.
- MISSING: guard magnitudes (point estimate and CI of each blocking metric) for arms other than the pick. results.json
  stores only the blocked_by lists. The pick's closest guard is quoted from the 459d005 entry.
- MISSING: ΔS vs configuration 3 per split (only S per split is stored in results.json). Per-split differences are in
  each arm's scoring entry (20158c6, 471aaf2, 771faa6, Stage 6 13744). Not collected here.
- The DECISIONS 459d005 table and tables.md agree in every number. "All 13 eligible arms" = configuration 3 + the 12
  rows.

## V. Test (placeholders only; no test output opened)
The registered protocol: 196a811 (2026-12-13 16:23), amended e3ff0f4 / e1748bd / 11b2899, restated 9a6d23a. Script:
training/tools/test_look.py @ d05f4ac (81660a2, 2026-12-14). Counts: 20 test images (the 20 stems listed in DEC@ps
entry 9770ee4: acharya_mrudula 4, adke_neel 3, amir_adnan 4, baskar_akilan 2, gade_surabhi 4, taiwei_cui 1,
visaria_keval 2). Test pair counts (counts only): see C2, derived from the annotations at tag annotations-v1.1 (90e30b7, 2026-11-23): shadow 787, material 656, long-range 213; 4 glossy test images, annotator group A 4 / group B 16 (C1). [Corrected at assembly: the section's first draft said these were in no committed file.]
Final candidate: not fixed at d05f4ac (the 01:10 candidate's hand-off, ready/test.json 15ffaf8, was superseded by
9a6d23a).

### V1. Primary comparison (one look; 20 test images, no exclusions)
Paired image bootstrap over the 20 test images, B 2000, rng 0, 95% percentile CI. Confirmed iff ΔS < 0 and the CI
excludes 0.

| comparison | n images | n eligible i / m pairs (τ*) | S final candidate | S configuration 3 | ΔS [95% CI] | confirmed | registration (commit, date) |
|---|---|---|---|---|---|---|---|
| final candidate ([FILL name]) − configuration 3 | 20 | [FILL] / [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | 196a811, 2026-12-13 (primary unchanged in 9a6d23a, 2026-12-15) |

### V2. Secondary comparisons (Holm step-down, family-wise 0.05, four hypotheses)
p two-sided from the paired bootstrap: 2 × min(share ≤ 0, share ≥ 0), floored at 1/2000. Holm thresholds by rank of p:
0.05/4 = 0.0125, 0.05/3 ≈ 0.0167, 0.05/2 = 0.025, 0.05/1 = 0.05. Testing stops at the first non-rejection.

| hypothesis | metric | Δ [95% CI] | p (raw) | Holm rank | Holm threshold | rejected | registration |
|---|---|---|---|---|---|---|---|
| H1 soft step + confidence − discrete + confidence | S | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | 196a811 |
| H2 soft step + confidence, mixed loss − soft step + confidence | S | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | 196a811 |
| H3 candidate regions − frozen regions (both soft step + confidence) | long-range error | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | 196a811 |
| H4 candidate regions − frozen regions (both soft step + confidence) | S | [FILL] | [FILL] | [FILL] | [FILL] | [FILL] | 196a811 |

### V3. Guards (every arm against configuration 3, tolerance margin 0.5; weights kind, regions kind for candidate regions and for a region final candidate)

| arm | role | S | kind | blocked by | closest guard (Δ [CI]) |
|---|---|---|---|---|---|
| configuration 3 | reference | [FILL] | — | — | — |
| final candidate ([FILL]) | final | [FILL] | [FILL] | [FILL] | [FILL] |
| soft step + confidence | d | [FILL] | weights | [FILL] | [FILL] |
| discrete + confidence | c | [FILL] | weights | [FILL] | [FILL] |
| soft step + confidence, mixed loss | dmix | [FILL] | weights | [FILL] | [FILL] |
| soft step + confidence, candidate regions | reg | [FILL] | regions | [FILL] | [FILL] |

(If the final candidate is one of the four fixed arms, its row repeats that arm. Configuration 3 cannot be the
candidate; its fallback is discrete + confidence.)

### V4. Descriptive per-group rows (information only; no test, CI or Holm)
No per-group breakdown is registered for the test look. The 42 / the 38 are defined over train and val images; no
committed source gives test-image membership. Rows by contributor, from the image counts, so a later pass can fill or
drop them:

| group | n images | n eligible i / m pairs | S final candidate | S configuration 3 | ΔS (point) |
|---|---|---|---|---|---|
| all 20 | 20 | [FILL] | [FILL] | [FILL] | [FILL] |
| acharya_mrudula | 4 | [FILL] | [FILL] | [FILL] | [FILL] |
| adke_neel | 3 | [FILL] | [FILL] | [FILL] | [FILL] |
| amir_adnan | 4 | [FILL] | [FILL] | [FILL] | [FILL] |
| baskar_akilan | 2 | [FILL] | [FILL] | [FILL] | [FILL] |
| gade_surabhi | 4 | [FILL] | [FILL] | [FILL] | [FILL] |
| taiwei_cui | 1 | [FILL] | [FILL] | [FILL] | [FILL] |
| visaria_keval | 2 | [FILL] | [FILL] | [FILL] | [FILL] |
| glossy / non-glossy | MISSING / MISSING | [FILL] | [FILL] | [FILL] | [FILL] |

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (196a811 test protocol; 9770ee4 test stems; 11b2899; 81660a2 readiness; 9a6d23a restatement)
- training/tools/test_look.py @ d05f4ac, 2026-12-14 (output columns: "| secondary (Holm, family-wise 0.05) | Δ [95% CI] | p | rejected |" and "| arm | role | S | kind | blocked by |")
Notes:
- Test counts: split100.json and the annotations are not on the working branches, but are committed at tag
  annotations-v1.1 (90e30b7, 2026-11-23); C1 / C2 give the test image, glossy, group and pair counts (derived,
  scripts/report_tables/C_data_counts.py). "The 42" and "the 38" are train + val groups by definition.
- No test output, test row or test annotation was opened.

---

## Figures. Inventory of report_assets/figures and report_assets/slides
What exists, what made it, which report item it supports, and whether its numbers match the committed entries.

- **report_assets/figures does not exist** (checked 2026-12-15).
- **report_assets/slides/** has 33 PNGs (1920 × 1080). **report_assets/report/** has the same 33 names at 300 dpi.
  The bytes differ (SHA-256 differs for all 33), as the README's layout says they should (two resolutions).
- **No figure PNG has a recorded hash.** None of the 66 PNG SHA-256 prefixes (12 hex) appears in any committed file at
  report-assets 4b68b92 or pipeline-study d05f4ac. So no figure is a hash-verified source. Its numbers are checked
  against the committed entries instead.
- Scripts are in illumination_edge/report_assets/ @ 4b68b92. The README there (last change 12177cd, 2026-12-14) lists
  every figure's caption and sources. "README ✓" below means the README records the input's SHA-256 as matching its
  results entry. The README's own summary: 164 source reads, 68 with a quoted hash, 68 match; every P.check line passes.
- Item letters as in the task: C data, D baselines, E ablation 1, F ablation 2, G ablation 3, H ablation 4, I validation,
  J diagnosis, K failing-pair review, L single cues, M cue fusion, N off-the-shelf, O combined refit, P iteration screens,
  Q Sobel family, R gloss, S 084, T three-layer, U final selection.

| figure (slides/ and report/) | what it shows | script @ last change | data inputs (SHA-256 as recorded) | item | numbers vs committed tables |
|---|---|---|---|---|---|
| A1_sobel_peak_fwhm_vs_penumbra | Synthetic blurred step: peak Sobel magnitude ~1/w; FWHM tracks the penumbra for w ≥ 4 px (k = 3/7/9) | part_a.py @ 4f651ec, 2026-12-12 | sobel_base/synth.json (18a5fdd; ec7ec34a27ff…, README ✓) | Q | not checked independently (README ✓) |
| A3_sobel_vmag_panels_070_075_084 | Sobel magnitude at k = 9 for taiwei_cui_070 / 075 / 084 beside the image | part_a.py @ 4f651ec | sobel_base/k9/taiwei_cui_070/075/084.npz (724808ee8d8e…, 519a93f3d285…, 26b94902f7c8…), panels.json (d2bcb65fc4f2…), all README ✓ | Q (and S: shows 084) | not checked (README ✓) |
| B1_alpha_histogram | ISD-to-grey angle α over the 80 train + val images (median 6.1°, range 1.1–12.9°) | part_b.py @ 4f651ec | alpha/results.json (5b2e5a7; 203f6090c8f4…, README ✓) | J / Q (background) | not checked (README ✓) |
| B2_material_blind_spot_vs_alpha | Material detector's blind spot against α (invisible for α ≤ 3.43°, 17 of 80 images) | part_b.py @ 4f651ec | alpha/results.json (as B1); METRICS.md formula | J / L (background) | not checked (README ✓) |
| B3_alpha_tercile_mfr_auc | By α tercile: frozen default's material false relaxation and colour AUC | part_b.py @ 4f651ec | alpha/results.json (as B1) | J (background) | not checked (README ✓) |
| C1_negative_tests_forest | Forest plot of the six registered negative tests (profile rerun, signed lightness, texture, shadow-selective ISD, ISD recalibration, oracle ISD fix) | part_c.py @ 4f651ec | edge_profile_v2 (cdfd40f5d2b9…), signed_lightness (569904972d8a…), isd_texture (9b81bf4956dc…), shadow_isd (03a777ac0237…), isd_oracle (2fb235cbca49…) results.json, all README ✓ | L | not checked (README ✓) |
| D1_cone_sweep_tradeoff | Cone sweep: shadow recall against material false relaxation as φ narrows | part_d.py @ 4f651ec | cone_sweep/results.json (e6eaa37eb411…, README ✓) | L / Q (background) | not checked (README ✓) |
| D2_missed_m_stage_attribution | Where missed material pairs are lost (stage 3 vs stage 7), all 80, the 42 and the 38 | part_d.py @ 4f651ec | material_trace/results.json (39e7e1d4a29e…, README ✓) | J (background) | not checked (README ✓) |
| D4_thin_veto_comparison | Thin-shadow veto variants, with and without 084 | part_d.py @ 4f651ec | thin_veto/results.json (ca6a48498ec8…, README ✓) | S / Q (background) | not checked (README ✓) |
| E1_recall_vs_false_relaxation_curves | Shadow recall against material false relaxation over ρ, six weight arms, val without 084 and val | part_e.py @ 7c4eb85, 2026-12-12 | confidence_sub, soft_step_conf, continuous_screen pair_values.npz / results.json; f_cand_ceiling export_pairs.json (d17735516a20…), all README ✓ | E (pair level) / Q | not checked (README ✓; candidate + ceiling contour AUC computed by the script, no results entry) |
| E2_pair_level_auc_by_arm | Pair-level AUC with CIs per arm, train / val without 084 / val | part_e.py @ 7c4eb85 | as E1 | E / Q | not checked (README ✓) |
| F1_cos_n_falloff | Alignment weight cosⁿθ for n = 30 / 100 / 460 (analytic) | part_f.py @ 4f651ec | analytic; alpha/results.json | Q | not checked (analytic) |
| F2_softened_alignment_trend | AUC against n and 084's upper-rail mean max relaxation | part_f.py @ 4f651ec | soft_align/results.json (916cdac; 57a7b9d4d8a7…, README ✓) | Q / S | not checked (README ✓) |
| G1_ceiling_missed_m_vs_i_called | Illumination-ceiling settings: missed material caught against shadow pairs called material | part_g.py @ 4f651ec | ceiling/stage1.json (e50d8fa94d7f…), ceiling2/stage1.json (90270cca87cb…), ceiling_contour/stage1.json (cbb6cd8a7098…), README ✓ | L / P | not checked (README ✓) |
| G2_ceiling_subtraction_nets | Forest plot of the dense ceiling-subtraction nets | part_g.py @ 4f651ec | ceiling/results2.json (b38a72b94902…), ceiling2/results2.json (5d09755e83c9…), ceiling_contour/results_sub.json (6a6b9df06b26…), README ✓ | L / P | not checked (README ✓) |
| G3_075_painted_lines_stripe_filling | taiwei_cui_075 painted lines: image crop, voted ceiling mask, stripe fill, regions before / after | part_g.py @ 4f651ec | ceiling_contour masks / stripes / regions npz (d50cdbb72b99…, 5a0f54df5929…, 895ac15e64cf…), README ✓ | L / H | no numbers |
| H1_region_arms | Region arms with CIs (α rule + depth bounds; folds) | part_h.py @ 4f651ec | combined_region/results.json (0776bc1c5b33…), fold_regions/results.json (d27882e6908c…), README ✓ | H (background) | not checked (README ✓) |
| H2_linking_tiers | Linking tier 1 against tier 2; false links by α tercile | part_h.py @ 4f651ec | region_linking2/branchA/results.json (796c87c68477…, README ✓) | H | not checked (README ✓) |
| H3_linking_good_and_false_link | Crops: one good link (taiwei_cui_083) and one false link (adke_neel_083) | part_h.py @ 4f651ec | two crop PNGs (738c08698e7d…, d05a16f7805d…; **no registered hash**) | H | no numbers; inputs not hash-verifiable |
| I1_calibration_recall_vs_p | Train shadow recall at ρ 0.5 against the shaping exponent p for three arms; circles = primary fit | part_i_figure.py @ 7c4eb85 | sources/I_calibration_results.json (a9a0c5f62f8b…; **no registered hash**) | E (side analysis; nothing adopted) | **partial mismatch**: Sobel continuous plotted at p 2.77 (pair-run fit); the committed primary is 2.938 (bundle weight), report-assets DECISIONS 2026-12-12 calibration entry (7c4eb85). The figure's footnote says the bundle fit is in table I1. Other two p values (0.82, 1.28) match 0.8208 / 1.2802 |
| J1_baseline_rows_all80 | Split, leak and long-range errors with CIs: configuration 3, all-R, all-L, Retinex rows (all 80) | part_j.py @ 6d0eef9, 2026-12-12 | retinex/eval/all80/results.json (924b5b2f26bb…), screen12/results.json (abcc6f9b6beb…), selection.json (15508e1998fa…); **no registered hash** | D | not checked (inputs not hash-verified) |
| BL1_baselines_val_wo084 | Val without 084, split / shadow failure / material failure: configuration 3 34.3 / 14.2 % / 54.5 %; all-R, all-L, two Retinex rows | slides_baselines.py @ 84f8ef3, 2026-12-13 | retinex/eval/all80/results.json (no registered hash) | D | **match**: report-assets DECISIONS 2026-12-12 Retinex entry (7c4eb85) gives configuration 3 34.3 / 14.2 / 54.5 and all-R 100 / 0, all-L 0 / 100 |
| AB1_forest_dS_12img | Ablation 1 on the 12 screening images: ΔS vs configuration 3 (S 32.75) with paired CIs; Δ shadow / Δ material split | slides_ablation1.py @ 75e680f, 2026-12-13 | pipeline_study/eval/stage1/results.json (registered prefix f7be5b4edf2b248c443b in c62622c; file hash not re-checked here) | E | **match**: Stage 1 entry (c62622c): soft step + confidence −5.44, Sobel continuous −4.08, candidate + ceiling contour −2.72, discrete + confidence −2.40, discrete candidate −1.00 |
| AB1_scopes_dS_12img | Same, per scope (the 42 vs the 38) | slides_ablation1.py @ 75e680f | stage1/results.json | E | the 38 matches the entry (−10.73, −10.51, −5.41, −3.58, −2.48); the 42's per-arm values are not printed in the entry (it says "within ±1.1"); consistent |
| AB1_forest_dS_60img | Ablation 1 on train 60: ΔS vs configuration 3 (S 36.84); Δ shadow / Δ material; controlled pair soft step − discrete, train / the 42 / the 38 (viewed) | slides_ablation1.py @ 75e680f | eval/stage1_rerank60/results.json (registered prefix 64087bd3e99c3f5aa01f, febbf31) | E | **match**: re-rank entry (febbf31): −4.60 / −3.66 / −2.90 / −2.28; ΔER_i −0.36 / +1.51 / −0.67 / +0.31; ΔER_m −8.84 / −8.84 / −5.13 / −4.87; soft step − discrete −1.70 / −0.68 / −3.33 |
| AB1_scopes_dS_60img | Same, per scope | slides_ablation1.py @ 75e680f | as above | E | **match** (the 42: −3.28 / −2.17 / −2.60 / −2.00; the 38: −7.17 / −6.92 / −3.84 / −2.73) |
| AB1_panel_adke_neel_054 | adke_neel_054: input and the six arms' smoothness weights on one scale (0.05–1), crop on the cast shadow over tactile paving (viewed; arm letters a–f in titles) | slides_panel_054.py @ a77e619, 2026-12-12 | pipeline_study/bundles/<arm>.g_none.r_frozen/adke_neel_054.npz (bundle manifests pinned in DECISIONS; per-file hashes not checked here) | E | no numbers |
| AB2_loss_terms_stage2 | Ablation 2 (12 images): S, shadow and material failure per loss term × weight (soft step + confidence, discrete + confidence, Sobel continuous) | slides_ablation2.py @ a633664, 2026-12-13 | eval/stage2_all/results.json (SHA-256 38764a626bab358a6689… matches 679c629), stage2_rank.json | F | **match**: S values per combination as in f9cf5ad / 679c629; soft step + Hessian ER_i 7.7 % (stored 0.076923) |
| AB2_mix_vs_first_12img | Loss term for soft step + confidence (12 images): S / shadow / material per scope, first derivative vs mixed | slides_mix60.py @ 84f8ef3 | eval/stage2_all/results.json (as above) | F | **match** (27.31 / 27.29 / 31.49 vs 28.05 / 26.85 / 35.84; f9cf5ad). The 60-image version (+1.22) has no figure |
| AB3_stage3_geometry_12img | Stage 3 (12 images): S, shadow, material per geometry for first-derivative and mixed loss, with the pre-screen's predicted new material relaxation | slides_stage34.py @ d39d15b, 2026-12-13 | eval/stage3/results.json (registered prefix 84800b435effd2ed479e, f494de3) | G | **match** (27.31, 27.39, 28.33, 29.87, 28.05, 28.41, 29.55, 30.32; carry none and depth) |
| GL1_gloss_within42 | Gloss within the 42: split and long-range error, glossy vs non-glossy; long-range pairs fail across region groups (57.0 % vs 0.0 % glossy; 46.5 % vs 1.6 % non-glossy); blind-labelled visible reflection, failing vs passing (viewed) | slides_gloss.py @ 4d15925, 2026-12-13 | reflection_sizing/followups/followups.json (843822e2…, recorded in bf3f69f), reflection_labels/step1.json (488ab971…, recorded in e8fb6a3) | R | **match**: reflection-sizing a99ebab entries bf3f69f (−11.3 [−31.7, +4.7]; +15.4 [+3.4, +27.9]; 0 of 49 / 57.0; 2 of 127 / 46.5) and e8fb6a3 (+0.0, +0.5, +7.7 [+1.4, +12.8]) |
| REG_tradeoff_12img | ΔS against Δlong-range vs soft step + confidence with frozen regions, 20 region / linking arms on the 12, with the acceptance region | region_tradeoff.py @ 58418d6, 2026-12-13 (data: region_tradeoff_data.py) | sources/region_tradeoff.json (no registered hash); per-stage rows.json | H | not checked independently (README: 52 checks against the stored rank blocks pass) |
| REG_tradeoff_12img_without_075 | Same, 11 images without taiwei_cui_075 | as above | as above | H | not checked independently |

**Other figure-like outputs** that could serve the needed figures (not in slides/):

| path | what it shows | provenance | hash status |
|---|---|---|---|
| <Project>/pipeline_study/eval/stage1_panel4/panels/{adke_neel_054, taiwei_cui_070, taiwei_cui_075, taiwei_cui_084}.png | Stage 1 panels, arms a–e (weights, R, L) | pipeline_eval, Stage 1 entry c62622c | **all four match** the registered prefixes (ee8f145270ee…, c232df34d61d…, 709b2ee99173…, 3a583975af42…) |
| <Project>/pipeline_study/eval/stage1_rerank60/panels/{adke_neel_054, 070, 075}.png | Train panels at the re-rank | febbf31 | **match** (49119554feba…, 6bee934dea86…, 5d31c9cc484d…) |
| <Project>/pipeline_study/eval/stage1/panels/taiwei_cui_075.png | Six arms on 075 | c62622c | **match** (caf582ec773c…) |
| <Project>/pipeline_study/eval/stage6/panels/taiwei_cui_084.png | 084 on val: R, L, weight for soft step + confidence (first derivative, mixed), discrete + confidence, Sobel continuous, region candidate (viewed; internal bundle names printed on it; no configuration 3 row) | 87f7ae3 | **match** (688168fa3c47…) |
| <Project>/report_assets/val_page/val_comparison_stage6_cfuse.html | 20 val images: input with pair overlay, R, L, 1 − w for configuration 3, soft step + confidence, discrete + confidence, cue fusion q02 | val_page_cfuse.py (07fc48d) | **match** (414b3d4987fd…, report-assets DECISIONS 2026-12-14 entry) |
| <Project>/report_assets/val_page/val_comparison_stage6.html; train_page/*.html (3); e_page/*.html (4) | Same layout without cue fusion; train 60; Sobel continuous pages | val_page.py, train_page.py, e_pages.py | no registered hash found |
| <Project>/report_assets/val_page/per_image/<image>_row.jpg | One composite row per val image | val_exports.py (58418d6) | not checked |
| <Project>/report_assets/review/val_pairs/acharya_mrudula_039_crops_01..06.png; adke_neel_074_crops_01..02.png | Crop sheets of pairs needing review: input, R, L, 1 − w per arm, evaluator profiles | review_crops.py (bdf838c) | no registered hash |
| <Project>/report_assets/texture_share/disagreement_overlays/{039, 008, 013, 017, 069}_disagreement_w0.8.png | Pixels configuration 3 relaxes ≥ 0.8 and soft step + confidence < 0.8, with L side by side | texture_share_overlays.py (3d0eab5) | **match** (report-assets DECISIONS 2026-12-14, e.g. 039 87054f08ce3c…) |
| <Project>/report_assets/review/val_pairs/amir_adnan_023_stairs/*.png; review/material_term/**.png | Stairs and material-term diagnostics | stairs023_*.py, mt_*.py | not checked |

**Needed figures: status**

| # | needed figure | status | nearest existing file |
|---|---|---|---|
| 1 | Method schematic | **does not exist** | none |
| 2 | One pair-annotation example per type (shadow, material, long-range) | **does not exist** as a figure | val_page HTML (SVG overlays of shadow / material pairs only); val_page/per_image/*_row.jpg |
| 3 | Weight-arm panel on adke_neel_054 | **exists**: slides/AB1_panel_adke_neel_054.png (report/ copy) | also pipeline_study/eval/stage1_panel4/panels/adke_neel_054.png (hash ✓) |
| 4 | Ablation 1 train forest plot | **exists**: slides/AB1_forest_dS_60img.png (and the 12-image version) | – |
| 5 | Train vs val forest for soft step + confidence and discrete + confidence | **does not exist** | AB1_forest_dS_60img (train only); the val numbers are only on the val comparison pages' summary |
| 6 | Partial-relaxation example | **does not exist** as such | texture_share disagreement overlays (hash ✓); review/val_pairs/adke_neel_074_crops_*.png (1 − w per arm) |
| 7 | acharya_mrudula_039 hard case | **exists in part**: review/val_pairs/acharya_mrudula_039_crops_01..06.png (crop sheets, no registered hash); texture_share/disagreement_overlays/acharya_mrudula_039_disagreement_w0.8.png (hash ✓) | no single report-ready figure |
| 8 | Fusion results | **does not exist** as a figure | val_page/val_comparison_stage6_cfuse.html (hash ✓), e_page HTML |
| 9 | Gloss, across vs within groups | **exists**: slides/GL1_gloss_within42.png (lower-left panel) | – |
| 10 | 084 panel | **exists in part**: pipeline_study/eval/stage6/panels/taiwei_cui_084.png (hash ✓; no configuration 3 row, internal names printed); stage1_panel4/panels/taiwei_cui_084.png (hash ✓); A3 (Sobel magnitude only) | no figure of the ISD-angle / red-excess diagnostic |
| 11 | Three-layer prototype | **does not exist** | none in report_assets |
| 12 | Qualitative R and L, final candidate (cue fusion q02) vs configuration 3, on val | **exists as an HTML page**: val_page/val_comparison_stage6_cfuse.html (hash ✓) | no report-ready PNG |

Sources:
- illumination_edge/report_assets/README.md @ 4b68b92, 2026-12-14 (12177cd) (captions, inputs, input hashes, scripts)
- illumination_edge/report_assets/*.py @ 4b68b92 (script ↔ figure mapping by output name; last-change commits as listed)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (Stage 1 c62622c, re-rank febbf31, Stage 2 f9cf5ad / 679c629, Stage 3 f494de3, Stage 6 87f7ae3: values and panel hashes)
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15 (Retinex 7c4eb85, calibration 7c4eb85, texture-share overlays, val page with cue fusion)
- illumination_edge/DECISIONS.md @ a99ebab, 2026-12-13 (gloss bf3f69f, reflection labels e8fb6a3)
- <Project>/pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab… matches the 679c629 entry) and tables.md (89cdf0588a71… matches)
Notes:
- MISSING: recorded hashes for all 66 figure PNGs (nearest checked: every committed file at 4b68b92 and d05f4ac).
- MISSING: figures 1, 2, 5, 6, 8, 11 (and report-ready PNGs for 7, 10, 12).
- Inconsistencies: I1 plots the Sobel continuous pair-run p 2.77, but the committed primary p is 2.938 (bundle weight; 7c4eb85). The figure's footnote discloses it.
- Plain-name rule: AB1_*, AB2_*, GL1 and the pipeline_study panels print the arm letters (a–f) or bundle ids. They need relabelling before they go in the report.

## Cross-check. Numbers in the 14 Dec presentation against committed values
For each number: the committed value at stored precision, its source, and a status.

**Sign convention:** S = 100 × Split at τ* 0.30 = 100 × (ER_i + ER_m) / 2. It is an **error score: lower is better**. A negative ΔS (arm − reference) is an improvement (Stage 1 entry: "lower is better").
Short arm names in the claim column follow the plain names: soft step + confidence, discrete + confidence, Sobel continuous.
Status: match / rounding only / mismatch / MISSING (or derived). "Derived" means arithmetic on committed numbers, shown.

| # | claim | presentation value | committed value (stored precision) | source | status |
|---|---|---|---|---|---|
| 1 | configuration 3, val without 084: S | 34.3 | 34.34 | d05f4ac DECISIONS, Stage 6 entry 87f7ae3 (2026-12-13) | rounding only |
| 2 | configuration 3, val without 084: material failure | 54.5 % | 54.52 (also "14.2 / 54.5" in the Retinex entry) | d05f4ac DECISIONS, e_conf / e_cand at the optimum (2026-12-14), table row configuration 3; 4b68b92 DECISIONS Retinex entry 7c4eb85 (2026-12-12) | rounding only |
| 3 | train 60: soft step − configuration 3, ΔS | −4.60 [−6.89, −2.33] | −4.60 [−6.89, −2.33] (paired 95% image bootstrap) | d05f4ac DECISIONS, Stage 1 re-rank on 60, febbf31 (2026-12-12) | match |
| 4 | train 60: S configuration 3 → soft step | 36.8 → 32.2 | 36.84 → 32.24 | febbf31 | rounding only |
| 5 | train 60: Δ material failure (soft step) | −8.8 | −8.84 [−11.71, −6.33] | febbf31 | rounding only |
| 6 | train 60: Δ shadow failure (soft step) | −0.4 | −0.36 [−4.31, +3.37] | febbf31 | rounding only |
| 7 | Stage 1 (12 images): soft step ΔS | −5.44 | −5.44 [−10.42, −1.26] | d05f4ac DECISIONS, Stage 1 entry c62622c (2026-12-12) | match |
| 8 | train 60: Sobel continuous ΔS, blocked by the shadow guard | −3.66 (blocked) | −3.66 [−5.98, −1.50]; blocked: shadow-pair mean E +2.76 [+0.78, +4.56] points | febbf31 | match |
| 9 | train 60: soft step − discrete + confidence | −1.70 | −1.70 [−3.09, −0.37] | febbf31 | match |
| 10 | Hessian with soft step: shadow failure 12.1 % → 7.6 % | 12.1 → 7.6 | 12.1 → **7.69** (stored 0.07692307692307693; tables.md prints 0.077; README caption 7.7 %) | d05f4ac DECISIONS Stage 2 f9cf5ad (2026-12-13) ("d lowers ER_i 17.0 → 12.1"; ΔER_i vs configuration 3 −9.31, vs first derivative −4.45); pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab… matches 679c629) | **mismatch** (7.69 rounds to 7.7, not 7.6) |
| 11 | Hessian: material +21 to +24 | +21 to +24 | "+20.7 to +24.1" (Hessian and Laplacian, soft step and discrete + confidence, vs first derivative); soft step + Hessian alone: +22.94 (stored vs_best ER_m) | f9cf5ad | rounding only (the range covers both terms and both weights, not soft step + Hessian alone) |
| 12 | mixed loss: material +4.5 (12 images) | +4.5 | +4.5 (soft step; +6.0 for discrete + confidence) | f9cf5ad | match |
| 13 | mixed − first derivative on 60 | +1.22 [+0.27, +2.23] | +1.22 [+0.27, +2.23] | d05f4ac DECISIONS loss-term re-rank on 60, 6c0b387 (2026-12-13) | match |
| 14 | Laplacian: S moved > 0.5 between stop-at-G and 2× for discrete + confidence and Sobel continuous | > 0.5 | discrete + confidence +0.65 (unstable); Sobel continuous −0.58 (unstable) | f9cf5ad; Stage 2 addendum 679c629 (2026-12-13) | match |
| 15 | geometry: depth ΔS (vs geometry none) | +0.07 | +0.07 [−1.25, +1.96] (first derivative) | d05f4ac DECISIONS Stage 3 f494de3 (2026-12-13) | match |
| 16 | geometry pre-screen: new material relaxed | 5–28 % | 5.3 / 13.4 / 27.5 % (depth / depth + folds / full); the entry's text says "5 → 13 → 28 %" | f494de3 | rounding only |
| 17 | linking: 12 hard-link variants, long-range | −3.4 to −7.4 | −3.38 to −7.43 (entry text: "actual −3.4 to −7.4") | d05f4ac DECISIONS B (region variants on the 12), 123e158 (2026-12-13) | rounding only |
| 18 | linking: 12 hard-link variants, ΔS | +2.3 to +5.6 | +2.31 to +5.62 | 123e158 | rounding only |
| 19 | lift-only: ΔS | +3.7 to +9.6 | +3.67 to +9.64 (soft link with lift-only merge, against its own base; against frozen +0.67 to +6.64) | d05f4ac DECISIONS re-run lift-only soft link on the 12, aec53e9 (2026-12-14) | rounding only (ambiguous: the hard-link lift-only variants are +2.04 to +4.95 against frozen, entry 2026-12-13 "exploratory hard linking (lift-only merge guard)") |
| 20 | val 19: soft step − configuration 3 | +1.43 [−0.55, +3.34] | +1.43 [−0.55, +3.34] | Stage 6 87f7ae3 | match |
| 21 | val 19: Δ shadow failure (soft step) | +5.58 [+2.11, +9.22] | +5.58 [+2.11, +9.22] | 87f7ae3 | match |
| 22 | val 19: discrete + confidence − configuration 3 | −0.16 | −0.16 [−1.42, +1.02] | 87f7ae3 | match |
| 23 | val 19: soft step − discrete + confidence | +1.59 [+0.47, +2.94] | +1.59 [+0.47, +2.94] | 87f7ae3 | match |
| 24 | diagnosis: 32 of 42 partly relaxed | 32 of 42 | 32 of the 42 newly failing shadow pairs (val without 084) are pairs soft step relaxes ("relaxed, failed on the solve side", relaxation ≥ 0.5) | d05f4ac DECISIONS Stage 6 diagnostics d807f41 (2026-12-13) | **count matches, wording does not**: 32 is relaxed ≥ 0.5 (5 of them ≥ 0.9). Partly relaxed in [0.5, 0.9) is 27 of 42 (derived, J.1) [added at assembly] |
| 25 | diagnosis: median relaxation | 0.73 | 0.730 [q1 0.652, q3 0.827], on the **36** relaxed pairs of **all val (20)**; configuration 3 relaxes them at 0.950 | d807f41 | match (scope differs from claim 24: 36 pairs with 084, not the 32) |
| 26 | diagnosis: partial relaxation from confidence | 70 % | "70 %" of partial shadow pairs (relaxation in [0.5, 0.9)) on **train**: (401 + 339) / 1059; step 30.1 % | d05f4ac DECISIONS strength checks on train, 64317e3 (2026-12-13) | match (train, not val) |
| 27 | review: shadow failing, configuration 3 / soft step / discrete + confidence | 66 / 92 / 74 | 66 / 92 / 74 (val without 084, eligible 466) | 4b68b92 DECISIONS straddle sensitivity, df8e584 (2026-12-14) | match |
| 28 | review: material failing | 241 / 229 / 232 | 241 / 229 / 232 (val without 084, eligible 442) | df8e584 | match |
| 29 | review: genuine material failing | 145 / 142 / 137 | not found | – | **MISSING** (checked: DECISIONS at 4b68b92, d05f4ac, 35c2973, 872c20d, a99ebab; report_assets/review/** md/json; sizing/summary.md @ 4b68b92) |
| 30 | review: reflection material failing | 30 / 23 / 26 | not found | – | **MISSING** (as #29) |
| 31 | 084: shadow pairs failing of 97 | 55 / 67 / 63 | derived: val 20 failing 121 / 159 / 137 minus val without 084 66 / 92 / 74 = **55 / 67 / 63**; eligible 563 − 466 = 97 | df8e584 | match (derived by subtraction) |
| 32 | 084: 51 shadow pairs on one line | 51 | "Upper rail line (51)"; Part L2 table 51 pairs | d05f4ac DECISIONS 2026-11-30 084 follow-up; 2026-12-03 Phase 7m Part L2 | match |
| 33 | G = largest duality gap among the 72 Stage 1 solves | ≈ 0.037 | G = 0.0374725623221707 ("the largest relative gap at stop among the 72 Stage 1 screen12 solves", configuration 3 on baskar_akilan_051) | 35c2973 DECISIONS, 2026-12-12 amendment 5 (file last change 1960edb, 2026-12-13); d05f4ac DECISIONS "G = 0.03747" | match |
| 34 | single cue: texture continuity AUC | 0.60 | "AUC of D 0.56–0.60" | 872c20d illumination_edge/docs/cue_summary_for_report.md (2026-12-14), row 11 (round 6, e85615b); d05f4ac DECISIONS round 6 heading "AUC 0.56–0.60" | match (upper end of the committed range only) |
| 35 | single cue: SAM 2.1 AUC | 0.62–0.67 | 0.62–0.67 (per-point rule) | cue_summary row 13 (1ab0b0a); d05f4ac DECISIONS round 8 | match |
| 36 | single cue: SAM 2.1 splits shadow pairs | 27 % | 26.7 % (on the image) | cue_summary row 19 (347b85d) | rounding only |
| 37 | acharya_mrudula_039 material failure | 83–87 % | configuration 3 83 % (25 / 30); discrete + confidence 26 failing m → 26 / 30 = 86.7 % (derived; eligibility at τ* is the same in every arm). Soft step's rate not found | 872c20d DECISIONS round 4 (2026-12-13) table; 872c20d DECISIONS L-step flag results (2026-12-14) "c catches 0 of 26" | rounding only (upper end derived; soft step not checked) |
| 38 | fusion: out-of-fold AUC | 0.907 | 0.907 [0.879, 0.936] | cue_summary row 14 (3160cd0); d05f4ac DECISIONS round 9 | match |
| 39 | fusion: more material pairs than the level control | 125–161 | +125 / +149 / +161 m (q02 / q05 / q10) | cue_summary rows 14–16 | match |
| 40 | q02 − discrete + confidence: pooled 79 / train / val without 084 | −0.42 [−0.95, +0.17] / −0.32 / −0.80 [−1.91, +0.14] | −0.42 [−0.95, +0.17] / −0.32 [−0.94, +0.30] / −0.80 [−1.91, +0.14] | d05f4ac DECISIONS c_fuse at the optimum, 471aaf2 (2026-12-14) | match |
| 41 | q05 − discrete + confidence | −0.91 [−1.58, −0.23] / −0.84 / −1.14 [−2.57, +0.24] | −0.91 [−1.58, −0.23] / −0.84 [−1.63, −0.06] / −1.14 [−2.57, +0.24] | 471aaf2 | match |
| 42 | q10 − discrete + confidence | −0.90 [−1.72, −0.05] / −0.96 / −0.51 [−2.55, +1.62] | −0.90 [−1.72, −0.05] / −0.96 [−1.89, −0.03] / −0.51 [−2.55, +1.62] | 471aaf2 | match |
| 43 | q02 − configuration 3 | −2.77 [−4.26, −1.38] / −3.22 / −0.96 | −2.77 [−4.26, −1.38] / −3.22 [−5.01, −1.62] / −0.96 [−3.05, +0.80] | 471aaf2 | match (see inconsistency 3 on the train lower bound) |
| 44 | q10 val Δ shadow failure | +2.15 | +2.15 (val without 084, vs discrete + confidence) | 471aaf2 | match |
| 45 | gloss: glossy images in the 42 | 17 of 42 | 17 train + val images (13 / 4), all in the 42 | a99ebab DECISIONS, reflection / gloss sizing registration (2026-12-12) | match |
| 46 | gloss: long-range | +15.4 [+3.4, +27.9] | +15.4 [+3.4, +27.9] (train + val, descriptive; configuration 3) | a99ebab DECISIONS follow-ups 1–3, bf3f69f (2026-12-12) | match |
| 47 | gloss: long-range failures across vs within groups | 57 % vs 0 % | 57.0 % vs 0.0 % (0 of 49), **glossy images, configuration 3**; non-glossy 46.5 vs 1.6 % | bf3f69f | rounding only ("d" here is the long-range pair type, not the soft step arm) |
| 48 | gloss: blind labels | 1,442 | 1,442 pairs (yes 142, no 1,279, unsure 21) | bf3f69f; e8fb6a3 (2026-12-13) | match |
| 49 | gloss: visible reflection in failing material pairs | +7.7 points | +7.7 [+1.4, +12.8] (m pairs, configuration 3, 17 glossy images, unsure as no) | a99ebab DECISIONS reflection labels, e8fb6a3 | match |
| 50 | 084: median angle, rail line (51) | 8.8° | 8.8° in report_assets/review/isd084/README.md and numbers.json (**not committed, no registered hash**) | script isd084_diag.py @ 4b68b92 (b1e375d, 2026-12-14); no DECISIONS entry | **MISSING** (uncommitted value equals) |
| 51 | 084: median angle, wall cast shadow (6) | 12.3° | 12.3° (uncommitted, as #50) | as #50 | **MISSING** |
| 52 | 084: median angle, lower rail (33) | 3.0° | 3.0° (uncommitted) | as #50 | **MISSING** |
| 53 | 084: median angle, stairs (7) | 1.5° | 1.5° (uncommitted) | as #50 | **MISSING** |
| 54 | other 19 val images: median angle (467) | 1.5° | 1.5° over 467 shadow pairs (466 eligible) (uncommitted) | as #50 | **MISSING** |
| 55 | red log excess: line / blue wall / other 19 | +0.61 / +0.24 / −0.003 | +0.609 / +0.243 / −0.003 (uncommitted) | as #50 | **MISSING** |
| 56 | line pairs failing: configuration 3 | 48 of 51 | 48 / 51 (Part L2 "base", i.e. configuration 3's stored 20k rows; Stage 1 reproduces them) | d05f4ac DECISIONS 2026-12-03 Phase 7m Part L2 (taiwei_cui_084's four pair groups) | match |
| 57 | line pairs failing: discrete + confidence and soft step | 51 and 51 | 51 / 51 for both, in the uncommitted isd084 README only | as #50 | **MISSING** (derivable from pairs_full.json, hash 6b9f597b… recorded in df8e584, but only with the line's pair ids; isd084/pairs.csv has no recorded hash) |
| 58 | three-layer: option A recovers about 92 % of S | ~92 % | Σ S 76,432 of the true 82,896 = 92.2 % at stop (round 3; 93.6 % after round 1). This S is the **synthetic specular layer** of I = R·L + S, CPU test scene, not the summary score | 7fc055c DECISIONS, three-layer amendment 2 tests (2026-12-13) | rounding only (the test itself failed) |

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (last change f29d8cd). Entries: Stage 1 c62622c; re-rank febbf31; Stage 2 f9cf5ad and addendum 679c629; Stage 3 f494de3; loss re-rank 6c0b387; region variants 123e158; lift-only aec53e9; Stage 6 87f7ae3; diagnostics d807f41; strength checks 64317e3; c_fuse 471aaf2; e_conf / e_cand (2026-12-14); Part L2 (2026-12-03); 084 follow-up (2026-11-30)
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15 (straddle sensitivity df8e584, 2026-12-14; Retinex 7c4eb85)
- illumination_edge/DECISIONS.md @ 35c2973, last change 1960edb 2026-12-13 (G, amendment 5)
- illumination_edge/DECISIONS.md and illumination_edge/docs/cue_summary_for_report.md @ 872c20d, 2026-12-14 (rounds 4, 6, 8, 9, L-step flag)
- illumination_edge/DECISIONS.md @ a99ebab, 2026-12-13 (gloss registration, follow-ups bf3f69f, reflection labels e8fb6a3)
- illumination_edge/DECISIONS.md @ 7fc055c, 2026-12-13 (three-layer amendment 2 tests)
- <Project>/pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab358a6689… matches the 679c629 entry) (soft step + Hessian ER_i exact)
Notes:
- MISSING: #29, #30 (genuine / reflection material failing counts), #50–#55 (084 angles and red excess), #57 (line failures under soft step and discrete + confidence). Nearest files: report_assets/review/isd084/{README.md, numbers.json} (SHA-256 b30c8a874eff…, e1e4bd150176…, no committed record); report_assets/review/val_pairs/step4_counts.md (0b07348cd13c…, no record).
- derived: #31 (subtraction of committed counts); #37 upper end (26 / 30). No script was needed.
- The registration column is not filled for this cross-check: every claim is a copy of a committed result, not a new comparison.


## Methods facts

Fact-check for report/report_methods.md. Read-only; every quote is verbatim from a committed file at a pinned commit.
Citation form: `path @ pin` (the commit read), then the date and commit that introduced the quoted text (found with
`git log -S`), then the line numbers at the pin. DECISIONS.md @ d05f4ac last changed 2026-12-15 (f29d8cd); METRICS.md
@ d05f4ac last changed 2026-12-14 (3160cd0). Grader code: `<Project>/codebase-pipeline/metrics` is **not tracked** in
that worktree (it is excluded by `.git/info/exclude` line 8, `/metrics`). The grader files read here (core/patches.py,
core/pair_metrics.py, core/profiles.py, core/aggregate.py, config.yaml) are byte-identical (SHA-256) to branch
**metrics-v1 @ 65f8c5c (2026-11-23 16:36)**, and that is the commit cited. Tag annotations-v1.1 = 90e30b7 (2026-11-23
16:29), an ancestor of 65f8c5c; between the two only config.yaml's `annotations_freeze.tag` line changed (annotations-v1
→ annotations-v1.1). "a·n + grey model" = the code kind `an_bg` (log L = a·n + b·g).

### 1. ISD: how the per-pixel ISD n_p is estimated

**Answer (one clause):** n_p is the output of a pretrained ViT ISD network run on the linear image resized to 512 × 512.
The output is L2-normalised per pixel, resized back to full resolution, renormalised to unit length and oriented to a
positive component sum. The solver reads it as "the bundle's isd". It is not fitted by the solver.

- training/training/loss.py @ d05f4ac (file last changed fc183c0, 2026-11-28), line 1: "Parameterisation: log L = a·n (n = the bundle's isd, a one scalar per pixel)".
- illumination_edge/DECISIONS.md @ d05f4ac, lines 9999–10002 (entry "2026-12-11: Edge-profile cue on the Sobel-base caches", text from ab1c4d5, 2026-12-11): "**How it is made:** the ViT ISD network (vit_12_linear.pth) runs on the linear image resized to 512 × 512 (INTER_AREA). Its output is L2-normalised per pixel (model_utils.predict), resized back with INTER_LINEAR, renormalised (make_isd_and_logchroma.unit), and stored as unit × 65535 in float32."
- illumination_edge/DECISIONS.md @ d05f4ac, lines 5632–5633 (entry "2026-11-27: edge_pipeline Phase 5 review rulings and Phase 6 scope", text from c3afa26, 2026-11-27): "Add an ISD field: the exact ISD array material_edges consumes (the resize-512 ViT map, brought to full resolution as the detector does), renormalised to unit length, oriented to a positive component sum, float32."
- Route (resize-512, not full-res): illumination_edge/DECISIONS.md @ d05f4ac, line 13 (Phase 0, 2026-11-07): "**Route: default (512×512 and back), not `--full-res`.**"
- Side fact: the map carries no magnitude (DECISIONS.md @ d05f4ac line 10003: "So the ISD map carries no magnitude and no full-shadow depth.").

### 2. Objective: Q, the η ridge, and b

**Q** (edge_pipeline/docs/METRICS.md @ d05f4ac, line 465, section "Phase 7c (registered 2026-11-27, before any Phase 7c run; Phase 7b review rulings)", text from 5a78bd6, 2026-11-27):
"Q = Σ_links w_link |Δ(a·n)|² / Σw: the same links and weights as S, with the squared Euclidean norm over channels."
- The objective, same section, line 462 (the line begins "**Amended loss (rulings 2–3)**, in the original units:"): "P(a, c) = S(a) + λ_m·M(a, c) + δ·Q(a) + η·mean(a²)."
- Code: training/training/loss.py @ d05f4ac, lines 139–149, `quadratic_smoothness`: "Q (Phase 7c ruling 2): Σ w_link ‖Δ log L‖² / Σ w_link over the same links and weights as S (denominator clamped at 1)." Body: `num = (wx * dx.pow(2).sum(1, keepdim=True)).sum() + (wy * dy.pow(2).sum(1, keepdim=True)).sum()`; `return num / (wx.sum() + wy.sum()).clamp_min(1.0)`.

**Does the η ridge cover b? Yes.** In the a·n + grey model the ridge is η times the mean over pixels of a² + b².
- edge_pipeline/docs/METRICS.md @ d05f4ac, line 730 (section "Phase 7e … (registered 2026-11-28, before any Phase 7e run)", text from 9d400b3, 2026-11-28): "The η term is η·mean(a² + b²) (the coefficient form)."
- training/training/pd_param.py @ d05f4ac (last changed 0a9c422, 2026-11-28), line 7: "E = mean Σ_k x_k² (eta_on "coef", default) or mean ‖Bx‖² (eta_on "logL")". Line 166: `return x.pow(2).sum(0).mean() if self.eta_on == "coef" else self.Lmap(x).pow(2).sum(0).mean()`. training/tools/e2e_solve.py @ d05f4ac (e77396e, 2026-12-01), lines 53–54, builds `PP.ParamProblem(*args, kind="an_bg", …)` without `eta_on`, so the default "coef" applies.
- training/training/param.py @ d05f4ac (0a9c422, 2026-11-28), line 19: "η term: η·mean over pixels of Σ_k coef_k² (coefficient form; for "an" this is the Phase 7c η·mean(a²))".
- illumination_edge/DECISIONS.md @ d05f4ac, line 8520 (entry "2026-12-01: Grader-pair oracle, Part E", text from 2e56833, 2026-12-01): "**NηE, the coefficient ridge:** η 1e-6, the mean over pixels of a² + b² (pd_param.py:165-166, 171; phase7l_runs.py:27)."

**Is b per pixel in the a·n + grey model? Yes.**
- training/training/param.py @ d05f4ac, line 5: "an_bg   D1: log L = a·n + b·g, g = (1, 1, 1)/√3     2 outputs per pixel".
- training/training/pd_param.py @ d05f4ac, line 5: "Primal x = (coefficients (k, H, W), c̃ (R, C)), log L = B x with B per pixel: [n] (an), [n, g] (an_bg, D1)". Line 115 (Lmap): `return x[0][None] * self.n + x[1][None] * self.g`.

### 3. Charbonnier ρ_ε in training/training/loss.py

**Form: sqrt(Σ_c d_c² + ε²) − ε, with the − ε. ε = 1e-3. The norm is joint over channels:** the Euclidean (L2) norm of the 3-channel difference sits inside the root.
- training/training/loss.py @ d05f4ac (fc183c0, 2026-11-28), lines 4–6 (docstring): "Charbonnier ρ(d) = sqrt(Σ_c d_c² + ε²) − ε, ε = 1e-3, joint over channels, on log L; forward 4-neighbour differences (links inside the image only); each link weighted by min(w_p, w_q); S = Σ w_link ρ / Σ w_link".
- Same file, line 25: `EPS = 1e-3`. Lines 28–30:
  `def charbonnier_joint(d: torch.Tensor, eps: float = EPS) -> torch.Tensor:` / `"""(B, C, ...) -> (B, 1, ...): sqrt(Σ_c d_c² + ε²) − ε."""` / `return torch.sqrt(d.pow(2).sum(dim=1, keepdim=True) + eps ** 2) - eps`
- The solver uses the same ε: training/training/pd_solver.py @ d05f4ac (3a8f436, 2026-11-28), line 32: `EPS = LS.EPS`. Line 6: "S = Σ_ℓ w_ℓ ρ_ε(Δ_ℓ(a n)) / W          (Charbonnier, joint over channels; the loss.smoothness links and weights)".

### 4. Material term: eligible pixels and N_anchored

**Eligible:** pixels outside the boundary-band, sky, saturated and small-region (< A_min) masks. The anchor statistic and the loss use the same set. **N_anchored** = the number of anchored pixels, which is the number of eligible pixels (pooled over the batch in the network loss; per image in the solver).
- training/training/loss.py @ d05f4ac, lines 13–14: "Eligible = not in the boundary band, sky, saturated or small-region (< A_min) masks; the anchor statistic and the loss use exactly that set." Line 123: `count += int(m.sum())` (m = that image's eligible mask). Line 125: `loss = total / max(count, 1)`.
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 394–397 (section "Phase 7b (registered 2026-11-27, before any Phase 7b run …)", text from da76bec, 2026-11-27): "M = Σ over anchored pixels of Σ_c ρ_q(u), divided by the number of anchored pixels." … "The anchor statistic and the loss use the same eligible set (not in the band, sky, saturated or small-region masks)."
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 463 and 466 (Phase 7c, 5a78bd6, 2026-11-27): "M(a, c) = Σ_r Σ_{p eligible in r} Σ_ch ρ_q(ℓI − a·n − c_r)_p,ch / N_anchored" and "Condat–Vũ on N_anchored·P, jointly over (a, c̃)."
- Solver: training/training/pd_param.py @ d05f4ac, lines 60–61: `self.idx = torch.nonzero(el).squeeze(1)` / `self.N = int(self.idx.numel())` (el = the eligible mask). So the solver's N is the eligible-pixel count.
- Note: the term "N_anchored" is used in METRICS.md but never defined there in one sentence. "anchored pixels" = eligible pixels follows from the code above.

### 5. Configuration 3: freeze, cone half-angle, add-on rules, relaxed band

**Freeze commit and date: e3ab839, 2026-11-30 17:21:50 −0800** ("DECISIONS: configuration 3 frozen (owner); base runner validated on 5; configuration 3 imported and gated on 80; post hoc configuration 3 - base"). It is an ancestor of d05f4ac.
- illumination_edge/DECISIONS.md @ d05f4ac, lines 7908–7911 (entry "2026-11-30: Owner decision: the frozen method uses configuration 3; …", added by e3ab839): "**Decision (owner):** the frozen method uses configuration 3, the soft score merger, and Part M measures that chain. The amended Part M and the new Part L2 are registered in METRICS.md (commit 0cc8a16) before running."
- Before it: selection 29181b5 (2026-11-30 16:40, "Phase 7m Part L results (configuration 3, the soft score merger, selected …)"). METRICS registration 0cc8a16 (2026-11-30 17:01). Code imported from prep-8f commits 32559e0 and 50984e3 (DECISIONS.md line 7927). Gate acef35a (line 7940).
- The material detector inside it was frozen earlier: illumination_edge/frozen/h29_h35sb/README.md @ d05f4ac (751cc22, 2026-11-15): "# h29_h35sb (FROZEN 2026-11-15T12:17:26)".

**ISD cone half-angle: 3.43° confirmed.** The exact value is arctan 0.06 = 3.4336°.
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 4708–4709 (section "Material-detector ISD allowance sweep (owner; diagnostic only; registered 2026-12-11 …)", text from ccb95d5, 2026-12-11): "a = tan φ, except at the current point, where a = 0.06 exactly (φ = arctan 0.06 = 3.4336°, listed as 3.43°)."
- Same file, lines 4598–4599 (section "Three uses of the ISD-to-grey angle α", 9f4aaa2, 2026-12-11): "for a pure lightness edge (dm = c·g), d_mu = c sin α and d_par = c cos α. The numerator is c (sin α − 0.06 cos α), which is 0 for tan α ≤ 0.06, i.e. α ≤ 3.43°." Line 4594: "D_mu = max(0, d_mu − 0.06·|d_par|) / √(0.03² + (T_L + T_R)/4)".

**Add-on rules (names): H29 and H35-SB.** The committed sources apply them to the material mask **before** the 2 px subtraction, not after (see Inconsistencies).
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 6345–6346 (section on the pipeline study's arm definitions, registered 2026-12-12, text from ad1b70e, 2026-12-12): "**a_cfg3:** configuration 3 = the default (no configuration). Frozen raw step − material (2 px, add-on rules) and the frozen band."
- illumination_edge/material_trace.py @ d05f4ac (1012992, 2026-12-12), line 37: `6: "add-on rule (H35-SB)"`. METRICS.md @ d05f4ac line 4852: "6. **add-on rule:** in mat29 but not in m1 (released by H35-SB, or dropped after the release);"
- Order: METRICS.md @ d05f4ac lines 4600–4602: "the released material mask m1 in glossy_h35sb.run_image (:93-97), just before illum = raw & ~(dist_to(m1) ≤ 2.0). This is after H29 and H35-SB, so the release rule never sees the new channel." Lines 4589–4590 name H29 as "illumination_edge/candidates_v2.material_h29 :60-79". Line 4597: "fine D ≥ 8 (H29)".
- frozen/h29_h35sb/README.md @ d05f4ac: "H29 + H35-SB (surface bound)."

**Relaxed band:** a distance fall-off around the illumination node set (raw step pixels more than 2 px from material): R = 1 for d ≤ 2 px, exp(−(d − 2)²/2) for 2 < d ≤ 5, 0 beyond. Then w = clip(0.05 + 0.95·(1 − R), 0.05, 1).
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 6325–6331 (arm-definitions section, "### 1. The smoothness weight's shaping (configuration 3, found in the code; registered unchanged)", text from ad1b70e, 2026-12-12): "**Configuration 3's chain** (policy.evaluate; the canonical bundle's recorded policy: band fixed, r0 2, σ 1, γ 1, w_min 0.05, r_sub 2, evidence ramp 0 → 1, geometry_term false): illumination node set = step_raw pixels not within r_sub 2 px of a p_mat ≥ 0.5 pixel (a = 1); **R** = policy.illum_relaxation_edt(a, 2, 1) = k(d), with d = cv2 DIST_L2 / DIST_MASK_PRECISE distance to the set and k(d) = 1 for d ≤ 2, exp(−(d − 2)² / 2) for 2 < d ≤ 5, 0 beyond; T_illum = policy.transfer(R, γ 1, w_min 0.05) = 1 − 0.95·R on R clipped to [0, 1], that is 0.05 + 0.95·(1 − R); T_geom = 1 (geometry_term false); **w = clip(min(T_illum, T_geom), 0.05, 1).**"
- Same parameters in the frozen detector: illumination_edge/frozen/h29_h35sb/params.json @ d05f4ac (751cc22, 2026-11-15): `"remove_px": 2.0`, `"soft": {"r0": 2.0, "sigma": 1.0, "w_min": 0.05}`.

### 6. Regions: configuration 3's material regions and region groups

**One sentence:** S1 units are a marker-controlled watershed over-segmentation of an edge-evidence surface (material nodes and occlusion edges set to the maximum, so every unit is closed). Configuration 3's regions (S2) come from a greedy additive edge contraction of the S1 adjacency graph. It contracts the edge with the largest c = A − β·R − γ·T while c > 0, with β 4 on material-covered boundary length, γ 0.5 on the soft step-logit score, and an ISD-aware appearance attraction with scale lo 2. With no linking, the region group ids (group_ids) are the S2 regions themselves.
- Merge: edge_pipeline/docs/METRICS.md @ d05f4ac, lines 5855–5862 (section "Region merge threshold and a first material-linking layer (owner; diagnostic only; registered 2026-12-12 …)", text from 05e0fd2, 2026-12-12): "**The merge in configuration 3** is region builder v3's greedy additive edge contraction (GAEC, regions.merge_gaec; the constrained merge with cannot-links was replaced in Phase 8b Part G) with the Phase 8f Part C soft score. On the RAG of the S1 units it contracts the edge with the largest c = A − β·R − γ·T while c > 0. Its parameters: **β = 4.0** (`beta`): weight of the repulsion R_uv = covered boundary pixels (within r_b = 2 px of a material node with p_mat ≥ 0.5, or of an occlusion edge when depth_edges_bound_regions is on); **γ = 0.5** (`score_gamma`): weight of the per-edge soft step-logit term T (the contour-score cache); **lo = 2.0** (`veto_threshold`): the appearance scale of the attraction A_uv = uncovered |Γ_uv| · max(0, 1 − d_uv / lo), d_uv the ISD-aware level distance of the two units."
- S1 units: illumination_edge/DECISIONS.md @ d05f4ac, lines 4713–4727 (entry "2026-11-27: edge_pipeline Phase 3 review rulings and region builder spec v1", text from 0a61d4f, 2026-11-27): "S1 units: an over-segmentation bounded by all edge evidence." … "Surface f = max(D_fine / 2, r₄ / τ_step)." … "Node pixels and the occlusion edges (depth_edge_mask, upsampled, no creases) are set to max f." … "Markers: h-minima of f, with a minimum marker area. A marker-controlled watershed, so units are closed by construction." S1 parameters at configuration 3: "h 0.5 and min_marker_area 16 (S1)" (METRICS.md @ d05f4ac line 5865).
- Groups = S2: edge_pipeline/docs/METRICS.md @ d05f4ac, line 2713 (section "Detection headroom oracle, Part A …", c580f62, 2026-12-01): "**Check:** group_ids and region/s2 are the same partition on every image." Lines 4922–4924 (dd07c11, 2026-12-12): "linking: none (link false), so there are no linked groups and the region map is the bundle's group_ids (= region/s2)." Line 4921: "depth_edges_bound_regions: false".
- Bundle: METRICS.md @ d05f4ac line 1847: "| 3 | soft score merger (Phase 8f), β 4, γ 0.5 | prep phase8f/bundles/C/illum_only_regions_v3_soft_b4_g0.5 |".

### 7. Dataset: image source and resolution

**Source (recorded):** the dataset folder `image_data/val_set`, 503 TIFFs. The images are 16-bit linear RGB that are already black-subtracted and white-balanced. **Resolution: no per-dataset resolution is recorded for the 80 / 100 study images.** Only sizes of subsets are recorded (see below). NOT FOUND for one dataset-wide resolution statement.
- illumination_edge/DECISIONS.md @ d05f4ac, line 1538 (text from bed0b5a, 2026-11-09): "pool `image_data/val_set`: 503 TIFFs, 492 eligible after excluding the 10 dev stems and acharya_mrudula_068".
- metrics/config.yaml @ 65f8c5c (metrics-v1, 2026-11-23), lines 16–19: "# The raw dataset. Every image used here is in val_set (the 46 annotated images are byte-identical there; checked by SHA-256 against each annotation file)." `val_set: image_data/val_set`. Line 22: "read(path) -> (H, W, 3) uint16 linear RGB".
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 3785–3786 (Sobel base setup, registered 2026-12-11, text from a951a53, 2026-12-11): "cv2.imread(IMREAD_UNCHANGED) → uint16 BGR → cv2.cvtColor(COLOR_BGR2RGB). Linear RGB, black level 0: the stored TIFFs are already black-subtracted and white-balanced."
- Resolution (subsets only): DECISIONS.md @ d05f4ac lines 7–9 (Phase 0, 2026-11-07), the 10 first dev images: "10 uint16 LZW RGB TIFFs … Landscape 1023×768 (W×H) … Portrait 768×1023". Lines 2344–2346 (glossy annotation set, 2026-11-12): "768×1365, 768×1020, 1023×768". Line 5974 (Phase 7 smoke test): "at full 1023×768 resolution".
- Nearest files checked for a dataset-wide statement: metrics/SPEC_v1.md, metrics/DESIGN.md, metrics/README.md @ 65f8c5c; METRICS.md and DECISIONS.md @ d05f4ac. No camera or capture source is recorded either.

### 8. Split strata: why the no-test strata were barred from test

**The rule is recorded, and the count of 37 is confirmed. The reason is NOT FOUND.** No committed text says why the dev and glossy_dev groups may not be in test. Nearest files checked: metrics/DESIGN.md, metrics/PROGRESS.md, metrics/tools/assign_splits.py @ 65f8c5c; commit messages 1681a27 / df28afb; DECISIONS.md and METRICS.md @ d05f4ac.
- metrics/DESIGN.md @ 65f8c5c (2026-11-23), lines 442–443 ("Deltas from 2026-11-23", owner rulings): "**Re-split.** The 25 dev images (provenance group dev = dev_v2 + heldout) are in train / val only; none is in test." Lines 487–490 ("Re-split 2"): "glossy_dev images (like dev) are in train / val only … (`tools/assign_splits.py --glossy-totals 13,4,4`, default no-test groups dev and glossy_dev)."
- metrics/PROGRESS.md @ 65f8c5c, lines 511–518 (re-split 2, commits df28afb and 5eb5f19, 2026-11-23): "| A glossy, glossy_dev (no test) | 12 | 9 | 3 | 0 |" and "| A non-glossy = dev (no test) | 25 | 19 | 6 | 0 |". Also: "test is 80% annotator_b, because 37 of yueren's 46 images (dev, glossy_dev) may not be in test."
- metrics/tools/assign_splits.py @ 65f8c5c, lines 4–5: "Owner rulings 2026-11-23: provenance groups in --no-test-group (default: dev and glossy_dev) get no test images".
- Context only, not a stated reason: these groups are the development images that the detectors were tuned on. For example, DECISIONS.md @ d05f4ac line 2195 (2026-11-12): "global (t, w) = (1, 6) fitted on the 25 development images". Line 2281: "No further tuning on the 25 development images (owner)."

### 9. Leak pairs: s_random and their error

**Definition:** random-pool s pairs. These are same-material, same-light pairs that cross no edge. The seed point is proposed uniformly at random by the tool, and the partner is placed 20–80 px away. **Error:** E = ‖ΔℓR‖ between the two patch medians (channel norm = RMS over the 3 channels). A pair fails unless E ≤ max(τ, 2.5·se_tex) and H_R ≤ max(τ, H_I) + 1e-5 (the widened rule). Leak = ER_s_random = failing / eligible, pooled over pairs.
- metrics/SPEC_v1.md @ 65f8c5c (file last changed 6196a36, 2026-11-18), §3: "| s | no edge | same | same | R (L mirrors it) | new |". "s, random pool: the tool proposes seed points uniformly over valid pixels. The annotator accepts, nudges ≤ 10 px, or rejects (rejections logged with a reason), then places the partner 20–80 px away with no edge crossed." §4: "| s | ‖ΔℓR‖ (leak offset; ΔℓL mirrors it) | H\_R (leak halo along the path) | E ≤ τ and H ≤ τ | random pool only |". §5: "| Leak error | ER\_s, random pool | …".
- edge_pipeline/docs/METRICS.md @ d05f4ac, line 1434 (Phase 7l, registered 2026-11-29, d977bb1): "The pairs: kind s_random (the grader's random same-material, same-light, no-edge pairs; the Leak pairs)." Line 1266: "Leak in continuous form (s_random): E = ‖ΔℓR‖;". Line 6583 (2026-12-12): "leak error = 100 × ER_s_random (random-pool s pairs);". Line 6549 (8bb7cd7, 2026-12-12): "R-flat kinds (i, s_random, d_R): E ≤ max(τ, 2.5·se_tex) and, with a profile, H ≤ max(τ, H_I) + 1e-5."
- Code: metrics/core/pair_metrics.py @ 65f8c5c (6464608, 2026-11-23), line 30: `R_FLAT = {"i", "s_random", "s_targeted", "d_R"}`. Line 33: `HEADLINE = {"i": "split", "m": "split", "s_random": "leak", "d_R": "long_range"}`. Line 118 (in measure_pred): `E = {"R": nR, "L": nL, None: float("nan")}[E_kind]`.
- The SPEC's plain rule (E ≤ τ and H ≤ τ) was later widened for the R-flat kinds (pair_metrics.py docstring lines 13–15, "Widened (Delta Q1)"). The headline uses the widened rule.

### 10. Decision scope: when "val without taiwei_cui_084" was registered

**c49faf1, 2026-12-12 13:48:48 −0800** (branch sobel-base, "Decision scope (Yueren): val without taiwei_cui_084 for the subtraction-tolerance line; …; recorded before any computation"). It was adopted for the pipeline study in **ad1b70e, 2026-12-12 19:08:09 −0800** (arm-definitions registration). **Both come before 87f7ae3 (2026-12-13 15:04:03), and both are its ancestors.**
- illumination_edge/DECISIONS.md @ d05f4ac (entry "2026-12-12: Decision scope for the subtraction-tolerance line: val without taiwei_cui_084 (Yueren's decision; recorded before any computation of the shadow-guard run; branch sobel-base)", added by c49faf1): "**Decision (Yueren):** the decision scope is **val without taiwei_cui_084**." … "**Applies from** the shadow-guard run (registered next) onward. Earlier entries keep the scope they were registered with."
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 6320–6321 (arm definitions, registered 2026-12-12, added by ad1b70e): "**Decision scope:** val without taiwei_cui_084 (c49faf1), with 084 beside every number. Choices on train, confirmed on val without 084." Line 6489 (same commit): "**Confirmation:** on val without 084. The paired difference of configuration 3 minus the choice in S at τ* is > 0 (the choice is better), with the 95% CI excluding 0."
- Earlier commits also mention "val without 084", but as a reported breakdown, not a decision scope: first in 514e9fe (2026-11-30) and 29181b5 (2026-11-30).

### 11. Pair readout: patch, validity, norm in E

**Patch:** a square of (2r + 1)² pixels centred on each end, where r is the annotated half-size (the tool's default r 4). The per-channel median is taken over the valid pixels. **Validity:** a pixel is invalid if any channel is ≤ 0 DN or ≥ 65000 DN, or if it lies outside the image. A patch is invalid if fewer than 70% of its pixels are valid, and a pair with an invalid patch is excluded. **Norm in E: the RMS over the three channels, √((Δ_R² + Δ_G² + Δ_B²)/3).** This is not the Euclidean length, which is √3 times larger.
- metrics/config.yaml @ 65f8c5c (2026-11-23), lines 32–36: "# Pixel validity (§2, C1, C2). A pixel is invalid if any channel <= eps_dn or >= sat_dn, or the loader masks it." `eps_dn: 0`, `sat_dn: 65000`. Lines 41–43: `shape: square              # square: (2r+1)^2 with r = the annotated half-size per end | disc: radius r`, `default_r: 4`, `min_valid_frac: 0.70`. Loader mask: `mask: null` (line 27).
- metrics/core/patches.py @ 65f8c5c (ab566ce, 2026-11-23), lines 6–7: "Pixels outside the image count as invalid. P(ℓX) = per-channel median over the valid pixels (np.median, as the old exporter). A patch is invalid if fewer than min_valid_frac of its pixels are valid." Line 66: `ok=bool(n / n_total >= P["min_valid_frac"])`. metrics/core/io.py @ 65f8c5c (8e64778, 2026-11-23), line 35: `ok = np.all(I > v["eps_dn"], axis=-1) & np.all(I < v["sat_dn"], axis=-1)`.
- Norm: metrics/core/profiles.py @ 65f8c5c (ab566ce), lines 21–22: `def channel_norm(v, axis=-1):` / `return np.sqrt(np.mean(np.square(v), axis=axis))`. pair_metrics.py @ 65f8c5c line 110: `nI, nR, nL = cn(dI), cn(dR), cn(dL)`.
- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 1457–1461 (Phase 7l read-only check, owner request 2026-11-29, text from 7bf0b5e, 2026-11-29): "cn is the **channel norm, the root mean square over the three channels** … It is not the Euclidean length (which is √3 times larger), not the mean absolute value, and not the maximum. As a formula, with Δ_c = med_B(log R_c) − med_A(log R_c): **E = √((Δ_R² + Δ_G² + Δ_B²) / 3)**."
- Profile band (for H): 3 px wide band (half-width 1), 1 px steps, Gaussian σ_t 1.5 px (3 px if textured). Source: config.yaml lines 78–81 and METRICS.md @ d05f4ac lines 1463–1466.

### 12. τ*: the 90% rule (2026-11-29)

**τ* = the smallest τ on {0.10, 0.15, …, 0.50} at which ≥ 90% of the trivial row's (log R = log I) random no-edge pairs (s_random) pass under the grader's full rule. Result: τ* = 0.30.**
- edge_pipeline/docs/METRICS.md @ d05f4ac, line 1436 (section "Phase 7l: data-based threshold, … (owner-approved 2026-11-29; registered before computing)", d977bb1, 2026-11-29 18:59): "**τ* = the smallest grid τ with pass share ≥ 0.90.** Also τ85 (≥ 0.85) and τ95 (≥ 0.95)."
- illumination_edge/DECISIONS.md @ d05f4ac, lines 7286–7287 (entry "2026-11-29: Phase 7l scope (owner-approved; recorded before computing)", d977bb1): "τ* from the trivial row's random no-edge pairs alone: the smallest τ on {0.10, 0.15, …, 0.50} at which ≥ 90% pass under the grader's full rule".
- Result, DECISIONS.md @ d05f4ac line 7320 (entry "2026-11-29: Phase 7l Part A: τ* = 0.30, fixed from the noise floor alone", 2c26705, 2026-11-29 19:00): "**τ85 = 0.25, τ* = 0.30 (the 90% rule), τ95 = 0.40.**"

### 13. Eligibility at τ*

**Excluded at τ:** low_snr, invalid, unsure, low_contrast, the non-headline kinds (b, s_targeted, d_L, d_unscored), and used_in_loss pairs. Why each one, per the code:
- low_snr: the patch-median noise SE exceeds τ/3.
- invalid: a patch is below 70% valid pixels.
- unsure: the annotator marked the pair unsure.
- low_contrast: an i or m pair with ‖ΔℓI‖ ≤ τ has "no split information".

low_snr and low_contrast depend on τ, so the eligible set changes with τ.

- edge_pipeline/docs/METRICS.md @ d05f4ac, lines 6546–6547 (section "Addendum: Split's definition, … (owner, 2026-12-12; registered before any Stage 1 result is read)", 8bb7cd7, 2026-12-12): "**Eligible:** no exclusion at τ. The exclusions are low_snr, invalid, unsure and low_contrast, plus the non-headline kinds (b, s_targeted, d_L, d_unscored). used_in_loss pairs are left out."
- metrics/core/pair_metrics.py @ 65f8c5c (6464608, 2026-11-23), line 16: "low_contrast (i, m): ||ΔℓI|| <= tau at the judged tau; excluded from Split (no split information)." Line 162: `low_snr = not (rec["se_noise"] <= tau / T["snr_divisor"])   # NaN (no noise model / empty patch) -> True`. Line 167: `low_contrast=bool(k in ("i", "m") and rec["nI"] <= tau),               # Checkpoint 2: no split info`. Lines 191–201: `ex.append("low_snr")`, `ex.append("invalid")`, `if rec["confidence"] == "unsure": ex.append("unsure")`, `ex.append("low_contrast")`, `if k not in HEADLINE: ex.append({"b": "b_pair", "s_targeted": "targeted_s", "d_L": "d_same_illumination", "d_unscored": "d_labels_unscored"}[k])`. Line 202: `out["exclusions"] = ex`.
- metrics/config.yaml @ 65f8c5c: line 51: `snr_divisor: 3             # low-SNR if RMS_c sqrt(SE_A^2 + SE_B^2) on ℓI > tau / snr_divisor`.
- Why the noise rule exists: metrics/SPEC_v1.md @ 65f8c5c §2: "**Noise guard.** A pair is low-SNR if the RMS over channels of sqrt(SE\_A² + SE\_B²) on ℓI exceeds τ/3. Low-SNR pairs are scored, excluded from headline numbers, and counted." Why used_in_loss / train pairs are left out: SPEC §3: "Pairs that feed the planned lit-dark pair-annotation loss are `split=train` and are never scored."

### 14. Hessian loss: the per-image scale k

**k > 0 is set per image so that, on configuration 3's stored 20k optimum and with its bundle weights w, the second-derivative term equals the first-derivative term.** k is found by bisection, computed once per image, and reused for every arm.
- edge_pipeline/docs/METRICS.md @ 35c2973 (training branch; this section is not in METRICS.md @ d05f4ac), section "Pipeline study, GPU side: parity, timing, harness, loss-term variants, Stage 1 (owner, 2026-12-12; registered before any labelled computation of this stage)", item "5. Loss-term variants", text from 7a18925 (2026-12-12 18:48): "**Scaling rule:** k > 0 is set per image so that the second-derivative term's value on configuration 3's optimum equals the first-derivative term's value there. Both values are taken on the configuration-3 bundle's w, at the stored optimum iters_cfg3/cap_20000/<stem>.npz. k is solved by bisection: the value is increasing in k, from 0 at k = 0. It is computed once per image and reused for every arm. Since ρ_ε(k·v) = k·ρ_{ε/k}(v), the term is the unscaled second-derivative term multiplied by k, with its Charbonnier ε in second-difference units scaled by the same ratio (ε/k)."
- Code: training/training/pd_terms.py @ 35c2973 (9cfd99f, 2026-12-13), line 102: `"""k > 0 with second_value(L, w, op, k) = first_value(L, w), by bisection (increasing in k, 0 at k = 0)."""`. training/tools/pipeline_study.py @ 35c2973 (24d2eed, 2026-12-13), line 393 (`variant_scale`): `"""k on configuration 3's bundle w at its stored 20k optimum (METRICS item 5), computed once per image and kept."""`.
- Hessian term: pd_terms.py @ 35c2973, docstring: "hessian    γ = 0, β = 1: Σ ω_p ρ_ε(k·H_p) / Σ ω_p, H_p = (L_xx, √2·L_xy, L_yy) at interior pixels".
- On the pipeline-study branch: illumination_edge/DECISIONS.md @ d05f4ac line 16522: "the per-image scale k (pipeline_study.variant_scale) reads configuration 3's stored 20k snapshot".

### 15. Geometry: where "depth" was dropped

**Dropped at the registration of the region re-rank on the 60 train images and of the validation: b3547d2, 2026-12-13 11:22:39 −0800** (pipeline-study). This came before any new solve and before any val grade. Geometry was fixed to none because none ranked first in the geometry screen's carry (27.31 against 27.39), and because it is the simpler pipeline. Depth is "reported as tied". This was re-stated in 33b5d49 (2026-12-13 11:58:05) for the region variants, the final region choice and the validation.
- Carry before it: illumination_edge/DECISIONS.md @ d05f4ac, entry "2026-12-13: Pipeline study, geometry screen result" (heading verbatim: "Stage 3 (geometry): no geometry option improves on none; the stage rule carries d first-derivative with geometry none and with depth; …"), line 13018: "**Carried to Stage 4: d_soft_conf first-derivative × geometry none, and × depth** (regions frozen in Stage 3)."
- Drop: illumination_edge/DECISIONS.md @ d05f4ac, lines 13146–13147 (entry "2026-12-13: Pipeline study, region re-rank on the 60 train images and … (val confirmation): registration; … (owner; REGISTRATION, before any new solve and before any val grade is read; branch pipeline-study)", added by b3547d2): "**Geometry none.** It ranks first in the carry on the 12 (27.31 against depth 27.39) and is the simpler pipeline. Depth is reported as tied." Line 13169: "**The final pipeline** (d first derivative, geometry none, the region re-rank's winner) on the 20 val images."
- Re-stated: DECISIONS.md @ d05f4ac lines 13196–13197 (entry "2026-12-13: Pipeline study, region variants (B), the final region choice on 60 (C), … held (D): registration", added by 33b5d49): "**Fixed for B–D:** d first derivative, geometry none (first on the 12: 27.31 against depth 27.39; the simpler pipeline). Depth is reported as tied."
- The 48 region-screen solves (both geometries × candidate regions / candidate regions + linking) still included depth (DECISIONS.md @ d05f4ac, region-screen result entry, line 13062). The drop is in the next registration.

### Methods facts: NOT FOUND

- 7. One dataset-wide image resolution for the 80 / 100 study images: NOT FOUND. Only subset sizes are recorded (1023×768 / 768×1023 for the first 10 dev images; 768×1365, 768×1020, 1023×768 in the glossy set). Nearest files checked: illumination_edge/DECISIONS.md and edge_pipeline/docs/METRICS.md @ d05f4ac; metrics/SPEC_v1.md, DESIGN.md, config.yaml @ 65f8c5c. No camera or capture source is recorded either.
- 8. The reason the dev and glossy_dev groups (37 of the 46 group-A images) are barred from test: NOT FOUND. Only the owner's ruling (2026-11-23) and the counts are committed. Nearest files checked: metrics/DESIGN.md ("Deltas from 2026-11-23"), metrics/PROGRESS.md (re-split 2), metrics/tools/assign_splits.py @ 65f8c5c; commit messages 1681a27, df28afb.
- 4. A one-line definition of "N_anchored" in METRICS.md: not stated as such. It is derived from loss.py line 123 and pd_param.py lines 60–61 (count of eligible pixels).

### Methods facts: Inconsistencies (this file)

- 5. Premise: "add-on rules applied after the 2 px subtraction". The committed sources put the add-on rules (H29, H35-SB) **before** the subtraction: they shape the released material mask m1, then illum = raw & ~(dist_to(m1) ≤ 2.0) (METRICS.md @ d05f4ac lines 4600–4602). The arm definition (METRICS.md @ d05f4ac line 6345, ad1b70e) says "Frozen raw step − material (2 px, add-on rules)", which reads as if they belong to the subtraction step. illumination_edge/material_trace.py @ d05f4ac line 37 names only H35-SB as "add-on rule". METRICS.md line 4852 says "add-on rule: in mat29 but not in m1 (released by H35-SB, or dropped after the release)". The report should say: material = H29 detector + H35-SB release, then a 2 px subtraction.
- 11. Premise: "Euclidean over the 3 channels" for E. The grader's E is the RMS over channels, which is Euclidean/√3 (profiles.py lines 21–22 @ 65f8c5c; METRICS.md @ d05f4ac lines 1457–1461). The loss's Q and Charbonnier do use the plain Euclidean norm over channels (METRICS.md line 465; loss.py line 30). The two norms differ, and the report must not use one word for both.
- 2. METRICS.md's Phase 7c objective writes η·mean(a²) (the a·n model). For the a·n + grey model used by configuration 3, the ridge is η·mean(a² + b²) (METRICS.md line 730; pd_param.py line 166). The formula P = S + λ_m·M + δ·Q + η·mean(a²) in the report is the a·n form only. Not a contradiction between sources, but the report must state which model it means.
- 10. The decision-scope commit c49faf1 registered the scope "for the subtraction-tolerance line" (sobel-base). The pipeline study adopted it in its own arm-definitions registration ad1b70e. Cite both.
- 14. The scale-k rule is registered in METRICS.md on the training branch (35c2973, from 7a18925). METRICS.md @ d05f4ac (pipeline-study) does not contain it. Cite the training-branch copy.

### Methods facts: Names introduced

- "a·n + grey model" for the illumination model whose code kind is `an_bg` (log L = a·n + b·g, g = (1, 1, 1)/√3).
