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

Round 2 (owner's follow-up to 5fcebf0) applied rulings on 084, stage names, the failing-pair review, new derivations,
inconsistencies and the presentation mismatches; the "Methods facts" section was added in a656a9f.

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
   - S_isd084_rerun.py / S_isd084_commit.py: the committed 084 script (isd084_diag.py @ b1e375d) re-run unchanged;
     owner ruling (round 2): accepted as a recomputation. Outputs committed under report/derived/isd084/ with a manifest
     (script @ hash; every input's path and SHA-256; byte-identical to the uncommitted originals). Cells are marked
     "recomputed (committed script)".
   - Round 2 added: J_newfail_bins.py, R_gloss_diff_by_arm.py, L_039_arms.py, M_cfuse_q02_train_ci.py,
     U_rule_guards_by_scope.py, B_iteration_gaps.py, B_solver_b2.py, XC_mismatch_scopes.py (outputs under report/derived/).
4. Never from slides, chat, memory or drafts (default_report.md, methods_facts.md and reports/ in the codebase worktree
   are untracked drafts and were not used).

## Readings and conventions to know before using the tables

- **Plain names** are used in all tables; internal ids appear only in the item A legend. "Soft step + confidence" is the
  arm the owner calls d; "discrete + confidence" is c; "Sobel continuous" is e. The weight-screen arm f_cand_ceiling is
  "discrete candidate + ceiling contour"; c_ceil is "+ ceiling contour" (the brief used the second phrase for both).
- **Decision scope first:** val without taiwei_cui_084 (19) is listed before val (20) everywhere.
- **"The 42" / "the 38"** mean different image sets in different sources: in pipeline-study evaluations they are the
  train members only (32 / 28 images; 6 / 6 on the 12 screening images); in the Retinex evaluation and in the pooled
  derivations they include val (42 / 38, or 41 / 38 within the pooled 79). Each table says which.
- **Stage names, not numbers** (owner ruling, round 2). Text names each stage by what it was; stage numbers survive only
  inside verbatim quotes of registered text and inside file paths (eval/stage1/ etc.). Mapping:

  | pipeline's name | evaluation folder | name used here |
  |---|---|---|
  | Stage 0 | (definitions in METRICS) | arm definitions |
  | Stage 1 | eval/stage1 | weight screen (12 train images) |
  | Stage 1 re-rank | eval/stage1_rerank60 | weight re-rank (60 train images) |
  | Stage 2 | eval/stage2_all, eval/stage2_dc | loss-term screen (12 train images) |
  | Stage 2 check on 60 | eval/losscheck60 | loss-term check (60 train images) |
  | Stage 3 | eval/stage3 | geometry screen (12 train images) |
  | Stage 4 | eval/stage4, regionvars12, linkfix12, softlink12, liftfc12, lit12 | region screen (12 train images) |
  | Stage 4 re-rank | eval/regions60_A | region re-rank (60 train images) |
  | Stage 6 | eval/stage6 | validation (val 20 / val without 084) |
  | Stage 6 diagnosis | eval/stage6_diag | validation diagnosis |

  No Stage 5 appears in any source read. The owner's "ablation 1, Stage 2 (60 images)" is the weight re-rank (60 train images).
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

- B1: configuration 3's 40k solution on train scored by pipeline_eval (no committed scoring; nearest: Part M iteration
  table in DEC@ps 2026-12-01, Split at τ* 0.368 at 20k and 40k, 3 decimals; iters_cfg3/cap_40000 exists on disk).
- U1b: the c_ceil / c_fuse / c_fcomb rows.json files are hash-recorded only by 8-hex prefixes (not MISSING; flagged).
- V: (resolved at assembly) test counts are in C1 / C2, from tag annotations-v1.1.
- U3: step4_train / step4_val rows.json are hash-recorded only by 8-hex prefixes (c0580c0); not MISSING (flagged; exact
  self-check against the full-SHA pooled_rule and step4 results).

**C–H**

- D: CIs for the pooled train + val without 084 (79) baseline rows (nearest file: report_assets/retinex/eval/all80/
  rows.json, SHA-256 06c3914be0fa…, no committed hash).
- C: no review of the annotations-v1.1 labels as a whole is recorded (nearest: DECISIONS.md @ d05f4ac / @ 4b68b92;
  only the 2026-11-09 blind m review and the 2026-11-24 precision review, both on earlier snapshots).
- E–H: val, val without 084 and pooled-79 breakdowns (never computed for the screens, re-ranks and exploratory screens;
  train only by registration until the validation step).
- H6: members and n of "the 42" / "the 38" in the region-linking screen's holds check (nearest: DECISIONS.md @ 6ed5b16,
  "Linking extension, branch A").
- G: the pre-screen's outputs (edge_pipeline/outputs/pipeline_study/geom_prescreen/) were not hash-checked; values are
  from the committed entry d1c024c.

**I, J, K, R, S, T**

- K: verdict × pair type × arm counts for the val failing-pair review, the verdict definitions, the 084 verdict counts and the status of the "open" pairs. No original per-pair verdict record exists anywhere under <Project>, committed or not (search listed in K; nearest: report_assets/review/val_pairs/, report_assets/README.md @ 4b68b92 "Val pair review"). Not reconstructed (owner ruling 3).
- R: CIs for the per-arm region-group failure rates (R.3; only configuration 3 at 40k has them, bf3f69f).
- J: the confidence factor's share of partial relaxation on val. Per-pair confidence values exist for train only (strength/results.json); the train figure (70 %, 64317e3) is given with its scope.
- I: soft step + confidence − discrete + confidence on the 12 screening images (not stored; outside rule 6).

**L–Q**

- L: ΔS vs configuration 3 for the solved soft step + confidence cue arms (α-gated ceiling contour, contour continuity,
  their level controls, local ratio test); nearest DECISIONS @ d05f4ac entries f2aabea, c1d0b24. No val solves exist for
  them (train only by design).
- N: none.
- O: none (ADE20K-only refit thresholds found, hash-verified).
- P: CIs for screen 2a: not computed anywhere (report_sam.json, hash-verified, has none; the report says "No CI is
  given"); not reported.
- Q: soft-step val / pooled results, and any result for the four step arms (not committed at d05f4ac); the 42 / the 38
  for the soft-step grid; Sobel continuous − configuration 3 on the 12 screening images (in no committed table).

**Figures, cross-check**

- Recorded SHA-256 for every figure PNG in slides/ and report/ (none committed).
- Needed figures 1 (method schematic), 2 (pair-annotation examples), 5 (train vs val forest for soft step + confidence and discrete + confidence), 6 (partial-relaxation example), 8 (fusion results), 11 (three-layer prototype). Figures 7, 10 and 12 exist only as crop sheets, raw panels or an HTML page.
- Presentation numbers with no committed source: genuine material failing 145 / 142 / 137; reflection material failing 30 / 23 / 26; 084 median angles 8.8° / 12.3° / 3.0° / 1.5° / 1.5°; red log excess +0.61 / +0.24 / −0.003; 51 of 51 line pairs failing under soft step + confidence and discrete + confidence; acharya_mrudula_039's material failure under soft step + confidence.

**Methods facts**

- 7. One dataset-wide image resolution for the 80 / 100 study images: NOT FOUND. Only subset sizes are recorded (1023×768 / 768×1023 for the first 10 dev images; 768×1365, 768×1020, 1023×768 in the glossy set). Nearest files checked: illumination_edge/DECISIONS.md and edge_pipeline/docs/METRICS.md @ d05f4ac; metrics/SPEC_v1.md, DESIGN.md, config.yaml @ 65f8c5c. No camera or capture source is recorded either.
- 8. The reason the dev and glossy_dev groups (37 of the 46 group-A images) are barred from test: NOT FOUND. Only the owner's ruling (2026-11-23) and the counts are committed. Nearest files checked: metrics/DESIGN.md ("Deltas from 2026-11-23"), metrics/PROGRESS.md (re-split 2), metrics/tools/assign_splits.py @ 65f8c5c; commit messages 1681a27, df28afb.
- 4. A one-line definition of "N_anchored" in METRICS.md: not stated as such. It is derived from loss.py line 123 and pd_param.py lines 60–61 (count of eligible pixels).

## Inconsistencies (all items)

**A, B, U, V**

- None between sources for the same number. The 459d005 DECISIONS table and the hash-verified tables.md /
  results.json agree. G: CPU read "0.0375" (5d29938) vs GPU "0.0374725623221707" (8b8bf15) agree at the stated
  precision.
- Step size (confirmed, B2): Phase 7c's literal σ = s/√10 (‖K‖² ≤ 10, a·n) differs from what every study solve
  used (a·n + grey, ‖K‖² = 10·b2 ∈ [19.808156490325928, 20.0]); Phase 7e registers the a·n + grey step sizes by reference to
  pd_param.ParamProblem, which the code follows. Reported, not changed.
- Configuration 3 at 20k vs G (B1): the registered comparisons use configuration 3's 20k solves, 6 of 60 train and 6
  of 20 val above G; the stability rule (continue above G to 40k) was applied to the arms, not to configuration 3.
  The report-assets 40k continuation on val moves soft step + confidence − configuration 3 by −0.08880994671403641 (val) /
  −0.10729613733905552 (val without 084) (derived from continuation.json @ 4b68b92; stored: +1.01 → +0.92, +1.43 → +1.32). Both kept.
- Region candidate per-split blocked-by lists: pooled_rule.py stores weights-kind lists per split; U1b gives
  regions-kind lists (U1b note).
- Naming clash in the brief's plain names: "+ ceiling contour" is listed for c_ceil, but the owner's item A list
  ("the discrete candidate, + confidence, soft step + confidence, Sobel continuous, + ceiling contour") uses it for the
  weight-screen arm f_cand_ceiling. This file uses "discrete candidate + ceiling contour" for f_cand_ceiling and
  "+ ceiling contour" for c_ceil.

**C–H**

- None between a committed entry and a hash-verified table. Explained differences, not conflicts:
  - first-derivative Δlong-range on 60: −1.76 [−4.00, +0.49] in the weight re-rank entry (febbf31) vs −1.91 in the
    loss-term check entry (6c0b387); the latter scores amir_adnan_096 at 40,000 iterations, the former at 20,000 (both
    above G: 0.0525 / 0.0834); difference −0.15 [−0.54, +0.00]; S unchanged (item B1).
  - "the 42" / "the 38" mean train-only members (32 / 28, or 6 / 6) in every pipeline-study eval but all train + val
    images (42 / 38) in the Retinex eval.
  - The pre-screen entry counts all d pairs on train (723); long-range d_R on train is 683 (C2) — different kinds, same
    labels.
  - Retinex results entry rounds to 1 decimal (e.g. Δ split +15.7 [+9.8, +22.8]); tables.md stores +15.66 [9.76, 22.81].

**I, J, K, R, S, T**

- J: validation diagnosis verdict "level, not suppression" (d807f41) vs the strength checks: partial relaxation is 70 % from the confidence factor (64317e3). The later entry records this as a correction of wording; no number conflicts.
- R (not a conflict, two legitimate solves, both kept): the reflection session uses configuration 3 e2e solves (cap 40,000 iterations); the pipeline study uses the 20,000-iteration solves. Glossy cross-group long-range failures 98 / 172 vs 97 / 172; Δsplit glossy − non-glossy on val without 084 −11.253511826700901 vs −10.273353096542166 (0.980158730158735 points); train + val Δlong-range +15.425967507594766 vs +14.98348963148857 (0.442477876106196 points).
- S: the isd084 README says "the other 19 val images" but lists 18 per-image medians (baskar_akilan_056 has no shadow pairs).
- Brief vs data (I): the brief names eval/stage2_dc / stage2_all (loss-term screen (12 train images)) as the train source, but those hold the 12 screening images only. The 60-image train rows are from eval/stage1_rerank60 (weight re-rank (60 train images)) and eval/losscheck60 (loss-term check (60 train images)) for the pooled rule.

**L–Q**

- Cue fusion q02 − configuration 3, train 60, ΔS CI lower bound: DECISIONS @ d05f4ac (471aaf2 entry) prints −5.01;
  eval/cfuse/tables.md and results.json (hash-verified) give −5.06 (−5.061399827647718), and the recomputation with
  the registered bootstrap (M_cfuse_q02_train_ci.py, B 2000, seed 0) reproduces −5.06. The tables use −5.06.
- DECISIONS @ d05f4ac, entry 20158c6, gives eval/cceil_val/tables.md's prefix as "18572363…"; the file's SHA-256 starts
  1857236a (rows and results prefixes match). tables.md is not used here.
- cue_summary_for_report.md @ 872c20d lists cue fusion + ADE20K (3b97413) as "the only other measurement made relative
  to c_fuse" and DINOv2 as the off-the-shelf C screen; both superseded later on branch training (DINOv3 0aa507a,
  combined refit bf6cca1). Not a numeric conflict; the summary is out of date for N and O and is not cited there.
- Round 5 entry @ 872c20d says the groove fix had "one more c-relaxed m" on 039 than the ceiling contour; round 5
  results.json gives m_c_relaxed 31 for both. Not used in a table (the lost-shadow counts 1 and 3 agree with the
  entry's "2 more lost i").

**Figures, cross-check**

1. Soft step + Hessian shadow failure: the presentation says 7.6 %. Stored 0.07692307692307693 (38 / 494, 7.69 %): stage2_all/results.json (hash ✓), README caption 7.7 % (M1).
2. I1 figure: Sobel continuous plotted at p 2.77 (pair-run fit). Committed primary p 2.938 (bundle weight), report-assets DECISIONS 7c4eb85. Footnoted on the figure.
3. Cue fusion q02 − configuration 3, train lower bound: printed −5.01 in 471aaf2. The report-assets README (12177cd) records that the stored value is −5.06 ("the known 471aaf2 lower bound"). The stored file was not re-read here.
4. Diagnosis scope: "32 of 42" is val without 084 and means relaxed ≥ 0.5; partly relaxed ([0.5, 0.9)) is 27 of 42 (derived) (M2). The median 0.730 is over the 36 relaxed pairs of all val (with 084); the committed verdict attaches "about 0.73" to the 32, whose median is 0.7388995289802551 (derived) (M3). The 70 % confidence share is a train figure (M4).
5. "d" in the gloss numbers is the long-range pair type (d_R) under configuration 3 (cap 40,000 optimum), not the soft step arm. The 57 % vs 0 % holds on the 17 glossy images only; non-glossy is 46.5 % vs 1.6 % (M5).
6. "S" in the three-layer claim is the synthetic specular layer's sum in a failed CPU test (option A, 92.2 %), not the summary score; the prototype's result is 23 pass, 4 fail, neither option passes, no GPU run (M6).
7. "Lift-only +3.7 to +9.6" matches the soft-link lift-only arms against their own base. Against frozen they are +0.67 to +6.64; the hard-link lift-only variants are +2.04 to +4.95 against frozen (M7).
8. Texture continuity: the presentation gives AUC 0.60. Committed is the range 0.56–0.60; 0.604 is the best of six settings (M8).
9. The validation diagnosis entry (d807f41) itself pairs the 36-pair median (val 20) with the 32 pairs of the decision scope in its verdict, and uses "27 of 42" for a different count (newly failing pairs carried by four images). Both are committed wording; reported, not corrected.

**Methods facts**

- 5. Premise: "add-on rules applied after the 2 px subtraction". The committed sources put the add-on rules (H29, H35-SB) **before** the subtraction: they shape the released material mask m1, then illum = raw & ~(dist_to(m1) ≤ 2.0) (METRICS.md @ d05f4ac lines 4600–4602). The arm definition (METRICS.md @ d05f4ac line 6345, ad1b70e) says "Frozen raw step − material (2 px, add-on rules)", which reads as if they belong to the subtraction step. illumination_edge/material_trace.py @ d05f4ac line 37 names only H35-SB as "add-on rule". METRICS.md line 4852 says "add-on rule: in mat29 but not in m1 (released by H35-SB, or dropped after the release)". The report should say: material = H29 detector + H35-SB release, then a 2 px subtraction.
- 11. Premise: "Euclidean over the 3 channels" for E. The grader's E is the RMS over channels, which is Euclidean/√3 (profiles.py lines 21–22 @ 65f8c5c; METRICS.md @ d05f4ac lines 1457–1461). The loss's Q and Charbonnier do use the plain Euclidean norm over channels (METRICS.md line 465; loss.py line 30). The two norms differ, and the report must not use one word for both.
- 2. METRICS.md's Phase 7c objective writes η·mean(a²) (the a·n model). For the a·n + grey model used by configuration 3, the ridge is η·mean(a² + b²) (METRICS.md line 730; pd_param.py line 166). The formula P = S + λ_m·M + δ·Q + η·mean(a²) in the report is the a·n form only. Not a contradiction between sources, but the report must state which model it means.
- 10. The decision-scope commit c49faf1 registered the scope "for the subtraction-tolerance line" (sobel-base). The pipeline study adopted it in its own arm-definitions registration ad1b70e. Cite both.
- 14. The scale-k rule is registered in METRICS.md on the training branch (35c2973, from 7a18925). METRICS.md @ d05f4ac (pipeline-study) does not contain it. Cite the training-branch copy.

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
- "newly passing": an eligible shadow pair that fails under configuration 3 and passes under soft step + confidence (J.0).
- "recomputed (committed script)": a value from the byte-identical re-run of isd084_diag.py @ b1e375d committed under report/derived/isd084/ (item S).
- "validation diagnosis": the eval/stage6_diag analysis (BRIEF2 stage-name mapping).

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
- "soft step + confidence, mixed loss" (d_soft_conf.g_none.r_frozen.l_mix, "d + mix"); "soft step + confidence,
  candidate regions" (d_soft_conf.g_none.r_cand, the region candidate).

**Figures, cross-check**

- "soft step" / "discrete" in the cross-check claim column: short for soft step + confidence / discrete + confidence (the claim wording only).
- "line" (084): the upper rail line pair group; "blue wall": lower rail band + wall cast shadow (as in the isd084 README).
- "synthetic specular layer": S of the three-layer model I = R·L + S.
- "weight screen (12 train images)", "weight re-rank (60 train images)", "loss-term screen (12 train images)", "geometry screen (12 train images)", "validation", "validation diagnosis": stage names per BRIEF2 (file paths such as eval/stage1/ keep their names). "Loss-term screen addendum" = the addendum entry 679c629 (Sobel continuous added to the loss-term screen).
- D2 figure: "detector step 'below threshold / without coarse support'" and "step 'material more than 2 px from the relaxing step'" replace the README's two numbered steps of the material trace (not study stages).
- "option A / option B" (three-layer): round-1 options as registered in ae757cb (A: masked pixels out of round 1's material term; B: × 10 smoothness on unrelaxed links in M).
- Mismatch details are labelled M1–M8.

**Methods facts**

- "a·n + grey model" for the illumination model whose code kind is `an_bg` (log L = a·n + b·g, g = (1, 1, 1)/√3).

## A. Arm legend
Internal id -> plain name -> one-line definition -> where defined. Internal ids appear only in this legend.

**On ".cap40k":** a bundle id with the suffix `.cap40k` (e.g. runs/<bundle id>.cap40k, arms/<arm>.cap40k) is the same
arm's solve continued from 20,000 to 40,000 iterations when the 20k solve stopped above G. It is a continuation, not a
separate arm (DEC@ps, e.g. e_conf/e_cand entry: "A solve stopping above G = 0.03747 is continued to 40,000 into
runs/<bundle id>.cap40k, keeping the 20k solution."). Scored "with the 40k solution where one exists, as every arm"
(DEC@ps, 281aa4d entry).

**Bundle-id grammar:** `<weight arm>.g_<geometry>.r_<regions>[.l_<loss term>]` (MET-arms §6;
MET@tr "Pipeline study, GPU side" §4 amendment 2: "Variants other than first get `<bundle id>.l_<variant>`").

### A1. Smoothness-weight arms (weight screen (12 train images) and weight re-rank (60 train images); all with configuration 3's shaping w = clip(0.05 + 0.95·(1 − clip(R,0,1)), 0.05, 1))

| internal id | plain name | definition (one line) | where defined |
|---|---|---|---|
| a_cfg3 (bundle a_cfg3.g_none.r_frozen; reference solves a_cfg3.snapshot20k on train, cfg3.batch20k on val) | configuration 3 | The default: frozen raw step − material (2 px, add-on rules) and the frozen band; R = policy.evaluate's R_i on the canonical configuration-3 bundle | MET-arms §1–§2; registered at ad1b70e (pipeline-study, 2026-12-12 19:08). Reference solves: DEC@ps 7c7e506 (snapshot20k), 196a811 table (batch20k) |
| b_disc_cand | discrete candidate | R = illum_relaxation_edt(F_cand, 2, 1), F_cand = thin_veto veto_w8_stageA illum (tolerance 4 px, normaliser cap at image median, stage-A dark-thin-band veto w 8) | MET-arms §2; ad1b70e, 2026-12-12 |
| c_disc_conf | discrete + confidence | R = k(dist_to(raw step)) × (1 − c_spread); c_spread = confidence_sub map (cap + veto, D0 4, s 1, coarse, σd 3) | MET-arms §2; ad1b70e, 2026-12-12 |
| d_soft_conf | soft step + confidence | R = s_soft(w 0.10) × (1 − c_spread) (cap + veto, D0 3, s 1, coarse, σd 3) | MET-arms §2; ad1b70e, 2026-12-12 |
| e_sobel_cont | Sobel continuous | R = m · cos⁴⁶⁰θ · (1 − exp(−d²/18)), Sobel k 9, magnitude gate σ 0.10, candidate m1 as soft mask σd 3; no cap before shaping | MET-arms §2; ad1b70e, 2026-12-12 |
| f_cand_ceiling (bundle id ceiling_contour_weight) | discrete candidate + ceiling contour | m1' = candidate m1 ∪ voted ceiling mask C (C_w40_g0_v0.3_L10); illum = raw & ~(dist_to(m1') ≤ 4); R = frozen band (r0 2, σ 1) on illum | MET@ps "Addendum: a sixth weight arm, f_cand_ceiling"; DEC@ps entry 6ade659 (2026-12-12 19:51), added after the weight screen's registration (correction entry: the weight-screen solving had begun, no result evaluated) |

### A2. Loss-term variants (loss-term screen onward; act on log L = a·n + b·g jointly over channels)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| (none; "first") | first-derivative loss | Configuration 3's term: Charbonnier ρ_ε (ε 1e-3) on 4-neighbour link differences of log L, link weight min(w_p, w_q), normalised by Σw | MET@tr "Pipeline study, GPU side" §1, §5; registered 7a18925 (training, 2026-12-12 18:48) |
| l_hessian | Hessian loss | Site value Σ_ch (L_xx² + 2·L_xy² + L_yy²) at interior pixels; site weight = min w over the 6-pixel stencil; Σ ω_p ρ_ε(k·D²_p log L) / Σ ω_p, k per image | MET@tr §5; 7a18925, 2026-12-12 |
| l_laplacian | Laplacian loss | L_xx + L_yy (5-point) joint over channels, same weighting and k; "reported but never carried" | MET@tr §5; carry exclusion DEC@ps 517cd6f (2026-12-12 23:18) |
| l_mix | mixed loss | γ·first + β·hessian, (γ, β) = (0.5, 0.5), hessian part with the same k; solved to gap ≤ G then continued to 2× (cap 200,000) | MET@tr §5; solver DEC@tr amendment 6, 2681644 (training, 2026-12-12 23:18) |

"d + mix" = soft step + confidence with the mixed loss (bundle d_soft_conf.g_none.r_frozen.l_mix).

### A3. Geometry variants (geometry screen; combined with the smoothness weight by min)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| g_none | no geometry | geometry weight 1 everywhere (configuration 3's setting) | MET-arms §4; ad1b70e, 2026-12-12 |
| g_depth | depth | upsample(depth_w_net) | same |
| g_depthfold | depth + folds | upsample(min(depth_w_net, fold_w_net)) | same |
| g_full | full geometry | stored full-resolution geom_v1_1 combined w (min of depth, fold, Laplacian; w_min 0.05) | same |

### A4. Region and linking variants (region screen onward; on soft step + confidence, first-derivative loss, no geometry unless stated)

| internal id | plain name | definition | where defined |
|---|---|---|---|
| r_frozen | frozen regions | configuration 3's group_ids and region slot unchanged | MET-arms §5; ad1b70e |
| r_cand (bundle d_soft_conf.g_none.r_cand = "the region candidate") | candidate regions | α rule plus depth bounds: region_sweep/phi1.5 if α_map < 4.7°, else phi3.43 (combined_region, branch A) | MET-arms §5; ad1b70e |
| r_candlink | candidate regions + linking | candidate regions + tier-2 linking winner (branch A: δχ 0.06, δt none, average, A_min 200) | MET-arms §5; ad1b70e |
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
- edge_pipeline/docs/METRICS.md @ d05f4ac, 2026-12-14 (MET-arms §1–§6 and addenda; contour rounds 2, 3, 4, 9 hand-offs)
- edge_pipeline/docs/METRICS.md @ 35c2973, 2026-12-12 ("Pipeline study, GPU side" §1, §4, §5)
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries ad1b70e, 6ade659, 33b5d49, 8526258, b921992, 4fe9431, 281aa4d, 4744a0e, 902d667, 23ca857, 95fef91, d33241c, 74239df, bf091e9, 00a702c, 888b9a8, 9a6d23a, c85e707, ee71882)
- illumination_edge/DECISIONS.md @ 35c2973 (amendment 6, 2681644, loss-term screen solver)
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
| τ* in the study | "Reported at τ* = 0.30 (the noise-floor threshold, DECISIONS 2026-11-29) and at τ 0.10." | MET-arms §8; ad1b70e (2026-12-12) |
| w floor | "T_illum = policy.transfer(R, γ 1, w_min 0.05) = 1 − 0.95·R on R clipped to [0, 1], that is 0.05 + 0.95·(1 − R)" … "**w = clip(min(T_illum, T_geom), 0.05, 1).**" … "the floor 0.05 is both w_min and the clip." | MET-arms §1; ad1b70e |
| link-weight rule | "The smoothness term is the Charbonnier ρ_ε on the 4-neighbour link differences of log L, jointly over the three channels, ε 1e-3, link weight w_ℓ = min(w_p, w_q), normalised by Σ w_ℓ; w = clip(1 − 0.95·R_i, 0.05, 1) (floor 0.05), geometry_term false." | MET@tr "Pipeline study, GPU side" §1; 7a18925 (training, 2026-12-12). Code: training/training/loss.py @ d05f4ac (last change fc183c0, 2026-11-28) line 6: "4-neighbour differences (links inside the image only); each link weighted by min(w_p, w_q); S = Σ w_link ρ / Σ w_link," |
| material-term form | "**Amended loss (rulings 2–3)**, in the original units: P(a, c) = S(a) + λ_m·M(a, c) + δ·Q(a) + η·mean(a²). M(a, c) = Σ_r Σ_{p eligible in r} Σ_ch ρ_q(ℓI − a·n − c_r)_p,ch / N_anchored, with ρ_q the exact pinball." Model: "rerun with a·n + grey (training/pd_param.ParamProblem kind an_bg; pd_fast.solve) … Predictions ℓI − (a·n + b·g), g = (1, 1, 1)/√3." As run: "Material term λ_m 1, q 0.95 pinball against per-region levels on the S2 group ids; δ 1e-4, η 1e-6." | MET@ps "Phase 7c" (registered 2026-11-27) and "Phase 7l" Part C; MET@tr GPU side §1 |
| anchor quantile | "q 0.95" (as above). Phase 7b definition of the order statistic: "a_r,c is the stop-gradient inverted-CDF q-quantile over region r's eligible pixels: the ⌈q·N⌉-th smallest value (1-based; index ⌈q·N⌉ − 1, floored at 0)" | MET@ps Phase 7b / 7c; code training/tools/phase7l_runs.py @ d05f4ac (b4ba081, 2026-11-29) line 27: `Q, S, DELTA, ETA, CAP = 0.95, 0.25, 1e-4, 1e-6, 40000` |
| anchor update schedule | "**Solver** (`training/training/pd_solver.py`): Condat–Vũ on N_anchored·P, jointly over (a, c̃)." … "Warm start: a = 0; c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; y = 0." The study's solve: "s 0.25, gap tolerance 1e-3 (pd_solver.TOL), cap 40,000, no block alternation (Phase 7e variant (i))." So the levels c are primal variables updated every iteration; no separate offset step. | MET@ps Phase 7c; Phase 7l Part C. Code: training/tools/e2e_solve.py @ d05f4ac (e77396e, 2026-12-01) line 56: `r = PF.solve("an_bg", Pf, Pg, Pp, li["regions"], s=S, tol=PD.TOL, cap=cap, alt_every=None, snap=None)` (alt_every=None = no alternation) |
| λ_m | "It solves as tools/phase7l_runs.py does: an_bg, λ_m 1, q 0.95, δ 1e-4, η 1e-6, s 0.25, pd_solver.TOL 1e-3, cap 40,000, no alternation." How chosen: "Chosen: illum_only λ_m 1 (train Split at τ* 0.397)." | MET@ps "Phase 7m, Part M" item 1.8; DEC@ps Phase 7l results (72707e9, 2026-11-30). Code e2e_solve.py line 32: `LAM = 1.0` |
| Charbonnier ε | "ε 1e-3" (link-weight row above); "S is the unchanged smoothness (bundle w, min-of-pair links, Charbonnier ε 1e-3, normalised by Σw)." | MET@tr §1; MET@ps Phase 7f. Code training/training/loss.py line 25: `EPS = 1e-3` |
| neighbourhood | "4-neighbour link differences of log L" (smoothness links; see the link-weight row) | MET@tr §1. Code loss.py lines 40–41: `wx = torch.minimum(w[..., :, 1:], w[..., :, :-1])`, `wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])` |
| solver: Condat–Vũ step sizes | "Iteration: x⁺ = x − τ(∇f(x) + Kᵀy); y⁺ = prox_{σh*}(y + σK(2x⁺ − x)); with 1/τ − σ‖K‖² ≥ L_f/2, ‖K‖² ≤ 10. Step settings: σ = s/√10, τ = 0.99 / (L_f/2 + 10σ), for s ∈ {1, 0.25} (setting 1, setting 2)." Study: "s 0.25". | MET@ps Phase 7c (2026-11-27). Code training/training/pd_fast.py @ d05f4ac (06e0dfc, 2026-11-28) lines 214–215: `sigma = s / math.sqrt(Pf.normK2)`, `tau = 0.99 / (Pf.L_f / 2 + Pf.normK2 * sigma)`; pd_param.py line 81: `self.normK2 = max(NORM_K2, 8 * b2 + 2 * b2 + (b2 if self.mu else 0.0))`, NORM_K2 = 10.0 (pd_solver.py line 34). For a·n + grey (every study solve) the step sizes are registered by reference: MET@ps "Phase 7e" (9d400b3, 2026-11-28): "for a·n + grey, the same iteration generalised to two coefficients per pixel (basis [n, g]), with the step sizes, gap certificate and checks of pd_param.ParamProblem". In practice ‖K‖² ≈ 20, not 10: see B2 |
| solver: initialisation | "Warm start: a = 0; c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; y = 0." Loss-term screen: "the baseline solver with a cold start, exactly as in Stage 1. That means pd_terms.solve_conv mode "bound": the registered ‖K‖² bound, s 0.25, x = 0 and warm_c, duals 0." | MET@ps Phase 7c; DEC@tr amendment 6 (2681644, 2026-12-12 23:18). Code pd_fast.py: `x = torch.zeros(...)`, `ct = Pg.warm_c()`, duals zeros |
| solver: iteration cap | "**1. Frozen cap: 20,000.** … 20,000 is the smallest candidate whose median relative duality gap is under 1% (0.0071; it is 0.067 at 10,000)" … "(phase7l_runs; the gap stop 1e-3, checked every 1,000)". Continuation: "**Stability rule:** any first-derivative val solve that stops above G (0.03747) is continued to 40,000, keeping the 20k solution." Second-derivative terms: "until gap ≤ G … The same run then continues to 2·it_G, capped at 200,000." | MET@ps "Part M rulings" (2026-12-01); DEC@ps validation hand-off dc1959b (2026-12-13 13:35); DEC@tr 2681644. Code e2e_solve.py line 33: `FROZEN_CAP = 20000`; pd_solver.py line 38: `TOL = 1e-3` |
| convergence bar G | "**G = 0.0374725623221707**, from configuration 3 on baskar_akilan_051 (20,000 iterations)." How set: "**G:** the largest relative gap at stop among the 72 Stage 1 screen12 solves." … "**Flagged:** G is set by one image." CPU-side: "**G** = the largest gap at stop among the 72 Stage 1 solves (6 arms × screen12), as the GPU session registers it. My own read of the 72 solve records gives max gap_rel 0.0375 (a_cfg3 on baskar_akilan_051; 2 of 72 converged)." | DEC@tr amendment 5, 8b8bf15 (training, 2026-12-12 22:30); DEC@ps 5d29938 (2026-12-12 22:29). Registered after the weight-screen solves (it is read from their gaps), before any Stage 2 solve |
| 2× check and tolerance | "**Rank on the 2× solutions,** and only term × weight combinations whose S moves by ≤ 0.5 points between the two solutions. That is \|S(2×) − S(at G)\| over the 12 screening images, S = 100 × Split at τ*." On 60: "mix: \|S(2×) − S(G)\| over the 60 ≤ 0.5; d first-derivative: \|S(with the 40k solution on the continued image) − S(20k)\| over the 60 ≤ 0.5." | DEC@ps 517cd6f (2026-12-12 23:18); MET@ps addendum "… loss-term re-rank on 60", 5b42734 (2026-12-13 08:32) |
| bootstrap | "**Uncertainty:** 95% image-bootstrap CIs (2000 resamples, numpy default_rng(0); ratios of per-image sums). Paired differences use the same resampled images for both arms and require identical eligible pairs." | MET-arms §8; ad1b70e. Code training/tools/pipeline_eval.py @ d05f4ac (6bfc8d8, 2026-12-15): `B, SEED = 2000, 0`; `idx = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))`; CI `np.percentile(x, [2.5, 97.5])` (percentile CI; method is code only, not in METRICS/DECISIONS) |
| guard rule | "**Tolerance rule (one rule for every guarded metric):** A guarded metric may worsen against its reference by up to 0.5 points. The arm is **blocked** only if the lower bound of the paired 95% CI of the worsening (arm − reference; higher is worse for every guarded metric) exceeds 0.5 points." … "**Confirmed by the owner (ruling, 2026-12-12, after the Stage 1 re-rank), for the rest of the study:** points = 100 × log units, the same scale as S. 0.5 points on a continuous error = 0.005 log units." Guarded set: "The continuous errors: mean E of i (‖ΔℓR‖), m (‖ΔℓL‖), s_random and d_R, and the mean leaked fraction E / ‖ΔℓI‖ of i and m, all at τ 0.10 eligibility." Weight, loss-term and geometry screens: "guarded against configuration 3 under the tolerance rule: leak error and the continuous errors". Region screen: "**a region arm qualifies** if its long-range error improves against the Stage 4 reference (paired CI entirely below 0) and it passes the tolerance rule on split error (and on the continuous errors)" | MET@ps addenda 8bb7cd7 (2026-12-12 20:06) and 7ba22fc (20:15); ruling DEC@ps (2026-12-12). Code pipeline_eval.py: `GUARD = ("meanE_i", "meanE_m", "meanE_s_random", "meanE_d_R", "leakfrac_i", "leakfrac_m")`, `MARGIN, MARGINS_INFO = 0.5, (0.25, 1.0)` |
| pooled selection rule | "**Eligible:** among arms with complete solves on the 79, the one with the lowest pooled S that passes the guards and the tolerance rule against configuration 3 on the pooled data. **If none beats configuration 3 by point estimate:** the final candidate is c, as the least-risk arm, for information." … "**Scoring:** pooled as pipeline_eval: failures summed over the 79 images / eligible pairs. S = 100 × (ER_i + ER_m) / 2. CI: paired image bootstrap over the 79 (2000, rng 0). Each arm's stage kind sets its guards and tolerance rule: the weights kind for weight and loss arms; the regions kind for the region candidate, where long-range must improve because regions differ, as registered." Restated unchanged at the deviation: "**The rule:** the lowest pooled S over the 79 (60 train + 19 val without taiwei_cui_084), among arms passing every guard and the tolerance rule (margin 0.5) against configuration 3. Weights kind; the regions kind for the region candidate, which must also improve long-range. Fallback c." | DEC@ps 196a811 (2026-12-13 16:23); amended for timing / arm list e3ff0f4, e1748bd (2026-12-14 17:09/17:11), bf091e9, 11b2899 (21:43/21:46); restated 9a6d23a (2026-12-15 08:20) |
| test protocol | "**Images:** the 20 test images of split100.json, no exclusions. **Arms:** configuration 3, the final candidate, d, c, d + mix and the region candidate. Each is solved under Stage 6's solver settings: Stage 1 solver, 20k cap, continued to 40k above G, d + mix as its .l_mix run. **Primary:** final candidate against configuration 3. Confirmed if ΔS < 0 with the paired 95% CI excluding 0. **Secondary, Holm-corrected (family-wise 0.05; four hypotheses):** d against c (S); d + mix against d (S); region candidate against frozen regions (that is, d): long-range error, and S. Each p is two-sided from the paired image bootstrap (2000, rng 0): 2 × min(share ≤ 0, share ≥ 0), floored at 1/2000. **Guards:** as in the stages (pipeline_eval stage kinds, tolerance rule against configuration 3). **Power note (owner):** 20 images give CIs of about ±2 points." Deviation restatement: "**The test protocol (196a811 as amended):** one look; the 20 test images, no exclusions. Primary: final candidate against configuration 3, confirmed if ΔS < 0 with the CI excluding 0. Secondary under Holm: d against c (S); d + mix against d (S); region candidate against d (long-range error, and S)." | DEC@ps 196a811 (2026-12-13 16:23); hold superseded 11b2899 (2026-12-14 21:46); restated 9a6d23a (2026-12-15 08:20). Script training/tools/test_look.py @ d05f4ac (81660a2, 2026-12-14): "H1 d − c (S); H2 d + mix − d (S); H3 region candidate − d, long-range error; H4 region candidate − d (S)" |

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (τ* entry; 5d29938; 517cd6f; dc1959b; 196a811; e3ff0f4/e1748bd; 11b2899; 9a6d23a; Phase 7l results)
- illumination_edge/DECISIONS.md @ 35c2973, 2026-12-14 (amendment 5, 8b8bf15; amendment 6, 2681644)
- edge_pipeline/docs/METRICS.md @ d05f4ac, 2026-12-14 (Phase 7b, 7c, 7l Part C, Part M, Part M rulings, MET-arms §1/§8, addenda 8bb7cd7, 7ba22fc, 5b42734)
- edge_pipeline/docs/METRICS.md @ 35c2973, 2026-12-12 ("Pipeline study, GPU side" §1, §5)
- training/tools/e2e_solve.py, phase7l_runs.py, pipeline_eval.py, test_look.py; training/training/pd_fast.py, pd_param.py, pd_solver.py, loss.py @ d05f4ac (dates in the table)
Notes:
- Code only, not in METRICS/DECISIONS: the percentile CI method (np.percentile 2.5/97.5). The ‖K‖² bound for a·n +
  grey is in METRICS only by reference to pd_param.ParamProblem (Phase 7e); its value is in B2 (resolved: b2 ≈ 2, so
  ‖K‖² = 10·b2 ≈ 20 in every study solve, not Phase 7c's 10).
- Superseded registered values, quoted so they are not mistaken for the study's: Phase 7c's stop "G / P ≤ 1e-4
  (tentative), or at 20,000 iterations (tentative)" became the gap tolerance 1e-3 and cap 40,000 (Phase 7d/7l). Part M
  ruling 1 then set the cap to 20,000.
- The hand-off from the weight screen to the loss-term screen first used a gap ≤ 1e-3 bar (7c7e506). 5d29938 / 8b8bf15 replaced it with G because "the
  first-derivative term never reached the 1e-3 bar".

### B1. Convergence against G: configuration 3 and amir_adnan_096 (owner ruling 5b)
Relative duality gap (pd_solver gap()["rel"], checked every 1,000 iterations) at 20,000 and 40,000 iterations against
G = 0.0374725623221707. Rule applied: each number uses the solve its registered comparison used; where that solve does
not meet G, or two analyses used different solves, both are given with the size of the difference.

| solve | scope | n | gap at 20,000: median / max / n above G | gap at 40,000: median / max / n above G | solve used by the registered comparisons | source |
|---|---|---|---|---|---|---|
| configuration 3, Part M solve (its 20k snapshot = "snapshot20k") | train | 60 | 0.004891316943220604 / 0.08690026003725745 / 6: visaria_keval_018 0.08690026003725745, amir_adnan_096 0.08055501850239441, adke_neel_099 0.043467581713813847, taiwei_cui_070 0.04098435741583187, taiwei_cui_082 0.04050043934452921, baskar_akilan_068 0.03814413378871401 | (same solve, 40k snapshot) 0.0012025799771643603 / 0.05411337644649954 / 1: amir_adnan_096 0.05411337644649954 | 20k, every train comparison (weight re-rank, loss-term check, region re-rank, cue and refit arms, pooled rule) | derived, B_iteration_gaps.py |
| configuration 3, batch20k (val reference) | val | 20 | 0.0180 / 0.1905 / 6 as stored in the follow-up entry (full precision, derived from the run files: median 0.017971671209316455, max 0.19045456415901046); per image (continuation.json gap20_stored): baskar_akilan_005 0.19045456415901046, adke_neel_026 0.09510536879282838, acharya_mrudula_094 0.0749009644770836, baskar_akilan_004 0.06147995794588554, visaria_keval_017 0.053350437496915135, amir_adnan_037 0.05019996061129181 | continuation of the 6 only (information; continuation.json gap40): 0.014277097917938719, 0.012318077791358599, 0.05417164090227452, 0.013659955476705132, 0.01572670641935579, 0.018867203612061983 (same order); 1 above G: acharya_mrudula_094 | 20k, every val comparison (validation, pooled rule, cue and refit arms); "No continuation: configuration 3's reference is its 20k solve on train (snapshot20k) and val (batch20k)" (DEC@ps, ready/test.json entry, ec1f789) | DEC@ra follow-up entry (median, max, 6 above G); continuation.md / .json @ 4b68b92 (bd56149) |
| soft step + confidence, first derivative, amir_adnan_096 | train | 1 | 0.0834 as stored (run file 0.08341033954971629; above G) | 0.0525 as stored (run file 0.052536112949299454; above G) | weight re-rank (febbf31): 20k; loss-term check (6c0b387), validation-era pooled rule and every later train use of "d_long": 40k | DEC@ps 5b42734 entry ("gap 0.0834 (median 0.0041). It is the only image to continue"), 6c0b387 entry ("gap 0.0834 at 20k → 0.0525 at 40k, still above G") |

Notes (differences between solves):
- Configuration 3 never had the 40k stability rule applied in any registered comparison. On 6 train and 6 val images
  its registered 20k solves stop above G; at 40k all but amir_adnan_096 (train) and acharya_mrudula_094 (val) meet G.
- Val, 20k (validation, registered) vs 40k on the 6 (report-assets bd56149, information only): configuration 3 S
  35.27 → 35.36 (val), 34.34 → 34.45 (val without 084); soft step + confidence − configuration 3 +1.01 [−0.82, +2.86]
  → +0.92 [−1.07, +2.83] (val), +1.43 [−0.55, +3.34] → +1.32 [−0.84, +3.33] (without 084); discrete + confidence −
  configuration 3 −0.28 [−1.35, +0.74] → −0.37 [−1.60, +0.72], −0.16 [−1.42, +1.02] → −0.27 [−1.68, +0.99]; soft step
  + confidence − discrete + confidence unchanged. One pair call changes (an i pair on visaria_keval_017, pass → fail).
- Train, 20k vs 40k for configuration 3: no pipeline_eval scoring of the 40k snapshot is committed. Part M's iteration
  table (DEC@ps 2026-12-01 Part M entry, iters_cfg3.json SHA-256 c68e6839… recorded there) gives Split at τ* 0.368 at
  both 20k and 40k on train (0.353 → 0.355 val; 0.343 → 0.347 val without 084), at 3 decimals.
- amir_adnan_096 (soft step + confidence, first derivative): neither solve meets G. 20k vs 40k: S 0.00; long-range
  −0.15 [−0.54, +0.00] (d_long − 20k, losscheck60 tables.md); hence Δlong-range against configuration 3 on train −1.76
  [−4.00, +0.49] (weight re-rank, 20k) and −1.91 (loss-term check, 40k; derived U1b-1: −1.9089574155653461 [−4.091037493579865, +0.430833014387828]). Both kept.
  Configuration 3's own solve on this image is also above G at 20k (0.08055501850239441) and 40k (0.05411337644649954).
- Val batch20k gaps are close to, not equal to, the Part M solve's 20k snapshot gaps on the val images (e.g. 094:
  batch 0.0749009644770836, snapshot 0.07491788145417304; 6 above G in both); the val reference is the batch solve.

### B2. Solver step size: b2 (owner ruling 5c; nothing changed)
- **What b2 is:** pd_param.ParamProblem.basis_norm2() (training/training/pd_param.py @ d05f4ac, last change 0a9c422,
  2026-11-28): the maximum over pixels of the largest eigenvalue of B_pᵀB_p, B_p the per-pixel basis of log L ([n_p] for
  a·n; [n_p, g] for a·n + grey, g = (1, 1, 1)/√3). For a·n + grey: λ_max = ½((‖n‖² + 1) + √((‖n‖² − 1)² + 4(n·g)²)).
  It is the squared norm of the map from coefficients to log L, not a loss weight. It sets ‖K‖² =
  max(10, 8·b2 + 2·b2 [+ b2 if μ > 0, free kind only]) and the steps σ = s/√‖K‖², τ = 0.99/(L_f/2 + ‖K‖²σ)
  (pd_fast.py lines 214–215). Loss-term variants (training/training/pd_terms.py @ 35c2973, 9cfd99f, 2026-12-13):
  ‖K‖² = max(10, [8·b2 if γ > 0] + 2·b2 + [64·k²·b2 if β > 0]).
- **Range:** the bundle isd is a unit vector "oriented to a positive component sum", so λ_max = 1 + n·g and b2 ∈ [1, 2].
  On the 80 train + val images (float32, as the solver's Pf): b2 min 1.9808156490325928, median 1.9963607788085938, max
  2.0; ‖n‖² 0.9999998807907104 to 1.0000001192092896; n·g 0.9691072702407837 to 1.0. So max(10, 10·b2) = 10·b2 ∈
  [19.808156490325928, 20.0].
- **Solves used in the report with max(10, 10·b2) ≠ 10: all of them.** Every study solve is kind an_bg (e2e_solve.py
  line 56; pipeline_study.py @ 35c2973 lines 291–301; run records "model": "an_bg"): configuration 3's snapshot and
  batch solves, every arm's first-derivative 20k solves and 40k continuations, on 80 of 80 train and val images (b2 > 1
  on each). The loss-term solves (Hessian, Laplacian, mixed) add 64·k²·b2 on top: e.g. the mixed-loss record of
  acharya_mrudula_039 stores normK2 39.52707993468894.
- **Against the registered text:** Phase 7c (a·n) registers "‖K‖² ≤ 10" and "σ = s/√10, τ = 0.99 / (L_f/2 + 10σ)",
  exact for a·n with unit n (8 + 2 = 10). Phase 7e (9d400b3, 2026-11-28) registers the a·n + grey path "with the step
  sizes … of pd_param.ParamProblem", whose bound is 10·b2. The study's steps follow Phase 7e's reference; σ is smaller
  than Phase 7c's literal formula by the factor √b2 (≈ √2). Reported, not changed.
- derived: scripts/report_tables/B_solver_b2.py (bundle isd of d_soft_conf / c_disc_conf / a_cfg3 g_none r_frozen;
  all80 manifests a764f86f…, 5a0d3ff7… as recorded in DEC@ps, and 8365f064… (not recorded); 240 .npz checked against
  their manifests; isd identical across the three bundles, and across all 76 bundles holding acharya_mrudula_039).
  Validation: the 80 mixed-loss records' stored normK2 equal max(10, 10·b2 + 64·k²·b2) from this b2 and the record's k
  within relative 5.982419117984873e-08. Output report/derived/solver/B_solver_b2.{json,md} (SHA-256 acb36d800406…,
  c46a91c874dd…).

Sources (B1, B2):
- training/outputs/phase7m/M/iters_cfg3.json (SHA-256 c68e6839d65d matches DEC@ps, Part M entry 2026-12-01); per-image
  iters_cfg3/meta/*.json (not hash-recorded; combined SHA-256 4d54f786c92d…; they reproduce iters_cfg3.json's median,
  p90 and converged count at every cap exactly) — derived by scripts/report_tables/B_iteration_gaps.py, output
  report/derived/iterations/B_iteration_gaps.{json,md} (SHA-256 17aa2529436f…, 24739337fdd6…).
- training/outputs/phase7m/M/batch_cfg3/<stem>/<stem>_optimum.json (not hash-recorded; reproduce the committed median
  0.0180, max 0.1905, 6 above G and the 6 gap20_stored values).
- illumination_edge/report_assets/continuation/continuation.md and continuation.json @ 4b68b92 (bd56149, 2026-12-14);
  illumination_edge/DECISIONS.md @ 4b68b92 (follow-up and continuation entries).
- illumination_edge/DECISIONS.md @ d05f4ac (5b42734, 6c0b387, ec1f789 entries); pipeline_study/runs/d_soft_conf.g_none.r_frozen{,.cap40k}/amir_adnan_096 optimum.json agree (0.08341033954971629, 0.052536112949299454).
- training/training/pd_param.py, pd_fast.py, pd_solver.py @ d05f4ac; training/training/pd_terms.py, training/tools/pipeline_study.py @ 35c2973; MET@ps Phase 7c, Phase 7e.

## C. Data

Image counts per split and group; pair counts by type per split and group, test included (counts only).

### C1. Images (split100.json at tag annotations-v1.1; the 42 / the 38 rows: train + val members, n = 42 / 38, split given per row)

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

### C2. Annotated pairs by type (annotations-v1.1; derived; the 42 / the 38 rows name their members: train only n = 32 / 28, val only n = 10 / 10, train + val n = 42 / 38)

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

### C3. Pairs eligible for grading at τ* 0.30 (train / val only; the grader's exclusions applied; the 42 / the 38 rows: train + val members, n = 42 / 38)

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
| configuration 3 | 36.84 [32.56, 40.88] / 18.4 / 55.3 / 26.4 | 34.34 [27.19, 40.24] / 14.2 / 54.5 / 29.2 | 35.27 [28.72, 40.44] / 21.5 / 49.1 / 30.4 | 36.391859530885576 / 17.660044150110377 / 55.12367491166078 / 27.078651685393258 |
| all-in-R | 49.98 [49.93, 50.00] / 100.0 / 0.0 / 75.6 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.2 | 49.98160412067697 / 99.96320824135394 / 0.0 / 75.95505617977528 |
| all-in-L | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.00 [50.00, 50.00] / 0.0 / 100.0 / 0.0 | 50.0 / 0.0 / 100.0 / 0.0 |
| classic Retinex, threshold 0.08 (selected on train) | 49.40 [48.37, 50.38] / 97.4 / 1.4 / 72.4 | 50.18 [47.88, 53.09] / 97.4 / 2.9 / 72.7 | 50.17 [48.22, 52.53] / 97.9 / 2.5 / 73.2 | 49.57728479421316 / 97.38778513612951 / 1.76678445229682 / 72.47191011235955 |
| colour Retinex, T_Y 0.05 / T_ρ 0.02 (selected on train) | 49.25 [48.56, 49.81] / 98.5 / 0.0 / 74.2 | 50.46 [49.78, 51.52] / 99.8 / 1.1 / 73.7 | 50.38 [49.81, 51.29] / 99.8 / 0.9 / 74.1 | 49.48234311314367 / 98.71228844738779 / 0.2523977788995457 / 74.04494382022472 |
| classic Retinex, threshold 0.005 (Phase 7 setting) | 49.98 [49.93, 50.00] / 100.0 / 0.0 / 75.6 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.0 | 50.00 [50.00, 50.00] / 100.0 / 0.0 / 77.2 | 49.98160412067697 / 99.96320824135394 / 0.0 / 75.95505617977528 |
| colour Retinex, T_Y 0.05 / T_ρ 0.005 (Phase 7 setting) | 49.56 [49.07, 49.93] / 99.1 / 0.0 / 75.3 | 50.34 [50.00, 51.18] / 100.0 / 0.7 / 74.6 | 50.28 [50.00, 51.05] / 100.0 / 0.6 / 75.0 | 49.70780174720923 / 99.26416482707874 / 0.1514386673397274 / 75.1685393258427 |

### D2. Group breakdowns (S [CI] / shadow % / material % / long-range; train + val images, with 084: the 42 n = 42 (32 train + 10 val), the 38 n = 38 (28 + 10), glossy 17, non-glossy 63)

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
  2698/2718, 3/1981, 669/890. S and rates (percent) at full precision from the script output (the counts are exact).
- MISSING: CIs for the pooled 79 (needs per-image numerators; rows.json there has no committed hash; nearest file
  checked: report_assets/retinex/eval/all80/rows.json, SHA-256 06c3914be0fa…, not recorded anywhere).
- The full Retinex grid (classic × 7 thresholds, colour × 16 settings) is in the same tables.md; the two loosest
  settings mentioned in the entry: classic 0.16 train S 55.34 (91.8 / 18.8), colour T_Y 0.2 / T_ρ 0.02 train S 51.76
  (90.9 / 12.7); pooled-79 derived: 54.090357661953384 and 51.21472234944259.
- Configuration 3 here is Part M's 20k batch solve (batch_cfg3), which the entry says equals the weight screen's stored value on
  the 12 (32.75) and is interchangeable with the 20k snapshot used in items E–H (D-drift entry: 0 pairs changed).
- No Retinex row appears in pipeline-study DECISIONS.md @ d05f4ac (checked); the rows are report-assets only.

## E. Ablation 1, weights

Smoothness-weight arms (geometry none, frozen regions, first-derivative loss) against configuration 3.

Screening images (12; screen12): from the 42 — acharya_mrudula_101, acharya_mrudula_113 (glossy), acharya_mrudula_103,
taiwei_cui_075, taiwei_cui_083, taiwei_cui_100 (glossy); from the 38 — adke_neel_028, baskar_akilan_051,
acharya_mrudula_073, amir_adnan_005, amir_adnan_027, amir_adnan_071.

### E1. Weight screen (12 train images), all arms

| arm | S [CI] | ΔS vs configuration 3 [CI] | Δshadow [CI] | Δmaterial [CI] | leak guard: worsening [CI] | largest guard LB (metric) | guard status | carried |
|---|---|---|---|---|---|---|---|---|
| configuration 3 | 32.75 [27.20, 39.38] | – | – | – | – | – | reference | – |
| discrete candidate | 31.75 [26.00, 38.22] | −1.00 [−3.22, 0.77] | +1.0 [−1.1, +2.8] | −3.0 [−7.4, +1.2] | −1.88 [−4.67, +0.00] | −0.72 (leak-pair mean E −0.08 [−0.72, +0.50]) | not blocked | no |
| discrete + confidence | 30.35 [24.21, 36.72] | −2.40 [−5.65, −0.08] | −1.4 [−7.0, +2.2] | −3.4 [−7.1, +0.4] | −3.29 [−6.55, −0.90] | −1.49 (leak-pair mean E −0.68 [−1.49, +0.04]) | not blocked | no (4th) |
| soft step + confidence | 27.31 [22.25, 33.02] | −5.44 [−10.42, −1.26] | −4.9 [−14.5, +3.0] | −6.0 [−10.5, −1.8] | −1.41 [−4.91, +1.36] | −1.39 (leak-pair mean E −0.42 [−1.39, +0.37]) | not blocked | yes (1st) |
| Sobel continuous | 28.67 [22.23, 35.38] | −4.08 [−9.81, 1.18] | −3.6 [−14.3, +5.1] | −4.5 [−9.4, +0.4] | −1.41 [−4.32, +1.17] | −1.40 (leak-pair mean E −0.40 [−1.40, +0.43]) | not blocked | yes (2nd) |
| discrete candidate + ceiling contour | 30.03 [24.88, 35.87] | −2.72 [−5.50, −0.69] | +0.2 [−3.5, +3.2] | −5.6 [−10.9, −0.9] | −2.82 [−6.31, +0.00] | −1.10 (leak-pair mean E −0.27 [−1.10, +0.39]) | not blocked | no (1.36 behind 2nd) |

Breakdowns, weight screen (ΔS vs configuration 3 [CI]; configuration 3's S in brackets). The 42 and the 38: train
members only, n = 6 and 6 of the 12 screening images; glossy 2, non-glossy 10:

| arm | the 42, train members, n = 6 (configuration 3 28.14) | the 38, train members, n = 6 (configuration 3 42.22) | glossy, 2 (configuration 3 26.42) | non-glossy, 10 (configuration 3 35.14) |
|---|---|---|---|---|
| discrete candidate | +0.07 [−2.47, 1.81] | −2.48 [−5.25, −0.20] | +1.05 [1.01, 1.56] | −1.79 [−4.34, 0.32] |
| discrete + confidence | −0.97 [−4.31, 1.14] | −3.58 [−9.73, 0.74] | +0.45 [−0.46, 1.56] | −3.45 [−7.25, −0.46] |
| soft step + confidence | −0.85 [−3.57, 1.35] | −10.73 [−18.20, −4.12] | +1.95 [1.95, 2.60] | −8.29 [−13.02, −4.26] |
| Sobel continuous | +1.03 [−3.17, 4.32] | −10.51 [−19.36, −4.38] | +3.81 [0.85, 5.73] | −7.06 [−13.17, −1.66] |
| discrete candidate + ceiling contour | −0.93 [−3.05, 1.01] | −5.41 [−11.06, 1.01] | +0.01 [−0.44, 2.17] | −3.72 [−7.14, −1.11] |

### E2. Weight re-rank (60 train images): carried arms + discrete candidate + ceiling contour

| arm | S [CI] | ΔS vs configuration 3 [CI] | Δshadow [CI] | Δmaterial [CI] | leak guard: worsening [CI] | largest guard: worsening [CI] | guard status | carried to the loss-term stage |
|---|---|---|---|---|---|---|---|---|
| configuration 3 (20k snapshot) | 36.84 [32.56, 40.88] | – | – | – | – | – | reference | – |
| soft step + confidence | 32.24 [27.45, 36.68] | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | −1.11 [−2.42, +0.00] | shadow mean E +2.28 [+0.16, +4.55] | not blocked (LB 0.16 ≤ 0.5) | yes |
| Sobel continuous | 33.18 [28.31, 37.92] | −3.66 [−5.98, −1.50] | +1.51 [−1.65, +4.40] | −8.84 [−12.02, −5.99] | −0.93 [−2.29, +0.27] | shadow mean E +2.76 [+0.78, +4.56] | BLOCKED (LB 0.78 > 0.5) | no |
| discrete + confidence | 33.94 [29.29, 38.46] | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | −1.86 [−3.21, −0.72] | shadow mean E +1.30 [−0.25, +2.79] | not blocked | yes |
| discrete candidate + ceiling contour | 34.56 [30.06, 38.84] | −2.28 [−3.63, −1.02] | +0.31 [−1.31, +1.96] | −4.87 [−7.25, −2.65] | −1.30 [−2.60, −0.25] | shadow mean E +2.22 [+0.92, +3.49] | BLOCKED (LB 0.92 > 0.5) | no |

Breakdowns, weight re-rank (S; ΔS vs configuration 3 [CI]; Δshadow / Δmaterial in points). The 42 and the 38: train
members only, n = 32 and 28; glossy 13, non-glossy 47:

| arm | the 42, train members, n = 32 (configuration 3 35.93) | the 38, train members, n = 28 (configuration 3 40.45) | glossy, 13 (configuration 3 36.43) | non-glossy, 47 (configuration 3 37.62) |
|---|---|---|---|---|
| soft step + confidence | 32.65; −3.28 [−6.18, −0.52]; +2.28 / −8.84 | 33.27; −7.17 [−10.07, −3.97]; −5.53 / −8.82 | 33.10; −3.33 [−7.91, 0.90]; +1.54 / −8.21 | 32.21; −5.41 [−7.82, −3.05]; −1.49 / −9.33 |
| Sobel continuous | 33.76; −2.17 [−4.85, 0.32]; +4.09 / −8.42 | 33.53; −6.92 [−9.98, −4.22]; −3.55 / −10.29 | 33.89; −2.55 [−6.46, 0.77]; +3.56 / −8.65 | 33.27; −4.35 [−7.16, −1.62]; +0.28 / −8.98 |
| discrete + confidence | 33.33; −2.60 [−4.80, −0.53]; −0.54 / −4.67 | 36.61; −3.84 [−6.09, −1.65]; −0.92 / −6.76 | 33.49; −2.94 [−6.55, 0.28]; −1.78 / −4.11 | 34.64; −2.98 [−4.60, −1.43]; +0.00 / −5.95 |
| discrete candidate + ceiling contour | 33.93; −2.00 [−3.60, −0.34]; +1.01 / −5.00 | 37.72; −2.73 [−4.96, −0.74]; −1.05 / −4.41 | 33.96; −2.48 [−5.01, 0.13]; +0.47 / −5.43 | 35.51; −2.11 [−3.55, −0.65]; +0.21 / −4.43 |

### E3. Soft step + confidence − discrete + confidence (paired, train; the 42 / the 38 rows: train members only, n = 32 / 28)

| set | scope | ΔS [CI] | ΔS_eq [CI] | Δleak [CI] | Δlong-range [CI] | Registration |
|---|---|---|---|---|---|---|
| 60 | train (60) | −1.70 [−3.09, −0.37] | −0.63 [−1.43, +0.16] | +0.74 [+0.19, +1.37] | +0.15 [−1.17, +1.57] | registered 7c7e506 (2026-12-12 20:58); first result febbf31 (2026-12-12 23:26) |
| 60 | the 42, train members (32) | −0.68 [−2.00, +0.75] | −0.23 [−1.13, +0.65] | +0.91 [+0.17, +1.69] | −0.46 [−2.00, +1.28] | as above |
| 60 | the 38, train members (28) | −3.33 [−5.73, −0.94] | −1.24 [−2.68, +0.25] | +0.48 [−0.48, +1.41] | +1.22 [−0.82, +3.57] | as above |
| 60 | glossy (13) | −0.39 [−2.40, +1.69] | −0.29 [−1.69, +1.02] | +0.71 [+0.00, +2.19] | −1.08 [−3.03, +1.10] | as above |
| 60 | non-glossy (47) | −2.44 [−4.04, −0.85] | −0.88 [−1.89, +0.12] | +0.75 [+0.12, +1.47] | +0.60 [−1.11, +2.47] | as above |
| 12 | train (12), stored as discrete + confidence − soft step + confidence | +3.04 [0.14, 6.57] | +1.56 [−0.58, 4.02] | – | – | weight screen "vs best" table; paired comparison against the stage best registered 7ba22fc (2026-12-12 20:15); first result c62622c (20:41) |

### E4. Registration (ablation 1)

| comparison | registered | first result | status |
|---|---|---|---|
| weight screen (12 train images), the five weight arms vs configuration 3; S; stage rule | ad1b70e, 2026-12-12 19:08 (arm definitions) | c62622c, 2026-12-12 20:41 | before |
| arm "discrete candidate + ceiling contour" | 6ade659, 2026-12-12 19:51 (after the weight screen's registration and after its solving had begun; correction dea7630 19:51) | c62622c, 20:41 | before the result was evaluated |
| guards and tolerance rule (margin 0.5) | 8bb7cd7 20:06; 7ba22fc 20:15 | c62622c, 20:41 | before |
| weight re-rank (60 train images; replaces the 12-image ranking), soft step + confidence − discrete + confidence | 7c7e506, 2026-12-12 20:58; ΔER split 339a8a6 22:46 | febbf31, 2026-12-12 23:26 | before |
| reading "0.5 points = 0.005 log units" for mean E (decides that Sobel continuous is blocked) | registered as a reading in 7ba22fc 20:15; owner's confirmation b58df71 23:39 | febbf31, 23:26 | reading before; confirmation after the result |

Sources:
- pipeline_study/eval/stage1/tables.md (SHA-256 c0eadc1e8420 matches illumination_edge/DECISIONS.md @ d05f4ac, weight-screen
  results entry, c62622c) (E1, weight-screen breakdowns, discrete + confidence − soft step + confidence on 12).
- pipeline_study/eval/stage1_rerank60/tables.md (SHA-256 777ae415476a matches DECISIONS.md @ d05f4ac, re-rank results
  entry, febbf31) (E2, E3).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: entries ad1b70e, 6ade659, dea7630, 8bb7cd7, 7ba22fc, c62622c,
  7c7e506, 339a8a6, febbf31, b58df71 (screen12 list, rules, carries, guard values).
Notes:
- Weight-screen Δshadow / Δmaterial are tables.md fractions ×100 (stored at 3 decimals); the 2-decimal versions for
  three arms exist in the loss-term screen's eval/stage2_all (same solves, reference = the 20k snapshot, which reproduces the fresh configuration-3
  solve on all 1,263 screen pairs): discrete + confidence −1.42 [−6.96, +2.18] / −3.38 [−7.14, +0.41]; soft step +
  confidence −4.86 [−14.53, +2.98] / −6.02 [−10.46, −1.75]; Sobel continuous −3.64 [−14.29, +5.13] / −4.51
  [−9.45, +0.41] (stage2_all/tables.md, SHA-256 89cdf0588a71 matches 679c629).
- The weight re-rank (60 train images, E2) is distinct from the loss-term screen (12 train images, item F).
- Configuration 3 reference: the weight screen used the GPU session's fresh 20k solve (a_cfg3.g_none.r_frozen); the re-rank used
  the stored 20k snapshot (a_cfg3.snapshot20k). Both give S 32.75 on the 12.

## F. Ablation 2, loss term

Smoothness term in log L: first derivative (Charbonnier on 4-neighbour differences, the default), Hessian, Laplacian,
and a first-derivative + second-derivative mix, for each carried weight arm and the Sobel reference arm.

### F1. Loss-term screen (12 train images): S at the 2× solution, S at the stop-at-G solution (the 42 / the 38 column: train members only, n = 6 / 6)

| weight arm | loss term | S (2×) [CI] | shadow % | material % | S at G | S(2×) − S(G) | stable (≤ 0.5) | ΔS vs configuration 3 [CI] | blocked by (largest guard worsening [CI]) | S the 42 / the 38 (train members, n = 6 / 6) |
|---|---|---|---|---|---|---|---|---|---|---|
| configuration 3 | first-derivative (20k cap) | 32.75 [27.20, 39.38] | 17.0 | 48.5 | – | – | – | – | – | 28.14 / 42.22 |
| soft step + confidence | first-derivative (weight-screen solve, 20k cap) | 27.31 [22.25, 33.02] | 12.1 | 42.5 | – | – | by definition | −5.44 [−10.42, −1.26] | none | 27.29 / 31.49 |
| soft step + confidence | Hessian | 36.55 [32.94, 41.83] | 7.7 | 65.4 | 36.55 | +0.00 | yes | +3.80 [−0.86, 8.43] | material mean E, material leaked fraction (leaked m +26.29 [+15.34, +45.34]) | 34.89 / 43.56 |
| soft step + confidence | mixed | 28.05 [23.64, 33.43] | 9.1 | 47.0 | 27.95 | +0.10 | yes | −4.70 [−8.98, −1.21] | none (leaked m +4.20 [−1.97, +11.84]) | 26.85 / 35.84 |
| soft step + confidence | Laplacian | 37.52 [33.71, 42.94] | 8.5 | 66.5 | 37.33 | +0.19 | yes | +4.77 [−0.69, 9.83] | material mean E, material leaked fraction (leaked m +30.46 [+17.78, +54.05]) | 36.86 / 43.58 |
| discrete + confidence | first-derivative (weight-screen solve) | 30.35 [24.21, 36.72] | 15.6 | 45.1 | – | – | by definition | −2.40 [−5.65, −0.08] | none | 27.17 / 38.65 |
| discrete + confidence | Hessian | 37.45 [33.86, 42.68] | 9.1 | 65.8 | 37.07 | +0.38 | yes | +4.70 [0.43, 8.87] | material mean E, leaked m (+24.82 [+13.69, +44.62]) | 35.18 / 44.42 |
| discrete + confidence | mixed | 30.93 [25.73, 37.26] | 10.7 | 51.1 | 30.65 | +0.27 | yes | −1.82 [−4.08, 0.48] | none (leaked m +2.62 [−0.38, +5.26]) | 27.68 / 40.99 |
| discrete + confidence | Laplacian | 38.78 [35.34, 43.74] | 9.5 | 68.0 | 38.13 | +0.65 | NO | +6.03 [1.10, 10.41] | material mean E, leaked m (+28.91 [+15.87, +52.13]) | 37.11 / 44.89 |
| Sobel continuous | first-derivative (weight-screen solve) | 28.67 [22.23, 35.38] | 13.4 | 44.0 | – | – | by definition | −4.08 [−9.81, 1.18] | blocked by the weight re-rank guard on 60 (shadow mean E +2.76 [+0.78, +4.56]) | 29.17 / 31.72 |
| Sobel continuous | Hessian | 36.83 [33.25, 41.89] | 7.5 | 66.2 | 37.02 | −0.19 | yes | +4.08 [−1.57, 9.11] | material mean E +9.48 [+5.11, +13.37], leaked m +26.72 [+15.67, +45.61] | 35.98 / 41.98 |
| Sobel continuous | mixed | 29.40 [23.91, 34.82] | 9.9 | 48.9 | 29.58 | −0.19 | yes | −3.35 [−8.30, 0.47] | none (leaked m +5.76 [−1.90, +15.39]) | 28.88 / 34.46 |
| Sobel continuous | Laplacian | 36.05 [32.13, 41.99] | 6.7 | 65.4 | 36.63 | −0.58 | NO | +3.30 [−2.70, 8.98] | material mean E +10.47 [+6.17, +14.31], leaked m +29.89 [+16.73, +53.30] | 34.89 / 42.44 |

G = 0.03747 (largest gap at stop among the 72 weight-screen solves, as the GPU session registered it). Every second-derivative
combination had both saves on all 12 images; max gap at the G save 3.75e-2, at 2× 1.28e-2. Stage rule over stable,
unblocked combinations (Laplacian never carried): soft step + confidence first-derivative 27.31, + mixed 28.05 (carried);
Sobel continuous + mixed 29.40 is 1.35 behind (not carried).

Shadow residual (shadow-pair mean E, 100 × log units; Δ vs the same weight's first derivative [CI]) — the reason for the
stage: Hessian −3.53 [−5.52, −1.28] / −2.35 [−4.01, −0.76] / −2.87 [−4.87, −0.63]; mixed −2.17 [−3.43, −0.70] / −1.45
[−2.42, −0.44] / −1.74 [−2.84, −0.60]; Laplacian −3.68 [−5.71, −1.11] / −2.26 [−3.82, −0.50] / −3.05 [−5.33, −0.40]
(soft step + confidence / discrete + confidence / Sobel continuous).

### F2. Loss-term check (60 train images): mixed loss vs first-derivative loss (soft step + confidence); the 42 / the 38 rows: train members only, n = 32 / 28

| scope | ΔS (mixed − first derivative) [CI] | Δshadow [CI] | Δmaterial [CI] | Δ shadow mean E [CI] | Δleak [CI] | Δlong-range [CI] | ΔS_eq [CI] |
|---|---|---|---|---|---|---|---|
| train (60) | +1.22 [+0.27, +2.23] | −3.86 [−5.35, −2.43] | +6.30 [+4.65, +7.94] | −2.67 [−3.78, −1.63] | −0.46 [−1.44, +0.54] | −0.15 [−1.73, +1.30] | +0.46 [−0.20, +1.15] |
| the 42, train members (32) | +0.57 [−0.54, +1.69] | −4.62 [−6.57, −2.91] | +5.75 [+3.76, +7.64] | −3.62 [−5.17, −2.19] | −0.45 [−1.47, +0.59] | +0.23 [−1.87, +2.20] | +0.23 [−0.63, +1.15] |
| the 38, train members (28) | +2.93 [+1.00, +5.01] | −2.37 [−4.50, −0.43] | +8.24 [+5.41, +11.22] | −0.78 [−1.17, −0.41] | −0.48 [−2.48, +1.47] | −0.82 [−3.20, +1.28] | +1.14 [+0.06, +2.28] |
| glossy (13) | +0.20 [−1.64, +1.97] | −6.05 [−8.76, −3.58] | +6.45 [+3.11, +9.33] | −4.34 [−6.48, −2.29] | −0.71 [−2.62, +1.21] | +0.54 [−1.61, +2.98] | +0.06 [−1.26, +1.52] |
| non-glossy (47) | +1.81 [+0.70, +2.95] | −2.56 [−3.88, −1.34] | +6.18 [+4.62, +7.99] | −1.66 [−2.48, −0.98] | −0.38 [−1.51, +0.79] | −0.40 [−2.46, +1.44] | +0.71 [−0.01, +1.45] |

Absolute on the 60 (vs configuration 3, S 36.84): first derivative S 32.24, ΔS −4.60 [−6.89, −2.33], Δshadow −0.36
[−4.31, +3.37], Δmaterial −8.84 [−11.71, −6.33]; mixed S 33.46, ΔS −3.38 [−5.67, −1.05], Δshadow −4.22 [−7.84, −0.70],
Δmaterial −2.53 [−5.35, +0.13]. Stability on 60: mixed 2× − G −0.08 [−0.35, +0.13]; first derivative 40k − 20k (only
amir_adnan_096 continued) 0.00. Both unblocked. Decision: first derivative stays.

### F3. Registration (ablation 2)

| comparison | registered | first result | status |
|---|---|---|---|
| loss-term screen (12 train images): terms × carried weights (Hessian, Laplacian, mixed) | GPU session 427f0f4 (training, 2026-12-12 20:44); hand-off 7c7e506 20:58; G 5d29938 22:29; 2× / stability ranking 517cd6f 23:18; shadow-residual readout b58df71 23:39 | f9cf5ad, 2026-12-13 01:06 | before |
| Sobel continuous joins the loss-term screen | 3d95598, 2026-12-13 00:26 (after the loss-term screen's solving had started; before any result was read) | 679c629, 2026-12-13 01:46 | before |
| loss-term check (60 train images): mixed vs first derivative | 5b42734, 2026-12-13 08:32 | 6c0b387, 2026-12-13 11:10 | before |

Sources:
- pipeline_study/eval/stage2_all/tables.md (SHA-256 89cdf0588a71) and stage2_rank.md (SHA-256 c5fd13e4e5da), both
  matching illumination_edge/DECISIONS.md @ d05f4ac, loss-term screen addendum entry (679c629) (F1).
- pipeline_study/eval/losscheck60/tables.md (SHA-256 5092a1e0dac3 matches DECISIONS.md @ d05f4ac, loss-term re-rank
  entry, 6c0b387) (F2).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: entries 5d29938, 517cd6f, b58df71, 3d95598, f9cf5ad, 679c629,
  5b42734, 6c0b387 (G, stability rule, carry, decision).
Notes:
- Shadow % and material % in F1 are tables.md fractions ×100 (3-decimal storage).
- The losscheck60 first-derivative run scored is "d_long" (40k on amir_adnan_096, 20k elsewhere); its S equals the 20k
  run's, but its long-range differs by −0.15 [−0.54, +0.00] (so the entry's Δlong-range for the first derivative is
  −1.91 where the re-rank's is −1.76). Iterations (owner ruling 5b; item B1): amir_adnan_096's first-derivative solve
  has gap 0.0834 at 20,000 and 0.0525 at 40,000, both above G = 0.0374725623221707; the weight re-rank scored the 20k
  solve, the loss-term check the 40k solve. Difference: S 0.00, long-range −0.15 [−0.54, +0.00]. Both kept.
- A superseded first evaluation (eval/losscheck60_superseded_overlap) was discarded unread; its results.json hash
  (bcda16cd0362) is recorded only on report-assets, not in the pipeline-study entry; not used.

## G. Ablation 3, geometry

Geometry weight combined with the smoothness weight by min; soft step + confidence; frozen regions; 12 screening images.

### G1. Geometry screen (12 train images): against configuration 3 and against no geometry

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

### G2. Breakdowns, geometry screen: ΔS vs no geometry [CI] (first-derivative; mixed); the 42 / the 38 are train members only (n = 6 / 6); glossy 2, non-glossy 10

| geometry | the 42, train members (6) | the 38, train members (6) | glossy (2) | non-glossy (10) |
|---|---|---|---|---|
| depth | −0.19 [−1.20, +0.95]; +0.10 [−1.00, +1.48] | +1.37 [−3.12, +7.35]; +0.91 [−3.03, +6.25] | −0.97 [−1.52, +0.00]; −0.75 [−1.04, +0.00] | +0.55 [−1.31, +3.04]; +0.82 [−1.08, +2.84] |
| depth + folds | +0.39 [−1.23, +2.22]; +1.18 [−0.25, +2.79] | +2.73 [−0.21, +6.25]; +2.73 [−0.21, +6.25] | −0.75 [−1.04, +0.00]; +0.00 [+0.00, +0.00] | +1.78 [−0.11, +3.59]; +2.20 [+0.36, +4.07] |
| full geometry | +0.56 [−1.97, +3.52]; +0.93 [−2.24, +3.97] | +7.49 [+1.03, +13.00]; +5.92 [+2.50, +9.09] | −1.42 [−3.12, +1.63]; −0.68 [−1.04, −0.68] | +4.25 [+1.28, +8.19]; +3.56 [−0.26, +6.75] |

Pre-screen by group (from the pre-screen entry; 60 train images, so the 38 = 28 and the 42 = 32 train members): ΔAUC
for full geometry −0.19 to −0.34 in the 38 vs −0.07 to −0.15 in the 42 (across arms).

### G3. Registration (ablation 3)

| comparison | registered | first result | status |
|---|---|---|---|
| geometry options (depth, depth + folds, full) defined | ad1b70e, 2026-12-12 19:08 | – | – |
| geometry screen design (carry × 4 geometries, rules) | 5b42734, 2026-12-13 08:32 | f494de3, 2026-12-13 09:35 | before |
| pair-level pre-screen | bb8bcb2, 2026-12-12 21:06 (METRICS.md addendum) | d1c024c, 2026-12-12 21:11 | before |

Sources:
- pipeline_study/eval/stage3/stage3_rank.md (SHA-256 d3614d034f1a), stage3/tables.md (SHA-256 5d38672703cb), both
  matching illumination_edge/DECISIONS.md @ d05f4ac, geometry-screen results entry (f494de3) (G1, G2).
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: pre-screen entry (d1c024c; newly relaxed shares, ΔAUC, matched
  FR), geometry-screen entry (f494de3), registration 5b42734.
Notes:
- The pre-screen's own outputs (edge_pipeline/outputs/pipeline_study/geom_prescreen/) were not hash-checked; the
  numbers are taken from the committed entry.
- The pre-screen gives shares for all four weight arms (discrete + confidence, soft step + confidence, Sobel continuous,
  discrete candidate + ceiling contour); only the soft step + confidence row is shown, as it is the arm solved.

## H. Ablation 4, regions and linking

All on soft step + confidence, first-derivative loss, geometry none unless stated. Reference = frozen regions (the
same arm's frozen-region solve; S 27.31 on the 12, 32.24 on the 60). Guards against configuration 3.

### H1. Region screen (12 train images); the 42 / the 38 column: train members only, n = 6 / 6

| geometry | region arm | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δmaterial vs frozen [CI] | guards (largest LB) | qualifies (long-range CI < 0 and ΔS LB ≤ 0.5) | ΔS the 42 / the 38 |
|---|---|---|---|---|---|---|---|---|
| no geometry | candidate regions | 24.31 [20.37, 28.01] | −3.01 [−6.22, −0.41] | +4.05 [−0.65, +7.94] | −6.02 [−12.72, −0.79] | pass (leak-pair mean E −0.02 [−1.12, +1.07]) | no | −2.32 [−5.22, +0.00] / −6.14 [−13.85, +0.24] |
| no geometry | candidate regions + linking | 28.43 [24.62, 32.04] | +1.11 [−2.89, +4.17] | −2.70 [−9.56, +2.96] | +2.63 [−6.41, +9.97] | pass (leak-pair mean E −1.00 [−2.14, −0.12]) | no | +2.47 [−0.77, +5.43] / −4.55 [−13.75, +2.98] |
| depth | candidate regions | 23.81 [20.02, 27.85] | −3.57 [−6.45, −1.19] | +3.38 [+0.71, +6.13] | −7.14 [−13.42, −2.18] | pass (leak-pair mean E −0.49 [−1.53, +0.48]) | no | −2.79 [−5.59, −0.59] / −7.05 [−11.13, −2.17] |
| depth | candidate regions + linking | 30.10 [26.09, 33.90] | +2.72 [−0.78, +5.66] | −6.08 [−12.90, +0.00] | +5.64 [−2.55, +12.59] | pass (leaked m +3.57 [−1.51, +8.09]) | no (upper bound exactly 0.00) | +3.66 [+0.77, +6.43] / −1.60 [−9.39, +6.67] |

Long-range on the 42's glossy (2) / non-glossy (4) train images: frozen 48.1 / 27.1; candidate 55.6 / 30.5; candidate +
linking 33.3 / 23.7 (no geometry); depth: 44.4 / 27.1, 51.9 / 32.2, 33.3 / 20.3.

### H2. Region re-rank (60 train images); breakdowns: the 42 / the 38 are train members only, n = 32 / 28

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

### H3. Hard-link region variants on the 12 train images (point-estimate screen: eligible if Δlong-range < 0, ΔS ≤ +0.5, not blocked; the 42 / the 38 column: train members only, n = 6 / 6)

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

Hard link with a lift-only merge guard (4 variants, 12 train images; in-sample for these designs; the 42 / the 38: train
members, n = 6 / 6):

| variant | S [CI] | ΔS vs frozen [CI] | Δlong-range vs frozen [CI] | Δmaterial [CI] | guards (largest LB) | eligible | ΔS the 42 / the 38 [CI] |
|---|---|---|---|---|---|---|---|
| V2 link (one ISD per image), candidate, lift-only δ 0.1 | 29.35 [24.79, 33.92] | +2.04 [−2.47, +6.02] | −4.73 [−9.55, +0.00] | +4.89 [−4.58, +12.98] | pass (leaked m +4.76 [+0.39, +8.53]) | no | +3.79 [+0.26, +7.61] / −3.62 [−14.01, +5.33] |
| V2 link (one ISD per image), candidate, lift-only δ 0.2 | 29.84 [24.51, 35.06] | +2.53 [−1.95, +5.95] | −3.38 [−8.50, +1.36] | +5.26 [−3.54, +12.41] | BLOCKED: material leaked fraction +6.41 [+0.67, +11.30] | no | +5.25 [+2.20, +8.78] / −5.66 [−15.06, +2.92] |
| V2 link, frozen, lift-only δ 0.1 | 31.23 [26.03, 35.91] | +3.92 [−0.15, +7.97] | −2.03 [−7.59, +4.73] | +8.65 [+0.00, +17.51] | pass (leak-pair mean E −0.48 [−1.65, +0.61]) | no | +5.13 [+2.09, +9.70] / −1.13 [−9.02, +5.45] |
| V2 link, frozen, lift-only δ 0.2 | 32.26 [26.01, 37.30] | +4.95 [−0.35, +9.16] | −6.76 [−11.28, −2.27] | +10.90 [+0.41, +20.26] | pass (leaked m +6.75 [−1.47, +12.64]) | no | +7.31 [+3.74, +11.57] / −4.77 [−12.82, +1.92] |

Without taiwei_cui_075 (11 images; information): ΔS +1.67 / +2.20 (V2 one-ISD candidate δ 0.1 / 0.2), +1.89 / +2.77
(V2 frozen δ 0.1 / 0.2).

### H4. Soft linking and the lit penalty on the 12 train images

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

Breakdowns (ΔS against the stated reference; the 42 / the 38, train members, n = 6 / 6 [CI]): symmetric V2 frozen +5.71 [+2.41, +9.33] / −5.45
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

- Moved side goes down in 63 % of the 454 (median Δ log R −0.34); 390 of 454 moves are local. The cost sits on the 42's six
  screening images (427 of 454 newly failing material pairs); taiwei_cui_075 alone 156 (34 %).
- Leaving a region (size-cap check): no harmful case leaves its merged group — unmerged 0/30 (V2 frozen) and 0/35 (V2
  one-ISD candidate) under caps 14 and 35; no longer lowered 1/13 (V2 frozen cap 14), 0/13 (cap 35), 0/4 (V2 one-ISD,
  both caps).
- Lift-only soft links: n_lowered = 0 on every image of every lift-only arm (by construction).

### H6. Upstream pair-level linking screen (region-linking branch; a different score, not S)

| setting (on candidate regions) | train score [CI] | val without 084 score [CI] | holds |
|---|---|---|---|
| tier 2, δχ 0.06, δt none, A_min 200 (winner) | +6.3 [+3.4, +9.2] | +9.0 [+3.4, +14.9] | yes (val +8.2; the 42 +7.2; the 38 +5.5; the entry does not state these groups' members or n) |
| tier 1 best, δχ 0.08, δb 0.4, δt none, A_min 200 | +5.4 [+2.5, +8.5] | +3.1 [−0.5, +7.0] | no |

Winner vs candidate without linking (val without 084): same-material together +13.9 [+7.9, +20.4], m + b separated −4.9
[−7.6, −2.7], net −0.1 [−3.2, +3.0].

### H7. Registration (ablation 4)

| comparison | registered | first result | status |
|---|---|---|---|
| region screen (12 train images): candidate regions, candidate regions + linking; long-range co-primary rule | ad1b70e 2026-12-12 19:08 (arms); 7ba22fc 20:15 (rule); 5b42734 2026-12-13 08:32 | 977e04f, 2026-12-13 10:05 | before |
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
- pipeline_study/eval/stage4/tables.md (SHA-256 310997f5a1a7 matches illumination_edge/DECISIONS.md @ d05f4ac, region-screen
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
- "Hard-link variants" here = candidate regions + linking (region screen / region re-rank), the twelve group-map variants and the four
  lift-only merge-guard variants. The size-capped variants were built but cancelled before any solve (b921992); no
  scores exist.
- The lit-penalty arms are judged by "ΔS < 0 against frozen" (on frozen regions), not by the long-range rule.

## I. Validation: soft step + confidence vs configuration 3, discrete + confidence vs configuration 3, and soft step + confidence vs discrete + confidence

Paired ΔS / Δshadow / Δmaterial with CIs, per breakdown. Solves: configuration 3 = 20k snapshot (train) and 20k batch solves (val). The other two arms = first-derivative solves; solves that stopped above G were continued to 40k (val: soft step + confidence on 3 images, discrete + confidence on 4; train: soft step + confidence on amir_adnan_096, with S unchanged).

Members of "the 42" and "the 38" rows in I.1–I.3 (the 42 = Yueren's images, the 38 = the teammate's): val, the 42 = 10 val images (taiwei_cui_084 included); val, the 38 = 10 val images; train, the 42 = 32 train images; train, the 38 = 28 train images; pooled, the 42 = 41 images (32 train + 9 val, 084 excluded); pooled, the 38 = 38 images (28 train + 10 val).

### I.1 Soft step + confidence − configuration 3 (the 42: val 10 / train 32 / pooled train + val 41; the 38: val 10 / train 28 / pooled train + val 38)

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 (decision scope) | 19 | +1.43 [−0.55, +3.34] | +5.58 [+2.11, +9.22] | −2.71 [−7.19, +1.65] | validation tables; DECISIONS 87f7ae3 | registered: b3547d2 (2026-12-13 11:22; criterion ΔS < 0 with the CI excluding 0; split and scopes reported beside); first result 87f7ae3 (2026-12-13 15:04) |
| val (20) | 20 | +1.01 [−0.82, +2.86] | +6.75 [+3.03, +9.93] | −4.73 [−9.13, +0.43] | same | same (b3547d2 → 87f7ae3) |
| val, the 42 (084 included) | 10 | +0.68 [−1.32, +2.87] | +9.02 [+4.69, +12.28] | −7.65 [−12.31, −1.38] | same | same |
| val, the 38 | 10 | +2.20 [−0.54, +5.51] | +1.71 [−1.51, +7.38] | +2.68 [−3.01, +8.00] | same | same |
| taiwei_cui_084 alone | 1 | −1.37 | +12.37 | −15.12 | same | same |
| train | 60 | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | weight re-rank (60 train images) tables; DECISIONS febbf31 | registered: 7c7e506 (2026-12-12 20:58), split added 339a8a6 (2026-12-12 22:46); first result febbf31 (2026-12-12 23:26) |
| train, the 42 | 32 | −3.28 [−6.18, −0.52] | +2.28 [−2.00, +6.62] | −8.84 [−12.21, −5.63] | same | same (7c7e506 / 339a8a6 → febbf31) |
| train, the 38 | 28 | −7.17 [−10.07, −3.97] | −5.53 [−12.22, +0.90] | −8.82 [−13.10, −4.36] | same | same |
| pooled train + val without 084 | 79 | −3.40 [−5.37, −1.59] | +0.662251655629138 [−2.687919963213178, +3.7653009639322534] (derived) | −7.470974255426555 [−9.863906072286559, −5.190203528326897] (derived) | ΔS: pooled_rule results.json, DECISIONS 459d005; split: derived | ΔS: registered 196a811 (2026-12-13 16:23) → result 459d005 (2026-12-15 01:12). Split: not registered (derived here, 2026-12-15) |
| pooled, the 42 | 41 | −2.4900422368541797 [−4.945752980515919, −0.12825272230432713] (derived) | +3.1968592260235553 [−0.6659691072321141, +6.871466564883892] (derived) | −8.1769436997319 [−11.051993330301654, −5.333239831697064] (derived) | derived | not registered (derived here) |
| pooled, the 38 | 38 | −4.744048204892664 [−7.522864464442416, −1.9516340414670519] (derived) | −4.171122994652407 [−9.956349242110196, +1.06070084767508] (derived) | −5.316973415132921 [−9.368581204477582, −1.3319693094629184] (derived) | derived | not registered (derived here) |

### I.2 Discrete + confidence − configuration 3 (the 42: val 10 / train 32 / pooled train + val 41; the 38: val 10 / train 28 / pooled train + val 38)

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 | 19 | −0.16 [−1.42, +1.02] | +1.72 [−0.63, +4.14] | −2.04 [−5.29, +1.00] | validation tables; DECISIONS 87f7ae3 (ΔS) | registered as an information row (ablation 1): b3547d2 (2026-12-13 11:22) → 87f7ae3 (2026-12-13 15:04) |
| val (20) | 20 | −0.28 [−1.35, +0.74] | +2.84 [+0.00, +5.39] | −3.41 [−6.57, +0.00] | validation tables | same |
| val, the 42 | 10 | −0.44 [−1.75, +0.89] | +4.12 [+0.28, +7.14] | −5.01 [−8.69, −0.58] | same | same |
| val, the 38 | 10 | +0.34 [−1.42, +2.07] | +0.00 [−1.45, +1.94] | +0.67 [−3.31, +4.84] | same | same |
| taiwei_cui_084 alone | 1 | −1.11 | +8.25 | −10.47 | same | same |
| train | 60 | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | weight re-rank (60 train images) tables; DECISIONS febbf31 | 7c7e506 / 339a8a6 → febbf31 |
| train, the 42 | 32 | −2.60 [−4.80, −0.53] | −0.54 [−2.95, +1.64] | −4.67 [−7.65, −2.00] | same | same |
| train, the 38 | 28 | −3.84 [−6.09, −1.65] | −0.92 [−4.42, +1.88] | −6.76 [−10.71, −3.06] | same | same |
| pooled 79 | 79 | −2.35 [−3.77, −1.06] | −0.25754231052244236 [−1.935837723466688, +1.2708411810520261] (derived) | −4.44220090863201 [−6.428221739405247, −2.5308487316003756] (derived) | ΔS: pooled_rule results.json, DECISIONS 459d005; split: derived | ΔS: 196a811 → 459d005. Split: not registered (derived) |
| pooled, the 42 | 41 | −2.2117962466487953 [−4.110021882533149, −0.5183814833613031] (derived) | +0.0 [−2.16168756444936, +1.9555339392698798] (derived) | −4.423592493297583 [−7.049915661471288, −2.176650644634919] (derived) | derived | not registered (derived) |
| pooled, the 38 | 38 | −2.6238203033583716 [−4.584407476407412, −0.8714951383060661] (derived) | −0.7486631016042793 [−3.6480870212047503, +1.5533994175627233] (derived) | −4.498977505112471 [−7.744979784649781, −1.229508196721312] (derived) | derived | not registered (derived) |

### I.3 Soft step + confidence − discrete + confidence (paired; "ablation 1"; the 42: val 10 / train 32 / pooled train + val 41; the 38: val 10 / train 28 / pooled train + val 38)

| breakdown | n | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | source | Registration |
|---|---|---|---|---|---|---|
| val without 084 | 19 | +1.59 [+0.47, +2.94] | +3.86 [+1.39, +6.93] | −0.68 [−2.50, +1.42] | validation tables; DECISIONS 87f7ae3 (ΔS); strength entry 64317e3 (split) | ΔS: registered b3547d2 (ablation 1, paired) → 87f7ae3. Split: reported in the validation tables at 87f7ae3 (the validation registration names the split for the confirmation rows, not explicitly for ablation 1: unclear) |
| val (20) | 20 | +1.29 [+0.27, +2.64] | +3.91 [+1.66, +6.52] | −1.33 [−2.88, +0.77] | same | same |
| val, the 42 | 10 | +1.13 [+0.02, +2.80] | +4.90 [+2.39, +8.03] | −2.64 [−4.13, −0.34] | validation tables | same |
| val, the 38 | 10 | +1.86 [+0.36, +3.95] | +1.71 [−0.83, +5.61] | +2.01 [−0.75, +4.55] | same | same |
| taiwei_cui_084 alone | 1 | −0.26 | +4.12 | −4.65 | same | same |
| train | 60 | −1.70 [−3.09, −0.37] | +0.31 [−2.65, +3.09] | −3.70 [−5.02, −2.28] | ΔS: weight re-rank (60 train images) tables, DECISIONS febbf31; split: strength entry 64317e3 ("raw d − c"), reproduced by the derived script | ΔS: registered 7c7e506 (d − c paired per scope) → febbf31. Split: registered 23f6e14 (2026-12-13 16:02) → 64317e3 (2026-12-13 16:10) |
| train, the 42 | 32 | −0.68 [−2.00, +0.75] | +2.8150134048257343 [+0.08300874804618551, +6.115627144818121] (derived) | −4.170141784820686 [−5.642535849567095, −2.633276217441081] (derived) | ΔS: febbf31; split derived | ΔS 7c7e506 → febbf31; split not registered (derived) |
| train, the 38 | 28 | −3.33 [−5.73, −0.94] | −4.60526315789474 [−9.161376393982483, +0.0] (derived) | −2.058823529411761 [−4.750297619047612, +0.546637300758371] (derived) | same | same |
| pooled 79 | 79 | −1.054489690321489 [−2.184825603730789, +0.07319985169268212] (derived) | +0.9197939661515804 [−1.4972227515649479, +3.3274596854801106] (derived) | −3.0287733467945444 [−4.23698008583603, −1.8001685955397535] (derived) | derived | not registered (derived here) |
| pooled, the 42 | 41 | −0.27824599020538443 [−1.4589556597108937, +0.962567553559408] (derived) | +3.1968592260235553 [+0.7155122949115643, +5.871453034261282] (derived) | −3.753351206434317 [−4.979996592235108, −2.382556132608815] (derived) | derived | not registered |
| pooled, the 38 | 38 | −2.1202279015342924 [−4.074772227119289, −0.11097940505725566] (derived) | −3.422459893048128 [−7.436600347901716, +0.3581472878096241] (derived) | −0.8179959100204499 [−3.0551456835279875, +1.2198252115991361] (derived) | derived | not registered |

### I.4 Information only (not the registered value): configuration 3 continued to 40k on val

Configuration 3's 6 val solves above G were continued to 40,000 iterations and re-scored with the validation bootstrap (information only; no registered number changed). ΔS, registered value → value with configuration 3 continued:

| breakdown | soft step + confidence − configuration 3 | discrete + confidence − configuration 3 | soft step + confidence − discrete + confidence | configuration 3 S | Registration |
|---|---|---|---|---|---|
| val without 084 | +1.43 [−0.55, 3.34] → +1.32 [−0.84, 3.33] | −0.16 [−1.42, 1.02] → −0.27 [−1.68, 0.99] | +1.59 [0.47, 2.94], unchanged | 34.34 → 34.45 | information only; no registration (bd56149, 2026-12-14 21:27) |
| val (20) | +1.01 [−0.82, 2.86] → +0.92 [−1.07, 2.83] | −0.28 [−1.35, 0.74] → −0.37 [−1.60, 0.72] | +1.29 [0.27, 2.64], unchanged | 35.27 → 35.36 | same |

One call changes (a shadow pair on visaria_keval_017, pass → fail). Of the 6 continued solves, none met tolerance at 40k, and acharya_mrudula_094 stays above G.

### I.5 Screening set (12 train images; not a rule-6 breakdown; loss-term screen (12 train images) files)

| arm − configuration 3 (configuration 3 S 32.75) | ΔS [CI] | Δshadow [CI] | Δmaterial [CI] | Registration |
|---|---|---|---|---|
| soft step + confidence | −5.44 [−10.42, −1.26] | −4.86 [−14.53, +2.98] | −6.02 [−10.46, −1.75] | the weight screen's (12 train images) own registration was not traced here (unclear); these first-derivative rows are reused in the loss-term screen (12 train images) (f9cf5ad) |
| discrete + confidence | −2.40 [−5.65, −0.08] | −1.42 [−6.96, +2.18] | −3.38 [−7.14, +0.41] | same |

Soft step + confidence − discrete + confidence on the 12: not stored (MISSING; derivable but not part of rule 6).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (pipeline-study): entries 87f7ae3 (validation result: "the final pipeline is NOT confirmed"), febbf31 (weight re-rank (60 train images) result: "by S the order is d, e, c, f"), "the pooled final-candidate rule is applied" (459d005), "strength checks on train" result (64317e3), the loss-term screen (12 train images) entries (f9cf5ad and its addendum), registrations b3547d2, 7c7e506, 339a8a6, 196a811, 23f6e14.
- <Project>/pipeline_study/eval/stage6/tables.md (SHA-256 b16f476178ee… matches the prefix b16f476178ee742cbe42 in DECISIONS @ d05f4ac, entry 87f7ae3; validation tables): "ΔS split" and "Paired comparison final.d_long − info.c_long" tables.
- <Project>/pipeline_study/eval/stage1_rerank60/tables.md (SHA-256 777ae415476a… matches 777ae415476ad9bd0994, entry febbf31; weight re-rank (60 train images) tables): ΔS split and d − c paired.
- <Project>/pipeline_study/eval/pooled_rule/results.json (SHA-256 6e5e64f7c26a… matches the full hash in entry 459d005): pooled ΔS vs configuration 3.
- <Project>/pipeline_study/eval/stage2_all/tables.md (SHA-256 89cdf0588a71… matches 89cdf0588a71c5f5fdfe, loss-term screen (12 train images) addendum): screening rows.
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15 (report-assets): entry "Shared-region offsets in the input; configuration 3 continued to 40,000" (bd56149).

Notes:
- derived: codebase-report/scripts/report_tables/I_pooled_splits.py. It re-implements pipeline_eval's per_image / stats / paired, with the same bootstrap and pooled_rule.py's image order. Gate: it reproduces the stored pooled ΔS −3.40 [−5.37, −1.59], train d − c −1.70 [−3.09, −0.37], train 42 / 38 ΔS, and every val without 084 value above, exactly. Inputs (SHA-256): stage1_rerank60/rows.json b8c726ef5bd7e31b46d8d90b836bb041eb25b917d4e8aaab69e3b27586935275; losscheck60/rows.json 23ee889e5be2e4b5441c1e727eb36f02d89de72557366f32fc42a46650740837; stage6/rows.json ad5f1244ab888099d93d7eb7f3ba170129a832a141b0cc9e2131855fe211a448; stage1_rerank60/results.json 64087bd3e99c3f5aa01f6dd9f6f316fe5fec1a85d49d7e31588945090df999cc; stage6/results.json 0cbee1117ae97fe52dc580f03c756e9a204b07e588ca66cc9525e36bef55a41e (each matches its DECISIONS prefix).
- The pooled 42 has 41 images: 32 train + 9 val, because taiwei_cui_084 is one of the val 42.
- Train sources: the brief names eval/stage2_dc and eval/stage2_all (the loss-term screen (12 train images)) as the train source, but those hold only the 12 screening images. The train-60 rows come from eval/stage1_rerank60 (the weight re-rank (60 train images)), the registered 60-image comparison that replaced the 12-image ranking. The pooled rule's train rows for soft step + confidence come from eval/losscheck60 d_long (loss-term check (60 train images); 40k on amir_adnan_096), and its train S equals the weight re-rank's (32.24).
- Inconsistencies: none between sources. The derived values equal every stored value they overlap.

## J. Diagnosis: newly failing shadow pairs under soft step + confidence vs configuration 3

Val diagnosis (val is development data from 8efa6d9 on). Newly failing = eligible at τ* 0.30, passes under configuration 3, fails under soft step + confidence. Newly passing = eligible, fails under configuration 3, passes under soft step + confidence. Solves: configuration 3's 20k batch solves; soft step + confidence as scored in the validation (final.d_long).

**Relaxation** (all of J): the pair readout of the label-free weight export, i.e. the maximum over the pixels within 1 px of the pair's segment of 0.95 · R_d, with R_d ∈ [0, 1] the arm's relaxation map (registration 8efa6d9; weight w = clip(0.05 + 0.95 · (1 − R), 0.05, 1), so relaxation = 1 − w at that pixel). Its maximum is 0.95; the largest value on any val pair under soft step + confidence is 0.9448546767234802.

### J.0 Newly failing and newly passing shadow pairs, soft step + confidence vs configuration 3, by relaxation (derived)

| scope | set | n | relaxation < 0.5: n (median) | [0.5, 0.9): n (median) | ≥ 0.9: n (median) |
|---|---|---|---|---|---|
| val without 084 (19) | newly failing | 42 | 10 (0.41098397970199585) | 27 (0.7176824808120728) | 5 (0.9329736232757568) |
| val without 084 (19) | newly passing | 16 | 3 (0.45253247022628784) | 11 (0.7331264019012451) | 2 (0.9324292242527008) |
| val without 084 (19) | net (failing − passing) | +26 | +7 | +16 | +3 |
| val (20) | newly failing | 55 | 19 (0.35125410556793213) | 31 (0.715926468372345) | 5 (0.9329736232757568) |
| val (20) | newly passing | 17 | 4 (0.4183789789676666) | 11 (0.7331264019012451) | 2 (0.9324292242527008) |
| val (20) | net (failing − passing) | +38 | +15 | +20 | +3 |
| taiwei_cui_084 alone | newly failing / newly passing | 13 / 1 | 9 (0.33814239501953125) / 1 (0.23063790798187256) | 4 (0.6687441766262054) / 0 | 0 / 0 |

- The nets equal the failing-count differences in DECISIONS df8e584 (soft step + confidence − configuration 3: 92 − 66 = 26 without 084; 159 − 121 = 38 on val 20).
- Bin ranges (min–max), val without 084, newly failing: < 0.5 0.30728524923324585–0.4915487766265869; [0.5, 0.9) 0.5113473534584045–0.8839449286460876; ≥ 0.9 0.9224262237548828–0.9432834386825562. The full table, val 20 included, is in the script output.
- **Pair for the later figure** ([0.5, 0.9) bin, val without 084, newly failing): visaria_keval_069, pair t=1794797672852, relaxation 0.7176824808120728. The bin has 27 pairs, so its median is this pair's own value (distance 0). Next closest: visaria_keval_069 t=1794797628860 (0.715926468372345) and amir_adnan_023 t=1794283858565 (0.7214909195899963).
- **Confidence factor's share of partial relaxation on val:** not available. Per-pair confidence values (f_conf) are committed only for train: eval/strength/results.json item2 holds 1,548 pairs from the 60 train images and no val image. The only figure is the train one: 70 % (401 + 339 = 740 of 1,059 partly relaxed eligible shadow pairs, relaxation in [0.5, 0.9), soft step + confidence, train 60 images; the step sources 30.1 %), from 64317e3 (J.2).
- Registration: not registered. Derived here by J_newfail_bins.py (2026-12-15) from committed, hash-verified per-pair data. The newly failing counts (55 / 42) and the cause categories are registered (8efa6d9 → d807f41).

### J.1 Newly failing shadow pairs, by cause (validation diagnosis)

| cause | soft step + confidence, val without 084 | soft step + confidence, val (20) | discrete + confidence on the same pairs, val without 084 | discrete + confidence on the same pairs, val (20) |
|---|---|---|---|---|
| newly failing, total | 42 | 55 | (same 42) | (same 55) |
| relaxed ≥ 0.5 (failed on the solve side) | 32 | 36 | 41 | 49 |
| suppressed by the confidence term, outside the cone | 4 | 9 | 1 | 5 |
| suppressed by the confidence term, inside the cone | 3 | 6 | 0 | 1 |
| weak soft step (soft step + confidence) / raw step missed (discrete + confidence) | 3 | 4 | 0 | 0 |
| partly relaxed, relaxation in [0.5, 0.9) (derived) | 27 | 31 | 26 | 34 |
| relaxation ≥ 0.9 (derived) | 5 | 5 | – | – |
| relaxation < 0.5 (derived) | 10 | 19 | – | – |

Registration: cause categories registered 8efa6d9 (2026-12-13 15:46) → result d807f41 (2026-12-13 15:52). The without-084 columns were added after the registration (stated as information only in d807f41). The [0.5, 0.9) band counts are not registered (derived here).

### J.2 Relaxation at the crossing, and where partial relaxation comes from

| quantity | value | source | Registration |
|---|---|---|---|
| soft step + confidence relaxation on the 36 relaxed newly failing pairs (val 20): median [q1, q3] | 0.730 [0.652, 0.827] | validation diagnosis; d807f41 | supplementary, added after registration 8efa6d9 (post hoc, d807f41) |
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

Definition: a weak band is relaxation in [0.5, 0.8) under soft step + confidence (pair readout), among the eligible shadow pairs (τ* 0.30) that soft step + confidence relaxes (≥ 0.5). The bands are those registered for the strength checks (23f6e14: < 0.5, 0.5–0.8, 0.8–0.9, ≥ 0.9). In the validation diagnosis the relaxed range is split 0.5–0.8 / 0.8–0.9 / 0.9–0.95.

| set | eligible shadow pairs relaxed (≥ 0.5) by soft step + confidence | in [0.5, 0.8) (weak) | share weak | failure rate 0.5–0.8 / 0.8–0.9 / 0.9–0.95 | Registration |
|---|---|---|---|---|---|
| train (60) | 2000 | 482 | 24.1 % (derived; entry: "24 %") | 33.4 / 17.3 / 6.3 % (n 482 / 577 / 941) | supplementary, added after registration 8efa6d9 (post hoc, d807f41) |
| val without 084 (19) | 400 | 132 | 33.0 % (derived; entry: "33 %") | 31.8 / 20.7 / 6.6 % (n 132 / 87 / 181) | same |
| val (20) | 455 | 164 | 36.043956043956044 % (derived) | 38.4 / 21.7 / 8.1 % (n 164 / 106 / 185) | same |

- Re-weighted to train's mix of strengths, val without 084 would fail at 16.7 %, against train's 16.0 % (d807f41).
- Related (confidence-sub 8c426ab; val without 084; the top soft step + confidence configuration there, capveto D4 σd 3 at w 0.10): thin-shadow shadow pairs relaxed 75.2 %, against 96.1 % for discrete + confidence and 94.6 % for the discrete candidate. Registration: 913fc5d (2026-12-12 16:41) → 8c426ab (2026-12-12 16:54); whether the thin-shadow readout itself was named in 913fc5d: unclear.

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15: entries 8efa6d9 (validation diagnosis: registration), d807f41 (validation diagnosis result: "d's val shadow loss is mostly on the solve side…"), ad1b70e (arm definitions registration: label-free weight export, records export_pairs.json prefix 52c3bd0bea58ea45da73); "strength checks on train: registration" (23f6e14) and result (64317e3), including its correction to the validation-diagnosis verdict.
- <Project>/pipeline_study/eval/stage6_diag/results.json (validation diagnosis; SHA-256 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048 matches the full hash in d807f41) and tables.md (645b1d39a439… matches).
- <Project>/pipeline_study/eval/strength/results.json (SHA-256 d0b5da9a1bef… matches the full hash in 64317e3); tables.md (948dc5ee4a4e… matches).
- illumination_edge/DECISIONS.md @ 8c426ab, 2026-12-12 (confidence-sub): "Soft step + confidence: it ties discrete + confidence on val without 084…".

Notes:
- derived: codebase-report/scripts/report_tables/J_newfail_bins.py (J.0). Newly failing / passing shadow pairs from the validation rows.json (configuration 3 cfg3.batch20k vs soft step + confidence final.d_long, τ* 0.30); relaxation from the label-free weight export. Self-checks: the newly failing set equals stage6_diag new_fail_cases (55; max |Δ relaxation| 0.0e+00), the per-image newly failing / passing counts equal stage6_diag per_image, and the failing totals equal df8e584. Inputs (SHA-256): pipeline_study/eval/stage6/rows.json ad5f1244ab888099d93d7eb7f3ba170129a832a141b0cc9e2131855fe211a448 (prefix in 87f7ae3); pipeline_study/eval/stage6_diag/results.json 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048 (d807f41); codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/export_pairs.json 52c3bd0bea58ea45da73845f35818527925eed04c98894e2f3ed87f3b803b3f0 (prefix in ad1b70e). Relaxations are copied at the stored float precision.
- derived: codebase-report/scripts/report_tables/J_partial_newfail.py. It computes the band counts of the 55 / 42 newly failing pairs from new_fail_cases, and the weak-band shares from supplementary_strength. Input: stage6_diag/results.json, SHA-256 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048.
- Inconsistencies: the validation diagnosis's verdict ("level, not suppression", d807f41) is qualified by the strength-check entry (64317e3): partial relaxation on train is 70 % from the confidence factor. The later entry records this itself as a correction ("suppression" in d807f41 meant suppression below 0.5). Both are reported; no value conflicts.

## K. Failing-pair review (val): verdict × pair type × arm

**No per-pair verdict record exists (owner ruling 3: searched, none found, so K stops here; no verdict is reconstructed).** No file anywhere under <Project>, committed or not, holds per-pair verdicts (genuine / reflection / annotation error / open) for the val failing pairs, and none reproduces the presentation's "genuine material 145 / 142 / 137; reflection material 30 / 23 / 26". So there are no verdict counts (verdict × pair type × arm), no verdict definitions, no separate 084 counts and no status for the "open" pairs. Searched on 2026-12-15:
- Every CSV / JSON / MD / TXT / TSV / HTML / YAML file under <Project> (all codebase* worktrees, report_assets/, pipeline_study/; .git excluded; files < 50 MB), for "genuine", "annotation error", "reflection material" and a "verdict" field or column. 2,814 files matched, all of them unrelated: 2,381 annotation files and annotation-tool backups or snapshots (November), walkthrough / colour-blind / glossy_dev docs, frozen glossy and held-out pair lists (November), DECISIONS / METRICS copies, the reflection session's pairs.csv / mechanism.csv (its "edge_verdict" column is the relaxation mechanism, "handled correctly / missed / wrongly relaxed", not a review verdict), and the semantic-segmentation screen results (a screen verdict). Nothing in report_assets/ or pipeline_study/ eval matched.
- report_assets/review/ by file name (verdict, review, grade, label, judg, triage, classif): only part_review_val_pairs_crops.json / part_review_val_pairs_step4b.json (source registries) and the material-term / stairs grades.json files (solve grading, not pair verdicts).
- report_assets/review/val_pairs/ listed in full (pair CSVs with the columns in COLUMNS.md, crop sheets for acharya_mrudula_039 and adke_neel_074, step2 / step4 / step4b summaries, pairs_full.json): no verdict column or file.
- report_assets/ (.md / .csv / .json under 3 MB) for files containing all of 145, 142 and 137: 10 files, all coincidental (per-pair CSVs of 039 / 084 / metric geometry / 083 thin gap, SHA-256 strings in two source registries, the 023 stairs window table in FOLLOWUP.md, region ids in material_term/B2/plan.json). None is a verdict tally.
- The untracked codebase/illumination_edge/failure_review_default.py (modified 2026-11-16): an older failure-review page builder for the November detector on the dev set. It is not the val review and holds no verdicts.
- Git at the pins (round 1): illumination_edge/report_assets/README.md @ 4b68b92 "Val pair review" (steps 2–6, no verdicts); DECISIONS @ 4b68b92 (bdf838c evaluator rule only); `git log --all -S'genuine material'` finds only 5fcebf0 (this report's own tables).
- Office files changed since 2026-12-10: only "Weekly Meeting 6.docx" (2026-12-11, a meeting transcript, before the review).

What is committed: failing pairs by type and arm (val, τ 0.30), from the straddle-sensitivity entry. The 084 column is derived by subtraction (val 20 − val without 084).

| pair type | arm | failing, val without 084 | failing, taiwei_cui_084 (derived) | failing, val (20) | eligible, val without 084 / 084 / val |
|---|---|---|---|---|---|
| shadow | configuration 3 | 66 | 55 | 121 | 466 / 97 / 563 |
| shadow | discrete + confidence | 74 | 63 | 137 | same |
| shadow | soft step + confidence | 92 | 67 | 159 | same |
| material | configuration 3 | 241 | 18 | 259 | 442 / 86 / 528 |
| material | discrete + confidence | 232 | 9 | 241 | same |
| material | soft step + confidence | 229 | 5 | 234 | same |
| shadow, newly failing vs configuration 3 | soft step + confidence | 42 | 13 | 55 | (validation diagnosis, d807f41) |

Registration: counts only, not a comparison (information-only entry df8e584, 2026-12-14 19:27). Not registered.

Sources:
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15: "Straddle sensitivity of the registered val comparison" (df8e584). It gives failing shadow and material counts per arm on val 20 and without 084, and eligible counts (i 563 / 466, m 528 / 442). Its input review/val_pairs/pairs_full.json has SHA-256 6b9f597bce3c80c618a419d1e846260103b9b76bb325c440e2cdec48f0def153 (recorded there; current file matches).
- illumination_edge/DECISIONS.md @ d05f4ac: d807f41 (55 / 42 newly failing; 13 on 084).

Notes:
- MISSING: verdict × pair type × arm; verdict definitions; 084 verdict counts; the status of "open" pairs. No original per-pair verdict record exists anywhere under <Project> (search above). Not reconstructed (owner ruling 3).
- Inconsistencies: none. The unverified step4_counts.md failing totals (66 / 92 / 74; 121 / 159 / 137) agree with df8e584.

## L. Single cues for lightness-like material edges

Every single cue screened for un-relaxing material edges that the smoothness weight wrongly relaxes (train 60, pair
level), with the level control where one was run, any solve, and the verdict.

### L1. Pair level (train 60)

Rows 2–19 were first taken from cue_summary_for_report.md @ 872c20d and are **cross-checked against its underlying
docs** (the DECISIONS entries of rounds 1–9 @ 872c20d, thinband_screen, iteration_screens and lstep_check @ 872c20d);
each row is cited to those, not to the summary.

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
| 12 | Local contour ratio test, t 0.8 (soft step + confidence) | as 11 within 15 px of the crossing; best of 12 settings (post hoc) | 9 / 3 | +0.32 [−0.09, +0.83] | a level control losing the same 3 shadow pairs catches 5 material pairs (counts only) | AUC of the log-step difference, material vs shadow, on the covered pairs (83 shadow, 21 material): 0.827 [0.674, 0.959]; whole-contour coverage 0.718 (round 3 entry) | Passed the screen (tiny); fails at the solve | reg. 295b11d → 617db66 |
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

### L2. 039 diagnostic, pair level (val image acharya_mrudula_039; failing material pairs caught of 25 (configuration 3's failing set) or 26 (discrete + confidence's own); shadow pairs lost of 33)

Cross-checked against the underlying docs (DECISIONS @ 872c20d rounds 4–9, iteration-screens and L-step entries;
iteration_screens_2026-12-14.md); first collected from cue_summary_for_report.md.

| Cue | Material caught | Shadow lost |
|---|---|---|
| Ceiling contour on discrete + confidence | 2 | 1 (round 5 results.json, "ceil" arm) |
| Ceiling contour + groove fix | 2 | 3 (round 5 results.json, "ceil2" arm; the round 5 entry: "2 more lost i" than the ceiling contour) |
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
| + ceiling contour | pooled 79, the 42 (32 train + 9 val, n 41) / the 38 (28 train + 10 val, n 38) | +0.03 / +0.09 | n.r. | n.r. | n.r. | | |
| + level control (on discrete + confidence) | pooled 79 | −0.91 [−1.70, −0.12] | −3.26 [−4.83, −1.77] | +0.55 / −2.37 | blocked: shadow mean E (Δ mean E shadow vs discrete + confidence +1.12 [+0.56, +1.69]) | blocked | reg. 95fef91 2026-12-13 20:25 → 20158c6 2026-12-14 00:57 |
| + level control | train 60 | −1.27 [−2.17, −0.40] | −4.17 [−6.10, −2.42] | n.r. | n.r. | | |
| + level control | val without 084 | +0.70 [−0.84, +2.73] | +0.54 [−1.81, +3.09] | +3.22 / −1.81 | blocked: long-range mean E | worse on val | |
| + level control | val 20 | +0.84 | n.r. | n.r. | n.r. | | |
| + level control | pooled 79, the 42 (n 41) / the 38 (n 38) | −0.26 / −2.09 [−3.53, −0.71] | n.r. | n.r. | n.r. | | |

### L4. acharya_mrudula_039, every arm with a stored, hash-verified val solve on it (owner's ruling 4b; derived)

Per-image readouts at τ* 0.30 on the eligible pairs of 039 (33 shadow, 30 material; the same in every arm). S = mean
of the shadow and material failure rates, in points, as pipeline_eval's per_image_S. Descriptive, one val image; not a
registered readout (derived after every result, post hoc).

| Arm | S | Shadow failing (of 33), % | Material failing (of 30), % | Run(s) read (eval folder / run name) |
|---|---|---|---|---|
| configuration 3 | 49.24242424242424 | 5, 15.151515151515152 | 25, 83.33333333333333 | eval/stage6 (validation) / cfg3.batch20k (the same solve file in all five eval folders) |
| discrete + confidence | 50.909090909090914 | 5, 15.151515151515152 | 26, 86.66666666666667 | eval/stage6 (validation) / c_disc_conf.g_none.r_frozen and info.c_long; eval/cceil_val, cfuse_val, cfcomb_val, e2_val / c_long (identical values) |
| soft step + confidence (the final pipeline of the validation) | 52.42424242424243 | 6, 18.181818181818183 | 26, 86.66666666666667 | eval/stage6 (validation) / d_soft_conf.g_none.r_frozen and final.d_long (identical values) |
| soft step + confidence, mixed loss | 50.909090909090914 | 5, 15.151515151515152 | 26, 86.66666666666667 | eval/stage6 (validation) / d_soft_conf.g_none.r_frozen.l_mix |
| soft step + confidence, candidate regions | 50.15151515151515 | 10, 30.303030303030305 | 21, 70.0 | eval/stage6 (validation) / d_soft_conf.g_none.r_cand and info.cand_long (identical values) |
| Sobel continuous | 52.121212121212125 | 8, 24.242424242424242 | 24, 80.0 | eval/stage6 (validation) / e_sobel_cont.g_none.r_frozen and info.e_long; eval/e2_val / e_sobel_cont (identical values) |
| Sobel continuous × (1 − confidence) | 51.969696969696976 | 9, 27.272727272727273 | 23, 76.66666666666667 | e2_val / e_conf |
| Sobel continuous, 4 px material tolerance | 55.3030303030303 | 9, 27.272727272727273 | 25, 83.33333333333333 | e2_val / e_cand |
| + ceiling contour (on discrete + confidence) | 51.06060606060606 | 4, 12.121212121212121 | 27, 90.0 | cceil_val / cceil |
| + level control (on discrete + confidence) | 57.121212121212125 | 8, 24.242424242424242 | 27, 90.0 | cceil_val / clvl |
| cue fusion q02 | 52.42424242424243 | 6, 18.181818181818183 | 26, 86.66666666666667 | cfuse_val / c_fuse_q02 |
| cue fusion q05 | 49.24242424242424 | 5, 15.151515151515152 | 25, 83.33333333333333 | cfuse_val / c_fuse_q05 |
| cue fusion q10 | 53.939393939393945 | 7, 21.21212121212121 | 26, 86.66666666666667 | cfuse_val / c_fuse_q10 |
| combined refit q02 | 52.57575757575758 | 5, 15.151515151515152 | 27, 90.0 | cfcomb_val / c_fcomb_q02 |
| combined refit q05 | 53.939393939393945 | 7, 21.21212121212121 | 26, 86.66666666666667 | cfcomb_val / c_fcomb_q05 |

- Every 039 solve read here stopped at the 20k cap (38k, converged, for the mixed loss); none was continued to 40k, so
  the "long" run names point to the same 20k optima for 039.
- No stored val solve on 039 exists for the soft step + confidence cue arms (train only), the illumination floor, the
  groove fix, the single-cue screens, the Sobel soft step settings or the four step arms of the 08:08 deviation (no
  result committed at d05f4ac).
- derived: script "<Project>/codebase-report/scripts/report_tables/L_039_arms.py" (pipeline_eval's per_image / stats /
  col read from git at d05f4ac and run unchanged); output report/derived/L_039/039_by_arm.json (SHA-256
  071c9ba9c4f5c0ec735f567b3b6f7b62151ded30ad3869b9fcfd47d557250287). Self-check passed: every run's S equals
  results.json["per_image_S"] of its eval. Inputs, all under <Project>/pipeline_study/ (current SHA-256; the value
  recorded in illumination_edge/DECISIONS.md @ d05f4ac, a prefix where the entry gives only a prefix; recording entry):
    - eval/stage6/rows.json ad5f1244ab888099d93d7eb7f3ba170129a832a141b0cc9e2131855fe211a448 (recorded ad5f1244ab888099d93d, 87f7ae3)
    - eval/stage6/results.json 0cbee1117ae97fe52dc580f03c756e9a204b07e588ca66cc9525e36bef55a41e (recorded 0cbee1117ae97fe52dc5, 87f7ae3)
    - eval/cceil_val/rows.json e6e446602121405273022ff5bedb5c7f7fa00ae7b0ff885673362a2d5d01c294 (recorded e6e44660, 20158c6)
    - eval/cceil_val/results.json aadf9e8096f5e0a0a4c98b4baf60bfc2c89159d2ef21a8ec0332c495e1e13961 (recorded aadf9e80, 20158c6)
    - eval/cfuse_val/rows.json ec6becd868328e252ff80433644eaf7a4335c4670130ed8ce7e67c81c66d501d (recorded ec6becd8, 471aaf2)
    - eval/cfuse_val/results.json 69c91ab7ccd08f6ec1f197b756470dfd0199256e459b8115f0208517cbf31807 (recorded 69c91ab7, 471aaf2)
    - eval/cfcomb_val/rows.json 5f43a4092e4fa791d8aa27b0ad4dcf0f7d3e7ebd9f0c81d75dd6005a417b4b80 (recorded 5f43a409, 771faa6)
    - eval/cfcomb_val/results.json a4df977f86fd731561c66e59a441639ab3692611f772ac70ccb20da8043eee46 (recorded a4df977f, 771faa6)
    - eval/e2_val/rows.json bc926368bfc760d7b6964dfb845aecee16bb87a0bda6269b3c4b6f16f94382c5 (recorded in full, dcd06b7)
    - eval/e2_val/results.json 4d75c140c7df5168e29caa78780f0dafb55d4a6b315ea9913fd5795cef575112 (recorded in full, dcd06b7)
  - The cceil_val, cfuse_val and cfcomb_val files are matched on an 8-hex prefix only (the entries give no more); the
    stage6 files on 20 hex.
- Cross-check: configuration 3's 25 / 30 failing material pairs and discrete + confidence's 26 equal the counts in
  DECISIONS @ 872c20d (round 4 diagnostic "83% (25 / 30)"; L-step results "c catches 0 of 26").


Sources:
- illumination_edge/DECISIONS.md @ 872c20d, 2026-12-14 (contour-on-d rounds 1–9 result entries, thin-band entry,
  iteration-screens entry, L-step registration and results entries: caught / lost counts, nets, controls, AUCs; round
  3 entry (617db66, 2026-12-13): the local ratio test's AUC 0.827 [0.674, 0.959] and 0.718)
- illumination_edge/docs/cue_summary_for_report.md @ 872c20d, 2026-12-14 (index only: rows 2–19 of L1 and L2 were first
  collected from it; every value cross-checked against the underlying docs listed here)
- illumination_edge/outputs/contour_on_d/round5/results.json in worktree codebase-contour-d (SHA-256
  ed3212fea656f4730052a3562902260c1bbefca0e8dd9cc304c845eefa4b9674 matches DECISIONS @ 872c20d, round 5 entry abf3e12
  2026-12-13): 039 shadow pairs lost under the ceiling contour (arm "ceil", i_unrelaxed 1 of 33) and the groove fix
  ("ceil2", 3 of 33); the same file's material counts (2 of 25 for both) match L2
- report/derived/L_039/039_by_arm.json and scripts/report_tables/L_039_arms.py (codebase-report; L4; inputs above)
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
- Row 12's AUC: cue_summary's prose "0.72–0.83" is the rounded pair 0.718 (whole-contour coverage) and 0.827 (local,
  covered pairs) of the round 3 entry @ 872c20d; the table now cites the entry.
- Row 1 is not in cue_summary (it predates the contour-on-d line); its net is a different quantity (see the note
  under L1). Its "score" = missed material caught − shadow called, train.
- L2 for 039: the failing-set size (25 vs 26) differs by row as cue_summary states; rows 4–6 use 25.
- MISSING: ΔS vs configuration 3 for the soft step + confidence cue arms in L3 (not in the c1d0b24 / f2aabea entries;
  nearest checked: DECISIONS @ d05f4ac, those entries). Val results for any soft step + confidence cue arm (train-only
  by design: none exists).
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

- Pair-level scopes at q02 (train only): the 42 (32 train images) +6.77, the 38 (28 train images) +6.33; α low +9.92, mid +4.66, high +6.07 (every scope and α tercile
  positive with CI above 0 at all three settings).
- Importances (all-60 trees): step 0.18, relaxation 0.15, SAM base-plus "different" 0.14, α 0.12, cone 0.12,
  confidence 0.09.

### M2. Solved results (solve settings of the weight screen (12 train images): first-derivative loss, cap 20k, continued to 40k above G; 240 / 240 solves)

S of the references: see the second table. All CIs paired 95% image bootstrap (B 2,000, rng 0). Scopes: train 60;
val without 084 (19); val 20; pooled 79 (train 60 + val without 084); the 42 in the pooled 79 (32 train + 9 val, n 41);
the 38 in the pooled 79 (28 train + 10 val, n 38).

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
- derived (owner's ruling 5a): cue fusion q02 − configuration 3, train 60, recomputed with the registered bootstrap
  (pipeline_eval.py @ d05f4ac `paired`: B 2000, SEED 0, numpy default_rng, ratio of per-image sums; train = the 60
  sorted train stems, as cceil_pool.py --prefix cfuse) from the stored per-image rows: ΔS −3.218004471081656
  [−5.061399827647718, −1.624804509438731]. **It reproduces −5.06 (the stored tables), not −5.01 (the 471aaf2 entry's
  text); the table uses −5.06.** Script "<Project>/codebase-report/scripts/report_tables/M_cfuse_q02_train_ci.py";
  self-check passed (every q02 / q05 / q10 − configuration 3 and − discrete + confidence paired value and CI of
  eval/cfuse/results.json for pooled 79, train 60, val without 084 and val 20 reproduced exactly). Inputs (current
  SHA-256; recorded in DECISIONS @ d05f4ac, entry 471aaf2): pipeline_study/eval/cfuse_train/rows.json
  3a2224170dabd165cd22d12d7bbbb7204eecb374cc5b8db55a1cb969fb6736e4 (recorded prefix 3a222417);
  pipeline_study/eval/cfuse_val/rows.json ec6becd868328e252ff80433644eaf7a4335c4670130ed8ce7e67c81c66d501d (prefix
  ec6becd8); pipeline_study/eval/cfuse/results.json 08cfe69f6dc24a44180cd3b92b0b6bf16edf16721fa794c6c96d1860d5449396
  (full); pipeline_study/eval/cfuse/tables.md b58ec043238dd93a32d046340f210160c812a353b9877b2498cc47ecc7dda2ea (full).
- Inconsistencies: the 471aaf2 entry's −5.01 for this lower bound is not what its own stored files or the recomputation
  give (−5.06). The same entry family prints −3.18 [−5.01, −1.54] for + ceiling contour − configuration 3, train 60
  (20158c6), so −5.01 may have been carried over from that row; this is a reading, not verified.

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
- Owner's ruling 5d: the DINOv3 row (and every row here) cites only the underlying reports above;
  cue_summary_for_report.md is not a source for item N.
- ADE20K-only refit thresholds (owner's ruling 7): found in pipeline_study/semseg/cfuse_sem/results.json (SHA-256
  2187a40df1053ecabbee507e199e4b0179fd4719ef1320a8043758013af1001e matches training/pipeline_study_sha/cfuse_sem.sha256
  @ 35c2973, 2026-12-14, and the hash printed in cfuse_semantic_screen_2026-12-14.md): "thresholds_semantic" q02
  0.8044972543814003, q05 0.667950357984863, q10 0.5033969594149881 (its "thresholds_current" 0.8259191282663745 /
  0.6453988419243024 / 0.47917174329275347 equal cue fusion's). Used in O1.
- MISSING: none for the requested columns.

## O. Combined refit (cue fusion + ADE20K + Vistas + DINOv3 distance)

The cue-fusion trees refitted with 44 inputs (13 cues + 31 new); pair-level gain over cue fusion, then solved as two
arms (2% and 5% thresholds).

### O1. Pair level (train 60; 2,141 shadow / 1,051 material relaxed pairs; 5-fold image CV, seed 0)

| Model | Out-of-fold AUC [95% CI] | Threshold (2 / 5 / 10%) | Caught material (2 / 5 / 10%) | Lost shadow | Net, points [CI] at 2 / 5 / 10% |
|---|---|---|---|---|---|
| cue fusion (13 cues) | 0.907 [0.879, 0.936] | 0.826 / 0.645 / 0.479 | 140 / 247 / 339 | 9 / 32 / 66 | +6.68 [4.65, 8.86] / +11.07 [8.48, 14.07] / +14.22 [10.93, 17.90] |
| + ADE20K | 0.897 [0.859, 0.932] | 0.8044972543814003 / 0.667950357984863 / 0.5033969594149881 (cfuse_sem results.json, hash-verified) | 160 / 237 / 337 | 12 / 34 / 73 | +7.55 [5.56, 9.86] / +10.48 [8.13, 13.25] / +13.81 [10.63, 17.52] |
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

Scopes as M2: the 42 in the pooled 79 = 32 train + 9 val (n 41); the 38 in the pooled 79 = 28 train + 10 val (n 38).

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
- O1's ADE20K-only refit thresholds: from pipeline_study/semseg/cfuse_sem/results.json (SHA-256 2187a40df105 matches
  training/pipeline_study_sha/cfuse_sem.sha256 @ 35c2973); see N's notes.
- Owner's ruling 5d: O1 and the gain shares and 039 counts cite only cfuse_combined_screen_2026-12-14.md @ 35c2973;
  O2 only the hash-verified eval/cfcomb/tables.md and the pipeline-study DECISIONS entries. cue_summary_for_report.md
  (which predates the combined refit) is not a source for item O.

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
- Screen 2a CIs (owner's ruling 7): looked once for the underlying result file. illumination_edge/outputs/contour_on_d/
  iter/report_sam.json (codebase-contour-d; SHA-256 8fd2c237ec5a069c2844d357adac9fa15fb5a1a3a3549c0547efe930c5746b76
  matches DECISIONS @ 872c20d, iteration-screens entry) holds rates and paired both / R-only / image-only counts but no
  CI, and the committed report says "No CI is given". **Not computed anywhere; not reported.** The 2a rates and 039
  counts in the table match report_sam.json.
- 2d reads val pairs (as the owner's brief for that item asked); every other screen is train 60 + 039.

## Q. Sobel family

Arm Sobel continuous (continuous 9 × 9 Sobel base relaxation with ISD alignment and a material factor) and its
exploratory variants. All outside the registered pooled rule except Sobel continuous itself, which is in the rule's arm
list.

### Q1. Sobel continuous, Sobel continuous × (1 − confidence), Sobel continuous, 4 px material tolerance: every scope

Scopes: train 60; val without 084 (19); val 20; pooled 79 (train 60 + val without 084); the 42 in the pooled 79 (32 train
+ 9 val, n 41); the 38 in the pooled 79 (28 train + 10 val, n 38). The same scopes in the "against Sobel continuous"
table.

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
- Sobel continuous: arm registered for the weight screen (12 train images) (pipeline-study, 2026-12-12) and the
  loss-term screen (12 train images) (3d95598 2026-12-13 00:26); validation (val 20 / val without 084)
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
| discrete + confidence (derived) | 30.349913244650082 | n.c. | n.c. | | | | | | | | |
| Sobel continuous | 28.67 | 13.36 | 43.98 | | | | n.r. | n.r. | −1.6772700983227224 [−6.006264732590467, +2.0391928178273866] | −2.226720647773278 [−9.779709389867577, +4.312759603574205] / −1.1278195488721776 [−3.422216186854972, +0.9151327786642334] | none |
| Sobel soft step r0 0.3, k 8 | 27.92 | 10.73 | 45.11 | −0.75 [−1.85, +0.63] | −2.63 [−4.35, −0.96] | +1.13 [+0.00, +3.18] | −4.83 [−10.15, −0.27] | −6.28 [−15.95, +1.34] / −3.38 [−8.98, +2.76] | −2.429149797570851 [−6.025759424004204, +0.6414412864721903] | −4.8582995951417 [−11.08726249120338, +0.6090077166136901] / 0.0 [−3.0305910819218833, +3.4786405923675665] | none |
| Sobel soft step r0 0.3, k 16 | 27.52 | 9.92 | 45.11 | −1.16 [−2.69, +0.84] | −3.44 [−5.25, −1.72] | +1.13 [−1.51, +4.47] | −5.23 [−11.10, −0.26] | −7.09 [−16.94, +0.68] / −3.38 [−10.48, +4.24] | −2.834008097165988 [−6.6463224960386915, +0.5078071274226625] | −5.668016194331983 [−11.918722842954685, −0.17504601350422105] / 0.0 [−4.168432203389832, +4.8404413219869245] | none |
| Sobel soft step r0 0.5, k 8 | 27.30 | 11.74 | 42.86 | **−1.37 [−2.57, −0.28]** | −1.62 [−3.73, +0.23] | −1.13 [−2.67, +0.00] | −5.45 [−11.06, −0.70] | −5.26 [−14.86, +2.20] / −5.64 [−11.53, −0.41] | −3.050896471949102 [−6.992681084013767, +0.10681645360824671] | −3.8461538461538463 [−9.894736842105264, +1.4248971193415618] / −2.2556390977443606 [−5.534145805884938, +0.3664021164021146] | none |
| Sobel soft step r0 0.5, k 16 | 27.49 | 11.74 | 43.23 | −1.19 [−2.50, +0.05] | −1.62 [−4.96, +1.42] | −0.75 [−2.38, +0.61] | −5.26 [−10.40, −1.15] | −5.26 [−14.15, +1.37] / −5.26 [−10.92, +0.00] | −2.8629265471370644 [−6.352321935057277, −0.019146274535132925] | −3.8461538461538463 [−8.812542258282624, +0.916442048517516] / −1.8796992481202979 [−5.046677895642199, +0.5717201166180754] | none |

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
  d05f4ac. Overlap with the four step arms: Q3.
- Registration: reg. 888b9a8 2026-12-15 01:07 (scoring vs Sobel continuous and configuration 3; criterion) → result
  756c4bd 2026-12-15 01:37. The comparison against discrete + confidence was never registered or committed: derived
  here, post hoc.

### Q3. The four soft-step arms of the 08:08 deviation: overlap with the Sobel soft step grid (owner's ruling 8)

The deviation 9a6d23a (owner, 08:08; committed 2026-12-15 08:20) added four arms, each using the grid's step at r0 0.5,
k 8: R = clip(0.95 · σ(8(r − 0.5)) / σ(8 · 0.45), 0, 0.95), applied to the base arm's final registered R. No solve was
run here; nothing below is a result (no result for any of the four is committed at d05f4ac, whose only change is
pooled_rule.py gaining their rows, --check only).

| Arm (plain name) | Is it a grid setting? | Base R (pinned input manifest) | Builder and step | Configuration / weight manifest | Bundles (manifest SHA-256) | Solves shared with the grid |
|---|---|---|---|---|---|---|
| Sobel soft step r0 0.5, k 8 (e_step_r05_k08) | **Yes: the same arm.** Configuration parameters and param_hash unchanged (888b9a8); only reference.manifest_sha256 re-pinned | Sobel continuous's registered R (5c412c13…, as 888b9a8) | pipeline_weight_estep.py (the grid's builder) with `--set all80` (file 248266727edd…) | e_step_r05_k08.json 5f70e52a1542… at d05f4ac (git diff 756c4bd..d05f4ac: manifest_sha256 05a825c7… → 567286a2… only); re-pinned weight manifest over the 80 567286a2488d…, whose 12 screening entries equal the first manifest's (05a825c7…, kept as manifest_screen12.json); the 12 screening R files byte-identical (12 / 12) | screen12 d30dce51… (not rebuilt; 12 / 12 content hashes equal); new: val20 02e258bb9c9b…, train48 000a372bbd0b… | **Yes: the 12 screening solves (756c4bd) are reused** ("So the 12 screening solves (756c4bd) stand for these images", e8e29d5); new solves go to the same folder runs/e_step_r05_k08.g_none.r_frozen (val 20 via ready/estep_val.json 3bedc6420387…; 48 train via ready/step4.json ca0369e01b6b…). Harness arm files: 888b9a8's |
| cue fusion q02 + soft step (c_fuse_q02_step) | No | cue fusion q02's R (2f0ee818f5c8…) | pipeline_weight_cstep.py (c85e707, 3cb4260844de…): the step copied verbatim from pipeline_weight_estep.step @ 888b9a8; selfcheck: applied to Sobel continuous's R on the 12 it equals e_step_r05_k08's registered R bit for bit | config b1ceb7b73c41… (unpinned) → pinned a3877b8b…; weight manifest 6d90515c288d… | __all80 35dc0d0da57b… | None: different base R, bundles and run folder (<arm>.g_none.r_frozen); new harness arm files 48ca88b5… |
| combined refit q02 + soft step (c_fcomb_q02_step) | No | combined refit q02's R (3da02ed8…) | as above | config 1ff6a10c19ab… → 8fbc6ae6…; manifest b06787a7b801… | __all80 a2895944652e… | None; arm files b4207753… |
| combined refit q05 + soft step (c_fcomb_q05_step) | No | combined refit q05's R (bd2e1bb5…) | as above | config 623da7055b02… → 25b80e88…; manifest 6252fd86eb2b… | __all80 b42ab457e84c… | None; arm files fb7b5bfe… |

- The other three grid settings (r0 0.3 k 8, r0 0.3 k 16, r0 0.5 k 16) are not in the arm list and were not extended.
- Shared between the grid and the three cue-fusion-based step arms: the step function only (same r0, k and cap 0.95);
  their base relaxation differs (cue fusion / combined refit R, with up to 2.4–2.6 % of pixels above 0.95, against
  0.07 % for Sobel continuous, as stated in 9a6d23a), so the grid's 12-image result says nothing measured about them.
- Registration: the four arms and their scoring reg. 9a6d23a 2026-12-15 08:20 (values chosen on the grid, 756c4bd,
  before any result for these arms); extension ee71882 08:21; builder c85e707 08:22; builds e8e29d5 08:25 and f29d8cd
  08:30. Result: none committed at d05f4ac.

Sources (Q3):
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries 888b9a8, e7e33bb (the grid's build), 756c4bd, 9a6d23a,
  ee71882, c85e707, e8e29d5, f29d8cd)
- edge_pipeline/configs/pipeline_study/weights/e_step_r05_k08.json, c_fuse_q02_step.json @ d05f4ac, 2026-12-15
  (SHA-256 of e_step_r05_k08.json 5f70e52a1542… equals the e8e29d5 entry; c_fuse_q02_step params r0 0.5, k 8, top 0.95,
  base c_fuse_q02 2f0ee818…); git diff 756c4bd d05f4ac on e_step_r05_k08.json
- git show d05f4ac (training/tools/pooled_rule.py only)

### Q4. lstep_check

Not part of the Sobel family: it flags edges of configuration 3 and discrete + confidence (see L rows 18–19 and P).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (entries 00a702c, dcd06b7, 888b9a8, 756c4bd, 9a6d23a, e8e29d5;
  validation entry 87f7ae3)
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
  discrete + confidence equal Sobel continuous's on these 12. Derived values are copied at full float precision from the
  script output (round 2; round 1 had rounded them to 2 decimals); committed values stay at their stored precision.
- "n.c." = not computed (ER of discrete + confidence on screen12 alone not output by the script); "n.r." = Sobel
  continuous − configuration 3 on screen12 is not in estep tables (nearest: eval/estep/tables.md; e2_train covers 60).
- MISSING: any val or pooled result for the soft step (none committed at d05f4ac; nearest checked: DECISIONS @
  d05f4ac entries e8e29d5, f29d8cd). Breakdowns the 42 / the 38 for Q2 (not computed; 12 images only).

---

## R. Gloss

### R.1 Glossy vs non-glossy within the 42 (configuration 3; reflection-sizing; τ* 0.30; the 42 members: val without 084 = 9 val images (4 glossy / 5 non-glossy); train + val = all 42 (32 train + 10 val, 084 included; 17 / 25))

These use configuration 3's e2e solves (cap 40,000 iterations). CIs: image bootstrap, 10,000 resamples, seed 0 (registration 4c024cd). Glossy minus non-glossy, unpaired (different images).

| breakdown | glossy / non-glossy images | split error glossy vs non-glossy | Δsplit (glossy − non-glossy) [CI] | Δlong-range [CI] | Registration |
|---|---|---|---|---|---|
| val without 084 | 4 / 5 | 30.5 vs 41.8 | −11.3 [−31.7, +4.7] | +3.8 [−29.4, +38.1] | registered f669522 (2026-12-12 22:39, METRICS "follow-ups 1–4") → result bf3f69f (2026-12-12 22:51) |
| train + val pooled (descriptive; in-sample for train) | 17 / 25 | – | −1.2 [−10.4, +7.6] | +15.4 [+3.4, +27.9] | same |

(Split error = 100 × (ER_i + ER_m) / 2 = S.)

### R.2 Per arm within the 42, glossy and non-glossy separately (derived; paired against configuration 3 20k; pipeline-study CIs; the 42 members: val without 084 = 9 val images, val (20) = 10 val images, train = 32 train images, pooled 79 = 41 images (32 train + 9 val))

| breakdown | images | n | soft step + confidence − configuration 3: ΔS / Δlong-range | discrete + confidence − configuration 3: ΔS / Δlong-range | soft step + confidence − discrete + confidence: ΔS / Δlong-range |
|---|---|---|---|---|---|
| val without 084 | the 42, glossy | 4 | +1.0992825734783587 [−0.2702702702702702, +1.914996767937943] / +4.878048780487809 [+0.0, +10.810810810810807] | +0.046285582041186046 [−1.9779742066367199, +1.774622892635314] / +4.878048780487809 [+0.0, +10.810810810810807] | +1.0529969914371726 [+0.0, +2.3634039032828085] / +0.0 [+0.0, +0.0] |
| val without 084 | the 42, non-glossy | 5 | +1.1607142857142918 [−4.1304819800260475, +5.126015166529867] / +2.89855072463768 [−1.5879416282642034, +7.246376811594196] | −0.5932539682539613 [−3.752300331247696, +1.9083969465648778] / +1.4492753623188364 [+0.0, +4.225352112676056] | +1.753968253968253 [−0.8274302041788246, +4.9320837772860155] / +1.4492753623188435 [−3.125, +5.797101449275367] |
| val (20) | the 42, non-glossy (084 included) | 6 | +0.1806265984654729 [−3.0484635376853717, +4.334381551362689] / +2.3809523809523867 [−2.469907407407411, +6.0240963855421725] | −0.8375959079283888 [−2.9247315000590106, +1.2029447480267166] / +2.3809523809523867 [+0.0, +4.705882352941174] | +1.0182225063938617 [−0.5183993462550092, +3.840044089995459] / +0.0 [−4.761904761904763, +4.761904761904759] |
| train | the 42, glossy | 13 | −3.334516094245167 [−7.913850650312311, +0.8962204932838964] / −3.7837837837837895 [−8.025223499361429, +0.0] | −2.9424656390561594 [−6.546788862305507, +0.27800781762992566] / −2.702702702702709 [−7.692307692307686, +1.546998974469691] | −0.3920504551890076 [−2.4027107085049724, +1.6889476122197509] / −1.0810810810810807 [−3.030303030303031, +1.1049723756906076] |
| train | the 42, non-glossy | 19 | −3.2177162902009613 [−6.232079601965714, −0.438282158417021] / −1.9920318725099584 [−5.166051660516601, +1.310924863414723] | −2.1686391502475146 [−4.405320738168921, −0.10027768411741567] / −1.5936254980079667 [−4.347826086956523, +1.4197434292866022] | −1.0490771399534466 [−2.6292523602680493, +0.8009869096911267] / −0.3984063745019917 [−2.5927128427128383, +2.0242914979757067] |
| pooled 79 | the 42, glossy | 17 | −2.695723207462642 [−6.756800547550983, +1.1217072925395686] / −2.212389380530965 [−6.220843301435406, +1.3336322869955164] | −2.559073643950711 [−5.6746613904308285, +0.05292303537469145] / −1.3274336283185804 [−5.79710144927536, +2.420095457537852] | −0.1366495635119307 [−1.9502314915510994, +1.7482258925670056] / −0.8849557522123845 [−2.4392732702837288, +0.9134524335584842] |
| pooled 79 | the 42, non-glossy | 24 | −2.2784689276324457 [−4.954355267993789, +0.1672801156784304] / −0.9375 [−3.7689422832443418, +1.8634991582980185] | −1.8287421235844405 [−3.6495723494341754, −0.023838597289650067] / −0.9375 [−3.3112582781456936, +1.2821543408360079] | −0.44972680404800514 [−1.9421435241033769, +1.1350009784245865] / +0.0 [−2.0409904576164952, +2.1808557242990654] |

Registration: val 42-glossy / 42-non-glossy (with 084) ΔS against configuration 3 are stored in the validation tables (eval/stage6/tables.md; registered b3547d2 → 87f7ae3). Train glossy (13) equals the weight re-rank (60 train images) glossy scope (all glossy images are in the 42; 7c7e506 → febbf31). The remaining cells are derived here and not registered. All R.2 cells are given at full precision from R_gloss_by_arm.py; the cells that are also stored (val 42-glossy and 42-non-glossy soft step + confidence − configuration 3 ΔS; train glossy) round to the stored 2-decimal values.

### R.2b Glossy minus non-glossy within the 42, each arm separately (derived by R_gloss_diff_by_arm.py, not the original analysis; members: val without 084 = 9 val images (4 / 5); val (20) = 10 val images (4 / 6, 084 non-glossy); train = 32 train images (13 / 19); train + val = all 42 (32 train + 10 val; 17 / 25); pooled 79 = 41 images (32 train + 9 val; 17 / 24))

Unpaired, the reflection session's method: one image bootstrap over the scope's images (sorted), 10,000 resamples, numpy default_rng(0), percentile 2.5 / 97.5 over finite resamples. Points; τ* 0.30. Resamples with no glossy or no non-glossy image are dropped: 64 of 10,000 on val without 084, 66 on val (20), none elsewhere. Values at full precision from the script output.

| arm | scope | glossy / non-glossy images | split error glossy / non-glossy | Δsplit glossy − non-glossy [CI] | long-range glossy / non-glossy | Δlong-range [CI] |
|---|---|---|---|---|---|---|
| configuration 3 (40k, reflection session) | val without 084 | 4 / 5 | 30.52823420504513 / 41.78174603174603 | −11.253511826700901 [−31.704240081244166, +4.7201968488155694] | 41.46341463414634 / 37.68115942028986 | +3.7822552138564802 [−29.406101336555164, +38.10564435564436] |
| configuration 3 (40k, reflection session) | val (20) | 4 / 6 | 30.52823420504513 / 40.123081841432224 | −9.594847636387094 [−30.46269438754222, +5.453243086802659] | 41.46341463414634 / 39.285714285714285 | +2.1777003484320545 [−31.63890432410588, +35.681645087585686] |
| configuration 3 (40k, reflection session) | train | 13 / 19 | 36.37389855390085 / 35.30964167458938 | +1.064256879311472 [−9.745781066638992, +11.257974132393544] | 46.48648648648649 / 27.091633466135455 | +19.394853020351036 [+5.654413989495892, +33.545579906754] |
| configuration 3 (40k, reflection session) | train + val (all 42; descriptive) | 17 / 25 | 35.46551825821372 / 36.675911027388594 | −1.2103927691748737 [−10.404414712541213, +7.589857825567376] | 45.57522123893805 / 30.149253731343283 | +15.425967507594766 [+3.4141053727637716, +27.931838369006307] |
| configuration 3 (40k, reflection session) | pooled 79 (41 of the 42) | 17 / 24 | 35.46551825821372 / 36.706666862506054 | −1.2411486042923343 [−10.711330945326289, +7.896387555454046] | 45.57522123893805 / 29.375 | +16.20022123893805 [+3.9817117507545112, +28.59437712418818] |
| configuration 3 (20k) | val without 084 | 4 / 5 | 30.52823420504513 / 40.8015873015873 | −10.273353096542166 [−30.793420289315655, +5.619861408466435] | 41.46341463414634 / 37.68115942028986 | +3.7822552138564802 [−29.406101336555164, +38.10564435564436] |
| configuration 3 (20k) | val (20) | 4 / 6 | 30.52823420504513 / 39.721867007672635 | −9.193632802627505 [−29.900761924625247, +5.727050071474287] | 41.46341463414634 / 39.285714285714285 | +2.1777003484320545 [−31.63890432410588, +35.681645087585686] |
| configuration 3 (20k) | train | 13 / 19 | 36.43321053492102 / 35.30964167458938 | +1.1235688603316376 [−9.748842540403954, +11.352889545841233] | 45.94594594594595 / 27.091633466135455 | +18.854312479810496 [+5.141295199921546, +33.130985156708086] |
| configuration 3 (20k) | train + val (all 42; descriptive) | 17 / 25 | 35.517655901592235 / 36.554687806600995 | −1.0370319050087602 [−10.297388049911003, +7.7553436499602855] | 45.13274336283185 / 30.149253731343283 | +14.98348963148857 [+2.960276090122046, +27.560375824510466] |
| configuration 3 (20k) | pooled 79 (41 of the 42) | 17 / 24 | 35.517655901592235 / 36.4947013204471 | −0.9770454188548641 [−10.513594308127283, +8.109715792162516] | 45.13274336283185 / 29.375 | +15.757743362831853 [+3.4149935277754877, +28.23709117469912] |
| soft step + confidence | val without 084 | 4 / 5 | 31.62751677852349 / 41.96230158730159 | −10.3347848087781 [−32.61964068035637, +6.81268069873186] | 46.34146341463415 / 40.57971014492754 | +5.76175326970661 [−32.998565279770446, +46.94228006189213] |
| soft step + confidence | val (20) | 4 / 6 | 31.62751677852349 / 39.90249360613811 | −8.27497682761462 [−30.75617802297913, +7.103772692996719] | 46.34146341463415 / 41.66666666666667 | +4.674796747967477 [−33.92083333333333, +45.29002974493479] |
| soft step + confidence | train | 13 / 19 | 33.09869444067585 / 32.09192538438842 | +1.0067690562874319 [−10.84753312172365, +11.235486812851532] | 42.16216216216216 / 25.099601593625497 | +17.062560568536664 [+2.667104140163912, +31.637807652436702] |
| soft step + confidence | train + val (all 42; descriptive) | 17 / 25 | 32.82193269412959 / 34.34127389034967 | −1.5193411962200756 [−11.41399785200824, +7.505115815721895] | 42.92035398230089 / 29.253731343283583 | +13.666622639017305 [+0.4202844126355446, +26.97997930203811] |
| soft step + confidence | pooled 79 (41 of the 42) | 17 / 24 | 32.82193269412959 / 34.21623239281465 | −1.3942996986850602 [−11.527793595709701, +7.8269872621891965] | 42.92035398230089 / 28.4375 | +14.482853982300888 [+1.0210570923608642, +28.039284055312297] |
| discrete + confidence | val without 084 | 4 / 5 | 30.574519787086317 / 40.208333333333336 | −9.63381354624702 [−31.207039544569053, +5.658517263459938] | 46.34146341463415 / 39.130434782608695 | +7.211028632025453 [−28.71601654846336, +46.73763736263736] |
| discrete + confidence | val (20) | 4 / 6 | 30.574519787086317 / 38.88427109974425 | −8.30975131265793 [−30.65136158279395, +5.460451441749458] | 46.34146341463415 / 41.66666666666667 | +4.674796747967477 [−32.40659777424484, +44.044071239465715] |
| discrete + confidence | train | 13 / 19 | 33.49074489586486 / 33.141002524341864 | +0.3497423715229928 [−11.811042982139332, +11.07540735963691] | 43.24324324324324 / 25.49800796812749 | +17.745235275115753 [+2.9301025644680756, +32.742426918252185] |
| discrete + confidence | train + val (all 42; descriptive) | 17 / 25 | 32.958582257641524 / 34.774930340253526 | −1.8163480826120022 [−11.863378908077756, +7.349466073669363] | 43.80530973451327 / 29.55223880597015 | +14.253070928543124 [+1.1484426150260418, +27.601959828440833] |
| discrete + confidence | pooled 79 (41 of the 42) | 17 / 24 | 32.958582257641524 / 34.66595919686266 | −1.7073769392211346 [−12.093607626848192, +7.678624619210253] | 43.80530973451327 / 28.4375 | +15.367809734513273 [+2.1562463335060893, +28.700149061891924] |

Registration: only configuration 3 (40k) on val without 084 and train + val is registered (f669522 → bf3f69f; equal to R.1). Every other row is derived here (2026-12-15) and not registered. Soft step + confidence train rows use the loss-term check (60 train images) d_long solves (40k on amir_adnan_096), as the pooled rule does.

### R.3 Long-range (d_R) failure rate by region group in configuration 3's material term (the 42's d pairs; members: all 42 = 32 train + 10 val, 084 included, 17 glossy / 25 non-glossy; τ* 0.30)

| arm | images | same group: fail / eligible (%) | different groups: fail / eligible (%) | no group: fail / eligible | share of long-range failures across groups | Registration |
|---|---|---|---|---|---|---|
| configuration 3 (40k; reflection session) | glossy (17) | 0 / 49 (0.0 %) | 98 / 172 (57.0 %) | 5 / 5 | 98 / 103 (95.14563106796116 %) (derived) | rates: registered f669522 (addition to follow-up 3, "registered before computing it") → bf3f69f |
| configuration 3 (40k) | non-glossy of the 42 (25) | 2 / 127 (1.6 %) | 93 / 200 (46.5 %) | 6 / 8 | 93 / 101 (92.07920792079207 %) (derived) | same |
| configuration 3 (20k) | glossy | 0 / 49 (0.0 %) | 97 / 172 (56.395348837209305 %) | 5 / 5 | 97 / 102 (95.09803921568627 %) | derived, not registered |
| configuration 3 (20k) | non-glossy of the 42 | 2 / 127 (1.5748031496062993 %) | 93 / 200 (46.5 %) | 6 / 8 | 93 / 101 (92.07920792079207 %) | derived |
| soft step + confidence | glossy | 0 / 49 (0.0 %) | 92 / 172 (53.48837209302326 %) | 5 / 5 | 92 / 97 (94.84536082474227 %) | derived |
| soft step + confidence | non-glossy of the 42 | 3 / 127 (2.3622047244094486 %) | 88 / 200 (44.0 %) | 7 / 8 | 88 / 98 (89.79591836734694 %) | derived |
| discrete + confidence | glossy | 0 / 49 (0.0 %) | 94 / 172 (54.651162790697676 %) | 5 / 5 | 94 / 99 (94.94949494949495 %) | derived |
| discrete + confidence | non-glossy of the 42 | 3 / 127 (2.3622047244094486 %) | 89 / 200 (44.5 %) | 7 / 8 | 89 / 99 (89.8989898989899 %) | derived |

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
- derived: codebase-report/scripts/report_tables/R_region_groups_by_arm.py (R.3). It reproduces bf3f69f's 0 / 49, 57.0 %, 2 / 127 and 46.5 % from the csv. Inputs: longrange_d_pairs.csv f23284051a3efbc6f15de9ef7786911379ced90f9ee897ae72434394f5d3bc4f, plus the three rows.json files listed in item I. Soft step + confidence and discrete + confidence use frozen regions, i.e. configuration 3's groups (validation registration: "regions as configuration 3's").
- derived: codebase-report/scripts/report_tables/R_gloss_by_arm.py (R.2). Same inputs and bootstrap as I_pooled_splits.py. Gate: it reproduces the stored val 42-glossy (+1.10 [−0.27, +1.91]) and 42-non-glossy (+0.18 [−3.05, +4.33]) ΔS.
- Two configuration 3 solves, both legitimate and both kept: the reflection session (R.1, R.3 first rows, R.4, R.2b first block) used the e2e solves (e2e_cfg3, cap 40,000 iterations); the pipeline study (R.2, R.2b, R.3 other rows, items I and J) used the 20,000-iteration snapshot (train) and batch (val) solves. Size of the difference, same method on both: R.3 glossy different-group long-range failures 98 vs 97 of 172 (one pair; 57.0 % vs 56.4 %), non-glossy identical (93 / 200). R.2b Δsplit (glossy − non-glossy): val without 084 −11.253511826700901 (40k) vs −10.273353096542166 (20k), a difference of 0.980158730158735 points (non-glossy split error 41.78174603174603 vs 40.8015873015873; glossy 30.52823420504513 both); train + val (42) −1.2103927691748737 vs −1.0370319050087602, 0.1733608641661135 points. Δlong-range: val without 084 +3.7822552138564802 both; train + val +15.425967507594766 vs +14.98348963148857, 0.442477876106196 points. R.3 glossy cross-group rate 56.97674418604651 % vs 56.395348837209305 %.
- derived: codebase-report/scripts/report_tables/R_gloss_diff_by_arm.py (R.2b). The per-arm glossy − non-glossy CIs come from this script, not from the original analysis, which reported configuration 3 at 40k only. Method copied from reflection_followups.py / reflection_sizing.py @ a99ebab (counts_matrix, ci). Gate: on the reflection session's own rows it reproduces followups.json exactly at full precision (val without 084 Δsplit −11.253511826700901 [−31.704240081244166, 4.7201968488155694], Δlong-range 3.7822552138564802 [−29.406101336555164, 38.10564435564436]; train + val Δsplit −1.2103927691748737 [−10.404414712541213, 7.589857825567376], Δlong-range 15.425967507594766 [3.4141053727637716, 27.931838369006307]). Inputs (SHA-256): rows_cfg3.json 478eee4558f28ae65ffa7e6e52063a15b776c4f0c7b95eb86e49d66a815f47aa (prefix in DECISIONS @ a99ebab), glossy_images.csv dcf054038fc455930e91… (prefix recorded there), followups.json 843822e20f2dceefbea3c352830e49dfcb90e855658ad02f0d7efa7c5681bf56 (prefix in bf3f69f), plus the pipeline-study rows / results listed in item I. Its glossy list equals the reflection session's 17.
- MISSING: CIs for the per-arm region-group rates (R.3). Not stored; nearest file followups.json @ a99ebab (configuration 3 at 40k only).
- Inconsistencies: none found.

## S. taiwei_cui_084 (ISD diagnostic; recomputed outputs in report/derived/isd084/)

All values in S marked as from the diagnostic are **recomputed (committed script)**: illumination_edge/report_assets/isd084_diag.py @ b1e375d, re-run on 2026-12-15 into report/derived/isd084/ (owner ruling: accepted as a recomputation), with outputs byte-identical to the uncommitted originals.

Shadow-step angle to the image's estimated ISD, by surface, against the other 19 val images. θ = angle between Δ = P_lit − P_dark (per-channel median log patch values) and n̂ (the normalised mean of the bundle ISD at both patches); 0° = the step lies along the ISD.

Recomputed (committed script):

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

**Red-channel log excess**, recomputed (committed script) (dark-end residual after the ISD step: P_dark minus its prediction P_lit − (Δ·n̂) n̂; red excess = res_R − mean(res_G, res_B); median, IQR):

| set | pairs | dark/lit ratio R / G / B | pairs with ratio_R > ratio_G | residual R / G / B (median, log) | red excess (median, IQR) |
|---|---|---|---|---|---|
| 084: the line | 51 | 0.190 / 0.118 / 0.163 | 51 | +0.383 / −0.196 / −0.242 | +0.609 (+0.514 to +0.693) |
| 084: blue wall | 39 | 0.115 / 0.105 / 0.159 | 24 | +0.148 / −0.072 / −0.139 | +0.243 (+0.119 to +0.355) |
| 084: stone stairs | 7 | 0.152 / 0.201 / 0.300 | 0 | −0.027 / +0.016 / +0.046 | −0.047 (−0.110 to −0.031) |
| other 19 val images, pooled | 467 | 0.178 / 0.204 / 0.257 | 80 | −0.002 / +0.002 / −0.002 | −0.003 (−0.065 to +0.066) |

With the image's 0.1st-percentile DN (205 / 274 / 445) subtracted as a pedestal, ratio_R > ratio_G on: the line 48 of 51; lower rail band 0 of 33; wall cast shadow 3 of 6; steps 0 of 7; blue wall 3 of 39 (pedestal-subtracted wall ratios 0.077 / 0.095 / 0.150). The README says that whether the pedestal is a true offset or real dark content "is not known from the image alone".

**What was checked, and how**, recomputed (committed script). No verdict text exists in any DECISIONS entry; these are the script's checks and their outcomes:

| possible cause | check | outcome |
|---|---|---|
| wrong patch statistic | Δ recomputed with the evaluator's own statistic (median log over valid pixels), gated against pairs_full.json stored patch medians on every val shadow pair | max abs diff 0.0e+00 |
| wrong surface assignment | patch colour per pair (blue paint if log B − log R ≥ 0.8) | the line, lower rail band and wall cast shadow: both ends on blue paint for all 51 / 33 / 6 pairs; steps: lit 0 / 7, dark 3 / 7 |
| blue clipping on the lit wall | lit wall patches with blue ≥ 65,000 DN (evaluator saturation) or ≥ 64,224 | 0 of 39 and 0 of 39; largest lit-patch blue 50,259 DN. Whole image: 75 of 541,013 blue-paint pixels ≥ 65,000 (167 ≥ 64,224) |
| noise floor on the dark side | per-channel median DN / noise SD (1.4826 · MAD of horizontal neighbour differences / √2) | dark side R / G / B 16.4 / 78.6 / 75.0; lit side 29.9 / 79.9 / 56.8 |
| sky-only shading | sky-only shading predicts ratio_R ≤ ratio_G ≤ ratio_B | violated on the line (51 / 51; 48 / 51 after pedestal) and on 24 / 39 wall pairs raw (3 / 39 after pedestal); holds on the stairs (0 / 7) |

**Shadow-pair failures per arm on 084, by pair group** (τ 0.30; every 084 shadow pair is eligible; recomputed (committed script): counts from report/derived/isd084/pairs.csv, whose eligibility and fail flags are the validation rows.json flags for configuration 3 (20k batch), discrete + confidence and soft step + confidence as scored in the validation):

| pair group | eligible shadow pairs | configuration 3 | discrete + confidence | soft step + confidence |
|---|---|---|---|---|
| the line (upper rail line) | 51 | 48 | 51 | 51 |
| blue wall (lower rail band + wall cast shadow) | 39 | 7 | 12 | 16 |
| lower rail band (part of the wall) | 33 | 6 | 7 | 11 |
| wall cast shadow (part of the wall) | 6 | 1 | 5 | 5 |
| stone stairs (steps) | 7 | 0 | 0 | 0 |
| all shadow pairs on 084 | 97 | 55 | 63 | 67 |

Self-checks (S_isd084_commit.py): the line row equals numbers.json line_failures; the 084 totals equal DECISIONS df8e584 by subtraction (121 − 66, 137 − 74, 159 − 92); 97 eligible = 563 − 466.

Pair-level recall at ρ 0.5 on 084 (of 97; d807f41): configuration 3 92, discrete + confidence 76, soft step + confidence 55 (57 %). Also on 084: 13 of soft step + confidence's 55 newly failing val shadow pairs (d807f41; J.0). Validation ΔER_i against configuration 3 on 084: soft step + confidence +12.37, discrete + confidence +8.25 (item I).

Registration: none. The diagnostic is report-only, with no registration and no DECISIONS entry (script b1e375d, 2026-12-14 14:51).

Sources:
- illumination_edge/report_assets/isd084_diag.py @ b1e375d, 2026-12-14 (blob 522ff04c5b5f188051b11a70aec791ebda79c400, SHA-256 037736e552b5f63de7aac3f731d4930fc055119056d26247c64484a3919bb03c; identical at 4b68b92) with ra_common.py @ b1e375d (last change 4f651ec, 2026-12-12; SHA-256 4ed01975dd740626153a8e14e05b2985d7bfd9db7f4cf55aa4700799982cdbf2): definitions (docstring) and the computation.
- report/derived/isd084/{README.md, numbers.json, pairs.csv} (to be committed on report-assets): the recomputed outputs. report/derived/isd084/manifest.json and MANIFEST.md give the script @ hash, every input's path and SHA-256 (the 20 val raw images, the 20 ISD maps = configuration 3 batch bundles, the 20 configuration 3 20k batch solves, the 20 pair files from tag annotations-v1.1 at 90e30b7, validation results.json / rows.json, review/val_pairs/pairs_full.json) and the match against the originals.
- Originals (not modified): <Project>/report_assets/review/isd084/README.md (mtime 2026-12-14 14:51, SHA-256 b30c8a874effac7f56c95c875d8eb6521c49385cbfc5af7c2fde4f80bab65cf6), numbers.json (e1e4bd15017691ebbaae9df2f37e0929a31c02a5445b64fcf1ea4efa8bd1155f), pairs.csv (18ff414ec75288bda027836ef20d26666a0f976be9d9ca6cf26daa041cfbb93c): the recomputed files have the same SHA-256.
- illumination_edge/DECISIONS.md @ 4b68b92: df8e584 (val failing shadow counts per arm, for the 084 subtraction). @ d05f4ac: d807f41 (recall on 084: 55 / 76 / 92 of 97; 13 newly failing).

Notes:
- recomputed (committed script): codebase-report/scripts/report_tables/S_isd084_commit.py extracts isd084_diag.py and ra_common.py @ b1e375d, runs them unchanged with DEST redirected to report/derived/isd084/ (the diagnostic's report_assets/sources bookkeeping write disabled), hashes every input, compares the outputs with the originals, derives the per-group failures above and writes manifest.json / MANIFEST.md. All three outputs IDENTICAL; diagnostic mismatches: none (patch-median gate max |Δ| 0.0e+00; group counts 51 / 33 / 6 / 7 as registered in check084_groups.py). The round-1 S_isd084_rerun.py (scratch re-run) gave the same hashes. Values are copied at the README's printed precision; numbers.json holds full precision.
- The configuration 3 solves (batch_cfg3/<image>/<image>_optimum.npz) are recorded in the manifest for provenance. The diagnostic itself does not read them; configuration 3's result enters only through the validation rows.json fail flags.
- No DECISIONS entry or owner verdict exists for this diagnostic (`git log --all -S isd084` finds only b1e375d, a code-only commit). The "checked" table reports the script's checks, not a ruling on what was ruled out.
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

### U1b. Guard lower bounds and ΔS against configuration 3 by scope, every arm of the 01:10 rule (derived; owner ruling 4d)
Paired image bootstrap by image, B 2000, numpy default_rng(0), percentile 95% CI, ratio of per-image sums, as
pipeline_eval @ d05f4ac. Guard columns: the lower bound (LB) of the paired 95% CI of the worsening (arm − configuration
3), in points; the tolerance margin is 0.5 (blocked if LB > 0.5); every derived value at full precision (shortest float repr). Each
arm is guarded as its kind: weights (leak + six continuous errors) for every arm; regions (split + six continuous
errors, and long-range must improve, CI upper bound < 0) for the region candidate, on every scope. Rows from the same
evaluations as the rule (pooled_rule.py ARMS). Self-check before any new value: all 12 stored pooled S, ΔS [CI] and
blocked-by lists, configuration 3's pooled S, the stored per-split S and blocked-by lists, and the pick's closest guard
(mean E i +1.49 [+0.24, +2.83]) are reproduced exactly. The validation entry's val-without-084 values (Sobel continuous
+0.40 [−2.04, +2.91]; mixed loss +2.62 [+0.54, +4.79]; candidate regions −0.78 [−3.31, +1.87]) and the weight re-rank's
train values are also reproduced. Members of the 42 / the 38 are as each evaluation scopes them (train evaluations: train
members; val evaluations: val members; the pooled 79: both, without 084); n is in each caption.

**U1b-1. train (60 images; train evaluations).** Configuration 3 S 36.839652746760656.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 32.243579312072036 | -4.59607343468862 [-6.885547076941621, -2.334306776448528] | -2.422609547695047 | +0.1586059101756332 | -7.296966022825205 | -0.8510758670821414 | -2.852201364282234 | -0.3499080980244354 | -10.09544717182175 | -1.9089574155653461 [-4.091037493579865, +0.430833014387828] | none |
| discrete + confidence | weights | 33.940013757174334 | -2.8996389895863217 [-4.611090392334812, -1.306414473895251] | -3.210298595838267 | -0.24651411080498825 | -5.083098941054815 | -0.9556682208804809 | -2.3199823436610156 | -0.6855481254393111 | -6.210084496668419 | -1.9089574155653461 [-3.9441195509028817, +0.0] | none |
| Sobel continuous | weights | 33.17608375256937 | -3.6635689941912872 [-5.982341267477286, -1.5001537835897494] | -2.291734860883796 | +0.7770727696216084 (blocked) | -7.901036623544368 | -0.8136449261022466 | -1.4516637409417374 | +0.09470329221731817 | -10.02250842136916 | +0.2936857562408246 [-2.0117119470567753, +2.549385178655304] | mean E i |
| soft step + confidence, mixed loss | weights | 33.46335998208797 | -3.3762927646726837 [-5.673524661369782, -1.0468925071335338] | -3.103841316094931 | -2.098511228727033 | -3.1642765671634785 | -1.676545054156606 | -3.8622426470191207 | -1.8043652625888025 | -3.2716361102001636 | -2.0558002936857553 [-4.482262406760298, +0.44860061106309773] | none |
| soft step + confidence, candidate regions | regions | 31.149872411441077 | -5.689780335319579 [-8.229040160872724, -3.1657769061079066] | -8.229040160872724 | +1.3844122701590724 (blocked) | -13.215343296017512 | -0.7350805312650234 | -1.325119013395621 | +0.5006286724622754 (blocked) | -13.316516497124656 | +1.6152716593245242 [-1.7863886491152343, +5.286706511997774] | mean E i, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 33.66442304696021 | -3.175229699800447 [-5.007463573868073, -1.544618167453436] | -2.964468747906478 | +0.016845219779829394 | -5.785577550555944 | -0.9695688068551301 | -2.1884786401968053 | -0.4931247031703092 | -6.906376450005903 | -1.6152716593245215 [-3.830054370030485, +0.44251060375975326] | none |
| + level control | weights | 32.67295722695991 | -4.166695519800747 [-6.099768185643297, -2.420629384314781] | -2.7724147414741473 | +0.4414472243805565 | -6.5943405092822305 | -0.9096755231178637 | -2.250392746312693 | -0.2639055200393554 | -8.228801883050227 | -1.468428781204112 [-3.5613695090439297, +0.7763975155279546] | none |
| cue fusion q02 | weights | 33.621648275679 | -3.218004471081656 [-5.061399827647718, -1.624804509438731] | -3.0920121334681494 | -0.14454101541858236 | -6.095778880837828 | -0.982732155783135 | -2.4685987809737746 | -0.5905938256687645 | -8.038608691548868 | -1.1747430249632873 [-3.350150900273964, +1.0450121381046558] | none |
| cue fusion q05 | weights | 33.10020000992547 | -3.739452736835183 [-5.651704528472309, -2.0638266823240903] | -3.0758549438883835 | +0.15444014907455456 | -6.591647191617862 | -0.857309220156275 | -2.3812379657391864 | -0.36932676965582256 | -8.908790179189923 | -0.8810572687224683 [-2.90810439107561, +1.3009043063109174] | none |
| cue fusion q10 | weights | 32.983792040459015 | -3.855860706301641 [-5.912886539841282, -2.0953172025590803] | -3.016084566836783 | +0.42713467366315705 | -6.865132729724523 | -0.8029247123728424 | -2.436297317980207 | -0.1915709524994671 | -9.348659937502692 | -1.0279001468428806 [-3.0036855036855026, +1.019222977535676] | none |
| combined refit q02 | weights | 33.38231152844284 | -3.457341218317815 [-5.250151891746799, -1.8265248051924474] | -2.9990159283459694 | +0.2241443230968259 | -6.439761017684746 | -0.866912152468263 | -1.949837632042957 | -0.38088462115644495 | -8.278640119818196 | -0.734214390602056 [-2.932875239160576, +1.5106363526805946] | none |
| combined refit q05 | weights | 33.09317427177575 | -3.7464784749849045 [-5.536627341156059, -2.1004626567174833] | -2.9764125799573566 | +0.5314914082109483 (blocked) | -6.717436286036564 | -0.9974029768891012 | -2.1232442026731784 | -0.1716307413549194 | -8.672833588763103 | -0.734214390602056 [-2.8697833550682192, +1.6047315949710519] | mean E i |

**U1b-2. val without taiwei_cui_084 (19 images; the decision scope).** Configuration 3 S 34.343988503291705.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 35.776222010758744 | +1.4322335074670391 [-0.5475856305087261, +3.335956852376582] | -2.684563758389262 | +1.1651617122003108 (blocked) | -6.724561616541942 | -1.1547581536867446 | -0.09481433193054603 | +0.7339571103209951 (blocked) | -7.745200752537654 | +0.9569377990430616 [-2.4878731343283578, +3.8967405143875706] | mean E i, leaked fraction i |
| discrete + confidence | weights | 34.184258054492844 | -0.1597304487988609 [-1.4217294770277267, +1.0232480046290036] | -2.2060858476231826 | -0.33673854858382907 | -5.518924012035582 | -0.7786139264624324 | +0.9482454431456497 (blocked) | -0.2237603884751192 | -5.816788998141006 | +1.4354066985645897 [-1.578947368421052, +3.947694111516414] | mean E d_R |
| Sobel continuous | weights | 34.74647039403414 | +0.4024818907424361 [-2.0353808282605947, +2.9111690500997582] | -3.1578947368421053 | -0.44043012075113563 | -8.99316049862285 | -1.3459358485384647 | +0.5861920766006649 (blocked) | -0.6406835832506416 | -10.913510167131616 | +1.9138755980861233 [-2.2224702380952412, +6.194690265486724] | mean E d_R |
| soft step + confidence, mixed loss | weights | 36.965704076282215 | +2.62171557299051 [+0.5387235847777461, +4.789768025209497] | -2.2015769685998747 | -0.5638105830651224 | -2.254769560560942 | -1.6425847456550835 | -1.4655058115834987 | -0.48889956812165025 | -1.0248031290213866 | -0.4784688995215336 [-3.3984726497750453, +2.0833333333333313] | none |
| soft step + confidence, candidate regions | regions | 33.56864039772397 | -0.7753481055677369 [-3.3057901386265174, +1.8743007524257178] | -3.3057901386265174 | +2.577828198216024 (blocked) | -23.548466726580294 | -1.315245176389033 | +0.2804969723895566 | +1.4824748776730081 (blocked) | -18.243253334216526 | +3.8277511961722466 [-2.4393232902917283, +10.90068935803533] | mean E i, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 35.1440972559377 | +0.8001087526459969 [-0.8481684884079945, +2.8211255089647054] | -1.0909090909090904 | -0.05101967879894357 | -5.707040780120818 | -1.0524914492260824 | +1.1720200301623038 (blocked) | +0.06583619499303307 | -5.941021163415897 | +2.3923444976076516 [-0.9438497822931784, +4.977941176470584] | mean E d_R |
| + level control | weights | 34.88872273901307 | +0.5447342357213643 [-1.8098592413184924, +3.0909018587729995] | -2.2060858476231826 | +0.49856370525365906 | -7.369845757154006 | -0.9244072945913778 | +0.7628647635534 (blocked) | +0.3150708166953116 | -7.496120006823695 | +1.9138755980861233 [-1.8266934774412467, +5.392488076311607] | mean E d_R |
| cue fusion q02 | weights | 33.38075078165964 | -0.963237721632062 [-3.05354366358505, +0.7954905783468879] | -2.2060858476231826 | -0.06907552123145289 | -6.591694108415518 | -1.1108855565984108 | +0.6884075103974509 (blocked) | -0.03290808818503105 | -7.187070984090568 | +0.47846889952152805 [-3.4191176470588225, +4.145617443868734] | mean E d_R |
| cue fusion q05 | weights | 33.041384265822536 | -1.3026042374691684 [-3.5586164315835314, +0.446465035184834] | -2.2060858476231826 | -0.05303895397317847 | -7.082649589367581 | -1.097059717876084 | +1.2850493808792884 (blocked) | -0.017038558958938178 | -7.427993435791865 | +1.9138755980861233 [-1.5550177256613034, +5.09282879818594] | mean E d_R |
| cue fusion q10 | weights | 33.673509020643586 | -0.6704794826481191 [-3.3782592404778473, +1.671660054057504] | -1.7730496453900706 | +0.3926889487814861 | -7.841462301137925 | -1.1330159260053696 | +1.6752545305132218 (blocked) | +0.19435145139678606 | -7.8529968739448455 | +1.9138755980861233 [-1.980198019801982, +5.473320895522387] | mean E d_R |
| combined refit q02 | weights | 33.49969898821199 | -0.8442895150797156 [-2.585177446853786, +0.7026221583865999] | -2.2060858476231826 | -0.14560494948792346 | -7.0336426765444715 | -1.1705062506613322 | +1.419783434942933 (blocked) | -0.23056872925805838 | -7.7438658887587595 | +1.4354066985645897 [-1.914105631210896, +4.663819624352328] | mean E d_R |
| combined refit q05 | weights | 33.47639484978541 | -0.8675936535062974 [-3.34780156352676, +1.0558203924117067] | -2.2060858476231826 | +0.05004946696543114 | -8.278164251303007 | -1.0559327063719859 | +1.9267153463603102 (blocked) | -0.10172007221508882 | -9.837701270667733 | +3.349282296650713 [-0.9616545893719828, +7.37412527735108] | mean E d_R |

**U1b-3. val (20 images).** Configuration 3 S 35.27251870391302.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 36.27987243662199 | +1.007353732708971 [-0.8170639584347367, +2.8594761986585326] | -2.5078369905956106 | +2.2531755386383376 (blocked) | -7.637457753713256 | -1.0349691091575883 | -0.21863461154617778 | +1.4604481089705887 (blocked) | -13.400135687006854 | +0.8928571428571452 [-2.28310502283105, +3.7815126050420145] | mean E i, leaked fraction i |
| discrete + confidence | weights | 34.98893239679208 | -0.2835863071209417 [-1.3452473099278235, +0.7364589877816619] | -2.0763047866205304 | +0.10802390789982295 | -5.888339972363204 | -0.7114479650659761 | +0.8681434228232026 (blocked) | +0.12900208941890426 | -9.805135761199471 | +1.7857142857142905 [-0.9571689434389657, +4.147513241677341] | mean E d_R |
| Sobel continuous | weights | 36.061043382313365 | +0.7885246784003428 [-1.7355157286593976, +2.9270501287688977] | -2.807264640474426 | +0.47310744247219416 | -8.89224769065461 | -1.1932315306928536 | +0.70191661000017 (blocked) | +0.0860557043055087 | -13.315671541853416 | +1.7857142857142905 [-1.970933509790947, +5.855831924655868] | mean E d_R |
| soft step + confidence, mixed loss | weights | 37.31514747833575 | +2.042628774422731 [+0.2087355557761349, +4.1469243537005775] | -2.1473217230688033 | +0.0777908048152127 | -3.1244118349233694 | -1.5259671298057649 | -1.3706994963193182 | -0.06865525376350347 | -4.879388972041755 | -0.44642857142856984 [-3.2710280373831777, +1.9804443130880256] | none |
| soft step + confidence, candidate regions | regions | 34.32706281285322 | -0.945455891059801 [-3.0405198401700226, +1.2543702075949905] | -3.0405198401700226 | +3.5776230953844843 (blocked) | -22.486297562327902 | -1.1218765965768847 | -0.1404494732835545 | +2.2281399075135626 (blocked) | -20.398975222346365 | +3.125 [-2.8574355971896965, +9.836226926552213] | mean E i, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 35.782334894235426 | +0.5098161903224039 [-0.9458901575916873, +2.3752772011789904] | -1.0274855246434118 | +0.5409576610468262 (blocked) | -6.278182342173262 | -0.9362118131683507 | +1.0768640881540341 (blocked) | +0.39918248060037903 | -10.643434971520357 | +2.67857142857143 [+0.0, +5.118362608520089] | mean E i, mean E d_R |
| + level control | weights | 35.82404865708596 | +0.5515299531729383 [-1.4287242119930084, +2.602620163807413] | -2.0763047866205304 | +1.3165694431383699 (blocked) | -7.578703763109044 | -0.8346067035859975 | +0.8086588984141676 (blocked) | +0.8506350186473157 (blocked) | -11.57853533636772 | +1.7857142857142905 [-1.717298003358837, +5.023310694140667] | mean E i, mean E d_R, leaked fraction i |
| cue fusion q02 | weights | 34.31427956294741 | -0.9582391409656097 [-2.8195842173302577, +0.5474489251030278] | -2.0763047866205304 | +0.4300885098885654 | -7.081274362549188 | -0.9793069151304878 | +0.48580191994318234 | +0.3652872565777251 | -11.52998077594335 | +0.4464285714285754 [-3.292181069958844, +3.947803153257589] | none |
| cue fusion q05 | weights | 34.10722455460466 | -1.1652941493083588 [-3.2472495039646976, +0.294824968030692] | -2.0763047866205304 | +0.49430345538565795 | -7.425142164682259 | -0.957489897083042 | +1.1161371485687723 (blocked) | +0.36077545699822616 | -11.68541439222529 | +2.2321428571428603 [-0.9435080032191772, +5.188832394021071] | mean E d_R |
| cue fusion q10 | weights | 34.71712013563702 | -0.5553985682760043 [-2.9782421832614565, +1.3951730510127416] | -1.6557666497986845 | +1.1263345512044083 (blocked) | -8.11589477414646 | -0.990684626152601 | +1.468456246164083 (blocked) | +0.6709637306263158 (blocked) | -12.474044694768812 | +2.2321428571428603 [-1.4855198019801994, +5.752851524090456] | mean E i, mean E d_R, leaked fraction i |
| combined refit q02 | weights | 34.22546961623338 | -1.047049087679639 [-2.520272283540223, +0.36977400566967183] | -2.0763047866205304 | +0.3393042825976389 | -7.402580324655259 | -1.0350759139088868 | +1.2513877284694341 (blocked) | +0.13863879698488613 | -12.296784526218056 | +1.7857142857142905 [-1.4084507042253502, +4.8245614035087705] | mean E d_R |
| combined refit q05 | weights | 34.20192152430163 | -1.07059717961139 [-3.1485251692682596, +0.7111437618813655] | -2.0763047866205304 | +0.5513023008069119 (blocked) | -8.39334329562419 | -0.9350817087088948 | +1.6299396010624916 (blocked) | +0.3011820264893705 | -13.791793839125344 | +3.125 [-0.5000000000000004, +7.059344091618948] | mean E i, mean E d_R |

**U1b-4. pooled 79 (60 train + 19 val without 084; reproduces the stored rule output).** Configuration 3 S 36.391859530885576.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 32.987498230986866 | -3.40436129989871 [-5.369357070751138, -1.5857878867352095] | -2.1419248422260466 | +0.969712781504244 (blocked) | -6.6673715770826965 | -0.8108395155854499 | -1.8442346150383304 | +0.258555479985032 | -9.261567349324174 | -1.2359550561797716 [-3.0787180770528595, +0.7876481983032332] | mean E i |
| discrete + confidence | weights | 34.041987921308355 | -2.349871609577221 [-3.7711560860361915, -1.0572912918702742] | -2.6429322543128513 | +0.1803744496372046 | -4.72182630744205 | -0.8236416694788162 | -1.3341584960827675 | -0.34815770145621894 | -5.6724276903835795 | -1.1235955056179747 [-2.756458702554893, +0.5632558928791793] | none |
| Sobel continuous | weights | 33.51927936441076 | -2.872580166474819 [-4.743395915437231, -1.0525005895820985] | -2.2327281765552662 | +1.2221058669317846 (blocked) | -7.568566015481188 | -0.8239935025986429 | -0.4636359565440902 | +0.38955918256597805 | -9.653370502100737 | +0.674157303370787 [-1.3159873962885564, +2.663855140561904] | mean E i |
| soft step + confidence, mixed loss | weights | 34.15615194977749 | -2.2357075811080875 [-4.311002552357741, -0.3695770670807121] | -2.625660517974132 | -1.4377534567271402 | -2.547997041186043 | -1.5716478172255084 | -2.9157293666369455 | -1.310638062897979 | -2.432399831667261 | -1.6853932584269649 [-3.7119010385931785, +0.35540168832400404] | none |
| soft step + confidence, candidate regions | regions | 31.635712187042543 | -4.756147343843033 [-6.885991761618711, -2.6495137727960354] | -6.885991761618711 | +2.1612555237796665 (blocked) | -13.856752090937215 | -0.7083215080281355 | -0.2478149983216915 | +1.1518931665872332 (blocked) | -13.16331449337112 | +2.134831460674158 [-0.8852390287015698, +5.717492059588407] | mean E i, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 33.99922516296279 | -2.3926343679227884 [-3.903219433271084, -0.966266461234104] | -2.24968504629087 | +0.4377623732002903 | -5.296521437948427 | -0.9096177005553735 | -1.117748387757804 | -0.1560365717973241 | -6.126572063963391 | -0.674157303370787 [-2.538896733249946, +1.141585127201568] | none |
| + level control | weights | 33.131656550325964 | -3.2602029805596118 [-4.829728137731317, -1.7713855977023358] | -2.3477996335643128 | +1.0196744351657951 (blocked) | -6.252029803765728 | -0.813891463025867 | -1.190188775413878 | +0.18463995153832177 | -7.7072043385941065 | -0.674157303370787 [-2.4681439272932693, +1.2064188324743212] | mean E i |
| cue fusion q02 | weights | 33.61805622880202 | -2.7738033020835573 [-4.255730848887671, -1.3841538109357607] | -2.5211145064086242 | +0.2404805192417971 | -5.730425260287946 | -0.9126536276893393 | -1.4061903188919682 | -0.24346371878945083 | -7.163020532548769 | -0.786516853932584 [-2.690740176372983, +1.1441647597253994] | none |
| cue fusion q05 | weights | 33.1337923667037 | -3.258067164181874 [-4.797603165892474, -1.8638792730408158] | -2.5604872762076334 | +0.5058137377175985 (blocked) | -6.187036352573686 | -0.8032685475885797 | -1.25519834084977 | -0.07182080325338035 | -7.902098612018644 | -0.22471910112359383 [-1.995972132932728, +1.55915068868124] | mean E i |
| cue fusion q10 | weights | 33.14578079689352 | -3.246078733992057 [-4.906526268627078, -1.6981395820047098] | -2.4202149187076967 | +0.9496606494094095 (blocked) | -6.542018588897575 | -0.7636763439155743 | -1.087715816175385 | +0.19126159194558945 | -8.419575555132761 | -0.33707865168539075 [-2.0997391037446267, +1.5064605951472532] | mean E i |
| combined refit q02 | weights | 33.46190947927311 | -2.9299500516124652 [-4.420959452815969, -1.5891932552485786] | -2.503536953678159 | +0.5399872173501313 (blocked) | -6.126598644254075 | -0.8395714645497651 | -0.8118231657446807 | -0.11133799286916952 | -7.673461373337731 | -0.22471910112359383 [-1.995533893785879, +1.5509741539501094] | mean E i |
| combined refit q05 | weights | 33.2167920483742 | -3.1750674825113734 [-4.6796112679591, -1.7866946692633534] | -2.4850153019783785 | +0.8410132641772434 (blocked) | -6.56742664557212 | -0.9195369472533274 | -0.8153522120549354 | +0.10428194300910638 | -8.369376091364279 | +0.22471910112359939 [-1.7260506614170879, +2.3336592178770914] | mean E i |

**U1b-5. the 42, members in the pooled 79 (train + val without 084), n = 41 (32 train + 9 val).** Configuration 3 S 35.87427957519559.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 33.38423733834141 | -2.4900422368541797 [-4.945752980515919, -0.12825272230432713] | -0.8885526487049334 | +1.9855620332655528 (blocked) | -6.957253557786941 | -0.6884638275229272 | -2.743776834372511 | +0.6932283308013398 (blocked) | -9.771000221876044 | -1.4652014652014655 [-3.8058139534883706, +0.8028941842729765] | mean E i, leaked fraction i |
| discrete + confidence | weights | 33.66248332854679 | -2.2117962466487953 [-4.110021882533149, -0.5183814833613031] | -1.7177914110429449 | +0.2661098538851105 | -4.5222382899519165 | -0.6197650484903071 | -2.24669712097831 | -0.5126680995775217 | -5.553198559699064 | -1.0989010989011005 [-3.3996935605742595, +1.0030863119968112] | none |
| Sobel continuous | weights | 34.10240670376613 | -1.7718728714294585 [-4.089027501165194, +0.3283316073430621] | -0.8883813823122931 | +2.259451108789765 (blocked) | -7.674072903545009 | -0.6420416135489536 | -0.7502244842344997 | +0.9201932187275577 (blocked) | -10.214428206636391 | +1.4652014652014655 [-1.0421267667844543, +3.9292271993543118] | mean E i, leaked fraction i |
| soft step + confidence, mixed loss | weights | 34.163078012627444 | -1.7112015625681423 [-4.394239360948153, +0.7072361656340118] | -1.2288445984098162 | -1.319395744728745 | -2.718886366462212 | -1.2730252076105149 | -3.684505004641446 | -1.5033891336124583 | -2.988489750913221 | -1.648351648351648 [-4.210574513206094, +0.7464089327797118] | none |
| soft step + confidence, candidate regions | regions | 32.444602659312935 | -3.429676915882652 [-6.029227293395327, -0.9504833124429567] | -6.029227293395327 | +2.999581482715684 (blocked) | -15.567765390447729 | -0.44769760442831263 | -0.6173267264721415 | +1.3466829529110227 (blocked) | -14.373854421862806 | +3.663003663003661 [-0.7519150984806648, +8.724965377649939] | mean E i, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 33.69330766142553 | -2.1809719137700583 [-4.17838861413738, -0.33126697028353314] | -1.2377005380438788 | +1.0597029794959063 (blocked) | -5.123338390429385 | -0.6620755389785462 | -1.7305329704305914 | -0.06324946334210843 | -6.120587047277457 | -0.1831501831501825 [-2.613822778663623, +2.0446191681681007] | mean E i |
| + level control | weights | 33.40402881548855 | -2.470250759707035 [-4.544027672868996, -0.6247924668962569] | -1.5494867459415511 | +1.745250101097341 (blocked) | -6.27445202190785 | -0.6752807682432735 | -1.824534639582731 | +0.41521282280398986 | -7.841388371383121 | -0.73260073260073 [-3.085721713672552, +1.69523687003505] | mean E i |
| cue fusion q02 | weights | 33.384838788739046 | -2.489440786456541 [-4.465800218203552, -0.713158539995544] | -1.75918406990593 | +0.5375130524507926 (blocked) | -5.619087660906294 | -0.6794440662061247 | -2.255041855326176 | -0.26520424439416257 | -7.165979212790595 | -0.366300366300365 [-2.8777892939885423, +1.92993484678815] | mean E i |
| cue fusion q05 | weights | 32.93207820659521 | -2.9422013686003794 [-5.0564441269434806, -1.104222091855035] | -1.318984428303696 | +0.9847849437233367 (blocked) | -6.0433724101915525 | -0.5892351074872021 | -2.0950486652245535 | +0.005883633072032786 | -7.789551122202804 | +0.366300366300365 [-2.1021341227159334, +2.7474182444061968] | mean E i |
| cue fusion q10 | weights | 33.23577306675047 | -2.6385065084451185 [-4.921256127725963, -0.6503542160334598] | -1.2196241454458607 | +1.8084144737119014 (blocked) | -6.349156261741945 | -0.5939899478549455 | -1.8616833555964318 | +0.4997126905071557 | -8.309968617774564 | +0.1831501831501825 [-2.2348457160758084, +2.5369286510590823] | mean E i |
| combined refit q02 | weights | 33.17760153610432 | -2.6966780390912675 [-4.685192870533272, -0.9789281727884448] | -1.4012887671885228 | +0.738779573159133 (blocked) | -5.913055318701704 | -0.5623377568324395 | -1.4912868183990409 | -0.21090970893742944 | -7.7772510353320685 | +0.5494505494505475 [-1.99638200746587, +2.9184568818955885] | mean E i |
| combined refit q05 | weights | 33.07845619711935 | -2.7958233780762356 [-4.794701161755145, -0.9827920326795434] | -1.3464304785561716 | +1.1529769973407447 (blocked) | -6.263067405011134 | -0.6211952950784411 | -1.690603262728902 | +0.060315704260659325 | -8.511670233262082 | +0.366300366300365 [-2.3399002971910647, +3.0687307825383026] | mean E i |

**U1b-6. the 38, members in the pooled 79 (train + val without 084), n = 38 (28 train + 10 val).** Configuration 3 S 38.58458274553547.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 33.84053454064281 | -4.744048204892664 [-7.522864464442416, -1.9516340414670519] | -4.761904761904762 | -2.3256870637832407 | -7.611982709184002 | -1.269294923500249 | -1.7655670333508966 | -1.4979068339314707 | -10.383589989791458 | -0.8720930232558155 [-4.0106951871657746, +2.4716931216931073] | none |
| discrete + confidence | weights | 35.9607624421771 | -2.6238203033583716 [-4.584407476407412, -0.8714951383060661] | -4.954584621622992 | -1.2964572861661974 | -6.972635974519205 | -1.3802364997696985 | -0.9468391198698735 | -0.9172257012474514 | -7.982012739396509 | -1.1627906976744193 [-3.8356164383561655, +1.4663834742107995] | none |
| Sobel continuous | weights | 33.77590411513183 | -4.808678630403641 [-7.447620037109811, -2.2659985927909325] | -4.841855310271507 | -2.1842503627491174 | -9.143280453952949 | -1.32443730498681 | -1.3117836183667404 | -1.5924356536467528 | -10.820279852300722 | -0.5813953488372103 [-3.6728161668839645, +2.6317718783762913] | none |
| soft step + confidence, mixed loss | weights | 35.83379810373676 | -2.7507846417987096 [-5.3821891783084395, -0.1106287048242504] | -5.566355780641493 | -3.1441669502852867 | -3.6846233144657683 | -2.370088062609335 | -2.698872330701174 | -2.0603756978846626 | -2.8304725531377084 | -1.7441860465116297 [-5.405984555984556, +1.7648360229047355] | none |
| soft step + confidence, candidate regions | regions | 31.365987555088964 | -7.218595190446507 [-11.00044149441043, -3.3822600303897037] | -11.00044149441043 | -1.342844255739395 | -11.641849122370354 | -1.43371202235614 | -1.052301437062462 | -0.8249309368760094 | -13.961153817010793 | -0.29069767441860517 [-3.9277899844365103, +3.4582359124934294] | long-range not improved |
| + ceiling contour | weights | 36.05360716511925 | -2.530975580416218 [-4.5889247824029615, -0.8554748008467005] | -4.5880038664382985 | -2.247105768004061 | -7.589541669146385 | -1.478950568219243 | -1.4010304669809506 | -1.538672072378202 | -8.153096555468304 | -1.4534883720930245 [-4.214206673476335, +1.3519082269082239] | none |
| + level control | weights | 33.86874883807399 | -4.71583390746148 [-7.160826272717469, -2.4718453659828] | -4.440882422725996 | -1.6718921468678631 | -8.003441913198007 | -1.2768451731075487 | -1.3485948003293904 | -1.2210731198565847 | -9.70276199151371 | -0.5813953488372103 [-3.6037912912912904, +2.7630080487542084] | none |
| cue fusion q02 | weights | 35.245016020909205 | -3.339566724626266 [-5.242890887854938, -1.5159829541888863] | -4.708149103414395 | -1.397091922430185 | -7.793190311624067 | -1.5011368393162847 | -1.2115105740756384 | -0.9639731550075258 | -9.728860413902357 | -1.4534883720930245 [-4.250783639143732, +1.5502715322539589] | none |
| cue fusion q05 | weights | 34.631519088393866 | -3.9530636571416053 [-5.971738438722174, -2.129634328948099] | -5.169571237585944 | -1.2600965103524078 | -8.387234633279457 | -1.3579408495260155 | -1.0406344339146922 | -0.8721665648611213 | -10.717709466459961 | -1.1627906976744193 [-3.6213142436532113, +1.270146520146518] | none |
| cue fusion q10 | weights | 34.05739094299181 | -4.527191802543662 [-6.796001575677986, -2.5540093780458855] | -4.981099022681171 | -1.5433701352391935 | -8.951250905428381 | -1.2341290509749088 | -0.9904110124859857 | -1.005897434625396 | -11.620028576722111 | -1.1627906976744193 [-3.6213142436532113, +1.270146520146518] | none |
| combined refit q02 | weights | 35.14746891506184 | -3.4371138304736277 [-5.476787356884245, -1.5570301956990746] | -4.9236153984668425 | -0.9638154582112767 | -8.523725748796048 | -1.4966334367409204 | -0.8189997416837057 | -0.6840907844462251 | -10.214272516755397 | -1.4534883720930245 [-4.10958904109589, +1.1528210424613938] | none |
| combined refit q05 | weights | 34.631519088393866 | -3.9530636571416053 [-6.189615383651049, -2.1393720920039736] | -4.971345721137086 | -0.9237232252320575 | -9.184580378707176 | -1.579145899764469 | -0.6030811879479338 | -0.6109960344639718 | -10.992785517241495 | +0.0 [-2.8987613751263894, +3.1250000000000013] | none |

**U1b-7. the 42, train members only (train evaluations), n = 32.** Configuration 3 S 35.93080247838346.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 32.6498623741411 | -3.2809401042423616 [-6.181873755340586, -0.5175251019665932] | -0.8671148529781354 | +0.8868862081723355 (blocked) | -7.381299678493167 | -0.49792655112419715 | -4.491241729630026 | -0.17727444848882695 | -10.31799806571501 | -2.7522935779816518 [-5.340608200272805, -0.2195268044324654] | mean E i |
| discrete + confidence | weights | 33.32742656413858 | -2.603375914244886 [-4.8019010613098985, -0.5318536460489588] | -1.984732824427481 | -0.07859047298484814 | -4.867710156077072 | -0.5776424300876633 | -3.6274454782571888 | -0.9712856708851195 | -6.142820432874887 | -2.0642201834862375 [-4.684391789502686, +0.46414579676912465] | none |
| Sobel continuous | weights | 33.763195200647544 | -2.167607277735918 [-4.852437150128395, +0.3245002516993546] | -1.0311061962686832 | +1.7474220274477177 (blocked) | -7.844509355220026 | -0.4843374198266874 | -2.2796431395145604 | +0.5594308982973888 (blocked) | -10.191150346559214 | +0.6880733944954143 [-1.8598549364197643, +3.2259802558398234] | mean E i, leaked fraction i |
| soft step + confidence, mixed loss | weights | 33.21492776598908 | -2.715874712394381 [-5.710940316600468, +0.12232772268465592] | -1.3043951536568434 | -2.1678179892118847 | -3.3056965087979173 | -1.1420504032174361 | -5.480368632359433 | -2.2996372160699203 | -3.760395508497299 | -2.5229357798165153 [-5.555555555555553, +0.2906137384573388] | none |
| soft step + confidence, candidate regions | regions | 31.84492997963003 | -4.085872498753432 [-7.059767043646523, -1.07855074668737] | -7.059767043646523 | +1.7316040299701234 (blocked) | -14.2411397387772 | -0.34200142940269895 | -2.780693446575172 | +0.37196725794456176 | -13.611371561221883 | +1.6055045871559648 [-3.174687247780468, +6.85936069575831] | mean E i, long-range not improved |
| + ceiling contour | weights | 33.02959123666505 | -2.901211241718414 [-5.230974005670656, -0.7705181491113957] | -1.564851019738238 | +0.623394182030222 (blocked) | -5.606124767581669 | -0.6339167972069729 | -3.130695808313529 | -0.47134284901901513 | -7.090040080170319 | -1.3761467889908285 [-4.1289159937428686, +1.1793149783665609] | mean E i |
| + level control | weights | 32.7801373798988 | -3.150665098484666 [-5.553268233592175, -1.1312001368656264] | -1.7316870826334552 | +1.0740601674726835 (blocked) | -6.566079866979647 | -0.610984236842325 | -3.5573245309667443 | -0.17817722990695434 | -8.334478864710867 | -2.0642201834862375 [-4.673421705130651, +0.4965291955900346] | mean E i |
| cue fusion q02 | weights | 33.23734367558309 | -2.6934588028003716 [-5.056493943034521, -0.6470389004872436] | -2.0068090954522737 | +0.051832008790768457 | -5.915257462249482 | -0.6490859578869174 | -3.839542206031501 | -0.8028479137391866 | -8.07528966343595 | -1.1467889908256867 [-3.9312384396654103, +1.4424818840579705] | none |
| cue fusion q05 | weights | 32.727982657576575 | -3.202819820806887 [-5.528693884841207, -1.1046360554259989] | -1.37409832621332 | +0.40646813329419074 | -6.385422163192402 | -0.5511517194195928 | -3.670986573099672 | -0.5840767109918378 | -8.96065902878128 | -0.9174311926605505 [-3.7321773485513603, +1.946590706782977] | none |
| cue fusion q10 | weights | 32.81289479391897 | -3.117907684464491 [-5.607250327112996, -0.8914684606574346] | -1.2988424618859402 | +1.1567783116039847 (blocked) | -6.591440639118249 | -0.530815748094307 | -3.714059972843404 | -0.1861645590267458 | -9.33636111031518 | -1.1467889908256867 [-3.865147905499305, +1.4355792234081663] | mean E i |
| combined refit q02 | weights | 32.894788328969405 | -3.036014149414058 [-5.322269545653927, -1.0150709781499405] | -1.5154406662040245 | +0.345558244469873 | -6.216583901118753 | -0.5296978998703155 | -3.1805946207500124 | -0.610982241890032 | -8.407441889371052 | -0.22935779816513624 [-3.0570002883743936, +2.558772073697444] | none |
| combined refit q05 | weights | 32.745870665232644 | -3.1849318131508184 [-5.441026159005346, -1.1633523921760225] | -1.4859393794664968 | +0.7252674989374197 (blocked) | -6.459326350961438 | -0.6073522033178808 | -3.535874755064928 | -0.32650359139602214 | -8.81064242618956 | -1.1467889908256867 [-4.030320289645803, +1.647058823529407] | mean E i |

**U1b-8. the 38, train members only (train evaluations), n = 28.** Configuration 3 S 40.44891640866873.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 33.27399380804954 | -7.17492260061919 [-10.065526952222244, -3.9708279708279752] | -5.839458694317483 | -2.8384075375202538 | -8.571613325532095 | -1.629010887880727 | -1.5721206504622758 | -1.895324296886073 | -12.867596425445797 | -0.4081632653061232 [-4.263565891472868, +4.219856254022738] | none |
| discrete + confidence | weights | 36.606037151702786 | -3.8428792569659436 [-6.087686811047349, -1.6490363588815702] | -6.313316574321089 | -1.5396759198773977 | -7.685497896461348 | -1.821254582095486 | -1.2669131636776771 | -1.070727313486195 | -9.710477348541852 | -1.6326530612244898 [-4.687833867521367, +1.687763713080169] | none |
| Sobel continuous | weights | 33.52554179566564 | -6.923374613003091 [-9.976787287107268, -4.220154598121955] | -5.405564387917329 | -2.7221711684706533 | -9.68554824087748 | -1.6021433330595243 | -1.4610998823573103 | -1.9014177940733235 | -12.959733830977822 | -0.4081632653061232 [-4.231382978723404, +3.9648451157261726] | none |
| soft step + confidence, mixed loss | weights | 36.20743034055727 | -4.241486068111456 [-7.037420598201158, -1.4128882007389838] | -6.8397812197259755 | -3.689565439970662 | -4.4808077183524695 | -2.855957514169591 | -2.292354047056157 | -2.3568165192871717 | -4.476658863296152 | -1.2244897959183683 [-5.904095359851237, +3.615189502951071] | none |
| soft step + confidence, candidate regions | regions | 31.188080495356036 | -9.260835913312693 [-13.714109802423708, -4.6900325616709795] | -13.714109802423708 | -1.847032824634788 | -12.469830605742345 | -1.6797134189084997 | -1.1964827619420004 | -1.1160245548307002 | -16.809747761456897 | +1.6326530612244885 [-2.9528556479594648, +6.550397308325577] | long-range not improved |
| + ceiling contour | weights | 36.86532507739938 | -3.5835913312693464 [-6.053341933264169, -1.49245710102328] | -6.123233908948194 | -2.7846746833278724 | -8.281967700814748 | -1.7976431199062364 | -2.0666803622176664 | -1.9549246259541262 | -9.656999484302505 | -2.040816326530613 [-5.303030303030303, +1.6600982655948866] | none |
| + level control | weights | 33.90092879256966 | -6.547987616099071 [-9.234864461510625, -3.7930466466486354] | -5.645208728652753 | -2.0425326284204903 | -8.560879182141987 | -1.651804335617923 | -1.4273344610051486 | -1.4176366405799834 | -11.628691851166783 | -0.4081632653061232 [-4.036192153374122, +3.913256606990622] | none |
| cue fusion q02 | weights | 35.642414860681114 | -4.806501547987615 [-6.856590488152816, -2.7874617130311328] | -5.966943965468019 | -1.7300070820717015 | -8.834908108457478 | -1.8278299173069577 | -1.3515047689585884 | -1.1435701954029573 | -11.554434103238536 | -1.2244897959183683 [-4.680851063829787, +2.9045643153526965] | none |
| cue fusion q05 | weights | 34.97291021671827 | -5.476006191950461 [-7.9340481081391045, -3.129073310806014] | -6.542232632594929 | -1.5592721608466091 | -9.314365025119372 | -1.6405990266243553 | -1.3768388514984786 | -1.0073433269660754 | -12.673359909350786 | -0.8163265306122449 [-3.6009090909090915, +2.4395241903238682] | none |
| cue fusion q10 | weights | 34.49690402476781 | -5.952012383900922 [-8.752621993259249, -3.5306397171251933] | -6.585437589670017 | -1.9286419457233492 | -9.66995370869865 | -1.5202277131886142 | -1.4083638433594607 | -1.2000968400679615 | -13.597613754497036 | -0.8163265306122449 [-3.6009090909090915, +2.4395241903238682] | none |
| combined refit q02 | weights | 35.62693498452012 | -4.8219814241486105 [-7.291867018331336, -2.4962100768288256] | -6.220453650562588 | -1.192965490317702 | -9.284991280910079 | -1.800998262946889 | -1.0193492007585232 | -0.816307864128874 | -12.097665301247261 | -1.6326530612244898 [-4.584296218487395, +1.680849555011878] | none |
| combined refit q05 | weights | 35.05417956656346 | -5.394736842105267 [-8.029348889973617, -3.1801865364599147] | -6.308529217407721 | -1.188997607694646 | -9.592330800655077 | -1.919552973957745 | -0.9675528000959013 | -0.7535529351016027 | -12.560884196204029 | +0.0 [-3.3333333333333326, +4.147513241677343] | none |

**U1b-9. the 42, val members only (val evaluations, with 084), n = 10.** Configuration 3 S 36.74380491254794.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 37.42825667110954 | +0.6844517585616003 [-1.3231999920159632, +2.8686681112270738] | -2.5320486978956707 | +4.223127297430448 (blocked) | -8.519305954257877 | -1.5824831125986212 | +1.5827059090589128 (blocked) | +2.7293739335385583 (blocked) | -16.62994152452142 | +3.1999999999999975 [+0.0, +6.400000000000006] | mean E i, mean E d_R, leaked fraction i |
| discrete + confidence | weights | 36.299064276582435 | -0.44474063596550195 [-1.751490875432634, +0.8916084039597548] | -2.5320486978956707 | +0.9132535818585011 (blocked) | -6.263228325321853 | -1.1231197710428664 | +2.1052469606419737 (blocked) | +0.716562910215015 (blocked) | -12.182315420815112 | +3.1999999999999975 [+0.8130081300812997, +5.66071189615951] | mean E i, mean E d_R, leaked fraction i |
| Sobel continuous | weights | 37.54794222451922 | +0.8041373119712816 [-2.3473618197924075, +3.412337703464434] | -1.6576887661141804 | +1.3624925194923616 (blocked) | -9.464392418032173 | -1.6099001264091786 | +2.8727006192922913 (blocked) | +0.5808106887458346 (blocked) | -15.827795536749159 | +3.9999999999999982 [-1.5270111567821463, +10.854504592534674] | mean E i, mean E d_R, leaked fraction i |
| soft step + confidence, mixed loss | weights | 38.91310556809836 | +2.1693006555504226 [+0.06566620371107722, +4.784757720662873] | -1.7045454545454544 | +1.1059406354153474 (blocked) | -3.8081119905969123 | -2.048451021790919 | +1.3697779751029375 (blocked) | +0.7383923905121795 (blocked) | -7.383780121100887 | +1.5999999999999959 [-1.4928178655594198, +4.918032786885246] | mean E i, mean E d_R, leaked fraction i |
| soft step + confidence, candidate regions | regions | 36.21032015885537 | -0.5334847536925693 [-2.2917653498492325, +1.8804978710962093] | -2.2917653498492325 | +6.752287621923285 (blocked) | -29.18449145659638 | -1.148695130188941 | +0.5042442970725705 (blocked) | +4.045900209777646 (blocked) | -25.298756643164815 | +9.599999999999998 [+1.5621971899224807, +19.515044449509894] | mean E i, mean E d_R, leaked fraction i, long-range not improved |
| + ceiling contour | weights | 37.45885809101542 | +0.7150531784674854 [-0.9625513959847918, +3.3491032998899466] | -1.72438708391469 | +0.9273161211458819 (blocked) | -6.562721000326328 | -1.137745984051656 | +2.1738355986102116 (blocked) | +0.7726745044125761 (blocked) | -13.021601091914874 | +4.799999999999999 [+2.4390243902439046, +7.079646017699115] | mean E i, mean E d_R, leaked fraction i |
| + level control | weights | 37.56324293447216 | +0.8194380219242205 [-1.741460511301804, +3.7259618546105493] | -2.5320486978956707 | +2.787493075005122 (blocked) | -7.958250213014602 | -1.291036168123342 | +3.0823250270263576 (blocked) | +1.883544542959104 (blocked) | -13.927605194687084 | +3.9999999999999982 [+0.0, +8.39730327459513] | mean E i, mean E d_R, leaked fraction i |
| cue fusion q02 | weights | 35.498327122378484 | -1.2454777901694527 [-3.7610163524315965, +0.7502487687771324] | -2.5320486978956707 | +1.1724384778922041 (blocked) | -7.826928972048607 | -1.1612419660753135 | +1.8942821402411623 (blocked) | +0.8783783938906966 (blocked) | -14.055835464340745 | +2.399999999999997 [-2.656063142788805, +7.635055783910739] | mean E i, mean E d_R, leaked fraction i |
| cue fusion q05 | weights | 35.486086554416126 | -1.257718358131811 [-4.120086898395722, +0.6749352103933727] | -2.5320486978956707 | +1.2502319310414713 (blocked) | -8.04602504719323 | -1.116320778988353 | +2.406591013242567 (blocked) | +1.0013176918124895 (blocked) | -13.909684318291363 | +5.6 [+2.5210084033613467, +9.30281828931809] | mean E i, mean E d_R, leaked fraction i |
| cue fusion q10 | weights | 36.64588036884911 | -0.09792454369882364 [-3.3151874769831893, +2.6371576769485365] | -2.5320486978956707 | +2.5007602331944248 (blocked) | -8.500340302246153 | -1.2275181774462758 | +2.712239210177849 (blocked) | +1.5765227341242514 (blocked) | -14.616551908341982 | +5.6 [+1.4685457516339875, +10.169883866917765] | mean E i, mean E d_R, leaked fraction i |
| combined refit q02 | weights | 35.501387264369065 | -1.242417648178872 [-3.3315504523902812, +0.8055165339933552] | -2.5320486978956707 | +0.9382420552599415 (blocked) | -7.770661149675344 | -1.0988151620795947 | +2.770750121446106 (blocked) | +0.5287506951227937 (blocked) | -14.65398547072284 | +3.9999999999999982 [+0.0, +8.403557684756148] | mean E i, mean E d_R, leaked fraction i |
| combined refit q05 | weights | 35.621072817778746 | -1.1227320947691908 [-4.049079495719333, +1.5103221929983632] | -2.5320486978956707 | +1.3289048761282063 (blocked) | -8.561700719250307 | -0.9763022466032938 | +2.6478924800727017 (blocked) | +0.8240299934210857 (blocked) | -16.197869227699123 | +5.6 [+0.7518796992481203, +11.666666666666664] | mean E i, mean E d_R, leaked fraction i |

**U1b-10. the 38, val members only (val evaluations), n = 10.** Configuration 3 S 32.5234899328859.

| arm | kind | S | ΔS vs configuration 3 [95% CI] | leak LB (weights) / split LB (regions) | mean E i LB | mean E m LB | mean E s_random LB | mean E d_R LB | leaked fraction i LB | leaked fraction m LB | Δlong-range [95% CI] | blocked by (LB > 0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soft step + confidence | weights | 34.72291466922339 | +2.199424736337491 [-0.5353631070094471, +5.505098894321832] | -3.8461538461538463 | -0.337623495125273 | -7.58296581198461 | -0.6830741263274936 | -3.7720978079598253 | -0.2838489634353915 | -5.795897567627158 | -2.0202020202020194 [-6.818181818181815, +2.1984126984126955] | none |
| discrete + confidence | weights | 32.85906040268456 | +0.335570469798661 [-1.418702668589976, +2.065515525973208] | -3.076923076923077 | -1.1454997648522087 | -7.808846219148085 | -0.3954689355690686 | -1.1369023748856162 | -0.9751439910820395 | -5.678300015282481 | +0.0 [-5.309969873846736, +4.301075268817203] | none |
| Sobel continuous | weights | 33.66634707574305 | +1.142857142857146 [-1.8324699558473547, +4.583542945381083] | -5.343511450381679 | -0.7555184896602787 | -10.495694858455424 | -1.1940205930021581 | -3.2791887961838606 | -0.6848395105444892 | -7.465464825950885 | -1.010101010101011 [-5.882352941176467, +2.884615384615384] | none |
| soft step + confidence, mixed loss | weights | 34.58676893576222 | +2.063279002876321 [-1.3233638697368553, +5.764233576588818] | -3.875968992248062 | -1.8559507459300901 | -3.8710492162013903 | -1.2694247107177463 | -5.514797723036137 | -1.7380668665177894 | -1.086093961005658 | -3.0303030303030303 [-7.142857142857145, +0.0] | none |
| soft step + confidence, candidate regions | regions | 31.031639501438157 | -1.4918504314477445 [-6.021007931966833, +2.8239016291614814] | -6.021007931966833 | -0.32676920076457877 | -13.594545674329165 | -2.046564806492023 | -2.6611730806672966 | -0.27465853781494437 | -10.043169399058531 | -5.05050505050505 [-10.091974793809657, -0.9086850649350674] | none |
| + ceiling contour | weights | 32.80920421860019 | +0.2857142857142918 [-1.7078682146478783, +2.255046170867667] | -1.550387596899225 | -0.2604621310816095 | -8.41324338682517 | -1.283409251903881 | -1.2228834174967407 | -0.12310669652912881 | -6.450680064082319 | +0.0 [-5.309969873846736, +4.301075268817203] | none |
| + level control | weights | 32.80920421860019 | +0.2857142857142918 [-1.9841269841269809, +2.5184373971936114] | -3.076923076923077 | -0.9080667419089903 | -9.29338125749031 | -0.742628088127224 | -3.0103007700652755 | -0.8009280191087695 | -7.010243834851932 | -1.010101010101011 [-6.249999999999997, +3.8844469826765615] | none |
| cue fusion q02 | weights | 32.57334611697028 | +0.04985618408437631 [-1.66694630872483, +1.6518592933242877] | -3.076923076923077 | -0.7580464183419032 | -7.87631909054501 | -1.3752821689683679 | -2.132515758289728 | -0.7514615364281994 | -7.193224947570289 | -2.0202020202020194 [-6.818181818181815, +2.1984126984126955] | none |
| cue fusion q05 | weights | 31.952061361457336 | -0.5714285714285658 [-2.229573372487386, +0.931748241560849] | -3.076923076923077 | -0.8963163643780261 | -8.787957078532093 | -1.4458284638498275 | -1.3999078497679835 | -0.8697475753449797 | -8.675390797947431 | -2.0202020202020194 [-6.818181818181815, +2.1984126984126955] | none |
| cue fusion q10 | weights | 31.28092042186002 | -1.2425695110258808 [-3.314399605809255, +0.7093465045592706] | -1.550387596899225 | -0.8573011154134204 | -10.223309032573294 | -1.3961557709242125 | -1.4254689901635833 | -0.7793632690412333 | -9.307962081659776 | -2.0202020202020194 [-6.818181818181815, +2.1984126984126955] | none |
| combined refit q02 | weights | 32.23777564717162 | -0.2857142857142847 [-1.7640152926111043, +1.1236972245204588] | -3.076923076923077 | -0.7231344714221486 | -9.105611165534192 | -1.5799345606785486 | -1.3955281149607013 | -0.8293462759016936 | -7.876565931656912 | -1.010101010101011 [-5.882352941176467, +2.884615384615384] | none |
| combined refit q05 | weights | 31.90220517737296 | -0.6212847555129422 [-2.280204995074069, +0.88713152583868] | -3.076923076923077 | -0.6938667998500696 | -11.07378890801244 | -1.5521659366973775 | -0.7963547129995163 | -0.8323086417995156 | -9.863487281976917 | +0.0 [-5.155981529209626, +4.001010101010096] | none |

Further scopes in the derived file (not shown): the 42 / the 38 within val without 084 (n = 9 / 10; the 38's table equals
U1b-10, since 084 belongs to the 42).

Registration: the guards, the tolerance rule and the kinds are registered (8bb7cd7, 7ba22fc, 2026-12-12; 196a811,
2026-12-13) before the rule's result (459d005); this per-scope breakdown is a reporting addition after the result
(owner ruling 4d, 2026-12-15): post hoc, information only.

Note on kinds: pooled_rule.py's per-split information blocks score every arm with the weights kind, so its stored
per-split blocked-by lists for the region candidate are weights-kind lists (e.g. train: mean E i, leaked fraction i);
U1b uses the regions kind for it, as the owner's ruling asks.

Registration of the U1 comparisons:

| comparison | registration commit (date) | first result commit (date) | status |
|---|---|---|---|
| pooled rule, arms configuration 3, soft step + confidence, discrete + confidence, Sobel continuous, mixed loss, candidate regions | 196a811 (2026-12-13 16:23) | 459d005 (2026-12-15 01:12) for the rule output | registered before the pooled number. But the per-split train and val results for these six arms were committed earlier (weight re-rank (60 train images), loss-term check (60 train images), region re-rank (60 train images), validation look 1, before 196a811). Pre-registered for the pooled number, not blind to its components |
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

Solve completion (recorded after d05f4ac): c0580c0 (2026-12-15 13:58; DEC@ps @ c82f9ee lines 17056–17124) records 80 /
80 solves per arm, failed 0, done 13:35 (ready/estep_val.json 3bedc642, ready/step4.json ca0369e0). Above G at 20k and
continued to 40k: Sobel soft step r0 0.5, k 8 on 4 images (094, 026, 096, 005); each of the three other step arms on 5
(094, 026, 096, 005, 018). Still above G at 40k: 094 and 096 for all four (0.051–0.054).

### U3. Final rule output (re-application under 9a6d23a; 13:59, 2026-12-15; commit 943b9d6)
Rule commit: 943b9d6 (2026-12-15 13:59:41 −0800; DEC@ps @ c82f9ee lines 17125–17176), applied at 13:59 with all 17 arms
complete on the 79 (pooled_rule.py --check: 17 / 17), before the 8:00 PM cutoff (027b12f). Step-arm scoring: c0580c0
(13:58:33; lines 17056–17124). Results: eval/pooled_rule/results.json SHA-256 802164a87f21… and tables.md 88a1bcabe96b…,
both full SHA-256 recorded in 943b9d6, both match. The 01:10 outputs are kept as eval/pooled_rule_0110/ (results.json
6e5e64f7c26a…, tables.md bb85063efbab…; match 459d005 and the 943b9d6 rename record). Configuration 3 pooled S:
36.391859530885576. ΔS against configuration 3, paired image bootstrap over the 79, B 2000, numpy default_rng(0),
percentile 95% CI. Configuration 3 first, then the 16 arms in pooled_rule.py's ARMS order (@ c82f9ee, unchanged since
d05f4ac). Pooled S, ΔS [CI], kind, blocked by, passes and complete are the stored values (re-computed exactly by the
derivation below); the 42 / the 38 columns are derived (pooled-79 members, n 41 / 38). Registration column: the arm's
registration commit → its first result commit (dates in U1's registration table for the earlier arms).

| arm | pooled S (79) | ΔS vs configuration 3 [95% CI] | kind | blocked by | passes | complete on 79 | ΔS vs configuration 3, the 42 (41) [95% CI] | ΔS vs configuration 3, the 38 (38) [95% CI] | registration (arm: registration → first result) |
|---|---|---|---|---|---|---|---|---|---|
| configuration 3 (reference) | 36.391859530885576 | — | — | — | — | yes | — | — | reference |
| soft step + confidence | 32.987498230986866 | -3.40436129989871 [-5.369357070751138, -1.5857878867352095] | weights | mean E i | no | yes | -2.4900422368541797 [-4.945752980515919, -0.12825272230432713] | -4.744048204892664 [-7.522864464442416, -1.9516340414670519] | 196a811 → 459d005 / 943b9d6 |
| discrete + confidence | 34.041987921308355 | -2.349871609577221 [-3.7711560860361915, -1.0572912918702742] | weights | none | yes | yes | -2.2117962466487953 [-4.110021882533149, -0.5183814833613031] | -2.6238203033583716 [-4.584407476407412, -0.8714951383060661] | 196a811 → 459d005 / 943b9d6 |
| Sobel continuous | 33.51927936441076 | -2.872580166474819 [-4.743395915437231, -1.0525005895820985] | weights | mean E i | no | yes | -1.7718728714294585 [-4.089027501165194, +0.3283316073430621] | -4.808678630403641 [-7.447620037109811, -2.2659985927909325] | 196a811 → 459d005 / 943b9d6 |
| soft step + confidence, mixed loss | 34.15615194977749 | -2.2357075811080875 [-4.311002552357741, -0.3695770670807121] | weights | none | yes | yes | -1.7112015625681423 [-4.394239360948153, +0.7072361656340118] | -2.7507846417987096 [-5.3821891783084395, -0.1106287048242504] | 196a811 → 459d005 / 943b9d6 |
| soft step + confidence, candidate regions | 31.635712187042543 | -4.756147343843033 [-6.885991761618711, -2.6495137727960354] | regions | mean E i, leaked fraction i, long-range not improved | no | yes | -3.429676915882652 [-6.029227293395327, -0.9504833124429567] | -7.218595190446507 [-11.00044149441043, -3.3822600303897037] | 196a811 → 459d005 / 943b9d6 |
| + ceiling contour | 33.99922516296279 | -2.3926343679227884 [-3.903219433271084, -0.966266461234104] | weights | none | yes | yes | -2.1809719137700583 [-4.17838861413738, -0.33126697028353314] | -2.530975580416218 [-4.5889247824029615, -0.8554748008467005] | 23ca857 / 95fef91 → 20158c6 |
| + level control | 33.131656550325964 | -3.2602029805596118 [-4.829728137731317, -1.7713855977023358] | weights | mean E i | no | yes | -2.470250759707035 [-4.544027672868996, -0.6247924668962569] | -4.71583390746148 [-7.160826272717469, -2.4718453659828] | 23ca857 / 95fef91 → 20158c6 |
| cue fusion q02 | 33.61805622880202 | -2.7738033020835573 [-4.255730848887671, -1.3841538109357607] | weights | none | yes | yes | -2.489440786456541 [-4.465800218203552, -0.713158539995544] | -3.339566724626266 [-5.242890887854938, -1.5159829541888863] | d33241c → 471aaf2 |
| cue fusion q05 | 33.1337923667037 | -3.258067164181874 [-4.797603165892474, -1.8638792730408158] | weights | mean E i | no | yes | -2.9422013686003794 [-5.0564441269434806, -1.104222091855035] | -3.9530636571416053 [-5.971738438722174, -2.129634328948099] | d33241c → 471aaf2 |
| cue fusion q10 | 33.14578079689352 | -3.246078733992057 [-4.906526268627078, -1.6981395820047098] | weights | mean E i | no | yes | -2.6385065084451185 [-4.921256127725963, -0.6503542160334598] | -4.527191802543662 [-6.796001575677986, -2.5540093780458855] | d33241c → 471aaf2 |
| combined refit q02 | 33.46190947927311 | -2.9299500516124652 [-4.420959452815969, -1.5891932552485786] | weights | mean E i | no | yes | -2.6966780390912675 [-4.685192870533272, -0.9789281727884448] | -3.4371138304736277 [-5.476787356884245, -1.5570301956990746] | bf091e9 / 74239df → 771faa6 |
| combined refit q05 | 33.2167920483742 | -3.1750674825113734 [-4.6796112679591, -1.7866946692633534] | weights | mean E i | no | yes | -2.7958233780762356 [-4.794701161755145, -0.9827920326795434] | -3.9530636571416053 [-6.189615383651049, -2.1393720920039736] | bf091e9 / 74239df → 771faa6 |
| Sobel soft step r0 0.5, k 8 | 33.09190250722556 | -3.2999570236600135 [-5.170410168790394, -1.463944082746078] | weights | mean E i | no | yes | -2.052299119326257 [-4.393245952153304, -0.003273405547252175] | -5.6895552420633635 [-8.559152515395413, -2.952955799730379] | 9a6d23a (2026-12-15 08:20) → c0580c0 (13:58) |
| **cue fusion q02 + soft step** | **33.23858666158529** | **-3.153272869300288 [-4.613250624703253, -1.77629109195386]** | weights | none | **yes (final candidate)** | yes | -2.865629214851616 [-4.858391082154655, -1.171210784818334] | -3.8114453812757674 [-5.7565915615048455, -1.897435032920248] | 9a6d23a (2026-12-15 08:20) → c0580c0 (13:58) |
| combined refit q02 + soft step | 33.24800282596365 | -3.143856704921923 [-4.574276491106401, -1.86438527230543] | weights | none | yes | yes | -2.921019037408712 [-4.81514810013036, -1.283854595153492] | -3.602244020865456 [-5.72638540634719, -1.6486035927146034] | 9a6d23a (2026-12-15 08:20) → c0580c0 (13:58) |
| combined refit q05 + soft step | 33.02385354019922 | -3.368005990686356 [-4.788334475801, -2.0193425006625523] | weights | mean E i | no | yes | -2.907993877234958 [-4.804118080784651, -1.2453854325930507] | -4.415537547980712 [-6.572667894132501, -2.3458527543978094] | 9a6d23a (2026-12-15 08:20) → c0580c0 (13:58) |

Final candidate: **cue fusion q02 + soft step** (bundle c_fuse_q02_step.g_none.r_frozen; weight manifest 6d90515c…, c85e707
/ f29d8cd), the lowest pooled S among arms that pass every guard and the tolerance rule. Eligible order (stored):
cue fusion q02 + soft step, combined refit q02 + soft step, cue fusion q02, + ceiling contour, discrete + confidence,
soft step + confidence, mixed loss. Its margin over combined refit q02 + soft step is 33.23858666158529 against
33.24800282596365 (point estimates; the rule has no paired comparison between them, as 943b9d6 states).

Against configuration 3, pooled 79: −3.153272869300288 [−4.613250624703253, −1.77629109195386] (stored).
Against discrete + confidence, pooled 79 (derived; equals eval/step4/results.json "c_fuse_q02_step - c" exactly):
ΔS −0.8034012597230671 [−1.495024335706104, −0.08589895588683262]; ΔER_i −0.2943340691685059 [−1.1130273525226795,
+0.5066801290976457]; ΔER_m −1.3124684502776318 [−2.398830584707648, −0.09505134259440787]. Registration: "Each new arm
against c and configuration 3" in 9a6d23a's Scoring (2026-12-15 08:20) → c0580c0 (13:58); registered before result.

Closest guard against configuration 3 (pooled 79; worsening, points; margin 0.5; derived, equals the stored tolerance
block): mean E i +1.3778841076877684 [+0.18168289136256613, +2.664793092217603], lower bound under 0.5. The other guard
lower bounds: leak −2.6316780279010783; mean E m −5.8574943477831996; mean E s_random −0.8861411963754368; mean E d_R
−1.1241760602005908; leaked fraction i −0.26820786158292004; leaked fraction m −7.304781920003407.

Per split S (information; train, val without 084 and val 20 stored in results.json per_split_information; the 42 / the 38
derived, members in the pooled 79 (train + val without 084), n = 41 / 38).

| arm | train (60) | val without 084 (19) | val (20) | the 42 (41) | the 38 (38) | pooled 79 |
|---|---|---|---|---|---|---|
| configuration 3 | 36.839652746760656 | 34.343988503291705 | 35.27251870391302 | 35.87427957519559 | 38.58458274553547 | 36.391859530885576 |
| soft step + confidence | 32.243579312072036 | 35.776222010758744 | 36.27987243662199 | 33.38423733834141 | 33.84053454064281 | 32.987498230986866 |
| discrete + confidence | 33.940013757174334 | 34.184258054492844 | 34.98893239679208 | 33.66248332854679 | 35.9607624421771 | 34.041987921308355 |
| Sobel continuous | 33.17608375256937 | 34.74647039403414 | 36.061043382313365 | 34.10240670376613 | 33.77590411513183 | 33.51927936441076 |
| soft step + confidence, mixed loss | 33.46335998208797 | 36.965704076282215 | 37.31514747833575 | 34.163078012627444 | 35.83379810373676 | 34.15615194977749 |
| soft step + confidence, candidate regions | 31.149872411441077 | 33.56864039772397 | 34.32706281285322 | 32.444602659312935 | 31.365987555088964 | 31.635712187042543 |
| + ceiling contour | 33.66442304696021 | 35.1440972559377 | 35.782334894235426 | 33.69330766142553 | 36.05360716511925 | 33.99922516296279 |
| + level control | 32.67295722695991 | 34.88872273901307 | 35.82404865708596 | 33.40402881548855 | 33.86874883807399 | 33.131656550325964 |
| cue fusion q02 | 33.621648275679 | 33.38075078165964 | 34.31427956294741 | 33.384838788739046 | 35.245016020909205 | 33.61805622880202 |
| cue fusion q05 | 33.10020000992547 | 33.041384265822536 | 34.10722455460466 | 32.93207820659521 | 34.631519088393866 | 33.1337923667037 |
| cue fusion q10 | 32.983792040459015 | 33.673509020643586 | 34.71712013563702 | 33.23577306675047 | 34.05739094299181 | 33.14578079689352 |
| combined refit q02 | 33.38231152844284 | 33.49969898821199 | 34.22546961623338 | 33.17760153610432 | 35.14746891506184 | 33.46190947927311 |
| combined refit q05 | 33.09317427177575 | 33.47639484978541 | 34.20192152430163 | 33.07845619711935 | 34.631519088393866 | 33.2167920483742 |
| Sobel soft step r0 0.5, k 8 | 32.7694132542065 | 34.204163672732214 | 35.59933257979439 | 33.82198045586933 | 32.89502750347211 | 33.09190250722556 |
| cue fusion q02 + soft step | 33.266408488822876 | 32.85009612957101 | 33.87022982937725 | 33.00865036034397 | 34.7731373642597 | 33.23858666158529 |
| combined refit q02 + soft step | 33.291871379652996 | 32.74279999223195 | 33.686722912966246 | 32.953260537786875 | 34.982338724670015 | 33.24800282596365 |
| combined refit q05 + soft step | 32.99407818276037 | 32.9224360592702 | 33.82902066849669 | 32.96628569796063 | 34.16904519755476 | 33.02385354019922 |

Step arms against their base arms (information; registered in 9a6d23a "Scoring"; pooled 79, paired image bootstrap B
2000, rng 0; derived, each equal to eval/step4/results.json's "<step> - <base>" pooled79 entry exactly). ΔER in points.

| step arm | base | ΔS (step − base), pooled 79 [95% CI] | ΔER_i [95% CI] | ΔER_m [95% CI] | registration |
|---|---|---|---|---|---|
| Sobel soft step r0 0.5, k 8 | Sobel continuous | -0.4273768571851946 [-0.9083019144468659, +0.07426585282772949] | -0.5518763796909493 [-1.2734259641774681, +0.17485905567301135] | -0.3028773346794522 [-0.8130081300812997, +0.18225529216417458] | 9a6d23a "Scoring" (2026-12-15 08:20, information) → c0580c0 (13:58); registered before result |
| cue fusion q02 + soft step | cue fusion q02 | -0.37946956721673075 [-0.7882881057959665, +0.05046486749064263] | -0.8094186902133899 [-1.4618374313320903, -0.11851986623236103] | +0.050479555779914254 [-0.3619740825357548, +0.46899118595675426] | 9a6d23a "Scoring" (2026-12-15 08:20, information) → c0580c0 (13:58); registered before result |
| combined refit q02 + soft step | combined refit q02 | -0.2139066533094578 [-0.6361756274418464, +0.2264642155562584] | -0.4782928623988242 [-1.0725513593371463, +0.08061906093482674] | +0.0504795557799087 [-0.6236247104093796, +0.6809708732906415] | 9a6d23a "Scoring" (2026-12-15 08:20, information) → c0580c0 (13:58); registered before result |
| combined refit q05 + soft step | combined refit q05 | -0.19293850817498281 [-0.6615106769662231, +0.26422263418441744] | -0.1839587932303155 [-0.9039961272573785, +0.5199323630515231] | -0.20191822311964036 [-0.7850320585780333, +0.3550057216509759] | 9a6d23a "Scoring" (2026-12-15 08:20, information) → c0580c0 (13:58); registered before result |

Registration of U3: the rule application, 196a811 (2026-12-13 16:23) as amended through 9a6d23a (2026-12-15 08:20) and
027b12f (13:44) → 943b9d6 (13:59); registered before result. The four step arms, 9a6d23a → c0580c0; registered before
result (step values r0 0.5, k 8 chosen on the 12-image Sobel soft step screen, 756c4bd, in-sample for that arm). The 42 /
the 38 columns: not registered for the rule (owner ruling 4d breakdown, derived after the result; post hoc, information).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (459d005 entry lines 16479–16545; 9a6d23a entry lines 16698–16774; ee71882, c85e707, e8e29d5, f29d8cd entries)
- <Project>/pipeline_study/eval/pooled_rule/results.json (SHA-256 6e5e64f7c26a matches illumination_edge/DECISIONS.md @ d05f4ac, entry 459d005): S, ΔS, CI, kind, blocked_by, passes, per-split S
- <Project>/pipeline_study/eval/pooled_rule/tables.md (SHA-256 bb85063efbab matches the same entry)
- training/tools/pooled_rule.py @ d05f4ac, 2026-12-15 (ARMS table incl. the four step arms; rule docstring)
- git log d05f4ac (commit messages of 9a6d23a, d05f4ac)
- illumination_edge/DECISIONS.md @ pipeline-study c82f9ee (head at the time of reading, 2026-12-15 18:54; DECISIONS.md last changed there), entries c0580c0 (lines 17056–17124: step arms scored, solve completion, step4 output SHA-256) and 943b9d6 (lines 17125–17176: the rule re-applied, final candidate, output SHA-256); later entries (db3855b, 3d7b584, 1cf4343, c82f9ee) read for the candidate's name only: unchanged, c_fuse_q02_step
- <Project>/pipeline_study/eval/pooled_rule/results.json (SHA-256 802164a87f21 matches DEC@ps @ c82f9ee, entry 943b9d6, full SHA-256): U3 pooled S, ΔS, CI, kind, blocked_by, passes, complete, eligible order, final candidate, per-split S (no test field in the file)
- <Project>/pipeline_study/eval/pooled_rule/tables.md (SHA-256 88a1bcabe96b matches the same entry, full)
- <Project>/pipeline_study/eval/step4/results.json (SHA-256 85cca65a083c matches DEC@ps @ c82f9ee, entry c0580c0, full): self-check of the derived step-vs-base, step-vs-c and step-vs-configuration 3 values
- <Project>/pipeline_study/eval/step4_train/rows.json (SHA-256 f3a9dd880b30…) and step4_val/rows.json (d5dcf48ccc62…): match c0580c0's 8-hex prefixes f3a9dd88 / d5dcf48c only (prefix-only record; the exact self-check against the two full-SHA files above covers every number taken from them)
- training/tools/pooled_rule.py @ c82f9ee (last changed d05f4ac, 2026-12-15): ARMS (17 arms; sources of the four step arms)
Notes:
- derived (U1b): scripts/report_tables/U_rule_guards_by_scope.py; output report/derived/rule_guards/
  U_rule_guards_by_scope.json (SHA-256 f68ad78a97df…) and .md (a41de333c599…). Inputs (SHA-256, recorded in DEC@ps):
  stage1_rerank60/rows.json b8c726ef5bd7… and results.json 64087bd3e99c… (febbf31 entry); losscheck60/rows.json
  23ee889e5be2… (6c0b387); stage6/rows.json ad5f1244ab88… and results.json 0cbee1117ae9… (validation entry);
  regions60_A/rows.json 9acfe00b3701… (5d3fa9a); cceil_train / cceil_val rows 57d0d0fb21d8… / e6e446602121… (20158c6);
  cfuse_train / cfuse_val rows 3a2224170dab… / ec6becd86832… (471aaf2); cfcomb_train / cfcomb_val rows a53a107373ab… /
  5f43a4092e4f… (771faa6); pooled_rule/results.json 6e5e64f7c26a… (459d005). The c_ceil, c_fuse and c_fcomb rows files
  are recorded only by 8-hex prefixes in DEC@ps; their results.json full SHA-256 are in report-assets
  eval_manifests/summary.json @ 4b68b92, and the exact self-check covers their numbers.
- The DECISIONS 459d005 table and tables.md agree in every number. "All 13 eligible arms" = configuration 3 + the 12
  rows.
- derived (U3): scripts/report_tables/U_final_rule.py (imports U_rule_guards_by_scope.py's copy of pipeline_eval @ d05f4ac;
  pipeline_eval.py unchanged to c82f9ee); output report/derived/final_rule/U_final_rule.json (SHA-256 140ecc1796a0…) and
  .md (654fd8fcde77…). Self-check before any new value, all exact: every stored value in eval/pooled_rule/results.json
  (802164a87f21…; S_cfg3, 16 × S, ΔS [CI], blocked_by, passes, complete, eligible order, final candidate, 3 × 17 per-split
  S and blocked_by); all 1056 paired values (ΔS, ΔER_i, ΔER_m, Δmean E i over 44 pairs × 6 scopes) and every block S in
  eval/step4/results.json (85cca65a083c…); the 12 earlier arms' pooled-79 the 42 / the 38 ΔS [CI] in
  U_rule_guards_by_scope.json (f68ad78a97df…). Inputs as U1b, with pooled_rule/results.json now 802164a87f21… (943b9d6)
  and step4_train / step4_val rows.json (8-hex prefixes, c0580c0).
- The 943b9d6 and c0580c0 DECISIONS tables (2 decimals) agree with the full-precision values in every number.
- U_rule_guards_by_scope.py (U1b) reads eval/pooled_rule/results.json and checks it against 459d005's 6e5e64f7…: since
  943b9d6 that path holds the re-applied output, so the U1b script now stops at its hash check (by design); the 01:10
  file is at eval/pooled_rule_0110/results.json. Its committed outputs are unchanged and were re-checked exactly above.

## V. Test (the single registered look, 2026-12-15 19:41; filled from its committed outputs)
The registered protocol: 196a811 (2026-12-13 16:23), amended e3ff0f4 / e1748bd / 11b2899, restated 9a6d23a; final
candidate fixed by the 13:59 re-application (943b9d6): cue fusion q02 + soft step. The look: pipeline-study ba0d300
(2026-12-15 19:43; run 19:41:04–19:42:15, once). Counts: 20 test images, no exclusions (acharya_mrudula 4, adke_neel 3,
amir_adnan 4, baskar_akilan 2, gade_surabhi 4, taiwei_cui 1, visaria_keval 2); annotated pairs shadow 787, material 656,
long-range 213 (C2); eligible at τ* 0.30: shadow 783, material 474 for every arm (derived count,
scripts/report_tables/V_test_counts.py). 4 glossy test images, all annotator group A; group B 16 (C1).
Outputs, each SHA-256 equal to the value recorded in ba0d300: eval/test_look/results.json ee8b665ca4bb…,
rows.json 585f47f085f5…, tables.md 676a5dd40d66…, protocol/test_look.json b7a78c19fd87…, protocol/test_look.md
c8393188052c…; marker TEST_LOOK_STARTED 20a8691eac4b….

### V1. Primary comparison (one look; 20 test images, no exclusions)
Paired image bootstrap over the 20 test images, B 2000, rng 0, 95% percentile CI. Confirmed iff ΔS < 0 and the CI
excludes 0.

| comparison | n images | n eligible i / m pairs (τ*) | S final candidate | S configuration 3 | ΔS [95% CI] | p | confirmed | registration (commit, date) |
|---|---|---|---|---|---|---|---|---|
| final candidate (cue fusion q02 + soft step) − configuration 3 | 20 | 783 / 474 (derived count) | 39.85846387635999 | 41.082658389511295 | −1.2241945131513035 [−2.4766012045021935, +0.2913671203845826] | 0.105 | no | 196a811, 2026-12-13 (primary unchanged in 9a6d23a, 2026-12-15); final candidate 943b9d6, 2026-12-15 13:59; result ba0d300, 2026-12-15 19:43 |

### V2. Secondary comparisons (Holm step-down, family-wise 0.05, four hypotheses)
p two-sided from the paired bootstrap: 2 × min(share ≤ 0, share ≥ 0), floored at 1/2000. Holm thresholds by rank of p:
0.05/4 = 0.0125, 0.05/3, 0.05/2 = 0.025, 0.05/1 = 0.05; testing stops at the first non-rejection. Ranks and thresholds
other than rank 1 are derived from the registered rule (ba0d300 states only "Holm's first threshold 0.0125"); none is
rejected (protocol/test_look.json holm_reject false for all four).

| hypothesis | metric | Δ [95% CI] | p (raw) | Holm rank | Holm threshold | rejected | registration |
|---|---|---|---|---|---|---|---|
| H1 soft step + confidence − discrete + confidence | S | +0.35000080831595426 [−1.4368277435665087, +2.365798117239421] | 0.863 | 4 | 0.05 | no | 196a811 |
| H2 soft step + confidence, mixed loss − soft step + confidence | S | −1.2884556315372606 [−4.41402006036713, +1.1333525792718395] | 0.477 | 2 | 0.05/3 | no | 196a811 |
| H3 candidate regions − frozen regions (both soft step + confidence) | long-range error | +7.075471698113206 [+0.4852626933618245, +14.60257932225339] | 0.041 | 1 | 0.0125 | no | 196a811 |
| H4 candidate regions − frozen regions (both soft step + confidence) | S | −0.5577380086328176 [−3.0908870852470276, +2.0292330933969915] | 0.603 | 3 | 0.025 | no | 196a811 |

H3's direction is a worse long-range error for candidate regions (ba0d300).

### V3. Guards (every arm against configuration 3, tolerance margin 0.5; weights kind, regions kind for candidate regions)
Closest guard = the guarded metric with the highest CI lower bound (protocol/test_look.json "tolerance").

| arm | role | S | kind | blocked by | closest guard (Δ [CI]) |
|---|---|---|---|---|---|
| configuration 3 | reference | 41.082658389511295 | — | — | — |
| cue fusion q02 + soft step | final | 39.85846387635999 | weights | none | leak-pair mean E +0.23271315642074963 [−0.4475109541770837, +1.0306804862133538] |
| soft step + confidence | secondary H1–H4 | 40.37497777131125 | weights | none | leak-pair mean E −0.046719542565605565 [−0.7090018280217711, +0.7049186556747931] |
| discrete + confidence | secondary H1; fallback candidate | 40.0249769629953 | weights | none | leak-pair mean E −0.17726296074232067 [−0.9149322744135588, +0.5481442293595441] |
| soft step + confidence, mixed loss | secondary H2 | 39.08652213977399 | weights | none | leak-pair mean E −0.6283924576589967 [−1.3769362212000125, +0.0023397682791283106] |
| soft step + confidence, candidate regions | secondary H3, H4 | 39.81723976267843 | regions | none | long-range mean E +5.802110973344027 [+0.1057613648278389, +12.820236627580542] |

Each arm against configuration 3 (ba0d300, as stored: ΔS / Δshadow failure / Δmaterial failure, points, 95% CI):

| arm | S | ΔS | Δshadow | Δmaterial |
|---|---|---|---|---|
| cue fusion q02 + soft step (final) | 39.86 | −1.22 [−2.48, +0.29] | −0.13 [−2.43, +3.02] | −2.32 [−4.85, −0.19] |
| soft step + confidence | 40.37 | −0.71 [−2.61, +1.18] | +2.17 [−0.59, +4.89] | −3.59 [−6.92, −1.28] |
| discrete + confidence | 40.02 | −1.06 [−2.02, +0.15] | −0.64 [−2.53, +1.95] | −1.48 [−3.37, +0.27] |
| soft step + confidence, mixed loss | 39.09 | −2.00 [−3.77, −0.16] | −2.94 [−6.23, +0.49] | −1.05 [−4.15, +1.73] |
| soft step + confidence, candidate regions | 39.82 | −1.27 [−5.18, +1.85] | +4.85 [+1.51, +8.96] | −7.38 [−14.45, −2.58] |

Only the mixed loss's ΔS interval excludes 0; it is not the final candidate and not a registered comparison against
configuration 3 (descriptive).

### V4. Descriptive per-group rows (information only; not registered; no CI or Holm)
Groups as stored in eval/test_look/results.json scopes (the42 = annotator group A's 4 test images, all glossy; the38 =
group B's 16). Δ is the point difference of the stored S values.

| group | n images | S final candidate | S configuration 3 | ΔS (point) |
|---|---|---|---|---|
| all 20 | 20 | 39.85846387635999 | 41.082658389511295 | −1.2241945131513035 |
| group A (all glossy) | 4 | 42.992098935073855 | 44.56830413374556 | −1.576205198671705 |
| group B | 16 | 36.395899458671025 | 36.97112569720502 | −0.575226238533995 |

Sources:
- illumination_edge/DECISIONS.md @ pipeline-study ba0d300, 2026-12-15 19:43 (the single test look; outputs and SHA-256)
- <Project>/pipeline_study/eval/test_look/results.json, rows.json, protocol/test_look.json (SHA-256 equal to ba0d300's record)
- illumination_edge/DECISIONS.md @ d05f4ac (196a811 test protocol; 9770ee4 test stems; 11b2899; 9a6d23a restatement); 943b9d6 (final candidate)
Notes:
- Exploratory post-look test scores for combined refit q02 / q05 + soft step and Sobel soft step r0 0.5, k 8 (owner's
  decision 4) are outside the registered result and are not included here.
- The group-B ΔS and the all-20 values are points from stored S; the per-group rows are descriptive only.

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
| D2_missed_m_stage_attribution | Where missed material pairs are lost (detector step "below threshold / without coarse support" vs step "material more than 2 px from the relaxing step"), all 80, the 42 and the 38 | part_d.py @ 4f651ec | material_trace/results.json (39e7e1d4a29e…, README ✓) | J (background) | not checked (README ✓) |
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
| AB1_forest_dS_12img | Ablation 1 on the 12 screening images: ΔS vs configuration 3 (S 32.75) with paired CIs; Δ shadow / Δ material split | slides_ablation1.py @ 75e680f, 2026-12-13 | pipeline_study/eval/stage1/results.json (registered prefix f7be5b4edf2b248c443b in c62622c; file hash not re-checked here) | E | **match**: weight screen (12 train images) entry (c62622c): soft step + confidence −5.44, Sobel continuous −4.08, candidate + ceiling contour −2.72, discrete + confidence −2.40, discrete candidate −1.00 |
| AB1_scopes_dS_12img | Same, per scope (the 42 vs the 38) | slides_ablation1.py @ 75e680f | stage1/results.json | E | the 38 matches the entry (−10.73, −10.51, −5.41, −3.58, −2.48); the 42's per-arm values are not printed in the entry (it says "within ±1.1"); consistent |
| AB1_forest_dS_60img | Ablation 1 on train 60: ΔS vs configuration 3 (S 36.84); Δ shadow / Δ material; controlled pair soft step − discrete, train / the 42 / the 38 (viewed) | slides_ablation1.py @ 75e680f | eval/stage1_rerank60/results.json (registered prefix 64087bd3e99c3f5aa01f, febbf31) | E | **match**: re-rank entry (febbf31): −4.60 / −3.66 / −2.90 / −2.28; ΔER_i −0.36 / +1.51 / −0.67 / +0.31; ΔER_m −8.84 / −8.84 / −5.13 / −4.87; soft step − discrete −1.70 / −0.68 / −3.33 |
| AB1_scopes_dS_60img | Same, per scope | slides_ablation1.py @ 75e680f | as above | E | **match** (the 42: −3.28 / −2.17 / −2.60 / −2.00; the 38: −7.17 / −6.92 / −3.84 / −2.73) |
| AB1_panel_adke_neel_054 | adke_neel_054: input and the six arms' smoothness weights on one scale (0.05–1), crop on the cast shadow over tactile paving (viewed; arm letters a–f in titles) | slides_panel_054.py @ a77e619, 2026-12-12 | pipeline_study/bundles/<arm>.g_none.r_frozen/adke_neel_054.npz (bundle manifests pinned in DECISIONS; per-file hashes not checked here) | E | no numbers |
| AB2_loss_terms_stage2 | Ablation 2 (12 images): S, shadow and material failure per loss term × weight (soft step + confidence, discrete + confidence, Sobel continuous) | slides_ablation2.py @ a633664, 2026-12-13 | eval/stage2_all/results.json (SHA-256 38764a626bab358a6689… matches 679c629), stage2_rank.json | F | **match**: S values per combination as in f9cf5ad / 679c629; soft step + Hessian ER_i 7.7 % (stored 0.076923) |
| AB2_mix_vs_first_12img | Loss term for soft step + confidence (12 images): S / shadow / material per scope, first derivative vs mixed | slides_mix60.py @ 84f8ef3 | eval/stage2_all/results.json (as above) | F | **match** (27.31 / 27.29 / 31.49 vs 28.05 / 26.85 / 35.84; f9cf5ad). The 60-image version (+1.22) has no figure |
| AB3_stage3_geometry_12img | Geometry screen (12 train images): S, shadow, material per geometry for first-derivative and mixed loss, with the pre-screen's predicted new material relaxation | slides_stage34.py @ d39d15b, 2026-12-13 | eval/stage3/results.json (registered prefix 84800b435effd2ed479e, f494de3) | G | **match** (27.31, 27.39, 28.33, 29.87, 28.05, 28.41, 29.55, 30.32; carry none and depth) |
| GL1_gloss_within42 | Gloss within the 42: split and long-range error, glossy vs non-glossy; long-range pairs fail across region groups (57.0 % vs 0.0 % glossy; 46.5 % vs 1.6 % non-glossy); blind-labelled visible reflection, failing vs passing (viewed) | slides_gloss.py @ 4d15925, 2026-12-13 | reflection_sizing/followups/followups.json (843822e2…, recorded in bf3f69f), reflection_labels/step1.json (488ab971…, recorded in e8fb6a3) | R | **match**: reflection-sizing a99ebab entries bf3f69f (−11.3 [−31.7, +4.7]; +15.4 [+3.4, +27.9]; 0 of 49 / 57.0; 2 of 127 / 46.5) and e8fb6a3 (+0.0, +0.5, +7.7 [+1.4, +12.8]) |
| REG_tradeoff_12img | ΔS against Δlong-range vs soft step + confidence with frozen regions, 20 region / linking arms on the 12, with the acceptance region | region_tradeoff.py @ 58418d6, 2026-12-13 (data: region_tradeoff_data.py) | sources/region_tradeoff.json (no registered hash); per-stage rows.json | H | not checked independently (README: 52 checks against the stored rank blocks pass) |
| REG_tradeoff_12img_without_075 | Same, 11 images without taiwei_cui_075 | as above | as above | H | not checked independently |

**Other figure-like outputs** that could serve the needed figures (not in slides/):

| path | what it shows | provenance | hash status |
|---|---|---|---|
| <Project>/pipeline_study/eval/stage1_panel4/panels/{adke_neel_054, taiwei_cui_070, taiwei_cui_075, taiwei_cui_084}.png | Weight screen (12 train images) panels, arms a–e (weights, R, L) | pipeline_eval, weight screen entry c62622c | **all four match** the registered prefixes (ee8f145270ee…, c232df34d61d…, 709b2ee99173…, 3a583975af42…) |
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
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (weight screen (12 train images) c62622c, weight re-rank (60 train images) febbf31, loss-term screen (12 train images) f9cf5ad / 679c629, geometry screen (12 train images) f494de3, validation (val 20 / val without 084) 87f7ae3: values and panel hashes)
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

**Sign convention:** S = 100 × Split at τ* 0.30 = 100 × (ER_i + ER_m) / 2. It is an **error score: lower is better**. A negative ΔS (arm − reference) is an improvement (weight screen entry c62622c: "lower is better").
Short arm names in the claim column follow the plain names: soft step + confidence, discrete + confidence, Sobel continuous.
Status: match / rounding only / mismatch / MISSING (or derived). "Derived" means arithmetic on committed numbers, shown.

| # | claim | presentation value | committed value (stored precision) | source | status |
|---|---|---|---|---|---|
| 1 | configuration 3, val without 084: S | 34.3 | 34.34 | d05f4ac DECISIONS, validation entry 87f7ae3 (2026-12-13) | rounding only |
| 2 | configuration 3, val without 084: material failure | 54.5 % | 54.52 (also "14.2 / 54.5" in the Retinex entry) | d05f4ac DECISIONS, e_conf / e_cand at the optimum (2026-12-14), table row configuration 3; 4b68b92 DECISIONS Retinex entry 7c4eb85 (2026-12-12) | rounding only |
| 3 | train 60: soft step − configuration 3, ΔS | −4.60 [−6.89, −2.33] | −4.60 [−6.89, −2.33] (paired 95% image bootstrap) | d05f4ac DECISIONS, weight re-rank (60 train images), febbf31 (2026-12-12) | match |
| 4 | train 60: S configuration 3 → soft step | 36.8 → 32.2 | 36.84 → 32.24 | febbf31 | rounding only |
| 5 | train 60: Δ material failure (soft step) | −8.8 | −8.84 [−11.71, −6.33] | febbf31 | rounding only |
| 6 | train 60: Δ shadow failure (soft step) | −0.4 | −0.36 [−4.31, +3.37] | febbf31 | rounding only |
| 7 | weight screen (12 train images): soft step ΔS | −5.44 | −5.44 [−10.42, −1.26] | d05f4ac DECISIONS, weight screen entry c62622c (2026-12-12) | match |
| 8 | train 60: Sobel continuous ΔS, blocked by the shadow guard | −3.66 (blocked) | −3.66 [−5.98, −1.50]; blocked: shadow-pair mean E +2.76 [+0.78, +4.56] points | febbf31 | match |
| 9 | train 60: soft step − discrete + confidence | −1.70 | −1.70 [−3.09, −0.37] | febbf31 | match |
| 10 | Hessian with soft step: shadow failure 12.1 % → 7.6 % | 12.1 → 7.6 | 12.1 → **7.69** (stored 0.07692307692307693 = 38 / 494 shadow pairs, 12 train images; tables.md prints 0.077; README caption 7.7 %) | d05f4ac DECISIONS weight screen c62622c (2026-12-12) ("d lowers ER_i 17.0 → 12.1 %"); loss-term screen f9cf5ad (2026-12-13) (ΔER_i vs configuration 3 −9.31, vs first derivative −4.45); pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab… matches 679c629) | **mismatch** (7.69 rounds to 7.7, not 7.6); see M1 |
| 11 | Hessian: material +21 to +24 | +21 to +24 | "+20.7 to +24.1" (Hessian and Laplacian, soft step and discrete + confidence, vs first derivative); soft step + Hessian alone: +22.94 (stored vs_best ER_m) | f9cf5ad | rounding only (the range covers both terms and both weights, not soft step + Hessian alone) |
| 12 | mixed loss: material +4.5 (12 images) | +4.5 | +4.5 (soft step; +6.0 for discrete + confidence) | f9cf5ad | match |
| 13 | mixed − first derivative on 60 | +1.22 [+0.27, +2.23] | +1.22 [+0.27, +2.23] | d05f4ac DECISIONS loss-term re-rank on 60, 6c0b387 (2026-12-13) | match |
| 14 | Laplacian: S moved > 0.5 between stop-at-G and 2× for discrete + confidence and Sobel continuous | > 0.5 | discrete + confidence +0.65 (unstable); Sobel continuous −0.58 (unstable) | f9cf5ad; loss-term screen addendum 679c629 (2026-12-13) | match |
| 15 | geometry: depth ΔS (vs geometry none) | +0.07 | +0.07 [−1.25, +1.96] (first derivative) | d05f4ac DECISIONS geometry screen (12 train images) f494de3 (2026-12-13) | match |
| 16 | geometry pre-screen: new material relaxed | 5–28 % | 5.3 / 13.4 / 27.5 % (depth / depth + folds / full); the entry's text says "5 → 13 → 28 %" | f494de3 | rounding only |
| 17 | linking: 12 hard-link variants, long-range | −3.4 to −7.4 | −3.38 to −7.43 (entry text: "actual −3.4 to −7.4") | d05f4ac DECISIONS B (region variants on the 12), 123e158 (2026-12-13) | rounding only |
| 18 | linking: 12 hard-link variants, ΔS | +2.3 to +5.6 | +2.31 to +5.62 | 123e158 | rounding only |
| 19 | lift-only: ΔS | +3.7 to +9.6 | +3.67 to +9.64 (soft link with lift-only merge, against its own base; against frozen +0.67 to +6.64) | d05f4ac DECISIONS re-run lift-only soft link on the 12, aec53e9 (2026-12-14); hard linking (lift-only merge guard) on the 12, a271324 (2026-12-13) | **mismatch in scope**: matches the soft link against its own base only; against frozen (the carry's reference) the soft link is +0.67 to +6.64 and the hard link +2.04 to +4.95; see M7 |
| 20 | val 19: soft step − configuration 3 | +1.43 [−0.55, +3.34] | +1.43 [−0.55, +3.34] | validation 87f7ae3 | match |
| 21 | val 19: Δ shadow failure (soft step) | +5.58 [+2.11, +9.22] | +5.58 [+2.11, +9.22] | 87f7ae3 | match |
| 22 | val 19: discrete + confidence − configuration 3 | −0.16 | −0.16 [−1.42, +1.02] | 87f7ae3 | match |
| 23 | val 19: soft step − discrete + confidence | +1.59 [+0.47, +2.94] | +1.59 [+0.47, +2.94] | 87f7ae3 | match |
| 24 | diagnosis: 32 of 42 partly relaxed | 32 of 42 | 32 of the 42 newly failing shadow pairs (val without 084) are pairs soft step relaxes ("relaxed, failed on the solve side", relaxation ≥ 0.5) | d05f4ac DECISIONS validation diagnosis d807f41 (2026-12-13) | **count matches, wording does not**: 32 is relaxed ≥ 0.5 (5 of them ≥ 0.9). Partly relaxed in [0.5, 0.9) is 27 of 42 (derived, J.1); see M2 |
| 25 | diagnosis: median relaxation | 0.73 | 0.730 [q1 0.652, q3 0.827], on the **36** relaxed pairs of **all val (20)**; configuration 3 relaxes them at 0.950. On the 32 of val without 084: median 0.7388995289802551 (derived) | d807f41 | **mismatch in scope** if read with claim 24 (36 pairs on 20 images, not the 32 on 19); value matches; see M3 |
| 26 | diagnosis: partial relaxation from confidence | 70 % | "70 %" of partial shadow pairs (relaxation in [0.5, 0.9)) on **train**: (401 + 339) / 1059; step 30.1 % | d05f4ac DECISIONS strength checks on train, 64317e3 (2026-12-13) | **mismatch in scope**: a train figure (60 train images), not part of the val diagnosis; no val counterpart is committed; see M4 |
| 27 | review: shadow failing, configuration 3 / soft step / discrete + confidence | 66 / 92 / 74 | 66 / 92 / 74 (val without 084, eligible 466) | 4b68b92 DECISIONS straddle sensitivity, df8e584 (2026-12-14) | match |
| 28 | review: material failing | 241 / 229 / 232 | 241 / 229 / 232 (val without 084, eligible 442) | df8e584 | match |
| 29 | review: genuine material failing | 145 / 142 / 137 | not found | – | **MISSING** (checked: DECISIONS at 4b68b92, d05f4ac, 35c2973, 872c20d, a99ebab; report_assets/review/** md/json; sizing/summary.md @ 4b68b92) |
| 30 | review: reflection material failing | 30 / 23 / 26 | not found | – | **MISSING** (as #29) |
| 31 | 084: shadow pairs failing of 97 | 55 / 67 / 63 | derived: val 20 failing 121 / 159 / 137 minus val without 084 66 / 92 / 74 = **55 / 67 / 63**; eligible 563 − 466 = 97 | df8e584 | match (derived by subtraction) |
| 32 | 084: 51 shadow pairs on one line | 51 | "Upper rail line (51)"; Part L2 table 51 pairs | d05f4ac DECISIONS 2026-11-30 084 follow-up; 2026-12-03 Phase 7m Part L2 | match |
| 33 | G = largest duality gap among the 72 weight-screen solves | ≈ 0.037 | G = 0.0374725623221707 ("the largest relative gap at stop among the 72 [weight screen] screen12 solves", configuration 3 on baskar_akilan_051) | 35c2973 DECISIONS, 2026-12-12 amendment 5 (file last change 1960edb, 2026-12-13); d05f4ac DECISIONS "G = 0.03747" | match |
| 34 | single cue: texture continuity AUC | 0.60 | "AUC of D 0.56–0.60" | 872c20d illumination_edge/docs/cue_summary_for_report.md (2026-12-14), row 11 (round 6, e85615b); d05f4ac DECISIONS round 6 heading "AUC 0.56–0.60" | **mismatch in wording**: 0.60 is the best of six descriptor settings (0.604 [0.559, 0.647]); the committed summary is the range 0.56–0.60; see M8 |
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
| 47 | gloss: long-range failures across vs within groups | 57 % vs 0 % | 57.0 % vs 0.0 % (0 of 49), **glossy images, configuration 3**; non-glossy 46.5 vs 1.6 % | bf3f69f | rounding only in value; **mismatch in wording** if "d" is read as the soft step arm: "d" here is the long-range pair type (d_R), under configuration 3; see M5 |
| 48 | gloss: blind labels | 1,442 | 1,442 pairs (yes 142, no 1,279, unsure 21) | bf3f69f; e8fb6a3 (2026-12-13) | match |
| 49 | gloss: visible reflection in failing material pairs | +7.7 points | +7.7 [+1.4, +12.8] (m pairs, configuration 3, 17 glossy images, unsure as no) | a99ebab DECISIONS reflection labels, e8fb6a3 | match |
| 50 | 084: median angle, rail line (51) | 8.8° | 8.8° in report_assets/review/isd084/README.md and numbers.json (**not committed, no registered hash**) | script isd084_diag.py @ 4b68b92 (b1e375d, 2026-12-14); no DECISIONS entry | **MISSING** (uncommitted value equals) |
| 51 | 084: median angle, wall cast shadow (6) | 12.3° | 12.3° (uncommitted, as #50) | as #50 | **MISSING** |
| 52 | 084: median angle, lower rail (33) | 3.0° | 3.0° (uncommitted) | as #50 | **MISSING** |
| 53 | 084: median angle, stairs (7) | 1.5° | 1.5° (uncommitted) | as #50 | **MISSING** |
| 54 | other 19 val images: median angle (467) | 1.5° | 1.5° over 467 shadow pairs (466 eligible) (uncommitted) | as #50 | **MISSING** |
| 55 | red log excess: line / blue wall / other 19 | +0.61 / +0.24 / −0.003 | +0.609 / +0.243 / −0.003 (uncommitted) | as #50 | **MISSING** |
| 56 | line pairs failing: configuration 3 | 48 of 51 | 48 / 51 (Part L2 "base", i.e. configuration 3's stored 20k rows; the weight screen reproduces them) | d05f4ac DECISIONS 2026-12-03 Phase 7m Part L2 (taiwei_cui_084's four pair groups) | match |
| 57 | line pairs failing: discrete + confidence and soft step | 51 and 51 | 51 / 51 for both, in the uncommitted isd084 README only | as #50 | **MISSING** (derivable from pairs_full.json, hash 6b9f597b… recorded in df8e584, but only with the line's pair ids; isd084/pairs.csv has no recorded hash) |
| 58 | three-layer: option A recovers about 92 % of S | ~92 % | Σ S 76,432 of the true 82,896 = 92.2 % at stop (round 3; 93.6 % after round 1). This S is the **synthetic specular layer** of I = R·L + S, CPU test scene, not the summary score | 7fc055c DECISIONS, three-layer amendment 2 tests (2026-12-13) | **mismatch in context**: the value rounds correctly, but it is option A's share of a synthetic specular layer in a CPU unit test that failed; the prototype's result is "neither A nor B passes (23 pass, 4 fail)", no real image decomposed, GPU run not started; see M6 |

### Mismatch details
Each entry gives the committed wording verbatim (quotes keep the committed text, including internal arm letters and any
stage numbers in it), the scope, and the status. "DECISIONS" = illumination_edge/DECISIONS.md. Pipeline-study entries
are read at d05f4ac (file last change f29d8cd, 2026-12-15); the hash after "entry" is the commit that added the text.
In quotes, "d" = soft step + confidence, "c" = discrete + confidence, unless said otherwise (M5).

**M1. Hessian with soft step: 12.1 % → 7.6 % (row 10).**
- Committed wording:
  - DECISIONS @ d05f4ac, weight screen entry c62622c (2026-12-12): "Per type at τ*: d lowers ER_i 17.0 → 12.1 % and
    ER_m 48.5 → 42.5 %."
  - DECISIONS @ d05f4ac, loss-term screen entry f9cf5ad (2026-12-13), table against configuration 3 (columns S, ΔS,
    ΔER_i, ΔER_m, Δleak, Δlong-range, blocked by): "| d + hessian | 36.55 | +3.80 [−0.86, +8.43] | −9.31 | +16.92
    [+11.95, +21.88] | −4.23 | +6.08 | mean E m, leaked m |".
  - Same entry, shadow-residual table (last column "ΔER_i vs first derivative"): "| d + hessian | 0.1000 | −3.95
    [−6.84, −1.98] | −3.53 [−5.52, −1.28] | −4.45 [−7.10, −1.94] |".
  - No DECISIONS entry prints soft step + Hessian's own shadow failure rate. It is stored as ER_i@0.30 =
    0.07692307692307693 in <Project>/pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab… matches the
    loss-term screen addendum entry 679c629, 2026-12-13); tables.md prints "0.077 [0.047, 0.113]" (89cdf0588a71…
    matches 679c629).
- Scope: loss-term screen, the 12 screening train images (6 from the 42, 6 from the 38); soft step + confidence,
  geometry none, frozen regions; Hessian loss ranked on the 2× solution (the stop-at-G save gives the same rate);
  τ* 0.30; shadow pairs pooled over the 12 images. Derived counts (XC_mismatch_scopes.py, below): failing / eligible
  shadow pairs 84 / 494 (configuration 3, 20k snapshot) → 60 / 494 (soft step, first-derivative loss) → 38 / 494
  (soft step + Hessian), i.e. 17.0 → 12.1 → 7.69 %. The Hessian arm is blocked by the material guards (ΔER_m +16.92
  against configuration 3).
- Status: **mismatch**. 7.69 % rounds to 7.7, not 7.6. (12.1 − 4.45 = 7.65 from the rounded entry values; the exact
  rate is 38 / 494.)

**M2. "32 of 42 partly relaxed" (row 24).**
- Committed wording, DECISIONS @ d05f4ac, validation diagnosis entry d807f41 (2026-12-13):
  - "**2. Shadow pairs failing under d and passing under configuration 3 (val): 55; 42 without 084.**", table row
    "| relaxed (failed on the solve side) | 36 | 32 | 49 | 41 |" (columns: d, all val / d, without 084 / c (same
    pairs), all val / c, without 084).
  - Verdict: "**Solve side:** of the 42 newly failing shadow pairs in the decision scope, 32 are pairs that d does
    relax. They fail on the solve side, at a relaxation of about 0.73, where configuration 3 gives 0.95."
  - A different 27 in the same entry: "Without 084, four images carry 27 of 42." (newly failing pairs per image; the
    four are not named).
- Definition of "relaxed": registration entry 8efa6d9 (2026-12-13): "**relaxed:** d's relaxation at the pair (max over
  the pixels within 1 px of the segment, as every pair readout; 0.95·R_d) ≥ 0.5. Then the pair failed on the solve
  side." In the source, illumination_edge/pipeline_weights.py @ d05f4ac (last change ad1b70e, 2026-12-12) writes the
  pair value as the maximum, over the pixels within 1 px of the A–B segment (m_confusion.seg_hits), of 1 − w; for this
  arm 1 − w = 0.95·R, so the maximum possible value is 0.95. training/tools/stage6_diag.py @ d05f4ac (d807f41) reads
  that value from weights/export_pairs.json and calls a pair relaxed at ≥ 0.5.
- "Partly relaxed" as committed: strength checks registration 23f6e14 and result 64317e3 (2026-12-13) define partial
  relaxation as d's relaxation in [0.5, 0.9) (bands "< 0.5, 0.5–0.8, 0.8–0.9 and ≥ 0.9").
- Scope: val without taiwei_cui_084 (19 images); shadow pairs eligible at τ* 0.30 that fail under soft step + confidence
  (its validation run: first-derivative loss, longer solution) and pass under configuration 3 (its 20k validation run):
  42. Binned by d's relaxation (derived, scripts/report_tables/J_partial_newfail.py, input stage6_diag/results.json
  SHA-256 7f95c8e27515… recorded in full in d807f41): < 0.5: 10; [0.5, 0.9): **27**; ≥ 0.9 (to the 0.95 maximum): 5.
  On val (20): 19 / 31 / 5 of 55. The 10 not relaxed are 7 suppressed by the confidence term (4 outside the cone) and
  3 weak soft step (d807f41 table).
- Status: **count matches, wording does not.** 32 = relaxed ≥ 0.5 (committed). Partly relaxed, [0.5, 0.9), is 27 of 42
  (derived).

**M3. Median relaxation 0.73 (row 25).**
- Committed wording, d807f41 (2026-12-13): "On the 36 relaxed pairs, d's relaxation has median 0.730 [q1 0.652, q3
  0.827]. Configuration 3 relaxes the same pairs at 0.950 (all quartiles)." The verdict (quoted in M2) attaches
  "about 0.73" to the 32 of the decision scope.
- Scope: val (20 images, taiwei_cui_084 included); the 36 newly failing shadow pairs (as in M2) with d's relaxation
  ≥ 0.5; quantiles np.median / np.percentile 25, 75 (stage6_diag.py q()). Stored: median 0.7301338613033295, q1
  0.651962161064148, q3 0.8268843442201614. The 36 lie on 11 images: acharya_mrudula_039 2, acharya_mrudula_079 4,
  adke_neel_074 1, adke_neel_083 3, amir_adnan_023 5, baskar_akilan_004 1, gade_surabhi_013 1, taiwei_cui_084 4,
  visaria_keval_017 5, visaria_keval_036 4, visaria_keval_069 6 (derived).
- Derived for the decision scope (XC_mismatch_scopes.py): the 32 of val without 084: median 0.7388995289802551, q1
  0.651962161064148, q3 0.8455701321363449; the 4 on 084: median 0.6687441766262054.
- Status: **value matches; scope differs.** The committed 0.730 is over 36 pairs on val (20). The committed verdict
  pairs it with the 32 of val without 084, whose median is 0.739 (derived).

**M4. 70 % of partial relaxation from the confidence factor (row 26).**
- Committed wording, DECISIONS @ d05f4ac, strength checks result entry 64317e3 (2026-12-13): "**Shadow pairs, n
  1059:** step 319 (fail 13.2 %); confidence suppression inside the cone 401 (fail 24.2 %); cone alignment, i.e.
  confidence on an off-cone colour change, 339 (fail 36.0 %)." and "**For shadows, 70 % of the partial pairs are
  partial because of the confidence factor, not the soft step.** The step-sourced partial shadow pairs fail least
  (13 %)." and "**Selective-d not built:** the step sources 30.1 % of the partial shadow pairs, under the registered
  50 %."
- Scope: train only (60 images); the weight re-rank (60 train images) solve of soft step + confidence (first-derivative
  loss, geometry none, frozen regions, 20k cap); shadow pairs eligible at τ* 0.30 with d's relaxation
  in [0.5, 0.9), n 1059; relaxation = "the maximum over the pair's band of the arm's relaxation 1 − w, which is ≤ 0.95"
  (registration 23f6e14); source = the factor with the larger shortfall at the band's argmax pixel. (401 + 339) / 1059
  = 0.6987724268177526 (arithmetic). The registration states the direction came from the val diagnosis; item 2 is
  computed on train only, and no val counterpart of the 70 % is committed.
- Status: **mismatch in scope**: a train figure, not a val figure.

**M5. "d" in the gloss numbers (rows 46–47).**
- Committed wording, DECISIONS @ a99ebab (file last change a99ebab, 2026-12-13), follow-ups 1–3 entry bf3f69f
  (2026-12-12):
  - Heading: "long-range failures sit on d pairs split across region groups".
  - "**3. Long-range (d_R) failure rate, pooled, τ\* (%):**", row "| region group in configuration 3's material term
    (same / different) | **0.0 (0 of 49) / 57.0 / −57.0 [−66.9, −47.1]** | **1.6 (2 of 127) / 46.5 / −44.9 [−55.1,
    −33.6]** |" (columns: glossy (17) / non-glossy of the 42 (25)).
  - "Reading: d pairs fail almost only when the region map separates the two patches."
  - "Train + val (descriptive): split −1.2 [−10.4, +7.6], leak −0.6, long-range **+15.4 [+3.4, +27.9]**."
  - Registration f669522 (2026-12-12): "**"d" in follow-up 4 = d_R:** the only d kind with a pass / fail. d_L and
    unscored d pairs are not eligible."
- Scope: "d" is the **long-range pair type** (d_R, the scored long-range pairs), not the soft step arm. Arm:
  configuration 3 (configuration 3's optimum, cap 40,000, training/outputs/phase7m/M/e2e_cfg3;
  not the pipeline-study 20k snapshot). Images: the 42 only, train + val pooled (descriptive; in-sample for
  configuration 3's selection): 17 glossy (13 train, 4 val) and 25 non-glossy (taiwei_cui_084, val, is non-glossy and
  is not excluded in item 3's wording). τ*; region groups from configuration 3's material term; bootstrap 10,000
  resamples, seed 0 (sizing registration). 57.0 % vs 0.0 % is the glossy images only; non-glossy 46.5 % vs 1.6 %.
- Status: values match (57 / 0 rounds 57.0 / 0.0); **mismatch in wording** wherever "d" is read as the soft step arm.

**M6. Three-layer "about 92 %" and the prototype's result (row 58).**
- Committed wording, DECISIONS @ 7fc055c (three-layer branch; file last change 7fc055c, 2026-12-13), amendment 2 tests
  entry 7fc055c:
  - Heading: "Three-layer prototype, amendment 2 tests: neither A nor B passes (23 pass, 4 fail); S per round and where
    the rest goes (RESULTS, CPU only; branch three-layer)".
  - "**Σ S per round** (true 82,896; λ_S 15; cap 20,000 per round):", row "| A | 77,591 (93.6 %) | 76,691 (92.5 %) |
    76,432 (92.2 %) | – | S change 0.35 % | 0.079 / 0.089 / **0.153** | 1475 / 1183 / 573 |" (columns: rounds 1–4,
    stop, rel. L1 R / G / B, peak R / G / B against true 1500 / 1200 / 600). Option B: 72,698 (87.7 %) at round 4,
    stopped at K.
  - "A: 6,188 missing; 29 % in L, 68 % in R, 4 % noise and floor."
  - "**Decision rule:** neither option passes, so the GPU prompt is not updated. Stopped."
- Context: S is the specular layer of I = R·L + S on the rebuilt **synthetic** 40 × 56 scene (four regions; a cast
  shadow band; a coloured Gaussian blob, σ 2 px; noise N(0, 5²)), solved on CPU (amendment 2 registration ae757cb,
  2026-12-13). Option A leaves the masked pixels out of round 1's material term. 92.2 % = Σ Ŝ / Σ S at stop. The S
  test needs relative L1 ≤ 15 % per channel and peak within 10 %; A's blue channel is 0.153, so A fails. No real image
  was decomposed beyond the 48 × 64 parity crop, and the GPU run was never started.
- Summary result: round 1 (entry 045c12e, 2026-12-13): "CPU tests (12 pass, 2 synthetic-recovery tests fail)";
  amendment 2 (7fc055c): "neither A nor B passes (23 pass, 4 fail)". The registered condition "code and CPU tests
  pass" was not met in either round.
- Tests, training/tests/test_three_layer.py @ 7fc055c (file last change ae757cb, 2026-12-13; 27 cases). Round 1 ran
  the d4bcb51 version (14 cases). The DECISIONS entries record pass / fail by group, not by test name; the mapping
  below follows the groups and failure descriptions named there.

  | test (cases) | what it checks | round 1, 045c12e | amendment 2, 7fc055c |
  |---|---|---|---|
  | test_label_components_min_size_dilation_and_classes (1) | mask components: minimum size, 2 px growth, classes and segments apart | pass | pass |
  | test_link_groups_threshold (1) | linking at 70 % | pass | pass |
  | test_group_eligible_keeps_low_S_half (1) | 50th-percentile eligibility | pass | pass |
  | test_body_anchor_is_median_of_small_S_pixels (1) | median body anchor (new in amendment 2) | – | pass |
  | test_s_update_nonnegative_and_zero_outside_M (5, seeds 0–4) | S ≥ 0, zero outside M and without anchor | pass (5) | pass (5) |
  | test_anchor_map_missing_labels (1) | anchors for missing labels | pass | pass |
  | test_qproblem_without_body_is_the_parent (1) | per-pixel quantile problem equals the parent without bodies (new) | – | pass |
  | test_qproblem_body_regions_pinball_and_step (1) | per-pixel quantile pinball and step (new) | – | pass |
  | test_stiffen_links_only_unrelaxed_links_inside_M (1) | option B link stiffening (new) | – | pass |
  | test_parity_with_existing_solver_when_mask_empty (round 1: 1; amendment 2: 3, none / A / B) | bit-equal to pd_fast.solve with M empty | pass | pass (3) |
  | test_warm_restart_from_own_state_continues (1) | warm restart continues the run | pass | pass |
  | test_precondition_arm_d_alone_recovers_scene (1) | soft step + confidence alone meets the R and L rule without S (new) | – | pass |
  | test_power_arm_d_alone_puts_blob_into_L (1) | soft step + confidence alone puts the blob into L (new) | – | pass |
  | test_synthetic_recovers_S (round 1: 1; amendment 2: 2, A / B) | S rel. L1 ≤ 15 %, peak within 10 % | **fail** (rel. L1 0.72 at K = 4) | **fail** (A: blue 0.153; B: 0.236 / 0.245 / 0.342) |
  | test_synthetic_recovers_R_and_L (round 1: 1; amendment 2: 2) | R and L rule | **fail** (region 1 p99 0.157 against < 0.1) | pass (2) |
  | test_synthetic_shadow_lands_in_L_not_S (2, A / B; new) | S on M ∩ shadow at ≤ 1 % of pixels; L step within 0.02 | – | **fail** (2; 2 of 160 pixels = 1.25 %) |
  | test_synthetic_rounds_and_identity (round 1: 1; amendment 2: 2) | 2–4 rounds, warm restarts, I = R·L + S | pass | pass (2) |
  | **total** | | 12 pass, 2 fail | 23 pass, 4 fail |
- Status: **mismatch in context.** 92.2 % rounds to about 92 %, but it is option A's share of a synthetic layer in a
  failed CPU test, not a result on images and not the summary score S.

**M7. Lift-only ΔS +3.7 to +9.6 (row 19).**
- Committed wording:
  - Soft link, DECISIONS @ d05f4ac, entry aec53e9 (2026-12-14): heading "re-run lift-only soft link on the 12: every
    setting raises S against its base and against frozen; none is eligible, so the exploratory carry is empty"; rows
    "| v2f liftfc 3e-4 (31.16) | +3.85 [+0.72, +7.84]; −0.20 / +7.89; LR +2.70 | (base) | no |" … "| v2b liftfc 1e-2
    (33.95) | +9.64 [+3.61, +15.84] against cand | +6.64 [−2.00, +14.52] | leak m |" (columns: against its base /
    against frozen / blocked).
  - Hard link, DECISIONS @ d05f4ac, entry a271324 (2026-12-13): heading "exploratory hard linking (lift-only merge
    guard) on the 12: all four raise S against frozen (+2.0 to +5.0; +1.7 to +2.8 without taiwei_cui_075); none is
    point-eligible, none carried; the guard does not reduce the material cost"; ΔS rows from +2.04 [−2.47, +6.02]
    (candidate-region variant, lift 0.1) to +4.95 [−0.35, +9.16] (frozen-region variant, lift 0.2).
- Scope: the 12 screening train images, in-sample screens; soft step + confidence, first-derivative loss, geometry none;
  frozen S 27.31, candidate regions S 24.31.
  - Soft link: six settings, lift-only with floor + ceiling, no gauge pin, λ 3e-4 / 1e-3 / 1e-2, three on frozen
    regions and three on candidate regions; 40k solutions where they exist. Against its own base +3.67 to +9.64;
    against frozen +0.67 to +6.64 (frozen-region settings, whose base is frozen: +3.85, +5.57, +6.33; candidate-region
    settings: +0.67, +4.73, +6.64). The six earlier gauge pin + floor arms were retired unscored.
  - Hard link: four variants (lift-only merge guard, lift 0.1 / 0.2, one linking variant on candidate regions and one
    on frozen regions), cap 20,000; against frozen +2.04 to +4.95.
- Status: **mismatch in scope.** "+3.7 to +9.6" is the soft link against its own base. Against frozen, which the carry
  rule uses, the soft link is +0.67 to +6.64. The hard link's lift-only range is +2.04 to +4.95. Nothing was carried.

**M8. Texture continuity AUC (row 34).**
- Committed wording:
  - DECISIONS @ 872c20d (contour-on-d; file last change 10d97b8, 2026-12-14; the entry is also in d05f4ac), round 6
    entry e85615b (2026-12-14): heading "texture
    continuity (c_tex) fails the screen; the dissimilarity ranks m above i only weakly (AUC 0.56–0.60), no setting has
    a positive net, and every setting loses to its level control"; row "| AUC [95% CI] | **0.604** [0.559, 0.647] |
    0.599 [0.556, 0.643] | 0.572 | 0.588 | 0.561 | 0.571 |" (descriptor settings w7 o3, w7 o5, w11 o3, w11 o5, w15
    o3, w15 o5); "Its AUC 0.604 clears 0.6 by 0.004, inside its CI [0.559, 0.647]."
  - illumination_edge/docs/cue_summary_for_report.md @ 872c20d (2026-12-14), row 11: "AUC of D 0.56–0.60".
- Scope: train only (60 images); pair level, no solve; AUC of the texture dissimilarity D, material against shadow
  pairs, among pairs relaxed by discrete + confidence (2,141 shadow, 1,051 material; abstained at D = 0); six
  descriptor settings; CIs as printed in the entry (CI only for the two w7 settings).
- Status: **mismatch in wording.** 0.60 is the best setting (0.604). The committed summary is the range 0.56–0.60, and
  the round failed its bar (best net −0.01).

Sources:
- illumination_edge/DECISIONS.md @ d05f4ac, 2026-12-15 (last change f29d8cd). Entries: weight screen (12 train images) c62622c; weight re-rank (60 train images) febbf31; loss-term screen (12 train images) f9cf5ad and addendum 679c629; geometry screen (12 train images) f494de3; loss re-rank 6c0b387; region variants 123e158; hard linking with lift-only merge guard a271324; lift-only soft link re-run aec53e9; validation 87f7ae3; validation diagnosis registration 8efa6d9 and result d807f41; strength checks registration 23f6e14 and result 64317e3; c_fuse 471aaf2; e_conf / e_cand (2026-12-14); Part L2 (2026-12-03); 084 follow-up (2026-11-30); round 6 e85615b
- illumination_edge/pipeline_weights.py @ d05f4ac, last change ad1b70e 2026-12-12 (pair readout: max of 1 − w over the pixels within 1 px of the segment; 0.95·R for soft step + confidence)
- training/tools/stage6_diag.py @ d05f4ac, last change d807f41 2026-12-13 (relaxed ≥ 0.5; quantile function)
- illumination_edge/DECISIONS.md @ 4b68b92, 2026-12-15 (straddle sensitivity df8e584, 2026-12-14; Retinex 7c4eb85)
- illumination_edge/DECISIONS.md @ 35c2973, last change 1960edb 2026-12-13 (G, amendment 5)
- illumination_edge/DECISIONS.md @ 872c20d (last change 10d97b8, 2026-12-14) and illumination_edge/docs/cue_summary_for_report.md @ 872c20d, 2026-12-14 (rounds 4, 6, 8, 9, L-step flag)
- illumination_edge/DECISIONS.md @ a99ebab, 2026-12-13 (gloss registration, follow-ups registration f669522 and results bf3f69f, reflection labels e8fb6a3)
- illumination_edge/DECISIONS.md @ 7fc055c, 2026-12-13 (three-layer registration d4bcb51, round 1 tests 045c12e, amendment 2 registration ae757cb, amendment 2 tests 7fc055c)
- training/tests/test_three_layer.py @ 7fc055c, last change ae757cb 2026-12-13 (27 test cases); the round 1 version @ 045c12e (14 cases); training/three_layer.py @ 7fc055c (ROUND1 = none, A, B)
- <Project>/pipeline_study/eval/stage2_all/results.json (SHA-256 38764a626bab358a6689… matches the 679c629 entry) (soft step + Hessian ER_i exact) and rows.json (52e771cf63f4d71f2dc1… matches 679c629) (pair counts)
- <Project>/pipeline_study/eval/stage6_diag/results.json (SHA-256 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048, recorded in full in d807f41) (newly failing pairs, relaxation values)
Notes:
- MISSING: #29, #30 (genuine / reflection material failing counts), #50–#55 (084 angles and red excess), #57 (line failures under soft step and discrete + confidence). Nearest files: report_assets/review/isd084/{README.md, numbers.json} (SHA-256 b30c8a874eff…, e1e4bd150176…, no committed record); report_assets/review/val_pairs/step4_counts.md (0b07348cd13c…, no record).
- derived: #31 (subtraction of committed counts); #37 upper end (26 / 30); M4's 0.6987724268177526 (arithmetic on committed counts).
- derived (script): "<Project>/codebase-report/scripts/report_tables/XC_mismatch_scopes.py" (new; inputs stage2_all/rows.json 52e771cf63f4d71f2dc1d7b5b315f591194800293167c75d988997c0377126ad, stage2_all/results.json 38764a626bab358a6689b7ad2fe6810c2226da13bb1747fe02e27758e0d4624e, stage6_diag/results.json 7f95c8e27515ad3125de0324b02d7ebb533a88b62ce88b69297eb930a95a3048; each checked against its recorded hash). Self-checks: the pooled shadow failure rates equal the stored ER_i for all four runs; the counts 55 / 42 / 36 / 32 and the stored median and quartiles over the 36 are reproduced. New values: 84 / 60 / 38 of 494 (M1); median and quartiles over the 32, over 084's 4, and per-image counts of the 36 (M3). The 27 of 42 (M2) is from J_partial_newfail.py (first round).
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

