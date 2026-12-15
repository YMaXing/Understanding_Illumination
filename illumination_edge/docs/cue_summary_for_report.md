# Material-edge cues and iteration screens in the contour line: summary for the report (2026-12-14)

Report only. No new computation: every number is copied from a committed DECISIONS.md entry or report. Most are on
branch contour-on-d. The solve-level val results and the solve-level train results of the d arms are on branch
pipeline-study. Nothing here is adopted.

**How to read the columns:**
- **Train 60, pair level:** caught m rate − lost i rate, in points. Rates are over all train m (1,980) and i (2,275).
  The CI is the 95% image bootstrap.
  - "vs control" is the cue minus a w^p level control matched on lost i, where one was run. Where the control was
    random, or reported only as counts, the cell says so.
  - **Exception:** the rows marked *failing-m net* count only failing material pairs as caught (2b and the L-step
    flag).
- **Val:**
  - for the L-step flag, the pair-level gate on val 19 (the 20 val images without taiwei_cui_084);
  - for solved arms, the solve-level ΔS against the base arm on val without 084, from pipeline-study (lower is
    better).
  - "–" means no val result exists.
- **039** (acharya_mrudula_039, val, a diagnostic): failing material pairs caught out of 25 (configuration 3's failing
  set, as used in rounds 4–9) or 26 (c's own), then shadow pairs lost out of its 33 c-relaxed shadow pairs.
  - "not read" means the round was train only.
  - "n.r." means the entry does not give the number.
- **Post hoc** marks a choice made after seeing results on the same 60 train images.

## Table

| # | Cue | What it uses | Train 60, pair level: net [CI]; vs control | Val | Incremental to c_fuse_q02 | 039 (m caught / i lost) | Verdict | Commit |
|---|---|---|---|---|---|---|---|---|
| 1 | Ceiling contour on d (round 1) | Arm f's ceiling-contour subtraction: R_d = 0 where f lowers the candidate's R | +1.72 [−0.31, +3.98]; no control | – | – | not read | Fails its bar | c341fd9 (reg. 56f068f) |
| 2 | α-gated ceiling contour on d, arm g (d_ceil_a470) | As 1, only on images with α_map ≤ 4.70°. **Post hoc:** the α gate follows round 1's tercile result | +1.37 [−0.11, +3.19]; vs control d_lvl_g +0.61 [−0.47, +2.33] (+12 m) | – (train solve: ΔS vs d −0.07 [−0.26, +0.14]; fails) | – | not read | Passed the screen; fails at the solve; not more than a level change | c49a563, 617db66; solve c1d0b24 |
| 3 | Ceiling contour on c (c_ceil) | As 1, on arm c, every image | +2.90 [+0.74, +5.24]; vs control c_lvl −4.55 [−7.52, −1.24] (−90 m) | ΔS vs c +0.96 [−0.32, +2.98] (pooled 79 −0.04 [−0.60, +0.55]) | – | 2 / n.r. | Passed the screen; dominated by its level control; ties c at the solve, worse on val | a0e59d1; solve 20158c6 |
| 4 | Ceiling contour + groove fix (c_ceil2) | As 3, plus the step rule on groove flanks. **Post hoc:** the groove fix follows round 4's 039 diagnostic | +3.52 [+0.60, +7.07]; vs control −4.95 [−8.83, −0.33] (−98 m) | – | – | 2 / n.r. (2 more i than c_ceil) | Passed the screen; dominated by its level control; built, then cancelled by the owner (not result-driven) | abf3e12 |
| 5 | Illumination floor (c_floor q1, margin 0.1) | Flank step above a label-free shadow depth from arm c's solve | +0.15 [+0.00, +0.44] (3 m, 0 i); no control possible (no i lost) | – | – | 0 / 0 (q1) | Passed the screen; barely fires; not built | abf3e12 |
| 6 | Level controls (d_lvl_g, d_lvl_h, c_lvl) | w^p: a plain reduction of the arm's relaxation, matched on the cue's lost i | d_lvl_g +0.76 [−0.53, +2.19]; d_lvl_h +2.69 [−0.00, +5.35]; c_lvl +7.44 [+4.87, +10.18] | c_lvl ΔS vs c +0.70 [−0.84, +2.73] (pooled −0.91 [−1.70, −0.12], blocked by shadow mean E); d_lvl_g / d_lvl_h train solve −0.03 / +0.21 vs d, fail | – | n.r. | References, not cues. c_lvl beats every single cue at pair level and on the pooled solve, but is worse than c on val | 617db66, a0e59d1; solves c1d0b24, 20158c6 |
| 7 | Contour ratio test, sizing (round 1) | Crossings of d-relaxed curves with material boundaries | Sizing only: 9.4% [4.0, 14.4] of wrongly relaxed m on a crossing curve (bar 20%) | – | – | not read | Fails sizing; not built | c341fd9 |
| 8 | Contour ratio test, whole contour (round 2) | 3-channel log-step difference δ across crossings; un-relax the whole curve | Best t 0.3: −4.14 [−7.60, −1.40]; no control | – | – | not read | Fails | c49a563 |
| 9 | Contour ratio test, local (d_ratio_lo08) | As 8, within 15 px of the crossing. **Post hoc:** best of 12 settings, after round 2 | t 0.8: +0.32 [−0.09, +0.83] (9 m, 3 i); a level control losing the same 3 i catches 5 m (counts only) | – (train solve ΔS vs d +0.03 [−0.09, +0.16]; fails) | – | not read | Passed the screen (tiny); fails at the solve | 617db66; solve c1d0b24 |
| 10 | Contour continuity, arm h (d_cont_L20) | Un-relax nodes on linked contours shorter than L. **Post hoc:** follows round 1's continuity observation; L 20 = best of 4 | +3.40 [−0.15, +6.91]; vs control d_lvl_h +0.71 [−0.58, +2.30] (+14 m) | – (train solve ΔS vs d −0.06 [−0.55, +0.39]; blocked by shadow mean E) | – | not read | Passed the screen; fails at the solve; not more than a level change | c49a563, 617db66; solve c1d0b24 |
| 11 | Texture continuity (c_tex) | Orientation histogram and gradient energy across the edge (label-free thresholds) | Best (w7 o3 p95): −0.01 [−1.04, +1.02]; vs control −3.64 [−5.21, −2.14] (−72 m); AUC of D 0.56–0.60 | – | – | 0–6 / 0 (most settings 1) | Fails | e85615b |
| 12 | SAM 2.1 contour rule (c_sam) | Share of a contour's centres within 2 px of a SAM 2.1 base-plus segment boundary | s 0.8: +1.57 [−1.42, +4.21]; vs control −10.86 [−15.54, −6.64] (−215 m); pair-score AUC 0.456 | – | – | 0 / 0 | Fails (the patch-level signal, AUC 0.726, does not survive contour aggregation) | 6c7500d |
| 13 | SAM 2.1 per-point rule (c_samp) | SAM labels of each edge point's own two side patches (base-plus and small). **Post hoc:** design follows round 7's diagnostic | Best (o5 p5 π0.7, both models): −2.37 [−7.00, +1.89]; vs control −304 m (counts only); AUC 0.62–0.67 | – | – | 5 / 0 | Fails: ranks edges, but every setting has a negative net | 1ab0b0a |
| 14 | Cue fusion c_fuse_q02 | Gradient-boosted trees on 13 label-free cues at c-relaxed points (step, c's relaxation, SAM, α, cone, confidence and others); un-relax where P(material) ≥ the threshold losing 2% of relaxed train shadow pairs (out of fold). **Post hoc:** the feature set follows rounds 4–8; thresholds from the same images' out-of-fold scores | +6.68 [+4.65, +8.86]; vs control +6.31 [+4.32, +8.40] (+125 m); out-of-fold AUC 0.907 [0.879, 0.936] | ΔS vs c −0.80 [−1.91, +0.14] (pooled 79 −0.42 [−0.95, +0.17]; passes every guard) | (itself) | 2 / 0 | Passes the screen; lowers S on train and val, CIs span 0; the only setting that passes every guard | 3160cd0; solve 471aaf2 (pipeline-study) |
| 15 | Cue fusion c_fuse_q05 | As 14, 5% threshold | +11.07 [+8.48, +14.07]; vs control +7.53 [+4.75, +10.37] (+149 m) | ΔS vs c −1.14 [−2.57, +0.24] (pooled −0.91 [−1.58, −0.23]; blocked by shadow mean E) | – | 4 / 0 | Passes the screen; blocked at the solve by shadow mean E | 3160cd0; 471aaf2 |
| 16 | Cue fusion c_fuse_q10 | As 14, 10% threshold | +14.22 [+10.93, +17.90]; vs control +8.13 [+5.01, +11.44] (+161 m) | ΔS vs c −0.51 [−2.55, +1.62] (pooled −0.90 [−1.72, −0.05]; blocked by shadow mean E) | – | 6 / 0 | Passes the screen; blocked at the solve; starts losing shadows on val (ΔER_i +2.15) | 3160cd0; 471aaf2 |
| 17 | Thin bright band (W 16, L 20) | Ceiling-contour bright-band profile class with half-max width ≤ W, linked along the band to ≥ L centres. Not registered. **Post hoc:** W / L = best of a 12-cell grid | +1.37 [+0.36, +2.34]; vs a **random** control (same number of centres) +0.97 [+0.06, +1.85] | – | +0.45 [−0.20, +1.09]; vs control +0.22 [−0.41, +0.87] | 0 / 0 | Small, positive alone; adds nothing measurable to q02; loses sunlit slits and lips | c758cb3 |
| 18 | Depth-only split repair | Re-join frozen groups across depth boundaries with no H29 material edge within 4 px and colour within the detector threshold | Not a net: fixes 0 (strict) / 1 (lenient) of 180 (configuration 3) and 167 (c) failing long-range pairs; wrongly joins 0 / 1 m. Re-joining across every depth boundary: fixes 48 / 49, joins 192 m | – | – | 0 of 3 failing long-range fixed / 0 m joined | Not proposed: 98% of depth boundaries carry a material edge | 16e288b |
| 19 | 2a. SAM 2.1 on the solved R | SAM 2.1 base-plus on the tone-mapped round-1 log R, compared with SAM on the image | Not a net: shadow pairs split 38.9% (configuration 3) / 36.3% (c) vs 26.7% on the image; m separated 62.6% / 65.2% vs 68.8%; c's failing lightness-like 58.4% vs 70.0% | – | – | separated 8 / 25 and 10 / 26 vs 23 on the image; shadow split 3 and 4 of 33 vs 0 | Not proposed: worse than the image on both counts | 347b85d |
| 20 | 2b. L step below the confident-shadow P25, pair level | Round-1 log L at the pair's end patches against the image's confident-shadow L steps. Not registered. **Post hoc:** direction and P25 chosen among 15 variants | *Failing-m net*, vs control: configuration 3 +7.19 [+4.92, +9.42] (+142 failing m); c +3.80 [+1.13, +6.57] (+75) | – (see row 23) | – | 2 / 1 (configuration 3); 2 / 0 (c) | Proposed for a two-round solve; became row 23 | 16e288b |
| 21 | 2c. Shadows left in R | ISD-aligned R step at the pair ends within one frozen group (a shadow cue, not a material cue). **Post hoc:** settings read off a 24-cell grid | One group, 15°, 0.3: configuration 3 +0.81 [−0.64, +2.43], c +0.51 [−0.77, +1.81]; vs a **random** flag +1.95 / +1.93 | – | – | (shadow cue) 1 of 5 failing i hit / 0 of 33 m hit | Not proposed: net about 0 | 16e288b |
| 22 | 2d. Local ISD from confident L steps | Median log-I step direction of nearby confident L steps, against the stored ISD | Not a net: on val shadow pairs the local ISD gains 0.3–0.45° over the stored (1.5–1.8°); on 084's blue paint it is worse (14.3° / 75.3° vs 7.3°) | val read, as the brief asked (the angles in the previous cell) | – | – | Not proposed | 16e288b |
| 23 | L-step flag, pixel level (lstep_p25) | Row 20 at the k = 7 edge centres; un-relax within 5 px (as c_fuse). Registered before computation. **Post hoc:** direction and P25 from row 20 | *Failing-m net*, vs control: configuration 3 +3.08 [+0.89, +5.27]; c +1.21 [−1.79, +4.08] | Val 19 gate, vs control: configuration 3 +0.59 [−4.41, +4.44]; c −0.76 [−8.03, +6.68]; both fail | – | 2 / 1 (configuration 3); 0 / 0 (c) | Fails the val gate; two-round solve not run | 10d97b8 (reg. d64018c) |

**Related screens outside the contour line** (branch training in ../codebase, another session's committed reports;
listed for completeness, not re-read into the table's columns):
- semantic segmentation (Mask2Former / OneFormer ADE20K), 69428bf;
- off-the-shelf A (Mapillary Vistas), 3039e90;
- off-the-shelf C (DINOv2), 6b5481c;
- c_fuse + semantic inputs, 3b97413: out-of-fold AUC 0.897 against 0.907, net at 2% +0.88 [−0.21, +2.02] against
  the current c_fuse. This is the only other measurement made relative to c_fuse.

## Why single cues failed, and what fusion changed

- **The base rate works against a veto.** c relaxes about two shadow pairs for every material pair (2,141 i against
  1,051 m on train). A cue that is only moderately selective therefore loses more shadow pairs than it catches material
  pairs, and its net goes negative (ratio test, texture, c_sam, c_samp).
- **Most passing single cues were a level change in disguise.** Each moved its arm along its own operating curve,
  with ΔAUC spanning 0 or below it. A plain w^p reduction losing the same shadow pairs caught as many material pairs or
  more: c_ceil −90 m, c_ceil2 −98, c_tex −72, c_sam −215, c_samp −304. g and h led by only +12 and +14.
- **Real signals were lost in the rule.** SAM's patch AUC of 0.726 fell to 0.456 under contour aggregation. The ratio
  test's AUC of 0.72–0.83 covered too few pairs. The floor and the thin band barely fire. Thin bands and textured
  shadows on geometric edges look like material.
- **Fusion changed the operating point, not just the level.** Trees over weak, partly independent cues at each edge
  point (out-of-fold AUC 0.907, against 0.60–0.73 for any single cue) un-relax only confident points. It is the first
  cue to beat its level control (+125 to +161 m) and to lower S against c on val without 084 (q02 −0.80 [−1.91,
  +0.14]).
- **Limits:** fusion's feature set is in-sample, and its val CIs span 0. Every cue tried after it adds nothing
  measurable (thin band) or fails val (L-step flag).
