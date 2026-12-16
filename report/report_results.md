# 4 Results

<!-- Numbers: report/tables_for_report.md @ report-assets 41d6d5d (values checked against 5fcebf0); diagnosis counts and the 084 line failures from CC's 41d6d5d report. The item letter for each table is in a comment.
     [CC FILL] = a committed value CC inserts from the tables. [CC CHECK] = CC confirms a scope.
     [FINAL RULE] / [TEST] = pending runs (about 5 PM / 7 PM). Strip comments before submission. -->

**Conventions.**
- S and long-range error are in points, and lower is better.
- Differences are arm minus reference, so a negative ΔS is an improvement.
- Intervals are 95% image-bootstrap intervals, paired for differences between arms; glossy − non-glossy differences (Section 4.7) compare different images and are unpaired.
- "Val" means the 19 validation images without taiwei_cui_084 (the decision scope) unless stated; validation with 084 is reported beside it.
- In training results, "the 42" and "the 38" mean their training members (32 and 28 images; 6 and 6 on the 12 screening images). In pooled results they mean their members among the 79 (41 and 38).

## 4.1 Baselines

*Table 4.1. Split error S [95% interval] (shadow / material failure, %).*

| | train (60) | val (19) | val with 084 (20) |
|---|---|---|---|
| configuration 3 | 36.84 [32.56, 40.88] (18.4 / 55.3) | 34.34 [27.19, 40.24] (14.2 / 54.5) | 35.27 [28.72, 40.44] |
| all in R | 49.98 (100.0 / 0.0) | 50.00 (100.0 / 0.0) | 50.00 |
| all in L | 50.00 (0.0 / 100.0) | 50.00 (0.0 / 100.0) | 50.00 |
| classic Retinex, threshold 0.08 | 49.40 [48.37, 50.38] (97.4 / 1.4) | 50.18 [47.88, 53.09] (97.4 / 2.9) | 50.17 [48.22, 52.53] |
| colour Retinex, T_Y 0.05 / T_ρ 0.02 | 49.25 [48.56, 49.81] (98.5 / 0.0) | 50.46 [49.78, 51.52] (99.8 / 1.1) | 50.38 [49.81, 51.29] |

Configuration 3's long-range error is 26.4 (train), 29.2 (val) and 30.4 (val with 084). The Retinex thresholds were selected on training S. The shadow/material breakdown of the Retinex rows was added after their first results; it reports the same stored solves (post hoc reporting).
<!-- D1, D3 -->

Configuration 3 beats every baseline by 15.7–16.1 points on val and by 12.4–13.2 points on train. For example, all in R minus configuration 3 is +15.66 [+9.76, +22.81] on val, and colour Retinex minus configuration 3 is +16.11 [+10.03, +23.35]. Both Retinex variants land near the trivial 50: their selected thresholds leave almost every shadow in R, failing 97.4% and 98.5% of training shadow pairs.
<!-- D3 -->

Most of configuration 3's error is on material pairs: 55.3% of them fail on train, against 18.4% of shadow pairs. A material pair fails when the material edge's change went into L, which usually means the edge was relaxed as if it were a shadow. This is the error the rest of the study targets.

Across train and val (084 included), the two annotator groups differ:
- the 38 fail more material pairs than the 42 (61.6% against 51.3%);
- the 38 fail far fewer long-range pairs (13.1% against 36.2%).

Glossy images fail 45.1% of long-range pairs, against 21.5% on non-glossy images.
<!-- D2 -->

## 4.2 Training ablations

**Weights.** On the 12 screening images every weight arm lowered S in point estimate. Soft step + confidence lowered it most (−5.44 [−10.42, −1.26]), and almost all of its gain came from the 38: −10.73 [−18.20, −4.12], against −0.85 [−3.57, +1.35] on the 42. On all 60 training images the gains held (Table 4.2, Figure 4), and they came from material pairs. Soft step + confidence cut material failure by 8.84 points and left shadow failure unchanged.

Two arms were blocked by the shadow-pair mean error: Sobel continuous and discrete candidate + ceiling contour. Sobel continuous is blocked under the reading of the 0.5-point margin that was confirmed after this result (Section 3.4). Soft step + confidence passed the same guard narrowly, with a lower bound of 0.16 against the 0.5 margin.

Soft step + confidence also beat discrete + confidence: −1.70 [−3.09, −0.37] overall, −0.68 [−2.00, +0.75] on the 42 and −3.33 [−5.73, −0.94] on the 38. Figure 3 shows the six weight maps on one image.
<!-- E1, E2, E3 -->

*Table 4.2. Weight re-rank on the 60 training images, against configuration 3 (S 36.84).*

| arm | ΔS | Δshadow | Δmaterial | worst guard: shadow mean E | status | ΔS, the 42 / the 38 |
|---|---|---|---|---|---|---|
| soft step + confidence | −4.60 [−6.89, −2.33] | −0.36 [−4.31, +3.37] | −8.84 [−11.71, −6.33] | +2.28 [+0.16, +4.55] | carried | −3.28 [−6.18, −0.52] / −7.17 [−10.07, −3.97] |
| Sobel continuous | −3.66 [−5.98, −1.50] | +1.51 [−1.65, +4.40] | −8.84 [−12.02, −5.99] | +2.76 [+0.78, +4.56] | blocked | −2.17 [−4.85, +0.32] / −6.92 [−9.98, −4.22] |
| discrete + confidence | −2.90 [−4.61, −1.31] | −0.67 [−2.57, +1.16] | −5.13 [−7.62, −2.98] | +1.30 [−0.25, +2.79] | carried | −2.60 [−4.80, −0.53] / −3.84 [−6.09, −1.65] |
| discrete candidate + ceiling contour | −2.28 [−3.63, −1.02] | +0.31 [−1.31, +1.96] | −4.87 [−7.25, −2.65] | +2.22 [+0.92, +3.49] | blocked | −2.00 [−3.60, −0.34] / −2.73 [−4.96, −0.74] |
<!-- E2 -->

**Loss term.** Second-derivative terms trade shadow errors for material errors (Table 4.3). With soft step + confidence on the 12 screening images:
- every second-derivative term lowered the shadow-pair mean error (Hessian −3.53 [−5.52, −1.28]);
- the Hessian cut shadow failure from 12.1% to 7.7% but raised material failure from 42.5% to 65.4%.

The Hessian and the Laplacian were blocked by the material guards for every weight arm. The Laplacian was registered as reported-only because it leaves harmonic changes in log L unpenalised. Consistent with this, its S moved by more than 0.5 between the two solutions for discrete + confidence (+0.65) and Sobel continuous (−0.58).

The mixed loss sat between the two and was carried. On all 60 images, mixed minus first derivative was +1.22 [+0.27, +2.23] in S: shadow failure fell by 3.86 [−5.35, −2.43] and material failure rose by 6.30 [+4.65, +7.94]. The 38 lost more than the 42 (+2.93 [+1.00, +5.01] against +0.57 [−0.54, +1.69]). The first-derivative loss was kept.
<!-- F1, F2 -->

*Table 4.3. Loss terms with soft step + confidence, 12 screening images (configuration 3: S 32.75, shadow 17.0%, material 48.5%).*

| loss term | S | shadow % | material % | Δ shadow mean E vs first derivative | status |
|---|---|---|---|---|---|
| first derivative | 27.31 | 12.1 | 42.5 | – | kept |
| mixed (0.5 / 0.5) | 28.05 | 9.1 | 47.0 | −2.17 [−3.43, −0.70] | carried to 60 images |
| Hessian | 36.55 | 7.7 | 65.4 | −3.53 [−5.52, −1.28] | blocked: material leak +26.29 [+15.34, +45.34] |
| Laplacian | 37.52 | 8.5 | 66.5 | −3.68 [−5.71, −1.11] | blocked; never carried (registered) |
<!-- F1 -->

**Geometry.** Adding geometry to the weights never helped. Against no geometry (soft step + confidence, first-derivative loss, 12 images), ΔS and Δmaterial were:

| geometry | ΔS | Δmaterial |
|---|---|---|
| depth | +0.07 [−1.25, +1.96] | +0.75 |
| depth + folds | +1.01 [−0.44, +2.76] | +2.63 [+0.00, +5.50] |
| full geometry | +2.56 [−0.20, +6.09] | +7.14 [+2.55, +12.99] |

The pair-level pre-screen on the 60 had predicted this. At relaxation 0.5 the three options newly relax 5.3%, 13.4% and 27.5% of material pairs, but only 0.3%, 1.4% and 2.9% of shadow pairs: depth and fold edges mostly coincide with material edges. With full geometry the cost fell on the 38 (+7.49 [+1.03, +13.00], against +0.56 [−1.97, +3.52] on the 42). Under the mixed loss, full geometry was blocked by material leak (+9.91 [+1.36, +21.44]).
<!-- G1, G2 -->

**Regions and linking.** Better regions could fix either long-range pairs or split error, but no variant fixed both (Table 4.4):
- Candidate regions lowered S on the 60 but worsened long-range error, and the shadow guard blocked them.
- Linking same-material regions did the reverse: long-range error fell by 5.73 points (12.43 on glossy images), but S rose by 2.33, almost all of it on material pairs.

On the 12 screening images, the region variants looked like this:
- The twelve hard-link group maps lowered long-range error by 3.38–7.43 points and raised S by 2.31–5.62.
- A lift-only merge guard, designed on the same 12 images, still raised S by 2.04–4.95.
- Soft links raised S against frozen regions (symmetric +2.41 to +3.63; lift-only +0.67 to +6.64).
- A penalty on L brighter than the lit level raised S by 0.84–1.81.

None of these variants was eligible.

The merge forensics show where the cost comes from. 155 of the 156 newly passing long-range pairs sit in merged groups, but so do 418 of the 454 newly failing material pairs. 427 of those 454 are on the 42, and 156 are on a single image (taiwei_cui_075). Frozen regions were kept.
<!-- H1–H5 -->

*Table 4.4. Region re-rank on the 60 training images, against frozen regions (soft step + confidence, S 32.24).*

| regions | ΔS | Δlong-range | Δshadow / Δmaterial | guards | qualifies |
|---|---|---|---|---|---|
| candidate | −1.09 [−2.21, −0.12] | +3.52 [+0.60, +6.73] | +1.78 [+0.57, +3.14] / −3.96 [−5.81, −2.17] | blocked: shadow mean E +3.86 [+1.38, +6.48] | no |
| candidate + linking | +2.33 [+1.25, +3.46] | −5.73 [−9.31, −2.04] | +0.04 [−0.99, +1.10] / +4.61 [+2.43, +7.00] | pass | no (ΔS lower bound 1.25 > 0.5) |
<!-- H2 -->

The training ablations fixed the pipeline that went to validation: soft step + confidence, first-derivative loss, no geometry and frozen regions.

## 4.3 Validation check

The validated pipeline did not meet its criterion (Table 4.5, Figure 5). On val, soft step + confidence minus configuration 3 was +1.43 [−0.55, +3.34]. The training gain of −4.60 reversed in point estimate for three reasons:
- the material gain shrank (−2.71 [−7.19, +1.65], against −8.84 on train);
- shadow failure rose (+5.58 [+2.11, +9.22]);
- against discrete + confidence, the sign flipped (+1.59 [+0.47, +2.94], against −1.70 on train).

Discrete + confidence tied configuration 3 (−0.16 [−1.42, +1.02]). Configuration 3 remained the default.

Continuing configuration 3's six validation solves that stopped above the convergence bar G to 40,000 iterations (for information) moves the main comparison to +1.32 [−0.84, +3.33] and changes one pair call, so the conclusion stands.
<!-- I.1–I.4 -->

*Table 4.5. Validation check, with train beside.*

| comparison | train (60) ΔS | val ΔS | val Δshadow | val Δmaterial | val with 084 ΔS |
|---|---|---|---|---|---|
| soft step + confidence − configuration 3 | −4.60 [−6.89, −2.33] | +1.43 [−0.55, +3.34] | +5.58 [+2.11, +9.22] | −2.71 [−7.19, +1.65] | +1.01 [−0.82, +2.86] |
| discrete + confidence − configuration 3 | −2.90 [−4.61, −1.31] | −0.16 [−1.42, +1.02] | +1.72 [−0.63, +4.14] | −2.04 [−5.29, +1.00] | −0.28 [−1.35, +0.74] |
| soft step + confidence − discrete + confidence | −1.70 [−3.09, −0.37] | +1.59 [+0.47, +2.94] | +3.86 [+1.39, +6.93] | −0.68 [−2.50, +1.42] | +1.29 [+0.27, +2.64] |

By group, validation images with 084 (10 + 10):
- soft step + confidence minus configuration 3: +0.68 [−1.32, +2.87] on the 42, +2.20 [−0.54, +5.51] on the 38;
- discrete + confidence minus configuration 3: −0.44 [−1.75, +0.89] on the 42, +0.34 [−1.42, +2.07] on the 38;
- on 084 alone: −1.37 and −1.11.
<!-- I.1, I.2, I.3 -->

## 4.4 Why the training gain did not transfer (post hoc)

On val, soft step + confidence newly fails 42 shadow pairs that pass under configuration 3, and newly passes 16. The net 26 of the 466 eligible pairs is the +5.58-point rise in shadow failure. Configuration 3 relaxes these edges fully (median relaxation 0.95 over the 36 relaxed newly failing pairs on validation with 084). Under soft step + confidence most of them are only partly relaxed (Table 4.6).

*Table 4.6. Newly failing shadow pairs under soft step + confidence, by relaxation at the crossing.*

| relaxation | val | val with 084 |
|---|---|---|
| below 0.5 | 10 | 19 |
| 0.5–0.9 (partly relaxed) | 27 | 31 |
| 0.9 or more | 5 | 5 |
| newly failing | 42 | 55 |
| newly passing | 16 | 17 |
| net | +26 | +38 |

Of the 10 val pairs below 0.5, the confidence factor holds 7 below 0.5 and a weak soft step holds 3.
<!-- J.1; derived band counts and newly passing (41d6d5d); configuration 3 median from J.2 (36 pairs, val with 084) -->

A partly relaxed edge still charges a step in L a large share of the full cost. At relaxation 0.72 the link weight is 0.28, more than five times configuration 3's 0.05, so part of the shadow stays in R. Figure 6 shows such a pair, whose relaxation of 0.72 is the median of the partly relaxed band among the 27 newly failing pairs on val without 084. The pair-level screens behind the training ablations counted an edge as relaxed once its relaxation reached 0.5, so they scored these pairs as caught. Only the solve shows that they fail.

The loss appears on val and not on train because weak shadow edges are more common on val. Of the shadow pairs that soft step + confidence relaxes:
- in band 0.5–0.8, the share is 24.1% on train against 33.0% on val (36.0% with 084);
- pairs in that band fail at similar rates on both (33.4% on train, 31.8% on val);
- re-weighted to train's mix of strengths, val would fail 16.7% of relaxed shadow pairs, against 16.0% on train.

So the difference lies in how many shadow edges are weak, not in how weak edges behave. On train, 70% of the partly relaxed shadow pairs (740 of 1,059) owe their partial relaxation to the confidence factor rather than to the step. Per-pair confidence values were not saved on val.

The cause categories were registered before the diagnostic result. The band counts, the newly passing counts, the without-084 columns and the band shares are post hoc.
<!-- J.2, J.3 -->

Material pairs dominate the remaining error (Table 4.7). Under configuration 3, 241 of 442 eligible val material pairs fail, against 66 of 466 shadow pairs, and neither confidence arm changes the material count much. A visual review of the failing validation pairs led us to target lightness-like material edges next. Its per-pair verdicts were not saved to a committed file, so only these counts are reported.

*Table 4.7. Failing pairs at τ\* on validation (configuration 3 / discrete + confidence / soft step + confidence).*

| pair type | val | 084 alone | val with 084 |
|---|---|---|---|
| shadow (eligible 466 / 97 / 563) | 66 / 74 / 92 | 55 / 63 / 67 | 121 / 137 / 159 |
| material (eligible 442 / 86 / 528) | 241 / 232 / 229 | 18 / 9 / 5 | 259 / 241 / 234 |
<!-- K -->

## 4.5 Lightness-like material edges (post hoc)

**Single cues.** No single cue beat a uniform loosening of the weights (Table 4.8):
- On discrete + confidence, cues that caught many material pairs also lost many shadow pairs. The level control (w → w^0.652), matched to lose the same 80 shadow pairs as the ceiling contour, caught 217 material pairs, more than any single cue (net +7.44 [+4.87, +10.18]).
- SAM 2.1 segment boundaries split 26.7% of shadow pairs, and no rule built on them recovered from that.
- The cues on soft step + confidence passed their screens but did no better than their level controls. Solved, they moved S by less than 0.1 point against soft step + confidence (α-gated ceiling contour −0.07 [−0.26, +0.14], contour continuity −0.06 [−0.55, +0.39], local ratio test +0.03 [−0.09, +0.16]).
- On discrete + confidence, + ceiling contour tied its base (pooled −0.04 [−0.60, +0.55]). + level control gained (−0.91 [−1.70, −0.12]) but was blocked by the shadow guard. Both were worse than discrete + confidence on val (+0.96 [−0.32, +2.98] and +0.70 [−0.84, +2.73]).
- The first-round L-step flag beat its control on train (+3.08 [+0.89, +5.27] on configuration 3) but failed its registered validation gate: +0.59 [−4.41, +4.44] on configuration 3 and −0.76 [−8.03, +6.68] on discrete + confidence.
<!-- L1, L3 -->

*Table 4.8. Pair-level screens on the 60 training images: net = material pairs caught minus shadow pairs lost, in points.*

| cue (base arm) | caught material / lost shadow | net | cue − level control |
|---|---|---|---|
| + ceiling contour (discrete + confidence) | 127 / 80 | +2.90 [+0.74, +5.24] | −4.55 [−7.52, −1.24] |
| α-gated ceiling contour (soft step + confidence) | 48 / 24 | +1.37 [−0.11, +3.19] | +0.61 [−0.47, +2.33] |
| contour continuity, L 20 (soft step + confidence) | 210 / 164 | +3.40 [−0.15, +6.91] | +0.71 [−0.58, +2.30] |
| texture continuity (discrete + confidence) | 26 / 30 | −0.01 [−1.04, +1.02] | −3.64 [−5.21, −2.14] |
| SAM 2.1 contour rule (discrete + confidence) | 180 / 171 | +1.57 [−1.42, +4.21] | −10.86 [−15.54, −6.64] |
| SAM 2.1 per-point rule (discrete + confidence) | 215 / 301 | −2.37 [−7.00, +1.89] | 304 fewer material pairs (counts only) |
| thin bright band (discrete + confidence) | 41 / 16 | +1.37 [+0.36, +2.34] | +0.97 [+0.06, +1.85] (random control) |
| cue fusion q02 (discrete + confidence) | 140 / 9 | +6.68 [+4.65, +8.86] | +6.31 [+4.32, +8.40] |
| cue fusion q05 | 247 / 32 | +11.07 [+8.48, +14.07] | +7.53 [+4.75, +10.37] |
| cue fusion q10 | 339 / 66 | +14.22 [+10.93, +17.90] | +8.13 [+5.01, +11.44] |

Texture continuity reached AUC 0.56–0.60 across settings. The thin bright band adds +0.45 [−0.20, +1.09] to cue fusion q02.
<!-- L1, M1 -->

**Cue fusion** was the first cue to beat its level control. At every threshold it caught 125–161 more material pairs than a control losing the same shadow pairs, with out-of-fold AUC 0.907 [0.879, 0.936]. The net was positive in both groups (q02: +6.77 on the 42, +6.33 on the 38). The most important inputs were:
- step strength;
- relaxation;
- the SAM 2.1 base-plus side label;
- the ISD-to-grey angle α;
- the cone angle.

The 13 cues were chosen on these same images, so the feature set is in-sample.
<!-- M1 -->

Solved, all three fusion arms lowered S against discrete + confidence in every scope (Table 4.9, Figure 8). Stronger thresholds caught more material edges but cost shadow pairs. On the pooled 79, q05 and q10 were blocked by the shadow-pair mean error against configuration 3 (+1.83 [+0.51, +3.26] and +2.41 [+0.95, +3.87]). q02 passed (+1.49 [+0.24, +2.83]), as did discrete + confidence itself (+1.41 [+0.18, +2.72]). On val, no fusion interval against discrete + confidence excludes 0. On the pooled 79, q02 minus discrete + confidence was −0.28 [−0.95, +0.41] on the 42 and −0.72 [−1.51, +0.01] on the 38.
<!-- M2, O2 -->

*Table 4.9. Solved cue-fusion arms: ΔS against discrete + confidence (first four columns) and against configuration 3 (pooled), with the pooled guard.*

| arm | pooled 79 | train (60) | val | val with 084 | pooled vs configuration 3 | pooled guard (shadow mean E vs configuration 3) |
|---|---|---|---|---|---|---|
| cue fusion q02 | −0.42 [−0.95, +0.17] | −0.32 [−0.94, +0.30] | −0.80 [−1.91, +0.14] | −0.67 [−1.72, +0.11] | −2.77 [−4.26, −1.38] | passes: +1.49 [+0.24, +2.83] |
| cue fusion q05 | −0.91 [−1.58, −0.23] | −0.84 [−1.63, −0.06] | −1.14 [−2.57, +0.24] | −0.88 [−2.23, +0.23] | −3.26 [−4.80, −1.86] | blocked: +1.83 [+0.51, +3.26] |
| cue fusion q10 | −0.90 [−1.72, −0.05] | −0.96 [−1.89, −0.03] | −0.51 [−2.55, +1.62] | −0.27 [−2.09, +1.52] | −3.25 [−4.91, −1.70] | blocked: +2.41 [+0.95, +3.87] |
| combined refit q02 | −0.58 [−1.10, −0.09] | −0.56 [−1.15, −0.01] | −0.68 [−1.65, +0.27] | −0.76 [−1.53, +0.11] | −2.93 [−4.42, −1.59] | blocked: +1.71 [+0.54, +3.02] |
| combined refit q05 | −0.83 [−1.39, −0.31] | −0.85 [−1.43, −0.30] | −0.71 [−2.27, +0.57] | −0.79 [−2.05, +0.37] | −3.18 [−4.68, −1.79] | blocked: +2.10 [+0.84, +3.50] |

On val, every arm in this table, discrete + confidence included, is blocked by the long-range mean error against configuration 3. The selection rule uses the pooled guards. Cue fusion q02 minus configuration 3 on train is −3.22 [−5.06, −1.62]; the lower bound printed in the original entry (−5.01) does not reproduce.
<!-- M2, O2; inconsistency resolved in 41d6d5d -->

**Off-the-shelf models** behaved as follows:
- Semantic segmentation rarely splits a shadow. The ADE20K and Vistas models split 2.0–3.8% of shadow pairs, but separated only 18.6–24.9% of material pairs and 20.5–26.3% of discrete + confidence's 594 failing lightness-like pairs.
- The union of the three segmentation models separated 39.1% of those pairs while splitting 7.0% of shadow pairs.
- DINOv3 features separate failing lightness-like pairs from shadows above chance (AUC 0.664 [0.609, 0.722]); DINOv2 features barely do (0.553 [0.512, 0.610]).
- Adding the ADE20K outputs alone to cue fusion did not help: out-of-fold AUC 0.897 against 0.907 (Δ −0.010 [−0.031, +0.009]).
<!-- N -->

The **combined refit** on all 44 inputs met its registered pair-level bar: its net beat cue fusion by +1.71 [+0.16, +3.44] at 2% and +2.33 [+0.37, +4.29] at 5%. DINOv3 distance was its third most important input. Solved, combined refit q02 improved on discrete + confidence (pooled −0.58 [−1.10, −0.09]) and on configuration 3 (−2.93 [−4.42, −1.59]). However, its pooled shadow-pair mean error rose by +1.71 [+0.54, +3.02]; the lower bound exceeds the 0.5 margin by 0.04, so it was blocked. The pair-level gain and the blocking guard both equal +1.71 by coincidence. Against cue fusion q02 it moved S by −0.16 pooled and +0.12 on val (point estimates; no paired interval computed).
<!-- O1, O2 -->

**Iteration screens** on the first-round solutions found nothing a second solve could use:
- SAM 2.1 on the solved R split more shadow pairs than SAM on the image (38.9% and 36.3%, against 26.7%) and separated fewer material pairs.
- Re-joining groups across depth boundaries fixed at most 1 of 180 failing long-range pairs, because 98% of depth boundaries also carry a material edge.
- An ISD-aligned R step flagged about as many passing material pairs as failing shadow pairs.
- A local ISD estimate moved the stored ISD by only 0.3–0.45°.
<!-- P -->

**A hard case.** On acharya_mrudula_039 (Figure 7), configuration 3 fails 25 of 30 eligible material pairs (83%). Of those 25:
- single cues caught 0–6;
- cue fusion caught 2, 4 and 6 at 2/5/10%;
- the combined refit caught 6, 8 and 10.
<!-- L2, O1 -->

## 4.6 Sobel family (variants post hoc)

Sobel continuous lowered S on train (−3.66 [−5.98, −1.50]) and on the pooled 79 (−2.87 [−4.74, −1.05]), but not on val (+0.40 [−2.04, +2.91]). The shadow-pair mean error blocked it on both train and the pooled 79 (pooled +2.94 [+1.22, +4.79]). Its pooled gain sits in the 38 (−4.81 [−7.45, −2.27], against −1.77 [−4.09, +0.33] on the 42).

Sobel continuous relaxes most shadow edges only partly: 52.1% of val shadow pairs fall in 0.5–0.9 and 22.3% reach 0.9. This is the pattern Section 4.4 links to shadow failures. Two variants changed this, and neither was adopted:
- with the confidence factor, fewer shadow pairs were fully relaxed (7.9%) and val shadow failure rose against Sobel continuous (+1.93 [+0.93, +3.04]);
- with a 4 px material tolerance, 18.9% were fully relaxed and val shadow failure rose by +2.58 [+0.75, +4.66].

Both variants were blocked (Table 4.10).
<!-- Q1 -->

*Table 4.10. Sobel continuous and its variants, ΔS against configuration 3.*

| arm | val | pooled 79 | pooled guard |
|---|---|---|---|
| Sobel continuous | +0.40 [−2.04, +2.91] | −2.87 [−4.74, −1.05] | blocked: shadow mean E |
| × (1 − confidence) | +1.14 [−1.70, +4.03] | −2.82 [−4.81, −0.80] | blocked: shadow mean E, shadow leak |
| 4 px material tolerance | +1.58 [−1.67, +4.67] | −2.82 [−4.90, −0.78] | blocked: shadow mean E, shadow leak |
<!-- Q1 -->

The soft-step grid tested reshaping Sobel continuous's relaxation on the 12 screening images (Table 4.11). The step moves partly relaxed shadow edges to full relaxation, as Section 4.4 predicts:
- r₀ = 0.3 moved the most shadow pairs to full relaxation, but relaxed 39–43 more material pairs.
- r₀ = 0.5, k = 8 was the only setting whose ΔS interval excludes 0 (−1.37 [−2.57, −0.28]), though 6 of the 12 images did not change.

The grid is exploratory: 12 images, four settings, no multiplicity correction. The r₀ = 0.5, k = 8 setting joined the final arm list (Section 4.10).
<!-- Q2 -->

*Table 4.11. Soft step on Sobel continuous, 12 screening images.*

| setting | ΔS vs Sobel continuous | ΔER shadow vs Sobel continuous | shadow pairs ≥ 0.9 | material newly relaxed (of 266) |
|---|---|---|---|---|
| Sobel continuous | – | – | 21.7% | – |
| r₀ 0.3, k 8 | −0.75 [−1.85, +0.63] | −2.63 [−4.35, −0.96] | 42.5% | 39 |
| r₀ 0.3, k 16 | −1.16 [−2.69, +0.84] | −3.44 [−5.25, −1.72] | 76.5% | 43 |
| r₀ 0.5, k 8 | −1.37 [−2.57, −0.28] | −1.62 [−3.73, +0.23] | 26.1% | 1 |
| r₀ 0.5, k 16 | −1.19 [−2.50, +0.05] | −1.62 [−4.96, +1.42] | 53.6% | 2 |
<!-- Q2 -->

## 4.7 Gloss and reflections

Within the 42, glossy images did not fail more on split error. Glossy minus non-glossy was −11.3 [−31.7, +4.7] on val and −1.2 [−10.4, +7.6] over train and val. They did fail more long-range pairs: +15.4 [+3.4, +27.9] over train and val (descriptive, and in-sample for train), and +3.8 [−29.4, +38.1] on val.

The long-range failures track region groups, not gloss (Figure 9). Under configuration 3:
- long-range pairs inside one region group almost never fail (0 of 49 on glossy images, 2 of 127 on non-glossy images);
- pairs across groups fail at 57.0% and 46.5% (differences −57.0 [−66.9, −47.1] and −44.9 [−55.1, −33.6]).

Glossy images simply have more long-range pairs across groups (76% against 60%). The two confidence arms show the same pattern: 53.5% and 54.7% of cross-group pairs fail on glossy images.

Of the 1,442 blind-labelled items, visible reflection was more common in failing than in passing material pairs (16.3% against 8.7%, +7.7 [+1.4, +12.8]). It was not more common in failing shadow pairs (+0.5 [−6.6, +7.6]) or long-range pairs (+0.0 [−10.0, +9.8]). Reflections thus explain part of the material failures on glossy images and none of the long-range failures.

The gloss study and the label comparison were registered before computation and analysis. The per-arm breakdowns are post hoc. The configuration 3 numbers here use its 40,000-iteration solves, which differ from the 20,000-iteration solves by one glossy cross-group pair (98 against 97 of 172 failing).
<!-- R.1–R.4 -->

## 4.8 taiwei_cui_084 (post hoc, report-only)

On 084, shadow steps on the blue-painted rail and wall leave the ISD (Table 4.12, Figure 10). On the other 19 validation images the step lies within a median 1.5° of the ISD. On the 51 pairs of the rail line the median angle is 8.8°.

The shadowed side of the line carries more red than the ISD predicts: the median red excess is +0.609 log units, against −0.003 elsewhere. The script's checks rule out the obvious instrumental causes:
- the patch statistic reproduces the evaluator's exactly;
- both ends of every line pair are on blue paint;
- no lit wall patch is clipped;
- the shadowed red channel sits 16.4 noise standard deviations above zero.

Skylight alone would make the shadowed side bluer than the lit side in every channel ratio. All 51 line pairs violate this, and 48 still do after a possible sensor pedestal is subtracted. Whether the extra red is interreflected light or a pedestal cannot be told from the image alone. Either way the step is off the ISD, so model (1) cannot put it into L.

Configuration 3 fails 48 of the 51 line pairs, and discrete + confidence and soft step + confidence fail all 51. The values were recomputed from the committed diagnostic script, and the outputs are byte-identical to the original files.
<!-- S; 084 line failures 48/51/51 from 41d6d5d -->

*Table 4.12. Angle θ between each shadow step and the ISD, and the dark side's red excess.*

| pairs | n | median θ (°) | median red excess (log) |
|---|---|---|---|
| 084: rail line | 51 | 8.8 | +0.609 |
| 084: blue wall (lower rail band + wall cast shadow) | 39 | 3.7 | +0.243 |
|   lower rail band | 33 | 3.0 | – |
|   wall cast shadow | 6 | 12.3 | – |
| 084: stone stairs | 7 | 1.5 | −0.047 |
| other 19 val images | 467 | 1.5 | −0.003 |
<!-- S -->

## 4.9 Three-layer prototype (synthetic only)

On the synthetic scene, neither option met the registered tolerances (Figure 11):
- Option A recovered 93.6% of the true highlight energy after one round and 92.2% at stop. Its relative L1 error was 0.079 / 0.089 / 0.153 (R / G / B) against the 0.15 tolerance, so the blue channel failed. It also placed small false highlights on 2 of the 160 masked shadow pixels (1.25%, against a 1% tolerance).
- Option B recovered 87.7% after four rounds, with an error of 0.236–0.342.

The missing highlight went mostly into R (68–69%) and partly into L (29–30%). Both options put the cast shadow in L correctly: the L step was within 0.0004 of truth. The real-image run was not started.
<!-- T -->

## 4.10 Final selection

Applied at 01:10 on 15 Dec, the pooled rule picked cue fusion q02 (Table 4.13). Its pooled S was 33.62: −2.77 [−4.26, −1.38] against configuration 3 and −0.42 [−0.95, +0.17] against discrete + confidence. Eight arms had lower pooled S, and the shadow-pair mean error blocked every one of them. Candidate regions also failed the shadow leak guard and did not improve long-range error.

The rule was registered before any pooled number. However, the training and validation results of its first six arms were already committed, so the pooled score is not blind to them (Section 3.7).
<!-- U1 -->

*Table 4.13. The 01:10 application, against configuration 3 (pooled S 36.39).*

| arm | pooled S | ΔS | blocked by | ΔS, the 42 / the 38 |
|---|---|---|---|---|
| soft step + confidence, candidate regions | 31.64 | −4.76 [−6.89, −2.65] | shadow mean E, shadow leak, long-range not improved | −3.43 [−6.03, −0.95] / −7.22 [−11.00, −3.38] |
| soft step + confidence | 32.99 | −3.40 [−5.37, −1.59] | shadow mean E | −2.49 [−4.95, −0.13] / −4.74 [−7.52, −1.95] |
| + level control | 33.13 | −3.26 [−4.83, −1.77] | shadow mean E | −2.47 [−4.54, −0.62] / −4.72 [−7.16, −2.47] |
| cue fusion q05 | 33.13 | −3.26 [−4.80, −1.86] | shadow mean E | −2.94 [−5.06, −1.10] / −3.95 [−5.97, −2.13] |
| cue fusion q10 | 33.15 | −3.25 [−4.91, −1.70] | shadow mean E | −2.64 [−4.92, −0.65] / −4.53 [−6.80, −2.55] |
| combined refit q05 | 33.22 | −3.18 [−4.68, −1.79] | shadow mean E | −2.80 [−4.79, −0.98] / −3.95 [−6.19, −2.14] |
| combined refit q02 | 33.46 | −2.93 [−4.42, −1.59] | shadow mean E | −2.70 [−4.69, −0.98] / −3.44 [−5.48, −1.56] |
| Sobel continuous | 33.52 | −2.87 [−4.74, −1.05] | shadow mean E | −1.77 [−4.09, +0.33] / −4.81 [−7.45, −2.27] |
| **cue fusion q02** | **33.62** | **−2.77 [−4.26, −1.38]** | – | −2.49 [−4.47, −0.71] / −3.34 [−5.24, −1.52] |
| + ceiling contour | 34.00 | −2.39 [−3.90, −0.97] | – | −2.18 [−4.18, −0.33] / −2.53 [−4.59, −0.86] |
| discrete + confidence | 34.04 | −2.35 [−3.77, −1.06] | – | −2.21 [−4.11, −0.52] / −2.62 [−4.58, −0.87] |
| soft step + confidence, mixed loss | 34.16 | −2.24 [−4.31, −0.37] | – | −1.71 [−4.39, +0.71] / −2.75 [−5.38, −0.11] |
<!-- U1; group columns from I.1, I.2, M2, O2, Q1; candidate regions, + level control, + ceiling contour and mixed loss from U1b (report/derived/rule_guards, pooled-79 members of the 42 (41) and the 38 (38)) -->

Re-applied at 13:59 on 15 Dec over the 16 candidate arms (all 16 with complete solves on the 79), the rule picked cue fusion q02 + soft step (Table 4.14). On the 79 development images its ΔS against configuration 3 was −3.15 [−4.61, −1.78], and against discrete + confidence −0.80 [−1.50, −0.09]. It beat the runner-up, combined refit q02 + soft step, by 0.009 points, so the two are tied at this precision. Against its base arm, pooled, the soft step changed S by −0.43 [−0.91, +0.07] for Sobel continuous, −0.38 [−0.79, +0.05] for cue fusion q02, −0.21 [−0.64, +0.23] for combined refit q02 and −0.19 [−0.66, +0.26] for combined refit q05; every interval includes 0.

One further arm was screened outside the selection rule (post hoc): cue fusion q02 + soft step with rigid-object masks (Section 3.6). Its gate was designed on the validation images, which favours it, and it still failed. Pooled ΔS against cue fusion q02 + soft step was −1.04 [−1.64, −0.51], all from material pairs, but the shadow-pair mean error blocked it against configuration 3 (+1.81, lower bound +0.59). It was never run on test.
<!-- object-mask gate 359c646 (2026-12-15 19:40): pooled ΔS −1.04 [−1.64, −0.51] (ΔER_i +0.44, ΔER_m −2.52); mean E i +1.81, lower bound +0.59, blocked; registration c00e37b -->
<!-- U3 (tables_for_report item U3; re-application 943b9d6, step-arm scoring c0580c0, pipeline-study @ c82f9ee; eval/pooled_rule/results.json 802164a87f21… and eval/step4/results.json 85cca65a083c… match their entries' full SHA-256). Against discrete + confidence and the step-vs-base differences: derived, report/derived/final_rule/U_final_rule.json (scripts/report_tables/U_final_rule.py; paired image bootstrap, B 2000, rng 0), each equal to eval/step4/results.json exactly. -->

*Table 4.14. The 13:59 re-application, against configuration 3 (pooled S 36.39).*

| arm | pooled S | ΔS | blocked by | ΔS, the 42 / the 38 | complete on 79 |
|---|---|---|---|---|---|
| soft step + confidence, candidate regions | 31.64 | −4.76 [−6.89, −2.65] | shadow mean E, shadow leak, long-range not improved | −3.43 [−6.03, −0.95] / −7.22 [−11.00, −3.38] | yes |
| soft step + confidence | 32.99 | −3.40 [−5.37, −1.59] | shadow mean E | −2.49 [−4.95, −0.13] / −4.74 [−7.52, −1.95] | yes |
| combined refit q05 + soft step | 33.02 | −3.37 [−4.79, −2.02] | shadow mean E | −2.91 [−4.80, −1.25] / −4.42 [−6.57, −2.35] | yes |
| Sobel soft step r0 0.5, k 8 | 33.09 | −3.30 [−5.17, −1.46] | shadow mean E | −2.05 [−4.39, −0.00] / −5.69 [−8.56, −2.95] | yes |
| + level control | 33.13 | −3.26 [−4.83, −1.77] | shadow mean E | −2.47 [−4.54, −0.62] / −4.72 [−7.16, −2.47] | yes |
| cue fusion q05 | 33.13 | −3.26 [−4.80, −1.86] | shadow mean E | −2.94 [−5.06, −1.10] / −3.95 [−5.97, −2.13] | yes |
| cue fusion q10 | 33.15 | −3.25 [−4.91, −1.70] | shadow mean E | −2.64 [−4.92, −0.65] / −4.53 [−6.80, −2.55] | yes |
| combined refit q05 | 33.22 | −3.18 [−4.68, −1.79] | shadow mean E | −2.80 [−4.79, −0.98] / −3.95 [−6.19, −2.14] | yes |
| **cue fusion q02 + soft step** | **33.24** | **−3.15 [−4.61, −1.78]** | – | −2.87 [−4.86, −1.17] / −3.81 [−5.76, −1.90] | yes |
| combined refit q02 + soft step | 33.25 | −3.14 [−4.57, −1.86] | – | −2.92 [−4.82, −1.28] / −3.60 [−5.73, −1.65] | yes |
| combined refit q02 | 33.46 | −2.93 [−4.42, −1.59] | shadow mean E | −2.70 [−4.69, −0.98] / −3.44 [−5.48, −1.56] | yes |
| Sobel continuous | 33.52 | −2.87 [−4.74, −1.05] | shadow mean E | −1.77 [−4.09, +0.33] / −4.81 [−7.45, −2.27] | yes |
| cue fusion q02 | 33.62 | −2.77 [−4.26, −1.38] | – | −2.49 [−4.47, −0.71] / −3.34 [−5.24, −1.52] | yes |
| + ceiling contour | 34.00 | −2.39 [−3.90, −0.97] | – | −2.18 [−4.18, −0.33] / −2.53 [−4.59, −0.86] | yes |
| discrete + confidence | 34.04 | −2.35 [−3.77, −1.06] | – | −2.21 [−4.11, −0.52] / −2.62 [−4.58, −0.87] | yes |
| soft step + confidence, mixed loss | 34.16 | −2.24 [−4.31, −0.37] | – | −1.71 [−4.39, +0.71] / −2.75 [−5.38, −0.11] | yes |
<!-- U3; pooled S, ΔS and blocked by stored in eval/pooled_rule/results.json (943b9d6); the 42 (41) / the 38 (38) columns and complete on 79 from report/derived/final_rule/U_final_rule.json (pooled-79 members; the 12 earlier arms equal U1b exactly) -->

Figure 12 shows R and L for configuration 3, discrete + confidence and the final candidate, cue fusion q02 + soft step, on three validation images, chosen by ΔS against configuration 3: largest gain, median and largest loss.

## 4.11 Test

The test split was scored once, at 19:41 on 15 Dec, after a pre-check passed for all six arms. All 20 test images were used, with no exclusions.
<!-- test look ba0d300 (2026-12-15 19:43); eval/test_look/results.json ee8b665ca4bb…, rows.json 585f47f085f5…, protocol/test_look.json b7a78c19fd87…, all equal to the SHA-256 recorded in ba0d300; tables_for_report item V -->

**Primary.** Cue fusion q02 + soft step against configuration 3: S 39.86 against 41.08, ΔS −1.22 [−2.48, +0.29]. The interval includes 0, so the primary comparison is **not confirmed**.

The direction matches development: material failure fell (−2.32 [−4.85, −0.19]) and shadow failure was flat (−0.13 [−2.43, +3.02]). The size shrank, from −3.15 on the development images. Some shrinkage is expected, because the candidate had the lowest pooled score of 16 arms after one reopening, and that selection favours arms whose development score is optimistic. With 20 images the interval's half-width is about 1.4 points. Configuration 3 remains the default.
<!-- V1, V3 second table (ba0d300) -->

*Table 4.15. Secondary hypotheses, Holm-corrected at family-wise 0.05. Holm tests the smallest p first and stops at the first non-rejection.*

| hypothesis | metric | Δ [95% CI] | p | Holm rank / threshold | rejected |
|---|---|---|---|---|---|
| soft step + confidence − discrete + confidence | S | +0.35 [−1.44, +2.37] | 0.863 | 4 / 0.05 | no |
| mixed − first-derivative loss (soft step + confidence) | S | −1.29 [−4.41, +1.13] | 0.477 | 2 / 0.0167 | no |
| candidate − frozen regions (soft step + confidence) | long-range error | +7.08 [+0.49, +14.60] | 0.041 | 1 / 0.0125 | no |
| candidate − frozen regions (soft step + confidence) | S | −0.56 [−3.09, +2.03] | 0.603 | 3 / 0.025 | no |
<!-- V2; rank 1 threshold stated in ba0d300; ranks 2–4 from the registered Holm rule; holm_reject false for all four in protocol/test_look.json -->

No secondary hypothesis was rejected. The smallest p, 0.041, is for long-range error under candidate regions. That error rose by 7.08 points, in the same direction as on the 60 training images (+3.52 [+0.60, +6.73]), but it does not pass the Holm threshold of 0.0125. Soft step + confidence against discrete + confidence (+0.35) lies between its training value (−1.70) and its validation value (+1.59).

**Guards.** No arm is blocked by a guard on test.

**Descriptive only (not registered).** Every arm's S is below configuration 3's in point estimate. Only soft step + confidence with the mixed loss has an interval that excludes 0 (−2.00 [−3.77, −0.16]). It was not the selected arm and the comparison was not registered, so we draw no conclusion from it.

**Exploratory, after the look (no intervals).** S of the final candidate and of configuration 3 on the 4 group-A test images (all glossy): 42.99 and 44.57; on the 16 group-B images: 36.40 and 36.97.
<!-- V4; eval/test_look/results.json scopes the42 (4 images) / the38 (16 images) -->
