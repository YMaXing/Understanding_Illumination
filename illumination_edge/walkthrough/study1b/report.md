# Study 1b: photometric cues for P-COLOURBLIND (feasibility; no rule)

Development data: dev v2 (10 images) and the 15 former held-out images. Definitions: `study1b_cues.py` docstring. Positive = P-COLOURBLIND m confusions (frozen-detector class), negative = i pairs; saturation-touching pairs excluded. AUC [image-bootstrap 95% CI] (n positive / n negative); larger cue = more colour-blind-m-like.

- dev: i 423, P-COLOURBLIND 26 (without WEAK 23), b 27; excluded as saturated: 18
- the 15: i 498, P-COLOURBLIND 81 (without WEAK 68), b 97; excluded as saturated: 11
- pooled: i 921, P-COLOURBLIND 107 (without WEAK 91), b 124; excluded as saturated: 29

## AUC per cue (i vs P-COLOURBLIND)

| cue | dev: with WEAK | dev: without WEAK | the 15: with WEAK | the 15: without WEAK | pooled: with WEAK | pooled: without WEAK |
|---|---|---|---|---|---|---|
| (a) p (0 ISD, 1 neutral) | 0.683 [0.494, 0.863] (26 / 423) | 0.688 [0.510, 0.856] (23 / 423) | 0.773 [0.610, 0.849] (81 / 498) | 0.747 [0.554, 0.835] (68 / 498) | 0.733 [0.591, 0.832] (107 / 921) | 0.712 [0.552, 0.824] (91 / 921) |
| (a) z = (p - 0.5) / sigma_p | 0.705 [0.524, 0.908] (26 / 423) | 0.708 [0.524, 0.905] (23 / 423) | 0.774 [0.589, 0.859] (81 / 498) | 0.748 [0.530, 0.842] (68 / 498) | 0.761 [0.641, 0.854] (107 / 921) | 0.743 [0.612, 0.845] (91 / 921) |
| (b1) variance ratio | 0.407 [0.261, 0.502] (26 / 423) | 0.391 [0.258, 0.468] (23 / 423) | 0.569 [0.443, 0.652] (81 / 498) | 0.557 [0.408, 0.637] (68 / 498) | 0.551 [0.415, 0.627] (107 / 921) | 0.537 [0.388, 0.613] (91 / 921) |
| (b2) gradient chi2 | 0.523 [0.154, 0.824] (6 / 171) | 0.523 [0.154, 0.824] (6 / 171) | 0.488 [0.408, 0.592] (81 / 498) | 0.482 [0.404, 0.580] (68 / 498) | 0.498 [0.422, 0.600] (87 / 669) | 0.492 [0.417, 0.585] (74 / 669) |
| (c) no continuation | 0.565 [0.522, 0.613] (23 / 393) | 0.565 [0.522, 0.613] (20 / 393) | 0.535 [0.505, 0.571] (74 / 447) | 0.533 [0.504, 0.571] (61 / 447) | 0.547 [0.520, 0.580] (97 / 840) | 0.546 [0.519, 0.580] (81 / 840) |
| H27 magnitude |dpar - s75| / s75 | 0.735 [0.555, 0.865] (26 / 423) | 0.732 [0.523, 0.866] (23 / 423) | 0.605 [0.449, 0.748] (81 / 498) | 0.601 [0.460, 0.752] (68 / 498) | 0.610 [0.492, 0.735] (107 / 921) | 0.607 [0.496, 0.744] (91 / 921) |
| H28 no reference | 0.555 [0.472, 0.636] (26 / 423) | 0.534 [0.444, 0.617] (23 / 423) | 0.546 [0.455, 0.615] (81 / 498) | 0.521 [0.394, 0.607] (68 / 498) | 0.550 [0.489, 0.601] (107 / 921) | 0.526 [0.450, 0.587] (91 / 921) |

## Undefined / missing rate per cue (pooled)

| cue | i | P-COLOURBLIND | b |
|---|---|---|---|
| (a) p (0 ISD, 1 neutral) | 0.00 (0 / 921) | 0.00 (0 / 107) | 0.00 (0 / 124) |
| (a) z = (p - 0.5) / sigma_p | 0.00 (0 / 921) | 0.00 (0 / 107) | 0.00 (0 / 124) |
| (b1) variance ratio | 0.00 (0 / 921) | 0.00 (0 / 107) | 0.00 (0 / 124) |
| (b2) gradient chi2 | 0.27 (252 / 921) | 0.19 (20 / 107) | 0.11 (14 / 124) |
| (c) no continuation | 0.09 (81 / 921) | 0.09 (10 / 107) | 0.18 (22 / 124) |
| H27 magnitude |dpar - s75| / s75 | 0.00 (0 / 921) | 0.00 (0 / 107) | 0.00 (0 / 124) |
| H28 no reference | 0.00 (0 / 921) | 0.00 (0 / 107) | 0.00 (0 / 124) |

## By |dpar| bin (pooled; with WEAK): AUC, and the i-pair / b-pair flag rate at t50

t50 = the cue value that flags half of the pooled P-COLOURBLIND pairs (flag = cue >= t50).

| cue | 0–1: AUC (n+/n−) / i flag / b flag | 1–2: AUC (n+/n−) / i flag / b flag | 2–3: AUC (n+/n−) / i flag / b flag | 3–4: AUC (n+/n−) / i flag / b flag | 4–∞: AUC (n+/n−) / i flag / b flag |
|---|---|---|---|---|---|
| (a) p (0 ISD, 1 neutral) | 0.74 (17/26) / 0.15 / 0.33 | 0.68 (33/139) / 0.19 / 0.12 | 0.82 (32/339) / 0.11 / 0.12 | 0.77 (15/359) / 0.16 / 0.08 | 0.95 (10/58) / 0.10 / 0.26 |
| (a) z = (p - 0.5) / sigma_p | 0.66 (17/26) / 0.15 / 0.33 | 0.63 (33/139) / 0.19 / 0.12 | 0.84 (32/339) / 0.11 / 0.12 | 0.81 (15/359) / 0.16 / 0.08 | 0.98 (10/58) / 0.09 / 0.32 |
| (b1) variance ratio | 0.41 (17/26) / 0.35 / 0.77 | 0.48 (33/139) / 0.46 / 0.38 | 0.65 (32/339) / 0.46 / 0.38 | 0.63 (15/359) / 0.44 / 0.36 | 0.68 (10/58) / 0.41 / 0.74 |
| (b2) gradient chi2 | 0.70 (10/24) / 0.33 / 0.41 | 0.37 (22/108) / 0.50 / 0.53 | 0.53 (30/238) / 0.50 / 0.66 | 0.61 (15/245) / 0.57 / 0.78 | 0.51 (10/54) / 0.43 / 0.86 |
| (c) no continuation | 0.66 (15/16) / 0.69 / 0.95 | 0.53 (31/119) / 0.94 / 1.00 | 0.54 (31/306) / 0.93 / 0.97 | 0.53 (15/342) / 0.88 / 0.95 | 0.61 (5/57) / 0.79 / 1.00 |
| H27 magnitude |dpar - s75| / s75 | 0.41 (17/26) / 1.00 / 1.00 | 0.62 (33/139) / 0.49 / 0.50 | 0.66 (32/339) / 0.03 / 0.03 | 0.24 (15/359) / 0.45 / 0.36 | 0.52 (10/58) / 0.86 / 1.00 |
| H28 no reference | 0.51 (17/26) / 1.00 / 1.00 | 0.61 (33/139) / 1.00 / 1.00 | 0.44 (32/339) / 1.00 / 1.00 | 0.62 (15/359) / 1.00 / 1.00 | 0.42 (10/58) / 1.00 / 1.00 |

## By ISD-to-neutral angle (deg) bin (pooled; with WEAK): AUC, and the i-pair / b-pair flag rate at t50

t50 = the cue value that flags half of the pooled P-COLOURBLIND pairs (flag = cue >= t50).

| cue | 0–3: AUC (n+/n−) / i flag / b flag | 3–6: AUC (n+/n−) / i flag / b flag | > 6: AUC (n+/n−) / i flag / b flag |
|---|---|---|---|
| (a) p (0 ISD, 1 neutral) | 0.77 (8/141) / 0.18 / 0.18 | 0.74 (62/306) / 0.14 / 0.18 | 0.73 (37/474) / 0.13 / 0.19 |
| (a) z = (p - 0.5) / sigma_p | 0.85 (8/141) / 0.14 / 0.18 | 0.77 (62/306) / 0.13 / 0.21 | 0.78 (37/474) / 0.15 / 0.19 |
| (b1) variance ratio | 0.16 (8/141) / 0.60 / 0.71 | 0.64 (62/306) / 0.45 / 0.42 | 0.48 (37/474) / 0.40 / 0.47 |
| (b2) gradient chi2 | 0.57 (4/130) / 0.65 / 0.58 | 0.44 (61/242) / 0.57 / 0.73 | 0.63 (22/297) / 0.40 / 0.59 |
| (c) no continuation | 0.53 (7/126) / 0.94 / 0.96 | 0.52 (54/275) / 0.94 / 1.00 | 0.57 (36/439) / 0.85 / 0.96 |
| H27 magnitude |dpar - s75| / s75 | 0.62 (8/141) / 0.51 / 0.74 | 0.60 (62/306) / 0.27 / 0.58 | 0.69 (37/474) / 0.34 / 0.40 |
| H28 no reference | 0.44 (8/141) / 1.00 / 1.00 | 0.53 (62/306) / 1.00 / 1.00 | 0.60 (37/474) / 1.00 / 1.00 |

## b pairs: median cue (i / P-COLOURBLIND / b), pooled

| cue | i | P-COLOURBLIND | b |
|---|---|---|---|
| (a) p (0 ISD, 1 neutral) | -0.014 | 0.547 | -0.316 |
| (a) z = (p - 0.5) / sigma_p | -1.429 | 0.151 | -1.088 |
| (b1) variance ratio | 1.017 | 1.256 | 1.385 |
| (b2) gradient chi2 | 0.622 | 0.609 | 0.687 |
| (c) no continuation | 1.000 | 1.000 | 1.000 |
| H27 magnitude |dpar - s75| / s75 | 0.250 | 0.344 | 0.379 |
| H28 no reference | 0.000 | 0.000 | 0.000 |

## (c) Contour continuation rates (share with a constant-step continuation across a material boundary)

| scope | i | P-COLOURBLIND | P-COLOURBLIND without WEAK | b | defined share (i / CB / b) |
|---|---|---|---|---|---|
| dev | 0.13 (51 / 393) | 0.00 (0 / 23) | 0.00 (0 / 20) | 0.00 (0 / 23) | 0.93 / 0.88 / 0.85 |
| the 15 | 0.08 (37 / 447) | 0.01 (1 / 74) | 0.02 (1 / 61) | 0.04 (3 / 79) | 0.90 / 0.91 / 0.81 |
| pooled | 0.10 (88 / 840) | 0.01 (1 / 97) | 0.01 (1 / 81) | 0.03 (3 / 102) | 0.91 / 0.91 / 0.82 |

## Runtime per image (mean ms over 25 images; CPU, 1 thread per process)

| load | (a) | (b) | (c) | H27 | H28 |
|---|---|---|---|---|---|
| 1034 | 442 | 39 | 94 | 18 | 90 |

## (d) Combination: logistic regression, leave-one-image-out over the 25 images

Features standardised; missing values imputed with the training median. Out-of-fold scores.

| scope | AUC with WEAK | AUC without WEAK |
|---|---|---|
| dev | 0.632 [0.435, 0.789] (26 / 423) | 0.619 [0.414, 0.781] (23 / 423) |
| the 15 | 0.693 [0.557, 0.784] (81 / 498) | 0.655 [0.504, 0.756] (68 / 498) |
| pooled | 0.660 [0.537, 0.761] (107 / 921) | 0.626 [0.499, 0.731] (91 / 921) |

| feature | coefficient (standardised, fit on all 25) | drop-one: pooled LOIO AUC | change |
|---|---|---|---|
| p | +0.451 | 0.529 | -0.131 |
| b1 | +0.186 | 0.646 | -0.014 |
| b2 | -0.050 | 0.663 | +0.004 |
| c | +0.320 | 0.631 | -0.029 |
| h27 | +0.151 | 0.656 | -0.004 |
| h28 | +0.134 | 0.657 | -0.002 |

Pooled LOIO AUC with all features: 0.660.

### Operating point, combined model (out-of-fold): the threshold that removes half the |s|-weighted P-COLOURBLIND weight-rule harm (pooled): t = -1.997

Recall cost = |s(4)|-weighted share of all i+b pairs (not saturated) that are currently weight-relaxed (frozen step - material) and would be flagged (score >= t).

| scope | CB harm removed | i+b recall cost | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i+b pairs flagged (any) |
|---|---|---|---|---|---|---|---|---|
| dev | 0.20 | 0.203 | 0.433 (n 7) | 0.192 (n 51) | 0.085 (n 169) | 0.238 (n 201) | 0.465 (n 22) | 138 / 450 |
| the 15 | 0.57 | 0.187 | 0.253 (n 49) | 0.187 (n 104) | 0.143 (n 204) | 0.138 (n 183) | 0.373 (n 55) | 116 / 595 |
| pooled | 0.51 | 0.194 | 0.271 (n 56) | 0.189 (n 155) | 0.117 (n 373) | 0.189 (n 384) | 0.397 (n 77) | 254 / 1045 |

### Operating point, reference: (a) z alone: the threshold that removes half the |s|-weighted P-COLOURBLIND weight-rule harm (pooled): t = 1.196

Recall cost = |s(4)|-weighted share of all i+b pairs (not saturated) that are currently weight-relaxed (frozen step - material) and would be flagged (score >= t).

| scope | CB harm removed | i+b recall cost | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i+b pairs flagged (any) |
|---|---|---|---|---|---|---|---|---|
| dev | 0.10 | 0.025 | 0.323 (n 7) | 0.038 (n 51) | 0.027 (n 169) | 0.022 (n 201) | 0.000 (n 22) | 56 / 450 |
| the 15 | 0.59 | 0.054 | 0.205 (n 49) | 0.045 (n 104) | 0.055 (n 204) | 0.046 (n 183) | 0.032 (n 55) | 39 / 595 |
| pooled | 0.51 | 0.041 | 0.217 (n 56) | 0.043 (n 155) | 0.042 (n 373) | 0.034 (n 384) | 0.023 (n 77) | 95 / 1045 |

Note: for the binary cues ((c), H28) the t50 flag rates in the bin tables are not meaningful when the colour-blind median is the cue's lower value (H28: median 0, so every pair 'flags').


## Reading (2026-11-11; feasibility only, no rule)

- **(a) The neutral-vs-ISD position is the only cue of practical size.**
  - Pooled AUC: 0.73 for p and 0.76 for z [0.64, 0.85]. Dev 0.68 / 0.71; the 15: 0.77.
  - Medians follow the physics: i pairs sit on the ISD (p −0.01); colour-blind pairs sit halfway to neutral (+0.55).
  - It holds in every |dpar| bin (0.63–0.98) and every ISD-to-neutral angle bin, including < 3° (8 colour-blind pairs
    only).
  - b pairs fall on the far side of the ISD (p −0.32): a chromatic material change. Their t50 flag rate is 0.12–0.33.
  - It is never undefined. Runtime about 0.44 s per image (Python Monte Carlo, not optimised).
- **(b) Texture equality does not separate.**
  - b1 (variance ratio): 0.55 pooled; inverted on dev (0.41).
  - b2 (gradient χ²): 0.50, and undefined for 27% of i pairs, whose patches are too small.
- **(c) Continuation is specific but rare.**
  - Constant-step continuation across a material boundary: 10% of i pairs, against 1 of 97 colour-blind pairs and 3% of
    b pairs.
  - That makes it a positive shadow cue for the few i pairs that have it. As a colour-blind flag (AUC 0.55) it mostly
    abstains.
- **H27 (automatic q75) and H28 (automatic reference)** are weak: 0.61 and 0.55 pooled. H27 is non-monotone in |dpar|,
  as expected from a distance-to-s_img cue.
- **(d) The logistic combination does worse than (a) alone:** LOIO AUC 0.66 [0.54, 0.76].
  - Only (a) and (c) carry weight. Dropping p costs −0.13; dropping c −0.03; the others are within ±0.015.
  - With 107 positives on 25 images, the weak cues add noise under leave-one-image-out.
  - At the operating point that halves the pooled colour-blind weight-rule harm, the model costs 0.19 of i+b
    |s|-weighted recall (0.12–0.40 by bin).
- **Reference: (a) z alone at the same harm reduction costs 0.041 pooled.**
  - By |dpar| bin: 0.22 in 0–1, about 0.04 in 1–4, 0.02 above 4.
  - **The harm reduction is uneven:** 0.59 of the 15's colour-blind harm, but only 0.10 of dev's. Dev's harmful
    colour-blind pairs mostly sit near the ISD.
- **Lean for review:** (a) is the candidate cue for a colour-blind fix. A rule built on it would have to be tuned and
  judged on the 25 development images, with the dev / 15 heterogeneity in view. The other cues are not worth carrying,
  except (c) as an "evidence of shadow" veto for the i pairs that continue.
