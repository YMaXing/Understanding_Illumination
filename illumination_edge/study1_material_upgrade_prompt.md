# Task: Study 1 material-detector upgrade (colour-blind boundaries)

You are working in `illumination_edge/`. Implement and test three upgrades that let the material detector catch lightness-only ("colour-blind") material boundaries, so they leave the illumination map, without relabelling shadows as material. Work in phases, run a diagnostic before each integration, and stop at every ⏸ checkpoint until the owner tells you to continue.

## Context you can rely on

- **Default detector** (frozen arm `h29_h35sb`): raw step − material + H29 + H35-SB. The frozen runner refuses to start if any frozen file changed.
- **Raw step**: `edges/step_edges.py` (log Rec.709 luma of the linear TIFF, ε = 10⁻³ × p99, Canny σ ∈ {2, 4, 8, 16}, ratio thresholds 1.5 / 1.25, two-sided ln 1.4 check).
- **Material base**: `log_chromaticity/material_edges.py` `boundary_strength` and `detect`. Half-disks of radius 4, 8 orientations, guard 1.5, α 0.06, floor 0.03:
  `D_mu = max(0, dperp − α·|dpar|) / √(floor² + (T_L + T_R)/4)`,
  thresholds lo 2 / hi 4, minimum length 10 px. A coarse half-resolution pass decides where boundaries exist and the fine pass places them. ISD maps: `common.py:23`.
- **H29**: `candidates_v2.py` `material_h29`. **H35-SB**: `glossy_h35sb.py` (`run_image`; per-surface additive term S). **Subtraction**: illumination = raw step & ~(distance to material ≤ 2 px); `w_illum`, `w_union` in `candidates_v2.py` and `export_weights.py`.
- **Dev set**: 10 images `taiwei_cui_070 … taiwei_cui_090`, 871 annotated pairs (426 i, 28 b, 417 m), scored only with `pairs_score.py` (a pair is hit when an illumination pixel lies within 1 px of its A–B segment).
- **Default numbers**: i recall 397/426 = 0.932, b 14/28, m unconfused 251/417 = 0.602, harmful m confusions 49 (zone) / 54 (strict). Of 166 remaining m confusions, 56 are lightness-like. Per-pair records: `outputs/failure_review/dev_default/dev_default_data/records.json`.

Read `DECISIONS.md`, `frozen/README.md`, `ANNOTATION_GUIDE.md`, `edges/README.md` and the docstrings above before writing code. If anything here disagrees with the code, the code wins: report the discrepancy at the next checkpoint.

## Ground rules

1. Do not edit any frozen file or anything under `frozen/`. New code goes in `study1/`; outputs go in `outputs/study1/<arm>/`.
2. **Parity first.** Any function you copy and modify must reproduce the frozen output pixel for pixel at the frozen parameters before you change it. Report each parity check.
3. **Diagnostics before integration.** If a diagnostic shows an upgrade cannot separate its targets, stop and report a negative result. Do not tune thresholds to force a gain.
4. Score only with `pairs_score.py`, against the default arm, using the same hit definition.
5. Do not open, view or score the new batch of 15 dev images until the owner says so. It is the held-out confirmation set.
6. Record every decision as a new dated entry in `DECISIONS.md`. Never edit earlier entries.
7. Report negative and null results with the same care as gains.

## Pipeline order for every arm

base material (with U1 if active) → H29 → H35-SB → U2 union (if active) → J relabel (if active) → subtraction → `w_illum`

J runs offline on the detector's final masks, before the subtraction and the weight export. Nothing in this task runs at training time.

## Phase 0: setup

0.1 Write `study1/run_arm.py`. It runs any combination of {U1, U2, J} on top of the default and writes detections in exactly the frozen format, so `pairs_score.py` and the failure-review generator work unchanged.

0.2 Parity: the arm with no upgrades must equal frozen `h29_h35sb` pixel for pixel on all 10 images.

0.3 Target lists from `records.json` (find the actual field names; don't assume them):
- (a) the 56 lightness-like m confusions;
- (b) the hit i pairs (the shadow reference);
- (c) the b pairs.

0.4 Noise model per image and channel. On the linear TIFF, fit σ_I² = a·I + b from flat patches (low gradient, unsaturated). Report a, b and the fit quality. The log noise is σ_i(p) ≈ √(a·I + b)/I. Save it per image.

0.5 Boundary helper: for a pair, return the point where its A–B segment crosses the relevant edge (or the segment midpoint if it crosses none) and the local edge normal there.

⏸ **Checkpoint 0**: parity result, noise-model fits, target counts.

## Phase 1: U1, ISD-uncertainty allowance

**Why.** A lightness change Δ has dperp = |Δ| sin θ and dpar = |Δ| cos θ, where θ is the angle between the ISD and the grey axis. The current numerator is therefore |Δ|(sin θ − α cos θ). With α = 0.06 it is zero for θ < 3.4° and halved at θ ≈ 7°.

1.1 Diagnostic:
- θ(p) = arccos(|n(p)·u|), with u = (1, 1, 1)/√3 and n the unit ISD. Give per-image histograms.
- Shadow leakage ε = dperp/|dpar| at the boundary point of every hit i pair, at the orientation maximising D_mu (fine pass, radius 4). This is the actual sideways leak of shadows.
- The same ratio, and θ, at the 56 lightness-like m confusions.
- Local ISD dispersion σ_n(p): angular standard deviation of n within radius 8 px.
- Report:
  - the overlap of the two ratio distributions;
  - the fraction of the 56 whose ratio exceeds Q95(ε), meaning recoverable by a lower α;
  - whether ε correlates with σ_n (if it does, a per-pixel α is justified).

⏸ **Checkpoint 1a**: plots and numbers, then a recommended policy or a negative result.

1.2 Policies, only those the diagnostic supports:
- **P1**: constant α = Q95(ε), bracketed by Q90 and Q99.
- **P2**: per-pixel α(p) = clip(k·σ_n(p), α_min, 0.10), with k ∈ {1, 2} and α_min from P1.

Implement them in a copy of `boundary_strength` (in `study1/`) that accepts a scalar or per-pixel α and is used in both the coarse and fine passes. Run arm U1 for each policy.

⏸ **Checkpoint 1b**: pair table against the default, and a failure-review page for the best policy.

## Phase 2: U2, texture-difference channel

**Why, and its limit.** Albedo texture (paint, print, stains) is multiplicative, so in log units a shadow preserves it apart from noise. Relief texture (brick, stucco, gravel, grass, embossed or patterned metal) is not: its contrast comes from shading by the direct light, and it collapses in shadow, where the light is diffuse. A shadow therefore preserves the *pattern* of relief texture but lowers its *contrast* on the dark side, and it can never raise the dark side's texture energy beyond noise. A pure energy test would fire on real shadows over relief texture, so the channel uses a signed energy ratio plus a contrast-invariant pattern distance.

2.1 Texture energy per half-disk:
- High-pass log luma with a LoG (σ = 1 px) and square it.
- Average over a half-disk of radius r_t with guard g_t from the line, over the same 8 orientations.
- Noise-correct it: E = max(0, mean(h²) − κ·σ_i²), where κ is the sum of squared LoG kernel weights.
- Set the floor E0 = 4·κ·median(σ_i²). A side with E < E0 counts as untextured.

2.2 Statistics, per orientation, maximised over orientations:
- **Signed energy ratio** S_tex = ln((E_dark + E0)/(E_lit + E0)), with the dark and lit sides taken from the step's luma sign. Shadow over relief gives S_tex ≤ 0. Only S_tex > 0 is material evidence.
- **Pattern distance** D_pat: a Hellinger distance between contrast-normalised descriptors of the two sides. Each descriptor is a gradient-orientation histogram (12 bins, magnitude-weighted, normalised to sum 1) concatenated with the energy ratio of two LoG scales (σ = 1 and 2 px). Compute it only when both sides are textured; otherwise it is undefined.

2.3 Diagnostic on the same targets, for r_t ∈ {6, 8, 12} and g_t ∈ {2, 3}:
- S_tex and D_pat at hit i-pair boundaries versus the 56. Give AUCs and the recoverable fraction at Q95 of the i-pair values.
- Split the i pairs by whether the lit side is textured. Within the textured group, report the sign of S_tex. This is the test of the relief-shadow claim: textured i pairs should show S_tex ≤ 0 and a small D_pat.
- Report glossy surfaces (H35-SB S > 0) separately. An additive sheen on the lit side compresses its log contrast, which can make S_tex > 0 on a real shadow.

⏸ **Checkpoint 2a**. Include: whether the relief-shadow claim holds on the dev pairs; and a list of i pairs where either statistic would fire, with crops, for the owner to inspect.

2.4 Integration:
- Material_tex = hysteresis on max(S_tex / s_S, D_pat / s_P), with the scales s_S and s_P and the lo and hi thresholds taken from 2.3. Minimum length 10 px.
- Restrict it to pixels within 2 px of raw step pixels whose chroma D_mu < lo, i.e. steps that are currently kept as illumination.
- Exclude H35-SB glossy surfaces.
- Take the union with the material mask after H35-SB.
- Also save the unrestricted S_tex and D_pat maps under `outputs/study1/<arm>/texture/` for the later material-grouping work. They must not enter the detector.

⏸ **Checkpoint 2b**: pair table and failure-review page.

## Phase 3: J, junction ratio test (after detection)

**Why.** Under the per-channel model I_c = R_c·L_c, take the four quadrant means q at a crossing of two edges: sides A and B of the material edge, crossed with the lit (l) and dark (d) sides of the step. Their interaction χ = (q_Bd − q_Bl) − (q_Ad − q_Al) is 0 whenever at least one of the two edges is illumination. If both are material, χ is generally non-zero. The material edge is trusted, since the chroma detector has high precision. So χ ≈ 0 confirms the step as illumination, and χ well above noise makes it material. J never uses the ISD, so it is independent of U1 and U2.

3.1 Contours: skeletonise the raw step edges, link them into contours, and split at branch points.

3.2 Crossings: places where a raw step contour crosses the final material mask (after U1/U2 if active), with step pixels on both sides within ±6 px and a crossing angle of at least 30°. Use local tangents from a ±6 px fit.

3.3 Quadrants:
- The lit and dark sides come from the step's luma sign.
- Use one disk patch of radius 3 px per quadrant, centred on the quadrant bisector at a distance of at least 5 px from both curves.
- Compute the log-RGB mean and texture variance T_q per patch, with T defined as in the detector.

3.4 Statistic: J = ‖χ‖ / √(0.03² + Σ T_q / 4).
- Require a step magnitude of at least ln 1.25 on both material sides.
- Starting thresholds: consistent if J ≤ 2, inconsistent if J ≥ 4, undecided in between. Check them against the diagnostic in 3.5.

3.5 Diagnostic, before any relabelling:
- crossings per image;
- coverage: how many of the 56 lie on contour pieces with at least one decisive crossing;
- the J distribution on pieces carrying hit i pairs versus pieces carrying the 56.

⏸ **Checkpoint 3a**.

3.6 Contour decision:
- Relabel a step-contour piece (between branch points or crossings) as material when it touches at least one inconsistent crossing and no consistent one, by adding its pixels to the material mask.
- Leave conflicting pieces unchanged and log them.
- Never relabel material as illumination: χ ≈ 0 between two material edges doesn't say which one is the illumination edge. Log those cases only.

⏸ **Checkpoint 3b**: pair table and failure-review page.

## Phase 4: combinations and decision

**Before running Phase 4**, write this acceptance rule into `DECISIONS.md`. An arm is accepted only if all four hold:
1. i recall loses at most 4 pairs;
2. fixed − broken ≥ +5 pairs;
3. the fixes come from at least 3 images;
4. there are no b-pair regressions.

**Arms**: default, U1, U2, J, U1+U2, U1+U2+J. Include only the upgrades that passed their diagnostics.

**Report per arm**:
- i, b and i+b recall;
- m unconfused;
- harmful m confusions (zone / strict);
- lightness-like confusions recovered, out of 56;
- per-image breakdown and a without-084 column;
- fixed and broken pair IDs, each attributed to an upgrade. A flip goes to the first single upgrade that already gives it, as on the default page.

Build the failure-review page for the best arm with the existing generator under `outputs/failure_review/study1_<arm>/` and run its self-test.

⏸ **Checkpoint 4**: the owner decides. If an arm is accepted, freeze it as a new arm (`frozen/<arm>/params.json`) and leave `h29_h35sb` untouched.

**Held-out confirmation**: only on the owner's go-ahead, and only if the new batch of 15 has pair annotations. Run the frozen arm once with the same acceptance rule. No tuning afterwards.

## Deliverables

- code under `study1/`;
- outputs under `outputs/study1/`;
- failure-review pages;
- `DECISIONS.md` entries;
- a short `REPORT.md` section: what each upgrade recovered and broke, including negative results, with the commands to rerun everything.
