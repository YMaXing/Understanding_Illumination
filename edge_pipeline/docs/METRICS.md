# Metric definitions (ruling 3; recorded before any comparison)

Status: written down in Phase 1; implemented in the Phase 4 harness (`edge_pipeline/harness.py`). Rulings:
`illumination_edge/DECISIONS.md`, 2026-11-26 and 2026-11-27.

**Pre-registration (Phase 3 review ruling 3, 2026-11-27).** Any quantity used for a decision is registered here before
the run that produces it. Later additions are allowed but are labelled "added post hoc" where they are reported.

## Common to both definitions

**Pairs.**
- **Type filter (explicit; ruling 7 and the Phase 3 review, 2026-11-27):** detector-level metrics score only pairs
  whose type is in `{i, b, m}`: i and b should relax, m should not. The annotations-v1.1 types s and d are excluded
  by name before any aggregation. Any other type (one added later) is refused by the harness rather than scored or
  silently dropped.
- **Descriptors for v1.1 pairs** (Phase 4b on; the pair code only, Phase 2 ruling 1), for every i / b / m pair:
  w2 / w4 / w8 = |`importance.pair_s`(L_σ, q, σ)[0]| with L_σ = smooth(lum(img), σ); edge_pos for i / b =
  `pair_s`(L_4, q, 4)[1]; edge_pos for m = s_b of `m_confusion.seg_profile`(log_rgb(img), unit ISD at the rounded
  segment midpoint, q), the s_boundary that `walkthrough._desc_one` uses. On the 42 these reproduce desc_*.json exactly
  for every pair shared with the frozen labels (Phase 4b gate). (Phase 4 took the frozen descriptor for shared pairs
  and recomputed only the 2 changed i / b pairs.)
- Frozen labels are used for parity only, in Phases 3–4.
- After parity, the single label source is `metrics/annotations` at tag `annotations-v1.1`, for the 80 train + val
  images. labels_v2 is not mixed in.
- **A/B reference:** Phase 4 records the working_default baseline on annotations-v1.1 for the 42 (and the 38 after
  Phase 4b). That baseline is the reference for every comparison; the frozen-label parity targets below are not.
- The network test split is never scored, and rows naming a test-split image are refused on read
  (`sources.admit_rows`).

**Which step quantity each consumer uses** (ruling 1, 2026-11-27). The per-pixel maps difference across the L_σ
gradient normal and the pair code differences along the A–B segment, so they are different quantities off-normal.

| consumer | quantity | source |
|---|---|---|
| pair weight \|s(4)\| (every rate, D(λ), bootstrap) | pair-level s(4) | descriptor `w4` = \|`importance.pair_s`(L_4, q, 4)\| |
| pair log-RGB Δ (dperp, pair diagnostics) | pair-level Δ | `dperp.defs` on the cached log channels |
| node-level evidence (resolvers, policy, masks such as thin_shadow_deferral) | per-pixel edge-normal \|s(σ)\|, Δ | `step.abs_s2/4/8`, `step.dlogrgb4` (export_fields) |
| direction (θ) | either; direction transfers | — |

Magnitude thresholds calibrated on pair statistics do not transfer to node evidence and are re-derived there before use.

**Edge zone Z(q).** `validation.band(q, shape, edge_pos)`: pixels within 1 px of the A–B segment and within 2 px along
it of `edge_pos`, the descriptor's located edge position. For v1.1 labels, `edge_pos` and |s(4)| come from
descriptors computed with the frozen descriptor code on the cached evidence (Phases 4 and 4b).

**Weights and aggregation.**
- Each pair is weighted by |s(4)| (descriptor `w4`, `importance.pair_s` at σ = 4).
- A rate is a ratio of weighted sums over the pairs of the scope. Unweighted rates are reported alongside.
- 95% CIs: image bootstrap, 2000 resamples, `numpy.random.default_rng(0)`. One index matrix
  `integers(0, n_images, (2000, n_images))` serves every statistic of a run. A rate is the ratio of the summed
  per-image numerators and denominators. The CI is the 2.5 / 97.5 percentiles. Δ and D(λ) use the same draws for both
  arms (paired).

**D(λ).** D(λ) = Δrecall − λ·Δconfusion_long between two arms on the same pairs, with λ 0.25 primary and 0.5 as the
robustness check. The bootstrap resamples images, paired across the arms (HELDOUT_PROTOCOL §5a statistic).

**Pass/fail threshold.** A pixel is relaxed when w(x) < 0.5.

**Continuous forms.** relax(q) = mean over Z(q) of (1 − w). relax_long(q) = mean over Z(q) of (1 − w)·long(x).

## legacy_illum_only (parity only; never used for adoption decisions)

`armb2.cells_of` applied verbatim, with its w_illum replaced by T(R_i) and its mask by the illumination node set
{a = 1}. Its existing geometry handling is kept unchanged. Per pair:
- **wrel:** a zone pixel has T(R_i) < 0.5.
- **wrel_long:** such a pixel whose nearest illumination detection lies on an 8-connected contour of ≥ 16 px
  (`major_edges.long_only`).
- **harm:** relaxed at a zone pixel where the stored geom w ≥ 0.5.
- **relax, relax_long:** the continuous forms on T(R_i).

Recall is wrel over i + b. Confusion_long is wrel_long over m.

**Test.** Exact reproduction of the frozen targets on the 42 (`outputs/phase1/parity_targets.md`). No new
attribution rule on combined w.

| target (42 images, frozen labels) | weighted | unweighted |
|---|---|---|
| recall, pass/fail | 0.9428 | 0.9220 |
| confusion_long, pass/fail | 0.3893 | 0.2719 |
| recall, continuous | 0.8749 | 0.8490 |
| confusion_long, continuous | 0.3245 | 0.2190 |
| harm, pass/fail (reference) | 0.3325 | 0.2790 |

## combined (all comparisons)

Computed on the final combined w (bundle `w`), with **no geometry exemption**: an m pair relaxed only by geometry
counts as harm.

- **Relaxed set:** Z_w = {x : w(x) < 0.5}. Components are its 8-connected components.
- **Component length ℓ(C)** (ruling 3, 2026-11-27): ℓ(C) = (pixel count of the Zhang–Suen skeleton of C, from the
  thinning `contours.py` already uses, imported) + c × (number of free ends of the skeleton). long(x) =
  [ℓ(C(x)) ≥ 16]. The rule is source-agnostic: an illumination band and a geometric band that touch form one
  component.
  - **c** is calibrated once, label-free, on illumination-only components, so that the band rule matches the
    contour-length rule. It is fixed and recorded in DECISIONS.md before any labelled comparison (Phase 4).
  - **Calibration procedure (registered before the Phase 4 run):**
    - On each of the 42 working_default bundles, take Z_i = {T(R_i) < 0.5} and its 8-components. These are
      illumination-only by construction.
    - Contour rule at x ∈ Z_i: `major_edges.long_only`({a = 1}, 16) at x's nearest illumination node pixel, as
      `armb2.cells_of` uses it.
    - Skeleton rule at x: ℓ_c(C(x)) ≥ 16.
    - Agreement = the share of Z_i pixels where the two rules agree, pooled over the 42. c is the value in
      {0, 0.25, …, 8} with the highest agreement; ties go to the smallest c.
  - **Skeleton details:** `contours.thin` is applied to the whole relaxed set at once; 8-components do not interact
    under 3 × 3 thinning. A free end is a skeleton pixel with exactly one 8-neighbour in the skeleton, and an isolated
    skeleton pixel counts as two ends. long(x) = 0 outside the relaxed set.
  - The original proposal had no end correction; the notes below explain why c is needed.
  - Why a skeleton: the relaxed set is a band about 2·3.1 px wide around each illumination contour (T(R_i) < 0.5 for
    d < r0 + σ·√(2 ln(0.95/0.5)) ≈ 3.13 px), and geometric bands have other widths. Area therefore measures width ×
    length. The skeleton measures length and is cheap.
  - Known bias: thinning shortens a band by about its half-width at each free end. A 16-px contour can give a skeleton
    of about 12–16 px, while merged components grow.
  - Rejected alternatives: area / nominal width (depends on the source's width); geodesic diameter (ignores branches,
    costly).
  - **Comparison to report in Phase 4, on illumination-only relaxations** (zone pixels with T(R_i) < 0.5 and
    T(R_g) ≥ 0.5): how often, |s(4)|-weighted, the skeleton rule agrees with the contour-length rule (pair-level
    wrel_long), and confusion_long under each rule. If they disagree materially, the owner rules before any
    comparison uses the combined form.
  - **Ruling (Phase 4 review ruling 1, 2026-11-27): the merged-band rule stands** as the intended meaning, with c = 0.
    It agrees exactly with the contour rule on single-contour components. It differs where chained fragments form one
    continuous relaxed band in w, which the loss sees as one band. The combined confusion_long is not provisional.
    - **Known limitation:** a long band crossed near its tip is over-counted (the pair sees a band that is long
      elsewhere).
    - **Not comparable with legacy:** combined and legacy levels measure different things (length rule, no geometry
      exemption). Legacy stays as the history and is never differenced against combined.
    - **Diagnostic, never used for adoption: "contour rule on the combined relaxed set".** Confusion_long with
      long(x) = [x ∈ Z_w and x's nearest illumination node pixel lies on an 8-connected node piece of ≥ 16 px
      (`major_edges.long_only`({a = 1}, 16))]. Everything else is as in the combined form: the same Z_w, zones and
      weights, pass/fail and continuous. With no illumination node in the image, long(x) = 0.
- **recall (pass/fail):** i + b pairs with any zone pixel where w < 0.5, from any source, with no length rule.
- **confusion_long (pass/fail):** m pairs with any zone pixel where w < 0.5 and long(x).
- **Continuous:** recall_cont = relax over i + b; conf_long_cont = relax_long over m, with long from the combined
  components.
- **Source breakdown** (descriptive only; never changes a metric): each relaxed zone pixel is attributed to
  illumination only, geometry only, or both, by which term is < 0.5. Geometry handling is part of the metric, not an
  exemption: when `geometry_relaxes_alone` = false (build step 6), the same combined definition applies to that
  policy's w.

## Per-resolver attribution (catch-and-price; Phase 4)

For each pass-1 resolver r, w is recomputed from the graph with r's deltas removed (all other deltas kept). A pair is
"caught" by r when its pass/fail cell differs between the two w maps. Each catch is priced by its |s(4)| as a recall
gain (i + b) or a confusion change (m). Reported per resolver: Δrecall, Δconfusion_long and D(λ), with the bootstrap
above.

**Forms (Phase 3 review rulings 1–2, 2026-11-27), at resolver level and at change (delta tag) level.** M(S) is a
combined-metric rate on the w computed with the delta set S. "Off" is S with no deltas of the resolver or tag in
question.
- **Leave-one-out (primary):** M(all) − M(all minus X).
- **Alone:** M(X only, on the X-off base) − M(X-off base). At tag level the base is "no deltas of the resolver".
  Reported only for a change that can exist independently (Phase 4 review ruling 2). A resolver declares its change
  dependencies (`change_requires`; H35-SB: piece_drop requires release). A dependent change gets no "alone" and no
  interaction row; it is priced by leave-one-out only. Its prerequisite's "alone" is the resolver minus the dependent
  change (release alone = H35-SB minus piece_drop).
  - General rule (`harness.arm_valid`): an arm in which a kept change lacks a prerequisite cannot exist, and every
    form that uses such an arm is void. For H35-SB the "piece_drop only" arm is impossible, so release leave-one-out
    (all − piece_drop only), piece_drop alone and the interaction are void. The valid prices are H35-SB
    leave-one-out, release alone and piece_drop leave-one-out.
- **Interaction:** leave-one-out − alone, only when both changes can exist independently. With one resolver it is 0
  by construction. For two independent tags it would be M(all) − M(X only) − M(Y only) + M(off). For H35-SB it is
  void (piece_drop requires release).
- Each is reported as Δrecall and Δconfusion_long (pass/fail primary, continuous secondary; weighted and unweighted)
  and D(0.25) and D(0.5), with paired image-bootstrap CIs and the count of pairs whose pass/fail cell changes, by type.
- Shapley values only if the number of resolvers grows.

**Basis (ruling 1).**
- Primary: final w (the bundle `w`).
- Diagnostic, pre-registered and never used for adoption: the same forms with w replaced by T(R_i) of each arm, and
  the relaxed set and components taken from {T(R_i) < 0.5}.
- Prices are conditional on the geometry term. Every resolver is re-priced after any change to it (the build-step-6
  gate, its thresholds, γ_geom). Phase 5 sizing reports both bases.

## Phase 5 sizing registrations (registered in Phase 4c, 2026-11-27, before any Phase 5 run)

Phase 4b review, 2026-11-27. Every item is reported for the 42 and the 38 separately (v1.1 labels, working_default
bundles), |s(4)|-weighted and unweighted, with 95% image-bootstrap CIs where it is a rate. Descriptive sizing: nothing
here is an adoption criterion.

- **Source decomposition of recall and confusion_long.** A relaxed zone pixel is illumination-only (T_i < 0.5 ≤ T_g),
  geometry-only (T_g < 0.5 ≤ T_i) or both (T_i < 0.5 and T_g < 0.5).
  - A counted pair (recall: wrel; confusion_long: wrel_long) takes the source "illumination only" if every counted
    zone pixel is illumination-only, "geometry only" if every one is geometry-only, and "both" otherwise. The counted
    pixels are relaxed for recall, and relaxed and long for confusion_long.
  - The rate is reported as the sum of the three source parts.
  - Confusion_long is decomposed under the merged-band rule (the metric) and under the contour diagnostic.
- **Gate sizing for pairs that geometry alone relaxes** (pass/fail cells whose source is "geometry only"):
  - m pairs (the harm a gate would remove), on wrel and on wrel_long; i / b pairs (the recall a gate would cost),
    on wrel.
  - Each pair is split by the evidence available to a gate. Evidence region (primary): the 8-connected components of
    {T_g < 0.5} that contain the pair's relaxed zone pixels, i.e. the geometric band the pair crosses. Secondary: those
    zone pixels dilated by 3 px.
  - Classes, first match: a b-adjudicated node in the region (none exist in working_default); else a post-subtraction
    relaxed node (a = 1); else a raw step node; else none.
- **Channel attribution for those pairs** (diagnostic, network resolution):
  - Each geometry-relaxed zone pixel (r, c) is mapped to the network grid at (⌊r·h/H⌋, ⌊c·w/W⌋), and its channel is read
    from `geom.attribution_net`: 1 occlusion (depth), 2 fold, 3 Laplacian, 0 not relaxed at network resolution.
  - A pair takes the channel that holds a strict majority of its mapped pixels, else "mixed".
- **Unresolved nodes by the annotated pair type crossing them:**
  - A node is crossed by pair q if it lies within 1 px of q's A–B segment (`m_confusion.seg_hits`).
  - Reported: unresolved nodes crossed by at least one i, b and m pair (a node can count under several types) and
    crossed by none; pairs of each type crossing at least one unresolved node.
  - adke_neel_037 is listed separately and also shown with the image excluded.
- **Attribution:** on final w (primary) and on the illumination term (diagnostic), in the forms above, with the void
  rule (`harness.arm_valid`).

## Region builder gate (spec v1; registered in Phase 4c, 2026-11-27, before the first labelled run)

Train + val only (the 42 for selection, the 38 for confirmation), v1.1 labels (i / b / m; fresh descriptors), working_default
pass-1 graph. Implementation: `edge_pipeline/region_eval.py`, `tools/phase4c_regions.py`.

- **Pair end → region:** the majority label over the end's patch ((2r + 1)², r = its half-size, clipped to the image),
  not its centre pixel; ties go to the smaller label. Only the naive baseline has an unlabelled class (the dilated
  material mask), which is ignored. An end with no labelled patch pixel is unassigned, and its pair counts as not merged
  and as split.
- **Primary: false-merge rate.** m and b pairs with both ends in one S2 region; |s(4)|-weighted and unweighted, 95%
  image-bootstrap CIs.
- **Secondary: i-split rate.** i pairs whose ends fall in different S2 regions.
- **Reported separately:**
  - False merges on lightness-like vs chromatic m pairs. The Study 1 classification is the pair export's folded QC
    angle ≤ 15°, recomputed for v1.1 pairs by `labels.angle_classes`. Unclassified (undefined angle) m pairs and b
    pairs are shown too.
  - Coverage: pairs with an end whose centre pixel lies in the band, small-region or sky mask, or any of them.
  - Per-image region count and area distribution.
- **Baselines:** S1 units alone (at each h), and the naive version: 8-connected components of the complement of the
  final material mask dilated by r_b = 2.
- **Selection on the 42.**
  - Grid: L_min {8, 16, 32} × φ {0.3, 0.5, 0.7} × **h {0.25, 0.5, 1.0}** (threshold units of f = max(D_fine / 2,
    r₄ / τ_step)). Minimum marker area 16 px. 27 configs.
  - Rule: the lowest weighted false-merge rate. Among configs within 0.01 (absolute) of it, the lowest weighted i-split
    rate. Then the larger L_min. Then the lower weighted false-merge rate, the larger φ, the larger h.
- **Confirmation on the 38:** the selected config must beat the naive version on weighted false merges, and S1 units
  (at the selected h) on weighted i splits. Each is tested by the paired 95% image-bootstrap bound: the 97.5th
  percentile of (selected − baseline) < 0.
- **Determinism:** two independent runs give identical region and bundle hashes.

## Phase 5 additions (registered 2026-11-27, before any Phase 5 run; Phase 4c review)

Sizing only: no adoption decision, no threshold tuned on labels. Population: v1.1 i / b / m pairs (fresh descriptors,
`outputs/phase4b/labels.json`) on the working_default_regions_v1 bundles (w = working_default's w; regions v1). The 42
and the 38 are reported separately throughout, |s(4)|-weighted (primary) and unweighted, with 95% image-bootstrap CIs
over the set's images. Study 1 class (`labels.angle_classes`) for m and b pairs: lightness-like (folded QC angle ≤ 15°),
chromatic, or unclassified.

- **i-split causes** (split i pairs of regions v1). Sample the A–B segment every 0.5 px (rounded to pixels). Each place
  where the S2 label changes is a crossing c, with the S1 units (u, v) on either side and final regions R1 ≠ R2.
  Each crossing gets the first cause that applies:
  - (a) the RAG edge (u, v) is keep_split, a node with p_mat ≥ 0.5 lies within r_b + 1 px of c, and c is within
    2 + r_b px (along the segment) of edge_pos: the split sits on the i edge itself, a material false positive;
  - (b) (u, v) is keep_split, or R1 and R2 carry a cannot-link from any keep_split unit pair between them: a keep_split
    from a nearby, distinct material edge;
  - (c) the final-state region distance D(R1, R2) exceeds the veto threshold: an appearance-veto refusal;
  - (d) none of these: no merge path (residual).
  A pair takes its highest-priority crossing cause (a > b > c > d). The i-split rate is reported as the sum of the four
  parts.
- **Lightness-like shares:** the share of the false-merge numerator (regions v1) from lightness-like pairs, for m and
  for b separately; and the share of the combined confusion_long numerator from lightness-like m pairs.
- **θ sizing** (a candidate θ-based p_mat resolver):
  - θ = atan2(d⊥, |d∥|) from `dperp.defs.pair_vector`, the existing pair code, on the cached image and raw ISD map
    (σ = 4). On the 42, fresh θ is checked against `dperp/pairs.csv` on shared pairs.
  - Target set T: lightness-like m and b pairs that are falsely merged (both ends in one regions-v1 region) or relaxed
    (combined wrel).
  - Reach: the weighted share of T whose θ exceeds the q-quantile of the set's i-pair θ, for q ∈ {0.90, 0.95, 0.99}. A
    descriptive curve; no operating point is chosen.
  - Separation: AUC(T vs i), ties count one half, weighted (w4 products) and unweighted, with CIs.
- **partH (the merged prompt's Phase 5 plan; "diagnostic, sizing only"):**
  - (a) A b pair is subtracted by step − material if it is relaxed (wrel) under T_raw, the same weight function on the
    raw step node set, and not under T(R_i).
    - Reported: the weighted share of b pairs subtracted. It is split by geometry: "geometry relaxes" (some zone pixel
      with T_g < 0.5) vs "geometry does not" (T_g ≥ 0.5 over the whole zone; the prompt's "geom w ≥ 0.5 over the edge
      zone"). It is also split by class.
  - (b)(i) m pairs relaxed only through geometry (combined wrel, and wrel_long, source "geometry only"): weighted share
    of all m, by class. (ii) The same for i pairs, and for b.
  - (b)(iii) Gated sizing simulation, a proxy for build step 6 (ruling 2: evidence = the post-subtraction relaxed set
    ∪ b-adjudicated nodes), not its design.
    - T_g′ = T_g on the 8-connected components of {T_g < 0.5} that contain an a = 1 node pixel or a b-adjudicated node
      (none in working_default), and 1 elsewhere.
    - w_gate = clip(min(T_i, T_g′), 0.05, 1).
    - Reported: combined recall and confusion_long (pass/fail and continuous) on w_gate, and the paired Δ against w.
  - (c) Glossy (the 42 only; the 38 hold no glossy-pool image).
    - The 17 glossy images' share of the 42's confusion_long numerator, on T(R_i) and on combined w, and of the recall
      failures (the weight of i + b pairs not relaxed).
    - Pairs with a bare metal or glass side: the owner-decided glossy strata (`glossy_dev/strata`, `glossy_confirm/
      strata`: bare_metal ∪ glass_side) and the precision review's metal_glass = yes (dev export), matched by t.
      Reported: counts and shares of confusion_long and of recall failures.
- **Candidate ceilings** (the ranking table). An addressable pair set S is defined per candidate.
  - Recall ceiling = Σ w over the i + b pairs in S that are not relaxed, / Σ w over all i + b.
  - Confusion ceiling = Σ w over the m pairs in S that are counted in confusion_long, / Σ w over all m. Where a
    candidate can also add confusion: risk = Σ w over the m pairs in S not counted, / Σ w over m.
  - Each is computed on final w (combined) and on T(R_i) (the illumination term), with CIs.
  - Region ceilings = Σ w over falsely merged m + b pairs in S / Σ w over m + b, and Σ w over split i pairs in S /
    Σ w over i.
  - Addressable sets:
    - **Step 5, b-edge policy:** recall: b pairs. Region: b false merges.
    - **Step 6, gate + depth-edge region option:** confusion: m pairs counted with every counted pixel geometry-only and
      gate evidence (component) "raw step only" or "none". Recall cost: i / b pairs relaxed geometry-only with that
      evidence. The (b)(iii) simulation is reported alongside. Region: falsely merged m + b pairs whose A–B segment
      crosses an occlusion-edge pixel (`m_confusion.seg_hits` on the nearest-upsampled depth_edge_mask). Cost: unsplit
      i pairs whose segment crosses one.
    - **Step 7, continuation override:** recall: i + b pairs not relaxed whose edge zone dilated by 3 px holds an
      unresolved (suppressed) step node. Risk: m pairs not counted with that property. Region: none. An upper bound;
      the override itself is not re-tested.
    - **Step 8, linking, pass-2 resolvers and the global anchor:** region: all split i pairs (linking), and falsely
      merged lightness-like m pairs (the pass-2 brightness bound needs linking). Weight: the step-7 sets (pass-2
      adjudication of unresolved nodes), shown as overlapping.
    - **θ-based p_mat resolver:** confusion: counted m pairs in T with θ above the i-quantile q; recall cost: relaxed
      i / b pairs above it; region: falsely merged pairs of T above it. At q 0.90 / 0.95 / 0.99, plus the bound with all
      of T.
    - **working_default − piece_drop:** measured, not bounded.
      - Weight: −(piece_drop leave-one-out), from the attribution arms, on final w and T(R_i).
      - Region: regions v1 rebuilt on the release-only graph (piece_drop removed), with the paired Δ in false merges and
        i splits.

## Phase 6 Part C: paired weight-level A/B of the geometry arms (registered 2026-11-27, before the run)

Informative only: no arm is eliminated at weight level; every built and validated arm goes to the training-side sweep
(Phase 5 review ruling 1).

- **Arms:** the bundles of working_default_regions_v1 (w = clip(min(T(R_i), T(R_g)), 0.05, 1)) and
  illum_only_regions_v1 (w = clip(T(R_i), 0.05, 1)). The third arm, working_default_nolap_regions_v1, enters only if
  Part B builds it. Every pair of arms is compared, as A − B with A the arm with more geometric relaxation.
- **Population:** v1.1 i / b / m pairs (fresh descriptors, `outputs/phase4b/labels.json`), the 42 and the 38
  separately. Study 1 classes from `labels.angle_classes`.
- **Per comparison and set:** Δrecall and Δconfusion_long on the combined metric (merged-band rule, c = 0), with
  D(0.25) and D(0.5) = Δrecall − λ·Δconfusion_long.
  - Pass/fail primary, continuous secondary; |s(4)|-weighted and unweighted.
  - 95% paired image-bootstrap CIs (2000 draws, default_rng(0), one index matrix per set).
  - The contour diagnostic (confusion_long with the contour rule on each arm's own relaxed set) alongside, never for
    adoption.
- **Break-even λ:** λ* = Δrecall / Δconfusion_long, the λ at which D(λ) = 0.
  - Point value from the pass/fail weighted Δs, with a bootstrap 95% interval over the draws where Δconfusion_long
    ≠ 0.
  - Interpretation: A beats B for λ < λ* when both Δs are positive. When the signs differ, D has one sign for every
    λ ≥ 0, which is reported as "dominates" / "dominated".
- **Confusion change by class:** Δconfusion_long split into the chromatic and the lightness-like m parts (numerator
  restricted to the class, denominator all m, so the parts sum to the total, unclassified listed if nonzero), and also
  as within-class rate changes; pass/fail and continuous, weighted and unweighted, with CIs.

## Phase 7: decomposition-level evaluation (registered 2026-11-27, before any graded run)

The grader (`metrics/`, untouched) is the evaluation authority (Phase 6 review ruling 4).
- **Grading protocol:**
  - Predictions are {stem: ℓI − a·n}. ℓI comes from the grader's own loader (`core.io.load_image`: full resolution,
    stored frame, natural log of max(I, 1)); n is the bundle isd; a is the predicted per-pixel scalar.
  - Grading runs in-process (`core.api.Grader`) in the grader's own pinned uv env (metrics/), never with test=True:
    `Grader("train")` (60 images) and `Grader("val")` (20 images).
  - The torch env (geometry/dedicated) has the grader's dependencies, but at other versions, so predictions are made
    there and graded in the metrics env.
- **Headline** (lower is better; the grader's numbers and CIs): Split = (ER_i + ER_m)/2 (the selection score, Phase 6
  review ruling 3), ER_i, ER_m, Leak, Long-range.
- **Secondaries** (training layer, from `res["pairs"]`; grader unmodified). Eligible = J[0.10]["headline"] is not None;
  fail = not J[0.10]["pass"]. Image bootstrap 2000, default_rng(0). Checked: the layer's own ER_i / ER_m equal the
  grader's.
  - **Δr-only on i** (Prof. Maxwell's metric 1): over eligible i pairs, fail iff E = ‖ΔℓR‖ > the grader's widened E
    tolerance (tolE_wide), dropping the H_R part. Also the mean E, with CI.
  - **ER_m by Study 1 class** (lightness-like / chromatic; `labels.angle_classes`, joined by pair id).
  - **Glossy / non-glossy** (split100 glossy_pool): ER_i, ER_m and Split per subset, with CIs.
  - **Metal / glass pairs:** the glossy strata (bare_metal ∪ glass_side) and the precision review's metal_glass = yes,
    matched by pair id: ER per kind, with CIs.
  - Leak and Long-range (headline).
- **Part D reference rows** (evaluation only; never used in training):
  - **Trivial:** L = constant (ℓR = ℓI, i.e. a = 0).
  - **Existing classic Retinex:** `metrics/core/retinex.classic_retinex` (metrics-v1 65f8c5c and the working copy;
    absent from all other branches) at its configured threshold 0.005, channel_norm. Not re-tuned.
  - **Colour Retinex, MIT intrinsic-images form** (`training/training/retinex.py`):
    - ℓY = log of the mean of the three channels (intensity); chromaticity ρ = I / Σ_c I_c.
    - A forward 4-neighbour link goes to R iff |ΔℓY| > T_Y or ‖Δρ‖₂ > T_ρ, otherwise to L.
    - ℓR_Y is reconstructed from the R links by a least-squares Poisson solve with Neumann boundary
      (`metrics/core/retinex.poisson_neumann`).
    - ℓL = ℓY − ℓR_Y (grey), and ℓR_c = ℓI_c − ℓL.
    - Grid: T_Y ∈ {0.05, 0.1, 0.2, 0.4} × T_ρ ∈ {0.005, 0.01, 0.02, 0.04, ∞}, 20 configs (T_ρ = ∞ is intensity-only).
    - Selection: the lowest train Split; ties go to the larger T_Y, then the larger T_ρ. Reported on train and val.
- **Part C loss-level sweep:** defined as the Phase 7 scope rules (every built arm × λ_m ∈ {0.01, 0.03, 0.1, 0.3, 1},
  q 0.95, γ 1, all 80; train Split selection, ties by smaller λ_m; val confirmation by the paired bootstrap).
  - Optimiser (Part B): Adam lr 0.01, from a = 0; stop when |L_t − L_{t−50}| / |L_{t−50}| < 1e-5, cap 3000 steps.
  - **Not run** (Phase 7 report): the label-free drift diagnostic (`training/tools/drift_diag.py`) shows that the
    registered loss has no fixed point. With the stop-gradient q = 0.95 anchor, a drifts at about lr per step and the
    loss stops changing, so the converged a and every score depend on lr and the stop rule. The sweep awaits the
    owner's ruling.
- **Visual set rule** (label-free; recorded before it is computed):
  - Crease score = the share of an image's network-resolution pixels with fold_w_net < 0.5 or laplacian_w_net < 0.5
    (its stored geom_v1_1 npz).
  - The set: the 4 highest among the non-glossy train + val images and the 3 highest among the glossy train + val
    images (split100 glossy_pool); ties by stem.
- **U-Net smoke test** (Part E): an infrastructure check only. With no selected config, it uses a declared
  placeholder, working_default_regions_v1 at λ_m 0.1 (the grid midpoint). It is not a selection.
- **Join check** (read-only): grader per-pair records (image, id) vs the harness's v1.1 pair cells (stem,
  "t=" + t), for the i / b / m pairs of the 42 and the 38.

## Phase 7b (registered 2026-11-27, before any Phase 7b run; Phase 7 review rulings)

These replace the Phase 7 material term and add the gate and the two-stage sweep. The Phase 7 grading protocol,
headline and secondaries are unchanged.
- **Material term M (ruling 1):** per pixel and channel, u = log R_c − a_r,c and ρ_q(u) = q·u if u ≥ 0, else
  (1 − q)·(−u), with no smoothing. M = Σ over anchored pixels of Σ_c ρ_q(u), divided by the number of anchored pixels.
  - a_r,c is the stop-gradient inverted-CDF q-quantile over region r's eligible pixels: the ⌈q·N⌉-th smallest value
    (1-based; index ⌈q·N⌉ − 1, floored at 0), recomputed every step, vectorised.
  - The anchor statistic and the loss use the same eligible set (not in the band, sky, saturated or small-region
    masks).
  - S is unchanged.
- **Augmentation:** horizontal flips only (ruling 4).
- **Display:** raw a, with no zero-median normalisation (ruling 5).
  - Maps are rendered for display only: L = exp(a·n) and R = exp(ℓI − a·n), each tonemapped by its own 99.5th
    percentile and gamma 1/2.2; a in false colour with its own min / max printed.
- **Reference bar:** the trivial row (train Split 0.4996, val Split 0.5000); the Retinex rows are context (ruling 6).
- **Part B, convergence gate** (3 train images acharya_mrudula_048, acharya_mrudula_072, acharya_mrudula_073;
  working_default_regions_v1; configs (q 0.95, λ_m 10), (q 0.95, λ_m 0.3), (q 0.5, λ_m 10); Adam lr 0.01 and 0.003):
  - Each run is a fixed 5,000 steps, with no early stop.
  - Criteria, all required:
    - |median a over anchored pixels at step 5000 − at step 4000| < 0.01, per run;
    - the Split of the 3 images (Grader("train", images = the 3)) at lr 0.01 and at lr 0.003 within 0.005, per config;
      the max per-pixel |Δa| is reported;
    - a plateau: the total loss at step 5000 ≤ at step 1000, and |L_5000 − L_4000| / L_4000 < 1e-3, per run.
  - Also reported, at lr 0.01, where the registered Phase 7 stop rule (|L_t − L_{t−50}| / |L_{t−50}| < 1e-5, cap 3000)
    would have stopped: the step, the max |Δa| against step 5000, and the Split there.
  - Timing: seconds per image per config under the registered rule. Projection for Parts C and D: 24 configs × 80
    images × the mean time, with the planned number of concurrent GPU workers. Stop if > 12 h.
- **Part C / D sweep:**
  - Stage 1: arms working_default_regions_v1, working_default_nolap_regions_v1, illum_only_regions_v1 × λ_m ∈ {0.03,
    0.1, 0.3, 1, 3, 10}, at q 0.95.
  - Stage 2: q 0.5 at the stage-1 arm × the same λ_m.
  - Every config runs on all 80 train + val images with the registered rule (Adam lr 0.01 from a = 0, |L_t − L_{t−50}|
    / |L_{t−50}| < 1e-5, cap 3000).
  - Per run: steps, converged flag, S, M, total, seconds.
  - Stage-1 arm: the lowest train Split among the 18 stage-1 configs, ties by the smaller λ_m. Final pick: the lowest
    train Split over all 24, ties by the smaller λ_m, then q 0.95.
  - Confirmation: the paired image-bootstrap (val images, 2000 draws, default_rng(0)) 95% CI of Split(pick) −
    Split(best val config) must include 0 or lie below it.
    - Split per draw = (ER_i + ER_m)/2 from the resampled eligible i and m counts (the layer's own ER, which equals the
      grader's).
    - If the pick is itself the best on val, the confirmation passes trivially.
- **Rank agreement:**
  - The arms' weight-level order comes from the Phase 7 three-arm A/B: by D(0.25) pass/fail weighted, on the 42 and on
    the 38 separately, under the merged-band rule and under the contour form. Arm X ranks above Y if D(0.25) of X − Y
    > 0.
  - The decomposition order is by train Split (lower better), and also by val Split.
  - Agreement = Kendall τ over the 3 arms, at the stage-1 λ_m and at each λ_m.
- **q comparison:** at the stage-1 arm, per λ_m, Split(q 0.95) − Split(q 0.5) on train and on val, with the paired
  image-bootstrap CI.

## Phase 7c (registered 2026-11-27, before any Phase 7c run; Phase 7b review rulings)

Grading as in Phase 7. "The 3 gate images" are acharya_mrudula_048, acharya_mrudula_072, acharya_mrudula_073 (train).
- **A1, breakdown:** per image, ER_i, ER_m and Split = (ER_i + ER_m)/2 (when both are defined), from the grader's per-pair
  rows (eligible at τ 0.10). For every Phase 7b gate run (a at step 5000, both lrs) and for the trivial row.
- **A2, constant-a test** (all 80; train and val graded separately):
  - log R = ℓI − a₀·n for a₀ ∈ {−0.5, −1, −2}, with n the bundle isd (the same for every arm). Headline: ER_i, ER_m,
    Split.
  - Angle between the ends' n: each end's patch ((2r + 1)², clipped) per-channel median of n, normalised; the angle in
    degrees between the two ends. Distribution quantiles 10 / 50 / 90 / 99 for i, m and s_random pairs (all eligible
    or not; all 80).
  - Per-image angular spread: the angle of each pixel's n to the image's normalised mean n. Per-image median and 95th
    percentile, and their distribution over the 80.
- **A3:** the Phase 7b gate (tools/gate_run.py, same images, configs, lrs, 5000 steps) on illum_only_regions_v1, with A1.
- **A4, per region** (the S2 group ids, shared by both arms), for every gate run pair (config, lr 0.01 vs 0.003, both
  arms):
  - The median over the region's pixels of |a_0.01 − a_0.003| at step 5000.
  - The region's boundary links (4-neighbour links with one end in the region), and the share of them with
    w_link = min(w_p, w_q) < 0.5.
  - Reported: the Spearman correlation across regions (all images pooled, and per image), and a binned table (share
    bins [0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1]: region count and the median of region |Δa|). Regions
    without boundary links are excluded.
- **Amended loss (rulings 2–3)**, in the original units: P(a, c) = S(a) + λ_m·M(a, c) + δ·Q(a) + η·mean(a²).
  - M(a, c) = Σ_r Σ_{p eligible in r} Σ_ch ρ_q(ℓI − a·n − c_r)_p,ch / N_anchored, with ρ_q the exact pinball. At the
    optimum over c this is Σ_r F_r / N_anchored, the Phase 7b M.
  - Q = Σ_links w_link |Δ(a·n)|² / Σw: the same links and weights as S, with the squared Euclidean norm over channels.
- **Solver** (`training/training/pd_solver.py`): Condat–Vũ on N_anchored·P, jointly over (a, c̃).
  - c̃_r,ch = c_r,ch·sqrt(N_r), the scaling that makes ‖K‖² ≤ 10.
  - The smooth part N(δQ + η mean(a²)) goes through its gradient (Lipschitz L_f).
  - S = Σ_ℓ α_ℓ ρ_ε(Δ_ℓ(a·n)) with α_ℓ = N·w_ℓ/Σw, and the pinball λ Σ ρ_q(ℓI − a·n − c), go through the proxes of their
    conjugates. The pinball's conjugate is a box [λ(q − 1), λq]; the Charbonnier's prox is radial, by Newton.
  - Iteration: x⁺ = x − τ(∇f(x) + Kᵀy); y⁺ = prox_{σh*}(y + σK(2x⁺ − x)); with 1/τ − σ‖K‖² ≥ L_f/2, ‖K‖² ≤ 10.
  - Step settings: σ = s/√10, τ = 0.99 / (L_f/2 + 10σ), for s ∈ {1, 0.25} (setting 1, setting 2).
  - Warm start: a = 0; c = the per-region, per-channel inverted-CDF q-quantile of ℓI over eligible pixels; y = 0.
  - **Stop on the duality gap.** The restricted gap on the box B = {|a| ≤ 50, |c| ≤ 50} (log units) is bounded by
    G = [h(Kx) + h*(y) − ⟨Kx, y⟩] + ⟨∇f(x) + Kᵀy, x⟩ + Σ_j A_j |(∇f(x) + Kᵀy)_j|, with A_j the box half-widths. That
    bound is ≥ the restricted gap, and 0 at a saddle point.
  - Stop when G / P ≤ 1e-4 (tentative), or at 20,000 iterations (tentative). A label-free prototype on one gate image
    (loss only, no grading) may revise this tolerance and cap; any revision is registered here before B2. A solution
    with max |a| or |c| ≥ 50 voids the certificate and is reported.
  - **B1 checks:**
    - each c within 1e-3 of an exact minimiser of its region's pinball sum, i.e. inside the interval between its
      ⌈qN⌉-th and next order statistics, widened by 1e-3;
    - P(a, c) / N within 1e-4 (relative) of the stop-gradient formulation's loss at the same a;
    - on 3 synthetic small cases and on the gate images.
- **B2:**
  - δ ∈ {1e-4, 1e-3, 1e-2, 1e-1} with η = 1e-6, at (q 0.95, λ_m 0.3, working_default_regions_v1) on the 3 gate images.
  - The chosen δ is the smallest at which the B3 agreement criterion holds on all 3 images.
  - η's effect: at the chosen δ, Split with η = 1e-6 vs η = 0 on the 3 images (both step setting 1).
- **B3 uniqueness gate** (chosen δ; 3 gate images; settings (q 0.95, λ_m 10), (q 0.95, λ_m 0.3), (q 0.5, λ_m 10);
  arms working_default_regions_v1, illum_only_regions_v1):
  - Settings 1 and 2 must agree: max |Δa| < 0.01 over all pixels, Split (the 3 images) within 0.005, and both gaps
    ≤ the tolerance.
  - Projection: 24 × 80 × the mean seconds per image per config (setting 1) / 3 workers. Stop if > 12 h.
- **B4:** ER_i, ER_m and Split on the 3 gate images (setting 1), both arms, every B3 setting, against the trivial row.
- **Part C, n candidates** (evaluated, not adopted):
  - (i) the per-image ISD: the normalised mean of the bundle isd over all pixels, oriented to a positive sum.
  - (ii) the low-passed map: each isd component Gaussian-filtered at σ = 64 px (scipy.ndimage, mode reflect, truncate
    4), renormalised per pixel and oriented to a positive sum.
  - Each candidate replaces n in log L = a·n, in S, Q, M and the grading prediction. For each: A2 (all 80) and B4 (the
    chosen δ; both arms).

## Phase 7c, Part D (registered 2026-11-27, before any Phase 7c run; owner addendum)

- **D1, continuous errors:** for every row reported in A and B, the median and mean of the grader's per-pair E over
  the eligible pairs (headline not None at τ 0.10), pooled over the row's images, separately for i pairs
  (E = ‖ΔℓR‖) and m pairs (E = ‖ΔℓL‖). ‖·‖ is the grader's channel norm (the RMS over channels).
- **D2, representability ceiling** (all annotated i pairs of train and val; the ceiling is on the eligible ones, which
  is what ER_i counts; i eligibility does not depend on the prediction):
  - ΔℓI = PB_I − PA_I, the grader's patch medians.
  - n_A and n_B are the per-channel medians of n over the same patch pixels. They are obtained by grading the n map
    itself as a prediction and reading PA_R and PB_R.
  - n̂ = normalise(n_A/‖n_A‖ + n_B/‖n_B‖).
  - The residual is ρ = ‖ΔℓI − (ΔℓI·n̂) n̂‖, in the channel norm.
  - The ceiling is k/n over eligible i pairs with ρ > tolE_wide (the pair's own widened E tolerance; also reported at
    plain τ), with the image-bootstrap CI.
  - Exact two-end variant: the residual of ΔℓI from span{n_A, n_B} (a free at each end).
  - Free 3-channel L: every ΔℓI is representable, so ρ = 0 and the ceiling is 0 by construction (reported as such).
  - This is an E-only bound. It omits the profile condition H_R and the patch-median nonlinearity, so it is a lower
    bound on the ER_i that any a·n prediction can reach.
  - Computed for the bundle n and for both Part C candidates. For candidate (i), n_A = n_B.
- **D3, failure attribution by region status** (B4's runs):
  - Each pair's ends are its centre pixels (ax, ay) and (bx, by).
  - The region label is the arm's bundle group_ids (S2) at each end.
  - ER_m is reported on eligible m pairs with both ends in one region vs in different regions; ER_i on eligible i
    pairs that are split (different regions) vs unsplit (one region).
  - Each as k/n with the image-bootstrap CI.
- **Oracle synthetic test** (only if a Part B or C stop condition fires; no labels, no real image content except one n):
  - A 384 × 384 image with 16 material regions (a seeded Voronoi partition), each a constant log R drawn in
    [−2, −0.2]³ (rng 0).
  - n is constant: the per-image ISD (candidate i) of acharya_mrudula_048.
  - a_true = 0.15·(x/W − 0.5) (a mild gradient), minus 1.5 inside two cast-shadow polygons that cross region
    boundaries, with a 4 px linear penumbra.
  - log I = log R + a_true·n.
  - Perfect inputs:
    - w = 0 on links that touch a penumbra pixel, 1 elsewhere;
    - regions = the true partition;
    - eligible = all pixels.
  - The amended loss and solver are run at the chosen δ (else the largest grid δ), η 1e-6, at the three B3 settings.
  - Recovered if, outside the penumbra bands, |a − a_true − m| has median < 0.02 and 99th percentile < 0.1, where m is
    the median of a − a_true. The global shift along n is unidentifiable and is removed.

## Phase 7c, B1 prototype revisions (registered 2026-11-27, after the label-free prototype and before B2)

The prototype used acharya_mrudula_048, working_default_regions_v1, q 0.95, λ_m 0.3, δ 1e-2 (and 1e-1), η 1e-6. It
looked at the loss, the gap and the iterates only; nothing was graded.

- **What the prototype showed:**
  - The registered box-form bound G is unattainable. After 1000 iterations G/(N·P) = 5.85: the box terms
    A·Σ|g| ≈ 4.7e4 (a) and ≈ 4e4 (c), against N·P ≈ 1.0e4. A 1e-4 relative bound would need |g| ≈ 3e-8 per pixel.
  - The float64 iteration costs 12.3 ms.
  - After 40,000 iterations the tight relative gap is 7.2e-2 at s = 1 and 6.1e-4 at s = 0.25.
  - Between the two step settings, sup |Δa| = 1.19 (δ 1e-2) and 0.94 (δ 1e-1). 99% of the variance of Δa is
    per-region constant: 0.076 of 0.077 is between-region.
  - Over those iterations P/N moves only in the 6th digit.
  - This is reported in B1. It was seen on one gate image at the B2 setting, before B2, with no labels.
- **Revision 1, the certificate.** The stop uses G′ (pd_solver.Problem.gap_tight), on the same box B. It is still an
  upper bound on the restricted gap.
  - The dual point is repaired for c: per region and channel, y₂ is shifted inside its box in proportion to slack so
    that Σ_p y₂ = 0, which makes the c-part of Kᵀy′ vanish where the box allows.
  - The a-part uses f's strong convexity μ = 2Nη/(HW): −Σ_j min over the box of (g_j d_j + μ/2 d_j²).
  - The registered box-form G is still computed at the end of every run and reported.
- **Revision 2, the arithmetic.** The iterations run in float32 through a torch.compile'd step (one fused iteration).
  The gap, the B1 checks and the saved a and c are float64 evaluations, cast from the float32 iterates.
  - Compile time (≈ 90 s per image shape) is excluded from the per-image time and reported separately.
  - The compiled float32 step costs ≈ 1.5 ms on one gate image (1.65 ms re-measured).
  - Deterministic algorithms are not requested for the solver. Under them, index_add_ runs 10× slower (5.9 vs
    0.59 ms), and the deterministic substitutes cost 4.8 ms (segment_reduce) or 70 ms (cumsum) per iteration.
  - The unique-index scatter uses index_copy_. The per-region sums use index_add_, whose float atomics give
    run-to-run differences at rounding level. One repeat run measures that spread and is reported in B2.
- **Revision 3, the tolerance and cap.** Stop when G′/(N·P) ≤ 1e-3, or at 40,000 iterations. The cap is the 12 h
  budget: 24 × 80 × 40,000 × 1.5 ms / 3 workers ≈ 8 h.
- **Unchanged:** the loss, the step settings (s ∈ {1, 0.25}), the warm start, the box A = 50, and the B2, B3 and B4
  criteria. Because of the slow region-level modes, B3's agreement criterion, not the gap, decides uniqueness.
- **Synthetic B1 checks** (24 × 30, 12 regions, random w, n near-constant, 20% ineligible; settings (0.95, 10, δ 1e-2),
  (0.95, 0.3, δ 1e-2), (0.5, 10, δ 1e-1), float64, box-form gap, tol 1e-7, cap 60,000):
  - registered relative gap 6e-8 to 2.5e-6;
  - c violation ≤ 6e-6, with no entry over 1e-3;
  - P/N vs the stop-gradient form: relative difference ≤ 1.5e-7;
  - sup |Δa| between the step settings: 9.9e-5, 6.7e-7, 2.0e-3.

## Phase 7d, loss-level sweep (registered 2026-11-28, before any Phase 7d run; Phase 7c review rulings)

Images: all 80 train+val (split100; never test). Grading as in Phase 7: log R = ℓI − a·n, with ℓI from the grader's
loader and n the bundle isd; Grader("train") and Grader("val"); τ 0.10; image-bootstrap CIs (2000, rng 0).

- **Loss:** the amended loss (METRICS.md "Phase 7c") with δ = 1e-4 and η = 1e-6.
- **Solver:** training/pd_solver.py as in Phase 7c (the tight gap G′, tolerance 1e-3, cap 40,000, float32 steps,
  float64 gap and checks, deterministic mode off), with two speed changes to the same iteration.
  - **Padding.** Each image's data is padded to a canonical shape: H and W up to a multiple of 64, eligible entries to
    Hp·Wp, regions to 384. Padded entries are inert (n = 0, link weights 0, a sink slot and a sink region with
    isq = 0). So one static compile per shape serves every image and config.
  - **Spread atomics.** The per-region sums use 64 replica rows per region and are summed afterwards. The atomic
    contention was 62% of the step.
  - Check, label-free, on the 3 gate images at the B2 setting (q 0.95, λ_m 0.3, δ 1e-4, s = 1, 40,000 iterations):
    - P/N equals the Phase 7c B2 runs to 6 digits;
    - a differs by ≤ 0.064, region offsets (ruling 2);
    - 0.55–0.61 ms per iteration, against 0.84–1.2 ms in B2.
  - One worker: concurrent workers on the one GPU measured slower in total (3 workers: 2.8–5.5 ms per iteration each).
  - The optional coarse region-offset step (ruling 3) is not used.
- **Step settings:** the sweep runs at s = 0.25. In Phase 7c B2 it gave the lower final loss on all 3 images at every δ
  and was the only setting to meet the tolerance. The agreement check uses s = 1. Warm start as in Phase 7c.
- **Grid:**
  - Stage 1: arms working_default_regions_v1, working_default_nolap_regions_v1, illum_only_regions_v1 × λ_m ∈ {0.03,
    0.1, 0.3, 1, 3, 10} at q 0.95.
  - The stage-1 arm has the lowest train Split among the 18. Ties go to the smaller λ_m, then to the arm order above.
  - Stage 2: q 0.5 at the stage-1 arm × the same 6 λ_m.
- **Agreement (ruling 2):**
  - For every config, on the 3 gate images, s = 1 against the sweep's s = 0.25.
    - Pass: for each of the 3 images |P₁ − P₂| / |P₂| ≤ 1e-3 (P = the final N·P, original units), and
      |Split₁ − Split₂| ≤ 0.005, with Split pooled over the 3 images.
    - Informational: a's sup and 99th percentile of |Δa|, and the share of var(Δa) explained by per-region means.
  - For the final pick, on all 80: per-image loss as above for every image, and Split within 0.005 for train (60) and
    val (20) separately.
  - A config fails if any part fails. If more than 2 of the 24 configs fail (each config counted once; the pick's 80-image
    check counts toward the pick), stop and report.
- **Selection:** the pick is the lowest train Split over all 24. Ties go to the smaller λ_m, then to q 0.95, then to
  the arm order.
- **Beats-trivial gate:**
  - (i) the pick's train Split has a 95% CI upper bound below 0.50 (the grader's headline CI);
  - (ii) the paired val difference Split(pick) − Split(trivial) has a 95% CI entirely below 0 (paired image bootstrap
    over the 20 val images, on the same eligible pairs);
  - for every config: whether its train CI upper bound is below 0.50.
- **Val confirmation:** the paired val 95% CI of Split(pick) − Split(best val config) has its lower bound ≤ 0, or the
  pick is the best val config. The best val config is the lowest val Split, with the same tie rule.
- **Branch:** A if gate (i) and (ii) pass and the confirmation passes; B otherwise.
- **Report:**
  - The full grid, train and val: Split, ER_i, ER_m, Leak (s_random) and Long-range (d_R) with CIs. Also the median
    and mean E on i pairs and on m pairs.
  - Secondaries (training/grade.py secondaries) at the pick and per arm at the stage-1 λ_m: Δr-only ER on i pairs, ER_m
    chromatic and lightness-like, glossy and non-glossy, and metal/glass by kind.
  - The trivial, classic Retinex and colour Retinex rows from training/outputs/phase7/refs.json
    (`c831499ecb8dfe572fe8c1dac37e60cac4c55c1801bf880d0b2a114364d37cb5`).
  - Rank agreement, as in tools/sweep_grade.py: Kendall τ over the 3 arms between the weight-level order by D_pf_0.25
    (weighted; edge_pipeline/outputs/phase7/ab.json, `5800a9114d50d992eaabac694d4309b7bebb2485217da01fa20e529e3c405f23`;
    merged and contour; the 42 and the 38) and the Split order (train and val). At the stage-1 λ_m and per λ_m.
  - The q comparison: per λ_m, Split at q 0.95 vs q 0.5 at the stage-1 arm, with paired CIs (train and val).
  - The visual set (the 7 recorded stems): a, L and R maps per arm at the stage-1 λ_m, and for the pick.
  - Convergence: the share of runs meeting the gap tolerance, iterations (median, p90), the agreement results and the
    seconds per run.
- **Region-error attribution** (all 80; at the pick and per arm at the stage-1 λ_m; k / n with image-bootstrap CIs):
  - **End regions.** Each pair end's region is the majority S2 label over its (2r + 1)² patch
    (edge_pipeline/edge_pipeline/region_eval.end_label; r = the annotated half-size). The region maps are identical
    across the arms, by meta.region.content_hash. A pair is **split** if its two end regions differ. This differs from
    Phase 7c D3, which used the centre pixel.
  - **Causes for a split i pair with end regions A ≠ B.** From the bundle's region/merge_log and region/rag: each
    region's log id is its smallest S1 unit id. Take the last merge_log row for the pair (min, max) of the two ids.
    - **(a) a material false positive on the i edge:** the outcome is cannot-link, and a unit boundary between A and
      B crossed by the pair's straight segment (sampled at 0.5 px, nearest pixel) is a rag row with keep_split = 1.
    - **(b) a cannot-link from a nearby, distinct material edge:** the outcome is cannot-link, but no A|B boundary
      crossed by the segment carries keep_split = 1. The cannot-link comes from elsewhere on the A|B border.
    - **(c) the appearance veto:** the outcome is appearance_veto.
    - **(d) no merge path:** no merge_log row for the pair, so A and B are not adjacent in the final map.
  - **Reported:** ER_i on split vs unsplit i pairs and on split pairs by cause (each cause's share of split pairs).
    ER_m on m pairs with both ends in one region vs in different regions, and on the one-region (merged) m pairs by
    m class (lightness-like vs chromatic; the Phase 7 m_classes_metal cache).
- **Representability decomposition** (eligible i pairs; train+val; reported for all, for the 42 and the 38 (set ≠
  draw54 / = draw54), and for glossy and non-glossy):
  - Δ = PB_I − PA_I (the grader's patch medians).
  - n = normalise(n_A/‖n_A‖ + n_B/‖n_B‖), with n_A and n_B the patch medians of the bundle isd over the grader's patch
    pixels (as in Phase 7c D2).
  - r₁ = Δ − (Δ·n)n. g = (1, 1, 1)/√3, g′ = normalise(g − (g·n)n), r₂ = r₁ − (Δ·g′)g′.
  - The grader's norm ‖·‖ (the RMS over channels) and plain τ = 0.10 (also reported at each pair's widened tolerance).
  - Floors: the share with ‖r₁‖ > τ (a·n), with ‖r₂‖ > τ (a·n + grey), and 0 (a free 3-channel L), with CIs.
  - For the a·n-unfixable pairs (‖r₁‖ > τ): the grey part ‖(Δ·g′)g′‖ and the chroma part ‖r₂‖ (median, p90), and the
    share of them fixable by grey (‖r₂‖ ≤ τ).
- **Smoke test** (branch A only): tools/unet_smoke.py at the pick (--arm, --lam, --q; flips only; 200 steps) and
  tools/grade_smoke.py, as in Phase 7b Part E. Per Phase 7c ruling 2 the U-Net uses the amended loss, in its
  stop-gradient form: S + λ_m M_7b + δ Q + η mean(a²), with δ 1e-4 and η 1e-6. The min over c is the Phase 7b anchor.

## Addendum to Phase 7d (registered after the run, before any results were viewed by the owner; diagnostic only, no adoption)

Registered 2026-11-28 while stage 1 was running (779 / 1440 runs done). Nothing from the sweep had been graded yet. The
running sweep is not stopped, restarted or modified. Everything below is computed after the sweep finishes, from the
existing per-pair outputs (outputs/phase7d/grades/<config>.json), with no new solver runs, and before the Phase 7d
report is written.

- **Region status of a pair:** each end's S2 region is the majority label over its patch, the same rule as the Phase 7d
  attribution (region_eval.end_label). The S2 map is identical across the arms.
  - An i pair is **unsplit** if its ends share a region. An m pair is **unmerged** if its ends lie in different regions.
  - Eligibility is as in the headline (eligible at τ 0.10).
- **R1, region-correct Split**, per config, train and val:
  - ER_i over the eligible unsplit i pairs, ER_m over the eligible unmerged m pairs, and Split = (ER_i + ER_m)/2;
  - 95% image-bootstrap CIs (2000, rng 0), computed as the headline Split (ratio of per-image sums);
  - the trivial, classic Retinex and colour Retinex rows on the same subset, with CIs.
  - The per-pair outputs for the reference rows are regenerated by re-grading the same reference predictions
    (tools/grade_refs.py definitions; colour Retinex at its recorded selection in training/outputs/phase7/refs.json).
    refs.json stores headline rows only. This is evaluation, not a solver run, and the re-graded headlines must equal
    refs.json.
- **R2, excess failure per region error**, per config, train and val:
  - ER_i(split) − ER_i(unsplit), and ER_m(merged) − ER_m(unmerged) (merged = both ends in one region);
  - the k / n of each side;
  - the 95% CI of each difference by paired image bootstrap (the same resampled images for both sides; 2000, rng 0).
- **R3, provisional λ_m:** for each arm, the λ_m with the lowest train R1 Split at q 0.95. For the stage-1 arm, also at
  q 0.5. Ties go to the smaller λ_m.
  - **Reported only; not a selection.** It changes neither the registered pick, the gates nor the branch.
- **The report states** that the registered pick is conditional on regions v1, and is not a training configuration.

## Amendment to Phase 7d (registered before stage 2 starts and before any results were viewed by the owner)

Registered 2026-11-28 while stage 1 was still running (≈ 1,233 / 1,440 runs). No q 0.5 run exists, and nothing from
the sweep had been graded. Nothing running is stopped or restarted.

- **Stage 2 (q 0.5) becomes conditional.** After stage 1 is graded and the stage-1 arm is chosen (as registered), at the
  stage-1 arm and q 0.95:
  - λ_split = the λ_m with the lowest train Split;
  - λ_R1 = the λ_m with the lowest region-correct train Split (R1, Phase 7d addendum).
  - Both use the registered tie rule (the smaller λ_m).
  - R1 for the 6 stage-1-arm configs is computed at this point from their per-pair outputs, solely for this condition.
    The full addendum is still computed after the sweep, before the report.
- **Run stage 2** only if λ_split = 10 or λ_R1 = 10.
- **Otherwise skip stage 2.**
  - The report states "q deferred to the post-fix sweep".
  - The final pick is made over the 18 stage-1 configs, with the same tie rule (the smaller λ_m, then the arm order) and
    the same val confirmation (the best val config is also taken over the 18).
  - The beats-trivial gate, the branch rule, the agreement checks (stop if more than 2 of the configs run fail), the
    secondaries, attribution and addendum apply to the 18.
  - The q comparison is not reported.
  - Addendum R3's q 0.5 row is not reported.
- The decision and both λ values are recorded in outputs/phase7d/stage2_decision.json and in the report.

## Phase 7e: why correctly separated material pairs fail (registered 2026-11-28, before any Phase 7e run)

Resources: at most 4 CPU threads (taskset to 4 cores, and every thread-pool variable set to 4); the GPU. The prep-8e
worktree is not touched. No test image is used.

- **Part A, the code:**
  - The prep-8b training commits d3954df and b06f7d3 are cherry-picked: param.py, pd_param.py, the U-Net head's cout,
    test_param.py and run_cpu.sh.
  - The illumination models: a·n (log L = a·n) and a·n + grey (log L = a·n + b·g, g = (1, 1, 1)/√3).
  - The η term is η·mean(a² + b²) (the coefficient form).
  - Everything else is the Phase 7d amended loss: δ 1e-4, η 1e-6, q 0.95.
  - **The GPU path.** pd_param.py is uncompiled. Phase 7e runs the Phase 7d padded, compiled float32 step:
    - for a·n, the Phase 7d step itself (pd_solver);
    - for a·n + grey, the same iteration generalised to two coefficients per pixel (basis [n, g]), with the step
      sizes, gap certificate and checks of pd_param.ParamProblem.
    - Test: on small CPU-sized cases the generalised step equals pd_param's iterates (float64), and for a·n it equals
      pd_solver's.
  - **The a·n reproduction check** on one image: acharya_mrudula_048, illum_only_regions_v1, q 0.95, λ_m 0.3, s 0.25,
    against its Phase 7d stage-1 record.
    - Pass: the same iteration count and convergence flag, final loss within 1e-6 relative, and identical per-pair
      pass/fail.
    - max |Δa| is reported. Run-to-run float atomics can move unconverged region offsets.
- **Part B, the exact per-region offset solve:**
  - Variables: one offset per S2 region per illumination coefficient: t_r for a (a·n), or (t_r, u_r) for (a, b)
    (a·n + grey), added over all of region r's pixels. The region levels c_r (3 per region) are re-optimised jointly:
    the material term's c is a nuisance minimised inside the loss, as in its stop-gradient form.
  - Everything else is held fixed: the per-pixel coefficients and the dual variables.
  - **The objective:** the full amended loss (N·P units) as a function of (t, c). That is the Charbonnier S on all
    links, δ Q, the λ_m pinball M at the pixel level, and the η term.
  - **The solver, majorise–minimise (iteratively reweighted least squares):**
    - At the current point, each Charbonnier term is majorised by |d|²/(2 sqrt(|d̂|² + ε²)).
    - Each pinball term ρ_q(u) = ½|u| + (q − ½)u is majorised by u²/(4 max(|û|, 1e-9)) + (q − ½)u.
    - Q and η are exact quadratics.
    - Each step minimises the quadratic surrogate exactly: dense normal equations over R·(k + 3) variables, Cholesky,
      float64.
  - **Tolerance (registered):** stop when the true objective's relative decrease over one step is ≤ 1e-10, or at 300
    steps. The achieved decrease and the step count are reported.
  - After the solve: x += the offsets; c̃ is set from the solved c; the duals are kept.
  - **Block alternation:** after every 2,000 primal–dual iterations (2,000, 4,000, …), one offset solve, then the
    iteration continues. The gap check runs every 1,000 iterations as before; stop at the gap tolerance (1e-3) or the cap.
  - **Unit test** (GPU), on the Phase 7c oracle scene at λ_m 10 and 0.3 (q 0.95): the plain solver and the alternating
    solver, each with a cap of 40,000.
    - Same optimum: the final losses agree within 1e-4 relative.
    - Both recover the truth by the Phase 7c oracle rule (outside the penumbra, after removing the median offset:
      median |a − a_true| < 0.02 and p99 < 0.1).
- **Part C, runs:**
  - Images: the 3 gate images (acharya_mrudula_048, 072, 073), plus 3 train stems drawn by
    numpy.random.default_rng(7).choice over the other train stems (split100 order), sorted. The stems are recorded in
    the run records.
  - illum_only_regions_v1, q 0.95, s 0.25; λ_m ∈ {0.3, 3, 10}; models a·n and a·n + grey.
  - Variants:
    - (i) plain, cap 40,000;
    - (ii) block alternation, cap 40,000;
    - (iii) plain, cap 200,000, λ_m 10 only.
  - Per run: the gap tolerance met (yes/no), the final loss (P/N), iterations, seconds, and the offset-solve record
    for (ii).
- **Part D, grading** (Grader("train", images = the 6); log R = ℓI − log L):
  - Per run: Split, ER_i, ER_m, and the region-correct versions (unsplit i pairs, unmerged m pairs; end regions as in
    the Phase 7d addendum), with image-bootstrap CIs. Also the trivial row on the same 6 images.
  - **The failure set:** eligible m pairs whose ends lie in different S2 regions and that fail.
  - **The edge point.** Along the straight segment from end A to end B (sampled at 0.5 px, nearest pixel), the first
    change of S2 label leaving A's region. The edge point is the midpoint of the two samples, and the direction is the
    segment's unit vector e.
  - **The profile:**
    - For d ∈ {1, 3, 10} px, Δ(d) = log L at (edge + d e) − log L at (edge − d e). Nearest pixel, clipped to the image.
    - D(d) = ‖Δ(d)‖ (the grader's channel norm); E = the pair's ‖ΔℓL‖ (patch medians).
  - **The classification** (registered before grading; first matching rule):
    1. **texture-like:** max(D(1), D(3), D(10)) < 0.5·E, or the cosine between Δ(1) and Δ(10) < 0.5. The patch-level
       difference is not carried by a consistent edge profile.
    2. **step at the boundary:** D(1) ≥ 0.6·max(D(3), D(10)).
    3. **smooth ramp:** otherwise.
  - **The boundary's w:** min(w_p, w_q) of the two pixels at the edge point's two samples. Relaxed if < 0.5.
  - **Band overlap:** whether any pixel of either end's (2r + 1)² patch is in region/mask/band, the 2 px band around
    S2 boundaries.
  - **Region internal spread:** for each of the two regions, 1.4826·MAD of (ℓI · n) over its core pixels (the
    region's eligible pixels). The pair's spread is the larger of the two.
- **Mechanism shares** (per model and λ_m; failures counted under variant (i) unless stated):
  1. **Unconverged region levels:** the share of (i) failures that pass under (ii), or under (iii) at λ_m 10, and that
     were classed step under (i).
  2. **Variation pushed into L:** the share classed ramp or texture-like, and its trend with λ_m. The failure rate by
     region-spread tercile (the terciles of the pair spread over all correctly separated m pairs).
  3. **Relaxed material edges:** the share of failures at w < 0.5, against the share of all correctly separated m pairs
     at w < 0.5. Concentration = the ratio.
  4. **Band overlap:** the share of failures with band overlap, against the same base rate.
  - The classes are not exclusive. A cross-tabulation is reported.
- **Registered reading:**
  - Mechanism 1 is recorded as the main cause if, for some illumination model and some λ_m ∈ {3, 10}, the failure
    rate of correctly separated m pairs under (ii) is < 0.30, while ER_i (all eligible i pairs on the 6 images) under
    (ii) is ≤ its variant-(i) value at the same setting.
  - Otherwise the mechanism shares are reported, and no conclusion is drawn automatically.

## Addendum to Phase 7e (registered before any Phase 7e results are viewed)

Registered 2026-11-28, before any Part C run. Only the label-free oracle-scene solver check had run.

- **Snapshots.** For the 200,000-iteration runs (variant iii) and the block-alternation runs (variant ii), the solution
  is saved at iterations 10k, 20k, 40k, 80k, 120k, 160k and 200k, as far as the run's cap reaches (alternation:
  10k, 20k, 40k). When an image's run stops earlier (gap tolerance met), its final solution is saved at the stop, and
  it stands for every later snapshot iteration.
  - The coefficients and c are saved, the solution after any offset solve at that iteration included.
- **Graded at each snapshot:** Split, ER_i and ER_m, overall and region-correct (as in Part D), pooled over the 6
  images.
- **Reported per run** (model, λ_m, variant):
  - the trajectory of Split and of the material-pair error rates (overall ER_m, and on correctly separated m pairs);
  - the settling iteration: the smallest snapshot iteration k such that |Split(j) − Split(k)| < 0.005 for every later
    snapshot j. Equivalently, the iteration after which Split changes by less than 0.005. It is "none" if the final
    snapshot is the only one qualifying.

## Phase 7e, Part B unit-test revision (registered after the label-free oracle check, before any Part C run)

- **The registered test fails.** On the oracle scene with a 40,000-iteration cap, the final losses of the plain and
  alternating solvers differ by 1.0e-3 relative (λ_m 0.3), against the 1e-4 threshold. At λ_m 10 they differ by 10%.
  - Neither run meets the gap tolerance, so the test compared two unconverged points.
  - Both runs recover the truth by the oracle rule.
  - The test was mis-specified: at δ 1e-4 the oracle scene needs far more than 40,000 iterations.
- **Diagnostic, run to the tolerance with a 1,000,000 cap** (label-free; final loss in N·P units, with the certified
  gap G):
  - λ_m 0.3: plain met the tolerance at 166,000 iterations (5.34743, G 0.0053); alternation at 48,000 (5.34702,
    G 0.0051). They agree to 7.6e-5 relative.
  - λ_m 10: neither meets the tolerance within 1,000,000 iterations. Plain ends at 5.5223 (G 0.062), alternation at
    5.6119 (G 0.151). The certified intervals [NP − G, NP] overlap, but alternation ends higher.
  - The offset solves meet their tolerance: the last relative decrease is ≤ 1.8e-7. They hit the 300-step cap in some
    solves.
- **The revised test:**
  - At λ_m 0.3: both solvers run to the gap tolerance (cap 1,000,000); both must meet it; the final losses agree
    within 1e-4 relative; and both recover the truth.
  - At λ_m 10: the same optimum cannot be certified within 1,000,000 iterations. The test checks consistency
    instead: at a 200,000 cap, both certified intervals overlap and both recover the truth.
  - This is a weaker check, flagged in the report.
- Part C runs as registered.

## Phase 7f: the three-layer material loss (registered 2026-11-29, before any Phase 7f run)

Resources: at most 4 CPU threads; the GPU. The prep worktree is read only for the Phase 8f B bundles (owner-approved,
read-only) and the Part D b-edge bundles. Never the test split.

- **Model and loss** (training/training/pd_mat.py; original units; log L = a·n + b·g, log R = ℓI − log L):
  - P = S + λ_c·C + λ_a·A + δ·Q + η·E.
  - S is the unchanged smoothness (bundle w, min-of-pair links, Charbonnier ε 1e-3, normalised by Σw).
  - **Kept, flagged:** δ Q + η E with δ 1e-4 and η 1e-6, the Phase 7c strict-convexity terms. Without them, at
    λ_a = 0 the overall level of log L has no unique value.
- **Layer 1, C, reflectance continuity:**
  - **Contours:** the step contours are the bundle's step-source graph nodes (graph/src_step), thinned and split into
    ordered branches by illumination_edge/contours.branches.
  - **Sample points:** every 4th point along each branch (indices 0, 4, 8, …), kept where w < 1 at the point.
  - **Normal:** ν = (cos θ, sin θ) in (col, row), with θ the cached orientation mat.fine_theta at the sample pixel.
    That is the material detector's edge-normal field (8 directions), the only cached orientation; no step-edge
    orientation is cached.
    - The sign of ν does not matter (the penalty is symmetric).
    - Reported: the angle between ν and the normal of the branch's local direction (points ±2 along the branch), median
      and p90.
  - **Patches:** the 5×5 patch centred at round(p ± 4ν); all its pixels inside the image, unmasked; the mean of log R
    per channel. d_s = m⁺ − m⁻, and the penalty is ρ_ε(‖d_s‖) (joint Charbonnier).
  - **Weight:** ω_s = r_s·(1 − m_s).
    - r_s = clip((1 − w(p)) / 0.95, 0, 1), since w ≥ 0.05.
    - m_s = the max of the rasterised graph/p_mat over pixels within Euclidean distance ≤ 2 of p.
  - C = Σ ω_s ρ_ε(‖d_s‖) / Σ ω_s. Samples with ω_s = 0 are dropped.
- **Layer 2, A, the dead-zone anchor:**
  - **Blocks:** 8×8 image tiles ∩ S2 region ∩ core pixels (the eligible mask: not band, sky, saturated or small); kept
    if ≥ 16 pixels. ū_k = the block mean of log R per channel.
  - u = ū_k − c_r(k), and ρ_dz(u) = q·max(u − ε_dz, 0) + (1 − q)·max(−u − ε_dz, 0), with q 0.95.
  - A = Σ_k Σ_ch ρ_dz / (number of blocks).
  - c: one variable per region (with ≥ 1 block) and channel, solved jointly; no stop-gradient.
  - Warm start: c = the per-region, per-channel inverted-CDF 0.95-quantile of the blocks' ℓI means.
- **Solver** (pd_mat.solve): Condat–Vũ on (H·W)·P.
  - The dual of each new term is handled through its conjugate:
    - layer 1 is the Charbonnier prox shifted by the ℓI difference;
    - layer 2 is a soft threshold by σ·ε_dz, then a clip to [−βq, β(1 − q)].
  - Step setting s = 0.25; ‖K‖² is bounded by b²(8 + the Schur bound of layer 1) + b²/16 + 1.
  - The tight gap certificate (Fenchel–Young of every term; the anchor duals repaired so each region's sum vanishes; η's
    strong convexity), tolerance 1e-3, cap 30,000. Iterations run in float32 through a padded, compiled step; the gap
    is float64.
  - Snapshots at 10k, 20k and 30k (or the stop) are graded; the settling iteration is defined as in Phase 7e.
- **Unit tests:**
  - **Synthetic scene:**
    - 256×256 with 8 Voronoi regions (rng 0).
    - In each region: a constant albedo, plus a gradual albedo ramp (0.4 log units across the region, random
      direction), plus texture (two sinusoids of amplitude 0.1 and white noise σ 0.03, per channel).
    - Two cast shadows (a = −1.0, a 3 px penumbra); n constant, the per-image ISD of acharya_mrudula_048.
    - w = 0.05 within 2 px of the shadow boundary, 1 elsewhere.
    - Samples every 4 px on the shadow boundary, with the true normal and m = 0.
    - λ_c 3, λ_a 0.
    - Pass: (a) the shadow is removed: the median ‖m⁺ − m⁻‖ of the recovered log R over the samples is < 0.1 × that
      of log I; and (b) texture is kept: outside 6 px of the shadow boundary, the Pearson correlation between
      recovered and true log R (the channel mean, demeaned per region) is ≥ 0.9.
  - **Dead zone:**
    - ρ_dz = 0 and its subgradient contains 0 on [−ε, ε];
    - the anchor prox equals a brute-force minimisation;
    - with layer 2 alone and every block mean within ε of its warm anchor, the solution keeps log L = 0.
  - **Convexity:** midpoint convexity of P on 20 random (x, c) pairs, and the padded compiled step equals the eager
    step.
- **Stage 1** (the 6 Phase 7e images):
  - Configs: relax rule ∈ {illum_only_regions_v1; Phase 8f B illum_only_regions_v1_scorerelax_fpr0.05 and _fpr0.1 (prep
    worktree, read-only)} × λ_c ∈ {1, 3, 10} × (λ_a, ε) ∈ {(0, –), (0.1, 0.3), (0.1, 0.5), (1, 0.3), (1, 0.5)}. That
    is 45 configs.
  - The relax rule supplies w and p_mat (and so the sample weights). Regions, masks and n come from the same bundle
    (regions v1 in all three).
  - **Selection:** the lowest Split pooled over the 6 images, at the final solution. Ties go to the smaller λ_c, then the
    smaller λ_a, then the smaller ε, then the relax-rule order above. The top 3 go to stage 2.
- **Stage 2:** the 3 configs on all 80 (60 train, 20 val).
  - Train and val graded separately: Split, ER_i, ER_m, Leak, Long-range with the grader's CIs.
  - **Beats-trivial gate**, per config: the train Split CI upper bound < 0.50, and the paired val difference
    (config − trivial; image bootstrap 2000, rng 0, the same eligible pairs) has its 95% CI entirely < 0.
- **Part D:** if `READY` exists in ../codebase-prep-8a/edge_pipeline/outputs/phase8g/bundles/illum_only_b_v1/ when
  stage 2 finishes, the stage-1 best config runs on those bundles (6 images, then 80) and is graded as stage 2. Else it
  is skipped and reported.
- **Report, per configuration:**
  - Split, ER_i, ER_m, and the continuous errors (median / mean E on i and m pairs).
  - Against the trivial row, and against the old material term at λ_m 3 and 10. On the 6 images that is Phase 7e
    a·n + grey, variant (i). On the 80 it is Phase 7d stage-1 illum_only, a·n (a different model, noted).
  - **Edge label vs outcome:** for eligible i and m pairs, relaxed = min w over the pair's segment (0.5 px sampling) <
    0.5. The 2×2 table of relaxed × pass/fail, and the phi coefficient.
  - **Strata:**
    - glossy vs non-glossy images (Split, ER_i, ER_m);
    - metal/glass pairs (the Phase 7 cache), ER by kind;
    - **no step response:** i and m pairs with no step-source graph node within 3 px (Euclidean) of any point of their
      segment, with their ER;
    - **coinciding (boundary) b pairs:** the grader's both-step rate over b pairs that are neither invalid nor low-SNR.
  - **Failure shapes:** for failing m pairs, the 1/3/10 px log L profile and the Phase 7e rule (texture-like / step /
    ramp).
    - The edge point is the first S2 label change along the segment if any; otherwise the segment point of minimum w.
  - **Convergence:** the gap tolerance met, iterations, the 10k/20k/30k trajectory with its settling iteration, and
    seconds.

## Phase 7f revision: the layer-1 normal (owner decision, 2026-11-29, before any Phase 7f run)

- **The finding** (label-free; illum_only bundles of 4 stage-1 images): the cached orientation (the material detector's
  mat.fine_theta) is not the step-contour normal. It is off by more than 45° at 32–53% of the sample points (median
  22–45°, p90 80–85°), against the normal fitted to the traced step contour.
- **Owner decision:** use the fitted contour normal.
  - At each sample point, ν is the unit normal to the principal direction (SVD) of the ordered branch points within ±4
    indices of the sample, clipped to the branch.
  - If fewer than 3 points are available, the cached orientation is used as before.
- **Reported:** the count of samples using the fallback, and the angle between the cached and fitted normals (median,
  p90, share > 45°).
- Everything else in "Phase 7f" stands.

## Phase 7g: testing the revised loss (registered 2026-11-29, before any Phase 7g run; includes the owner's addendum)

Resources: at most 4 CPU threads; the GPU. The prep worktree is read only for the Phase 8f B fpr0.1 bundles
(owner-approved, read-only).

- **Part A, the bundle variants** (edge_pipeline/edge_pipeline/adaptive_band.py, a new module that calls
  policy.suppressed, evidence_ramp, kernel, transfer and dist_to; tool edge_pipeline/tools/phase7g_bundles.py):
  - **Relaxed nodes:** as policy.evaluate: a = evidence_ramp(p_illum, with the suppressed nodes set to 0), binary here.
  - **σ\* per relaxed step contour** (graph step_contour_id): the median of the exported step.scale (per-pixel peak
    scale ∈ {2, 4, 8, 16}; export_fields) over the contour's relaxed node pixels with scale > 0. It is 2 if none.
  - **The band:** ρ = clip(1.5·σ\*, 2, 16) (σ\* 2 → 3, 4 → 6, 8 → 12, 16 → 16) and cut-off ρ + 2.
    - The kernel is policy.kernel with r0 = ρ and sigma = 2/3 (so r0 + 3·sigma = ρ + 2).
    - R_i(x) = the max over the four ρ classes of kernel(distance to that class's relaxed nodes).
    - Then w_illum_term = transfer(R_i) and w = clip(w_illum_term, 0.05, 1): illum_only has no geometry term.
  - **Flagged:** the formula gives ρ = 3, cut-off 5, for the sharpest edges, slightly wider than the current band
    (2, cut-off 5); it is followed as written.
  - **The variants** (bundle written with edge_pipeline.bundle.Bundle; only w and w_illum_term change, and the
    provenance records the base bundle's content hash and the band parameters):
    - V-a, illum_only_regions_v1_adaptive: base = outputs/bundles/illum_only_regions_v1;
    - V-b, illum_only_regions_v1_scorerelax_fpr0.1_adaptive: base = the Phase 8f B fpr0.1 bundles (prep, read-only);
    - outputs: edge_pipeline/outputs/phase7g/bundles/<name>/.
  - **Gate,** per image (all 80, both variants; all must pass):
    - the bundle reads back through bundle_reader with the env.lock hash;
    - every array except w and w_illum_term is byte-identical to the base;
    - with every ρ = 2 and sigma = 1, the recomputed w_illum_term equals the base exactly (validates the recompute);
    - w ≤ base w everywhere;
    - a second computation is byte-identical.
- **Part B, the revised loss** (training/training/pd_mat.py layer 1, generalised to arbitrary pixel sets per side):
  - P = S + 3·C + δQ + ηE, with δ 1e-4 and η 1e-6 kept as in Phase 7f; λ_a = 0, so no anchor.
  - Model a·n + grey; s 0.25; tolerance 1e-3; cap 30,000; snapshots at 10k, 20k and 30k.
  - **Samples:**
    - every 4th point along the ordered branches of the step-source nodes (Phase 7f), kept where w < 1;
    - and only on step contours (graph step_contour_id) with step_contour_len ≥ 16;
    - normal: the fitted contour normal (Phase 7f revision).
  - **Strips** (per sample, per side ±):
    - Pixels at (normal offset s, tangential offset u), s ∈ {s0, …, s0 + D − 1} and u ∈ {−3.5, …, 3.5}
      (8 columns), rounded to pixels and deduplicated.
    - s0 = the band cut-off at the sample point (ρ + 2 of that contour's class; 5 in the reference bundle) + 1.
    - **Evidence masks:** "material evidence" = m(x) ≥ 0.5, where m is the max rasterised p_mat within 2 px; "other
      relaxed bands" = w < 1.
    - **Excluded and truncated:** sky, saturated, material evidence and other relaxed bands are excluded. Each column
      is truncated at its first material-evidence pixel; that pixel and everything beyond it are dropped.
    - **Region clip** (the main variant): the strip keeps only pixels in the region (S2) of its start (the majority
      label of its first row, s = s0).
    - **Fallback:** if the two strips' start regions differ, or either strip has < 8 pixels, the sample uses the Phase
      7f ±4 px 5×5 patches.
    - **Truncation only** (addendum): no region clip and no fallback. A sample with a strip of < 8 pixels is dropped.
  - **Weight:** ω = r·(1 − m)·k.
    - r = clip((1 − w(p))/0.95, 0, 1); m = the max p_mat within 2 px at p.
    - k = min(n⁺, n⁻)/(8·D) for strips; min(n⁺, n⁻)/25 for the patch fallback.
    - C = Σ ω ρ_ε(‖mean⁺ log R − mean⁻ log R‖) / Σ ω.
- **Part C, the synthetic test** (tests/test_phase7g_synthetic.py; must pass before any real image):
  - **The scene** (320×320, rng 0):
    - 6 Voronoi regions, each textured: two sinusoids of amplitude 0.1 per channel, plus noise σ 0.03.
    - One region has a gradual albedo ramp: 0.5 log units across it, horizontal.
    - Two cast shadows, depth a = −1.0, crossing region boundaries. Their penumbrae are Gaussian-blurred edges, σ 6
      and 10 px.
    - One lightness-only material edge: a straight line splitting one region, with log R +0.4 on one side in all
      channels, away from the shadows.
    - n constant (as Phase 7f).
  - **Inputs:**
    - regions = the true partition, with the lightness edge as a region boundary;
    - relaxation: the adaptive band on the shadow boundaries with σ\* = the penumbra σ rounded up to a multiple of
      2 (8 and 16 → ρ 12 and 16);
    - p_mat = 1 on the lightness edge and on region boundaries; the lightness edge is not relaxed;
    - D = 32, λ_c 3, cap 30,000.
  - **Pass criteria:**
    1. **Shadow plateaus:** for each shadow, | median log L over its umbra (> 3σ inside) − median log L over a ring 3σ–3σ + 10
       px outside, minus the true step (a·n) | ≤ 0.05 in the channel norm.
    2. **Texture:** the high-pass (image minus a Gaussian blur, σ 3 px) energy of log L, over pixels > 3σ + 2 px from
       any shadow boundary and > 4 px from region boundaries, is < 10% of that of log I.
    3. **The ramp stays in reflectance:** over the ramp region away from the shadows, the least-squares slope of the
       recovered log R along the ramp is ≥ 0.9 × the true slope.
    4. **The lightness edge stays in reflectance:** the step of the recovered log R across it (5×5 means at ±6 px,
       median over the edge) is ≥ 0.9 × 0.4.
  - The wrongly relaxed case (the lightness edge relaxed with ρ 3 and sampled) is run and reported, with no pass
    criteria.
  - If the correct case fails any criterion: stop and report.
- **Part D** (the 6 Phase 7e images):
  - Configs:
    - {reference, V-a, V-b} × D ∈ {16, 32}, region-clipped with the fallback (36 runs);
    - plus truncation only for {V-a, V-b} at D 32 (12 runs).
  - Graded like Phase 7f.
  - Comparisons: trivial; the Phase 7f stage-1 best (fpr0.1, λ_c 3, continuity alone); the old term at λ_m 3 and 10
    (Phase 7e a·n + grey).
  - **Shadow pairs (eligible i):**
    - E at the pair ends (median, mean; trivial vs now).
    - Each failure goes in exactly one class:
      - **fallback:** the pair's ends are in different S2 regions;
      - **unrelaxed:** otherwise, if min w along the segment ≥ 0.5;
      - **residual:** otherwise.
    - (Addendum) the share of eligible shadow pairs whose nearest sample within 3 px of their segment used the patch
      fallback, and the share with no sample within 3 px.
  - **Material pairs:** the relaxed (min w on the segment < 0.5) × pass/fail table with phi, and the failure shapes
    (Phase 7e rule).
  - **Strata:** glossy / non-glossy; metal/glass by kind; no-step pairs (no step node within 3 px of the segment).
  - **Positive-signal rule:** if the best configuration has a pooled 6-image Split < 0.50, that configuration alone runs
    on all 80 (train and val separately, CIs, the paired val difference from trivial). Otherwise stop after Part D.
    The best configuration is the lowest Split; ties go to V-a over V-b over reference, then smaller D, then clipped
    over truncation-only.

## PINNED DEFINITION: SCALE-ADAPTIVE RELAXATION BAND (owner, 2026-11-29; supersedes Phase 7g Part A's band; verbatim)

PINNED DEFINITION: SCALE-ADAPTIVE RELAXATION BAND
(supersedes the description in Phase 7g Part A. Register it verbatim in
METRICS.md. Both the GPU and CPU sessions use exactly this.)

1. Scales σ ∈ {2, 4, 8, 16} px:
   - s(2), s(4) and s(8) per node come from export_fields;
   - s(16) is the step detector's own σ = 16 two-sided response, recomputed
     in float32 with its functions if the cached copy is float16.
2. Per node: σ*_node = the smallest σ at which |s(σ)| ≥ 0.9 × the maximum
   of |s(σ)| over the four scales. (This handles responses that plateau.)
   If a scale is unavailable, e.g. near the image border, use the scales
   that are available.
3. Per contour: σ* = the median of σ*_node over the contour's relaxed nodes.
   Ties go to the smaller σ.
4. The band per contour: full-relax radius r = σ* px (so 2, 4, 8 or 16), and
   cut-off r + 2 px. Sharp edges (σ* = 2) therefore get exactly the narrow
   2/4 px band from Phase 8i.
5. Relaxation at a pixel x = the maximum over relaxed nodes c of k_c(d),
   where d is the distance from x to c and k_c uses c's contour band:
   - k = 1 for d ≤ r;
   - k = exp(−(d − r)² / 2) for r < d ≤ r + 2;
   - k = 0 beyond.
   Then apply the usual weight function T and the 0.05 floor. Use the
   general (dilation) path.
6. Gate: with every contour forced to σ* = 2, the result must equal Phase
   8i's narrower-band bundles bit for bit.

### Amendment to item 5 (owner, 2026-11-29)

- The fall-off uses σ = 2/3 at every scale, not only at σ* = 2:
  - k = exp(−(d − r)² / (2·(2/3)²)) for r < d ≤ r + 2;
  - k = 1 for d ≤ r; k = 0 beyond.
- This is policy.kernel(d, r0 = r, sigma = 2/3), whose support r0 + 3·sigma equals r + 2. It matches Phase 8i's
  illum_only_regions_v1_band2-4 (r0 2, sigma 2/3).
- The formula as first written (exp(−(d − r)²/2)) is superseded.

### Implementation and the owner's choices (2026-11-29)

- **s(16), the exact call** (no cached copy is used, so s(16) is recomputed in float32; owner choice). It uses
  illumination_edge/importance.py, the functions export_fields.step_fields used for abs_s2, abs_s4 and abs_s8:
  - img = the image's RGB TIFF exactly as export_fields loads it (edge_pipeline adapters.image_inputs → the image
    path; read with the same loader);
  - L = importance.lum(img), i.e. log(max(img as float64, 1)).mean(−1), cast to float32;
  - Ls = importance.smooth(L, 16.0), i.e. cv2.GaussianBlur(float32, ksize (0, 0), sigmaX 16, BORDER_REFLECT);
  - s16 = importance.pixel_s(Ls, rows, cols, 16.0), with rows and cols the graph node pixels. That is the |L_σ|
    difference at ±2σ along the L_σ gradient (np.gradient), by ndi.map_coordinates order 1, mode "nearest", as
    float32.
- **s(2), s(4), s(8):** export_fields step.abs_s2, step.abs_s4 and step.abs_s8 (float32) at the node pixels.
- **"Unavailable" (item 2):** scale σ is unavailable at a node if the node lies within 2σ px of the image border
  (Chebyshev), where pixel_s's samples at ±2σ would be clamped. If no scale is available, σ*_node = 2.
- **Item 2:** |s| ≥ 0.9·max is compared in float32. Item 3's median over an even count takes the lower middle value
  (ties to the smaller σ). A contour with no relaxed node is not banded.
- **Relaxed nodes:** a, exactly as policy.evaluate computes it (binary in these arms). The contour is the graph's
  contour_id["step"].
- **Item 5, the general path:** R_i = the max over r ∈ {2, 4, 8, 16} of
  policy.illum_relaxation_dilation(a restricted to that class's contours, r, 2/3). Then w_illum_term = policy.transfer,
  and w = clip(·, 0.05, 1) (illum_only has no geometry term).
- **Item 6 gate** (V-a only; V-b's base graph carries the score rule, so it has no Phase 8i counterpart): forced σ* = 2
  on the reference graph must equal the Phase 8i bundles bit for bit, in w and w_illum_term. Those bundles are
  ../codebase-prep-8a/edge_pipeline/outputs/phase8i/bundles/illum_only_regions_v1_band2-4, read-only (owner-approved).
- **The other gates stand:** read-back with the env.lock hash; every other array identical to the base; a second
  computation identical. The "w ≤ base w" check is dropped, since the pinned band can be narrower than the reference
  (cut-off 4 vs 5 at σ* = 2).
- **Strips and the synthetic test:** s0 = the contour's cut-off (r + 2) + 1; 5 + 1 in the reference bundle. In the
  synthetic scene the band is computed by the same rule from the scene's own image (img = exp(log I + 8); s(σ) by the
  calls above at the shadow-boundary nodes).
- **Rebuild:** V-a and V-b were first built with the superseded band (ρ = 1.5σ*). They are rebuilt with this definition
  before Part D, and the rebuild is recorded in DECISIONS.md.

## Addendum to Phase 7g: edge-extrapolated reflectance (owner-approved 2026-11-29; registered before running)

The synthetic failure is attributed to comparing strip means: a gradual albedo ramp makes far-apart means differ, and the
term forces that difference into lighting.

- **The change:** at each sample point, on each side, log R (per channel) is fitted by least squares as a linear
  function of signed distance from the edge, over that side's strip. The fit is evaluated at distance 0.
  - The strip is the same as before: band exclusion, material truncation, region clip (or truncation only), and the
    fallback rule.
  - The penalty is the Charbonnier (ε 1e-3) of the norm of the per-channel difference between the two extrapolated
    values. The weights ω and the ±4 px patch fallback (patch means) are unchanged.
- **Implementation (linear in log R, so the term stays convex):**
  - For strip pixels j with distance s_j = |(x_j − p)·ν|, the projection on the sample's normal, the extrapolated value
    is Σ_j c_j R_j, with c_j = 1/n − s̄ (s_j − s̄) / Σ_k (s_k − s̄)².
  - If the strip's depth extent (max s_j − min s_j) is < 8 px after truncation, its mean is used (c_j = 1/n, slope 0).
  - The solver's ‖K‖² bound uses the absolute weights in the Schur test, since c_j can be negative.
- **Part C rerun:** D ∈ {16, 32}, under the registered criteria (unchanged), for the correct-input case.
  - Reported, not gated: the wrongly relaxed lightness edge, and a curved albedo ramp. In the curved version the ramp
    region carries 0.5·((x − x_min)/width)² instead of the linear ramp; same criteria, "ramp kept" measured by the
    least-squares fit of log R on that quadratic profile, slope ratio.
- **Decision rule:** if the correct-input case passes at either depth, Part D runs as written, including the
  truncation-only variant, at the depth that passed (the deeper if both pass). Its 6 + 2 runs per depth become:
  reference, V-a and V-b clipped at that D, plus V-a and V-b truncation-only at that D. Otherwise stop and report.
- **Part D, an additional item:** the share of eligible material pairs whose crossing (the Part D edge point) lies
  inside a 16 px band. That is, within distance ≤ 18 px (r + 2) of a relaxed node of a contour with σ* = 16 (from the
  σ* sidecar; 0 for the reference band). It is reported per configuration, with those pairs' failure rate.

## Addendum 2 to Phase 7g: penumbra-fitted band (owner-approved 2026-11-29; registered before running)

1. **The penumbra width per contour** (edge_pipeline/edge_pipeline/penumbra.py):
   - **Samples:** every 8th point (indices 0, 8, 16, …) along the ordered branches (illumination_edge contours.branches)
     of each relaxed step contour's step nodes.
     - The normal is the fitted contour normal (±4 branch points, SVD), with the cached orientation as the fallback
       for < 3 points (as Phase 7f/7g).
   - **The profile:** the log-luminance L = importance.lum(img) (the s(16) loader and call), sampled at d = −40, −39, …,
     +40 px along the normal from the point, by ndi.map_coordinates order 1. Samples falling outside the image are
     dropped; a profile with < 41 valid samples is skipped.
   - **The fit:** for each σ_b ∈ {1, 2, …, 20}, least squares of L(d) on [1, d, Φ(d/σ_b)] (Φ the standard normal CDF).
     σ_b minimises the residual sum of squares, with ties going to the smaller σ_b.
   - **The contour's σ_b:** the median over its fitted samples (the lower middle on ties); σ_b = 1 if it has none.
   - The value is saved in the sidecar (outputs/phase7g/sigma/<variant>/<stem>.json, keys sigma_b and r).
2. **The band** (replaces the scale ladder):
   - **Radius:** r = min(max(2, 3·σ_b − 2), 30), with cut-off r + 2. So σ_b = 1 → r = 2 (the Phase 8i narrow band),
     2 → 4, …, 10 → 28, and ≥ 11 → 30.
   - **Fall-off:** σ 2/3, as before: policy.kernel(d, r, 2/3), support r + 2.
   - **Max over nodes:** R_i = max over r classes of a·k(d).
     - Implemented with the distance transform per class: R_class = policy.kernel(policy.dist_to(class nodes), r, 2/3).
       Since k decreases in d, the max over a class's nodes equals k at the nearest node.
     - The dilation path is impractical at r up to 30.
     - Check: the per-class transform path equals policy.illum_relaxation_dilation bit for bit, on 3 images for the
       classes with r ≤ 8. It is reported.
   - **Then:** transfer, and the 0.05 floor.
   - **Strips** start just outside the cut-off (s0 = r + 3).
   - **The rebuild:** V-a and V-b are rebuilt with this band.
     - The gate that forcing every contour to r = 2 reproduces the Phase 8i narrow-band bundles bit for bit is kept
       (V-a).
     - The other gates stand: read-back with the env.lock hash, other arrays identical, base recompute equal,
       deterministic.
3. **Real penumbra widths** (tools/phase7g_penumbra_pairs.py; train + val; the 42 and the 38):
   - Every annotated shadow pair (labels v1.1, type i; outputs/phase4b/labels.json), with its weight w4.
   - The edge point is A + edge_pos·u (u the unit A→B direction), and the profile runs along u, by the same fit.
   - **Reported:** the σ_b distribution as counts and as w4-weighted shares (per σ_b and binned 1–2, 3–4, 5–7, 8–12,
     13–20), for all, the 42 and the 38; and the share of shadow weight with σ_b ≥ 8.
4. **Part C rerun** at D 32, with the band by the rule above from the synthetic image's own fit (the σ 6 and σ 10
   penumbrae). The extrapolated reflectance is kept, and the criteria are unchanged.
   - Also run: the curved ramp (needed for item 4's amendment) and the wrongly relaxed lightness edge (reported).
   - **Pass:** continue to Part D at D 32: reference, V-a, V-b clipped, and V-a, V-b truncation-only.
   - **Fail, but real shadow weight with σ_b ≥ 8 < 10%:** the owner amendment applies and is recorded. The gate becomes
     the σ 6 shadow (≤ 0.05), texture (< 10%), the lightness edge (≥ 0.9), and the straight and curved ramps
     (≥ 0.85). Continue to Part D if that passes.
   - **Otherwise:** stop and report.
5. **Part D, additionally:** the band-width (r) distribution of the relaxed contours on the 6 images, and the share of
   pixels with w < 1 against the reference bundle.

## Addendum 3 to Phase 7g: where strips stop (owner, 2026-11-29; registered before Part D)

- **The stop rule** (both the region-clipped and the truncation-only variants): each strip column stops at its first
  pixel that is any of:
  - material evidence (m ≥ 0.5);
  - sky or saturated;
  - inside the relaxation band of a step contour of ≥ 16 px.
  That pixel and everything beyond it are dropped.
- **Passed through:** the bands of shorter step contours (< 16 px) no longer stop or exclude pixels. The previous rule
  excluded every pixel with w < 1.
- **The long-contour band mask:** pixels within the cut-off (r + 2 from the contour's band; 5 for the reference band) of
  a relaxed node (p_illum ≥ 0.5, and no p_mat ≥ 0.5 node within 2 px) of a step contour with step_contour_len ≥ 16.
- **Unchanged:** the region clip (clipped variant), the < 8-pixel fallback or drop rule, the extrapolated reflectance and
  the weights.
- **Part D, additionally, per variant:**
  - the strip reach: the mean depth of the used strips (depth = the deepest kept normal offset − s0 + 1, averaged over
    both sides) and the share of strips reaching the full D;
  - the share of used samples on the patch fallback.
- **Note:** the Part C rerun under addendum 2, already running when this was registered, uses the previous strip rule.
  In the synthetic scene every relaxed band belongs to a long contour, so the change matters on real images.

## Addendum 4 to Phase 7g (owner-approved 2026-11-29; registered before running)

- **The synthetic gate is treated as passed** (owner override; reasons in DECISIONS.md). It is not based on any real image.
- **The cap-16 bundles:**
  - The same penumbra-fitted band with r = min(max(2, 3·σ_b − 2), 16) and cut-off r + 2.
  - Variants V-a16 (illum_only_regions_v1_adaptive_cap16, base the reference bundles) and V-b16
    (illum_only_regions_v1_scorerelax_fpr0.1_adaptive_cap16, base the Phase 8f fpr0.1 bundles, read-only).
  - Built by tools/phase7g_bundles.py with the same σ_b fit and the same gates: read-back; other arrays identical; base
    recompute; deterministic; and for V-a16, forced r = 2 equal to Phase 8i bit for bit.
  - The cap-30 bundles are the ones built under addendum 2.
- **Part D configurations** (D 32, addendum 3's stop rule, edge-extrapolated reflectance, λ_c 3, no anchor, a·n + grey,
  cap 30,000, snapshots 10k/20k/30k): band {cap 30, cap 16} × relax {V-a, V-b} × strips {region-clipped,
  truncation-only}. That is 8 configurations × the 6 Phase 7e images = 48 runs.
  - The best configuration is the lowest pooled 6-image Split. Ties go to cap 16 over cap 30, then V-a over V-b, then
    clipped over truncation-only.
- **Report, per configuration:**
  - every Part D item (Phase 7g and its addenda), against trivial, the Phase 7f stage-1 best and the old term at
    λ_m 3 and 10;
  - the relaxed-area share (w < 1) against the reference bundles;
  - the band-width (r) distribution over the relaxed contours of the 6 images;
  - the strip reach (mean depth, share reaching D) and the fallback share;
  - **the collateral:** eligible material pairs whose crossing lies within distance ≤ r + 2 of a relaxed node of a
    contour with r ≥ 16, counted and with their failure rate.
- **The positive-signal rule (unchanged):** if the best configuration's 6-image Split is < 0.50, it alone runs on all 80
  (train and val separately, CIs, the paired val difference from trivial). Otherwise stop and report.

## Phase 7h: why shadow pairs still fail, and how close we are (registered 2026-11-29, before computing; diagnostic only)

- **Inputs:** existing outputs only; no solver run.
  - The 8 Phase 7g Part D configurations (training/outputs/phase7g/runs).
  - The trivial row (log R = ℓI).
  - The old material term at λ_m 3 and 10: Phase 7e an_bg__lam3__i and an_bg__lam10__i.
  - All on the 6 Phase 7e images. log L is rebuilt from the saved coefficients and the bundle isd (the run's bundle; n is
    identical across these bundles).
- **Grading:** only through the grader (core.api.Grader("train", images = the 6)), with the default config, except that
  thresholds.tau_sweep is set to [0.10, 0.15, 0.20, 0.30]. The headline τ stays 0.10. Every pass, fail and eligibility
  is the grader's own judge at each τ.
- **1. Continuous scorecard, per configuration:**
  - The median and mean E over eligible pairs at τ 0.10 (the grader's rec E):
    - shadow pairs (i): E = ‖ΔℓR‖;
    - material pairs (m): E = ‖ΔℓL‖;
    - Leak in continuous form (s_random): E = ‖ΔℓR‖;
    - Long-range in continuous form (d_R): E = ‖ΔℓR‖.
  - At each τ ∈ {0.10, 0.15, 0.20, 0.30}:
    - the pass rate of eligible i and m pairs (the grader's J[τ] pass among J[τ] headline-eligible pairs);
    - the implied Split = (fail rate on i + fail rate on m)/2 at that τ.
- **2. The noise floor,** on the trivial row (on the 6 images, and on all 80 by Grader("train") and Grader("val")):
  - among the grader's s_random pairs eligible at each τ, the share with E = ‖ΔℓR‖ > τ (the plain magnitude);
  - alongside, the grader's own fail rate for those pairs (the widened tolerance and the profile test).
- **3. The shadow residual anatomy:** every eligible shadow pair that fails at τ 0.10, in the best region-clipped
  configuration (the lowest 6-image Split among the four clipped ones).
  - **The edge point:** A + edge_pos·u (labels v1.1 edge_pos; u the unit A→B direction). The "continuity patches" are
    the 5×5 patches at the edge ∓ 4u (A side, B side).
  - **Per channel,** ΔR_pair = PB_R − PA_R (the grader's patch medians) decomposes exactly as ΔR_pair = (b) + (c):
    - **(b) the step not transferred at the edge:** ΔR_edge = median R(B continuity patch) − median R(A continuity
      patch). Equivalently the image step minus the lighting step across the edge, at ±4 px.
    - **(c) the side differences:** (PB_R − medR(B continuity patch)) − (PA_R − medR(A continuity patch)). That is
      texture, gradients and label offsets between the continuity patch and the grader's patch on each side.
  - **(a) not representable:** the component of the pair's ΔℓI (the grader's dI) outside span{n̂, g}, with n̂ from the
    patch-median bundle isd at the two ends (as in Phase 7d). It is measured on ΔℓI, so it is not a term of (b) + (c);
    reported as its norm and the share of pairs where it alone exceeds the pair's tolE_wide.
  - **Shares of the failing residual:**
    - the energy shares Σ‖b‖² / Σ(‖b‖² + ‖c‖²) and Σ‖c‖² / Σ(‖b‖² + ‖c‖²) over the failing pairs;
    - per pair, the share where ‖b‖ > ‖c‖;
    - the medians of ‖a‖, ‖b‖, ‖c‖ and E (the grader's channel norm).
  - **(d) which test fails** (the grader's J[0.10]): magnitude (E > tolE_wide), profile (H > tolH_wide), or both; the
    shares.
- **The closing:** is τ = 0.10 the binding constraint, or does one residual component dominate? Answered from items 1–3
  in plain language; no threshold is pre-set.

## Phase 7i: why continuity does not act at failing shadow edges (registered 2026-11-29, before computing; diagnostic only)

- **Inputs:** the best region-clipped Phase 7g configuration, cap30 V-b (Vb__D32__clip): its saved solutions, its V-b
  bundles, and the per-sample records. Its sample points are rebuilt with the same code (training/training/strips.py;
  deterministic) to obtain their pixel sets and weights. No solver run.
- **Pairs:** eligible shadow (i) pairs on the 6 images, failing and passing at τ 0.10 (the grader's J), from the grader's
  own outputs.
- **The crossing:** the annotated edge point A + edge_pos·u (labels v1.1; u the unit A→B direction), rounded to a pixel.
- **The candidate points:** every 4th point along the ordered branches of the step-source nodes where w < 1, on contours
  of any length. This is the strips' base sampling without the ≥ 16 px filter, so short-contour points are included
  for class 3. The nearest candidate within 3 px (Euclidean) of the crossing is "the pair's sample point".
- **The classes** (first rule that applies):
  1. **Unrelaxed:** min w over the 3×3 pixels at the crossing is ≥ 1. The reason, from the step nodes within 3 px of
     the crossing:
     - "score rule": a node within 2 px of one of them has p_mat ≥ 0.5 with provenance score_lightness:lightness_edge;
     - else "material evidence": another p_mat ≥ 0.5 node within 2 px;
     - else "no step response": no step node within 3 px;
     - else "other".
  2. **No sample point:** no candidate point within 3 px of the crossing.
  3. **Short contour:** the sample point's step contour has step_contour_len < 16.
  4. **Low weight:** r·(1 − m) < 0.1 at the sample point (r = clip((1 − w)/0.95, 0, 1); m = the max p_mat within 2 px).
     - "Material evidence" if m ≥ 0.5, else "low relaxation strength".
     - For material evidence: "on the contour" if a p_mat ≥ 0.5 node within 2 px belongs to the same step contour
       (step_contour_id), else "near the contour".
  5. **Strips blocked or fallen back:**
     - "start regions differ": the patch fallback, with both strips ≥ 8 px;
     - "strip blocked": the patch fallback, with a strip < 8 px;
     - "short strips": a strip sample with r·(1 − m) ≥ 0.1 but ω < 0.1 (the strip count factor);
     - for the fallbacks, whether the ±4 px patch comparison was applied (ω > 0).
  6. **Too weak:** a strip sample with ω ≥ 0.1 whose reflectance step at the sample (‖extrapolated R⁺ − R⁻‖, the
     grader's channel norm) is > 0.10.
  7. **Offset:** a strip sample with ω ≥ 0.1 and a step ≤ 0.10, yet the pair's E exceeds its tolerance. For passing
     pairs this class reads "satisfied and the pair passes".
- **Reported:** per class, the share of failing pairs and of failing residual energy (Σ E²), with the sub-reasons; the
  same breakdown (share of pairs) for passing shadow pairs.
- **Shadow-like by the score** (classes 3 and 5): the contour of the pair's sample point is shadow-like at the 5%
  threshold if it is ≥ 16 px and its contour score is < 1.3204.
  - The V-b bundle logs a score only for contours the 10% rule flagged (score ≥ 0.5302), as resolver_log score_lightness
    entries with contour_id = step_contour_id + 1. An unflagged long contour therefore has a score < 0.5302 < 1.3204, so
    it is shadow-like.
  - Contours < 16 px are not scored ("not scored").
- **The closing:** the candidate fixes are mapped to classes and ranked by their share of the failing residual energy.
  - chaining fragments or shadow-like short contours → class 3 (and class 2 where the edge is a gap between
    fragments);
  - zeroing material evidence only on the contour → class 4, on-the-contour;
  - the score threshold → class 1, score rule;
  - denser samples → class 2;
  - a higher continuity weight → class 6.
  - Classes 5 and 7 are reported as not addressed by these.

## Phase 7j (owner-approved 2026-11-29; registered before running)

Prep-worktree reads, owner-approved, read-only, in place:
- phase8i/bundles/illum_only_regions_v1_band2-4;
- phase8j/marks_v4;
- phase8j/bundles17/illum_only_regions_v1_band2-4_combined;
- the caches those builds pinned.
Nothing is written or run there. CPU capped at 4 threads.

- **Part A, the grader's profile test** (read-only; the Phase 7i class-7 pairs, 56):
  - The rule is quoted from metrics/core/pair_metrics.py and profiles.py: what is sampled along the pair, the excursion
    H, and the tolerance.
  - **The profiles:** each pair's reflectance profile from Grader.grade(..., profiles=True) on the saved Vb__D32__clip
    solution.
  - **A dip or bump within 3·σ_b of the edge:** the profile sample of maximum excursion lies within 3·σ_b of the
    annotated edge point. σ_b is the pair's fitted penumbra width (Phase 7g addendum 2, penumbra_pairs.json).
  - **The image-shaped profile:** R_hyp(t) = PA_R + (PB_R − PA_R)·s(t), with
    s(t) = (pI(t) − PA_I)·d / (d·d) and d = PB_I − PA_I (the image's own step shape along the pair).
    - Its excursion is taken by the grader's own excursion function.
    - The pair would pass if E ≤ tolE_wide (E unchanged) and H_hyp ≤ tolH_wide.
    - The count is reported.
- **Part B, the revised continuity** (training/training/pd_mat.py layer 1 with a new sampler; no deep strips; no region
  clipping):
  - **Relaxation:** the bundle's narrow band (Phase 8i band2-4: full to 2 px, cut-off 4 px).
  - **Samples:** every 2nd point along the ordered branches of the step-source nodes where w < 1, on step contours with
    step_contour_len ≥ 16.
    - The normal is fitted (±4 points, SVD), with the cached orientation as the fallback for < 3 points.
  - **Patches:** per side, 5×5 patches centred at offsets {4, 8, 12, min(3·σ_b, 24)} px along the normal (rounded,
    deduplicated). The farthest usable one is used.
    - **σ_b:** the penumbra fit of Phase 7g addendum 2, computed for every step contour ≥ 16 px from the image.
    - **Unusable:** any of the patch's pixels is outside the image, material evidence (m ≥ 0.5, m = the max p_mat within
      2 px), sky, saturated, or in the band (distance ≤ 4 px) of a relaxed node of another step contour ≥ 16 px.
    - A side with no usable patch drops the sample.
  - **Penalty:** ρ_ε(‖mean⁺ log R − mean⁻ log R‖), ε 1e-3; the means over the two chosen patches.
  - **Weight:** ω = r·(1 − m_eff), with r = clip((1 − w(p))/0.95, 0, 1) and m = m(p). Normalised by Σω.
    - **The override:** m_eff = 0 when both:
      - the contour is not marked at 5% by score v4 (phase8j/marks_v4; contours ≥ 16 px);
      - ‖ΔℓI⊥‖ < 0.05, where ΔℓI is the difference of the two chosen patches' mean log I, ⊥ is the component outside
        span{n̂, g}, n̂ is the normalised mean isd over the two patches, and ‖·‖ is the grader's channel norm.
    - Otherwise m_eff = m.
  - **The rest:** λ_c 3; a·n + grey; no anchor; δ 1e-4 and η 1e-6 kept; s 0.25; tolerance 1e-3; cap 30,000; snapshots
    at 10k, 20k and 30k.
- **Part C, the synthetic check** (must pass before any real image):
  - The Phase 7g scene (shadows σ 6 and 10, linear ramp, lightness edge, texture), plus one coinciding edge: a third
    shadow (depth −1.0, penumbra σ 3) whose boundary runs along one Voronoi region boundary for ≥ 40 px.
  - **Inputs:**
    - the narrow band (2/4) on the shadow boundaries;
    - true regions;
    - p_mat = 1 on the region boundaries (including the coinciding stretch) and on the lightness edge (not relaxed);
    - every shadow contour treated as not marked (shadow-like);
    - σ_b by the penumbra fit on the scene's own image.
  - **Pass:**
    - the Phase 7g criteria (each shadow plateau error ≤ 0.05; texture energy in lighting < 10%; ramp ≥ 0.9;
      lightness edge ≥ 0.9);
    - plus, on the coinciding stretch (5×5 medians at ±6 px across it, median over the stretch): the material step
      kept in reflectance ≥ 0.9 of the true one, and |lighting step − true shadow step| ≤ 0.05 (channel norm).
- **Part D, the 6 diagnostic images:**
  - **Bundles:**
    1. the narrow-band base (Phase 8i band2-4, read-only);
    2. the light bundle, built here: the narrow-band base + score v4 marks at 1% + occlusion evidence + the loosened
       glossy release. That is Phase 8j Part 17's combination without the 4 px switch-off and the short-contour gating,
       and with the marks at 1% instead of 5%;
    3. Phase 8j's combined bundle (read-only).
  - **The build gate,** before the light build: Phase 8j's combined bundle is rebuilt here with the cherry-picked
    Phase 8j code and must equal the existing one bit for bit on all 80 (every array and the content hash). The light
    bundle's gates: read-back with the env.lock hash; the base arrays identical where untouched; deterministic.
  - **Report, per configuration** (the 6 images, against trivial, the Phase 7g best clipped and the old term):
    - the Phase 7h scorecard and Split at τ 0.10 / 0.15 / 0.20 / 0.30;
    - the Phase 7i classes for failing shadow pairs (class 5 reads "the sample dropped: no usable patch on a side");
    - the material-pair relaxed × pass/fail table;
    - **the override on annotated coinciding (b) pairs:** how many have a sample within 3 px of their crossing whose
      m was overridden to 0 (continuity applied), and their outcome (the grader's both-step flag).
  - **The positive-signal rule:** if the best configuration's 6-image Split at τ 0.10 is < 0.50, it alone runs on all 80
    (train and val separately with CIs, and the paired val difference from trivial).

## Phase 7l: data-based threshold, old-term check, and the first U-Net baseline (owner-approved 2026-11-29; registered before computing)

Phase 7k is on hold (owner, 2026-11-29); Phase 7l runs first. Images: the 80 train+val images of split100, never test.
Grading: the grader (metrics/core; Grader("train") and Grader("val"), never test=True), with the default config plus
thresholds.tau_sweep extended as stated below. thresholds.tau stays 0.10, so the grader's own headline is unchanged.
Every value at another τ uses the grader's per-pair judge at that τ (J[τ]) and its own aggregation
(core.aggregate.headline and core.aggregate.bootstrap, B = 2000, seed = the config's bootstrap_seed), over the pairs
the grader aggregates (not used_in_loss). Eligible at τ = no exclusion at τ. Pass = the judge's pass under the widened
rule (magnitude and profile). Paired differences use the Phase 7d paired image bootstrap (tools/sweep_grade.py
paired_split_diff: the same eligible pairs, 2000 resamples, rng 0).

- **Part A, τ* from the noise floor only:**
  - The trivial row (log R = ℓI), graded on all 80 (train and val graders, pairs pooled) with thresholds.tau_sweep =
    {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50}.
  - The pairs: kind s_random (the grader's random same-material, same-light, no-edge pairs; the Leak pairs).
  - At each grid τ, the pass share = passes / pairs eligible at τ (the grader's Leak population at τ; pass share =
    1 − trivial Leak, pooled over the 80).
  - **τ* = the smallest grid τ with pass share ≥ 0.90.** Also τ85 (≥ 0.85) and τ95 (≥ 0.95). If no grid τ reaches 0.90,
    stop and report.
  - Reported: per τ, eligible n, pass share, and the share passing magnitude alone and profile alone; train and val
    separately as information. Also, for information only, the pass share on the fixed population eligible at 0.10.
  - Only the trivial row is graded in Part A. τ* is recorded in DECISIONS.md before any method is scored at τ*.
  - **From here on** every report shows Split at τ 0.10 and at τ*, plus the continuous errors: median and mean E on
    eligible i pairs (shadow, R), m pairs (material, L), s_random (Leak, R) and d_R (Long-range, R), at τ 0.10
    eligibility (the Phase 7h scorecard).
  - **How the grader measures a pair, and what τ means** (read-only check, owner request 2026-11-29; no code changed;
    metrics/ at its current checkout, the version every Phase 7 grade used):
    - **Log and units:** natural log of max(I, 1) on the linear uint16 image, no black level and no scaling
      (metrics/config.yaml:26 `log_i: illumination_edge/common.py:log_rgb`; illumination_edge/common.py:75–76
      `return np.log(np.maximum(img.astype(np.float64), 1.0))`; metrics/core/io.py:47). log R and log L are in the same
      natural-log units.
    - **Patches:** a square of (2r + 1)² pixels per end, r = the annotated half-size (config.yaml:41
      `shape: square`; core/patches.py:17–24 offsets, 27–33 patch_pixels), keeping only valid pixels
      (patches.py:36–40). The per-channel statistic is the **median** over those pixels (patches.py:43–48
      `np.median(X[rv, cv], axis=0)`).
    - **Magnitude test:** core/pair_metrics.py:106 `PRA, PRB = PT.patch_median(lR, S["idxA"]), PT.patch_median(lR,
      S["idxB"])`; :108 `dI, dR = PIB - PIA, PRB - PRA`; :109 `dL = dI - dR`; :110 `nI, nR, nL = cn(dI), cn(dR),
      cn(dL)`; :117–118 E = nR for R-flat kinds (i, s, same-material d) and nL for L-flat kinds (m, same-light d).
      cn is the **channel norm, the root mean square over the three channels** (pair_metrics.py:37–38;
      core/profiles.py:21–22 `np.sqrt(np.mean(np.square(v), axis=axis))`). It is not the Euclidean length (which is
      √3 times larger), not the mean absolute value, and not the maximum. As a formula, with Δ_c = med_B(log R_c) −
      med_A(log R_c): **E = √((Δ_R² + Δ_G² + Δ_B²) / 3)**. It passes if E ≤ tolE (pair_metrics.py:183 `_le(rec["E"],
      tE)`, `x <= tol`, inclusive).
    - **Profile test:** along the straight segment A → B, at n = ⌈|AB|⌉ + 1 samples (1 px apart), each sample is the
      per-channel median across a band 3 px wide (half-width 1), bilinearly interpolated (core/profiles.py:56–68
      band_geometry, 71–77 band_median; config.yaml:78–79). The profile is then smoothed along the segment by a
      normalised Gaussian, σ_t 1.5 px, or 3 px for textured pairs (profiles.py:107–115; config.yaml:80–81). H = the
      largest channel-norm (the same RMS) distance of the profile from the straight colour segment between the two
      patch medians (profiles.py:138–148 excursion); H_R for i and s pairs, H_L for m pairs (pair_metrics.py:32,
      :115–116, :119–120). Its tolerance is the same τ, not a separate one: plain H ≤ τ; widened H ≤ max(τ, H_I) + 1e-5
      (pair_metrics.py:172, 177–180; config.yaml:54 tie_slack).
      - The profile test measures **distance in colour space** (the three log channels) from the straight segment
        between the two end colours (the two patch medians). It is not a deviation from a straight line in position
        along the pair: each profile sample is projected onto that colour segment (clipped to its ends), and its
        RMS-over-channels distance to the projection is taken. So a monotone step of any shape along the pair, whose
        colours stay on the segment, has H = 0.
    - **H_I, the image's own excursion** (pair_metrics.py:78–82, profiles.py:107–115, 138–148): H computed on log I
      instead of log R, with the same geometry. Per-channel medians across the 3 px band along A → B, 1 px apart, by
      bilinear interpolation; smoothed along the pair by the normalised Gaussian (σ_t 1.5 px, or 3 px when the pair is
      textured, se_tex > 0.0333); then the largest RMS-over-channels distance from the colour segment between the two
      log-I patch medians. It depends only on the image, not on the prediction.
    - **The texture standard error se_tex** (patches.py:51–62 and 79–81; config.yaml:44–45): per patch and channel,
      se = 1.2533 × 1.4826 × MAD / √n on log I (the MAD about the patch median, n the patch's valid pixels; the
      standard error of a median for Gaussian scatter). The two ends are combined per channel as √(se_A² + se_B²), and
      then by RMS over channels. The widened magnitude tolerance is max(τ, 2.5·se_tex). The texture stratum threshold
      0.0333 stays fixed across τ.
    - **The widened rule** (the pass that every headline uses, pair_metrics.py:182–185): for R-flat kinds only (i,
      s, same-material d) it raises the magnitude tolerance to max(τ, 2.5·se_tex), where se_tex is the texture standard
      error of the two ℓI patch medians (pair_metrics.py:175; config.yaml:68 k_tex 2.5), and the profile tolerance to
      max(τ, H_I) + 1e-5, where H_I is the image's own excursion along the same band (pair_metrics.py:178–180). For
      m pairs (L-flat) the widened rule equals the plain rule: E ≤ τ and H ≤ τ. A pass needs both tests.
    - **Numeric check** (the grader's own functions pair_metrics.measure and pair_metrics.judge, on a flat synthetic image, se_tex = 0, H_I = 0, an s
      pair whose B patch differs by d; scratch script, nothing saved in the repository):
      - d = 0.10 in every channel: E = 0.100000; passes at τ 0.10 (exactly at the tolerance; the test is ≤);
      - d = 0.10 in one channel only: E = 0.057735 (= 0.10/√3); passes at τ 0.10;
      - d = 0.1001 in every channel: E = 0.100100; fails at τ 0.10, passes at τ 0.30;
      - d = 0.30 in every channel: E = 0.300000; fails at τ 0.10, passes at τ 0.30.
    - **Consequence:** for a grey (equal-channel) change, E equals the per-channel difference, so the change that sits
      exactly at the tolerance is **0.10 natural-log units per channel at τ 0.10** (a ratio of e^0.10 ≈ 1.105, about
      10.5%) and **0.30 per channel at τ 0.30** (e^0.30 ≈ 1.350, about 35%). A change in one channel only reaches the
      tolerance at √3·τ: 0.173 at τ 0.10, 0.520 at τ 0.30.
- **Part B, the old term at τ*** (Phase 7d's saved stage-1 outputs; no new solver run):
  - The 18 stage-1 configurations (arms working_default_regions_v1, working_default_nolap_regions_v1,
    illum_only_regions_v1 × λ_m {0.03, 0.1, 0.3, 1, 3, 10}; q 0.95; a·n; s 0.25), training/outputs/phase7d/runs/s0.25.
    Predictions ℓI − a·n with n the bundle isd, as Phase 7d (config hash checked against the bundle).
  - Graded with tau_sweep {0.10, τ*}. The τ 0.10 Split must equal the Phase 7d grades (a check; a mismatch stops).
  - **Choice:** the lowest train Split at τ*. Ties go to the smaller λ_m, then the arm order above (Phase 7d's rule).
  - **Val confirmation:** the paired 95% CI of Split(chosen) − Split(trivial) at τ* on the 20 val images lies entirely
    below 0 (upper bound < 0). Otherwise stop and report (the first failed confirmation ends the phase; Part C does not
    run).
  - Reported: all 18, train and val, Split at 0.10 and τ* with CIs, ER_i and ER_m at both, Leak and Long-range at both,
    the continuous errors, and the trivial row.
- **Part C, the grey term:**
  - The chosen arm and λ_m, rerun with a·n + grey (training/pd_param.ParamProblem kind an_bg; pd_fast.solve), on all 80,
    with the Phase 7d settings: the amended loss, q 0.95, δ 1e-4, η 1e-6, s 0.25, gap tolerance 1e-3, cap 40,000, no
    block alternation (Phase 7e variant (i)). Predictions ℓI − (a·n + b·g), g = (1, 1, 1)/√3.
  - **Kept:** the lower train Split at τ* of a·n (Part B) and a·n + grey. A tie keeps a·n.
  - If a·n + grey is kept, it is re-confirmed on val as in Part B; a failure stops and is reported. If a·n is kept, the
    Part B confirmation stands.
  - Reported: both models, as Part B, plus convergence (share meeting the tolerance, iterations, seconds).
- **Part D, lighting-safe global linking (one check):**
  - Phase 8b Part L's lighting-safe linking at its selected setting dp0.2_tc2_average_k1 (δ∥ 0.2, τ_c 2, average linkage,
    region-level groups with k = 1), recomputed here on regions v1 (the working_default_regions_v1 bundles' s1_units,
    s2 and rag; the region maps are identical across the arms). The code (edge_pipeline/linking.py and the Part L tool
    with what it imports) is brought in from prep-8j at d66d4e5 as whole files and recorded in DECISIONS.md.
  - **Reproduction check:** the recomputation's figures at the pick must equal Phase 8b's recorded ones (train weighted
    recovery of S2-split i pairs 0.040; val recovery 0.003, val pooled false links 0.023, val d_L false links 0 / 7, val
    d_R recall 0.119; train d_L false links 2). A mismatch stops and is reported.
  - **Anchor groups:** each pixel's material-term group id becomes the linked group of its S2 region. The eligible mask
    (band, sky, saturated, small) is unchanged. Nothing else changes.
  - Run: the kept configuration (arm, λ_m, illumination model) with the groups, on all 80, with the Part C solver
    settings.
  - **Include groups** only if train Split at τ* is lower and val Split at τ* is not higher (point estimates).
  - Reported: with and without groups, as Part B, with Long-range at 0.10 and τ*.
- **Part E, the first U-Net baseline** (only if the kept configuration is confirmed on val):
  - The loss: the old term at the chosen settings, in its stop-gradient form (training/param.amended_total_loss_param:
    S + λ_m M + δ Q + η·eta term; δ 1e-4, η 1e-6, q 0.95), with the kept illumination model; regions v1 group ids, or the
    Part D groups if included; illum_only only if it is the kept arm (the kept arm is used).
  - The network: training/unet.py (5 downsamplings, base 32, channels capped at 512, GroupNorm, SiLU), cout =
    param.n_out(kind), a zero-initialised output head (log R = ℓI at step 0). Input ℓI minus its per-image mean (network
    input only).
  - Training: mixed precision (fp16 autocast, loss in fp32, GradScaler); Adam lr 1e-4 with a cosine schedule over
    20,000 steps; full images at batch 1, cycling the 60 train images in a seeded order (a fresh permutation each
    pass); horizontal flips (p 0.5) only; seed 0.
  - **Checkpoint selection:** every 1,000 steps (1,000 … 20,000), the 20 val images are predicted and graded. The
    checkpoint with the lowest val Split at τ* is selected; ties go to the earlier step.
  - Reported, at the selected checkpoint:
    - train and val Split at τ 0.10 and τ*, with CIs (val is the selection set, so the val number is optimistic; this
      is stated);
    - the continuous errors, Leak and Long-range;
    - **the gap to the per-image optimum** on the same images: Split(U-Net) − Split(per-image solver at the same
      settings) at 0.10 and τ*, paired CI, train and val; and the per-image relative loss gap (U-Net loss − solver
      P/N) / solver P/N, median and p90;
    - glossy vs non-glossy (training/grade.secondaries);
    - training time (wall, and the median step time) and peak GPU memory;
    - the val Split at τ* for every evaluated step.
  - The test split stays untouched.
- **Stops:** after Part E, or at the first failed confirmation (Part B, or Part C when grey is kept), or at a failed
  check (Part B's τ 0.10 equality, Part D's reproduction). Report in plain language.

### Amendment to Phase 7l (owner-approved 2026-11-29; registered while Part B was being graded, before any Part B result was seen and before computing anything below)

- **Parts A–C unchanged.** The old term is a reference only, labelled the **flattening reference**; it is not a
  candidate for training.
  - Reading (mine): Part B's and Part C's val confirmations are still computed and reported, but they no longer end
    the phase, because the old term can no longer be trained. Part C runs whatever Part B's outcome; Parts D and E
    follow. Part B's τ 0.10 equality check still stops on failure.
- **Part D (replaced): non-flattening configurations on all 80.**
  - **D1, edge continuity:** Phase 7g's best region-clipped configuration as it is: Vb__D32__clip (6-image Split
    0.648). That is the Vb bundles (Phase 8f fpr0.1 score rule with the penumbra-fitted band, cap 30;
    edge_pipeline/outputs/phase7g/bundles/illum_only_regions_v1_scorerelax_fpr0.1_adaptive), strips of depth 32,
    region-clipped, with addendum 3's stop rule, edge-extrapolated reflectance and the ±4 px patch fallback; λ_c 3; no
    anchor; a·n + grey; s 0.25, gap tolerance 1e-3, cap 30,000. tools/phase7g_runs.py, with only the output directory
    changed (outputs/phase7l/runs/D1), on all 80.
  - **D2, edge continuity plus group-level anchoring:** D1's loss plus λ_g·G, λ_g = 1.
    - **Groups:** Phase 8b Part L's lighting-safe linking at its selected setting dp0.2_tc2_average_k1, recomputed here
      on regions v1, with the code brought in and the reproduction check as registered above (a mismatch stops before
      D2). The groups are region_group over the S2 regions of regions v1. Every unlinked region is its own group.
    - **G** = Σ_r ω_r ρ_ε(‖ℓ_r − c_g(r)‖):
      - ℓ_r = the mean log R per channel over region r's core pixels: the S2 region's pixels in the eligible mask,
        which excludes the boundary band, sky, saturated and small-region masks.
      - c_g = one explicit anchor per group and channel, solved jointly with x.
      - ρ_ε = the joint Charbonnier over the three channels, ε 1e-3 (the continuity term's form).
      - ω_r = n_r / Σ n_r' (n_r = the core pixel count), over the regions with ≥ 1 core pixel.
      - No per-pixel term. A singleton group's term is 0 at the optimum.
    - **Solver:** pd_mat with its layer-2 term in a new mode: one block per region (all its core pixels), the block's
      anchor index = its group, and the Charbonnier conjugate prox in place of the dead-zone pinball's. The gap
      certificate and the ‖K‖² bound are adjusted to match. The existing modes are unchanged.
    - **Unit tests before any run:**
      - with every region its own group, D2 reaches D1's optimum (objective within the gap tolerance);
      - the compiled float32 step equals the float64 eager step to float32 precision;
      - the gap closes on a synthetic scene where two regions in one group have different true levels.
  - Grading: as Part B, train and val separately, at τ 0.10 and τ* with CIs, the continuous errors, Leak and
    Long-range. Predictions ℓI − (a·n + b·g), with n the Vb bundle's isd.
  - **Also reported:** the regions in multi-region groups (count, share of regions, share of core pixels), per split;
    and convergence (share meeting the tolerance, iterations, seconds).
- **Part E (replaced): the U-Net baseline.**
  - **Candidates:** D1 and D2. Each qualifies only if its paired val CI against trivial at τ* lies entirely below 0.
  - **Train** the qualifying candidate with the lower train Split at τ*. If both qualify and their train Splits at τ*
    are within 0.01, D2 is trained.
  - **If neither qualifies,** no training. Report, with the flattening reference's numbers for comparison.
  - **The U-Net loss:** the candidate's own objective S + λ_c·C + λ_g·G + δQ + ηE (λ_g = 0 for D1). The continuity
    samples are the solver's, from the same bundle; a horizontal flip mirrors their pixel indices. For D2, c_g is set
    at each step to the minimiser of G for the current prediction, without gradient (Weiszfeld iterations to a 1e-6
    relative change). Its gradient is then the gradient of min over c. Output log L = a·n + b·g (cout 2).
  - Network, optimiser, schedule, augmentation, checkpointing and reporting as registered above. The gap to the
    per-image optimum is measured against the candidate's own per-image solver runs (D1 or D2).
- **D2 unit tests, revised before any D2 run (diagnosis 2026-11-29; the solver is unchanged):** the first versions asked
  for a gap of 1e-6 on a scene of per-pixel noise, which the shared solver's certificate does not reach in either mode.
  The established no-anchor mode and the group mode with singleton groups followed identical gap trajectories and
  reached the same objective (0.02417538 vs 0.02417541 at 60,000 iterations). The tests now read, as registered:
  - singleton groups vs no anchor at an equal budget (60,000 compiled iterations): objectives within 1e-3 relative (the
    registered gap tolerance), A < 1e-6, and the certificate never negative;
  - two regions with different levels in one group, on the noise-free version of the scene: the gap reaches 1e-3
    (59,000 iterations), and the certificate is never negative;
  - unchanged: convexity, and the compiled float32 step against the float64 eager step.

### Addendum to Phase 7l (owner-approved 2026-11-29; registered before D2 starts)

- **D2 runs exactly as registered.** Additionally:
  - D2 is graded at its 10,000, 20,000 and 30,000-iteration snapshots, as the final grade (train and val; τ 0.10 and
    τ*; Split, ER_i, ER_m, Leak, Long-range, the continuous errors). A run that stopped earlier at the tolerance is
    graded at its stop for the later snapshots.
  - Reported: D2's relative gap at the cap (median and range over the 80), and the solver's gap record every 1,000
    iterations (saved with each run).
  - **What the anchoring changes relative to D1:** D2 − D1 in Long-range, Leak and Split at τ 0.10 and τ*, train and val,
    with the paired image-bootstrap CI for Split (the Phase 7d paired bootstrap) and point differences for Long-range
    and Leak. The number of regions in multi-region groups (count and share, per split).
- **Part F, a D1 convergence check** (after D2, and after Part E if it runs):
  - D1 (Vb__D32__clip, exactly as Part D) rerun on the 6 Phase 7e diagnostic images (acharya_mrudula_048 / 072 / 073,
    taiwei_cui_075 / 080, visaria_keval_037) with a cap of 150,000 iterations and snapshots at 30,000, 60,000,
    100,000 and 150,000. The gap tolerance 1e-3 still stops a run that meets it (later checkpoints then use the stop).
    Only the cap and the snapshot list change (tools/phase7g_runs.py options); the solver is unchanged.
  - Graded at each checkpoint on the 6 (train grader, images = the 6; τ 0.10 and τ*): Split, ER_i and ER_m, and the
    median shadow residual (the median E on eligible i pairs). The relative gap at each checkpoint, from the solver's
    record.
  - **Registered reading:** if the 6-image Split at τ* improves (decreases) by more than 0.02 between 30,000 and
    150,000 iterations, record that 30,000 iterations understates continuity-based losses and that future runs need a
    higher cap.

### Addendum 2 to Phase 7l (owner-approved 2026-11-29; registered before computing Parts G–I; Part F was running)

The 6 images below are the Phase 7e diagnostic images (acharya_mrudula_048 / 072 / 073, taiwei_cui_075 / 080,
visaria_keval_037), graded with the train grader restricted to them, τ 0.10 and τ* = 0.30, the grader's full (widened)
rule, as in Part A.

- **Part G (grading only, saved outputs):**
  - Every saved per-image solution on the 6:
    - Phase 7e: the 14 run directories (an, an_bg × λ_m {0.3, 3, 10} × variants i, ii; and iii at λ_m 10), arm
      illum_only_regions_v1;
    - Phase 7f stage 1: the 45 configurations (rule {illum_only, fpr0.05, fpr0.1} × λ_c {1, 3, 10} × (λ_a, ε) {(0, 0),
      (0.1, 0.3), (0.1, 0.5), (1, 0.3), (1, 0.5)});
    - Phase 7g Part D: the 8 configurations of addendum 4 (Va, Vb, Va16, Vb16 × clip, trunc);
    - plus trivial and the flattening reference (Part C's a·n + grey run, illum_only, λ_m 1) on the same 6.
  - Predictions as each phase graded them: ℓI − log L(x), with log L = a·n (+ b·g) and n the rule's bundle isd.
  - **Ranked** by 6-image Split at τ* (ties: Split at τ 0.10, then the listing order above). Reported for all: Split at
    τ 0.10 and τ*. For the top 10: the shadow-pair and material-pair error rates at both τ, and the continuous errors.
- **Part H (diagnosis of D2, saved outputs and grades):**
  - **Pair ends:** each end's S2 region is the majority label over its patch (region_eval.end_label, as Phase 7d);
    an end's group is its region's linked group.
  - **Material pairs in one group:** the eligible m pairs whose two ends' regions are different but in the same group
    (count, and D2's and D1's failure rates at τ 0.10 and τ*), against those in different groups and those in one
    region.
  - **Shadowed share of a region's core** (my definition; there is no per-pixel shadow label): a core pixel (an
    eligible pixel of the region) is shadowed if the flattening reference's lighting there, the mean over channels of
    its log L, lies more than τ* = 0.30 below the image's lit level, the 90th percentile of the same quantity over the
    image's eligible pixels. The flattening reference is used because it passes the most shadow pairs (78% on train at
    τ*). Regions are lit (< 10% shadowed), mixed (10–90%) or shadowed (> 90%).
  - **Concentration:** among eligible m pairs whose ends lie in two different regions, D2's and D1's failure rates at τ*
    by whether either end region is mixed, and by whether either end region is anchored (in a multi-region group).
    Also the D2 − D1 change in each class.
  - **The anchor's implied lighting offset per anchored region:** o_r = RMS over channels of [(mean over the core of
    ℓI) − c_g(r) − (mean over the core of D1's log L)]. That is how far D2's anchor asks the region's lighting to move
    from D1's. Median and p90, overall and by lit / mixed / shadowed.
- **Part I (coarse flattening; after Part F; the 6 first):**
  - **The loss:** the flattening reference's old term (illum_only, a·n + grey, λ_m 1, q 0.95, δ 1e-4, η 1e-6), with
    the material term applied to a Gaussian-smoothed copy of log R instead of per-pixel log R:
    M = mean over eligible p of Σ_c ρ_q((G_σ log R)_c(p) − c_r(p),c), with the region anchors c solved jointly as in
    Part C.
    - G_σ is the normalised Gaussian convolution over the eligible mask m:
      (G_σ z)(p) = Σ_q k_σ(p − q) m(q) z(q) / Σ_q k_σ(p − q) m(q).
      The kernel is separable, truncated at 4σ, with zero padding. It is linear, so the loss stays convex.
    - σ ∈ {4, 8} px. Everything else is unchanged: S, Q, E, the regions, the eligible mask, and the solver settings of
      Part C (s 0.25, tolerance 1e-3, cap 40,000, no alternation).
  - **Solver:** the Part C solver (pd_fast's grey-term step) with the material operator composed with G_σ, and its
    adjoint m·K(·/den). ‖G_σ‖² is bounded by the maximum column sum (computed per image). The gap certificate uses
    the same composed operator. The existing modes are unchanged.
  - **Unit tests before any run:** the adjoint identity ⟨G z, y⟩ = ⟨z, Gᵀ y⟩; the objective equal to a direct
    evaluation; the compiled step equal to the eager step; the gap closing on a small noise-free scene; and the
    existing an_bg path bit-identical to its pre-change step.
  - **Reported on the 6:** Split at τ 0.10 and τ*, ER_i and ER_m, the continuous errors and Leak, against the
    flattening reference on the same 6; convergence.
  - **Rule:** a σ beats the flattening reference if its 6-image Split at τ* is lower (point estimate). If either
    does, the one with the lower Split (ties: σ 4) runs on all 80 and gets Part B's val confirmation (the paired CI of
    Split(σ) − Split(trivial) at τ* on val entirely below 0).
  - **If it qualifies,** it is the Part E training candidate, with the U-Net settings as registered. The U-Net loss is
    the same term in stop-gradient form: the anchor is the region q-quantile of G_σ log R (loss.region_order_stat),
    with G_σ applied in torch.
- **Order:** G now (CPU, while F runs on the GPU); H after G; I after F. Each part is reported as it finishes.

### Addendum 3 to Phase 7l (owner-approved 2026-11-29; registered before any of its results are viewed; Part I was running)

- **The order check:** Part I's per-image time was checked before registering: 76–87 s per image at σ 4, and
  191 s for the first image, of which 84 s was the one-off compile. That is under 2 minutes, so Part I was not
  paused; Part J follows Part I. A faster smoothing was not needed and is not used.
- **Group anchoring is deferred** (owner): Part H shows it asks for large lighting shifts everywhere. It is not
  revisited in this phase.
- **Part J (after Part I): the best non-flattening configuration on all 80.**
  - The configuration: Part G's best non-flattening run, Phase 7f stage 1's fpr0.1__lc10__la0.1__e0.5. That is
    continuity with λ_c 10 (the Phase 7f ±4 px 5×5 patches along the fitted contour normal), the coarse dead-zone
    anchor λ_a 0.1 with ε 0.5 (q 0.95, 8×8 blocks), on the Phase 8f 10% score bundle (fpr0.1, read-only from the prep
    worktree), a·n + grey, δ 1e-4, η 1e-6.
  - The Phase 7f solver settings (pd_mat, s 0.25, gap tolerance 1e-3, cap 30,000, snapshots at 10k, 20k, 30k).
    tools/phase7f_runs.py with only the output directory changed (outputs/phase7l/runs/J), on all 80.
  - Graded at 10k, 20k and 30k (a run stopped at the tolerance is graded at its stop for later snapshots): train and
    val, Split at τ 0.10 and τ* with CIs, ER_i and ER_m, the continuous errors, Leak and Long-range. Convergence.
  - **Val confirmation as in Part B,** at the final state (30,000 or the stop): the paired 95% CI of Split(J) −
    Split(trivial) at τ* on val lies entirely below 0.
- **Part E (replaces the earlier training rule; U-Net settings unchanged):**
  - If Part J qualifies, it is trained, labelled **"method baseline"**.
  - The best qualifying flattening candidate is also trained, labelled **"flattening reference"**. That is Part I's
    coarse flattening, if it ran on all 80, qualified, and has a lower train Split at τ* than the flattening reference;
    otherwise the flattening reference itself (Part C: a·n + grey, illum_only, λ_m 1, confirmed on val).
  - If Part J does not qualify, only the flattening candidate is trained. The runs are sequential (method baseline
    first).
  - **U-Net losses** (the candidate's own objective, in stop-gradient form):
    - Flattening reference: param.amended_total_loss_param (kind an_bg, λ_m 1, q 0.95, δ 1e-4, η 1e-6) with the region
      anchors set to the region q-quantile without gradient, as registered in the original Part E. Coarse flattening
      adds G_σ in torch before the material term.
    - Method baseline: S + λ_c·C + λ_a·A + δQ + ηE as pd_mat.MatProblem.parts defines them, with the image's continuity
      samples and blocks from the same bundle. A horizontal flip mirrors their pixel indices. The anchors c are set at
      each step to the exact minimiser of A for the current prediction (a breakpoint search over the block means
      ± ε), without gradient.
  - **For each network:** everything the original Part E specified, plus the same numbers for the per-image optimum of
    its own loss on the same images: Part J's runs for the method baseline, and Part C's (or Part I's) runs for the
    flattening candidate.

## Phase 7m, Part 0: a full Metrics v1 report of the Phase 7l models (owner-approved 2026-11-30; registered before computing)

Grading only, plus one inference (the U-Net's final checkpoint, whose val predictions the checkpoint watcher deleted).
The protocol is metrics/DESIGN.md (§2–§6, with the deltas it records), computed with the grader's own code: Grader("train")
and Grader("val") separately, never test=True, with the default config except thresholds.tau_sweep = {0.05, 0.10, 0.20,
0.30}. thresholds.tau stays 0.10. Pairs: those the grader aggregates (not used_in_loss). Pass = the judge's widened rule
(R-flat kinds: E ≤ max(τ, 2.5·se_tex), H ≤ max(τ, H_I) + 1e-5; m pairs plain τ), as in Phase 7l. CIs: 95% cluster
bootstrap over images (core.aggregate.bootstrap, B 2000, the config seed 20261118).

- **Methods (7), each graded on train and val:**
  - U-Net, val-selected checkpoint: step 14,000 (Phase 7l Part E's selection), coefficients in final_14000/.
  - U-Net, final checkpoint: step 20,000 (tools/phase7l_unet.py predict --step 20000, the committed predictor).
  - The per-image optimum of its loss: Part C's runs (C_an_bg__illum_only__lam1).
  - D1: outputs/phase7l/runs/D1, with n the Vb bundle's isd.
  - The grader's baselines (core.baselines): all-in-R (trivial, ℓR = ℓI), all-in-L (ℓR = 0), blurred-L (ℓR = ℓI −
    G_8 ∗ ℓI, σ 8 px, truncate 4, reflect borders).
  - Learned predictions: ℓR = ℓI − (a·n + b·g), g = (1, 1, 1)/√3, n from illum_only_regions_v1 (U-Net, optimum) or Vb (D1).
  - **Reproduction check (before any new number is read):** the U-Net step 14,000, the optimum, D1 and trivial must give
    Phase 7l's recorded train and val Split at τ 0.10 and 0.30 to 1e-9. A mismatch stops.
- **Item 1, headline numbers.** Split = mean(ER_i, ER_m), Leak = ER_s_random, Long-range = ER_d_R, plus ER_i and ER_m, at
  τ ∈ {0.05, 0.10, 0.20, 0.30}, each with its CI, on two populations:
  - **per-τ:** the pairs eligible at that τ (no exclusion at τ; low_snr and low_contrast move with τ);
  - **fixed:** the pairs eligible at 0.10, judged at each τ (core.aggregate.headline_fixed_pop's construction; the
    bootstrap runs on the same rows).
  - The qualifying counts: eligible i, m, s_random and d_R pairs per τ and population.
  - Context, not a decision: the paired val and train difference in Split against trivial at each τ (per-τ population;
    tools/sweep_grade.py paired_split_diff, 2000 resamples, rng 0) for the four learned methods.
- **Item 2, split-fraction bins** (core.aggregate.bins, widened rule, per-τ population): failing eligible i pairs by α,
  failing eligible m pairs by β = 1 − α. Reversed < 0, full leak 0–0.2, partial 0.2–1, overshoot > 1, n/a when α is
  undefined (‖ΔℓI‖ < 2τ, so more pairs are n/a at τ* = 0.30). At τ 0.10 and τ*.
- **Item 3, coinciding pairs and strata, at τ 0.10 and τ*:**
  - **Coinciding (b) pairs,** reported, not scored (core.aggregate.b_diag): the pairs neither invalid nor low-SNR at τ;
    their count, the both-step rate (‖ΔℓR‖ > τ and ‖ΔℓL‖ > τ) and the α quartiles.
  - **Strata** of the headline kinds (i, m, s_random, d_R), as error rates with counts:
    - glossy: the grader's glossy_pool field (glossy pool vs not), eligible pairs;
    - textured: the grader's textured flag (se_tex > 0.0333), eligible pairs;
    - wandering paths: the grader's input_excursion flag (H_I > τ; the doc's structured_path), eligible pairs;
    - noise-dominated: pairs whose only exclusion at τ is low_snr (scored, excluded from the headline);
    - unsure: pairs whose only exclusion at τ is confidence = unsure (scored, excluded from the headline).
- **Item 4, anchor fit A1 and anchor validity A2** (DESIGN.md §6; core/dense.py leaves them n/a, so they are computed
  here). Per i pair eligible at τ 0.10:
  - A1 = b(P_lit(ℓR)) − Q_q of b(ℓR) over the lit patch's region; A2 = the same with ℓI (method-independent).
  - b = the mean over channels; P_lit = the grader's per-channel patch medians at the lit end (the grader's square
    (2r+1)² patch; the doc says a disc, and the config's patch.shape is square).
  - The region: the training's material regions, i.e. the flattening loss's region ids (group_ids of the
    illum_only_regions_v1 bundle). The lit patch's region is the majority id over its eligible pixels (the loss's
    eligible mask); a lit patch with no eligible pixel is n/a and counted.
  - Q_q: the inverted-CDF q-quantile over the region's eligible pixels (the loss's population and quantile rule), for
    q ∈ {0.90, 0.95}.
  - Reported: n, n/a count, median, mean, quartiles, and the shares below −τ and above +τ for τ 0.10 and 0.30.
  - Also (the doc: rerun with group labels once linking exists): the same with the Phase 7l linking groups, i.e.
    region_group over the Vb bundle's S2 regions, with the Vb eligible mask.
  - Stated with the result: which quantile the material loss actually uses (training/loss.py material; the
    configurations of Phase 7l).
- **Item 5, review entries.** The U-Net's val-selected checkpoint on val: its failing eligible i pairs and failing
  eligible m pairs at τ* (widened rule), 20 of each drawn without replacement by numpy default_rng(20261130) from the
  list sorted by (image, id); all of them if fewer than 20. Each entry: the pair's numbers (E, its tolerance, H, its
  tolerance, α or β, the bin, flags), crops of ℓI, ℓR and ℓL around the segment with both patches drawn, and the
  profiles p_I, p_R, p_L per channel (the grader's profiles) with the endpoint segments and the point where H is
  attained, with the optimum's p_R and p_L on the same pair overlaid. Also a metrics run folder of the U-Net step
  14,000 on val (run_metrics.py), so the same pairs open in the review page.

### Addendum to Phase 7m (owner-approved 2026-11-30; registered before running)

- **Part L, configuration 9:** the flattening reference with its anchor percentile lowered from 0.95 to 0.90. That is
  illum_only_regions_v1, a·n + grey, λ_m 1, q 0.90, δ 1e-4, η 1e-6; everything else as the flattening reference
  (Part C). Part 0 motivates it: the pixel 95th percentile sits a median 0.28–0.30 above the lit patch level.
  - It is screened like Part L's other configurations. **Open:** Part L's specification (its configurations 1–8,
    the screening images, the solver settings and the criteria) has not been received in this session or registered
    here, so nothing of configuration 9 runs until it is.
- **A look at taiwei_cui_084** (val; grading only, tools/phase7m_part0.py look084). The image has 38% of the U-Net's
  val shadow-pair failures at τ*.
  - **Failure rates:** the share of its eligible i pairs failing (widened rule) at τ 0.10 and τ* for the U-Net (step
    14,000) and the per-image optimum, against the other 19 val images pooled. Also split by textured vs smooth.
  - **Texture share:** the share of its eligible i pairs (and m pairs) with the grader's textured flag (se_tex >
    0.0333), at τ*, against the other val images pooled.
  - **Pair counts:** annotated i pairs per val image (all of them, and those eligible at τ*); 084's count, its rank, and
    the median over the val images.
  - **Three review pictures:** of the U-Net's failing eligible i pairs on 084 at τ* that are not among Part 0's 20
    sampled entries, 3 drawn without replacement by numpy default_rng(20261130) from the list sorted by id. The same
    rendering as Part 0's item 5, in outputs/phase7m/part0/look084/.

### Phase 7m, consolidated (owner-approved 2026-11-30; registered before running Parts L, C, B, D, E, A, F)

Part 0 and the taiwei_cui_084 look are done. The test split is untouched: Grader("train") and Grader("val") only. Order:
L, C, B, D, E, A, F, each reported in plain language when it finishes. Resources: 4 CPU threads (taskset, thread-pool
variables 4); the GPU, one job at a time. CPU-only work (the configuration-8 rebuild) may overlap GPU work. The prep
worktree is read in place and read-only; nothing in it is written or run.

**Common definitions:**
- **Grading:** as Phase 7l and Part 0. Pass is the widened rule; τ* = 0.30. CIs are the 95% image bootstrap
  (core.aggregate.bootstrap, B 2000, the config seed). Paired differences use sweep_grade.paired_split_diff (2000
  resamples, rng 0).
- **Val, reported twice:** on all 20 val images, and on the 19 without taiwei_cui_084 (the bootstrap resamples those
  19). This holds pending the owner's review of 084's annotations. Train numbers are on the 60 train images.
- **"Split" without a qualifier** means Split at τ* on the pairs eligible at τ*.
- **The base loss:** the flattening reference: the amended old term (param.amended_total_loss_param form), a·n + grey,
  λ_m 1, q 0.95, δ 1e-4, η 1e-6. The loss inputs come from a bundle: w, n = isd, region ids = group_ids, and eligible
  = not (band | sky | saturated | small), as training/common.loss_inputs reads them.
- **The per-image solver:** Phase 7l Part C's settings (pd_fast, s 0.25, gap tolerance 1e-3, cap 40,000, no
  alternation; a·n + grey; tools/phase7l_runs.py's solve). Predictions are ℓR = ℓI − (a·n + b·g), with n from the
  configuration's own bundle.

**Part L: screening the built levers at the optimum level.** Every configuration is solved per image on all 80 with
the base loss, except as stated:

| # | lever | bundle (loss inputs) |
|---|---|---|
| 1 | base: regions v1, the flattening reference's own edges (arm illum_only) | edge_pipeline/outputs/bundles/illum_only_regions_v1; Phase 7l Part C's runs are reused (C_an_bg__illum_only__lam1, the same loss, bundle and solver), not re-solved |
| 2 | hard score keep-split at 5% (Phase 8e Part C) | prep phase8e/bundles/C/illum_only_regions_v4_C_gbt_fpr0.05 |
| 3 | soft score merger (Phase 8f), β 4, γ 0.5 | prep phase8f/bundles/C/illum_only_regions_v3_soft_b4_g0.5 |
| 4 | cost-based merger, β 4 (regions v3) | prep phase8b/bundles/illum_only_regions_v3_b4 |
| 5 | Phase 8j combined edge bundle, on regions v1 | prep phase8j/bundles17/illum_only_regions_v1_band2-4_combined |
| 6 | coinciding-edge bundle (Phase 8g Part 0) | prep phase8g/bundles/illum_only_b_v1 (READY present) |
| 7 | narrow band alone (Phase 8i) | prep phase8i/bundles/illum_only_regions_v1_band2-4 |
| 8 | depth keep-split, δ 1.0 (Phase 8e Part A) | rebuilt: edge_pipeline/outputs/phase7m/bundles/illum_only_regions_v4_A_d1 |
| 9 | base with q 0.90 | the base bundle; the material term's q 0.90 |

- "prep" is ../codebase-prep-8a/edge_pipeline/outputs/.
- **Bundle checks before a configuration is solved.** Every file is read through bundle_reader with the env.lock hash,
  which also checks each per-image content hash. The SHA-256 over the sorted "stem:content_hash" lines must equal
  the value its build manifest records; a mismatch stops that configuration. The recorded values:
  - 2: phase8e/bundles_C.json, f63d2768…1a8a1d.
  - 3: phase8f/bundles_C.json, 8661086b…1435a7.
  - 4: phase8b/bundles.json, 77791eac…cdcd9595.
  - 5: phase8j/bundles17.json, a44004c0…0628e57b.
  - 6: phase8g/bundles0.json, 54a2e251…5939246d3.
  - 7: phase8i/bundlesA.json, 6b0c4aa8…34e6920.
  - 8: phase8e/bundles_A.json's illum_only_regions_v4_A_d1 entry, for the rebuild.
- **Configuration 8's rebuild** (the Phase 7j precedent):
  - The config edge_pipeline/configs/phase8e/A/illum_only_regions_v4_A_d1.yaml is taken from commit a0b6cd8.
  - Code is brought in whole from the prep-8j tip d66d4e5 (the same tip as the Phase 7j bring-in):
    edge_pipeline/edge_pipeline/regions_v4.py and regions_v5.py. The pipeline already dispatches to them, and they
    were left out then. No other file changes.
  - The Phase 8d label-free ρ cache, which regions_v4.load_rho reads from edge_pipeline/outputs/phase8d_rev/rho, is
    copied byte for byte from the prep worktree (160 files). load_rho checks each npz against its record.
  - The build path is Phase 8e's _bundle_one (load the config, run the pipeline, write with created
    2026-11-28T00:00:00), in a new tool edge_pipeline/tools/phase7m_bundles.py.
  - **The usual gate:** Phase 8e's checks, 80 / 80 on every one: reader_ok, env_hash_is_lock, groups_in_reader,
    nonregion_identical (against illum_only_regions_v1), meta_ok and prov_ok. Also: the config hash equals the
    manifest's, every per-image content hash equals the manifest's run1 entry, and the sorted-hash SHA-256 equals
    the manifest's. A mismatch stops configuration 8 (it is then reported as not built), and the others go on.
- **Graded for each configuration,** at τ 0.10 and τ*, train and val (twice) separately, with CIs: Split, ER_i, ER_m,
  Leak and Long-range; also the split-fraction bins of failing i and m pairs (core.aggregate.bins) and convergence
  (the share meeting the tolerance, the iterations).
- **Selection (registered):**
  - A lever is **kept** if two things hold. Its train Split is at least 0.01 below the base's. And its val Split
    without taiwei_cui_084 is not above the base's (point estimates, at τ*). Configuration 9 is judged by the same
    rule.
  - The best kept region lever is the kept one of 2, 3, 4, 8 with the lowest train Split; ties go to the lower
    number. The best kept edge lever is chosen the same way among 5, 6, 7.
  - **The combination** takes the best kept region lever's region ids and region masks (band, sky, saturated, small),
    the best kept edge lever's w and isd, and q 0.90 if configuration 9 was kept. A family with no kept lever
    contributes its base arrays.
    - If the combination differs from every single configuration already solved, it is solved on all 80 and graded
      as above. If only one lever is kept, the combination is that lever and nothing new is solved.
  - **Val confirmation** (Phase 7l Part B): the paired 95% CI of Split(configuration) − Split(trivial) on val (all
    20) lies entirely below 0. It is also reported without taiwei_cui_084.
  - **The selected configuration (my reading of "the combination, the best single lever, or the base"):**
    - the combination, if it is confirmed and its train Split is not above the best kept single lever's;
    - otherwise the kept single lever with the lowest train Split, if it is confirmed (computed when needed);
    - otherwise the base.
    - The selected configuration supplies Part C's targets and Part D's bundle arrays.

**Part C: distillation.**
- **Targets:** the selected configuration's per-image optima, the coefficient fields x = (a, b), on the 60 train
  images only.
- **Loss:** mean over the crop's pixels of the joint Charbonnier sqrt(Δa² + Δb² + ε²) − ε, ε 1e-3, with Δ = the
  predicted minus the target coefficients.
- **Training:** training/unet.py as in Phase 7l Part E (5 downsamplings, base 32, cap 512, GroupNorm, cout 2,
  zero-initialised head). Adam lr 1e-4, cosine over 20,000 steps, batch 1, fp16 autocast with the loss in fp32,
  seed 0. The 60 train images go in a seeded order, re-permuted each pass.
  - Each step: a uniformly placed 384 × 384 crop and a horizontal flip with p 0.5 (inputs and targets flipped
    together).
  - Input: ℓI minus its mean over the network's input (the crop in training, the full image in evaluation).
  - The network is evaluated on full images.
- **Checkpoints** every 1,000 steps. Val predictions are graded at τ* by the watcher (tools/phase7l.py unetwatch);
  the val-selected step is the lowest val Split at τ* (all 20), ties to the earlier step.
- **Reported, for the final checkpoint (20,000) and the val-selected one (marked optimistic):**
  - train and val (twice) Split at τ 0.10 and τ* with CIs;
  - the continuous errors (Phase 7l's median and mean E per kind, at τ 0.10 eligibility), Leak and Long-range;
  - **the gap to the optimum:** the paired Split difference network − optimum on train and val; the per-image
    relative excess of the network's prediction under the selected configuration's own loss over the optimum's
    (median and p90, train and val); and the coefficient error against the targets (the mean Charbonnier and the RMS
    of Δa, Δb), train and val.

**Part B: overfit test.**
- The first run's recipe (Phase 7l Part E: the base loss on the base bundle in stop-gradient form, the same U-Net,
  optimiser and augmentation), trained on the 6 Phase 7e diagnostic images only (tools/phase7f_grade.SIX) for
  20,000 steps. The final checkpoint is used.
- **Reported:** for each of the 6, the network's loss and the optimum's (Part C's run), and their relative excess;
  the median over the 6. Also Split, ER_i and ER_m at τ 0.10 and τ* on the 6 (train grader, images = the 6) for the
  network and the optimum.
- **Registered reading:** if the median relative excess is above 10%, record "capacity or information limits the
  fit".

**Part D: guided inputs** (approved for this diagnostic).
- **Extra input channels,** from the selected configuration's bundle arrays (so computable for any image), flipped
  with the image:
  - w (1 channel);
  - the region-boundary map (1 channel): 1 where any 4-neighbour has a different region id, else 0;
  - the ISD n (3 channels).
  - So 8 input channels; the first convolution takes 8. Nothing else in the network changes.
- **Two runs:**
  - (D-a) Part C's distillation with these inputs: the same targets, loss and schedule.
  - (D-b) the first run's loss-based training (Phase 7l Part E; the base loss on the base bundle) with these inputs.
  - **[flag, mine]** If the selected configuration is not the base, D-b's inputs come from the selected bundle while
    its loss is the base's, as the specification words it.
- **Reported:** the same numbers as Part C, for each run. D-b's gap is measured against the base optimum.

**Part E: region-masked coarse flattening.**
- **The operator:** as Phase 7l Part I (pd_smooth), but the normalised Gaussian is confined to each region:
  (G^R_σ z)(p) = Σ_q k_σ(p − q)·[r(q) = r(p)]·e(q)·z(q) / Σ_q k_σ(p − q)·[r(q) = r(p)]·e(q). Here r = the base
  bundle's region ids, e = the eligible mask, k_σ is the separable Gaussian truncated at 4σ, and zero padding is used.
  So no material boundary is crossed. σ 4 only.
  - Computed exactly by colouring the regions: regions whose 4σ-dilations overlap get different colours. One
    separable convolution per colour, batched, then summed. A pixel's sum then only collects its own region.
  - The adjoint is the transposed sum. The material term is on G^R_σ(ℓI − log L) over the eligible pixels, and
    everything else is as Part I (the base loss, the solver settings, the float64 certificate every 1,000).
- **Unit tests before any run:**
  - the adjoint identity;
  - equality with a dense direct evaluation on a small multi-region scene;
  - zero cross-region response (a delta in one region leaves every other region's output at 0);
  - equality with pd_smooth when there is a single region;
  - the compiled float32 step equals the float64 eager step to float32 precision;
  - the gap closes on a noise-free scene.
- **Runs:** the 6 diagnostic images first. It **beats the flattening reference** if its 6-image Split at τ* (train
  grader, the 6) is below the reference's on the same 6. If it does, all 80 are solved, graded as Part L, and
  confirmed on val as in Phase 7l Part B.

**Part A (saved outputs): the first run's learning curves** (Phase 7l Part E's run, flattening_reference).
- Per 1,000-step window:
  - train loss total, S and M: the mean of the logged per-step values in the window (logged every 50 steps, one
    image per step);
  - val loss total, S and M: the mean over the 20 val images at each checkpoint. Totals come from the saved DONE
    records. S and M are recomputed by inference from the saved checkpoint ckpt_<step>.pt, because the predictions
    were deleted (the total is recomputed too, as a check against DONE).
  - Against them, the optimum's per-image S, M and total (Part C's run records), averaged over train and over val.
- **Split at τ 0.10 and τ* per checkpoint:** val from the saved val_grades.json; train recomputed by inference from
  each saved checkpoint and grading on the 60. Also val without taiwei_cui_084, recomputed from the same inference.

**Part F (saved outputs, all 80): the flattening reference's material failures** (Part C's runs at τ*).
- **The pairs:** eligible m pairs that fail at τ*, train and val (twice).
- **Ends in one region or two:** each end's region by patch majority (edge_pipeline region_eval.end_label) on the
  base bundle's region ids. In regions v1 the group ids equal the S2 labels, checked on every image. One region is a
  false merge.
- **The failure shape** (Phase 7e's classification, on the reference's log L):
  - Two-region pairs: Phase 7e's edge point, the first S2 change along the segment.
  - One-region pairs: **[mine; Phase 7e has no edge point for them]** the segment position of the largest
    channel-norm change between consecutive samples of the grader's p_I.
  - Then D(d) at d ∈ {1, 3, 10} and E = ‖ΔℓL‖, with the first matching rule of texture-like, step at the boundary,
    smooth ramp.
- **Reported:** the share of each shape, and of one vs two regions, with the cross-table. Each is given as counts
  and |s(4)|-weighted: the Phase 8 pair weight w4, edge_pipeline labels' v1.1 descriptor, looked up by pair id. Pairs
  without a w4 are counted in the unweighted shares and reported as missing from the weighted ones.

## Check of taiwei_cui_084's shadow pairs by group (owner request, 2026-11-30; read-only)

This checks the prep-8n diagnostic's statement (tools/phase8n_084.py, outputs/phase8n/diag084/) that the lit end of the
upper-rail-line pairs sits on the grey concrete ledge. Val image taiwei_cui_084, its shadow (kind i) pairs only. The
main checkout's grader, the annotations frozen at annotations-v1.1, and the first run's bundle illum_only_regions_v1
are all read-only. Tool: training/tools/check084_groups.py (grader env).

- **Groups:** the diag084 rule, copied verbatim (group_of on the pair's midpoint).
  - The counts must be upper rail line 51, lower rail band 33, wall cast shadow 6 and steps 7; otherwise stop.
  - Also checked: every pair's (x, y, r) in metrics/annotations/taiwei_cui_084.json (col, row, half) equals the
    grader's record.
- **Item 1, the upper rail line (51 pairs):**
  - **Reported per pair:** the annotated ends A and B (x = col, y = row), the lit end and r.
  - **Patch footprint:** core.patches.patch_index, a square of (2r+1)² pixels at (int(x), int(y)), valid pixels only.
    The offset is (int(x) − x, int(y) − y).
  - **Pixel classes, on ℓI** (natural log of the grader's image):
    - grey: ℓB − ℓR < 0.8;
    - rail tube: grey pixels inside diag084's rail mask (RAIL, copied verbatim);
    - ledge: all other grey pixels;
    - blue: ℓB − ℓR ≥ 0.8. A blue pixel is lit paint if its channel mean of ℓI is at least m_blue − 0.5, and dark
      blue otherwise. m_blue is the median of that channel mean over the blue pixels of a 41 × 41 window centred on
      the pair's midpoint.
  - **Per end:** the patch's pixel count by class (ledge, rail tube, lit paint, dark blue) and its median ℓI.
  - **References per pair:** the median ℓI of the window's ledge, lit-paint and dark-blue pixels. For each end, the
    Euclidean distance (3 channels) from its patch median to each reference, and the nearest reference.
  - The thresholds 0.8 and 0.5 and the 41-pixel window are mine, chosen from column profiles of this image. On those
    profiles grey reads about 0.1, the dark line 1.5–2.0, and lit paint about 2.4, in ℓB − ℓR.
- **Item 2, the upper rail line, the lower rail band (33) and the wall cast shadow (6):**
  - **The segment:** m = max(⌈2T⌉ + 1, 2) samples from A to B, rounded to pixels (Phase 7m Part F's sampling).
  - **Minimum relaxation weight:** the bundle's w over those samples.
  - **Detected illumination edge:** a graph node with relaxation evidence a > 0. These are the nodes that lower w:
    edge_pipeline.policy.illum_a with the bundle config's policy.
  - **Crossing:** such a node within Chebyshev distance 1 of a sampled pixel.
  - Also reported, by the same crossing rule:
    - step nodes (p_illum ≥ 0.5) removed by the material subtraction;
    - material nodes (p_mat ≥ 0.5).
  - **Check:** w < 1 at every node with a > 0.
- **Item 3, all four groups:**
  - **The share of the annotated step left in R:** 1 − α, with α the grader's split fraction
    ΔℓL·ΔℓI / ‖ΔℓI‖² (pair_metrics.measure).
  - Per group, the median over pairs with finite α, for the network (U-Net at step 14,000) and the per-image optimum,
    with n.
- **Follow-up (owner, 2026-11-30): the dark end and the material term,** for all four groups (97 pairs). Same tool,
  subcommand `material`.
  - **Inputs:** the first run's loss inputs, training.common.loss_inputs("illum_only_regions_v1", stem).
    - regions = group_ids;
    - eligible = not (band | sky | saturated | small);
    - the excluded strip = mask/band.
  - **The ends:**
    - The dark end is the end that is not the lit end.
    - Each end's patch is the grader's footprint (core.patches.patch_index).
    - An end's region is the most common region id among its patch pixels; a tie goes to the id at the patch centre.
  - **Per pair:**
    - the number of dark-patch pixels in the strip, and in the other three exclusions;
    - the number of eligible dark-patch pixels;
    - whether the dark end's region is in the material term (it has at least one eligible pixel in the image, so the
      term anchors it) and that pixel count;
    - whether it has its own anchor (in the term, and a different region from the lit end's).
  - **Three classes, applied in order:**
    - dark end excluded: more than half of the dark patch's pixels are ineligible;
    - dark end in its own anchored region: not excluded, and its region differs from the lit end's and is in the term;
    - dark end in the lit end's region and included: not excluded, and in the same region as the lit end.
    - Any other pair is counted as "other".
  - **Reported:** per class and group, n and the median share of the step left in R (1 − α) for the network and the
    optimum, plus the per-class median over all four groups together.

## Phase 7m, Part M: from raw image to optimum, measured (owner ruling 2026-11-30; registered before any run)

The per-image optimum is the main result (Prof. Maxwell's ruling, DECISIONS.md 2026-11-30). Part M measures what it
costs to obtain it.
- Train and val images only. The runner refuses any stem in the network test split.
- GPU jobs run one at a time, after Part L's queue has finished, so that the timings are not shared with another job.
  CPU is capped at taskset 0–3.
- Nothing is installed or downloaded. Every uv call runs with UV_OFFLINE=1, UV_FROZEN=1 and UV_NO_SYNC=1, and every
  Python call with PYTHONDONTWRITEBYTECODE=1. log_chromaticity/, image_data/ and the existing caches are therefore
  read and never written.

- **1. The end-to-end runner** (edge_pipeline/tools/e2e_optimum.py, run with edge_pipeline/run.sh):
  - **Input:** one raw TIFF. **Output:** R and L in a work directory: linear float32 TIFFs, plus an npz with log R,
    log L and the coefficients, and a JSON with the timings.
  - Each stage is the existing command, called as Phase 4b's driver (tools/phase4b_caches.py) calls it, for this one
    image. Nothing is re-implemented.
    1. **n:** log_chromaticity/make_isd_and_logchroma.py --device cuda (the resize-512 ViT).
    2. **The frozen step detector:** illumination_edge candidates.py run --candidates step_minus_material
       --baselines, giving det/step_raw.
    3. **The step probe:** illumination_edge/step_probe.py, in the edges env.
    4. **Geometry:** geometry/dedicated `python -m illum_baseline infer --no-viz` (geom_v1_1; Depth Anything 3 metric
       large and GeoCalib on the GPU).
    5. **The evidence export:** illumination_edge export_fields.py paths. It runs the frozen h29/H35-SB fields and
       their gate. The `--set` name is the image's own set (edge_pipeline.aux_inputs.set_of); for an unknown image it
       is "e2e".
    6. **The S1 units:** edge_pipeline/tools/s1_worker.py, with a jobs JSON for this image (h 0.5, minimum marker
       area 16).
    7. **The bundle:** edge_pipeline pipeline.run → writer.bundle_from_run (created 2026-11-27T00:00:00) →
       write, with configs/illum_only_regions_v1.yaml. The log transform and the masks (saturated, small, band;
       sky from geometry) are computed inside these stages.
       - pipeline.run resolves its inputs by set name. The runner therefore replaces three lookups in its own
         process: edge_pipeline.sources.set_config and export_dir, and edge_pipeline.regions.s1_root. They point at
         the work directory. No file is edited.
    8. **The solve:** training/tools/e2e_solve.py (training/run.sh). It reads the work directory's bundle through
       training.common.loss_inputs and log I through the grader's loader (metrics core.io.load_image with the
       TIFF's path). It solves as tools/phase7l_runs.py does: an_bg, λ_m 1, q 0.95, δ 1e-4, η 1e-6, s 0.25,
       pd_solver.TOL 1e-3, cap 40,000, no alternation. The settings are imported from that file.
  - **Reproduction check, 5 train images** (default_rng(20261130).choice of the 60 sorted train stems, 5, without
    replacement), compared against the saved files of each image's set:
    - per stage: every array of the stage's output file, as bitwise equality, and otherwise the max absolute
      difference;
    - the bundle: every npz array, against edge_pipeline/outputs/bundles/illum_only_regions_v1. The content hash is
      reported but not required to match, because the export JSON embeds absolute input paths that enter the
      bundle's provenance;
    - the solution: x and log R against outputs/phase7l/runs/C_an_bg__illum_only__lam1.
  - **Pass:**
    - bitwise equality of x on all 5; otherwise
    - the stated float tolerance: max |Δ log R| ≤ 1e-3 (natural-log units, 0.1%) over every pixel of all 5 images.
    - The tolerance applies to the final output whatever the stage differences. Any other outcome stops Part M and is
      reported.
- **2. Timing on the 80 train + val images:**
  - The runner is run once per image, sequentially, as a fresh process for each stage. Each stage's wall time
    therefore includes process start and model loading.
  - **Reported per stage:** median and p90 wall time per image, the device (GPU or CPU), and whether it uses a
    learned model. Also the total per image (the sum of stages), median and p90.
  - **The solve's split:** the solver's own setup, compile_seconds and iteration seconds.
  - **One-time costs:** the two GPU stages also run once in batch over all 80 (one process each, as Phase 4b did). The
    amortised per-image time is total / 80, and the one-time cost per run is the per-image cold median minus that.
    The solve's one-time cost is its compile_seconds.
  - The 80 runs are also compared against the saved bundles and optima, as in item 1. This is reported only, not a
    gate.
- **3. Iterations against quality:**
  - **The runs:** the saved bundles, one solve per image (tools/phase7m_M.py iters, torch env), with the phase7l_runs
    settings except cap 60,000.
  - **Snapshots** at 5k, 10k, 20k, 30k, 40k and 60k. The tool sets training.pd_fast.SNAPS for its own process; the
    solver code is unchanged.
  - **Stopping rule:** the gap stop (1e-3, checked every 1,000) is kept, as in the method. A snapshot at cap c is the
    state a separate solve with cap c ends in: the check iterations are the same, and an image that has converged
    keeps its final state for every later cap.
  - **Checks:**
    - the 40k snapshot equals the saved optimum, bitwise or within the item-1 tolerance, on all 80;
    - separate solves at cap 5,000 on 3 images (the first 3 of item 1's 5) equal their 5k snapshots.
  - **Per cap, reported:**
    - train, val and val-without-taiwei_cui_084 Split at τ* and 0.10, with CIs;
    - the paired val Split difference against trivial at τ*;
    - the loss gap to the 60k solve, (P_c − P_60k) / P_60k per image: median and p90;
    - the relative duality gap: median, and the number converged;
    - the solve time to reach cap c (or convergence): median and p90, without compile.
- **4. Methods note** methods_optimum.md, in the repo root (plain language, 1–2 pages).
  - Each stage's inputs, outputs and exact settings, quoted from the code and configs with file references.
  - It must cover:
    - how n is obtained (per pixel);
    - the smoothness weight's formula and floor;
    - the region builder's settings;
    - the loss terms and weights;
    - the solver, its stopping rule and its cap;
    - which stages use learned models (the ISD ViT, Depth Anything 3, GeoCalib) and which are hand-designed.

### Part M, amended (owner decision 2026-11-30: the frozen method uses configuration 3, the soft score merger)

Part M now measures the configuration-3 chain. Item 1's base reproduction check is left to finish, because it
validates the runner. Items 2–4 apply to configuration 3.
- **A. Import from the prep worktree** (prep branch prep-8f, which holds commits 754f2bc and 3274519).
  - Whole files are taken from the prep-8f tree with git and committed. Nothing is re-implemented, and each file's
    blob SHA-1 must equal prep-8f's:
    - edge_pipeline/edge_pipeline/shadow_score.py, the score features and model functions;
    - the tools whose functions build the score's inputs: tools/phase8d.py (`_rho_one`, the label-free ρ cache),
      tools/phase8f.py (`_cs_one`, the per-contour scores) and the prep tool files they import that this branch
      lacks;
    - configs/phase8f/C/illum_only_regions_v3_soft_b4_g0.5.yaml.
  - Package files this branch already holds are not replaced: regions.py, regions_v4.py, regions_v5.py, cues.py and
    the rest. Where a prep-8f file differs from this branch's, this branch's file is kept and the gate decides.
  - **Data, copied byte for byte** from the prep worktree's outputs (read-only there), with the sorted SHA-256
    listing of each folder equal before and after:
    - outputs/phase8f/score/: choice.json and the chosen model file, which is the fitted score model;
    - outputs/phase8f/cscores/: thresholds.json, pinned by the config at bf43db4e…, and the 80 per-image files.
    - The ρ cache outputs/phase8d_rev/rho is already a verified byte copy (Part L configuration 8).
  - **Gate (all 80 train + val images):**
    - (a) Configuration 3's bundles, rebuilt here with pipeline.run → writer.bundle_from_run (created
      2026-11-28T00:00:00, as tools/phase8f.py) into edge_pipeline/outputs/phase7m/bundles/
      illum_only_regions_v3_soft_b4_g0.5/. Each .npz and .json file must be byte-identical to the prep bundle Part L
      used (prep phase8f/bundles/C/illum_only_regions_v3_soft_b4_g0.5), so the region arrays are included.
    - (b) For the runner's new stages: ρ and the contour scores, recomputed with the imported functions into
      outputs/phase7m/cfg3_gate/. Each npz must be byte-identical to the cache, and each ρ json equal.
    - (c) The ISD of illum_only_regions_v1 equals that of working_default_regions_v1 bitwise. ρ and the scores read
      the latter's ISD; the runner gives them the former's.
    - Any failure stops Part M and is reported.
- **B. The runner's default becomes configuration 3** (`--config cfg3`; `--config base` keeps the regions-v1 chain).
  - **New stages after s1, in the runner's process:**
    - `v1bundle`: the regions-v1 bundle, the old `bundle` stage. Its ISD feeds the next two.
    - `rho`: tools/phase8d.py `_rho_one`.
    - `cscore`: tools/phase8f.py `_cs_one`. It uses the fold model for a train image, as the cache was built
      (out-of-fold), and the full train-fitted model for any other image.
    - `bundle`: configuration 3's config.
  - **Redirection:** the module-level output and input folders of those tools (phase8d.RHO and V1B,
    regions_v4.RHO_DIR, phase8f.CS and V1B, regions_v5.CSCORES) point at the work directory in the runner's process.
  - **The score manifest:** for an image in the pinned manifest, the pinned thresholds.json is copied verbatim. For
    any other image the runner writes a manifest equal to the pinned one plus that image's entry, and points the
    config's score_cache_sha256 at it. Only then does the bundle's provenance differ.
  - **Reproduction on the same 5 train images**, against Part L's configuration-3 optima
    (training/outputs/phase7m/L/runs/soft_score_merger_b4_g0.5) and the prep files for ρ, the scores and the bundle.
    The pass rule is item 1's: x bitwise, or max |Δ log R| ≤ 1e-3.
- **C. Timing (item 2) and iterations (item 3) on configuration 3.**
  - The iterations study solves from the gated bundles of A(a). Its 40k snapshot is compared with Part L's
    configuration-3 optima.
  - **The iteration count (owner rule):** the smallest cap c in {5k, 10k, 20k, 30k} whose train and val Split at τ\*
    are both within 0.005 (absolute) of the 60k solve's.
    - If none qualifies, the current 40,000 is kept and flagged for the owner.
    - The gap stop (1e-3) stays in place in every case.
- **D. Methods note:** it describes configuration 3. For the score model it gives:
  - the features, and which external models they use;
  - what it was fitted on: train annotations, with out-of-fold scores on train images;
  - that the same train-fitted model scores val and test.
  - It is listed as a learned component.
- **E. Post hoc (labelled as such):** the paired val Split difference configuration 3 − base, at τ\* and 0.10, with
  and without taiwei_cui_084. It uses Part L's optima and tools/sweep_grade.py paired_split_diff (2000 resamples,
  rng 0).

### Part M rulings (owner, 2026-12-01; registered before computing)

- **1. Frozen cap: 20,000.**
  - This amends the registered iteration rule, which selected 5,000. The reason is convergence, not results:
    - 20,000 is the smallest candidate whose median relative duality gap is under 1% (0.0071; it is 0.067 at 10,000);
    - Split at τ\* is within the registered 0.005 at every cap.
  - The result is called the per-image optimum.
  - The runner's solve (training/tools/e2e_solve.py) uses cap 20,000. All other settings are unchanged (phase7l_runs;
    the gap stop 1e-3, checked every 1,000).
  - Part L2 and the test evaluation use cap 20,000. Configuration 3 at the cap is the iterations study's 20k snapshot
    (training/outputs/phase7m/M/iters_cfg3/cap_20000), which is registered as equal to a separate solve.
- **2. Batch mode** (edge_pipeline/tools/e2e_batch.py):
  - **One process per stage,** looping over the image list. Each learned model is loaded once and the solver
    compiled once.
    - Each stage calls the same function, with the same settings and the same per-image outputs as the runner.
    - The ISD and geometry stages use small in-process wrappers in their own environments. They load the model once
      and call the tool's per-image function.
    - The CPU stages loop in one process each.
  - **Warm time per image, per stage:** the wall time of that image's call inside the loop.
    - For the solve, the first image's compile_seconds is taken out and counted as start-up.
    - Reported: median and p90 over the 80 per stage, and the per-image total (the sum of stages).
  - **One-time start-up cost per stage,** reported separately: the process's wall time minus the sum of its per-image
    calls. It covers imports, model loading and, for the solve, the compile.
  - **Check, reported only:** every pre-solve output equals the per-image runner's
    (training/outputs/phase7m/M/e2e_cfg3/<stem>/) bitwise. The solve is within max |Δ log R| ≤ 1e-3 of the 20k
    snapshot.
  - GPU jobs run alone; CPU is capped at taskset 0–3.
- **3. Determinism:**
  - The 80 are solved twice at cap 20,000, in two separate processes: A = the batch-mode solve, B = a second
    batch-mode solve-only run on the same bundles.
  - **Reported:**
    - the largest |Δ log R| between A and B over all pixels of all 80, and its median over images;
    - the number of graded pairs whose pass/fail call differs between A and B, at τ\* and at τ 0.10. Pairs are
      counted from the grader's rows (not used in the loss, eligible in both). Train and val are reported separately,
      over the pairs eligible.
  - Both results go into methods_optimum.md.
- **4. Detector caches:**
  - For the 25 images whose saved raw step-detector file differs from the runner's: which arrays are only in one file,
    whether every shared array is bitwise equal, and why (from the saved run records, file dates and the detector's
    code).
  - Also recorded: which arrays downstream code reads.
  - **From now on the runner's output is the canonical cache.** The canonical cache is the runner's per-image
    pre-solve outputs in training/outputs/phase7m/M/e2e_cfg3/<stem>/ (isd, det, probe, geom, export, regions,
    bundle_v1, rho, cscores, bundle).
    - A manifest (sorted relative path and SHA-256 per file) is written, and its SHA-256 is recorded in DECISIONS.md.
    - New work reads upstream inputs from it. The old per-set caches stay in place, read only.

## Phase 7m, Part L2 (owner, 2026-11-30; registered before running; runs after Part M)

- **First:**
  - **The taiwei_cui_084 excluded-strip check** (the "Follow-up" above: dark-end pixels in the strip, the dark
    region's inclusion and own anchor, the share left in R by class). It has run for the base. It is now run for
    configuration 3's optimum on configuration 3's loss inputs (tools/check084_groups.py material --config cfg3). The
    network is not part of it, since it was trained on the base.
  - **Where the two settings live.** Both are bundle settings, not loss settings:
    - the relaxation floor is the policy's weight.w_min (0.05). w = clip(T(R_i), w_min, 1), computed in
      edge_pipeline.policy.evaluate;
    - the excluded-strip width is the region builder's band_px (2). The band = dist_to(S2 crack pixels) ≤ band_px − 1
      (edge_pipeline.regions, the masks). band_px is used for nothing else.
    - So each is recomputed from the stored bundle values, with no full rebuild:
      - **w at floor f:** policy.evaluate on the bundle's stored graph (graph.EdgeGraph.from_arrays), with
        weight.w_min = f and a unit w_geom (geometry_term is false).
      - **band at width b:** regions.crack_pixels on the stored S2 ids, then policy.dist_to ≤ b − 1.
    - **Gate (all 80):** at f = 0.05 and b = 2 the recomputation equals the stored w and mask/band bitwise. Otherwise
      stop.
    - "Half" the strip is b = 1: the crack pixels only, a strip 2 px wide instead of 4.
- **The base:** configuration 3, at Part M's selected cap. Its solution is the iterations study's snapshot at that
  cap, which is registered as equal to a separate solve.
- **Stage 1:** floor f ∈ {0.05, 0.02} × strip b ∈ {2 (current), 1 (half)}.
  - That is the base plus three new configurations, each solved on all 80 as Part L solves (an_bg, λ_m 1, q 0.95,
    s 0.25, tolerance 1e-3, the selected cap).
  - Only w (from f) or the band mask (from b) differs from configuration 3's loss inputs.
- **Stage 2,** only if some stage-1 configuration lowers train Split at τ\* by at least 0.01 below the base: λ_m ∈
  {0.5, 2} at the best stage-1 setting (λ_m 1 is that stage-1 run).
- **Selection:**
  - The pick is the configuration with the lowest train Split at τ\* over stages 1–2. It must be at least 0.01 below
    the base.
  - It must be confirmed on val: the paired CI of Split(pick) − Split(base) at τ\* (paired_split_diff, 2000, rng 0)
    lies entirely below 0, both on all 20 val images and without taiwei_cui_084.
  - It is rejected if its Split at τ 0.10 is higher than the base's on train or on val.
  - If the pick fails any of these, nothing is selected and configuration 3 stays. The next configuration is not
    tried.
- **Reported per configuration:**
  - Split, and the shadow and material failure rates, at τ\* and 0.10: train, val, and val without
    taiwei_cui_084;
  - the median shadow step left in R and the median material step leaked into L, at τ 0.10 eligibility;
  - taiwei_cui_084's four pair groups separately: n, failures at τ\* and the median share of the step left in R.
- The test split stays untouched.

### Part L2 at the frozen cap (Part M ruling 1)

- **The selected cap is 20,000.** The base is configuration 3's 20k snapshot. Every new configuration is solved at
  cap 20,000.

### Part L2, addendum 1 (owner, 2026-12-01; registered before running): occlusion edges as material evidence

- **Configuration O:** configuration 3 plus the component of the Phase 8j combined edge bundle (Part 17), applied
  alone.
  - The component is the policy line `extra_material: occlusion`, from prep configs/phase8j/
    illum_only_regions_v1_band2-4_combined.yaml (commit d66d4e5).
- **What it changes,** from the code (policy.suppressed / effective_suppressed, aux_inputs.policy_aux,
  pipeline.build_regions, regions_v4 / regions_v5):
  - **The occlusion mask:** geom depth_edge_mask (DA3, network resolution), nearest-upsampled to full resolution.
  - **The subtraction:** the mask is added to the material raster of the subtraction. A step node (p_illum ≥ 0.5)
    within r_sub = 2 px of an occlusion pixel is suppressed, whatever its p_mat.
  - **Relaxation (w):** a suppressed node does not relax. Around step edges that coincide with occlusion edges, w
    returns from 0.05 toward 1.
  - **Region boundaries:** configuration 3's region builder reads the policy's relaxed set (out.relaxed), so the change
    reaches the regions too.
    - A boundary's step coverage (Γ pixels within 2 px of a relaxed node) feeds the attraction A.
    - Its step-evidenced length ℓ_s feeds the soft score term T = ℓ_s × logit.
    - Both shrink where step nodes coinciding with occlusions are suppressed. The merges, and so the regions and
      their band mask, can change near those edges.
  - **Answer:** both. Relaxation changes at step edges that coincide with occlusions. Region boundaries change
    wherever those suppressed nodes carried a boundary's step evidence.
  - The graph's labels are unchanged. The occlusion pixels do not become graph nodes.
- **How it differs from configuration 8 (the depth keep-split, δ 1.0, Phase 8e Part A):**
  - **Configuration 8:**
    - It changes only the regions, and it is on regions v1.
    - A candidate boundary becomes a keep-split (a cannot-link before the merge) when its contour's photometric
      shadow depth d_c (the median depth along n of the Q2 darkening points) differs from ρ by more than δ.
    - w is unchanged.
  - **Configuration O:**
    - It uses DA3's geometric occlusion mask, not the image's darkening depth.
    - It acts first on w, through the subtraction. It reaches configuration 3's regions only through the relaxed
      set.
    - It adds no cannot-link.
- **Build,** in the prep repository, on branch prep-7m-l2 from prep-8r 0f55e27.
  - **Amended twice before any build:**
    - First: a live prep session had moved the prep worktree to prep-8o, so its checkout is not switched.
    - Then, 2026-12-02: the owner rule of 2026-12-01 says new prep branches are cut from prep-8r and codebase-prep-8a
      stays idle.
  - **The branch** (configs and tool cherry-picked; the earlier cut is kept as tag prep-7m-l2-from-8o) lives in its
    own linked worktree, ../codebase-prep-l2.
    - It is wired as codebase-prep-8r is: the same 105 input symlinks.
    - Its edge_pipeline/outputs/ is a real folder whose children link to the shared prep outputs, read only. Its own
      outputs/phase7m_l2/ is real.
  - **The tool** imports that worktree's committed package, checked clean and descended from prep-8r first. It writes
    only to that worktree's outputs/phase7m_l2/.
  - **The edge_pipeline package** at prep-8r is file-identical to the recorded commit d66d4e5 and to this branch.
    This holds for the policy, pipeline, regions, regions_v4, regions_v5, aux_inputs, writer, config, adapters,
    h35sb and h35sb_glossy modules.
  - **The config:** configuration 3's config with the component's line added verbatim, as configs/phase7m_l2/.
  - **The tool:** tools/phase7m_l2_bundles.py. It uses configuration 3's build path (load the config, run the pipeline,
    write with created 2026-11-28T00:00:00) and 4 workers.
- **The usual gate, 80 / 80** (against prep outputs/phase8f/bundles/C/illum_only_regions_v3_soft_b4_g0.5):
  - **Control:** configuration 3 rebuilt by the same tool and commit equals the recorded configuration-3 content
    hashes on all 80. Otherwise nothing is solved.
  - **Round trip:** through bundle_reader with the env.lock hash.
  - **Byte-identical to configuration 3:** isd, w_geom_term and every graph/ and delta/ array.
  - **Allowed to differ (the intended change):** w, w_illum_term, mask/unresolved, region/\* and group_ids.
  - **Determinism by hash:** a second build in an independent pool gives equal content hashes, w SHA-256s and region
    SHA-256s.
- **Solve, selection and reporting** as for the other stage-1 configurations: cap 20,000, the same selection rule,
  and the same per-configuration report, including taiwei_cui_084's four pair groups.

### Part L2, addendum 2 (owner, 2026-12-01; registered before running): score swap, short-contour gating, glossy release

- **The contour score the frozen method uses:**
  - **What it is:** the Phase 8f v1 score (outputs/phase8f/score/model_v1_gbt.json, chosen in choice.json; the
    gradient-boosted trees model). The cache is outputs/phase8f/cscores, pinned by the config's score_cache_sha256.
  - **Its features:** the Phase 8e v1 pair features, computed at contour level from the contour's Q2 points
    (shadow_score.contour_features). They include the DA3 depth discontinuity dZ.
  - **Its fitting data:** the annotated shadow and lightness-like material pairs of the 60 train images, 5-fold by
    image (the 8e folds). A train image is scored by its out-of-fold model; val (and test) by the full train-fitted
    model.
- **a. Score swap (configuration S).** The frozen score is not the deployable Phase 8j score, so this configuration
  is built.
  - **The deployable Phase 8j score:**
    - Phase 8j Part 1 / Addendum 2, adopted base-plus: outputs/phase8j/score/bplus/model_8e+seg_gbt.json.
    - Its features are the 8e v1 features plus seg_bshare and seg_sides from SAM 2.1 base-plus masks.
    - It is fitted 5-fold by image on the 60 train images only, so train images keep out-of-fold scores and val gets
      the full model.
    - Its contour cache is outputs/phase8j/cscores (Part 6, the 8f cache format; thresholds.json `0aebb50f…`).
  - **Check before building:** the score's fitting record shows train images only. If it does not, the score is refit
    on train (8e trees, 8e folds), and its contour cache is rebuilt before building.
  - **The configuration:** configuration 3's config with score_cache_sha256 set to that cache's thresholds.json
    SHA-256, and the region builder's cache folder pointed at it (regions_v5.CSCORES, in the build process only). β 4
    and γ 0.5 are unchanged.
  - **What it changes:** only the soft score term T, so only the merges. w is unchanged.
  - **Gate allowed set:** region/\* and group_ids. w, w_illum_term and mask/unresolved must be identical.
  - **Flag:** SAM 2.1 base-plus would become a learned component of the method. The runner has no SAM stage, so it
    would need one.
- **b. Short-contour gating (configuration G).** The line `min_relax_len: 16`, from the combined config (d66d4e5;
  the field is from cac92b8).
  - **What it changes:** step nodes whose step contour is shorter than 16 px get a = 0, so they do not relax (w).
    They also leave the relaxed set, so configuration 3's boundaries lose that step evidence (regions).
  - **Gate allowed set:** as for configuration O.
- **c. Glossy release (configuration R).** The resolver entry `h35sb_glossy` (radius 8, τ 2.5, cache_sha256
  `a2dfa849…`) after h35sb, from the combined config.
  - **What it changes:**
    - On glossy images (the split's glossy_pool flag) only, it lowers p_mat to 0 at the material nodes that the
      loosened release frees.
    - Fewer step nodes are suppressed, so more relax (w).
    - affects_regions is false, so the region builder's graph is unchanged. Configuration 3's merger still reads the
      larger relaxed set (regions).
    - On non-glossy images every array equals configuration 3's.
  - **Gate:** the allowed set is configuration O's plus graph/ and delta/ arrays on glossy images. On non-glossy
    images, every array is byte-identical to configuration 3's except graph/meta.
    - Amended before any build: Phase 8j's B6 record (prep outputs/phase8j/bundles12.json) shows that the resolver's
      presence changes graph/meta, the graph's own record of its resolvers, on every image. It changed nothing else on
      its 63 non-glossy images.
- **Build, gate and determinism:** as in addendum 1, in the same prep branch and tool, with the components' recorded
  configs.
- **Selection:** the same rule as for the other stage-1 configurations.
- **Reporting:**
  - For every configuration (stage 1 and the base): all the registered rows.
  - The same rows separately for glossy and non-glossy images (glossy_pool), train and val.
  - taiwei_cui_084's four pair groups.
- **Stage 1 in all:** the base and seven new configurations, each solved on all 80 at cap 20,000:
  - (f, b) ∈ {(0.02, 2), (0.05, 1), (0.02, 1)};
  - O, S, G and R.

## Owner labels of the two annotation queues (2026-11-30; protocol recorded before any computation uses them)

- **Files.** The exports are in the prep worktree, read in place there. Byte copies are committed at
  edge_pipeline/data/labels/:
  - contours_8j_labels_yueren_2026-11-30.csv, from outputs/phase8j/annotation_queue/labels_yueren_2026-11-30.csv:
    200 hard step contours;
  - pairs_8m_labels_yueren_2026-11-30.csv, from outputs/phase8m/queue/labels_yueren_2026-11-30.csv: 150 distant
    lit / shadowed piece pairs.
  - Their SHA-256s are recorded in DECISIONS.md.
- **The queues and pages**, read in place:
  - the contour queue: phase8j/annotation_queue/queue.csv `03017083…`, page label.html `b5becd1b…`;
  - the pair queue: phase8m/queue/queue.csv `ba95e96e…`, key.csv `4262aea3…`, page label.html `b94127f3…`;
  - both pages were built by prep-8n tools/label_pages.py (284c564).
- **Annotator:** yueren, the owner. **Date:** 2026-11-30, from the file names.
- **Definitions shown on the pages,** verbatim from label_pages.py:
  - **Contours.** "Each crop shows the image (left) and the same view with the contour in red (right). Label the
    edge along the red contour."
    - material: "the surface's own colour or lightness changes across the edge";
    - shadow: "only the light changes, including shading of a face turned away from the light";
    - both: "a shadow edge running along a material edge";
    - unsure: "anything else (texture, foliage, glass, too small to tell)".
  - **Pairs.** "Each crop shows two pieces side by side, each outlined in magenta with its surroundings. Do the two
    outlined pieces belong to the same material?" The labels are same material, different material and unsure, with
    no further definitions. The note read: "Judge from colour, texture and context; ignore brightness, since one piece
    is shadowed by construction."
- **Blinding:**
  - **Shown per item:** the crop, a thumbnail of the whole image with the item marked, the image name and the item
    number. The contour crops had their 18-px header strip removed; it printed the rank and the score.
  - **Not shown:** any score, tier, ranking reason or linked / rejected status. The queue rows, scores included, are
    embedded in the page only so that Export can write them back; the page script never displays them. The pair page
    never read key.csv.
  - **[flag]** Items were shown in queue order. The contour queue is ordered by |logit| ascending, within its single
    tier, so an item's position carries some information about its score.
- **Validation:**
  - **Rows:** each export has the queue's rows, in the same order with the same item IDs (contours: rank, stem,
    contour_id; pairs: item, stem). Every other original column is verbatim, and only label and notes are filled.
  - **Labels:** each label is one of the queue's allowed values. Blanks are counted and reported.
- **"unsure" is excluded from every metric** and counted apart. In the contour metrics "both" is reported as its
  own class and kept out of the material-vs-shadow comparison.
- **Pairs, against key.csv** (decision linked = joined by the linker, near = rejected with distance
  1 < d ≤ 1.5 just past the join threshold, Phase 8m NEAR_MAX):
  - Per decision, the counts of same material, different material, unsure and blank.
  - Linked: the precision, same / (same + different).
  - Near: the share of same material (what loosening would gain) and of different material (what it would cost), over
    labelled pairs that are not unsure.
  - **CIs:** Wilson 95% intervals. Pairs from one image are not independent, so these intervals are optimistic;
    image counts are reported.
  - Near pairs are also split by key.csv's witnessed flag.
- **Contours:**
  - **The label breakdown by the queue's tier.** All 200 are tier 1: they relax under illum_only_regions_v1, and the
    queue's own score called them shadow-like (logit < 0).
  - **"The current score"** is the frozen method's contour score: edge_pipeline/outputs/phase8f/cscores, v1 GBT, the
    model fold-assigned for train images (out-of-fold), matched by (stem, contour_id). Its AUC is material (positive)
    against shadow. The CI is an image-cluster bootstrap: 2000 resamples of images, rng 0, percentile.
  - **Recall at the marks:** the share of material-labelled contours with logit ≥ the 1% and 5% thresholds in
    thresholds.json (2.356 and 1.320; the logits at 1% and 5% shadow false-positive rate on out-of-fold train
    pairs). Also the share of shadow-labelled contours at or above each mark.
  - **For reference only:** the same AUC with the queue's own score (prep outputs/phase8j/cscores, Phase 8j's
    adopted score, which ranked the queue).
  - **Selection caveat** (to be stated with every number): the queue holds only contours the queue's score called
    shadow-like, and ranks the least confident first. These numbers describe the score inside that slice, not over all
    contours. Recall at the marks is expected to be near 0 by construction.
- **No refit of the score.** The soft score merger is part of the frozen method, so a refit needs its own registered
  plan first.

## Detection headroom oracle on the frozen method (owner, 2026-12-01; registered before any run)

**Question (owner):** if the contour score were correct on the owner's labelled hard contours, how much would material
failure and Split improve, separately for clutter and non-clutter? Train images only; no val or test run. The frozen
edge detector and every configuration-3 default are unchanged. Code: `edge_pipeline/tools/oracle_headroom.py` (bundles,
wiring; edge env), `training/tools/oracle_headroom_solve.py` (solve: torch env; grading: grader env). Outputs:
`edge_pipeline/outputs/oracle_headroom/`, `training/outputs/oracle_headroom/`.

### Where configuration 3 reads the contour score (a fact about the code)

- The score reaches only the soft score merger's term: regions_v5.step_logit_term (called from regions.build when
  score_gamma ≠ 0) loads outputs/phase8f/cscores and gives each RAG row T = ℓ_s × logit.
- The relaxation does not read it. The relaxed set and w come from h35sb and the step-and-not-material rule, as Part
  L2 addendum 2 records for the score swap.
- **Hence, by construction:** merge-oracle = oracle-all and relax-oracle = frozen. Neither arm is run, and the two
  predictions registered with them are withdrawn (owner, 2026-12-01).

### Oracle contours, values, mask

- **Oracle contours:** the owner's blind labels, edge_pipeline/data/labels/contours_8j_labels_yueren_2026-11-30.csv
  (SHA-256 `58fb7298…`): material (84) and shadow (62) only. "both" and "unsure" are untouched.
  - Matched by (stem, contour_id) to the frozen cache's ids. These are cues.contours(step.raw) labels, the numbering
    step_logit_term votes with.
  - **Check:** each labelled contour's pixel bbox equals the CSV's bbox.
- **Override** (diagnostic only; default off; no method file is edited):
  - An oracle arm is configuration 3's config with score_cache_sha256 set to an oracle copy of the frozen cache. The
    copy is the frozen cache with the arm's labelled logits replaced: material by L_mat, shadow by L_sh. Its
    thresholds.json is updated only in npz_sha256.
  - regions_v5.CSCORES points at that copy in the build process only (Part L2's configuration-S mechanism).
  - Every other contour, and every other image, reads the frozen logits.
- **Oracle values (registered reading):** L_mat and L_sh = the highest and lowest logits in the frozen cache over all
  contours of the 60 train images.
  - **Check:** reported against the logit distribution over all train contours, i.e. the soft term per unit of
    step-evidenced length. If either extreme lies more than 3 IQR beyond the nearest quartile (above Q3 + 3·IQR or
    below Q1 − 3·IQR), both are replaced by the 1st / 99th percentiles. Both pairs are reported.
  - **Also reported:** the soft term T = ℓ_s × logit of the labelled contours' rows at each candidate pair, against
    the distribution of T over all train RAG rows that carry a term.
- **Oracle mask:** the labelled contour's pixels dilated by 1 px, the excluded strip's half-width (band_px 2: the
  strip is within 1 px of a region boundary). It is used for coverage only; the override acts per contour id.

### Arms and clutter

- **Arms (the registered full run):**
  - frozen;
  - oracle-non-clutter (the override on non-cluttered labelled contours only);
  - oracle-clutter (on cluttered ones only);
  - oracle-all.
- **Clutter:** the registered proxy, prep-8o commit 18e0c6e (METRICS.md Phase 8o Part 2b) as is: the mean of step.raw
  over pixels 2 < d ≤ 10 px from the contour; cluttered = ≥ the 90th percentile over the 200 labelled contours and
  > 0 (primary decile). The values are read from prep outputs/phase8o/labelled_scores.csv (SHA-256 `fe26af35…`, as
  recorded in the Phase 8o DECISIONS entry), column cluttered_primary.
- **Images:** the 48 train images holding a labelled contour. On images with no oracle contour of an arm, that arm's
  bundle must equal configuration 3's byte for byte (a check).
- **Solve:** an_bg, q 0.95, λ_m 1, δ 1e-4, η 1e-6, s 0.25, tolerance pd_solver.TOL, cap 20,000 (the DECISIONS.md cap
  ruling), no alternation. Loss inputs from each arm's bundle (phase7m_L.read).
  - **The frozen arm is solved fresh** on the same path, so every arm goes through one solver code path.
  - **Noise floor:** the GPU solve is not deterministic, and Part M's determinism check has not run. Pair flips
    between the fresh frozen solve and configuration 3's 20k snapshot (training/outputs/phase7m/M/iters_cfg3/
    cap_20000) are reported as the floor. So are flips on images whose arm bundle equals configuration 3's.

### Steps

1. **Wiring check, on 1 train image** (the image with the most labelled material + shadow contours; ties by stem):
   - an overlay PNG of the oracle masks on configuration 3's step contours and region boundaries;
   - per RAG row reading a labelled contour: T and the merge decision (are both units in one final region?), frozen
     against oracle-all;
   - **Stop condition (owner's replacement):** the override reaches the merger (T differs, frozen against oracle-all,
     on every row reading a labelled contour whose logit changed, and on no other row), and the relaxed set and w are
     byte-identical between the frozen and oracle-all bundles (w, w_illum_term, mask/unresolved, and the policy's
     relaxed raster). Otherwise stop and report.
   - **Mask match, on all 146 oracle contours:** per contour, the fraction of its pixels within 1 px of a Γ pixel of
     a RAG row whose soft term reads that contour (the row's majority vote is that contour, and ℓ_s > 0). **If the
     median is below 90%, stop and report before widening.**
   - The oracle values and their check (above).
2. **Coverage:** grader pairs whose straight A–B segment (sampled every 0.5 px, rounded) hits an oracle mask.
   Reported by pair type, by clutter bin (the bin of the contour hit; "both" if both), and by frozen pass/fail at
   τ\* 0.30. Here "frozen" is the 20k snapshot, because this step precedes the runs; it is re-reported from the fresh
   frozen solve in step 4.
   - **If fewer than 10 failing material pairs are crossed, stop and report.**
3. **Smoke test:** frozen against oracle-all on the 3 train images with the most crossed failing material pairs (ties
   by stem). Per image: material and shadow failure rates and full leaks (grader bin_wide "full_leak" on a failing
   eligible m pair).
   - **If nothing moves on all 3, stop and report.** "Moves" = some material or shadow pair changes pass/fail at τ\*
     or τ 0.10.
   - **The relaxation-decision arm runs here** (below).
4. **Full run:** all four arms on the 48. Per arm, at τ\* and τ 0.10:
   - material failure (ER_m), shadow failure (ER_i), Split = mean(ER_i, ER_m), and the full-leak count;
   - on all pairs of the 48, on crossed pairs, on the 42's and the 38's images separately;
   - ratio-of-sums with 95% image-bootstrap CIs (2000 resamples, rng 0), and the paired arm − frozen difference with
     its CI;
   - coverage re-reported against the fresh frozen solve.
   - **Headroom** = oracle arm − frozen, in material failure rate and Split, at τ\* 0.30 and τ 0.10.

### Decision rule (verbatim)

A bin has DETECTION HEADROOM if its oracle arm lowers Split at τ\* by ≥ 0.02 on the train images it touches, or fixes
≥ 20% of the crossed failing material pairs. Otherwise NO HEADROOM.

- **Readings:**
  - "a bin" = clutter (arm oracle-clutter) and non-clutter (arm oracle-non-clutter);
  - "the train images it touches" = the images holding at least one oracle contour of that bin;
  - "lowers Split at τ\* by ≥ 0.02" = frozen Split − arm Split ≥ 0.02 on those images (point estimates, fresh frozen
    solve);
  - "crossed failing material pairs" = eligible m pairs whose segment hits that bin's oracle mask and that fail under
    the fresh frozen solve at τ\*; "fixes" = they pass under the arm.

### Relaxation-decision arm (owner; smoke test only; registered before running)

- **Definition:**
  - Material-labelled contours are removed from the relaxed set: their step nodes get a = 0.
  - w is recomputed by the policy's own path (illum_R on the same path, transfer, clip with w_min), so their pixels
    return to the value non-relaxed pixels take there: 1 unless another relaxed node is in range.
  - Shadow-labelled contours are unchanged.
  - The merger reads the frozen relaxed set (frozen step-evidenced length), so the region arrays are configuration
    3's own.
  - **Gate before use:** the same path with no change reproduces the bundle's w byte for byte.
- **Prediction, verbatim:** across the 3 smoke-test images, no full leak is fixed or created and at most one material
  pair flips outcome at τ\* = 0.30.
- **Gate:** if the prediction fails, stop and report. A full run needs its own registration.
- **Run** on the same 3 images, compared with the fresh frozen solve, as frozen against oracle-all is. All pair flips,
  material and shadow, are reported per image, with the noise floor.

### Addendum 1 (owner, 2026-12-01; registered after step 1 had started, before step 2 and before any smoke run)

- **Decision confirmed:** option 1, the merger-only oracle, as registered above. Main checkout, GPU, train only.
- **Coverage, added (step 2):** per labelled material contour, the fraction of its length inside a single S1 unit.
  - A contour pixel is inside a single S1 unit iff every pixel within 1 px of it (its 3 × 3 neighbourhood, the
    oracle mask's reach) is in one S1 unit of configuration 3's region/s1_units, i.e. no S1 boundary is within 1 px.
  - Reported: the count of material contours with ≥ 50% of their length inside a single unit, by clutter bin, with
    the distribution of the fraction.
  - These contours are out of the merger oracle's reach: no merge decision can separate the two sides of an edge
    inside one unit (Phase 8q: about 37% of lightness-like false merges, weighted, sit inside one S1 unit). This is
    stated next to the merger headroom.
- **Part 1 reading behind Part 3 (code facts):**
  - S1 has no appearance test. It is a marker watershed on f = max(fine_D / 2, r4 / ln 1.4), where r4 is the σ 4
    log-luma step response.
  - D_μ (the merger's s_uv) is the ISD-projected in-plane log-RGB gap minus α|d∥|. It is near-blind to
    lightness-like steps, is fixed per unit pair, and has no size cap.

### Addendum 1, Part 3: smoke-test-only S1 arms (registered before running)

- **S1-split oracle** (diagnostic; default off; no method file edited):
  - In the build process only, the region builder's S1 units (regions.load_s1's output) are replaced by a split
    copy. Everything else is configuration 3's: the frozen score cache, merger and solver.
  - **The split:** every S1 unit crossed by a material-labelled contour's oracle mask (the contour dilated by 1 px,
    as above) is split into the 4-connected components of the unit minus the mask.
  - **Mask pixels** of the unit are reassigned to an adjacent component with the nearest mean:
    - layer by layer, by 4-adjacency outward from the unit-minus-mask pixels;
    - each mask pixel takes, among the components already holding one of its 4-neighbours in the unit, the one whose
      mean full log RGB (over its valid non-mask pixels) is nearest in Euclidean distance to the pixel's log RGB;
    - ties go to the smaller component id.
  - **Reading (mine):** full log RGB, not D_μ's space, because D_μ is near-blind to the lightness steps this oracle
    targets.
  - **Ids:** the largest component keeps the unit's id (ties: the lowest first pixel index), and the others get new
    ids K + 1, K + 2, … in the order of units, then components. Uncrossed units keep their ids. A unit wholly inside
    the mask is unchanged.
  - Shadow-labelled contours are untouched.
  - Images with no material-labelled contour: the bundle must equal configuration 3's byte for byte.
  - **Gate:** w, w_illum_term, mask/unresolved and the relaxed set are byte-identical to configuration 3's. Only
    region/\* and group_ids may differ.
- **S1-split plus merger oracle:** the same split units, with the oracle-all score cache.
- **Arms on the 3 smoke images:** frozen (fresh solve), oracle-all, the relaxation-decision arm (with its prediction,
  above), S1-split, and S1-split plus merger. Same solver and cap.
- **Reported:** per image, every pair flip, material and shadow, at τ\* and τ 0.10, frozen against each arm; full leaks
  fixed or created; material and shadow failure rates; and the noise floor.
- **Gates:** stop and report if the relaxation arm fails its prediction, or if neither S1 arm moves any material pair
  (a pass/fail change at τ\* or 0.10) or any full leak.
- A full run of any of these arms needs its own registration, with the same headroom rule as the merger arms.

### Addendum 2 (owner, 2026-12-01; registered after the step-1 stop, before computing): coverage breakdown, then the smoke test

- **Order:** the coverage breakdown (no solve), then the smoke test as registered, then stop. No full run.
- **After the step-1 stop** (mask-match median 0.48 < 0.90):
  - the smoke test runs with the 1 px mask as registered;
  - the merger oracle acts on the reached length only;
  - a full run waits for a new registration.
- **Coverage breakdown** (`edge_pipeline/tools/oracle_headroom.py breakdown`): every pixel of each of the 146 oracle
  contours (cues.contours(step.raw) labels; length = pixel count, as the queue's length_px) takes the first category
  that applies, in this order:
  1. **reached:** within 1 px of a Γ pixel of a RAG row whose soft term reads this contour (row vote = this contour,
     ℓ_s > 0), as measured in step 1;
  2. **misvoted, labelled:** within 1 px of a Γ pixel of a scored row (vote > 0, ℓ_s > 0) that reads another
     labelled contour (any of the 200, whatever its label);
  3. **misvoted, unlabelled:** the same, for a row reading an unlabelled contour;
  4. **unscored:** within 1 px of a Γ pixel of a row the merger does not score (no vote, or ℓ_s = 0);
  5. **offset:** the two side pixels lie in different S1 units, but no Γ pixel is within 1 px;
  6. **interior:** the two side pixels lie in the same S1 unit;
  7. **undetermined:** a side pixel falls outside the image.
- **Definitions:**
  - Γ pixels are regions.gamma_triples' (the lower-id side of each 4-adjacent S1 crack), as the merger uses them.
    "Within 1 px" is Euclidean distance ≤ 1.
  - **Side pixels:** p ± 2·n̂, rounded, where n̂ is the contour's normal from the structure tensor of its own mask
    (walkthrough.orient_map, σ 1, ρ 2; orientation mod π, as the walkthrough uses it).
  - S1 units are configuration 3's region/s1_units.
  - **Reading (mine):** the owner listed the categories without a precedence. The order above puts the merger's own
    boundaries first, so that "interior" and "offset" mean no boundary is within 1 px; a pixel the merger can reach
    is never also counted as unreachable.
- **Gate:** each contour's reached share equals its step-1 frac_matched (wiring.json) exactly.
- **Reported:**
  - each category's share of total length (pooled pixels), by label × clutter bin (primary decile), for the 42's and
    the 38's images separately, and overall;
  - the category split of the 45 contours with no scored row;
  - addendum 1's S1 item (material contours with ≥ 50% of their length inside one S1 unit), which is unchanged.
- **Then the smoke test, as registered:**
  - step 2's pair coverage (the snapshot) and its gate (fewer than 10 crossed failing material pairs: stop);
  - the 3 images with the most crossed failing material pairs;
  - arms frozen (fresh), oracle-all, the relaxation-decision oracle, S1-split, and S1-split plus merger;
  - the same gates and predictions; every pair flip, material and shadow, and every full-leak change, per image,
    against frozen; and the noise floor (fresh frozen against the snapshot).

### Detection headroom oracle, Part A (grader-pair source; owner, 2026-12-01; registered before computing)

**Header for every report and output:** DIAGNOSTIC UPPER BOUND. The oracle source is the grader's own annotations,
so this can never feed selection or stand in for a method result.

- **Pairs:** grader material pairs (kind m) that fail at τ\* 0.30, eligible, under the widened rule, under
  configuration 3's 20k snapshot (the frozen per-image optimum at cap 20,000, training/outputs/phase7m/M/
  iters_cfg3/cap_20000), on all 60 train images.
  - Also the 48-image subset, the labelled images.
  - The same at τ 0.10, and the same split for passing material pairs, for comparison.
  - Pairs used in the loss are excluded, as in Part L grading.
- **Endpoints:** the grader's own endpoint pixels (ax, ay) and (bx, by), as the grader's own region test reads them
  (metrics/core/pair_metrics.py:91).
- **Classes:**
  - **S1-internal:** both endpoints in the same S1 unit (configuration 3's region/s1_units);
  - **merger join:** different S1 units, same final region (configuration 3's group_ids, the regions the solver
    reads);
  - **not a merge:** different final regions.
  - **Check:** group_ids and region/s2 are the same partition on every image.
- **Lightness-like:** the Phase 5 definition, joined by pair id ("t=" + t) to Phase 5's per-pair Study 1 class
  (outputs/sizing/records.json, whose definition Phase 8q gate A reproduced). Every grader m pair must join.
- **Reported:**
  - counts and shares per class, at τ\* and at τ 0.10;
  - the lightness-like share in each class;
  - all 60, the 48, the 42's and the 38's train images separately.
- **Gate (verbatim):** Part B runs only if S1-internal plus merger join is ≥ 30% of failing material pairs at τ\*.
  Otherwise stop and report.
  - **Reading (mine):** the gate reads all 60 train images, as counts.

### Detection headroom oracle, Part B (grader-pair source; smoke test only; registered after Part A's gate passed, before running)

**Header for every report and output:** DIAGNOSTIC UPPER BOUND. The oracle source is the grader's own annotations,
so this can never feed selection or stand in for a method result.

- **Part A's gate:** S1-internal plus merger join = 435 of 851 failing material pairs at τ\* (0.511 ≥ 0.30), so this
  part runs.
- **Images:** the 3 train images with the most Part A failing material pairs in those two classes, ties by stem:
  baskar_akilan_047, acharya_mrudula_076, taiwei_cui_097.
- **Targeted pairs:** those pairs, i.e. failing at τ\* under the snapshot and S1-internal or merger join.
- **Arms** (diagnostic flags, default off; build-process hooks only, no method file edited):
  - **merge-veto:**
    - In configuration 3's GAEC (regions.merge_gaec, replaced in the build process by a copy with a veto check), a
      contraction is refused whenever the merged region would contain both endpoint units of any failing material
      pair at τ\* on the image (Part A's set, every class).
    - A refused edge stays out until its regions change, when it is checked again on its next pop.
    - Pairs whose endpoints share an S1 unit cannot be vetoed. They are counted.
    - **Check:** the copy with an empty veto set reproduces configuration 3's bundle byte for byte on the 3 images.
  - **S1-marker:** for each S1-internal targeted pair, the unit holding both endpoints is re-flooded with forced
    markers at the two endpoints; the merger then runs as frozen.
    - Each marker is the grader endpoint's disc (radius ar / br) within the unit.
    - The flood is a 4-connected priority flood on the cached S1 surface f (outputs/regions/surface, the surface S1
      floods, ridges included), restricted to the unit, ties in insertion order.
    - Several S1-internal pairs in one unit share one re-flood with all their markers. Where discs overlap, the earlier
      pair's marker keeps the pixel.
    - **Reading (mine):** the unit's original marker is not kept, because the markers are not cached and scikit-image
      is not in this env. So a unit with one pair becomes exactly two units, split along f's watershed between the
      endpoints.
    - The largest new unit keeps the unit's id, and the others get K + 1, … (as the S1-split arm).
  - **both:** the S1-marker units, then merge-veto on them. After the split, an S1-internal pair's endpoints lie in
    different units, so it becomes vetoable.
- **Gate on the bundles:** only region/\* and group_ids may differ from configuration 3's. w, w_illum_term and
  mask/unresolved must be byte-identical.
- **Solves:** frozen (fresh) and the three arms on the 3 images, same solver, cap 20,000.
- **Prediction (verbatim):** S1-marker alone fixes < 25% of the S1-internal failing pairs (the lightness-blind merger
  re-joins the split); both fixes ≥ 50% of all targeted pairs.
  - "Fixes" = a targeted pair passes at τ\* under the arm.
  - The fresh frozen solve's own passes among the targeted pairs are reported as the noise floor.
- **Reported per image:**
  - targeted pairs fixed;
  - every pair flip, material and shadow, at τ\* and τ 0.10, against the fresh frozen solve;
  - full-leak changes;
  - Split at τ\* and 0.10.
- **Then stop and report. No full run.**

### Detection headroom oracle, Part C: why separated pairs still fail (owner, 2026-12-01; registered before computing)

**Header for every report and output:** DIAGNOSTIC UPPER BOUND. The oracle source is the grader's own annotations,
so this can never feed selection or stand in for a method result.

- **Code facts behind this part** (configuration 3's solve, an_bg; cited in the DECISIONS entry):
  - **Start:** x = 0, so log L = 0 and R = log I at every pixel; c starts at each region's q-quantile of ℓI.
  - **Hence the owner's "flat-L start" arm is the existing solve, by construction.** It is not run, and the L step
    across every pair at initialisation is 0.
- **Pairs:** every material pair failing at τ\* under the snapshot on the 3 Part B images (Part A's set: targeted and
  not-a-merge; 61, 96 and 37 pairs). The fresh frozen solve has the same outcomes. They are split per image into
  fixed and still failing under "both", and by Part A class.
- **Inspection of the existing solves** (frozen and "both"; no new solve):
  - **Relaxed share:** the fraction of the pixels within 2 px of the A–B segment (walkthrough.band_pixels, tol 2)
    with w < 0.5 (the harness's relaxed set Z_w). The mean w there is also reported. w is configuration 3's, the
    same in both arms.
  - **Where the L step sits:** log L = x₀·n + x₁·g, sampled every 0.5 px along A–B (rounded pixels). Its total
    variation is TV = Σ ‖Δ log L‖ over consecutive samples.
    - "on relaxed" if ≥ 80% of TV falls on increments whose two samples are both relaxed (w < 0.5);
    - "on unrelaxed" if ≥ 80% falls on increments with neither relaxed;
    - otherwise "spread".
    - The 80% is my threshold.
  - **L step across the pair:** the grader's own ‖ΔℓL‖ (rec nL) at 20,000 iterations, with ‖ΔℓI‖ and α. It is 0 at
    initialisation, by the start above.
  - **Floating island:** an endpoint's region (group_ids of that arm) is an island iff every pixel of it that is
    4-adjacent to another region has w < 0.5. The fraction is also reported.
- **Un-relax oracle** (smoke, the 3 images):
  - "both"'s regions, eligibility and n, with w = 1, the non-relaxed value, on every pixel with w < 1 within 2 px of
    the A–B segment of each Part A failing material pair. Everything else is as "both".
  - The pixel count changed is reported per image.
  - Same solver and cap; no other change.
- **Reported, as competing hypotheses only (no gate):**
  - "relaxation cuts the tie": un-relax fixes ≥ 50% of the failing material pairs;
  - "the start holds the step": not testable by the flat-L arm, which equals the existing solve.
- **Per image and per Part A class:**
  - pairs fixed (against frozen and against "both");
  - every flip, material and shadow, at τ\* and 0.10;
  - full-leak changes;
  - Split at τ\* and 0.10;
  - pixels changed by the un-relax mask.
- **Then stop and report.**

### Detection headroom oracle, Part D: impure regions (owner, 2026-12-01; registered before computing)

**Header for every report and output:** DIAGNOSTIC UPPER BOUND. The oracle source is the grader's own annotations,
so this can never feed selection or stand in for a method result. The no-merge arm alone uses no grader input.

- **Not run (owner):** whole-contour un-relax and a higher cap.
- **Code fact behind this part:**
  - The material term is pinball(log R − c) with q 0.95: R below its region's anchor costs 0.05 per unit, above it
    0.95.
  - Smoothness costs N·w/Wsum per link per unit step: 0.45–0.59 at w = 1 and 0.023–0.029 at w = 0.05 on the 3
    images.
- **Step 1, purity check on the existing solves (no solve):**
  - **Pairs:** every eligible material pair at τ\* on the 3 images, failing and passing. Arms: frozen (fresh) and
    "both". For each endpoint (grader pixel (ax, ay) / (bx, by)):
    - **unit:** the S1 unit at the endpoint pixel (configuration 3's region/s1_units for frozen; "both"'s split
      units for "both");
    - **region:** that arm's group_ids at the endpoint; its c = the solved anchor (the run's saved c, the region's row
      in sorted-region order).
  - **Impurity gap:** g·c_region − the 0.95-quantile of g·log I over the endpoint unit's eligible pixels (all its
    valid pixels if none are eligible), with g = (1, 1, 1)/√3, the grey component.
  - **Predicted L step:** max(gap_dark, 0) − max(gap_light, 0).
    - The darker endpoint has the lower median g·log I over its disc (radius ar / br).
    - Observed L step: g·(log L_light − log L_dark), with log L the arm's solution, as disc means.
    - The correlation of the two (Pearson and Spearman), per image and pooled.
  - **Brighter unit in the region:** whether the endpoint's region holds a unit whose 0.95-quantile of g·log I
    exceeds the endpoint unit's by more than 0.30.
  - **Reported:**
    - the share of failing and of passing pairs with impurity gap > 0.30 at either endpoint;
    - the share with a brighter unit in either endpoint's region;
    - the correlation; per image, for frozen and for "both".
  - **The 60:** configuration 3's 20k snapshots (x and c) exist for all 60 train images, so the same is computed
    for Part A's 851 failing pairs and the 688 passing ones (frozen only), by Part A class.
- **Step 2, smoke arms on the same 3 images:**
  - **isolate oracle:** "both"'s regions, with each Part A failing material pair's two endpoint units (the units
    under "both") given region ids of their own (one new id per distinct unit).
    - A pair whose endpoints share a unit gets one isolated region, and is counted.
    - Anchors start as usual (the region q-quantile).
    - Everything else is as "both": w, n, and eligibility (the band is still "both"'s, from its s2).
  - **no-merge configuration (no grader input):** regions = configuration 3's S1 units. w, n and eligibility are
    configuration 3's: the band is still from configuration 3's s2, and the small mask is unchanged.
  - Same solver, cap 20,000.
  - **Prediction (verbatim):** isolate fixes ≥ 50% of the 194 failing material pairs. "Fixes" = passes at τ\*.
  - **No-merge is report only:** material and shadow failure, and Split at τ\* and 0.10.
  - **Reported per image and per Part A class:** pairs fixed, every flip (material and shadow, τ\* and 0.10) against
    frozen, and full-leak changes.
- **Then stop and report.**

### Part D, amendment 1 (owner, 2026-12-01; registered before computing these items; Part D's two arms were already solving)

- **|N| (reading, mine; flagged):** "the grey component of the image's lit-dark depth" = |ρ_K1| · (n_med · g).
  - ρ_K1 is Phase 8d's label-free per-image shadow depth along the ISD: the deeper GMM component of the darkening
    contour points' pair-scale steps (outputs/phase8d_rev/rho/<stem>.json, the cache configuration 3's builder itself
    loads, regions_v4.load_rho).
  - n_med is the image's median unit ISD from the same record, and g = (1, 1, 1)/√3.
  - Phase 8p's lit-dark pairs are grader annotations, so they are not used: the arms must take no grader input.
- **Step 1, added: anchor composition** (frozen, configuration 3's 20k snapshot / fresh frozen, which agree), for
  each failing material pair's darker endpoint (as in Part D):
  - **The region's top 5%:** the region's eligible pixels with g·log I ≥ their 0.95-quantile, and the S1 units they
    lie in.
  - **Class** (first that applies; the gap is the darker endpoint's Part D impurity gap):
    1. **pure:** gap ≤ 0.30;
    2. **range-separable:** gap > |N| + 0.30;
    3. **small-unit set:** more than half of the top-5% pixels come from units under 256 px;
    4. **ambiguous:** the rest (0.30 < gap ≤ |N| + 0.30, top 5% mostly from large units).
    - **Reading (mine):** the owner gave no precedence. This order keeps the classes disjoint. The small-unit flag is
      also reported on every pair, whatever its class.
  - **Glossy flag:** the split's glossy_pool field.
  - **Reported:** shares per image and per Part A class, on the 3 images, and on all 60 (snapshot, Part A's 851).
- **Step 2, added arms** (no grader input; **report header: CONFIGURATION, NOT ORACLE**; on the same 3 images; same
  solver and cap):
  - **range split:** on configuration 3's regions, per region, lit level = the 0.95-quantile of g·log I over the
    region's eligible pixels. Every S1 unit whose own 0.95-quantile (eligible pixels, else all valid ones) is below
    lit level − (|N| + 0.30) becomes its own region. One pass. w, n and eligibility are configuration 3's.
  - **large-unit anchor:** S1 units under 256 px are excluded from the material term (removed from the eligible set,
    so they also leave the anchors). Everything else is frozen.
  - **Predictions (verbatim):** range split fixes ≥ 70% of the pairs classed range-separable; large-unit anchor fixes
    ≥ 70% of the pairs classed small-unit set.
    - "Fixes" = passes at τ\*. The denominators are the 3 images' failing pairs in that class (step 1's classes).
  - **Also reported:** every shadow and material flip, full-leak changes, and Split at τ\* and 0.10 against frozen,
    so the dappled-light risk shows; per image and per Part A class.

### Detection headroom oracle, Part E: is the leak what the loss wants, a solver state, or a near-tie? (owner, 2026-12-01; registered before computing)

**Header for every report and output:** step 1 is DIAGNOSTIC (grader pairs choose the pairs audited). Step 2's arms
are CONFIGURATION, NOT ORACLE: they take no grader input, and grader pairs only evaluate them.

- **Step 1, energy audit on the existing solves** (frozen and no-merge; no new solve):
  - **Energy:** the solver's own objective, in its N·P units (pd_param.ParamProblem, float64 on CPU, the run's own
    loss inputs), split into its terms:
    - S, the Charbonnier term;
    - λM, the pinball term;
    - NδQ, the quadratic term;
    - NηE, the coefficient ridge.
    - The solved state is the run's saved x and c (ct = c·√N_r).
  - **Pairs:** the Part A failing material pairs on the 3 images (194). The darker endpoint is the one with the lower
    median g·log I over its disc.
  - **Leak basin:** the 4-connected component, containing the darker endpoint's pixel, of the pixels in the darker
    endpoint's region (that arm's regions) where g·log L < g·log L_light − 0.15.
    - g·log L_light is the mean over the lighter endpoint's disc.
    - An empty basin (the endpoint pixel does not qualify) is class "no basin".
  - **Alternative state:** on the basin, log L is raised by d = g·(log L_light − log L_dark) (disc means), the
    observed L step, as b += d (the grey coefficient: log L = a·n + b·g).
    - R follows. Each region the basin touches has its c reset to the 0.95-quantile of its new log R over its
      eligible pixels, per channel (loss.region_order_stat, the solver's rule). Every other region keeps its solved c.
    - A pair with d ≤ 0 is class "no leak step".
  - **ΔE** = alternative − solved, per term and in total, against the solve's absolute duality gap G = gap_rel·|NP|
    (pd_param.gap_tight's definition, the run's recorded gap_rel):
    - loss prefers leak: ΔE > G;
    - solver state: ΔE < −G;
    - near-tie: |ΔE| ≤ G.
  - **Reported:** shares per image, frozen against no-merge; the per-term ΔE medians per class.
- **Step 2, smoke arms** (3 images; configuration 3's regions, n and eligibility; same solver and cap):
  - **no relaxation:** w = 1 at every pixel;
  - **median anchor:** pinball q = 0.5 (the solver's q, which also sets the anchor's start);
  - **both:** w = 1 and q = 0.5.
  - **Competing hypotheses (report only):** no relaxation fixes ≥ 50% of the 194 failing material pairs; the median
    anchor fixes ≥ 50%. "Fixes" = passes at τ\*.
  - **Reported per image:** material and shadow failure; every flip at τ\* and 0.10 against frozen; full-leak
    changes; Split at τ\* and 0.10.
- **Then stop and report.**

### Detection headroom oracle, Part F: tie-breaker on region boundaries (owner, 2026-12-01; registered before running)

**Header for every report and output:** CONFIGURATION, NOT ORACLE. The arms take no grader input; grader pairs only
evaluate them. Smoke test only, on the 3 Part B images.

- **Tested reading (owner):** impure regions make the leak optimal, and boundaries between separate regions are a
  near-tie.
- **Tie-breaker:** every 4-neighbour link whose two pixels lie in different regions (the arm's group ids) gets link
  weight 1. Every link inside a region keeps min(w_p, w_q), configuration 3's rule. Everything else is frozen.
  - **Mechanism (diagnostic; no file edited):** in the solve process only, after pd_param.ParamProblem is built, its
    link weights wx and wy are overridden on both the float32 and float64 problems.
  - The quantities the constructor derives from them are then recomputed by the constructor's own expressions:
    Wsum = Σ links, ax / ay = N·w/Wsum, kq = 2Nδ/Wsum, and L_f (pd_param.py:56-79).
  - The number of links changed (cross-region links with min(w) < 1) is reported per image.
- **Arms:**
  - **frozen + tie-breaker:** configuration 3's regions and w;
  - **range split + tie-breaker:** Part D's range-split regions (the same definition and the same files), with
    configuration 3's w and eligibility.
- **Predictions (verbatim):**
  - range split + tie-breaker fixes ≥ 70% of the 29 range-separable failing pairs;
  - frozen + tie-breaker fixes ≤ 10% of the merger-join failing pairs.
  - "Fixes" = passes at τ\*. The classes are Part D amendment 1's (range-separable: 29) and Part A's (merger join: 125).
- **Reported per image** (against frozen):
  - material and shadow failure, every flip at τ\* and 0.10, full-leak changes, Split at τ\* and 0.10;
  - for each fixed pair, its Part E energy-audit class under frozen;
  - the links changed.
- **Then stop and report.**

## SAM object regions: a method candidate (owner, 2026-12-01; registered before any run)

**Header for every report and output:** CONFIGURATION, NOT ORACLE. It is a method candidate on top of configuration
3; grader pairs and labels only evaluate it and gate it. The frozen edge detector is not edited. Code:
`edge_pipeline/tools/sam_regions.py`, `edge_pipeline/tools/sam_dump.py`, `training/tools/sam_regions_solve.py`.
Outputs: `edge_pipeline/outputs/sam_regions/`, `training/outputs/sam_regions/`.

### The object partition

- **Masks:** the existing SAM 2.1 base-plus masks of the Phase 8j features (prep outputs/phase8j/sam_bplus, made by
  tools/phase8i_sam.py, facebook/sam2.1-hiera-base-plus @ b7320756).
  - Its settings: a 32 × 32 point grid; predicted IoU ≥ 0.8; stability ≥ 0.92; box NMS at 0.7; masks ≥ 100 px.
  - Its cache keeps only the painted label map, in which each pixel carries the smallest kept mask covering it.
- **Reading (mine), the stability threshold:** "the generator's default threshold" = that generator's own registered
  value, 0.92. Every kept mask already meets it.
  - Also reported: how many masks a 0.95 threshold (the SAM library generator's default) would remove.
- **Re-dump:** each mask's full area cannot be read from the label map, so the same generator is run again on the same
  8-bit PNGs (prep outputs/phase8i/sam/png). It uses the same code path (sam_dump.py copies phase8i_sam.run, line for
  line) and the same model on CPU, and also saves each kept mask (packed bits), its area, IoU score and stability.
  - **Gate:** the re-dump's painted label map equals the cached label map byte for byte on every image. A mismatch
    stops.
- **Partition at floor A** (as a fraction of H·W): each pixel goes to the smallest kept mask containing it whose area
  is ≥ A. A pixel in no such mask belongs to no object (label 0).
  - Object-partition boundary pixels: pixels with a 4-neighbour of a different label, label 0 included.

### Step 0: gate before any solve

- **(a)** Overlays of the partition (each floor) on baskar_akilan_047, acharya_mrudula_076 and taiwei_cui_097, with
  the grader's material and shadow pairs drawn on top.
- **(b)** On the owner's labelled contours (material and shadow only; cues.contours(step.raw) pixels): the fraction of
  material and of shadow contour length (pooled pixels) within 2 px of an object-partition boundary.
  - Reported at floors 0.5% and 0.1%, by clutter bin (Phase 8o's primary decile), for the 42's and the 38's images
    separately and pooled.
- **(c)** On the 3 images: the number of grader shadow pairs (kind i) whose endpoint pixels fall in different objects
  (different labels, 0 included). This is the shadow-split risk, diagnostic only.
- **Gate (verbatim):** run the smoke test only if, at the chosen floor, material coverage is at least 0.50 and shadow
  coverage at most 0.25 on non-clutter contours. Choose the floor that passes with the larger material-minus-shadow
  margin. If neither floor passes, stop and report.
  - **Reading (mine):** "on non-clutter contours" = the non-cluttered labelled contours pooled over the 42 and the 38
    (pooled length).

### Arms (on top of configuration 3; at the chosen floor)

- **SAM regions + tie-breaker:**
  - The object-partition boundary pixels join S1's forced-max (ridge) set. S1 is rebuilt by tools/s1_worker.py's own
    functions with the extra ridge (h 0.5, min_marker_area 16), and nothing else changes in S1.
  - **The merger** (configuration 3's GAEC, replaced in the build process by a copy with a veto check) refuses to
    join two regions whose units have different dominant objects.
    - A unit's dominant object is the object holding ≥ 80% of its pixels, else none. A unit with none is never
      vetoed.
    - A region carries the dominant objects of its units, and a contraction is refused if the two regions carry
      different objects.
  - Links between different final regions keep w = 1, and relaxation acts only inside regions: Part F's tie-breaker,
    the same mechanism.
- **SAM regions, no tie-breaker:** the same, without the stiff inter-region links.
- **Bundle gate:** w, w_illum_term and mask/unresolved are byte-identical to configuration 3's. The relaxed set is
  unchanged; only region/\* and group_ids may differ.

### Smoke test, then a full run only on a signal

- **Smoke:** both arms against frozen on the 3 images. Per image:
  - material and shadow failure, every flip, full-leak changes, Split at τ\* and 0.10;
  - the fraction of pixels in an object;
  - the number of vetoed merges.
- **Positive signal (verbatim):** material failure at τ\* drops by ≥ 0.10 on at least 2 of 3 images and Split at τ\*
  improves on at least 2 of 3. If not met, stop and report.
- **If met:** the better arm (the larger mean Split gain at τ\* over the 3) runs on all 60 train images.
  - **Adoption rule (verbatim):** adopt only if Split at τ\* improves by ≥ 0.02 on train with material failure down,
    then confirm on val (with and without taiwei_cui_084), same sign on the 42 and the 38.
  - Each verdict is written to DECISIONS.md.

### SAM object regions, ruling 1 (owner, 2026-12-01; recorded before step 0)

- **Stability:** "stability at or above the generator's default threshold" = the generator's own 0.92 (tools/
  phase8i_sam.py STAB_T, the setting that produced the 8j masks). Every kept mask meets it, so none is removed by
  stability.
- **Re-dump gate:** the re-dump is the partition source (owner, option 1). Its label maps match the cache on 47 of 49
  images, and differ by one pixel on gade_surabhi_003 and taiwei_cui_076 with identical mask counts. That deviation
  is recorded in DECISIONS.md and accepted as immaterial.
  - Step 0 runs as registered, with the re-dump gate reported, not stopping.

### SAM soft penalty (owner, 2026-12-01; registered before computing)

**Header for every report and output:** CONFIGURATION, NOT ORACLE. The step-1 check reads grader pairs only to
evaluate.

- **Step 1, gate check (no new solve):** configuration 3's 20k snapshot against the SAM-regions train run (no
  tie-breaker, floor 0.1%), on all 60 train images.
  - **Pairs:** material pairs fixed at τ\* (fail → pass) and shadow pairs broken at τ\* (pass → fail).
  - **The boundary:** on each pair's segment (sampled every 0.5 px from A to B, rounded), the object-partition
    boundary pixels (the 0.1% partition). Of these, the one nearest the segment's midpoint is taken.
    - A pair whose segment meets no object boundary is counted and left out.
  - **The logit there:** the frozen contour score (outputs/phase8f/cscores) of the step contour the merger's own vote
    would read at that pixel. That is the contour (cues.contours(step.raw)) whose nearest pixel lies within 2 px,
    regions_v5.step_logit_term's radius.
    - A boundary pixel with no step contour within 2 px is counted and left out.
  - **AUC:** P(logit of a fixed-material boundary > logit of a broken-shadow boundary), ties counted half. Reported
    pooled over the 60 (the gate) and for the 42's and the 38's train images separately, with image-cluster bootstrap
    95% CIs (2000 resamples, rng 0).
  - **Secondary:** full-leak counts (grader bin_wide "full_leak" on failing eligible material pairs at τ\*),
    configuration 3 against SAM regions, on all 60. Adoption is still by Split.
  - **Gate (verbatim):** run step 2 only if the AUC ≥ 0.80. Otherwise stop and report.
- **Step 2, soft arm (only if the gate passes):**
  - The object-partition S1 barrier is kept (the SAM-regions S1 units).
  - **The veto is replaced by a penalty:** β × [the two units' dominant objects differ] is added to each RAG row's soft
    term T before the merge (c = A − 4·R − 0.5·(T + penalty)).
    - "Differ" = both units have a dominant object (≥ 80% of their pixels), and the two differ.
    - In the build process only: a copy of step_logit_term's output plus the penalty. No file is edited.
  - **β** ∈ {the 50th, 75th, 90th percentile of |T|} over the term-carrying RAG rows (T ≠ 0) of configuration 3 on the
    60 train images.
    - **Reading (mine):** rows with T = 0 are left out of the percentiles; with them in, the 50th percentile would be 0.
  - **Smoke** at the middle β on the 3 images, as a wiring check only:
    - only region/\* and group_ids differ from configuration 3;
    - the penalty reaches the merger: the rows penalised and the merges changed are reported.
  - **Then all 60 train images at all three β.** β is selected by Split at τ\*.
  - **Adoption (the existing rule):** adopt only if Split at τ\* improves by ≥ 0.02 with material failure down; then
    confirm on val (with and without taiwei_cui_084), same sign on the 42 and the 38.
  - Each verdict is written to DECISIONS.md.

### SAM soft penalty, finish (owner, 2026-12-02; registered before any run)

**Header for every report and output:** CONFIGURATION, NOT ORACLE. The β\* derivation reads grader pairs (step 1's
boundary set) to choose a single scalar on train only, as the earlier percentiles chose β from label-free rows.

- **Adoption rule (unchanged):** Split at τ\* improves by ≥ 0.02 on train with material failure down. Then confirm
  on val (with and without taiwei_cui_084), with the same sign on the 42 and the 38.
- **Step A: two more β on all 60 train images.**
  - **β\*:** from step 1's boundary set, every fixed-material and broken-shadow pair whose segment meets an object
    boundary (179 material and 272 shadow).
    - **The row:** the SAM-S1 unit pair (u, v) whose crack the segment crosses nearest that boundary pixel,
      within ±2 px along the segment. A pair with no such crossing is counted and left out.
    - **The row's cost:** c = A − 4·R − 0.5·T in the merger's own terms (regions.gaec_weights on configuration 3's
      unit statistics for the SAM-S1 units, and T from step_logit_term with the frozen cache), with no penalty.
    - **Blocked at β:** 0.5·β ≥ c (rows with c ≤ 0 do not merge at row level and count as blocked at every β).
    - **β\*** maximises (share of material rows blocked) − (share of shadow rows blocked) over β ≥ 0, with ties going
      to the smallest β.
    - **Reading (mine), flagged:** this is a row-level proxy. GAEC contracts regions, whose edges sum their rows'
      A, R and T.
  - **β95:** the 95th percentile of |T| over the term-carrying RAG rows of configuration 3 on the 60 train images,
    the same population as the earlier percentiles.
  - **The arms:** the soft arm (SAM-S1 barrier, penalty β × [dominant objects differ] in T) at β\* and β95. 49.5 is
    the existing run.
  - **β is selected among 49.5, β\* and β95 by Split at τ\*.**
  - If the selected β passes the rule, go to val and skip step B.
- **Step B, only if step A's best Split improvement is between 0.010 and 0.020:**
  - **q = 0.75 alone:** configuration 3's regions, w and eligibility, with the solver's pinball q = 0.75.
  - **q = 0.75 with the soft penalty at the step-A β:** the soft-arm bundles at that β, with q = 0.75.
  - Same adoption rule.
- **Reported for every arm:** material and shadow failure, Split at τ\* and 0.10, and full leaks (grader bin_wide
  "full_leak" on failing eligible material pairs at τ\*), on the 60, the 42 and the 38.
- **Val (only if an arm passes the train rule):**
  - the 20 val images' SAM masks (the same generator; re-dump against the cache), partitions, SAM-S1 units and
    bundles at the passing arm's settings;
  - val solves at cap 20,000, against configuration 3's 20k snapshot on val.
- **If nothing passes, stop and report.** Each verdict is written to DECISIONS.md.

### SAM arms: severity breakdown (owner, 2026-12-02; registered before computing)

**Header for every report and output:** POST-HOC ANALYSIS of existing train solves. Adoption still requires a
registered rule and val confirmation. No new solve: the existing solves are regraded only to carry the grader's
per-pair norms.

- **Arms** (all 60 train images, existing solves): configuration 3 (the 20k snapshot), SAM hard veto (the
  no-tie-breaker SAM-regions run), and soft β = 22.1 (β\*), 49.5 and 76.2 (β95).
- **Pairs:** grader material (kind m) and shadow (kind i) pairs eligible at τ\* 0.30 (the Split population; pairs used
  in the loss are excluded). The norms are the grader's own endpoint statistics: nI = ‖ΔℓI‖, nL = ‖ΔℓL‖, nR = ‖ΔℓR‖
  (metrics/core/pair_metrics.py rec).
- **Definitions:**
  - **material leak fraction** = min(nL / nI, 1): 0 = R holds the whole step, 1 = full leak;
  - **shadow residual fraction** = min(nR / nI, 1);
  - **severity Split (primary)** = mean(mean material leak fraction, mean shadow residual fraction), each mean pooled
    over the set's pairs;
  - **secondary:** the same with absolute magnitudes, min(nL, 1.0) and min(nR, 1.0).
- **Reported per arm:**
  - severity Split, primary and secondary, with a paired 95% image-bootstrap CI on arm − configuration 3 (2000
    resamples, rng 0; per-image sums, as sweep_grade.paired_split_diff does for failure rates); the 42 and the 38
    separately;
  - histograms (bins of 0.1) of the material leak fraction and the shadow residual fraction;
  - for every pair that flips at τ\* against configuration 3, its severity before and after;
  - full-leak counts (grader bin_wide "full_leak" on failing eligible material pairs at τ\*), every arm.
- **Proposal threshold (verbatim; for the owner to take to Yueren and Prof. Maxwell, not an adoption):** an arm
  qualifies if severity Split improves by ≥ 0.02 on train with the CI excluding zero, and with the same sign on the
  42 and the 38.
  - "Improves" = configuration 3 − arm ≥ 0.02 (lower severity is better).
- **Then stop and report.**

### Logit-gated SAM veto (owner, 2026-12-02; registered before any run)

**Header for every report and output:** CONFIGURATION, NOT ORACLE. t is chosen from step 1's boundary set (grader
pairs, train only), as β\* was.

- **Code fact:** the soft term is length-weighted.
  - T_row = ℓ_s × logit(c) (regions_v5.py:185). ℓ_s is the row's count of Γ pixels within 2 px of a relaxed node
    (:166, :176); c is the contour most of those pixels vote for (:180-183).
  - GAEC's cost is c = A − 4·R − 0.5·T (regions.py:509), and region-to-region edges sum T over their rows (regions.py:531).
  - The gate below uses a length-independent mean logit instead.
- **Rule:** the object-partition S1 barrier is kept.
  - When two regions carrying different dominant objects would be contracted (Part "SAM regions" veto, same
    definitions), the contraction is vetoed unless the mean frozen step logit on their shared boundary is below t.
    Below t, the contraction is decided as in configuration 3 (by its cost).
  - **Mean logit on the shared boundary:** over the Γ pixels of every RAG row between the two regions, the frozen
    logit (outputs/phase8f/cscores) of the step contour each pixel's merger vote reads (the nearest cues.contours
    pixel within 2 px, regions_v5's rule), averaged over the pixels that have one.
    - Sums and counts add on contraction, like A, R and T.
    - A boundary with no such pixel has no logit and stays vetoed.
  - **Mechanism:** a build-process copy of GAEC (as before), with the hooks always wrapping the module's originals.
    No file is edited.
- **t, from step 1's boundary set** (the 179 material-fixing and 272 shadow-breaking pair boundaries with an object
  boundary on the segment; each with the logit of the contour at that boundary pixel, or none):
  - a boundary counts as vetoed at t iff its logit is ≥ t or it has none;
  - **t_J** maximises (share of material-fixing boundaries vetoed) − (share of shadow-breaking boundaries vetoed), over
    t at the observed logits. Ties go to the smallest t, the one that vetoes more;
  - **t_85** = the largest t that still vetoes ≥ 85% of the material-fixing boundaries.
  - **Reading (mine), flagged:** the pair-level logit, one contour at the boundary pixel, stands in for the rule's
    mean over the shared boundary.
- **Wiring gates** (bundles, before any solve):
  - at t = +∞ the bundles equal the SAM hard-veto bundles byte for byte;
  - at t = −∞ they equal the SAM-S1 no-penalty bundles (soft β 0);
  - only region/\* and group_ids differ from configuration 3. Checked on the 3 smoke images.
- **Smoke at t_J on the 3 images:** the wiring check, plus the vetoes counted and the vetoes lifted by the gate.
- **Then all 60 train images at t_J and t_85,** cap 20,000, R_PAD 1,280 in the solve process. t is selected by
  pass/fail Split at τ\*.
- **Adoption (unchanged):** Split at τ\* improves by ≥ 0.02 with material failure down; then val (with and without
  taiwei_cui_084), with the same sign on the 42 and the 38.
- **Secondary, outside the rule:** severity Split, relative and absolute (2e2ff99's definitions), and full leaks, for
  both t.
- Each verdict is written to DECISIONS.md.
- **Correction to the wiring gates** (2026-12-02; found at the smoke build, before any solve): the two reference
  statements above were mine, and wrong.
  - Under the rule ("vetoed unless the mean logit is below t"), t = −∞ lifts nothing, so it is the hard veto; t = +∞
    lifts every boundary that has a logit, while boundaries with none stay vetoed. So t = +∞ has no existing reference
    bundle.
  - **Corrected gates:**
    - at t = −∞ the bundles equal the SAM hard-veto bundles byte for byte;
    - at t = +∞ no veto is applied to a boundary that has a logit (vetoes only where the count is 0);
    - only region/\* and group_ids differ from configuration 3.
  - The rule and the two t values are unchanged.

## Severe material failures under the logit-gated veto (owner, 2026-12-02; registered before computing)

**Header for every report and output:** ANALYSIS of existing train solves (grader pairs used to select and describe).
No new solve and no rebuild. Code: `edge_pipeline/tools/severe_lg.py` (classification, edge env) and
`training/tools/severe_lg_report.py` (endpoint intensities, report, contact sheets; grader env). Outputs:
`edge_pipeline/outputs/sam_regions/severe_lg/`, `training/outputs/oracle_headroom/severe_lg/`.

- **Inputs:** the logit-gated veto at t_J = −1.396 (bundles edge_pipeline/outputs/sam_regions/bundles/lg_tJ, solves
  training/outputs/oracle_headroom/runs/lg_tJ, rows rows/lg_tJ_60.json); configuration 3's 20k snapshot
  (rows/snapshot_60_sev.json) for the comparison count.
- **Population:** grader material pairs (kind m), eligible and failing at τ\* 0.30 under t_J, on the 60 train images.
  Pairs used in the loss are excluded, as in every grading so far.
  - **Severe:** relative leak fraction min(nL / nI, 1) ≥ 0.5 (2e2ff99's definition).
  - The same count under configuration 3.
  - **Disclosure:** I saw the two severe counts (611 under t_J, 707 under configuration 3) while checking the row
    files' fields, before this registration. Nothing else was computed.
- **Endpoints:** the grader's endpoint pixels (ax, ay) and (bx, by) (metrics/core/pair_metrics.py:91, as Part A).
- **Units, objects and regions:**
  - S1 units = the lg_tJ bundle's region/s1_units (the SAM-S1 units; checked equal to outputs/sam_regions/s1).
  - Final regions = its group_ids.
  - Objects = the 0.1% partition (outputs/sam_regions/partition, label). A unit's dominant object is
    sam_regions.unit_dominant (≥ 80% of its pixels, else none), the veto's own definition.
- **Survival reason, first match in this order:**
  1. **S1-internal:** both endpoints in one S1 unit.
  2. **No SAM separation:** the endpoints' units have the same dominant object, or at least one has none.
     - **Reading (mine), flagged:** "endpoint in no object" is read at the unit level, as the veto sees it (a unit
       with no dominant object is never vetoed). The endpoint pixels' own object labels are also recorded.
     - **Sub-floor flag:** some kept SAM mask (the re-dump; every kept mask is ≥ 100 px) with area below the floor
       contains exactly one of the two endpoint pixels.
     - **Reading (mine), flagged:** the task says "below the 0.5% floor", but step 0 chose 0.1%, and the partition
       in use is at 0.1%. Masks between 0.1% and 0.5% are already in it. So the flag reads "below the floor in
       use, 0.1%": the masks the partition dropped.
  3. **Gated through:** the units' dominant objects differ (both present), the endpoints share a final region, and
     the contraction that first joined their two regions was lifted by the gate.
     - **Replay:** the bundle's region/merge_log is replayed on region/s1_units, carrying each region's object set
       (as gaec_logitveto does) and the per-row logit sums and counts (sam_regions.row_logits on region/rag).
     - A contraction is lifted iff both regions carry objects and their sets differ. Its mean boundary logit is the
       summed rows' sum / count.
  4. **Separated but leaking:** endpoints in different final regions.
  5. **Other:** the rest (different objects, same final region, first joined by a contraction that was not lifted).
  - **Replay gates (a failure stops and is reported):**
    - the replayed partition equals group_ids on every image;
    - the lifted contractions per image equal lgveto_train60.json's lifted_by_gate;
    - every lifted contraction's mean logit is < t_J.
- **Per pair, also:**
  - **Lightness-like:** Phase 5's Study 1 class (outputs/sizing/records.json, joined by "t=" + t, as Part A). An
    unclassified pair counts as not lightness-like and is counted.
  - **‖Δ log I‖:** the grader's nI.
  - **Darker side's log intensity:** min over the two endpoints of the channel mean of the grader's endpoint patch
    median of ℓI (rec PA_I, PB_I). It comes from a regrade of the t_J solves, gated: nI, nL, nR and the τ\* flags
    equal rows/lg_tJ_60.json on every pair.
  - **Clutter bin:** Phase 8o's clutter value of the pair's crossing contour. That contour is the Phase 8g record's
    cid (prep outputs/phase8g/records; "the majority contour of the step pixels within 3 px of the edge point"), and
    the value is from prep outputs/phase8o/features (manifest checked against results.json).
    - Cluttered = value ≥ the primary cut (part2b cuts.primary, the 90th percentile over the 200) and > 0.
    - A pair with no cid is "no contour".
  - **Glossy image:** metrics/splits/split100.json glossy_pool.
  - **The 42 or the 38:** Phase 5's set.
  - **Depth step:** |ln D_A − ln D_B|, with D = geom.D (Depth Anything 3 metric depth, network resolution). Each
    endpoint reads its nearest network pixel (regions.upsample_nearest's mapping). It is none where D is not finite
    or ≤ 0.
  - Image id.
- **Report:**
  - counts and shares by survival reason, the lightness-like share within each; all 60, the 42 and the 38
    separately; the sub-floor flag's count within "no SAM separation";
  - medians of the context values per reason, cluttered and glossy shares;
  - **concentration:** severe pairs per image, and the share in the top 5 and the top 10 images.
- **Contact sheet:** one PNG per survival reason, up to 6 crops, at most 2 per image.
  - **Choice:** by leak fraction descending, then nI descending, then id.
  - **A crop:** a square centred on the segment midpoint, side max(64, 4 × segment length) px, clipped to the image,
    shown at 256 px (nearest).
  - **Panels:** original (exp ℓI), R (exp ℓR) and L (exp ℓL). Each is scaled by its image-wide 99.5th percentile and
    shown at display gamma 1/2.2.
  - **Drawn on every panel:** S1 unit boundaries (thin grey), final region boundaries (yellow), SAM partition
    boundaries (cyan), the segment, and endpoints A (red) and B (green).
  - The PNGs go under training/outputs/oracle_headroom/severe_lg/sheets/; their paths and SHA-256 are listed in
    DECISIONS.md.
- **Then a summary entry in DECISIONS.md, stop and report.**

## Continuous base edge detector, Phase 1 (owner, after Prof. Maxwell: a Sobel-like base with soft measures instead of hard thresholds; registered 2026-12-11, before any image or labelled computation)

- **Where:** worktree ../codebase-cbase, branch cbase-p1 (from training 09a94d3). Library edges/continuous_base.py;
  driver illumination_edge/cbase_p1.py (edges env) and illumination_edge/cbase_p1_frozen.py (log_chromaticity env).
  Outputs under illumination_edge/outputs/cbase_p1/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope (Phase 1 = base swap only):** the illumination edge-ness built from the hard step mask is replaced by a
  continuous one. The material detector (H29), H35-SB, the 2 px gate and everything after the edge-ness stay exactly as
  frozen (frozen/h29_h35sb). No frozen file, frozen output or cache is written.
- **Stops after step 4 (few-image check).** No pair metric, no grade, no adoption.

### Step 1: exact k

- **Ideal unit log step:** a 512 × 512 all-valid float64 plane, L = 0 for col < 256 and L = 1 for col ≥ 256.
- **k_σ** = the maximum of `canny_edges.smooth_and_gradient(L, valid, σ)` magnitude over rows 128–383 (away from the
  border), for σ ∈ {2, 4, 8, 16}. Then mag/k_σ reads h on an ideal step of log height h (linearity).
- **Checks (reported):** k_σ against the asymptotic 8/(σ√2π) and against 4[Φ(1.5/σ) − Φ(−0.5/σ)]; mag/k_σ on a step of
  height 0.5 reads 0.5; the 45° diagonal step's peak / k_σ (information only, not used).

### Step 2: dense continuous maps (log-ratio units, float32, (H, W))

- **Input:** the step detector's own preprocessing, unchanged: `canny_edges.load_tiff` → `preprocess` with
  `StepConfig()` defaults (Rec.709 luma, L = log(max(Y, 0) + 1e-3·p99), validity: any channel ≥ 0.98·65535 is
  invalid). Smoothing is `smooth_and_gradient` (mask-normalised Gaussian, mode constant, truncate 4, then Sobel).
- **No NMS, hysteresis, threshold, morphology or length / component pruning anywhere.** The only masking: every map is
  set to 0 at invalid pixels (no evidence where the pixel is unknown). Skimage Canny's 1 px mask erosion is not applied.
- **sobel_fine** = mag_2 / k_2.
- **sobel_max** = max over σ ∈ {2, 4, 8, 16} of mag_σ / k_σ (reference only; halos around sharp edges are expected).
- **dc** = max over (a, d) ∈ {(4, 12), (8, 24), (16, 48)} of |S_a(p + d·n) − S_a(p − d·n)|, at every pixel.
  - S_a = `smooth_and_gradient(L, valid, a)[0]`; bilinear sampling, `ndi.map_coordinates(order=1, mode="nearest")`, as
    step_edges.py:150-156.
  - n = (g_row, g_col) / (√(g_row² + g_col²) + 1e-12) from the σ = 2 Sobel, step_edges.py:148's own expression. Where
    |g| ≫ 1e-12 (every valid pixel in practice) n is a unit vector, also in flat areas, where it follows the noise
    gradient. Where |g| = 0 exactly, n = 0 and dc = 0. No cutoff on dc.
- **step_soft** = dc · tanh(sobel_fine / τ).
- **τ** = the 90th percentile of sobel_fine pooled over the background pixels of the three check images
  (taiwei_cui_084, 070, 075).
  - Background = valid pixels whose Euclidean distance (`common.dist_to`, cv2 DIST_L2 PRECISE) to the frozen default's
    illumination ∪ material edges is ≥ 20 px. Illumination = the h29_h35sb arm's `illum`; material = its released
    material (`material`), both from the frozen runner (`glossy_h35sb.py run`), run into the outputs folder above.
  - Computed once, then fixed for Phase 1.

### Step 3: soft illumination edge-ness and the Phase 1 weight

- **Logistic:** s_E = 1 / (1 + exp(−(E − 0.30) / 0.05)), for E ∈ {sobel_fine, sobel_max, step_soft}. E = 0.30 is a
  log ratio of about 1.35.
- **Gate:** G = [dist_to(released material) ≤ 2.0], exactly the frozen gate (glossy_h35sb.py:96).
- **Edge-ness:** R_i = s_E · (1 − G). It replaces R_i = k(d to illum) of candidates_v2.w_illum (:51-57; r0 2, σ 1).
  s_E is dense, so no spatial kernel is applied to it.
- **After R_i, unchanged (working_default policy, γ = 1):** T(R_i) = 1 − (1 − 0.05)·R_i, then
  w = clip(min(T(R_i), w_geom), 0.05, 1), with w_geom = the stored geom_v1_1 `w`.
- **Frozen default weight (comparison):** `export_weights.py run --arms default` (w_union), run into the outputs folder.
- **Parity gates (a failure stops and is reported):**
  - the exporter's `illum` equals the frozen runner's h29_h35sb `illum` on all three images;
  - the Phase 1 code path, fed the frozen R_i = k(d to illum), reproduces the exporter's w_union bit for bit;
  - `git status` shows no change under illumination_edge/frozen/, and the runner's own frozen-manifest check passes.

### Step 4: few-image check (taiwei_cui_084, 070, 075 only; no pair metrics)

- **Panels**, one PNG per image: sobel_fine, sobel_max, dc, step_soft (each on a fixed 0–1 log-unit scale), and w for
  the three variants beside the frozen default's w (0.05–1, grey), plus the tone-mapped image.
- **Noise floor:** median and 90th percentile of sobel_fine, sobel_max, dc and step_soft over the background pixels
  (as for τ), per image and pooled.
- **Transition width:** FWHM of p = 1 − w across the edge, for each variant and the frozen default.
  - **Profile:** the straight line through a pair's endpoint centres A and B, extended 15 px beyond each; u = signed
    distance from the segment midpoint, step 0.25 px; w sampled bilinearly.
  - **FWHM:** the peak is max p on the A–B segment; the width is the length of the contiguous run of samples around it
    with p ≥ peak / 2. A run that reaches a profile end is reported as "≥ width". Peak < 0.05: "no transition".
  - **Sites (labelled; type-i pairs of the three images, metrics/annotations, file SHA-256 recorded):**
    - Excluded: the three named recall failures below.
    - Edge sharpness = the rise width of L along the A–B segment: L smoothed at σ = 1 (`smooth_and_gradient`),
      g = |dL/du|, rise width = the distance between the 10th and 90th percentiles of the cumulative ∫g over the
      segment.
    - Kept only if the geometry term is inactive along the whole profile (w_geom ≥ 0.999 at every sample).
    - **Sharp:** rise width ≤ 3 px, sharpest first. **Soft:** rise width ≥ 8 px, softest first.
    - At most 2 per image per class; a site whose segment midpoint is within 30 px of an already chosen site's is
      skipped; up to 5 per class. If fewer than 3 qualify in a class, its bound relaxes once (sharp ≤ 4, soft ≥ 6),
      and that is reported.
  - Reported per site: image, pair id, A and B (x, y), rise width, and for each of the four weights the peak and FWHM.
- **Peak s at named pairs:** the maximum over the A–B segment (step 0.25 px, bilinear) of s_E for each E, and of
  R_i = s_E·(1 − G) (G read at the nearest pixel); for the frozen default, the maximum of its R_i = k(d to illum).
  - Manhole-cover seams, m pairs in 075: t=1794171590032, t=1794171588342, t=1794166135247.
  - Thin-shadow recall failures, i pairs: 070 t=1794176887209; 075 t=1794166338440, t=1794166046021.
- **Then an entry in DECISIONS.md, stop and report.**

### Amendment 1 to Phase 1 step 4: sharp-site rise width (registered 2026-12-11, after the registered rule selected no sharp site, before any sharp-site width was computed)

- **Why:** the registered rise width (10th–90th percentile of the cumulative ∫|dL/du| over the A–B segment) integrates
  noise along the whole segment. No geometry-free i pair of the three images had a rise ≤ 4 px (0 of 27), and the
  soft class's rise widths (8.7–35.6 px) are inflated by the same effect. The soft class keeps its registered selection
  and results.
- **Sharp class only, rise width v2 (level crossings):**
  - S1 = L smoothed at σ = 1 (`smooth_and_gradient`), sampled along the A–B segment (step 0.25 px, bilinear).
  - Plateaus: the medians of S1 over the segment's first and last quarter; dark = the lower, lit = the higher, Δ = lit
    − dark. Oriented from the dark end to the lit end, c(u) = the running maximum of S1.
  - u10, u90 = the first u where c ≥ dark + 0.1Δ, dark + 0.9Δ; rise width v2 = u90 − u10. A pair with Δ < ln 1.1 is
    not a candidate.
  - Sharp: v2 ≤ 3 px, sharpest first; same exclusions, geometry condition, per-image cap, 30 px spacing and fallback
    (≤ 4 px) as registered.
- **Information only:** the v2 rise width of each selected soft site is reported beside its registered rise width.

### Phase 1, steps 5–6 (owner, 2026-12-11; registered before computing; includes the owner's amendment to step 6)

- **Base:** sobel_fine only. step_soft, sobel_max and dc are dropped. The logistic is unchanged (midpoint 0.30, width
  0.05). Phase 1 weight as registered: illumination weight w_I = 1 − 0.95·s·(1 − G), s = logistic(sobel_fine),
  G = [dist_to(released material) ≤ 2] from the frozen runner on the same image.
- **Frozen default's illumination weight:** the frozen exporter's default-arm `w_illum` = 1 − 0.95·k(d to illum)
  (r0 2, σ 1). It is read as a continuous weight; its binary mask is never read.
- **Both are taken after the material gate and before the union with geometry (γ 1, the default transfer).**

#### Step 5: soft-shadow height (the 7 step-4 sites: 5 soft, 2 sharp)

- Along each site's step-4 profile (the A–B line extended 15 px each side, step 0.25 px, bilinear), for sobel_fine
  and for the frozen default:
  - peak s (frozen: peak k(d to illum));
  - min w (the combined w; geometry is inactive on these profiles, w_geom ≥ 0.999, so it equals min w_I);
  - relaxed length = (number of profile samples with w < 0.5) × 0.25 px;
  - for sobel_fine, also peak E = sobel_fine.
  - Reported next to each site's rise width (v1, v2) and plateau step Δ (v2).
- **Synthetic sweep (label-free):** an all-valid 512 × 512 plane with L = h·Φ((col − 256)/σ_b), σ_b = r / 2.5631 (so
  the 10–90 % rise is r px), for r ∈ {2, 4, 8, 12, 16, 24, 32, 48} and h ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0}.
  Report the peak sobel_fine (rows 128–383) and the peak s.
- **Information (from step 6's pairs):** i-pair share with min w_I < 0.5, for both detectors, by rise-v2 bin
  (≤ 4, 4–8, 8–16, > 16 px; plus "not measured" where Δ < ln 1.1). Rise v2 as Amendment 1, on the A–B segment.

#### Step 6: pair metrics, sobel_fine against the frozen default (owner's amendment applied)

- **Images:** the 80 train + val images: the 42 (`sources.jobs_42`) and the 38 (`sources.jobs_38`). Per image, the
  inputs (image, ISD, raw step, geom_v1_1) are those of `sources.set_config` for its set. The frozen runner and
  exporter are run into outputs/cbase_p1/step6/ through per-stem input symlinks.
  - Gate: where outputs/study1/_frozen_runner/h29_h35sb/<stem>.npz or edge_pipeline/outputs/fresh38/frozen_runner/
    h29_h35sb/<stem>.npz exists, the runner's illum and material equal it. Gate 1 (exporter illum = runner illum) on
    every image.
- **Pairs:** metrics/annotations at tag annotations-v1.1 (`git show`, as `labels.v11_file`), the "pairs" list. The type
  filter is the registered one: i, b, m scored; s, d excluded by name; any other type refused. There is no other
  filter.
- **Read-out, identical for both detectors:** m_I(q) = min over the A–B segment (centre to centre, step 0.25 px,
  bilinear) of the illumination weight w_I.
- **Geometry (registered "combined" policy, no exemption):** an m pair relaxed only by geometry counts as harm. For
  harm, m pairs read m_C(q) = min(m_I(q), min over the segment of w_geom). That is the min of the combined weight
  before the 0.05 clip, which does not affect the thresholds. i and b pairs read m_I only (no credit from geometry).
- **Reported per pair type (unweighted: every pair counts once):**
  - **i (recall):** mean m_I (lower is better); share with m_I < 0.75 / 0.5 / 0.25 (higher is better).
  - **m (harm):** share with m_C < 0.75 / 0.5 / 0.25 (lower is better); mean m_C (higher is better). Also, as
    information, mean m_I and the m_I shares.
  - **b:** as i, separately.
  - **Scopes:** all 80, the 42, the 38, train, val, val without taiwei_cui_084.
  - **CIs (information):** image bootstrap, 2000 resamples, `numpy.random.default_rng(0)`, paired across the
    detectors, on each share and its difference.
- **Relaxed area:** the fraction of valid pixels (the step detector's validity mask) with w_I < 0.5, for both detectors,
  per scope. Pooled (Σ relaxed / Σ valid) and the per-image median.
- **Decision rule (registered before computing):** adopt sobel_fine as the Phase 1 base iff, in **both** the 42 and the
  38:
  - the i-pair recall share (m_I < 0.5) is strictly higher than the frozen default's, and
  - the m-pair harm share (m_C < 0.5) is at most 2 points (0.02) higher than the frozen default's.
  - Point estimates decide; the CIs are reported but do not enter the rule.
  - The outcome is reported either way. It is a development-data decision on the 80 train + val images, three of
    which (084, 070, 075) were viewed in steps 4–5 (no parameter of sobel_fine's weight was set on them).
  - **Not used:** the |s(4)| pair weights and the edge zone Z(q). The owner's read-out is along the whole segment,
    unweighted.

## Continuous base, Phase 1b: soft step detector (owner, 2026-12-11; registered before any labelled computation)

- **Status:** sobel_fine stays not adopted (Phase 1 steps 5–6 verdict stands). Worktree ../codebase-cbase, branch
  cbase-p1; the frozen default is untouched. Library edges/soft_step.py; drivers illumination_edge/cbase_p1b_*.py;
  outputs illumination_edge/outputs/cbase_p1b/ (git-ignored; SHA-256 in DECISIONS.md).
- **Idea:** keep the frozen step detector's evidence and replace each hard decision with a soft one. No NMS, no
  hysteresis, no hard threshold, no distance test.
- **Input:** as Phase 1 (`canny_edges.preprocess` with `StepConfig()` defaults; `smooth_and_gradient`; exact k_σ from
  Phase 1 step 1). Every map is 0 at invalid pixels.

### 1. Per-scale soft evidence (σ ∈ {2, 4, 8, 16})

- From `smooth_and_gradient(L, valid, σ)`: mag_σ and n_σ = (g_row, g_col) / (|g| + 1e-12) (step_edges.py:148), at
  that scale.
- a = max(σ, 4), d = 3a (step_edges.py:150-151): (a, d) = (4, 12), (4, 12), (8, 24), (16, 48) for σ = 2, 4, 8, 16.
  S_a = `smooth_and_gradient(L, valid, a)[0]`.
- **g_σ** = logistic((mag_σ / k_σ − m_g) / 0.05), with m_g = 0.30 + Δ.
- **dc_σ** = |S_a(p + d·n_σ) − S_a(p − d·n_σ)| (bilinear, `ndi.map_coordinates(order=1, mode="nearest")`). Not
  maximised over other (a, d) pairs.
- **t_σ** = logistic((dc_σ − m_t) / 0.05), with m_t = ln 1.4 + Δ.
- **e_σ** = g_σ · t_σ. logistic(z) = 1 / (1 + exp(−z)). Δ = 0 is the default; Δ is swept in step 7 only.

### 2. Soft fine-to-coarse exclusion and the base map

- e'_2 = e_2. For σ > 2: e'_σ = e_σ · (1 − F_σ), where F_σ = the max filter, over a disk of radius 2σ
  (dx² + dy² ≤ (2σ)², zero outside the image), of max_{σ' < σ} e'_σ'.
- **s_soft** = max over σ of e'_σ.
- The disk max filter is computed exactly as a max over row offsets of 1-D running maxima. Gate: it equals
  `ndi.maximum_filter(footprint=disk, mode="constant", cval=0)` bit for bit on random arrays for r = 4, 8, 16, 32.

### 3. Variant s_soft_r (ramp check)

- Before step 2, each e_σ is multiplied by q_σ = clip(2 − dc2_σ / (dc_σ + 1e-3), 0, 1). dc2_σ = |S_a(p + 2d·n_σ) −
  S_a(p − 2d·n_σ)|, with the same S_a and sampling.
- Step 2 then runs on q_σ·e_σ. Base map **s_soft_r**.

### 4. Weight (as Phase 1)

- R_i = s · (1 − G), G = the frozen hard gate [dist_to(released material) ≤ 2] from the frozen runner.
- Illumination weight w_I = 1 − 0.95·R_i (default transfer, γ 1). Combined w = clip(min(w_I, w_geom), 0.05, 1).
- **Frozen default:** w_I = the exporter's `w_illum` (continuous); combined = `w_union`.
- **sobel_fine (reference row only, no decision):** s = logistic((sobel_fine − 0.30) / 0.05), Phase 1.

### 5. Sanity check (label-free; the 3 check images; information on the 80 in step 7)

- Share of the frozen raw-step pixels (`step_raw` `illum`, before the material subtraction) with s > 0.5 at Δ = 0, for
  s_soft and s_soft_r. Pooled over the images. A low share is reported as "the soft version does not reproduce the
  frozen logic".

### 6. Few-image check (taiwei_cui_084, 070, 075; label-free)

- **Panels**, one PNG per image:
  - row 1: the image, then e'_2, e'_4, e'_8, e'_16 of s_soft;
  - row 2: the gate G, then e'_σ of s_soft_r;
  - row 3: s_soft, s_soft_r, then w (combined) for the frozen default, s_soft and s_soft_r.
- **Relaxed area:** the share of valid pixels (the step validity mask) with w_I < 0.5, pooled over the 3 images and
  per image, for the frozen default, s_soft and s_soft_r at Δ = 0. Per scale: the share with 1 − 0.95·e'_σ·(1 − G)
  < 0.5.
- **Drop rule:** a variant whose pooled total relaxed area on the 3 images exceeds 2× the frozen default's is dropped.
  If both are dropped, Phase 1b stops here and reports.

### 7. Pair metrics (the 80 train + val images; surviving variants only)

- **Images and frozen side:** as Phase 1 step 6 (outputs/cbase_p1/step6: frozen runner, exporter, G, w_geom, inputs;
  gates passed there).
- **Labels:** edge_pipeline/outputs/phase4b/labels.json (the Phase 4b v1.1 tables with the registered descriptors w4
  and edge_pos; SHA-256 recorded).
  - Gate: per image, its (t, type) set equals the i / b / m pairs of metrics/annotations at annotations-v1.1.
- **Read-out (registered, "Common to both definitions"):**
  - Edge zone Z(q) = `validation.band(q, shape, edge_pos)`, computed in the detector env.
  - A pair is relaxed at threshold θ if some zone pixel has weight < θ, for θ ∈ {0.75, 0.5, 0.25}; 0.5 is the
    registered pass/fail.
  - Continuous: relax(q) = mean over Z(q) of (1 − weight).
  - **Rates are |s(4)|-weighted ratios of sums (primary); unweighted alongside.** CIs: image bootstrap, 2000 resamples,
    `default_rng(0)`, paired across arms.
- **What each pair type reads:**
  - **i (recall) and b (separately):** w_I.
  - **m harm, with geometry:** combined w (registered no-exemption policy).
  - **m harm, illumination only:** w_I.
- **Arms:**
  - frozen default (continuous w_I and w_union, never its mask);
  - s_soft and s_soft_r at Δ ∈ {−0.10, −0.05, 0, +0.05, +0.10} (one Δ shifts m_g and m_t together);
  - sobel_fine (reference, no decision).
- **Also reported:**
  - relaxed area (share of valid pixels with w_I < 0.5, pooled and per-image median);
  - i recall at θ 0.5 by blur width: rise v2 on the A–B segment (Amendment 1) in bins ≤ 4, 4–8, 8–16, > 16 px;
  - the raw-step sanity share on the 80.
  - Scopes: the 42, the 38, val, val without taiwei_cui_084 (all 80 and train in the JSON).
- **Decision rule (weighted rates, point estimates):**
  - A variant qualifies at Δ if, in **both** the 42 and the 38: i recall (θ 0.5) ≥ the frozen default's, and m harm
    with geometry (θ 0.5) ≤ the frozen default's + 0.02.
  - A variant with at least one qualifying Δ is adopted, with that Δ as its default.
  - **Filled in (mine; flagged):** if several Δ qualify, take the one with the lowest pooled relaxed area on the 80;
    ties go to the Δ closest to 0.
  - If both variants are adopted, prefer the one with the lower pooled relaxed area on the 80 at its chosen Δ.
  - The outcome is reported either way. It is a development-data decision.

## Phase 2a: confidence-weighted material subtraction on the frozen step edges (owner, 2026-12-11; registered before any labelled computation)

- **Where:** worktree ../codebase-cbase, branch cbase-p1. Code illumination_edge/cbase_p2a.py (log_chromaticity env;
  cv2). Outputs illumination_edge/outputs/cbase_p2a/ (git-ignored; SHA-256 in DECISIONS.md). The frozen default is
  untouched; its runner, exporter and inputs are reused from Phase 1 step 6 (outputs/cbase_p1/step6).
- **Idea:** keep the frozen raw step mask and the frozen distance fall-off. Replace only the hard material decision
  (within 2 px of the released material) with a soft confidence.

### 1. Soft material evidence s_mat (Δm shifts all three midpoints)

- From `material_edges.detect(img, isd)` at its defaults, as frozen:
  - D_fine = `fine_strength` (radius 4, guard 1.5);
  - D_coarse = `coarse_strength` (the half-resolution pass upsampled to full resolution, as the detector thresholds
    it).
- **f** = logistic((D_fine − (2 + Δm)) / 0.5): soft fine pass (frozen lo 2).
- **c** = 7 × 7 box max filter of logistic((D_coarse − (3 + Δm)) / 0.5): soft coarse support (frozen hysteresis 2/4,
  then a 7 × 7 dilation). `cv2.dilate` with a 7 × 7 ones kernel, border replicate.
- **h** = logistic((D_fine − (8 + Δm)) / 1.0): soft strong-fine skip (frozen H29 8 = 2·hi).
- **s_mat** = f · max(c, h); 0 at invalid pixels (the detector's `valid`).
- No NMS, hysteresis or length / component pruning. logistic(z) = 1 / (1 + exp(−z)).

### 2. Confidence on the raw step pixels

- Raw step = the frozen `step_raw` `illum` mask (step6/inputs/raw).
- conf(p) = 1 − max of s_mat over the disk |q − p| ≤ 2.0 (integer offsets with dx² + dy² ≤ 4).
- **Release rule stays hard:** on raw pixels within 2 px of the pre-release material (frozen runner arm h29,
  `material`) but not within 2 px of the released material (arm h29_h35sb, `material`), conf(p) = 1. Distances use
  `common.dist_to`.

### 3. Illumination edge-ness and weight

- e(x) = max over raw step pixels p of conf(p)·g(|x − p|), with g the frozen fall-off (candidates_v2.py:51-57):
  g(d) = exp(−max(d − 2, 0)² / 2) for d ≤ 5, else 0, evaluated in float32 with the frozen expression.
- **Offset distances:** |x − p| for integer offsets within radius 5 is taken from `cv2.distanceTransform(DIST_L2,
  DIST_MASK_PRECISE)` of a single seed pixel. So with binary conf, e(x) = g(the frozen EDT distance to {conf = 1}).
- **After e, unchanged:** w_I = (1 − 0.95·e) in float32, combined w = clip(min(w_geom, w_I), 0.05, 1) (exporter op
  order). An image with no raw pixel of positive conf gets e = 0.

### 4. Parity gate (first; label-free; all 80)

- With binary conf(p) = 1 − [dist(p, released material) ≤ 2.0], w_I and the combined w must equal the frozen
  exporter's `w_illum` and `w_union` bit for bit on all 80 images. A failure stops Phase 2a and is reported.

### 5. Few-image check (taiwei_cui_084, 070, 075; Δm = 0; label-free)

- **Panels**, one PNG per image (cv2): the image, s_mat, conf on raw pixels (colour; non-raw pixels dark), w
  (combined) for Phase 2a and for the frozen default.
- **Relaxed area:** the share of valid pixels with w_I < 0.5, per image and pooled, for both. Valid = the step
  detector's validity (any channel ≥ 0.98·65535 is invalid).

### 6. Pair metrics (the 80 train + val images)

- **Labels, zones, read-out, weights and bootstrap:** as Phase 1b step 7 (phase4b labels, cbase_p1b/zones;
  |s(4)|-weighted primary, unweighted alongside).
  - i (recall) and b read w_I. m harm reads the combined w (with geometry; registered no-exemption) and w_I
    (illumination only).
  - Thresholds 0.75 / 0.5 / 0.25, and the continuous relax.
- **Arms:** the frozen default (baseline) and Phase 2a at Δm ∈ {−1, −0.5, 0, +0.5, +1}.
- **Reported:** every rate, with the 95 % paired image-bootstrap CI of its difference against the frozen default
  (2000, `default_rng(0)`, weighted); relaxed area (w_I < 0.5; pooled and per-image median). Scopes: the 42, the 38,
  val, val without taiwei_cui_084 (all 80 and train in the JSON).
- **Decision rule (as Phase 1b; weighted, point estimates):**
  - adopt if at some Δm, in **both** the 42 and the 38, i recall (θ 0.5) ≥ frozen and m harm with geometry (θ 0.5)
    ≤ frozen + 0.02;
  - several qualifying Δm: the lowest pooled relaxed area on the 80, ties to the Δm closest to 0.
- **Improvement statement (separate; reading mine, flagged):** a Δm "improves on frozen in both sets with CIs
  excluding zero" if, in both the 42 and the 38, at least one of the two θ = 0.5 differences (i recall, m harm with
  geometry) has a CI wholly on the favourable side (recall above 0, harm below 0), and neither has a CI wholly on the
  unfavourable side.

## Phase 2b: calibrated and structured confidence weighting for the material subtraction (owner, 2026-12-11; registered before any labelled computation)

- **Where:** worktree ../codebase-cbase, branch cbase-p1. Code illumination_edge/cbase_p2b.py (log_chromaticity env).
  Outputs illumination_edge/outputs/cbase_p2b/ (git-ignored; SHA-256 in DECISIONS.md). The frozen default is
  untouched; Phase 1 step 6's frozen runner, exporter and inputs are reused. Phase 2a stays not adopted.
- **Shared material-path quantities, computed once per image exactly as the frozen code computes them:**
  - noise = `ME.estimate_noise(img)`;
  - fine (S, T) = `ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise)`;
  - the coarse pass of `ME.detect`: an INTER_AREA half-resolution image and ISD, `boundary_strength(…, 6.0, 8, 0.06,
    0.03, guard=1.0, noise=[(g/4, r2/4)])`, then Sc (INTER_LINEAR upsampled strength) and Tc (the doubled-angle
    upsampled orientation), as material_edges.py:184-190;
  - fine NMS as candidates_v2.py:68-73;
  - f16 = S rounded to float16.

### 1. Hard reference curve (Δ ∈ {−1, −0.5, 0, +0.5, +1, +2})

- material_Δ = fine NMS > 2 + Δ, AND (7 × 7 dilation of `ME.thin_edges(Sc, Tc, 2 + Δ, 4 + Δ, 10)` OR f16 ≥ 8 + Δ),
  then 8-connected pieces ≥ 10 px.
- Then the frozen release rule on material_Δ: `glossy_h35sb.sb_material(img, isd, raw, material_Δ,
  make_benchmark.geom_regions(w_geom))`.
- Then illum = raw & ~(dist_to(released) ≤ 2); w_I = `candidates_v2.w_illum(illum, 2, 1, 0.05)`; combined
  w = clip(min(w_geom, w_I), 0.05, 1).
- **Gate (first; all 80):** at Δ = 0, the pre-release material equals the frozen runner's h29 `material`, the released
  material equals its h29_h35sb `material`, and w_I and the combined w equal the exporter's `w_illum` / `w_union` bit for
  bit. A failure stops Phase 2b and is reported.

### 2. Arm soft-calibrated

- The Phase 2a gate unchanged (s_mat from `ME.detect`'s fine / coarse strengths, conf with the hard release rule,
  frozen fall-off), at Δm ∈ {+1, +1.5, +2, +3}.
- **Reported:** mean conf on raw step pixels per Δm, next to the frozen keep share (the share of raw pixels not within
  2 px of the released material); pooled over the 80 and over the 3 check images.

### 3. Arm soft-structured (Δs ∈ {−1, −0.5, 0, +0.5, +1})

- **Candidates** (the frozen thinning at permissive settings): fine NMS > 1.0, AND (7 × 7 dilation of
  `ME.thin_edges(Sc, Tc, 1.0, 2.0, 0)` OR f16 ≥ 6). No minimum length anywhere.
- **Contours** = the 8-connected components of the candidates.
- **Contour confidence** = logistic((mean S over the contour − (2 + Δs)) / 0.5) · logistic((pixel count − 10) / 3).
- **s_mat** = the contour confidence on contour pixels, 0 elsewhere.
- **Then exactly as Phase 2a:**
  - conf(p) = 1 − max of s_mat over the disk |q − p| ≤ 2 on raw step pixels;
  - the hard release rule: raw pixels within 2 px of the frozen pre-release material but not of the frozen released
    material keep conf 1;
  - e(x) = max_p conf(p)·g(|x − p|), then w_I = 1 − 0.95·e and the combined w.
- **Sanity (reported):**
  - the share of frozen material pixels (pre-release h29 and released h29_h35sb) covered by the candidates, pooled
    over the 80;
  - the share of raw step pixels with conf < 0.5 (each Δs), next to the frozen subtracted share (raw pixels within
    2 px of the released material).

### 4. Few-image check (084, 070, 075; label-free)

- **Panels**, one PNG per image:
  - the image;
  - the frozen material masks (pre-release in grey, released in white);
  - s_mat of soft-calibrated at Δm +2;
  - s_mat of soft-structured at Δs 0.
- **Relaxed area** (valid pixels with w_I < 0.5), per image and pooled, for every sweep point of all three arms.

### 5. Pair metrics (the 80 train + val images)

- **Read-out and reporting:** as Phase 2a for every arm point.
  - Registered edge zone, |s(4)|-weighted primary and unweighted alongside; thresholds 0.75 / 0.5 / 0.25 and
    continuous.
  - i recall and b read w_I; m harm with geometry (combined w) and illumination only (w_I).
  - 95 % image-bootstrap CIs (2000, `default_rng(0)`) on every difference vs the frozen default (= hard Δ 0).
  - Relaxed area. Scopes: the 42, the 38, val, val without taiwei_cui_084.
- **Plot:** recall (x) vs harm with geometry (y), both weighted at θ 0.5. One panel per set (the 42, the 38): the hard
  curve as a line through its points in Δ order, the two soft arms as point series, the frozen point marked. A PNG
  drawn with cv2.
- **Decision rule (owner):**
  - A soft arm is adopted if, in **both** the 42 and the 38, some point of it with recall in [frozen − 3, frozen + 3]
    points has lower harm than the hard curve linearly interpolated at the same recall.
  - The 95 % bootstrap CI of that harm difference (soft − interpolated hard) must exclude zero (upper bound < 0).
  - The point must be the same arm and parameter in both sets.
  - **Filled in (mine; flagged):**
    - **Bootstrap:** resampling pairs within the set, i and m pairs resampled separately with replacement; 2000
      resamples, `default_rng(0)`; one index draw shared by all arms. Rates are |s(4)|-weighted; each replicate
      recomputes the hard curve and the soft point.
    - **Interpolation:** the hard curve is the piecewise-linear path through its points in Δ order. At recall r it is
      the lowest harm among segments whose recall interval contains r.
      - A point whose recall lies outside the hard curve's recall range (point estimate) is not eligible.
      - In a replicate where it falls outside, the nearest end segment is extended linearly.
    - **"Closest to frozen recall"** = the smallest mean over the 42 and the 38 of |recall − frozen recall|.

## Failure decomposition of the frozen default h29_h35sb (owner, 2026-12-11; diagnostic, no decision rule; registered before computing)

- **Where:** worktree ../codebase-cbase, branch cbase-p1. Code illumination_edge/cbase_diag.py (log_chromaticity env).
  Outputs illumination_edge/outputs/cbase_diag/ (git-ignored; SHA-256 in DECISIONS.md). No detector code changes.
- **Inputs (Phase 1 step 6 frozen side, gated there):**
  - raw step (`step_raw` `illum`);
  - pre-release material M0 (frozen runner arm h29, `material`) and released material M1 (arm h29_h35sb);
  - the final illumination pixels F = raw & ~(dist_to(M1) ≤ 2);
  - the exporter's w_I (`w_illum`) and combined w (`w_union`); w_geom (geom_v1_1 `w`).
  - Labels, zones and weights as Phase 1b step 7 (phase4b labels, |s(4)| = w4, Z(q) = `validation.band`).
- **Read-out:** the registered edge zone Z(q). Failure means some zone pixel's weight is < 0.5. Distances use
  `common.dist_to`.
- **Reporting:** the 42 and the 38 separately; weighted (Σ w4) and unweighted counts, and their shares of all pairs of
  that type in the set.

### 1. Harmed m pairs (no-exemption: some zone pixel has w < 0.5)

- Flags on Z(q): geometry relaxed G = some zone pixel with w_geom < 0.5. Illumination relaxed I = some zone pixel with
  w_I < 0.5. Check: harmed ⇔ G or I.
- **Responsible step pixels** R(q) = the pixels p ∈ F for which some zone pixel x with w_I(x) < 0.5 has
  1 − 0.95·g(|x − p|) < 0.5, with g the frozen fall-off in float32 (that is, |x − p| < 3.13 px).
- **Cause, the first that applies:**
  - a. **geometry-only:** G and not I.
  - b. **released:** I, and some p ∈ R(q) has dist_to(M0)(p) ≤ 2. Since p ∈ F, it is > 2 px from M1, so the release
    rule freed it.
  - c. **gate miss:** I, not b, and some zone pixel is in M0.
  - d. **material silent:** I, not b, and no zone pixel is in M0.
- **Overlap (reported):** harmed pairs with both G and I. They are assigned to b–d by the order.

### 2. Photometry of the crossing (harmed m pairs per cause; all m pairs as the reference)

- **Patches:** squares (2r + 1)² around A and B, with r the endpoint's radius (half_a, half_b), clipped to the image;
  valid pixels only (0 < I < 65000 in every channel).
- **d** = mean over patch A of log(max(I, 1)) minus the same over patch B (3-vector).
- **ISD:** u = the raw ISD map sampled bilinearly at the located edge point a + edge_pos·(B − A)/|B − A|, normalised.
- d∥ = (d·u)·u, d⊥ = d − d∥. **r = |d⊥| / |d|**.
- **Bins:** [0, 0.1), [0.1, 0.25), [0.25, 0.5), ≥ 0.5; "undefined" if a patch has no valid pixel or |d| = 0.

### 3. Thin-structure flag (harmed m pairs)

- **Band:** pixels within 1 px of the A–B segment over its whole length (`validation.band`'s geometry without the
  edge_pos window), each with its position t along A → B.
- **Polarity of a pixel:** sign of ∇G·(B − A)/|B − A|, where G = cv2.GaussianBlur(L, σ 2) and ∇ = `np.gradient`.
  L = log(max(Y, 0) + 1e-3·p99(Y over valid pixels)), with Y = Rec.709 luma of linear RGB and valid = no channel
  ≥ 0.98·65535 (the step detector's preprocessing).
- **Main crossing:** the raw band pixels inside Z(q). If there are none, the raw band pixel nearest edge_pos.
  - Its polarity = sign of the summed projections; its position t_main = their mean t.
- **Flag:** some raw band pixel with |t − t_main| ≤ 6 has the opposite polarity. Reported per cause, plus the count
  with no raw band pixel at all (flag undefined).

### 4. Missed i and b pairs (no zone pixel with w_I < 0.5)

- **Cause:**
  - a. **step miss:** no raw step pixel in Z(q);
  - b. **subtracted:** raw step pixels in Z(q), all within 2 px of M1 (checked).
- **Splits:**
  - (a) by blur width — rise v2 on the A–B segment (Amendment 1), bins ≤ 4, 4–8, 8–16, > 16 px; "not measured" where
    Δ < ln 1.1 — and by glossy image (split100.json `glossy_pool`);
  - (b) by r (the bins of item 2) and by glossy image.
- **Rise v2 in this env:** L smoothed at σ 1 as `smooth_and_gradient`: the mask-normalised `ndi.gaussian_filter(mode
  "constant", truncate 4)`, which is what skimage's gaussian calls.
  - Gate: on every i pair of the 80, rise v2 equals Phase 1 step 6's pairs.jsonl value (|Δ| ≤ 1e-6, the same NaN
    pattern).

### 5. Panels

- **Per cause** (m: a–d; i: a, b; b: a, b): up to 5 harmed or missed pairs over the 80, the highest w4 first.
- **One PNG per cause.** One row per pair: a square crop centred on the segment midpoint, side max(64, 4 × segment
  length), clipped, shown at 256 px (nearest). Four tiles:
  - the image (tone-mapped) with the segment (yellow), A (red), B (green) and Z(q) (cyan);
  - the raw step (white) with F (cyan);
  - the material (M0 grey, M1 white);
  - the final w (grey).
- Each row is labelled with the image, pair id, set, w4 and r.

## Sobel base detector: a continuous 7 × 7 / 9 × 9 OpenCV Sobel base, setup and build (owner, after Prof. Maxwell; registered 2026-12-11, before any labelled computation)

- **Where:** worktree ../codebase-sobel, branch sobel-base (from cbase-p1 0e4e310). Library edges/sobel_base.py
  (OpenCV and numpy only); tests edges/tests/test_sobel_base.py (metrics env); driver illumination_edge/sobel_base_run.py
  (log_chromaticity env); the step-detector loader's half of the parity check runs in the edges env
  (illumination_edge/sobel_base_tiffhash.py).
  - Caches: edge_pipeline/outputs/sobel_base/k{3,7,9}/<stem>.npz + <stem>.json.
  - Reports and panels: illumination_edge/outputs/sobel_base/.
  - Both are git-ignored; their SHA-256 go in DECISIONS.md.
- **Scope:** a new detector, its caches and a threshold-free evaluation. The frozen default (h29_h35sb, configuration
  3) stays the default and is not touched. Nothing here touches the loss, the smoothness weights or the per-image
  optimum. There is no decision rule and nothing is adopted.
- **Images:** the 80 train + val images (`sources.jobs_42`, `sources.jobs_38`), behind the split guard; no test image
  is read. Each image's TIFF and ISD come from `sources.set_config` of its set, through Phase 1 step 6's per-stem input
  links (outputs/cbase_p1/step6/inputs).
- **No Pillow, scikit-image or imageio on image data** anywhere in the detector or the driver. Panels are written with
  cv2.imwrite after explicit scaling to 8 bits and are never read back.

### 1. Detector (label-free)

- **Load:** cv2.imread(IMREAD_UNCHANGED) → uint16 BGR → cv2.cvtColor(COLOR_BGR2RGB). Linear RGB, black level 0: the
  stored TIFFs are already black-subtracted and white-balanced.
- **Log:** log I = log(max(I, 1)) per channel, the pipeline's `common.log_rgb` (float64), cast to float32.
- **ISD:** the stored `<stem>_isd.tiff`, read with cv2 IMREAD_UNCHANGED. It is in R, G, B order under cv2 I/O, so
  there is no channel swap. It is L2-normalised per pixel and oriented to a positive component sum, exactly as
  `edge_pipeline.adapters.isd_field`. It is a per-pixel map.
- **Gradients:** k ∈ {7, 9} are the candidates; k = 3 is a reference only. Per channel c:
  - Gx_c = cv2.sepFilter2D(log I_c, CV_32F, kx, ky, BORDER_REFLECT_101), with (kx, ky) =
    cv2.getDerivKernels(1, 0, k, normalize=True, ktype=CV_32F); Gy_c the same with getDerivKernels(0, 1, k).
  - The normalised kernels have gain 1 on a unit ramp for every k. Gradients are in log units per pixel.
- **Colour-change vector:** J = [Gx Gy] (3 × 2 per pixel), M = JᵀJ = [[a, b], [b, c]], computed in float64.
  - λ_max = (a + c)/2 + hypot((a − c)/2, b).
  - λ_min = det M / λ_max, with det M = |Gx × Gy|² (Lagrange identity, so exactly ≥ 0); 0 where λ_max = 0.
  - e = (cos t, sin t), t = ½ atan2(2b, a − c). x = column, y = row; t in radians, (−π/2, π/2].
  - v = J e (3-vector; its sign is irrelevant); |v| = √λ_max.
- **ISD alignment,** with n the unit ISD at the pixel (renormalised in float64):
  - d_par = |v·n|;
  - d_perp = ‖v − (v·n) n‖;
  - cosθ = d_par / ‖v‖, NaN only where ‖v‖ = 0 exactly.
  - No threshold, no mask: noisy cosθ at tiny |v| is stored as computed.
- **Cache, per image and per k ∈ {3, 7, 9}:** float32 `vmag` (H, W), `v` (H, W, 3), `cos`, `dperp`, `dpar`,
  `e_angle`, `lam_min`, in an npz (savez_compressed).
  - The sidecar .json holds: version 1.0, k, the OpenCV and numpy versions, the input SHA-256s and paths, and the npz
    SHA-256.
  - This is the export_fields convention that edge_pipeline's adapters read. `sobel_base.read_cache` checks the npz
    SHA-256.
- **No threshold, hysteresis, non-max suppression, step test, morphology or validity mask anywhere in the detector.**

### 2. Setup checks (label-free)

- **OpenCV version:** recorded.
- **ksize tests,** float32 input, k ∈ {3, 7, 9}:
  - cv2.Sobel(ksize=k) and getDerivKernels(normalize=True, CV_32F) + sepFilter2D both run.
  - The unnormalised unit-ramp gain is 8, 2048 and 32768; the normalised gain is 1.
  - Unnormalised sepFilter2D equals cv2.Sobel in the interior.
  - A cv2.error or a wrong gain fails the test, with the installed version in the message.
- **I/O audit (report only, no change):** every use of Pillow, scikit-image, imageio, tifffile or another non-OpenCV
  reader on the raw-image path (load → linear → log) of the current detectors and the pipeline.
- **Loader parity, all 80:** sobel_base.load_rgb must equal, bit for bit (dtype, shape, values):
  - (a) the pipeline's loader `common.load_rgb` (cv2), in the same process;
  - (b) the step detector's loader `canny_edges.load_tiff` (tifffile). This runs in the edges env, which has no cv2:
    both sides hash dtype, shape and the C-order bytes with SHA-256, and the hashes are compared.
  - **ISD:** sobel_base.load_isd must equal `adapters.isd_field(cv2.imread(IMREAD_UNCHANGED))` bit for bit.
  - Any mismatch stops the run and is reported.

### 3. Synthetic tests (label-free; k ∈ {3, 7, 9})

- **Setup:** all-valid float32 planes, 256 × 256. The base log is (7, 8, 9). The colour direction is the fixed unit
  vector n0 = (0.45, 0.60, 0.66)/‖·‖, also used as the ISD. Read-outs come from the interior (≥ 2k px from the border).
- **(a) Ramp along n:** L = base + s·x·n0, s ∈ {0.01, 0.1, 0.5}. Report:
  - max |(|v| − s)|/s;
  - max |cosθ − 1|;
  - max d_perp / s.
- **(b) Step perpendicular to n:** a sharp step of height 0.5 along u = (n0 × (1, 0, 0))/‖·‖. On the edge pixels
  (|v| ≥ half its maximum), report:
  - max cosθ;
  - max |d_perp − |v||.
- **(c) Blurred step:** L = base + h·Φ(x′/σ_b)·n0 with h = 1, along a row. The penumbra width w is the 10–90 % rise,
  σ_b = w / 2.5631, for w ∈ {2, 4, 8, 16}. w = 0 is the ideal step at a pixel boundary.
  - The profile is |v| along a centre row.
  - Report: peak; FWHM (the half-maximum crossings, linearly interpolated, in px); and Σ|v| over the row (≈ h, as a
    check).
- **(d) Anisotropy at 0°, 22.5° and 45°:**
  - the ramp of (a) with s = 0.1: mean |v| / s over the interior;
  - the blurred step of (c) for w ∈ {0, 2, 4}, rendered at angle φ by 8 × 8 supersampling of the pixel area (so w = 0
    is anti-aliased). Report its peak (max over the interior) and the ratio to the 0° peak.

### 4. Visual panels (label-free)

- **Images:** taiwei_cui_070, 075 and 084, plus acharya_mrudula_072 (the first glossy stem of the 42, train) and
  acharya_mrudula_094 (the first val stem of the 38). The last two were chosen by list order before viewing any
  output.
- **Tiles, one PNG per image (3 × 3):**
  - tone-mapped image;
  - log I (channel mean, scaled from its 1st to its 99th percentile);
  - |v| for k = 7 and k = 9, on a shared scale from 0 to the 99.5th percentile of the two maps of that image pooled;
  - cosθ for k = 7 and k = 9 on [0, 1], display-masked (grey) where |v| ≤ that map's median. Display only.
  - d_perp for k = 7 and k = 9, on the same scale as |v|;
  - the frozen default's illumination-edge mask (outputs/cbase_p1/step6/runner/h29_h35sb `illum`) in white on the dimmed
    image.

### 5. Threshold-free pair evaluation (labelled; the 80)

- **Pairs:** metrics/annotations at tag annotations-v1.1 (`git show`), the "pairs" list, no other filter:
  - i, m and b;
  - s with lighting lit (lit–lit) and with lighting shadow (dark–dark);
  - d with material = same (same-material).
  - Other d pairs are counted and excluded.
- **Sampler:** the frozen scorer's step − material crossing check, `pairs_score.near_segment`'s centre rule.
  - Its pixel set is `m_confusion.seg_hits(q, all-True, tol 1.0)`: every pixel within 1 px of the continuous A–B centre
    segment (a_row = A.y, a_col = A.x, b_row = B.y, b_col = B.x).
  - **s(q, k)** = the max of |v|_k over these pixels. At the argmax (the first maximum in seg_hits' row-major order),
    record cosθ, d_perp and d_par.
- **Reference:** the raw step detector's binary crossing, `near_segment(q, raw step illum)`. Raw step = Phase 1 step 6's
  inputs/raw `illum`.
  - Information only: the frozen default's crossing, near_segment(q, runner h29_h35sb `illum`).
- **Per pair type, per k ∈ {3, 7, 9} (k = 3 as a reference), per scope:**
  - n;
  - quantiles of s: min, 5, 10, 25, 50, 75, 90, 95, max.
  - **Coverage** C(τ) = the share of pairs with s > τ, for τ in np.geomspace(0.005, 2.0, 40) (all 40 kept in the
    JSON). Tabulated at τ ∈ {0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5}.
    - Next to it: the raw step crossing rate on the same pairs, and τ_eq, the τ at which C(τ) equals that rate
      (log-linear interpolation; information).
    - The curves are for i and b. m, s and d are shown as information.
  - **i vs m separability at the argmax:** ROC AUC of cosθ and of −d_perp, with i positive and m negative.
    - Mann–Whitney, ties count ½. Pairs with NaN cosθ are excluded and counted.
    - Image bootstrap CI as information: 2000 resamples, numpy default_rng(0).
    - Both are reported; no winner is picked.
  - **b pairs separately:** quantiles of s, cosθ and d_perp, beside the same for i and m. b is never merged into i or
    m.
  - **Channel-order guard (information):** the i-vs-m AUC of cosθ recomputed with the ISD's channels reversed at the
    same argmax pixel (v from the cache), and the median i-pair cosθ under both orders.
- **Scopes:** the 42 and the 38 separately; train; val; val without taiwei_cui_084; all 80 (information).

### 6. Noise floor (labelled patches)

- **Patches:** every distinct (image, x, y, r) endpoint patch of the pairs in item 5 (all its types).
  - A square (2r + 1)², clipped to the image; valid pixels only (0 < I < 65000 in every channel).
  - The noise-floor statistics use the patch pixels' |v|. The kernel support reaches (k − 1)/2 px outside the patch.
- **Bins:** by the patch's mean log I (the mean over its valid pixels and the 3 channels of log(max(I, 1))), with
  edges (−∞, 5, 6, 7, 8, 9, 10, ∞) in ln DN.
- **Per bin, per k:** the number of patches and of pixels; the median and the 90th percentile of |v|, pooled over the
  bin's pixels.
- **Two patch sources, both reported, neither primary:**
  - all endpoint patches;
  - the patches of s pairs only (both s kinds: they cross no boundary).
- **Scopes:** the 42 and the 38 separately; all 80 (information).
- **Trend (information):** the Spearman ρ between a patch's mean log I and its median |v|, per k and scope.
  - "Larger in dark patches" is read as confirmed if ρ < 0 and the darkest populated bin's median exceeds the
    brightest's, in both sets.
  - Otherwise it is read as refuted, or as mixed if the sets disagree.

### 7. Spot checks

- **Named pairs,** per k ∈ {3, 7, 9}: s, cosθ, d_perp and d_par at the argmax; the argmax pixel; the raw step and the
  frozen default's crossings.
  - 070, i pair t=1794176887209 (the step detector's gap at a thin shadow);
  - 075, m pairs t=1794166422173 and t=1794166444532 (asphalt against a painted road line).
- **084:** check084_groups.py's verbatim rule `group_of(mx, my)` on the segment midpoint, for every i, m and b pair.
  - "Blue-wall right segment" is read as the group **wall cast shadow** (mx ≥ 700, my < 360, below the rail band).
  - "Thin shadow under the handrail" is read as the group **upper rail line**: on all 51 of its i pairs the dark end
    lies inside the thin dark-blue line under the rail (DECISIONS 2026-11-30).
  - Each pair in those two groups gets one row in the JSON. A summary per group × type gives n, and the median s,
    cosθ and d_perp per k.
  - The reading of the two names is mine; the owner may redefine them.

## Edge-profile cue on the Sobel-base caches: thin-shadow-aware, after cast-shadow physics (BIDR) (owner; cache-only diagnostic; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base, worktree ../codebase-sobel. Library edges/edge_profile.py (OpenCV and numpy only on
  image data); driver illumination_edge/edge_profile_run.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/edge_profile/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** the default, the loss, the weights and the optimum are not touched. The 80 train + val images only; no
  decision rule, no adoption.
- **Inputs:** the image (sobel_base.load_rgb, log I = log(max(I, 1)) float32), the unit ISD map (sobel_base.load_isd)
  and the Sobel-base caches k = 3, 7, 9 (version 1.0, SHA-256 checked on read).
- **Pair annotations never feed a descriptor or D_full.** They are read only after every D_full is computed and
  written (D_full is computed in a separate, label-free step, `dfull`).

### 1. Profile at a point x (pixel centre, row y, column x)

- e = (cos t_e, sin t_e), with t_e = the k = 7 cache's `e_angle` at x (x = column, y = row). n = the unit ISD at x,
  constant along the profile.
- **Samples:** t ∈ {−12, −11.5, …, 12} px (49 samples) at (x + t·cos t_e, y + t·sin t_e).
  - Each channel of log I is sampled with cv2.remap(INTER_LINEAR, BORDER_REFLECT_101), with float32 maps in chunks of
    ≤ 30,000 points.
  - cv2's bilinear remap quantises the sub-pixel position to 1/32 px.
- **Profiles:** the 3-channel profile P(t) (kept), and the scalar profile p(t) = P(t)·n.
- The sign of e is arbitrary. Every descriptor below is invariant to t → −t.

### 2. Descriptors (continuous; no threshold in any of them)

- **Flank levels:** L = the median of p over t ∈ [−12, −8] (9 samples); R = the median over [8, 12].
- **Depth:** c = max p − min p over all 49 samples.
- **Deviation:** ℓ(t) = (L + R)/2 + (R − L)·t/20, the straight line through (−10, L) and (10, R). δ(t) = p(t) − ℓ(t).
  - t\* = the sample in |t| ≤ 8 with the largest |δ| (the first, if tied). D\* = δ(t\*).
- **Band index:** β = |D\*| / (|D\*| + |R − L|). NaN only if both are exactly 0.
  - Calibration, from the definition: a linear ramp gives 0, an equal-flank band gives 1, and an ideal sharp step at
    t = 0 gives 1/3 (its foot deviates by |R − L|/2). The synthetic table (item 6) reports β for blurred steps and
    bands.
- **Polarity:** sign(D\*): −1 is a dark band (or dark foot), +1 a bright one. 0 only if D\* = 0.
- **Band width W:** the FWHM of g(t) = sign(D\*)·δ(t) around t\*.
  - Starting at t\*, the contiguous run of samples with g ≥ |D\*|/2, over the whole profile [−12, 12]. Both ends are
    linearly interpolated at |D\*|/2.
  - A run that reaches t = ±12 is censored, flagged and kept as a lower bound.
  - It is computed everywhere and reported only where β ≥ 0.5 (an analysis filter).
- **Edge width w_e:** the profile is split at t\* into two transitions.
  - Left: from L to p(t\*) over [−12, t\*], amplitude a_l = |p(t\*) − L|. Right: from p(t\*) to R over [t\*, 12],
    amplitude a_r = |R − p(t\*)|.
  - **Width of one transition from level a to level b:**
    - y = sign(b − a)·(p − a) along the transition, and m(t) = the running maximum of y from its start;
    - u10, u90 = the first t at which m reaches 0.1·|b − a| and 0.9·|b − a|, linearly interpolated between samples (the
      start sample if it is already there);
    - the width is u90 − u10, in px. NaN if |b − a| = 0.
  - **w_e = (a_l·w_l + a_r·w_r) / (a_l + a_r)**, the amplitude-weighted mean of the two transitions' widths.
    - For a band with equal flanks it is the mean of both (a_l = a_r).
    - For a step it is that step's own transition, because the deviation's extremum sits at the step's foot or
      shoulder and the other side has (almost) no amplitude.
    - NaN if a_l + a_r = 0.
- **Depth ratio:** q = c / D_full of the image (item 3).
- **Sharpness ratio:** r = |v|_{k=3}(x) / |v|_{k=9}(x), read from the caches at the pixel x. NaN if |v|_{k=9} = 0.
  - Calibration (Sobel-base synthetic): 1.83 for an ideal sharp step, about 1 for a wide ramp.

### 3. D_full per image (label-free, from the image and the caches only; the owner's picks, not tuned)

- **Candidates:**
  - every pixel with finite k = 7 cosθ at or above the image's 90th percentile of finite k = 7 cosθ (its top decile);
  - whose profile (item 1) is step-like, β < 0.5;
  - and has w_e ≥ 4 px (wide, cast-shadow-like).
- **D_full** = the |v|_{k=7}-weighted 75th percentile of the candidates' depth c.
  - Weighted percentile: sort c ascending; D_full is the first c at which the cumulative weight reaches 0.75 of the
    total.
  - NaN if there is no candidate.
- **Written** to dfull.json (per image: D_full, the number of candidates, the cosθ cutoff, the weight sum) before any
  annotation file is opened.
- **Validation (labelled; validation only):**
  - Per i pair (annotations-v1.1), with the lit end from the pair's `lit_end`:
    - the patch means of log I over valid pixels (0 < I < 65000 in every channel) of the (2r + 1)² squares, clipped
      to the image;
    - n̄ = the normalised mean of the unit ISD over both patches' valid pixels;
    - diff = (mean_lit − mean_dark)·n̄.
  - Per image, m_i = the median diff over its i pairs, and the number of i pairs.
  - Reported:
    - the per-image table (D_full, m_i, n_i, set, split, glossy pool);
    - Pearson and Spearman correlations of D_full with m_i over the images with both, for the 42 and the 38 and all 80;
    - median log(D_full / m_i).
  - **Information:** the same against |ρ_K1|, Phase 8d's label-free shadow depth (codebase-prep-8a
    edge_pipeline/outputs/phase8d_rev/rho/<stem>.json, read-only, SHA-256 recorded).

### 4. Pair evaluation (labelled; the 80)

- **Pairs:** annotations-v1.1, types i, m and b.
- **x:** the k = 7 argmax pixel of the Sobel-base sampler (m_confusion.seg_hits centre rule, first maximum).
  - Gate: x equals `at7` of outputs/sobel_base/pairs.jsonl for every pair.
  - All descriptors are computed at x.
- **Colour-ambiguous subset:** i and m pairs with k = 7 cosθ at x ≥ the median k = 7 cosθ of that scope's m pairs.
  - The median is per scope, so each scope has its own subset.
  - b pairs are reported separately: all b pairs, and the b pairs at or above the same cutoff.
- **AUC, i positive against m, on the subset per scope.**
  - Each score is oriented as BIDR predicts, so AUC > 0.5 means the predicted way:

    | score | predicted for i |
    |---|---|
    | −r | softer edges |
    | +w_e | wider edges |
    | −polarity, β ≥ 0.5 pairs only | dark bands |
    | −\|log q\| | depth near the cap |
    | −max(0, log q) | not deeper than the cap |
    | +β | no prediction; raw |

  - Mann–Whitney, ties count ½. NaN scores are excluded and counted.
  - Image bootstrap CI: 2000 resamples, numpy default_rng(0).
- **Logistic regression (a bound on what the descriptors carry jointly, not a detector):**
  - Features: [log r, w_e, β, β·polarity, log q, |log q|]. Pairs with any non-finite feature are excluded and
    counted.
  - Standardised by the training subset's mean and SD (population SD, as StandardScaler).
  - L2-penalised logistic regression with C = 1 and an unpenalised intercept, minimising ½‖w‖² + C·Σ log-loss (the
    scikit-learn default objective). Solved by Newton's method to a gradient norm < 1e-10. scikit-learn is not
    installed; this is numpy.
  - Fit on the train scope's subset (i = 1, m = 0). AUC on the val, val-without-084, val ∩ the 42 and val ∩ the 38
    subsets; the training AUC as information.
  - Coefficients are reported standardised and in original units (w_j / sd_j; intercept b − Σ w_j·mean_j / sd_j).
- **Scatter, one PNG per scope:**
  - w_e (x) against log q (y), on the colour-ambiguous subset;
  - i in blue #257de0, m in orange #f47230 (the reference palette's categorical slots 1 and 2);
  - circle for a band (β ≥ 0.5), square for a step;
  - a legend, a recessive grid, a dashed line at log q = 0. Drawn with cv2.
  - Points with non-finite coordinates are dropped and counted in the title.
- **Scopes:** the 42, the 38, train, val, val without taiwei_cui_084, all 80 (information).

### 5. Thin stratum (analysis thresholds only)

- **Thin:** β ≥ 0.5 and W ≤ 8 px, with W not censored.
- Per scope, for i and m (all pairs, and the colour-ambiguous subset):
  - counts;
  - the quantiles (10, 25, 50, 75, 90) of r, w_e, β, W, c, q and log q;
  - the shares with polarity −1, with q > 1.5, with |log q| ≤ log 1.5, and with q < 1/1.5.
- **BIDR-consistent (analysis):**
  - polarity −1, and
  - either |log q| ≤ log 1.5 (a full shadow), or q < 1/1.5 with w_e ≥ W/2 (a shallow band whose edges take at least
    half its width: soft, rounded).
- Reported: its share among thin i and among thin m. A thin m band breaks it if it is bright (polarity +1), deeper than
  1.5·D_full, or shallow with sharp edges.

### 6. Synthetic calibration (label-free)

- **Setup:** as Sobel base item 3, with ISD n0.
- **Shapes:**
  - steps of height 1 with 10–90 % width w ∈ {0, 2, 4, 8} px;
  - dark bands of depth 1 with equal flanks: width (the FWHM of the band) ∈ {2, 4, 8} px, edge 10–90 % width ∈
    {0, 2, 4} px;
  - a step of height 1 plus such a band.
- **At the profile centre:** β, polarity, W, w_e, c and r.

### 7. Spot checks

- **Pairs** (all descriptors, plus D_full and q):
  - 070: i t=1794176887209 (thin shadow); t=1794165897383 (thin shadow under the car; type b in annotations-v1.1).
  - 075: m t=1794166422173 and t=1794166444532 (asphalt against a painted line).
  - 075: m t=1794171590032, t=1794171588342 and t=1794166135247 (manhole seams).
  - 075: m t=1794171635191 and t=1794171617879 (postbox).
  - 084: every i and m pair in check084_groups.py's group "upper rail line" (the verbatim group_of rule on the segment
    midpoint).
- **Profile plot,** one PNG per named pair and a grid per 084 group × type (cv2):
  - p(t);
  - L and R over their flank windows;
  - the line ℓ(t);
  - the full-shadow level max(L, R) − D_full;
  - the descriptors in the title.

### Amendment 1 to the edge-profile cue (registered 2026-12-11, after the unit tests and before any image computation)

- **Change to item 2's w_e:** each transition is traversed from its flank toward t\*.
  - Left: from level L to level p(t\*), from t = −12 toward t\* (as registered).
  - Right: from level R to level p(t\*), from t = 12 toward t\*. Registered was "from p(t\*) to R over [t\*, 12]".
  - The running maximum, u10, u90 and the width |u90 − u10| are as registered, with t measured along the traversal.
- **Why:** with the registered right transition, w_e was not invariant to t → −t. On random-walk profiles, reversed
  profiles gave different w_e. The sign of e is arbitrary, so the invariance claimed in item 1 must hold. With this
  change it does (unit test).
- **Nothing else changes.** The weighted quantile is as registered, the first c at which the cumulative weight
  reaches 0.75 of the total. A wrong expectation in the test (not the code) was corrected.

## Edge-profile cue, rerun: a peak full-shadow depth, colour versus profile, softness on steps, a gated band rule (owner; cache-only; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base. Library edges/edge_profile.py (adds `candidates` and `d_peak`); driver
  illumination_edge/edge_profile_v2.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/edge_profile_v2/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** no change to the default, the loss, the weights or the optimum. The 80 train + val images; no test image.
- **Inherited unchanged** from "Edge-profile cue on the Sobel-base caches" (with Amendment 1): the profile, the
  descriptors (L, R, c, β, polarity, W, w_e, r), the k = 7 argmax pixel, the pairs (annotations-v1.1), the image
  bootstrap (2000 resamples, numpy default_rng(0)) and the numpy logistic regression (L2, C = 1, unpenalised
  intercept, standardised by the training mean and population SD).
- **Scopes:** the 42, the 38, train, val, val without taiwei_cui_084, all 80 (information).

### 1. Full-shadow depth by peak (label-free; computed and hashed before any annotation file is opened)

- **Candidates:** exactly those of the first run (top decile of finite k = 7 cosθ, β < 0.5, w_e ≥ 4 px), with depth c
  and weight |v|_{k=7}.
  - Gate: the first run's estimator, recomputed from these candidates, equals dfull.json's D_full bit for bit on
    all 80.
- **Peak estimator D_peak:**
  - x = log c over candidates with c > 0 (any with c = 0 are counted and dropped).
  - Bandwidth by Silverman's rule on x, unweighted: h = 0.9·min(SD, IQR/1.34)·n^(−1/5), with SD the sample SD (ddof
    1), IQR = P75 − P25 (numpy linear) and n the number of candidates.
  - Density: f(g) = Σ_i w_i φ((g − x_i)/h) / (h Σ_i w_i), with w_i = |v|_{k=7}, on 4096 equally spaced points g from
    min x − 3h to max x + 3h.
  - D_peak = exp(g\*), where g\* is the grid point with the highest density (the first, if tied).
- **Confidence, recorded per image:**
  - prominence = f(g\*) / (the mean of f over the grid points within [min x, max x]);
  - n candidates, h, and the local maxima of f (positions and heights).
- **Written** to dpeak.json and hashed before the labelled step.
- **Validation (labelled), per scope, for both estimators (D_old = the first run's D_full, and D_peak):**
  - **References:** per image, over its i pairs, the median and the 75th percentile (numpy linear) of diff = (patch
    mean lit − patch mean dark)·n̄, exactly as the first run's validation. Images without i pairs are omitted.
  - **Reported:** the Spearman ρ of the estimator with each reference, and the median over images of
    estimator / reference.
  - **Five worst images per estimator:** the largest |log(estimator / i-pair median)| over all images with ≥ 1 i pair,
    with n_i shown.
- **Adoption rule (decided on train only, i.e. the 60 train images that have i pairs):** D_peak replaces D_old for
  items 2–5 if and only if, on train:
  - Spearman(D_peak, i-pair median) ≥ Spearman(D_old, i-pair median), **and**
  - median(D_peak / i-pair median) ∈ [0.8, 1.25].
  - Otherwise D_old is kept, and that is stated.
  - Val is reported and is not used to decide.
- **q** = c / D_adopted everywhere below.

### 2. Do the profile cues add to colour direction? (labelled)

- **Population:** all i and m pairs of each scope, at the k = 7 argmax pixel. b pairs are reported separately
  (counts and the medians of each feature).
- **Colour features** at the argmax, from the Sobel-base k = 7 cache:
  - θ = atan2(d_perp, d_par). This equals arccos(cosθ) but stays finite near 0. A pair with d_perp = 0 exactly has θ
    = 0 and is excluded from any model that uses log θ (counted).
  - The features are [log θ, log d_perp].
- **Profile features:** [log r, β, log q, |log q|].
- **Models:** colour only, profile only, and combined (both sets). Each is fitted on all train i and m pairs with
  finite features (i = 1, m = 0), standardised on train.
- **Scored on:** val, val without 084, val ∩ the 42 and val ∩ the 38 (and train in-sample, as information), each on:
  - all pairs with finite features in all three models (the same pairs for every model);
  - the **strictly colour-ambiguous subset** (information only): θ ≤ α.
    - α = the image's angle between grey (1, 1, 1)/√3 and n̄_img, the normalised mean of the unit ISD over all its
      pixels (the Sobel-base build's `isd_mean`).
    - The models are not refitted on the subset.
- **Reported:**
  - the AUC of each model, with an image-bootstrap CI;
  - **the decisive number:** combined − colour only, with a paired image-bootstrap CI (the same resamples for both
    models);
  - the combined model's coefficients, standardised and in original units.
- **Information:** the share of i and m pairs in the strict subset, per scope.

### 3. Softness without the band effect (labelled)

- The Spearman ρ between log r and β over all i and m pairs, per scope (and with b added, as information).
- The i-vs-m AUC of −r, per scope, on steps only (β < 0.5) and on bands only (β ≥ 0.5), all i and m pairs, with
  image-bootstrap CIs.

### 4. Gated band rule for thin bands (labelled)

- **Thin bands:** β ≥ 0.5 and W ≤ 8 px, W not censored, among all i and m pairs.
- **Shadow-consistent(t):** polarity −1 and q ∈ [1/t, t]. The registered tolerance is t = 1.5; t = 1.25 and t = 2 are
  reported as information.
- **Per scope:** the number of thin i and thin m, and the fraction of each that is shadow-consistent.
- **The three rules, on thin pairs only.** Each rule is scored on its own decision; colour's later decision is not
  modelled.

  | rule | thin i kept as illumination | thin m treated as material |
  |---|---|---|
  | no band prior: every thin band is left to colour | all (recall 1) | none (catch 0) |
  | ungated band prior: every thin band is material | none (recall 0) | all (catch 1) |
  | gated band prior: material unless shadow-consistent | the shadow-consistent i (recall = their share) | the non-consistent m (catch = their share) |

  - Thin-i recall = the share of thin i kept as illumination. Thin-m catch = the share of thin m treated as material.
- CIs: image bootstrap, for the gated rule's recall and catch.

### 5. Spot checks (with D_adopted)

- The pairs of the first run's item 7: 070 t=1794176887209 and t=1794165897383; 075 t=1794166422173,
  t=1794166444532, t=1794171590032, t=1794171588342, t=1794166135247, t=1794171635191 and t=1794171617879; 084
  "upper rail line" i and m.
- **Reported:** all descriptors including r, plus θ, α, q with D_adopted, and shadow-consistent(1.5).
- **Plots:** profile plots with the full-shadow line max(L, R) − D_adopted; the two 084 grids.
- **Gate:** the descriptors other than q equal the first run's pairs.jsonl for every pair.

## Signed lightness cue on the Sobel-base caches (owner; cache-only; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base. Library edges/signed_lightness.py (numpy); tests edges/tests/test_signed_lightness.py;
  driver illumination_edge/signed_lightness_run.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/signed_lightness/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** no change to the default, the loss, the weights or the optimum. The 80 train + val images; no test image.
- **Inherited unchanged from "Edge-profile cue, rerun":**
  - the pairs, the type filter and the k = 7 argmax pixel x (its pairs.jsonl `at`);
  - θ = atan2(d_perp, d_par), log d_perp, log r, β, log q (D_old, kept by the rerun's adoption rule), |log q| and
    polarity;
  - the strictly ambiguous subset (θ ≤ α_img, with α_img the image's mean-ISD angle from grey);
  - the logistic regression (numpy, L2, C = 1, standardised on train, unpenalised intercept), fitted on all train i
    and m pairs with finite features;
  - the image bootstrap (2000, numpy default_rng(0), paired across models);
  - the scopes.

### 1. Definitions

- **Frame,** g = (1, 1, 1)/√3 and n = the per-pixel unit ISD at x (sobel_base.load_isd, renormalised in float64):
  - α = arccos(n·g);
  - u = (g − (g·n) n)/‖·‖, the projected grey axis;
  - w = n × u.
  - Where sin α < 1e-6, u is undefined: ℓ and c_out are NaN, and the count is reported.
- **Vectors at x** (k = 7 cache): v (3-vector) and |v| = ‖v‖ (float64).
  - Oriented vector: v_o = s·v, with s = sign(v·n), and s = +1 where v·n = 0 exactly.
- **Signed lightness** ℓ = (v_o·u) / (|v| sin α). It is 1 for a pure lightness change (v ∥ g), 0 for a shadow (v ∥ n),
  and sin ε / sin α for v = n cos ε + u sin ε.
- **Chromatic component** c_out = |v_o·w| / |v|. It is 0 inside the lightness–shadow plane and 1 along w.
- Both are NaN where |v| = 0. For the models ℓ is clipped to [−3, 3]; the share clipped is reported. Quantiles use the
  unclipped ℓ.
- **Unit tests** (must pass before any image computation):
  - v = c·g gives ℓ = 1 and c_out = 0, for c > 0 and c < 0;
  - v = c·n gives ℓ = 0;
  - v = c·(n cos ε + u sin ε) gives ℓ = sin ε / sin α;
  - v ∥ w gives ℓ = 0 and c_out = 1;
  - −v gives the same ℓ and c_out as v;
  - sin α < 1e-6 gives NaN.

### 2. Models (fit on all train i and m pairs, scored on val)

- **colour (baseline):** [log θ, log d_perp], identical to the rerun's. Check: its val AUC on all val pairs reproduces
  0.829.
- **colour + signed:** [log θ, log d_perp, ℓ, c_out].
- **interaction (information only; it can trigger nothing):** [log θ, log d_perp, ℓ, c_out, log r, β, log q, |log q|,
  log r·(1 − β), polarity·β, |log q|·(1 − β)].
- **Evaluation pairs:** those with finite values for every feature of the three models (the same pairs for every
  model), all pairs and the strictly ambiguous subset.
- **Evaluation scopes:** val, val without 084, val ∩ the 42 and val ∩ the 38; train in-sample as information.
- **Reported:** each model's AUC with an image-bootstrap CI, and each model minus colour with a paired CI.

### 3. Decision summary (fixed now; no adoption decision in this run)

- **Primary:** Δ = AUC(colour + signed) − AUC(colour), single-point features, on the **val strictly ambiguous subset**.
- **Secondary:** the same Δ on **all val pairs**.
- Both again on **val without 084**.
- **For each:** Δ, its paired image-bootstrap 95 % CI, and for each t ∈ {0, +0.01, +0.02, +0.03, +0.05}:
  - whether Δ ≥ t;
  - whether the CI lower bound ≥ t;
  - the share of bootstrap resamples with Δ ≥ t.
- **Everything else is information only:** the interaction model, the tangent-averaged variant, the α terciles and the
  other scopes.
- **Nothing is adopted in this run.** The decision is the owner's, after reading this table.

### 4. Further read-outs (information only)

- **Univariate, on the strictly ambiguous subset per scope:** the AUC of −ℓ and of −c_out (i positive), with
  image-bootstrap CIs.
- **Distribution of ℓ** (unclipped; quantiles 5, 10, 25, 50, 75, 90, 95) for i, m and b, on all pairs and on the
  strictly ambiguous subset, per scope. Also reported: the NaN count and the share outside [−3, 3].
- **α terciles:**
  - per image, the median over all its pixels of the per-pixel α (label-free);
  - the 80 images are split at the 33.33rd and 66.67th percentiles of that median;
  - on the val images of each tercile: Δ (colour + signed − colour), with a paired CI, on all pairs and on the strict
    subset. The models are not refitted.
- **Tangent-averaged variant:**
  - e⊥ = (−sin t_e, cos t_e), with t_e the k = 7 `e_angle` at x, which is the edge tangent.
  - Samples at x + s·e⊥ for s ∈ {−3, −2.5, …, 3} (13): the cache's v and |v| are read with cv2.remap, INTER_NEAREST
    and BORDER_REFLECT_101. Nearest-neighbour is used because the sign of v is arbitrary per pixel, and bilinear
    mixing could cancel opposite-signed neighbours.
  - Each sample is oriented with the ISD at x, v_o,s = sign(v_s·n_x)·v_s.
  - v̄ = Σ |v|_s v_o,s / Σ |v|_s.
  - From v̄ and n_x: θ̄ = atan2(d_perp, d_par), d_perp, ℓ̄ and c_out (as item 1, with |v̄|).
  - The colour and colour + signed models are refitted on train with the averaged features and scored on val (all
    pairs and the strict subset). Reported: both AUCs and their paired difference.

### 5. Spot checks

- **Pairs:**
  - 075 painted line t=1794166422173 and t=1794166444532;
  - 075 postbox t=1794171635191 and t=1794171617879;
  - 075 seams t=1794171590032, t=1794171588342 and t=1794166135247;
  - 070 t=1794176887209 (thin shadow) and t=1794165897383 (b, under the car).
  - At x: α (per pixel), α_img, θ, ℓ and c_out, single-point and tangent-averaged.
- **084 upper rail line** i and m groups: n, and the quantiles (25, 50, 75) of α, θ, ℓ and c_out.

## Image-recalibrated ISD and texture continuity (owner; cache-only diagnostic; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base.
  - Library: edges/isd_recal.py (mean shift on the sphere, tiles) and edges/texture.py (flank windows), numpy +
    OpenCV; tests in edges/tests/.
  - Driver: illumination_edge/isd_texture_run.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/isd_texture/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** no change to the default, the loss, the weights or the optimum. The 80 train + val images; no test image.
  **Nothing is adopted in this run.**
- **Inherited unchanged from the last two runs:**
  - the pairs, the k = 7 argmax pixel x, and the colour baseline [log θ, log d_perp] (θ = atan2(d_perp, d_par) at x
    against the per-pixel map ISD);
  - the strictly ambiguous subset θ ≤ α_img (map-based);
  - the profile features (log r, β, log q with D_old, |log q|);
  - the logistic regression (numpy, L2, C = 1, standardised on train), fitted on all train i and m pairs with finite
    features;
  - the image bootstrap (2000, default_rng(0), paired);
  - the scopes.
- **Notation:** v = the k = 7 cache's vector, |v| its norm, n_map(p) = the per-pixel unit map ISD (sobel_base.load_isd,
  float64-renormalised), g = (1, 1, 1)/√3.
- **Orientation:** v_o = v·sign(v·n) toward the reference n in use (sign 0 → +1).
- **Angle:** ∠(a, b) = arccos of the clipped dot product of unit vectors, in degrees.

### 1. ISD recalibrated from the image (label-free; computed and hashed before any annotation file is opened)

- **Candidates:** pixels p with
  - finite |v|(p) ≥ the image's 90th percentile of |v| (numpy linear, over all pixels), and
  - ∠(v_o(p), n_map(p)) ≤ 10°.
  - Each gives the unit direction d_p = v_o/|v| (oriented to n_map(p)) and the weight |v|(p).
- **Start:** n_0 = the component-wise median of n_map over all pixels of the image, normalised ("the median map ISD",
  n_med).
- **Mean shift on the unit sphere:**
  - von Mises kernel K(d, m) = exp(κ (d·m − 1)), κ = 1/σ² with σ = 1° in radians (κ ≈ 3283);
  - m ← normalise(Σ_p |v|_p K(d_p, m) d_p), until the step is < 1e-9 rad or after 1000 iterations;
  - n_emp = the converged m.
- **Reported per image:**
  - ∠(n_emp, n_med);
  - ∠(n_emp, g) and α_med = ∠(n_med, g);
  - the number of candidates and the iterations;
  - the relative mode density f(n_emp) / f̄. Here f(m) = Σ |v| K(d, m) / Σ |v|, and f̄ is the |v|-weighted mean of f
    over a random subsample of ≤ 2000 candidates (numpy default_rng(0)), whose f is computed against all candidates.
- **Flags:**
  - moved: ∠(n_emp, n_med) > 5°;
  - toward grey: α_med − ∠(n_emp, g) > α_med/2.
- **Local version (information only):**
  - tiles of 256 × 256 px with stride 128 (the last tile on each axis is aligned to the far edge);
  - the same candidate rule, with the mean shift started at n_emp if the tile has ≥ 200 candidates, else n_emp;
  - each tile mode is placed at its tile centre. The per-pixel local map is the bilinear blend of the four
    neighbouring tile modes on the centre grid (clamped outside it), renormalised.
  - Tile modes and centres are stored; the map is rebuilt at the needed pixels.
- **Written to** isd_emp.json and hashed before the labelled step.

### 2. ISD validation (labelled; annotations never feed n_emp)

- **i-pair ISD of an image:** n_i = normalise(Σ_q v_o(x_q)) over the image's i pairs q at their argmax x_q, with v
  oriented to n_map(x_q). This is the |v|-weighted mean of the unit oriented directions.
- **Per image (with ≥ 1 i pair):**
  - ∠(n_med, n_i);
  - ∠(n_map at i, n_i), with n_map at i = normalise(Σ_q |v|_q n_map(x_q));
  - ∠(n_emp, n_i);
  - ∠(local n_emp at i, n_i), the |v|-weighted mean of the local map at the x_q.
- **Medians of each over images, per scope.**

### 3. Recalibrated colour features

- θ_emp = atan2(‖v − (v·n_emp) n_emp‖, |v·n_emp|) at x, and d_perp_emp = |v| sin θ_emp.
- Local: the same with the local map at x (θ_loc, d_perp_loc).

### 4. Texture continuity across the edge

- **Brightness:** b = log I · g (log I = sobel_base.log_image).
- **Two flank windows at x,** with e = (cos t_e, sin t_e) (the k = 7 `e_angle`) and e⊥ = (−sin t_e, cos t_e):
  - the near-side windows t ∈ [6, 16] and t ∈ [−16, −6] along e;
  - s ∈ [−8, 8] along e⊥;
  - a grid with 0.5 px spacing (21 × 33 samples), sampled with cv2.remap(INTER_LINEAR, BORDER_REFLECT_101).
- **Per window:**
  - subtract the least-squares plane a0 + a1 t + a2 s;
  - energy E = 1.4826·median(|res − median(res)|);
  - orientation histogram: cv2.Sobel 3 × 3 (dx = 1 and dy = 1 separately, CV_32F, scale 1/8, BORDER_REFLECT_101) on
    the residual grid; angle mod 180° in 8 bins of 22.5°, magnitude-weighted, L1-normalised;
  - the mean b of the window.
- **Features:**
  - T_E = |log(E_left / E_right)|, NaN if either E is 0;
  - T_O = 1 − (h_l·h_r)/(‖h_l‖ ‖h_r‖), NaN if either histogram is all 0.
  - A shadow should give both ≈ 0.
- **Noise check:** the Spearman ρ between T_E and the darker window's mean b, over i pairs, per scope.

### 5. Geometry overlap (information only)

- The geom_v1_1 stored full-resolution combined weight `w` (Phase 1 step 6's inputs/geom/<stem>.npz, float16 read as
  float32).
- **Geometry-covered:** w(x) < 0.5 at the argmax pixel, the project's binary geometric-edge rule (`edge_thr`).
- **Reported:** the covered fraction for i and m (and b), on all pairs and on the strictly ambiguous subset, per
  scope.

### 6. Models (fit on all train i and m pairs; scored on val)

| model | features | role |
|---|---|---|
| colour (baseline) | [log θ, log d_perp] | |
| recal | [log θ_emp, log d_perp_emp] | |
| colour + texture | [log θ, log d_perp, T_E, T_O] | |
| recal + texture + profile | [log θ_emp, log d_perp_emp, T_E, T_O, log r, β, log q, \|log q\|] | information |
| local recal | [log θ_loc, log d_perp_loc] | information |

- **Evaluation pairs:** those with finite values for every feature of all five models. The same pairs serve every
  model, on all pairs and on the strict subset.
- **Check:** the colour baseline's val AUC reproduces 0.829 on the last runs' evaluation set; any pair this run drops is
  counted.
- **Scopes:** val, val without 084, val ∩ the 42, val ∩ the 38; train in-sample as information.
- **Reported:** each AUC with an image-bootstrap CI, and each model minus colour with a paired CI.

### 7. Decision summary (no adoption in this run)

- **Co-primary** (fixed now), each on the **val strictly ambiguous subset:**
  - **A.** recal − colour;
  - **B.** colour + texture − colour.
- **Secondary:** A and B on all val pairs.
- Each also on val without 084.
- **For each:** Δ, its paired 95 % CI, and for each t ∈ {0, +0.01, +0.02, +0.03, +0.05}: Δ ≥ t, CI low ≥ t, and
  the share of resamples with Δ ≥ t.

### 8. Also reported

- **Univariate AUCs** (i positive), strict subset per scope, with CIs:
  - −θ_emp against −θ;
  - −T_E and −T_O, on steps (β < 0.5) and on bands (β ≥ 0.5).
- **The models' coefficients,** standardised and in original units.
- **Spot checks:** θ, θ_emp, θ_loc, T_E, T_O and geometry-covered, with the window means and E, for:
  - 075 t=1794166422173, t=1794166444532, t=1794171635191, t=1794171617879, t=1794171590032, t=1794171588342 and
    t=1794166135247;
  - 070 t=1794176887209 and t=1794165897383;
  - 084 groups "upper rail line" and "wall cast shadow" (check084_groups.group_of, verbatim), i and m: n and the medians
    (IQR) of the same features. Also 084's per-image ∠ values from item 2.

## Shadow-selective ISD recalibration (owner, generalising Maxwell et al. 2019 §3.2; cache-only diagnostic; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base.
  - Library: edges/shadow_isd.py (numpy + OpenCV), with tests in edges/tests/test_shadow_isd.py.
  - Driver: illumination_edge/shadow_isd_run.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/shadow_isd/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** no change to the default, the loss, the weights or the optimum. The 80 train + val images; no test image.
  **Nothing is adopted.**
- **Inherited unchanged:**
  - the pairs, the k = 7 argmax pixel x, and the colour baseline [log θ, log d_perp] (θ against the per-pixel map ISD
    at x);
  - the strictly ambiguous subset (map-based θ ≤ α_img);
  - the logistic regression (numpy, L2, C = 1, standardised on train), fitted on all train i and m pairs;
  - the image bootstrap (2000, rng 0, paired);
  - the scopes;
  - the edge-profile sampler and descriptors (edges/edge_profile.py, with Amendment 1).
- **Notation:**
  - n_map(p) = the per-pixel unit map ISD;
  - n_map = the image's median map ISD (the component-wise median over all pixels, normalised; as in the last run);
  - g = (1, 1, 1)/√3;
  - ∠ in degrees.
- **All values below are the owner's picks,** fixed before computing.

### 1. Candidates per image (annotation-free)

- **Edge centres:** pixels p with finite |v|_7(p) > 0 that are local maxima along e = (cos t_e, sin t_e), with t_e =
  the k = 7 `e_angle`.
  - Test: |v|(p) > |v|(p − e) and |v|(p) ≥ |v|(p + e). The neighbours are sampled with cv2.remap(INTER_LINEAR,
    BORDER_REFLECT_101). The > / ≥ pair breaks ties.
  - If there are more than 20,000 centres, a subsample of 20,000 is taken with numpy default_rng(0).choice (no
    replacement).
- **Profile:** the edge-profile sampler at p (3-channel P(t), t ∈ [−12, 12] step 0.5, p(t) = P(t)·n_map(p)).
- **Filters,** applied in order:
  - **F1, steps only:** β < 0.5 (the edge-profile β of p(t)).
  - **F2, uniform flanks:** with flank windows t ∈ [−12, −6] and [6, 12] (13 samples each), per channel 1.4826·MAD of
    P over the window is ≤ 0.05 in both windows.
  - **F3, a real darkening:** Δ = median P over the brighter flank − median P over the darker flank, per channel. The
    brighter flank is the one whose channel-mean of the flank medians is larger. Every channel of Δ must be ≥ 0.3.
  - **F4, not near grey:** Δ̂·g ≤ 0.9985 (drop if > 0.9985).
  - **F5, prior cone:** ∠(Δ̂, n_map) ≤ 5°.
- **Weight:** w = s·|Δ|, with s = clip((1.83 − r)/0.83, 0, 1) and r = |v|_3/|v|_9 at p (1.83 = the synthetic sharp
  step's r).

### 2. Estimate

- **3D mean shift** on the candidates' Δ vectors (Euclidean, log units):
  - Gaussian kernel exp(−‖Δ_i − M‖²/(2h²)), h = 0.15, weights w;
  - start M_0 = n_map × the w-weighted median of |Δ| (the first |Δ|, ascending, at which the cumulative weight
    reaches half);
  - iterate M ← Σ w K Δ / Σ w K until the step is < 1e-9 or after 1000 iterations.
  - Results: n_sel_raw = M/‖M‖, D_sel = ‖M‖.
- **Inliers:** ‖Δ_i − M‖ ≤ 2h.
- **Confidence:** the inlier count, and the inlier share of the total weight.
- **Fallback ("no correction": n_sel = n_map, D_sel = NaN)** if any of:
  - fewer than 50 candidates;
  - zero total weight, or the kernel weight vanishing at the start;
  - inlier share < 0.3;
  - ∠(n_map, g) ≤ 3.1°.
- **Cap:** if ∠(n_map, n_sel_raw) > 5°, n_sel = n_map rotated toward n_sel_raw by exactly 5° (in their common plane).
  Otherwise n_sel = n_sel_raw.
- **Applying the correction (my registered choice):**
  - R = the rotation taking n_map to n_sel about the axis n_map × n_sel (Rodrigues; the identity under fallback).
  - The corrected per-pixel ISD is R·n_map(p). θ_sel = atan2(d_perp, d_par) of v at x against R·n_map(x), and
    d_perp_sel likewise.
  - This keeps the map's spatial variation, and leaves the features identical to the baseline where there is no
    correction.
  - Information: the global form, θ against n_sel itself.
- **Information, 2D variant:**
  - direction-only mean shift on Δ̂ on the sphere: von Mises with σ = 1° (κ = 1/σ²), weights w, start n_map;
  - inliers: ∠ ≤ 2°;
  - the same fallback, cap and rotation.
- **Information, local variant:**
  - 256 × 256 tiles, stride 128 (last tile aligned to the far edge);
  - per tile, the same candidates (those inside the tile) and the same 3D mean shift, started at the image-level M;
  - the tile uses its own direction if it has ≥ 50 candidates and passes the inlier-share rule, else the image-level
    n_sel;
  - the cap is 5° from n_map; the near-grey rule applies to the whole image;
  - the tile directions are blended bilinearly on the tile-centre grid and renormalised. The per-pixel corrected ISD
    is the rotation n_map → blend(p) applied to n_map(p).
- **Written** to shadow_isd.json (per image: n_map, n_sel, n_sel_raw, the correction size, the candidate counts after
  each filter, the inlier count and share, D_sel, the fallback reason, the 2D result and the tile results), and hashed
  before any annotation file is opened.

### 3. Validation (labelled; annotations never feed the estimate)

- **Candidate selectivity:** at each pair's x, the filters of item 1, without the subsample, with r at x.
  - The cascade's pass shares (edge centre; + F1; + F2; + F3) for i, m and b.
  - The softness-weighted share Σ s·pass / n.
  - As information, the shares after also F4 and F5.
  - Per scope.
- **ISD error:**
  - per image, the i-pair ISD n_i = normalise(Σ_q v_o(x_q)) over its i pairs, oriented to n_map(x_q), as in the last
    run;
  - the angle to n_i of n_map, n_sel, the 2D variant's direction, and the local variant (the |v|-weighted mean of its
    corrected ISD at the i points).
  - Per scope: the medians; the number of images improved (angle < n_map's) and worsened (>); and the same split by
    map quality, "map off" = ∠(n_map, n_i) > 3° against the rest.
- **Full-shadow depth:**
  - D_sel (images without fallback) against the i-pair median and 75th-percentile depths (the rerun's references);
  - Spearman and median ratio per scope, beside D_old on the same images.

### 4. Models (fit on all train i and m pairs; scored on val)

| model | features | role |
|---|---|---|
| colour (baseline) | [log θ, log d_perp] | check: val AUC 0.829 |
| selective | [log θ_sel, log d_perp_sel] | |
| 2D | [log θ_2D, log d_perp_2D] | information |
| local | [log θ_loc, log d_perp_loc] | information |
| global | [log θ_glob, log d_perp_glob] (against n_sel itself) | information |
| colour + depth | [log θ, log d_perp, log q_sel, \|log q_sel\|], q_sel = c / D_sel, with D_old where D_sel is NaN | information |

- **Evaluation pairs:** finite in every feature of every model. Scopes: val, val without 084, val ∩ the 42, val ∩ the
  38; train in-sample as information.

### 5. Decision summary (no adoption)

- **Primary,** fixed now: selective − colour on **all val pairs**.
- **Secondary:** the same on the **val strictly ambiguous subset**.
- Each also on val without 084.
- **For each:** Δ, its paired 95 % CI, and for each t ∈ {0, +0.01, +0.02, +0.03, +0.05}: Δ ≥ t, CI low ≥ t, and
  the share of resamples with Δ ≥ t.
- **Information:** selective − colour on all val pairs, separately for val images with "map off" (item 3) and the
  rest, with paired CIs.

### 6. Spot checks

- **Pairs:** 075 t=1794166422173, t=1794166444532, t=1794171635191, t=1794171617879, t=1794171590032,
  t=1794171588342 and t=1794166135247; 070 t=1794176887209 and t=1794165897383.
- **084 groups:** "upper rail line" and "wall cast shadow", i and m.
- **Per pair:** θ (map), θ_sel, θ_loc, and whether the image's correction applied (and its fallback reason).
- **Images:** gade_surabhi_003, visaria_keval_094 and amir_adnan_005 (they locked onto grey last time). For each, the
  angles to the i-pair ISD of n_map, the last run's n_emp, n_sel, the 2D variant and the local variant.

## Three uses of the ISD-to-grey angle α (owner, after Maxwell et al. 2019; diagnostic only; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base.
  - Library: edges/lightness_channel.py (numpy + OpenCV), with tests in edges/tests/test_lightness_channel.py.
  - Driver: illumination_edge/alpha_run.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/alpha/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:** no change to the frozen default, the loss, the weights or the optimum. The 80 train + val images; no test
  image. **Nothing is adopted; no setting is picked.** Any later choice is made on train and confirmed on val.
- **Notation:**
  - g = (1, 1, 1)/√3;
  - n(p) = the per-pixel unit map ISD;
  - α(p) = ∠(n(p), g) and u(p) = normalise(g − (g·n) n);
  - α_img = ∠(n_med, g), with n_med the image's component-wise median map ISD, normalised (= shadow_isd.json `alpha_map`).
- **Bootstrap:** image-bootstrap CIs throughout (2000, numpy default_rng(0), paired where a difference is reported).
- **Scopes:** the 42, the 38, train, val, val without taiwei_cui_084 (all 80 as information).

### 0. Read-only findings (registered as context)

- **Material detector rule** (log_chromaticity/material_edges.py boundary_strength :107-154; detect :174-201;
  H29 = illumination_edge/candidates_v2.material_h29 :60-79):
  - It compares two oriented half-disks of log RGB (noise-weighted means, radius 4 fine / 6 coarse, 8 orientations,
    guard band).
  - With dm = m_L − m_R: d_par = u·dm along the ISD; d_mu = √(‖dm‖² − d_par²), the in-plane gap.
  - D_mu = max(0, d_mu − 0.06·|d_par|) / √(0.03² + (T_L + T_R)/4) (T = in-plane texture variance minus noise).
  - D = hypot(D_mu, D_tex), maximised over orientations.
  - Edges are kept by NMS plus hysteresis: coarse lo 2 / hi 4 (min length 10); fine NMS > 2 inside the coarse
    support, or fine D ≥ 8 (H29); pieces ≥ 10 px.
  - **Consequence:** for a pure lightness edge (dm = c·g), d_mu = c sin α and d_par = c cos α. The numerator is
    c (sin α − 0.06 cos α), which is 0 for tan α ≤ 0.06, i.e. α ≤ 3.43°. Above that it is small: at α = 6° it is
    0.045c, so with no texture D_mu > 2 needs c > 1.33 log units.
- **Where a channel can be OR-ed in without touching the existing ones:** the released material mask m1 in
  glossy_h35sb.run_image (:93-97), just before illum = raw & ~(dist_to(m1) ≤ 2.0). This is after H29 and H35-SB, so the
  release rule never sees the new channel.
- **SAM:**
  - Phase 8i SAM 2.1 hiera-small label maps exist for all 80 images (codebase-prep-8a
    edge_pipeline/outputs/phase8i/sam/masks/<stem>.npz, key `label` int32 in the stored frame, 0 = no mask).
  - The training branch's SAM-regions partitions (codebase/edge_pipeline/outputs/sam_regions/partition/, keys
    `label`, `boundary`) cover the 60 train images only.
  - SAM is not run here.
- **Configuration 3's per-image optimum pair metrics on disk:** training/outputs/oracle_headroom/rows/snapshot_60.json
  (the 20,000-iteration snapshot graded on the 60 train images; per pair kind, elig_0.10 and fail_0.10). No full
  val row set was found (the L2 grade files hold aggregates and differing rows only). The optimum is reported on
  train only.

### 1. α-scaled lightness channel (a new module; the existing detector is untouched)

- **Edge centres:** shadow_isd.edge_centres on the k = 7 cache (|v| local maxima along e, > behind / ≥ ahead), all of
  them (no subsample).
- **Step:** at each centre, the edge-profile sampler gives P(t) (3 channels). Δ = median P over the brighter flank −
  median P over the darker flank, with flanks t ∈ [−12, −6] and [6, 12]; the brighter flank is the one with the
  larger channel-mean of its medians. So Δ is oriented bright minus dark (as shadow_isd.filters).
- **Implied lightness contrast:** c_imp = (Δ·u(p)) / sin α(p). NaN where sin α(p) < 1e-6. It is kept as a continuous
  map at the centres.
- **Leak guard k:** Δ·u ≥ |Δ|·sin(k·ε0), for k ∈ {0 (off), 1, 2, 3}.
  - ε0 = 1.5205°: the median over the 59 train images with i pairs of ∠(n_med, i-pair ISD), from
    outputs/shadow_isd/results.json (`table[].val.ang_map`; SHA-256 `03a777ac…`). It is a train-only constant.
- **Call at (ρ, k):** centre AND c_imp ≥ ln ρ AND guard k, for ρ ∈ {1.1, 1.25, 1.5, 2.0, 3.0}.
- **Refusal floor f** ∈ {2.0°, 3.1°, 4.0°}: images with α_img < f get no calls ("don't know").
- 5 × 4 × 3 = 60 settings.
- **Material maps:**
  - existing M1 = the frozen runner's h29_h35sb `material` (outputs/cbase_p1/step6/runner);
  - new = M1 ∪ calls(ρ, k).
  - Illumination: existing F = the runner's `illum`; new = raw & ~(dist_to(M1 ∪ calls) ≤ 2.0) (common.dist_to).
  - **Gate:** F == raw & ~(dist_to(M1) ≤ 2.0) on all 80.

### 2. Evaluation of the lightness channel (labelled)

- **Pairs:** annotations-v1.1, types i, m and b.
- **Crossing:** pairs_score.near_segment's centre rule (a True pixel within 1 px of the A–B centre segment), as in the
  failure review.
- **Per setting**, on the images of each scope that the setting's floor does not refuse:
  - **recovered misses** = among m pairs not crossed by M1, the share crossed by the calls;
  - **new false material** = among i pairs not crossed by M1, the share crossed by the calls;
  - b pairs separately (the same share among b not crossed by M1);
  - **i-pair recall** = the share of i pairs crossed by the illumination edges, new − existing;
  - **m-pair false-relaxation rate** = the share of m pairs crossed by the illumination edges, new − existing.
  - Shares are ratios of sums over images. The CIs are image bootstrap, with the differences paired.
  - Information: the same downstream changes on all images of the scope, with refused images unchanged.
- **Primary (fixed now; no pick):** on val, non-refused images, at every setting: the change in the m-pair
  false-relaxation rate and in i-pair recall, with paired CIs. Also on val without 084, and on train.
- **Frontier:** for each floor, the settings (ρ, k) not dominated on train in (recovered misses ↑, new false material
  ↓). A setting is dominated when another is ≥ on recovered and ≤ on new false, and strictly better on one. The
  frontier's val numbers are shown beside it.

### 3. The "don't know" flag

- **The per-image α table** (80 rows): α_img, flagged at each floor, set (42 / 38), split, glossy pool.
- **On flagged images, per floor (information): the share of m and of i pairs crossed by:**
  - (a) the depth channel: geom_v1_1 `depth_w_net` < 0.5, bilinearly resized to full resolution
    (cv2.resize INTER_LINEAR, as the exporter does for w);
  - (b) the full geometric weight `w` < 0.5;
  - (c) SAM boundaries: Phase 8i labels, where a pixel's label differs from one of its 4-neighbours' (label 0
    included);
  - and the share crossed by any of (a)–(c).

### 4. Metrics split by α

- **Three views of α_img:**
  - (a) physics cuts < 3.1°, 3.1–6°, ≥ 6°;
  - (b) terciles over all 80 images (numpy percentiles 33.33 / 66.67);
  - (c) continuous: a per-image scatter (PNG, cv2) of α_img against the image's m-pair false-relaxation rate under
    F (images with ≥ 1 m pair). The Spearman ρ has an image-bootstrap CI.
- **Per group,** for each of (a) and (b):
  - images and i / m / b pairs;
  - the frozen default's i-pair recall and m-pair false-relaxation rate (under F, with CIs);
  - the Sobel-base colour baseline AUC, i vs m: the logistic [log θ, log d_perp] fitted on all train i and m pairs as
    in earlier runs, scored on the group's pairs (all, and val only);
  - configuration 3's optimum (train only, snapshot_60.json): the share failing at τ = 0.10 among eligible i and among
    eligible m pairs.
- **Reading rule (stated now):** "lightness-like failures concentrate at low α" holds if the m-pair false-relaxation
  rate falls from the lowest to the highest physics group, and Spearman(α_img, m false-relaxation) < 0 with its CI
  below 0.

### 5. Spot checks

- **Pairs:** 075 t=1794166422173, t=1794166444532, t=1794171635191, t=1794171617879, t=1794171590032,
  t=1794171588342 and t=1794166135247; 070 t=1794176887209 and t=1794165897383.
- **At the pair's k = 7 argmax x:** α_img, α(x), Δ and c_imp from the profile at x, the guard pass for each k, and the
  call at x for each ρ (k = 2, floor 3.1° shown; all in the JSON).
- **Also:** M1 crossed, the calls crossed for (ρ 1.5, k 2), and F crossed.
- **084 "upper rail line" and "wall cast shadow"** i and m: n, the medians of c_imp at x, and the shares crossed by M1
  and by the calls (ρ 1.5, k 2).

## Material-detector ISD allowance sweep (owner; diagnostic only; registered 2026-12-11, before any labelled computation)

- **Where:** branch sobel-base. Code illumination_edge/cone_sweep.py (log_chromaticity env).
  - All new masks and results go to illumination_edge/outputs/cone_sweep/ (git-ignored; SHA-256 in DECISIONS.md).
  - The frozen default, its code (frozen/, material_edges.py, candidates_v2.py, glossy_h35sb.py), its caches, the
    loss, the weights and the optimum are not touched. No test image is read. **Nothing is adopted; no setting is
    picked.**
- **Scopes:** the 42, the 38, train, val, val without taiwei_cui_084 (all 80 as information).
- **Bootstrap:** image bootstrap throughout (2000, numpy default_rng(0), paired for differences). Shares are ratios of
  sums over images.

### 0. The parameterised pipeline, parity and timing

- **The colour score's cone factor a** replaces 0.06 in material_edges.boundary_strength, both in the fine pass (r 4)
  and in the coarse pass (half resolution, r 6), through its `alpha` argument. a = tan φ, except at the current point,
  where a = 0.06 exactly (φ = arctan 0.06 = 3.4336°, listed as 3.43°).
- **Hysteresis scale h** multiplies the three detector thresholds: coarse lo 2 → 2h, coarse hi 4 → 4h, fine NMS lo
  2 → 2h.
- **Unchanged:** H29's fine-skip threshold 8.0 (not one of the three); the minimum length 10; the 7 × 7 support; noise
  estimation; floor 0.03; radii; orientations.
- **H35-SB is unchanged.** glossy_h35sb.sb_material is called as frozen, and its own D keeps a = 0.06 and τ = 2.
- **Subtraction:** illum = raw & ~(common.dist_to(m1) ≤ 2.0). raw is the stored raw step; m1 is the released material.
- **Implementation:** the module replicates candidates_v2.material_h29 and material_edges.detect's coarse /
  hysteresis steps by calling material_edges' own functions (estimate_noise, boundary_strength, thin_edges). The
  strengths are computed once per (image, a) and the thresholds applied per h.
- **Parity gate (stop if it fails):** at a = 0.06 and h = 1, on all 80 images:
  - the H29 material equals the frozen runner's `h29` arm `material`;
  - the released material equals the `h29_h35sb` arm's `material`;
  - the illumination equals its `illum`;
  - all bit for bit (outputs/cbase_p1/step6/runner).
- **Timing:** one image end to end, all six a at h = 1 (and the extra h at threshold cost), to estimate the full grid.

### 1. Grids and stages

- φ ∈ {1.0°, 1.5°, 2.0°, 2.5°, 3.0°, 3.43°} and h ∈ {1.0, 1.25, 1.5}.
- **Stage 1:** all φ at h = 1.0.
- **Stage 2:** h ∈ {1.25, 1.5} at the two φ with the largest train reduction in the m-pair false-relaxation rate,
  among those whose train i-recall loss is under 5 points.
  - **If the timing estimates all 18 settings at under 45 minutes** (with the workers used), the full grid runs
    instead, and this is said.

### 2. Readouts per setting (labelled)

- **Pairs:** annotations-v1.1, types i, m and b.
- **Crossing:** pairs_score.near_segment's centre rule (within 1 px of the A–B centre segment), the failure review's
  definition.
- **Material level,** against the frozen released material M1_0 (runner `h29_h35sb` `material`):
  - recovered misses = among m pairs not crossed by M1_0, the share crossed by the setting's m1;
  - new false material = among i pairs not crossed by M1_0, the share crossed by m1;
  - b pairs: the same share among b not crossed by M1_0;
  - information: lost crossings, i.e. the share of m (and i) pairs crossed by M1_0 but not by m1.
- **Downstream:** against the frozen illumination F_0:
  - Δ i-pair recall = the share of i pairs crossed by the setting's illum minus by F_0;
  - Δ m-pair false-relaxation rate = the same for m pairs;
  - b recall change separately. Paired image-bootstrap CIs.
- **Primary readout (fixed now):** on val, both downstream changes at every setting, with train beside it. Also on val
  without 084, the 42 and the 38.
- **Train frontier:** settings not beaten on both changes (Δ recall ↑, Δ false-relaxation ↓; dominated when another
  setting is at least as good on both and strictly better on one), with val beside it. No pick.

### 3. Where the gains and costs land (h = 1.0, every φ)

- **Per image:** Δ m false-relaxation (images with ≥ 1 m pair) and Δ i recall (images with ≥ 1 i pair), each as the
  image's rate under the setting minus under F_0.
- **Groups:**
  - α terciles with the last run's cuts: < 4.70°, 4.70–7.20°, ≥ 7.20°;
  - physics groups: < 3.1°, 3.1–6°, ≥ 6°.
  - α = the image's median-map-ISD angle from grey (shadow_isd.json `alpha_map`).
  - Group Δs are ratios of sums, with paired CIs.
- **Spearman:** per-image Δ m false-relaxation against α; per-image Δ i recall against the map ISD error (∠(n_med,
  i-pair ISD), shadow_isd results.json, validation only). Each with an image-bootstrap CI.
- **Separate rows:**
  - the 16 images whose map ISD is > 3° off (that table);
  - the 16 images with α < 3.1°;
  - taiwei_cui_084.
- **One scatter per φ** (PNG, cv2): α against per-image Δ m false-relaxation, with marker shape by map ISD error
  (> 3° against ≤ 3°, or unknown).

### 4. Region outcomes (information, if cheap)

- Only if edge_pipeline's region builder can be rerun from new material masks in reasonable time; otherwise skipped,
  with the reason.

### 5. Spot checks (every φ, h = 1.0)

- **Pairs:** 075 t=1794166422173, t=1794166444532, t=1794171635191, t=1794171617879, t=1794171590032,
  t=1794171588342 and t=1794166135247; 070 t=1794176887209 and t=1794165897383.
- **084 groups:** "upper rail line" and "wall cast shadow", i and m.
- **Read out:** whether m1 crosses the pair, and whether the illumination edge crosses it (kept) or not (removed).
  For the 084 groups, the shares.

## What blocks missed material edges, Part A (owner; diagnostic only; registered 2026-12-12, before any labelled computation)

- **Where:** branch sobel-base. Code illumination_edge/material_trace.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/material_trace/ (git-ignored; SHA-256 in DECISIONS.md).
  - The frozen default, its code and caches, the loss, the weights and the optimum are not touched. No test image.
    **Nothing is adopted.**
- **Scopes and bootstrap:** the 42, the 38, train, val, val without taiwei_cui_084, all 80. Image bootstrap (2000,
  numpy default_rng(0)); shares are ratios of sums over images.
- **Cones:** the current cone (a = 0.06) and φ = 2.0° (a = tan 2°), with h = 1. The 2.0° masks are the cone sweep's
  (outputs/cone_sweep/masks/phi2.0_h1.0).

### A0. Diagnostic replica (gated)

- **The replica:** material_trace.bs_diag copies material_edges.boundary_strength line for line, but also keeps the
  values at the winning orientation:
  - d_par, d_mu;
  - the colour score gap = max(0, d_mu − a|d_par|);
  - the texture normaliser N = √(0.03² + (T_L + T_R)/4);
  - the normalised colour score D_mu = gap/N;
  - the texture term D_tex;
  - the combined score D;
  - the orientation θ.
  - It uses material_edges' own helpers (half_disk_kernels, conv, _side, _inplane_trace, IU, estimate_noise).
- **Pipeline stages, rebuilt as in the cone sweep's parameterised pipeline:**
  - fine pass (r 4) and coarse pass (half resolution, r 6, upsampled);
  - coarse NMS + hysteresis (lo 2, hi 4, length 10) → coarse_edges → 7 × 7 support;
  - fine NMS along θ; fcand = NMS & D > lo;
  - H29 skip f16 ≥ 8; pre = fcand & (support | skip);
  - 8-connected components ≥ 10 px → mat29;
  - H35-SB (glossy_h35sb.sb_material, frozen) → m1;
  - illum = raw & ~(dist_to(m1) ≤ 2).
- **Gates (stop if any fails):**
  - D and θ from bs_diag equal material_edges.boundary_strength's strength and theta bit for bit (fine and coarse) on
    all 80 at a = 0.06;
  - mat29, m1 and illum equal the frozen runner's on all 80 at a = 0.06;
  - at 2.0°, mat29, m1 and illum equal the cone-sweep masks on all 80.

### A1. The two painted lines (075 m t=1794166422173 and t=1794166444532), at both cones

- **Points:**
  - P_col = the pixel of the pair's band (m_confusion.seg_hits centre rule, within 1 px of the A–B segment) with the
    largest raw colour score gap (first, if tied);
  - P_step = the band pixel in the raw step mask that is closest to the continuous segment (ties: nearest the segment
    midpoint). "None" if no raw step pixel is in the band.
- **Dump at each point, in pipeline order:**
  - d_par, d_mu, gap, θ (orientation index and angle), N, D_mu, D_tex, D;
  - the fine class (D > hi = 4 / lo < D ≤ hi / D ≤ lo);
  - fine NMS survival; the coarse upsampled score Sc and its class; coarse_edges (hysteresis-linked); support; skip
    (f16 ≥ 8); pre;
  - the component length of pre at the point (0 if not in pre); mat29; m1 (H35-SB released: mat29 & ~m1);
  - the distance to the nearest raw step pixel and to the nearest m1 pixel.
- **Panels** (cv2 PNG, one per pair per cone): an 80 × 80 crop centred on the segment midpoint, shown at 4×.
  - Tiles: tone-mapped log I channel mean, d_mu, d_par, N, D (each on its own fixed scale: 0–1 log units for
    d_mu / d_par, 0–0.3 for N, 0–8 for D), m1 (with mat29 in grey), and the raw step edges.
  - The A / B patches, the segment, P_col and P_step are drawn on every tile.

### A2. Gate attribution (labelled; all 80)

- **Missed m pair:** an m pair that the cone's illumination edges cross (near_segment centre rule): the frozen F_0 for
  the current cone, the cone sweep's illum for 2.0°.
- **Stage reached by a band pixel p** (the first failing stage in pipeline order; lo = 2):
  1. **cone:** gap(p) = 0 and D(p) ≤ lo;
  2. **texture normalisation:** gap(p) > 0, gap(p)/0.03 > lo (it would pass with no texture), and D(p) ≤ lo;
  3. **below thresholds otherwise:** D(p) ≤ lo (any remaining case), or D(p) > lo but neither support (coarse
     hysteresis) nor skip (f16 ≥ 8) holds;
  4. **NMS:** passes 3, but is not an NMS maximum along θ;
  5. **component:** in pre, but its 8-connected component is < 10 px;
  6. **add-on rule:** in mat29 but not in m1 (released by H35-SB, or dropped after the release);
  7. **material present:** p ∈ m1.
- **The best candidate point of a pair:** the band pixel with the highest stage reached; ties go to the larger D.
- **A missed m pair's attribution:** the stage of its best candidate. Stage 7 means "material edge present on the band
  but > 2 px from the relaxing raw step pixels". It is a missed pair, so some crossing raw step pixel survives the
  2 px subtraction.
- **Tables:** counts and shares per stage, for all missed m pairs and for the missed m pairs in the strictly ambiguous
  subset (θ ≤ α_img; the signed-lightness run's `strict`), per scope and per cone.
- **Cost side (i pairs):**
  - (a) the same trace on every i pair, as the distribution of the best candidate's stage. The i pairs stopped at
    stage k are the ones a relaxation of stage k puts at risk; stage 7 means material on the band.
  - (b) For the false-material i pairs (crossed by m1): the route their m1 band pixels took:
    - colour (gap > 0) against texture only (gap = 0);
    - via coarse support against via the H29 skip only;
    - and whether their illumination edge was removed (F no longer crosses).
  - Per scope and cone.

### A3. Single-stage relaxations (information; each alone at the current cone, everything else frozen)

- **Texture normaliser cap:** N ← min(N, c), with c = the image's median / 75th percentile of N at the winning
  orientation over valid pixels.
  - The cap is computed separately for the fine and the coarse pass from the frozen run, and applied to every
    orientation inside the replica.
- **Hysteresis thresholds × 0.75 / × 0.5:** coarse lo / hi and fine lo, as the cone sweep's h.
- **Minimum length 7 / 5:** the coarse hysteresis length and the H29 piece filter. H35-SB's own length 10 is frozen.
- **Subtraction tolerance 3 / 4 px:** illum = raw & ~(dist_to(m1) ≤ 3 or 4).
- **For each:**
  - recovered misses (m pairs not crossed by M1_0, crossed now);
  - new false material (i pairs not crossed by M1_0, crossed now);
  - Δ i recall and Δ m false-relaxation against F_0, with paired CIs;
  - train, val, val without 084, the 42, the 38.

## Material-region outcomes for narrower ISD cones, Part B (owner; diagnostic only; registered 2026-12-12, before any Part B labelled computation)

- **Where:** branch sobel-base; all code needed is on this branch.
  - The export step is illumination_edge/export_fields.py. The region builder is configuration 3:
    configs/phase8f/C/illum_only_regions_v3_soft_b4_g0.5.yaml through tools/e2e_optimum.py's stage functions.
  - Driver: edge_pipeline/tools/region_sweep.py (metrics env; export in the log_chromaticity env; S1 in the edges env).
  - Work root: edge_pipeline/outputs/region_sweep/ (git-ignored; SHA-256 in DECISIONS.md).
  - The canonical configuration-3 cache (codebase training/outputs/phase7m/M/e2e_cfg3) and outputs/phase8f (the pinned
    contour-score manifest and the score model) are read through read-only symlinks and never written.
- **Scope:** no change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  **Nothing is adopted.**

### B1. Export gate change (see DECISIONS.md "Export gate: versioned detector configuration")

- **Every export records** detector_config = {id, params, param_hash}.
- **No --detector-config:** the frozen configuration (alpha 0.06). The code path and the gate are unchanged
  (bit-equality with glossy_h35sb.run_image).
- **--detector-config FILE** (illumination_edge/detector_configs/cone_phi{1.5,2.0,2.5,3.0}.json; alpha = tan φ):
  - the material detector runs with that alpha;
  - H35-SB and the subtraction stay frozen;
  - the gate compares the H29 / released material / illumination with the masks registered for that configuration:
    the cone sweep's masks, each file's SHA-256 listed in masks_sha256.txt, which is pinned by its own SHA-256
    `ad9fe6d6…`.
  - A file carrying the frozen alpha is refused.
- **Unit tests** (illumination_edge/tests/test_export_gate.py):
  - config loading and its refusals;
  - the frozen branch on taiwei_cui_075 (gate passes; every export array equals the canonical export's);
  - the registered branch (φ 2.0 passes; a φ 1.5 detector against φ 2.0's masks fails).
- **Input check (done before registering):** the canonical cache's image, ISD and geom files equal Phase 1 step 6's
  inputs on all 80, and the raw step `illum` arrays are equal on all 80. So the registered masks are valid references
  for the canonical inputs.

### B2–B3. Timing and grid

- **Timing first:** one image through export, s1, v1bundle, rho, cscore and bundle, at a non-default cone.
- **Grid:** φ ∈ {1.5°, 2.0°, 2.5°, 3.0°, 3.43° (current)}; hysteresis, H29 skip, H35-SB and subtraction unchanged.
  - If the full grid is estimated at over 60 minutes, {2.0°, 2.5°, 3.43°} run first, and this is said.
- **Region-builder settings unchanged** (configuration 3):
  - depth_edges_bound_regions: false;
  - linking: none (link false), so there are no linked groups and the region map is the bundle's group_ids
    (= region/s2).
- **Per image and cone:** a work folder with the runner's layout (e2e_optimum.paths).
  - images, isd, det, probe and geom are links to the canonical cache;
  - export and regions are per-cone shared folders;
  - the stages export (with the configuration), s1 (s1_worker, h 0.5, marker area 16), v1bundle, rho, cscore and
    bundle.
- **The bundle at 3.43°:** the committed configuration-3 config with the pinned manifest, as e2e_optimum.c3_config.
- **The bundle at the other cones:** e2e_optimum's own route for an image outside the pinned manifest: a work-folder
  manifest equal to the pinned one but with this image's recomputed contour-score SHA-256, and a work-folder copy of
  the config whose score_cache_sha256 names it. Neither tracked file is edited.

### B4. Parity (stop if it fails)

- At 3.43°, on all 80: the export arrays equal the canonical export's, and the bundle's group_ids, region/s2 and
  region/s1_units equal the canonical bundle's, bit for bit.

### B5. Readouts per cone (labelled)

- **Pairs:** annotations-v1.1.
- **A patch's region:** the most frequent group_ids label over its (2r + 1)² square, clipped to the image (every pixel
  has a label ≥ 1; ties go to the smaller label).
- **Readouts:**
  - m and b pairs: separated = the two patches' regions differ;
  - i pairs: continuous = the same region;
  - s lit (lit–lit), s shadow (dark–dark) and d with material = same (same-material): kept together = the same region;
  - per image: the number of regions and the median region size (px), as an over-segmentation check.
- **Shares** are ratios of sums over images, with image-bootstrap CIs (2000, rng 0).
- **Primary (fixed now):**
  - on val, against 3.43°: Δ m separation and Δ i continuity, with paired CIs, and their equal-weight sum Δsep + Δcont
    (paired CI);
  - train beside it; also val without 084, the 42 and the 38.
- **Information:** the same Δs by α terciles (< 4.70°, 4.70–7.20°, ≥ 7.20°; per-image α as before).

### B6. Spot checks (per cone; same region or not)

- **Pairs:** 075 painted lines t=1794166422173 and t=1794166444532; postbox t=1794171635191 and t=1794171617879;
  seams t=1794171590032, t=1794171588342 and t=1794166135247; 070 t=1794176887209 and t=1794165897383.
- **084 groups:** "upper rail line" and "wall cast shadow", i and m: the share in the same region.

## Material detector: confirmation and rescue run, plus the depth-edge region policy (owner; diagnostic only; registered 2026-12-12, before any labelled computation)

- **Where:** branch sobel-base.
  - Stage 1: illumination_edge/material_variants.py (log_chromaticity env); masks in
    illumination_edge/outputs/material_variants/.
  - Stage 2: edge_pipeline/tools/region_variants.py (metrics env; reuses region_sweep.py); work root
    edge_pipeline/outputs/region_variants/.
  - All outputs are git-ignored, with SHA-256 in DECISIONS.md.
- **Scope:** no change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  **Nothing is adopted.** Any later choice is made on train and confirmed on val.
- **Scopes:** train, val, val without 084, the 42, the 38 (all 80 as information).
- **Bootstrap:** image bootstrap (2000, numpy default_rng(0), paired against the frozen configuration). Shares are
  ratios of sums over images.
- **The frozen configuration F_0** = the cone sweep's φ 3.43 / h 1 masks, which equal the frozen runner bit for bit.

### Configurations (registered: illumination_edge/detector_configs/variants/<id>.json)

- **Mask-producing building blocks,** all at the current cone (a = 0.06), with the material-trace replica's stages
  (gated bit for bit against the frozen detector):
  - **tex = now:** the frozen texture normaliser. **tex = cap:** N ← min(N, the image's median N at the winning
    orientation over valid pixels), per pass (fine and coarse), as material-trace A3.
  - **fine_tau τf ∈ {3, 4, 5, 6}:** the H29 skip threshold 8 is replaced by τf. pre = fcand & (support | f16 ≥ τf);
    everything else frozen.
  - **corr τw ∈ {1.0, 1.5} × source ∈ {sam, depth, either}:** pre = H29's pre ∪ (NMS & D ≥ τw &
    dist_to(B) ≤ 2 px). The fine score is used without the coarse support.
    - B (sam) = Phase 8i SAM 2.1 label maps, where a pixel's label differs from a 4-neighbour's.
    - B (depth) = geom_v1_1 `depth_w_net` < 0.5, bilinearly resized to full resolution.
    - B (either) = their union.
  - Then 8-connected pieces ≥ 10 px → mat29, H35-SB (frozen) → m1.
- **Subtraction rules** (from m1 and the raw step):
  - **isotropic tolerance t:** illum = raw & ~(dist_to(m1) ≤ t);
  - **directional (d, ω):** a raw step pixel p is removed iff some m1 pixel q has |∠(n_p, θ_q) mod 180°| ≤ ω and lies
    on p's normal within d px.
    - n_p = the Sobel-base k = 7 e_angle at p (the gradient / normal direction); θ_q = the detector's fine θ at q (the
      half-disk normal; the NMS direction).
    - "On the normal within d": q = round(p + t·n_p) for some t ∈ {−d, −d + 0.5, …, d}.
- **1a** (6): t ∈ {2, 3, 4} px × tex ∈ {now, cap}. t 2 with tex now is the frozen configuration.
- **1b** (12): directional d ∈ {3, 4, 6} px × ω ∈ {15°, 30°} × tex ∈ {now, cap}.
- **1c** (10): fine_tau τf ∈ {3, 4, 5, 6} (4) and corr τw ∈ {1.0, 1.5} × source ∈ {sam, depth, either} (6). Both at
  tex now, with the 2 px isotropic subtraction.
- **Registration:**
  - Each configuration json holds id, params, param_hash and reference (masks_dir, manifest, manifest_sha256).
  - The masks (m29, m1, illum per image) are written label-free first, with a SHA-256 manifest. The json pins it
    before any labelled readout.
- **The versioned export gate:**
  - The frozen configuration must still pass bit-equality (the default path).
  - The gate runs for every variant whose masks feed the region builder (Stage 2c and 2b); export_fields gains a
    registered-variant path for tex cap / fine_tau / corr.
  - A pair-level-only variant has no export consumer, so its registered configuration and SHA-pinned masks are its
    record. Subtraction rules never change the material masks.

### Stage 1, pair level (labelled)

- **Crossing:** the centre rule (near_segment), annotations-v1.1.
- **Readouts per configuration against F_0:**
  - recovered missed m (m pairs not crossed by M1_0, crossed by m1);
  - new false material (i pairs not crossed by M1_0, crossed by m1);
  - Δ i recall and Δ m false-relaxation (the illumination edges' crossing);
  - **net = Δ i recall − Δ m false-relaxation** (positive is better), with a paired CI.
- **1b diagnosis:**
  - For each missed m pair whose material-trace attribution at the current cone is stage 7: the relaxing step pixel p
    (the F_0 band pixel closest to the continuous segment; ties nearest the midpoint) and the nearest m1 pixel q
    (Euclidean).
  - The signed offset (q − p)·n_p, with n_p oriented toward the brighter side. The side is chosen by the channel-mean
    log I sampled bilinearly at p ± 2n.
  - The orientation angle |∠(n_p, θ_q)| folded to [0°, 90°].
  - Histograms per scope: offset bins of 1 px from −10 to 10 (with overflow); angle bins of 10°.
  - **Reading rule:** a localisation bias if |median offset| ≥ 2 px and ≥ 70 % of the offsets have the same sign;
    otherwise spread (a tolerance problem).
- **1c extra:** the share of the missed strict-subset m pairs (relaxed by F_0, θ ≤ α_img) that are no longer relaxed,
  and whether the 075 painted lines are crossed by m1 and still relaxed.
- **Train frontier:** not beaten on (Δ recall ↑, Δ false-relaxation ↓); val beside it.

### Stage 2, region level (regions = configuration-3 group_ids; patch region = the mode label, as the region sweep)

- **Readouts:**
  - m and b separated; i together; lit–lit, dark–dark and same-material together;
  - regions per image (median) and the median region size;
  - net = Δ m separation + Δ i continuity against the frozen regions (the region sweep's φ 3.43), with a paired CI.
- **2a, α-dependent cone:**
  - Rule (φn, αc): an image with α_img < αc takes cone φn, else 3.43° (α_img = shadow_isd.json `alpha_map`).
  - φn ∈ {1.5°, 2.0°, 2.5°} × αc ∈ {3.1°, 4.0°, 4.7°, 6.0°}: 12 rules.
  - Regions are the region sweep's bundles; the pair-level Δs come from the cone sweep's illum masks for the same
    choice.
- **2b, depth edges bound regions** (configuration 3's `depth_edges_bound_regions`, off when frozen):
  - When on, regions.covered_mask / covered_v2 count RAG edges within r_b of the occlusion mask as covered. The
    pipeline's occlusion mask is geom.depth_edge_mask (the depth channel's accepted edges, network resolution,
    nearest-upsampled).
  - **Variants:** the option's own default (depth_edge_mask); and occlusion = geom_v1_1 `depth_w_net` < 0.25 or < 0.5,
    nearest-upsampled like the default.
  - The two threshold variants replace the occlusion mask that pipeline.region_inputs hands the builder, in the driver
    process only (no tracked file is edited). The option is switched on in a work-folder copy of the
    configuration-3 config.
  - Only the bundle stage reruns; it reuses the region sweep's φ 3.43 work folders for the frozen detector, and the 2c
    work folders for detector variants.
  - Run at the frozen detector, and at the two mask-changing Stage 1 configurations with the best train net, if they
    beat the frozen one on train.
  - **Extra readouts** (against the same detector with the option off):
    - the share of m pairs separated only because of the depth boundary (separated on, together off);
    - the share of i pairs split by it (together off, separated on).
- **2c:** the two mask-changing Stage 1 configurations with the best train net, at the frozen region settings, with
  the full chain (versioned export, s1, v1bundle, rho, cscore, bundle; the unpinned score route). Same readouts.
- **Timing:** one region build is timed first. If Stage 2 is estimated at over 90 minutes, 2a and 2b at the frozen
  detector run first, and this is said.

### Decision summary (no adoption)

- Every configuration and rule: train and val readouts with paired CIs against the frozen configuration, and the train
  frontier with val beside it.
- At each level (pair, region): the top three by train net, and whether each holds on val (val net > 0 with the CI
  excluding 0).
- **Spot checks for each top-three item:**
  - 075 t=1794166422173, t=1794166444532, t=1794171635191, t=1794171617879, t=1794171590032, t=1794171588342 and
    t=1794166135247; 070 t=1794176887209 and t=1794165897383;
  - 084 "upper rail line" and "wall cast shadow", i and m.
  - Pair level: material crossed and illumination kept. Region level: same region.

## Oracle ISD correction on badly-mapped images, with tolerance 4 px and the texture cap; image-only trigger search (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Caveat (owner):** this is an **oracle upper bound, not a method**.
  - Images are selected by their map-ISD error against the i-pair ISD, which uses the annotations. The readouts answer
    "if bad maps were found and fixed".
  - The corrected ISDs themselves come from the image alone: the earlier non-selective recalibration.
- **Where:** branch sobel-base.
  - illumination_edge/isd_oracle.py (log_chromaticity env); outputs in illumination_edge/outputs/isd_oracle/.
  - The arm-b region chain is in edge_pipeline/tools/isd_oracle_regions.py (metrics env; reuses region_sweep.py and
    region_variants.py), work root edge_pipeline/outputs/isd_oracle/.
  - Outputs are git-ignored, with SHA-256 in DECISIONS.md.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  - **Nothing is adopted.**
- **Bootstrap:** image bootstrap, 2000 resamples, numpy default_rng(0), paired against arm a. Shares are ratios of sums
  over images.

### 1. Selection and correction

- **Map-ISD error E_map(I):**
  - the "map at i points" angle from the image-recalibrated ISD run: illumination_edge/outputs/isd_texture/results.json
    `9b81bf49…`, isd_table[].val.ang_map_at_i;
  - that is, the angle between the |v|-weighted sum of the per-pixel map ISD at the image's i-pair points and the i-pair
    ISD.
  - It is reused as stored and not recomputed. The two images without i pairs (amir_adnan_069, baskar_akilan_056) have
    no E_map and are never selected.
- **Selected set:** S_s = {I : E_map(I) > s}, with s ∈ {3°, 4°}. Each is listed with set, split and glossy status.
- **Correction variants** v ∈ {global, local}, from isd_emp.json `cd9ea9d9…` (reused; the empirical ISDs are not
  recomputed):
  - **global:** the image's n_emp at every pixel;
  - **local:** edges.isd_recal.local_at(tile_modes, cy, cx) at every pixel. This is the stored 256 × 256 / stride 128
    tile modes, bilinearly blended and renormalised, as in that run.
  - The corrected map is written as a float32 three-channel TIFF in the map files' own format: R, G, B order under cv2
    I/O, and unit vector × 65535, which is the norm the map files carry. It is read back and checked equal.
  - On images in S_s the corrected map replaces the ISD map for every stage that reads an ISD. All other images keep the
    map.
- **ISD error after correction:** the same table's ang_emp (global) and ang_local (local). These are the same i-pair
  ISD and the same |v| weighting as E_map.

### 2. Arms, per (s, v)

- **(a)** frozen detector, map ISD: the frozen runner's masks (baseline).
- **(b)** frozen detector, corrected ISD on S_s. The material-trace replica is gated bit for bit against the runner on
  the map ISD: tolerance 2 px, tex now.
- **(c)** tolerance 4 px + texture cap, map ISD. These are the rescue run's tol4_cap masks (manifest `fbc2561d…`),
  reused.
- **(d)** tolerance 4 px + texture cap, corrected ISD on S_s.
  - The cap = the image's median N at the winning orientation over valid pixels, per pass. It is computed under the
    corrected ISD.
- **Outside S_s:** (b) = (a) and (d) = (c).
- **Masks:** built label-free for S_3 (the superset). The s = 4 arms use them on S_4 only.
- **Registered configurations:** illumination_edge/detector_configs/isd_oracle/<arm>_<v>_s<s>.json, eight in all.
  - Each holds params (alpha 0.06; isd = {kind: oracle_emp_<v>, selection s, source isd_emp.json SHA-256}; for d, tex cap
    and subtract tol 4) and a SHA-pinned mask manifest covering all 80 images.
- **The versioned export gate:**
  - It runs for b_global_s3 and b_local_s3, the region chain's inputs, on S_3. The export reads the corrected TIFF from
    the work folder.
    - These configurations take export_fields' existing frozen code path: the isd key is not a detector-variant key,
      so the material is the frozen detector on the given ISD.
    - The gate compares with the registered masks.
  - The frozen configuration's bit-equality test is rerun.
  - The d configurations (4 px subtraction) are refused by export, as in the rescue run. They are pair-level only and
    SHA-pinned, and no export consumes them.

### 3. Readouts

- **Pair level** (failure-review definitions: pairs_score.near_segment, the centre rule), each arm against arm a:
  - Δ i recall (i pairs crossed by the illumination edges), Δ m false relaxation (m pairs crossed), and the equal-weight
    net = Δ i recall − Δ m false relaxation;
  - paired CIs.
- **Scopes:**
  - train, val, val without 084, the 42, the 38;
  - selected (S_s, all splits), selected ∩ val, and rest (the 80 minus S_s).
- **The question:**
  - Does (d) hold on val including 084 (val net > 0, CI excluding 0)?
  - The ISD fix alone: net(b), net(b) / net(d) (point), and net(d) − net(c) with a paired CI, on train and val.
- **Region level, arm b on the selected images (information only):**
  - m separated, b separated, i together (patch mode label, as in the region sweep) against the frozen regions
    (region_sweep phi3.43 bundles); the median region count per image;
  - per v, on S_3 and S_4;
  - image-bootstrap CIs.
  - Chain: versioned export (b config), s1, v1bundle, rho, cscore, bundle (the unpinned score route). Work folders link
    every input to the canonical configuration-3 cache except isd, which holds the corrected TIFF.

### 4. Image-only trigger signals (information only; label-free; all 80)

- **T1:** angle(map median ISD n_med, n_emp): angle_emp_med, as stored.
- **T2:** map spread. The median over pixels (a stride-4 grid) of the angle between the per-pixel map ISD and n_med.
- **T3:** local-versus-map disagreement. The median over the same grid of the angle between local_at(p) and the
  per-pixel map ISD.
- **T3b:** max_tile_angle (the largest tile mode's angle from n_emp), as stored.
- **T4a:** the empirical mode's prominence: rel_density, as stored.
- **T4b:** the empirical mode's angle from grey relative to the map's α: alpha_emp / alpha_med, as stored.
- **T5:** the share of strong edges near the map ISD.
  - Among pixels with finite |v| ≥ the image's P90 of |v| and |v| > 0 (Sobel-base k = 7 cache), the share whose
    sign-oriented direction is within 1° of the per-pixel map ISD.
- **AUC:**
  - AUC = P(signal of a selected image > signal of a rest image), ties ½, for S_3 against the rest (images with E_map);
    train and val separately.
  - The separation is max(AUC, 1 − AUC), with its direction.
  - The train CI is a stratified image bootstrap (2000, rng 0).
- **"Separates well enough to use as a trigger"** iff all of the following hold:
  - the separation is ≥ 0.85 on train and on val, in the same direction;
  - the train CI low end is ≥ 0.70;
  - at the train Youden threshold, val sensitivity ≥ 0.8 with specificity ≥ 0.8.
  - Otherwise no trigger is proposed.
- **Scatter:** each signal against E_map (OpenCV-drawn PNGs), with S_3 marked and train / val as distinct markers.

### 5. Spot checks, per arm

- **084:** "upper rail line" and "wall cast shadow", i and m: the share still relaxed (crossed by the illumination
  edges).
- **Every other image in S_3:** the three worst i pairs under (c), with their status under every arm.
  - Worst = i pairs not crossed under (c). Those crossed under (a), lost by (c), come first, then the rest, each in
    annotation order.

## Shadow guards for the wider subtraction tolerance, plus the combined region arm (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch sobel-base.
  - illumination_edge/shadow_guards.py (log_chromaticity env); outputs in illumination_edge/outputs/shadow_guards/.
  - The combined region arm is in edge_pipeline/tools/combined_region.py (metrics env; reuses region_sweep and
    region_variants), with depth bundles in the region sweep's work folders.
  - Outputs are git-ignored, with SHA-256 in DECISIONS.md.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  - **Nothing is adopted.**
- **Decision scope (Yueren, DECISIONS.md 2026-12-12):** val without 084. Val with 084 is reported beside it. Choices
  are made on train and confirmed on val without 084.
- **Bootstrap:** image bootstrap, 2000 resamples, numpy default_rng(0), paired against the frozen configuration. Shares
  are ratios of sums over images.

### 1. Bases

- **The four bases:** tol3_now, tol4_now, tol3_cap and tol4_cap. These are the rescue run's registered masks (manifest
  `fbc2561d…`), reused.
  - m1 = the base's released material (tex now = frozen; tex cap = capped).
  - d = C.dist_to(m1) (cv2 exact Euclidean distance); the base's illum = raw & ~(d ≤ t), t ∈ {3, 4}.
- **Ring:** raw step pixels with 2 < d ≤ t.
- **A guarded configuration:** illum = (raw & ~(d ≤ t)) ∪ (ring & keep), where keep is the guard's test. (Corrected
  2026-12-12 before any labelled computation: the first text read "~(d ≤ 2)", which would keep the whole ring.) Within 2 px
  the subtraction is exactly the frozen one.

### 2. Guards (evaluated at each ring pixel p)

- **Nearest material pixel q:** the m1 pixel at the smallest Euclidean distance from p, found by numpy offset search.
  Ties go to the smallest (distance, dy, dx).
- **G1, two peaks or one (r ∈ {0.5, 0.7}):**
  - Sample |v| from the Sobel-base k = 3 cache (vmag) along the straight segment p → q at K + 1 equally spaced points,
    with K = ceil(|pq| / 0.5) (step ≤ 0.5 px). Sampling is cv2.remap INTER_LINEAR, BORDER_REFLECT_101.
  - The end peaks are |v| at p and at q (the first and last samples).
  - Keep (distinct edges) iff the minimum over the interior samples is < r × min(end peaks).
- **G2, shadow probability (τ ∈ {0.5, 0.7}):**
  - The signed-lightness run's colour-only logistic (illumination_edge/outputs/signed_lightness/results.json
    `569904972d8a…`, models.colour: features log θ and log d_perp, standardised with the stored mean and sd). The
    coefficients are frozen, with no refit.
  - It is evaluated at p from the k = 7 cache's v and the unit map ISD at p, with θ and d_perp as that run's
    colour_of. Keep iff P(shadow) ≥ τ.
  - **G2's train numbers are in-sample:** the model was fitted on train pairs.
- **G3, dark thin band (w ∈ {8, 12} px):**
  - The edge-profile sampler at p: edges.edge_profile.sample_profiles(SB.log_image(img), p, k = 7 e_angle at p),
    projected on the unit map ISD at p, then descriptors.
  - Keep iff polarity = −1, β ≥ 0.5 and W ≤ w.
- **Combinations:** G1 ∨ G2 for every (r, τ) and G1 ∨ G3 for every (r, w).
- **Per base:** none, G1 ×2, G2 ×2, G3 ×2, G1∨G2 ×4 and G1∨G3 ×4 = 15. That is **60 configurations**.
- **Registration:** the masks are written label-free with a SHA-256 manifest, and each configuration json
  (illumination_edge/detector_configs/shadow_guards/<id>.json) pins it before any labelled readout.
- **The versioned export gate:**
  - The guarded configurations change only the subtraction (t > 2). Export refuses those, as in the rescue run, so they
    are pair-level only and SHA-pinned; no export or region build consumes them.
  - The region arm's detectors (frozen; cone φ 1.5) use exports that already passed the gate in the region sweep.
  - The frozen bit-equality test is rerun.

### 3. Readouts (pair level, failure-review definitions: pairs_score.near_segment, the centre rule)

- **Against the frozen configuration:** Δ i recall, Δ m false relaxation and net = Δ i recall − Δ m false relaxation,
  with paired CIs.
  - Scopes: train; **val without 084 (decision)**; val with 084; the 42; the 38.
- **Give-back:** for each guarded configuration, m false relaxation (guard) − m false relaxation (its base's none), with
  a paired CI. The share of the base's m gain given back = that difference / (FR frozen − FR base none), as a point
  value.
- **Thin-shadow i pairs:** i pairs with β ≥ 0.5 and W ≤ 10 px at the argmax point. These are the descriptor's own
  values, as stored in illumination_edge/outputs/edge_profile_v2/pairs.jsonl.
  - Erased = crossed by the frozen illumination edges and not by the configuration's.
  - Share erased = erased / (thin-shadow i pairs crossed by the frozen edges), per scope, with a CI.
- **The train frontier** (Δ i recall ↑, Δ m false relaxation ↓) with val without 084 beside it.
- **The top three by train net,** and whether each holds on val without 084 (net > 0 with the CI excluding 0). Val with
  084 is shown beside.

### 4. Combined region arm

- **The α rule:** cone φ 1.5° for images with α_map < 4.7° (shadow_isd.json alpha_map, as in the rescue run's 2a),
  else 3.43°. **Combined** = that rule with depth edges bounding regions, at the option's own default
  (geom.depth_edge_mask).
  - Images on 1.5° use new bundle-only rebuilds in the region sweep's phi1.5 work folders, with the option on in a copy
    of the work folder's own config.
  - The other images use the existing phi3.43 bundle_depth_default.
- **Readouts:** as in the region sweep, against the frozen regions:
  - m and b separated; i, lit-lit, dark-dark and same-material together; the median regions per image and the median
    region size;
  - net = Δ m separated + Δ i together.
  - Each arm alone is shown beside: 2a_phi1.5_ac4.7 and 2b_frozen_depth_default.
  - Scopes as in item 3, with val without 084 as the decision scope.

### 5. Spot checks

- **084:** "upper rail line" and "wall cast shadow", i and m: the share relaxed, per base and for the top three guarded
  configurations.
- **070 and 075 pairs:** 070 t=1794176887209 and t=1794165897383; 075 t=1794171635191, t=1794171617879,
  t=1794171590032, t=1794171588342, t=1794166135247, t=1794166422173 and t=1794166444532. For each: relaxed or not,
  per base and top-three guard.
- **The five thin-shadow i pairs most often erased by tol4_cap:**
  - Among thin-shadow i pairs erased by tol4_cap_none, rank by the number of the 15 tol4_cap configurations that erase
    them, descending, then annotation order.
  - For each, G1's profile plot (OpenCV-drawn) at the erased ring pixel. That is the pixel of F_frozen & ~F_tol4cap_none
    hit by the pair's segment (1 px band) and nearest the segment midpoint.
  - The plot shows |v| (k = 3) along p → q and the r × min lines for r 0.5 and 0.7, with G2's P and G3's (pol, β, W) in
    the caption.

## What creates material on thin shadows under tolerance 4 + texture cap, and a targeted veto (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch sobel-base. illumination_edge/thin_veto.py (log_chromaticity env); outputs in
  illumination_edge/outputs/thin_veto/. They are git-ignored, with SHA-256 in DECISIONS.md.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1). Val with 084 is reported beside it. Choices are made on train and
  confirmed on val without 084.
- **Bootstrap:** image bootstrap, 2000 resamples, rng 0, paired against the frozen configuration.
- **Masks:** tol4_cap = the rescue run's masks (manifest `fbc2561d…`). The frozen configuration = the runner.
  tol4_cap + G3 w 8 = the guard run's masks (manifest `1ac11f46…`).

### Part 1: trace (labelled; information)

- **Pairs:**
  - 084 i pairs in "upper rail line" and "wall cast shadow" (SBR.group_of);
  - baskar_akilan_013 t=1794681574492; visaria_keval_069 t=1794797672852, t=1794797675015 and t=1794797684631;
    amir_adnan_071 t=1795414174161.
- **Erased** = crossed by the frozen illumination edges and not by tol4_cap's (near_segment, centre rule).
- **The causing step pixel s\*:** the pixel of F_frozen & ~F_tol4cap hit by the pair's segment (1 px band) nearest
  the segment midpoint.
- **The causing material pixel q:** the tol4_cap m1 pixel nearest s\* (offset search, ties to the smallest (distance,
  dy, dx)).
- **Location of q:** by d = |s\* q|: on the step edge (d ≤ 1), near (1 < d ≤ 2) or ring (2 < d ≤ 4).
- **The stage that creates q,** from the material-trace replica run twice (frozen and capped; the capped m1 is gated
  equal to the registered tol4_cap m1):
  - **present at frozen:** q is also in the frozen m1, so the tolerance alone erases the pair;
  - **otherwise (cap-added)**, the first stage where the capped pass admits q and the frozen pass does not, in this
    order:
    - (A) fine candidate (NMS & S > lo);
    - (B) coarse support;
    - (C) H29 shortcut (f16 ≥ 8 without support);
    - (D) piece length (an 8-connected piece ≥ 10);
    - (E) H35-SB release.
  - Also recorded: the capped pass's admission path (support or shortcut).
- **Recorded at q, under both passes:** d_mu (the off-ISD component of the mean difference), d_par, the angle to the
  map ISD = atan2(d_mu, |d_par|), the gap, N (before and after the cap), Dmu, Dtex, S, support, skip, pre, mat29 and m1.
  - **Structural fact, stated before computation:** the cap divides only Dmu = gap / N. Dtex has no normaliser, so the
    cap cannot create material through the texture term.
- **"The cap alone flips the pair":** the pair is erased under tol4_cap and not under tol4_now (same tolerance,
  without the cap).
- **For 084 also with the oracle-corrected ISD (global):**
  - the oracle run's d_global_s3 masks (tol 4 + cap, corrected ISD) define erasure;
  - the replica is run twice on the corrected ISD for the stage;
  - frozen = the runner on the map ISD, as before.
- **Table:** erased pairs by creating stage and location, and the cap-alone flips.

### Part 2: targeted veto (label-free masks, then labelled readouts)

- **The veto test at a material pixel m** (m in the tol4_cap m1):
  - edges.edge_profile.sample_profiles(SB.log_image(img), m, k = 7 e_angle at m), projected on the unit map ISD at m,
    then descriptors;
  - veto iff polarity = −1, β ≥ 0.5 and W ≤ w, with w ∈ {8, 12} px;
  - optional extra condition: P(shadow) ≥ τ, τ ∈ {none, 0.3, 0.5}. This is the signed-lightness colour-only logistic
    (frozen, `569904972d8a…`) at m from the k = 7 v and the map ISD, as in the guard run's G2.
- **Veto scope** ∈ {cap-added (m in the capped m1 and not in the frozen m1), all}.
- **Configuration:** m1' = tol4_cap m1 minus the vetoed pixels; illum = raw & ~(dist_to(m1') ≤ 4). Everything else is
  as tol4_cap.
- **The grid:** 2 × 3 × 2 = 12 configurations. Ids: veto_w<w>_t<τ|none>_<capadded|all>.
- **Comparison:** tol4_cap unguarded and tol4_cap + G3 (w 8).
- **The single-stage variant (conditional, rule fixed now):**
  - If, in Part 1, at least 80 % of the erased pairs whose q is cap-added share one creating stage S (A to E), add
    veto_w<w>_stage<S> at each w (τ none).
  - It applies the veto only to cap-added pixels attributed to S by the same per-pixel rule, computed for every pixel.
  - If no stage reaches 80 %, no variant is added, and this is said.
- **Registration:** the masks are written label-free with a SHA-256 manifest. The configuration jsons are in
  illumination_edge/detector_configs/thin_veto/. The masks are pair-level only (4 px subtraction), as in the guard run.

### Part 2 readouts

- **Against the frozen configuration:** Δ i recall, Δ m false relaxation and net, with paired CIs. Scopes: train;
  **val without 084 (decision)**; val with 084; the 42; the 38.
- **Thin-shadow erasure:** i pairs with β ≥ 0.5 and W ≤ 10 at the argmax (edge_profile_v2 pairs). Erased relative to
  the frozen configuration, as in the guard run.
- **m gain given back against tol4_cap unguarded:**
  - Δ m false relaxation (configuration − tol4_cap), with a paired CI.
  - The given-back m pairs are those relaxed under the configuration and not under tol4_cap. Their count, and how many
    are dark thin bands (pol −1, β ≥ 0.5, W ≤ 10 at the argmax, stored descriptors; "seams, joints, cracks").
  - The status of the 075 seam pairs (t=1794171590032, t=1794171588342, t=1794166135247).
- **The train frontier,** with val without 084 beside it. **The top three by train net,** and whether each holds on
  val without 084 and on val with 084 (net > 0 with the CI excluding 0).
- **Spot checks:**
  - 084 upper rail line and wall cast shadow, i and m;
  - 070 t=1794176887209 and t=1794165897383;
  - 075 postbox t=1794171635191 and t=1794171617879, the seams above, and the painted lines t=1794166422173 and
    t=1794166444532;
  - the five Part 1 pairs outside 084.

## Continuous Sobel-base relaxation, with and without a material term, screened against the discrete pipelines at pair level (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch sobel-base.
  - edge_pipeline/tools/discrete_weights.py (metrics env): the discrete weights, label-free.
  - illumination_edge/continuous_screen.py (log_chromaticity env): the continuous maps and readouts.
  - Outputs are in illumination_edge/outputs/continuous_screen/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. Regions are not
    rerun.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside it.
- **Bootstrap:** image bootstrap, 2000 resamples, rng 0.

### Discrete pipelines (native illumination weights)

- **Frozen configuration 3:** relaxation = 1 − w_illum_term of the canonical configuration-3 bundle
  (../codebase/training/outputs/phase7m/M/e2e_cfg3/<stem>/bundle).
  - Its policy is band fixed, r0 2, σ 1, γ 1, w_min 0.05, r_sub 2, with no lift or extra material.
  - Its relaxed node set equals the runner's illumination mask (checked on taiwei_cui_070 before registration).
  - So w_illum_term = T(R) with R = policy.illum_relaxation_edt(illum, 2, 1) and T = policy.transfer(·, 1, 0.05).
- **The discrete candidate** (tol 4 + cap + stage-A veto w 8): relaxation = 1 − T(illum_relaxation_edt(F_cand, 2,
  1)), where F_cand = the thin-veto run's veto_w8_stageA illum (manifest `2b0e16e4…`). That is the same tube, remap
  and floor on the candidate's illumination mask.
- **Gate (all 80):** the same function on the runner's illumination mask reproduces the bundle's w_illum_term bit for
  bit.

### Continuous maps (from the Sobel-base caches; grids from the owner)

- **Inputs:** k ∈ {7, 9}; |v| = the cache's vmag; n = the unit map ISD at the pixel.
  - θ = arctan2(d_perp, |v·n|), with d_perp = ‖v − (v·n) n‖, as the signed-lightness run's colour_of.
- **Magnitude gate:** m = |v|² / (|v|² + σ²), σ ∈ {0.05, 0.10, 0.20}.
- **Alignment g** ∈ {cosⁿθ, n ∈ {100, 230, 460}; P(shadow)}.
  - P(shadow) is the signed-lightness colour-only logistic (results.json `569904972d8a…`, frozen, no refit) on
    (log θ, log d_perp).
  - It was fitted on k = 7 values; for k = 9 it is applied as is (stated).
- **R = m · g;** weight = max(1 − R, 0.05); relaxation = 1 − weight = min(R, 0.95). There is no tube.
- **Material arms:** none (Maxwell's pure form); frozen material (the runner's m1); the candidate's material (veto_w8_stageA
  m1). d = C.dist_to(mask).
  - **hard t ∈ {2, 4}:** R = 0 where d ≤ t;
  - **soft σd ∈ {2, 3}:** R × (1 − exp(−d² / 2σd²)).
- **Grid:** 24 base maps × 9 = 216 configurations. Ids: k<k>_s<σ>_<cos100|cos230|cos460|pshadow>_<none|frozen|cand>_<hard2|hard4|soft2|soft3>.
- **Timing:** one image is timed first. If all 216 are estimated at over 60 minutes, k = 7 runs first, and this is said.

### Readouts (pair level)

- **Per pair:** the max relaxation over the pixels within 1 px of the A–B centre segment (m_confusion.seg_hits on an
  all-true mask; the band of the centre rule). Taken before any geometry.
- **Threshold-free:** the i-vs-m AUC of that value (ties ½), with a CI.
  - **Holds:** the paired AUC difference against the discrete candidate on val without 084 is > 0, with the CI
    excluding 0.
- **At ρ ∈ {0.3, 0.5, 0.7}:**
  - i recall = the share of i pairs with max relaxation ≥ ρ; m false relaxation = the same for m pairs;
  - net = Δ i recall − Δ m false relaxation against frozen configuration 3 at the same ρ, with paired CIs.
- **Matched comparison:**
  - r0 = the discrete candidate's i recall at ρ = 0.5 (its operating point).
  - The continuous configuration's threshold = the (1 − r0) linear quantile of its i pairs' max relaxation. Its m false
    relaxation is the share of m pairs at or above that threshold.
  - Δ = that − the candidate's m false relaxation at 0.5. r0 and the threshold are recomputed in each bootstrap
    resample.
  - Negative means the continuous configuration dominates. **Holds:** Δ < 0 on val without 084 with the CI excluding
    0.
- **Information only:** with geometry combined as the loss sees it: relaxation = max(relaxation, 1 − w_geom_term), with
  w_geom_term from the frozen bundle. AUC and matched comparison.
- **Scopes:** train; **val without 084 (decision)**; val with 084; the 42; the 38.
- **Thin-shadow i pairs** (β ≥ 0.5, W ≤ 10 at the argmax; edge_profile_v2): the share relaxed at each ρ.
- **Train frontier:** AUC ↑ and matched Δ ↓.
- **Top three by train AUC and top three by train matched Δ,** each with its val-without-084 readout and holds flag.
- **Does the material term help?**
  - Per base map: the paired train and val-without-084 AUC and matched Δ of the frozen and candidate arms against
    none, summarised as the median over the 24 base maps.
  - The best configuration of each arm.
- **Pure form's best grid point:** the material-none configuration with the best train AUC.

### Spot checks

- **Configurations:** the top three (by AUC and by matched Δ), the pure form's best, frozen configuration 3 and the
  discrete candidate.
- **Pairs:** the max relaxation at 084 "upper rail line" and "wall cast shadow" (i, m; means), 070 t=1794176887209
  and t=1794165897383, the 075 postbox, seams and painted lines (as before), and the five outside-084 thin shadows.
- **Panels:** one per spot-check image (084, 070, 075, baskar_akilan_013, visaria_keval_069, amir_adnan_071). Each
  shows the illumination weight map of the top train-AUC configuration and of the discrete candidate, side by side
  (OpenCV), in illumination_edge/outputs/continuous_screen/panels/.

## Folds (convex / concave) as material-region boundaries on top of the region candidate (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch sobel-base.
  - illumination_edge/fold_sign.py (Stage 1; log_chromaticity env);
  - edge_pipeline/tools/fold_regions.py (Stage 2; metrics env; bundle-only rebuilds as region_variants.depth_one).
  - Outputs are in illumination_edge/outputs/fold_sign/ and edge_pipeline/outputs/fold_regions/ (git-ignored; SHA-256
    in DECISIONS.md).
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside it.
- **Bootstrap:** image bootstrap, 2000 resamples, rng 0.

### Physics (owner, registered)

- **Depth (occlusion) edges:** the near and far sides are different surfaces, usually of different materials.
- **Folds:** two faces of one surface.
  - Convex folds (outside corners) are usually one material.
  - Concave folds (wall meets ground, curb meets road) are often junctions of two materials.
- **Across any fold the direct-light angle changes,** so an ISD-aligned step there is expected shading. Material
  evidence across a fold must be chromatic.

### Channels (geom_v1_1, the step-6 inputs; 378 × 504 geometry grid, upsampled nearest to full resolution where needed)

- **Depth edge** = depth_w_net < 0.5.
  - The region option itself uses depth_edge_mask (bool, the accepted occlusion edges), unchanged in Stage 2.
- **Fold pixel** = fold_w_net < 0.5, excluding depth edges. fold_w_net has floor 0.215, and there is no binary fold
  output.
- **Laplacian only** = laplacian_w_net < 0.5, not a depth edge and not a fold pixel.
- **D** = the depth map (float32, same grid).

### Stage 1a: fold sign

- **The fold normal n at a fold pixel:** the dominant eigenvector of the structure tensor of fold_strength (cv2.Sobel
  3 × 3; tensor smoothed with a Gaussian, σ = 2 grid px). The across-ridge direction.
- **Chord test:**
  - k ∈ {3, 6} full-resolution px, converted to the grid as k × 504 / W_full. ε ∈ {0.002, 0.005}.
  - D± = D at x ± k n (cv2.remap, linear); mid = (D+ + D−) / 2.
  - D(x) − mid > ε D(x) → **concave** (the fold line is farther); mid − D(x) > ε D(x) → **convex**; else
    **undecided**. Also undecided if any of the three samples is non-finite.
- **Per image:** the shares of fold pixels in each class, per (k, ε).
- **Panels** (chosen now, label-free): taiwei_cui_075, taiwei_cui_070, and the train image (other than those two) with
  the most fold pixels. Each panel is the image with the fold sign overlaid (concave red, convex blue, undecided
  yellow), at the chosen (k, ε).

### Stage 1b: composition

- **Classes:** depth edge, concave fold, convex fold, undecided fold, Laplacian only.
- **A pair crosses a class** iff near_segment (centre rule, 1 px) hits that class's full-resolution mask. The classes
  are not exclusive.
- **Per class and per (k, ε):** counts of m, b, i, s_lit, s_shadow and d_same pairs (region-sweep kinds), and the share
  of m + b among m + b + i.
- **Scopes:** train and val without 084. Rough: annotators chose where to place pairs.

### Stage 1c: chroma across folds

- **Pairs:** fold-crossing m + b and i pairs.
- **Colour score at the crossing:** the max of the frozen detector's mat.fine_Dmu (the canonical configuration-3
  export) over the pair's band pixels within 2 px of the crossed fold class.
- **d_perp:** the max over the same pixels of ‖v − (v·n) n‖ from the Sobel-base k = 7 v and the unit map ISD.
- **AUC (m + b against i)** of each, with a CI, for concave and convex separately, on train and val without 084.

### Stage 1d: the choice rule (fixed now)

- On train, choose the (k, ε) with the largest m + b share among concave-crossing pairs minus that among
  convex-crossing pairs. Ties go to the smaller k, then the smaller ε.

### Stage 2: region builds at the chosen (k, ε)

- **The base is the region candidate:** the α rule (cone 1.5° if α_map < 4.7°, else 3.43°) + depth_edges_bound_regions
  (the option's default). These are the combined-region-arm bundles.
- **References:** frozen regions; the candidate with no folds.
- **Fold boundary sets:** {concave, convex, all folds} × fold_w_net threshold τ ∈ {0.25, 0.5}.
  - Folds are classified as in 1a.
  - "All" = all fold pixels below τ, including undecided.
- **Chroma gate g ∈ {none, 1, 2}:** a fold pixel bounds regions only if the arm's own export's mat.fine_Dmu there is
  ≥ g (fold pixels upsampled nearest to full resolution).
- **Information only:** Laplacian-only boundaries at τ ∈ {0.25, 0.5}.
- **Mechanism:** the boundary mask is OR-ed into the occlusion mask that pipeline.region_inputs hands the builder,
  in-process (as the rescue run's 2b), with depth_edges_bound_regions on. Covered = within r_b (2) of it.
- **Arms:** 18 fold + 2 Laplacian. Bundle-only rebuilds from the candidate's work folders, using their depth-on
  config copies.
- **Timing:** one build is timed first. If all builds are estimated at over 90 minutes, the convex arms are dropped,
  and this is said.
- **Readouts (as in the region sweep):**
  - m and b separated; i, lit-lit, dark-dark and same-material together; median regions per image;
  - net = Δ m separated + Δ i together, against the candidate with no folds and against frozen, with CIs.
- **Fold pairs:** pairs crossing any fold pixel (fold_w_net < 0.5, not depth): m + b separated and i together, per
  arm.
- **Scopes:** train; **val without 084 (decision)**; val with 084; the 42; the 38.
- **Train frontier** (Δ m separated ↑, Δ i together ↑, against the no-fold candidate) with val without 084 beside it.
  **The top three by train net** (against the no-fold candidate), and whether each holds on val without 084.
- **Over-segmentation:** configuration 3 has no linking, so region counts and same-material together are reported
  explicitly.

### Spot checks (top three)

- 075 pairs crossing a fold or depth edge (the curb and road-edge proxy; the pairs are listed);
- 070 t=1794165897383 (under the car);
- the 084 groups;
- the five fold-crossing m pairs and five fold-crossing i pairs whose same-region status changes in the most of the
  18 fold arms, with panel crops (regions of the candidate and of the top arm, 160 × 160 px around the pair).

## Illumination ceiling for bright lightness-like material edges (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch sobel-base.
  - Library: edges/ceiling.py (numpy + OpenCV), tests in edges/tests/test_ceiling.py.
  - Driver: illumination_edge/ceiling_run.py (log_chromaticity env); outputs in illumination_edge/outputs/ceiling/.
  - Regions: edge_pipeline/tools/ceiling_regions.py (metrics env; the fold run's bundle-only mechanism); outputs in
    edge_pipeline/outputs/ceiling_regions/.
  - Outputs are git-ignored, with SHA-256 in DECISIONS.md.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. All new outputs
    in new folders.
  - **Nothing is adopted.** Annotations never feed the rule: the dense masks are label-free and hashed before any
    Stage 2 readout.
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside every number. Choices are made on train and
  confirmed on val without 084. The 42 and the 38 are reported separately.
- **Glossy images** (glossy_pool in metrics/splits/split100.json; 17 of the 80, 13 train and 4 val; 084 is not
  flagged) are reported separately as extra scopes: glossy and not glossy (all 80), as information.
- **Bootstrap:** image bootstrap, 2000 resamples, numpy default_rng(0). Shares are ratios of sums over images. Stage 2
  differences are paired.

### Physics (owner, registered)

- A surface cannot be lit more brightly than full sun plus sky. Within a neighbourhood, a material's fully lit level is
  its brightness ceiling.
- If both sides of a bright band are that material at its lit level, a band brighter than the ceiling must have higher
  reflectance: a lighter material.
- A sunlit gap between two shadows also looks like a bright band, but its flanks are below the ceiling (shadowed) and
  the band is at most the ceiling.
- Colour is used only loosely, to pool same-material pixels, so ISD error barely matters.
- Not applicable to dark lines (shadows can darken anything). Specular highlights are out of scope; glossy images are
  reported separately.

### 1. Quantities

- **Inputs:** I = sobel_base.load_rgb (uint16 RGB); log I = sobel_base.log_image; n(p) = the unit per-pixel map ISD
  (sobel_base.load_isd, normalised); the Sobel-base k = 7 cache's e_angle; |v| from the k = 3 and k = 9 caches (r only).
- **Brightness:** b(p) = the mean of the three log channels.
- **Chromaticity:** χ(p) = log I(p) − (log I(p)·n(p)) n(p), the projection onto the plane perpendicular to the
  per-pixel map ISD. Kept as a 3-vector (each lies in its own pixel's plane, so it is 2D up to the map's spatial
  variation); distances are Euclidean.
- **Near-saturated pixels:** M = the image's raw maximum (the largest uint16 value over all pixels and channels). A
  pixel is near-saturated if any channel ≥ 0.98 M.
  - They are excluded from every pool.
  - A profile sample is excluded from every level and from the reference χ if its bilinear support touches a
    near-saturated pixel (cv2.remap of the float mask, INTER_LINEAR, BORDER_REFLECT_101, value > 0).
  - Reported: near-saturated pixels per image; pair points with any excluded level sample; pair points with no decision
    because a level window has no valid sample.
- **Profile at a point x along e** (x = the pair's k = 7 argmax point in Stage 1, an edge centre in Stage 2):
  - the edge-profile sampler (edges/edge_profile.sample_profiles: t ∈ [−12, 12] step 0.5, e = (cos, sin) of the k = 7
    e_angle at x) gives the 3-channel P(t);
  - b(t) = the channel mean of P(t); χ(t) = the χ image sampled the same way (3 channels).
  - **Descriptors on b(t)** (my choice, registered): edge_profile.descriptors applied to b(t) gives β, polarity, t\*
    and W, with the band's half-maximum run ends t_lo, t_hi (W = t_hi − t_lo; a run reaching ±12 is censored). The
    stored descriptors were on p(t) = P(t)·n; agreement of β-class and polarity at the pair points is reported as
    information.
- **Classes:** bright band = β ≥ 0.5 and polarity +1; dark band = β ≥ 0.5 and polarity −1 (**not applicable**,
  counted); step = β < 0.5; β not finite or polarity 0 → no decision.
- **Levels** (medians over the valid samples of each window):
  - **bands:** reference = the median b over both flanks pooled, t ∈ [−12, −8] ∪ [8, 12]; interior = the median b over
    the central half of the band, |t − c| ≤ W/4 with c = (t_lo + t_hi)/2 (if no sample falls there, the sample nearest
    c);
  - **steps:** the two sides t ∈ [3, 8] and [−8, −3]; bright side = the one with the larger median b, dark side = the
    other (ties: the + side is bright); reference = the dark side.
  - A level window with no valid sample → no decision.
- **Reference χ̄:** the mean of χ(t) over the reference window's valid samples.
- **Pool:** pixels p with ‖p − x‖ ≤ Rp (pixel centres, inside the image), not near-saturated, outside the corridor, with
  ‖χ(p) − χ̄‖ ≤ δ.
  - **Corridor:** s = (p − x)·e. Bands: t_lo − 3 ≤ s ≤ t_hi + 3. Steps: −3 ≤ s ≤ 3. A straight strip along the
    tangent at x, across the whole disc (my reading of "±3 px around the band or edge along its own direction").
- **Lit level:** ℓ = the P-th percentile of b over the pool (numpy percentile, linear interpolation). Fewer than 200
  pool pixels → no decision.
- **Rules** (m1 the lit allowance, m2 the excess):
  - **band** (bright band): material iff reference ≥ ℓ − m1 and interior ≥ ℓ + m2;
  - **step:** material iff dark side ≥ ℓ − m1 and bright side ≥ ℓ + m2;
  - computed as ℓ ≤ min(reference + m1, bright level − m2), which is the same condition.
- **Calls:** material / not material / no decision (flat profile, empty level window, or pool < 200) / not applicable
  (dark band).
- **Grid (owner):** Rp ∈ {40, 80} px; P ∈ {75, 90}; δ ∈ {0.03, 0.06}; m1 ∈ {0.1, 0.2}; m2 ∈ {0.1, 0.2, 0.3}. That is
  **48 settings**, ids R<Rp>_P<P>_d<δ>_a<m1>_b<m2>.

### 2. Stage 1: pair points (labelled; all 48 settings)

- **Pairs:** annotations-v1.1, types i, m and b, all 80 images. x = `at7` of illumination_edge/outputs/sobel_base/pairs.jsonl.
- **Missed m pairs:** m pairs relaxed by the discrete candidate (tolerance 4 + cap + stage-A veto w 8: the thin-veto
  run's veto_w8_stageA illum, near_segment centre rule; read from illumination_edge/outputs/thin_veto/pairs.jsonl).
- **Per setting and scope:**
  - share of missed m pairs called material ("caught");
  - share of all m pairs called material;
  - share of i pairs called material (false);
  - share of b pairs called material, separately;
  - no-decision and not-applicable shares, per type;
  - split by class (bright band / step) and by polarity of b(t), per type.
- **Scopes:** train; **val without 084 (decision)**; val with 084; the 42; the 38; glossy and not glossy (information).
- **False-material i list:** every i pair called material at any of the top three settings, with image, split, glossy
  status, class, polarity, levels, ℓ and the settings calling it.
- **Choice rule (fixed now):** score = (share of missed m pairs caught) − (share of i pairs called material), on
  train, equal weight. The top three settings by score; ties go to the larger caught share, then grid order. Their
  val-without-084 numbers are reported (val with 084 beside).

### 3. Stage 2: dense masks for the top three settings (label-free)

- **Edge centres:** edges/shadow_isd.edge_centres on the k = 7 |v| and e_angle (the shadow-ISD run's local maxima of
  |v| along e), every centre, no subsample.
- **Mask:** C = the centres called material by the setting (single pixels).
- **Implementation gate:** the dense code path applied to the Stage 1 pair points reproduces the Stage 1 calls for the
  top three settings on every pair.
- **Timing:** one image (taiwei_cui_075) is timed first. If all three settings × 80 images are estimated at over 4
  hours with 28 workers, the pool is evaluated on a stride-2 pixel lattice (rows and columns even) with the minimum
  scaled to 50, and this is said.
- **Masks are written and hashed (SHA-256 manifest) before any Stage 2 readout.**

#### 3a. Subtraction

- m1' = m1_cand ∪ C, where m1_cand is the candidate's released material (veto_w8_stageA m1). The veto is not applied to
  C.
- illum = raw & ~(dist_to(m1') ≤ 4) (common.dist_to; raw = the step-6 raw illumination edges). Everything else is as
  the candidate.
- **Gate:** with C empty this reproduces the candidate's illum on all 80.
- **Readouts against the discrete candidate:** Δ i recall, Δ m false relaxation, net = Δ i recall − Δ m false
  relaxation, with paired CIs.
  - Scopes: train; **val without 084 (decision)**; val with 084; the 42; the 38; glossy / not glossy (information).
  - **Holds:** net > 0 on val without 084 with the CI excluding 0.
- **Thin-shadow i pairs** (β ≥ 0.5, W ≤ 10 at the argmax; edge_profile_v2): of those relaxed by the candidate, the
  share un-relaxed by the configuration, per scope, with a CI.
- Mask size: centres and C pixels per image.

#### 3b. Regions

- **Base:** the region candidate (α rule + depth_edges_bound_regions at its default; the combined-region arm's
  bundles and depth-on config copies).
- **Mechanism:** C is OR-ed into the occlusion mask that pipeline.region_inputs hands the builder, in-process, as in
  the fold run. Bundle-only rebuilds.
- **Readouts as in the region sweep and fold run:** m and b separated; i, lit-lit, dark-dark and same-material
  together; median regions per image; net = Δ m separated + Δ i together against the region candidate and against
  frozen, with CIs. Scopes as in 3a. Holds as in 3a.

#### 3c. Continuous base (information only)

- The continuous screen's best configuration, k9 σ 0.1 cos⁴⁶⁰ with the candidate material soft σd 3, recomputed with
  d = dist_to(m1_cand ∪ C) for each top setting.
- **Per pair:** the max relaxation over the centre-rule band, as in that screen.
- **Readouts:** i-vs-m AUC with a CI; the paired AUC difference against the same configuration without C; the matched
  comparison against the discrete candidate's operating point (ρ 0.5), as registered there.
- Scopes as in 3a.

### 4. Paint in shadow (information only; at the top setting)

- **Pairs:** i and m pairs at x that are bright bands or steps with ℓ defined (pool ≥ 200, levels valid) and
  reference < ℓ − m1 (the reference side is not lit).
- **Softness:** r = |v|_3 / |v|_9 at x (the stored edge_profile_v2 value). Paint edges are sharp; the edges of a
  sunlit gap are penumbrae. AUC, m positive, higher r → m.
- **Texture** (bright bands with W ≥ 6 px, not censored):
  - Frame: s along e, u along the tangent (−sin, cos) of the k = 7 e_angle; samples on a 1 px grid, b sampled bilinearly
    (cv2.remap), samples touching a near-saturated pixel excluded.
  - Band window: n_s = max(3, round(0.6 W)) samples in s centred on c, × 13 samples u ∈ [−6, 6].
  - Flank windows: the same size, centred at s = t_hi + 1 + 0.3 W and s = t_lo − 1 − 0.3 W.
  - In each window: least-squares plane b ≈ a0 + a1 s + a2 u, residuals, robust std = 1.4826 × MAD. A window needs at
    least 10 valid samples.
  - Score = |log(σ_band / σ_flank)|, σ_flank = the mean of the two flank windows' robust std. Paint is smoother than
    asphalt; a sunlit gap keeps the asphalt's texture. AUC, m positive, higher score → m.
- Per scope, with counts and CIs.

### 5. Spot checks (profile plot with ℓ, flank and interior levels, and the pool drawn on a crop)

- **075:** painted lines t=1794166422173, t=1794166444532; postbox t=1794171635191, t=1794171617879; seams
  t=1794171590032, t=1794171588342, t=1794166135247 (expected not applicable).
- **070:** thin shadow t=1794176887209; under the car t=1794165897383.
- **084:** "upper rail line" and "wall cast shadow" (SBR.group_of), i and m: the call shares at the top three settings
  per group × type, and plots for the first three pairs of each group × type in annotation order.
- **The five i pairs most often called material across the top three settings:** ranked by the number of top-three
  settings calling them, then by the margin min(reference + m1, bright level − m2) − ℓ at the top setting
  (descending), then annotation order.
- Each named pair: its calls at the top three settings; one plot at the top setting: left, b(t) with the reference
  window(s), the interior or bright side, ℓ, ℓ − m1 and ℓ + m2; right, the crop (2 Rp + 20 px square) with the pool
  tinted, the corridor edges, x and e.

## Confidence-weighted material suppression on the discrete and continuous bases (owner; pair-level diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** worktree ../codebase-confsub, branch confidence-sub (off sobel-base aad7c0b).
  - Code: illumination_edge/confidence_sub.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/confidence_sub/ (git-ignored; SHA-256 in DECISIONS.md).
  - The other outputs this run reads are linked read-only from ../codebase-sobel.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. Pair level only.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside it.
- **Bootstrap:** image bootstrap, 2000 resamples, rng 0.
- **The earlier attempt** (Phase 2a / 2b, cbase-p1) is summarised in DECISIONS.md, with how this run differs. No arm
  here reproduces it exactly.

### 1. Material confidence (owner's grids)

- **Strength maps:** the material-trace replica (material_trace.pipeline), gated, run before any threshold:
  - D_fine = the fine strength;
  - D_coarse = the coarse strength upsampled to full resolution (stages' Sc);
  - ridge = the fine pass's non-max-suppression mask (stages' nms) & valid.
- **Normaliser:**
  - **frozen:** the frozen replica.
  - **cap+veto:** the capped replica, with the caps at the image medians of N, as tol4_cap. A ridge pixel is vetoed
    (c = 0) iff it is a stage-A pixel and a dark thin band:
    - stage A: a fine candidate under the cap but not under frozen, ((S·nms) > lo);
    - dark thin band: the edge-profile sampler at the pixel along the k = 7 e_angle, on the unit map ISD, gives
      polarity −1, β ≥ 0.5 and W ≤ 8.
    - This is the discrete candidate's stage-A veto, applied to ridge pixels.
- **Confidence on ridge pixels** (0 elsewhere): c = σ((D_fine − D0) / s), with D0 ∈ {2, 3, 4} and s ∈ {0.25, 0.5, 1.0}.
  σ is the logistic.
- **Coarse support** ∈ {none; c × σ((D_coarse − 2) / s)}.
- **Spread:** c_spread(x) = max over ridge pixels y with |x − y| ≤ 3σd of c(y) · exp(−|x − y|² / 2σd²), σd ∈ {2, 3}
  px (integer offsets).
- **The grid:** 2 × 3 × 3 × 2 × 2 = 72 confidence maps. Ids: <frozen|capveto>_D<D0>_s<s>_<nocoarse|coarse>_sd<σd>.

### 2. Bases (144 configurations)

- **Discrete base:** relaxation = 0.95 · policy.kernel(dist_to(raw step), 2, 1). That is 1 − the configuration-3 weight
  of the raw step mask with no subtraction: band r0 2, σ 1, floor 0.05. Then × (1 − c_spread).
  - References: the discrete candidate (1 − w_cand, the continuous screen's discrete weights) and frozen configuration
    3 (1 − w_illum_term).
- **Continuous base:** relaxation = min(m · g · (1 − c_spread), 0.95), with k9, σ 0.1 and cos⁴⁶⁰ (the continuous screen's
  definitions).
  - Reference: k9_s0.1_cos460_cand_soft3, the same base with the candidate material's soft binary mask (σd 3).

### 3. Readouts (as in the continuous screen; its code is reused)

- **Per pair:** the max relaxation over the pixels within 1 px of the centre segment.
- **AUC (i vs m)** with a CI, and its paired difference against the discrete candidate.
- **ρ ∈ {0.3, 0.5, 0.7}:** i recall, m false relaxation, and the net against configuration 3, with paired CIs.
- **Matched comparison:** at the discrete candidate's i recall at ρ 0.5, against the candidate's own m false relaxation
  (negative = dominates).
- **Thin-shadow i pairs relaxed.**
- **Scopes:** train; **val without 084 (decision)**; val with 084; the 42; the 38.
- **Train frontier** (AUC ↑, matched ↓) with val without 084 beside it.
- **Top three per base, by train AUC and by train matched,** with the holds flags of the continuous screen:
  - AUC: the difference against the candidate > 0 with the CI excluding 0;
  - matched: < 0 with the CI excluding 0.
- **Confidence against binary per base:**
  - Take the best confidence configuration by train AUC and the best by train matched.
  - Compare each with its base's binary reference: the discrete candidate for the discrete base, and
    k9_s0.1_cos460_cand_soft3 for the continuous base.
  - Paired image-bootstrap CI of the AUC difference and of the matched-Δ difference, on train and val without 084.

### 4. Spot checks

- **Configurations:** the top three per base, beside the references.
- **Pairs:** 084 "upper rail line" and "wall cast shadow" (i, m); 070 t=1794176887209 and t=1794165897383; the 075
  postbox, seams and painted lines; the five outside-084 thin shadows erased by tol4_cap.
- **Panels:** per spot-check image, the weight map (1 − relaxation) of the top configuration per base (by train AUC),
  beside its binary reference. Written to illumination_edge/outputs/confidence_sub/panels/.

## Region merge threshold and a first material-linking layer (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch region-linking (from sobel-base 8c44b1c), worktree ../codebase-linking.
  - Linking module: edge_pipeline/edge_pipeline/material_linking.py (label-free; OpenCV + numpy on image data; scipy
    hierarchy on the per-region descriptor table only).
  - Driver: edge_pipeline/tools/region_linking.py (metrics env).
  - Outputs: edge_pipeline/outputs/region_linking/ (git-ignored; SHA-256 in DECISIONS.md). The sobel-base outputs
    (region_sweep, combined_region, fold_regions) are read through read-only links and never written.
- **Scope:** no change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1); val with 084 beside every number. Choices on train, confirmed on val
  without 084.
- **Scopes:** train; val without 084 (decision); val; the 42; the 38 (all 80 as information).
- **Bootstrap:** image bootstrap, 2000 resamples, numpy default_rng(0), paired against the reference named in each
  part. Shares are ratios of sums over images.
- **Annotations never feed linking.** Group maps are written label-free with a SHA-256 manifest before any labelled
  readout.

### Common readout definitions (as the region sweep)

- Pairs: annotations-v1.1, kinds m, b, i, s lit (lit-lit), s shadow (dark-dark), d with material = same
  (same-material).
- **A patch's label** at region level: the most frequent region label over its (2r + 1)² square (clipped; ties to the
  smaller label). **At group level:** the region labels are mapped to their groups and the most frequent group label
  is taken (pixel counts summed per group; ties to the smaller group label).
- m and b: separated = the two patches' labels differ; i, lit-lit, dark-dark, same-material: together = equal. m + b
  pooled is also reported.
- **net** = Δ m separated + Δ i together (equal weight, the region sweep's net), with a paired CI.
- Over-segmentation: median regions per image and median region size (px); at group level also median groups per
  image, singleton share (regions in one-region groups / all regions, ratio of sums) and the median group size (number
  of regions, pooled over all multi-region groups of the scope).

### Part A: merge parameters

- **The merge in configuration 3** is region builder v3's greedy additive edge contraction (GAEC, regions.merge_gaec;
  the constrained merge with cannot-links was replaced in Phase 8b Part G) with the Phase 8f Part C soft score. On the
  RAG of the S1 units it contracts the edge with the largest c = A − β·R − γ·T while c > 0. Its parameters:
  - **β = 4.0** (`beta`): weight of the repulsion R_uv = covered boundary pixels (within r_b = 2 px of a material node
    with p_mat ≥ 0.5, or of an occlusion edge when depth_edges_bound_regions is on);
  - **γ = 0.5** (`score_gamma`): weight of the per-edge soft step-logit term T (the contour-score cache);
  - **lo = 2.0** (`veto_threshold`): the appearance scale of the attraction A_uv = uncovered |Γ_uv| · max(0, 1 − d_uv /
    lo), d_uv the ISD-aware level distance of the two units.
  - Not merge parameters under GAEC (reported, not gridded): L_min 8 and φ 0.5 (keep_split, informational only),
    appearance_veto (constrained merge only); alpha 0.06, floor 0.03 and the texture term of d_uv (the material
    detector's D_μ form); h 0.5 and min_marker_area 16 (S1); r_b, tau_mat (coverage).
- **Grid:** each of β, γ, lo × {0.75, 1.25, 1.5} of its value, one at a time (β 3, 5, 6; γ 0.375, 0.625, 0.75;
  lo 1.5, 2.5, 3.0): 9 arms. 1.0 is the region candidate itself.
- **Mechanism:** bundle-only rebuilds of the region candidate (α rule: cone 1.5° work folders if α_map < 4.7°, else
  3.43°; depth_edges_bound_regions on), from each work folder's cfg_depth_default.yaml with the one parameter line
  replaced, written to outputs/region_linking/merge/<arm>/.
- **Parity (stop if it fails):** a ×1.0 rebuild by the same route equals the candidate's bundles (group_ids,
  region/s2, region/s1_units) bit for bit on all 80.
- **Readouts:** the common ones (regions = groups), against the region candidate at the default merge.
- **Best merge setting** = the largest train net; ties to the smaller |multiplier − 1|, then β, γ, lo. It holds if its
  net on val without 084 is > 0 with the CI excluding 0.

### Part B: linking layer (tier 1)

- **Place:** offline, after region building and before the loss. Every region gets a material group; unlinked regions
  stay singleton groups (groups are non-connected labels, which the material loss already accepts).
- **Inputs per image:** the region map (bundle group_ids); the canonical image (cv2 IMREAD_UNCHANGED, BGR → RGB) and
  the canonical map ISD (unit, per pixel, positive component sum).
- **Pixel fields:** valid = all channels in (0, 65000); ℓ = log max(I, 1); χ = ℓ − (ℓ·n) n with n the pixel's unit ISD
  (3-vector in the pixel's own plane); b = channel mean of ℓ; g = |∇b| and θ = atan2(g_y, g_x) mod π from the k = 3
  normalised Sobel kernels (cv2.getDerivKernels, BORDER_REFLECT_101) on the whole image.
- **Interior:** valid pixels whose 5 × 5 window (Chebyshev radius 2, border replicated) holds one region label (the
  region eroded by 2 px).
- **Region descriptors (over the interior):** median ℓ (recorded, not used by tier 1); median χ (per component);
  median b; σ_t = 1.4826 × MAD of g (floored at 1e-4); h = 8-bin histogram of θ on [0, π), weighted by g.
- **Eligibility:** a region links only if its area (all pixels) ≥ A_min and it has ≥ 20 interior pixels (my
  registered minimum); others stay singletons.
- **Pair terms:** d_χ = ‖χ_a − χ_b‖; d_b = |b_a − b_b|; d_s = |log(σ_a / σ_b)|; d_h = 1 − cos(h_a, h_b) (1 if a
  histogram is empty).
- **Tier-1 candidate:** d_χ ≤ δχ and d_b ≤ δb and (if δt is set) d_s ≤ δt and d_h ≤ 0.3. δt none drops both texture
  conditions. Links may join non-adjacent regions anywhere in the image.
- **Grouping:** D = max(d_χ / δχ, d_b / δb, d_s / δt, d_h / 0.3) over the terms in use, so candidate ⇔ D ≤ 1.
  Agglomerative clustering (scipy linkage, method average or complete) on D over the eligible regions; flat groups at
  cophenetic distance ≤ 1 (fcluster, criterion distance, t = 1). Complete linkage: every pair in a group is a
  candidate. Average linkage: every merge has mean D ≤ 1. No single linkage, no connected components.
- **Grid:** δχ ∈ {0.02, 0.04}; δb ∈ {0.1, 0.2}; δt ∈ {none, 0.3, 0.6}; linkage ∈ {average, complete};
  A_min ∈ {200, 500} px: 48 settings.
- **Readouts (group level; every scope), against the region candidate without linking:** the common ones, plus
  - **score = Δ same-material together + Δ (m + b) separated** (equal weight; shares; paired CI);
  - information: the anchor shift. A region's anchor = the 95th percentile (numpy linear) of b (log I, the proxy for
    log R) over its valid pixels; the group anchor = the same over the union of its regions' valid pixels. Per image,
    the number of regions whose anchor moves by > 0.1 log units (median per image, total and share of regions).
- **Choice rule (fixed now):** the top three tier-1 settings by train score; ties in grid order (δχ 0.02 before 0.04,
  δb 0.1 before 0.2, δt 0.3, 0.6, none, complete before average, A_min 500 before 200). Each holds if its score on val
  without 084 is > 0 with the CI excluding 0; val with 084 beside.
- **Tier 2 (information only):** the top tier-1 setting with the brightness condition dropped. Per α tercile
  (α_map < 4.70°, 4.70–7.20°, ≥ 7.20°; shadow_isd.json) and scope (train, val without 084, val, all 80): false links
  (m + b pairs separated by the regions and together in groups), and Δ m + b separated, Δ i, Δ same-material,
  Δ lit-lit, Δ dark-dark together, tier 1 beside tier 2.

### Part C: linking on other region maps (cached maps only; nothing rebuilt)

- **Region inputs:** the region candidate; frozen regions (region sweep φ 3.43 bundle); cone 1.5° everywhere and cone
  2.0° everywhere (region sweep φ 1.5 / φ 2.0 bundles, depth option off as built); all folds τ 0.5 and concave folds
  τ 0.5 (fold_regions all_t0.5_gnone / concave_t0.5_gnone); and Part A's best merge setting.
- **Each** without linking and with each of Part B's top three settings.
- **Readouts:** as Part B, against the region candidate without linking.

### Spot checks

- 075 painted lines t=1794166422173, t=1794166444532; postbox t=1794171635191, t=1794171617879; seams t=1794171590032,
  t=1794171588342, t=1794166135247. 070 thin shadow t=1794176887209 and under the car t=1794165897383. 084 "upper rail
  line" and "wall cast shadow", i and m: the share in the same group. Shown for the candidate unlinked and the top
  three (Part B); per input at the top setting (Part C); per merge arm (Part A).
- **The five m pairs most often falsely linked:** m pairs separated by the candidate's regions, ranked by the number
  of the 48 tier-1 settings that put them in one group (descending; ties in image then annotation order).
- **The five same-material pairs most often newly linked under the top setting:** same-material pairs separated by
  the candidate's regions and together under the top setting, ranked by the same count.
- **Crops** for those ten: 160 × 160 px around the pair midpoint (×2): the image (display only: /99th percentile,
  γ 1/2.2), the candidate's regions, the top setting's groups; and the whole image with A's group red and B's blue
  (magenta if the same). outputs/region_linking/B/crops/.
- **Timing:** Part A one build timed first; linking wall time per image (fields, descriptors, linking) recorded.

## Softened alignment on the continuous Sobel base with confidence-weighted material suppression (owner; pair-level diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch confidence-sub, worktree ../codebase-confsub.
  - Code: illumination_edge/soft_align.py (reuses confidence_sub and continuous_screen).
  - Outputs: illumination_edge/outputs/soft_align/ (git-ignored; SHA-256 in DECISIONS.md).
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. Pair level only.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside it. Choose on train; confirm on val without
  084.
- **Hypothesis (owner, registered):** on the continuous base, the steep alignment term (cos⁴⁶⁰) does most of the material
  separation. That leaves confidence little to add and makes the base brittle to ISD error (084). With mild or no
  alignment, confidence-weighted material suppression should do the separating, as it does on the discrete base.

### Grid (owner)

- **Base:** Sobel k = 9; m = |v|² / (|v|² + σ²), σ ∈ {0.05, 0.10}; g ∈ {1 (none), cos¹⁰θ, cos³⁰θ, cos¹⁰⁰θ}. θ is as in the
  continuous screen.
- **Material confidence** (as confidence_sub, with coarse factor on and s = 1): normaliser ∈ {frozen, capveto}; D0 ∈ {2,
  3, 4}; σd ∈ {2, 3}.
- **Relaxation** = min(m · g · (1 − c_spread), 0.95). That is **96 configurations**. Ids: s<σ>_g<1|10|30|100>_<norm>_D<D0>_sd<σd>.
- **Information only (mine):** the same with g = cos⁴⁶⁰ (24 columns, ids …_g460_…), to extend the alignment trend to
  the previous exponent. They are excluded from every selection.
- **References:**
  - the previous best continuous: k9_s0.1_cos460_cand_soft3;
  - the best discrete + confidence: disc_capveto_D4_s1.0_coarse_sd3, as in confidence_sub;
  - the discrete candidate;
  - configuration 3.

### Readouts (as confidence_sub; continuous_screen.eval_cfg)

- **Per scope** (train; **val without 084**; val with 084; the 42; the 38):
  - the i-vs-m AUC of the segment max relaxation, with a CI, and its difference against the discrete candidate;
  - the ρ tables at {0.3, 0.5, 0.7} (net against configuration 3);
  - the matched comparison at the discrete candidate's i recall (ρ 0.5);
  - the thin-shadow i pairs relaxed.
- **The top three by train AUC** (among the 96), each with paired image-bootstrap comparisons (ΔAUC and Δmatched, train /
  val without 084 / val) against:
  - (a) the best discrete + confidence;
  - (b) the previous best continuous.
- **Alignment-exponent trend:**
  - The best material setting = the (σ, normaliser, D0, σd) whose mean train AUC over the four g is highest.
  - At it, for g ∈ {1, 10, 30, 100} plus 460 (information): AUC (train / val without 084 / val) and 084's upper-rail-line
    mean max relaxation (i and m).
- **Spot checks for the top three:**
  - 084 "upper rail line" and "wall cast shadow" (i, m); 070 t=1794176887209 and t=1794165897383; the 075 postbox,
    seams and painted lines; the five outside-084 thin shadows.
  - Panels: the weight maps of the top configuration beside the best discrete + confidence, for 084, 070, 075,
    baskar_akilan_013, visaria_keval_069 and amir_adnan_071. Written to illumination_edge/outputs/soft_align/panels/.

## Illumination ceiling, second iteration: shadow-shift pooling, like-with-like levels, a softness gate and ridge masks (owner; diagnostic only; registered 2026-12-12, before any computation of this run)

- **Where:** branch sobel-base.
  - Library: edges/ceiling.py (additions only; the first run's functions are unchanged); tests in
    edges/tests/test_ceiling.py.
  - Driver: illumination_edge/ceiling2_run.py (log_chromaticity env); outputs in illumination_edge/outputs/ceiling2/.
  - Regions: edge_pipeline/tools/ceiling2_regions.py (metrics env); outputs in edge_pipeline/outputs/ceiling2_regions/.
  - Outputs are git-ignored, with SHA-256 in DECISIONS.md. **At most 8 parallel workers.**
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  - **Nothing is adopted.** Annotations never feed the rule: s_χ and the dense masks are label-free and written
    (hashed) before any labelled readout that uses them.
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside every number. Choices are made on train and
  confirmed on val without 084.
- **Further scopes:** the 42, the 38, glossy and not glossy (glossy_pool). Image bootstrap: 2000 resamples, rng 0;
  shares are ratios of sums over images.
- **Inherited unchanged from the first run** (section "Illumination ceiling for bright lightness-like material edges",
  item 1):
  - b, χ, the near-saturated exclusion and the profile at x;
  - the descriptors on b(t), the classes, the level windows and their medians, the reference χ̄;
  - the corridor and the 200-pixel pool minimum. **Rp is fixed at 80 px.**
  - x = the pair's k = 7 argmax point in Stage 1, an edge centre in Stage 2; missed m pairs = relaxed by the discrete
    candidate (veto_w8_stageA).

### Faults addressed (owner)

1. **Shadow χ shift:** the lit and shadowed sides of a shadow differ in χ (first run: median 0.138 at train i steps
   called material), so a pool matched to a shadowed side lost its lit counterpart.
2. **Unlike statistics:** the flank median was compared with the pool's 75th percentile; on texture the median sits
   below P75.
3. **Scattered dense calls in texture.**

### 1. Image shadow shift s_χ (label-free, per image; computed and hashed before any annotation file is read)

- **Candidates:** Sobel-base k = 7 edge centres (shadow_isd.edge_centres) that are:
  - **steps:** β < 0.5 on b(t);
  - **strong:** |v|_7 ≥ the image's 90th percentile of finite |v|_7 over all pixels;
  - **soft:** r ≤ r_s, r_s ∈ {1.2, 1.35}, with r = |v|_3 / |v|_9 at the centre (caches; NaN excluded);
  - **ISD-aligned:** θ = atan2(‖v − (v·n)n‖, |v·n|) ≤ 10°, with v = the k = 7 cache's v and n = the unit map ISD at the
    centre.
- **Per candidate:** d = χ̄_bright − χ̄_dark. χ̄ of a side is the mean of χ(t) over that side's valid samples, t ∈ [3, 8]
  and [−8, −3]; bright = the side with the larger median b. A candidate needs both sides valid.
- **s_χ = the component-wise median of d** (a 3-vector).
- **Spread:** the median of ‖d − s_χ‖. The count is reported.
- **Fallback:** fewer than 50 candidates → s_χ = 0 (shift pooling then equals off), counted and said.
- **Validation (labelled; validation only):**
  - per image, s_i = the component-wise median of d at its i pairs that are steps at x (same side windows), for
    images with ≥ 3 such pairs;
  - reported per image: ‖s_χ‖, ‖s_i‖, ∠(s_χ, s_i) and ‖s_χ − s_i‖ against ‖s_i‖;
  - across images: the median angle, the share with ‖s_χ − s_i‖ < ‖s_i‖ (closer than no shift), and the Pearson and
    Spearman correlations of the norms.
- **Table:** per image and r_s: count, s_χ, ‖s_χ‖, spread, fallback.

### 2. The rule (per point x)

- **Pool:** as the first run (|p − x| ≤ 80, inside the image, not near-saturated, outside the corridor), with χ test:
  - **shift off:** ‖χ(p) − χ̄_ref‖ ≤ δ;
  - **shift on:** ‖χ(p) − χ̄_ref‖ ≤ δ or ‖χ(p) − (χ̄_ref + s_χ)‖ ≤ δ (the reference's lit counterpart; s_χ of the
    setting's r_s).
  - δ ∈ {0.06, 0.10}. Fewer than 200 pool pixels → no decision.
- **Like-with-like levels** (numpy linear percentiles):
  - **reference samples:** the profile samples of the reference window(s) that are valid. Bands: both flanks, t ∈
    [−12, −8] ∪ [8, 12]. Steps: the dark side.
  - **reference lit:** P_L(reference samples) ≥ P_L(pool b) − m1, with P_L ∈ {75, 90};
  - **above the ceiling:** median(b_bright) ≥ P_H(pool b) + m2, with P_H ∈ {90, 95}. b_bright is the band interior
    window (bands) or the bright side (steps), as in the first run.
  - m1, m2 ∈ {0.1, 0.2}.
- **Softness gate:** material only if r ≥ r_g, r_g ∈ {none, 1.3, 1.5} (r at x from the caches; non-finite r fails a
  gate). Synthetic reference: sharp step 1.83, 2 px penumbra 1.49, 4 px 1.23.
- **Scope:** bright bands only (bb), or bright bands + steps (bs). Out-of-scope classes and dark bands are "not
  applicable".
- **Calls:** material / not material / no decision (empty level window, pool < 200) / not applicable.
- **Grid (owner):** r_s {1.2, 1.35} × shift {off, on} × δ {0.06, 0.10} × P_L {75, 90} × P_H {90, 95} × m1 {0.1, 0.2} × m2
  {0.1, 0.2} × r_g {none, 1.3, 1.5} × scope {bb, bs} = **768**.
  - With shift off, r_s has no effect, so those 192 pairs of settings are identical. They are reported once (r_s "–"):
    **576 distinct settings**.
  - Ids: sh<0|1>_rs<1.2|1.35|->_d<δ>_L<P_L>_H<P_H>_a<m1>_b<m2>_g<none|1.3|1.5>_<bb|bs>.
- **Reference:** the first run's top setting (R80_P75_d0.06_a0.2_b0.2) from its stored calls, in the same tables.
- **Gate check:** at the pair points, r from the caches equals the stored edge_profile_v2 r.

### 3. Stage 1 readouts (pair points; labelled)

- **Per setting and scope:**
  - missed m caught; all m caught; i called material; b called (separately); no-decision and not-applicable shares per
    type;
  - split by class (bright band / step).
  - Scopes: train; **val without 084 (decision)**; val with 084; the 42; the 38; glossy; not glossy.
- **Train score** = missed m caught − i called.
- **Gate (fixed now):** a setting passes if, on train, i called ≤ 5 % and missed m caught ≥ 15 %. Stage 2 takes up to
  the top three passing settings by train score (ties: the larger caught share, then grid order).
  - **If none passes, the run stops after Stage 1, and this is said.**
- **Lists:**
  - every i pair called material at the chosen settings (if none passes, at the three best train scores overall, for
    information);
  - of the first run's 498 false-called i pairs, those the chosen (or best) settings clear.

### 4. Stage 2 (only if the gate passes)

- **Dense calls:** at every k = 7 edge centre, for each chosen setting.
- **Ridge filter:** keep only the 8-connected components of the called centres with at least L pixels
  (cv2.connectedComponentsWithStats), L ∈ {10, 20}. The centres are one pixel wide, so the pixel count stands for the
  ridge length.
- **Masks:** written and hashed (manifest) before any readout.
- **Subtraction:** as the first run, m1' = m1_cand ∪ C and illum = raw & ~(dist_to(m1') ≤ 4).
  - Readouts against the discrete candidate: Δ i recall, Δ m false relaxation, net, paired CIs; thin-shadow i pairs
    un-relaxed; mask sizes.
  - Holds: net > 0 on val without 084 with the CI excluding 0.
- **Regions:** C OR-ed into the occlusion mask on the region candidate (as the first run).
  - Readouts as the region sweep, with region counts; net against the region candidate and against frozen.
- **Scopes as item 3.**

### 5. Spot checks

- **Pairs:**
  - 075: painted lines t=1794166422173 and t=1794166444532; postbox t=1794171635191 and t=1794171617879;
  - 070: under the car, t=1794165897383;
  - 084: the "wall cast shadow" i pairs;
  - the first run's five most-called i pairs (acharya_mrudula_076 t=1794792115214; taiwei_cui_097 t=1794691931122
    and t=1794691932964; taiwei_cui_100 t=1794680109267; adke_neel_037 t=1794551876376).
- **Setting:** the first chosen setting (if none passes the gate, the best train score overall), and the same setting
  with the shift toggled.
- **Each pair:** its calls at both, and one plot:
  - b(t) with the reference window(s), P_L(reference), median(b_bright), P_L(pool) − m1 and P_H(pool) + m2 for shift
    off and on;
  - the crop with the shift-off and the shift-on pools.

## Soft step detector + confidence-weighted material suppression (owner; pair-level diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch confidence-sub, worktree ../codebase-confsub.
  - **Maps:** illumination_edge/soft_step_maps.py, run in Phase 1b's own edges env (../codebase-cbase/edges/.venv,
    read-only, no bytecode).
  - **Readouts:** illumination_edge/soft_step_conf.py (log_chromaticity env).
  - **Outputs:** illumination_edge/outputs/soft_step_conf/ (git-ignored; SHA-256 in DECISIONS.md).
  - **Workers:** at most 8.
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. Pair level only.
  - **Nothing is adopted.**
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside it.
- **Hypothesis (owner, registered):**
  - The step test's texture rejection is what lets confidence work on the discrete base.
  - A soft (logistic) step test keeps that rejection while removing hard thresholds.
  - So soft step + confidence should rank about as well as discrete + confidence, while being closer to Maxwell's
    continuous form.

### The soft step detector (retrieved; unchanged)

- **Source:** edges/soft_step.py, Phase 1b s_soft (cbase-p1 6176d5b / ba8b8ea). Byte-identical here; so are
  canny_edges.py and continuous_base.py. Input: CB.luma_log of the step-6 image (tifffile).
- **Per σ ∈ {2, 4, 8, 16}:**
  - e_σ = logistic((mag_σ / k_σ − 0.30) / w) · logistic((dc_σ − ln 1.4) / w), where dc_σ = |S_a(p + d n) − S_a(p − d n)|,
    a = max(σ, 4) and d = 3a;
  - a soft fine-to-coarse exclusion (× (1 − disk max, radius 2σ, of the finer scales));
  - s = the max over scales; Δ = 0.
- **There is no NMS, hysteresis, threshold, morphology or length pruning:** s is dense. The scales, the disk-max exclusion
  and the validity mask are the only fixed (non-soft) parts.
- **Temperature:** the registered logistic width w = **0.05** (both logistics); the grid is w ∈ {0.025, 0.05, 0.10}.
- **Inherited library exception (owner decision, 2026-12-12):**
  - The detector runs unchanged with skimage gaussian, scipy.ndimage (map_coordinates, sobel, binary_erosion,
    maximum_filter1d) and tifffile on image data.
  - **Guard:** every such call is wrapped.
    - It asserts float dtype on input and output (bool for binary_erosion; the image stays uint16).
    - For gaussian, map_coordinates (linear) and maximum_filter1d, the output lies within [min(input, cval), max(input,
      cval)] (± 1e-9 relative).
    - For sobel, the output stays finite wherever the input is finite.
    - A violation stops the run. The calls are counted.
  - **One-image check** (taiwei_cui_075, σ 2): skimage gaussian (mode constant, truncate 4) of the masked luma, against
    cv2.GaussianBlur at the same σ with the kernel size 2·ceil(4σ) + 1 and a zero border. The max |difference| is
    reported.
  - All new code is OpenCV + numpy.
- **Reproduction check:** at w = 0.05, the share of frozen raw-step pixels with s > 0.5 on all 80 must be about 0.92
  (Phase 1b step 5). It is reported.

### Readings (owner: all three, as a grid dimension)

- Band k(d) = policy.kernel(d, r0 2, σ 1): 1 for d ≤ 2, exp(−(d − 2)² / 2) up to d ≤ 5, else 0.
- **(a) dense:** R(x) = max over all pixels y of s(y) · k(|x − y|) (integer offsets, |offset| ≤ 5).
- **(b) ridges** (my addition, flagged):
  - non-max suppression of s along its across-ridge direction (the dominant eigenvector of the structure tensor of s;
    cv2.Sobel 3 × 3, Gaussian σ 1.5);
  - ridge iff s(p) > 0 and s(p) ≥ s(p ± n) (cv2.remap, linear);
  - then R(x) = max over ridge y of s(y) · k(|x − y|).
- **(c) direct:** R(x) = s(x).
- **Relaxation** = 0.95 · R, which is configuration 3's transfer with floor 0.05. Then × (1 − c_spread) for the
  confidence arms.

### Material confidence (as confidence_sub)

- Fine NMS ridges, coarse factor on, s = 1; normaliser ∈ {frozen, capveto}; D0 ∈ {2, 3, 4}; σd ∈ {2, 3}.
- **108 configurations:** 3 readings × 3 temperatures × 12 material settings. Ids: <a|b|c>_w<w>_<norm>_D<D0>_sd<σd>.

### References

- configuration 3; the discrete candidate; the best discrete + confidence (disc_capveto_D4_s1.0_coarse_sd3);
- **soft step alone**, per reading at w 0.05;
- **soft step with binary subtraction**, per reading at w 0.05:
  - s is set to 0 at source pixels within t of the material mask, then the reading is applied (the subtraction acts on
    the step evidence, as in the discrete pipelines);
  - frozen m1 at t = 2; the candidate's material (veto_w8_stageA m1) at t = 4.

### Readouts (as confidence_sub; continuous_screen.eval_cfg)

- **Per scope** (train; **val without 084**; val with 084; the 42; the 38): AUC, ρ tables {0.3, 0.5, 0.7}, the matched
  comparison at the discrete candidate's i recall, thin-shadow i relaxed.
- **Every readout is reported per reading.**
- **Top three by train AUC** among the 108, and the reading each uses. Paired comparisons (ΔAUC, Δmatched; train / val
  without 084 / val) against (a) the best discrete + confidence and (b) the discrete candidate.
- **The question:** does soft step + confidence tie (paired ΔAUC CI spanning 0) or beat (CI above 0) discrete +
  confidence on val without 084?
- **The material term on the soft step base:** per reading at w 0.05, alone against binary (2 px frozen, 4 px
  candidate) against the best confidence setting (by train AUC). Paired ΔAUC and Δmatched against alone.
- **Spot checks for the top three:** the 084 groups (i, m); 070 t=1794176887209 and t=1794165897383; the 075 postbox,
  seams and painted lines; the five outside-084 thin shadows.
- **Panels:** the top configuration's weight beside the best discrete + confidence, for the six spot-check images, in
  illumination_edge/outputs/soft_step_conf/panels/.

## Linking extension: tier 1 past the loosest corner and tier 2 as a registered arm (owner; diagnostic only; registered 2026-12-12, before any computation of this run)

- **Where:** branch region-linking, worktree ../codebase-linking. Driver edge_pipeline/tools/region_linking2.py
  (metrics env; reuses region_linking.py and edge_pipeline/material_linking.py unchanged). Outputs:
  edge_pipeline/outputs/region_linking2/branch<A|B>/ (git-ignored; SHA-256 in DECISIONS.md). At most 8 workers.
- **Scope:** no change to the frozen default, its caches, the loss, the weights or the optimum. No test image.
  **Nothing is adopted.** Merge parameters stay at their defaults (β 4.0, γ 0.5, lo 2.0).
- **Decision scope:** val without 084 (c49faf1), val with 084 beside every number. Choose on train, confirm on val
  without 084. Scopes: train; val without 084; val; the 42; the 38. Bootstrap: image bootstrap, 2000 resamples,
  default_rng(0), paired against the branch's region map without linking.
- **Annotations never feed linking.** Group maps are written label-free with a SHA-256 manifest before any labelled
  readout of that branch.

### 0. Region map: two branches (rule fixed before any ceiling v2 result is read)

- **Branch A, the current region candidate** (α rule: cone 1.5° if α_map < 4.7°, else 3.43°; depth_edges_bound_regions
  on; default merge): the combined-region bundles, as in the previous linking run. Run now.
- **Branch B, ceiling v2's top holding region arm.** It qualifies only if ceiling v2's results entry is committed on
  sobel-base, its gate passed, and at least one of its Stage 2 region arms holds against the region candidate on val
  without 084 (net > 0 with the CI excluding 0). The arm is the top such arm by train net; its bundles are read as that
  run wrote them, through a read-only link. Run only once the entry is committed and the condition is met.
- **Final:**
  - If branch B qualifies, the choice rule is applied to branch B, and branch A is reported beside it as the
    comparison.
  - Otherwise branch A is final: if ceiling v2's gate fails or no region arm holds.
  - If the entry is still not committed when branch A is done, branch A is reported and branch B is pending.
- **Identical for both branches:** grids, choice rule, readouts and winner output, each against its own region map
  without linking.
- **Merge step score (γ term), reported per branch and compared with the candidate's:** the file each work folder's
  config pins (score_cache_sha256 → cscores/thresholds.json), its model and its per-image score files.
- **Parity (branch A, stop if it fails):**
  - Relinking the previous top setting (δχ 0.04, δb 0.2, δt 0.6, average, A_min 200; it is in this grid) on the
    candidate gives group arrays equal to outputs/region_linking/groups/candidate/<stem>/groups.npz on all 80.
  - Its train readouts equal those in outputs/region_linking/B/results.json exactly (every share, Δ, CI, score, net,
    over-segmentation and anchor figure).

### 1. Grids (owner; average linkage only)

- Descriptors, texture measure, eligibility (≥ 20 interior pixels), the normalised distance D and the cut-off
  (cophenetic ≤ 1): as in the previous run (material_linking 1.0).
- **Tier 1 (brightness on):** δχ ∈ {0.04, 0.06, 0.08} × δb ∈ {0.2, 0.3, 0.4} × δt ∈ {none, 0.6} × A_min ∈ {100, 200}:
  36 settings.
- **Tier 2 (brightness dropped; a registered arm):** δχ ∈ {0.02, 0.04, 0.06} × δt ∈ {none, 0.6} × A_min ∈ {100, 200}:
  12 settings.
- **Grid order (the tie-break):** δχ ascending, δb ascending, δt 0.6 before none, A_min 200 before 100.

### 2. Choice rule (fixed now)

- **Score** = Δ same-material together + Δ (m + b) separated, against the branch's region map without linking (equal
  weight; shares; paired CI).
- The best tier-1 setting and the best tier-2 setting, each by train score (ties in grid order).
- Each **holds** if its score on val without 084 is > 0 with the CI excluding 0.
- **Winner:** if both hold, the one with the higher train score (a tie goes to tier 1); if one holds, that one; if
  neither, no winner.

### 3. Readouts per setting (every scope)

- Same-material together; m + b separated (and m, b alone); i together; lit-lit and dark-dark together; score; net
  (Δ m separated + Δ i together); all with paired CIs against the branch's map without linking.
- Groups per image (median), singleton share (regions in one-region groups / all regions, ratio of sums), median group
  size (regions, pooled over multi-region groups).
- **False links** = m + b pairs separated by the map without linking and together with linking. Counted per α tercile
  (α_map < 4.70°, 4.70–7.20°, ≥ 7.20°), out of the m + b pairs of that tercile and scope.
- **Anchor shift:** per image, the number and share of regions whose anchor moves by > 0.1 log units. The anchor is the
  95th percentile of b, the channel-mean log I, as the log R proxy, over valid pixels. Group anchor = the same over the
  union of the group's regions' valid pixels. Reported: the median number and median share per image, the total, and
  the share of all regions.
- **Grid edge:** for each tier's best setting, every dimension where its value is the grid's extreme, and which
  extreme. The loose end is the largest δχ or δb, δt none, or the smallest A_min.

### 4. Winner output (only if there is a winner)

- Per image, a bundle in the format the material loss reads (training/training/matinputs.read →
  edge_pipeline/edge_pipeline/bundle_reader.read_bundle, schema 0.4). It is the branch's region bundle with:
  - group_ids = the linked group map (int32; non-connected labels);
  - region/groups = the same map;
  - region/link_table = int64 (R, 2) rows (region id, group id);
  - meta "groups" = {source: "<region source>+material_linking_v1", status: "emitted", linking: {setting, module
    version, branch, groups manifest}};
  - the content hash recomputed with bundle_reader.content_hash.
  - Every other array and metadata field is unchanged: w, isd, masks (band and small stay the region-level masks),
    region slot.
- Written label-free to outputs/region_linking2/branch<X>/winner_bundles/, with a SHA-256 manifest pinned in
  DECISIONS.md.
- **Load check, on one image (taiwei_cui_075), no optimisation:** matinputs.read through a temporary rule entry,
  with the env-hash check. The regions it returns must equal the written group map.

### 5. Spot checks (the winner; else the best of each tier)

- 075 painted lines t=1794166422173, t=1794166444532; postbox t=1794171635191, t=1794171617879; seams
  t=1794171590032, t=1794171588342, t=1794166135247. 070 thin shadow t=1794176887209 and under the car
  t=1794165897383. 084 "upper rail line" and "wall cast shadow", i and m: the share in the same group.
- **The five m pairs most often falsely linked under the setting:** m pairs separated without linking and together
  under it, ranked by the number of settings of its tier's grid that put them together (ties in image, then
  annotation order).
- **The five same-material pairs most often newly linked:** the same ranking.
- **Crops:** as the previous run (image, regions, groups, whole-image group overlay), in
  outputs/region_linking2/branch<X>/crops/<setting>/.

## Pipeline study, Stage 0: inputs for the per-image optimum, the screening set and the ranking rule (owner; registered 2026-12-12, before any optimum result of this study exists)

- **Where:** branch pipeline-study, worktree ../codebase-pipeline: sobel-base 1f7c5c2 with confidence-sub 8c426ab and
  region-linking 6ed5b16 merged (DECISIONS.md, same date). This CPU session prepares inputs and evaluates. A separate
  GPU session solves the per-image optimum in the training checkout. No optimisation runs here.
- **Shared folder** <Project>/pipeline_study/ (outside the worktrees):
  - bundles/<bundle id>/<stem>.npz + .json;
  - manifests/<bundle id>__<set>.json (SHA-256 of every file, each bundle's content hash), and imagesets.json;
  - ready/<bundle id>__<set>.json (the manifest's SHA-256). A ready flag means that bundle id is complete for that
    image set. It is written only after every bundle of the set was read back through bundle_reader with the env hash
    checked;
  - runs/<bundle id>/: written by the GPU session (e2e_solve outputs per image).
- **Scope:**
  - No change to the frozen default, its caches, the loss, the solver or its cap (20,000). No test image.
  - OpenCV + numpy on image data. The inherited exception is edges/soft_step.py, whose maps are read from
    soft_step_conf (confidence-sub registration).
  - At most 8 workers.
  - **Nothing is adopted in this stage.**
- **Decision scope:** val without taiwei_cui_084 (c49faf1), with 084 beside every number. Choices on train, confirmed
  on val without 084. The 42 and the 38, and train and val, are reported separately.

### 1. The smoothness weight's shaping (configuration 3, found in the code; registered unchanged)

- **Configuration 3's chain** (policy.evaluate; the canonical bundle's recorded policy: band fixed, r0 2, σ 1, γ 1,
  w_min 0.05, r_sub 2, evidence ramp 0 → 1, geometry_term false):
  - illumination node set = step_raw pixels not within r_sub 2 px of a p_mat ≥ 0.5 pixel (a = 1);
  - **R** = policy.illum_relaxation_edt(a, 2, 1) = k(d), with d = cv2 DIST_L2 / DIST_MASK_PRECISE distance to the set
    and k(d) = 1 for d ≤ 2, exp(−(d − 2)² / 2) for 2 < d ≤ 5, 0 beyond;
  - T_illum = policy.transfer(R, γ 1, w_min 0.05) = 1 − 0.95·R on R clipped to [0, 1], that is 0.05 + 0.95·(1 − R);
  - T_geom = 1 (geometry_term false);
  - **w = clip(min(T_illum, T_geom), 0.05, 1).**
- **There is no other remap or exponent:** γ = 1 is the special-cased linear transfer, and the floor 0.05 is both
  w_min and the clip.
- **Shaping, registered for every arm:** weight = shaping(1 − R) = clip(0.05 + 0.95·(1 − clip(R, 0, 1)), 0.05, 1),
  computed by weight_export.shape with policy.transfer / geom_term and policy.evaluate's operation order.
  - On configuration 3's own R it reproduces the bundle's w, w_illum_term and w_geom_term bit for bit (all 80).
- **Each arm's R** is the relaxation map before shaping:
  - the arms whose pair runs used configuration 3's transfer (a–d) keep their pair-level weights exactly;
  - arm e's pair run used w = max(1 − R, 0.05) (R < 1 there). Its bundle weight 1 − 0.95·R is never below the screened
    weight and exceeds it by at most 0.05·R (≤ 0.05). Its threshold-free ranking is unchanged (both are monotone in R).

### 2. Smoothness-weight arms (five; label-free; illumination_edge/pipeline_weights.py)

- **a_cfg3:** configuration 3 = the default (no configuration). Frozen raw step − material (2 px, add-on rules) and the
  frozen band.
  - R = the R_i of policy.evaluate on the canonical configuration-3 bundle's graph and policy, with a unit geometry
    weight.
- **b_disc_cand:** the discrete candidate.
  - R = illum_relaxation_edt(F_cand, 2, 1), with F_cand = thin_veto veto_w8_stageA illum (tolerance 4 px, the
    fine-normaliser cap at the image median, the stage-A dark-thin-band veto w 8; manifest `2b0e16e4…`).
- **c_disc_conf:** discrete + confidence.
  - R = k(dist_to(raw step)) × (1 − c_spread).
  - c_spread: confidence_sub's map on fine NMS ridges, normaliser cap + veto, D0 4, s 1, coarse factor on (D0 2), σd 3
    (spread_full = spread_at at every pixel).
- **d_soft_conf:** soft step + confidence.
  - R = s_soft(w 0.10) × (1 − c_spread), the direct reading (R = s), with cap + veto, D0 3, s 1, coarse, σd 3.
  - s_soft is read from soft_step_conf/maps (Phase 1b soft step, unchanged).
- **e_sobel_cont:** Sobel continuous, k 9, magnitude gate σ 0.10, cos⁴⁶⁰ alignment, and the candidate's material
  (veto_w8_stageA m1) as a soft mask with σd 3.
  - R = m · cos⁴⁶⁰θ · (1 − exp(−d² / 18)), no cap before shaping.
  - Self-check: min(R, 0.95) equals continuous_screen.relax bit for bit on every pixel.
- **Consistency gate (stop if it fails):**
  - For every annotated i / m / b pair of the 80 (5,991), take the max over the pixels within 1 px of the A–B segment
    (m_confusion.seg_hits, the pair runs' readout) of the arm's relaxation as its own pair run read it:
    - 1 − T_illum(R) for a–d;
    - min(R, 0.95) for e.
  - It must equal the stored column within 1e-6. The columns:
    - a: continuous_screen discrete_frozen;
    - b: continuous_screen discrete_cand;
    - c: confidence_sub disc_capveto_D4_s1.0_coarse_sd3;
    - d: soft_step_conf c_w0.1_capveto_D3_sd3;
    - e: continuous_screen k9_s0.1_cos460_cand_soft3.
  - The argmax pixel per pair is recorded.

### 3. The smoothness-weight export gate (weight_export.py; versioned as the detector export gate)

- Every weight export records smoothness_weight = {id, arm, kind, params, param_hash (SHA-256 of the canonical JSON of
  params), shaping, version}. The record goes in the R file's json and in each bundle's meta pipeline_study.
- **No configuration (default):** configuration 3, computed on the code path above.
  - **Gate:** bit-equality of w, w_illum_term and w_geom_term with the canonical bundle.
- **Registered configuration** (edge_pipeline/configs/pipeline_study/weights/<id>.json: id, arm, params, reference
  {manifest, manifest_sha256}):
  - R is computed from params.
  - The manifest (registration step) lists param_hash and, per image, the array hashes of R and of its shaped w and
    the R file's SHA-256. It is pinned by its own SHA-256 in the configuration.
  - **Gate:**
    - params and id are the registered ones;
    - the registered R file is the listed one;
    - the recomputed R and w equal the registered ones within 1e-6. Exact equality is reported beside it, because
      OpenCV 5.0.0's distanceTransform (DIST_MASK_PRECISE) is not bit-reproducible across thread states.
  - Refused: a configuration identical to the frozen one, and a manifest whose SHA-256 is not the pinned one.
- **Unit tests** (edge_pipeline/tests/test_weight_export.py):
  - the default passes bit-equality (taiwei_cui_075);
  - a registered configuration passes against its own manifest (b, e);
  - a mismatched configuration fails (b's map against e's manifest; b's reference with σ 1.5);
  - the refusals.
- Bundles use the registered R files only after the gate.

### 4. Geometry weights (four variants; full resolution)

- **Source:** the canonical configuration-3 geometry, ../codebase/training/outputs/phase7m/M/e2e_cfg3/<stem>/geom/
  stage_b/geom_v1_1/<stem>.npz. Its SHA-256 must equal the configuration-3 bundle's provenance.inputs.geom.
- **Variants:**
  - **none:** 1 everywhere;
  - **depth:** upsample(depth_w_net);
  - **depthfold:** upsample(min(depth_w_net, fold_w_net));
  - **full:** the stored full-resolution w. That is geom_v1_1's combined weight (min of depth, fold and Laplacian, w_min
    0.05), which the pipeline's geometry term reads.
- **Upsampling from the 378 × 504 grid** (geometry's own, illum_baseline/outputs.upsample_weights): cv2.resize
  INTER_LINEAR (half-pixel centres) on float64 of the stored-frame network grid, to the image size, clipped to
  [0.05, 1], stored as float16 (as the deliverable w), read as float32.
- **Check (label-free, all 80):** applied to the stored combined w_net, it reproduces the stored w within 0.001.
- **Combination:** T_geom = policy.geom_term(w_geom, 1, 0.05) = clip(w_geom, 0.05, 1); w = clip(min(T_illum, T_geom),
  0.05, 1). The smoothness weight is min(smoothness weight, geometry weight). Configuration 3 has the geometry term
  off (= none).

### 5. Region / group labels (three variants)

- **frozen:** configuration 3's bundle (group_ids and the region slot unchanged).
- **cand:** the region candidate, α rule plus depth bounds. Its source is region_sweep/phi1.5 if α_map < 4.7°, else
  phi3.43, /<stem>/bundle_depth_default (combined_region; the branch-A map).
- **candlink:** the region candidate + the tier-2 linking winner (branch A: δχ 0.06, δt none, average, A_min 200).
  Source: region_linking2/branchA/winner_bundles, each file checked against manifest_winner.json `fb901154…`.
  - Branch A is final under its registered rule: ceiling v2 (1f7c5c2) has no region arm holding.
- **Transferred:** group_ids, every region/* array (band, sky, saturated and small masks included, so eligibility
  follows the region map), meta region and groups.
- **Kept from configuration 3:** isd, graph, deltas, mask/unresolved and provenance. The loss reads none of these
  besides isd.

### 6. Bundles

- **Bundle id:** <arm>.g_<none|depth|depthfold|full>.r_<frozen|cand|candlink>. a_cfg3.g_none.r_frozen is
  configuration 3: its arrays equal the canonical bundle's bit for bit (checked at write time).
- **Format:** the canonical bundle with w, w_illum_term, w_geom_term and the region variant replaced. A meta block
  pipeline_study records the arm's weight record, the R file and its SHA-256, the geometry and region sources with
  their SHA-256, and the base content hash. The content hash is recomputed with bundle_reader.content_hash, and the
  file is read back by bundle_reader.read_bundle with the env hash checked. That is the reader behind
  training.common.loss_inputs, e2e_solve --bundle-dir and matinputs.read.
- **Order:**
  1. the 12 screening images for the five arms (geometry none, regions frozen), with their ready flags, and the panel
     images likewise;
  2. then every arm × geometry × region variant (60 bundle ids) for all 80 train + val images, with ready flags per
     bundle id for all80.
- Each bundle id has a SHA-256 manifest per image set.

### 7. Screening set and panel images (drawn label-free; edge_pipeline/configs/pipeline_study/imagesets.json)

- **Screening set:** 12 train images, 6 from the 42 and 6 from the 38, 2 per group and α tercile (α_map, shadow_isd.json:
  < 4.70°, 4.70–7.20°, ≥ 7.20°), so 4 / 4 / 4 per tercile.
  - Draw: numpy default_rng(20261212); for the 42 then the 38, and for low, mid, high, a choice of 2 without
    replacement from the sorted train stems of the cell.
  - Glossy images are allowed and reported separately.
- **The draw:**
  - the 42, low: acharya_mrudula_101, acharya_mrudula_113 (glossy);
  - the 42, mid: acharya_mrudula_103, taiwei_cui_075;
  - the 42, high: taiwei_cui_083, taiwei_cui_100 (glossy);
  - the 38, low: adke_neel_028, baskar_akilan_051;
  - the 38, mid: acharya_mrudula_073, amir_adnan_005;
  - the 38, high: amir_adnan_027, amir_adnan_071.
- **Panel images:** taiwei_cui_070, taiwei_cui_075, taiwei_cui_084 (val; information) and adke_neel_054 (the 38, α
  9.43°, high tercile). The last is a draw of 1 from the sorted train stems of the 38 with a fresh
  default_rng(20261212).
  - The panel images get bundles and ready flags (set panel4) at every stage, so panels exist from Stage 1.

### 8. The ranking scalar and per-pair-type reporting

- **The project's registered headline for optimum outputs:** the grader's sparse pair metrics (metrics/DESIGN.md §4–5;
  Phase 6 review ruling 3; Phase 7l Part A; used again by Part L / L2).
  - **Thresholded:** Split = (ER_i + ER_m) / 2, equal weight per pair type (shadow i, material m), widened rule, on the
    pairs eligible at τ. Reported at τ* = 0.30 (the noise-floor threshold, DECISIONS 2026-11-29) and at τ 0.10.
  - **Continuous:** median and mean E per type at τ 0.10 eligibility (i: ‖ΔℓR‖, the shadow step left in R; m: ‖ΔℓL‖,
    the material step in L; s_random; d_R), and the mean leaked fraction E / ‖ΔℓI‖ for i and m.
- **Ranking scalar (one number per arm):** S = 100 × Split at τ* 0.30 over the stage's train images (percentage
  points; lower is better). It is the selection score of Phase 7l and Part L2.
  - Ties go to Split at τ 0.10, then the arm order a–e.
  - "Points" in the stage rules are points of S.
- **Per pair type, beside S:** ER_i, ER_m, Leak (s_random) and Long-range (d_R) at τ* and τ 0.10 with n; the
  continuous errors above.
- **Uncertainty:** 95% image-bootstrap CIs (2000 resamples, numpy default_rng(0); ratios of per-image sums).
  - Paired differences use the same resampled images for both arms and require identical eligible pairs.
  - Each arm is compared with configuration 3 (a_cfg3.g_none.r_frozen) and with the stage's best (lowest train S).

### 9. Stage rules

- **Each stage carries the top 2 arms by train S,** plus a third if its S is within 0.5 points of the second's.
- **Regions stay frozen through Stage 3.** Region variants enter only after.
- **Final choice:** on train, by S.
- **Confirmation:** on val without 084. The paired difference of configuration 3 minus the choice in S at τ* is > 0
  (the choice is better), with the 95% CI excluding 0. Val with 084, the 42 and the 38 are reported beside it.
- Anything not confirmed is not adopted. Stage 0 adopts nothing.

### 10. Evaluation tool (training/tools/pipeline_eval.py, grader env; after each GPU stage)

- **Reads** runs/<bundle id>/: per image, e2e_solve's <stem>_optimum.npz (log_R, log_L), else <stem>_R.tiff and
  <stem>_L.tiff.
  - log L goes to the grader, which refuses it unless it equals ℓI − log R.
  - The run's content_hash must equal the bundle manifest's for that image.
- **Grades** with Grader(split, images=the set's images), never test, at τ {0.10, 0.30}, pairs not used_in_loss.
- **Writes** <Project>/pipeline_study/eval/<stage>/results.json, rows.json and tables.md, with S, the per-type
  readouts, CIs, paired differences against configuration 3 and against the stage's best, and the stage rule's order
  and carried arms (information; the decision is the owner's).
  - Scopes: train, val, val without 084, the 42, the 38, glossy, non-glossy, and 084 alone, whichever the set covers.
- **Panels:** per panel image, one row per run: reflectance, illumination and the bundle's weight (display: exp, ÷ the
  99th percentile, γ 1/2.2; w from 0.05 → black to 1 → white), half size, OpenCV PNG.
- **Test** on configuration 3's stored outputs for 2 train images (e2e_cfg3; cap 40,000), plus a reproduction check.
  Grading configuration 3's 20k snapshot on those images must reproduce Part L2's stored base rows (eligible and fail
  at τ 0.10 and 0.30) exactly.

### Addendum: a sixth weight arm, f_cand_ceiling (owner, 2026-12-12; added after Stage 1's registration, before any optimum result of it)

- **Source:** the research session's ceiling contour run (branch ceiling-contour, results b95ffba). Ceiling setting C
  with contour voting (C_w40_g0_v0.3_L10) passed its registered subtraction gate against the discrete candidate:
  val without 084 +3.3 [+0.8, +5.9].
- **The arm, "discrete candidate + ceiling contour":**
  - m1' = the discrete candidate's material (thin_veto veto_w8_stageA m1) ∪ the voted ceiling mask C from
    <Project>/pipeline_study/bundles/ceiling_contour__material/. Each file is checked against
    manifests/ceiling_contour__all80.json, SHA-256 `53112e2dc723ae278f5e6761b8dd67c4c7d3f712124b5b2c9434d3af613135d5`.
  - Subtraction at tolerance 4 px: illum = raw & ~(dist_to(m1') ≤ 4).
  - R = illum_relaxation_edt(illum, 2, 1). Weight = the shaping of §1, as every arm.
  - Configuration edge_pipeline/configs/pipeline_study/weights/f_cand_ceiling.json; code
    illumination_edge/pipeline_weight_f.py.
- **Consistency gate (stop if it fails):**
  - m1' and illum equal the research session's stored m1 and illum bit for bit on all 80.
  - Its relaxation at the pair points (near_segment of the pair on illum, the research session's readout, against the
    candidate) is aggregated with that run's own code (shadow_guards.block, ceiling_run.unrelaxed_thin, ceiling_run
    scopes). It must equal the stored results_sub.json for C_w40_g0_v0.3_L10 exactly, values and CIs, in every scope.
  - The spot calls must match.
  - Information: the max over the segment band of 1 − T_illum(R), as for the other arms.
- **Export gate:** as §3, with the manifest pinned in the configuration.
- **Bundles:** bundle id ceiling_contour_weight (the owner's name; arm f, geometry none, regions frozen). The screening
  images come first, with flag ready/ceiling_contour_weight__screen.json (the screen12 images); then __panel4 and
  __all80.
- **Stage rules:** as §9. The arm enters the screening with the other five.
- **Excluded from every stage:** the research session's region bundles (<Project>/pipeline_study/bundles/
  ceiling_contour/). They failed their region gate and are marked "not gated" in their ready flag. The evaluation tool
  refuses them.

### Addendum: Split's definition, an equal-weight companion, the continuous-error guard and the cap (owner, 2026-12-12; registered before any Stage 1 result is read)

- **The owner accepted the ranking scalar.** S = 100 × Split at τ* 0.30 on the stage's train images, with τ 0.10 and
  the continuous errors per pair type beside it.
- **Split, exactly** (metrics/core/aggregate.py headline and kind_rate, summary.rate; pair_metrics.judge):
  - For each scored kind k, ER_k = k_fail / n over the pairs of kind k eligible at τ. The pairs are pooled over the
    scope's images, so it is a ratio of sums: every pair counts once within its kind, and images are not weighted.
  - **Eligible:** no exclusion at τ. The exclusions are low_snr, invalid, unsure and low_contrast, plus the
    non-headline kinds (b, s_targeted, d_L, d_unscored). used_in_loss pairs are left out.
  - **Fail:** not pass_wide, the widened rule.
    - R-flat kinds (i, s_random, d_R): E ≤ max(τ, 2.5·se_tex) and, with a profile, H ≤ max(τ, H_I) + 1e-5.
    - m: E ≤ τ and H ≤ τ.
  - **Split = (ER_i + ER_m) / 2.**
- **Does it weight pair types equally?**
  - Between the two kinds it covers, yes: shadow i and material m count ½ each, whatever their pair counts.
  - Over the four kinds the grader scores (i, m, s_random = Leak, d_R = Long-range), no: Leak and Long-range have
    weight 0.
- **Equal-weight companion, reported beside S** (information; S still ranks): S_eq = 100 × mean(ER_i, ER_m,
  ER_s_random, ER_d_R) at τ*, with the same CIs and paired differences.
  - It is n/a when a kind has no eligible pair in the scope.
  - The grader's own optional composite, mean(Split, Leak, Long-range), weights i and m at ⅙ each. It is not used.
  - metrics/DESIGN.md §5 warns that an equal-weight composite over all kinds can be gamed by R = const. That is one
    reason S_eq does not rank.
- **Guard (flags; it does not rank):**
  - An arm is flagged when any of its continuous errors is worse than configuration 3's (a_cfg3.g_none.r_frozen of
    the same stage) with the paired 95% image-bootstrap CI entirely above 0. The flag stands even when its S improves.
  - The continuous errors: mean E of i (‖ΔℓR‖), m (‖ΔℓL‖), s_random and d_R, and the mean leaked fraction E / ‖ΔℓI‖
    of i and m, all at τ 0.10 eligibility. Medians are reported without a CI and are not guarded.
  - **Scopes:** the stage's train images at every stage. At the confirmation step also val without 084.
  - Flags are reported in every table and beside the stage rule's carried arms. The owner decides on flagged arms.
- **Cap:**
  - Every arm of a stage, configuration 3 included, is scored from the GPU session's solves at one cap. The tool
    refuses runs solved at different caps.
  - The reference for every stage is the GPU session's own configuration-3 solve (a_cfg3.g_none.r_frozen) at that
    cap. No stored snapshot is used as the reference.
  - **Check of that reference (before any arm is compared):** its rows on the stage's images are compared with Part
    L2's stored 20k base rows. They should be equal except where the GPU solve's known non-determinism (max |ΔlogR|
    7.7e-5, Part M) moves a pair; any difference is listed.

### Addendum: the three headline errors, one tolerance rule, and the rules of Stages 4–6 (owner, 2026-12-12; registered before any Stage 1 result is read)

- **All three headline errors at every stage, per scope, in points** (100 × rate, at τ* 0.30; τ 0.10 beside them in the
  tables):
  - split error = 100 × (ER_i + ER_m) / 2 (= S; ranks);
  - leak error = 100 × ER_s_random (random-pool s pairs);
  - long-range error = 100 × ER_d_R (same-material d pairs).
  - Each has paired 95% image-bootstrap CIs (2000, rng 0) against configuration 3 and against the stage's best (lowest
    train S).
- **Tolerance rule (one rule for every guarded metric):**
  - A guarded metric may worsen against its reference by up to 0.5 points. The arm is **blocked** only if the lower
    bound of the paired 95% CI of the worsening (arm − reference; higher is worse for every guarded metric) exceeds
    0.5 points.
  - Reported: the point estimate and CI, blocked at 0.5, and for information whether it would pass at 0.25 and at 1.0.
  - **Points for the continuous errors** (my reading, registered): 100 × the metric's own unit.
    - mean E is in natural-log units, so 0.5 points = 0.005 log units;
    - the mean leaked fraction is a share, so 0.5 points = 0.5 percentage points.
    - **Confirmed by the owner (ruling, 2026-12-12, after the Stage 1 re-rank), for the rest of the study:** points =
      100 × log units, the same scale as S. 0.5 points on a continuous error = 0.005 log units.
  - The continuous-error guard of the previous addendum now uses this rule. Its zero-margin flags (CI excluding 0)
    stay in the tables as information.
  - Scopes: the stage's train images; at confirmation also val without 084. The reference is configuration 3, the
    GPU session's own 20k solve, unless a stage names another.
- **Stages 1–3 (weights, loss term, geometry):**
  - rank by split error (S; the stage rule of §9);
  - guarded against configuration 3 under the tolerance rule: leak error and the continuous errors;
  - long-range error reported, not guarded.
- **Stage 4 (regions and linking):**
  - long-range error is co-primary;
  - **a region arm qualifies** if its long-range error improves against the Stage 4 reference (paired CI entirely
    below 0) and it passes the tolerance rule on split error (and on the continuous errors);
  - among qualifiers, the best (lowest) long-range error wins on train;
  - if none qualifies, the reference stays;
  - leak error is reported, not guarded (the owner's rule names none for Stage 4).
- **Stage 5 (cross-check) and Stage 6 (confirmation):**
  - rank by split error;
  - the leak guard (tolerance rule against configuration 3) and the continuous-error guard apply;
  - **the long-range rule, my reading:** if the configuration's region map differs from the reference's (a Stage 4
    winner was carried), its long-range error must improve against the reference with the CI excluding 0, as in Stage
    4. If its regions are the reference's, long-range error is guarded by the tolerance rule.
  - Stage 6 confirmation as §9: on val without 084, configuration 3's S minus the choice's S > 0 with the CI excluding
    0, the guards and the long-range rule holding there too.
- **Tool:** pipeline_eval.py --stage-kind weights (stages 1–3) | regions (4) | cross (5) | confirm (6) selects the
  guarded set and the long-range rule.
  - Its tables show the three headline errors with both paired CIs, each guarded metric's worsening with blocked / 0.25 /
    1.0, the blocked arms beside the stage rule and, for Stage 4, the qualifying arms and the winner.

### Addendum: Stage 3 pre-screen at pair level (owner, 2026-12-12; INFORMATION ONLY; registered before computing)

- **Purpose:** information only. It changes nothing in Stage 3 unless the owner says so.
- **Combinations:** arms c_disc_conf, d_soft_conf, e_sobel_cont and ceiling_contour_weight (f) × the geometry options
  none, depth, depthfold and full (§4), on the 60 train images.
  - Combined weight = clip(min(T_illum(R), T_geom), 0.05, 1): weight_export.shape on the arm's registered R with
    pipeline_bundles.geometry, the bundles' own code.
  - Check: it equals the all80 bundles' w for c, d and e on 3 images × 4 geometry options.
- **Pairs:** the annotations-v1.1 pairs (git tag, as every pair-level run) of every type: i, m, b, s, d. d is not split
  by labels.
- **Per pair:** relaxation = the max of 1 − w over the pixels within 1 px of the A–B segment (m_confusion.seg_hits,
  the pair runs' readout). It is computed for the weight alone (geometry none) and for each combination.
- **Newly relaxed at ρ ∈ {0.10, 0.30, 0.50}:** relaxation with geometry ≥ ρ and the weight alone < ρ. Reported per
  arm × geometry × type × ρ as a count and as a share of the type's pairs.
- **ΔAUC:** i-vs-m AUC (ties ½; continuous_screen.weighted_auc), combination − weight alone, with a paired
  image-bootstrap CI (2000, rng 0).
- **Δ m false relaxation at the discrete candidate's train i recall:**
  - r0 = the share of train i pairs with relaxation ≥ 0.5 under b_disc_cand (geometry none);
  - per configuration, the threshold where its i recall equals r0 (continuous_screen.matched_fr), and the share of m
    pairs at or above it;
  - Δ = combination − weight alone, with a paired CI (r0 recomputed in each resample).
- **Flag:** a geometry option is flagged for an arm if it newly relaxes under 1% of the pairs of every type. The flag is
  given per ρ, and overall when it holds at all three ρ.
- **Scope:** train (60). The 42 and the 38 are reported beside it. Val is not touched. At most 4 workers, while the GPU
  session solves.
- **Code and outputs:** illumination_edge/pipeline_geom_prescreen.py; edge_pipeline/outputs/pipeline_study/
  geom_prescreen/.

### Addendum: Stage 3 (geometry), Stage 4 (regions) and the loss-term re-rank on 60 (owner, 2026-12-13; registered before any of their solves)

- **Common to all three:**
  - **Solvers:**
    - first-derivative = Stage 1's (cap 20,000), counted by definition;
    - mix = Stage 2's (stop at gap ≤ G = 0.03747, continue to 2×). It is ranked on the 2× solution only if
      |S(2×) − S(G)| ≤ 0.5 points over the images scored, and only if every image has both saves.
  - **Guards:** the tolerance rule (margin 0.5 points, confirmed scale) against configuration 3 (the 20k snapshot).
  - **Uncertainty:** paired 95% image-bootstrap CIs (2000, rng 0).
  - **Reported:** the three headline errors (S = split, leak, long-range), the ER_i / ER_m split of ΔS, shadow-pair mean
    E, per scope (train; the 42; the 38).
- **Stage 3 (geometry):**
  - **Combinations:** the Stage 2 carry {d_soft_conf first-derivative, d_soft_conf + mix} × geometry {none, depth,
    depthfold, full} (§4: geometry weight combined with the smoothness weight by min), regions frozen, on screen12.
    That is bundle ids d_soft_conf.g_<geometry>.r_frozen.
    - Geometry none reuses the Stage 1 and Stage 2 solves.
    - New: 2 terms × 3 geometries × 12 = 72 solves.
  - **Ranking:** by train S over the stable (mix) and unblocked combinations. Stage rule: top two, plus a third within
    0.5 points. Guards: stage kind weights (leak and the continuous errors).
  - **Beside each result, the pre-screen's prediction** for d × that geometry (pair level, 60 train images, geom_prescreen
    results.json): newly relaxed i and m shares at ρ 0.5, ΔAUC, and Δ matched m false relaxation.
  - Paired comparisons against the same term at geometry none.
- **Stage 4 (regions):**
  - **Combinations:** each Stage 3 carried combination (term × geometry) × regions {frozen (reuses its Stage 3 solve),
    cand (α rule + depth bounds), candlink (+ tier-2 linking, branch A)}, on screen12. That is bundle ids
    d_soft_conf.g_<geometry>.r_<regions>.
  - **Rule** (registered 7ba22fc, stage kind regions), applied per carried combination; its frozen-region solve is the
    Stage 4 reference:
    - a region arm qualifies if its long-range error improves against the reference (paired CI entirely below 0),
      it passes the tolerance rule on split error against the reference (lower CI bound of ΔS ≤ 0.5 points), it passes
      the continuous-error guards against configuration 3, and, for mix, it is stable;
    - among qualifiers the best (lowest) long-range error wins;
    - if none qualifies, the reference (frozen) stays.
  - **My reading, registered:** each carried combination is first set to its Stage 4 winner. The Stage 4 carry is then
    the stage rule (top two by train S, a third within 0.5) over those.
  - **Also reported:** long-range error on the glossy and the non-glossy images of the 42 (screen12: 2 glossy, 4
    non-glossy), with CIs.
- **Loss-term re-rank on 60 (after Stage 4):**
  - **GPU:**
    - d_soft_conf + mix (geometry none, regions frozen; Stage 2 solver) on the 48 train images outside screen12;
    - every d first-derivative expansion solve that stopped above G is continued to 40,000 iterations, keeping the 20k
      solution. One image: amir_adnan_096, gap 0.0834; the 12 screening solves are ≤ G by G's definition.
  - **Comparison on all 60 train images:** d + mix (2× solutions) against d first-derivative. Reported: paired CIs, per
    scope, the ER_i / ER_m split, shadow-pair mean E, and the guards and tolerance rule against configuration 3.
  - **Stability:**
    - mix: |S(2×) − S(G)| over the 60 ≤ 0.5;
    - d first-derivative: |S(with the 40k solution on the continued image) − S(20k)| over the 60 ≤ 0.5.
    - Each term is scored on its longer solution (2× for mix, 40k on the continued image for d first-derivative) if it
      is stable. Otherwise it is reported, unranked.
  - **Decision:** the stable, unblocked term with the lower S on the 60 is the loss term for Stages 5 and 6. The
    60-image comparison replaces the 12-image ordering, whatever it says. If neither qualifies, it is reported and the
    owner decides.

## Ceiling contour on arm d, and a contour ratio test (owner; pair-level diagnostic only; registered 2026-12-13, before any labelled computation of this run)

- **Where:** branch contour-on-d, worktree ../codebase-contour-d, cut from pipeline-study dc1959b.
  - Code: illumination_edge/contour_on_d.py (log_chromaticity env).
  - Outputs: illumination_edge/outputs/contour_on_d/ (git-ignored; SHA-256 in DECISIONS.md).
- **Read-only inputs:**
  - the registered R maps of arms b_disc_cand, d_soft_conf and f_cand_ceiling (codebase-pipeline
    edge_pipeline/outputs/pipeline_study/weights/<arm>/). Each file's SHA-256 is checked against its arm's registered
    manifest (pinned in edge_pipeline/configs/pipeline_study/weights/<arm>.json). The ceiling contour enters only through
    arm f's R (setting C_w40_g0_v0.3_L10; masks from ceiling_contour__material, manifest 53112e2d…);
  - ../codebase-contour (ceiling-contour b95ffba): the label-free k = 7 edge centres
    illumination_edge/outputs/ceiling_contour/dense/<stem>.npz (rows, cols, ang), each checked against dense_sha256.txt,
    and edges/contour_vote.py (imported from there, unchanged);
  - the frozen region map: group_ids of <Project>/pipeline_study/bundles/d_soft_conf.g_none.r_frozen/<stem>.npz;
  - the discrete candidate's material: thin_veto masks veto_w8_stageA m1 (manifest `2b0e16e4…`, checked).
- **Scope:**
  - Train only (60 images). No val image is read and no val grade. No GPU.
  - OpenCV + numpy on image data. At most 4 workers. Pair level only.
  - **Nothing is adopted.**
- **Pairs:** annotations-v1.1 (git tag), types i and m; b newly unrelaxed is information (task 1).
  - **Pair relaxation** = the max of 1 − w over the pixels within 1 px of the A–B segment (m_confusion.seg_hits), the
    pipeline study's pair readout.
  - A pair is **relaxed** iff its relaxation is ≥ 0.5.
  - For d it must equal the Stage 3 pre-screen's stored d_soft_conf|none values (geom_prescreen/pair_values.npz) within
    1e-6. Stop if not.
- **Scopes:**
  - train (60);
  - the 42 and the 38 (their train images);
  - α tercile (α_map of shadow_isd.json; low < 4.70°, mid 4.70–7.20°, high ≥ 7.20°; train images).
- **Uncertainty:** image bootstrap, 2000 resamples, numpy default_rng(0), drawn per scope. Rates are ratios of sums over
  the scope's pairs, and differences are paired.

### Task 1: ceiling contour on top of arm d (the exact combination rule)

- **Removal mask:** M = {x : R_b(x) − R_f(x) > 1e-6}.
  - R_b = arm b_disc_cand's registered R (the discrete candidate); R_f = arm f_cand_ceiling's registered R (the candidate
    with the ceiling contour subtraction, setting C: ω 40°, g 0, v 0.3, L 10).
  - M is where f's subtraction removes (all or part of) a relaxation the candidate had.
  - f's illum ⊆ the candidate's illum, so R_f ≤ R_b. This is checked (tolerance 1e-6, as the export gate; DIST_MASK_PRECISE
    is not bit-reproducible across thread states).
- **Combined relaxation map:** R_df = 0 on M and R_df = R_d elsewhere (R_d = arm d_soft_conf's registered R).
- **Weight** = the registered shaping (Stage 0 §1): clip(0.05 + 0.95·(1 − clip(R_df, 0, 1)), 0.05, 1).
  - That is 1 (d's unrelaxed value) on M and d's own weight elsewhere.
  - Geometry none and frozen regions, as the final pipeline.
  - R_df ≤ R_d, so no pair becomes newly relaxed.
- **Readouts against d alone** (per scope, with CIs):
  - **caught m** = m pairs relaxed by d and not by d + f; **lost i** = i pairs relaxed by d and not by d + f. Counts, and
    rates over all m (all i) pairs of the scope. Information: caught m as a share of the m pairs d relaxes, and newly
    unrelaxed b.
  - **net** = caught m rate − lost i rate (= Δ i recall − Δ m false relaxation of d + f against d, at 0.5).
  - **i-vs-m AUC** (ties ½; continuous_screen.weighted_auc) of d and of d + f, and ΔAUC.
  - **m false relaxation at d's own i recall:**
    - r0 = d's i recall at 0.5, recomputed in each resample;
    - for d and for d + f, the m share at the threshold where its i recall equals r0 (continuous_screen.matched_fr);
    - Δ = d + f − d. It is n/a when d + f's i recall at any relaxation > 0 is below r0.
- **Registered bar for GPU solves:** on train (60), net > 0 with the 95% CI excluding 0. The other scopes are reported,
  not gated.
  - **If it passes:** the combined weight's rule and code are written for the evaluation session to build bundles (a
    weight configuration and an R export under the registered-configuration export gate). No bundle is built here.
  - **If it fails:** the reason is reported from the readouts (caught and lost counts, where the caught m lie by scope).

### Task 2: contour ratio test, sizing first

- **Nodes:** the k = 7 edge centres (dense/<stem>.npz rows, cols, ang) at which d's relaxation 1 − w_d is ≥ 0.5.
  θ = ang; e = (cos θ, sin θ) in (col, row) is the across-edge direction.
- **Linking into curves** (contour_vote.link_edges, unchanged):
  - links = link_edges(ω 40°, g 0) ∪ link_edges(ω 20°, g 11);
  - the second set bridges up to 11 missing pixels (Chebyshev ≤ 12), with the orientation and direction tests at 20°.
  - Why the long bridge: d's relaxation is multiplied by 1 − c_spread, which is suppressed up to about 3σd = 9 px from a
    confident material ridge. A shadow contour is therefore cut where it crosses a detected material edge. The tight
    20° keeps the two edges of a thin band (a few px apart along e) from being bridged.
  - **Curve** = a connected component (contour_vote.components) with ≥ 10 centres.
- **Material boundary** B = the candidate's m1 ∪ the frozen region boundary. The region boundary is the pixels whose
  group_ids differ from their right or lower neighbour.
- **Crossing sites of a curve K:**
  - **hits** = K's centres in B, plus the pixels of each K link's straight segment in B (sampled every 0.5 px and
    rounded; the 8-adjacent links have none);
  - hits are grouped by single linkage within 3 px. A site's point q is the hit nearest the group's centroid.
  - **K's local tangent at q:** the axial mean (doubled angles) of θ + 90° over K's centres within 6 px of q (nearest 5
    centres if none). The local normal n_q is perpendicular to it.
  - **B's local orientation at q:** the structure tensor of B. That is B as float, cv2.GaussianBlur σ 1, cv2.Sobel 3 × 3,
    and the products smoothed with GaussianBlur σ 2. B's tangent is perpendicular to the dominant gradient. Coherence =
    (λ1 − λ2) / (λ1 + λ2).
  - **A site is a crossing iff both hold:**
    - **(a) transverse:** the angle between B's tangent and K's tangent at q is ≥ 30°, or B's coherence at q is < 0.3
      (a junction);
    - **(b) two-sided:** within 20 px of q, K has ≥ 3 centres on each side. A centre's side is the sign of the projection
      of (p − q) on K's tangent at q. It must have |projection| ≥ 3 px and lie more than 2 px from B (common.dist_to).
- **Pair position:** x = at7 of illumination_edge/outputs/sobel_base/pairs.jsonl (every pair has one).
  - A pair lies **on a curve** if a centre of that curve is within 3 px of x (Euclidean).
  - It lies **on a crossing curve** if one of the curves it lies on has a crossing q with |q − x| ≤ 50 px.
- **Sizing (per scope, with CIs):**
  - **the share of the wrongly relaxed m pairs** (m pairs d relaxes) on a crossing curve;
  - the same share for the i pairs d relaxes, and as information for all m and all i pairs;
  - information: the share on any curve, and crossings per image (median).
- **Registered bar:** the test is built only if that train share (point estimate) is ≥ 20% of the wrongly relaxed m
  pairs. If not, the share is reported and the run stops.
- **The ratio test (only if the bar passes):**
  - **Log step at a centre p:** Δ(p) = ℓ(p + 3e) − ℓ(p − 3e), with ℓ = sobel_base.log_image of the image (3 channels)
    after cv2.GaussianBlur σ 1, sampled bilinearly (cv2.remap).
    - Δ(p) is negated where e · n_q < 0, so both sides use one across direction.
  - **Side steps** Δ− and Δ+ = the per-channel median of Δ(p) over each side's centres, as in (b).
  - **Score** = ‖Δ+ − Δ−‖ / max(½(‖Δ+‖ + ‖Δ−‖), 0.02). A constant step (low score) reads as shadow, a changing step
    (high score) as material.
  - **A pair's score** is that of its nearest crossing (the q nearest x among the crossings that put it on a crossing
    curve); ties take the max. Pairs without a crossing are not covered.
  - **Readouts (train and scopes, with CIs):**
    - i-vs-m AUC of the score on the covered pairs (P(score_m > score_i), ties ½);
    - **as a veto on d's relaxed pairs:** a covered relaxed pair with score ≥ t becomes unrelaxed. Caught m and lost i
      are counted as in task 1, with rates over all m and all i of the scope.
    - **"At the i loss allowed by task 1's bar"**, my reading: task 1's bar allows i loss while net = caught m rate −
      lost i rate stays > 0. Reported:
      - (i) the threshold with the most caught m among those with train net > 0 (point estimate), with that net's CI;
      - (ii) the threshold whose lost i rate equals task 1's d + f lost i rate. Its caught m is reported (the same i
        budget as the ceiling contour).
    - Both thresholds are chosen on train in-sample and are information. Nothing is adopted.

## Contour on d, round 2: α-gated ceiling contour, the contour ratio test on crossings, contour continuity (owner; pair-level screen; registered 2026-12-13, before any labelled computation of this round)

- **Where:** branch contour-on-d, after c341fd9 (round 1: task 1 failed its bar; the ratio test failed its sizing bar).
  Code: illumination_edge/contour_on_d.py, command `round2`. Outputs: illumination_edge/outputs/contour_on_d/round2/.
- **In-sample (stated by the owner and registered):** all three tasks are chosen on the same 60 train images that
  produced round 1's results.
  - Task 1 follows round 1's α-tercile result (only α low cleared 0).
  - Task 3 follows round 1's continuity observation (58.9% of the wrongly relaxed m lie on a linked relaxed curve,
    against 88.8% of the relaxed i).
  - Task 2 follows the waiver of round 1's sizing bar.
  - None of these screens is a confirmation.
- **Scope, inputs, pairs, relaxation and bootstrap:** as round 1.
  - Train only (60). No val image or val grade, no GPU. OpenCV + numpy. At most 4 workers.
  - A pair is relaxed iff its segment-band relaxation is ≥ 0.5.
  - Image bootstrap, 2000 resamples, default_rng(0). Every variant below only lowers R_d, so no pair becomes newly
    relaxed.
  - Nothing is adopted.
- **Common readouts against d alone** (round 1's task 1 code), on all 60, with the 42, the 38 and the α terciles as
  information:
  - caught m and lost i (counts; rates over all m and all i of the scope);
  - net = caught m rate − lost i rate;
  - i-vs-m AUC and ΔAUC;
  - m false relaxation at d's own i recall (matched) and its Δ.
- **Screen bar (each task, its best setting by the all-60 net point estimate):** net > 0 (point estimate), and the lower
  bound of its 95% CI above −0.5 points (−0.005).
  - **For each task that passes:** the rule and code are written for the evaluation session to build bundles (a weight
    configuration with an R export). No bundle is built here, and no val image is read.
- **Pixel attribution (tasks 2 and 3):**
  - N = the relaxed nodes of round 1 (k = 7 centres with 1 − w_d ≥ 0.5), linked as round 1: links (ω 40°, g 0) ∪
    (ω 20°, g 11), i.e. gaps ≤ 11 px. Components and lengths (number of centres) are as round 1.
  - A node set Z is **un-relaxed** by setting R_d = 0 at every pixel x with dist(x, Z) ≤ 5 px and dist(x, Z) <
    dist(x, N \ Z). dist is common.dist_to, DIST_MASK_PRECISE; ties stay with N \ Z.
  - 5 px is the reach of configuration 3's band kernel. Label-free check on 4 train images: 96–99% of the pixels with
    1 − w_d ≥ 0.5 lie within 5 px of a node of N.

### Task 1: α-gated ceiling contour on d

- **Rule:** round 1's combination (R_df = 0 where R_b − R_f > 1e-6, else R_d), applied only on images with α_map ≤ 4.70°.
  Elsewhere d is unchanged.
  - 4.70° is the α rule's cutoff, registered before this run. No train image lies at either cutoff: α values near them
    are 3.534 and 4.544 / 4.921.
  - 17 train images are gated.
- **Information row:** the gate at α_map ≤ 3.43°, the material detector's blind spot (10 train images). It is not
  eligible for the bar.
- **Reported:** the common readouts on the gated images and on all 60.
- **The bar** is on all 60 at the 4.70° gate.

### Task 2: the contour ratio test on crossings (the sizing bar waived)

- **Crossings:** round 1's curves (≥ 10 centres) and crossing sites (transverse, two-sided; B = candidate m1 ∪ frozen
  region boundary), unchanged.
- **Log step at a side centre p:** Δ(p) = ℓ(p + 3e) − ℓ(p − 3e), with:
  - ℓ = sobel_base.log_image (natural log, 3 channels), cv2.GaussianBlur σ 1, sampled bilinearly (cv2.remap);
  - e = (cos θ, sin θ) in (col, row).
  - Δ(p) is negated where e · n_q < 0. n_q = (cos(φ + 90°), sin(φ + 90°)) in (col, row), with φ the curve's tangent at q.
- **Step difference at a crossing:** δ = ‖median(Δ over the + side) − median(Δ over the − side)‖₂, in log units.
  - The sides are round 1's (b): within 20 px of q, |projection| ≥ 3 px, more than 2 px from B. Medians are per
    channel.
- **Curve:** δ_K = the max of δ over K's crossings.
  - **Rule at threshold t:** K is material iff δ_K > t. Then all its nodes are un-relaxed (the attribution above). A
    consistent step (δ_K ≤ t) keeps K relaxed.
  - **Grid:** t ∈ {0.1, 0.2, 0.3} log units.
- **Covered pairs:** pairs with a node of a curve that has ≥ 1 crossing within 3 px of at7. A pair's score = the max δ_K
  over those curves.
- **Reported:**
  - the common readouts on all 60;
  - on the covered pairs: m un-relaxed, i un-relaxed (rates over covered m / covered i) and net, with CIs;
  - the AUC of the score (m vs i: P(score_m > score_i), ties ½) on the covered i and m pairs, with a CI. As information,
    the same on the covered pairs d relaxes.

### Task 3: contour continuity

- **Rule at L:** un-relax Z = the nodes of N whose component has fewer than L centres. Also set R_d = 0 at every pixel
  with 1 − w_d ≥ 0.5 and no node of N within 5 px. Those are relaxed points that are on no linked contour.
- **Grid:** L ∈ {10, 20, 40, 80} (centres ≈ px). L = 10 keeps exactly round 1's curves.
- **Reported:** the common readouts on all 60.

### Hand-off: the two arms that passed the screen, for the evaluation session (written after the round 2 results)

- **Why these two:** tasks 1 and 3 passed the screen bar (DECISIONS.md, 2026-12-13, round 2). Task 2 failed. Both are
  in-sample screens on the 60 train images; nothing is adopted.
- **Arm g, d_ceil_a470** (configuration edge_pipeline/configs/pipeline_study/weights/d_ceil_a470.json):
  - R = R_d on images with α_map > 4.70°;
  - on images with α_map ≤ 4.70°, R = 0 where R_b − R_f > 1e-6, else R_d.
  - R_b, R_d, R_f are the registered R of b_disc_cand, d_soft_conf and f_cand_ceiling, each checked against its pinned
    manifest. α_map comes from shadow_isd.json.
- **Arm h, d_cont_L20** (configuration d_cont_L20.json):
  - **Nodes:** the ceiling contour run's k = 7 edge centres (dense/, checked against dense_sha256.txt, SHA-256 pinned)
    with 1 − w_d ≥ 0.5.
  - **Links:** edges/contour_vote.py (brought over unchanged from ceiling-contour b95ffba; SHA-256 pinned), (ω 40°, g 0)
    ∪ (ω 20°, g 11).
  - **Rule:** Z = the nodes of components with < 20 centres. R = 0 at pixels within 5 px of Z and strictly nearer Z than
    the other nodes (ties kept). Also R = 0 at pixels with 1 − w_d ≥ 0.5 and no node within 5 px. Elsewhere R_d.
  - Distances are exact (integer offsets within 5 px), so R is bit-reproducible. distanceTransform is not used.
- **Weight:** the registered shaping, as every arm. Geometry none, frozen regions: bundle ids d_ceil_a470.g_none.r_frozen
  and d_cont_L20.g_none.r_frozen.
- **Code:** illumination_edge/pipeline_weight_contour_d.py (export / register / verify). The evaluation session:
  1. merges branch contour-on-d into its branch;
  2. runs `export --arm <id>` (all 80 by default; label-free);
  3. runs `register --arm <id>` and pins the printed manifest SHA-256 in the configuration's
     reference.manifest_sha256;
  4. builds with `pipeline_bundles.py build --arms <id> --set <set>`, then `ready`. weight_R applies the registered
     export gate.
- **Verified here (train only, no val image):** both exports, written to a local folder, equal round 2's maps bit for bit
  on the 60 train images, and their pair relaxations equal round 2's rows exactly.
  - Without --out, export refuses to write into a folder that resolves into another worktree.

## Contour on d, round 3: level controls for arms g and h, and the ratio test extended (owner; pair-level; registered 2026-12-13, before any labelled computation of this round)

- **Where:** branch contour-on-d, after c49a563. Code: illumination_edge/contour_on_d.py, command `round3`; outputs in
  illumination_edge/outputs/contour_on_d/round3/. Controls' export code: pipeline_weight_contour_d.py.
- **In-sample (registered):** both tasks follow round 2's results on the same 60 train images.
  - Task 1 follows round 2's observation that arms g and h leave AUC and matched false relaxation unchanged.
  - Task 2 follows round 2's best threshold sitting at the top of its grid.
- **Scope, inputs, pairs, relaxation (≥ 0.5) and bootstrap:** as rounds 1–2. Train only (60), no val image or val
  grade, no GPU, OpenCV + numpy, at most 4 workers. Nothing adopted.

### Task 1: level controls (information; no bar)

- **Control of an arm:**
  - weight w_c = w_d^p on the images the arm changes, w_d elsewhere, with p ∈ (0, 1). So d relaxes less there.
  - Affected images: g, the 17 with α_map ≤ 4.70°; h, all 60.
  - As an R map (for the registered shaping): R_c = (1 − w_d^p) / 0.95, computed in float64 from w_d = shape(R_d) and
    stored as float32. Shaping it returns w_d^p up to float rounding.
- **Pair level:** the readout (max of 1 − w over the segment band) is monotone in w. So a pair's relaxation under the
  control is 1 − (1 − r_d)^p, with r_d its relaxation under d, and an i pair d relaxes is lost iff r_d < τ = 1 − 0.5^(1/p).
- **Choice of p** (from round 2's stored d values; label use is in-sample, as registered):
  - k = the arm's lost i on all 60 in round 2 (g: 24; h: 164);
  - sort the relaxations of the i pairs d relaxes on the affected images, r_(1) ≤ r_(2) ≤ …;
  - τ = (r_(k) + r_(k+1)) / 2, so the control loses exactly k i pairs; p = ln 0.5 / ln(1 − τ).
  - If r_(k) = r_(k+1) there is no exact match: τ is then taken between the next distinct values above, and this is said.
  - p is fixed for the bootstrap.
  - Information: the range of caught m over every τ in (r_(k), r_(k+1)] (the same lost i).
- **Check:** the pair values from the control's maps equal 1 − (1 − r_d)^p within 1e-6, and the control loses exactly k
  i pairs.
- **Reported** (all 60; for g also the 17 affected images):
  - the common readouts of the control against d (caught m, lost i, net with CI, AUC, matched m false relaxation);
  - the paired difference arm − control in caught m (count and rate, CI) and in net (CI).
- **Arm ids** d_lvl_g and d_lvl_h. Their rule and code are written like g and h, whatever the result.

### Task 2: the ratio test, extended

- **Whole-contour version** (round 2's rule): t ∈ {0.1, 0.2, 0.3, 0.5, 0.8, 1.2} log units. The first three must reproduce
  round 2's pair values exactly.
- **Local version:**
  - each crossing (round 1's crossings, round 2's δ) with δ > t un-relaxes only the nodes of its curve within 15 px
    (Euclidean) of its point q. The crossing is judged by its own δ;
  - Z = the union over such crossings; the 5 px attribution as round 2;
  - t over the same six values.
- **Covered pairs:**
  - whole-contour: as round 2;
  - local: pairs within 3 px of a node that lies within 15 px of a crossing q on its own curve. Score = the max δ of
    those crossings.
- **Reported, per version and t, as round 2's task 2:**
  - the common readouts on all 60;
  - on the covered pairs: m un-relaxed, i un-relaxed and net, with CIs;
  - the AUC of δ (m vs i) on the covered pairs.
- **Screen bar (as before):**
  - the best of the 12 settings by the all-60 net point estimate passes if its net is > 0 and its lower 95% CI bound
    is above −0.5 points;
  - if it passes, its rule and code are written for the evaluation session.

### Hand-off: three more arms for the evaluation session (written after the round 3 results)

- **Arm d_lvl_g** (configuration d_lvl_g.json): w = w_d^p with p = 0.7707843687845775 on images with α_map ≤ 4.70°, and
  w_d elsewhere. As R: (1 − w_d^p) / 0.95, float64 → float32. It is the level control of g, matched on its 24 lost i.
- **Arm d_lvl_h** (d_lvl_h.json): w = w_d^p with p = 0.6840504538480918 on every image. It is the level control of h,
  matched on its 164 lost i.
- **Arm d_ratio_lo08** (d_ratio_lo08.json; it passed round 3's screen bar):
  - the local contour ratio test at t 0.8 log units;
  - round 1's d-relaxed curves and crossings, round 2's δ;
  - each crossing with δ > 0.8 un-relaxes its curve's nodes within 15 px of q, through the 5 px attribution.
  - **Exact distances:** contour_on_d.geometry(exact=True) tests "more than 2 px from B" by integer offsets, and the
    attribution uses integer offsets, so R is bit-reproducible.
  - It reads the image (the log step), the candidate's m1 and the frozen bundle's group_ids, as round 1.
- **Code:** pipeline_weight_contour_d.py (export / register / verify; the arms above join d_ceil_a470 and d_cont_L20).
  The procedure is as in round 2's hand-off: merge, export, register, pin the printed manifest SHA-256, then
  pipeline_bundles build --arms <id>.
- **Verified here (train only, local folder):** each export equals round 3's maps bit for bit on the 60 train images,
  and the pair relaxations equal round 3's rows exactly. g and h still verify after contour_on_d.py switched to the
  in-branch edges/contour_vote.py, which is byte-identical.

## Contour on d, round 4: val material-failure diagnostic, and c plus the ceiling contour (owner; registered 2026-12-13, before any computation of this round)

- **Where:** branch contour-on-d, after 617db66. Code: illumination_edge/contour_on_d.py, commands `diag` and
  `cceil`. Outputs: illumination_edge/outputs/contour_on_d/round4/.
- **Splits:**
  - item 1 reads val as development data (owner: val is now development);
  - item 2 is train only (60);
  - the test split is never read.
- No GPU. OpenCV + numpy. At most 4 workers. Nothing adopted.

### Item 1: diagnostic of configuration 3's material failures on val (information)

- **Grades:** configuration 3 = the cfg3.batch20k rows of <Project>/pipeline_study/eval/stage6/rows.json (Stage 6's
  grading of the stored 20k solves). A failing material pair is kind m, eligible at τ* 0.30 and fail0.30.
- **Images:**
  - acharya_mrudula_039;
  - the three other val images with the highest material failure rate ER_m (failing / eligible m at τ* 0.30). Ties go
    to the larger failing count, then name order;
  - this picks baskar_akilan_004 (12 / 14), adke_neel_074 (6 / 7) and amir_adnan_023 (23 / 29), read from the rows
    before this registration. Information: by failing count, the top three others would be visaria_keval_069,
    amir_adnan_023 and taiwei_cui_084.
- **Per failing m pair:**
  - **(a) Ceiling contour call (setting C_w40_g0_v0.3_L10):**
    - definition: a pixel of the voted mask C lies within 2 px of x = at7. These are the research session's mask
      (masks/C_w40_g0_v0.3_L10, codebase-contour) and its pair rule;
    - the value is cross-checked against its stored pair_calls.npy column;
    - also reported: whether arm f's subtraction removes relaxation on the pair's segment band (M = R_b − R_f > 1e-6
      somewhere on it).
  - **(b) One frozen region group:** both patches get the same label on configuration 3's group_ids
    (bundles/a_cfg3.g_none.r_frozen). A patch's label is the most frequent label within its annotated radius r; ties go
    to the smaller label (region_sweep_eval.patch_label).
  - **(c) Relaxation at the pair:** the max of 1 − w over the segment band (seg_hits, 1 px), for configuration 3
    (a_cfg3), c_disc_conf and d_soft_conf, each from its registered R. Relaxed iff ≥ 0.5.
- **Attribution under configuration 3:**
  - each failing m pair is classed as weight only (configuration 3 relaxes it, different groups), region only (same
    group, not relaxed), both, or neither;
  - counts per image and pooled. **The class with the most pairs "dominates";** both-dominant is said when "both" is
    the largest class.
  - Information: the same classes with c's and d's relaxation in place of configuration 3's.

### Item 2: c plus the ceiling contour (train only; pair level; screen)

- **In-sample:** it follows rounds 1–3 on the same 60 train images.
- **Rule:**
  - R_cf = 0 where R_b − R_f > 1e-6, else R_c, with R_c = c_disc_conf's registered R;
  - weight = the registered shaping, so 1 (c's unrelaxed value) on M and c's weight elsewhere.
- **Check:** c's pair values equal the Stage 3 pre-screen's c_disc_conf|none values within 1e-6.
- **Readouts against c alone** (the common readouts of round 2, with c in place of d), per scope (train / all 60, the
  42, the 38, α low / mid / high):
  - caught m, lost i, net with CI;
  - AUC and ΔAUC;
  - m false relaxation at c's own i recall, and Δ.
- **Level control** (as round 3, with c):
  - w_c^p on all 60 images, with p chosen so the control loses exactly the arm's lost i. τ is the midpoint between the
    k-th and (k+1)-th c-relaxed i relaxations;
  - its readouts, and the paired difference arm − control in caught m and net;
  - code arm id c_lvl. It is written only if c_ceil passes.
- **Screen bar:** all-60 net > 0 as a point estimate, with the lower 95% CI bound above −0.5 points.
  - If it passes, the rule and code for bundle export are written (arm id c_ceil), and the round stops.

### Hand-off: c_ceil and c_lvl (written after the round 4 results)

- **Status:** c_ceil passed the screen (DECISIONS.md, round 4). Its level control c_lvl beats it at the same i loss.
- **Arm c_ceil** (configuration c_ceil.json): R = 0 where R_b − R_f > 1e-6, else R_c, on every image. R_c is
  c_disc_conf's registered R.
- **Arm c_lvl** (c_lvl.json): w = w_c^p with p = 0.6521999335231207 on every image. As R: (1 − w_c^p) / 0.95.
- **Code:** pipeline_weight_contour_d.py. Its round 2 functions took a base_arm parameter, which defaults to
  d_soft_conf, so the d arms are unchanged; spot re-exports are bit-equal.
  - The procedure is as in round 2's hand-off.
  - **Verified on the 60 train images (local folder):** c_ceil's R equals round 4's map bit for bit, with pair values
    exact. c_lvl's R equals control_R(R_c, p) bit for bit, and its pair values equal 1 − (1 − r_c)^p within 7.6e-8.

## Contour on d, round 5: an illumination floor (c_floor) and the ceiling's groove fix (c_ceil2) (owner; registered 2026-12-13, before any labelled computation of this round)

- **Where:** branch contour-on-d, after a0e59d1. Code: illumination_edge/floor_run.py (log_chromaticity env). Outputs:
  illumination_edge/outputs/contour_on_d/round5/.
- **Splits:**
  - design and every readout that chooses are on train (60);
  - acharya_mrudula_039, baskar_akilan_004 and adke_neel_074 are read as development (counts only);
  - the test split is never read.
- **In-sample (registered):** this round follows the round 4 diagnostic of those three val images.
- No GPU. OpenCV + numpy on image data. At most 4 workers. Nothing adopted.
- **Physics (owner):** a shadow darkens a surface by at most the image's full-shadow depth. An edge whose dark side is
  darker than that, relative to its bright side, must be a darker material.

### 1. Full-shadow depth per image (label-free)

- **Source:** the first solve of arm c with frozen regions: <Project>/pipeline_study/runs/c_disc_conf.g_none.r_frozen/
  <stem>/<stem>_optimum.npz.
  - x[0] = a and x[1] = b, with log L = a·n + b·g, g = (1, 1, 1)/√3 and n = the bundle's isd.
  - **Check** (label-free, 5 train images): a·n + b·g reconstructs the stored log_L within 2.4e-7.
- **Units:** A(x) = a(x)·n̄(x), with n̄ = the mean of n's three components. A is the a-term's contribution to the channel
  mean of log L. The edge steps are measured in the same unit (b = channel-mean log I).
- **Pixels:** not sky and not saturated (the bundle's region/mask/sky and region/mask/saturated).
- **Thin structures removed** (cv2 ellipse 9 × 9, width ≥ 9 px):
  - for the shadow end, A_lo = closing(A) (= −opening(−A)), which removes dark streaks thinner than 9 px;
  - for the lit end, A_hi = opening(A), which removes bright streaks.
- **Depth (my reading, registered):** depth_q = P_{100−q}(A_hi) − P_q(A_lo), q ∈ {5, 2, 1}.
  - P_q(A_lo) is the owner's q-th percentile of −a (its sign flipped back).
  - **Why a lit end is needed:** a is not zero on lit surfaces. On 5 train images (label-free) its median is −0.5 to −2.0
    and its 95th percentile +0.9 to +2.6, because the solve does not pin L's gauge at the lit level. So depth is measured
    from the mirrored lit percentile.
  - Information: the literal reading P_{100−q}(−A_lo) is reported beside it.
- **Validation (labelled, train only):**
  - for every train i pair, the step at x (as in item 2) against depth_q + margin, margin ∈ {0.1, 0.2};
  - reported: the share of i pairs whose step exceeds it (the false-call rate), pooled over the 60 and per image
    (median, max, images above 10%);
  - the same share for m pairs, as information.

### 2. Arm c_floor (grid: q ∈ {5, 2, 1} × margin ∈ {0.1, 0.2}; ids c_floor_q<q>_m<margin>)

- **Step at a point x:**
  - b(t) = the channel mean of the edge-profile sampler's 3-channel log I at x + t·e (edges.ceiling.point_levels: t ∈
    [−12, 12] step 0.5, e from the k = 7 e_angle, near-saturated samples excluded);
  - step = |median b over t ∈ [6, 12] − median b over t ∈ [−12, −6]|.
  - The windows start 6 px out: a groove of 2–4 px with x on either of its walls ends by 4 px, plus 2 px margin.
  - Fewer than 3 valid samples in a window means no step (not un-relaxed).
- **Nodes:** the k = 7 edge centres (ceiling contour dense/, manifest-checked) at which c's relaxation 1 − w_c is ≥ 0.5.
  - Z = the nodes whose step is > depth_q + margin.
  - R_c is set to 0 at pixels within 5 px of Z and strictly nearer Z than the other nodes (exact integer distances; ties
    kept). That sets the weight to 1, c's unrelaxed value. Elsewhere R_c.

### 3. Arm c_ceil2: the groove fix on c + ceiling

- **Groove:** a dense centre whose stored class is dark band (β ≥ 0.5, polarity −1), with W ≤ 4 px (finite, not
  censored), and whose two flank medians differ by ≥ 0.1. The flanks are b over t ∈ [−12, −8] and [8, 12], the
  registered band flanks.
- **Treated as a step measured on its flanks:**
  - dark side = the lower flank's valid samples, bright side = the higher flank's;
  - pool = setting C's (Rp 80, χ within 0.10 of the mean χ over the dark-flank samples, not near-saturated, outside the
    band corridor t_lo − 3 … t_hi + 3, at least 200 pixels);
  - material iff P75(dark-flank samples) ≥ P75(pool) − 0.2, median(bright-flank samples) ≥ P95(pool) + 0.1, and r ≥ 1.3
    (setting C's rule).
  - Only centres on contours (lab_w40_g0) with ≥ 10 centres are evaluated. Shorter contours cannot be material, so this
    is exact.
- **Vote and subtraction:**
  - new calls = setting C's stored dense calls ∪ the groove calls;
  - the vote is setting C's (contour_vote.vote, L 10, v 0.3), giving C2;
  - m1'' = m1_cand ∪ C2; illum2 = raw & ~(dist ≤ 4 to m1'');
  - M2 = {k(d(x, illum_cand)) > k(d(x, illum2))}, with k the band kernel (r0 2, σ 1, 0 beyond 5) and exact integer
    distances. c_ceil2: R = 0 on M2, R_c elsewhere.
- **Gates (stop if they fail):**
  - with no groove calls, the vote reproduces the stored C mask on every image;
  - illum2 reproduces the stored f illum (ceiling_contour__material) on every image;
  - M with C2 = C equals round 4's c_ceil removal mask (R_b − R_f > 1e-6) on every train image.

### 4. Readouts and bar

- **Per setting** (round 2's common readouts against c, as round 4 item 2), on train: all 60, the 42, the 38, α low /
  mid / high:
  - caught m, lost i, net with CI;
  - AUC, ΔAUC;
  - m false relaxation at c's own i recall.
- **Level control per setting:** w_c^p on all 60, matched on lost i (round 3's rule), with the paired difference arm −
  control.
- **Development counts on 039, 004 and 074:**
  - per setting: c-relaxed m un-relaxed, c-relaxed i un-relaxed, and configuration 3's failing m (25 / 12 / 6)
    un-relaxed by the arm;
  - each image's depth_q.
- **Screen bar:**
  - the best c_floor setting by all-60 net passes if net > 0 and its lower 95% CI bound > −0.5 points; c_ceil2 is judged
    alone by the same bar;
  - code is written for every setting that meets the bar on its own (arm ids c_floor_<setting>, c_ceil2), and the
    round stops.

### Hand-off: c_floor_q1_m01, c_floor_q1_m02 and c_ceil2 (written after the round 5 results)

- **Passing settings** (DECISIONS.md, round 5): c_floor q1 margin 0.1 and q1 margin 0.2, and c_ceil2.
- **Ids are written without the dot** (c_floor_q1_m01 = q1, margin 0.1; c_floor_q1_m02 = margin 0.2), so bundle ids
  such as c_floor_q1_m01.g_none.r_frozen carry no extra dot.
- **Rules:** as registered in items 1–3 above. Configurations: c_floor_q1_m01.json, c_floor_q1_m02.json and
  c_ceil2.json.
- **Code:** illumination_edge/floor_run.py (floor_map, ceil2_map). They are the run's operations as functions, called
  by pipeline_weight_contour_d.py (export / register / verify).
- **Extra input for c_floor:** arm c's first solve (runs/c_disc_conf.g_none.r_frozen), which supplies the depth.
  - The exporter refuses a solve whose content hash differs from the c bundle's, or whose cap is not 20,000.
  - It records the solve file's SHA-256 per image.
  - **Building c_floor for an image needs arm c solved on it first.** That is done for all 80.
- **Verified on the 60 train images (local folder):** the exports' pair relaxations equal round 5's rows exactly for all
  three arms. The run's inline code and the export functions agree.

## Contour on d, round 6: texture continuity across an edge (c_tex) (owner; registered 2026-12-14, before any labelled computation of this round)

- **Where:** branch contour-on-d, after abf3e12. Code: illumination_edge/tex_run.py (log_chromaticity env). Outputs:
  illumination_edge/outputs/contour_on_d/round6/.
- **Splits:**
  - train (60) for design and every readout that chooses;
  - acharya_mrudula_039 (val) as development (one count);
  - the test split is never read.
- **In-sample:** it follows rounds 4–5 on the same images, and 039 was picked from its failures.
- No GPU. OpenCV + numpy. At most 4 workers. Nothing adopted.
- **Physics (owner):** a shadow multiplies the surface. In log space it shifts brightness but keeps the texture. A
  material edge changes the texture. The cue uses no colour and no brightness levels.

### 1. Descriptor (label-free)

- **Log intensity:** ℓ = the channel mean of sobel_base.log_image.
  - Gradients: cv2.Sobel 3 × 3 with scale 1/8 (per px), giving gx and gy.
- **Points and windows:**
  - points p carry the k = 7 e_angle θ: e = (cos θ, sin θ) in (col, row) across the edge, τ = (−sin θ, cos θ) along it;
  - side s = ±1 window: W × W samples at p + s·u·e + v·τ, with u ∈ {o + 0.5, …, o + W − 0.5} and v ∈ {−(W−1)/2, …,
    (W−1)/2};
  - gx and gy are sampled bilinearly (cv2.remap, BORDER_REFLECT_101).
- **Local mean removed (my reading):** in each window, ℓ's local mean and linear trend are removed. For gradients that
  means subtracting the window's mean gradient vector from every sample. That removes smooth shading and keeps texture.
- **Descriptor per window:**
  - h = the magnitude-weighted histogram of unsigned gradient orientation (8 bins over [0, π)), normalised to sum 1;
  - E = the mean of |g|² (after the mean removal).
- **Dissimilarity:** D = χ²(h₊, h₋) + |ln(E₊ / E₋)|, with χ² = ½ Σ (h₊ − h₋)² / (h₊ + h₋) over bins with a non-zero
  sum.
- **Noise floor (my reading, registered):**
  - σ = Immerkær's estimate on ℓ: √(π/2) · Σ|ℓ ∗ M| / (6 (W_img − 2)(H_img − 2)), with M = [[1, −2, 1], [−2, 4, −2],
    [1, −2, 1]];
  - E_noise = 0.375 σ², the expected |g|² of white noise under the scaled Sobel;
  - **abstain** where both sides have E < 2·E_noise. An abstained point is never un-relaxed and has D = 0 in the AUC.
- **Grid:** W ∈ {7, 11, 15} px × offset o ∈ {3, 5} px (6 descriptors).

### 2. Arm c_tex (ids c_tex_w<W>_o<o>_p<pct>; 18 settings)

- **Nodes:** the k = 7 edge centres (dense/, manifest-checked) at which c's relaxation 1 − w_c is ≥ 0.5, as c_floor.
- **Threshold:** t = the 80th, 90th or 95th percentile of D over the non-abstained nodes of all 60 train images, pooled,
  per descriptor. It is label-free and fixed before any pair is read.
- **Rule:** Z = nodes with D > t and not abstained. R_c = 0 within 5 px of Z and strictly nearer Z than the other
  nodes (exact distances, ties kept; as c_floor). Elsewhere R_c.

### 3. Readouts (train; as rounds 4–5)

- **Per setting:** caught m, lost i, net with CI, AUC and ΔAUC of the arm's relaxation, and m false relaxation at c's own
  i recall. Scopes: all 60, the 42, the 38, α low / mid / high.
- **Level control per setting:** w_c^p matched on lost i (round 3's rule), with the paired difference arm − control.
- **AUC of the dissimilarity:**
  - per descriptor: D at the pair's at7 (with the k = 7 e_angle there);
  - P(D_m > D_i), ties ½, over the i and m pairs c relaxes (≥ 0.5), with abstained pairs at D = 0, and an
    image-bootstrap CI;
  - information: the same over measurable pairs only, and the abstained share per type.
- **Development:** on 039, the number of its 25 failing m (configuration 3, τ* 0.30) that each setting un-relaxes.

### 4. Bar

- **Screen bar:** the best setting by all-60 net passes if:
  - its net is > 0 with the lower 95% CI bound > −0.5 points;
  - and its descriptor's AUC among relaxed pairs (point estimate, abstained at D = 0) is > 0.6.
- **If the best passes:** code is written for every setting that meets all three conditions on its own (arm ids
  c_tex_<setting>), and the round stops.

## Contour on d, round 7: SAM 2.1 segment boundaries (c_sam) (owner; quick screen; registered 2026-12-14, before any labelled computation of this round)

- **Where:** branch contour-on-d, after e85615b. Code: illumination_edge/sam_run.py (log_chromaticity env). Outputs:
  illumination_edge/outputs/contour_on_d/round7/.
- **Splits:** train (60) for every readout that chooses; acharya_mrudula_039 (val) as development (one count); the test
  split is never read.
- **In-sample:** it follows rounds 4–6 on the same images.
- No GPU (cached maps only; SAM is not run). OpenCV + numpy. At most 4 workers. Nothing adopted.
- **Label maps (cached, read-only):** ../codebase-prep-8a/edge_pipeline/outputs/phase8j/sam_bplus/masks/<stem>.npz
  ("label").
  - This is SAM 2.1 hiera-base-plus (facebook/sam2.1-hiera-base-plus @ b7320756; 32 × 32 grid, predicted IoU ≥ 0.8,
    stability ≥ 0.92, box NMS 0.7, masks ≥ 100 px). Each pixel carries the smallest kept mask covering it; 0 = no mask.
  - It is the cache the SAM object-regions registration (2026-12-01) used. The arm uses only this cache.
  - Information (diagnostic only): the SAM 2.1 hiera-small cache (phase8i/sam/masks).
  - Each file's SHA-256 is recorded. The map's shape must equal the image's.
- **Segment boundary:** pixels with a 4-neighbour of a different label (label 0 included).

### 1. Diagnostic (labelled; train)

- **Patch label:** the most frequent label within the annotated radius r (ties to the smaller label;
  region_sweep_eval.patch_label). A pair is in **different segments** if its two patch labels differ.
- **Reported:**
  - the share of i pairs and of m pairs in different segments (all pairs, and the pairs c relaxes);
  - the AUC of "different segment" (binary; m vs i; ties ½) among the pairs c relaxes, with an image-bootstrap CI;
  - the small model's numbers beside them.

### 2. Arm c_sam (ids c_sam_s05, c_sam_s08)

- **Contours:**
  - nodes = the k = 7 edge centres (dense/, manifest-checked) with c's relaxation 1 − w_c ≥ 0.5, as c_floor and c_tex;
  - linked as round 2: contour_vote links (ω 40°, g 0) ∪ (ω 20°, g 11); a contour is a connected component;
  - its length is its number of centres. There is no minimum length.
- **Boundary share of a contour:** the share of its centres within 2 px (exact Euclidean) of a segment boundary.
- **Rule at s ∈ {0.5, 0.8}:**
  - Z = the nodes of contours with boundary share ≥ s;
  - R_c = 0 within 5 px of Z and strictly nearer Z than the other nodes (exact distances, ties kept; as c_floor);
    elsewhere R_c.
- **Pair score (for the bar's AUC):** the largest boundary share among the contours with a node within 3 px of at7. A
  pair with no such contour scores 0.

### 3. Readouts and bar (as rounds 5–6)

- **Per setting** (train; all 60, the 42, the 38, α low / mid / high): caught m, lost i, net with CI, AUC and ΔAUC, and m
  false relaxation at c's own i recall. Also a level control (w_c^p matched on lost i) with the paired difference.
- **039:** how many of its 25 failing m (configuration 3, τ* 0.30) each setting un-relaxes.
- **Bar:** the best setting by all-60 net passes if its net is > 0, its lower CI bound is > −0.5 points, and the AUC of
  the pair score (m vs i) among the pairs c relaxes is > 0.6.
  - The diagnostic's "different segment" AUC is reported beside it and is not the bar's.
  - If the best passes, code is written for each setting meeting all three on its own (arm ids c_sam_<setting>), and
    the round stops.

## Contour on d, round 8: SAM 2.1 tested at each edge point's own two sides (c_samp) (owner; registered 2026-12-14, before any labelled computation of this round)

- **In-sample (owner, registered):** this design follows round 7's patch-level diagnostic (AUC 0.726) on the same 60
  train images. It is not an independent test.
- **Where:** branch contour-on-d, after 6c7500d. Code: illumination_edge/samp_run.py. Outputs:
  illumination_edge/outputs/contour_on_d/round8/.
- **Splits:** train (60) for every readout; acharya_mrudula_039 (val) as development (one count); the test split is
  never read.
- No GPU (cached maps; no solve). OpenCV + numpy. At most 4 workers. Nothing adopted.
- **Label maps:** round 7's SAM 2.1 caches. base-plus = phase8j/sam_bplus, small = phase8i/sam (codebase-prep-8a,
  read-only).

### Rule (arm c_samp; 16 settings, ids c_samp_o<o>_p<P>_u<π×10>_<bp|both>)

- **Points:** the k = 7 edge centres with c's relaxation 1 − w_c ≥ 0.5 (as rounds 5–7). e = (cos θ, sin θ) in (col, row)
  from the stored k = 7 angle.
- **Side patches:**
  - for s = ±1, a P × P square of pixels centred at the pixel nearest p + s·(o + P/2)·e (rounded), so its near edge lies
    about o px from p;
  - P ∈ {3, 5}, o ∈ {3, 5}; pixels outside the image are dropped.
- **Per side:** the majority label (ties to the smaller label) and its purity (the majority's share of the patch).
- **Test for one source:** the two majority labels differ, and both purities are ≥ π, with π ∈ {0.7, 0.9}.
- **Source:**
  - bp = base-plus alone;
  - both = the test holds on base-plus and on small, each with its own labels.
- **Un-relax:** Z = the points passing the test. R_c = 0 within 5 px (the band kernel's reach) of Z, strictly nearer Z
  than the other points (exact distances, ties kept; as rounds 5–7). Elsewhere R_c.

### Readouts (as rounds 5–7)

- **Per setting** (train; all 60, the 42, the 38, α low / mid / high): caught m, lost i, net with CI, AUC and ΔAUC of the
  arm's relaxation, and m false relaxation at c's own i recall. Also a level control (w_c^p matched on lost i) with the
  paired difference.
- **AUC among relaxed pairs (the bar's):** the same test at the pair's at7 (with the k = 7 angle there), as a binary
  score. It is P(score_m > score_i), ties ½, over the i and m pairs c relaxes, with an image-bootstrap CI.
- **Anticipated shadow guard (my reading, registered; no solve):** from c's graded first solve on the 60 train images
  (<Project>/pipeline_study/eval/stage1_rerank60/rows.json, run c_disc_conf.g_none.r_frozen; E = ‖ΔℓR‖, nI = ‖ΔℓI‖):
  - every i pair the arm un-relaxes (lost i) is assumed to leak its whole image step into R: E' = max(E, nI). This is a
    worst case;
  - its fail at τ* 0.30 becomes E' > 0.30 if it was eligible at τ* (se_tex and the profile term are not in the rows).
    Other pairs keep their rows;
  - reported: Δ shadow failure rate (ER_i at τ*, points) and Δ shadow mean E (mean E of i at τ 0.10 eligibility,
    points = 100 × log units), arm − c, with image-bootstrap CIs. Information; there is no bar on it.
- **039:** how many of its 25 failing m (configuration 3, τ* 0.30) each setting un-relaxes.

### Bar

- The best setting by all-60 net passes if its net is > 0, its lower CI bound is > −0.5 points, and its AUC among
  relaxed pairs is > 0.6.
- If it passes, code is written for up to two passing settings, the best two by net (arm ids c_samp_<setting>), and the
  round stops.

## Contour on d, round 9: cue fusion in a small classifier (c_fuse) (owner; registered 2026-12-14, before any labelled computation of this round)

- **In-sample (owner, registered):** the feature set follows this weekend's rounds (4–8) on the same 60 train images.
  The cross-validation below guards the model's fit, not the choice of features.
- **Where:** branch contour-on-d, after 1ab0b0a. Code: illumination_edge/fuse_run.py (log_chromaticity env). Outputs:
  illumination_edge/outputs/contour_on_d/round9/.
- **Splits:** train labels only (60 images); acharya_mrudula_039 (val) as development (one count); the test split is
  never read.
- No GPU. OpenCV + numpy on image data. At most 4 workers. Hard stop 12:30. Nothing adopted.
- **Models:** the project's numpy implementations in edge_pipeline/edge_pipeline/shadow_score.py, unchanged.
  - logistic regression (cues.fit_logistic, L2, C 1; standardised features, NaN at 0 after standardising);
  - gradient-boosted trees (fit_gbt: depth 3, 100 trees, learning rate 0.1, min leaf 20, λ 1, 32 quantile bins; NaN set
    to the training median).
  - scikit-learn is not installed in any project env.

### Units and features

- **Training units:** the annotated i and m pairs that c relaxes (≥ 0.5; 2,141 i, 1,051 m), at x = at7 with the k = 7
  e_angle there.
- **Map units:** the k = 7 edge centres (dense/, manifest-checked) with c's relaxation ≥ 0.5, with their stored angle.
- **Features at a point** (all label-free):
  1. c's relaxation 1 − w_c at the point;
  2. cone alignment: the angle (degrees) between the k = 7 log-gradient vector v and the unit map ISD n,
     atan2(‖v − (v·n)n‖, |v·n|);
  3. soft-step strength: s_soft (w 0.10) from soft_step_conf/maps;
  4. confidence factor: R_c / k(d(x, raw step)), with k the band kernel and exact distances (NaN where k = 0). It is
     1 − c_spread wherever the raw step is within reach;
  5. step magnitude: round 5's flank step |median b[6, 12] − median b[−12, −6]| (NaN when a window has < 3 valid
     samples);
  6. image α (α_map);
  7–10. SAM, round 8's side patches at offset 5, patch 5: different majority label for base-plus and for small (0 / 1),
     and the smaller side purity for each;
  11–12. texture: round 6's D at window 7, offset 3, and its abstain flag;
  13. ceiling contour call: a pixel of setting C's voted mask within 2 px.

### Cross-validation and the arm

- **Folds:** 5 folds by image, from a numpy default_rng(0) permutation of the sorted train stems (12 images each).
- **Out-of-fold P(material)** for every training unit and every map unit of a train image comes from the model fitted on
  the other four folds.
- **Reported:** pooled out-of-fold AUC (m vs i) for each model, with an image-bootstrap CI (predictions fixed).
- **The arm uses the model with the higher pooled out-of-fold AUC** (ties: logistic).
- **Thresholds:** t_q = the (1 − q) quantile of out-of-fold P over the relaxed i pairs, so a share q of relaxed shadow
  pairs score ≥ t_q. q ∈ {2%, 5%, 10%}; ids c_fuse_q02, q05, q10. The realised lost i is reported.
- **Rule:** un-relax map units with P(material) ≥ t_q. R_c = 0 within 5 px, strictly nearer them than the other units
  (exact distances; as rounds 5–8).
- **For val / test** the model is refit on all 60 train images; 039 uses that refit. t_q stays as set above.

### Readouts and bar

- **Per setting:**
  - as round 8: caught m, lost i, net with CI, AUC and ΔAUC, m false relaxation at c's i recall, the level control,
    scopes and α terciles;
  - round 8's worst-case shadow-guard estimate;
  - 039's failing m caught.
- **Bar:** the best setting by all-60 net passes if its net is > 0, its lower CI bound is > −0.5 points, and the arm
  model's pooled out-of-fold AUC is > 0.75.
  - If it passes, the rule and code are written (arm c_fuse_<q>), and the round stops.

### Hand-off: c_fuse_q02, c_fuse_q05, c_fuse_q10 (written after the round 9 results; all three passed)

- **Model files** (committed): edge_pipeline/configs/pipeline_study/weights/c_fuse/.
  - fold0–4.json are the gradient-boosted trees fitted without each fold; all60.json is the refit on the 60 train
    images; folds.json holds the folds, thresholds and feature names;
  - each file's SHA-256 is pinned in the three configurations.
  - The refit is deterministic: rerunning it reproduces the run's model file exactly.
- **Which model each image uses:**
  - a train image uses its fold's model (out of fold, as the screen did). Train-image bundles are therefore never scored
    by a model that saw their own labels;
  - every other image (val, test) uses all60.
- **Rule:** as registered (13 label-free features at c-relaxed k = 7 centres; P(material) ≥ t_q; 5 px exact
  un-relax).
  - Thresholds: q02 0.8259, q05 0.6454, q10 0.4792 (full values in folds.json).
- **Code:** illumination_edge/fuse_run.py (features, node_map; `models` writes the model files) and
  pipeline_weight_contour_d.py (export / register / verify).
- **Extra inputs** (read-only):
  - the SAM 2.1 caches (codebase-prep-8a phase8j/sam_bplus and phase8i/sam);
  - setting C's voted mask (codebase-contour);
  - soft_step_conf maps, the raw step, the Sobel-base caches.
  - The exporter refuses model files whose SHA-256 differs.
- **Verified (local folder):** the exports' pair relaxations equal round 9's rows exactly on the 60 train images (fold
  models) and on 039 (all60).

## Pipeline study, secondary arm c_fuse_q02_step_objmask: the rigid-object add-on on the final candidate (owner; registered 2026-12-15, before any mask, bundle or solve of this arm)

- **Role:** a secondary arm, compared against c_fuse_q02_step only. It is not in the selection rule and cannot change
  the final candidate.
- **The add-on** (parameters from the material-term session's committed code, codebase-report 2b49f74 / 03deec0; file
  SHA-256 prefixes: objmask_masks.py 30493159, objmask_jobs.py 725a9b14, objmask_segments.py 7d933c8c,
  objmask_combo_full_jobs.py d8d72baf, objmask_lam_jobs.py 7735c3a1, objmask_qmap_solve.py 8cfb9035):
  - **Masks:** SAM 3, facebook/sam3 revision 3c879f39826c281e95690f02c7821c4de09afae7, with objmask_masks.py's procedure.
    - One Sam3Model pass per prompt; processor threshold 0.25 and mask_threshold 0.5.
    - Input: the full-resolution image divided by its own 99.5th percentile, clipped, gamma 1/2.2, uint8.
    - Stored per image: masks (K, H, W) bool, scores, labels, boxes.
  - **Prompts (owner):** car, truck, van, trash can, fire hydrant, bench. These are the "rigid" labels. Instances of
    any other label are not used.
  - **Instances:** score ≥ 0.5. Overlapping masks go to the highest score (objmask_jobs.instance_map with t 0.5 and
    boundary shift 0, over the rigid instances only). No manual mask exclusion.
  - **Regions:** the arm's frozen regions (group_ids), split by mask instance (objmask_jobs.split). Each piece (region,
    instance) becomes a new region id. Pieces under 50 px stay with the parent.
  - **Illumination term off on lit-side outline segments, ±6 px:**
    - An outline pixel is the inner 4-neighbour crack of a rigid instance. Shadow-side or lit-side follows
      objmask_segments.classify (the registered lit / shadow rule: the 3–8 px outer band; an illumination-edge node
      within 8 px and darker than its 17 × 17 mean, or the band median below the ring's Otsu threshold; majority
      smoothing within 4 px).
    - Its inputs: valid = not sky and not saturated (the bundle's region masks); step nodes = the bundle's graph nodes
      with src_step (objmask_segments.step_map); mI = mean-channel log I.
    - The band is the pixels whose nearest rigid outline pixel is lit-side and within 6 px.
    - On the band, w = clip(w_geom_term, 0.05, 1). With geometry none that is 1, so the illumination term is off. No
      other array changes.
  - **Material weight inside rigid masks × 0.5:** the material term's per-pixel weight is λ_p = 0.5 on pixels inside a
    rigid instance and 1 elsewhere. The term is Σ_p λ_p ρ_q(log R_p − c_r(p)) over the stored eligible pixels,
    normalised by the stored eligible count N, so pixels outside keep their weight exactly. This is the λ_in 0.5 arm of
    03deec0.
- **Ported to c_fuse_q02_step** (its bundle c_fuse_q02_step.g_none.r_frozen, from which w, w_geom_term, group_ids, the
  region masks and the graph come). mI is the channel mean of the canonical log I through training.common.loss_inputs.
  That is arm-blind and label-free; 2b49f74 summed the stored solve's log R + log L, which equals it up to float32
  rounding.
- **Solver:** c_fuse_q02_step's (pipeline-study harness, Stage 1 first derivative, cap 20k, 40k continuation above G
  0.03747), extended to the per-pixel λ.
  - λ_p enters only through the pinball dual box [−λ_p q, λ_p (1 − q)], and the float64 gap / objective weight the
    pinball sum by λ_p. This is objmask_qmap_solve.py's extension.
  - **Check:** with λ ≡ 1 and the add-on off, the extended path reproduces c_fuse_q02_step's solve bit for bit.
- **Train / val gate (the 79: 60 train + 19 val without taiwei_cui_084):**
  - Images without a rigid instance have identical inputs, so they reuse c_fuse_q02_step's stored solves.
  - ΔS = S(objmask) − S(c_fuse_q02_step), pooled, with the paired image bootstrap (2000, rng 0), plus every registered
    guard against configuration 3 (weights kind, tolerance margin 0.5).
  - **Pass iff all guards pass and the pooled ΔS ≤ 0** (point estimate).
  - **Bias:** the add-on was designed on the 19 val images, so the gate is biased in its favour.
- **Test:** only after the gate passes and the owner's go. Masks on the 20 test images, computed arm-blind, then the
  arm's 20 test solves. One look reports seven arms, with this one marked secondary. Otherwise the look reports the six
  registered arms.

## Pipeline study, GPU side: parity, timing, harness, loss-term variants, Stage 1 (owner, 2026-12-12; registered before any labelled computation of this stage)

**Header for every report and output:** PIPELINE STUDY, GPU SIDE. Nothing is adopted in this stage. Train and val
images only; the test split is refused (CM.assert_allowed). The frozen outputs and caches are not touched; every new
output goes under `<Project>/pipeline_study/runs/` (`<Project>` = the folder that holds `codebase/`). A separate CPU
session builds every input bundle and evaluates; this session solves the per-image optimum and computes no labelled
metric, except the parity grade of item 2, which compares grades and reports only agreement.
Code: `training/training/pd_terms.py` (loss-term variants), `training/tools/pipeline_study.py` (parity, timing,
harness), `training/tests/test_pd_terms.py`, `training/tests/test_pipeline_study.py`.

### 1. Configuration 3 as it runs (a fact about the code, recorded so the variants below are read against it)
- log L = a·n + b·g with g = (1, 1, 1)/√3 (kind an_bg), not log L = a·n alone.
- The smoothness term is the Charbonnier ρ_ε on the 4-neighbour link differences of log L, jointly over the three
  channels, ε 1e-3, link weight w_ℓ = min(w_p, w_q), normalised by Σ w_ℓ; w = clip(1 − 0.95·R_i, 0.05, 1)
  (floor 0.05), geometry_term false. It is not a Charbonnier on ∇a.
- Material term λ_m 1, q 0.95 pinball against per-region levels on the S2 group ids; δ 1e-4, η 1e-6.
- Solver: Condat–Vũ primal–dual, float32 compiled, s 0.25, relative gap ≤ 1e-3 or the frozen cap 20,000.
- Bundles are read with bundle_reader.read_bundle and its env-hash check (expected env_hash = SHA-256 of
  edge_pipeline/env.lock) through phase7m_L.read / common.loss_inputs; the configuration-3 bundle is
  edge_pipeline/outputs/phase7m/bundles/illum_only_regions_v3_soft_b4_g0.5. (matinputs.read is the same reader keyed
  by a rule name; it has no configuration-3 key.)

### 2. Parity
- **Images:** the three train images of Part M's reproduction check, amir_adnan_005, amir_adnan_080, taiwei_cui_071
  (phase7m_M.five()[:3]).
- **Run:** the harness's configuration-3 path (item 4: frozen bundle, geometry none, first-derivative loss), cap
  20,000, into runs/parity/<stem>/.
- **Reference:** the stored configuration-3 optimum training/outputs/phase7m/M/iters_cfg3/cap_20000/<stem>.npz (the
  source of training/outputs/oracle_headroom/rows/snapshot_60.json).
- **Pass rule (Part M's, unchanged):** x bitwise equal, or max |Δ log R| ≤ 1e-3 over every pixel; max |Δ log L| is
  held to the same 1e-3. The solve is known not to be bitwise repeatable on the GPU (determinism_cfg3.json: max
  7.7e-5), so "bit-exact" is expected to fail and the float tolerance is the rule.
- **Grades:** the fresh solves are graded on the three images exactly as oracle_headroom_solve.py grade (τ 0.10
  and 0.30, pairs used in the loss excluded).
  - **Control first:** the stored optimum graded the same way on the three images must reproduce snapshot_60.json's
    rows for them field for field; otherwise the grade comparison is not interpretable and the step stops.
  - **Then:** for every pair, elig, fail and bin at 0.10 and 0.30 must equal snapshot_60.json.
  - Only agreement is reported (counts of differing pairs and the max |Δ| of nL and nR); no rate is computed.
- **Exact parity** means x bitwise equal on all three. Only then does Stage 1 reuse the stored configuration-3
  outputs; otherwise configuration 3 is run as an arm.
- Any failure: stop and report.

### 3. Timing and concurrency
- **Images:** 8 train images, np.random.default_rng(20261212).choice over the sorted train stems, without
  replacement.
- **Solve:** configuration 3 (frozen bundle), cap 20,000.
- **Warm-up:** first one pass at cap 200 over the 8, so that every padded shape is compiled and in the inductor
  cache; it is not timed.
- **Modes:** N ∈ {1, 2, 4, 8} worker processes on the one GPU draining a queue of the 8 images; each image solved
  once per mode.
- **Per-image time:** wall time in its worker from claiming the image to its outputs being written (bundle read,
  setup, compile or cache load, solve, write).
- **Throughput:** 8 / makespan; the makespan runs from launching the workers to the last exit, process start-up
  included.
- **Memory:** peak total GPU memory used (nvidia-smi, sampled every 0.5 s), and each worker's
  torch.cuda.max_memory_reserved.
- **CPU load** (1-minute load average) is recorded at the start and end of each mode: the CPU session may be running.
- **Safe concurrency:** the largest N whose mean over the 8 images of t_N(image) / t_1(image) is ≤ 1.20 and whose
  peak total GPU memory is ≤ 90% of the card's.
- **Budget:** hours = 500 runs (240 screening + 260 confirmation) × the mean per-image time at the safe N / N.
  Over 16 hours is reported; the fallback is then 8 screening images and confirming only the top 2.

### 4. The harness
- **An arm:** (smoothness weight manifest, geometry weight manifest or none, region/group manifest or frozen,
  loss-term variant). It is defined in a JSON arm file, whose SHA-256 is recorded.
- **Readiness:**
  - The harness refuses an arm over an image set unless `<Project>/pipeline_study/ready/<arm>__<imageset>.json`
    exists.
  - Only flagged bundles are read.
  - Configuration 3 needs no flag: its inputs are the frozen bundle.
- **Inputs:**
  - n, the masks and the eligible set come from the region source: the configuration-3 bundle when regions are
    frozen.
  - w comes from the smoothness manifest's entry for the image.
  - The region ids come from the region manifest, or from the configuration-3 bundle's group_ids when frozen.
  - log I comes from the grader's loader.
  - An edge_pipeline bundle is read with bundle_reader and the env-hash check; any other file listed in a manifest
    must match the SHA-256 the manifest records for it.
  - Each input manifest's SHA-256 and each flag's SHA-256 are recorded in every run's metadata.
- **Geometry switch:** with a geometry manifest, the final weight is min(smoothness weight, geometry weight) per
  pixel; without one, the smoothness weight unchanged.
- **Outputs:** runs/<arm>/<stem>/<stem>_optimum.npz (x, c, log R, log L), <stem>_R.tiff, <stem>_L.tiff (as
  e2e_solve), and <stem>_run.json.
  - The metadata pins every input: arm file, manifests and flag SHA-256, bundle content hashes, the w,
    region and eligible arrays' SHA-256.
  - It also pins the code commit with a dirty flag, the environment, the solver settings, the variant and its scale,
    the timings and the status.
- **Resumable:** an image with a completed run.json is skipped. A worker claims an image by an exclusive lock file.
  Locks without a completed run are cleared when the driver starts.
- **Concurrency:** the safe N of item 3.
- Configuration 3's own path (e2e_solve.py, pd_fast.py, pd_param.py) is not modified. With the first-derivative
  variant and no geometry, the harness calls pd_fast.solve exactly as e2e_solve.py does.

### 5. Loss-term variants (implemented and unit-tested; not run in this stage)
- **Reading (mine), flagged:** the task writes the variants on a. Configuration 3's smoothness term acts on log L
  = a·n + b·g jointly over channels (item 1). So every variant acts on log L in the same way: a link or site value
  is the 3-channel vector, and ρ_ε is taken of its norm. Where n is constant and b = 0, this is the derivative of a
  times |n|. The unit tests are stated in that setting.
- **first (current):** configuration 3's term, unchanged.
- **hessian:** at each interior pixel p = (r, c), 1 ≤ r ≤ H−2, 1 ≤ c ≤ W−2:
  - L_xx = L(r, c−1) − 2L(r, c) + L(r, c+1);
  - L_yy = L(r−1, c) − 2L(r, c) + L(r+1, c);
  - L_xy = L(r, c) − L(r, c+1) − L(r+1, c) + L(r+1, c+1) (forward differences);
  - the site value is ‖·‖² = Σ_ch (L_xx² + 2·L_xy² + L_yy²).
- **laplacian:** L_xx + L_yy at each interior pixel (5-point), joint over channels.
- **Site weight:** ω_p = min of w over the stencil's pixels (6 for hessian, 5 for laplacian); the term is
  Σ ω_p ρ_ε(k·D²_p log L) / Σ ω_p. ε is 1e-3, the same ρ_ε as the first-derivative term.
- **mix:** γ·first + β·hessian with (γ, β) = (0.5, 0.5), the hessian part with the same k.
- **Scaling rule:** k > 0 is set per image so that the second-derivative term's value on configuration 3's optimum
  equals the first-derivative term's value there.
  - Both values are taken on the configuration-3 bundle's w, at the stored optimum iters_cfg3/cap_20000/<stem>.npz.
  - k is solved by bisection: the value is increasing in k, from 0 at k = 0.
  - It is computed once per image and reused for every arm.
  - Since ρ_ε(k·v) = k·ρ_{ε/k}(v), the term is the unscaled second-derivative term multiplied by k, with its
    Charbonnier ε in second-difference units scaled by the same ratio (ε/k).
  - **Reading (mine), flagged:** "ε scaled by the same ratio" is read this way: the kink sits at the same place
    once the values are rescaled.
- **Unchanged in every variant:** the material term, δ·Q (on first differences of log L, link weights w_ℓ), η·E,
  the solver settings, the cap and the stop rule.
- **Solver:**
  - Condat–Vũ as pd_param, with one more dual block for the second-derivative term (the same conjugate prox as the
    first-derivative term).
  - ‖K‖² ≤ max(10, [8β² if γ > 0] + 2β² + 64·k²·β²), with β² = max_p ‖B_p‖²; 64 bounds both
    ‖(D_xx, √2·D_xy, D_yy)‖² and ‖Δ‖².
  - The tight gap certificate gains that term's Fenchel–Young part.
- **Unit tests:**
  - on a linear ramp in a, the hessian and laplacian terms are 0;
  - on a = x² − y², the laplacian term is 0 and the hessian term is not;
  - the first-derivative variant reproduces configuration 3 exactly: the harness calls pd_fast.solve with
    e2e_solve's arguments, and the generalised step with (γ, β) = (1, 0) equals pd_param's iterates;
  - each operator's adjoint, and the ‖K‖² bound by power iteration;
  - the scaling bisection hits its target;
  - each variant's gap certificate falls on a small problem.

### 6. Stage 1 (only if item 2 passed and the ready flags of the five weight arms on the screening set exist)
- **Arms:** five smoothness-weight arms on the 12 screening images registered by the CPU session:
  - configuration 3;
  - discrete candidate;
  - discrete + confidence;
  - soft step + confidence;
  - Sobel continuous.
- **Fixed:** geometry none, the first-derivative loss, frozen regions.
- **Configuration 3:** run as an arm unless item 2's parity was exact.
- **Run:** at the safe concurrency.
- **Report:** per arm, completed, failed and time. No labelled metric is read.
- **Waiting:** if the flags are not there after items 1–4, the report says "waiting for bundles".

## Calibration prep: weight-shaping exponent p matching the discrete candidate's train i recall (owner; pair level; registered 2026-12-12, before computing)

- **Where:** branch report-assets (worktree ../codebase-report, cut from sobel-base 1f7c5c2).
  - Script: illumination_edge/report_assets/part_i_calibration.py (metrics env, numpy only).
  - Output: <Project>/pipeline_study/manifests/calibration.json, and the readout tables in <Project>/report_assets/.
- **Scope:** stored per-pair values only. No image, cache, loss, weight file, bundle or optimum is read or changed; no
  test image. **Nothing is adopted;** the p values are prepared for the pipeline study's Stage 5.
- **Arms and their stored per-pair max relaxation r** (the columns the pipeline study's consistency gate names,
  METRICS "Pipeline study, Stage 0" §2):
  - discrete + confidence: confidence_sub disc_capveto_D4_s1.0_coarse_sd3 (confidence-sub 919a1d3);
  - soft step + confidence: soft_step_conf c_w0.1_capveto_D3_sd3 (8c426ab);
  - Sobel continuous: continuous_screen k9_s0.1_cos460_cand_soft3 (sobel-base 78806a2).
  - Reference: the discrete candidate, continuous_screen discrete_cand (78806a2).
- **Shaping:** the arm's illumination weight as its pair run read it is w = 1 − r per pixel. The shaped weight is
  w' = w^p, so the shaped relaxation is r' = 1 − (1 − r)^p.
  - r' is monotone increasing in r for every p > 0. So the per-pair max of r' over the pixels within 1 px of the A–B
    segment equals 1 − (1 − max r)^p, and it can be read from the stored per-pair max r without any map.
  - No clip is applied to w^p. A clip at 0.05 would only cap r' at 0.95, which does not change any count at ρ = 0.5.
  - Sobel continuous: its pair run read w = max(1 − R, 0.05). Its bundle weight 1 − 0.95·R differs by at most 0.05·R
    (Stage 0 §1). p is fitted on the pair-run weight; Stage 5 should note the difference.
- **Target:** the discrete candidate's **train** i recall at ρ = 0.5, read from the stored values (pooled share of train
  i pairs with max relaxation ≥ 0.5, as continuous_screen.py computes it).
  - **Mismatch, recorded before computing:** the run brief quotes this as 96.6 %. The stored train value is 92.79 %
    (continuous_screen results.json, discrete_cand, train, ρ 0.5). 96.6 % is the candidate's val-without-084 i recall at
    ρ 0.5 (96.57 %).
  - The brief's definition ("train i recall") is kept as the **primary** target (92.79 %). The quoted 96.6 % is
    computed as a **secondary** target and reported beside it, so neither is picked silently. Both go in
    calibration.json, labelled.
- **Search, per arm and target:**
  - i recall(p) = share of train i pairs with 1 − (1 − r)^p ≥ 0.5. It is non-decreasing in p.
  - Log grid: 25 points, log-spaced from 0.25 to 4 (ends included).
  - The first grid interval [p_k, p_k+1] with recall(p_k) < target ≤ recall(p_k+1) is bisected on log p until the
    interval is below 1e-9 in log p. p* is its upper end: the smallest p whose train i recall reaches the target.
  - If recall(0.25) ≥ target, p* = 0.25 and that is flagged; if recall(4) < target, p* = 4 and that is flagged.
  - Check: p* equals the analytic value. Pair j qualifies once p ≥ ln 0.5 / ln(1 − r_j); p* is the ⌈target · n_i⌉-th
    smallest of these.
- **Readouts at p*** (ρ = 0.5; image bootstrap, 2000, default_rng(0), stems in the 42 + 38 job order, p held fixed):
  - p* per arm and target;
  - i recall and m false relaxation on train, **val without 084** (the decision scope) and val with 084;
  - the 42 and the 38 as information;
  - the discrete candidate's own values beside them;
  - the arm's unshaped values (p = 1).
- **Decision rule:** none. **Stop and report.**

### Amendment 1 (owner, 2026-12-12; registered before the readouts and the refit below are computed)

- **Target ruling:** the train value is the calibration target; the brief's 96.6 % was an error.
  - **Primary target:** train 92.79 %, under the registered rule (choose on train, confirm on val). Stage 5 uses the
    primary p.
  - The 96.6 % fits stay in calibration.json, labelled secondary and unused.
- **Added readouts per arm, at its primary p** (ρ 0.5; image bootstrap 2000, default_rng(0), stems in the 42 + 38 job
  order; p held fixed):
  - i recall on val without 084 and on val: does the train-fitted p transfer?
  - Δ m false relaxation = arm − discrete candidate, with paired 95 % CIs (the same resampled images for both, ratio of
    per-image sums), on train and val without 084, with val as information.
- **Sobel continuous refit on its bundle weight** (the weight the GPU study uses):
  - **Input:** <Project>/pipeline_study/bundles/e_sobel_cont.g_none.r_frozen/<stem>.npz, key `w`, read-only. Geometry
    is none, so w = T_illum = 1 − 0.95·R. Every file is checked against manifests/e_sobel_cont.g_none.r_frozen__all80.json.
  - **Per pair:** w_min = the minimum of w over the pixels within 1 px of the A–B segment (m_confusion.seg_hits on an
    all-true mask). The pairs and segments come from annotations-v1.1, through material_trace.qd, as in the pair runs.
  - **Shaping:** w' = w^p, so the shaped pair relaxation is 1 − w_min^p.
  - **Fit and readouts:** the same search, target and readouts as above.
  - **Gate:** for every pair whose stored pair-run relaxation r is below 0.95, 1 − w_min = 0.95·r within 1e-6.
  - **Rule:** if |p_bundle − p_pair-run| > 0.01, the bundle fit replaces the pair-run fit as Sobel continuous's primary
    p in calibration.json. The pair-run fit is kept there as information. Both are reported.
- **Environment:** log_chromaticity env (numpy + OpenCV) for the per-pair bundle minima; metrics env (numpy) for the
  readouts.

## Retinex baseline row: classic and colour Retinex rebuilt with saved maps, scored by the pipeline-study evaluation tool (owner; baseline row only, never an arm of the study; registered 2026-12-12, before computing)

- **Where:** branch report-assets. Script illumination_edge/report_assets/retinex_rebuild.py.
  - Maps go to <Project>/report_assets/retinex/runs/<row>/<stem>/<stem>_optimum.npz, with log_R and log_L as float32;
    log_L = ℓI − log_R, within the grader's log_L_tol of 1e-5.
  - Evaluation goes to <Project>/report_assets/retinex/eval/.
- **Scope:** a baseline row only. It never enters the study: no bundle, no weight, nothing to the GPU. The 80 train + val
  images only; no test image.
- **Code:** the Phase 7 Part D code (registration 25130fe, results 450678f), unchanged except for two things.
  - **Classic:** metrics/core/retinex.classic_retinex, mode channel_norm.
  - **Colour:** training/training/retinex.colour_retinex (MIT form).
  - **Change 1, maps saved:** the full reflectance and illumination maps are written.
  - **Change 2, OpenCV + numpy only on image data:** the Poisson solve's scipy.fft.dctn / idctn (orthonormal DCT-II
    and its inverse) is replaced by a numpy-only FFT implementation of the same transforms. cv2.dct cannot be used:
    it refuses odd sizes, and the images are 1023 px wide.
    - It is checked against scipy on synthetic random arrays only (sizes 768 × 1023, 7 × 5, 1 × 9): max |Δ| ≤ 1e-10.
      No scipy call touches image data.
- **Input ℓI:** the grader's own log I (metrics Grader with keep_log_I, per split, as tools/grade_refs.py used it).
  Phase 7 graded the same input.
- **Grids** (multiples of the Phase 7 values):
  - classic threshold {0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16} (× 0.5 … 32 of 0.005);
  - colour T_Y {0.025, 0.05, 0.1, 0.2} × T_ρ {0.0025, 0.005, 0.01, 0.02} (× 0.5, 1, 2, 4 of 0.05 and of 0.005).
  - The Phase 7 settings (classic 0.005; colour T_Y 0.05 / T_ρ 0.005) are grid points.
  - That is 23 rows: retinex_classic_t<thr>, retinex_colour_y<T_Y>_r<T_ρ>.
- **Scoring:** training/tools/pipeline_eval.py from ../codebase-pipeline, read-only, run by its training/grade.sh (the
  metrics env).
  - Command: `--stage-kind weights --no-panels --ref a_cfg3.g_none.r_frozen --runs-root <Project>/report_assets/retinex/runs
    --out <Project>/report_assets/retinex/eval/<name>`.
  - In that root, a_cfg3.g_none.r_frozen/<stem> links to the canonical configuration-3 optimum,
    codebase/training/outputs/phase7m/M/e2e_cfg3/<stem>/ (20,000 cap). The tool checks its content hash against the
    a_cfg3.g_none.r_frozen manifest.
  - The tool is not modified. **If it cannot score these maps, stop and report.**
  - The screen12 configuration-3 row is compared with Stage 1's stored table, as a parity note.
- **Selection:** each family separately, by the lowest train S (100 × Split at τ* 0.30; the tool's train scope over
  the 60 train images of the all80 run).
  - Ties go to the larger threshold; for colour, the larger T_Y, then the larger T_ρ (Phase 7's rule).
  - Val without 084 and val are reported, not used.
- **Readouts** (the tool's own), for the two selected rows and the two Phase 7 rows:
  - on all80 and screen12: split (S), leak (ER_s_random at τ*) and long-range (ER_d_R at τ*);
  - per scope: train, val without 084, val, the 42, the 38, glossy, non-glossy;
  - paired 95 % image-bootstrap CIs against configuration 3;
  - Split at τ 0.10 beside the old Phase 7 grades (training/outputs/phase7/refs.json) to connect them. The pair
    population differs: the tool excludes used_in_loss pairs and uses the widened rule. So the old and new numbers are
    shown side by side, not equated.
- **Detector variant (pair level only; colour Retinex at its selected T_Y, T_ρ):**
  - **Edge map:** its 4-neighbour link map. A link goes to R iff |ΔℓY| > T_Y or ‖Δρ‖₂ > T_ρ, else to L.
  - **Per pair:** the edge link is the link with the largest |ΔℓY| whose two pixels both lie within 1 px of the A–B
    segment (seg_hits). ℓY and ρ come from the grader's ℓI, as in the decomposition.
  - **Binary readout:** the pair is relaxed iff its edge link goes to L. Report i recall and m false relaxation.
  - **Continuous score for AUC and the matched point:** s = −max(|ΔℓY| / T_Y, ‖Δρ‖₂ / T_ρ) at the edge link. The link
    goes to L iff s ≥ −1.
    - The i-vs-m AUC (ties ½) with an image-bootstrap CI.
    - The paired AUC difference against the discrete candidate (continuous_screen discrete_cand).
  - **Matched readout:** the threshold on s is set on train so that train i recall equals the discrete candidate's train
    i recall (92.79 %), as the (1 − r0) linear quantile (continuous_screen.matched_fr). It is applied unchanged to val
    without 084 and val.
    - m false relaxation at that threshold, and Δ against the candidate's at ρ 0.5, with paired CIs on train, val without
      084 and val.
  - **"Beats the discrete candidate"** = the AUC difference on val without 084 is > 0 with its CI excluding 0, and the
    matched Δ m false relaxation on val without 084 is < 0 with its CI excluding 0. Both are reported.
  - Nothing goes to the GPU study.
- **Bootstrap:** 2000, default_rng(0), stems in the 42 + 38 job order.
- **Decision rule:** none beyond the selection. **Stop and report.**

### Amendment 1 (owner, 2026-12-12; registered before the rows below are computed)

- **"The two cheats"** (owner): the two trivial decompositions, scored by the same tool on the same images and shown
  beside configuration 3 and the Retinex rows:
  - **all-R:** log_R = ℓI and log_L = 0. Phase 7's "trivial" row; metrics baseline all_R.
  - **all-L:** log_R = 0 and log_L = ℓI. Metrics baseline all_L.
  - ℓI is the grader's own, as for the Retinex rows. Run names: trivial_all_R, trivial_all_L.
- **Configuration-3 reference** (correction of the registration's source, made before any grade was read):
  - The registered folders, codebase/training/outputs/phase7m/M/e2e_cfg3, hold 40,000-cap solves.
  - No 20,000-cap solve on all 80 carries the pipeline-study a_cfg3 bundle hash: the study's bundles add a meta block,
    which changes the hash.
  - The reference is therefore Part M's 20,000-cap batch solve, phase7m/M/batch_cfg3/<stem>/<stem>_optimum.npz, linked
    as npz only, so the tool skips the bundle-hash check.
  - It matches Stage 1's a_cfg3.g_none.r_frozen runs within Part M's parity tolerance: max |Δ log R| ≤ 8e-4 < 1e-3 on
    the 15 images where both exist.

## Evaluator rule: three clauses not stated above (documentation of existing behaviour; owner, 2026-12-13; no code or number changes)

- **Scope:** this adds to "How the grader measures a pair, and what τ means" (the Phase 7 section above). It documents
  what the evaluator already does. The evaluator (metrics/, untracked in this repository, the copy every pipeline-study
  grade used through codebase-pipeline/metrics) is not changed. SHA-256 of the quoted files: core/pair_metrics.py
  `4c113577b2e2a8b5`, core/patches.py `2dcba5dc8572c397`, core/profiles.py `cc485946fe86a2b4`, config.yaml
  `120ab67000b8d3e1` (full hashes in DECISIONS.md).
- **1. Eligibility guards.** A pair counts at τ only if it has no exclusion at τ (training/tools/pipeline_eval.py:167
  `el = not j["exclusions"]`; pairs used in a loss are dropped first, :162). The exclusions (core/pair_metrics.py
  judge):
  - **low_snr:** :162 `low_snr = not (rec["se_noise"] <= tau / T["snr_divisor"])`, snr_divisor 3 (config.yaml:51).
    se_noise is the sensor-noise standard error of the two log-I patch medians: per patch and channel
    1.2533 · √(mean_i (g·I_i + r²) / I_i² / n), I in DN floored at 1 (patches.py:67–73); combined as the RMS over
    channels of √(se_A² + se_B²) (patches.py:79–81; pair_metrics.py:97). A missing value counts as low_snr (`not (NaN
    <= x)` is True): no noise model, or an empty patch.
  - **invalid:** :131 `invalid=not (sIA["ok"] and sIB["ok"])`, with a patch ok when its valid share is at least
    min_valid_frac 0.70 (patches.py:66; config.yaml:43). Valid = the evaluator's validity mask (saturation and the
    other masks of config validity).
  - **unsure:** :195 `if rec["confidence"] == "unsure"`.
  - **low_contrast:** :167 `low_contrast=bool(k in ("i", "m") and rec["nI"] <= tau)`, for shadow and material pairs only:
    ‖Δ log I‖ (the RMS channel norm of the log-I patch-median difference) ≤ τ.
  - **Types not in the headline:** :199–201, b pairs (b_pair), targeted s pairs (targeted_s), same-light d pairs
    (d_same_illumination) and other d label combinations (d_labels_unscored). The headline types are shadow, material,
    random s and same-material d (:33 `HEADLINE`).
  - The guards move with τ (low_snr and low_contrast are judged at each τ). On the 20 val images at τ 0.30 (Stage 6
    solves): low_contrast 100 pairs; b 147, d other labels 8, d same light 7; no low_snr, invalid or unsure pair. The
    same in all three Stage 6 arms (the guards depend on the image only).
- **2. Non-finite values.** The comparisons are `_le(x, tol) = bool(np.isfinite(x) and x <= tol)` (:155–156), so a NaN
  E or H fails its test. A NaN H arises when no profile sample is finite (profiles.py:148 `float(np.nanmax(dist)) if
  np.isfinite(dist).any() else float("nan")`); a NaN patch median when a patch has no valid pixel (patches.py:48),
  which also makes the pair invalid. The widened tolerances fall back to τ when their reference is not finite: :175
  `tolE_w = max(tau, cfg["texture"]["k_tex"] * st) if np.isfinite(st) else tau` and :178 `tolH_w = max(tau, ref) if
  np.isfinite(ref) else tau` (then + tie_slack, :180). On the 20 val images at τ 0.30 no eligible pair has a
  non-finite E, H, se_tex or H_I in any of the three arms.
- **3. No profile test for distant pairs.** :32 `PROFILE_KINDS = {"i": "H_R", "s_random": "H_R", "s_targeted": "H_R",
  "m": "H_L"}`; :119–120 H is NaN for other kinds and H_kind None; :181 `has_H = rec["H_kind"] is not None`; :183 `ok =
  _le(rec["E"], tE) and (not has_H or _le(rec["H"], tH))`. So a same-material distant pair (d_R, long-range) passes on
  E = ‖Δ log R‖ ≤ max(τ, 2.5 · se_tex) alone, and a same-light distant pair (d_L, not scored) on E = ‖Δ log L‖ ≤ τ
  alone. The evaluator's design notes call d "endpoint-only" (metrics/core/pair_metrics.py docstring; metrics/DESIGN.md).

## Diagnostics (not part of S)

Diagnostics here sit beside the registered metric. No pass rule, S, ranking, stage decision or adoption uses them, and
they change no registered number. The evaluator, its config and every cache, bundle and solve stay unchanged.

### Texture share β of log L (owner, 2026-12-13; registered before computing; val only)

- **Question:** how much of the image's fine texture an arm puts into L instead of R. β = 0 means all fine texture is
  in R; β = 1 means all of it is in L.
- **Maps** (float64, full resolution, per channel):
  - ℓI = the evaluator's log image, log(max(I, 1)) on the canonical image (metrics/config.yaml loader.log_i =
    illumination_edge/common.py:log_rgb). The image path is the one in the solve's `<stem>_optimum.json` inputs.image.
  - ℓL = log_L from the arm's solve (`<stem>_optimum.npz`). The arms and solves are those of the Stage 6 val page
    (report_assets/val_page.py): configuration 3 (its stored 20k val solves, phase7m/M/batch_cfg3), d (final.d_long)
    and c (info.c_long). For d and c this is the 20k solve, or the 40k continuation where Stage 6 scored that.
- **High pass:** HP(x) = x − G_σ ∗ x per channel. G_σ is a Gaussian with standard deviation σ px
  (scipy.ndimage.gaussian_filter, mode "reflect", truncate 4.0) applied to the whole map. Masked pixels go into the
  blur and are left out of the sums below.
- **Mask M.** It depends on the image only and is the same for all three arms. A pixel is in M when all three hold:
  - **Edge distance > k px** from an edge set E. The distance is Euclidean (scipy.ndimage.distance_transform_edt,
    exact) to the nearest pixel of E. Two variants of E, both image-only and arm-independent:
    - **Primary, "coarse" (E_c).** Blur ℓI per channel with G_sc (scipy.ndimage.gaussian_filter, mode "reflect",
      truncate 4.0), take np.gradient along rows and columns, the per-channel magnitude √(g_y² + g_x²), then the RMS
      over the three channels: q = √(mean_c |∇(G_sc ∗ ℓI_c)|²). E_c = pixels with q ≥ the image's t-th percentile of
      q (np.percentile, linear, over the evaluator-valid pixels). Grid sc ∈ {4, 8} px, t ∈ {90, 95}.
      Rationale: fine texture does not register at these scales, so textured areas stay in M.
    - **Secondary, "raw step."** E = the step detector's raw illumination mask: training/outputs/phase7m/M/e2e_cfg3/
      <stem>/det/step_raw/<stem>.npz, key "illum" (before material subtraction; arm-independent). Kept for
      comparison only.
  - **Valid pixel.** The pixel is valid by the evaluator's validity mask (metrics/core/io.py validity_mask;
    config.yaml validity): no channel ≤ eps_dn 0 and no channel ≥ sat_dn 65000. This removes saturated pixels.
  - **Valid fraction ≥ 0.70.** The valid share of the default patch centred on the pixel (square 9 × 9, r =
    patch.default_r 4) is at least patch.min_valid_frac 0.70. Out-of-image pixels count as invalid, as in
    core/patches.py.
- **β**, per image, arm and setting:
  - β = Σ_{p∈M} Σ_c HP(ℓL)_{p,c} · HP(ℓI)_{p,c} / Σ_{p∈M} Σ_c HP(ℓI)_{p,c}².
  - This is the least-squares slope of HP(ℓL) on HP(ℓI) over M, pooled over the channels.
  - If log R + log L = ℓI exactly, 1 − β is the same slope for log R. The run reports each arm's largest
    |log R + log L − ℓI| over M.
- **Grid:** σ ∈ {1, 2, 4} px × k ∈ {5, 10, 20} px × mask {coarse sc4 t90, coarse sc4 t95, coarse sc8 t90, coarse
  sc8 t95, raw step} (45 settings).
- **Primary readout for the summary:** coarse sc4 t90, σ 2 px, k 10 px. All other settings are given in the tables.
  This choice is fixed here, before computing.
- **Mask readouts:**
  - The share of valid pixels in M (|M| / number of evaluator-valid pixels), per image and per mask setting (mask
    variant × k).
  - Pictures of M at k = 5 for the coarse sc4 t90 and raw-step variants on adke_neel_083, baskar_akilan_004 and
    amir_adnan_023. On amir_adnan_023 the report says whether the handrail shadow falls inside M.
- **Scopes and pooling.**
  - Scopes: val (20 images), val without taiwei_cui_084 (19), and within val the 42 (10, including 084; also shown
    without 084, 9) and the 38 (10). The scope lists come from pipeline_study/eval/stage6/results.json.
  - Pooled mean: the unweighted mean of the per-image β over the scope.
  - Paired differences: d − configuration 3, c − configuration 3 and d − c, each the mean over images of the
    per-image difference.
  - 95 % CI: percentile bootstrap over images, resampling images with replacement within the scope, 10,000
    resamples. numpy default_rng(20261213) draws the index sets once per scope; every arm, contrast and setting in
    that scope uses the same sets.
- **Sanity checks:**
  - The trivial decompositions ℓL = 0 and ℓL = ℓI must give β = 0 and β = 1 (|error| ≤ 1e-12), on every val image at
    every setting.
  - On adke_neel_083 and baskar_akilan_004, where by eye d < c < configuration 3, the per-setting values are reported
    and compared with that order. The comparison is information only.
- **Scope of use:** val images only; no test-split image or result is read.

### SAM 3 outline follow-up: weight attribution, dark_grey_car anchor diagnosis, highlight-trimmed anchor (owner, 2026-12-15; registered before computing; val only)

- **Instances:** amir_adnan_037 blue_car and silver_car; gade_surabhi_008 dark_bin and dark_grey_car.
  - Each is the object's best-matching SAM 3 instance at score ≥ 0.5 (largest IoU with the A4 polygon;
    report_assets/objmask_check.py, OUT/objmask/check/sam3/check.json).
  - The instance mask is that instance's own SAM 3 mask.
- **Base arm, "split alone":** score threshold 0.5, boundary shift 0 (OUT/objmask/work/t0.5_s+0).
  - Each stored configuration 3 region (groups = regions, r_frozen) is split by the SAM 3 instance label map.
    Instances: score ≥ 0.5, highest score wins each pixel, pieces under 50 px stay with their parent
    (report_assets/objmask_jobs.py).
  - w, the eligible mask, q 0.95 and the 20,000 cap are as stored.
- **Outline and sides** (report_assets/objmask_segments.py):
  - **Outline:** the mask's inner 4-neighbour crack.
  - **Signed distance:** Euclidean, + outside and − inside. Each pixel belongs to its nearest outline pixel.
  - **Shadow-side outline pixel:** the band 3–8 px outside that is nearest to it (valid pixels: not sky, not
    saturated) either:
    - lies, by majority, on the dark side of a detected illumination edge: within 8 px of a src_step node and darker
      (mean-channel log I, 3 × 3 box-smoothed) than the 17 × 17 box mean of mean-channel log I around the nearest such
      node; or
    - has a median mean-channel log I below the Otsu threshold of mean-channel log I over the whole 3–8 px band.
  - **Lit-side:** otherwise.
  - Outline pixels with no band pixel take the nearest classified outline pixel's side. Sides are smoothed by a majority
    over the outline pixels within 4 px.
  - log I = log R + log L of the stored solve.
- **Step 1, weight attribution** (no solve):
  - **Pixel set:** pixels with w < 1 within 10 px of the outline (|signed distance| ≤ 10), per instance and side.
  - **Weight in configuration 3** (edge_pipeline/policy.py evaluate, geometry_term false):
    - w = clip(min(T_i, T_g), 0.05, 1), with T_g ≡ 1.
    - T_i = 1 − 0.95 R_i.
    - R_i = k(d), where d is the Euclidean distance to the relaxed node set. The relaxed node set is the step nodes
      with p_illum ≥ 0.5 that have no p_mat ≥ 0.5 node within r_sub = 2 px.
    - k(d) = 1 for d ≤ 2, exp(−(d − 2)² / 2) for 2 < d ≤ 5, and 0 beyond.
  - **Sources, per pixel:**
    - Illumination-edge detector: T_i < 1.
    - Each geometric channel (geom_v1_1 depth, fold, Laplacian): contributes only through T_g. T_g is checked to be ≡ 1
      (stored w_geom_term); a non-zero contribution would be reported per channel from the geom_v1_1 channel weights.
    - Remap floor: w = 0.05. These are the pixels with d ≤ 2, the kernel's flat core; the clip at w_min never binds
      outside it.
  - **Reconstruction check:** R_i recomputed from the bundle graph reproduces the stored w_illum_term within 1e-6.
  - **Footprint:** each pixel's setting node is its nearest relaxed node.
    - The node is **on the outline** when it lies within 2 px (r0) of the outline, else it is a **separate parallel
      edge**.
    - Also by step contour (graph step_contour_id): the share of each contour's relaxed nodes within 2 px of the outline.
  - **Readout:** counts and shares of the pixel set by floor (d ≤ 2) / ramp (2 < d ≤ 5), crossed with on-outline /
    parallel.
- **Step 1b, dark_grey_car anchor diagnosis** (stored and split-alone solves; blue_car as the control):
  - **Regions inside the instance:** the regions of the stored map and of the split map with ≥ 50 eligible pixels inside
    the instance mask.
  - **Anchor exceedance:**
    - The anchor c_r is the solve's c (mean over channels; per channel in the tables).
    - Exceedance pixels: the region's eligible pixels with mean-channel log R ≥ mean-channel c_r. Share = their count
      over the region's eligible pixels.
    - A picture marks them on the input crop with the region boundaries and ids. What they are (window, chrome, paint
      highlight, body, other) is read by eye and reported as such.
  - **Composition:** by eye from the region overlay, which region ids cover windows, tyres and body paint, and whether
    any region holds two of them.
  - **Iteration log:**
    - Re-runs of the stored configuration 3 and split-alone solves of gade_surabhi_008 and amir_adnan_037: 4 runs, with
      e2e_solve.solve_stem's inputs and pd_fast.solve.
    - The snapshot list is set to every 500 iterations in the driver process only; no training code changes.
    - At each snapshot: log L = x0 n + x1 g, log R = ℓI − log L. Per region inside the instance, mean log R per channel
      over its eligible pixels, plus c_r.
    - **Drift rule:** a region is drifting if |mean log R(20,000) − mean log R(16,000)| > 0.02 in any channel (above
      0.005 per 1,000 iterations); otherwise it has flattened.
    - **Parity:** the 20,000 snapshot equals the stored solve within 1e-3 in log R.
  - **Material-loss normalisation:** documented from training/pd_param.py, ParamProblem.objective (pinball summed over
    all eligible pixels of the image, divided by their count N).
- **Step 3, highlight-trimmed anchor** (solves on top of the split, no w change):
  - **Which regions:** each split region that lies inside a SAM 3 instance, i.e. the new region ids the split created.
    Regions outside the instances are unchanged.
  - **Trim:** the top k % of the region's eligible pixels by input luminance (Rec. 709 luma of the linear input; ⌊k ·
    N_r / 100⌋ pixels, ties by flat index) leave the eligible set.
    - Excluded pixels carry no material term. The anchor is the 0.95-quantile of the remaining pixels.
    - λ = N_new / N_stored, so every remaining pixel keeps its stored pinball weight.
  - **Grid:** k ∈ {2, 5, 10, 20}; k = 0 is the split-alone solve itself.
  - **Images:** gade_surabhi_008 and amir_adnan_037, 8 solves.
- **Readouts per arm, instance and side:**
  - **Profiles:** mean mean-channel log L per signed-distance bin, −12 … +12 px, extended to −40 px.
  - **Outline step:** mean over bins +3 … +5 minus mean over −5 … −3.
  - **Band ridge:** max over bins −3 … +3 minus the mean of the flanks (bins −8 … −6 and +6 … +8 pooled).
  - **Interior − exterior level:** mean over −12 … −8 minus mean over +8 … +12.
  - **The 4-column figure:** input, R, L, w, with report_assets/objmask_figs.py's display rule.
  - **Pair metric:** the annotated val pairs (review CSVs) on the two images whose A and B patch centres lie on opposite
    sides of an instance mask, graded per arm with the registered evaluator (τ 0.30).
- **Scope of use:** information only. No pass rule, S, ranking or adoption uses these numbers. Val images only; no
  test-split image or result is read.

### Scaled material weight inside rigid-object masks, λ_in (owner, 2026-12-15; registered before solving; val only)

- **Base:** combo arm a without its material cut (report_assets/objmask_combo_full_jobs.py; objmask_combo_jobs.py on
  008 and 037).
  - Regions: the t 0.5, shift 0 split.
  - w: the lit-side ±6 px variant.
  - Eligible mask: as stored (no pixel removed).
  - q 0.95 everywhere; the 20,000 cap.
- **Rigid-object mask:** the pixels of rigid SAM 3 instances (car, truck, van, trash can, fire hydrant, bench) in the
  t 0.5, shift 0 instance label map. This is arm a's mask set; SAM 3 instance 2 on acharya_mrudula_094 stays excluded.
- **Arm λ_in:** the material term's per-pixel weight is λ_p = λ_in on eligible pixels inside the mask and λ_p = 1
  outside, for λ_in ∈ {0.1, 0.25, 0.5}.
  - The material term becomes Σ_p λ_p ρ_0.95(log R_p − c_r(p)). It stays normalised by the stored eligible count N, so
    pixels outside keep their stored weight exactly.
  - λ_in = 0 is arm a, mathematically: there arm a removed the pixels and rescaled λ by N_new / N.
  - λ_in = 1 is the lit-side ±6 px variant.
- **Solver:** report_assets/objmask_qmap_solve.py, extended to a per-pixel λ.
  - λ and q enter the Condat–Vũ iteration only through the pinball dual box [−λ_p q, λ_p (1 − q)], which takes
    per-pixel bounds.
  - In the float64 problem (gap certificate, objective) the pinball sum is weighted by λ_p and the dual repair uses
    the per-pixel box. The training code is not modified.
  - **Parity check:** λ_in = 1 on gade_surabhi_008 must reproduce the lit-side ±6 px solve (max |Δ log R| ≤ 1e-3, P/N
    equal to 6 decimals).
- **Images:** the 7 of the 19 decision-scope images with rigid instances at t 0.5. The other 12 reuse the split-alone
  solve (094, 017, 074) or the stored solve, as for arm a. That is 21 solves plus 1 parity solve.
- **Readouts per λ_in:**
  - Eligible passes of shadow (i), material (m) and distant (d_R) pairs at τ 0.30, pooled over the 19 and per image,
    beside the stored, split-alone and arm-a values.
  - **Shadow pairs lost with both ends inside a mask:** shadow pairs that pass in the split alone and fail in the arm,
    with both patch centres inside the rigid-object mask.
  - The A4 L share for the four objects (amir_adnan_037 blue and silver cars; gade_surabhi_008 dark grey car and bin;
    mt_a4.py).
  - The final relative gap per solve.
- **Scope of use:** information only. Val images only; no test-split image or result is read.

## Reflection / gloss sizing: how much of configuration 3's error sits on glossy images and metal / glass pairs (owner; ANALYSIS ONLY; registered 2026-12-12, before any computation of this run)

- **Where:** branch reflection-sizing, worktree ../codebase-reflection, off pipeline-study d1c024c. CPU, at most 4
  threads. Read-only inputs: ../codebase-pipeline (the evaluation tool, training/tools/pipeline_eval.py, imported
  unchanged), the training checkout (configuration 3's outputs), <Project>/pipeline_study/ (Stage 1 rows). Nothing is
  written to pipeline_study/.
- **Scope of the run:** no change to the method, the evaluation tool, the loss or the edge detector. No mask is built,
  no optimisation runs. Train and val only; no test image or result is read. **No masked score is computed.** Any
  masked score in a later run is reported beside the unmasked one, never instead of it, and changes no rule of the
  pipeline study.
- **Code and outputs:** training/tools/reflection_sizing.py (grader env, training/grade.sh); training/outputs/
  reflection_sizing/ in this worktree (git-ignored; SHA-256 in DECISIONS.md).

### 1. Inputs

- **Configuration 3's optimum:** training/outputs/phase7m/M/e2e_cfg3/<stem>/<stem>_optimum.npz (log R, log L; cap
  40,000), read by pipeline_eval.load_run. The run is named a_cfg3.g_none.r_frozen so the tool checks each solve's
  content hash against manifests/a_cfg3.g_none.r_frozen__all80.json.
- **Grading:** pipeline_eval.grade on all80 (Grader(split, images=...), τ 0.10 and τ* 0.30, widened rule, pairs not
  used_in_loss). Its rows (pair id, kind, eligible and fail per τ) are the only per-pair scores used.
- **Kinds and errors, as the tool:** split error = 100 × (ER_i + ER_m) / 2; leak error = 100 × ER_s_random;
  long-range error = 100 × ER_d_R; ER_k = failing ÷ eligible pairs of kind k, pooled over the scope's images.
- **Glossy images:** split100 glossy_pool (17 in train + val: 13 train, 4 val; all in the 42).
- **Metal / glass pairs:** the Phase 7 cache training/outputs/phase7/m_classes_metal.json (SHA-256 `07b5cea6…`) =
  the glossy strata bare_metal ∪ glass_side (glossy_dev, glossy_confirm) ∪ the precision review's metal_glass = yes,
  keyed (image, pair id). Its coverage is uneven: only the glossy pools and the precision review's dev images were
  reviewed; the 38 never were.
- **Edge verdict per pair** (i and m pairs): from configuration 3's stored pair relaxation, the a_cfg3 column of
  ../codebase-pipeline/edge_pipeline/outputs/pipeline_study/weights/export_pairs.json (SHA-256 `52c3bd0b…`; the
  pipeline study's consistency-gate readout: max of 1 − T_illum(R) over the pixels within 1 px of the A–B segment,
  m_confusion.seg_hits). **Relaxed iff ≥ 0.5** (w ≤ 0.5 somewhere on the segment).
  - i: relaxed → handled correctly; not relaxed → missed illumination boundary.
  - m: relaxed → wrongly relaxed; not relaxed → handled correctly.
  - s, d and b pairs have no verdict.

### 2. Pair subsets (per scope)

all pairs; pairs on non-glossy images; pairs on glossy images; metal / glass pairs on glossy images; other pairs on
glossy images; metal / glass pairs on any image.

### 3. Readouts per subset (τ* 0.30 and τ 0.10)

- **Errors:** split, leak and long-range errors and ER_i, ER_m (points), with the tool's pass rule. n/a where the
  subset has no eligible pair of a needed kind (split needs i and m).
- **Pair weights (the tool's):** every eligible pair counts once within its kind. Across kinds, a failing i or m pair's
  **failing weight** is its share of the scope's split error: 100 / (2 · n_k), n_k = eligible pairs of kind k in the
  whole scope. Failing s_random and d_R pairs weigh 100 / n_k in their own error and are reported separately.
- **Share of failures,** per kind: failing pairs of the kind in the subset ÷ failing pairs of the kind in the scope.
- **Ceiling:** the scope's split error with every failing i and m pair of the subset counted as a pass, denominators
  unchanged. **Gain** = split − ceiling (= the subset's failing weight).
- **Mechanism:** the failing weight of i and m pairs on glossy images by edge verdict (§1), in points and counts, per
  kind; also split into metal / glass and other pairs.
- **Per-image table** (the 17 glossy images; pooled train + val scope): n eligible i / m, failing i / m, failing weight
  (pooled scope, τ*) and its split by verdict; sorted by failing weight.

### 4. Scopes

- **Headline: val**, for all 80, the 42 and the 38, each with and without taiwei_cui_084 (084 is in the 42, so the 38's
  two are identical). Train + val pooled: descriptive only, and flagged where Part 0 finds a configuration-3 choice
  selected on train.

### 5. Uncertainty

- 95% percentile bootstrap over images (pairs move with their image), **10,000 resamples, numpy default_rng(0)**. One
  index matrix per scope, shared by every cell of that scope; ratios of per-image sums in each resample.
- Glossy − non-glossy differences are taken within each resample. A resample in which a quantity is undefined (no
  eligible pair of a needed kind) is dropped for that quantity, and the number dropped is reported when it is > 0.
- Every cell reports n images and n eligible pairs per kind; cells with fewer than 5 images are marked.

### 6. Reflection-layer bar (future-work recommendation only; changes nothing)

- Recommend a reflection layer if both hold in **val without taiwei_cui_084** (all 80; the pipeline study's decision
  scope), at τ*:
  - the ceiling gain of the pairs on glossy images is ≥ 3 points of split error, and
  - more than half of the glossy failing weight (i + m) sits on pairs whose edge verdict is "handled correctly".
- Val with 084 and the 42's val are reported beside it.

### 7. Stage 1 arms by subset (train only)

- The tool's Stage 1 rows (<Project>/pipeline_study/eval/stage1/rows.json; screen12, cap 20,000; reference
  a_cfg3.g_none.r_frozen, the GPU session's solve).
- ΔS = S(arm) − S(configuration 3) for arms d_soft_conf and e_sobel_cont, on the pairs of glossy and of non-glossy
  images, for the 42 and the 38 (the 38 has no glossy image: n/a). Paired bootstrap as §5 over the cell's images.
- Re-run on the 60 train images with the same code when the evaluation session's re-rank rows land.
- Question answered: does the 42's flat Stage 1 result come from its glossy images?

### 8. DMS46 agreement (no score under this flag)

- **Class set {Glass, Mirror, Metal}** by DMS46's own names (taxonomy.json). Model label k is taxonomy index dms46[k]
  of the authors' inference.py, so Glass = 18, Metal = 22, Mirror = 23.
- Class maps: ../codebase-prep-8a/edge_pipeline/outputs/phase8j/ext/dms46/<stem>.npz (label, full resolution, nearest
  upsampled; input the Phase 8i 8-bit tone-mapped PNG), read-only.
- **Patch class** = the majority label over the grader's patch pixels (square (2r + 1)², in bounds; ties to the lower
  label). A pair is **DMS-flagged** if either patch's class is in the set.
- Pairs: the tool's pairs (every kind, used_in_loss excluded), train + val; train and val also reported apart.
- Reported: on glossy images, the share of metal / glass-labelled pairs that are DMS-flagged and the share of other pairs
  that are; the same two shares on the 38 (n/a where a group has no pair).

### 9. Labelling kit: "reflection visible in either patch" (protocol; build only, nothing labelled here)

- **Pairs:** every pair of the tool's (every kind, used_in_loss excluded) on the 17 glossy images.
- **Label:** yes / no / unsure. **Yes** = any part of either patch shows a reflected image, or a specular highlight a
  matte surface would not show. **Unsure** pairs are reported both ways (as yes and as no) in any later use.
- **Kit:** one PNG per pair: the whole image with both patches outlined, plus an enlarged crop around each patch. Display
  = the Phase 8i tone-mapped PNG. No pass / fail, pair type, verdict or metal / glass mark is shown. Order shuffled with
  numpy default_rng(20261212); a CSV lists file, image, pair id and an empty label column.

### Addendum: follow-ups 1–4 (owner, 2026-12-12; ANALYSIS ONLY; registered before computing them)

Same inputs, rules, pair weights, bootstrap (10,000, default_rng(0), over images) and "fewer than 5 images" mark as
above. Code: training/tools/reflection_followups.py; outputs: training/outputs/reflection_sizing/followups/.

- **1. Within the 42:** glossy (17) vs non-glossy (25) images. Split, leak and long-range errors (and ER_i, ER_m),
  glossy − non-glossy with CIs, and the mechanism table for both groups. Failing weight uses the 42's denominators.
  Scopes: the 42's val with and without 084; the 42's train + val pooled (descriptive).
  - **Gloss review of the 38 (audit, label-free):** the 38 were drawn excluding the 40-image glossy pool. A
    contact-sheet review flagged 11 of the 54 draw54 images `reflective_advisory` (metrics/DESIGN.md); 9 of them are in
    the 38 (6 train, 3 val). No pair-level metal / glass review was done on the 38.
  - Information beside it: the all-80 glossy − non-glossy comparison with those 9 images removed from the non-glossy
    group.
- **2. Mechanism robustness:** the mechanism table, cutoff relaxed iff relaxation ≥ ρ, ρ ∈ {0.3, 0.5, 0.7}, on train's
  13 glossy images (train scope) and on the pooled 17 (train + val scope). Shown with all-80 denominators and with the
  42's denominators.
- **3. Long-range on glossy images** (pooled, descriptive): the failure rate of eligible d_R pairs at τ* (τ 0.10 beside
  it), split two ways:
  - **DMS-flagged:** either patch's DMS46 class is Glass, Metal or Mirror (as §8);
  - **same SAM segment:** both patches' majority SAM 2.1 label (phase8i/sam/masks, grader patch pixels, ties to the
    lower label) is the same non-zero segment.
  - Each group's rate and the flagged − not-flagged (same − different) difference, with CIs over the group's images.
    The same breakdown on the non-glossy images of the 42.
  - **Addition (owner, registered before computing it): same region group in configuration 3's material term.**
    - Source: configuration 3's bundle (<Project>/pipeline_study/bundles/a_cfg3.g_none.r_frozen, bit-equal to the
      canonical one), read through bundle_reader. It holds group_ids and the region masks band, sky, saturated and
      small; the material term uses only pixels outside those masks (training/training/common.loss_inputs).
    - **Patch group** = the majority group id over the patch's grader pixels that the material term uses (ties to the
      lower id). A patch with no such pixel has no group.
    - **Same group** = both patches have a group and the two are equal; **different groups** = both have a group and
      the two differ. Pairs where either patch has no group are counted and reported apart, outside the comparison.
    - Reported: failure rate per group and same − different with CIs, at τ* (τ 0.10 beside it), on glossy images and on
      non-glossy images of the 42.
- **4. Targeted blind labelling kit (build only; nothing labelled):**
  - **Pairs:** every failing i, m and d_R pair at τ* on the 17 glossy images. Add as many passing (eligible, not
    failing) pairs of each type, drawn without replacement with numpy default_rng(20261212). For i, then m, then d_R,
    take rng.choice over that type's passing pairs sorted by (image, pair id). If a type has fewer passing pairs than
    failing, take all of them and report the shortfall. The same rng then shuffles the kit order.
  - **Label:** "reflection visible in either patch", yes / no / unsure, as §9.
  - **Comparison (when labelled):** the yes rate in failing vs passing pairs, and the difference failing − passing,
    with a 95% bootstrap CI over the 17 images (10,000, default_rng(0)). Unsure is counted as yes, then as no, and both
    results are reported. Per-type rates are reported beside the pooled rates.
  - **Kit:** the existing item PNGs, with their old item number replaced by the new one. The CSV lists file, image,
    pair id and an empty label column. Pass / fail and the sample record are kept outside the kit folder.
  - **Amendment (owner, 2026-12-12; DECISIONS.md):** the 206 d_R items come first, shuffled within the block. Their
    comparison is reported alone, when the owner says the block is done.

### Addendum: Stage 4 region-map pre-check (owner, 2026-12-12; ANALYSIS ONLY; registered before computing)

- **Region maps:** the Stage 0 region bundles <Project>/pipeline_study/bundles/a_cfg3.g_none.r_<v> for v = frozen
  (configuration 3), cand (α rule + depth bounds), candlink (+ tier-2 linking), read through bundle_reader.
  - Each must carry group_ids and the region masks band, sky, saturated and small: the material term's inputs
    (training/training/common.loss_inputs). **If any bundle lacks them, stop and report.**
- **Patch group:** as the follow-up 3 addition. It is the majority group id over the patch's grader pixels outside
  band, sky, saturated and small, ties to the lower id; none if no such pixel.
- **Pairs:** the d_R and m pairs eligible at τ* in configuration 3's grading (the set of follow-up 3; eligibility
  does not depend on the region map).
- **Per arm and pair group, the share of pairs whose patches:**
  - share a group (**same**);
  - have different groups;
  - include a patch with no group.
  - For d pairs, "different" is the splitting rate: frozen gives 76 % on glossy images vs 60 % on non-glossy images of
    the 42, pooled. For m pairs, "same" is a merge across a real material edge.
- **Pair groups:** pairs on glossy images (17), on non-glossy images of the 42 (25), and on the 38.
- **Scopes:** train + val pooled (descriptive) and val.
- **CIs:** 95% percentile image bootstrap, 10,000, default_rng(0), ratios of sums.
  - Paired differences use the same resamples: arm − frozen, and candlink − cand, per pair group.
  - The glossy gap in d splitting = glossy − non-glossy of the 42, per arm, and its change from frozen.
- **"Linking closes the glossy gap"** iff candlink's gap CI includes 0 and its change from frozen has a CI entirely
  below 0. **Cost:** candlink's change in the m same-group share from frozen and from cand, with CIs.

## Region building and linking: failure-mode analysis (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Where:** branch reflection-sizing (../codebase-reflection). Code: training/tools/region_failure.py (grader env).
  Outputs: training/outputs/region_failure/.
- **Scope:** the 60 train images only. **No val grade is read:** rows are filtered to train stems as they are loaded.
  No bundle is built and nothing is solved. Read-only inputs: the Stage 0 region bundles, ../codebase-linking (code and
  results), <Project>/pipeline_study/runs and eval.

### 1. Pair-level proxy (registered here first)

- **Region maps:** <Project>/pipeline_study/bundles/a_cfg3.g_none.r_<v>, v = frozen (configuration 3), cand (α rule +
  depth bounds), candlink (+ tier-2 linking). They hold group_ids and the material term's masks.
- **Group relation of a pair:**
  - Each patch's group is the majority group id over its grader pixels outside band, sky, saturated and small, ties
    to the lower id (as the Stage 4 pre-check); a patch with no such pixel has no group.
  - Relation **same** = both patches have a group and the two are equal; **different** = both have a group and the two
    differ; **none** = either patch has no group.
- **Right relation:** i and d_R pairs are right when same; m pairs are right when not same (different or none).
- **Pairs:** the grader's i, m and d_R pairs eligible at τ* 0.30 on the 60 train images (τ 0.10 beside).
- **Failing weight** (the pipeline-study tool's pair weights on the train-60 scope):
  - an i or m pair weighs 100 / (2 n_k) in split-error points, with n_k the eligible pairs of the kind;
  - a d_R pair weighs 100 / n_d in long-range points.
- **Validation against solved outcomes** (the evaluation session's graded rows; train stems only):
  - frozen on the 60: eval/stage1_rerank60/rows.json, runs d_soft_conf.g_none.r_frozen (the carried weight) and
    a_cfg3.snapshot20k (configuration 3) beside it;
  - frozen, cand and candlink on the 12 screening images: eval/stage4/rows.json, runs d_soft_conf.g_none.r_<v> (each
    map scored on its own solve), with g_depth beside;
  - on the 60 for cand and candlink when the evaluation session commits its region re-rank (same code).
- **Readouts:**
  - the pass rate (1 − fail at τ*) by type × relation, with n and 95% image-bootstrap CIs (10,000, default_rng(0));
  - per type, how well the relation predicts the outcome: pass rate when right − pass rate when wrong (Δpass), with a
    CI; phi coefficient; the share of failing pairs whose relation is wrong;
  - on the 12, paired: for pairs whose relation changes between maps, the change in pass rate.
- **Proxy estimate of an error change** between two maps:
  - Δerror_k ≈ − Σ over pairs of kind k whose rightness changes of (±1) × Δpass_k × the pair's weight, with + for
    wrong → right. Δpass_k comes from the frozen-on-60 validation (d_soft_conf).
  - Checked against the actual Stage 4 Δsplit and Δlong-range on the 12 (cand − frozen, candlink − frozen).
- Items 2–6 are registered in an addendum after the code reading and before they are computed.

### Addendum: items 2–6 (registered after reading the code, before computing them)

- **Facts from the code** (read-only):
  - **frozen:** cone 3.43°, depth bounds off.
  - **cand:** for the images with α_map < 4.7°, every stage is rebuilt at cone 1.5° (S1 units, material graph, cscores). Depth bounds on means occlusion-edge coverage adds to `covered` (R) in GAEC.
  - group_ids = s2 for frozen and cand.
  - **candlink:** group_ids = lut[s2] by link_table, from material_linking. Linking is chromaticity-only: D =
    ‖χ_a − χ_b‖ / 0.06, average linkage cut at 1, over regions with area ≥ 200 and ≥ 20 interior pixels. It never
    checks adjacency.
  - Counterfactual bundles exist: region_sweep/phi1.5/<stem>/bundle (cone 1.5°, depth off) and phi3.43/<stem>/bundle
    (= frozen).
- **Separating boundary of a split pair** (in a given map):
  - Walk the A–B segment at 0.5 px steps (nearest pixel) over material-term-eligible pixels. Every change of group
    id is a crossing.
  - Each crossing is **depth** if within 2 px of the occlusion mask (geom_v1_1 depth_edge_mask, nearest-upsampled),
    **material** if within 2 px of a p_mat ≥ 0.5 graph node of that map's own source bundle (for cone-1.5° images, the
    region_sweep phi1.5 bundle's graph), **both**, or **other**.
  - The pair is labelled depth if any crossing is depth, else material, else other; "off-segment" if the segment
    crosses no group change.
- **2. Candidate vs frozen:**
  - Pairs whose relation changes (frozen → cand), by type and direction (wrong → right, right → wrong).
  - **Step attribution** through X = phi1.5/bundle (cone-1.5° images) or frozen (others): "α rule" if the relation
    changes frozen → X, "depth bound" if it changes X → cand, "both" if both.
  - Crossed by the separating boundary type in the map where the pair is split.
  - Counts, raw weight, and **proxy-expected Δerror** = Σ (±1) × Δpass_k × weight: split points for i and m,
    long-range points for d. Δpass_k comes from item 1 (frozen map, d_soft_conf solve, 60).
- **3. Linking (cand → candlink):**
  - Recomputed from the cached descriptors (region_linking2/branchA/descr/map) with material_linking, setting
    c0.06_bnone_tnone_ave_a200. The recompute must equal candlink's groups.
  - **Wrong merges:** m pairs that go from not-same (cand) to same (candlink). Linking only merges, so an i pair can
    only go wrong → right; i pairs are reported among the right merges.
  - **Right merges:** d_R and i pairs that become same.
  - **Missed links:** d_R pairs still not same under candlink.
  - **Features per pair** (the pair's two s2 regions):
    - dχ = ‖χ_a − χ_b‖;
    - the dendrogram height at which the two regions first join, in χ units (0.06 × D; none if either is ineligible);
    - min and max area, min interior pixels, eligibility;
    - s2 4-adjacency, and the boundary's covered share from rag when adjacent;
    - tier (2 for every decision).
  - **Separation:** per feature, the AUC of wrong vs right merges and the best single threshold (maximum Youden J),
    with what it keeps and drops.
- **4. Interaction:** m pairs same under frozen and not same under cand (the candidate's helpful splits): how many are
  same again under candlink, with weight.
- **5. Gloss:** the separating boundary types of the split d_R pairs on the 13 glossy train images, under frozen,
  cand and candlink; non-glossy train images of the 42 beside.
- **6. Proposals:**
  - Failure modes ranked by proxy-expected weight under candlink: wrong-relation pairs by type × boundary type /
    linking outcome, weight × Δpass_k.
  - Variants are limited to maps that can be formed in memory from cached data. No bundle is built. Families and
    grids:
    - **(V1) Linking cut and size:** δχ ∈ {0.04, 0.06, 0.08, 0.10} × A_min ∈ {50, 100, 200} on cand s2.
    - **(V2) Covered-boundary guard on linking:** two adjacent regions whose shared boundary is ≥ c covered (rag
      covered / |Γ|, mapped to s2) get D = ∞ before average linkage, c ∈ {0.3, 0.5, 0.7}, at δχ 0.06 and the V1
      best.
    - **(V3) Region source × linking:** source ∈ {frozen, X (cone rule, no depth bounds), cand} × linking ∈ {none,
      c0.06 a200}. Descriptors are recomputed on the source's s2 with material_linking.describe (image and ISD).
  - At most three are proposed, chosen on train by the proxy. Each is given with its full grid: Δ group accuracy for
    i, m and d (points), and the estimated Δsplit and Δlong-range against candlink and against frozen.
  - The estimator is checked on the 12: proxy-estimated vs actual Stage 4 Δsplit and Δlong-range, cand − frozen and
    candlink − frozen.

### Addendum: different-material d pairs (owner, 2026-12-13; registered before computing)

- **Labels:** every d pair carries `material` and `illumination`, each same / different / unsure. The grader's kinds
  (metrics/core/pair_metrics.kind_of):
  - d_R = material same (Long-range);
  - d_L = material different, illumination same (drift diagnostic, never a headline);
  - d_unscored = any other combination.
- The analyses above used the grader's i, m and d_R pairs only. **No different-material d pair is in them.** Their
  numbers stand.
- **Guard (added to every map and variant's proxy prediction):**
  - the number and share of different-material d pairs (material = different; d_L and d_unscored; all of them on the
    60 train images, since none is ever eligible) whose patches are put into one group;
  - such a pair is right when its patches are not in one group, as m pairs;
  - reported per map and variant, with the 42 / the 38 and d_L / d_unscored splits, and the pairs' dχ and join height
    under the candidate's linking.

### Addendum: variant V4, relaxed-boundary links (owner, 2026-12-13; registered before computing)

- **Bases:** candidate regions (cand s2) and frozen regions (frozen s2).
- **Step 1: V2 linking as proposed** on the base: δχ 0.10, A_min 200, covered-boundary guard 0.7, average linkage.
  - Descriptors: the cached ones for cand; material_linking.describe on frozen s2 (image and ISD).
  - Covered shares: from the base's rag mapped to s2.
- **Step 2: forced links.** Two regions sharing a boundary are linked, whatever their δχ, if ≥ 70 % of the boundary is
  relaxed and unmarked.
  - **The shared boundary** = the 4-neighbour pixel pairs (crack elements) with one pixel in each region.
  - **Relaxed and unmarked:** min(w) over the two pixels < 0.5, with w the weight of arm d (bundle
    d_soft_conf.g_none.r_frozen; the weight does not depend on the region map). Neither pixel lies within 2 px of a
    p_mat ≥ 0.5 graph node of the base's own source bundle, the material coverage radius r_b of the region builder.
  - Forced links ignore A_min and the guard.
- **Final groups** = connected components of the step-1 groups joined by the forced links.
- **Readouts**, as the other variants:
  - group accuracy for i, m and d;
  - estimated Δsplit and Δlong-range against candlink and against frozen;
  - the m pairs and different-material d pairs put into one group;
  - how many of the 213 i pairs split by "other" boundaries under candlink are rejoined.
  - Step 1 alone (V2 on each base) is shown beside it.

### Addendum: group maps for the 60 train images (owner, 2026-12-13; registered before writing them)

- **Ten variants**, each a group map (group_ids, int32, full resolution) for each of the 60 train images. All use
  average linkage on material_linking descriptors (tier 2: chromaticity only). Groups are numbered 1..G in the order
  of each group's smallest region label, and regions that cannot link stay singletons.
  1. **v1_cand_c0.10_a200:** candidate regions; δχ 0.10, A_min 200.
  2. **v1_cand_c0.08_a50:** candidate regions; δχ 0.08, A_min 50.
  3. **v2_cand_c0.10_a200_g0.7:** candidate regions; δχ 0.10, A_min 200; adjacent regions whose shared boundary is
     ≥ 70 % covered get D = ∞ (the guard).
  4. **v2_frozen_c0.10_a200_g0.7:** as 3, on frozen regions.
  5. **v3_frozen_tier2_c0.06_a200:** frozen regions; the tier-2 winner setting (δχ 0.06, A_min 200, no guard).
  6–9. **split_{cand,frozen}_far{0.15,0.20}: the split rule** on candidate or frozen regions, A_min 200:
     - adjacent regions: D = dχ / 0.10 if their shared boundary is < 70 % covered, else D = ∞;
     - non-adjacent regions: D = dχ / δχ_far, with δχ_far 0.15 or 0.20;
     - cut at D = 1.
  10. **v4_frozen:** V4 on frozen regions (4, plus forced links across shared boundaries ≥ 70 % relaxed by arm d's
      weight and unmarked by the material detector, as the V4 addendum).
- **Common definitions:**
  - **covered share** = rag covered / |Γ| summed over the S1 rows mapped to the s2 pair (material, or material or depth
    for the candidate);
  - **adjacent** = at least one rag row between the two regions;
  - **descriptors:** the cached ones for candidate regions (region_linking2/branchA/descr/map); material_linking.describe
    on frozen s2 for frozen regions;
  - **region masks and s2** are the base bundle's, unchanged.
- **Files:** training/outputs/region_failure/group_maps/<variant>/<stem>.npz (group_ids, labels, groups) and
  <stem>.json (rule, base bundle and its SHA-256, descriptor source, code SHA-256). RULE.md and manifest.json (SHA-256
  of every file) sit in each variant folder. The manifests' SHA-256 go in DECISIONS.md.
- **Beside each variant (information, not a selection constraint):** the proxy prediction (group accuracy, estimated
  Δsplit and Δlong-range against frozen and against candlink) and the different-material d-pair guard.
  - Pair relations are read back from the written files.
  - For variants 1–5 and 10 they must equal the earlier in-memory relations.

## Chromaticity drift of same-material regions (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/chroma_drift.py (grader env). **Outputs:** training/outputs/chroma_drift/. No bundle and no
  solve. Region maps: candidate s2 (the base of the linking that failed).
- **Audit, the current rule** (material_linking.pixel_fields / describe):
  - per pixel, χ = l − (l·n)n, with l = log max(I, 1) and n the per-pixel ISD map (unit length, oriented to a
    positive sum);
  - per region, the per-channel **median** of χ over interior pixels (5 × 5 window of one label, i.e. eroded 2 px)
    that are valid (every channel in (0, 65000));
  - dark pixels are not excluded.
- **Pairs** (τ* eligible, train):
  - **the 322:** same-material d pairs wrong under candlink, in two eligible candidate regions, separated by a
    material, depth or other boundary (failure mode 1);
  - **references:**
    - same-material d pairs whose two candidate regions linking joined (67);
    - the different-material d pairs whose patches lie in two candidate regions;
    - m pairs whose two candidate regions are adjacent.
- **Distance variants** (between the two regions of a pair):
  - **a.** As now (the cached descriptors).
  - **b.** One ISD per image: n = the unit-normalised per-component median of the ISD map over valid pixels.
  - **c.** One shared ISD per pair: n = unit(n_A + n_B), where n_R is the unit-normalised mean ISD map over the
    region's pixel set.
  - **d.** Median over interior pixels ≥ 3 px from the region boundary (7 × 7 window of one label), valid, excluding
    pixels below the noise floor. A pixel is below the floor if any channel's σ_log = √(g I + r²) / I > 0.10, with
    (g, r²) from estimate_noise_robust, the grader's noise model. The ISD is per pixel. The current statistic is
    already the median, so d changes only the pixel set.
  - **e1.** b with d's pixel set. **e2.** c with d's pixel set.
  - **f.** Line distance.
    - Each region is a segment along its own ISD n_R in log RGB, from c + t₅ n_R to c + t₉₅ n_R. Here c is the median
      l, and t₅, t₉₅ are the 5th and 95th percentiles of (l − c)·n_R over the region's pixel set (a's set).
    - The distance is the closest approach of the two segments.
  - The χ-based variants use the Euclidean distance of the two regions' median χ.
- **Per variant:**
  - the median distance of the 322, and the share under 0.10 and under 0.15;
  - **AUC** = P(distance of a different-material d pair > that of a same-material d pair) + ½ ties, against (a) the
    different-material d pairs and (b) the m pairs across adjacent regions. Same-material pairs = the 322 ∪ the 67.
  - CIs: image bootstrap, 10,000, default_rng(0).
- **Causes of drift (the 322, variant a):**
  - Spearman ρ of distance with:
    - (i) |Δ median log brightness b|;
    - (ii) the angle between the two regions' n_R;
    - (iii) the centroid distance in pixels (and the A–B length);
    - (iv) the darker region's median b.
  - Each ρ has an image-bootstrap CI and is shown with the median distance by tercile.
  - (v) The median distance and share for glossy vs non-glossy images, and for DMS46-flagged vs not (Glass, Metal or
    Mirror as either patch's majority class).
  - (vi) The share of the 322 from the five images with the most, and whether those are in the known badly-mapped
    ISD set S_3 / S_4 (isd_oracle results.json selection: map ISD off from the i-pair ISD by > 3° / 4°).
- **Verdict rule:**
  - The leading cause is the one with the largest |ρ|, read with the tercile medians.
  - The helpful variant lowers the 322's median distance most while neither AUC falls by more than 0.02 from
    variant a.
- **Optional corrected linking** (only if a variant clearly helps by the verdict rule):
  - V2's rule (A_min 200, covered-boundary guard 0.7, average linkage) with the corrected distance, at δχ 0.10 and
    0.15, on candidate regions.
  - Its proxy prediction and different-material guard are computed as for the other variants.
  - Group maps are written only if its estimated Δlong-range beats v2_cand_c0.10_a200_g0.7 (−2.91 vs frozen) and its
    estimated Δsplit vs frozen is ≤ +0.5.

## Reflection labels: comparison, mechanism and gloss-robust chromaticity (owner, 2026-12-13; ANALYSIS ONLY; registered after labelling was complete, before any label is analysed)

- **Labels:** label_kit_targeted/labels.csv (1,442 items, all labelled; SHA-256 in DECISIONS.md), joined to pairs
  through targeted_sample.json.
  - **Val labels are used only in step 1.** Steps 2–4 read only train images.
  - No bundle, no solve, no group map.
  - Code: training/tools/reflection_labels.py. Outputs: training/outputs/reflection_labels/.
- **Step 1:** the registered comparison (follow-up 4 and its amendment):
  - the yes rate in failing vs passing pairs, and failing − passing, overall and per type (i, m, d);
  - 95% bootstrap over the 17 images (10,000, default_rng(0)); unsure counted as yes, then as no;
  - d first; also without the 52 pre-amendment labels (information).
- **Step 2: mechanism, d pairs (d_R) of the kit on the 13 glossy train images.**
  - **(a) Separating boundary,** under frozen and under candidate regions:
    - one group;
    - split with the boundary type of the failure-mode analysis (depth, material, other, off-segment, a patch with no
      group);
    - under the candidate, the label is "α rule" when the pair is one group under frozen and split under the
      cone-1.5° map X.
  - **(b) Raw chromaticity distance** between the pair's two candidate regions (n/a when both patches are in one
    region): as now, and with one ISD per image.
  - **Readouts:** the yes rate by category (unsure as yes and as no), the median distance for yes vs no pairs, and the
    AUC of distance for yes vs no, with an image bootstrap (2,000, default_rng(0); 13 images).
- **Step 3: gloss-robust region chromaticity** (candidate regions, train; per-pixel ISD as now, and one ISD per image
  beside it). The region value is always the per-channel median of χ over the kept pixels of the current pixel set
  (interior 2 px, valid).
  - **(a) Brightest pixels dropped:** a region's brightest 10 %, or 25 %, of pixels by b = mean log are removed.
  - **(b) Pixels shifted toward the illuminant dropped.**
    - **Illuminant estimate** (white patch): e = the per-channel mean linear RGB of the image's brightest 0.5 % of
      valid pixels (by min channel, so that all three channels are bright), normalised to unit sum. l_e = log e.
    - **Rule:** a pixel is dropped if ‖χ_px − χ_e‖ < ‖χ̃ − χ_e‖ − 0.05.
      - χ_e is l_e projected with the same ISD as the pixel;
      - χ̃ is the region's median χ before the drop.
      - In words: the pixel sits at least 0.05 closer to the illuminant's chromaticity than the region's median.
  - **(c) Specular-free image:**
    - I′ = I / (3e) (illuminant-normalised);
    - SF = I′ − min_c I′ + mean over valid pixels of min_c I′ (the min channel removed; the mean minimum is added back
      to keep logarithms finite, the "modified specular-free" image);
    - χ from log SF, with one ISD per image.
  - **Per variant:**
    - the median distance of the 322 (glossy and non-glossy separately);
    - the AUC against different-material d pairs and against adjacent m pairs (same-material = the 322 ∪ 67);
    - the same for the reflection-labelled pairs alone: train d pairs labelled yes, in two candidate regions; median
      distance and AUC with those as the same-material set;
    - CIs: image bootstrap, 2,000, default_rng(0).
- **Step 4: verdict and an optional variant.**
  - The mechanism that carries gloss's long-range penalty is read from step 2.
  - A fix is worth a linking variant only if a step-3 chromaticity lowers the glossy 322's median distance below the
    one-ISD variant (b of the drift analysis) and neither AUC falls by more than 0.02.
  - Then V2's rule with that chromaticity (δχ 0.10 and 0.15, candidate regions) gets a proxy prediction and the
    guards. No group maps.

## Specular surfaces: can glass, metal and mirror show one body reflectance in R? (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/specular_check.py (grader env). **Outputs:** training/outputs/specular_check/. No bundle, no
  solve, no group map.
- **Mask:** DMS46 per-pixel class maps (phase8j/ext/dms46), flagged = model labels {18 Glass, 22 Metal, 23 Mirror}.
  **Flagged components** = 8-connected components of one flagged class, area ≥ 500 px.
- **1. The mask against the reflection labels** (kit pairs on the 13 glossy train images):
  - a patch is flagged if its majority DMS class is flagged, and a pair if either patch is;
  - the share of yes pairs that are flagged and the share of no pairs (unsure reported apart), overall and per type;
  - the DMS class names of the yes pairs that are not flagged (what the mask misses);
  - the flagged-pixel share on glossy vs non-glossy train images (pooled, and the per-image median).
- **2. Size of the problem now:** arm d's solves (runs/d_soft_conf.g_none.r_frozen, cap 20,000; 60 train images; frozen
  regions).
  - y = the per-pixel mean over channels of log R, on valid pixels (every channel in (0, 65000)).
  - **(a) Spread:** IQR and P90 − P10 of y within each flagged component, and within unflagged frozen regions (< 5 %
    flagged pixels, area ≥ 500).
    - Matched comparison: for each flagged component, the median statistic of the unflagged regions whose area is
      within ×1.5 of it, on any train image. Report the medians and the median paired difference (component −
      matched), with a 95% image bootstrap (2,000, default_rng(0)).
  - **(b) Anchor gap:** per frozen group (= region), P95(y) − median(y).
    - Flagged groups (≥ 30 % flagged pixels) vs unflagged groups (< 1 %), area-matched as in (a); medians and paired
      difference with CI.
    - Also, within flagged groups, the gap with flagged pixels only vs unflagged pixels only, where each part has ≥ 200
      pixels.
- **3. Linking proxy "one group per flagged surface"** (frozen regions):
  - a region is assigned to the flagged component holding ≥ 70 % of its pixels;
  - regions assigned to the same component join one group, and every other region keeps its frozen group.
  - Report:
    - i, m and d group accuracy (as before);
    - estimated Δsplit and Δlong-range vs frozen;
    - m pairs and different-material d pairs in one group;
    - how many reflection-labelled (yes) train pairs move into one group (of those not already in one).
- **Verdict:** whether a masked treatment is worth implementing, and what it cannot do (coloured reflections whose
  chroma falls off L's two directions, and glossy surfaces DMS46 does not flag).

## Glossy-surface masks on the 13 glossy train images (owner, 2026-12-13; protocol registered before any marking)

- **Images:** the 13 glossy train images (split100 glossy_pool, split train). No val or test image.
- **What to mark:** every glossy or specular surface: glass, metal, mirror, glossy paint, glossy plastic, polished
  stone.
  - The whole surface is marked, whether or not a reflection is visible in it.
  - **Skip** transparent glass where only the scene behind it shows.
- **How:** by selecting SAM 2.1 segments, the Phase 8i automatic label maps (phase8i/sam/masks/<stem>.npz; label
  int32, each pixel carrying the smallest mask covering it; 0 = no mask, not selectable). A mask is exactly the union
  of the selected segments. No free drawing.
- **Tool:** training/tools/surface_picker/ (stdlib server, like the labelling tool).
  - One image per screen (the Phase 8i tone-mapped PNG) with segment outlines.
  - A click toggles the segment under the cursor. ← / → move between images; Enter marks the image done (also with
    nothing selected).
  - Every change is saved at once: the selected segment ids and the binary mask.
  - On reopen the tool resumes at the first image not marked done.
- **Output** (training/outputs/surface_picker/, git-ignored):
  - selections/<stem>.json: segment ids, done flag, time;
  - masks/<stem>.png: binary uint8, 0 / 255, at the image's full resolution.
  - When the owner says marking is done, each mask is regenerated from its selection and the SAM map and checked
    against the saved PNG. A manifest.json with every file's SHA-256 is then written and logged in DECISIONS.md.
- **No analysis** is run as part of this step.

## Iterative linking, CPU part: first-pass reflectance as a linking gate (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/iter_link.py (grader env). **Outputs:** training/outputs/iter_link/. No bundle and no solve.
  Group maps are written only under step 5's condition. Every rows.json is filtered to train stems at load.
- **First pass:** arm d's frozen-region solves (pipeline_study/runs/d_soft_conf.g_none.r_frozen; cap 20,000; the 60
  train images).
- **Step 1, per-region first-pass level:** y = the per-pixel channel mean of log R. A region's level R̄ is the median
  of y over interior valid pixels, the linking interior: a 5 × 5 window of one label, every channel in (0, 65000). It is
  computed for the frozen and the candidate s2 regions.
- **Step 2, distributions of |ΔR̄| between a pair's two regions:**
  - same-material d pairs split across frozen regions, passing and failing separately (arm d frozen solve, 60);
  - different-material d pairs in two frozen regions;
  - m pairs across adjacent frozen regions;
  - **links of the twelve solved variants** (on the 12, from the solved bundles' group_ids, checked against
    group_maps/):
    - a link = two base regions (s2) of one group, both holding a pair patch;
    - split by whether an m pair whose patches lie in the two regions newly fails (fails under the variant's solve,
      passes under the frozen solve, from eval/regionvars12 rows);
    - also links that joined a same-material d pair.
  - Reported: quantiles, AUC, and the best Youden threshold separating same-material links (and same-material split d
    pairs) from newly failing m links (and adjacent m pairs).
- **Step 3, anchor-aware proxy:**
  - For a group map, each group's anchor a_g,c = the per-channel 95th percentile of first-pass log R over the group's
    eligible pixels (outside band, sky, saturated and small; as the material term).
  - A patch's predicted log R = its first-pass patch median (grader patch pixels) + (a_g′ − a_g), with g the patch's
    group under frozen and g′ under the map. That is, every patch moves with its group's anchor.
  - Predicted errors per pair, plain τ 0.30 (the widened texture slack and the profile term H are not modelled):
    - i and d: E = ‖ΔℓR‖;
    - m: E = ‖ΔℓI − ΔℓR‖ with ℓI from grader patch medians of log I.
  - Predicted ER_m, split error and long-range error. The change vs frozen is predicted minus predicted (the same
    model under frozen).
  - **Validation on the 12** against eval/regionvars12 (variant − frozen, arm d solves). The proxy validates if:
    - (a) the predicted ΔER_m has the actual sign for ≥ 10 of 12 variants, and Spearman ρ(predicted, actual) ≥ 0.5;
    - (b) the same holds for Δlong-range.
  - The simple group-relation proxy is reported beside it.
- **Step 4, gated variants:** V2 with one ISD per image (the v2b rule: covered-boundary guard 0.7, A_min 200, average
  linkage), on candidate and on frozen regions, δχ 0.10 and 0.15.
  - **Gate:** D = ∞ between two regions whose |ΔR̄| > t, with t ∈ {0.3, 0.5, 0.7, 1.0} log units. Other values may be
    used only if step 2 shows them to be better, stated in DECISIONS.md before step 4 is computed.
  - For each variant on the 60: the anchor-aware prediction (Δsplit and Δlong-range vs frozen, ΔER_m), the simple
    proxy, and the different-material d guard.
- **Step 5:** if step 3 validates, group maps are written for the two gated variants with the lowest predicted split
  error among those with a predicted long-range gain (rule in RULE.md, SHA-256 in DECISIONS.md). If not, nothing is
  written and the report says what the proxy misses.

## Solve-based forensics of the twelve region variants, and link lists for soft linking (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/variant_forensics.py, training/tools/link_lists.py (grader env). **Outputs:**
  training/outputs/variant_forensics/ and training/outputs/region_failure/link_lists/. No bundle, no solve.
- **1. Forensics:** the 12 screening (train) images; frozen = runs/d_soft_conf.g_none.r_frozen, each variant =
  runs/d_soft_conf.g_none.r_<v>; pass / fail from eval/regionvars12 rows (train only).
  - **Pairs:** m pairs eligible at τ* that pass under frozen and fail under the variant ("newly failing").
  - **Per side:** y = the channel mean of log R. Δ = the patch median (grader patch, valid pixels) of y under the
    variant minus under frozen. **The moved side** is the side with the larger |Δ|; reported with Δ and the 3-channel
    ‖Δ log R‖.
  - **Anchors:** the solver's c rows are the sorted unique group ids over the solve's eligible pixels; the anchor is
    the channel mean of the row. For the moved side: its group (majority over eligible patch pixels) and anchor under
    frozen and under the variant, and the variant group's size (base s2 regions; pixels).
  - **Local vs global:** the image shift G = the median over valid pixels of y_variant − y_frozen. The moved side's
    change is global if |G| ≥ |Δ − G|, else local. The variant group's own median shift is reported beside it.
  - **Per image and per scope (the 42 / the 38):**
    - newly failing m pairs, newly passing d pairs, and G;
    - harmful merges = variant groups of ≥ 2 base regions holding the moved side of a newly failing m pair;
    - helpful merges = variant groups of ≥ 2 base regions joining a newly passing d pair (fails under frozen, passes
      under the variant);
    - for each, compared 42-harmful vs 38-helpful (and the other two cells): pixels, base regions, brightness spread
      (the IQR of channel-mean log I over the group's valid pixels), and the spread of member regions' median log I
      (max − min).
- **2. Link lists:** for v2_frozen_c0.10_a200_g0.7 and v2b_cand_c0.10_a200_g0.7 (the group maps already written), per
  train image (60):
  - the base group map (s2 of the base bundle) and, per base label, its linked group;
  - the list of linked group pairs: every pair of base labels in one linked group, once (a < b), with its δχ (the
    Euclidean distance of the two regions' median χ in the variant's own chromaticity: per-pixel ISD for V2 frozen,
    one ISD per image for v2b), plus an adjacency flag and the covered share of the shared boundary.
  - Check: lut[s2] equals the written group map.
  - Files <stem>.npz, RULE.md, manifest.json (SHA-256 in DECISIONS.md).

## Absorption check and a lift-only merge guard (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/absorption.py (grader env). **Outputs:** training/outputs/absorption/, and group maps under
  training/outputs/region_failure/group_maps/. No bundle, no solve.
- **Levels:**
  - y = the channel mean of log R in arm d's solve on the same base regions: runs/d_soft_conf.g_none.r_frozen for
    frozen-based variants, runs/d_soft_conf.g_none.r_cand for candidate-based ones (train images only).
  - A member's (base region's) own level = P95 of y over its eligible pixels (outside band, sky, saturated and small).
  - The merged level = P95 of y over the merged group's eligible pixels.
  - **Lowered** if merged < own − 0.1; **lifted** if merged > own + 0.1; else unchanged.
- **1. Check (the twelve variants' solves on the 12):**
  - For the 454 newly failing m cases of the forensics (their moved side), the side's base region and its variant
    group. Reported: the share on a lowered member, and that member's area share of its merged group. Cases whose
    group is not merged (a single base region) are reported apart.
  - For the newly passing d pairs (fail under frozen, pass under the variant), the moved side (the larger |Δy| vs the
    frozen solve, as the forensics): the share on a lifted vs a lowered member.
  - **The hypothesis holds** if more than half of the failing m cases in merged groups are on lowered members, and
    more than half of the passing d pairs in merged groups have their moved side lifted, with lifted > lowered.
- **2. If it holds: lift-only merge guard, δ ∈ {0.1, 0.2}**, on V2 with frozen regions (v2_frozen_c0.10_a200_g0.7)
  and V2 with one ISD per image on candidate regions (v2b_cand_c0.10_a200_g0.7). Four variants.
  - **Algorithm:** average linkage carried out step by step, as scipy (Lance–Williams average update over member
    counts; the same D, guard and cut at 1).
  - Before each merge, the merged level of the union is computed. **The merge is refused if any member's own level
    exceeds it by more than δ**; that pair's distance is then set to ∞ and linkage continues.
  - Check: with no guard (δ = ∞) the procedure reproduces the written unguarded maps.
- **3. If it does not hold: size cap.** No merge may produce a group of more than N base regions, with N = the P75 and
  P90 of the helpful groups' sizes (base regions; the forensics, the 12). Same reporting, plus what does separate
  helpful from harmful merges.
- **Reporting for each written variant (60 train images):**
  - group sizes against the unguarded version: merged groups, base regions per merged group (median, P90),
    pixels;
  - on the 12, how many of the forensics' harmful cases (for the matching unguarded variant) are prevented: the
    moved side's member is no longer lowered by more than 0.1, or no longer in a merged group;
  - how many helpful cases are kept: the newly passing d pair's two base regions are still in one group;
  - the simple proxy (accuracy, estimated Δsplit and Δlong-range vs frozen) and the different-material d guard.
- Group maps: <stem>.npz (group_ids), RULE.md, manifest.json, SHA-256 in DECISIONS.md.

## "Never brighter than lit" check, and the lift-only guard built on the owner's instruction (owner, 2026-12-13; ANALYSIS ONLY; train only; registered before computing)

- **Code:** training/tools/lit_check.py, and absorption.py `guard` (grader env). **Outputs:**
  training/outputs/lit_check/, training/outputs/absorption/, group maps under group_maps/. No bundle, no solve.
- **1. The constraint** (Prof. Maxwell): illumination never exceeds the fully lit level, so removing it only brightens
  R.
  - **The lit mask:** the ISD estimation produces none. The ISD is a network map, and the shadow-ISD recalibration
    stores statistics only. Two substitutes:
    - **primary:** the union of the grader patch pixels of the annotated lit ends (`lit_end`) of the image's i pairs
      (train labels; human-confirmed lit surfaces at shadow boundaries). Images with fewer than 3 i pairs use the
      fallback;
    - **beside it:** label-free, the P90 of first-pass log L over valid pixels.
  - **Lit level** per image = the median over the lit mask of first-pass ℓL = the channel mean of log L (arm d,
    frozen regions; train).
  - **Above lit at margin m:** ℓL > lit level + m, with m ∈ {0.05, 0.1, 0.2}.
  - **Readouts on the 60:**
    - the share of valid pixels above lit, per margin;
    - where those pixels sit: within 3 px of a p_mat ≥ 0.5 node of the frozen graph, on glossy surfaces (the owner's
      surface masks on the 13 glossy train images; DMS46 Glass / Metal / Mirror on all 60), in small frozen regions
      (< 2,000 px); each as a share of above-lit pixels against the category's share of all valid pixels (the
      enrichment);
    - for eligible failing vs passing pairs of each type (i, m, d_R), the share with a patch whose median ℓL is above
      lit.
  - **Readouts on the 12, under the twelve variants:**
    - for the newly failing m cases (moved side) and the newly passing d pairs (moved side), the share newly above lit:
      above under the variant's solve, not under frozen, at the frozen lit level;
    - split by the absorption state (lowered / lifted / unchanged / not merged).
  - **Verdict rule:** the constraint is worth adding at a margin if
    - (a) above-lit patches are more common in failing than in passing pairs for at least two of the three types,
      with a failing-minus-passing difference ≥ 5 points (pooled, primary lit mask); and
    - (b) newly failing m cases go newly above lit at least twice as often as newly passing d pairs.
- **2. Lift-only merge guard** (built on the owner's instruction, although the absorption check did not meet its
  registered rule):
  - variants v2_frozen_c0.10_a200_g0.7 and v2b_cand_c0.10_a200_g0.7, δ ∈ {0.1, 0.2};
  - step-by-step average linkage (as the size cap). Before each merge, the union's level (P95 of channel-mean log R in
    arm d's base-region solve over the union's eligible pixels) is computed, and the merge is refused if any member's
    own level exceeds it by more than δ. A refused pair stays apart through the average update.
  - **Reported:**
    - group sizes;
    - the simple proxy, with the long-range gain kept against the unguarded version;
    - **helpful kept:** of the newly passing d cases lifted under the unguarded variant (the 12), the share still
      lifted;
    - **harmful removed:** of the newly failing m cases lowered under the unguarded variant, the share no longer
      lowered, and of all merged harmful cases, the share no longer merged;
    - the different-material d guard.
  - Maps, RULE.md, manifest.json, SHA-256 in DECISIONS.md.

### Addendum: label-free lit levels only (owner, 2026-12-13; registered before computing)

- **Why:** the primary lit level comes from annotated shadow pairs. A solver cannot use it without leaking labels, so
  it is dropped.
- **Levels:**
  - per image and channel c, the P90, P95 and P99 of first-pass log L_c (arm d, frozen regions) over valid pixels;
  - a pixel, or a patch (per-channel grader-patch median), is **above** at margin m if any channel exceeds its
    level + m. Margins 0.1 and 0.2.
- **Per level × margin:**
  - the share of valid pixels above;
  - eligible failing vs passing pairs with a patch above, for i, m and d (arm d frozen solve, the 60), including the
    share of passing i pairs touched;
  - the twelve variants on the 12: moved sides newly above (above under the variant's solve, not under frozen, at the
    frozen levels) for newly failing m (by absorption state) and newly passing d.
- **Recommendation rule:** among the level × margin cells where passing i pairs with a patch above are ≤ 10 %, the one
  with the largest failing − passing difference for m. Ties go to the smaller passing-i share. If no cell has ≤ 10 %,
  the smallest passing-i share wins.
- Code: training/tools/lit_check2.py. Outputs: training/outputs/lit_check/labelfree*. Analysis only.

## Ceiling contour integration: contour voting, stripe filling and regions (owner; diagnostic only; registered 2026-12-12, before any labelled computation of this run)

- **Where:** branch ceiling-contour (worktree ../codebase-contour, cut from sobel-base 1f7c5c2, the ceiling v2 results).
  - Library: edges/contour_vote.py (numpy + OpenCV), tests in edges/tests/test_contour_vote.py.
  - Driver: illumination_edge/contour_run.py (log_chromaticity env); outputs in illumination_edge/outputs/ceiling_contour/.
  - Regions and linking: edge_pipeline/tools/contour_regions.py (metrics env); outputs in
    edge_pipeline/outputs/ceiling_contour_regions/. The linking module and drivers (edge_pipeline/material_linking.py,
    tools/region_linking.py, tools/region_linking2.py) are brought over unchanged from region-linking 6ed5b16; branch A's
    outputs (region_linking2/branchA) are linked read-only.
  - Outputs are git-ignored, with SHA-256 in DECISIONS.md.
  - **At most 4 parallel workers** (two other sessions share the machine).
- **Scope:**
  - No change to the frozen default, its caches, the loss, the weights or the optimum. No test image. All new outputs in
    new folders.
  - **Nothing is adopted here.** A setting that passes the gate (item 6) is handed to Stage 4 of the GPU pipeline study.
  - Annotations never feed the rule. The dense calls, contours, voted masks, stripes and region maps are label-free and
    hashed (manifests) before any labelled readout that uses them.
  - The dense calls (item 1) are label-free and use ceiling v2's registered rule unchanged. They were started before this
    registration was committed; no annotation file is read by that step.
- **Decision scope:** val without 084 (c49faf1), with val with 084 beside every number. Choices are made on train and
  confirmed on val without 084.
- **Further scopes:** the 42, the 38, glossy and not glossy (glossy_pool; information).
- **Bootstrap:** image bootstrap, 2000 resamples, numpy default_rng(0); shares are ratios of sums over images; differences
  are paired.

### Faults addressed (owner)

1. Dense ceiling calls are scattered points: 12–16k called edge centres per image, only 1.2–3.5k on connected ridges.
2. A painted line's two edges never close a region, so stripes called material never become regions of their own.

### 1. Dense ceiling calls (label-free)

- **Settings (ceiling v2's chosen three):** all with the shift off, δ 0.10, P_L 75, m1 0.2, bright bands + steps:
  - **A** = P_H 90, m2 0.1, r_g 1.5 (sh0_rs-_d0.1_L75_H90_a0.2_b0.1_g1.5_bs);
  - **B** = P_H 90, m2 0.2, r_g 1.3 (sh0_rs-_d0.1_L75_H90_a0.2_b0.2_g1.3_bs);
  - **C** = P_H 95, m2 0.1, r_g 1.3 (sh0_rs-_d0.1_L75_H95_a0.2_b0.1_g1.3_bs).
- **Centres:** every Sobel-base k = 7 edge centre (shadow_isd.edge_centres on the k = 7 |v| and e_angle: the local
  maxima of |v| along e).
- **Calls:** ceiling2_run.point_quantities and calls_for (ceiling v2's one code path), at every centre.
- **Stored per centre:** row, col, the three calls, the class on b(t), β, polarity, W, W censored, t_lo, t_hi, levels
  valid, r, the k = 7 e_angle, pool size.
- **Implementation gate:** at every pair point (at7) that is itself an edge centre, the dense calls equal ceiling v2's
  stored Stage 1 calls (calls.npy) for A, B and C. The share of pair points that are centres is reported.

### 2. Contours and contour voting (label-free)

- **Nodes:** the k = 7 edge centres of item 1. θ = the k = 7 e_angle at the centre; orientation differences are taken
  mod π.
- **Links** (two centres p, q):
  - **8-adjacent** (Chebyshev distance 1): linked iff |θ_p − θ_q| ≤ ω.
  - **Gap** (Chebyshev distance 2 to g + 1, i.e. up to g pixels missing): linked iff |θ_p − θ_q| ≤ ω and the direction
    of q − p lies within ω of the tangent (θ + 90°) at p and at q. The direction test keeps the two parallel edges of a
    thin band, a few pixels apart along e, from being bridged.
  - g = 0 → 8-adjacent links only.
- **Contour:** a connected component of this graph (numpy union-find; a contour may branch). Its **length** is its number
  of centres (pixels).
- **Voting:** a contour of length ≥ L_c is material iff the share of its centres called material by the ceiling
  setting is ≥ v. The share's denominator is all its centres (any call). A material contour is material as a whole,
  uncalled centres included. Contours shorter than L_c are never material.
- **Voted mask C** = the centres of the material contours (single pixels).
- **Grid (owner):** ceiling setting {A, B, C} × ω {20°, 40°} × g {0, 2} px × v {0.3, 0.5} × L_c {10, 20} px = **48
  settings**, ids `<A|B|C>_w<ω>_g<g>_v<v>_L<L_c>`.
- **Label-free statistics per (ω, g):** contours per image; length distribution; share of centres on contours of length
  ≥ 10 and ≥ 20. Per setting: |C| per image (median), material contours per image.
- **Written and hashed (manifest) before the pair readouts.**

### 3. Stage 1: pair readouts (labelled; all 48 settings)

- **Pairs:** annotations-v1.1, types i, m and b, all 80 images; x = at7 of illumination_edge/outputs/sobel_base/pairs.jsonl.
- **Pair call:** material iff a pixel of the voted mask C lies within 2 px (Euclidean, pixel centres) of x. The same
  rule is used for every mask-based row below.
- **Missed m pairs:** m pairs relaxed by the discrete candidate (veto_w8_stageA; thin_veto pairs.jsonl), as ceiling v2.
- **Readouts per setting and scope:** missed m caught; all m caught; i called material; b called material (separately);
  the share of pair points with no centre within 2 px (per type).
- **Reference rows (information, same tables):**
  - ceiling v2's point calls at x for A, B and C (stored calls.npy);
  - the raw dense calls (every called centre, no contour) with the 2 px rule;
  - ceiling v2's ridge masks (L 10, L 20) with the 2 px rule.
- **Train score** = missed m caught − i called (equal weight).
- **Top three:** the three highest train scores; ties go to the larger caught share, then grid order. Their val without 084
  numbers are reported, val with 084 beside.
- **Scopes:** train; **val without 084 (decision)**; val with 084; the 42; the 38; glossy; not glossy.

### 4. Stage 2a: dense subtraction (top three)

- m1' = m1_cand ∪ C, with m1_cand the discrete candidate's released material (tolerance 4 px, cap, stage-A veto w 8:
  thin_veto masks veto_w8_stageA). The veto is not applied to C (as ceiling v2).
- illum = raw & ~(dist_to(m1') ≤ 4) (common.dist_to; raw = the step-6 raw illumination edges).
- **Gate:** with C empty this reproduces the candidate's illum on all 80.
- **Masks (C, m1', illum) are written and hashed before any readout.**
- **Readouts against the discrete candidate** (pair rule near_segment, centre, as the candidate's readouts): Δ i recall,
  Δ m false relaxation, net = Δ i recall − Δ m false relaxation, paired CIs.
- **Thin-shadow i pairs erased:** of the thin-shadow i pairs (β ≥ 0.5 and W ≤ 10 at the argmax; edge_profile_v2) relaxed
  by the candidate, the share no longer relaxed, with a CI.
- **Mask sizes:** |C| and illum pixels removed per image (median).
- **Holds:** net > 0 on val without 084 with the CI excluding 0.

### 5. Stripe filling and regions (top three × A_s)

#### 5a. Stripes (label-free)

- **Stripe contours:** material contours (item 2) on which bright bands (class bright band on b(t): β ≥ 0.5, polarity +1)
  make up at least half of the called centres.
- **Fill:** at every bright-band centre of a stripe contour with W finite, not censored, and the band within 2 px of the
  centre (t_lo − 2 ≤ 0 ≤ t_hi + 2): the pixels x + t·e for t ∈ [t_lo, t_hi] in steps of 0.5 px, rounded to the nearest
  pixel (e = (cos, sin) of the k = 7 e_angle; the band's two edges along e from the edge-profile sampler).
- **Per contour:** the union of its fills, closed (cv2.morphologyEx MORPH_CLOSE, 3 × 3 ellipse) and with its holes
  filled (outer contours drawn filled). The first and last cross segments cap the two ends, so the strip is a closed
  region.
- **Stripe mask:** the union over stripe contours. Its 8-connected components of area ≥ A_s are the **stripe regions**.
- **Grid:** A_s ∈ {50, 200} px.

#### 5b. Region arms

- **Base:** the region candidate (α rule + depth_edges_bound_regions at its default: the combined-region arm's work
  folders and depth-on configs, bundles bundle_depth_default).
- **Registered arm** `<setting>__As<A_s>`: the region candidate rebuilt with C OR-ed into the occlusion mask
  pipeline.region_inputs hands the builder (in process, bundle-only, as ceiling v2), then the stripe regions carved out:
  each stripe region gets a new label of its own; the rest of every region keeps its label (a region cut by a stripe
  stays one region).
- **Information arms** (not eligible for the gate): `<setting>__Conly` (the rebuild with C, no stripes) and
  `<setting>__Sonly_As<A_s>` (stripes carved into the unrebuilt candidate).
- **Linking on top:** the tier-2 linking winner of branch A, c0.06_bnone_tnone_ave_a200 (δχ 0.06, no b term, no texture
  term, average linkage, A_min 200; edge_pipeline/material_linking.py v1.0), applied to each arm's region map.
  - **Cannot-link rule** {off, on}. On: in the normalised distance matrix, every pair of a stripe region and a non-stripe
    region is set to 1000 before the linkage, so a stripe region may link only to other stripe regions. Off: the winner
    unchanged. For arms without stripes the rule has no effect and only off is run.
  - **Parity gate:** linking the region candidate with the rule off reproduces branch A's stored winner groups
    (groups/map/<stem>/groups.npz) on all 80; the readouts of "candidate + linking" on train equal branch A's.
- **References:** the region candidate (unlinked) and the region candidate + linking (the winner).
- **Timing:** one rebuild is timed first. If the region stage (rebuilds, carving and linking) is estimated over 2 hours at
  4 workers, only A_s 200 is run, and this is said.
- **Region maps and linked groups are written and hashed before any readout.**
- **Readouts** (as the region sweep; same-region test = the most frequent label in each patch, ties to the smaller
  label, on the arm's region or group map):
  - m and b separated; i, lit-lit, dark-dark and same-material together; median regions (and groups) per image; median
    stripe regions per image;
  - net = Δ m separated + Δ i together, with paired CIs:
    - unlinked arms against the region candidate;
    - linked arms against the region candidate + linking (and, as information, against the region candidate);
  - linking's score (Δ same-material together + Δ (m + b) separated), information.
  - Scopes as item 3.

### 6. Gate (fixed now)

- **Region route:** among the 12 registered linked arms (3 settings × A_s × cannot-link), the one with the highest train
  net against the region candidate + linking (ties: grid order). It passes if its net on val without 084 is > 0 with the
  CI excluding 0.
- **Subtraction route:** among the three subtraction masks, the one with the highest train net against the discrete
  candidate. It passes if its net on val without 084 is > 0 with the CI excluding 0.
- **A setting passes** if either route passes.
- **If one passes:**
  - write its region bundles (the chosen region arm of that contour setting, linked, cannot-link as chosen; if only the
    subtraction route passes, the region arm of the same contour setting with the highest train net) for all 80 train +
    val images, in the format of the linking winner bundles (readable by training.matinputs.read; group_ids =
    linked groups, region/groups, region/link_table, meta.groups.linking, plus meta.groups.stripes for the carving), and,
    if the subtraction route passed, its material mask bundles (C, m1', illum per image);
  - a SHA-256 manifest of the bundles, pinned in DECISIONS.md;
  - copy them to <Project>/pipeline_study/bundles/ceiling_contour__all80/ and write
    <Project>/pipeline_study/ready/ceiling_contour__all80.json listing the manifest, the route(s) passed, the setting
    and the commit, so the GPU study can add it to Stage 4.
- **If none passes:** no bundles; the closest setting (the highest val without 084 net among the routes' train choices) is
  reported.

### 7. Spot checks

- **Pairs:**
  - 075 painted lines t=1794166422173 and t=1794166444532: called (top three), stripe filled, and same region or split,
    unlinked and linked (cannot-link off and on);
  - 075 postbox t=1794171635191 and t=1794171617879; 070 under the car t=1794165897383;
  - 084 "wall cast shadow" i pairs (SBR.group_of): calls and same-region shares;
  - the five i pairs most often called material across the top three (ranked by the number of top-three settings calling
    them, then by the contour's called share at the first setting, descending, then annotation order).
- **Crops** (160 × 160 px around the pair, at the first top setting and A_s 200 unless the chosen region arm differs):
  the image with all contours of length ≥ L_c (grey), material contours (red), stripe regions (cyan tint) and the pair;
  the region map of the candidate and of the arm; the group maps with linking (cannot-link off and on).
- **The five i pairs:** also a profile plot at x: b(t), the reference window(s), P_L(reference), median bright level,
  P_L(pool) − m1 and P_H(pool) + m2 for the setting's ceiling rule.

## Phase 8a (parallel): Part A, region builder v2 (registered 2026-11-28, before any Part A run)

Owner-approved parallel scope, branch prep-8a, CPU only. Train + val only (split100; the test split is refused). Phase 7d
outputs are never read. Nothing is selected or adopted: the loss-level selection comes after Phase 7d.

- **Coverage rule (v2; the only change from spec v1):**
  - A pixel p of Γ_uv is covered iff some node with p_mat ≥ 0.5 (final pass-1 graph) lies within r_b = 2 px of p
    (Euclidean; the disk that dist_to ≤ 2 reaches), and the angle between that node's material-contour orientation and
    Γ_uv's local tangent at p is ≤ θ_tol.
  - Node orientation: export_fields mat.fine_theta is the fine pass's winning edge-normal angle t, in (x = col,
    y = row). The contour runs at t + 90°. Angles are between lines, folded to [0°, 90°]. t is quantised to 8
    orientations (22.5° apart), so a node's orientation error is up to 11.25°.
  - Γ_uv's local tangent at p: the principal axis (PCA) of the Γ_uv pixels of the same pair (u, v) within ± 3 px
    (Chebyshev) of p. Where it is undefined (fewer than 2 pixels, or an isotropic spread), the v1 rule applies at p.
  - Everything else is spec v1: S1 units (h 0.5 caches), Γ_uv construction, keep_split (covered ≥ L_min or
    covered / |Γ_uv| ≥ φ), the S2 merge, the masks.
- **Grid:** θ_tol ∈ {20°, 30°, 45°} × L_min ∈ {8, 16}, with φ 0.5 and h 0.5: 6 configs, each in 3 arms
  (working_default, working_default_nolap, illum_only): 18 configs, `edge_pipeline/configs/phase8a/`.
- **Population:** v1.1 i / b / m pairs with the Phase 4b descriptors (outputs/phase4b/labels.json); the 42 and the 38
  reported separately.
- **Reported per config, regions v1 (h 0.5, L_min 8, φ 0.5) alongside:**
  - False merges (spec v1 gate definitions): m + b, m, b, and m and b each by Study 1 class (lightness-like /
    chromatic / unclassified).
  - i splits, with the Phase 5 causes (a)–(d) (METRICS.md "Phase 5 additions": segment crossings, first applicable
    cause, a > b > c > d). These are not the Phase 7d merge_log causes.
  - Regions per image (median, q10, q90, range), the largest region's share, keep_split and merge-log counts.
  - Coverage (an end's centre pixel in the band, small, sky mask, or any).
  - Label-free: Γ pixels covered under v2 as a share of those covered under the v1 rule.
  - |s(4)|-weighted (primary) and unweighted ratio-of-sums, 95% image-bootstrap CIs (harness.boot_index). Paired
    Δ (v2 − v1) with paired CIs, descriptive only.
- **Bundle gate (18 configs × 80 images; new folder outputs/phase8a/bundles/<config>/):**
  - round trip through bundle_reader (content hash; env_hash = env.lock);
  - determinism: a second process pool writes identical content hashes;
  - every non-region array (all npz keys except group_ids and region/*) byte-identical to the same arm's v1 bundle,
    and region/s1_units identical too;
  - every meta field equal except content_hash, created, groups, region and provenance. Within provenance, only the
    config name, hash and payload and the regions.builder component may differ;
  - the region content hash equals the evaluation run's for the same config and image, and is the same across the three
    arms; the 18 config hashes are distinct and differ from every v1 hash.

## Phase 8a (parallel): Part B, linking prototype (registered 2026-11-28, before any Part B run)

Build step 8, phases 3–4. CPU only. The 60 train images select and the 20 val images confirm (split100). The test
split is refused. Phase 7d outputs are never read. Groups are written per config (outputs/phase8a/linking/<config>/);
no bundle is written. Implementation: `edge_pipeline/edge_pipeline/linking.py`, `tools/phase8a_linking.py`.

- **Nodes:** the S1 units of regions v1 (h 0.5 caches; equal to the v1 bundles' region/s1_units, checked per image).
  - A unit is linkable iff its area is ≥ A_min (0.05% of the image) and its core statistic and texture energy exist.
  - Every other unit is a singleton group.
- **Link distance** between linkable units:
  - **D_mu:** the shared ISD-aware level distance, i.e. regions.region_distance (the S2 merge's function) on the units'
    robust statistics (median core log-RGB, median core ISD, core covariance and noise).
  - **D_tg (texture on; OPEN item, my proposal):**
    - Tg_u is the median, over the unit's core pixels with 4 valid neighbours, of ‖P⊥_n ∇ℓ‖². ∇ℓ is the central
      differences of log-RGB in x and y, and P⊥_n removes the component along the pixel's unit ISD.
    - D_tg = ½·|ln((Tg_u/4 + f²)/(Tg_v/4 + f²))|, f = 0.03.
  - **Combined:** d = hypot(D_mu, D_tg) with texture on; d = D_mu with texture off.
- **Linkage:** hierarchical clustering (scipy), average or complete (never single), cut at d ≤ t.
- **Grid:** t ∈ {0.5, 0.75, 1.0, 1.5, 2.0} (threshold units; 2.0 is the S2 appearance veto) × linkage {average,
  complete} × texture {off, on}: 20 configs.
- **S2 mapping (OPEN item, my lean, the owner's):**
  - An S2 region of regions v1 joins a unit group g iff the units of g cover ≥ 50% of the region's core area (the
    units' core pixel counts), g has more than one unit, and no other group reaches 50%.
  - Otherwise the region stays a singleton. Regions joined to the same g form one S2 group.
- **Pairs:**
  - v1.1 i / b / m with the Phase 4b descriptors (w4 = |s(4)|).
  - v1.1 d pairs, all confidences, kind by the grader's rule (metrics/core/pair_metrics.kind_of): d_R = material same;
    d_L = material different with illumination same. Other d pairs are dropped. d pairs have no w4, so they are
    unweighted.
  - Each end maps to a unit and to an S2 region by patch majority (region_eval.end_label).
  - Study 1 class (labels.angle_classes) for m, b and d pairs. For a d pair, the ISD is taken at the segment
    midpoint, as for every pair.
- **Rates** (unit level unless stated; ratio of sums over images; 95% image-bootstrap CIs, harness.boot_index, per
  split):
  - d_R recall: d_R pairs with ends in different units whose two units are in one group. Unweighted.
  - d_L false-link rate: the same on d_L pairs. Unweighted.
  - m false-link rate: the same on m pairs, |s(4)|-weighted (unweighted alongside).
  - Split-i recovery: i pairs split by regions v1 (end regions differ) whose end regions are in one S2 group.
    |s(4)|-weighted (unweighted alongside).
  - Also reported:
    - m and d_L false links and d_R recall by Study 1 class (lightness-like vs chromatic: the ISD-near-grey blind
      spot);
    - b false links;
    - at the S2-group level: the share of d_R / d_L / m pairs in one group, and the share joined by linking among
      pairs whose end regions differ;
    - the share of pairs with an end unit below A_min;
    - group counts.
- **Selection** (the 60 train images, point estimates):
  - Admissible iff the m false-link rate (weighted) ≤ 0.05 and the d_L false-link rate ≤ 0.05.
  - Among admissible configs, the highest d_R recall.
  - Ties go to the higher split-i recovery (weighted), then the smaller t, then complete over average, then texture
    on.
  - If no config is admissible, nothing is selected and the table is reported.
- **Confirmation:** the same rates with CIs on the 20 val images, for every config, the pick marked. Descriptive (no
  pass / fail bound was set).

## Phase 8b (parallel): Parts T, S, G and L (registered 2026-11-28, before any Phase 8b run)

Branch prep-8b. CPU only. Train + val only (split100; the test split is refused). Phase 7d outputs are never read.
Nothing is adopted; selection by loss-level Split comes after Phase 7d.

**Common to all parts:**
- **Pairs:** v1.1 i / b / m with the Phase 4b descriptors (|s(4)| = w4). Parts L and S also use the v1.1 d pairs:
  d_R / d_L by the grader's kind rule, unweighted.
- **Classes:** the Study 1 class (labels.angle_classes) for every pair.
- **Pair end → region:** patch majority (region_eval.end_label).
- **Rates:** |s(4)|-weighted (primary) and unweighted ratio of sums, with 95% image-bootstrap CIs (harness.boot_index).
  The 42 and the 38 are reported separately; the 60 train and 20 val images where stated.
- **Tools:** `tools/phase8b_regions.py` (T, S, G) and `tools/phase8b_linking.py` (L).

### Part T: tracing the i splits of regions v1 (`edge_pipeline/split_trace.py`)

- **Crossings:** per split i pair, the A–B segment is sampled every 0.5 px, as Phase 5. Each S2 label change is a
  crossing between final regions R1 ≠ R2, with units (u_c, v_c) on either side.
- **Refusals:** the merge log is replayed (union-find over unit ids). For a crossing, its refusals are the log rows
  whose two representatives lie in R1 and R2 at the end. For each refusal, the record holds:
  - the outcome;
  - the blocking cannot-links: the keep_split unit pairs between the two regions' members at that step, each with its
    covered length.
- **Direct:** (u_c, v_c) itself is keep_split. **Inherited:** R1 and R2 are blocked only by keep_split pairs between
  other member units, off the crossing.
- **False merge involved:** R1 or R2 contains an annotated m or b pair with both ends in it; also recorded is whether
  that pair is lightness-like.
- **Distance:** from the i pair's edge point (A + edge_pos along the segment) to the nearest covered Γ pixel of a
  blocking pair, in px.
- **Straddle:** u_c or v_c holds ≥ 5 material-node pixels (p_mat ≥ 0.5) farther than r_b = 2 px from its own boundary
  crack.
- **Class of a crossing** (the first that applies):
  - **a:** Phase 5 (a): (u_c, v_c) keep_split, a node within r_b + 1 of the crossing, and the crossing within 2 + r_b of
    edge_pos;
  - **b3:** direct, with a straddling unit;
  - **b4:** direct, no straddle;
  - **b1:** inherited, with a false merge involved;
  - **b2:** inherited, no false merge;
  - **c:** the final-state D(R1, R2) > the veto threshold;
  - **d:** none of these.
  - a + b1–b4 + c + d is Phase 5's a + b + c + d exactly.
- **Pair class:** the highest-priority crossing, in the order a, b3, b4, b1, b2, c, d. No crossing gives d.
- **Consistency:** the last refusal's outcome must be cannot-link for a and b1–b4, the veto for c, and none for d.
  Mismatches are counted.
- **Reported:** each class's share of all i pairs (weighted, with CIs) and counts; per class, quartiles of the
  blocking covered length and the contour distance, and the counts of direct, false-merge (lightness-like) and
  straddle; 3 examples per class (the largest w4: stem, A and B coordinates, the crossing pixel).

### Part S: the lightness blind spot

- **Per-image ISD angle from grey:** the median over pixels of angle(isd_p, (1, 1, 1)/√3), from the
  working_default_regions_v1 bundle isd. All 80 train + val images.
- **Near grey:** the median angle ≤ 10°. Reported: the share of images near grey (all 80, the 42, the 38, train, val)
  and the angle quantiles.
- **For lightness-like errors**, the share in near-grey images (weight and count), and the lightness-like error rate
  inside each image group:
  - region false merges of regions v1 (m and b; the Phase 8a Part A records);
  - relaxed m pairs under the combined metric (the confusion_long pass / fail cell, wrel_long, on the bundle w), per
    arm (working_default, working_default_nolap, illum_only, regions v1 bundles);
  - the Phase 8a linking false links: m and d_L pairs with ends in different units, linked at the unit level, per 8a
    config (unweighted).

### Part G: builder v3, cost-based S2 merging (`regions.merge_gaec`; S1 unchanged)

- **Edge weights** on the RAG of the S1 units, per adjacent pair (u, v):
  - A_uv = (|Γ_uv| − covered_uv) · s_uv, with s_uv = max(0, 1 − d_uv / lo), d_uv = regions.region_distance on the
    units' statistics, and lo = 2.0 (the veto threshold);
  - R_uv = covered_uv, v1's coverage rule;
  - net cost c_uv = A_uv − β·R_uv.
- **Merge:** greedy additive edge contraction. Repeatedly contract the edge with the largest positive c (ties: smaller
  region ids). A merged region's edges to a common neighbour sum their A and R. Stop when no c > 0.
  - s is fixed per unit pair: no recomputation on merged regions.
  - No cannot-links and no appearance veto.
- **Grid:** β ∈ {0.5, 1, 2, 4, 8}, × 3 arms = 15 configs (`configs/phase8b/`; source region_builder_v3).
- **Reported per β, on the 42 and the 38, against v1:**
  - false merges (m + b, m, b, and m and b by class);
  - i splits re-classified with Part T's classes. For v3, the blocking edges are the unit edges between R1 and R2 with
    covered > 0 (the repulsion):
    - a / b3 / b4 / b1 / b2 as in T;
    - c: adjacent, no covered edge (the attraction is 0);
    - d: not adjacent;
  - regions per image;
  - paired Δ (v3 − v1) with CIs. Descriptive; no selection.
- **Bundles:** β × 3 arms × 80 in `outputs/phase8b/bundles/<config>/`, gated as Phase 8a Part A:
  - round trip through bundle_reader, and determinism by a second pool;
  - every non-region array byte-identical to the arm's v1 bundle, and s1_units identical;
  - meta and provenance differ only in the allowed fields;
  - the region hash equals the evaluation run's, and is the same across arms;
  - 15 distinct config hashes.
- **Conditional:** if Part T's b3 share exceeds 0.05 of i weight on either set, S1 is also evaluated with a 4 px minimum
  marker area (h 0.5) under v1's S2 rule.
  - The new S1 caches go to outputs/phase8b/s1/, written by tools/s1_worker.py in the edges env.
  - Region-level metrics only (Part A's forms and Part T's classes); no bundles.

### Part L: lighting-safe linking (`linking.lsafe_distance`, `region_links`, `guarded_groups`)

- **Nodes:** the S1 units of regions v1. Each linkable unit (area ≥ A_min, with a core statistic and a texture energy)
  has:
  - a robust level (median core log-RGB);
  - an ISD (median core n);
  - the 8a texture energy Tg.
  - For a pair, n̄ = unit(isd_u + isd_w).
- **Link test** (same light, same material; units at any distance), with Δ = level_u − level_w. All three hold:
  - |Δ·n̄| ≤ δ∥;
  - D_mu ≤ τ_c, where D_mu is regions.region_distance, the shared D_mu-form chroma distance;
  - the 8a texture match passes: D_tg ≤ τ_c, in the same detector units as D_mu (my choice; the 8a form has no
    separate threshold).
  - Equivalently, d = max(|Δ·n̄|/δ∥, D_mu/τ_c, D_tg/τ_c) ≤ 1.
- **Unit groups:** average or complete linkage (never single) on d, cut at 1. Units below A_min are not linked.
- **Region-level groups:**
  - A unit link is a linkable pair (u, w) in different S2 regions, in one unit group, with d ≤ 1.
  - Two S2 regions are linked if at least k distinct unit links connect them.
  - Groups are the connected components of the region-link graph, built by adding links in order (more unit links
    first, then region ids).
  - **Guard:** a link is skipped if its union would put in one group two regions sharing a direct covered material
    boundary, i.e. a keep_split unit edge (v1 rule) between them.
- **Grid:** δ∥ ∈ {0.05, 0.1, 0.2} × τ_c ∈ {2 (lo), 1 (lo/2)} × linkage {average, complete} × k ∈ {1, 2}, texture on:
  24 configs.
- **Metrics** (region level; pairs whose ends lie in different S2 regions):
  - recovery: S2-split i pairs whose two regions are in one group (weighted primary, unweighted);
  - link-induced false links: m pairs (weighted and unweighted) and d_L pairs (count and rate) whose regions are in one
    group;
  - the pooled false-link rate on m ∪ d_L (unweighted counts);
  - d_R recall (unweighted);
  - lightness-like and chromatic pairs separately throughout (recovery, m, d_L, d_R);
  - b false links (weighted), for information.
- **Selection** (the 60 train images, point estimates):
  - admissible iff the pooled false-link rate ≤ 0.05 and d_L false links ≤ 2 (count);
  - the highest weighted recovery;
  - ties go to the higher d_R recall, then the smaller δ∥, the smaller τ_c, complete, and the larger k;
  - none admissible: nothing is selected.
- **Confirmation:** the same rates with CIs on the 20 val images, for every config.
- **Outputs:** groups per config in `outputs/phase8b/linking/<config>/` (unit_group, region_group); no bundles.

## Phase 8c (parallel): colour-blind cues for lightness edges (registered 2026-11-28, before the first labelled computation)

Sizing only. No resolver is built, and nothing is selected for adoption. Branch prep-8c. CPU only. Train + val only
(split100; the test split is refused). The 42 and the 38 are reported separately. Phase 7d outputs are never read.

Code: `edge_pipeline/edge_pipeline/cues.py` and `tools/phase8c_cues.py`. Every feature is label-free, computed from:
- the export_fields caches: step.raw, step.abs_s2 / s4 / s8, step.dlogrgb4, mat.edges_h29;
- geom_v1_1: n_hat, normal_valid;
- the working_default_regions_v1 bundle: isd, and region/s2 for the reach only;
- the image (the frozen common.load_rgb / log_rgb / valid_mask).

Labels decide only the pair positions (the pair geometry, as in every earlier phase) and the evaluation.

**Pairs:**
- Targets: lightness-like m pairs (Study 1 class, labels.angle_classes). Controls: i pairs. For reference: b pairs and
  chromatic m pairs.
- v1.1 pairs with the Phase 4b descriptors (outputs/phase4b/labels.json: geometry, edge_pos, w4).
- **Per pair:**
  - the patch medians of log-RGB (annotate_pairs.patch_stats, as the pair code);
  - the dark side is the end with the lower mean patch log-RGB;
  - Δ = dark − bright;
  - n̄ = unit(n_A/‖n_A‖ + n_B/‖n_B‖), with n_A and n_B the patch medians of the bundle isd (as Phase 7d's
    representability);
  - s∥ = Δ·n̄;
  - the per-pair ISD angle from grey = angle(n̄, (1, 1, 1)/√3).
- A pair whose patches have no valid pixel is invalid (no feature).

**Step contours (R, X):**
- 8-connected components of step.raw with ≥ 16 px.
- Pixel along-n step: s∥_p = −step.dlogrgb4_p · isd_p. dlogrgb4 is the σ-4 log-RGB step, bright minus dark, so
  s∥_p < 0 is a darkening step along n.
- A contour's value is the median of s∥_p over its pixels, with its pixel count as its weight.

**Cue R, shadow-ratio consistency:**
- **R1, the image's shadow mode:** over the darkening contours (median s∥ < 0), the argmax of a Gaussian KDE.
  - Bandwidth 0.05 log units, on a 0.002 grid, weighted by contour length.
  - Robust spread = 1.4826 × the weighted median |x − mode|.
  - Undefined with fewer than 3 contours.
- **R2, orientation groups:** the DA3 normals (geom n_hat where normal_valid, network resolution) are clustered by a
  deterministic spherical k-means, K ∈ {1, 3, 5}.
  - Initialisation: the normalised mean, then repeatedly the point least similar to the current centres. 30
    assign / update rounds.
  - The group map is nearest-upsampled to full resolution.
  - A contour's group is the majority group at its pixels' dark-side points: 8 px (2σ at σ 4) down the gradient of
    L₄ = importance.smooth(importance.lum(img), 4).
  - Each group has its own mode, as R1, over its contours.
  - A pair's group is the majority valid group over its dark patch. It takes that group's mode, or the image mode if
    the group's mode is undefined or the patch has no valid normal.
- **Feature:** |s∥ − mode|, raw (R_raw_K), and divided by the robust spread floored at 0.05 (R_norm_K).
  - The floor equals the KDE bandwidth. It was set label-free: a 3-contour group gave a spread of 0.003.
- **R3, the brightness bound:**
  - anchor = the 99.5th percentile of log-RGB·n̄ over the image's valid pixels (all channels in (0, 65000));
  - flag = (dark patch median · n̄ + |mode|) > anchor;
  - primary at K = 1 (the image mode); also reported at K = 3 and 5 with the pair's group mode;
  - reported as flag rates on targets and controls (the binary score's recall and false-positive rate).

**Cue P, profile width:**
- The edge point is A + edge_pos along the A–B segment.
- Taken over the step.raw pixels within 3 px (Euclidean) of it:
  - p_r82 = median(|s(8)| / |s(2)|) and p_r42 = median(|s(4)| / |s(2)|), with |s(2)| floored at 1e-6;
  - p_peak = the σ ∈ {2, 4, 8} with the largest median |s(σ)|.
- No such pixel: missing.

**Cue X, X-junction ratio preservation:**
- **A crossing** of a step contour: an 8-connected run of ≤ 8 of its pixels lying within 1 px of an H29 material pixel
  (mat.edges_h29 dilated by 3 × 3).
- **Its two sides:**
  - the 4-connected components of the non-material pixels within ± 10 px of the run's centroid;
  - the side pixels are the contour's own non-material pixels 3–8 px (Euclidean) from the centroid;
  - the two components holding the most side pixels, each with ≥ 2, are sides A and B.
- **Crossing value:** |median s∥ over side A − median s∥ over side B|.
- **Contour value:** the median over its valid crossings.
- **A pair** takes the value of the step contour that holds the majority of its P pixels. "Not covered" if it has
  none.

**Score signs** (registered before any evaluation; a higher score means "target"):
- R (raw, norm, R3) and X: + (a larger deviation from the shadow mode, or a ratio not preserved, means material);
- P (p_r82, p_r42, p_peak): − (a material edge is sharper than a penumbra).

**Evaluation:**
- **AUC** = P(target score > control score) + ½ P(tie), over the pairs where the feature exists.
  - Unweighted is primary; the |s(4)|-weighted version (products of w4) is reported alongside.
  - 95% image-bootstrap CIs: harness.boot_index, 2000 draws over the set's images.
- **Coverage:** the share of targets and of controls with the feature.
- **Recall at control FPR f ∈ {0.05, 0.10}:**
  - threshold = the (1 − f) quantile of the control scores; recall = the share of targets scoring above it;
  - the realised FPR is reported. For binary scores it can differ from f.
- **Splits:** by per-pair ISD angle from grey (< 5°, 5–10°, ≥ 10°) and by glossy_pool (split100) vs non-glossy.
- **b and chromatic m:** AUC against the controls, and the share above the target thresholds.
- **Potential reach,** at each threshold:
  - the |s(4)|-weighted share of lightness-like region false merges (lightness-like m pairs with both ends in one
    regions-v1 region) that the cue flags;
  - the |s(4)|-weighted share of Part T's b1 splits (the 8b trace records) whose defining m pair is flagged. A
    defining m pair is any m pair, of either class, falsely merged inside R1 or R2. A b1 split whose false merge
    involves only b pairs counts as not reached.
  - The share of b1 splits that have a defining m pair at all is the ceiling.

**Combination:**
- **Features:** the 11 signed scores above (R_raw and R_norm at K 1, 3, 5; R3 at K 1; p_r82, p_r42, p_peak; X). Each is
  standardised by its training mean and SD over non-missing values, with 0 where missing. Three missing indicators
  are added: R (no image mode), P and X.
- **Fit:** logistic regression with L2 on the weights, C = 1: minimise Σ log-loss + ‖w‖²/(2C), intercept unpenalised,
  scipy L-BFGS. Unweighted, on targets (y = 1) and controls (y = 0).
- **Folds:** 5-fold cross-validation by image on the 60 train images. Folds come from a rng(0) permutation of the
  sorted train stems, fold = position mod 5; standardisation is refit inside each fold.
- **Out-of-fold scores** give the train report. The model refit on all 60 scores the 20 val images.
- **Reported:** train (out of fold), val, and the 42 and the 38 (mixed out-of-fold and held-out scores, labelled as
  such); the same metrics as each cue; the final weights.

## Phase 8d (parallel): Part Q diagnostics and region builder v4 variants (registered 2026-11-28, before the first labelled computation)

Revised scope. Branch prep-8d from prep-8c HEAD. CPU only. Train + val only (split100; the test split is refused). The
42 and the 38 are reported separately. Phase 7d outputs are never read. Nothing is adopted; selection by loss-level
Split comes after Phase 7d.

Code: `edge_pipeline/regions_v4.py`, `cues.py` (Q2), `tools/phase8d.py`, `tools/s1_worker.py` (V1's optional τ_g).
Outputs: `edge_pipeline/outputs/phase8d_rev/`.

**Common to all parts:**
- Pairs: v1.1 i / b / m with the Phase 4b descriptors; Study 1 class per pair. d pairs are not used.
- Pair end → region and → unit: patch majority.
- Rates: |s(4)|-weighted (primary) and counts, with 95% image-bootstrap CIs (harness.boot_index).

### Q1, S1-level vs S2-level false merges

- Population: every m or b pair with both ends in one S2 region.
- **S1-level:** both ends in one S1 unit. **S2-level:** otherwise.
- Shares (weighted, with counts) by m, b, and m and b each by class; lightness-like and chromatic overall.
- On regions v1 (the working_default_regions_v1 bundles), and rerun on each variant, V1 included.

### Q2, shadow depth ρ at pair scale and R3′ (label-free features; labels only for the evaluation)

- **Contour points:** step contours are step.raw components with ≥ 16 px. Points are sampled greedily in raster order,
  every pair of kept points ≥ 8 px apart, and tagged with their contour.
- **Pair-scale step at a point:**
  - the pair code's own patch extraction (annotate_pairs.patch_stats, half-size 4: the descriptors' 9 × 9 patch);
  - patch centres 12 px either side along the L₄ = importance.smooth(importance.lum(img), 4) gradient;
  - dark = the lower mean; n̄ = unit(n_A/‖n_A‖ + n_B/‖n_B‖) from the bundle isd's patch medians;
  - s = (dark − bright)·n̄. Darkening points are s < 0.
- **ρ:** a 2-component 1-D Gaussian mixture by EM on the darkening depths. Means initialised at the 25th / 75th
  percentiles, variances var/2, weights ½; ≤ 500 iterations, 1e-10 log-likelihood tolerance; variance floor 1e-4.
  - ρ = the deeper component's mean.
  - **Degenerate** (n < 10, the deep component's weight < 0.1, or the means within 1e-3): ρ = the 90th percentile of the
    depth |s|, i.e. the 10th percentile of s. Undefined below 3 points.
  - **K = 1** is per image. **K = 3** uses the 8c spherical k-means groups of the DA3 normals: a point's group is at its
    dark patch centre, and a group's ρ needs ≥ 10 points, else the image ρ.
- **Per pair** (the pair code's patches, as 8c):
  - R3′ margin = dark·n̄ + |ρ| − anchor, with anchor = the 99.5th percentile of log-RGB·n̄ over valid pixels (all
    channels in (0, 65000)). Flag iff margin > 0;
  - depth match = |s∥ − ρ|;
  - K = 3 uses the group of the pair's dark patch (majority).
- **Reported** (targets = lightness-like m, controls = i; scores signed "higher = target" for both):
  - AUC with CIs;
  - recall at control FPR 0.01 / 0.02 / 0.05;
  - the R3′ flag rate on targets, controls, b and chromatic m;
  - AUC of b vs i and of chromatic m vs i.
- **The cache** (`rho/<stem>.npz / .json`) holds the points, depths, contours, ρ (K 1, K 3) and the anchor along the
  image's median ISD (`anchor_med`). V2 and V3 read it, SHA-checked.

### V1, S1 sensitivity

- f = max(D_fine/2, r₄/τ_step, g_L/τ_g). g_L is the gradient magnitude of the step detector's preprocessed log luma at
  σ = 1 (smooth_and_gradient; Sobel response / 8, in log units per px).
- τ_g ∈ {0.05, 0.10}. h 0.5, marker area 16, ridges as v1. S2 = v1's rule (L_min 8, φ 0.5, constrained merge).
- New S1 caches: outputs/phase8d_rev/s1_tg<τ_g>/, written by tools/s1_worker.py in the edges env. v1's caches and
  keys are unchanged: the key gains τ_g only when it is set.

### V2, evidence-tiered order and cycle repair (merge_rule tiered), on v1's S1 (V2₀) and on each V1 S1

- **Per unit edge:**
  - |Γ|, covered (v1 rule);
  - step-covered: Γ pixels within 2 px of a relaxed, unsuppressed illumination node, i.e. policy output `relaxed`;
  - the attraction A = (|Γ| − covered)·max(0, 1 − d/2) (v3's);
  - its Q2 points: darkening points within 4 px of its Γ;
  - P2: an H29 endpoint within 5 px of its Γ, with the contour's outward direction (8 px PCA) within 20° of Γ's PCA
    tangent;
  - the units' raw jump |Δ_raw·n̄|.
- **Tiers of a candidate** (adjacent regions), from the sums over its unit edges and the regions' robust levels:
  - tier 1: covered 0, step-covered 0 and |Δ_raw·n̄| ≤ 0.1; key |Δ_raw·n̄|;
  - tier 2: step-covered ≥ 0.5 of |Γ| and covered 0; key D_mu;
  - tier 3: otherwise; key |Δ_raw·n̄|.
  - Popped in (tier, key, unit ids) order and re-queued when a region changes.
- **On pop:** refused on a cannot-link (keep_split or added), vetoed if D_mu > 2.0, else merged. The tree edge is the
  candidate edge: the highest-attraction non-cannot-link unit edge between the regions.
- **Repair,** on every cannot-link refusal that has a candidate edge (x, y). "Inherited", my reading, is in DECISIONS.md.
  - Until no cannot-link (u, v) is left between reg(x) and reg(y), taken in unit-id order:
    - the cycle is the tree path x → u, (u, v), the tree path v → y, and (x, y);
    - its committed boundaries (the tree edges on the paths) are ranked;
    - the top one is undone (the region splits into two connected parts) and becomes a cannot-link.
  - **The ranking:**
    - **P1 protected:** the boundary's points have the same majority contour as another boundary on the cycle or the
      candidate edge, with median depths within 0.3. Never undone.
    - **Then lexicographic:** P2 first; P3 the larger |depth − ρ|, with ρ the image's (K 1) and depth the boundary's
      median point depth; for a boundary without points, its units' raw jump instead; P4 the smaller merge support (the
      attraction summed at merge time); then unit ids.
    - **"Decided by"** = the first criterion separating the top from the runner-up (P2 / P3 / P4), or "only".
  - If every boundary on a cycle is protected, the repair stops. When no cannot-link remains, the pair merges if
    D_mu ≤ 2.0.
  - A refusal whose boundary has no non-cannot-link edge is direct: no repair.
  - **Termination:** an undone boundary is a cannot-link for good, so it is undone at most once.

### V3, asymmetric merging at ambiguous step boundaries (V2 plus v3_delta_rho), on each V2

- A tier-2 candidate becomes a direct cannot-link (every unit edge between the two regions) if either holds:
  - its pooled point depth (the median of the points of all its unit edges) has |depth − ρ| > δ_ρ;
  - R3′ fires for it: dark.level·n̄ + |ρ| − anchor_med > 0, with dark the region of lower mean robust level,
    n̄ = unit(isd_1 + isd_2), and anchor_med Q2's anchor along the image's median ISD (one anchor per image).
- δ_ρ ∈ {0.5, 1.0}.

### Variants (11) and evaluation

- **Variants:** V1_tg0.05, V1_tg0.1; V2_s1v1, V2_tg0.05, V2_tg0.1; V3_{s1v1, tg0.05, tg0.1}_dr{0.5, 1}.
- **Per variant, against v1 and v3 at β 4** (rebuilt in the same run), on the 42 and the 38:
  - false merges (m + b, m by class, b) with paired Δ vs v1;
  - i splits by Part T class, final state, with added cannot-links counted as cannot-links;
  - **the Part T counterfactual:** of the i pairs split and classed in Phase 8b (trace records), the weighted share
    whose ends share a region under the variant, overall and by class;
  - Q1 shares;
  - regions per image (median, q10, q90), units per image, and the median per-image region-area quantiles (q10 / q25 /
    q50 / q75 / q90 / q99).
- **Repairs (V2, V3):**
  - attempted, completed, failed (all protected) and undone, by deciding class;
  - V3 conversions;
  - evaluation only: the share of undone boundaries (unit pairs) whose Γ is crossed by an annotated pair's A–B segment
    (consecutive samples in the two units), by an m or b pair (correct cuts) or by an i pair (wrong cuts), overall and
    by deciding class.

### Bundles

- Every variant × 3 arms × 80 in `outputs/phase8d_rev/bundles/<config>/` (33 distinct config hashes).
- **Gate:**
  - round trip through bundle_reader, with env_hash;
  - every non-region array byte-identical to the arm's v1 bundle;
  - meta and provenance equal except the allowed fields. For V1, the S1 cache inputs and the s1_worker component may
    differ;
  - regions identical across the three arms;
  - **determinism:** each bundle's region hash equals the one recomputed in the independent evaluation run. No second
    bundle set (the owner's rule from this phase on).

## Phase 8e (parallel): conservative regions, split-recovering linking, a combined score, sun feasibility (registered 2026-11-28, before the first labelled computation)

Branch prep-8e. CPU only. Train + val only; the 42 and the 38 are reported separately. Phase 7d outputs are never read.
Nothing is adopted; selection by loss-level Split comes after Phase 7d.

Code: `edge_pipeline/regions_v5.py`, `regions_v4.py` (Part B), `shadow_score.py` (Part C), `sun.py` (Part E),
`tools/phase8e.py`. Outputs: `edge_pipeline/outputs/phase8e/`.

**Common to all parts:**
- Names: shadow pairs = i, material = m, boundary = b, d_R / d_L as before.
- ρ = Q2's per-image shadow depth (K = 1, the phase8d_rev ρ cache, SHA-checked).
- **Candidate boundaries** (Parts A and C): unit edges with no material coverage (covered = 0) and step coverage
  ≥ 0.5 of |Γ| (Γ pixels within 2 px of a relaxed, unsuppressed illumination node).
- **Region-level evaluation** (Parts A, B, C), against v1 and v3 at β 4 (rebuilt in the same run):
  - false merges (m + b, m by class, b) with paired Δ vs v1 (also on lightness-like m);
  - shadow-pair splits by Part T class (final state; added keep-splits count as cannot-links). Inherited = b1 + b2,
    direct = a + b3 + b4, as shares of all i weight;
  - the share of the Phase 8b traced splits restored, by class;
  - regions per image and the area quantiles;
  - weighted rates with 95% image-bootstrap CIs.

### Part A: depth keep-split rule on regions v1

- **Rule:** a candidate boundary becomes a direct keep-split (an added cannot-link before v1's merge; order unchanged;
  no repair) if its contour-level depth d_c differs from ρ by more than δ.
  - The contour is the majority contour id of the Q2 darkening points within 4 px of the boundary's Γ.
  - d_c is the median depth of all that contour's darkening points.
  - No point within 4 px: the depth rule does not apply.
- **With the bound flags:** also if the corrected bound fires at unit level: the darker unit's robust level · n̄ + |ρ|
  − anchor_med > 0, with n̄ = unit(isd_u + isd_v) and anchor_med Q2's per-image anchor along the median ISD.
- **Grid:** δ ∈ {0.5, 0.75, 1.0} × bound {off, on}: 6 configs.
- **Bundles:** each config × 3 arms × 80.

### Part B: one restricted repair retry on regions v1

- **Base:** merge_rule tiered with order "v1": v1's ascending-D_mu order, refusals and veto. A label-free check on 2
  images, and a unit test, show it reproduces v1's regions exactly when repair is off.
- **Repair:** on a cannot-link refusal with a candidate edge, the conflict cycle is built as in Phase 8d V2.
  - Repair only if the cycle holds a boundary that continues an H29 contour (an endpoint within 5 px of its Γ, the
    contour's outward direction within 20° of Γ's tangent) and has step-covered or covered pixels. "Never undo a
    boundary with no step and no material evidence" is read that way.
  - Undo only one such boundary per repair. If several qualify: the largest |depth − ρ| (or the raw jump without
    points), then the smallest support, then unit ids.
  - The undone boundary becomes a cannot-link. The candidate merges if no cannot-link remains, else the refusal stays.
- **Keep criterion** (all 80 images pooled):
  - among the undone boundaries crossed by an annotated pair's segment, those crossed by material (m) pairs ≥ 2 × those
    crossed by shadow (i) pairs (and > 0);
  - the drop in inherited splits (b1 + b2, weighted share of i) exceeds the rise in direct splits (a + b3 + b4).
  - **Fail:** repair is recorded as dropped, and no bundles are written.
- **Reported:** Part A's evaluation, plus the repair counts and the crossing counts (m, b, i).

### Part C: combined shadow-vs-material score

- **Features** (label-free; shadow_score.py; for a pair from its patches and its crossing step contour, for a boundary
  from its Γ and its units):
  - **match:** |s − ρ|. s is the pair-scale along-n step: the pair's patch medians, or for a boundary the median of the
    Q2 darkening points within 4 px of Γ;
  - **margin:** dark·n̄ + |ρ| − anchor_med (the dark patch, or the darker unit's robust level);
  - **edge softness:** r42, r82 and peak σ, from the step pixels within 3 px of the edge point, or within 2 px of Γ;
  - **angle:** the ISD angle from grey;
  - **D:** the median mat.fine_D over the crossing contour (the step.raw contour, ≥ 16 px, holding most of those step
    pixels);
  - **dZ:** the median |geom.depth_dZ| (network resolution, nearest-upsampled) over that contour;
  - **length:** log(1 + the contour's pixel count);
  - **nostep:** 1 if there is no step pixel within 3 px of the edge point (pairs; always 0 for candidate boundaries).
- **Labels:** lightness-like m = 1, i = 0. Chromatic m and b are scored for reference (AUC against i).
- **Models:**
  - L2 logistic: standardised by training mean / SD over non-missing values, missing → 0, plus three missing
    indicators (match, softness, contour). C = 1.
  - Gradient-boosted trees (numpy): 100 trees, depth 3, learning rate 0.1, ≥ 20 per leaf, L2 leaf penalty 1, 32
    quantile bins. Missing → the training median, plus the same indicators.
  - No tuning.
- **Training:** 5-fold cross-validation by image on the 60 train images. Folds: a rng(0) permutation of the sorted
  train stems, fold = position mod 5. The out-of-fold scores give the train report; the model fit on all 60 scores
  val.
- **Reported:** AUC (95% image-bootstrap CIs), recall at shadow FPR 1 / 5 / 10%, and feature importances (the logistic
  |standardised weight|, the trees' gain share). For train (out of fold), val, the 42 and the 38.
- **Keep-split rule on regions v1:**
  - a candidate boundary becomes a direct keep-split if its score exceeds t;
  - t is the (1 − f) quantile of the out-of-fold train scores of the shadow pairs, f ∈ {0.01, 0.05};
  - a train image uses its out-of-fold fold model, a val image the full model;
  - the model is the one with the higher out-of-fold train AUC (ties → logistic).
  - Two configs; Part A's evaluation; bundles.

### Part D: ratio-gated linking

- **Nodes:** linkable S1 units (area ≥ A_min, statistics, the 8a texture energy). Robust level = median core log-RGB;
  ISD = median core isd.
- **Unit link:** d = max(D_mu/τ_c, D_tg/τ_c, min(|Δ·n̄|/0.1, |s − ρ|/δ_link)) ≤ 1, where:
  - D_mu is the shared ISD-aware chroma distance, and D_tg the 8a texture match;
  - Δ = level_u − level_w, n̄ = unit(isd_u + isd_w);
  - s = (darker − brighter)·n̄;
  - in words: texture and chroma match, and either the same light (|Δ·n̄| ≤ 0.1) or a lit–shadow pair whose step is
    within δ_link of ρ.
- **Unit groups:** average or complete linkage cut at 1 (never single).
- **Region groups:**
  - two S2 regions are linked when a unit link (one unit group, d ≤ 1) joins them;
  - groups are the connected components, with links added in order (more unit links first);
  - guard: no group holds two regions sharing a directly covered material boundary, i.e. a v1 keep_split unit edge
    between them (equivalently, no group holds two units sharing one). Part A's depth keep-splits are not part of the
    guard.
- **Grid:** δ_link ∈ {0.3, 0.5} × τ_c ∈ {2 (lo), 1 (lo/2)} × linkage {average, complete}, on three region bases: v1,
  Part A δ 0.5 and Part A δ 1.0 (no bound flags).
- **Metrics** (pairs whose ends lie in different S2 regions of the base):
  - recovery of split shadow pairs (weighted);
  - link-induced false links on m (weighted) and d_L (count, rate);
  - pooled false links on m ∪ d_L (unweighted);
  - d_R recall;
  - lightness-like and chromatic separately.
- **Selection per base** (train, point estimates):
  - admissible iff pooled false links ≤ 0.05 and d_L false links ≤ 2;
  - max recovery;
  - ties: d_R recall, smaller δ_link, smaller τ_c, complete.
  - Confirmed on val with CIs.
- **Bundles:** each base's pick × 3 arms × 80. The bundle group ids are the groups.
- **Determinism:** the region outputs, with groups, are recomputed in an independent pool.

### Part E: sun-direction feasibility (go / no-go)

- **Fit** (sun.py; network resolution of the DA3 maps):
  - y = log-RGB · n_med, with n_med the image's median bundle ISD and the image area-downsampled;
  - pixels: valid normal, non-sky and valid, inside v1 regions with ≥ 1% of the image area; at most 20,000 by regular
    stride;
  - model y = c_r + log(1 + k·max(0, n·s)), i.e. I ∝ R (E_sky + E_sun max(0, n·s));
  - grid: s on the upper hemisphere (up = −y; the normals' frame has y down, checked label-free on floors) in 2° steps
    of elevation and azimuth; k ∈ {0.5, 1, 2, 4, 8, 16, 32, 64}. 32 and 64 were added label-free: both smoke images
    hit 16.
  - Fit quality: R²_gain = 1 − SSE / SSE_null (region means alone).
  - **A fit fails** if R²_gain < 0.05, or with < 2,000 pixels or no large region.
- **Early stop:** if fits fail on more than half of the 80 images, the verdict is "no-go" and nothing more runs.
- **Cast shadows:**
  - back-project D with the stage_a GeoCalib intrinsics (f = (fx s_x + fy s_y)/2, c = corner centre × s), or a 60°
    horizontal FOV if they are missing or the stored frame was rotated;
  - march 40 steps along s (t = 0.05–2.0 × the pixel's depth);
  - shadowed if a step projects inside the image onto a non-sky pixel nearer by more than 0.02 × depth + 0.05.
  - Surfaces facing away from s (attached shadows) count as shadowed.
- **Alignment score per pair:** |shadowed share of end A's patch − end B's| (the mask nearest-upsampled to full
  resolution).
  - AUC: shadow pairs (positive) vs lightness-like m, on the 42 and the 38, with CIs.
  - Pairs in images whose fit failed are excluded; coverage is reported.
- **Go criterion:** AUC ≥ 0.75 on both sets.

## Phase 8f (parallel): score v2, the score in the relax rule, the score as a soft merge cost (registered 2026-11-28, before the first labelled computation)

Branch prep-8f. CPU only. Train + val only; the 42 and the 38 are reported separately. Phase 7d / 7e outputs are never
read. The working arm is illum_only; bundles are written for that arm only. Nothing is adopted.

Code: `edge_pipeline/shadow_score.py` (v2 features), `resolvers/score_lightness.py` (Part B), `regions_v5.py` and
`regions.py` (Part C), `tools/phase8f.py`. Outputs: `edge_pipeline/outputs/phase8f/`.

### Part A: score v2

- **New features** (label-free), per pair from its crossing step contour (the step.raw contour, ≥ 16 px, holding most
  step pixels within 3 px of the edge point; the Q2 cache's numbering):
  - **darkening consistency** (from the contour's Q2 darkening points, the 8-px samples): `mad` = the median absolute
    deviation of their depths along n; `share05` = the share within 0.5 of their median;
  - **normal change:** the median angle between the DA3 normals at each point's dark patch centre and at its mirror on
    the bright side (2·point − dark centre); network resolution, nearest; points with an invalid normal are skipped;
  - **contour shape:** closedness = the largest gap between the contour's endpoints (pixels with one 8-neighbour) /
    its pixel count, 0 with fewer than two endpoints (a loop); curvature = the mean over every 4th pixel of λ2 / (λ1 +
    λ2) of the PCA of the contour pixels within 5 px; tortuosity = pixel count / (bounding-box diagonal + 1);
  - **occlusion coincidence:** `occl` = the share of the contour's pixels within 2 px of geom depth_edge_mask
    (nearest-upsampled).
  - No contour: all seven missing. A contour without darkening points: mad, share05 and normal change missing.
- **v2 = all eight Phase 8e features + these seven.** Two more missing indicators: consistency (mad, share05) and
  normal (normal change).
- **Models, folds and labels as in Phase 8e** (L2 logistic C = 1; trees 100 / depth 3 / 0.1 / 20 / 1 / 32 bins;
  lightness-like m = 1, i = 0; 5 folds by image on the 60 train images, rng(0) permutation; the full model scores
  val). v1 is refit here on the same folds (it must reproduce the 8e numbers).
- **Reported:** AUC (95% image-bootstrap CIs), recall at shadow FPR 1 / 5 / 10%, recall and shadow FPR at the
  out-of-fold train thresholds, chromatic m and b against i, importances. For train (out of fold), val, the 42 and the
  38.
- **Choice rule:** v2 if its trees out-of-fold train AUC ≥ v1's + 0.01, else v1. Parts B and C use the chosen trees
  model.

### Contour scores (label-free; used by Parts B and C)

- Every step.raw contour (≥ 16 px) of every image gets a score from **contour-level features**:
  - match = |median depth of its Q2 darkening points − ρ|;
  - margin = the median over those points of dark·n̄ + |ρ| − anchor_med (dark = the dark patch median, n̄ = unit(isd
    at the dark centre + isd at its mirror));
  - angle = the median ISD angle of n̄ over those points;
  - softness over all its pixels; D, dZ, length as in 8e; nostep = 0;
  - with v2, the seven contour values above.
- **Flag:** the model is trained on pair-level features and applied to contour-level ones (the pair features come from
  the annotated patches; the contour features from the Q2 points). The thresholds are the pair-level ones.
- A train image is scored by its out-of-fold model, a val image by the full model.
- Cache: `outputs/phase8f/cscores/<stem>.npz` (contour ids, logits) and `thresholds.json`: the chosen model's
  out-of-fold train thresholds t at shadow FPR 1 / 5 / 10% (the (1 − f) quantile of the out-of-fold train scores of
  the shadow pairs), plus a manifest of every per-image file's SHA-256. Configs pin thresholds.json's SHA-256.
- Logit = the trees' log-odds of "material" (lightness-like m).

### Part B: the score in the relax rule (weight level; regions unchanged)

- **Resolver score_lightness** (last in pass 1): on each step contour with logit ≥ t, the step nodes (p_illum ≥ 0.5)
  get p_mat = 1 and are recorded as adjudicated (tag "lightness edge"). Through the subtraction rule they stop
  relaxing. p_illum is not changed.
- The region builder sees the graph before this resolver, so regions v1 are unchanged.
- **Thresholds:** t at shadow FPR 1 / 5 / 10%: three configs on illum_only_regions_v1.
- **Evaluation** against illum_only_regions_v1 (no resolver), the combined metric:
  - recall and confusion, pass/fail and continuous, weighted and unweighted, paired 95% image-bootstrap CIs;
  - the merged-band rule (primary) and the contour rule alongside (the contour rule's long map uses the base's
    illumination node set for every arm, as in Phase 6);
  - confusion on lightness-like m (and chromatic m) separately;
  - counts: illumination node pixels that stop relaxing, images changed, region hashes equal to v1.
- **Bundles:** the three configs × 80 (illum_only).

### Part C: the score as a soft cost in the cost-based merger

- **Builder v3 GAEC with c_uv = A_uv − β·R_uv − γ·T_uv**, T_uv = ℓ_s · logit:
  - ℓ_s = the boundary's step-evidenced length: its Γ pixels within 2 px of a relaxed, unsuppressed illumination node;
  - logit = the score of the boundary's contour: each Γ pixel within 2 px of a step.raw contour votes for the contour
    of its nearest contour pixel; the majority wins;
  - no step evidence, no contour, or no score: T = 0.
  - Merged regions sum A, R and T over their edges.
  - A positive logit (material-like) discourages the merge; a negative one (shadow-like) encourages it.
- **Grid** (registered before the run): β ∈ {2, 4} × γ ∈ {0.25, 0.5, 1}: six configs.
- **Comparators:** v1, v3 at β 4 and the 8e hard score keep-split at 5% (trees), all rebuilt in the same run; the 8e
  rule must reproduce its 8e region hashes.
- **Evaluation** as in 8e: false merges (m + b; lightness-like vs chromatic m; b) with paired Δ vs v1, shadow splits by
  cause (the 8b classes), regions per image.
- **Bundles:** the six configs × 80 (illum_only).

### Gates (every bundle set)

- Part C: every non-region array byte-identical to the illum_only_regions_v1 bundle.
- Part B: w changes by design, so the region arrays, group ids, isd and the geometry term must be byte-identical to
  the illum_only_regions_v1 bundle, and w ≥ the base w at every pixel.
- Round trip through bundle_reader (with the env-hash check).
- Determinism: w (Part B) and the region hashes recomputed in the evaluation run equal the bundles'.

## Phase 8g (parallel): coinciding-edge bundles, occlusion test, edge-level thresholds, diffuse edges, reflections, cleanup (registered 2026-11-28, before the first labelled computation)

Branch prep-8g. CPU only. Train + val only; the 42 and the 38 are reported separately. Phase 7d / 7e / 7f outputs are
never read. Nothing is adopted. Pair types: shadow (i), material (m: lightness-like / chromatic by the angle classes),
coinciding (b). The v1.1 pairs carry no other type, so "others" is reported as 0.

Code: `resolvers/coinciding_b.py`, `policy.py` (lift_subtraction), `tools/phase8g.py`. Outputs:
`edge_pipeline/outputs/phase8g/`.

**Common:** the contour score is the Phase 8e trees model on contour-level features (Phase 8f "Contour scores"; the
cache outputs/phase8f/cscores, from a model file identical to outputs/phase8e/score/model_gbt.json; out of fold on train
images). Weight-level cells are the combined metric on the bundle (merged-band rule; the contour rule alongside where
stated), weighted by w4 and unweighted, with paired 95% image-bootstrap CIs.

### Part 0: coinciding (b) edge bundles for the GPU test

- **Rule** (resolver coinciding_b, last in pass 1): among the suppressed step nodes (p_illum ≥ 0.5 with a p_mat ≥ 0.5
  node within r_sub = 2), those on a step contour (step.raw, ≥ 16 px) whose score is below 0.5 (log-odds < 0) are
  adjudicated b: recorded as examined for p_illum, no label changed.
- **Policy:** lift_subtraction = coinciding_b exempts exactly these nodes from the subtraction, so they relax. p_mat is
  unchanged; the region builder sees the graph before the resolver, so regions v1 (and their boundary band, which the
  loss's material term excludes) are unchanged.
- **Bundles:** illum_only_b_v1 (illum_only, regions v1), all 80, in outputs/phase8g/bundles/illum_only_b_v1/.
- **Gate:** round trip through bundle_reader with the env-hash check; region arrays, group ids, isd, w_geom_term,
  graph p_mat and graph p_illum byte-identical to illum_only_regions_v1; w ≤ the base w at every pixel; no lifted node
  outside the suppressed set; determinism: content hash, w and region hash recomputed in an independent pool equal.
  An empty READY file is written only when every check holds on all 80.
- **Reported:** the share of suppressed step nodes adjudicated b; against illum_only_regions_v1: the share of b pairs
  relaxed (pass/fail and continuous); the change in confusion on m (lightness-like and chromatic separately); the
  change in shadow recall (i pairs) alongside.

### Part H: safe cleanup (after Part 0)

- **Delete:** outputs/phase8d_rev/bundles (all 33 revised-8d variant sets: S1 gradient term, tiered order with repair,
  depth cannot-links) and its S1 caches s1_tg0.05, s1_tg0.1; outputs/phase8b/s1 (the 4 px marker-area S1 cache);
  outputs/phase8e/bundles/A (depth keep-split); outputs/phase8a/bundles (the v2 t45_L8 sets); in
  outputs/phase8b/bundles every v3 set except β 4.
- **Keep:** regions v1 and its S1 caches (outputs/regions, in the main checkout, not touched), v3 β 4, Phase 8e Part C
  (hard score keep-split), all Phase 8f bundles, Part 0's bundles, the ρ cache phase8d_rev/rho and every small result
  file; the Phase 7 solver outputs live in the main checkout and are not touched.
- **Precondition per set:** its manifest's SHA-256 (per-image content hashes inside) is in DECISIONS.md and matches the
  file on disk; its configs are committed; its generating commit is recorded. For the S1 caches, a SHA-256 over the
  sorted (path, file SHA-256) list is recorded before deletion.
- **Reported:** the space freed (du before and after).

### Part 1: occlusion test

- **Occlusion mask:** geom depth_edge_mask (DA3, network resolution) nearest-upsampled to full resolution.
- **Crossing:** a pair whose segment (the a→b centre line in 0.5 px steps) has a pixel within 2 px of the mask.
- **Reported, per set:** the pair-type distribution of crossing pairs (counts and w4 weights; m split by class); the
  share of crossing pairs covered by detected material evidence: some crossing pixel (segment pixel within 2 px of
  the mask) lies within 2 px of a p_mat ≥ 0.5 node of the illum_only_regions_v1 graph (for all crossing pairs and for
  m + b ones); the share of shadow pairs that cross (count and weight).
- **Registered rule (weights, both sets):** occlusion edges qualify as material evidence iff m + b ≥ 90% of the
  crossing pairs' weight **and** ≥ 10% of the m + b crossing weight is not covered by the detector (my threshold for
  "adds coverage"). Pass or fail; nothing is adopted.

### Part 2: edge-level thresholds for the score

- **Edges:** every step contour (step.raw, ≥ 16 px) of the 80 images, with its contour-level features (Phase 8f) and
  its score (the cache's log-odds).
- **Pair edges:** each annotated pair's crossing contour (the majority contour of the step pixels within 3 px of the
  edge point, as in the score's features); pairs with none are excluded and counted.
- **Classifier:** L2 logistic (C = 1; the score's logistic design and missing indicators, v1 features) on the 60
  train images: class 1 = the pair edges (one row per annotated pair, any type), class 0 = all edges. Applied to every
  shadow pair's edge: weight = (1 − c) / c, clipped at the 99th percentile of the train shadow-pair weights.
- **Edge-level shadow FPR at t:** the weighted share of shadow pairs whose edge score is ≥ t. Thresholds: the weighted
  (1 − f) quantile of the train shadow pairs' edge scores, f ∈ {1, 5, 10}%.
- **Reported:** the thresholds (and the unweighted ones on the same edge scores, and the 8e pair-level ones), the
  effective sample size of the weights, the share of all edges flagged at each threshold per set, and on val the
  weighted shadow FPR at the train thresholds (weights from the train classifier).

### Part 3: diffuse edges

- **No step response:** no step.raw pixel within 3 px of the pair's edge point (the score's "nostep").
- **Reported, per set:** the share of shadow and of material pairs with no step response (count and weight), and the
  relaxation status in illum_only_regions_v1 (pass/fail and continuous, combined metric) of pairs with and without.
- **Shading fit** (network resolution of the DA3 maps): for each v1 region with area ≥ A_min (0.0005 of the image),
  y = log-RGB (area-downsampled) · n_med (the image's median bundle ISD) over pixels with a valid normal, not sky,
  unsaturated and > 0; regions mapped by nearest downsampling; at least 30 such pixels.
  - Model: y = Σ c_k Y_k(n), the nine real second-order spherical-harmonic functions of the unit DA3 normal (1, x, y, z,
    xy, yz, xz, x² − y², 3z² − 1); robust fit by Huber IRLS (δ = 1.345 · 1.4826 · MAD of the residuals, 20 iterations).
  - Explained variance: R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)² over the region's pixels.
  - **Reported:** the distribution of R² over regions (quantiles 10 / 25 / 50 / 75 / 90, plus the area-weighted
    median), per set.
- **No-step shadow pairs inside one region:** both patch centres in the same fitted region, valid normals at both:
  predicted darkening = ŷ(n_dark) − ŷ(n_bright) (normals at the patch centres, network resolution, nearest); observed
  = (dark − bright) · n_med from the full-resolution patch medians (the darker patch by mean). **Reported:** Pearson
  and Spearman correlations with 95% image-bootstrap CIs, per set, and the number of qualifying pairs.

### Part 4: reflections (descriptive; no resolver)

- **Shares** (illum_only_regions_v1 cells, merged-band rule; glossy = the split's glossy_pool flag; metal/glass pairs =
  the Phase 5 marks: the glossy strata bare_metal / glass_side plus precision review metal_glass = yes): the share of
  confusion weight (m pairs relaxed on a long part) and of missed-shadow weight (i pairs not relaxed) in glossy vs
  non-glossy images, and on metal/glass pairs, next to their share of the m (resp. i) weight; per set.
- **Cues per pair** (label-free; patch medians as in the pair code, darker patch by mean):
  - **neutral:** θ_g − θ_n, the angles (degrees) between Δ = bright − dark (log-RGB) and the grey axis, and between Δ
    and n̄ = unit(isd_a + isd_b). Negative: the step is closer to grey than to the ISD;
  - **bright vs anchor:** bright · n_med − anchor_med (the Q2 cache's per-image anchor along n_med);
  - **grazing:** arccos |n · r̂| (degrees) at the bright patch centre, n the DA3 normal, r̂ the camera ray from
    sun.intrinsics (network resolution);
  - **additive vs multiplicative,** where the pair's crossing contour crosses a material boundary: its Q2 points
    (dark centre, mirrored bright centre) grouped by the v1 region of the dark centre; with ≥ 2 regions of ≥ 2 points,
    the two with most points, A and B; per region the medians of the dark and bright patch levels D, B (log-RGB);
    ℓ = mean(B − D), λ = mean(e^B − e^D). Cue = |ℓ_A − ℓ_B| / (|ℓ_A| + |ℓ_B|) − |λ_A − λ_B| / (|λ_A| + |λ_B|):
    positive when the change is more consistent additively (reflection-like) than multiplicatively (shadow-like).
    Otherwise missing.
- **Separation:** within the glossy images, metal/glass m pairs (positive) vs other m pairs: AUC per cue with 95%
  image-bootstrap CIs; missing values excluded, coverage reported.

## Phase 8h (parallel): relaxed material edges, detector misses, geometry as a complement (registered 2026-11-29, before the first labelled computation)

Branch prep-8h. CPU only. Train + val only; the 42 and the 38 separately; counts and w4 weights throughout.
Diagnostics only: nothing adopted, no bundles. Code: `tools/phase8h.py`. Outputs: `edge_pipeline/outputs/phase8h/`.

**Common definitions** (all on the illum_only_regions_v1 bundles):
- **Edge point e:** a + edge_pos · u, u the unit a→b direction. **Zone:** the combined metric's band (within 1 px of
  the segment, within ±2 px of edge_pos along it).
- **Relaxing nodes:** the illumination node set {a = 1} (harness.illum_node_set). **Material evidence:** final =
  p_mat ≥ 0.5 nodes of the bundle graph; H29 = mat.edges_h29 (before H35-SB); released / dropped = h35.released /
  h35.dropped_short (illum_only starts from H29, so the exported sets apply).
- **Relaxed m pair:** counted in the pass/fail confusion, merged-band rule (some zone pixel with w < 0.5 on the long
  map). **Missed shadow pair:** an i pair with no zone pixel w < 0.5 (pass/fail recall miss, merged band).
- **No step response:** no step.raw pixel within 3 px of e.
- **Glossy:** the split's glossy_pool flag. **m class:** lightness-like / chromatic (angle classes).
- Shares carry 95% image-bootstrap CIs where stated; class tables give counts and weights.

### Part 4: what are the relaxed material edges

- **p\*** = the relaxing node nearest e; d\* = its distance (px).
- **Orientation:** the PCA major axis of the relaxing-node pixels within 5 px of p\* on p\*'s 8-connected relaxing
  piece (≥ 3 px, else undefined); θ = the angle between it and the material boundary at the crossing, taken as the
  normal to u, folded to 0–90°.
- **Classes, first match in this order:**
  - **B, H35-SB release:** an H29 pixel within r_sub (2 px) of p\* and no final material pixel within 2 px of p\*: the
    evidence that would have suppressed p\* was removed. Sub-tag release or piece drop: the removal set of the
    nearest removed H29 pixel.
  - **A, misclassified own edge:** d\* ≤ 2, θ ≤ 30°, and no material evidence (final) within 6 px of p\*.
  - **D, offset:** d\* ≤ 2, θ ≤ 30°, and final material evidence 2–6 px from p\* (beyond r_sub).
  - **C, collateral:** θ > 30° with d\* ≤ 5, or 2 < d\* ≤ 5 (a nearby shadow or a texture band, not the material edge
    itself).
  - **E, other:** d\* > 5, or the orientation undefined with d\* ≤ 2.
  - "Lies 3–5 px away" is read as 2 < d\* ≤ 5, so no gap is left between A/D and C.
- **Splits:** every class by lightness-like vs chromatic and glossy vs non-glossy; counts and weights.
- **Class A and the score:** the contour score (the 8f contour-score cache, log-odds; out of fold on train) of p\*'s
  step contour (step.raw ≥ 16 px, cues numbering; none if p\* is on a shorter contour). Reported: quantiles, and the
  share of A pairs at or above t_val5. t_val5 is the threshold whose validated edge-level shadow FPR is 5%: the
  weighted 95th percentile of the val shadow pairs' edge scores, with the Phase 8g Part 2 train classifier's weights
  (clipped as there). Ruling 3.

### Part 5: geometry as a complement to the other detectors

- **Channels** (network resolution, nearest-upsampled): occlusion = geom depth_edge_mask; fold = geom fold_w_net <
  0.5; Laplacian = geom laplacian_w_net < 0.5 (each channel's own weight below 0.5, the cut of the attribution
  diagnostic).
- **Coincidence:** a channel pixel within 3 px of e (registered radius). Crossing (Phase 8g's definition, for
  comparison): the segment within 2 px of the channel.
- **Misses coinciding with each channel** (share of the group, counts and weights): (a) m pairs with no final material
  pixel within 3 px of e; (b) missed shadow pairs; (c) no-step shadow pairs and no-step m pairs; (d) the relaxed m
  pairs by Part 4 class.
- **Pair types** coinciding with and crossing each channel: lightness-like m, chromatic m, b, i, others.
- **Candidate value:**
  - **as material evidence:** added = group (a) pairs that coincide; harm = i pairs that coincide, and among them those
    now relaxed (pass/fail), which would be lost;
  - **as an illumination candidate:** added = missed shadow pairs that coincide; harm = m pairs not now relaxed
    (pass/fail confusion) that coincide, which would newly relax.

### Part 3: why shadows are missed (glossy vs non-glossy)

- Each missed shadow pair, first match in this order:
  - **no step response;**
  - **switched off by material evidence:** every step.raw pixel within 3 px of e is a suppressed step node and none is
    relaxing. The suppressing material = final-material pixels within 2 px of those step pixels. Per pair, the reason
    held by most suppressing pixels:
    - not an H35-SB candidate, on a material piece with no released pixel (untouched);
    - not a candidate, on a piece where some pixels were released (the remainder survived the piece drop, ≥ 10 px);
    - a candidate not released: surface fit failed (S ≤ 0 or undefined), else D(S) ≥ 2, else cos < 0.5 (the first
      failing test in that order).
  - **relaxed, below the pass threshold:** some zone pixel with w < 1 (all ≥ 0.5);
  - **other.**

### Part 2: what no-step shadow pairs look like

- For each shadow pair with no step response, report:
  - **darkening along n:** (dark − bright) · n̄ from the patch medians, n̄ = unit(isd_a + isd_b);
  - **step response at σ 8, 16, 32:** the step detector's own step test (edges/step_edges: preprocess to log luma,
    smooth_and_gradient at σ for the direction, smoothing at a = max(σ, 4), contrast |S_a(x + d n) − S_a(x − d n)|
    with d = 3a); the maximum over the pixels within 3 px of e;
  - **distance** from e to the nearest step.raw pixel;
  - **concavity:** κ = −∇²D / D, D the DA3 depth smoothed with σ = 1 network px; the maximum over the 3 × 3 network
    pixels around e.
- **Classes, first match:**
  - **wide penumbra:** the response at σ 16 or 32 ≥ ln 1.4 (the detector's own step ratio);
  - **shallow:** |darkening| < ln 1.4;
  - **offset:** the nearest step.raw pixel 3–8 px from e;
  - **concavity:** κ ≥ the image's 90th percentile of κ over valid, non-sky network pixels;
  - **other.**
- Every flag is also reported on its own (the classes overlap).

### Part 1: shadow pairs crossing occlusion edges

- For each shadow pair crossing the occlusion mask (Phase 8g: segment within 2 px): the distance along the segment
  from the crossing to edge_pos, using the crossing position nearest edge_pos.
- **Classes:** at the edge (≤ 3 px: a mask offset or a genuine depth step), or elsewhere on the segment (an unrelated
  crossing).
- **Contact sheet:** one crop per pair (96 × 96 px around e; the image tone-mapped by log and a 1–99% stretch; the
  segment, e and the occlusion mask overlaid), labelled with the stem and coordinates.

## Phase 8i (parallel): structural levers, built-but-unused cues, typed geometric evidence, a segmentation cue (registered 2026-11-29, before the first labelled computation)

Branch prep-8i. CPU only (Part D may use the GPU only while no Phase 7f process runs). Train + val only; the 42 and
the 38 separately; counts and weights. Working configuration: illum_only_regions_v1. Nothing adopted.
Code: `policy.py` (min_relax_len), `resolvers/h35sb_glossy.py`, `tools/phase8i.py`. Outputs: `edge_pipeline/outputs/phase8i/`.
Names as in Phase 8h: **hard material edges** = Phase 8h class A (relaxed m pairs whose own edge the step detector
fires on, with no material evidence within 6 px); **collateral** = class C.

### Part A: structural levers (weight level; regions v1 unchanged in every setting)

- **A1, relaxation band:** the illumination kernel k(d) = 1 for d ≤ r0, exp(−(d − r0)² / 2σ²) up to the cut-off
  r0 + 3σ, 0 beyond. Current r0 = 2, cut-off 5 (σ = 1). Grid: r0 ∈ {1, 2} × cut-off ∈ {3, 4, 5}, σ = (cut-off − r0)/3.
- **A2, long contours only:** step nodes on a step contour (8-connected step.raw component, the graph's step contour
  length) shorter than L px get a = 0. L ∈ {8, 16, 32}. New policy field min_relax_len (hashed only when set).
- **A3, switch-off radius:** r_sub ∈ {3, 4, 6} (current 2).
- **A4, glossy-only H35-SB loosening** (glossy_pool images only; elsewhere unchanged):
  - the half-disk statistics radius used to estimate the offset S (major_edges.me_stats; current 4 px) ∈ {6, 8};
  - the fit tolerance τ (release needs D(S) < τ; current 2) ∈ {2.5, 3};
  - the surface bound, the 40-value grid and the cosine check (≥ 0.5) unchanged;
  - released = the frozen release ∪ the loosened release; the < 10 px piece drop re-applied to what remains;
  - applied by resolver h35sb_glossy after h35sb, lowering p_mat only, marked as not affecting regions, so regions v1
    are unchanged. Its per-image sets are cached (outputs/phase8i/h35g/) and pinned by SHA-256 in the config.
- **Evaluation** (each setting against illum_only_regions_v1): the combined metric's recall (i + b) and confusion on
  m, pass/fail and continuous, weighted and unweighted, with paired 95% image-bootstrap CIs; the merged-band rule
  (primary) and the contour rule alongside (the base's illumination node set); confusion on lightness-like and
  chromatic m.
  - Confusion by Phase 8h class: per class, the weight of the base's relaxed m pairs of that class still relaxed, plus
    m pairs newly relaxed.
  - Missed-shadow weight in glossy images (all settings; the A4 target).
- **Best value per lever and best combination (one rule):** the largest summed drop in weighted pass/fail confusion
  (merged band) over the 42 and the 38, with weighted pass/fail recall falling by ≤ 0.01 on each set (point
  estimates). Ties: the setting closer to the current one. If no setting qualifies, the current value stands and that
  lever gets no bundle.
  - Combinations: A1 (6) × A2 (off, 8, 16, 32) × A3 (2, 3, 4, 6) × A4 (off, or the A4 single best if one qualifies).
- **Bundles:** illum_only for each lever's best value and for the best combination, in outputs/phase8i/bundles/.
  - Gate: region arrays, group ids, isd and w_geom_term byte-identical to illum_only_regions_v1; round trip through
    bundle_reader with the env-hash check; the bundle's w equals the w computed in the evaluation (SHA-256).

### Part B: built-but-unused cues on the hard material edges

- **Positives:** the hard material edges. **Negatives:** all shadow pairs.
- **Cues** (pair level):
  - corrected brightness bound: margin = dark · n̄ + |ρ| − anchor (8e);
  - shadow-depth match: |s − ρ| (8e);
  - edge softness: r42, r82 and peak, each on its own (8e);
  - normal change across the edge: the crossing contour's median DA3 normal change (8f v2);
  - θ: the folded angle between the step and the ISD (the angle classes' own number);
  - X-junction preservation: the crossing contour's median |s∥ change| across H29 crossings (cues.crossing_values;
    only contours that cross material);
  - the combined score: the 8e trees model, out of fold on train images, the full model on val.
- **Direction:** higher = material for margin, match, X-junction and the combined score; for softness, normal change
  and θ, the direction with train AUC ≥ 0.5 (hard edges vs shadows, train images).
- **Reported per cue and set:** AUC (95% image-bootstrap CI; missing values excluded, coverage reported).
- **Recall on the hard edges** at validated shadow FPR 1% and 5%: threshold = the (1 − f) quantile, in the material
  direction, of the val shadow pairs' values (ruling 3 of Phase 8h). Missing = not caught.
- **Overlap at 5%:** hard edges a cue catches that the combined score does not (count, weight), and the union of the
  single cues.

### Part C: typed geometric evidence

- **Segments:** a channel's network-resolution mask (occlusion = depth_edge_mask; fold = fold_w_net < 0.5), split by
  8-connected component and by a 16 × 16 network-pixel grid.
- **Sides:** at each segment pixel, the local edge normal (PCA of the segment's pixels within 3 network px; ≥ 3
  pixels); side points at ±3 network px along it, mapped to full resolution; log-RGB and isd patch medians (half-size
  4). Per segment, the medians over its pixels.
- **Occlusion typing:** far side = the side with the larger DA3 depth D. Shadow at a contact line iff the far side is
  darker, Δ = (far − near) · n̄ < 0 with n̄ = unit(isd_far + isd_near), and |Δ − ρ| ≤ 0.5 (ρ: the image's Q2 shadow
  depth). Otherwise material, including when ρ is undefined.
- **Fold typing:** observed = (side 1 − side 2) · n_med; predicted = Y(n₁)·β − Y(n₂)·β, with Y the nine SH functions
  of the DA3 normals at the side points and β the Phase 8g shading fit of the larger of the two sides' v1 regions that
  has a fit. Shading iff |observed − predicted| ≤ 0.3 log units (registered tolerance). Otherwise a material seam,
  including when neither side has a fit.
- **Typed value** (as Phase 8h Part 5: coincidence within 3 px of e):
  - occlusion-material and fold-material as material evidence: m pairs with no material within 3 px added vs shadow
    pairs marked;
  - fold-shading as an illumination candidate: missed shadow pairs added vs m pairs not now relaxed that would relax;
  - the untyped Phase 8h numbers alongside.
- **Typing accuracy:** pairs coinciding with a channel get the type of the nearest channel pixel to e. Shadow pairs
  are correct if typed shadow or shading, m pairs if typed material; b pairs are not scored. Per set, counts and
  weights, and on the hard material edges alone.

### Part D: a class-agnostic segmentation model

- **Model:** SAM 2.1 (Meta, Apache-2.0), via an isolated environment in the worktree; the source, version, licence and
  SHA-256 are recorded. hiera-large on the GPU (only when no Phase 7f process runs), hiera-small if it must run on the
  CPU.
- **Automatic mask generation** at full resolution: 32 × 32 point grid, predicted-IoU threshold 0.8, stability
  threshold 0.92, no crops, minimum region area 100 px. The masks are cached per image.
- **Label map:** masks painted from largest to smallest area, so each pixel carries the smallest mask covering it; 0 =
  none. Mask boundary = a pixel whose 4-neighbour has a different label.
- **Cues:**
  - per step contour (≥ 16 px), the share of its pixels within 2 px of a mask boundary;
  - per step contour, the share of its Q2 points whose dark and mirrored bright centres carry different non-zero
    labels;
  - per pair, its ends (patch centres) in different masks (different labels, neither 0). The pair-level boundary
    share is that of its crossing contour.
- **Reported:**
  - hard edges vs shadow pairs: AUC with CI for the boundary share; recall at validated shadow FPR 1% and 5% (Part B's
    procedure);
  - how often the ends of shadow pairs, chromatic m pairs and b pairs fall in different masks;
  - **refit:** the 8e trees and logistic models with the two contour-level segmentation features and the pair ends
    flag added to the v1 features (5-fold by image on train, the 8e folds and hyperparameters, reported on val with
    CIs), against v1 refit identically.

## Phase 8j (parallel): adaptive band, region-clipping cost, deployable segmentation score, bundle variants (registered 2026-11-29, before the first labelled computation)

Branch prep-8j. CPU only. Train + val only; the 42 and the 38 separately; counts and weights. Nothing adopted.
Code: `policy.py` (band, extra_material), `aux_inputs.py`, `tools/phase8j.py`. Outputs: `edge_pipeline/outputs/phase8j/`.

### Part 3: the adaptive band

The owner's pinned definition, registered verbatim (it supersedes an earlier reading of mine, never run on labels):

> PINNED DEFINITION: SCALE-ADAPTIVE RELAXATION BAND
> (supersedes the description in Phase 7g Part A. Register it verbatim in METRICS.md. Both the GPU and CPU sessions use
> exactly this.)
>
> 1. Scales σ ∈ {2, 4, 8, 16} px:
>    - s(2), s(4) and s(8) per node come from export_fields;
>    - s(16) is the step detector's own σ = 16 two-sided response, recomputed in float32 with its functions if the
>      cached copy is float16.
> 2. Per node: σ\*_node = the smallest σ at which |s(σ)| ≥ 0.9 × the maximum of |s(σ)| over the four scales. (This
>    handles responses that plateau.) If a scale is unavailable, e.g. near the image border, use the scales that are
>    available.
> 3. Per contour: σ\* = the median of σ\*_node over the contour's relaxed nodes. Ties go to the smaller σ.
> 4. The band per contour: full-relax radius r = σ\* px (so 2, 4, 8 or 16), and cut-off r + 2 px. Sharp edges (σ\* = 2)
>    therefore get exactly the narrow 2/4 px band from Phase 8i.
> 5. Relaxation at a pixel x = the maximum over relaxed nodes c of k_c(d), where d is the distance from x to c and k_c
>    uses c's contour band:
>    - k = 1 for d ≤ r;
>    - k = exp(−(d − r)² / 2) for r < d ≤ r + 2;
>    - k = 0 beyond.
>
>    Then apply the usual weight function T and the 0.05 floor. Use the general (dilation) path.
> 6. Gate: with every contour forced to σ\* = 2, the result must equal Phase 8i's narrower-band bundles bit for bit.

**Owner amendments (2026-11-29, both mid-session, before any labelled computation):**
- **To item 5:** "the fall-off uses σ = 2/3 at every scale, k = exp(−(d − r)² / (2·(2/3)²)) for r < d ≤ r + 2,
  matching Phase 8i's narrower band." Nothing had been built with σ = 1. The literal "/2" form only ever ran as the
  diagnostic arm of the gate check below.
- **To item 1:** "compute s(16) in float32 with importance.pixel_s on smooth(L, 16), the same functions export_fields
  uses for s(2), s(4) and s(8), recomputed from the images. Don't use any cached float16 copy. Match the exact call
  recorded in the GPU session's METRICS.md entry."
  - That entry (main checkout, edge_pipeline/docs/METRICS.md, Phase 7g, read-only) records no s(16) call; it predates
    the pinned definition.
  - So the call is export_fields' own, `IM.pixel_s(IM.smooth(L, 16.0), rows, cols, 16.0)` with L = IM.lum(img), as
    its line for σ ∈ (2.0, 4.0, 8.0).
  - The band cache was rebuilt this way. A first build used the step detector's two-sided test for s(16), before this
    amendment, and was discarded unused.

**Implementation and reading:**
- **s(σ), σ ∈ {2, 4, 8, 16}:** recomputed from the image with the call above, float32, at the step nodes. s(2), s(4),
  s(8) equal the export bit for bit on all 80.
  - **Availability:** a scale is unavailable at a node when either of its ±2σ sample points (along the L_σ gradient,
    as in pixel_s) falls outside the image.
- **Contour:** the graph's step contour (8-connected step.raw component). "Its relaxed nodes" are the nodes with a = 1
  under the policy in use. The median of an even count takes the smaller middle value. A contour with no σ\*_node
  among its relaxed nodes gets 2.
- **Kernel width:** σ = 2/3, as amended. Before the amendment, items 5 and 6 conflicted. The original exp(−(d − r)²/2)
  with σ\* = 2 differs from the Phase 8i bundles on all 80 images (2.06 M pixels change pass/fail; max |Δw| 0.28).
  - With σ = 2/3 the gate passes bit for bit on all 80, on both the dilation and the EDT paths (gate6.json).
  - The σ = 1 form remains only as a diagnostic arm of that gate check.
- **Cache:** outputs/phase8j/band, σ\*_node per node, pinned in the config by its manifest's SHA-256.
- **Check against 7g:** when 7g's adaptive-band bundles exist, w is compared bit for bit on all 80. On any
  difference, the difference is reported and 7g's version is used.

### Part 5: what region clipping costs the new loss (under the adaptive band)

- **Contours:** 8-connected components of the relaxing node set with ≥ 16 px. **Sample points:** cues.sample_points at
  4 px spacing.
- **Geometry:** the normal at each point is the minor PCA axis of the component's pixels within 5 px. Each point has
  two strips, one per side, 8 px wide (8 lines parallel to the normal, 1 px apart, centred on the point) and D = 32 px
  deep. They start at d0 = r + 3 (just outside the cut-off r + 2, r = the point's contour σ\*).
- **Region-clipping fallback:** a strip's start region is the majority non-zero v1 label of its first row (the 8
  pixels at depth 0), as in Phase 7g's registered strips. A point falls back when its two strips' start regions
  differ, or either has none (outside the image or region 0).
  - Reported: the share of sample points.
  - Reported, for shadow pairs: the share whose nearest sample point within 8 px of the edge point falls back. Pairs
    with no sample point within 8 px are counted separately.
- **Truncation-only alternative:** each strip advances step by step (depth 1 … 32). It stops before the first depth
  at which any of its 8 pixels is: material evidence (a p_mat ≥ 0.5 node within 2 px, Phase 7g's "m(x) ≥ 0.5"), inside
  a relaxation band (w < 1), sky, invalid or saturated, or outside the image.
  - Reported: the mean reachable depth; the share reaching 32.
  - Region crossing: the strip's centre line changes v1 region within its reachable depth. Reported: the share of
    strips that cross. Strips stop at material evidence, so no crossing they reach has material within 2 px by
    construction. Reported instead: the share of crossings with final material within 4 px of the first changed
    pixel (weakly marked); the rest are unmarked.
  - (Amended before the first labelled computation of Part 5, to match Phase 7g's registered strip definitions: the
    2 px material evidence and the first-row majority start region.)
  - **Risk:** lightness-like m pairs with no final material within 3 px of the edge point, whose edge point lies within
    1 px of a reachable truncation-only strip pixel. Reported as a share of those pairs and of all m pairs.

### Part 1: deployable score refit

- **Features:** the 8e (v1) pair features plus two edge-level segmentation features of the crossing contour (8i masks):
  - seg_bshare: the share of the contour's pixels within 2 px of a mask boundary;
  - seg_sides: the share of the contour's Q2 points whose dark and mirrored bright centres carry different non-zero
    labels ("whether its two sides fall in different masks", as a share along the contour).
  - No feature uses the annotated patch positions' mask labels.
- **Protocol:** the 8e trees and logistic models, 5-fold by image on the 60 train images (8e folds); the full model
  scores val.
- **Adoption rule (trees):** val recall (lightness-like m) at the out-of-fold train threshold for 5% shadow false
  positives ≥ 0.42.
- **Reported:** AUC with CIs; recall at the out-of-fold 1% and 5% thresholds; the actual val shadow FPR at those
  thresholds; importances.

### Part 2: segmentation variants

- **Log tone map:** per image, b and w are the 0.5th and 99.5th percentiles of log(max(I, 1)) over all channels of the
  valid pixels; v = clip((log I − b)/(w − b), 0, 1) · 255 per channel. SAM 2.1 small as in 8i; masks cached in
  outputs/phase8j/sam_log.
- **Larger model:** SAM 2.1 base-plus on CPU (8i settings).
  - Timed on 3 images (the first 3 jobs). Run on all 80 only if 80 × the mean per-image time ≤ 60 min; else skipped,
    with the projection reported. Masks in outputs/phase8j/sam_bplus.
- Each variant: the two features recomputed and the Part 1 refit.
- **Registered choice for Part 4:** among the variants meeting the adoption rule (8i masks, log tone map,
  base-plus), the one with the highest val recall at 5%. If none meets it, Part 4 uses the 8e score.

### Part 4: bundle variants on the adaptive band (illum_only, regions v1 unchanged in every variant)

- **Base:** illum_only_regions_v1 with the adaptive band (Part 3).
- **Variants:**
  - **B1:** the chosen score in the relax rule (contours scored at or above the out-of-fold 1% shadow-FPR threshold
    stop relaxing; Phase 8f's mechanism; contour-level features, out of fold on train).
  - **B2:** the same at 5%.
  - **B3:** occlusion as material evidence. The occlusion mask (nearest-upsampled) is added to the material evidence
    of the subtraction (policy extra_material = occlusion).
  - **B4:** step contours shorter than 16 px do not relax.
  - **B5:** switch-off radius 4 px.
  - **B6:** the loosened glossy release, radius 8, τ 2.5 (Phase 8i; tied with τ 3 on glossy missed-shadow weight;
    the smaller loosening is taken).
- **Evaluation** (each against the adaptive-band base):
  - recall (i + b) and confusion on m, pass/fail and continuous, weighted and unweighted, paired 95% image-bootstrap
    CIs; the merged-band rule and the contour rule (the base's relaxing node set);
  - confusion by Phase 8h class (own edge A, collateral C, offset D, release B, other E): the base's relaxed m weight
    per class still relaxed, plus m newly relaxed;
  - glossy missed-shadow weight.
- **Bundles:** the base and all six in outputs/phase8j/bundles.
  - Gate: region arrays, group ids, isd and w_geom_term byte-identical to illum_only_regions_v1; round trip through
    bundle_reader with the env-hash check; the bundle's w equals the evaluation's (SHA-256).
- **Status (addendum 1):** on hold. Nothing is built on the pinned band. It resumes on the owner's go-ahead, with 7g's
  band.

### Addendum 2: amended adoption bar (owner ruling)

- The score is adopted if val recall at the out-of-fold 5% threshold is ≥ the same-protocol baseline + 0.05 (the 8e
  trees: 0.251), with the realised val shadow FPR within 1.5 points of nominal.
- Adopted: the base-plus deployable score (outputs/phase8j/score/bplus/model_8e+seg_gbt.json; 0.347; realised FPR
  0.051).

### Part 6: contour scores with the adopted score

- **Every step contour** (step.raw, ≥ 16 px, cues numbering) on all 80 images is scored. Features:
  - 8f's contour-level v1 features (shadow_score.contour_features, from the Q2 points);
  - plus the contour's seg_bshare and seg_sides from the base-plus masks (Part 1 definitions).
  - A train image uses its fold model, a val image the full model.
- **Thresholds:** the model's out-of-fold train thresholds at 1% and 5% shadow FPR (pair level, as fit).
- **Reported per set:**
  - the share of contours flagged (score ≥ t);
  - the realised val shadow rates: pair level (the refit report), and contour level (the share of val shadow pairs
    whose crossing contour's contour score is ≥ t).
- **Cache:** outputs/phase8j/cscores/<stem>.npz (ids, logit) and thresholds.json, holding the thresholds and every
  per-image file's SHA-256 (the 8f cache format). It feeds resolver score_lightness_seg (Part 8).

### Part 7: preview of the new strip stopping rule (pinned band; to be rerun under the final band)

- As Part 5, except that strips stop only at:
  - material evidence (p_mat ≥ 0.5 within 2 px);
  - sky, invalid or saturated pixels;
  - the relaxation bands (R > 0) of step contours ≥ 16 px. These bands are the pinned band computed from the relaxed
    nodes on graph step contours of ≥ 16 px alone. Bands of shorter contours are passed through.
- **Region-clipped strips:** a strip's reach is the depth before the first stop or the first row where its centre
  pixel leaves the start region (the majority label of its first row).
  - A point falls back to local patches when its two start regions differ, or either is missing, or either strip
    keeps < 8 pixels (7g's rule).
- **Truncation-only strips:** the reach is the depth before the first stop. A point whose strip keeps < 8 pixels is
  dropped (7g's rule).
- **Reported for both:**
  - mean reach; the share of strips reaching 32 px;
  - for shadow pairs, the share whose nearest sample point within 8 px falls back (region-clipped) or is dropped
    (truncation-only);
  - the risk: the m weight of lightness-like m pairs with no material within 3 px whose edge point lies within 1 px of
    a reached strip pixel (region-clipped: only pixels kept in the start region).

### Part 8: pre-staging Part 4 (no w)

- Per variant and image, the node-level changes are saved without computing w:
  - B1 / B2: the nodes whose p_mat the score marks raise (resolver score_lightness_seg, the Part 6 cache, at the 1% /
    5% thresholds);
  - B3: the occlusion pixels added to the material evidence (weight-level, as registered for Part 4);
  - B4: the relaxing nodes gated off (step contour < 16 px);
  - B5: the nodes newly switched off at r_sub 4;
  - B6: the nodes released by the loosened glossy release (8i radius 8, τ 2.5);
  - and each variant's relaxing node set.
- **7g's band:** 7g's band code (edge_pipeline/adaptive_band.py and its dependencies) is copied read-only from the main
  checkout, with the source commit and file SHA-256s recorded. It is checked to reproduce 7g's
  illum_only_regions_v1_adaptive bundles bit for bit on all 80. No variant's w is built until the owner's go-ahead.

### Part 9: annotation queue (generated only; never labelled by the session)

- **Candidates:** step contours (≥ 16 px) on the 60 train images.
- **Order:**
  - tier 1 = hard-material candidates: the contour relaxes under illum_only_regions_v1 (some relaxing node on it) and
    its Part 6 score is shadow-like (logit < 0);
  - within and after tier 1: score uncertainty (|logit| ascending);
  - ties: disagreement between the segmentation cue and the score, |seg_bshare − σ(logit)| descending.
  - The top 200.
- **Outputs:** one crop per contour (its bounding box padded by 24 px, at least 96 × 96, the tone-mapped image, the
  contour in colour); contact sheets grouped by image; a CSV with stem, contour id, rank, tier, logit, seg_bshare,
  bounding box, crop file and an empty label column (material / shadow / both / unsure).

### Part 11 (addendum 4): 7g's fitted-band bundles at weight level (read-only)

- **Arms:**
  - illum_only_regions_v1 (the current bundles; baseline 1);
  - Phase 8i's band 2–4 (baseline 2);
  - 7g's illum_only_regions_v1_adaptive (cap 30) and illum_only_regions_v1_scorerelax_fpr0.1_adaptive (cap 30, 10%
    score rule);
  - the cap-16 counterparts when complete.
- **Metrics:** the combined metric's recall (i + b) and confusion on m, pass/fail and continuous, weighted and
  unweighted, with paired 95% image-bootstrap CIs against each baseline.
  - The merged-band rule, and the contour rule alongside (the long map from the current illum_only bundle's relaxing
    node set, for every arm).
  - Confusion on lightness-like and chromatic m.
- **Confusion by Phase 8h class** (own edge A, release B, collateral C, offset D, other E): the relaxed m weight per
  class, and m weight relaxed with no 8h class (not relaxed in the current bundles).
- **m pairs inside a band ≥ 16 px:** the edge point lies within r + 2 of a relaxing node of a contour with r ≥ 16
  (7g's sidecar r). Relaxing nodes: the current illum_only set for the no-rule arms, the Phase 8f fpr0.1 bundle's set
  for the score arms. Counts and weights, all m and by class.
- **Relaxed-area share:** the per-image mean share of pixels with w < 0.5 and with w < 1.
- **Band-width distribution:** 7g's r over the contours that have relaxing nodes, by contour count and by relaxing
  node pixels.

### Part 10 (addendum 3): external segmentation cues, one model at a time

**Common protocol** (registered before model 1's first labelled computation):
- **Input:** the Phase 8i 8-bit tone-mapped PNG (the segmentation model's input), unless a model requires otherwise
  (recorded per model). Full resolution unless the 3-image timing projects > 60 min for 80, in which case a
  registered downscale is used. Outputs cached in outputs/phase8j/ext/<model>/.
- **Features:** edge-level only, per step contour (step.raw, ≥ 16 px, cues numbering), measured along the contour.
  A pair gets its crossing contour's values (Phase 8g's cid); never values at annotated patch positions.
- **Single-feature evaluation** (per feature, per set):
  - Positives: the hard material edges (Phase 8h class A), and separately all lightness-like m pairs. Negatives: all
    shadow pairs.
  - AUC in the material direction with a 95% image-bootstrap CI. The direction is the one with train AUC ≥ 0.5
    (lightness-like m vs shadows, train images).
  - Threshold: the (1 − 0.05) quantile of the train shadow pairs' values in that direction. It is fixed on train
    images only, which is out of fold for val. Recall of the positives at it, per set; the realised val shadow FPR.
  - Chromatic m and b pairs: the share above the threshold, for reference.
  - Missing values: excluded from the AUC; not caught for recall.
- **Gain:** the adopted score's trees model (8e features + seg_bshare + seg_sides, base-plus masks) refit with the
  model's features added, by the same protocol (5-fold by image on train, 8e folds and hyperparameters; full model on
  val). Reported: the change in val AUC and in val recall (lightness-like m) at the out-of-fold 5% threshold, against
  the adopted score refit in the same run; the realised val FPR.
- **Combined refit (after all models):** the adopted score plus the features of every model whose single refit gained
  ≥ +0.02 val recall at 5%.
- **Per-model report:** outputs/phase8j/ext/<model>/report.md, plus a short chat summary.

**Model 1, boundary detector: PiDiNet tiny-l** (the smallest PiDiNet; github.com/hellozhuo/pidinet @ d21aa881, MIT with
a research-use note; checkpoint SHA-256 `21b5a975…`; record in ~/.cache/phase8j_models/pidinet/model_record.json):
- Settings: pidinet_tiny, config carv4, no CSAM / CDCM (the "-l" checkpoints; strict load); ImageNet mean / std
  normalisation; the fused sigmoid output; full resolution (0.6 s per image on CPU). Run in the existing segmentation
  environment, which needs no new package (nothing installed).
- Feature: ext_pidinet_mean = the mean boundary probability over the contour's pixels.

**Model 2, shadow detector: not run (blocked).**
- No SBU- or ISTD-trained shadow detector is on the model hub. On GitHub, BDRAR, MTMT and Unveiling-Deep-Shadows declare
  no licence, and DSC-PyTorch's weights need a university OneDrive login.
- SynShadow (MIT; github.com/naoto0804/SynShadow @ 11f24c5f) offers DSDNet++ fine-tuned SynShadow → ISTD on a public
  Google Drive link. It was downloaded (zip SHA-256 `a1e62f8d…`, ~/.cache/phase8j_models/synshadow).
- Its network constructor also loads a separate ImageNet ResNeXt-101 backbone file. Running it needed a local patch of
  the downloaded code to skip that load, since the fine-tuned checkpoint holds those weights. The session's permission
  system refused that step. The downloaded code is unmodified and nothing was evaluated. Owner decision pending.

**Model 3, general semantic segmentation: SegFormer-B0 on ADE20K** (nvidia/segformer-b0-finetuned-ade-512-512 @
489d5cd8; NVIDIA Source Code License for SegFormer, research or evaluation use; model.safetensors SHA-256 `6ae39add…`;
record in ~/.cache/phase8j_models/segformer/model_record.json):
- Settings: the model's own image processor (resize to 512 × 512, ImageNet normalisation); logits upsampled bilinearly
  to full resolution; argmax label per pixel (150 classes); 0.4 s per image on CPU. Run in the existing segmentation
  environment, nothing installed.
- Features (label-map features, shared with models 4 and 5):
  - ext_<m>_bshare: the share of the contour's pixels within 2 px of a class boundary (a pixel whose 4-neighbour has
    another class);
  - ext_<m>_sides: the share of the contour's Q2 sample points whose dark and mirrored bright centres carry different
    classes (the Part 1 sides feature, on class labels).

**Model 4, street-scene segmentation with marking classes: MaskFormer ResNet-50 on Mapillary Vistas**
(facebook/maskformer-resnet50-vistas @ ae4b8c25, the smallest backbone found; Mask2Former Swin-L is the only
alternative):
- Licence: the model card states none; the source repository facebookresearch/MaskFormer is CC BY-NC 4.0
  (non-commercial, research permitted).
- Weights pytorch_model.bin SHA-256 `ec3e4f6b…`; record in ~/.cache/phase8j_models/maskformer_vistas/model_record.json.
- Settings: the model's own processor; the semantic map from post_process_semantic_segmentation at the image size (65
  classes); 1.2 s per image on CPU. Run in the existing segmentation environment, nothing installed.
- Features: ext_vistas_bshare and ext_vistas_sides (as model 3); ext_vistas_marking = the share of the contour's Q2
  points with either side in a marking class: 23 "Lane Marking - Crosswalk", 24 "Lane Marking - General".

**Model 5, material segmentation: Apple DMS46 v1** (Dense Material Segmentation, 46 material classes; TorchScript):
- Source: docs-assets.developer.apple.com/ml-research/datasets/dms/dms46_v1.zip (zip SHA-256 `3aa36459…`;
  DMS46_v1.pt SHA-256 `4261c0d8…`); code and taxonomy from github.com/apple/ml-dms-dataset (main, read 2026-11-29).
- Licence: Apple's sample-code licence (use and modification permitted); record in
  ~/.cache/phase8j_models/dms46/model_record.json.
- Settings, as the authors' inference.py: longer side resized to 512 (Lanczos); ImageNet mean / std on the 0–255
  scale; the label map model(image)[0][0, 0], nearest-upsampled to full resolution; 1 s per image on CPU. Run in the
  existing segmentation environment, nothing installed.
- Features: ext_dms_bshare (a material-class boundary within 2 px, as a share of the contour) and ext_dms_sides (the
  two sides in different material classes, as a share of its Q2 points).

### Part 12 (addendum 5): Part 4 on the narrow-band base

- **Base:** illum_only_regions_v1 with Phase 8i's narrow band (r0 2, σ 2/3, cut-off 4; config
  configs/phase8i/illum_only_regions_v1_band2-4.yaml). Bundles read from outputs/phase8i/bundles/
  illum_only_regions_v1_band2-4. The base is recomputed through the pipeline and must equal those bundles' w bit for
  bit on all 80.
- **Variants** (each = the base + one change; regions v1 unchanged):
  - B1 / B2: resolver score_lightness_seg (the adopted score's Part 6 marks) at the out-of-fold 1% / 5% thresholds;
  - B3: policy extra_material = occlusion (the occlusion mask added to the material evidence of the subtraction; no
    graph nodes);
  - B4: min_relax_len 16;
  - B5: r_sub 4;
  - B6: resolver h35sb_glossy, radius 8, τ 2.5.
- **Evaluation** against the narrow-band base:
  - the combined metric's recall (i + b) and confusion on m, pass/fail and continuous, weighted and unweighted, paired
    95% image-bootstrap CIs; the merged-band rule and the contour rule (the base's relaxing node set);
  - confusion on lightness-like and chromatic m;
  - relaxed m weight by Phase 8h class, plus m newly relaxed (no 8h class);
  - the relaxed-area share (per-image mean of w < 0.5 and of w < 1);
  - glossy missed-shadow weight.
- **Bundles:** all six in outputs/phase8j/bundles12/.
- **Gate:**
  - every array of the bundle byte-identical to the narrow-band base bundle, except w and w_illum_term and the arrays
    the variant changes by design. Those are the graph's label / provenance / adjudication arrays and the delta
    arrays for the resolver variants (B1, B2, B6), and mask/unresolved where the suppressed set changes (B3, B5);
  - region arrays, group ids, isd and w_geom_term identical in every variant;
  - round trip through bundle_reader with the env-hash check;
  - determinism: w recomputed in the evaluation equals the bundle's (SHA-256).

### Part 13 (addendum 5): the shadow detector, then a pooled confirmation of the external cues

- **Shadow detector:** SynShadow DSDNet++ fine-tuned SynShadow → ISTD (approved patch: the downloaded copy's ResNeXt101
  constructor skips loading the separate backbone file; the checkpoint loaded with torch.load weights_only and
  strict=True).
  - Input: the Phase 8i 8-bit PNG resized to 480 × 640 (the authors' evaluation size; bicubic), ToTensor only (no
    normalisation, as their loader); output sigmoid(attn) upsampled bilinearly to full resolution.
  - Features (addendum 3):
    - ext_shadow_diff = the mean shadow probability over the strip pixels 4–8 px from the contour on one side minus
      the other, taking the dark side (the Q2 dark centre's side) minus the bright side. Strips: at each Q2 point,
      along the line to its dark centre and the mirrored line, pixels 4–8 px from the contour point; the median over
      the contour's points;
    - ext_shadow_bshare = the share of the contour's pixels within 2 px of a predicted shadow boundary (the 0.5
      contour of the probability map).
  - Part 10's protocol and per-model report.
- **Pooled confirmation:** all 80 train + val images.
  - 5 folds by image (rng(0) permutation of the sorted stems, fold = position mod 5).
  - The trees model (8e hyperparameters) with four feature sets: adopted (8e + seg_bshare + seg_sides); + PiDiNet;
    + shadow detector (if run); + both.
  - Per fold: the model fit on the other four folds. The 5% threshold is the 95th percentile of the training part's
    shadow-pair scores from an inner 4-fold cross-validation inside that training part (no in-sample scores). The
    held-out fold is scored with the fold model.
  - Reported, pooled over the 80 out-of-fold scores: AUC (lightness-like m vs shadows) and recall at the fold
    thresholds; the realised shadow FPR. The gain of each set over the adopted one, with a paired 95% image-bootstrap
    CI.
  - **Adoption rule:** a cue's features join the score if the pooled gain in recall at 5% is ≥ +0.03 and its 95% CI
    excludes 0.

### Part 14 (addendum 5): can offset continuity patches be placed?

- **σ_b:** 7g's per-contour penumbra widths from its sidecars (outputs/phase7g/sigma/illum_only_regions_v1_adaptive/
  <stem>.json, key sigma_b, by graph step-contour id; read-only; not refitted). Contours without a value get σ_b = 1.
- **Sample points:** every 4 px (cues.sample_points) on 8-connected components ≥ 16 px of the relaxing node set under
  the narrow-band base. The normal is the minor PCA axis of the component's pixels within 5 px. A point's σ_b is that
  of its graph step contour.
- **Patches:** one 5 × 5 patch per side, centred at offset d = min(3σ_b, 24) px along ± the normal.
- **A patch is unusable** if any of its pixels is material evidence (a p_mat ≥ 0.5 node within 2 px), in the band of a
  step contour ≥ 16 px (w < 1 under the narrow band, from relaxing nodes on contours ≥ 16 px), sky, invalid or
  saturated, or outside the image.
  - **Amended before any labelled computation:** "a long contour's band" means the band of another relaxed piece,
    not the sample point's own. A pixel is in another piece's band if its nearest relaxing node on a long contour
    (distance transform with indices) lies within the 4 px cut-off and belongs to a different 8-connected relaxed piece.
  - At offset 3 px (σ_b = 1) a 5 × 5 patch always overlaps its own 4 px band. Read literally, the rule would reject
    every such patch by construction. Own-band overlap is reported separately.
- **Reported, per set:**
  - the share of sample points with an unusable patch, by reason;
  - for shadow pairs, the share whose nearest sample point within 8 px has both patches usable (counts and weights);
  - the same at a fixed offset d = 4 px.

### Part 15 (addendum 6): score v4 and the normal-change re-test

- **Score v4:** the trees model (8e hyperparameters) on the adopted features (8e v1 + seg_bshare + seg_sides,
  base-plus masks) + ext_pidinet_mean.
- **Pooled cross-validation:** Part 13's, unchanged: all 80 images; 5 folds by image (rng(0) permutation of the sorted
  stems, position mod 5); the 5% threshold per fold from an inner 4-fold cross-validation of the training part's
  shadow-pair scores (inner folds rng(1 + k)).
- **Normal-change re-test:** v4 + normal_change (8f v2: the crossing contour's median DA3 normal change; missing
  allowed). It joins v4 if the pooled gain in recall at 5% (lightness-like m) is ≥ +0.03 and its paired 95%
  image-bootstrap CI excludes 0. The final score is v4, or v4 + normal_change if it joins.
- **Contour marks** (all 80 images, out of fold):
  - for each fold k, the final score's model fit on the other four folds;
  - thresholds at 1% and 5% from the inner cross-validation of that training part's shadow-pair scores;
  - every step contour (≥ 16 px) of each image in fold k scored with that model on contour-level features: 8f's
    contour features + the contour's seg_bshare / seg_sides (base-plus) + ext_pidinet_mean (+ the contour's
    normal change from 8f's ContourV2, if it joined).
  - A contour is marked at f if its score ≥ the fold's threshold at f.
  - Cache: outputs/phase8j/marks_v4/<stem>.npz (contour ids, logit, marks_0.01, marks_0.05; plus marks_bound for
    Part 16) and manifest.json (thresholds per fold, every file's SHA-256).
- **Reported:** the pooled realised shadow FPR at 1% and 5% at pair level (the cross-validation scores) and at contour
  level (shadow pairs whose crossing contour is marked); the share of contours marked, per set.

### Part 16 (addendum 6): the corrected brightness bound as a separate rule

- **Bound:** the contour-level margin (8f contour features: the median over its Q2 darkening points of dark·n̄ + |ρ| −
  anchor_med; higher = material).
  - Per fold, the threshold is the 99th percentile of the training part's shadow pairs' pair-level margin (all of
    them, no model), applied to the held-out fold's contours. marks_bound = margin ≥ that threshold; a contour without a
    margin is not marked.
- **Mechanism:** resolver score_marks (the 8f relax rule on the marks cache; a marked contour's step nodes get p_mat =
  1, tag "lightness_edge"; affects_regions False; the cache pinned by SHA-256) with rule "score5" or "score5_or_bound".
- **Arms on the narrow-band base:** score marks at 5% alone, and score marks at 5% OR the bound.
- **Reported** (the union against score-alone):
  - recall and confusion, pass/fail and continuous, paired 95% CIs (merged band; the contour rule alongside);
  - relaxed hard-material-edge (8h class A) weight removed;
  - the overlap between the rules: contours marked by each, both, either; hard edges caught by each, both, either.
- **Registered rule:** the bound joins the combined bundle if the union lowers weighted pass/fail confusion by ≥ 0.01
  against score-alone, with weighted pass/fail recall falling by ≤ 0.01 on each set (point estimates).

### Part 17 (addendum 6): the combined bundle

- **Combined:** the narrow band + resolver score_marks at 5% (rule score5_or_bound if the bound joined, else score5) +
  r_sub 4 + min_relax_len 16 + extra_material occlusion + resolver h35sb_glossy (radius 8, τ 2.5). Order of
  resolvers: h35sb, h35sb_glossy, score_marks.
- **Evaluation** against the narrow-band base:
  - recall and confusion (pass/fail and continuous, weighted and unweighted, paired 95% CIs; merged band and contour
    rule);
  - confusion on lightness-like and chromatic m; relaxed m weight by Phase 8h class plus newly relaxed;
  - glossy missed-shadow weight; the relaxed-area share (w < 0.5 and w < 1).
- **Leave-one-out:** five arms, each the combination minus one component (score marks, r_sub 4, short-contour gating,
  occlusion, glossy release). Each component's contribution is its arm minus the combination, with paired CIs.
- **Bundles:** the combination in outputs/phase8j/bundles17/. Gate as Part 12:
  - region arrays, group ids, isd and w_geom_term identical to the narrow-band base;
  - only w, w_illum_term, the graph label / provenance / adjudication arrays, the delta arrays and mask/unresolved
    may differ;
  - round trip with the env hash; w equal to the evaluation's.

## Phase 8k (parallel): linking v2, groups joining a material's lit and shadowed parts (registered 2026-11-30, before the first labelled computation)

Owner-approved scope (requirement from the project lead: regions of the same material, however disjoint, must end with
the same reflectance up to texture). Nothing is adopted. Branch prep-8k from prep-8j HEAD (d66d4e5). CPU only
(run_cpu.sh; ≤ 28 threads, 1 per pool worker). Train + val only; the 42 and the 38 reported separately, and train / val
where stated. Counts and weights throughout. The GPU session's worktree and outputs are only read (Part 5).

Code: `edge_pipeline/linking_v2.py`, `tools/phase8k.py`. Outputs: `edge_pipeline/outputs/phase8k/`.

**Common:**
- **Units and regions:** the S1 units, S2 regions and RAG of regions v1 (the working_default_regions_v1 bundles:
  region/s1_units, s2, rag; s1_units checked against the S1 cache), as Phase 8b Part L.
- **Unit nodes:** linking.nodes (Phase 8b): linkable iff area ≥ A_min, core statistics and the 8a texture energy exist.
  Core pixels = regions.unit_core.
- **Pairs:** v1.1 i / b / m with the Phase 4b descriptors (w4 = |s(4)|), and d_R / d_L by the grader's kind rule
  (d_R: same material, either illumination; d_L: same illumination, different material), unweighted. Study 1 class
  (labels.angle_classes) for every pair. Pair end → S2 region, and → S1 unit, by patch majority
  (region_eval.end_label).
- **Rates:** ratio of sums, |s(4)|-weighted and unweighted (d pairs unweighted only), 95% image-bootstrap CIs
  (harness.boot_index, 2000 draws).
- **ρ:** Q2's per-image shadow depth (K = 1; the phase8d_rev ρ cache, SHA-checked, regions_v4.load_rho). ρ < 0 (a
  darkening along n). An image with ρ undefined gets no lit–shadow links.

### Part 1: illumination state per S1 unit

- **Detector:** SynShadow DSDNet++ (Phase 8j Part 13), its cached per-pixel shadow probability
  (outputs/phase8j/ext/synshadow/<stem>.npz, at image resolution). Its files' SHA-256s are recorded with the outputs.
- **Unit probability** p_u = the mean shadow probability over the unit's core pixels (regions.unit_core, which falls
  back to the unit's valid pixels when the core is too small); undefined for a unit with neither.
- **State (thresholds registered):** lit iff p_u ≤ 0.3; shadowed iff p_u ≥ 0.7; uncertain otherwise (and when p_u is
  undefined).
- **Reported:** units per state (count, and share of units, of linkable units and of valid pixels), per set and per split.
- **Agreement with the annotated shadow pairs** (i):
  - dark end = the end whose square patch (the pair's half-size, centre rounded) has the lower mean log-RGB over valid
    pixels; the other end is the bright end;
  - each end's state is its S1 unit's (patch majority on the units);
  - reported: the 3 × 3 table of (dark-end state, bright-end state), weighted and counts; the share with the dark end
    shadowed (the registered agreement), and with dark shadowed and bright lit;
  - the same share with the state read directly from the patch's mean probability (same thresholds), to separate the
    detector from the unit aggregation;
  - for reference, the same table on lightness-like and chromatic m pairs (a dark-shadowed / bright-lit m pair is a
    potential lit–shadow false link).

### Part 2: link tests

Applied identically to unit nodes (Part 2 diagnostics) and region nodes (Part 3). For two nodes a, b with levels ℓ,
unit ISDs u, chroma distance D_mu (regions.region_distance's form, linking.pairwise_dmu; regions v1 builder params) and
texture match D_tg (linking.pairwise_dtg, the 8a form): n̄ = unit(u_a + u_b), Δ = ℓ_a − ℓ_b.
- **Same-light link:** allowed when both are lit, or both shadowed, or either is uncertain (my reading of "uncertain
  units only take same-light links": an uncertain node may take a same-light link with a node of any state, never a
  lit–shadow link). Test: |Δ·n̄| ≤ 0.2 (Phase 8b's δ∥ at its pick), D_mu ≤ τ_c and D_tg ≤ τ_c.
  - d_same = max(|Δ·n̄| / 0.2, D_mu / τ_c, D_tg / τ_c).
- **Lit–shadow link:** allowed when one is lit and the other shadowed. With s = (ℓ_shadowed − ℓ_lit)·n̄ (the darker
  unit's difference along n): the shadowed node must be the darker (s < 0), and |s − ρ| ≤ δ, D_mu ≤ τ_c, D_tg ≤ τ_c.
  - d_ls = max(|s − ρ| / δ, D_mu / τ_c, D_tg / τ_c); ∞ if s ≥ 0 or ρ is undefined.
- **A lit–lit or shadowed–shadowed pair never takes the lit–shadow test, and a lit–shadowed pair never the same-light
  test.** d = d_same or d_ls by the pair's states; the link test passes iff d ≤ 1.
- **Cannot-link:** two nodes on either side of a directly covered material boundary, i.e. a keep_split unit edge of the
  v1 RAG (linking.cannot_regions at region level; at unit level, the edge's two units): d = ∞.
- **Part 2 diagnostic (unit level, no grouping):** the number of passing unit links by type (same-light, lit–shadow)
  and by state pair, per set; and the direct unit-link rates on pair ends (pairs whose two end units are different
  linkable units and pass the test): d_R, d_L, m, i, by type.

### Part 3: region-level groups without chaining

- **Region node** (from its linkable units): its lit part = its lit units, shadowed part = its shadowed units,
  uncertain part = its uncertain units (each part = the union of those units' core pixels).
  - Region state: lit if the lit part has ≥ 64 core pixels; else shadowed if the shadowed part has ≥ 64; else
    uncertain if the uncertain part has ≥ 64; else the region is not linkable (a singleton). A region with both a lit
    and a shadowed part ≥ 64 px is "mixed" and links as lit; mixed regions are counted.
  - **Robust level** of the chosen part: tile the image in 16 × 16 px blocks; each block holding ≥ 32 of the part's core
    pixels gives a block mean of log-RGB (no block qualifies: the part's mean is the one block). The part's ISD is the
    normalised median of its pixels' isd. Blocks are ranked by brightness (block mean · ISD), and the level is the
    block mean at the 0.9 quantile (nearest rank, ⌈0.9·n⌉-th of n ascending). "A high quantile of block means over the
    region's lit units" is read as image-grid blocks over the lit units' core pixels (my reading).
  - D_mu's covariance and noise, and the texture energy (median in-plane log-gradient energy, linking.grad_energy),
    come from the same pixels.
- **Groups:** complete-linkage agglomerative clustering (scipy, method "complete") on the region-node distance d of
  Part 2 (∞ entered as 1e9), cut at d ≤ 1. Every pair of regions in a group then passes the link test (no chaining).
  Non-linkable regions are singletons. Group ids per region over regions v1's S2.
- **Grid (registered):** τ_c ∈ {2 (lo, the veto threshold), 1 (lo/2)} × δ ∈ {0.3, 0.5}: 4 configs, named
  tc<τ_c>_d<δ>.
- **Written:** outputs/phase8k/groups/<config>/<stem>.npz (region_group, region_state, region_level, region_isd) and
  outputs/phase8k/state/<stem>.npz (unit_prob, unit_state, linkable).

### Part 4: precision and coverage

All rates are over pairs whose two ends lie in different S2 regions ("split" pairs); a pair is grouped if its two end
regions share a group.
- **Precision (link-induced false links):**
  - m pairs grouped (weighted and counts); d_L pairs grouped (count and rate);
  - the pooled false-link rate on m ∪ d_L (unweighted counts, Phase 8b);
  - lightness-like and chromatic separately (m, d_L);
  - each false link's type: whether its two end regions are lit–shadowed (a group's lit–shadow link) or same-light;
  - b pairs grouped (weighted), for information.
- **Coverage:**
  - d_R coverage: split d_R pairs grouped (unweighted), also by the pair's annotated illumination (same / different)
    and by class;
  - shadow pairs: split i pairs grouped (weighted and counts), by class;
  - the share of regions in multi-region groups (count, valid-pixel share), and groups containing both a lit and a
    shadowed region.
- **Selection (the 60 train images, point estimates):** admissible iff the pooled false-link rate ≤ 0.05 and d_L false
  links ≤ 2 (count). Among admissible configs, the highest d_R coverage; ties: the higher weighted shadow-pair
  coverage, then the smaller τ_c, then the smaller δ. None admissible: nothing is selected.
- **Confirmation (the 20 val images, with CIs):** the pick is confirmed iff on val its pooled false-link rate ≤ 0.05,
  d_L false links ≤ 2, and the lower CI bound of its d_R coverage is > 0. Reported for every config.
- **Reference row:** Phase 8b's pick (dp0.2_tc2_average_k1, outputs/phase8b/linking; the D2 groups) under the same
  metrics.

### Part 5: the anchor's demand (selected config; also Phase 8b's pick for reference)

- **Solutions (read-only, the GPU session's saved outputs, training/outputs/phase7l/runs/):**
  - the flattening reference, C_an_bg__illum_only__lam1 (x = (a, b); log L = a·n + b·g, n = the illum_only_regions_v1
    bundle isd);
  - D1, Vb__D32__clip (log L = a·n + b·g, n = the Vb bundle isd: outputs/phase7g/bundles/
    illum_only_regions_v1_scorerelax_fpr0.1_adaptive).
  - ℓI exactly as the grader loads it (metrics core.io.load_image). ℓR = ℓI − log L.
- **Core pixels** (Phase 7l Part H): a region's pixels in the solution's bundle eligible mask (not band, sky,
  saturated or small). The bundle s2 must equal regions v1's s2 (checked; a mismatch stops).
- **Region level:** ℓR_r = the mean of ℓR over r's core pixels (per channel). Regions with no core pixel are skipped.
- **Group anchor:** c_g = argmin_c Σ_{r ∈ g} ω_r ‖ℓR_r − c‖ (the D2 term's Charbonnier with ε → 0: the weighted
  geometric median by Weiszfeld, to a 1e-6 relative change; ε 1e-3 in the denominator), ω_r = core pixel count, over
  the group's regions with core pixels. Only groups with ≥ 2 such regions count.
- **Demand per region:** o_r = RMS over channels of (ℓR_r − c_g): how far the region's level would have to move to
  match its group, equivalently the lighting change asked of it.
- **Reported, per solution:** the distribution of o_r (median, quartiles, p90; unweighted and core-pixel-weighted),
  overall, by region state, and by group kind (groups with a lit and a shadowed region vs same-light groups); the same
  for Phase 8b's pick; against D2's recorded figure (Phase 7l Part H: median 0.39, p90 1.03, which measured D2's
  jointly solved anchor against D1's lighting; the comparison is flagged as not identical).
- **Where the demand falls:** for annotated split pairs grouped together, the mean demand of their two end regions,
  by pair type (i and d_R: correct links; m and d_L: false links).

### Amendment to Phase 8k (owner-approved 2026-11-30; registered before the first labelled computation; supersedes the parts named)

Nothing above was computed before this amendment. Part 1 is unchanged.

- **Nodes and groups (replaces Part 3's region nodes):** the nodes are the S1 units of regions v1, and groups are
  formed at unit level by complete linkage (scipy "complete" on the Part 2 distance d, ∞ entered as 1e9, cut at
  d ≤ 1).
  - **Unit level:** linking.nodes' robust level (the median core log-RGB), median core ISD, core covariance and noise,
    and the 8a texture energy.
  - **Participating units:** every unit with core statistics and a texture energy. A unit with area ≥ A_min is
    "anchoring"; a unit below A_min is "small".
  - **Small units take part only through same-light links:** any pair involving a small unit has d_ls = ∞, so a small
    unit joins a group only if it passes the same-light test with every member.
  - **Small units never anchor a group:** a cluster with no anchoring unit is dissolved into singletons, and small units
    get no weight in Part 5's anchor.
  - Region-level nodes, region robust levels and the region state rule are dropped. The 16 × 16 px block level is
    kept only for the Part 3 validation below.
- **Cannot-link evidence (added to Part 2):** d = ∞ for:
  - (a) the two units of a keep_split RAG edge (the v1 rule; as registered, now at unit level);
  - (b) the two units of a RAG edge separated by a step contour that score v4 marks as material at its 1% threshold.
    Separation: the edge's Γ pixels within 2 px of a step.raw contour (≥ 16 px, cues numbering) vote for the nearest
    contour pixel's contour. The edge is cut iff the majority contour is marked (marks_0.01 in outputs/phase8j/
    marks_v4, out of fold, manifest SHA-pinned) and its voters are ≥ 50% of |Γ|;
  - (c) a lit–shadow candidate pair whose link would make the corrected brightness bound fire: the darker unit's
    level·n̄ + |ρ| − anchor_med > 0 (anchor_med = Q2's 99.5th percentile of log-RGB along the image's median ISD). My
    reading: the bound applies to lit–shadow pairs only, since only those imply brightening by ρ.
  - Part 2's diagnostic adds the number of candidate links (d ≤ 1 before the cannot-links) each source removes.
- **Brightness-bound validation (after Part 3; new):**
  - For every lit–shadow pair (u lit, v shadowed) inside a final group, the implied lit appearance of v is its robust
    upper brightness plus the link's lift: b_v + (ℓ_u − ℓ_v)·n̄.
    - b_v = the 0.9-quantile 16 × 16 block brightness along n̄ over v's core pixels (blocks with ≥ 32 of them; none:
      the core mean).
  - The link is dropped if that exceeds the image's 99.5th-percentile level along n (Q2's anchor_med). The pair is set
    to ∞ and the clustering rerun; this repeats until no group holds a violating pair.
  - Reported: links removed (per round and in total), units leaving groups, and Part 4's metrics before and after.
    The groups after validation are the config's groups.
- **Part 4, population and coverage (amended):**
  - a pair is grouped iff its two end units (patch majority on the S1 units) are in one unit group;
  - "link-induced" rates use pairs whose two ends lie in different S2 regions, as registered, plus the population with
    ends in different S1 units, for information;
  - **added coverage:** the share of shadow pairs (i) whose lit and shadowed units land in one group, i.e. dark-end
    unit and bright-end unit grouped (weighted and counts), over i pairs with ends in different units, and over those
    whose dark end is shadowed and bright end lit (Part 1 states). This is the non-local shadow removal the anchor
    would deliver.
  - "regions in multi-region groups" becomes units in multi-unit groups (count, valid-pixel share) and S2 regions
    touched by a group spanning ≥ 2 regions.
  - The selection and confirmation rules are unchanged.
- **Part 5 (amended):** unit-level levels against the group anchor.
  - A unit's core pixels are its pixels in the solution bundle's eligible mask, and ℓR_u is the mean ℓR over them.
  - c_g = the weighted geometric median over the group's anchoring units with core pixels (ω = core count).
  - Demand o_u = RMS over channels of (ℓR_u − c_g), for every unit with core pixels in a group with ≥ 2 such units
    and ≥ 1 anchoring unit.
  - Phase 8b's reference groups are taken to unit level (each unit takes its S2 region's group).
- **Written:** outputs/phase8k/groups/<config>/<stem>.npz now holds unit_group (before and after the validation) and
  the per-unit state; outputs/phase8k/state/<stem>.npz as registered.

## Phase 8l (parallel): new cues for lightness-like material edges (registered 2026-11-30, with its addendum, before the first labelled computation)

Owner-approved scope; nothing is adopted. Branch prep-8l from prep-8k HEAD (ad8ab14). CPU only (run_cpu.sh, ≤ 28 threads,
1 per pool worker). Train + val only; the 42 and the 38 separately; counts and weights. Code: `edge_pipeline/cues_8l.py`,
`edge_pipeline/gbt_mono.py`, `tools/phase8l.py`. Outputs: `edge_pipeline/outputs/phase8l/`.

**Common:**
- **Pairs:** the v1.1 pairs with the Phase 4b descriptors and the Phase 8f feature rows' validity (as the pooled score
  rows of Phase 8j). Shadow pairs = i (negatives throughout). Lightness-like material pairs = m of Study 1 class
  lightness. **Hard material edges** = Phase 8h class A (outputs/phase8h/records, p4.cls = "A"). Coinciding pairs = b.
- **Pair → contour:** the pair's crossing step contour (Phase 8g records' cid; step.raw 8-components ≥ 16 px, cues
  numbering). A pair without one has the contour features missing.
- **Qualifying at τ* = 0.30 (addendum 1):** the grader's image step ‖ΔℓI‖ > 0.30, with ΔℓI the difference of the
  grader's own end-patch medians of ℓI (metrics core: prepare_pair's sIA / sIB medians, the channel norm). Every
  separation is reported twice: on all pairs, and with both positives and negatives restricted to qualifying pairs.
- **Single-cue separation:** AUC = P(positive > negative) + ½ P(tie), unweighted, 95% image-bootstrap CI (2000
  draws), over pairs where the feature exists (coverage reported). Recall at shadow FPR f ∈ {1%, 5%}: threshold =
  the (1 − f) quantile of the same set's shadow-pair values, in the registered direction; missing = not caught. Also
  the weighted (w4) recall.
- **Pooled score protocol (Parts 2 and 4):** as Phase 8j Part 15. All 80 images, 5 folds by image (rng(0)
  permutation of the sorted stems, position mod 5), numpy trees (8e hyperparameters), positives lightness-like m,
  negatives i, the 1% / 5% thresholds per fold from an inner 4-fold cross-validation of the training part's shadow
  scores (rng(1 + k)). The current score is v4 (8e features + seg b-plus + PiDiNet). Gains are pooled recall-at-5%
  differences with 95% image-bootstrap CIs.

### Part 1: texture continuity on log-image gradients (per step contour)

- **Log image:** ℓY = log of the channel mean of the linear image (valid pixels; the frozen common loaders).
  Gradient: central differences of ℓY (pixels whose 4 neighbours are valid).
- **Noise model:** per pixel, var(Y) = Σ_c (g_c I_c + r²_c) / 9, with (g_c, r²_c) from common.estimate_noise_robust
  (corrected before any computation: regions.Image's estimate_noise overstates low-intensity noise 10–50×), so
  var(ℓY) = var(Y) / Y². The expected gradient energy under noise alone is σ²_∇ = Σ over the four neighbours' var(ℓY) / 4.
  z = |∇ℓY| / σ_∇.
- **Sides:** the pixels 3–12 px (Euclidean) from the contour whose nearest contour pixel (distance transform over all
  contours) belongs to it. A pixel is on the bright side if (p − q) · ∇L₄(q) > 0, with q its nearest contour pixel and
  L₄ = importance.smooth(importance.lum(img), 4), otherwise on the dark side. Each side needs ≥ 20 pixels, else the
  features are missing.
- **Statistics per side:**
  - orientation histogram: 8 bins of gradient orientation mod π, weighted by |∇ℓY|, normalised to sum 1;
  - the distribution of log₂ z.
- **Features:**
  - tex_orient = ½ L1 distance between the sides' orientation histograms;
  - tex_mag = the two-sample Kolmogorov–Smirnov statistic between the sides' log₂ z;
  - tex_dist = (tex_orient + tex_mag) / 2, the registered Part 1 feature;
  - higher = material.
- **Both smooth:** both sides' median z² ≤ 4 (the texture-energy floor, 4× the noise-only expectation). Pairs on
  both-smooth contours are reported separately (AUC and recall within the flagged and unflagged groups).
- **Reported:** AUC and recall at 1% / 5% for hard material edges vs shadow pairs and for all lightness-like m vs
  shadow pairs, on the 42, the 38 and all 80, all pairs and τ*-qualifying, for tex_dist and each component.

### Part 2: shadow-detector sidedness

- **Features (per contour):** at each Q2 darkening point of the contour, the mean SynShadow probability over the 5 × 5
  strip 4–8 px towards the point's dark centre (lateral −2..2; as Phase 8j's ext_shadow_diff), p_dark, and the same on
  the mirrored side, p_bright. Contour values are the medians over its points: shadow_pdark, shadow_pbright, and
  shadow_sdiff = p_dark − p_bright.
- **(a) Protect rule:** a pair caught by score v4 at the 5% threshold is released (not caught) if its contour has
  p_dark ≥ 0.7 and p_bright ≤ 0.3. The thresholds are unchanged. Reported: recall and realised shadow FPR at 5%
  (and 1%), with and without protection.
- **(b) Constrained features:** v4 + shadow_pdark (monotone decreasing: a higher darker-side shadow probability never
  raises the material score) + shadow_pbright (unconstrained). shadow_sdiff is not added, since it would bypass the
  constraint.
  - Trees: gbt_mono, the 8e trees with the standard monotone constraint. A split on a constrained feature is
    admissible only if the left-child value ≥ the right-child value (decreasing). Leaf values are clipped to bounds
    inherited from the ancestors, and a constrained split passes the midpoint of its children's values as the upper
    bound to the right child and the lower bound to the left. All other settings are as the 8e trees, and the result
    is scored by shadow_score.score.
- **Reported:** pooled recall at 5% (and 1%) and realised FPR for v4, v4 + protect, v4 + (b); the gains against v4
  with CIs; the same on the hard material edges.

### Part 3: shadow-direction consistency

- **Confident shadow contours** of an image: contours of ≥ 64 px whose out-of-fold score v4 logit (outputs/phase8j/
  marks_v4, the image's own fold, so its labels are unused) is ≤ the fold's 5% threshold − 2.
- **Orientation:** a contour's orientation is the doubled-angle mean of its pixels' ∇L₄ orientations weighted by
  |∇L₄|, i.e. the edge-normal axis mod π.
- **Image dominant orientation:** the doubled-angle mean over its confident shadow contours, each weighted by its pixel
  count and the resultant length. For a confident contour itself, its own contribution is left out.
- **Feature:** shadow_angle = the angle between a contour's orientation and the dominant one, in [0°, 90°]; missing if
  fewer than 3 confident contours (others than itself) exist. Higher = material.
- **Reported:** as Part 1.

### Part 4: combined refit

- In the pooled protocol, each part's features are added to v4 alone:
  - Part 1: tex_orient, tex_mag, both_smooth;
  - Part 2: (b) as defined;
  - Part 3: shadow_angle.
  A part qualifies if its pooled recall-at-5% gain ≥ +0.03 with a CI excluding 0.
- All qualifying parts' features are added together and refit (with the monotone trees if Part 2 qualifies).
- **Reported:** the new score's AUC and recall at 1% and 5% on lightness-like m and on the hard material edges, against
  v4. If no part qualifies, only the per-part results are reported.

### Part 5: witness linking (input to Phase 8k)

- On Phase 8k's units, states and link test at its pick tc2_d0.5 (with all cannot-links).
- **Confident shadow edge:** a RAG edge whose boundary-pixel majority contour (≥ 50% of |Γ| within 2 px, as Phase 8k's
  marked-edge rule) is a Part 3 confident shadow contour.
- **Witness:** an adjacent pair (a lit, b shadowed) of anchoring units across a confident shadow edge that passes the
  lit–shadow link test (colour, texture, depth).
- **Witnessed link:** a lit–shadow unit link (u lit, v shadowed, any distance, passing the test) is witnessed if some
  witness (a, b) has u = a or u passes the same-light test with a, and v = b or v passes the same-light test with b.
  That is the colour / texture cluster of the witness.
- **Pairs:** d_L and d_R (and m, i for reference) whose two end units are anchoring, one lit and one shadowed. Reported:
  - n;
  - direct lit–shadow links allowed without the witness requirement and with it;
  - the false-link rate on d_L (and m) and the d_R coverage, both ways;
  - witnesses per image.

### Part 6 (addendum 2): depth excess for coinciding edges

- **Shadow-like contours:** Part 2's shadow_pdark ≥ 0.7 and shadow_pbright ≤ 0.3.
- **Feature:** depth_excess = |d_c − ρ|, with d_c the median depth of the contour's Q2 darkening points and ρ the image's
  Q2 shadow depth. Higher = coinciding.
- **Reported:** coinciding pairs (b) vs shadow pairs (i), both restricted to pairs on shadow-like contours: AUC and
  recall at 5% shadow FPR (also 1%), all pairs and τ*-qualifying; coverage.

## Phase 8m (parallel): two-stage grouping with the witness rule, strict cannot-links, annotation queue (registered 2026-11-30, before the first labelled computation)

Owner-approved scope; nothing is adopted. Branch prep-8m from prep-8l HEAD (ae59a4b). CPU only (run_cpu.sh). Train +
val only; the 42 and the 38 separately; val reported with and without taiwei_cui_084. Code: `edge_pipeline/linking_v3.py`,
`tools/phase8m.py`. Outputs: `edge_pipeline/outputs/phase8m/`. Fine pieces = the S1 units of regions v1, with Phase 8k's
nodes, states (outputs/phase8k/state), anchoring rule (area ≥ A_min) and ρ / anchor_med.

### Part 0: the cannot-link score (ruling 3)

- **Score v5** = v4 (8e features + seg b-plus + PiDiNet) + shadow_pdark (monotone decreasing) + shadow_pbright
  (unconstrained), gbt_mono trees.
- **Fit:** the Phase 8l pooled protocol (lightness-like m vs i, all 80, 5 folds by image, inner 4-fold thresholds at
  1% and 5% shadow FPR per fold).
- **Contour marks, out of fold:** each image's contours are scored by its fold's model on their contour features (Phase
  8j Part 15's contour features + Phase 8l's contour sidedness).
  - marks_0.01 = logit ≥ the fold's 1% threshold;
  - confident shadow = logit ≤ the fold's 5% threshold − 2 and ≥ 64 px.
  - Cache: outputs/phase8m/marks_v5/ (manifest with the thresholds and each file's SHA-256).
- **Reported:** pooled recall and realised shadow FPR at 1% / 5% against v4, and contours marked per set.
- **Cannot-links (pieces):** keep_split RAG edges, and RAG edges separated by a contour marked at 1% by v5 (Phase 8k's
  ≥ 50%-of-Γ majority rule).

### Part 1: two-stage grouping

- **Stage 1, same-light clusters:**
  - Pieces link under the same state only (both lit or both shadowed; uncertain pieces stay singletons).
  - Test: |Δ·n̄| ≤ 0.2, D_mu ≤ τ_c, D_tg ≤ τ_c (Phase 8k's same-light test), with the cannot-links at ∞.
  - Complete linkage (scipy) cut at d ≤ 1. Clusters without an anchoring piece are dissolved; small pieces take part
    only here.
- **Cluster node:** for a cluster with ≥ 1 anchoring piece, the medians over its anchoring pieces of the piece level
  (per channel), ISD (renormalised), covariance, noise and texture energy. Its state is its pieces' state.
- **Witnesses:** a RAG edge across a confident shadow contour (v5; ≥ 50%-of-Γ majority) between an anchoring lit piece
  a and an anchoring shadowed piece b that passes Phase 8k's lit–shadow test at (τ_c, δ) and is not a cannot-link.
- **Stage 2:** a shadowed cluster S links to a lit cluster L when all hold:
  - (i) witness: some witness (a, b) with (a ∈ L or a passes the same-light test with L's node) and (b ∈ S or b
    passes it with S's node);
  - (ii)–(iv) Phase 8k's lit–shadow test on the cluster nodes: D_mu ≤ τ_c, s = (ℓ_S − ℓ_L)·n̄ < 0 with |s − ρ| ≤ δ,
    D_tg ≤ τ_c. Phase 8k's corrected-bound cut (ℓ_S·n̄ + |ρ| − anchor_med > 0) applies as there;
  - (v) the brightness-bound validator: b_S + (ℓ_L − ℓ_S)·n̄ ≤ anchor_med, with b_S the 0.9-quantile 16 × 16 block
    brightness along n̄ over S's anchoring pieces' core pixels.
- **Joining:** candidates in ascending stage-2 distance d (ties: cluster ids).
  - Each shadowed cluster joins at most one lit cluster's group.
  - A join is refused if any cannot-link connects a piece of S with a piece already in the group.
  - A group = one lit cluster plus the shadowed clusters joined to it. There is no chaining between lit clusters.
- **Grid (registered):** τ_c ∈ {2 (lo), 1 (lo/2)} × δ ∈ {0.3, 0.5}, named tc<τ_c>_d<δ>; τ_c applies to both stages.
- **Written:** outputs/phase8m/groups/<config>/<stem>.npz (unit_group, stage-1 cluster, cluster state).

### Part 2: evaluation

- **Population and metrics:** as Phase 8k Part 4 and its amendment. Pairs with ends in different S2 regions; grouped
  iff the two end pieces are in one group.
  - **Coverage:** d_R grouped (unweighted; by annotated illumination); shadow pairs whose dark (shadowed) and bright
    (lit) pieces land in one group (weighted and counts; over ends in different pieces, and over ends in different
    regions).
  - **Precision:** m grouped (weighted, counts; lightness-like and chromatic), d_L grouped (count, rate), and the
    pooled false-link rate on m ∪ d_L (unweighted).
- **Selection (train, point estimates):** admissible iff the pooled false-link rate ≤ 0.05. Among admissible configs,
  the highest d_R coverage; ties: the higher weighted shadow-pair coverage, then the smaller τ_c, then the smaller δ.
- **Confirmation (val, CIs):** the pick's val pooled false-link rate ≤ 0.05 and the lower CI bound of its val d_R
  coverage > 0. Reported on val and on val without taiwei_cui_084; the registered confirmation is on all of val.
- **On the same tables:** Phase 8k's best (tc2_d0.5, outputs/phase8k/groups), and the witness-only variant (Phase 8k's
  pick with every unwitnessed lit–shadow unit link set to ∞, Phase 8k's cannot-links and validation; the witness test as
  Phase 8l Part 5).

### Part 3: anchor demand

- As Phase 8k Part 5 (amended), with each piece's level = the per-channel **median** of ℓR over its core pixels (the
  solution bundle's eligible mask).
  - c_g = the weighted geometric median of the group's anchoring pieces' levels (ω = core count).
  - o_u = RMS over channels of (ℓR_u − c_g), for every piece in a group with ≥ 2 such pieces.
- Against the flattening reference's and D1's saved solutions (read-only). Done for the pick, and for Phase 8k's best
  for comparison.

### Part 4: annotation queue (generated only; nothing is labelled)

- **Candidates** (train images, the pick):
  - "linked": a stage-2 join (S into L's group);
  - "near": a lit–shadowed cluster pair passing the witness requirement or not, with stage-2 distance in (1, 1.5].
  - Each candidate becomes one piece pair: an anchoring lit piece of L and an anchoring shadowed piece of S in
    different S2 regions, drawn uniformly (no such pair: dropped).
- **Draw:** 75 linked and 75 near, uniformly without replacement over all train candidates, with numpy rng(0); if one
  kind has fewer, all of it is taken and the total is reported. The 150 are shuffled with rng(1).
- **Crops:** the tone-mapped image (common.tone). For each piece, its bounding box padded by 32 px (at least 128 px),
  with the piece outlined. The two crops are scaled to 256 px high and placed side by side (lit left), and written to
  queue/<item>.png.
- **queue/queue.csv:** item, stem, crop file, lit piece id, shadowed piece id, and an empty label column (same material /
  different material / unsure). queue/key.csv (kept apart) holds the decision and the distance components.

## Phase 8n (parallel): first-run report additions and the taiwei_cui_084 diagnostic

These are registered before any error, pass/fail or Split value below is computed. Pair positions were already looked
at, but only as geometry. Methods:
- the network (U-Net, step 14,000);
- the per-image optimum of its loss (C_an_bg__illum_only__lam1);
- all-in-R (trivial).

Predictions are formed exactly as main training/tools/phase7m_part0.py does, and the grader is the main metrics env.
Train and val only.

### 1. Optimum overlay on maps.html

A second toggle draws the optimum's pass/fail at τ* = 0.30 on the optimum's R and L panels.
- **Pairs:** the network overlay's own pairs (kind i or m, not excluded at τ*), matched by (image, pair id).
- **Exclusions must agree:** the optimum's exclusions at τ* must equal the network's on every drawn pair, or the build
  stops.
- **Style:** colours and strokes are the network overlay's (green pass, red fail; solid shadow, dashed material).
- **Unchanged outputs:** numbers.json and tables.md must come out byte-identical to the recorded hashes. Only
  maps.html changes.

### 2. Val Split averaged per image

Computed for each image s and τ ∈ {0.10, 0.30}:
- **Per-image rates:** ER_i(s) and ER_m(s) are the grader's failure rates over that image's pairs eligible at τ
  (widened rule, used_in_loss pairs left out, as in the headline).
- **Per-image Split:** Split(s) = (ER_i(s) + ER_m(s)) / 2, defined only when both rates are.
- **Per-image average:** the unweighted mean of Split(s) over the images where it is defined. Images where it is
  undefined are left out and counted.
- **CI:** 95% percentile bootstrap over those images, B = 2000, numpy default_rng(0).
- **Reported:** beside the pooled (headline) Split, for the network, the optimum and all-in-R, on val and on val
  without taiwei_cui_084.
- **Output:** a new file, per_image_split.json / .md, written next to the report.

### 3. taiwei_cui_084 diagnostic (its kind-i pairs, i.e. the shadow pairs)

**Position group**, from the pair midpoint (mx, my) in image pixels, checked in this order:
1. *upper rail line* if my < 0.129·mx + 55;
2. otherwise *lower rail band* if my < 230;
3. otherwise *wall cast shadow* if mx ≥ 700 and my < 360;
4. otherwise *steps*.

The rule was set from the geometry alone, and reproduces the counts the owner read off the overlay (51 / 33 / 6 / 7).

**Endpoint patches:** the grader's own patch pixels (metrics core.patches.patch_index, valid pixels only), at each
endpoint's (x, y, r).

**Fine piece and merged region:**
- The fine piece is the regions v1 S1 unit (working_default_regions_v1 bundle, region/s1_units). The merged region is
  its S2 label (region/s2), the regions the flattening loss anchors.
- Both are read at the endpoint's centre pixel (round(y), round(x)). The number of distinct pieces and regions under
  each patch is reported too.
- **Shares a merged region:** the two centre pixels' S2 labels are equal.

**Touches a detected material edge**, under three definitions, each reported separately:
- **(a) and (b) material contours:** a patch pixel lies within the 3 × 3 neighbourhood of a step contour marked
  material by Phase 8j marks_v4 (the out-of-fold contour logits on the step.raw contours) at (a) 1% or (b) 5%.
- **(c) region boundary:** the patch's 3 × 3-dilated pixels carry more than one S2 label, i.e. it touches a merged-region
  boundary.

**Touches the rail:**
- **Rail mask:** the two hand-traced tube outlines below. The top and bottom edges are piecewise linear through the
  points, in (x, y). They were traced on the tone-mapped image, and are approximate to about ±3 px.
  - Upper rail, top: (0, −10), (70, 0), (530, 62), (950, 126), (1023, 137).
  - Upper rail, bottom: (0, 5), (70, 15), (530, 85), (950, 146), (1023, 157).
  - Lower rail, top: (0, 161), (70, 163), (530, 181), (950, 192), (1023, 194).
  - Lower rail, bottom: (0, 200), (70, 200), (530, 205), (950, 205), (1023, 205).
- **Touches:** a patch pixel lies within the 3 × 3 neighbourhood of the mask.
- **Distance:** the minimum Euclidean distance from the patch to the mask, in px, is reported as well.

**Errors:**
- **E per pair:** the grader's rec E for the network and for the optimum.
- **Pass/fail:** the widened rule at τ* = 0.30 and at 0.10. A pair excluded at a τ is reported as excluded, not as pass
  or fail.
- **Reproduction check:** the image's eligible and failing counts at τ* must match numbers.json's per_image entry for
  both methods, or the run stops.

**Crops:** each rail band at native resolution. The display rule is the same as maps.html, but with no resizing.
- Bands: the upper band is y 0–185 and the lower band is y 150–240, at full width.
- Each pair is drawn as a neutral yellow segment with its endpoint patches and its row number. Pass/fail is not drawn,
  so the annotation review isn't steered.
- A 3× nearest-neighbour enlargement in three horizontal parts goes with each band.

## Phase 8o (parallel): θ as score features

Registered before any labelled computation. CPU only; train and val only. The 42 and the 38 are reported separately,
and val is reported with and without taiwei_cui_084. Nothing is adopted: a score change that reaches the frozen method
goes through its own registered plan.

### The two features (label-free, per step contour)

Contours are step.raw components of at least 16 px, in cues numbering (CU.contours), so the same IDs as both score
caches.
- **Side strips** (as Phase 8l's texture strips):
  - Strip pixels are valid pixels 3–12 px from the contour, assigned to their nearest contour.
  - A strip pixel is on the bright side when its offset from that nearest contour pixel has a positive dot product
    with the gradient of L4, at that contour pixel. L4 is the luminance smoothed at σ 4 (importance.smooth(lum, 4)).
  - A contour needs at least 20 pixels on each side. Otherwise both features are missing.
- **Step:** Δ = (per-channel median of log RGB over the bright strip) − (the same over the dark strip). Log RGB is
  common.log_rgb of the linear image.
- **n:** the unit vector of the per-channel median of the regions-v1 bundle's ISD map over the contour's pixels. This is
  the isd the 8f features read.
- **θ:** the angle between Δ and the axis ±n, in degrees in [0, 90]:
  θ = atan2(‖Δ⊥‖, |Δ·n|), with Δ⊥ = Δ − (Δ·n) n.
- **z⊥, the off-n component normalised by the noise model:** z⊥ = ‖Δ⊥‖ / σ⊥.
  - σ⊥² = Σ_c (1 − n_c²) (se²_bright,c + se²_dark,c), the noise variance of Δ projected off n, with channels taken as
    independent.
  - se_side,c = 1.2533 · sqrt(mean over the strip of v_c) / sqrt(n_side) (the SE of a median).
  - v_c = (g_c I_c + r²_c) / I_c², the log-domain variance from common.estimate_noise_robust (the Phase 8l
    correction).
  - **[flag]** Neighbouring pixels' noise is correlated by demosaicing, so σ⊥ is optimistic and z⊥ inflated by a roughly
    constant factor. Trees are invariant to that.
- **Pairs:** a pair takes the features of its crossing contour, the Phase 8g records' cid: the majority contour within
  3 px of the edge point, the same rule that gives pairs their D, dZ and length. If there is no crossing contour, both
  are missing.
- **Missing values:** the training median (shadow_score's gbt_design). No new missing-flag group.

### Part 1: redundancy with the existing faint-material-evidence feature

- **Which feature:** D, the median fine material strength mat.fine_D over the contour (8e / 8f, in both scores).
  **[flag]** No feature is named "faint material evidence". D is taken as the one meant, because it is the scores'
  only material-detector feature.
- **Reported:** Spearman (primary) and Pearson correlations of θ and of z⊥ with D, on contours with all three defined.
  - **Overall:** every contour on the 80 images.
  - **Lightness-like material contours:** contours that are the crossing contour of at least one annotated
    lightness-like material pair (m, Phase 4b angle class "lightness"), each counted once per image.
  - Both on the 42, the 38 and all 80. A 95% image-bootstrap CI (2000 resamples, numpy default_rng(0), percentile) for
    the all-80 Spearman.
  - The same at pair level, over the training rows: lightness-like m pairs and shadow pairs with all three defined.

### Part 2: refits

Both scores are refitted under the 8f protocol, which is each one's own:
- 5 folds over the 60 train images (default_rng(0) permutation, fold = position mod 5);
- trees as shadow_score.fit("gbt");
- positives: lightness-like m pairs; negatives: shadow pairs (phase8f tgt / ctl);
- each train image is scored by its fold model, and val by the full train-fitted model;
- the 1% and 5% marks are the 1 − f quantiles of the out-of-fold train shadow pairs' scores (phase8f.cv).

| Score | Baseline (without θ) | With θ |
|---|---|---|
| Frozen method's (configuration 3's contour score) | v1 features (shadow_score.FEATURES), the 8f pair-feature cache | + θ, z⊥ |
| Deployable Phase 8j (base-plus) | v1 + seg_bshare, seg_sides, from outputs/phase8j/seg/bplus pairs | + θ, z⊥ |

- **Reproduction gates.** Each baseline refit is run by the same code, and must match its recorded run before any
  with-θ number is read:
  - **Frozen:** out-of-fold train AUC equals phase8f/score/choice.json (0.84165) to 1e-9, and the thresholds equal
    choice.json's.
  - **Deployable:** the thresholds equal phase8j/cscores/thresholds.json's.
  - **Contour logits:** recomputed with the baseline models, they equal the cached logits for every contour of the 80
    images, to 1e-9: phase8f/cscores for the frozen score, phase8j/cscores for the deployable one.
- **Reported per score, baseline and with θ**, on train out-of-fold, val, val without taiwei_cui_084, the 42 and the 38:
  - the 42 and the 38 mix out-of-fold train and full-model val scores, as 8f reported them;
  - AUC with a 95% image-bootstrap CI (phase8e._auc_ci);
  - recall of the lightness-like m pairs at the 1% and 5% marks, and the realised shadow FPR at each mark;
  - the with-θ minus baseline recall gain at 5%, with a paired 95% image-bootstrap CI over the split's images (2000
    resamples, rng 0).
- **Feature importances** of the full with-θ models.

### Part 2b: the owner's 200 labelled hard contours

- **Labels:** outputs/phase8j/annotation_queue/labels_yueren_2026-11-30.csv (SHA-256 `58fb7298…`, the bytes of main's
  edge_pipeline/data/labels copy).
  - The protocol is main METRICS.md "Owner labels of the two annotation queues": unsure is excluded and counted; both is
    reported as its own class and kept out of the material-vs-shadow comparison.
  - Matched by (stem, contour_id).
- **Scores:** all 200 contours are on train images, so each is scored by its fold model, for the four models (two
  scores, baseline and with θ). Contour features are as in each score's cache (shadow_score.contour_features; + seg
  contours for the deployable score) plus θ and z⊥.
- **Reported:**
  - AUC, material (positive) against shadow, with an image-cluster bootstrap CI (2000 resamples, rng 0, percentile);
  - recall at the 1% and 5% marks: the share of material contours with logit ≥ the mark, using that model's own marks;
    the share of shadow, and of both, at or above each mark;
  - the median logit per label;
  - each on all labelled contours, on the cluttered and the non-cluttered separately, and on the 42's and the 38's
    images.
- **Clutter proxy** (walkthrough QUEUE item 10, registered for pairs; here applied to contours):
  - clutter = the mean of step.raw over the pixels 2 < d ≤ 10 px from the contour, with d the Euclidean distance to
    the contour's own pixels;
  - **cluttered** = clutter ≥ the 90th percentile and clutter > 0, the top decile.
  - **Primary decile:** over the 200 labelled contours, the evaluated set, as the walkthrough took it over its set's
    pairs.
  - **Secondary decile:** over every contour on the 60 train images. Also reported.
- **Selection caveat**, stated with every number: the queue holds contours that relax and that the deployable score
  called shadow-like (logit < 0), with the least confident first. So the deployable baseline's recall at its marks is 0
  by construction.

### Part 3: qualification (the 8j addendum-2 bar, applied per score)

- **With-θ qualifies** iff two conditions hold:
  - val recall at the out-of-fold 5% mark ≥ the same protocol's baseline + 0.05;
  - the realised val shadow FPR at that mark is within 1.5 points of 5%, i.e. in [0.035, 0.065].
- Also reported:
  - the same check without taiwei_cui_084;
  - the train out-of-fold gain.
- Qualifying adopts nothing. For the frozen score it means "a candidate for its own registered plan".

## Phase 8p (parallel): colour identifiability of lightness-like material edges on the hard slice

Registered 2026-12-01, before any labelled computation. CPU only; no decomposition runs. The frozen edge detector and
its consumers are not touched. Branch prep-8p from prep-8o: the task named prep-8o as the new branch, but that name
already holds Phase 8o. Code: `edge_pipeline/colour_8p.py`, `tools/phase8p.py`. Outputs: `outputs/phase8p/`.

**Physics (owner).** Under BIDR, a step from fully lit to direct fraction γ is
s(γ) = log(1 + γ/S) − log(1 + 1/S), with S the per-channel ambient / direct ratio. The step's direction rotates with
depth. Its tangent is ∝ 1/(1 + S) at the lit end and ∝ 1/S at the umbra. The ISD n is the chord. A neutral material
step lies along ĝ = (1, 1, 1)/√3. To first order, both lie in the plane span{ĝ, n}. **Hypothesis:** on the hard slice,
the angular gap between the two is comparable to the ISD's uncertainty.

### Per image: S, n, σ_n (label-free; from the image's annotated lit-dark pairs)

- **Lit-dark pairs:** the image's i pairs in the v1.1 pair set (outputs/phase4b/labels.json, phase8b_regions.labels),
  as Phase 8f's controls.
  - **Patches:** the valid pixels of the clipped (2h + 1)² box around each end (annotate_pairs.patch_stats's window),
    with h = half_a or half_b. Log RGB is common.log_rgb of the linear image.
  - **Lit:** the end with the higher mean log intensity, i.e. the mean over channels of the patch-mean log RGB.
  - A pair with an empty patch is unusable.
- **Per pair:** N_i = mean log I(lit) − mean log I(dark), per channel, with patch-pixel means.
- **N** = the mean of N_i over the image's usable pairs. **Spread:** the per-channel SD of N_i, and the SD of the
  per-pair S_i, are recorded.
- **S** = 1/(exp(N) − 1) per channel. This assumes dark = umbra and lit = fully lit.
  - If a channel has N_c ≤ 0, S is undefined for the image. Then φ_lit, φ_umbra, φ_chord, m_sector and m_chord are
    missing there.
- **n** = N / ‖N‖. An image with no usable pair has no n, so every new score is missing on it.
- **σ_n,** the ISD's angular uncertainty in radians:
  - **≥ 2 usable pairs:** the spread across pairs, the RMS over pairs of angle(N_i, N).
  - **Exactly 1:** a 500-draw bootstrap of patch pixels: the lit and the dark patch are each resampled with
    replacement, numpy default_rng(0). σ_n is the RMS of angle(N_b, N).
  - **[flag, mine]** "Spread" is read as the per-pair dispersion, not the SE of the mean (that would be smaller by
    √k). The question is how far a contour's local ISD can sit from the image's n.

### Basis and per-image angles

- ĝ = (1, 1, 1)/√3; ĉ = unit(ĝ × n); ê = ĉ × ĝ, signed so that ê·n > 0.
- **In-plane angle of a vector v:** ang(v) = atan2(v·ê, v·ĝ).
- α = ang(n) = angle(n, ĝ), since n lies in the plane.
- φ_lit = ang(1/(1 + S)); φ_umbra = ang(1/S).
  - **[flag, mine]** Both are in-plane angles, so that they are comparable with ψ. These vectors lie in the plane
    only to first order, so their out-of-plane angle, asin(|v̂·ĉ|), is reported per image.

### Per contour (label-free)

- **Contours:** step.raw 8-connected components of at least 16 px, in cues numbering, as in Phase 8o.
- **Sides and excluded strip, exactly as the 8j / 8f contour features sample them:**
  - The contour's Q2 points are the regions_v4.load_rho cache "pts", at 8 px spacing.
  - At each point, the dark centre is the stored dark_r, dark_c: 12 px along the L4 gradient, on the side with the
    lower patch-median mean. The bright centre is the mirror, 2·point − dark centre, clipped to the image.
  - Each side is the valid pixels of the 9 × 9 box (half 4) at that centre. So pixels nearer than about 8 px to the
    contour are never sampled.
  - The contour's bright side pools the bright patches of all its points whose two patches both have valid pixels.
    The dark side pools their dark patches.
  - **[flag, mine]** The 8f / 8j features keep only darkening points, s < 0 along the bundle ISD. Here every valid
    point is kept, because that filter would select against chromatic steps. The number of contours whose points the
    filter would change is reported.
- **Δ** = mean log I(bright side) − mean log I(dark side), per channel.
  - "Bright" means the higher mean log intensity: if the pooled sides give mean(Δ) < 0, the two sides swap. The count
    of swaps is reported.
- **Per-channel SE:** var(Δ_c) = s²_b,c / n_b + s²_d,c / n_d, with s² the side pixel scatter (ddof 1).
  - **[flag]** Neighbouring pixels are correlated, which makes the SE optimistic. Variation along the contour
    inflates the scatter, which makes it conservative. Part 3's shadow z-spreads show which effect wins.
- ψ = ang(Δ), the in-plane angle from grey. se_ψ comes from linear propagation, with channels independent:
  ∂ψ/∂Δ = (a ê − b ĝ)/(a² + b²), where a = Δ·ĝ and b = Δ·ê.
- **φ_chord** = ang(−s(γ\*)), the angle of the predicted bright-minus-dark step.
  - γ\* ∈ [0, 1] minimises |Δ + s(γ)|, with the bright side taken as fully lit.
  - γ\* is searched on a grid of 10,001 equally spaced γ, and the smallest minimiser is taken.
  - If γ\* = 1, φ_chord = φ_lit, the limit.
- σ_ψ = sqrt(se_ψ² + σ_n²).
- c = Δ·ĉ; se_c = sqrt(Σ_ch ĉ_ch² var(Δ_ch)); z_c = c / sqrt(se_c² + (‖Δ‖ σ_n)²).
- **Depth fraction** = (Δ·n) / ‖N‖.
- **New scores** (higher = more material-like):
  - m_sector = (φ_lit − ψ)/σ_ψ;
  - m_chord = (φ_chord − ψ)/σ_ψ;
  - |z_c|;
  - combined = max(|z_c|, m_sector).
  - **Resolvable:** combined ≥ 2.
  - **[flag]** Steps beyond the umbra tangent (ψ > φ_umbra) score as shadow-like under m_sector. Registered as given.
- **Baselines on the same contours** (higher = more material-like):
  - **frozen:** configuration 3's contour logit, outputs/phase8f/cscores, the fold model for train images;
  - **8j:** the deployable base-plus contour logit, outputs/phase8j/cscores;
  - **θ** = atan2(‖Δ⊥‖, |Δ·n|) in degrees, Δ⊥ = Δ − (Δ·n) n. This is the Phase 8o formula, here on this phase's Δ
    and image n. It is the comparator in the decision rule.
  - **θ_8o:** Phase 8o's registered feature (strip medians, bundle-ISD n), read from outputs/phase8o/features, for
    reference only.
  - **|d⊥|** = ‖Δ − (Δ·n) n‖: Prof. Maxwell's cue, unsigned, with the image's fixed n.

### Labels, clutter, sets

- **Labels:** outputs/phase8j/annotation_queue/labels_yueren_2026-11-30.csv (SHA-256 `58fb7298…`), matched by
  (stem, contour_id). The protocol is main METRICS.md "Owner labels of the two annotation queues".
  - The comparison is material (positive) vs shadow only.
  - "both" and "unsure" are counted and reported separately, and are never in an AUC.
- **Evaluated set:** labelled material / shadow contours on which every score above is defined, except θ_8o. Contours
  missing any score are counted, by reason, and left out of every AUC, so all scores share the same contours.
- **Clutter:** the registered proxy, Phase 8o Part 2b: the mean of step.raw over pixels 2 < d ≤ 10 px from the
  contour, read from outputs/phase8o/features.
  - The bins are the primary decile: cluttered iff clutter ≥ the 90th percentile over the 200 labelled contours, and
    clutter > 0.
  - The secondary decile, over all train contours, is reported too.
- **The 42 and the 38:** labelled contours on the 42's images and on the 38's images.
  - **[flag]** All 200 labelled contours lie on train images. So "pooled over all 80" means all labelled contours,
    which come from the train images that have labels.
- **α bins:** the contour's image has α < 5° or α ≥ 5°.
- **CIs:** image-clustered bootstrap: 2000 resamples of the evaluated images (harness.boot_index, rng 0), percentile,
  90% (5th–95th). Paired, on the same resamples, for AUC differences.

### Steps

1. **Smoke test** on the 3 images with the most labelled contours:
   - per contour: Δ, ψ, φ_lit, φ_chord, c and z_c;
   - a plot of the shadow curve −s(γ), γ ∈ [0, 1], and the contour steps in the (ĝ, ê) plane.
   - **Stop and report** if S or the sides look wrong.
2. **All 80 images, no labels:** distributions of α, φ_lit, φ_umbra and σ_n, for the 42 and the 38.
3. **Curve check on labelled shadows:**
   - the Spearman correlation of ψ with the depth fraction (predicted positive);
   - the fraction with ψ in [φ_lit − 2σ_ψ, φ_umbra + 2σ_ψ];
   - the SD of z_c and of m_chord (≈ 1 if the noise model is right).
4. **Resolvable fraction of labelled material contours:**
   - by clutter bin × (the 42, the 38);
   - by α < 5° and α ≥ 5°.
5. **AUC, material vs shadow,** for every score:
   - pooled, by clutter bin, on the 42 and the 38 separately, and by α bin;
   - with 90% CIs.
6. **Report:**
   - tables 2–5 and the verdict;
   - crops, with the sides marked, of the 5 material and the 5 shadow contours with the highest combined score.

### Decision rule (verbatim)

COLOUR WORTH MORE WORK if, on non-clutter contours pooled over all 80, the best new score has AUC ≥ 0.65 with
image-clustered bootstrap 90% lower bound > 0.55, beats θ by ≥ 0.05, and the gain has the same sign on the 42 and the
38. Otherwise COLOUR AT CEILING.

- **Readings:**
  - "best new score" = the one of m_sector, m_chord, |z_c| and combined with the highest pooled non-clutter AUC;
  - "beats θ by ≥ 0.05" = that AUC minus θ's, as point estimates;
  - "the gain" = the same difference, computed on the 42's and on the 38's non-clutter contours;
  - "the same sign" = both positive, the sign of the pooled gain the previous condition requires;
  - "non-clutter" = not cluttered in the primary decile.

### Amendment 1 (owner, 2026-12-01): ψ against dark-side intensity on material contours

- **Timing:** registered after steps 1–6 had been computed and read, and the verdict was in. This statistic had not
  been computed. It does not enter the decision rule.
- **Statistic:** the Spearman correlation of ψ with the dark side's mean log intensity, on labelled material contours.
  - Dark-side mean log intensity = the mean over channels of the dark side's pixel-mean log RGB. The dark side is the
    pooled dark Q2 patches, after any swap, as Δ uses them.
  - Contours: label material and reason ok, the contours on which ψ is defined.
- **Prediction (owner):** negative. A darker dark side means a step tilted further toward n.
- **Reported:** pooled; by clutter bin (primary decile); on the 42 and the 38 separately. Each with n and a 90%
  image-clustered bootstrap CI (2000 resamples, harness.boot_index, percentile).

## Phase 8q (parallel): are false merges at lightness-like material edges direct or chained?

Registered 2026-12-01, before any computation. CPU only; no decomposition runs. The frozen edge detector and every
consumer are only read. Branch prep-8q from prep-8p (90f87ad). Code: `tools/phase8q.py`. Outputs: `outputs/phase8q/`.

### Population

- **False merge at a lightness-like edge:** exactly the Phase 5 "Lightness-like shares" definition, the report that
  gave 0.847 / 0.879 of m false merges on the 42 / the 38 (tools/phase5_sizing.py; outputs/sizing/phase5.md):
  - pairs: the v1.1 m pairs with the Phase 4b fresh descriptors (outputs/phase4b/labels.json);
  - lightness-like: Study 1 class "lightness" from labels.angle_classes (folded QC angle ≤ 15°);
  - falsely merged: both ends in one region, each end by region_eval.end_label (the majority label over the
    descriptor's patch, label > 0);
  - |s(4)|-weighted (w4, primary) and counts.
- **Regions:** configuration 3's region/s2, from the prep bundles outputs/phase8f/bundles/C/
  illum_only_regions_v3_soft_b4_g0.5 (the training branch's configuration-3 gate found its rebuild byte-identical on
  all 80).
- **Gate A (the definition):** the same code run on working_default_regions_v1 (Phase 5's source) gives, for every m
  pair, fm and cls equal to outputs/sizing/records.json, and the lightness-like shares of m false merges equal
  sizing.json's (0.847 / 0.879) to 1e-9. A mismatch stops.

### Merge graph

- Configuration 3's merger is greedy additive edge contraction (regions.merge_gaec). Its bundle keeps region/rag
  (u, v, |Γ|, covered, keep), region/merge_log (step, a, b, c, 0) and region/s1_units.
- **Gate B (recoverable from caches):** replaying merge_log over the S1 units (contract a and b; a region's id is its
  smallest unit id) reproduces region/s2 exactly, up to relabelling, on every image, and every logged (a, b) is
  adjacent in the RAG at its step. A mismatch on any image stops (the step-1 stop condition).
- **G_R,** the merge graph of a false merge: the RAG edges with both units in the pair's merged S2 region. Under GAEC
  each was contracted, alone or inside a region-to-region edge (which sums its unit edges).

### Sides, path, classes

- **The units on the two sides of the edge:** sample A → B every 0.5 px, rounded to pixels (Phase 5's i-split rule),
  with t the distance from A. The edge zone is |t − edge_pos| ≤ 2 (validation.band's along-segment tolerance).
  - u = the S1 unit at the last sample with t < edge_pos − 2; v = the unit at the first sample with t > edge_pos + 2.
  - A side with no such sample takes its end's unit (patch majority on s1_units, the Phase 8d rule).
- **Path:** the unweighted shortest u → v path in G_R (breadth-first; the one recorded is the smallest by unit ids).
- **Classes:**
  - S1-level: u = v (0 links);
  - direct: one link, and the crack Γ_uv has a pixel in the pair's edge zone (validation.band's pixels, dilated by
    1 px): the link crosses the edge itself;
  - one link, elsewhere: one link, and Γ_uv misses the zone;
  - chained: two or more links;
  - off-region: u or v is not in the merged region. Reported, and kept in the denominator.
- **Merge order** (recorded with each path; not in the rule): the merge_log step at which u's and v's regions first
  joined, its c, the two regions' unit counts and areas at that step, and the unit-level RAG edges between them then
  (and whether (u, v) is one of them).

### Thin unit

- An S1 unit is **thin** iff it holds no 2 × 2 block of pixels that are all in the unit, all valid (Image.valid:
  0 < I < sat_threshold in every channel), and pairwise within the builder's appearance tolerance:
  - D_μ(p_i, p_j) < veto_threshold (lo = 2.0), with D_μ region_distance's form on single pixels: dm the log-RGB
    difference, n = unit(u_i + u_j) of the pixels' unit ISDs, D_μ = max(0, d⊥ − α|d∥|) / floor, α 0.06, floor 0.03
    (a single pixel has no texture term);
  - D_μ < lo is where s_uv > 0, the builder's own "same appearance".
- **Reading (mine, flagged):** Lightbrush §4.2.1 (Literature/maxwell-lightbrush-paper-2018): a seed-size-1 super-pixel
  is one no 2 × 2 seed of near-equal pixels could grow. "The region builder's own uniformity tolerance" is read as
  D_μ < lo, not the S1 marker depth h, which bounds boundary strength f, not pixel values.
- **Passes through a thin unit:** every shortest u → v path in G_R has a thin unit other than u and v. Equivalently,
  removing G_R's thin units other than u and v lengthens or breaks the path.
- **Also reported, outside the rule:** some shortest path does; thin-necessary (u and v disconnected without those
  units); shape-thin (no 2 × 2 block of the unit at all); the thin share among all units and among G_R's units; whether
  u or v is itself thin.

### Step 1: smoke test

- **Full leak:** the grader's split-fraction bin (metrics core.pair_metrics, widened rule): a failing eligible m pair
  with β = 1 − α in [−eps, 0.2), at τ\* 0.30.
  - Predictions: configuration 3's per-image optimum at the frozen cap 20,000 (main checkout, read only:
    training/outputs/phase7m/M/iters_cfg3/cap_20000), built as Part L grading builds them (training/tools/
    phase7m_Lgrade.py: log I − (x₀·n + x₁·g)).
- **Images:** the 3 train images with the most full-leak m pairs at τ\*, among those with at least one lightness-like
  m false merge in configuration 3. Ties by stem.
- **Per false merge:** u, v, the path, unit sizes (px), thin flags, the class and the merge-order record.
- **Per image:** an overlay PNG with the S2 boundaries, each pair, and each path's units, thin units marked.
- **Stops:** gate A or gate B fails.

### Step 2: train and val

- **Splits:** train and val (split100), and val without taiwei_cui_084. Also the 42 and the 38 separately, each by
  split.
- **Reported:**
  - the share of each class;
  - of chained, the share through a thin unit, and the two variants;
  - the path-length distribution (0, 1, 2, 3, 4, ≥ 5 links).
  - Each |s(4)|-weighted (primary) and in counts, with 95% image-bootstrap CIs (harness.boot_index, ratio of sums).
- **By clutter bin:** the pair proxy, walkthrough QUEUE item 10 (walkthrough.py): clutter = the mean of the raw step
  map over the pixels 2 < d ≤ 10 px from the segment; cluttered = ≥ the 90th percentile and > 0.
  - **Primary decile:** over every v1.1 pair (all types) of the 80 images, as the walkthrough took it over its set's
    pairs. Its own cuts were over its 10- and 15-image sets, so they are not reused.
  - **Secondary decile:** over the evaluated false merges.
  - **Gate C:** on pairs shared with the walkthrough's desc_dev_frozen.json / desc_heldout.json (matched by t), the
    recomputed clutter equals the cached value to 1e-9. A mismatch drops the clutter split (reported), not the rest.

### Decision rule (verbatim)

Evaluated on train: if ≥ 50% of false merges are chained and ≥ half of those pass through a thin unit, merge hygiene
(thin units kept out of the merge graph) becomes the next registered plan, ahead of any merge-side detection work.

- **Readings:**
  - "false merges" = configuration 3's lightness-like m false merges on train, every class in the denominator;
  - the shares are |s(4)|-weighted point estimates, the source report's primary. Counts are reported alongside, and a
    count verdict that differs is flagged;
  - "pass through a thin unit" as defined above.
- **Verdict labels:** MERGE HYGIENE NEXT if both conditions hold; otherwise NOT MERGE HYGIENE.

## Phase 8r (parallel): why Phase 8o's θ beats θ on Phase 8p's step

Registered 2026-12-01, before any computation on labels for this phase. CPU only; no decomposition runs. The frozen
edge detector and its consumers are not touched.
- **Location:** worktree codebase-prep-8r, branch prep-8r from prep-8p (90f87ad).
  - The task named branch prep-8q in codebase-prep-8a. Another session used both for a different Phase 8q, so the
    owner chose a new worktree.
  - Inputs are symlinked as in prep-8a. Code: `edge_pipeline/theta_recipes_8r.py`, `tools/phase8r.py`. Outputs:
    `outputs/phase8r/`.

**Recorded with the registration (owner):**
- **Phase 8o:** θ as a score feature did not qualify and was not adopted. This task's payoff is the measurement, for
  features that share the 8p-style sampling, not θ itself.
- **Configuration 3's score** is phase8f's v1 trees (shadow_score.FEATURES: match, margin, r42, r82, peak, angle, D, dZ,
  length, nostep), not the 8j score.

### The regions-v1 ISD map (stated before computing)

- **Source:** the bundle's isd is adapters.isd_field of the stored resize-512 ViT ISD map, the frozen material
  detector's own input.
- **Estimation** (log_chromaticity make_isd_and_logchroma / model_utils.ISDMapEstimator):
  - The linear image, in [0, 1], is resized to 512 × 512 (cv2 INTER_AREA, aspect not kept).
  - ViT_Patch2Patch_ver3 (16-px patches, 12 layers, global self-attention, checkpoint vit_12_linear) predicts a
    3-vector per pixel at 512².
  - That prediction is normalised, resized back to full resolution (INTER_LINEAR) and normalised again.
  - isd_field normalises once more and orients each vector to a positive component sum.
- **Does a contour's own image contribute to the ISD at that contour?** Yes.
  - Every output depends on the whole image through attention.
  - Most directly, it depends on its own 16-px patch at 512². On these ~1020 × 768 images that is about 32 × 24
    full-resolution pixels.
  - So a contour's own pixels, and both its 3–12 px strips and its 8–16 px Q2 patches, are inside the input patch or
    patches that predict n at the contour. The map is not estimated from lit-dark pairs and not fitted per contour.
  - Phase 8o's local n is the median of this map over the contour's own pixels.

### Contour set

- **The 132:** Phase 8p's 144 evaluated contours (83 material, 61 shadow; same exclusions) on which Phase 8o's θ
  feature is defined. The 121 of them that are not cluttered (primary decile) are the rule's set.
- **Contour-set component of the gap** (reported):
  - 8p θ's AUC on the 144 vs on the 132, pooled, not cluttered, the 42 and the 38;
  - for each of the 12 excluded contours: its label, clutter bin, group and side pixel counts under 8o's strips.

### Recipes: five factors, 8p level → 8o level

θ = atan2(‖Δ⊥‖, |Δ·n|) in degrees, Δ⊥ = Δ − (Δ·n) n, in every recipe. A recipe fixes one level of each factor:

| Factor | 8p level | 8o level |
|---|---|---|
| **N** (n source) | the image's n from its i pairs (Phase 8p) | unit(per-channel median of the regions-v1 bundle isd over the contour's own pixels) |
| **STAT** (step statistic) | per-channel mean over the pooled side pixels | per-channel median |
| **DIST** (side distance) | far: Q2 patch centres 12 px out (about 8–16 px along the normal); strip band 8 ≤ d ≤ 16 | near: patch centres 7.5 px out (about 3.5–11.5 px); strip band 3 ≤ d ≤ 12 |
| **SHAPE** (shape / coverage) | patch: 9 × 9 boxes (half 4) at the contour's Q2 points | strip: every valid pixel in the band, assigned to its nearest step-contour pixel |
| **SIDE** (side labelling) | median-compare: of the two centres, the dark one has the lower mean of the patch-median log RGB | gradient: the dark side is the −∇L4 side |

- **patch:**
  - The points are the contour's Q2 points (regions_v4.load_rho pts), every point, with no darkening filter.
  - u = ∇L4/‖∇L4‖ at the point, as cues.point_steps computes it (L4 = importance.smooth(importance.lum(img), 4),
    np.gradient).
  - The two candidate centres are round(p ± o·u), clipped, with o = 12 (far) or 7.5 (near).
  - The dark centre is chosen by SIDE. The bright centre is its mirror, 2p − dark, clipped (Phase 8p's convention).
  - A point is kept iff both 9 × 9 boxes have valid pixels. Sides pool the kept points' pixels.
  - At least 2 px per side, otherwise undefined.
- **strip:**
  - theta_8o.side_steps generalised to a band [d_min, d_max]. Valid pixels with d_min ≤ d ≤ d_max from the nearest
    pixel of any step contour (EDT) are assigned to that contour.
  - Bright means the offset from that pixel has a positive dot product with ∇L4 there.
  - At least 20 px per side, otherwise undefined. SIDE is gradient by construction: median-compare is not defined for
    strips.
- **The full 8p recipe** is (image n, mean, far, patch, median-compare). **The full 8o recipe** is (local n, median, near,
  strip, gradient).
- **Not factors** (listed in step 0):
  - The contour-level swap of 8p: θ is symmetric under Δ → −Δ.
  - Aggregation: both take the angle of one aggregate step, never a mean of per-point angles.
  - Valid mask and log RGB: identical in both, common.valid_mask and common.log_rgb.
  - The darkening filter: neither θ applies it. Only the 8f / 8j contour features do.

### Cells

- **Forward swaps** (the decision cells): the 8p recipe with one factor at its 8o level (N, STAT, DIST, SHAPE, SIDE).
  The named pair DIST × SHAPE (near strips, which brings gradient labelling with it) is also a decision cell.
  - **[flag]** The SHAPE swap also switches side labelling to gradient, because strips have no median-compare form.
    The SIDE cell isolates gradient labelling within patches.
- **Reverse swaps** (report only): the 8o recipe with one factor back at its 8p level (N, STAT, DIST, SHAPE with
  gradient patches, and the pair DIST × SHAPE). SIDE has no reverse cell, because strips have no median-compare form.
- **Darkening filter** (report only): the 8p recipe restricted to Q2 points whose cached depth is < 0, the 8f / 8j
  features' filter. Reported on the 144 and on the 132:
  - the contours whose point set changes;
  - the contours that become undefined;
  - the AUC and its change from 8p, on the contours where it is defined.
- **Also report only, on the 132:** Phase 8p's combined, |z_c| and m_sector. The Phase 8p verdict is unchanged
  whatever these show.
- **Per cell:** AUC, material (positive) vs shadow, with an image-clustered bootstrap 90% CI (2000 resamples,
  harness.boot_index, percentile). Reported:
  - not cluttered (the 121), pooled; cluttered; all 132;
  - the 42 and the 38 separately, on their not-cluttered contours.
  - Recovery = AUC(cell) − AUC(8p recipe) on the same contours, with a paired 90% CI, as AUC and as a share of the gap.
- **Undefined contours:** a cell must be defined on all 132 to be a decision cell. Otherwise it is reported on its
  defined subset, with the count, and flagged as not eligible.

### Step 1: parity gates (stop and report if either fails)

- **8o recipe:** θ equals Phase 8o's cached feature (outputs/phase8o/features) on each of the 132 to 1e-9. Its AUC on the
  121 not-cluttered contours is 0.674 (0.6735 in Phase 8p's results.json).
- **8p recipe:** θ equals Phase 8p's θ (outputs/phase8p/labelled.csv) on each of the 144 to 1e-9. Its AUC on the 144's
  not-cluttered contours is 0.570 (0.5702).
- **Patch centres:** with o = 12 and median-compare, every point's dark centre equals the Q2 cache's dark_r, dark_c.

### Decision rule (verbatim; gap measured on the 132: 8o θ minus 8p θ)

MEASUREMENT LEVER if a single factor (or one named pair of factors) recovers ≥ 0.05 AUC of the 8o − 8p θ gap on
non-clutter contours pooled, with the same sign on the 42 and the 38. Otherwise NO LEVER.

- **Readings:**
  - "recovers" = AUC(forward cell) − AUC(8p recipe) on the 121 not-cluttered contours, as point estimates;
  - "the same sign on the 42 and the 38" = that difference is positive on the 42's and on the 38's not-cluttered
    contours alike;
  - "the one named pair" = DIST × SHAPE;
  - the qualifying cells are the five single forward swaps and the named pair.
- **Prediction (owner; report only, outside the rule):** among single factors, N recovers the largest share of the gap.
- **If MEASUREMENT LEVER (step 3; report only):** list which features of configuration 3's score (phase8f v1 trees)
  and of the 8j score (v1 + seg_bshare, seg_sides) use the 8p-style measurement for the lever factor. No feature
  changes.
- **Step 4:** the φ_lit correction is a new DECISIONS.md entry. The old Phase 8p entry is not edited. The medians of
  φ_lit and of α − φ_lit are stated separately, as an add-on to the Phase 8p report.

## Phase 8s (parallel): noise-matched texture continuity on the labelled hard contours

Registered 2026-12-02, before any labelled computation. CPU only; no decomposition runs. The frozen edge detector and
its consumers are not touched. Worktree codebase-prep-8r, branch prep-8s from prep-8r (0f55e27). Code:
`edge_pipeline/texture_8s.py`, `tools/phase8s.py`. Outputs: `outputs/phase8s/`.

### Noise model per image (label-free)

- **Data: [flag]** "the linear raw data" is read as the frozen loader's linear uint16 image (common.load_rgb).
  - No camera raw files exist in image_data (only TIFF, PNG, npz).
  - The adapters' "raw" npz holds the detector's raw illum / material masks, not sensor data.
  - Valid pixels: common.valid_mask (0 < I < SAT in every channel).
- **Flat patches:**
  - The image is cut into non-overlapping 8 × 8 tiles (64 px) on a grid from (0, 0). A tile is a candidate iff all 64
    of its pixels are valid.
  - **Structure:** s = the tile's mean of |∇(G_σ2 ∗ ℓY)|, with ℓY = log of the channel mean, G_σ2 a Gaussian with
    σ = 2 (scipy gaussian_filter, mode nearest) and central differences (np.gradient). Smoothing first keeps the
    selection from following pixel noise.
  - **Low gradient:** candidates are put in 20 log-spaced bins of tile mean Y over the image's candidate range. In each
    bin, the flat tiles are those with s ≤ the bin's 20th percentile. Bins with fewer than 20 flat tiles are dropped.
- **Per flat tile and channel c:**
  - Ī = the tile mean of I_c;
  - v = Σ r² / (64 − 3), with r the residual of a least-squares plane fit to I_c over the tile. The plane removes
    residual shading.
- **Fit, var(I_c) = a_c·Ī + b_c:**
  - Per bin: Ī_bin = median of Ī, v_bin = median of v.
  - (a_c, b_c) is a weighted least-squares fit to the bin points, with relative weights (rows scaled by 1/v_bin),
    constrained a_c, b_c ≥ 0 (scipy nnls).
- **Residual:** per channel, the median over bins of |v_bin − (a_c Ī_bin + b_c)| / (a_c Ī_bin + b_c).
- **A fit is bad** if the residual exceeds 0.30 in any channel, or if fewer than 5 bins remain.
  - **Step 1** stops and reports on any bad fit.
  - **Later steps:** the contours of an image with a bad fit are counted and left out of the evaluated set.
- **Recorded per image:**
  - a_c, b_c, the residuals, and the numbers of bins and flat tiles;
  - for reference, common.estimate_noise_robust's (g_c, r²_c), the 8l model, and the ratio of the two models'
    predicted variance at the image's median valid intensity.

### Sides (label-free)

- **Phase 8r's 8o recipe:**
  - Valid pixels 3 ≤ d ≤ 12 px from the nearest pixel of any step contour (step.raw components ≥ 16 px; EDT) are
    assigned to that contour.
  - A pixel is bright if (p − q)·∇L4(q) > 0, with q its nearest contour pixel.
  - At least 20 px per side, otherwise every new statistic is missing.

### Texture statistics (label-free)

- **[flag, mine]** "log I" is read as ℓY, the log of the linear channel mean, as in Phase 8l. This gives one texture
  signal per side, and the per-channel fits combine into its noise:
  - **Local means:** Ī_c(p) = (G_σ2 ∗ I_c)(p) and Ȳ(p) = mean_c Ī_c(p).
  - **Predicted log-noise variance at p:** n(p) = Σ_c (a_c Ī_c(p) + b_c) / 9 / Ȳ(p)². This is (a·Ī + b)/Ī² for the
    channel mean, with channels independent.
- **Texture signal per side:**
  - hp = ℓY − G_σ2 ∗ ℓY;
  - v_raw = the variance (ddof 1) of hp over the side's pixels;
  - N_side = the mean of n(p) over the side's pixels;
  - v = max(v_raw − N_side, 0).
  - **[flag]** The registered subtraction ignores the high-pass filter's noise gain κ, the share of pixel-noise
    variance that survives (δ − G_σ2). It is about 0.94 for white noise and lower for demosaic-correlated noise. κ is
    measured on the flat tiles in step 1 as the median of var(hp) / mean n over each tile, as a diagnostic only.
- **Statistic 1:** |log max(v_b, ε) − log max(v_d, ε)|, with ε = 0.01 · (N_b + N_d)/2. A side with no texture above
  noise sits at 1% of the noise level.
- **Statistic 2:** the chi-square distance between local ternary pattern (LTP) histograms.
  - On ℓY, at each side pixel whose 8 neighbours (3 × 3) are all valid and in the image, each neighbour gives +1 if
    ℓY(n) − ℓY(p) > t, −1 if < −t, and 0 otherwise.
  - **Threshold:** t = 2 · sqrt(N_side), twice the side's predicted noise σ.
  - The upper (+1) and lower (−1) binary patterns give two 256-bin histograms. They are concatenated (512 bins) and
    normalised to sum 1 per side.
  - χ² = ½ Σ (h_b − h_d)² / (h_b + h_d) over bins with h_b + h_d > 0.
  - At least 20 centre pixels per side, otherwise missing.
- **Coverage:** both sides have texture SNR = sqrt(v) / sqrt(N_side) ≥ 2.
- **Baseline:** Phase 8l Part 1's tex_dist, reproduced by cues_8l.texture_features with common.estimate_noise_robust,
  as Phase 8l ran it.
  - **Gate:** it must equal the cached outputs/phase8l/features value on every labelled contour, to 1e-9. On failure,
    stop and report.
  - Its sides keep 8l's own pixel rule, which also needs valid 4-neighbours, so that it reproduces exactly.
- **Direction:** higher = material for all three statistics.

### Labels, sets, reporting

- **Labels:** the owner's 200 (outputs/phase8j/annotation_queue/labels_yueren_2026-11-30.csv, SHA-256 `58fb7298…`).
  - Material (positive) vs shadow; "both" and "unsure" are excluded and counted.
  - Group (the 42 / the 38) and the primary-decile clutter flag are read from Phase 8p's labelled.csv (SHA-256
    `0ba2756e…`): Phase 8o Part 2b's registered proxy, cut over the 200.
- **Evaluated set:** labelled material / shadow contours on images with a good noise fit, on which statistic 1,
  statistic 2 and the baseline are all defined. Exclusions are counted by reason.
- **Step 2, AUC** of each statistic and the baseline, with an image-clustered bootstrap 90% CI (2000 resamples,
  harness.boot_index, percentile):
  - pooled; not cluttered; cluttered; the 42 and the 38 (all, and not cluttered);
  - within the coverage set, not cluttered (and pooled);
  - coverage counts by label and bin.

### Decision rule (verbatim)

TEXTURE USABLE if a statistic reaches AUC ≥ 0.65 on non-clutter contours with an image-clustered bootstrap 90% lower
bound > 0.55, the same sign on the 42 and the 38, and coverage ≥ 50% of non-clutter material contours. Otherwise
TEXTURE NOT USABLE.

- **Readings:**
  - "a statistic" = statistic 1 or statistic 2, not the baseline;
  - "AUC … on non-clutter contours" = over every evaluated not-cluttered contour, not only the coverage set;
  - "the same sign on the 42 and the 38" = that statistic's AUC is > 0.5 on the 42's and on the 38's not-cluttered
    contours alike;
  - "coverage" = the share of evaluated not-cluttered material contours in the coverage set.

### Amendment 1 (owner, 2026-12-02): the noise model is Phase 8l's estimate_noise_robust

- **Why:** step 1 stopped. All three smoke images failed the registered flat-tile fit (worst channel residuals 2.11,
  165.8 and 0.99).
  - The "flat" tiles, selected by gradient after σ-2 smoothing, are mostly fine texture: per-bin v/Ī spans 0.2 to
    about 1,400 within one image.
  - A symmetric log-space refit of the same points still leaves residuals of 0.71–0.95.
- **Registered after step 1's smoke statistics on the 3 images had been printed. No other labelled computation has
  been made.**
- **Replaces "Noise model per image"** (the flat-tile fit is superseded and not used):
  - (a_c, b_c) = common.estimate_noise_robust(img) = (g_c, r²_c), for var(I_c) = a_c·Ī + b_c on the linear uint16
    image (common.load_rgb).
  - **Its data:** common.noise_floor_bins. Per channel, the 3 × 3 high-pass residual's local variance over a 7 × 7
    window (/0.889) is taken, and its 5th percentile / 0.75 per log-spaced bin of the 7 × 7 local mean Ī (30 edges;
    bins with > 2000 px).
  - **Its fit:** log space, one-sided trimming of bins more than log 1.5 above the fit, g ≥ 0, r² ≥ 1.
  - This is the model Phase 8l used. **Gate:** the recomputed (g_c, r²_c) must equal Phase 8l's cached noise
    (outputs/phase8l/features) for every image, exactly.
- **Fit gate (owner's formula):** per channel, the median over all floor bins of |log(floor / model)| must be ≤ log 1.3
  (0.262). Otherwise the fit is bad.
  - **[flag]** common.noise_fit_residual, the function's own check, is a signed median over bins with Ī < 4000. It is
    reported alongside for reference only.
  - Step 1 stops and reports on any bad fit. In later steps, a bad-fit image's contours are counted and excluded, as
    registered.
- **κ is dropped.** It was measured on the flat tiles, which this amendment shows to be textured.
- **Consequence:** the baseline tex_dist and the new statistics now share one noise model.
- Everything else in "Phase 8s (parallel)" is unchanged: n(p) from G_σ2 local means, sides, both statistics,
  coverage, labels, sets and the decision rule.
