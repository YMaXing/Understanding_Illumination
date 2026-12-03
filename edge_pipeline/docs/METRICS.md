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
