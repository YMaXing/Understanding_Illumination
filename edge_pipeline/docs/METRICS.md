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
- **Descriptors for v1.1 pairs** (Phase 4): a pair whose id `t=<t>` matches a frozen pair with the same type and the
  same A / B centres and radii takes the frozen descriptor (w4, edge_pos). Any other i or b pair gets
  w4 = |`importance.pair_s`(L_4, q, 4)[0]| and edge_pos = its [1], the frozen i / b rule. An m pair needing a new
  descriptor needs `mconf_decomp.m_record` and is refused until Phase 4b provides it.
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
- **Interaction:** leave-one-out − alone. With one resolver it is 0 by construction. With two tags (H35-SB `release`
  and `piece_drop`) it is M(all) − M(release only) − M(piece_drop only) + M(off), the same for both tags.
- Each is reported as Δrecall and Δconfusion_long (pass/fail primary, continuous secondary; weighted and unweighted)
  and D(0.25) and D(0.5), with paired image-bootstrap CIs and the count of pairs whose pass/fail cell changes, by type.
- Shapley values only if the number of resolvers grows.

**Basis (ruling 1).**
- Primary: final w (the bundle `w`).
- Diagnostic, pre-registered and never used for adoption: the same forms with w replaced by T(R_i) of each arm, and
  the relaxed set and components taken from {T(R_i) < 0.5}.
- Prices are conditional on the geometry term. Every resolver is re-priced after any change to it (the build-step-6
  gate, its thresholds, γ_geom). Phase 5 sizing reports both bases.
