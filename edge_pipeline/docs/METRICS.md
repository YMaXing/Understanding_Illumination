# Metric definitions (ruling 3; recorded before any comparison)

Status: written down in Phase 1; implemented in the Phase 4 harness. Rulings: `illumination_edge/DECISIONS.md`,
2026-11-26.

## Common to both definitions

**Pairs.**
- Near pair types are i and b (should relax) and m (should not relax).
- Frozen labels are used for parity only, in Phases 3–4.
- After parity, the single label source is `metrics/annotations` at tag `annotations-v1.1`, for the 80 train + val
  images. The s and d pairs there are not scored by these metrics.
- The network test split is never scored.

**Edge zone Z(q).** `validation.band(q, shape, edge_pos)`: pixels within 1 px of the A–B segment and within 2 px along
it of `edge_pos`, the descriptor's located edge position. For v1.1 labels, `edge_pos` and |s(4)| come from
descriptors computed with the frozen descriptor code on the cached evidence (Phases 4 and 4b).

**Weights and aggregation.**
- Each pair is weighted by |s(4)| (descriptor `w4`, `importance.pair_s` at σ = 4).
- A rate is a ratio of weighted sums over the pairs of the scope. Unweighted rates are reported alongside.
- 95% CIs: image bootstrap, 2000 resamples, `numpy.random.default_rng(0)`.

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
- **Component length ℓ(C)** (proposal, owner lean): the pixel count of the Zhang–Suen skeleton of C, from the thinning
  `contours.py` already uses (imported, not copied). long(x) = [ℓ(C(x)) ≥ 16]. The rule is source-agnostic: an
  illumination band and a geometric band that touch form one component.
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
