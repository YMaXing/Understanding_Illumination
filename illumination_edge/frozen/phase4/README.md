# phase4

**Definition.** The Phase 4 pixel detector (`illum_edges.py`, docstring). It takes half-disk log-RGB statistics at
three scales and scores E = |Δ∥| / σ∥ along the ISD. Signature 1 tests consistency with the ISD (α, α_pen, k), the
tangential-gradient texture tests are ρ and χ², and the neutral test gives the ambiguous class. Material edges are
material_edges' D edges, under the robust noise model.

**Parameters** (`params.json`). Tuned on synthetic benchmark v1 only, 2-fold CV by source image. The v2 re-tune
returned identical values: α 0.06, α_pen 0.06, k 3, τ_ρ 99 (off), τ_χ 0.8, τ_pow 1e-4, lo = hi = 4, min_len 5.

**Runtime.** 3.2–3.4 s per image on one thread (measured on 075, 084 and 090; under the 5 s target).

**Soft map / weights.** `soft` from the hard masks, like the other candidates. `p4_prob` is Phase 4's own logistic
score; it is a diagnostic, not calibrated. Its real-curve family (`--sweep`) sets lo = hi = E.

**Dev results (v2, all images / without 084).**
- i+b recall 0.817 / 0.904.
- (a) 0.122 / 0.151: the best boundary confusion at the default points. (b) 0.273 / 0.249: the worst off-boundary FA.
  (c) 0.0113 / 0.0113: the worst patch FA.
- Synthetic v2: recall 0.759, far FA 4.9 / 1k: the most local errors of all candidates.

**Known weaknesses.** Texture and patch false alarms (b, c). Lightness-only boundaries: 0.45 illumination on the
single-material stress set.
