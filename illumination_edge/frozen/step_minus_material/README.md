# step_minus_material

**Definition.** illum = the ../edges step detector's edges (`--detector step`, all defaults: luma, log domain,
σ = 2/4/8/16, Canny thresholds r 1.25/1.5, two-sided step ratio ≥ 1.4), minus every step pixel within 2 px of a
material edge. Material edges come from `log_chromaticity/material_edges.detect(img, isd)` at its defaults (α 0.06,
floor 0.03, hysteresis 2/4, its own `estimate_noise`), on the raw resize-512 ISD map. No ambiguous class.

**Parameters.** None were tuned on this project: the step detector's defaults were set on the 26 `../edges/eval`
prototype boundaries, which were never used here. `params.json` records the defaults and the 2-px removal radius.

**Runtime.** 2.2–3.1 s per image on one thread (step 0.6–1.0 s, material edges 1.5–2.0 s; measured on 075, 084 and 090), plus about 10 s once per run to start the ../edges environment.

**Soft map / weights.** `soft` from the hard masks (no score exists). Its real-curve family (`--sweep`) raises the
step-contrast threshold r above 1.4.

**Dev results (v2, all images / without 084).**
- i+b recall 0.833 / 0.921.
- Boundary confusion (a) 0.254 / 0.278; off-boundary FA (b) 0.264 / 0.233; patch FA (c) 0.0072 / 0.0065.
- Within noise of Phase 4 on every rule-3 axis. Without 084 it is better at the strictest levels (m 0.1: +0.11; (a)
  0.05: +0.27, CI excludes 0).
- It is the simplest candidate within noise of the best. This is the stopping-rule recommendation.

**Known weaknesses.**
- It needs a second uv environment (../edges).
- Its material edges are the weakest part: on the boundary axis (a) at its default it confuses 0.25 of m boundaries.
- No ambiguous class: lightness-only boundaries go to illumination (single-material lightness-only stress set: see
  REPORT.md).
