## Reading (2026-11-13; what-if on the 25 development images; post hoc on the data that motivated it; thresholds declared, not tuned)

**None of the three evidence variants is shown to improve on its base. The pass/fail D(0.25) CI includes or lies
below 0 in every base comparison. They remove confusion, but at about 0.4 of a unit of recall per unit of
confusion.**

- **Pass/fail D(0.25) against the base, pooled (primary):**
  - (i) evidence veto: SM + (i) vs SM −0.013 [−0.031, +0.006]; H29 + (i) vs H29 −0.021 [−0.039, −0.002].
    - It removes 22 % of step-mask pixels: recall −0.034, conf_long −0.085.
  - (ii) proximity + evidence: SM + (ii) vs SM −0.005 [−0.014, +0.004]; H29 + (ii) vs H29 −0.005 [−0.012, +0.003].
    - It removes 3.3 % of step-mask pixels: recall −0.013, conf_long −0.034.
  - (iii) = H35 then (ii): SM + (iii) vs SM + H35 −0.007 [−0.020, +0.004]; H29 + (iii) vs H29 + H35 −0.007 [−0.017,
    +0.003].
- **Break-even λ ≈ 0.39–0.40** for (i) and (ii) (Δrecall / Δconf_long).
  - At λ = 0.5 the step − material-base point estimates turn positive (+0.004 to +0.009). H29 + (i) vs H29 stays
    negative (−0.009).
  - Every CI against the base includes 0.
- **Without 084 the costs shrink:**
  - SM + (ii) vs SM: D(0.25) −0.000 [−0.006, +0.005], recall cost 0.007 (0.013 with 084), conf_long −0.025.
  - On 084, (ii) drops relaxation on glossy shadows, which carry chroma evidence (`evidence.md`).
- **H35 acts only on 084.** SM + H35 and H29 + H35 equal their base on the other 24 images. So "(iii) vs (ii)" differs
  only on 084, where H35 restores the recall that (ii) costs.
  - That is why SM + (iii) vs step − material reaches D(0.5) +0.014 [+0.000, +0.033]: this is H35's effect on 084, not
    the evidence rule's.
- **On H29:** H29 alone vs step − material keeps its +0.010 [+0.005, +0.017]. Adding (ii) lowers it to +0.006
  [−0.003, +0.016]; adding (i) makes it negative.
- **Continuous D (secondary)** agrees: every variant vs its base has D(0.25) ≤ 0 pooled. H29 + (i) vs H29 is −0.019
  [−0.035, −0.003].
- **Harm by class (pooled, |s|-weighted, removed share):**
  - (ii) removes 0.07 of all harm: P-OFFSET 0.52, P-DARK 0.19, unclassified 0.09, P-SEAM 0.05, P-COLOURBLIND 0.00.
  - (i) removes 0.25: P-SAT 1.00, P-OFFSET 0.76, P-GATING 0.55, P-DARK 0.48, P-SEAM 0.17, P-COLOURBLIND 0.01.
  - (i)'s reach is wide because it vetoes whole short contours with noisy evidence.
- **Recall cost by |dpar|:**
  - (ii) costs 0.7–1.6 % in every bin.
  - (i) costs 1.4–4.2 %, largest at |dpar| 3–4, where real shadow contours are long and some carry evidence ≥ 4.
- **Mechanism, [hypothesis, not checked]:** (ii) targets the offset stage, about half of arm B. Its recall cost would
  come from real shadows running within 4 px of, and parallel to, a material edge whose chroma step falls inside the
  3–6 px side windows. The review package can check this (the "attached shadow" / "frame" structure labels on
  controls).
