
## Reading (2026-11-11; dev only, descriptive)

- **(a) s_img.**
  - **Shadow-like estimate:** it undershoots, at 0.71 of the per-pixel oracle (range 0.46–1.22). Its three filters keep
    many weak, ISD-consistent contours (soft shading, low-contrast shadows).
  - **75th percentile:** the closest, at 0.89 (0.67–1.22).
  - **90th percentile:** overshoots on this per-pixel scale (1.23). The 2–5 px window steps read about 15% below the
    pair-level step (oracle column 2 vs 3), so H27's pair-scale ratio (1.08) does not carry over.
- **(b) Shadow estimate:** too costly at every τ. At τ 0.5 it costs −0.256 non-thin weight recall for −0.082 weight
  harm. The loss spans every |dpar| bin, including 3–4 and > 4: a low s_img penalises strong true shadows.
- **(b) 75th percentile, τ 0.5** (picked post hoc on dev; needs validation):
  - **Trade:** −0.031 non-thin weight recall (−0.036 without 084) for −0.089 weight harm (−0.107). Harm goes
    0.187 → 0.098 now and 0.243 → 0.129 with the Laplacian restricted.
  - **P-COLOURBLIND:** harmful (weight rule) 19 → 5.
  - **Cost location:** weak shadows (1–2 bin, 0.893 → 0.560) and thin recall (weight 0.656 → 0.574).
  - **Not P-COLOURBLIND-specific.** P-SEAM goes 16 → 11 and P-GATING 5 → 3: the rule acts as a step-magnitude gate.
- **(c) Polarity.**
  - **Detection-pair form** (opposite-polarity detection within 8 px): marks 0 / 23 P-COLOURBLIND zones and 11 i
    pairs. Pure cost; drop.
  - **Profile form** (H31's pair test at each pixel): P-COLOURBLIND 3 / 23 (thin 2 / 3), i 16 / 345 (thin 5 / 41). On
    q75 it adds −0.015 weight harm for −0.010 non-thin recall and −0.016 thin weight recall. Only 3 thin colour-blind
    pairs on dev: too few to judge.
- **Borderline (flagged).** A soft rule leaves detections in place, so the centre-rule, any-m, zone and strict figures
  use the "effective" detections (m ≥ 0.5). The weight-based figures need no such choice. Lean: keep m ≥ 0.5 for the
  centre-rule view and read the weight-based figures as primary.
