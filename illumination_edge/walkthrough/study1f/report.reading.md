## Reading (2026-11-12; 25 development images; descriptive)

- **Control constant m_c = 0.563**, the pooled median V2 m over 868 non-vetoed H29 contours that relax an edge zone.
- **Under the 0.5-threshold metrics, z matters.**
  - Bundle vs step − material: D(0.25) +0.036 [+0.003, +0.064], with 0.50 of the colour-blind harm removed.
  - z-free control: +0.013 [+0.004, +0.023], with **0.00** of the colour-blind harm removed.
  - Why: m_c = 0.563 is just above the 0.526 needed to keep the plateau pixels relaxed, so the control mostly trims
    the band edges. V2 drops m below 0.526 when z ≳ 0.6, which removes relaxation outright on neutral-leaning contours.
  - So V2's thresholded gain comes from m crossing about 0.53 near z ≈ 0.6, a threshold effect of the z score.
- **Under the continuous metric (what a smoothness loss sees), V2 is barely more selective than a blanket halving.**
  - The bundle retains 0.64 of the i+b relaxation and 0.55 of the colour-blind relaxation (ratio 0.86).
  - The control retains 0.63 and 0.58 (ratio 0.93).
  - Both cut relaxation on real shadow edges by about a third. This is the "blanket halving" in a continuous loss.
- **The steep reference (w = 1) is more selective on the continuous metric:** i+b retained 0.86, colour-blind 0.68
  (ratio 0.78).
  - Its thresholded gain is smaller: D(0.25) +0.019 [+0.008, +0.032] vs step − material; colour-blind harm removed
    0.20.
  - Its recall cost is lower: 0.014 against the bundle's 0.036.
- **Interpretation of the frozen bundle:**
  - Its development-set D comes from the z score acting as a soft threshold near z ≈ 0.6.
  - Its continuous effect is mostly a blanket reduction of relaxation (−36 % on shadow edges, −45 % on colour-blind
    edges).
  - For a loss that uses w_illum continuously, that is a large recall-side cost, not shown by the 0.5-threshold
    metrics.
  - **[flag, owner]** This argues for judging any gate, and the downstream loss pilot, on the continuous metric too.
    A steeper gate is the more selective one.
