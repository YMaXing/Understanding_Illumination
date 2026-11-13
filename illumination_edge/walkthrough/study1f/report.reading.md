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

## Reading, round 2 (2026-11-12): continuous D(λ), confident gate, H29 power

**Metric rule (owner):** for arms that rescale weights (gates, soft-map width, relaxation strength) the continuous
D(λ) is primary; pass/fail stays primary for mask changes (H29).

- **Break-even λ, pooled, vs step − material** (continuous / pass/fail):
  - H29 alone 0.04 / 0.05;
  - bundle **1.47** / 0.12;
  - control 1.62 / 0.07;
  - steep 0.70 / 0.11;
  - confident gate 0.03 / 0.04.
- **Continuous D(0.25), pooled, vs step − material:**
  - H29 +0.009 [+0.004, +0.015];
  - bundle −0.257 [−0.286, −0.233];
  - control −0.275 [−0.300, −0.253];
  - steep −0.076 [−0.098, −0.055];
  - confident gate +0.013 [+0.007, +0.019].
- **Every rescaling gate fails the continuous criterion at λ 0.25 and 0.5.** It sheds about 3× more i+b relaxation
  than long-contour m relaxation: bundle Δ −0.310 vs −0.211.
- **Confident gate (post hoc, unfitted):** it selects 15 of 868 non-vetoed H29 contours (z ≥ 2, ≥ 16 px).
  - Recall cost: identical to H29 alone in every |dpar| and width bin (i+b total 0.002 vs step − material); Δ(i+b)
    relaxation vs H29 is 0.000.
  - Gain vs H29 alone, pooled: continuous D(0.25) +0.003 [+0.001, +0.007], pass/fail +0.005 [+0.002, +0.009], positive
    in both subsets.
  - **But it is not a colour-blind fix.** Colour-blind harm removed 0.02 (62 pairs); colour-blind relaxation retained
    0.98. The gain comes from other m pairs: retained 0.85 → 0.82.
  - Why: the contours that harm colour-blind pairs are mostly not confidently neutral by z (median z 0.21,
    10–90 % −2.34 to 1.47). Of 64 harming contour incidences, 54 have z < 2, 4 are short and only 4 are selected.
  - **[flag]** So the V2 z score carries little confident signal on the colour-blind edges. The bundle's 0.50 of harm
    removed came from m dipping just below 0.53 at z ≈ 0.6, not from confident detection.
- **H29 alone, fresh-set power** (`power_h29.md`; 20 i + 20 m per image; P(lower 95 % bound of D(0.25) > 0)):

  | N | pass/fail, 25-image effect | continuous, 25-image effect | pass/fail, shifted to the 15-image effect | continuous, shifted to the 15-image effect |
  |---|---|---|---|---|
  | 20 | 0.78 | 0.90 | 0.21 | 0.33 |
  | 40 | 0.97 | 0.99 | 0.39 | 0.62 |
  | 60 | 1.00 | 1.00 | 0.56 | 0.81 |
  | 80 | 1.00 | 1.00 | 0.68 | 0.90 |

  - **[flag, lean: plan on the shifted rows]** The requested 25-image effect includes dev v2, H29's selection set
    (dev D(0.25) +0.019 vs +0.006 on the 15).
  - The shifted rows (15-image effect, 25-image spread) follow the rule against resampling the selection set
    unadjusted.
  - H29 is a mask change, so pass/fail is primary: N = 80 gives 0.68 power at the 15-image effect.
