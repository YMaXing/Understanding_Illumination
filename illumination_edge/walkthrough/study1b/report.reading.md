## Reading (2026-11-11; feasibility only, no rule)

- **(a) The neutral-vs-ISD position is the only cue of practical size.**
  - Pooled AUC: 0.73 for p and 0.76 for z [0.64, 0.85]. Dev 0.68 / 0.71; the 15: 0.77.
  - Medians follow the physics: i pairs sit on the ISD (p −0.01); colour-blind pairs sit halfway to neutral (+0.55).
  - It holds in every |dpar| bin (0.63–0.98) and every ISD-to-neutral angle bin, including < 3° (8 colour-blind pairs
    only).
  - b pairs fall on the far side of the ISD (p −0.32): a chromatic material change. Their t50 flag rate is 0.12–0.33.
  - It is never undefined. Runtime about 0.44 s per image (Python Monte Carlo, not optimised).
- **(b) Texture equality does not separate.**
  - b1 (variance ratio): 0.55 pooled; inverted on dev (0.41).
  - b2 (gradient χ²): 0.50, and undefined for 27% of i pairs, whose patches are too small.
- **(c) Continuation is specific but rare.**
  - Constant-step continuation across a material boundary: 10% of i pairs, against 1 of 97 colour-blind pairs and 3% of
    b pairs.
  - That makes it a positive shadow cue for the few i pairs that have it. As a colour-blind flag (AUC 0.55) it mostly
    abstains.
- **H27 (automatic q75) and H28 (automatic reference)** are weak: 0.61 and 0.55 pooled. H27 is non-monotone in |dpar|,
  as expected from a distance-to-s_img cue.
- **(d) The logistic combination does worse than (a) alone:** LOIO AUC 0.66 [0.54, 0.76].
  - Only (a) and (c) carry weight. Dropping p costs −0.13; dropping c −0.03; the others are within ±0.015.
  - With 107 positives on 25 images, the weak cues add noise under leave-one-image-out.
  - At the operating point that halves the pooled colour-blind weight-rule harm, the model costs 0.19 of i+b
    |s|-weighted recall (0.12–0.40 by bin).
- **Reference: (a) z alone at the same harm reduction costs 0.041 pooled.**
  - By |dpar| bin: 0.22 in 0–1, about 0.04 in 1–4, 0.02 above 4.
  - **The harm reduction is uneven:** 0.59 of the 15's colour-blind harm, but only 0.10 of dev's. Dev's harmful
    colour-blind pairs mostly sit near the ISD.
- **Lean for review:** (a) is the candidate cue for a colour-blind fix. A rule built on it would have to be tuned and
  judged on the 25 development images, with the dev / 15 heterogeneity in view. The other cues are not worth carrying,
  except (c) as an "evidence of shadow" veto for the i pairs that continue.
