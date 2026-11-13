# Fresh-set power for the best Study-1d variant (development effect shrunk by half)

> **Correction (2026-11-12):** the "effect halved" in this file was not applied in effect. Scaling each pair's arm − reference difference by 0.5 scales D and every bootstrap replicate alike, so the power below is the power at the FULL (unshrunk) development effect. Shrinkage by shifting is in `walkthrough/study1e/bundle_fit.md` (bundle_v2.py power).

Arm: H29 + V2 vs step − material (weight form). Development D(0.25) +0.0261, D(0.5) +0.0846; after halving: D(0.25) +0.0130, D(0.5) +0.0423. Simulation: `study1d.py` docstring.

| fresh images N | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|
| 15 | 0.377 | 0.936 |
| 30 | 0.598 | 0.999 |
| 45 | 0.747 | 1.000 |
| 60 | 0.882 | 1.000 |
| 90 | 0.960 | 1.000 |
| 120 | 0.986 | 1.000 |
| 180 | 1.000 | 1.000 |
| 240 | 1.000 | 1.000 |

Smallest N in the grid with ≥ 80% power: D(0.25) 60; D(0.5) 15.

Caveats: the 25 development images selected the rule (hence the halving); resampling 25 images limits the variety of simulated sets; the effect is concentrated in a few images, so power depends strongly on how often such images occur.
