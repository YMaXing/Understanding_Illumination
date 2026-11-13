# Fresh-set power for the best Study-1d variant (development effect shrunk by half, by shift)

> **Corrected 2026-11-12 (power audit):** recomputed with the halving applied as a SHIFT of the bootstrap distribution (variability kept). The previous version of this file scaled the per-pair differences, which leaves the power unchanged, so its figures were the power at the full development effect (git history).

Arm: H29 + V2 vs step − material (weight form). Development D(0.25) +0.0261, D(0.5) +0.0846; after halving (shift): D(0.25) +0.0130, D(0.5) +0.0423. Simulation: `study1d.py` docstring.

| fresh images N | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|
| 15 | 0.152 | 0.401 |
| 30 | 0.213 | 0.660 |
| 45 | 0.269 | 0.821 |
| 60 | 0.346 | 0.930 |
| 90 | 0.475 | 0.989 |
| 120 | 0.600 | 0.998 |
| 180 | 0.762 | 1.000 |
| 240 | 0.872 | 1.000 |

Smallest N in the grid with ≥ 80% power: D(0.25) 240; D(0.5) 45.

Caveats: the 25 development images selected the rule (hence the halving); resampling 25 images limits the variety of simulated sets; the effect is concentrated in a few images, so power depends strongly on how often such images occur.
