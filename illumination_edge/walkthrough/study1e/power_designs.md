# Fresh-set power by annotation design (H29 + V2 vs step − material; development effect halved)

> **Corrected 2026-11-12 (power audit):** recomputed with the halving applied as a SHIFT of the bootstrap distribution (variability kept). The previous version of this file scaled the per-pair differences, which leaves the power unchanged, so its figures were the power at the full development effect (git history).

Method: `study1e.py power-designs` docstring. λ 0.25 primary, λ 0.5 robustness.

| design | N | pairs (mean per image × N) | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 i + 25 m | 40 | 1572 | 0.224 | 0.644 |
| 15 i + 25 m | 50 | 1964 | 0.248 | 0.736 |
| 15 i + 25 m | 60 | 2357 | 0.267 | 0.801 |
| 10 i + 30 m | 40 | 1469 | 0.224 | 0.630 |
| 10 i + 30 m | 50 | 1837 | 0.254 | 0.715 |
| 10 i + 30 m | 60 | 2206 | 0.266 | 0.781 |
| 20 i + 20 m | 40 | 1603 | 0.200 | 0.611 |
| 20 i + 20 m | 50 | 2004 | 0.222 | 0.713 |
| 20 i + 20 m | 60 | 2405 | 0.254 | 0.786 |
| full density | 40 | 3148 | 0.259 | 0.791 |
| full density | 50 | 3936 | 0.306 | 0.862 |
| full density | 60 | 4727 | 0.340 | 0.916 |

No design in the grid reaches P(D(0.25)) >= 0.8.

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects); the subsampled designs assume the annotated pairs are a random subset of a full annotation.
