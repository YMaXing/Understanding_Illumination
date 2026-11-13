# Fresh-set power by annotation design (H29 + V2 vs step − material; development effect halved)

> **Corrected 2026-11-12 (power audit):** recomputed with the halving applied as a SHIFT of the bootstrap distribution (variability kept). The previous version of this file scaled the per-pair differences, which leaves the power unchanged, so its figures were the power at the full development effect (git history).

Method: `study1e.py power-designs` docstring. λ 0.25 primary, λ 0.5 robustness.

| design | N | pairs (mean per image × N) | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 i + 25 m | 80 | 3144 | 0.312 | 0.891 |
| 15 i + 25 m | 100 | 3927 | 0.408 | 0.940 |
| 15 i + 25 m | 120 | 4713 | 0.446 | 0.977 |
| 20 i + 20 m | 80 | 3206 | 0.303 | 0.892 |
| 20 i + 20 m | 100 | 4008 | 0.365 | 0.939 |
| 20 i + 20 m | 120 | 4807 | 0.420 | 0.973 |

No design in the grid reaches P(D(0.25)) >= 0.8.

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects); the subsampled designs assume the annotated pairs are a random subset of a full annotation.
