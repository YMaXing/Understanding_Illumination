# Fresh-set power by annotation design (H29 + V2 vs step − material; development effect halved)

> **Correction (2026-11-12):** the "effect halved" in this file was not applied in effect. Scaling each pair's arm − reference difference by 0.5 scales D and every bootstrap replicate alike, so the power below is the power at the FULL (unshrunk) development effect. Shrinkage by shifting is in `walkthrough/study1e/bundle_fit.md` (bundle_v2.py power).

Method: `study1e.py power-designs` docstring. λ 0.25 primary, λ 0.5 robustness.

| design | N | pairs (mean per image × N) | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 i + 25 m | 40 | 1572 | 0.548 | 0.994 |
| 15 i + 25 m | 50 | 1964 | 0.639 | 1.000 |
| 15 i + 25 m | 60 | 2357 | 0.701 | 1.000 |
| 10 i + 30 m | 40 | 1469 | 0.523 | 0.995 |
| 10 i + 30 m | 50 | 1837 | 0.592 | 0.999 |
| 10 i + 30 m | 60 | 2206 | 0.649 | 1.000 |
| 20 i + 20 m | 40 | 1603 | 0.545 | 0.996 |
| 20 i + 20 m | 50 | 2004 | 0.653 | 1.000 |
| 20 i + 20 m | 60 | 2405 | 0.716 | 1.000 |
| full density | 40 | 3148 | 0.724 | 1.000 |
| full density | 50 | 3936 | 0.795 | 1.000 |
| full density | 60 | 4727 | 0.856 | 1.000 |

Cheapest design with P(D(0.25)) >= 0.8: **full density, N = 60** (4727 pairs).

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects); the subsampled designs assume the annotated pairs are a random subset of a full annotation.
