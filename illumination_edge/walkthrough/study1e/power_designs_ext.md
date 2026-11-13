# Fresh-set power by annotation design (H29 + V2 vs step − material; development effect halved)

> **Correction (2026-11-12):** the "effect halved" in this file was not applied in effect. Scaling each pair's arm − reference difference by 0.5 scales D and every bootstrap replicate alike, so the power below is the power at the FULL (unshrunk) development effect. Shrinkage by shifting is in `walkthrough/study1e/bundle_fit.md` (bundle_v2.py power).

Method: `study1e.py power-designs` docstring. λ 0.25 primary, λ 0.5 robustness.

| design | N | pairs (mean per image × N) | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 i + 25 m | 80 | 3144 | 0.796 | 1.000 |
| 15 i + 25 m | 100 | 3927 | 0.887 | 1.000 |
| 15 i + 25 m | 120 | 4713 | 0.925 | 1.000 |
| 20 i + 20 m | 80 | 3206 | 0.833 | 1.000 |
| 20 i + 20 m | 100 | 4008 | 0.886 | 1.000 |
| 20 i + 20 m | 120 | 4807 | 0.935 | 1.000 |

Cheapest design with P(D(0.25)) >= 0.8: **20 i + 20 m, N = 80** (3206 pairs).

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects); the subsampled designs assume the annotated pairs are a random subset of a full annotation.
