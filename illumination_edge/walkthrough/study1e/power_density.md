# Fresh-set power at a lighter annotation density (H29 + V2 vs step − material; effect halved)

> **Corrected 2026-11-12 (power audit):** recomputed with the halving applied as a SHIFT of the bootstrap distribution (variability kept). The previous version of this file scaled the per-pair differences, which leaves the power unchanged, so its figures were the power at the full development effect (git history).

Method: `study1e.py power` docstring. Development images: 25, mean 79 pairs per image; the light design draws about 10 i + 10 m (+ b in proportion) per image.

| N | light: P(D(0.25) lower > 0) | light: P(D(0.5) lower > 0) | full density: P(D(0.25)) | full density: P(D(0.5)) |
|---|---|---|---|---|
| 40 | 0.157 | 0.431 | 0.259 | 0.791 |
| 50 | 0.160 | 0.516 | 0.306 | 0.862 |
| 60 | 0.176 | 0.567 | 0.340 | 0.916 |

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects). The light design also assumes the annotator's 10 i / 10 m are a random subset of what a full annotation would contain.
