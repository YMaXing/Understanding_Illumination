# Fresh-set power at a lighter annotation density (H29 + V2 vs step − material; effect halved)

Method: `study1e.py power` docstring. Development images: 25, mean 79 pairs per image; the light design draws about 10 i + 10 m (+ b in proportion) per image.

| N | light: P(D(0.25) lower > 0) | light: P(D(0.5) lower > 0) | full density: P(D(0.25)) | full density: P(D(0.5)) |
|---|---|---|---|---|
| 40 | 0.416 | 0.957 | 0.724 | 1.000 |
| 50 | 0.474 | 0.987 | 0.795 | 1.000 |
| 60 | 0.532 | 0.995 | 0.856 | 1.000 |

Caveats: as study1d power (selection on the 25 development images, hence the halving; concentrated effects). The light design also assumes the annotator's 10 i / 10 m are a random subset of what a full annotation would contain.
