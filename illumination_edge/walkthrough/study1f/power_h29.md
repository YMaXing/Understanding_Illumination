# H29 alone: fresh-set power (`study1f.py --power`)

## Fresh-set power for H29 alone vs step − material (20 i + 20 m per image; 25-image effect and spread, unshrunk)

Development effect: pass/fail D(0.25) +0.0104, D(0.5) +0.0232; continuous D(0.25) +0.0092, D(0.5) +0.0202.

| N | pairs | pass/fail P(D(0.25) lower > 0) | pass/fail P(D(0.5)) | continuous P(D(0.25) lower > 0) | continuous P(D(0.5)) |
|---|---|---|---|---|---|
| 20 | 801 | 0.782 | 0.892 | 0.896 | 0.967 |
| 40 | 1603 | 0.967 | 0.999 | 0.990 | 1.000 |
| 60 | 2405 | 0.997 | 1.000 | 1.000 | 1.000 |
| 80 | 3206 | 0.999 | 1.000 | 1.000 | 1.000 |

### Planning rows (owner, 2026-11-13): shifted to the 15-image effect (the dev 10 are H29's selection set)

Caveat: the 25-image rows above resample dev v2, the set H29 was selected on (dev D(0.25) +0.019 vs +0.006 on the 15); they overstate power and are not used for planning. No fresh-set work now.

15-image effect: pass/fail D(0.25) +0.0058, D(0.5) +0.0116; continuous D(0.25) +0.0061, D(0.5) +0.0122. Every bootstrap D is shifted down by the difference (0.0046, 0.0116, 0.0031, 0.0079); the spread stays the 25-image spread.

| N | pass/fail P(D(0.25)) | pass/fail P(D(0.5)) | continuous P(D(0.25)) | continuous P(D(0.5)) |
|---|---|---|---|---|
| 20 | 0.214 | 0.170 | 0.327 | 0.276 |
| 40 | 0.394 | 0.318 | 0.615 | 0.557 |
| 60 | 0.560 | 0.476 | 0.814 | 0.761 |
| 80 | 0.676 | 0.591 | 0.901 | 0.866 |
