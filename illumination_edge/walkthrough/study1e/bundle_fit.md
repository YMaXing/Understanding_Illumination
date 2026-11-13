# Bundle gate fit: sigmoid vs linear, leave-one-image-out (25 development images)

Grid: sigmoid w [1, 2, 3, 4, 6, 8, 12], linear w [2, 4, 6, 8, 12, 16], t [-1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]. Sigmoid path check vs study1d.cells_for: 0 mismatches.

Fold choices (form, t, w) × folds: ('sigmoid', 1, 6) × 22, ('sigmoid', 0.5, 1) × 1, ('linear', -0.5, 2) × 1, ('sigmoid', 1.5, 8) × 1

Most frequent: ('sigmoid', 1, 6) (in-sample D(0.25) vs H29-only +0.0257). Grid edge (sigmoid w = 12): no.

**Chosen for the freeze: form sigmoid, t = 1, w = 6.**

## D(λ), weight form, image bootstrap (2000, seed 0); LOO ranges

| setting | comparison | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |
|---|---|---|---|---|---|---|
| chosen setting, fixed (in sample) | vs step − material | dev | -0.0229 | -0.2053 | +0.0284 [+0.0160, +0.0390] ✓; +0.0257 to +0.0330 | +0.0797 [+0.0667, +0.0900] ✓; +0.0765 to +0.0824 |
| chosen setting, fixed (in sample) | vs step − material | the 15 | -0.0457 | -0.3372 | +0.0386 [-0.0152, +0.0771]; +0.0194 to +0.0499 | +0.1229 [+0.0237, +0.1903] ✓; +0.0821 to +0.1377 |
| chosen setting, fixed (in sample) | vs step − material | pooled | -0.0358 | -0.2874 | +0.0361 [+0.0034, +0.0643] ✓; +0.0240 to +0.0428 | +0.1079 [+0.0489, +0.1620] ✓; +0.0816 to +0.1163 |
| chosen setting, fixed (in sample) | vs H29-only | dev | -0.0172 | -0.1072 | +0.0096 [-0.0040, +0.0221]; +0.0060 to +0.0139 | +0.0364 [+0.0248, +0.0534] ✓; +0.0316 to +0.0410 |
| chosen setting, fixed (in sample) | vs H29-only | the 15 | -0.0457 | -0.3140 | +0.0328 [-0.0226, +0.0721]; +0.0118 to +0.0438 | +0.1113 [+0.0081, +0.1839] ✓; +0.0668 to +0.1255 |
| chosen setting, fixed (in sample) | vs H29-only | pooled | -0.0333 | -0.2360 | +0.0257 [-0.0098, +0.0569]; +0.0115 to +0.0322 | +0.0847 [+0.0212, +0.1470] ✓; +0.0540 to +0.0925 |
| leave-one-image-out (out of fold) | vs step − material | dev | -0.0229 | -0.1939 | +0.0255 [+0.0114, +0.0390] ✓; +0.0226 to +0.0310 | +0.0740 [+0.0617, +0.0891] ✓; +0.0699 to +0.0785 |
| leave-one-image-out (out of fold) | vs step − material | the 15 | -0.0398 | -0.1823 | +0.0058 [-0.0300, +0.0459]; -0.0077 to +0.0160 | +0.0513 [-0.0042, +0.1197]; +0.0255 to +0.0734 |
| leave-one-image-out (out of fold) | vs step − material | pooled | -0.0324 | -0.1867 | +0.0142 [-0.0101, +0.0393]; +0.0067 to +0.0204 | +0.0609 [+0.0231, +0.1021] ✓; +0.0461 to +0.0743 |
| leave-one-image-out (out of fold) | vs H29-only | dev | -0.0172 | -0.0959 | +0.0067 [-0.0082, +0.0219]; +0.0029 to +0.0129 | +0.0307 [+0.0150, +0.0521] ✓; +0.0255 to +0.0389 |
| leave-one-image-out (out of fold) | vs H29-only | the 15 | -0.0398 | -0.1591 | -0.0000 [-0.0347, +0.0390]; -0.0143 to +0.0099 | +0.0398 [-0.0135, +0.1088]; +0.0122 to +0.0581 |
| leave-one-image-out (out of fold) | vs H29-only | pooled | -0.0299 | -0.1353 | +0.0039 [-0.0195, +0.0294]; -0.0046 to +0.0098 | +0.0377 [+0.0039, +0.0809] ✓; +0.0208 to +0.0467 |

In-sample D(0.25) vs H29-only, best per form: sigmoid: ('sigmoid', 1, 6) +0.0257; linear: ('linear', -0.5, 2) +0.0250

## Fresh-set power for the chosen gate (sigmoid, t 1, w 6; 20 i + 20 m; effect: oof x 1.0 by shift, target pooled D(0.25) +0.0142, D(0.5) +0.0609)

| N | pairs | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|
| 80 | 3206 | 0.551 | 1.000 |
| 120 | 4807 | 0.698 | 1.000 |
| 160 | 6412 | 0.842 | 1.000 |

## Fresh-set power for the chosen gate (sigmoid, t 1, w 6; 20 i + 20 m; effect: insample x 0.5 by shift, target pooled D(0.25) +0.0180, D(0.5) +0.0540)

| N | pairs | P(D(0.25) lower > 0) | P(D(0.5) lower > 0) |
|---|---|---|---|
| 80 | 3206 | 0.301 | 0.808 |
| 120 | 4807 | 0.421 | 0.929 |
| 160 | 6412 | 0.521 | 0.986 |
