# Rigid-object mask outlines as material edges (configuration 3, t 0.5 shift 0 split; 008 and 037; information only)

Criterion (fixed before these solves): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.

| variant | 008 car (<= 0.61) | 008 bin (<= 0.49) | 037 silver (<= 0.52) | 037 blue (<= 0.20) | result |
|---|---|---|---|---|---|
| mat | 1.16 | 0.68 | 0.66 | -0.12 ok | FAIL |
| pin0.25 | 0.94 | 0.73 | 0.89 | -0.06 ok | FAIL |
| pin0.5 | 0.99 | 0.72 | 0.73 | -0.05 ok | FAIL |
| pin1.0 | 1.16 | 0.68 | 0.66 | -0.12 ok | FAIL |

## A4 Part 2 (L share; R offset vs ring)

| object | stored | t0.5_s+0 | mat | pin0.25 | pin0.5 | pin1.0 |
|---|---|---|---|---|---|---|
| amir_adnan_037/blue_car | 0.41; -0.77 | -0.12; -1.70 | -0.12; -1.68 | -0.06; -1.59 | -0.05; -1.62 | -0.12; -1.68 |
| amir_adnan_037/silver_car | 1.05; -0.19 | 0.83; -0.02 | 0.66; -0.86 | 0.89; -0.35 | 0.73; -0.62 | 0.66; -0.86 |
| gade_surabhi_008/dark_bin | 0.99; -0.07 | 0.86; -0.39 | 0.68; -0.89 | 0.73; -0.75 | 0.72; -0.79 | 0.68; -0.89 |
| gade_surabhi_008/dark_grey_car | 1.21; +0.53 | 0.90; -0.14 | 1.16; +0.22 | 0.94; -0.01 | 0.99; +0.10 | 1.16; +0.22 |

## Input vs R contrast against the ring (dI; dR; dR/dI)

| object | stored | t0.5_s+0 | mat | pin0.25 | pin0.5 | pin1.0 |
|---|---|---|---|---|---|---|
| amir_adnan_037/blue_car | -1.63; -0.77; 0.47 | -1.63; -1.70; 1.04 | -1.63; -1.68; 1.03 | -1.63; -1.59; 0.98 | -1.63; -1.62; 1.00 | -1.63; -1.68; 1.03 |
| amir_adnan_037/silver_car | -1.22; -0.19; 0.15 | -1.22; -0.02; 0.02 | -1.22; -0.86; 0.70 | -1.22; -0.35; 0.29 | -1.22; -0.62; 0.51 | -1.22; -0.86; 0.70 |
| gade_surabhi_008/dark_bin | -2.65; -0.07; 0.03 | -2.65; -0.39; 0.15 | -2.65; -0.89; 0.34 | -2.65; -0.75; 0.28 | -2.65; -0.79; 0.30 | -2.65; -0.89; 0.34 |
| gade_surabhi_008/dark_grey_car | -1.86; +0.53; -0.28 | -1.86; -0.14; 0.08 | -1.86; +0.22; -0.12 | -1.86; -0.01; 0.01 | -1.86; +0.10; -0.05 | -1.86; +0.22; -0.12 |

## Final relative gap (iterations)

| image | stored | mat | pin0.25 | pin0.5 | pin1.0 |
|---|---|---|---|---|---|
| gade_surabhi_008 | 0.0136 (20000) | 0.0122 (20000) | 0.0127 (20000) | 0.0124 (20000) | 0.0122 (20000) |
| amir_adnan_037 | 0.0502 (20000) | 0.0471 (20000) | 0.0494 (20000) | 0.0484 (20000) | 0.0471 (20000) = mat |

Repeat-solve check (mat and pin1.0 have identical inputs): max |difference of log R| gade_surabhi_008 1.5e-05
