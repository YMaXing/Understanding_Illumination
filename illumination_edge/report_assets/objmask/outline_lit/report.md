# Illumination-edge term off on lit-side outline segments (rigid SAM 3 instances; t 0.5 shift 0 split; 008 and 037)

Criterion (unchanged): L share <= 0.5 x stored on the dark grey car, the bin and the silver car; <= 0.2 on the blue car.

| variant | 008 car | 008 bin | 037 silver | 037 blue | result |
|---|---|---|---|---|---|
| lit2 | 0.92 | 0.65 | 0.49 ok | -0.10 ok | FAIL |
| lit6 | 0.89 | 0.58 | 0.25 ok | -0.12 ok | FAIL |

## A4 Part 2 (L share; R offset vs ring)

| object | stored | t0.5_s+0 | mat | pin0.5 | lit2 | lit6 |
|---|---|---|---|---|---|---|
| amir_adnan_037/blue_car | 0.41; -0.77 | -0.12; -1.70 | -0.12; -1.68 | -0.05; -1.62 | -0.10; -1.73 | -0.12; -1.68 |
| amir_adnan_037/silver_car | 1.05; -0.19 | 0.83; -0.02 | 0.66; -0.86 | 0.73; -0.62 | 0.49; -1.00 | 0.25; -1.19 |
| gade_surabhi_008/dark_bin | 0.99; -0.07 | 0.86; -0.39 | 0.68; -0.89 | 0.72; -0.79 | 0.65; -0.97 | 0.58; -1.15 |
| gade_surabhi_008/dark_grey_car | 1.21; +0.53 | 0.90; -0.14 | 1.16; +0.22 | 0.99; +0.10 | 0.92; -0.08 | 0.89; -0.17 |

## Input vs R contrast against the ring (dI; dR; dR/dI)

| object | stored | t0.5_s+0 | mat | pin0.5 | lit2 | lit6 |
|---|---|---|---|---|---|---|
| amir_adnan_037/blue_car | -1.63; -0.77; 0.47 | -1.63; -1.70; 1.04 | -1.63; -1.68; 1.03 | -1.63; -1.62; 1.00 | -1.63; -1.73; 1.06 | -1.63; -1.68; 1.03 |
| amir_adnan_037/silver_car | -1.22; -0.19; 0.15 | -1.22; -0.02; 0.02 | -1.22; -0.86; 0.70 | -1.22; -0.62; 0.51 | -1.22; -1.00; 0.82 | -1.22; -1.19; 0.98 |
| gade_surabhi_008/dark_bin | -2.65; -0.07; 0.03 | -2.65; -0.39; 0.15 | -2.65; -0.89; 0.34 | -2.65; -0.79; 0.30 | -2.65; -0.97; 0.37 | -2.65; -1.15; 0.43 |
| gade_surabhi_008/dark_grey_car | -1.86; +0.53; -0.28 | -1.86; -0.14; 0.08 | -1.86; +0.22; -0.12 | -1.86; +0.10; -0.05 | -1.86; -0.08; 0.04 | -1.86; -0.17; 0.09 |

Gaps: lit2/gade_surabhi_008 0.0128 (20000), lit2/amir_adnan_037 0.0500 (20000), lit6/gade_surabhi_008 0.0124 (20000), lit6/amir_adnan_037 0.0485 (20000)
