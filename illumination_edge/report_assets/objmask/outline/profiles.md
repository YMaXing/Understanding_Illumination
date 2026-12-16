# log L across the SAM 3 outlines: lit-side vs shadow-side segments (val; information only)

Total step = mean log L over +6..+12 px (outside) minus -12..-6 px (inside). Largest jump: between consecutive 1-px bins (position = midpoint; 0 = the outline). Steps across +-2 / +-6 px: P(+2) - P(-2), P(+6) - P(-6) (shares of the total only when |total| >= 0.2).

| object | outline px | shadow-side share |
|---|---|---|
| gade_surabhi_008/dark_grey_car | 587 | 0.70 |
| gade_surabhi_008/dark_bin | 516 | 0.32 |
| amir_adnan_037/silver_car | 224 | 0.70 |
| amir_adnan_037/blue_car | 451 | 0.53 |

## lit-side segments

| object | variant | total step | largest jump at (px) | jump | step across +-2 (share) | step across +-6 (share) |
|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | stored | +1.24 | +0.0 | +0.50 | +0.90 (0.72) | +1.09 (0.88) |
| gade_surabhi_008/dark_grey_car | split | +0.66 | +1.5 | +0.20 | +0.34 (0.52) | +0.53 (0.81) |
| gade_surabhi_008/dark_grey_car | mat | +0.82 | -3.5 | +0.20 | +0.04 (0.05) | +0.66 (0.80) |
| gade_surabhi_008/dark_grey_car | pin0.25 | +0.70 | -6.5 | +0.15 | +0.25 (0.35) | +0.56 (0.79) |
| gade_surabhi_008/dark_grey_car | pin0.5 | +0.74 | -4.5 | +0.18 | +0.13 (0.18) | +0.58 (0.79) |
| gade_surabhi_008/dark_grey_car | lit2 | +0.69 | -4.5 | +0.18 | -0.06 (-0.09) | +0.52 (0.76) |
| gade_surabhi_008/dark_grey_car | lit6 | +0.46 | -7.5 | +0.39 | +0.02 (0.04) | -0.07 (-0.15) |
| gade_surabhi_008/dark_bin | stored | +1.92 | +0.0 | +0.66 | +1.34 (0.70) | +2.00 (1.04) |
| gade_surabhi_008/dark_bin | split | +1.57 | +1.5 | +0.33 | +0.89 (0.57) | +1.66 (1.06) |
| gade_surabhi_008/dark_bin | mat | +1.13 | -3.5 | +0.73 | +0.20 (0.17) | +1.20 (1.06) |
| gade_surabhi_008/dark_bin | pin0.25 | +1.24 | -3.5 | +0.40 | +0.54 (0.44) | +1.33 (1.07) |
| gade_surabhi_008/dark_bin | pin0.5 | +1.21 | -3.5 | +0.52 | +0.40 (0.33) | +1.28 (1.06) |
| gade_surabhi_008/dark_bin | lit2 | +1.11 | -3.5 | +0.71 | +0.18 (0.16) | +1.17 (1.06) |
| gade_surabhi_008/dark_bin | lit6 | +0.87 | -3.5 | +0.28 | +0.29 (0.34) | +0.92 (1.06) |
| amir_adnan_037/silver_car | stored | +0.23 | +0.0 | +0.20 | +0.22 (0.94) | +0.44 (1.88) |
| amir_adnan_037/silver_car | split | +0.35 | +0.0 | +0.40 | +0.31 (0.90) | +0.27 (0.78) |
| amir_adnan_037/silver_car | mat | +0.43 | -11.5 | +0.42 | -0.04 (-0.10) | +0.25 (0.57) |
| amir_adnan_037/silver_car | pin0.25 | +0.29 | -11.5 | +0.39 | +0.08 (0.29) | +0.16 (0.53) |
| amir_adnan_037/silver_car | pin0.5 | +0.38 | -11.5 | +0.41 | +0.01 (0.02) | +0.22 (0.57) |
| amir_adnan_037/silver_car | lit2 | +0.12 | -11.5 | +0.28 | -0.16 (-) | +0.19 (-) |
| amir_adnan_037/silver_car | lit6 | -0.06 | -11.5 | +0.20 | -0.01 (-) | -0.10 (-) |
| amir_adnan_037/blue_car | stored | +0.88 | +0.0 | +0.35 | +0.76 (0.86) | +0.99 (1.13) |
| amir_adnan_037/blue_car | split | +0.11 | +2.5 | +0.23 | +0.23 (-) | +0.23 (-) |
| amir_adnan_037/blue_car | mat | +0.08 | -3.5 | +0.20 | +0.07 (-) | +0.23 (-) |
| amir_adnan_037/blue_car | pin0.25 | +0.21 | -1.5 | +0.18 | +0.42 (2.01) | +0.33 (1.61) |
| amir_adnan_037/blue_car | pin0.5 | +0.20 | +5.5 | -0.16 | +0.30 (1.49) | +0.34 (1.66) |
| amir_adnan_037/blue_car | lit2 | +0.12 | +4.5 | -0.14 | +0.07 (-) | +0.23 (-) |
| amir_adnan_037/blue_car | lit6 | +0.12 | +6.5 | -0.19 | +0.14 (-) | +0.10 (-) |

## shadow-side segments

| object | variant | total step | largest jump at (px) | jump | step across +-2 (share) | step across +-6 (share) |
|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | stored | +0.22 | +8.5 | +0.30 | -0.49 (-2.22) | -0.37 (-1.69) |
| gade_surabhi_008/dark_grey_car | split | +0.14 | +8.5 | +0.29 | -0.54 (-) | -0.42 (-) |
| gade_surabhi_008/dark_grey_car | mat | +0.55 | +8.5 | +0.29 | +0.00 (0.01) | -0.00 (-0.00) |
| gade_surabhi_008/dark_grey_car | pin0.25 | +0.33 | +8.5 | +0.29 | -0.33 (-1.00) | -0.23 (-0.70) |
| gade_surabhi_008/dark_grey_car | pin0.5 | +0.44 | +8.5 | +0.29 | -0.23 (-0.53) | -0.11 (-0.26) |
| gade_surabhi_008/dark_grey_car | lit2 | +0.20 | +0.0 | -0.35 | -0.56 (-) | -0.38 (-) |
| gade_surabhi_008/dark_grey_car | lit6 | +0.10 | +0.0 | -0.46 | -0.68 (-) | -0.51 (-) |
| gade_surabhi_008/dark_bin | stored | +0.85 | +8.5 | +0.15 | +0.27 (0.31) | +0.61 (0.71) |
| gade_surabhi_008/dark_bin | split | +0.47 | +8.5 | +0.13 | +0.05 (0.12) | +0.27 (0.57) |
| gade_surabhi_008/dark_bin | mat | +0.05 | +3.5 | -0.26 | -0.00 (-) | -0.12 (-) |
| gade_surabhi_008/dark_bin | pin0.25 | +0.16 | +8.5 | +0.13 | -0.11 (-) | -0.03 (-) |
| gade_surabhi_008/dark_bin | pin0.5 | +0.12 | +3.5 | -0.22 | -0.02 (-) | -0.07 (-) |
| gade_surabhi_008/dark_bin | lit2 | +0.11 | +0.0 | -0.21 | -0.18 (-) | -0.08 (-) |
| gade_surabhi_008/dark_bin | lit6 | +0.01 | +0.0 | -0.28 | -0.27 (-) | -0.16 (-) |
| amir_adnan_037/silver_car | stored | -0.53 | +5.5 | +0.27 | -0.59 (1.11) | -0.43 (0.82) |
| amir_adnan_037/silver_car | split | +0.08 | +5.5 | +0.28 | -0.08 (-) | +0.25 (-) |
| amir_adnan_037/silver_car | mat | +0.29 | -3.5 | +0.43 | -0.16 (-0.54) | +0.40 (1.35) |
| amir_adnan_037/silver_car | pin0.25 | -0.00 | -4.5 | +0.20 | -0.25 (-) | +0.10 (-) |
| amir_adnan_037/silver_car | pin0.5 | +0.13 | -3.5 | +0.25 | -0.26 (-) | +0.23 (-) |
| amir_adnan_037/silver_car | lit2 | -0.11 | -4.5 | +0.19 | -0.18 (-) | +0.01 (-) |
| amir_adnan_037/silver_car | lit6 | -0.19 | -4.5 | +0.17 | -0.32 (-) | -0.06 (-) |
| amir_adnan_037/blue_car | stored | -0.03 | +9.5 | +0.25 | -0.06 (-) | -0.50 (-) |
| amir_adnan_037/blue_car | split | -0.53 | +2.5 | -0.18 | -0.18 (0.35) | -0.82 (1.56) |
| amir_adnan_037/blue_car | mat | -0.32 | +4.5 | -0.24 | -0.06 (0.19) | -0.53 (1.68) |
| amir_adnan_037/blue_car | pin0.25 | -0.35 | +9.5 | +0.20 | -0.12 (0.35) | -0.62 (1.78) |
| amir_adnan_037/blue_car | pin0.5 | -0.26 | +9.5 | +0.22 | -0.05 (0.21) | -0.51 (1.95) |
| amir_adnan_037/blue_car | lit2 | -0.39 | +9.5 | +0.21 | -0.11 (0.27) | -0.68 (1.74) |
| amir_adnan_037/blue_car | lit6 | -0.28 | +2.5 | -0.14 | -0.13 (0.45) | -0.56 (1.97) |
