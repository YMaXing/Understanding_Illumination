# Step 3: highlight-trimmed anchor inside the SAM 3 instance regions (on the split; 008 and 037; information only)

Outline step = mean log L over +3..+5 minus -5..-3; band ridge = max over -3..+3 minus the mean of -8..-6 and +6..+8; interior - exterior = mean over -12..-8 minus +8..+12 (mean-channel log L, per side).

## lit-side segments

| instance | arm | outline step | band ridge | interior - exterior | L share; R offset (whole object) |
|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | stored | +0.93 | +0.62 | -1.27 | 1.21; +0.53 |
| gade_surabhi_008/dark_grey_car | k0 | +0.37 | +0.33 | -0.69 | 0.90; -0.14 |
| gade_surabhi_008/dark_grey_car | k2 | +0.35 | +0.32 | -0.65 | 0.89; -0.19 |
| gade_surabhi_008/dark_grey_car | k5 | +0.37 | +0.30 | -0.62 | 0.85; -0.25 |
| gade_surabhi_008/dark_grey_car | k10 | +0.34 | +0.30 | -0.58 | 0.80; -0.36 |
| gade_surabhi_008/dark_grey_car | k20 | +0.31 | +0.26 | -0.50 | 0.71; -0.49 |
| gade_surabhi_008/dark_bin | stored | +1.78 | +0.92 | -1.89 | 0.99; -0.07 |
| gade_surabhi_008/dark_bin | k0 | +1.41 | +0.77 | -1.54 | 0.86; -0.39 |
| gade_surabhi_008/dark_bin | k2 | +1.31 | +0.72 | -1.44 | 0.81; -0.53 |
| gade_surabhi_008/dark_bin | k5 | +1.20 | +0.65 | -1.30 | 0.76; -0.66 |
| gade_surabhi_008/dark_bin | k10 | +1.17 | +0.62 | -1.22 | 0.73; -0.74 |
| gade_surabhi_008/dark_bin | k20 | +1.10 | +0.59 | -1.15 | 0.68; -0.85 |
| amir_adnan_037/silver_car | stored | +0.31 | +0.05 | -0.16 | 1.05; -0.19 |
| amir_adnan_037/silver_car | k0 | +0.12 | -0.03 | -0.39 | 0.83; -0.02 |
| amir_adnan_037/silver_car | k2 | +0.14 | -0.01 | -0.42 | 0.85; -0.03 |
| amir_adnan_037/silver_car | k5 | +0.15 | -0.02 | -0.48 | 0.89; -0.06 |
| amir_adnan_037/silver_car | k10 | +0.21 | +0.01 | -0.56 | 1.01; +0.01 |
| amir_adnan_037/silver_car | k20 | +0.19 | -0.02 | -0.46 | 0.85; -0.02 |
| amir_adnan_037/blue_car | stored | +1.18 | +0.88 | -0.83 | 0.41; -0.77 |
| amir_adnan_037/blue_car | k0 | +0.47 | +0.50 | -0.07 | -0.12; -1.70 |
| amir_adnan_037/blue_car | k2 | +0.47 | +0.49 | -0.08 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k5 | +0.46 | +0.48 | -0.07 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k10 | +0.41 | +0.45 | -0.02 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k20 | +0.33 | +0.40 | +0.05 | -0.06; -1.69 |

## shadow-side segments

| instance | arm | outline step | band ridge | interior - exterior | L share; R offset (whole object) |
|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | stored | -0.45 | +0.31 | -0.43 | 1.21; +0.53 |
| gade_surabhi_008/dark_grey_car | k0 | -0.46 | +0.31 | -0.33 | 0.90; -0.14 |
| gade_surabhi_008/dark_grey_car | k2 | -0.45 | +0.30 | -0.36 | 0.89; -0.19 |
| gade_surabhi_008/dark_grey_car | k5 | -0.44 | +0.28 | -0.34 | 0.85; -0.25 |
| gade_surabhi_008/dark_grey_car | k10 | -0.49 | +0.30 | -0.26 | 0.80; -0.36 |
| gade_surabhi_008/dark_grey_car | k20 | -0.54 | +0.29 | -0.14 | 0.71; -0.49 |
| gade_surabhi_008/dark_bin | stored | +0.40 | +0.25 | -0.95 | 0.99; -0.07 |
| gade_surabhi_008/dark_bin | k0 | +0.10 | +0.20 | -0.55 | 0.86; -0.39 |
| gade_surabhi_008/dark_bin | k2 | +0.03 | +0.21 | -0.44 | 0.81; -0.53 |
| gade_surabhi_008/dark_bin | k5 | -0.01 | +0.22 | -0.33 | 0.76; -0.66 |
| gade_surabhi_008/dark_bin | k10 | -0.03 | +0.23 | -0.25 | 0.73; -0.74 |
| gade_surabhi_008/dark_bin | k20 | -0.04 | +0.20 | -0.20 | 0.68; -0.85 |
| amir_adnan_037/silver_car | stored | -0.70 | +0.17 | +0.56 | 1.05; -0.19 |
| amir_adnan_037/silver_car | k0 | -0.08 | +0.03 | -0.03 | 0.83; -0.02 |
| amir_adnan_037/silver_car | k2 | -0.05 | +0.03 | -0.06 | 0.85; -0.03 |
| amir_adnan_037/silver_car | k5 | -0.03 | +0.03 | -0.11 | 0.89; -0.06 |
| amir_adnan_037/silver_car | k10 | +0.11 | +0.02 | -0.25 | 1.01; +0.01 |
| amir_adnan_037/silver_car | k20 | +0.12 | -0.02 | -0.18 | 0.85; -0.02 |
| amir_adnan_037/blue_car | stored | -0.26 | +0.12 | -0.13 | 0.41; -0.77 |
| amir_adnan_037/blue_car | k0 | -0.57 | +0.24 | +0.42 | -0.12; -1.70 |
| amir_adnan_037/blue_car | k2 | -0.55 | +0.25 | +0.42 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k5 | -0.54 | +0.26 | +0.41 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k10 | -0.50 | +0.24 | +0.35 | -0.12; -1.69 |
| amir_adnan_037/blue_car | k20 | -0.42 | +0.24 | +0.26 | -0.06; -1.69 |

## Pairs crossing the instance outlines (call per arm)

| gade_surabhi_008 pair | type | instance | stored_cfg3 | t0.5_s+0 | lit6 | k10 | k2 | k20 | k5 |
|---|---|---|---|---|---|---|---|---|---|
| t=1795307711727 | m | dark_grey_car | fail | fail | pass | pass | fail | pass | pass |
| t=1795307713344 | m | dark_grey_car | fail | fail | pass | pass | fail | pass | fail |
| t=1795307721882 | m | dark_grey_car | pass | fail | fail | fail | fail | fail | fail |
| t=1795307721882 | m | dark_bin | pass | fail | fail | fail | fail | fail | fail |
| t=1795307724310 | m | dark_bin | fail | fail | fail | fail | fail | fail | fail |
| t=1795307727344 | m | dark_bin | fail | fail | fail | fail | fail | fail | fail |
| t=1795307817793 | m | dark_bin | not scored | not scored | not scored | not scored | not scored | not scored | not scored |
| t=1795478654646 | d_R | dark_grey_car | fail | fail | fail | fail | fail | fail | fail |

| amir_adnan_037 pair | type | instance | stored_cfg3 | t0.5_s+0 | lit6 | k10 | k2 | k20 | k5 |
|---|---|---|---|---|---|---|---|---|---|
| t=1795311378748 | m | blue_car | fail | fail | fail | fail | fail | fail | fail |
| t=1795311480627 | m | silver_car | fail | fail | fail | fail | fail | fail | fail |
| t=1795311480627 | m | blue_car | fail | fail | fail | fail | fail | fail | fail |
| t=1795401437363 | d_R | blue_car | fail | fail | fail | fail | fail | fail | fail |
| t=1795401475980 | s_random | blue_car | fail | fail | fail | fail | fail | fail | fail |

## log L along the outline normal (every 4 px, -40 ... +12; lit / shadow)

| instance | arm | seg | -40 | -36 | -32 | -28 | -24 | -20 | -16 | -12 | -8 | -4 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | stored | lit | -1.50 | -1.77 | -1.65 | -2.08 | -2.06 | -2.08 | -1.98 | -1.99 | -2.12 | -1.58 | -0.70 | -0.84 | -0.75 |
| gade_surabhi_008/dark_grey_car | stored | shadow | -2.95 | -2.86 | -2.81 | -2.73 | -2.62 | -2.40 | -2.34 | -2.24 | -2.17 | -1.91 | -2.34 | -2.17 | -1.50 |
| gade_surabhi_008/dark_grey_car | k0 | lit | -1.13 | -1.44 | -1.42 | -1.71 | -1.66 | -1.59 | -1.42 | -1.43 | -1.57 | -1.08 | -0.74 | -0.88 | -0.77 |
| gade_surabhi_008/dark_grey_car | k0 | shadow | -2.38 | -2.28 | -2.28 | -2.26 | -2.17 | -2.01 | -1.98 | -1.92 | -1.90 | -1.69 | -2.13 | -1.95 | -1.31 |
| gade_surabhi_008/dark_grey_car | k2 | lit | -1.12 | -1.41 | -1.41 | -1.67 | -1.62 | -1.55 | -1.41 | -1.40 | -1.53 | -1.06 | -0.74 | -0.88 | -0.77 |
| gade_surabhi_008/dark_grey_car | k2 | shadow | -2.33 | -2.23 | -2.25 | -2.22 | -2.14 | -1.99 | -1.96 | -1.91 | -1.90 | -1.68 | -2.11 | -1.92 | -1.28 |
| gade_surabhi_008/dark_grey_car | k5 | lit | -1.15 | -1.36 | -1.33 | -1.58 | -1.56 | -1.47 | -1.38 | -1.37 | -1.50 | -1.07 | -0.74 | -0.88 | -0.77 |
| gade_surabhi_008/dark_grey_car | k5 | shadow | -2.24 | -2.15 | -2.17 | -2.16 | -2.07 | -1.94 | -1.93 | -1.87 | -1.86 | -1.68 | -2.09 | -1.89 | -1.25 |
| gade_surabhi_008/dark_grey_car | k10 | lit | -1.15 | -1.32 | -1.25 | -1.48 | -1.47 | -1.39 | -1.36 | -1.33 | -1.50 | -1.05 | -0.74 | -0.89 | -0.78 |
| gade_surabhi_008/dark_grey_car | k10 | shadow | -2.16 | -2.04 | -2.06 | -2.04 | -1.97 | -1.83 | -1.83 | -1.77 | -1.76 | -1.61 | -2.07 | -1.88 | -1.23 |
| gade_surabhi_008/dark_grey_car | k20 | lit | -1.20 | -1.29 | -1.21 | -1.39 | -1.39 | -1.32 | -1.29 | -1.34 | -1.39 | -1.05 | -0.75 | -0.91 | -0.79 |
| gade_surabhi_008/dark_grey_car | k20 | shadow | -2.00 | -1.86 | -1.83 | -1.83 | -1.77 | -1.68 | -1.67 | -1.62 | -1.64 | -1.56 | -2.07 | -1.87 | -1.22 |
| gade_surabhi_008/dark_bin | stored | lit | -2.53 | -2.52 | -2.49 | -2.46 | -2.43 | -2.40 | -2.34 | -2.26 | -2.15 | -1.99 | -0.20 | -0.20 | -0.49 |
| gade_surabhi_008/dark_bin | stored | shadow | -2.53 | -2.53 | -2.49 | -2.47 | -2.45 | -2.40 | -2.30 | -2.20 | -2.10 | -1.91 | -1.52 | -1.42 | -1.07 |
| gade_surabhi_008/dark_bin | k0 | lit | -2.12 | -2.12 | -2.09 | -2.06 | -2.03 | -2.00 | -1.93 | -1.86 | -1.74 | -1.59 | -0.13 | -0.14 | -0.43 |
| gade_surabhi_008/dark_bin | k0 | shadow | -2.12 | -2.13 | -2.09 | -2.07 | -2.05 | -2.00 | -1.90 | -1.80 | -1.70 | -1.53 | -1.45 | -1.39 | -1.10 |
| gade_surabhi_008/dark_bin | k2 | lit | -1.98 | -1.98 | -1.95 | -1.93 | -1.89 | -1.86 | -1.80 | -1.72 | -1.66 | -1.46 | -0.13 | -0.13 | -0.42 |
| gade_surabhi_008/dark_bin | k2 | shadow | -1.99 | -1.99 | -1.96 | -1.94 | -1.92 | -1.87 | -1.76 | -1.67 | -1.57 | -1.40 | -1.41 | -1.36 | -1.08 |
| gade_surabhi_008/dark_bin | k5 | lit | -1.84 | -1.84 | -1.81 | -1.79 | -1.75 | -1.72 | -1.66 | -1.58 | -1.53 | -1.35 | -0.14 | -0.14 | -0.41 |
| gade_surabhi_008/dark_bin | k5 | shadow | -1.85 | -1.86 | -1.82 | -1.80 | -1.78 | -1.73 | -1.62 | -1.53 | -1.45 | -1.29 | -1.35 | -1.33 | -1.07 |
| gade_surabhi_008/dark_bin | k10 | lit | -1.76 | -1.76 | -1.73 | -1.71 | -1.68 | -1.65 | -1.59 | -1.52 | -1.47 | -1.33 | -0.15 | -0.16 | -0.44 |
| gade_surabhi_008/dark_bin | k10 | shadow | -1.77 | -1.78 | -1.74 | -1.72 | -1.70 | -1.65 | -1.55 | -1.46 | -1.42 | -1.28 | -1.36 | -1.34 | -1.11 |
| gade_surabhi_008/dark_bin | k20 | lit | -1.65 | -1.66 | -1.63 | -1.61 | -1.58 | -1.55 | -1.50 | -1.45 | -1.42 | -1.27 | -0.16 | -0.17 | -0.45 |
| gade_surabhi_008/dark_bin | k20 | shadow | -1.66 | -1.67 | -1.65 | -1.63 | -1.61 | -1.56 | -1.47 | -1.40 | -1.37 | -1.26 | -1.33 | -1.31 | -1.12 |
| amir_adnan_037/silver_car | stored | lit | - | - | - | - | - | - | 0.51 | -0.71 | -0.91 | -0.93 | -0.74 | -0.58 | -0.70 |
| amir_adnan_037/silver_car | stored | shadow | - | - | - | - | - | - | -0.54 | -0.93 | -0.94 | -1.04 | -1.80 | -1.43 | -1.45 |
| amir_adnan_037/silver_car | k0 | lit | - | - | - | - | - | - | 0.10 | -0.94 | -0.37 | -0.27 | -0.23 | -0.14 | -0.36 |
| amir_adnan_037/silver_car | k0 | shadow | - | - | - | - | - | - | -0.94 | -1.14 | -1.13 | -1.22 | -1.34 | -1.02 | -1.10 |
| amir_adnan_037/silver_car | k2 | lit | - | - | - | - | - | - | 0.06 | -0.98 | -0.39 | -0.28 | -0.22 | -0.14 | -0.35 |
| amir_adnan_037/silver_car | k2 | shadow | - | - | - | - | - | - | -0.98 | -1.17 | -1.16 | -1.24 | -1.32 | -1.01 | -1.09 |
| amir_adnan_037/silver_car | k5 | lit | - | - | - | - | - | - | 0.01 | -1.03 | -0.41 | -0.33 | -0.21 | -0.14 | -0.32 |
| amir_adnan_037/silver_car | k5 | shadow | - | - | - | - | - | - | -1.04 | -1.22 | -1.20 | -1.28 | -1.33 | -1.01 | -1.09 |
| amir_adnan_037/silver_car | k10 | lit | - | - | - | - | - | - | -0.08 | -1.11 | -0.45 | -0.36 | -0.18 | -0.11 | -0.27 |
| amir_adnan_037/silver_car | k10 | shadow | - | - | - | - | - | - | -1.12 | -1.32 | -1.32 | -1.39 | -1.29 | -1.00 | -1.04 |
| amir_adnan_037/silver_car | k20 | lit | - | - | - | - | - | - | -0.10 | -0.89 | -0.35 | -0.31 | -0.16 | -0.08 | -0.20 |
| amir_adnan_037/silver_car | k20 | shadow | - | - | - | - | - | - | -0.91 | -1.17 | -1.21 | -1.33 | -1.21 | -0.95 | -0.97 |
| amir_adnan_037/blue_car | stored | lit | - | -0.57 | -0.43 | -0.32 | -0.37 | -0.72 | -0.91 | -1.08 | -1.06 | -0.96 | 0.23 | -0.19 | -0.21 |
| amir_adnan_037/blue_car | stored | shadow | - | -0.54 | -0.54 | -0.54 | -0.58 | -0.36 | -0.71 | -1.10 | -1.05 | -1.05 | -1.33 | -1.25 | -0.70 |
| amir_adnan_037/blue_car | k0 | lit | - | 0.33 | 0.48 | 0.59 | 0.56 | 0.24 | 0.02 | -0.19 | -0.19 | -0.11 | 0.35 | -0.08 | -0.10 |
| amir_adnan_037/blue_car | k0 | shadow | - | 0.36 | 0.35 | 0.35 | 0.33 | 0.56 | 0.17 | -0.25 | -0.26 | -0.30 | -0.86 | -0.88 | -0.53 |
| amir_adnan_037/blue_car | k2 | lit | - | 0.32 | 0.48 | 0.55 | 0.55 | 0.22 | -0.00 | -0.20 | -0.20 | -0.11 | 0.35 | -0.08 | -0.11 |
| amir_adnan_037/blue_car | k2 | shadow | - | 0.36 | 0.35 | 0.35 | 0.33 | 0.56 | 0.17 | -0.24 | -0.26 | -0.31 | -0.86 | -0.87 | -0.53 |
| amir_adnan_037/blue_car | k5 | lit | - | 0.33 | 0.48 | 0.53 | 0.47 | 0.20 | -0.01 | -0.19 | -0.19 | -0.11 | 0.34 | -0.08 | -0.11 |
| amir_adnan_037/blue_car | k5 | shadow | - | 0.37 | 0.35 | 0.36 | 0.28 | 0.58 | 0.18 | -0.23 | -0.28 | -0.31 | -0.85 | -0.85 | -0.53 |
| amir_adnan_037/blue_car | k10 | lit | - | 0.24 | 0.40 | 0.46 | 0.40 | 0.15 | -0.04 | -0.16 | -0.15 | -0.07 | 0.32 | -0.10 | -0.12 |
| amir_adnan_037/blue_car | k10 | shadow | - | 0.26 | 0.25 | 0.27 | 0.20 | 0.50 | 0.12 | -0.27 | -0.32 | -0.32 | -0.82 | -0.82 | -0.52 |
| amir_adnan_037/blue_car | k20 | lit | - | 0.13 | 0.25 | 0.26 | 0.18 | 0.02 | -0.05 | -0.07 | -0.05 | 0.03 | 0.33 | -0.07 | -0.09 |
| amir_adnan_037/blue_car | k20 | shadow | - | 0.15 | 0.14 | 0.13 | 0.10 | 0.04 | -0.15 | -0.30 | -0.36 | -0.31 | -0.74 | -0.75 | -0.50 |
