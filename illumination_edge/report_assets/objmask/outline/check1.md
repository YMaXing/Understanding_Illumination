# Smoothness weight along the SAM 3 mask outlines (stored configuration 3; val; information only)

Band: within 2 px of the outline. Relaxed: minimum w within 2 px of an outline pixel <= 0.1. In configuration 3 w = w_illum_term (geometry_term false), so geometric-edge relaxation is zero by construction.

| object (mask) | outline px | median w in band | outline relaxed (w <= 0.1) | by illumination term | by geometric term | outline on an illumination edge (not material) |
|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car (car 0.96) | 587 | 0.08 | 0.75 | 0.75 | 0.00 | 0.77 (0.45) |
| gade_surabhi_008/dark_bin (trash can 0.91) | 516 | 0.05 | 0.85 | 0.85 | 0.00 | 0.72 (0.56) |
| amir_adnan_037/silver_car (car 0.92) | 224 | 0.05 | 0.91 | 0.91 | 0.00 | 0.86 (0.54) |
| amir_adnan_037/blue_car (car 0.95) | 451 | 0.33 | 0.68 | 0.68 | 0.00 | 0.77 (0.40) |

Share of the object's valid pixels in regions shared with its surroundings (>= 50 valid px outside):

| object | stored, outside polygon | t0.5 s0, outside polygon | stored, outside mask | t0.5 s0, outside mask |
|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | 0.42 | 0.29 | 0.42 | 0.03 |
| gade_surabhi_008/dark_bin | 0.72 | 0.71 | 0.81 | 0.06 |
| amir_adnan_037/silver_car | 1.00 | 0.28 | 1.00 | 0.25 |
| amir_adnan_037/blue_car | 0.62 | 0.25 | 0.64 | 0.17 |
