# Object masks (sam3): check against the A4 polygons and the 82 shared-region crossings (val; information only)

## score >= 0.3

| object | instances in image | best IoU | label, score | mask area outside polygon | polygon covered | crossings | cut by best mask (>= half / any px) | cut by any mask (>= half / any px) |
|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_079/red_car | 2 | 0.82 | car, 0.94 | 0.03 | 0.84 | 3 | 2 / 3 | 2 / 3 |
| acharya_mrudula_079/hydrant | 2 | 0.76 | fire hydrant, 0.93 | 0.04 | 0.78 | 7 | 1 / 7 | 1 / 7 |
| amir_adnan_037/blue_car | 26 | 0.83 | car, 0.95 | 0.01 | 0.83 | 14 | 9 / 12 | 9 / 13 |
| amir_adnan_037/silver_car | 26 | 0.69 | car, 0.92 | 0.10 | 0.75 | 7 | 3 / 6 | 3 / 6 |
| baskar_akilan_004/orange_object | 4 | 0.65 | trash can, 0.44 | 0.15 | 0.73 | 9 | 2 / 9 | 2 / 9 |
| gade_surabhi_008/dark_grey_car | 38 | 0.95 | car, 0.96 | 0.02 | 0.97 | 9 | 9 / 9 | 9 / 9 |
| gade_surabhi_008/dark_bin | 38 | 0.91 | trash can, 0.91 | 0.03 | 0.94 | 9 | 6 / 8 | 9 / 9 |
| gade_surabhi_013/blue_car_hood | 11 | 0.31 | car, 0.91 | 0.68 | 1.00 | 16 | 2 / 5 | 2 / 5 |
| gade_surabhi_013/white_car_door | 11 | 0.26 | van, 0.34 | 0.74 | 1.00 | 2 | 0 / 0 | 0 / 0 |
| gade_surabhi_013/white_car_rear_wheel | 11 | 0.08 | car, 0.86 | 0.92 | 0.90 | 6 | 0 / 3 | 0 / 3 |

Total of 82 crossings cut: best-matching mask 34 (>= half) / 62 (any px); any mask 37 / 64.

## score >= 0.5

| object | instances in image | best IoU | label, score | mask area outside polygon | polygon covered | crossings | cut by best mask (>= half / any px) | cut by any mask (>= half / any px) |
|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_079/red_car | 2 | 0.82 | car, 0.94 | 0.03 | 0.84 | 3 | 2 / 3 | 2 / 3 |
| acharya_mrudula_079/hydrant | 2 | 0.76 | fire hydrant, 0.93 | 0.04 | 0.78 | 7 | 1 / 7 | 1 / 7 |
| amir_adnan_037/blue_car | 18 | 0.83 | car, 0.95 | 0.01 | 0.83 | 14 | 9 / 12 | 9 / 13 |
| amir_adnan_037/silver_car | 18 | 0.69 | car, 0.92 | 0.10 | 0.75 | 7 | 3 / 6 | 3 / 6 |
| baskar_akilan_004/orange_object | 0 | 0.00 | - | - | - | 9 | 0 / 0 | 0 / 0 |
| gade_surabhi_008/dark_grey_car | 12 | 0.95 | car, 0.96 | 0.02 | 0.97 | 9 | 9 / 9 | 9 / 9 |
| gade_surabhi_008/dark_bin | 12 | 0.91 | trash can, 0.91 | 0.03 | 0.94 | 9 | 6 / 8 | 9 / 9 |
| gade_surabhi_013/blue_car_hood | 10 | 0.31 | car, 0.91 | 0.68 | 1.00 | 16 | 2 / 5 | 2 / 5 |
| gade_surabhi_013/white_car_door | 10 | 0.26 | car, 0.86 | 0.74 | 1.00 | 2 | 0 / 0 | 0 / 0 |
| gade_surabhi_013/white_car_rear_wheel | 10 | 0.08 | car, 0.86 | 0.92 | 0.90 | 6 | 0 / 3 | 0 / 3 |

Total of 82 crossings cut: best-matching mask 32 (>= half) / 53 (any px); any mask 35 / 55.

Crop sheet: sheet.png (136 instances with score >= 0.3; outline green >= 0.5, yellow 0.3-0.5; A4 polygons magenta).
