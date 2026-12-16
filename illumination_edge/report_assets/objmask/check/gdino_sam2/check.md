# Object masks (gdino_sam2): check against the A4 polygons and the 82 shared-region crossings (val; information only)

## score >= 0.3

| object | instances in image | best IoU | label, score | mask area outside polygon | polygon covered | crossings | cut by best mask (>= half / any px) | cut by any mask (>= half / any px) |
|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_079/red_car | 2 | 0.82 | car, 0.71 | 0.04 | 0.85 | 3 | 1 / 3 | 1 / 3 |
| acharya_mrudula_079/hydrant | 2 | 0.75 | fire hydrant, 0.83 | 0.03 | 0.77 | 7 | 1 / 7 | 1 / 7 |
| amir_adnan_037/blue_car | 18 | 0.80 | car, 0.61 | 0.01 | 0.81 | 14 | 8 / 12 | 9 / 13 |
| amir_adnan_037/silver_car | 18 | 0.69 | car, 0.54 | 0.11 | 0.75 | 7 | 2 / 7 | 3 / 7 |
| baskar_akilan_004/orange_object | 0 | 0.00 | - | - | - | 9 | 0 / 0 | 0 / 0 |
| gade_surabhi_008/dark_grey_car | 8 | 0.95 | car, 0.69 | 0.02 | 0.97 | 9 | 9 / 9 | 9 / 9 |
| gade_surabhi_008/dark_bin | 8 | 0.90 | trash, 0.42 | 0.03 | 0.93 | 9 | 8 / 9 | 8 / 9 |
| gade_surabhi_013/blue_car_hood | 11 | 0.31 | car, 0.50 | 0.68 | 1.00 | 16 | 2 / 5 | 2 / 5 |
| gade_surabhi_013/white_car_door | 11 | 0.26 | truck, 0.31 | 0.74 | 1.00 | 2 | 0 / 0 | 0 / 0 |
| gade_surabhi_013/white_car_rear_wheel | 11 | 0.08 | car van, 0.44 | 0.92 | 0.91 | 6 | 0 / 3 | 0 / 3 |

Total of 82 crossings cut: best-matching mask 31 (>= half) / 55 (any px); any mask 33 / 56.

## score >= 0.5

| object | instances in image | best IoU | label, score | mask area outside polygon | polygon covered | crossings | cut by best mask (>= half / any px) | cut by any mask (>= half / any px) |
|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_079/red_car | 2 | 0.82 | car, 0.71 | 0.04 | 0.85 | 3 | 1 / 3 | 1 / 3 |
| acharya_mrudula_079/hydrant | 2 | 0.75 | fire hydrant, 0.83 | 0.03 | 0.77 | 7 | 1 / 7 | 1 / 7 |
| amir_adnan_037/blue_car | 7 | 0.80 | car, 0.61 | 0.01 | 0.81 | 14 | 8 / 12 | 9 / 12 |
| amir_adnan_037/silver_car | 7 | 0.69 | car, 0.54 | 0.11 | 0.75 | 7 | 2 / 7 | 2 / 7 |
| baskar_akilan_004/orange_object | 0 | 0.00 | - | - | - | 9 | 0 / 0 | 0 / 0 |
| gade_surabhi_008/dark_grey_car | 3 | 0.95 | car, 0.69 | 0.02 | 0.97 | 9 | 9 / 9 | 9 / 9 |
| gade_surabhi_008/dark_bin | 3 | 0.00 | car, 0.69 | 1.00 | 0.01 | 9 | 2 / 4 | 2 / 4 |
| gade_surabhi_013/blue_car_hood | 1 | 0.31 | car, 0.50 | 0.68 | 1.00 | 16 | 2 / 5 | 2 / 5 |
| gade_surabhi_013/white_car_door | 1 | 0.00 | car, 0.50 | 1.00 | 0.00 | 2 | 0 / 0 | 0 / 0 |
| gade_surabhi_013/white_car_rear_wheel | 1 | 0.00 | car, 0.50 | 1.00 | 0.00 | 6 | 0 / 0 | 0 / 0 |

Total of 82 crossings cut: best-matching mask 25 (>= half) / 47 (any px); any mask 26 / 47.

Crop sheet: sheet.png (70 instances with score >= 0.3; outline green >= 0.5, yellow 0.3-0.5; A4 polygons magenta).
