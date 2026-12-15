# A4 outlines against geom_v1_1 depth edges; shared-region crossings (configuration 3; val; information only)

depth_edges_bound_regions in the stored configuration 3 bundles: amir_adnan_037 False, acharya_mrudula_079 False, baskar_akilan_004 False, gade_surabhi_008 False, gade_surabhi_013 False

On = within 2 px of the upsampled depth_edge_mask (also 4 px); gap = not on, with on pixels within 10 outline steps on both sides; crossing = run of outline pixels with the region within 3 px on both sides (>= 3 px).

| image | object | outline px | on depth edge (2 px / 4 px) | in a gap | crossings | on / gap / away | lightness-like (of with an angle) |
|---|---|---|---|---|---|---|---|
| amir_adnan_037 | blue_car | 400 | 0.38 / 0.55 | 0.02 | 14 | 5 / 0 / 9 | 7 of 7 |
| amir_adnan_037 | silver_car | 187 | 0.16 / 0.32 | 0.01 | 7 | 0 / 0 / 7 | 4 of 4 |
| acharya_mrudula_079 | red_car | 334 | 0.13 / 0.30 | 0.05 | 3 | 0 / 1 / 2 | 1 of 2 |
| acharya_mrudula_079 | hydrant | 183 | 0.31 / 0.62 | 0.11 | 7 | 2 / 0 / 5 | 4 of 6 |
| baskar_akilan_004 | orange_object | 209 | 0.00 / 0.00 | 0.00 | 9 | 0 / 0 / 9 | 2 of 8 |
| gade_surabhi_008 | dark_grey_car | 589 | 0.48 / 0.63 | 0.04 | 9 | 6 / 0 / 3 | 4 of 6 |
| gade_surabhi_008 | dark_bin | 428 | 0.57 / 0.96 | 0.04 | 9 | 6 / 0 / 3 | 4 of 6 |
| gade_surabhi_013 | blue_car_hood | 519 | 0.16 / 0.19 | 0.00 | 16 | 2 / 0 / 14 | 6 of 14 |
| gade_surabhi_013 | white_car_door | 1064 | 0.09 / 0.11 | 0.01 | 2 | 1 / 0 / 1 | 1 of 1 |
| gade_surabhi_013 | white_car_rear_wheel | 533 | 0.23 / 0.36 | 0.02 | 6 | 1 / 0 / 5 | 3 of 6 |

| image | object | region | crossing px | start (row, col) | on / gap / away share | class | folded, step |
|---|---|---|---|---|---|---|---|
| amir_adnan_037 | blue_car | 170 | 124 | 567, 604 | 0.33 / 0.06 / 0.61 | away | 12.0 L, 0.81 |
| amir_adnan_037 | blue_car | 46 | 79 | 495, 510 | 0.58 / 0.00 / 0.42 | on | 10.9 L, 0.36 |
| amir_adnan_037 | blue_car | 172 | 49 | 567, 470 | 0.18 / 0.00 / 0.82 | away | 7.5 L, 0.54 |
| amir_adnan_037 | blue_car | 143 | 37 | 538, 610 | 0.81 / 0.05 / 0.14 | on | 3.5 L, 0.43 |
| amir_adnan_037 | blue_car | 169 | 31 | 510, 457 | 0.19 / 0.00 / 0.81 | away | 6.0 L, 1.17 |
| amir_adnan_037 | blue_car | 169 | 29 | 505, 587 | 0.00 / 0.00 / 1.00 | away | 3.4 L, 0.22 |
| amir_adnan_037 | blue_car | 179 | 16 | 526, 606 | 0.00 / 0.00 / 1.00 | away | 5.0 L, 0.05 |
| amir_adnan_037 | blue_car | 169 | 14 | 496, 488 | 1.00 / 0.00 / 0.00 | on | - |
| amir_adnan_037 | blue_car | 182 | 14 | 572, 483 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | blue_car | 169 | 13 | 525, 457 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | blue_car | 169 | 10 | 495, 504 | 1.00 / 0.00 / 0.00 | on | - |
| amir_adnan_037 | blue_car | 159 | 8 | 513, 457 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | blue_car | 46 | 7 | 497, 485 | 1.00 / 0.00 / 0.00 | on | - |
| amir_adnan_037 | blue_car | 159 | 7 | 527, 457 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | silver_car | 172 | 97 | 522, 460 | 0.29 / 0.02 / 0.69 | away | 14.1 L, 0.15 |
| amir_adnan_037 | silver_car | 159 | 58 | 522, 410 | 0.03 / 0.00 / 0.97 | away | 6.3 L, 0.98 |
| amir_adnan_037 | silver_car | 169 | 28 | 498, 460 | 0.00 / 0.00 / 1.00 | away | 3.5 L, 0.94 |
| amir_adnan_037 | silver_car | 159 | 11 | 488, 450 | 0.00 / 0.00 / 1.00 | away | 12.6 L, 2.08 |
| amir_adnan_037 | silver_car | 46 | 9 | 488, 444 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | silver_car | 177 | 8 | 548, 419 | 0.00 / 0.00 / 1.00 | away | - |
| amir_adnan_037 | silver_car | 159 | 7 | 506, 461 | 0.00 / 0.00 / 1.00 | away | - |
| acharya_mrudula_079 | red_car | 184 | 132 | 513, 723 | 0.15 / 0.02 / 0.83 | away | 36.9, 0.04 |
| acharya_mrudula_079 | red_car | 184 | 50 | 538, 767 | 0.20 / 0.14 / 0.66 | away | 3.8 L, 1.46 |
| acharya_mrudula_079 | red_car | 195 | 8 | 396, 762 | 0.12 / 0.62 / 0.25 | gap | - |
| acharya_mrudula_079 | hydrant | 187 | 50 | 367, 262 | 0.68 / 0.20 / 0.12 | on | 29.6, 0.89 |
| acharya_mrudula_079 | hydrant | 207 | 36 | 433, 263 | 0.00 / 0.00 / 1.00 | away | 49.3, 0.02 |
| acharya_mrudula_079 | hydrant | 143 | 33 | 395, 257 | 0.09 / 0.12 / 0.79 | away | 7.5 L, 0.52 |
| acharya_mrudula_079 | hydrant | 205 | 25 | 411, 287 | 0.08 / 0.32 / 0.60 | away | 4.5 L, 0.10 |
| acharya_mrudula_079 | hydrant | 187 | 17 | 399, 286 | 0.82 / 0.06 / 0.12 | on | 13.7 L, 0.42 |
| acharya_mrudula_079 | hydrant | 200 | 16 | 407, 257 | 0.00 / 0.00 / 1.00 | away | 10.1 L, 0.19 |
| acharya_mrudula_079 | hydrant | 209 | 11 | 431, 285 | 0.00 / 0.00 / 1.00 | away | - |
| baskar_akilan_004 | orange_object | 8 | 53 | 169, 331 | 0.00 / 0.00 / 1.00 | away | 22.0, 0.11 |
| baskar_akilan_004 | orange_object | 9 | 39 | 164, 288 | 0.00 / 0.00 / 1.00 | away | 5.0 L, 0.46 |
| baskar_akilan_004 | orange_object | 16 | 37 | 200, 290 | 0.00 / 0.00 / 1.00 | away | 81.6, 0.13 |
| baskar_akilan_004 | orange_object | 7 | 28 | 143, 304 | 0.00 / 0.00 / 1.00 | away | 53.6, 0.04 |
| baskar_akilan_004 | orange_object | 15 | 25 | 150, 330 | 0.00 / 0.00 / 1.00 | away | 57.6, 0.18 |
| baskar_akilan_004 | orange_object | 17 | 22 | 202, 316 | 0.00 / 0.00 / 1.00 | away | 36.5, 0.09 |
| baskar_akilan_004 | orange_object | 18 | 18 | 204, 298 | 0.00 / 0.00 / 1.00 | away | 60.0, 0.13 |
| baskar_akilan_004 | orange_object | 11 | 15 | 140, 329 | 0.00 / 0.00 / 1.00 | away | 10.8 L, 0.17 |
| baskar_akilan_004 | orange_object | 8 | 7 | 140, 326 | 0.00 / 0.00 / 1.00 | away | - |
| gade_surabhi_008 | dark_grey_car | 156 | 160 | 620, 551 | 0.23 / 0.00 / 0.77 | away | 2.7 L, 1.49 |
| gade_surabhi_008 | dark_grey_car | 139 | 85 | 553, 581 | 0.16 / 0.00 / 0.84 | away | 3.4 L, 2.46 |
| gade_surabhi_008 | dark_grey_car | 123 | 70 | 516, 478 | 0.41 / 0.20 / 0.39 | on | 18.7, 1.66 |
| gade_surabhi_008 | dark_grey_car | 113 | 69 | 520, 414 | 0.67 / 0.07 / 0.26 | on | 43.8, 1.61 |
| gade_surabhi_008 | dark_grey_car | 117 | 67 | 547, 355 | 0.73 / 0.04 / 0.22 | on | 5.7 L, 1.90 |
| gade_surabhi_008 | dark_grey_car | 117 | 50 | 629, 396 | 0.16 / 0.00 / 0.84 | away | 8.5 L, 1.28 |
| gade_surabhi_008 | dark_grey_car | 139 | 16 | 539, 551 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_008 | dark_grey_car | 117 | 9 | 588, 355 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_008 | dark_grey_car | 142 | 7 | 575, 355 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_008 | dark_bin | 117 | 150 | 617, 354 | 0.76 / 0.05 / 0.19 | on | 2.1 L, 2.64 |
| gade_surabhi_008 | dark_bin | 117 | 86 | 575, 271 | 0.30 / 0.00 / 0.70 | away | 2.2 L, 0.38 |
| gade_surabhi_008 | dark_bin | 117 | 43 | 505, 349 | 0.77 / 0.23 / 0.00 | on | 2.1 L, 3.25 |
| gade_surabhi_008 | dark_bin | 138 | 28 | 543, 354 | 0.79 / 0.21 / 0.00 | on | 83.0, 0.23 |
| gade_surabhi_008 | dark_bin | 147 | 26 | 597, 271 | 0.00 / 0.00 / 1.00 | away | 7.0 L, 0.20 |
| gade_surabhi_008 | dark_bin | 117 | 23 | 505, 310 | 0.00 / 0.00 / 1.00 | away | 23.9, 0.99 |
| gade_surabhi_008 | dark_bin | 117 | 11 | 579, 354 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_008 | dark_bin | 118 | 9 | 505, 344 | 0.67 / 0.22 / 0.11 | on | - |
| gade_surabhi_008 | dark_bin | 165 | 6 | 636, 354 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_013 | blue_car_hood | 126 | 118 | 253, 214 | 0.00 / 0.00 / 1.00 | away | 0.3 L, 1.43 |
| gade_surabhi_013 | blue_car_hood | 105 | 67 | 210, 63 | 0.00 / 0.00 / 1.00 | away | 33.3, 0.54 |
| gade_surabhi_013 | blue_car_hood | 94 | 58 | 289, 93 | 0.00 / 0.00 / 1.00 | away | 29.5, 0.09 |
| gade_surabhi_013 | blue_car_hood | 101 | 40 | 199, 147 | 0.78 / 0.03 / 0.20 | on | 5.6 L, 0.38 |
| gade_surabhi_013 | blue_car_hood | 94 | 37 | 292, 18 | 0.43 / 0.00 / 0.57 | away | 1.0 L, 3.42 |
| gade_surabhi_013 | blue_car_hood | 103 | 37 | 212, 184 | 1.00 / 0.00 / 0.00 | on | 20.1, 0.58 |
| gade_surabhi_013 | blue_car_hood | 101 | 33 | 255, 12 | 0.00 / 0.00 / 1.00 | away | 35.4, 0.06 |
| gade_surabhi_013 | blue_car_hood | 109 | 29 | 213, 20 | 0.00 / 0.00 / 1.00 | away | - |
| gade_surabhi_013 | blue_car_hood | 104 | 26 | 204, 125 | 0.00 / 0.00 / 1.00 | away | 12.7 L, 0.66 |
| gade_surabhi_013 | blue_car_hood | 115 | 21 | 228, 216 | 0.29 / 0.00 / 0.71 | away | 69.7, 0.03 |
| gade_surabhi_013 | blue_car_hood | 135 | 19 | 286, 109 | 0.00 / 0.00 / 1.00 | away | 4.9 L, 1.19 |
| gade_surabhi_013 | blue_car_hood | 141 | 19 | 293, 32 | 0.05 / 0.00 / 0.95 | away | - |
| gade_surabhi_013 | blue_car_hood | 111 | 16 | 218, 12 | 0.00 / 0.00 / 1.00 | away | 8.2 L, 1.19 |
| gade_surabhi_013 | blue_car_hood | 128 | 14 | 265, 12 | 0.00 / 0.00 / 1.00 | away | 45.1, 0.15 |
| gade_surabhi_013 | blue_car_hood | 121 | 13 | 244, 215 | 0.00 / 0.00 / 1.00 | away | 24.0, 0.07 |
| gade_surabhi_013 | blue_car_hood | 114 | 10 | 224, 12 | 0.00 / 0.00 / 1.00 | away | 62.3, 0.10 |
| gade_surabhi_013 | white_car_door | 94 | 1064 | 340, 386 | 0.09 / 0.01 / 0.90 | away | 6.3 L, 0.42 |
| gade_surabhi_013 | white_car_door | 172 | 8 | 585, 454 | 1.00 / 0.00 / 0.00 | on | - |
| gade_surabhi_013 | white_car_rear_wheel | 94 | 204 | 473, 303 | 0.28 / 0.04 / 0.67 | away | 2.1 L, 2.24 |
| gade_surabhi_013 | white_car_rear_wheel | 154 | 180 | 643, 423 | 0.22 / 0.00 / 0.78 | away | 63.2, 0.03 |
| gade_surabhi_013 | white_car_rear_wheel | 150 | 83 | 547, 270 | 0.05 / 0.00 / 0.95 | away | 12.3 L, 0.29 |
| gade_surabhi_013 | white_car_rear_wheel | 172 | 35 | 580, 450 | 0.66 / 0.00 / 0.34 | on | 6.0 L, 0.29 |
| gade_surabhi_013 | white_car_rear_wheel | 180 | 33 | 622, 447 | 0.00 / 0.00 / 1.00 | away | 19.6, 0.23 |
| gade_surabhi_013 | white_car_rear_wheel | 154 | 17 | 610, 451 | 0.00 / 0.00 / 1.00 | away | 36.8, 0.10 |
