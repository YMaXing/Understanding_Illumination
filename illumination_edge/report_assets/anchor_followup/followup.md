# Material anchor, variant 1 follow-up (read-only; val; information only)

## 1. Stored convergence (tolerance 1e-3, cap 20,000)

| arm / scope | met tolerance | stopped at cap, not met | median gap | max gap | above G | stage 6 (40k where continued): median / max / above G |
|---|---|---|---|---|---|---|
| cfg3/val20 | 1 [('visaria_keval_036', 20000)] | 19 | 0.0180 | 0.1905 | 6 | 0.0180 / 0.1905 / 6 |
| cfg3/val_without_084 | 1 [('visaria_keval_036', 20000)] | 18 | 0.0215 | 0.1905 | 6 | 0.0215 / 0.1905 / 6 |
| d/val20 | 2 [('acharya_mrudula_079', 17000), ('visaria_keval_036', 19000)] | 18 | 0.0087 | 0.1890 | 3 | 0.0087 / 0.0517 / 1 |
| d/val_without_084 | 2 [('acharya_mrudula_079', 17000), ('visaria_keval_036', 19000)] | 17 | 0.0090 | 0.1890 | 3 | 0.0090 / 0.0517 / 1 |
| c/val20 | 2 [('acharya_mrudula_079', 18000), ('visaria_keval_036', 20000)] | 18 | 0.0102 | 0.1870 | 4 | 0.0089 / 0.0536 / 1 |
| c/val_without_084 | 2 [('acharya_mrudula_079', 18000), ('visaria_keval_036', 20000)] | 17 | 0.0120 | 0.1870 | 4 | 0.0093 / 0.0536 / 1 |

## 2. A4 objects, stored q 0.95: regions extending outside the object

| image | object | object px | regions | share in regions with >= 50 px outside (>= 1 px) | px-weighted anchor - object median |
|---|---|---|---|---|---|
| amir_adnan_037 | blue_car | 11084 | 13 | 0.62 (0.62) | +0.49 |
| amir_adnan_037 | silver_car | 2770 | 5 | 1.00 (1.00) | +0.14 |
| acharya_mrudula_079 | red_car | 4864 | 7 | 0.27 (0.49) | +0.61 |
| acharya_mrudula_079 | hydrant | 1992 | 8 | 0.31 (0.96) | +1.18 |
| baskar_akilan_004 | orange_object | 2699 | 9 | 0.82 (1.00) | +0.08 |
| gade_surabhi_008 | dark_grey_car | 21688 | 22 | 0.42 (0.49) | -0.08 |
| gade_surabhi_008 | dark_bin | 11318 | 8 | 0.72 (0.82) | +0.08 |
| gade_surabhi_013 | blue_car_hood | 14934 | 25 | 0.73 (0.79) | +0.18 |
| gade_surabhi_013 | white_car_door | 74376 | 2 | 1.00 (1.00) | +0.02 |
| gade_surabhi_013 | white_car_rear_wheel | 25517 | 13 | 0.86 (0.86) | +0.12 |

Per region (share of object >= 0.02): region, px in / out, share of object, anchor - object median, region median in object - object median

- amir_adnan_037 blue_car: region 169, 2491 / 1176, 0.22, anchor +0.21, region +0.14  (extends outside)
- amir_adnan_037 blue_car: region 170, 2305 / 1451, 0.21, anchor +0.69, region +0.36  (extends outside)
- amir_adnan_037 blue_car: region 175, 1512 / 0, 0.14, anchor -0.11, region -0.22
- amir_adnan_037 blue_car: region 172, 1230 / 2268, 0.11, anchor +0.60, region +0.27  (extends outside)
- amir_adnan_037 blue_car: region 183, 1201 / 0, 0.11, anchor +0.38, region -0.08
- amir_adnan_037 blue_car: region 176, 992 / 0, 0.09, anchor -0.03, region -0.23
- amir_adnan_037 blue_car: region 46, 356 / 23412, 0.03, anchor +0.85, region +0.84  (extends outside)
- amir_adnan_037 blue_car: region 179, 356 / 1953, 0.03, anchor +0.30, region -0.01  (extends outside)
- amir_adnan_037 blue_car: region 174, 306 / 0, 0.03, anchor -, region +0.72
- amir_adnan_037 blue_car: region 178, 239 / 0, 0.02, anchor -, region -0.78
- amir_adnan_037 silver_car: region 159, 1425 / 1578, 0.51, anchor +0.31, region +0.28  (extends outside)
- amir_adnan_037 silver_car: region 172, 1184 / 2314, 0.43, anchor +0.01, region -0.05  (extends outside)
- amir_adnan_037 silver_car: region 169, 153 / 3514, 0.06, anchor -0.38, region -0.47  (extends outside)
- acharya_mrudula_079 red_car: region 214, 1491 / 0, 0.31, anchor -0.00, region -0.11
- acharya_mrudula_079 red_car: region 184, 1265 / 444799, 0.26, anchor +0.61, region +0.54  (extends outside)
- acharya_mrudula_079 red_car: region 213, 1076 / 17, 0.22, anchor +0.59, region +0.08
- acharya_mrudula_079 red_car: region 210, 560 / 0, 0.12, anchor +1.65, region +1.37
- acharya_mrudula_079 red_car: region 208, 262 / 0, 0.05, anchor -, region -0.07
- acharya_mrudula_079 red_car: region 215, 183 / 0, 0.04, anchor -, region -1.26
- acharya_mrudula_079 hydrant: region 201, 1291 / 23, 0.65, anchor +0.01, region -0.13
- acharya_mrudula_079 hydrant: region 187, 275 / 16773, 0.14, anchor +1.47, region +1.12  (extends outside)
- acharya_mrudula_079 hydrant: region 143, 146 / 8727, 0.07, anchor +0.57, region +0.39  (extends outside)
- acharya_mrudula_079 hydrant: region 205, 89 / 1552, 0.04, anchor +1.44, region +1.31  (extends outside)
- acharya_mrudula_079 hydrant: region 204, 74 / 0, 0.04, anchor -, region +1.19
- acharya_mrudula_079 hydrant: region 207, 61 / 2604, 0.03, anchor +1.37, region +1.34  (extends outside)
- acharya_mrudula_079 hydrant: region 200, 47 / 661, 0.02, anchor +0.62, region +0.58  (extends outside)
- baskar_akilan_004 orange_object: region 17, 561 / 87, 0.21, anchor +0.06, region -0.03  (extends outside)
- baskar_akilan_004 orange_object: region 15, 557 / 56, 0.21, anchor +0.13, region +0.06  (extends outside)
- baskar_akilan_004 orange_object: region 12, 493 / 6, 0.18, anchor +0.27, region +0.12
- baskar_akilan_004 orange_object: region 8, 404 / 3362, 0.15, anchor +0.36, region +0.10  (extends outside)
- baskar_akilan_004 orange_object: region 9, 251 / 824, 0.09, anchor -0.39, region -0.49  (extends outside)
- baskar_akilan_004 orange_object: region 16, 216 / 81, 0.08, anchor -, region -0.29  (extends outside)
- baskar_akilan_004 orange_object: region 11, 102 / 75, 0.04, anchor -, region -0.13  (extends outside)
- baskar_akilan_004 orange_object: region 7, 74 / 1497, 0.03, anchor +0.08, region -0.34  (extends outside)
- gade_surabhi_008 dark_grey_car: region 156, 3256 / 1524, 0.15, anchor -0.04, region -0.10  (extends outside)
- gade_surabhi_008 dark_grey_car: region 127, 2880 / 0, 0.13, anchor +0.58, region +0.51
- gade_surabhi_008 dark_grey_car: region 139, 2832 / 3345, 0.13, anchor +0.53, region +0.47  (extends outside)
- gade_surabhi_008 dark_grey_car: region 117, 2704 / 63591, 0.12, anchor -0.69, region -0.77  (extends outside)
- gade_surabhi_008 dark_grey_car: region 141, 2003 / 0, 0.09, anchor +1.20, region +1.16
- gade_surabhi_008 dark_grey_car: region 153, 1380 / 0, 0.06, anchor +0.39, region +0.29
- gade_surabhi_008 dark_grey_car: region 133, 1061 / 0, 0.05, anchor -1.04, region -1.09
- gade_surabhi_008 dark_grey_car: region 149, 767 / 0, 0.04, anchor +0.43, region +0.36
- gade_surabhi_008 dark_grey_car: region 134, 762 / 20, 0.04, anchor +0.00, region -0.03
- gade_surabhi_008 dark_grey_car: region 138, 713 / 20, 0.03, anchor -0.47, region -0.51
- gade_surabhi_008 dark_grey_car: region 124, 604 / 0, 0.03, anchor -0.95, region -1.13
- gade_surabhi_008 dark_grey_car: region 152, 603 / 0, 0.03, anchor +0.37, region +0.30
- gade_surabhi_008 dark_grey_car: region 130, 456 / 0, 0.02, anchor +1.13, region +1.00
- gade_surabhi_008 dark_bin: region 117, 8040 / 58255, 0.71, anchor +0.08, region +0.00  (extends outside)
- gade_surabhi_008 dark_bin: region 122, 2061 / 0, 0.18, anchor +0.08, region +0.01
- gade_surabhi_008 dark_bin: region 142, 1028 / 1, 0.09, anchor +0.04, region -0.04
- gade_surabhi_013 blue_car_hood: region 101, 6277 / 1146, 0.42, anchor +0.10, region +0.04  (extends outside)
- gade_surabhi_013 blue_car_hood: region 94, 1402 / 255351, 0.09, anchor +0.41, region +0.18  (extends outside)
- gade_surabhi_013 blue_car_hood: region 122, 1000 / 0, 0.07, anchor -0.01, region -0.06
- gade_surabhi_013 blue_car_hood: region 115, 917 / 168, 0.06, anchor -0.42, region -0.45  (extends outside)
- gade_surabhi_013 blue_car_hood: region 128, 858 / 51, 0.06, anchor +0.69, region +0.51  (extends outside)
- gade_surabhi_013 blue_car_hood: region 131, 706 / 0, 0.05, anchor +0.17, region -0.01
- gade_surabhi_013 blue_car_hood: region 126, 666 / 802, 0.04, anchor +0.31, region +0.20  (extends outside)
- gade_surabhi_013 blue_car_hood: region 130, 495 / 1, 0.03, anchor -0.03, region -0.27
- gade_surabhi_013 blue_car_hood: region 112, 452 / 38, 0.03, anchor +0.37, region -0.15
- gade_surabhi_013 blue_car_hood: region 127, 371 / 0, 0.02, anchor -, region -0.19
- gade_surabhi_013 white_car_door: region 94, 74370 / 182383, 1.00, anchor +0.02, region +0.00  (extends outside)
- gade_surabhi_013 white_car_rear_wheel: region 154, 12569 / 181049, 0.49, anchor +0.10, region -0.00  (extends outside)
- gade_surabhi_013 white_car_rear_wheel: region 94, 6383 / 250370, 0.25, anchor +0.16, region +0.02  (extends outside)
- gade_surabhi_013 white_car_rear_wheel: region 150, 2522 / 657, 0.10, anchor +0.07, region -0.08  (extends outside)
- gade_surabhi_013 white_car_rear_wheel: region 171, 1145 / 0, 0.04, anchor +0.84, region +0.65
- gade_surabhi_013 white_car_rear_wheel: region 151, 687 / 0, 0.03, anchor +0.10, region -0.05

## 3. Material pairs lost at q 0.50 (passed stored, failed q 0.50)

| image | lost | same region (centre) | same region (patch majority) | lightness-like | other class |
|---|---|---|---|---|---|
| gade_surabhi_008 | 9 | 5 | 5 | 6 | 3 |
| visaria_keval_069 | 14 | 2 | 2 | 7 | 7 |
| baskar_akilan_005 | 9 | 5 | 5 | 0 | 9 |
| amir_adnan_023 | 5 | 0 | 0 | 2 | 3 |

- gade_surabhi_008 t=1795307697194: regions 170 / 171 (majority 170 / 171), folded 17.11099999999999, chromatic, E 0.176 -> 0.519
- gade_surabhi_008 t=1795307721882: regions 117 / 117 (majority 117 / 117), folded 13.931999999999988, lightness, E 0.029 -> 0.489
- gade_surabhi_008 t=1795307741260: regions 126 / 128 (majority 126 / 128), folded 4.922, lightness, E 0.296 -> 0.594
- gade_surabhi_008 t=1795307773493: regions 113 / 90 (majority 113 / 90), folded 16.430000000000007, chromatic, E 0.164 -> 0.344
- gade_surabhi_008 t=1795307777427: regions 78 / 11 (majority 78 / 11), folded 45.377999999999986, chromatic, E 0.004 -> 0.371
- gade_surabhi_008 t=1795459222660: regions 117 / 117 (majority 117 / 117), folded 1.184, lightness, E 0.145 -> 1.086
- gade_surabhi_008 t=1795459229521: regions 117 / 117 (majority 117 / 117), folded 0.915, lightness, E 0.119 -> 0.844
- gade_surabhi_008 t=1795459233617: regions 117 / 117 (majority 117 / 117), folded 2.502, lightness, E 0.079 -> 0.834
- gade_surabhi_008 t=1795459249985: regions 117 / 117 (majority 117 / 117), folded 0.376, lightness, E 0.243 -> 0.687
- visaria_keval_069 t=1794797871649: regions 126 / 147 (majority 126 / 147), folded 18.374, chromatic, E 0.170 -> 0.304
- visaria_keval_069 t=1794798093004: regions 163 / 249 (majority 163 / 249), folded 7.94, lightness, E 0.240 -> 0.417
- visaria_keval_069 t=1794798105197: regions 309 / 318 (majority 309 / 318), folded 4.385, lightness, E 0.074 -> 0.258
- visaria_keval_069 t=1794798137126: regions 263 / 270 (majority 263 / 270), folded 7.505, lightness, E 0.264 -> 0.700
- visaria_keval_069 t=1794798152280: regions 216 / 222 (majority 216 / 222), folded 26.404, chromatic, E 0.288 -> 0.415
- visaria_keval_069 t=1794798160260: regions 163 / 163 (majority 163 / 163), folded 12.854, lightness, E 0.231 -> 0.447
- visaria_keval_069 t=1794798166391: regions 163 / 163 (majority 163 / 163), folded 1.251, lightness, E 0.222 -> 0.562
- visaria_keval_069 t=1794798181456: regions 185 / 182 (majority 185 / 182), folded 17.695, chromatic, E 0.210 -> 0.360
- visaria_keval_069 t=1794798182852: regions 157 / 163 (majority 157 / 163), folded 12.765, lightness, E 0.285 -> 0.566
- visaria_keval_069 t=1794798193914: regions 157 / 163 (majority 157 / 163), folded 16.036, chromatic, E 0.221 -> 0.520
- visaria_keval_069 t=1794798197781: regions 157 / 163 (majority 157 / 163), folded 16.716, chromatic, E 0.293 -> 0.374
- visaria_keval_069 t=1794798216476: regions 157 / 166 (majority 157 / 166), folded 13.621, lightness, E 0.260 -> 0.459
- visaria_keval_069 t=1794798217956: regions 157 / 166 (majority 157 / 166), folded 15.769, chromatic, E 0.259 -> 0.317
- visaria_keval_069 t=1794798255804: regions 181 / 186 (majority 181 / 186), folded 22.061, chromatic, E 0.103 -> 0.508
- baskar_akilan_005 t=1794551559040: regions 1 / 1 (majority 1 / 1), folded 31.792, chromatic, E 0.003 -> 0.345
- baskar_akilan_005 t=1794551560862: regions 1 / 1 (majority 1 / 1), folded 34.506, chromatic, E 0.006 -> 0.355
- baskar_akilan_005 t=1794551567122: regions 1 / 2 (majority 1 / 2), folded 29.38499999999999, chromatic, E 0.012 -> 0.357
- baskar_akilan_005 t=1794551568850: regions 1 / 2 (majority 1 / 2), folded 29.807999999999993, chromatic, E 0.008 -> 0.318
- baskar_akilan_005 t=1794551584237: regions 1 / 1 (majority 1 / 1), folded 33.447, chromatic, E 0.011 -> 0.339
- baskar_akilan_005 t=1794551586294: regions 8 / 8 (majority 8 / 8), folded 33.439, chromatic, E 0.007 -> 0.358
- baskar_akilan_005 t=1794551590021: regions 2 / 1 (majority 2 / 1), folded 29.878, chromatic, E 0.006 -> 0.342
- baskar_akilan_005 t=1794551592123: regions 2 / 11 (majority 2 / 11), folded 29.510999999999996, chromatic, E 0.006 -> 0.804
- baskar_akilan_005 t=1794551643320: regions 1 / 1 (majority 1 / 1), folded 29.806999999999988, chromatic, E 0.037 -> 0.365
- amir_adnan_023 t=1794284186507: regions 1 / 63 (majority 1 / 63), folded 10.878, lightness, E 0.256 -> 0.476
- amir_adnan_023 t=1794284253304: regions 1 / 94 (majority 1 / 94), folded 3.108, lightness, E 0.234 -> 1.510
- amir_adnan_023 t=1794284290085: regions 168 / 212 (majority 168 / 212), folded 45.498999999999995, chromatic, E 0.187 -> 0.344
- amir_adnan_023 t=1794284291309: regions 168 / 1 (majority 168 / 1), folded 26.06899999999999, chromatic, E 0.253 -> 0.349
- amir_adnan_023 t=1794284337580: regions 111 / 76 (majority 111 / 76), folded 24.54400000000001, chromatic, E 0.276 -> 0.453
