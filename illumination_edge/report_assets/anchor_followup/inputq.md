# Shared-region offsets in the input beside the stored log R anchors (configuration 3, q 0.95; val; information only)

Shared region: >= 50 valid pixels outside the object polygon. Input offset: q 0.95 of mean-channel log I over the
region's anchor pixels minus the object's median log I. Stored offset: anchor minus the object's median log R.

| image | object | share in shared regions | px-weighted input offset | px-weighted stored anchor offset |
|---|---|---|---|---|
| amir_adnan_037 | blue_car | 0.62 | +1.61 | +0.49 |
| amir_adnan_037 | silver_car | 1.00 | +1.58 | +0.14 |
| acharya_mrudula_079 | red_car | 0.27 | +0.70 | +0.61 |
| acharya_mrudula_079 | hydrant | 0.31 | +2.37 | +1.18 |
| baskar_akilan_004 | orange_object | 0.82 | +0.29 | +0.08 |
| gade_surabhi_008 | dark_grey_car | 0.42 | +2.12 | -0.08 |
| gade_surabhi_008 | dark_bin | 0.72 | +3.45 | +0.08 |
| gade_surabhi_013 | blue_car_hood | 0.73 | +1.02 | +0.18 |
| gade_surabhi_013 | white_car_door | 1.00 | +0.15 | +0.02 |
| gade_surabhi_013 | white_car_rear_wheel | 0.86 | +3.53 | +0.12 |

| image | object | region | px in / out | share of object | input q0.95 - obj median log I | anchor - obj median log R | log R q0.95 - obj median log R |
|---|---|---|---|---|---|---|---|
| amir_adnan_037 | blue_car | 169 | 2491 / 1176 | 0.22 | +1.24 | +0.21 | +0.21 |
| amir_adnan_037 | blue_car | 170 | 2305 / 1451 | 0.21 | +2.28 | +0.69 | +0.68 |
| amir_adnan_037 | blue_car | 172 | 1230 / 2268 | 0.11 | +0.70 | +0.60 | +0.60 |
| amir_adnan_037 | blue_car | 46 | 356 / 23412 | 0.03 | +2.53 | +0.85 | +0.85 |
| amir_adnan_037 | blue_car | 179 | 356 / 1953 | 0.03 | +2.04 | +0.30 | +0.30 |
| amir_adnan_037 | blue_car | 143 | 71 / 129286 | 0.01 | +1.74 | +0.80 | +0.80 |
| amir_adnan_037 | blue_car | 159 | 20 / 2983 | 0.00 | +2.93 | +0.90 | +0.90 |
| amir_adnan_037 | blue_car | 182 | 5 / 258 | 0.00 | - | - | - |
| amir_adnan_037 | silver_car | 159 | 1425 / 1578 | 0.51 | +2.63 | +0.31 | +0.30 |
| amir_adnan_037 | silver_car | 172 | 1184 / 2314 | 0.43 | +0.40 | +0.01 | +0.00 |
| amir_adnan_037 | silver_car | 169 | 153 / 3514 | 0.06 | +0.95 | -0.38 | -0.38 |
| amir_adnan_037 | silver_car | 46 | 5 / 23763 | 0.00 | +2.24 | +0.26 | +0.26 |
| amir_adnan_037 | silver_car | 177 | 3 / 72 | 0.00 | - | - | - |
| acharya_mrudula_079 | red_car | 184 | 1265 / 444799 | 0.26 | +0.70 | +0.61 | +0.61 |
| acharya_mrudula_079 | red_car | 195 | 27 / 156 | 0.01 | - | - | - |
| acharya_mrudula_079 | hydrant | 187 | 275 / 16773 | 0.14 | +3.15 | +1.47 | +1.47 |
| acharya_mrudula_079 | hydrant | 143 | 146 / 8727 | 0.07 | +2.49 | +0.57 | +0.56 |
| acharya_mrudula_079 | hydrant | 205 | 89 / 1552 | 0.04 | +1.52 | +1.44 | +1.43 |
| acharya_mrudula_079 | hydrant | 207 | 61 / 2604 | 0.03 | +1.39 | +1.37 | +1.36 |
| acharya_mrudula_079 | hydrant | 200 | 47 / 661 | 0.02 | +0.54 | +0.62 | +0.62 |
| acharya_mrudula_079 | hydrant | 209 | 9 / 1191 | 0.00 | +1.42 | +1.28 | +1.28 |
| baskar_akilan_004 | orange_object | 17 | 561 / 87 | 0.21 | +0.06 | +0.06 | +0.05 |
| baskar_akilan_004 | orange_object | 15 | 557 / 56 | 0.21 | +0.11 | +0.13 | +0.10 |
| baskar_akilan_004 | orange_object | 8 | 404 / 3362 | 0.15 | +0.58 | +0.36 | +0.35 |
| baskar_akilan_004 | orange_object | 9 | 251 / 824 | 0.09 | +0.19 | -0.39 | -0.40 |
| baskar_akilan_004 | orange_object | 16 | 216 / 81 | 0.08 | - | - | - |
| baskar_akilan_004 | orange_object | 11 | 102 / 75 | 0.04 | - | - | - |
| baskar_akilan_004 | orange_object | 7 | 74 / 1497 | 0.03 | +0.27 | +0.08 | +0.08 |
| baskar_akilan_004 | orange_object | 18 | 41 / 2935 | 0.02 | +3.83 | -0.26 | -0.27 |
| gade_surabhi_008 | dark_grey_car | 156 | 3256 / 1524 | 0.15 | +1.68 | -0.04 | -0.04 |
| gade_surabhi_008 | dark_grey_car | 139 | 2832 / 3345 | 0.13 | +2.07 | +0.53 | +0.52 |
| gade_surabhi_008 | dark_grey_car | 117 | 2704 / 63591 | 0.12 | +2.71 | -0.69 | -0.69 |
| gade_surabhi_008 | dark_grey_car | 113 | 176 / 9905 | 0.01 | +2.37 | -0.52 | -0.53 |
| gade_surabhi_008 | dark_grey_car | 123 | 158 / 2557 | 0.01 | +1.74 | -1.12 | -1.12 |
| gade_surabhi_008 | dark_grey_car | 142 | 1 / 1028 | 0.00 | -0.71 | -0.73 | -0.75 |
| gade_surabhi_008 | dark_bin | 117 | 8040 / 58255 | 0.71 | +3.46 | +0.08 | +0.08 |
| gade_surabhi_008 | dark_bin | 147 | 41 / 1154 | 0.00 | +3.64 | +0.55 | +0.55 |
| gade_surabhi_008 | dark_bin | 138 | 20 / 713 | 0.00 | +2.01 | +0.30 | +0.30 |
| gade_surabhi_008 | dark_bin | 118 | 4 / 1057 | 0.00 | +2.65 | +0.06 | +0.05 |
| gade_surabhi_008 | dark_bin | 165 | 1 / 540 | 0.00 | +2.30 | +0.14 | +0.14 |
| gade_surabhi_013 | blue_car_hood | 101 | 6277 / 1146 | 0.42 | +0.91 | +0.10 | +0.10 |
| gade_surabhi_013 | blue_car_hood | 94 | 1402 / 255351 | 0.09 | +1.57 | +0.41 | +0.41 |
| gade_surabhi_013 | blue_car_hood | 115 | 917 / 168 | 0.06 | +0.90 | -0.42 | -0.42 |
| gade_surabhi_013 | blue_car_hood | 128 | 858 / 51 | 0.06 | -0.14 | +0.69 | +0.68 |
| gade_surabhi_013 | blue_car_hood | 126 | 666 / 802 | 0.04 | +2.27 | +0.31 | +0.31 |
| gade_surabhi_013 | blue_car_hood | 105 | 258 / 1102 | 0.02 | +1.60 | +0.89 | +0.88 |
| gade_surabhi_013 | blue_car_hood | 121 | 205 / 92 | 0.01 | - | - | - |
| gade_surabhi_013 | blue_car_hood | 135 | 150 / 79 | 0.01 | - | - | - |
| gade_surabhi_013 | blue_car_hood | 104 | 56 / 1263 | 0.00 | +1.11 | +0.49 | +0.49 |
| gade_surabhi_013 | blue_car_hood | 103 | 38 / 3239 | 0.00 | +1.56 | +0.52 | +0.52 |
| gade_surabhi_013 | blue_car_hood | 111 | 24 / 221 | 0.00 | - | - | - |
| gade_surabhi_013 | blue_car_hood | 114 | 23 / 80 | 0.00 | - | - | - |
| gade_surabhi_013 | blue_car_hood | 109 | 19 / 935 | 0.00 | +0.87 | +0.17 | +0.17 |
| gade_surabhi_013 | blue_car_hood | 141 | 9 / 1964 | 0.00 | +1.27 | +0.30 | +0.30 |
| gade_surabhi_013 | white_car_door | 94 | 74370 / 182383 | 1.00 | +0.15 | +0.02 | +0.01 |
| gade_surabhi_013 | white_car_door | 172 | 6 / 240 | 0.00 | - | - | - |
| gade_surabhi_013 | white_car_rear_wheel | 154 | 12569 / 181049 | 0.49 | +4.12 | +0.10 | +0.10 |
| gade_surabhi_013 | white_car_rear_wheel | 94 | 6383 / 250370 | 0.25 | +3.26 | +0.16 | +0.16 |
| gade_surabhi_013 | white_car_rear_wheel | 150 | 2522 / 657 | 0.10 | +1.77 | +0.07 | +0.06 |
| gade_surabhi_013 | white_car_rear_wheel | 180 | 291 / 391 | 0.01 | -0.38 | +0.14 | +0.12 |
| gade_surabhi_013 | white_car_rear_wheel | 172 | 186 / 60 | 0.01 | - | - | - |

log I check (|log R + log L - log of the linear image| > 1e-3 over valid pixels): acharya_mrudula_079 0 px (0.0e+00), amir_adnan_037 12 px (2.1e-05), baskar_akilan_004 0 px (0.0e+00), gade_surabhi_008 0 px (0.0e+00), gade_surabhi_013 0 px (0.0e+00)
