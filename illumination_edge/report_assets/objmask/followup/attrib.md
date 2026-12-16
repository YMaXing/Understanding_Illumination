# Step 1: what sets w < 1 within 10 px of the SAM 3 outlines (stored configuration 3 = split alone's w; val; information only)

Floor = w at 0.05 (within 2 px of a relaxed illumination node); ramp = 2-5 px. On outline = the setting node lies within 2 px of the outline; parallel = a separate edge farther away. Geometric channels: 0 px (T_g = 1 in configuration 3).

- gade_surabhi_008/dark_grey_car: reconstruction max |T_i - stored| 0.0, a binary True, w_geom_term == 1 True, w == T_i True
- gade_surabhi_008/dark_bin: reconstruction max |T_i - stored| 0.0, a binary True, w_geom_term == 1 True, w == T_i True
- amir_adnan_037/silver_car: reconstruction max |T_i - stored| 0.0, a binary True, w_geom_term == 1 True, w == T_i True
- amir_adnan_037/blue_car: reconstruction max |T_i - stored| 0.0, a binary True, w_geom_term == 1 True, w == T_i True

| instance | side | px with w < 1 | floor, on outline | floor, parallel | ramp, on outline | ramp, parallel | geometric |
|---|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | lit | 3042 | 687 (0.23) | 938 (0.31) | 679 (0.22) | 738 (0.24) | 0 |
| gade_surabhi_008/dark_grey_car | shadow | 6452 | 868 (0.13) | 2078 (0.32) | 1161 (0.18) | 2345 (0.36) | 0 |
| gade_surabhi_008/dark_bin | lit | 5073 | 1363 (0.27) | 991 (0.20) | 1432 (0.28) | 1287 (0.25) | 0 |
| gade_surabhi_008/dark_bin | shadow | 2062 | 235 (0.11) | 618 (0.30) | 378 (0.18) | 831 (0.40) | 0 |
| amir_adnan_037/silver_car | lit | 1249 | 234 (0.19) | 441 (0.35) | 224 (0.18) | 350 (0.28) | 0 |
| amir_adnan_037/silver_car | shadow | 2776 | 503 (0.18) | 1110 (0.40) | 348 (0.13) | 815 (0.29) | 0 |
| amir_adnan_037/blue_car | lit | 3599 | 635 (0.18) | 1256 (0.35) | 551 (0.15) | 1157 (0.32) | 0 |
| amir_adnan_037/blue_car | shadow | 3187 | 272 (0.09) | 1366 (0.43) | 295 (0.09) | 1254 (0.39) | 0 |

Contours that set these pixels (relaxed nodes; share within 2 px of the outline; pixels set), largest first:

- gade_surabhi_008/dark_grey_car: #1880 229 nodes, 0.49 on, 1482 px; #2075 76 nodes, 1.00 on, 812 px; #1670 74 nodes, 0.00 on, 552 px; #1739 37 nodes, 0.95 on, 396 px; #2033 52 nodes, 0.62 on, 333 px; #1743 41 nodes, 0.00 on, 325 px; #2028 60 nodes, 0.02 on, 312 px; #1937 50 nodes, 0.24 on, 281 px
- gade_surabhi_008/dark_bin: #1632 236 nodes, 0.39 on, 1450 px; #2143 82 nodes, 1.00 on, 845 px; #1644 39 nodes, 1.00 on, 463 px; #1613 37 nodes, 0.84 on, 400 px; #1937 50 nodes, 0.14 on, 263 px; #2253 148 nodes, 0.00 on, 255 px; #1706 53 nodes, 0.00 on, 213 px; #2028 60 nodes, 0.08 on, 163 px
- amir_adnan_037/silver_car: #1255 24 nodes, 0.88 on, 296 px; #1177 23 nodes, 0.00 on, 204 px; #1476 59 nodes, 0.17 on, 202 px; #1279 28 nodes, 1.00 on, 197 px; #1359 52 nodes, 0.33 on, 179 px; #1268 46 nodes, 0.13 on, 178 px; #1567 13 nodes, 0.15 on, 159 px; #1470 16 nodes, 0.06 on, 127 px
- amir_adnan_037/blue_car: #1563 55 nodes, 0.40 on, 583 px; #1512 95 nodes, 0.32 on, 464 px; #1293 50 nodes, 0.52 on, 338 px; #1620 22 nodes, 0.00 on, 238 px; #1246 23 nodes, 0.04 on, 222 px; #1184 47 nodes, 0.02 on, 218 px; #1476 59 nodes, 0.19 on, 203 px; #1450 27 nodes, 0.22 on, 160 px
