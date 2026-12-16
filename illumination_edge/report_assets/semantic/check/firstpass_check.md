# Semantic class boundaries: step 3 annotation check (val 19; before any solve; information only)

Go rule (fixed before the check): shadow pairs separated <= 5 % AND lightness-like m pairs the material detector misses (configuration 3 relaxation >= 0.5) separated >= 20 %. Brackets: image bootstrap 95 %.

| variant | t | shadow separated | m all | m lightness-like | m lightness-like missed | m missed (all classes) | d_R separated | runs > 20 px along illum. edges | GO |
|---|---|---|---|---|---|---|---|---|---|
| cls | 0.3 | 4.7% (22/466) [0.9, 10.2] | 45.0% (199/442) [33.0, 55.8] | 52.4% (140/267) [41.2, 64.0] | 50.0% (107/214) [36.9, 64.0] | 49.3% (146/296) [39.8, 59.9] | 10.5% (22/209) [4.6, 17.6] | 1242 | GO |
| cls | 0.5 | 4.7% (22/466) [0.9, 10.2] | 40.3% (178/442) [29.0, 52.2] | 45.7% (122/267) [34.0, 59.6] | 46.3% (99/214) [33.7, 61.7] | 46.3% (137/296) [36.6, 58.4] | 9.1% (19/209) [3.5, 15.4] | 1014 | GO |
| piece_d0.1 | 0.3 | 17.0% (79/466) [5.0, 32.8] | 57.2% (253/442) [43.4, 70.5] | 63.3% (169/267) [50.8, 75.7] | 61.7% (132/214) [47.8, 76.0] | 61.8% (183/296) [51.8, 72.7] | 35.4% (74/209) [24.4, 48.2] | 1875 | no |
| piece_d0.1 | 0.5 | 13.7% (64/466) [3.2, 29.4] | 49.5% (219/442) [37.1, 62.0] | 56.2% (150/267) [43.3, 70.0] | 56.1% (120/214) [42.7, 70.5] | 55.7% (165/296) [45.7, 67.4] | 28.2% (59/209) [17.0, 40.3] | 1400 | no |
| piece_d0.2 | 0.3 | 16.7% (78/466) [4.8, 32.7] | 56.1% (248/442) [42.9, 69.1] | 63.3% (169/267) [50.8, 75.7] | 61.7% (132/214) [47.8, 76.0] | 61.1% (181/296) [51.4, 72.0] | 35.4% (74/209) [24.4, 48.2] | 1843 | no |
| piece_d0.2 | 0.5 | 13.7% (64/466) [3.2, 29.4] | 48.6% (215/442) [36.2, 61.2] | 56.2% (150/267) [43.3, 70.0] | 56.1% (120/214) [42.7, 70.5] | 54.4% (161/296) [44.1, 66.7] | 28.2% (59/209) [17.0, 40.3] | 1395 | no |

## Per image: shadow separated / eligible; lightness-like missed m separated / n; runs along illumination edges

| image | cls t0.3 | cls t0.5 | piece_d0.1 t0.3 | piece_d0.1 t0.5 | piece_d0.2 t0.3 | piece_d0.2 t0.5 |
|---|---|---|---|---|---|---|
| acharya_mrudula_039 | 0/33; 20/29; 76 | 0/33; 20/29; 38 | 0/33; 20/29; 76 | 0/33; 20/29; 38 | 0/33; 20/29; 76 | 0/33; 20/29; 38 |
| acharya_mrudula_079 | 3/49; 13/22; 128 | 3/49; 8/22; 94 | 3/49; 13/22; 131 | 3/49; 8/22; 94 | 3/49; 13/22; 131 | 3/49; 8/22; 94 |
| acharya_mrudula_094 | 11/24; 5/5; 27 | 11/24; 5/5; 27 | 11/24; 5/5; 31 | 11/24; 5/5; 30 | 11/24; 5/5; 31 | 11/24; 5/5; 30 |
| adke_neel_026 | 0/35; 0/0; 5 | 0/35; 0/0; 5 | 35/35; 0/0; 25 | 35/35; 0/0; 25 | 35/35; 0/0; 25 | 35/35; 0/0; 25 |
| adke_neel_074 | 0/9; 3/3; 13 | 0/9; 3/3; 13 | 1/9; 3/3; 139 | 0/9; 3/3; 122 | 0/9; 3/3; 126 | 0/9; 3/3; 118 |
| adke_neel_083 | 0/20; 0/8; 10 | 0/20; 0/8; 10 | 0/20; 8/8; 101 | 0/20; 8/8; 93 | 0/20; 8/8; 101 | 0/20; 8/8; 93 |
| amir_adnan_023 | 0/34; 4/13; 94 | 0/34; 4/13; 87 | 0/34; 4/13; 136 | 0/34; 4/13; 87 | 0/34; 4/13; 127 | 0/34; 4/13; 87 |
| amir_adnan_037 | 2/22; 4/7; 118 | 2/22; 5/7; 94 | 2/22; 4/7; 135 | 2/22; 5/7; 94 | 2/22; 4/7; 134 | 2/22; 5/7; 94 |
| baskar_akilan_004 | 0/8; 8/10; 39 | 0/8; 8/10; 36 | 3/8; 8/10; 129 | 1/8; 8/10; 103 | 3/8; 8/10; 131 | 1/8; 8/10; 104 |
| baskar_akilan_005 | 0/28; 0/4; 4 | 0/28; 0/4; 0 | 0/28; 0/4; 4 | 0/28; 0/4; 0 | 0/28; 0/4; 4 | 0/28; 0/4; 0 |
| baskar_akilan_056 | 0/0; 6/7; 59 | 0/0; 5/7; 19 | 0/0; 6/7; 59 | 0/0; 5/7; 19 | 0/0; 6/7; 59 | 0/0; 5/7; 19 |
| baskar_akilan_072 | 0/22; 3/6; 39 | 0/22; 2/6; 29 | 0/22; 6/6; 79 | 0/22; 3/6; 31 | 0/22; 6/6; 79 | 0/22; 3/6; 31 |
| gade_surabhi_008 | 0/29; 12/15; 158 | 0/29; 11/15; 144 | 0/29; 12/15; 164 | 0/29; 11/15; 151 | 0/29; 12/15; 164 | 0/29; 11/15; 151 |
| gade_surabhi_013 | 0/14; 4/6; 118 | 0/14; 4/6; 111 | 0/14; 4/6; 118 | 0/14; 4/6; 111 | 0/14; 4/6; 118 | 0/14; 4/6; 111 |
| gade_surabhi_046 | 0/15; 0/7; 68 | 0/15; 0/7; 68 | 0/15; 0/7; 69 | 0/15; 0/7; 68 | 0/15; 0/7; 69 | 0/15; 0/7; 68 |
| visaria_keval_017 | 5/44; 9/13; 81 | 5/44; 7/13; 60 | 6/44; 10/13; 190 | 6/44; 7/13; 105 | 6/44; 10/13; 178 | 6/44; 7/13; 102 |
| visaria_keval_036 | 1/35; 3/17; 42 | 1/35; 2/17; 32 | 16/35; 12/17; 60 | 4/35; 12/17; 47 | 16/35; 12/17; 60 | 4/35; 12/17; 47 |
| visaria_keval_069 | 0/39; 6/30; 140 | 0/39; 6/30; 130 | 0/39; 6/30; 140 | 0/39; 6/30; 130 | 0/39; 6/30; 140 | 0/39; 6/30; 130 |
| visaria_keval_074 | 0/6; 7/12; 23 | 0/6; 9/12; 17 | 2/6; 11/12; 89 | 2/6; 11/12; 52 | 2/6; 11/12; 90 | 2/6; 11/12; 53 |

## Piece variants: instances and joins

| cell | piece instances | piece components | touching same-class pairs | of which differ > d | chained joins over d |
|---|---|---|---|---|---|
| piece_d0.1_t0.3 | 1142 | 836 | 1188 | 825 | 34 |
| piece_d0.1_t0.5 | 646 | 544 | 407 | 297 | 0 |
| piece_d0.2_t0.3 | 1142 | 674 | 1188 | 584 | 75 |
| piece_d0.2_t0.5 | 646 | 470 | 407 | 216 | 14 |

## adke_neel_083 named check (B2 tile sets; configuration 3 group ids)

| cell | light majority labels | dark majority labels | light separated from dark | 56 vs 71 split | distinct dark labels |
|---|---|---|---|---|---|
| cls_t0.3 | sidewalk | sidewalk | False | False | 1 of 11 |
| cls_t0.5 | sidewalk | sidewalk | False | False | 1 of 11 |
| piece_d0.1_t0.3 | piece#22, piece#3 | piece#0, piece#13, piece#17, piece#18, piece#34, piece#39, piece#4, piece#42, piece#6, piece#7, sidewalk | True | True | 11 of 11 |
| piece_d0.1_t0.5 | piece#22, piece#3 | piece#0, piece#13, piece#17, piece#18, piece#34, piece#39, piece#4, piece#42, piece#6, piece#7, sidewalk | True | True | 11 of 11 |
| piece_d0.2_t0.3 | piece#22, piece#3 | piece#0, piece#13, piece#17, piece#18, piece#34, piece#39, piece#4, piece#42, piece#6, piece#7, sidewalk | True | True | 11 of 11 |
| piece_d0.2_t0.5 | piece#22, piece#3 | piece#0, piece#13, piece#17, piece#18, piece#34, piece#39, piece#4, piece#42, piece#6, piece#7, sidewalk | True | True | 11 of 11 |

Per tile region majority label (share):

- cls_t0.3: 56 sidewalk (0.99); 71 sidewalk (1.00); 19 sidewalk (1.00); 33 sidewalk (1.00); 49 sidewalk (1.00); 72 sidewalk (1.00); 90 sidewalk (0.99); 92 sidewalk (1.00); 119 sidewalk (0.97); 126 sidewalk (1.00); 129 sidewalk (0.99); 138 sidewalk (0.99); 152 sidewalk (0.96)
- cls_t0.5: 56 sidewalk (0.99); 71 sidewalk (1.00); 19 sidewalk (1.00); 33 sidewalk (1.00); 49 sidewalk (1.00); 72 sidewalk (1.00); 90 sidewalk (0.99); 92 sidewalk (1.00); 119 sidewalk (0.97); 126 sidewalk (1.00); 129 sidewalk (0.99); 138 sidewalk (0.99); 152 sidewalk (0.96)
- piece_d0.1_t0.3: 56 piece#22 (0.93); 71 piece#3 (0.99); 19 piece#18 (0.90); 33 piece#7 (0.97); 49 piece#4 (0.99); 72 piece#6 (0.96); 90 piece#39 (0.92); 92 piece#0 (0.98); 119 piece#17 (0.97); 126 piece#13 (0.97); 129 piece#34 (0.98); 138 sidewalk (0.91); 152 piece#42 (0.95)
- piece_d0.1_t0.5: 56 piece#22 (0.93); 71 piece#3 (0.99); 19 piece#18 (0.90); 33 piece#7 (0.97); 49 piece#4 (0.99); 72 piece#6 (0.96); 90 piece#39 (0.92); 92 piece#0 (0.98); 119 piece#17 (0.97); 126 piece#13 (0.97); 129 piece#34 (0.98); 138 sidewalk (0.91); 152 piece#42 (0.95)
- piece_d0.2_t0.3: 56 piece#22 (0.93); 71 piece#3 (0.99); 19 piece#18 (0.90); 33 piece#7 (0.97); 49 piece#4 (0.99); 72 piece#6 (0.96); 90 piece#39 (0.92); 92 piece#0 (0.98); 119 piece#17 (0.97); 126 piece#13 (0.97); 129 piece#34 (0.98); 138 sidewalk (0.91); 152 piece#42 (0.95)
- piece_d0.2_t0.5: 56 piece#22 (0.93); 71 piece#3 (0.99); 19 piece#18 (0.90); 33 piece#7 (0.97); 49 piece#4 (0.99); 72 piece#6 (0.96); 90 piece#39 (0.92); 92 piece#0 (0.98); 119 piece#17 (0.97); 126 piece#13 (0.97); 129 piece#34 (0.98); 138 sidewalk (0.91); 152 piece#42 (0.95)

Crop sheets: sheet_<variant>_t<t>.png (class boundaries green, detected illumination edges blue, runs > 20 px along them red).
