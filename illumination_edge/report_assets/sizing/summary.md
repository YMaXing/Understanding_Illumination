# Region-linking sizing (val, 19 images without taiwei_cui_084; information only; no solves)

## 1. Recall proxy: failing same-R pairs (i + d_R), cross-region, passing after offset removal

| image | arm | failing | cross-region | median_e0 | median_e3 | median_e6 | p95_e0 | p95_e3 | p95_e6 |
|---|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_039 | cfg3 | 8 | 5 | 4 | 5 | 5 | 4 | 4 | 4 |
| acharya_mrudula_039 | d | 9 | 5 | 4 | 4 | 4 | 3 | 4 | 4 |
| acharya_mrudula_039 | c | 8 | 5 | 4 | 4 | 4 | 3 | 4 | 4 |
| acharya_mrudula_079 | cfg3 | 18 | 10 | 8 | 7 | 7 | 8 | 9 | 8 |
| acharya_mrudula_079 | d | 23 | 13 | 6 | 6 | 5 | 7 | 7 | 6 |
| acharya_mrudula_079 | c | 20 | 11 | 6 | 5 | 4 | 6 | 7 | 6 |
| acharya_mrudula_094 | cfg3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| acharya_mrudula_094 | d | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| acharya_mrudula_094 | c | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_026 | cfg3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_026 | d | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_026 | c | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_074 | cfg3 | 11 | 10 | 9 | 9 | 8 | 9 | 9 | 8 |
| adke_neel_074 | d | 12 | 9 | 7 | 7 | 6 | 5 | 6 | 4 |
| adke_neel_074 | c | 10 | 8 | 7 | 8 | 7 | 6 | 6 | 5 |
| adke_neel_083 | cfg3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_083 | d | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adke_neel_083 | c | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| amir_adnan_023 | cfg3 | 14 | 13 | 11 | 11 | 10 | 8 | 13 | 12 |
| amir_adnan_023 | d | 22 | 17 | 11 | 11 | 12 | 9 | 11 | 11 |
| amir_adnan_023 | c | 15 | 14 | 10 | 10 | 10 | 10 | 10 | 10 |
| amir_adnan_037 | cfg3 | 3 | 3 | 2 | 2 | 2 | 1 | 2 | 2 |
| amir_adnan_037 | d | 3 | 3 | 2 | 2 | 2 | 1 | 2 | 2 |
| amir_adnan_037 | c | 3 | 3 | 2 | 2 | 2 | 1 | 2 | 2 |
| baskar_akilan_004 | cfg3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_004 | d | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_004 | c | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_005 | cfg3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| baskar_akilan_005 | d | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_005 | c | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_056 | cfg3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_056 | d | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_056 | c | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_072 | cfg3 | 3 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_072 | d | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_072 | c | 3 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| gade_surabhi_008 | cfg3 | 8 | 7 | 4 | 4 | 4 | 4 | 4 | 4 |
| gade_surabhi_008 | d | 6 | 5 | 2 | 2 | 2 | 3 | 3 | 3 |
| gade_surabhi_008 | c | 7 | 7 | 3 | 3 | 2 | 3 | 3 | 2 |
| gade_surabhi_013 | cfg3 | 6 | 6 | 1 | 2 | 2 | 2 | 2 | 2 |
| gade_surabhi_013 | d | 7 | 6 | 4 | 3 | 2 | 1 | 1 | 1 |
| gade_surabhi_013 | c | 7 | 6 | 3 | 2 | 1 | 1 | 1 | 1 |
| gade_surabhi_046 | cfg3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| gade_surabhi_046 | d | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| gade_surabhi_046 | c | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| visaria_keval_017 | cfg3 | 13 | 7 | 1 | 1 | 1 | 1 | 3 | 2 |
| visaria_keval_017 | d | 17 | 9 | 1 | 1 | 1 | 2 | 3 | 3 |
| visaria_keval_017 | c | 16 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| visaria_keval_036 | cfg3 | 13 | 11 | 4 | 5 | 4 | 3 | 5 | 5 |
| visaria_keval_036 | d | 19 | 13 | 6 | 5 | 5 | 4 | 5 | 5 |
| visaria_keval_036 | c | 19 | 13 | 5 | 5 | 5 | 5 | 6 | 6 |
| visaria_keval_069 | cfg3 | 18 | 12 | 8 | 8 | 8 | 8 | 8 | 8 |
| visaria_keval_069 | d | 22 | 13 | 7 | 6 | 6 | 9 | 9 | 9 |
| visaria_keval_069 | c | 18 | 12 | 7 | 8 | 8 | 8 | 9 | 9 |
| visaria_keval_074 | cfg3 | 3 | 3 | 2 | 2 | 1 | 1 | 2 | 1 |
| visaria_keval_074 | d | 4 | 4 | 3 | 3 | 2 | 2 | 3 | 2 |
| visaria_keval_074 | c | 4 | 4 | 3 | 3 | 2 | 2 | 3 | 2 |
| **total** | cfg3 | 127 | 93 | 60 | 61 | 57 | 54 | 66 | 61 |
| **total** | d | 155 | 101 | 57 | 53 | 50 | 49 | 57 | 53 |
| **total** | c | 138 | 94 | 54 | 53 | 48 | 48 | 54 | 50 |

## 2. Calibration against the B2 oracle

Oracle gain = eligible passes (oracle solve) − eligible passes (stored solve), on the i + d_R pairs and on all eligible pairs. Predicted gain = pairs passing after offset removal. Difference = predicted − oracle (i + d_R).

| image | arm | oracle | oracle gain i+d_R | oracle gain all | pred median_e0 (diff) | pred median_e3 (diff) | pred median_e6 (diff) | pred p95_e0 (diff) | pred p95_e3 (diff) | pred p95_e6 (diff) |
|---|---|---|---|---|---|---|---|---|---|---|
| amir_adnan_023 | cfg3 | oracle | +7 | +9 | 11 (+4) | 11 (+4) | 10 (+3) | 8 (+1) | 13 (+6) | 12 (+5) |
| amir_adnan_023 | d | oracle | +3 | +4 | 11 (+8) | 11 (+8) | 12 (+9) | 9 (+6) | 11 (+8) | 11 (+8) |
| adke_neel_083 | cfg3 | oracle_k0 | +0 | +0 | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) |
| adke_neel_083 | cfg3 | oracle_k3 | -1 | -1 | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) |
| adke_neel_083 | cfg3 | oracle_k6 | -1 | -2 | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) | 0 (+1) |
| adke_neel_083 | d | oracle_k0 | +0 | +3 | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) |
| adke_neel_083 | d | oracle_k3 | +0 | +3 | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) |
| adke_neel_083 | d | oracle_k6 | +0 | -1 | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) | 0 (+0) |

## 3. Precision proxy: cross-region m pairs the B2 linking test would join (arm-independent)

| image | cross-region m pairs (lightness-like) | joined k1 (lightness-like) | joined k1.5 (lightness-like) | joined k2 (lightness-like) | joined k3 (lightness-like) |
|---|---|---|---|---|---|
| acharya_mrudula_039 | 15 (12) | 3 (3) | 3 (3) | 3 (3) | 3 (3) |
| acharya_mrudula_079 | 36 (22) | 1 (1) | 2 (2) | 5 (5) | 4 (4) |
| acharya_mrudula_094 | 4 (3) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| adke_neel_026 | 3 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| adke_neel_074 | 5 (3) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| adke_neel_083 | 19 (12) | 6 (4) | 6 (4) | 6 (4) | 6 (4) |
| amir_adnan_023 | 26 (13) | 0 (0) | 3 (3) | 4 (3) | 1 (0) |
| amir_adnan_037 | 25 (9) | 0 (0) | 1 (0) | 2 (1) | 2 (1) |
| baskar_akilan_004 | 12 (11) | 1 (1) | 1 (1) | 1 (1) | 1 (1) |
| baskar_akilan_005 | 30 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| baskar_akilan_056 | 7 (4) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| baskar_akilan_072 | 13 (9) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| gade_surabhi_008 | 15 (5) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| gade_surabhi_013 | 13 (6) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| gade_surabhi_046 | 7 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| visaria_keval_017 | 30 (9) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| visaria_keval_036 | 35 (21) | 1 (0) | 1 (0) | 1 (0) | 1 (0) |
| visaria_keval_069 | 45 (17) | 0 (0) | 1 (1) | 1 (1) | 1 (1) |
| visaria_keval_074 | 18 (8) | 0 (0) | 0 (0) | 1 (1) | 0 (0) |
| **total** | 358 (164) | 12 (9) | 18 (14) | 24 (19) | 19 (14) |
