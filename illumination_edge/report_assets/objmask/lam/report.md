# λ_in sweep: material weight inside rigid-object masks scaled by λ_in (19 decision-scope val images; information only)

Parity (λ_in = 1 on gade_surabhi_008 vs the lit-side ±6 px solve): max |Δ log R| 1.6e-05, P/N 0.050263 vs 0.050263

| | shadow i | material m | distant d_R | all three | shadow pairs lost, both ends inside a mask |
|---|---|---|---|---|---|
| stored | 400 | 201 | 148 | 749 | - |
| split alone | 402 | 205 | 146 | 753 | - |
| arm a (λ_in 0) | 394 | 221 | 149 | 764 | 8 |
| λ_in 0.1 | 395 | 215 | 145 | 755 | 7 |
| λ_in 0.25 | 396 | 213 | 146 | 755 | 6 |
| λ_in 0.5 | 400 | 212 | 146 | 758 | 2 |

A4 L share (criterion objects):

| object | stored | split alone | arm a (λ_in 0) | λ_in 0.1 | λ_in 0.25 | λ_in 0.5 |
|---|---|---|---|---|---|---|
| gade_surabhi_008/dark_grey_car | 1.21 | 0.90 | 0.11 | 0.58 | 1.01 | 0.99 |
| gade_surabhi_008/dark_bin | 0.99 | 0.86 | 0.01 | 0.09 | 0.41 | 0.54 |
| amir_adnan_037/silver_car | 1.05 | 0.83 | 0.01 | 0.43 | 0.36 | 0.29 |
| amir_adnan_037/blue_car | 0.41 | -0.12 | -0.11 | -0.20 | -0.18 | -0.17 |

Per image (shadow / material / distant passes; images with rigid instances; the others equal arm a's source in every column but stored):

| image | stored | split alone | arm a (λ_in 0) | λ_in 0.1 | λ_in 0.25 | λ_in 0.5 | lost inside (arm a / 0.1 / 0.25 / 0.5) |
|---|---|---|---|---|---|---|---|
| acharya_mrudula_039 | 28/5/12 | 28/5/12 | 28/5/12 | 28/5/12 | 28/5/12 | 28/5/12 | - |
| acharya_mrudula_079 | 40/21/4 | 40/21/4 | 40/25/4 | 40/25/4 | 40/24/4 | 40/22/4 | 0 / 0 / 0 / 0 |
| acharya_mrudula_094 | 23/3/10 | 24/3/10 | 24/3/10 | 24/3/10 | 24/3/10 | 24/3/10 | - |
| adke_neel_026 | 35/6/12 | 35/6/12 | 35/6/12 | 35/6/12 | 35/6/12 | 35/6/12 | - |
| adke_neel_074 | 6/1/3 | 6/1/3 | 6/1/3 | 6/1/3 | 6/1/3 | 6/1/3 | - |
| adke_neel_083 | 17/4/6 | 17/4/6 | 17/4/6 | 17/4/6 | 17/4/6 | 17/4/6 | - |
| amir_adnan_023 | 28/6/6 | 28/6/6 | 28/6/6 | 28/6/6 | 28/6/6 | 28/6/6 | - |
| amir_adnan_037 | 21/17/7 | 21/17/7 | 21/22/7 | 21/20/7 | 21/19/7 | 21/19/7 | 0 / 0 / 0 / 0 |
| baskar_akilan_004 | 8/2/11 | 8/2/11 | 8/2/11 | 8/2/11 | 8/2/11 | 8/2/11 | - |
| baskar_akilan_005 | 27/36/6 | 27/36/6 | 27/36/6 | 27/36/6 | 27/36/6 | 27/36/6 | - |
| baskar_akilan_056 | 0/3/6 | 0/3/6 | 0/3/6 | 0/3/6 | 0/3/6 | 0/3/6 | - |
| baskar_akilan_072 | 21/8/7 | 21/8/7 | 21/8/7 | 21/8/7 | 21/8/7 | 21/8/7 | - |
| gade_surabhi_008 | 25/10/11 | 25/8/11 | 25/12/12 | 25/10/11 | 25/10/11 | 25/10/11 | 0 / 0 / 0 / 0 |
| gade_surabhi_013 | 13/5/7 | 13/5/5 | 13/7/5 | 13/5/5 | 13/5/5 | 13/5/5 | 0 / 0 / 0 / 0 |
| gade_surabhi_046 | 14/6/9 | 14/6/9 | 14/6/9 | 14/6/9 | 14/6/9 | 14/6/9 | 0 / 0 / 0 / 0 |
| visaria_keval_017 | 34/14/12 | 35/15/11 | 35/15/11 | 35/15/11 | 35/15/11 | 35/15/11 | - |
| visaria_keval_036 | 28/20/10 | 28/20/10 | 28/20/10 | 28/20/10 | 28/20/10 | 28/20/10 | 0 / 0 / 0 / 0 |
| visaria_keval_069 | 27/24/1 | 27/29/2 | 19/30/4 | 20/30/1 | 21/30/2 | 25/31/2 | 8 / 7 / 6 / 2 |
| visaria_keval_074 | 5/10/8 | 5/10/8 | 5/10/8 | 5/10/8 | 5/10/8 | 5/10/8 | - |

Gaps: lam0.1/acharya_mrudula_079 0.0034, lam0.25/acharya_mrudula_079 0.0032, lam0.5/acharya_mrudula_079 0.0032, lam0.1/amir_adnan_037 0.0524, lam0.25/amir_adnan_037 0.0510, lam0.5/amir_adnan_037 0.0493, lam0.1/gade_surabhi_008 0.0134, lam0.25/gade_surabhi_008 0.0131, lam0.5/gade_surabhi_008 0.0127, lam0.1/gade_surabhi_013 0.0403, lam0.25/gade_surabhi_013 0.0379, lam0.5/gade_surabhi_013 0.0352, lam0.1/gade_surabhi_046 0.0145, lam0.25/gade_surabhi_046 0.0145, lam0.5/gade_surabhi_046 0.0145, lam0.1/visaria_keval_036 0.0010, lam0.25/visaria_keval_036 0.0010, lam0.5/visaria_keval_036 0.0010, lam0.1/visaria_keval_069 0.0068, lam0.25/visaria_keval_069 0.0072, lam0.5/visaria_keval_069 0.0070
