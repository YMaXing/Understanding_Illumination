# Configuration 3 continued to 40,000 on its 6 val solves above G (information only; val)

Solves: Stage 6's cap40k path (variant first, a_cfg3.g_none.r_frozen, cap 40,000, snapshot at 20,000).

| image | stored 20k gap | 40k gap | met tolerance | 20k snapshot vs stored: max abs dx / dc | 40k vs stored log R: p99.9 / max abs |
|---|---|---|---|---|---|
| baskar_akilan_005 | 0.1905 | 0.0143 | False | 4.6e-04 / 1.5e-04 | 0.145 / 0.618 |
| adke_neel_026 | 0.0951 | 0.0123 | False | 2.6e-04 / 1.6e-04 | 0.069 / 0.328 |
| acharya_mrudula_094 | 0.0749 | 0.0542 | False | 5.7e-05 / 2.3e-05 | 0.159 / 0.358 |
| baskar_akilan_004 | 0.0615 | 0.0137 | False | 3.2e-04 / 5.4e-05 | 0.075 / 0.407 |
| visaria_keval_017 | 0.0534 | 0.0157 | False | 2.8e-04 / 6.2e-05 | 0.169 / 0.606 |
| amir_adnan_037 | 0.0502 | 0.0189 | False | 1.3e-04 / 5.4e-05 | 0.175 / 0.806 |

S (100 × Split at τ* 0.30), paired differences with 95 % image-bootstrap CIs (2000 resamples, default_rng(0)).
Registered = Stage 6 (pipeline_study/eval/stage6/results.json); re-scored = pipeline_eval.py on the same runs (must equal
registered); continued = configuration 3 with its 6 solves above G at 40,000.

## val (20 images)

| difference | registered | re-scored (check) | with configuration 3 continued |
|---|---|---|---|
| d − configuration 3 | +1.01 [-0.82, +2.86] | +1.01 [-0.82, +2.86] | +0.92 [-1.07, +2.83] |
| c − configuration 3 | -0.28 [-1.35, +0.74] | -0.28 [-1.35, +0.74] | -0.37 [-1.60, +0.72] |
| d − c | +1.29 [+0.27, +2.64] | +1.29 [+0.27, +2.64] | +1.29 [+0.27, +2.64] |

S: cfg3.batch20k 35.27, cfg3.long 35.36, final.d_long 36.28, info.c_long 34.99

## val_without_084 (19 images)

| difference | registered | re-scored (check) | with configuration 3 continued |
|---|---|---|---|
| d − configuration 3 | +1.43 [-0.55, +3.34] | +1.43 [-0.55, +3.34] | +1.32 [-0.84, +3.33] |
| c − configuration 3 | -0.16 [-1.42, +1.02] | -0.16 [-1.42, +1.02] | -0.27 [-1.68, +0.99] |
| d − c | +1.59 [+0.47, +2.94] | +1.59 [+0.47, +2.94] | +1.59 [+0.47, +2.94] |

S: cfg3.batch20k 34.34, cfg3.long 34.45, final.d_long 35.78, info.c_long 34.18

