# step - material m-confusion decomposition (descriptive only; no decision role)

Definitions: mconf_decomp.py docstring. Held-out is spent (scored once); this does not change the decision.

### Held-out (15 images, unbiased labels): 501 m pairs on 15 images

Shares of all m pairs, unweighted / |s(4)|-weighted.

| | share |
|---|---|
| confused (any detection within 1 px of the segment) | 0.551 / 0.740 |
| (1) at the boundary (<= 2 px) | 0.371 / 0.560 |
| (1) elsewhere on the segment only | 0.180 / 0.180 |
| (2) at the boundary, covered by geom w < 0.5 | 0.196 / 0.312 |
| **harmful false relaxation**, zone rule (at the boundary; no geom w < 0.5 in the boundary zone) | **0.176 / 0.248** |
| **harmful false relaxation**, strict pixel rule (at the boundary; some boundary detection pixel has geom w >= 0.5) | **0.192 / 0.271** |
| (context) boundary covered by geom w < 0.5, all m pairs | 0.385 / 0.470 |

| (3) cause (confused pairs) | all confused | harmful, zone rule | harmful, strict rule |
|---|---|---|---|
| (1) boundary, chromatic | 0.034 / 0.037 | 0.010 / 0.012 | 0.012 / 0.012 |
| (2a) inside a patch | 0.036 / 0.026 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2b) offset response | 0.060 / 0.080 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2c) shading band | 0.048 / 0.048 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2d) texture fragment | 0.036 / 0.026 | 0.000 / 0.000 | 0.000 / 0.000 |
| (3) dark/noisy | 0.018 / 0.023 | 0.012 / 0.015 | 0.014 / 0.016 |
| (4) lightness-like | 0.319 / 0.500 | 0.154 / 0.221 | 0.166 / 0.243 |

### Dev v2 (10 images; development set): 417 m pairs on 10 images

Shares of all m pairs, unweighted / |s(4)|-weighted.

| | share |
|---|---|
| confused (any detection within 1 px of the segment) | 0.453 / 0.538 |
| (1) at the boundary (<= 2 px) | 0.254 / 0.307 |
| (1) elsewhere on the segment only | 0.199 / 0.231 |
| (2) at the boundary, covered by geom w < 0.5 | 0.132 / 0.156 |
| **harmful false relaxation**, zone rule (at the boundary; no geom w < 0.5 in the boundary zone) | **0.122 / 0.150** |
| **harmful false relaxation**, strict pixel rule (at the boundary; some boundary detection pixel has geom w >= 0.5) | **0.134 / 0.173** |
| (context) boundary covered by geom w < 0.5, all m pairs | 0.549 / 0.531 |

| (3) cause (confused pairs) | all confused | harmful, zone rule | harmful, strict rule |
|---|---|---|---|
| (1) boundary, chromatic | 0.079 / 0.098 | 0.029 / 0.034 | 0.034 / 0.046 |
| (2a) inside a patch | 0.077 / 0.083 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2b) offset response | 0.065 / 0.073 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2c) shading band | 0.012 / 0.011 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2d) texture fragment | 0.046 / 0.065 | 0.000 / 0.000 | 0.000 / 0.000 |
| (3) dark/noisy | 0.026 / 0.038 | 0.007 / 0.012 | 0.007 / 0.012 |
| (4) lightness-like | 0.149 / 0.171 | 0.086 / 0.105 | 0.094 / 0.116 |

### Dev v2 without taiwei_cui_084: 317 m pairs on 9 images

Shares of all m pairs, unweighted / |s(4)|-weighted.

| | share |
|---|---|
| confused (any detection within 1 px of the segment) | 0.445 / 0.536 |
| (1) at the boundary (<= 2 px) | 0.278 / 0.319 |
| (1) elsewhere on the segment only | 0.167 / 0.217 |
| (2) at the boundary, covered by geom w < 0.5 | 0.123 / 0.141 |
| **harmful false relaxation**, zone rule (at the boundary; no geom w < 0.5 in the boundary zone) | **0.155 / 0.179** |
| **harmful false relaxation**, strict pixel rule (at the boundary; some boundary detection pixel has geom w >= 0.5) | **0.170 / 0.208** |
| (context) boundary covered by geom w < 0.5, all m pairs | 0.438 / 0.443 |

| (3) cause (confused pairs) | all confused | harmful, zone rule | harmful, strict rule |
|---|---|---|---|
| (1) boundary, chromatic | 0.063 / 0.073 | 0.035 / 0.038 | 0.041 / 0.053 |
| (2a) inside a patch | 0.050 / 0.063 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2b) offset response | 0.054 / 0.068 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2c) shading band | 0.013 / 0.010 | 0.000 / 0.000 | 0.000 / 0.000 |
| (2d) texture fragment | 0.050 / 0.076 | 0.000 / 0.000 | 0.000 / 0.000 |
| (3) dark/noisy | 0.028 / 0.039 | 0.006 / 0.009 | 0.006 / 0.009 |
| (4) lightness-like | 0.186 / 0.208 | 0.114 / 0.131 | 0.123 / 0.146 |

### Harmful false relaxation per held-out image (unweighted / weighted share of that image's m pairs)

| image | m pairs | confused | harmful, zone rule | harmful, strict rule |
|---|---|---|---|---|
| baskar_akilan_099 | 21 | 0.57 / 0.76 | 0.24 / 0.41 | 0.24 / 0.41 |
| baskar_akilan_068 | 46 | 0.50 / 0.69 | 0.07 / 0.08 | 0.09 / 0.08 |
| acharya_mrudula_103 | 31 | 0.52 / 0.66 | 0.10 / 0.10 | 0.13 / 0.18 |
| acharya_mrudula_112 | 16 | 0.44 / 0.69 | 0.12 / 0.22 | 0.12 / 0.22 |
| visaria_keval_076 | 54 | 0.24 / 0.34 | 0.11 / 0.17 | 0.11 / 0.17 |
| acharya_mrudula_079 | 49 | 0.51 / 0.57 | 0.08 / 0.06 | 0.10 / 0.11 |
| gade_surabhi_046 | 15 | 0.53 / 0.72 | 0.27 / 0.38 | 0.33 / 0.46 |
| gade_surabhi_003 | 31 | 0.48 / 0.57 | 0.06 / 0.06 | 0.06 / 0.06 |
| acharya_mrudula_039 | 33 | 0.91 / 0.97 | 0.61 / 0.61 | 0.61 / 0.61 |
| acharya_mrudula_101 | 34 | 0.56 / 0.64 | 0.26 / 0.28 | 0.29 / 0.34 |
| baskar_akilan_047 | 64 | 0.94 / 0.96 | 0.20 / 0.24 | 0.22 / 0.27 |
| baskar_akilan_076 | 15 | 0.67 / 0.83 | 0.00 / 0.00 | 0.00 / 0.00 |
| visaria_keval_017 | 42 | 0.40 / 0.54 | 0.14 / 0.25 | 0.17 / 0.27 |
| amir_adnan_023 | 35 | 0.43 / 0.61 | 0.23 / 0.33 | 0.26 / 0.37 |
| amir_adnan_096 | 15 | 0.40 / 0.50 | 0.20 / 0.22 | 0.20 / 0.22 |
