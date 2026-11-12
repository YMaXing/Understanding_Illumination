# Validation scoring: heldout — re-use validation (protocol §1)

Run 2026-11-11T20:39:54; protocol SHA-256 `303142380ffda27bcbbb99ba9a8b8c775cdc73343348a86a41606a7176a833c4`; scorer `b039cadd44243f8c…`; descriptors `f56c9708910fe429…`; pairs `31ae7ccc1d653f23…`. 15 images, 597 i+b and 501 m pairs.

## (a) Primary: candidate 1 vs frozen step − material (weight form)

**Outcome: not adopted.** Test (b) is closed.

| form | recall: baseline → candidate 1 | conf_long: baseline → candidate 1 | Δrecall [CI] | Δconf_long [CI] | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |
|---|---|---|---|---|---|---|
| weight (primary) | 0.959 → 0.952 | 0.591 → 0.549 | -0.0068 [-0.0132, -0.0016] | -0.0426 [-0.0953, -0.0122] | +0.0038 [-0.0056, +0.0183]; LOO -0.0005 to +0.0063 | +0.0145 [-0.0014, +0.0411]; LOO +0.0064 to +0.0202 |
| centre (secondary) | 0.944 → 0.944 | 0.637 → 0.613 | +0.0000 [+0.0000, +0.0000] | -0.0237 [-0.0567, +0.0000] | +0.0059 [+0.0000, +0.0142]; LOO +0.0037 to +0.0078 | +0.0119 [+0.0000, +0.0284]; LOO +0.0075 to +0.0156 |

### Secondary: G26 sensitivity lines (weight form D(0.25) / D(0.5); no decision role)

- owner-verdict overlay (none on this set) (0 pairs dropped, 0 relabelled): D(0.25) +0.0038 [-0.0056, +0.0183]; LOO -0.0005 to +0.0063; D(0.5) +0.0145 [-0.0014, +0.0411]; LOO +0.0064 to +0.0202
- P-SAT / R-SAT pairs excluded (0 pairs dropped, 0 relabelled): D(0.25) +0.0038 [-0.0056, +0.0183]; LOO -0.0005 to +0.0063; D(0.5) +0.0145 [-0.0014, +0.0411]; LOO +0.0064 to +0.0202

## (b) Gated secondary: C1 + H35 vs candidate 1 (non-inferiority, weight form)

H35 illumination mask ⊇ candidate 1's on every image: yes.

Gate closed: (a) did not adopt candidate 1, so (b) is not tested (protocol §4).

## Absolute figures per variant (no decision role)

| variant | recall: weight / centre | conf_long: weight / centre | harm now: zone / strict / weight | harm, Laplacian restricted: zone / strict / weight |
|---|---|---|---|---|
| baseline | 0.959 / 0.944 | 0.591 / 0.637 | 0.248 / 0.271 / 0.417 | 0.417 / 0.431 / 0.602 |
| candidate1 | 0.952 / 0.944 | 0.549 / 0.613 | 0.233 / 0.256 / 0.356 | 0.380 / 0.394 / 0.526 |
| c1_h35 | 0.952 / 0.944 | 0.549 / 0.613 | 0.233 / 0.256 / 0.356 | 0.380 / 0.394 / 0.526 |

## Per image (weight form: recall / conf_long)

| image | i+b | m | baseline | candidate 1 | C1 + H35 |
|---|---|---|---|---|---|
| baskar_akilan_099 | 19 | 21 | 1.000 / 0.714 | 1.000 / 0.541 | 1.000 / 0.541 |
| baskar_akilan_068 | 66 | 46 | 0.966 / 0.453 | 0.966 / 0.385 | 0.966 / 0.385 |
| acharya_mrudula_103 | 31 | 31 | 0.992 / 0.462 | 0.992 / 0.462 | 0.992 / 0.462 |
| acharya_mrudula_112 | 18 | 16 | 0.975 / 0.605 | 0.975 / 0.605 | 0.975 / 0.605 |
| visaria_keval_076 | 71 | 54 | 0.962 / 0.181 | 0.931 / 0.139 | 0.931 / 0.139 |
| acharya_mrudula_079 | 51 | 49 | 0.935 / 0.412 | 0.935 / 0.187 | 0.935 / 0.187 |
| gade_surabhi_046 | 22 | 15 | 0.824 / 0.567 | 0.804 / 0.567 | 0.804 / 0.567 |
| gade_surabhi_003 | 30 | 31 | 0.961 / 0.271 | 0.947 / 0.271 | 0.947 / 0.271 |
| acharya_mrudula_039 | 35 | 33 | 1.000 / 0.846 | 1.000 / 0.846 | 1.000 / 0.846 |
| acharya_mrudula_101 | 36 | 34 | 0.924 / 0.471 | 0.924 / 0.471 | 0.924 / 0.471 |
| baskar_akilan_047 | 64 | 64 | 1.000 / 0.960 | 1.000 / 0.960 | 1.000 / 0.960 |
| baskar_akilan_076 | 15 | 15 | 0.983 / 0.575 | 0.983 / 0.384 | 0.983 / 0.384 |
| visaria_keval_017 | 73 | 42 | 0.959 / 0.270 | 0.945 / 0.255 | 0.945 / 0.255 |
| amir_adnan_023 | 48 | 35 | 0.937 / 0.319 | 0.920 / 0.233 | 0.920 / 0.233 |
| amir_adnan_096 | 18 | 15 | 0.849 / 0.088 | 0.849 / 0.088 | 0.849 / 0.088 |
