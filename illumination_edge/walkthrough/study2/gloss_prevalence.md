# Gloss prevalence on the val_set pool (image only; GLOSSY_PROTOCOL.md §2 score)

Definition: `study2.py` docstring. Pool: image_data/val_set, 503 images (incl. the 10 dev and the 40 glossy dev images).

- G: median 0.00, 75th pct 0.19, 90th 3.33, max 76.95; G = 0 for 66% of images.
- **Flagged (G ≥ T = 80th percentile = 0.61): 20%** (101 images; 20% by the protocol's definition of T, more with ties at T).
- Share with any counted highlight (G > 0): 34%.

## Dev images (rank 1 = glossiest; percentile within the pool)

| image | G | rank | percentile | flagged |
|---|---|---|---|---|
| taiwei_cui_070 | 0.00 | 172 | 0.33 | no |
| taiwei_cui_075 | 2.12 | 60 | 0.88 | yes |
| taiwei_cui_076 | 4.51 | 39 | 0.92 | yes |
| taiwei_cui_079 | 0.00 | 172 | 0.33 | no |
| taiwei_cui_080 | 0.70 | 99 | 0.80 | yes |
| taiwei_cui_082 | 0.00 | 172 | 0.33 | no |
| taiwei_cui_083 | 0.09 | 150 | 0.70 | no |
| taiwei_cui_084 | 0.00 | 172 | 0.33 | no |
| taiwei_cui_088 | 0.06 | 158 | 0.69 | no |
| taiwei_cui_090 | 0.00 | 172 | 0.33 | no |

## The 40 glossy dev images

| category | images | median percentile | flagged | per image (stem: percentile) |
|---|---|---|---|---|
| A | 27 | 0.33 | 8 | acharya_mrudula_071 0.98, taiwei_cui_105 0.98, amir_adnan_044 0.97, baskar_akilan_030 0.97, acharya_mrudula_048 0.91, gade_surabhi_011 0.88, visaria_keval_036 0.86, baskar_akilan_032 0.81, visaria_keval_094 0.79, taiwei_cui_101 0.78, taiwei_cui_100 0.75, gade_surabhi_013 0.69, acharya_mrudula_072 0.33, acharya_mrudula_076 0.33, acharya_mrudula_113 0.33, adke_neel_006 0.33, adke_neel_007 0.33, adke_neel_037 0.33, baskar_akilan_005 0.33, baskar_akilan_013 0.33, baskar_akilan_043 0.33, gade_surabhi_014 0.33, taiwei_cui_089 0.33, taiwei_cui_097 0.33, visaria_keval_025 0.33, visaria_keval_042 0.33, visaria_keval_069 0.33 |
| B | 5 | 0.68 | 1 | visaria_keval_016 0.99, taiwei_cui_104 0.74, baskar_akilan_045 0.68, acharya_mrudula_111 0.33, baskar_akilan_057 0.33 |
| C | 3 | 0.33 | 0 | visaria_keval_002 0.33, visaria_keval_004 0.33, visaria_keval_007 0.33 |
| D | 5 | 0.33 | 1 | amir_adnan_055 0.88, acharya_mrudula_036 0.33, adke_neel_003 0.33, adke_neel_043 0.33, visaria_keval_068 0.33 |

All 40: median percentile 0.33; flagged 10 / 40. Rest of the pool (excluding dev and glossy): median G 0.00.

## Reading (2026-11-12; image only)

- **The specular-highlight score fails the GLOSSY_PROTOCOL calibration check.**
  - 084 has no counted highlight: G = 0, the 33rd percentile, rank 172 of 503.
  - The matte dev images 075 and 076 rank in the top 12% (flagged), while 082 is at G = 0.
  - Of the 40 glossy dev images only 10 are flagged (A 8 / 27, B 1 / 5, C 0 / 3, D 1 / 5). Their median percentile
    is 0.33, the same as an image with G = 0.
- **The cause:** two thirds of the pool have no near-neutral highlight on a chromatic surface at all (G = 0 for 66%).
  The threshold T (the 80th percentile, G = 0.61) is set by the minority that do.
  - The gloss in 084 and in most category-A images is a sheen or an additive term on shadowed surfaces. It does not
    show as small saturated-white highlights.
- **Consequence:** the GLOSSY_PROTOCOL selection cannot be used as drafted. Per §2 the criterion may be revised on dev
  only.
  - Note: the calibrated bias, the obvious image-only alternative, was found not to be gloss-specific (C/D look like
    A).
  - **[flag, owner]** A revised criterion needs your decision before any selection. No revision has been attempted.
