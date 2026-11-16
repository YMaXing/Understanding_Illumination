# H35-SB-IB (interior surface bound): one descriptive run (definition and rule committed first, a77c734)

**None of these images can validate a variant; all are development data. Validation needs new captures. Nothing is adopted or frozen.**

Definition and decision rule: NEXT_PLAN.md "H35-SB-IB" and the `h35sb_ib.py` docstring. Both arms on the H29 base; weight form; |s(4)|-weighted; thinned 30 px where stated; image bootstrap 2000 (seed 0); LOO = leave-one-image-out.

**Check:** frozen H35-SB reproduces the committed results bit for bit on all 27 images (variants-v2 material masks: True; frozen runner arms on the 14 confirmation / B images: True); the SM base equals the frozen detector on all: True.

## Outcome: **stays parked**

| criterion | value | rule | result |
|---|---|---|---|
| (R) main-set G i/b pairs gained (thinned) | 0 gained, 0 lost (net +0); all pairs 1 / 0 | ≥ 5 gained | fails |
| (S1) new main-set G m / L confusions (all pairs) | 0 | 0 | holds |
| (S2) added released px inside judged-metal groups; NEW groups for judgement | 5; 5 new groups | 0; none judged metal | fails (added released pixels inside judged-metal groups) |

### S2 per B image

| image | released, frozen H35-SB | released, H35-SB-IB | added (IB not SB) | added inside judged-metal groups | NEW px (outside all groups) | new groups |
|---|---|---|---|---|---|---|
| acharya_mrudula_111 | 159 | 129 | 0 | 0 | 0 | 0 |
| baskar_akilan_045 | 203 | 202 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | 0 | 0 | 0 | 0 | 0 | 0 |
| taiwei_cui_104 | 276 | 315 | 49 | 5 | 41 | 3 |
| visaria_keval_016 | 1084 | 1053 | 8 | 0 | 3 | 2 |

New-group crops for judgement: `outputs/h35sb_ib/metal_new/index.html`.

## Secondaries

| arm | G i/b recall, thinned | share of H29-missed G i/b weight recovered, thinned | G i/b recall, all pairs | share recovered, all pairs |
|---|---|---|---|---|
| H29 | 0.835 | – | 0.822 | – |
| frozen H35-SB | 0.896 | 0.370 | 0.904 | 0.460 |
| H35-SB-IB | 0.896 | 0.370 | 0.907 | 0.479 |

New confusions (H35-SB-IB vs frozen H35-SB, any m pair, all pairs) outside the main-set G m / L set: 2 — 048 t=1794790600689 bare_metal G; 048 t=1794790606535 bare_metal G.

| stratum | pairs with releases (≤ 6 px): frozen H35-SB / H35-SB-IB | released px near them | newly relaxed vs frozen H35-SB |
|---|---|---|---|
| glass-side | 8 / 8 | 71 / 71 | 0 |
| bare-metal | 4 / 7 | 27 / 52 | 2 |

### Overall D(λ), H35-SB-IB vs frozen H35-SB, thinned main set, 22 images

| λ | Δ recall | Δ conf_long | D [CI] | LOO range |
|---|---|---|---|---|
| 0.25 | +0.0004 | +0.0000 | +0.0004 [+0.0000, +0.0013] | +0.0000 to +0.0004 |
| 0.5 | +0.0004 | +0.0000 | +0.0004 [+0.0000, +0.0013] | +0.0000 to +0.0004 |

### Per image

| image | set | G i/b gained / lost (thinned) | new G m / L conf | other new conf | D(0.25) vs frozen H35-SB | released px frozen / IB | fallback surfaces |
|---|---|---|---|---|---|---|---|
| acharya_mrudula_072 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 26 / 26 | 355 of 367 |
| baskar_akilan_005 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 25 / 23 | 28 of 47 |
| adke_neel_037 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 246 / 250 | 205 of 230 |
| taiwei_cui_105 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 2196 / 2150 | 330 of 368 |
| baskar_akilan_030 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 954 / 972 | 333 of 361 |
| gade_surabhi_013 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 238 / 238 | 338 of 355 |
| acharya_mrudula_113 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 235 / 229 | 360 of 395 |
| taiwei_cui_100 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 251 / 249 | 313 of 341 |
| visaria_keval_025 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 109 / 110 | 485 of 533 |
| baskar_akilan_013 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 483 / 485 | 248 of 281 |
| taiwei_cui_097 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 922 / 1119 | 313 of 377 |
| visaria_keval_036 | glossy | 0 / 0 | 0 | 0 | +0.0000 | 19 / 15 | 781 of 791 |
| acharya_mrudula_048 | glossy_confirm | 0 / 0 | 0 | 2 | +0.0000 | 698 / 831 | 554 of 602 |
| acharya_mrudula_076 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 179 / 179 | 322 of 340 |
| adke_neel_006 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 275 / 288 | 123 of 137 |
| adke_neel_007 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 215 / 237 | 256 of 306 |
| amir_adnan_044 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 167 / 170 | 494 of 511 |
| taiwei_cui_089 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 128 / 138 | 478 of 491 |
| visaria_keval_042 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 39 / 39 | 340 of 355 |
| visaria_keval_069 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 485 / 497 | 607 of 647 |
| visaria_keval_094 | glossy_confirm | 0 / 0 | 0 | 0 | +0.0000 | 445 / 451 | 818 of 835 |
| taiwei_cui_084 | dev | 0 / 0 | 0 | 0 | +0.0069 | 1935 / 1985 | 455 of 527 |
| acharya_mrudula_111 | B | 0 / 0 | 0 | 0 |  | 159 / 129 | 101 of 125 |
| baskar_akilan_045 | B | 0 / 0 | 0 | 0 |  | 203 / 202 | 56 of 74 |
| baskar_akilan_057 | B | 0 / 0 | 0 | 0 |  | 0 / 0 | 25 of 36 |
| taiwei_cui_104 | B | 0 / 0 | 0 | 0 |  | 276 / 315 | 170 of 252 |
| visaria_keval_016 | B | 0 / 0 | 0 | 0 |  | 1084 / 1053 | 631 of 673 |

**Fallback surfaces (real, 27 images): 9519 of 10357** (92%); reasons: ib 838, eroded < 100 px 9168, no lit point 351. Where the interior bound is defined, IB / SB bound median per image: 072 1.56, 005 4.19, 037 3.40, 105 2.78, 030 11.64, 013 17.33, 113 4.03, 100 5.59, 025 2.30, 013 1.85, 097 7.70, 036 20.72, 048 6.18, 076 2.83, 006 3.17, 007 6.91, 044 5.39, 089 2.57, 042 6.76, 069 5.56, 094 10.62, 084 3.62, 111 2.17, 045 5.10, 057 2.45, 104 2.42, 016 4.30.

Cards (every newly relaxed G i/b pair and every new confusion): `outputs/h35sb_ib/cards/index.html`.

## Synthetic v2 (context only; H29 base)

| case | n | H29 | frozen H35-SB | H35-SB-IB |
|---|---|---|---|---|
| G1 | 54 | 0.766 | 0.775 | 0.775 |
| G2 | 54 | 0.769 | 0.777 | 0.777 |
| G3 | 54 | 0.765 | 0.770 | 0.770 |
| G4 | 54 | 0.757 | 0.761 | 0.761 |
| G5 | 35 | 0.423 | 0.424 | 0.424 |
| G6 | 35 | 0.675 | 0.676 | 0.676 |
| G7 (illumination rate on lightness-only edges) | 54 | 0.261 | 0.261 | 0.261 |
| G5: region material released | 35 | 0.000 | 0.017 | 0.017 |
| G6: region material released | 35 | 0.000 | 0.008 | 0.008 |

**G1 sanity** (surfaces in glossy regions, ≥ 5 candidates): share with bound < true S / median bound ÷ S —
frozen H35-SB 23% / 1.18; H35-SB-IB (fallbacks keep the SB bound) 15% / 1.27; on the 715 of 1908 surfaces with a defined interior bound: SB 27% / 1.16 vs IB 5% / 1.41.
Synthetic fallback surfaces: 117671 of 129774 (91%).

## Reading (2026-11-16; descriptive; nothing adopted or frozen)

**None of these images can validate a variant; all are development data. Validation needs new captures.**

- **Outcome under the pre-declared rule: stays parked.** R fails, S2 fails, and S1 holds.
  - **R:** 0 main-set G i/b pairs gained after thinning (all pairs: 1 gained, 0 lost).
  - **S2:** 5 added released pixels fall inside a judged-metal group on taiwei_cui_104. There are also 5 new groups
    (41 + 3 px); they are rendered, but no longer decide the label.
  - **S1:** no new main-set G m / L confusion.
- **Why so little changes:** the interior bound is defined for only 8 % of surfaces (838 of 10,357 on the real images;
  9 % on synthetic).
  - The rest fall back to the frozen bound: 9,168 because fewer than 100 pixels survive the 5.5 px erosion, and 351
    with no valid lit-side point.
  - Chromaticity-connected regions at r_inv = 0.05 are mostly thin, so erosion empties them.
  - Where the bound is defined, it is much higher than the frozen one (per-image median IB / SB 1.6–21×).
    Recoveries are still capped by H35-SB's other tests, not by the bound.
- **What it does do:**
  - It releases more on some surfaces: taiwei_cui_097 922 → 1,119 px; acharya_mrudula_048 698 → 831 px.
  - That brings 2 new confusions on 048's bare-metal stratum and 2 more newly relaxed bare-metal pairs, plus the added
    metal pixels on 104.
  - Overall D(0.25) vs frozen H35-SB: +0.0004 [+0.0000, +0.0013], almost all from taiwei_cui_084.
- **Synthetic G1 sanity (context only):** on the surfaces where the interior bound is defined, bound < true S drops
  from 27 % to 5 % (median bound / S 1.16 → 1.41). The bound does what it was meant to where it exists.
  - Synthetic recall is unchanged (G1–G7 identical to frozen H35-SB to 3 decimals).
- **No bug fix was made after the real run.** The run was single, with the constants as committed (a77c734).
