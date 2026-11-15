# Glossy dev subset: proposed spacing-thinning rule (source pairs_2026-11-15T19-09-15.json; proposal, not applied to any score)

**Rule:** within each (image, pair type), take pairs in annotation order (t ascending). Keep a pair if its A–B midpoint is at least **D px** from every already-kept pair's midpoint. **Proposed D = 30 px**; 20 and 40 px are shown for sensitivity. The rule is deterministic and applied to all pairs; the strata are then split out of the kept set. Strata are as proposed in `glossy_dev/strata/*.json` (members only; not yet confirmed).

## Kept per image (i / m / b; G i / G m / G b) at D = 30 px

| image | all pairs i / m / b | kept i / m / b | kept G i / G m / G b | kept share |
|---|---|---|---|---|
| acharya_mrudula_072 | 44/17/6 | 39/17/5 | 26/5/4 | 0.91 |
| acharya_mrudula_113 | 96/65/7 | 69/51/7 | 10/7/1 | 0.76 |
| adke_neel_037 | 15/32/0 | 14/30/0 | 2/27/0 | 0.94 |
| baskar_akilan_005 | 28/41/0 | 28/22/0 | 28/22/0 | 0.72 |
| baskar_akilan_013 | 125/15/9 | 78/12/7 | 30/0/1 | 0.65 |
| baskar_akilan_030 | 82/42/13 | 64/23/12 | 43/13/11 | 0.72 |
| gade_surabhi_013 | 14/26/4 | 13/25/4 | 0/4/1 | 0.95 |
| taiwei_cui_097 | 45/59/3 | 39/38/3 | 14/17/0 | 0.75 |
| taiwei_cui_100 | 38/46/7 | 33/25/6 | 5/0/0 | 0.70 |
| taiwei_cui_105 | 122/87/98 | 52/57/63 | 15/0/2 | 0.56 |
| visaria_keval_025 | 27/118/16 | 17/85/12 | 11/37/5 | 0.71 |
| visaria_keval_036 | 35/41/5 | 23/37/5 | 0/7/0 | 0.80 |
| **total** | 1428 | 1015 | | 0.71 |

## Kept per stratum (members only) and in the main glossy set

| set | pairs | kept at 20 / 30 / 40 px | by type at 30 px (i / m / b) |
|---|---|---|---|
| glass-over-backing | 8 | 8 / 8 / 8 | 4/4/0 |
| glass-side | 51 | 49 / 32 / 26 | 0/31/1 |
| bare-metal | 31 | 30 / 25 / 21 | 10/15/0 |
| main set (not in any stratum) | 1338 | 1171 / 950 / 781 | 455/372/123 |
| main set, tagged G (risk measures) | 449 | 384 / 314 / 264 | 170/120/24 |

## All images at each D

| D | kept | share |
|---|---|---|
| 20 px | 1258 | 0.88 |
| 30 px | 1015 | 0.71 |
| 40 px | 836 | 0.59 |
