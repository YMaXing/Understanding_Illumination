# Patch-size optimizer report

- input: `/mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/codebase/illumination_edge/pairs_2026-11-10T04-47-25.json` (unchanged)
- output: `/mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/codebase/illumination_edge/outputs/heldout/snapshot/pairs_2026-11-10T04-52-30_autosized.json`
- review CSV: `/mnt/f/NEU_Seattle/CS_7980 Research Capstone/Project/codebase/illumination_edge/outputs/heldout/snapshot/pairs_2026-11-10T04-52-30_autosized_review.csv`
- tool optimize_patches.py 1.1; homogeneity checks: spec+sides; max half 4; plateau 10%; margin 2.0 px

## Counts (1098 pairs; 117 deleted pairs untouched)

| type | pairs | grown | unchanged | flagged | with a suggested move | boundary not locatable |
|---|---|---|---|---|---|---|
| b | 97 | 2 | 4 | 91 | 10 | 5 |
| i | 500 | 26 | 39 | 435 | 19 | 3 |
| m | 501 | 9 | 19 | 473 | 66 | 27 |
| all | 1098 | 37 | 62 | 999 | 95 | 35 |

What stopped growth (per patch, unflagged pairs): reached max 147, own side 20, sides 11, homogeneity 10, boundary not locatable 6, plateau 4

First failed check of flagged patches: own side 653, homogeneity 586, plateau 212, sides 137

### How far flagged patches fail (at the annotator's size)

Own side: shortfall = how far the patch's farthest pixel centre reaches past (transition - 2 px).

| type | own-side fails | <= 0.5 px | 0.5-1 px | 1-2 px | > 2 px |
|---|---|---|---|---|---|
| b | 54 | 5 | 10 | 11 | 28 |
| i | 237 | 28 | 31 | 72 | 106 |
| m | 362 | 28 | 38 | 76 | 220 |

Plateau: change of the median after a 3 px outward move, % of the step, by the patch's current half.

| type | current half | plateau fails | 10-15 % | 15-25 % | 25-50 % | > 50 % |
|---|---|---|---|---|---|---|
| b | 1 | 0 | 0 | 0 | 0 | 0 |
| b | 2 | 17 | 9 | 2 | 5 | 1 |
| b | >= 3 | 32 | 4 | 8 | 10 | 10 |
| i | 1 | 0 | 0 | 0 | 0 | 0 |
| i | 2 | 64 | 18 | 23 | 17 | 6 |
| i | >= 3 | 18 | 11 | 5 | 2 | 0 |
| m | 1 | 0 | 0 | 0 | 0 | 0 |
| m | 2 | 95 | 25 | 15 | 20 | 35 |
| m | >= 3 | 186 | 39 | 64 | 49 | 34 |

## Half-size distribution, before

| type | patch | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |
|---|---|---|---|---|---|---|---|---|---|
| b | A | 0 | 41 | 14 | 16 | 9 | 9 | 4 | 4 |
| b | B | 0 | 41 | 14 | 16 | 9 | 9 | 4 | 4 |
| i | A | 0 | 143 | 105 | 104 | 47 | 62 | 20 | 19 |
| i | B | 0 | 143 | 105 | 104 | 47 | 62 | 20 | 19 |
| m | A | 0 | 108 | 104 | 157 | 37 | 44 | 35 | 16 |
| m | B | 0 | 108 | 104 | 157 | 37 | 44 | 35 | 16 |

## Half-size distribution, after

| type | patch | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |
|---|---|---|---|---|---|---|---|---|---|
| b | A | 0 | 40 | 15 | 16 | 9 | 9 | 4 | 4 |
| b | B | 0 | 41 | 13 | 17 | 9 | 9 | 4 | 4 |
| i | A | 0 | 136 | 95 | 121 | 47 | 62 | 20 | 19 |
| i | B | 0 | 136 | 95 | 121 | 47 | 62 | 20 | 19 |
| m | A | 0 | 107 | 99 | 163 | 37 | 44 | 35 | 16 |
| m | B | 0 | 107 | 99 | 163 | 37 | 44 | 35 | 16 |

patch_ok (all checks pass at the final sizes): 99 of 1098 pairs (b 6/97, i 65/500, m 28/501)
