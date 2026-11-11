# Step 1 addendum (owner review 2026-11-11): adopted order, recall classes weighted, sensitivity, A2(e)

Adopted: precision order P-SAT, P-PATCH, P-FAR, P-SEAM, P-COLOURBLIND, P-DARK, P-GATING, P-OFFSET; detections 2-4 px off the boundary count as near it (mechanism classes). Primary class plus all flags. Case notes: `../case_notes.json`.

## Class counts (adopted rules)

### dev: all

recall: 76 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| R-ADD | 48 (0.63 / 0.58) | 48 |
| R-THIN | 12 (0.16 / 0.11) | 13 |
| R-OFFSET | 1 (0.01 / 0.01) | 7 |
| R-COINC | 10 (0.13 / 0.21) | 47 |
| R-ISD | 3 (0.04 / 0.04) | 3 |
| R-WEAK | 2 (0.03 / 0.05) | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | - |

precision: 189 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| P-SAT | 3 (0.02 / 0.04) | 3 |
| P-PATCH | 32 (0.17 / 0.15) | 32 |
| P-FAR | 20 (0.11 / 0.11) | 25 |
| P-SEAM | 42 (0.22 / 0.23) | 53 |
| P-COLOURBLIND | 23 (0.12 / 0.10) | 28 |
| P-DARK | 10 (0.05 / 0.06) | 14 |
| P-GATING | 19 (0.10 / 0.11) | 52 |
| P-OFFSET | 16 (0.08 / 0.07) | 44 |
| unclassified / needs review | 24 (0.13 / 0.12) | - |
| flag P-LATENT | - | 109 |
| flag P-LABEL? | - | 5 |

harm now (zone rule) 51 / latent (at or near the boundary, covered by geometry) 109

### dev: all, with the owner's pending label verdicts applied (F10 m -> b)

recall: 76 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| R-ADD | 48 (0.63 / 0.58) | 48 |
| R-THIN | 12 (0.16 / 0.11) | 13 |
| R-OFFSET | 1 (0.01 / 0.01) | 7 |
| R-COINC | 10 (0.13 / 0.21) | 47 |
| R-ISD | 3 (0.04 / 0.04) | 3 |
| R-WEAK | 2 (0.03 / 0.05) | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | - |

precision: 188 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| P-SAT | 3 (0.02 / 0.04) | 3 |
| P-PATCH | 32 (0.17 / 0.16) | 32 |
| P-FAR | 19 (0.10 / 0.09) | 24 |
| P-SEAM | 42 (0.22 / 0.23) | 52 |
| P-COLOURBLIND | 23 (0.12 / 0.10) | 28 |
| P-DARK | 10 (0.05 / 0.07) | 14 |
| P-GATING | 19 (0.10 / 0.11) | 51 |
| P-OFFSET | 16 (0.09 / 0.07) | 44 |
| unclassified / needs review | 24 (0.13 / 0.12) | - |
| flag P-LATENT | - | 108 |
| flag P-LABEL? | - | 4 |

harm now (zone rule) 51 / latent (at or near the boundary, covered by geometry) 108

### dev: without 084

recall: 28 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| R-ADD | 1 (0.04 / 0.03) | 1 |
| R-THIN | 12 (0.43 / 0.27) | 12 |
| R-OFFSET | 1 (0.04 / 0.03) | 6 |
| R-COINC | 9 (0.32 / 0.44) | 9 |
| R-ISD | 3 (0.11 / 0.11) | 3 |
| R-WEAK | 2 (0.07 / 0.13) | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | - |

precision: 141 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| P-SAT | 3 (0.02 / 0.06) | 3 |
| P-PATCH | 16 (0.11 / 0.12) | 16 |
| P-FAR | 14 (0.10 / 0.11) | 17 |
| P-SEAM | 35 (0.25 / 0.24) | 43 |
| P-COLOURBLIND | 23 (0.16 / 0.13) | 28 |
| P-DARK | 9 (0.06 / 0.07) | 12 |
| P-GATING | 13 (0.09 / 0.08) | 38 |
| P-OFFSET | 7 (0.05 / 0.05) | 34 |
| unclassified / needs review | 21 (0.15 / 0.14) | - |
| flag P-LATENT | - | 66 |
| flag P-LABEL? | - | 4 |

harm now (zone rule) 49 / latent (at or near the boundary, covered by geometry) 66

### dev: without 084, with the owner's pending label verdicts applied (F10 m -> b)

recall: 28 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| R-ADD | 1 (0.04 / 0.03) | 1 |
| R-THIN | 12 (0.43 / 0.27) | 12 |
| R-OFFSET | 1 (0.04 / 0.03) | 6 |
| R-COINC | 9 (0.32 / 0.44) | 9 |
| R-ISD | 3 (0.11 / 0.11) | 3 |
| R-WEAK | 2 (0.07 / 0.13) | 2 |
| unclassified / needs review | 0 (0.00 / 0.00) | - |

precision: 140 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| P-SAT | 3 (0.02 / 0.06) | 3 |
| P-PATCH | 16 (0.11 / 0.12) | 16 |
| P-FAR | 13 (0.09 / 0.09) | 16 |
| P-SEAM | 35 (0.25 / 0.25) | 42 |
| P-COLOURBLIND | 23 (0.16 / 0.13) | 28 |
| P-DARK | 9 (0.06 / 0.07) | 12 |
| P-GATING | 13 (0.09 / 0.09) | 37 |
| P-OFFSET | 7 (0.05 / 0.05) | 34 |
| unclassified / needs review | 21 (0.15 / 0.14) | - |
| flag P-LATENT | - | 65 |
| flag P-LABEL? | - | 3 |

harm now (zone rule) 49 / latent (at or near the boundary, covered by geometry) 65

### heldout: all

recall: 50 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| R-ADD | 3 (0.06 / 0.09) | 3 |
| R-THIN | 26 (0.52 / 0.42) | 26 |
| R-OFFSET | 2 (0.04 / 0.06) | 17 |
| R-COINC | 4 (0.08 / 0.18) | 4 |
| R-ISD | 2 (0.04 / 0.07) | 3 |
| R-WEAK | 7 (0.14 / 0.05) | 8 |
| unclassified / needs review | 6 (0.12 / 0.13) | - |

precision: 276 failures

| class | primary: count (share / \|s(4)\|-weighted share) | carries the flag |
|---|---|---|
| P-SAT | 0 (0.00 / 0.00) | 0 |
| P-PATCH | 18 (0.07 / 0.03) | 18 |
| P-FAR | 39 (0.14 / 0.13) | 40 |
| P-SEAM | 48 (0.17 / 0.21) | 58 |
| P-COLOURBLIND | 69 (0.25 / 0.32) | 117 |
| P-DARK | 5 (0.02 / 0.02) | 10 |
| P-GATING | 24 (0.09 / 0.10) | 35 |
| P-OFFSET | 26 (0.09 / 0.08) | 45 |
| unclassified / needs review | 47 (0.17 / 0.11) | - |
| flag P-LATENT | - | 134 |
| flag P-LABEL? | - | 18 |

harm now (zone rule) 88 / latent (at or near the boundary, covered by geometry) 134

## Threshold sensitivity (each threshold I set, x0.75 / x1 / x1.25; primary-class counts)

near_max is the approved 2-4 px near-boundary rule (varied 3 / 4 / 5 px). The dark-dip test has five parameters, each varied alone.

### seam: min dip depth (log) (base 0.3; values 0.225, 0.3, 0.375)

| class | dev 0.225 / 0.3 / 0.375 | held-out 0.225 / 0.3 / 0.375 |
|---|---|---|
| P-SEAM | 42 / 42 / 40 | 48 / 48 / 48 |
| P-COLOURBLIND | 23 / 23 / 24 | 69 / 69 / 69 |
| P-GATING | 19 / 19 / 20 | 24 / 24 / 24 |

### seam: depth / flank roughness (base 4; values 3, 4, 5)

| class | dev 3 / 4 / 5 | held-out 3 / 4 / 5 |
|---|---|---|
| P-SEAM | 42 / 42 / 42 | 49 / 48 / 48 |
| unclassified / needs review | 24 / 24 / 24 | 52 / 53 / 53 |

### seam: max width (px) (base 6; values 4.5, 6, 7.5)

| class | dev 4.5 / 6 / 7.5 | held-out 4.5 / 6 / 7.5 |
|---|---|---|
| P-SEAM | 33 / 42 / 44 | 46 / 48 / 51 |
| P-COLOURBLIND | 23 / 23 / 23 | 70 / 69 / 69 |
| P-DARK | 11 / 10 / 9 | 5 / 5 / 5 |
| P-GATING | 25 / 19 / 18 | 25 / 24 / 23 |
| P-OFFSET | 17 / 16 / 16 | 26 / 26 / 25 |
| unclassified / needs review | 25 / 24 / 24 | 53 / 53 / 52 |

### seam: step - material to dip edge (px) (base 3; values 2.25, 3, 3.75)

| class | dev 2.25 / 3 / 3.75 | held-out 2.25 / 3 / 3.75 |
|---|---|---|
| P-SEAM | 39 / 42 / 44 | 45 / 48 / 50 |
| P-COLOURBLIND | 23 / 23 / 23 | 70 / 69 / 69 |
| P-GATING | 20 / 19 / 19 | 24 / 24 / 24 |
| P-OFFSET | 18 / 16 / 16 | 26 / 26 / 26 |
| unclassified / needs review | 24 / 24 / 22 | 55 / 53 / 51 |

### seam: below both sides (log) (base 0.3; values 0.225, 0.3, 0.375)

| class | dev 0.225 / 0.3 / 0.375 | held-out 0.225 / 0.3 / 0.375 |
|---|---|---|
| P-SEAM | 46 / 42 / 36 | 54 / 48 / 44 |
| P-COLOURBLIND | 23 / 23 / 24 | 65 / 69 / 70 |
| P-DARK | 10 / 10 / 11 | 5 / 5 / 5 |
| P-GATING | 17 / 19 / 21 | 23 / 24 / 25 |
| P-OFFSET | 14 / 16 / 17 | 26 / 26 / 27 |
| unclassified / needs review | 24 / 24 / 25 | 52 / 53 / 54 |

### P-SAT: min valid fraction (base 0.5; values 0.375, 0.5, 0.625)

No class count changes on either set.

### thin: ratio guard on the fitted width (base 0.6; values 0.45, 0.6, 0.75)

| class | dev 0.45 / 0.6 / 0.75 | held-out 0.45 / 0.6 / 0.75 |
|---|---|---|
| R-THIN | 11 / 12 / 12 | 24 / 26 / 27 |
| R-OFFSET | 1 / 1 / 1 | 4 / 2 / 2 |
| R-WEAK | 2 / 2 / 2 | 7 / 7 / 6 |
| P-GATING | 19 / 19 / 19 | 23 / 24 / 24 |
| unclassified / needs review | 25 / 24 / 24 | 54 / 53 / 53 |

### LABEL?: reference band (x/÷) (base 1.5; values 1.375, 1.5, 1.625)

| class | dev 1.375 / 1.5 / 1.625 | held-out 1.375 / 1.5 / 1.625 |
|---|---|---|
| flag P-LABEL? | 1 / 5 / 7 | 10 / 18 / 26 |

### near boundary: max |ds| (px) (base 4; values 3, 4, 5)

| class | dev 3 / 4 / 5 | held-out 3 / 4 / 5 |
|---|---|---|
| P-COLOURBLIND | 22 / 23 / 23 | 68 / 69 / 75 |
| P-DARK | 9 / 10 / 10 | 5 / 5 / 5 |
| P-GATING | 18 / 19 / 19 | 23 / 24 / 24 |
| P-OFFSET | 10 / 16 / 18 | 19 / 26 / 30 |
| unclassified / needs review | 33 / 24 / 22 | 62 / 53 / 43 |

## A2(e). Thin misses removed by subtraction: additive term vs material detector on thin bands

D_pair(S) = max(0, dperp - 0.06 |dpar|) / 0.03 from the patch medians with the best neutral S removed (log(A - S) - log(B - S), map ISD at the midpoint). 'additive explains it': D_pair(S) < lo = 2 although D_pair(0) >= lo, i.e. the chroma the material detector saw vanishes once S is removed. 'thin-band firing': chroma remains after S (D_pair(S) >= lo) or there was none to begin with, while the detector's fine D >= hi at the edge.

- **dev 084, thin** (38 misses): additive explains it 37, thin-band firing 1. Medians: D_pair(0) 10.2, D_pair(S) 0.0, fine D 6.9, coarse D 11.0, S 420.6 counts; coarse support 38/38.
- **dev 084, not thin** (9 misses): additive explains it 8, material detector fires (not thin) 1. Medians: D_pair(0) 12.6, D_pair(S) 0.0, fine D 14.8, coarse D 10.8, S 236.1 counts; coarse support 9/9.
- **dev other images** (12 misses): material detector fires (not thin) 11, additive explains it 1. Medians: D_pair(0) 15.0, D_pair(S) 15.6, fine D 13.9, coarse D 14.2, S 759.2 counts; coarse support 12/12.
- **held-out** (13 misses): material detector fires (not thin) 6, other 3, additive explains it 2, thin-band firing 2. Medians: D_pair(0) 4.1, D_pair(S) 2.6, fine D 4.6, coarse D 4.0, S 677.1 counts; coarse support 13/13.

| set | image | t | thin | w (px) | S | D_pair(0) | D_pair(S) | fine D | coarse D | support | class | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | taiwei_cui_075 | 1794177217055 | False | 31.8 | 0 | 15.0 | 15.0 | 13.4 | 14.1 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_075 | 1794177231413 | False | 27.8 | 0 | 16.3 | 16.3 | 14.4 | 16.0 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_075 | 1794177222857 | False | 23.5 | 134 | 21.2 | 22.7 | 19.2 | 20.8 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_075 | 1794177229527 | False | 25.3 | 732 | 22.4 | 33.6 | 19.1 | 19.8 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_075 | 1794177245202 | False | 17.4 | 844 | 19.2 | 28.3 | 17.3 | 20.7 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_079 | 1794167053496 | False | 23.0 | 786 | 5.8 | 2.6 | 4.5 | 4.8 | True | R-ISD | material detector fires (not thin) |
| dev | taiwei_cui_079 | 1794167065411 | False | 24.0 | 805 | 5.0 | 4.3 | 5.7 | 4.9 | True | R-ISD | material detector fires (not thin) |
| dev | taiwei_cui_083 | 1794168811854 | False | 34.8 | 0 | 4.5 | 4.5 | 6.5 | 4.0 | True | R-ISD | material detector fires (not thin) |
| dev | taiwei_cui_083 | 1794169236848 | False | 26.9 | 6798 | 11.9 | 18.8 | 9.6 | 9.2 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_084 | 1794169744604 | False | 18.1 | 0 | 4.8 | 4.8 | 6.2 | 4.1 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_084 | 1794169586352 | False | 18.6 | 146 | 2.3 | 0.0 | 7.1 | 3.1 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169421379 | False | 39.4 | 236 | 11.4 | 0.0 | 14.8 | 11.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169419778 | False | 15.2 | 350 | 11.5 | 0.0 | 8.5 | 4.1 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169423245 | False | 33.0 | 199 | 14.9 | 0.0 | 17.5 | 10.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169429108 | False | 134.0 | 241 | 18.0 | 0.0 | 15.6 | 15.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169427386 | False | 26.8 | 156 | 12.6 | 0.0 | 24.4 | 20.6 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169433508 | False | 134.0 | 257 | 17.1 | 0.0 | 15.8 | 14.1 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169794833 | True | 4.6 | 415 | 10.0 | 0.0 | 5.8 | 9.9 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169793708 | True | 4.5 | 508 | 12.3 | 0.0 | 7.4 | 9.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169786857 | True | 4.9 | 474 | 10.3 | 0.0 | 5.5 | 11.4 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169773634 | True | 4.7 | 370 | 14.2 | 0.0 | 9.3 | 11.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169792460 | True | 4.7 | 413 | 10.5 | 0.0 | 6.9 | 12.7 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169819749 | True | 4.1 | 504 | 10.7 | 0.0 | 10.9 | 10.4 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169761044 | True | 5.7 | 409 | 19.0 | 0.0 | 18.5 | 9.7 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169779869 | True | 4.2 | 331 | 8.3 | 0.0 | 5.0 | 10.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169796597 | True | 4.5 | 466 | 10.3 | 0.0 | 8.9 | 12.9 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169764230 | True | 5.3 | 344 | 16.8 | 0.0 | 19.9 | 11.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169667693 | True | 5.7 | 204 | 0.8 | 0.0 | 5.2 | 5.7 | True | R-ADD | thin-band firing |
| dev | taiwei_cui_084 | 1794169802273 | True | 4.3 | 427 | 7.8 | 0.0 | 6.3 | 13.2 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169763069 | True | 5.5 | 401 | 18.3 | 0.0 | 23.7 | 12.1 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169956875 | True | 3.4 | 391 | 5.8 | 0.0 | 5.7 | 8.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169818492 | True | 3.8 | 620 | 14.2 | 0.0 | 9.9 | 10.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169814016 | True | 3.8 | 459 | 8.6 | 0.0 | 4.8 | 11.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169772314 | True | 4.3 | 323 | 11.8 | 0.0 | 10.3 | 11.3 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169812827 | True | 3.4 | 399 | 6.8 | 0.0 | 7.0 | 11.2 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169811314 | True | 3.5 | 486 | 9.1 | 0.0 | 9.2 | 10.9 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169804036 | True | 3.9 | 502 | 9.7 | 0.0 | 6.3 | 13.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169815178 | True | 3.7 | 584 | 11.2 | 0.0 | 9.4 | 12.1 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169816281 | True | 3.7 | 408 | 7.0 | 0.0 | 8.0 | 13.6 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169805998 | True | 3.5 | 486 | 10.2 | 0.0 | 9.2 | 13.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169770692 | True | 4.4 | 307 | 12.3 | 0.0 | 13.9 | 12.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169785545 | True | 4.1 | 443 | 11.7 | 0.0 | 5.2 | 10.7 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169936303 | True | 3.4 | 344 | 5.4 | 0.0 | 5.7 | 11.3 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169954573 | True | 3.3 | 377 | 7.0 | 0.0 | 6.7 | 10.4 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169817376 | True | 3.6 | 477 | 10.1 | 0.0 | 4.9 | 12.6 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794170002574 | True | 3.9 | 866 | 16.1 | 0.0 | 13.1 | 6.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169932908 | True | 3.4 | 358 | 6.1 | 0.0 | 4.9 | 10.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794170028069 | True | 3.7 | 1278 | 19.0 | 0.0 | 6.0 | 6.0 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169778074 | True | 4.0 | 371 | 9.5 | 0.0 | 10.4 | 11.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169967912 | True | 2.9 | 357 | 5.4 | 0.0 | 4.4 | 7.8 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169768802 | True | 4.2 | 290 | 11.7 | 0.0 | 14.5 | 12.9 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169958666 | True | 3.4 | 876 | 15.0 | 0.0 | 5.0 | 8.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794170036795 | True | 3.5 | 1274 | 19.4 | 0.0 | 6.0 | 6.6 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169797794 | True | 3.5 | 463 | 10.0 | 0.0 | 8.2 | 14.2 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794169992807 | True | 3.2 | 511 | 5.9 | 0.0 | 5.7 | 6.5 | True | R-ADD | additive explains it |
| dev | taiwei_cui_084 | 1794170009182 | False | 4.0 | 1317 | 16.6 | 0.0 | 9.0 | 5.9 | True | R-ADD | additive explains it |
| dev | taiwei_cui_088 | 1794170653718 | False | 23.3 | 1247 | 15.0 | 0.0 | 17.0 | 14.3 | True | R-COINC | additive explains it |
| dev | taiwei_cui_088 | 1794170639989 | False | 26.1 | 1469 | 10.3 | 3.3 | 12.3 | 12.4 | True | R-COINC | material detector fires (not thin) |
| dev | taiwei_cui_088 | 1794170636249 | False | 26.0 | 0 | 18.5 | 18.5 | 18.9 | 15.8 | True | R-COINC | material detector fires (not thin) |
| heldout | acharya_mrudula_103 | 1794269314796 | False | 134.0 | 1245 | 0.3 | 0.0 | 2.3 | 2.7 | True | unclassified / needs review | other |
| heldout | amir_adnan_096 | 1794284553077 | True | n/a | 35768 | 0.2 | 0.2 | 5.1 | 4.1 | True | R-COINC | thin-band firing |
| heldout | amir_adnan_096 | 1794284551747 | False | 126.2 | 0 | 0.0 | 0.0 | 4.6 | 4.0 | True | R-COINC | material detector fires (not thin) |
| heldout | amir_adnan_096 | 1794284554159 | True | n/a | 38525 | 0.5 | 4.9 | 4.1 | 3.9 | True | R-COINC | thin-band firing |
| heldout | baskar_akilan_068 | 1794268341663 | False | 134.0 | 0 | 15.4 | 15.4 | 11.9 | 11.9 | True | R-COINC | material detector fires (not thin) |
| heldout | gade_surabhi_003 | 1794272786982 | False | 18.2 | 2561 | 8.2 | 0.0 | 6.3 | 4.6 | True | R-ADD | additive explains it |
| heldout | gade_surabhi_003 | 1794272752785 | False | 13.4 | 2742 | 8.6 | 0.0 | 10.6 | 6.5 | True | R-ADD | additive explains it |
| heldout | gade_surabhi_046 | 1794272124937 | False | 10.6 | 0 | 25.7 | 25.7 | 4.4 | 8.5 | True | unclassified / needs review | material detector fires (not thin) |
| heldout | visaria_keval_017 | 1794282202931 | False | 16.6 | 677 | 4.1 | 4.2 | 4.2 | 4.0 | True | unclassified / needs review | material detector fires (not thin) |
| heldout | visaria_keval_017 | 1794282378136 | False | 10.8 | 446 | 9.2 | 10.3 | 8.8 | 8.3 | True | unclassified / needs review | material detector fires (not thin) |
| heldout | visaria_keval_017 | 1794281887035 | False | 24.1 | 718 | 1.8 | 0.0 | 4.7 | 2.7 | True | R-ADD | material detector fires (not thin) |
| heldout | visaria_keval_017 | 1794281873951 | False | 20.0 | 635 | 3.5 | 2.6 | 1.4 | 3.7 | True | R-ISD | other |
| heldout | visaria_keval_076 | 1794270577388 | False | 132.2 | 0 | 6.6 | 6.6 | 2.7 | 3.8 | True | R-ISD | other |
