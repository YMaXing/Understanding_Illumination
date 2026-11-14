# Study 3, item 3: arm B mechanism trace (chromatic misses: confused m pairs with chroma evidence present)

Automatic, per case, from the frozen material detector's own stages (walkthrough cache, which reproduces the detector bit-exactly). Definitions: `precision_char.py` (`lost_stage`, `groove_in_windows`). Fine / coarse strength: max over the edge zone (located edge ± 2 px along the segment, 1 px band) and at the step − material pixel linked to the pair (item 4's link). NMS displacement: distance from the located edge point to the nearest fine NMS peak above lo. Offset: step − material pixels at the boundary to the nearest material edge (desc mat_offset). **Anchors are excluded** from every count and share (owner, 2026-11-13; they are listed separately in `anchors.md`).

## (a) all arm B cases

### dev (discovery) (127 cases; harmful 41)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 69 | 16 | 53 | 0.52 | 15.6 / 3.3 | 8.4 / 3.4 | 0.7 | 3.2 |
| hysteresis (coarse) | 37 | 11 | 26 | 0.33 | 11.8 / 7.9 | 2.7 / 2.3 | 0.5 | 11.0 |
| coarse gating | 15 | 10 | 5 | 0.11 | 5.2 / 3.8 | 2.0 / 1.7 | 0.9 | 7.0 |
| min length (fine) | 6 | 4 | 2 | 0.04 | 8.1 / 7.2 | 3.6 / 3.0 | 0.4 | 4.4 |

Grooves: 39 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 98 / 123, coarse 96 / 123; among groove-flagged cases: fine 30 / 39, coarse 25 / 39.

### the 15 (confirmation) (93 cases; harmful 44)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 59 | 28 | 31 | 0.60 | 10.6 / 3.2 | 7.0 / 4.2 | 0.8 | 3.2 |
| coarse gating | 14 | 7 | 7 | 0.15 | 6.3 / 3.4 | 1.7 / 1.5 | 1.0 | 18.8 |
| hysteresis (coarse) | 8 | 4 | 4 | 0.10 | 4.7 / 3.0 | 2.5 / 2.1 | 1.0 | 15.8 |
| min length (fine) | 8 | 3 | 5 | 0.09 | 11.6 / 9.5 | 3.2 / 2.6 | 0.8 | 5.2 |
| min length (coarse) | 3 | 1 | 2 | 0.05 | 12.5 / 8.6 | 8.3 / 8.8 | 1.0 | 8.9 |
| NMS displaced | 1 | 1 | 0 | 0.02 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 19 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 68 / 91, coarse 72 / 91; among groove-flagged cases: fine 13 / 19, coarse 13 / 19.

### pooled (220 cases; harmful 85)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 128 | 44 | 84 | 0.56 | 13.8 / 3.3 | 7.1 / 3.7 | 0.7 | 3.2 |
| hysteresis (coarse) | 45 | 15 | 30 | 0.22 | 9.1 / 7.1 | 2.6 / 2.3 | 0.6 | 11.0 |
| coarse gating | 29 | 17 | 12 | 0.13 | 5.4 / 3.4 | 1.8 / 1.6 | 1.0 | 10.8 |
| min length (fine) | 14 | 7 | 7 | 0.07 | 8.7 / 7.8 | 3.2 / 2.8 | 0.7 | 5.2 |
| min length (coarse) | 3 | 1 | 2 | 0.02 | 12.5 / 8.6 | 8.3 / 8.8 | 1.0 | 8.9 |
| NMS displaced | 1 | 1 | 0 | 0.01 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 58 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 166 / 214, coarse 168 / 214; among groove-flagged cases: fine 43 / 58, coarse 38 / 58.

## (b) without the nearest-step-pixel (on-segment) linkages

### dev (discovery) (77 cases; harmful 34)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| hysteresis (coarse) | 33 | 11 | 22 | 0.47 | 12.2 / 8.9 | 2.6 / 2.4 | 0.5 | 9.2 |
| subtraction offset > 2 px | 26 | 10 | 16 | 0.31 | 12.9 / 4.7 | 6.6 / 5.4 | 0.7 | 2.8 |
| coarse gating | 13 | 10 | 3 | 0.15 | 5.2 / 3.8 | 2.0 / 1.7 | 0.8 | 7.0 |
| min length (fine) | 5 | 3 | 2 | 0.06 | 8.3 / 8.3 | 3.9 / 3.1 | 0.4 | 3.0 |

Grooves: 28 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 60 / 76, coarse 61 / 76; among groove-flagged cases: fine 20 / 28, coarse 16 / 28.

### the 15 (confirmation) (55 cases; harmful 32)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 26 | 17 | 9 | 0.47 | 13.5 / 6.4 | 8.9 / 7.0 | 1.0 | 2.2 |
| coarse gating | 11 | 6 | 5 | 0.20 | 8.9 / 5.9 | 1.8 / 1.6 | 1.0 | 19.7 |
| min length (fine) | 8 | 3 | 5 | 0.13 | 11.6 / 9.5 | 3.2 / 2.6 | 0.8 | 5.2 |
| hysteresis (coarse) | 7 | 4 | 3 | 0.13 | 4.1 / 3.2 | 2.6 / 2.5 | 1.0 | 20.6 |
| min length (coarse) | 2 | 1 | 1 | 0.04 | 20.4 / 15.5 | 9.2 / 7.7 | 1.2 | 9.9 |
| NMS displaced | 1 | 1 | 0 | 0.02 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 11 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 38 / 54, coarse 43 / 54; among groove-flagged cases: fine 6 / 11, coarse 5 / 11.

### pooled (132 cases; harmful 66)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 52 | 27 | 25 | 0.39 | 12.9 / 6.0 | 8.0 / 6.1 | 0.8 | 2.2 |
| hysteresis (coarse) | 40 | 15 | 25 | 0.31 | 9.8 / 7.7 | 2.6 / 2.5 | 0.5 | 10.2 |
| coarse gating | 24 | 16 | 8 | 0.17 | 6.6 / 4.5 | 1.9 / 1.6 | 1.0 | 10.1 |
| min length (fine) | 13 | 6 | 7 | 0.10 | 9.0 / 8.3 | 3.3 / 2.9 | 0.6 | 5.1 |
| min length (coarse) | 2 | 1 | 1 | 0.02 | 20.4 / 15.5 | 9.2 / 7.7 | 1.2 | 9.9 |
| NMS displaced | 1 | 1 | 0 | 0.01 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 39 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 98 / 130, coarse 104 / 130; among groove-flagged cases: fine 26 / 39, coarse 21 / 39.

## (c) without P-PATCH and P-REMOTE (primary class)

### dev (discovery) (96 cases; harmful 36)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 45 | 13 | 32 | 0.45 | 16.3 / 3.7 | 11.4 / 4.8 | 0.7 | 3.0 |
| hysteresis (coarse) | 32 | 10 | 22 | 0.37 | 11.5 / 8.5 | 2.7 / 2.5 | 0.5 | 9.3 |
| coarse gating | 14 | 10 | 4 | 0.13 | 4.9 / 3.6 | 2.2 / 1.7 | 0.8 | 6.7 |
| min length (fine) | 5 | 3 | 2 | 0.05 | 8.3 / 8.3 | 3.9 / 3.1 | 0.4 | 3.0 |

Grooves: 32 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 74 / 94, coarse 74 / 94; among groove-flagged cases: fine 25 / 32, coarse 21 / 32.

### the 15 (confirmation) (77 cases; harmful 40)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 44 | 24 | 20 | 0.55 | 10.3 / 3.6 | 6.9 / 4.8 | 0.9 | 2.9 |
| coarse gating | 14 | 7 | 7 | 0.17 | 6.3 / 3.4 | 1.7 / 1.5 | 1.0 | 18.8 |
| min length (fine) | 8 | 3 | 5 | 0.10 | 11.6 / 9.5 | 3.2 / 2.6 | 0.8 | 5.2 |
| hysteresis (coarse) | 7 | 4 | 3 | 0.10 | 4.1 / 3.2 | 2.6 / 2.5 | 1.0 | 20.6 |
| min length (coarse) | 3 | 1 | 2 | 0.06 | 12.5 / 8.6 | 8.3 / 8.8 | 1.0 | 8.9 |
| NMS displaced | 1 | 1 | 0 | 0.02 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 17 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 54 / 75, coarse 58 / 75; among groove-flagged cases: fine 11 / 17, coarse 11 / 17.

### pooled (173 cases; harmful 76)

| stage | cases | harmful | latent | share (\|s\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |
|---|---|---|---|---|---|---|---|---|
| subtraction offset > 2 px | 89 | 37 | 52 | 0.50 | 13.3 / 3.7 | 7.3 / 4.8 | 0.8 | 3.0 |
| hysteresis (coarse) | 39 | 14 | 25 | 0.24 | 9.1 / 7.5 | 2.7 / 2.5 | 0.6 | 11.0 |
| coarse gating | 28 | 17 | 11 | 0.15 | 5.3 / 3.4 | 1.9 / 1.6 | 1.0 | 10.9 |
| min length (fine) | 13 | 6 | 7 | 0.08 | 9.0 / 8.3 | 3.3 / 2.9 | 0.6 | 5.1 |
| min length (coarse) | 3 | 1 | 2 | 0.03 | 12.5 / 8.6 | 8.3 / 8.8 | 1.0 | 8.9 |
| NMS displaced | 1 | 1 | 0 | 0.01 | 2.7 / 1.2 | 3.6 / 3.6 | 3.8 | 17.9 |

Grooves: 49 cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): fine 128 / 169, coarse 132 / 169; among groove-flagged cases: fine 36 / 49, coarse 32 / 49.

## Does the 'subtraction offset > 2 px' share change? (|s|-weighted share of the subset's cases)

| subset | dev | the 15 | pooled |
|---|---|---|---|
| (a) all arm B cases | 0.52 (127) | 0.60 (93) | 0.56 (220) |
| (b) without the nearest-step-pixel (on-segment) linkages | 0.31 (77) | 0.47 (55) | 0.39 (132) |
| (c) without P-PATCH and P-REMOTE (primary class) | 0.45 (96) | 0.55 (77) | 0.50 (173) |

## Per case (also `trace.csv`)

| set | image | pair | class | harm | link | stage | fine D zone / step | coarse D zone / step | fine peak | NMS disp. | offset | groove (depth, width) | groove in fine / coarse windows | pair D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | taiwei_cui_070 | 1794165888815 | P-PATCH | latent | at edge | subtraction offset > 2 px | 26.6 / 11.2 | 7.0 / 4.6 | yes | 0.1 | 3.6 | dip (0.29, 4.0) | yes / yes | 24.0 |
| dev | taiwei_cui_070 | 1794165890548 | P-PATCH | latent | on segment | subtraction offset > 2 px | 24.9 / 1.6 | 6.6 / 1.4 | yes | 1.3 | 8.5 | dip (0.32, 5.5) | yes / yes | 31.6 |
| dev | taiwei_cui_070 | 1794165897383 | P-FAR | latent | at edge | hysteresis (coarse) | 23.5 / 10.0 | 2.4 / 2.4 | yes | 0.5 | 21.6 | yes (0.74, 2.0) | no / no | 20.6 |
| dev | taiwei_cui_070 | 1794165901805 | P-PATCH | latent | at edge | hysteresis (coarse) | 16.4 / 14.8 | 2.0 / 1.2 | yes | 1.0 | 20.6 | yes (1.13, 2.5) | no / no | 16.1 |
| dev | taiwei_cui_075 | 1794166149974 | P-SEAM | harmful | on segment | subtraction offset > 2 px | 35.5 / 3.5 | 27.4 / 7.2 | yes | 0.2 | 2.8 | yes (0.76, 2.0) | yes / no | 39.3 |
| dev | taiwei_cui_075 | 1794166257969 | P-GATING | latent | at edge | hysteresis (coarse) | 28.6 / 27.3 | 3.0 / 2.9 | yes | 0.5 | 5.0 | dip (0.27, 10.0) | yes / yes | 28.6 |
| dev | taiwei_cui_075 | 1794166370214 | P-GATING | harmful | at edge | coarse gating | 18.6 / 14.8 | 3.7 / 3.2 | yes | 0.5 | 6.0 | dip (0.07, 9.5) | yes / yes | 16.5 |
| dev | taiwei_cui_075 | 1794166372733 | P-GATING | harmful | at edge | hysteresis (coarse) | 9.1 / 9.1 | 2.9 / 2.8 | yes | 0.0 | 7.1 | dip (0.02, 1.0) | no / yes | 9.2 |
| dev | taiwei_cui_075 | 1794171588342 | P-SEAM | harmful | at edge | coarse gating | 5.2 / 3.3 | 1.1 / 0.8 | yes | 0.7 | 6.4 | yes (0.75, 2.0) | yes / no | 4.1 |
| dev | taiwei_cui_075 | 1794171590032 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 7.4 / 5.4 | 5.4 / 5.4 | yes | 1.4 | 2.8 | yes (0.39, 1.0) | no / no | 5.9 |
| dev | taiwei_cui_075 | 1794171594657 | P-SEAM | latent | on segment | subtraction offset > 2 px | 38.3 / 8.3 | 10.2 / 2.0 | yes | 0.6 | 5.0 | yes (0.43, 3.0) | yes / yes | 33.2 |
| dev | taiwei_cui_075 | 1794171597688 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 36.6 / 18.1 | 19.3 / 6.3 | yes | 1.1 | 2.8 | yes (1.17, 2.0) | no / no | 45.6 |
| dev | taiwei_cui_075 | 1794171599081 | P-PATCH | latent | on segment | subtraction offset > 2 px | 39.5 / 4.5 | 18.7 / 2.8 | yes | 0.2 | 3.2 | yes (0.75, 1.5) | no / no | 45.2 |
| dev | taiwei_cui_075 | 1794171604100 | P-OFFSET | latent | at edge | min length (fine) | 13.6 / 9.0 | 2.7 / 2.5 | yes | 0.3 | 2.2 | – | – / – | 12.2 |
| dev | taiwei_cui_075 | 1794171624864 | P-PATCH | latent | on segment | subtraction offset > 2 px | 10.5 / 1.5 | 12.2 / 1.5 | yes | 1.3 | 5.1 | dip (0.51, 2.5) | yes / yes | 13.4 |
| dev | taiwei_cui_075 | 1794171635191 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 7.9 / 4.2 | 5.5 / 5.5 | yes | 1.0 | 3.0 | dip (0.06, 5.5) | yes / yes | 8.8 |
| dev | taiwei_cui_075 | 1794171636853 | P-SEAM | harmful | at edge | coarse gating | 17.8 / 2.2 | 2.4 / 0.9 | yes | 1.8 | 7.0 | yes (2.22, 6.0) | yes / yes | 7.8 |
| dev | taiwei_cui_075 | 1794171638908 | P-GATING | harmful | at edge | hysteresis (coarse) | 18.1 / 5.5 | 2.8 / 1.7 | yes | 1.0 | 29.7 | dip (2.21, 8.5) | yes / yes | 16.9 |
| dev | taiwei_cui_075 | 1794171641006 | P-SAT | harmful | at edge | hysteresis (coarse) | 8.2 / 8.2 | 2.7 / 2.0 | yes | 0.5 | 15.6 | dip (0.10, 2.0) | no / yes | 6.2 |
| dev | taiwei_cui_075 | 1794171642560 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 20.0 / 2.5 | 4.9 / 1.8 | yes | 0.9 | 6.0 | dip (0.05, 2.0) | yes / no | 5.8 |
| dev | taiwei_cui_075 | 1794171646951 | unclassified / needs review | harmful | on segment | subtraction offset > 2 px | 16.6 / 3.7 | 11.9 / 5.2 | yes | 0.5 | 5.0 | dip (0.73, 4.0) | yes / yes | 11.4 |
| dev | taiwei_cui_075 | 1794171649570 | P-SEAM | harmful | on segment | subtraction offset > 2 px | 14.5 / 2.4 | 7.3 / 2.7 | yes | 0.6 | 8.0 | yes (0.47, 5.5) | yes / yes | 11.2 |
| dev | taiwei_cui_075 | 1794171651044 | P-SEAM | latent | on segment | subtraction offset > 2 px | 12.8 / 4.0 | 4.1 / 3.4 | yes | 1.0 | 3.6 | yes (0.69, 3.5) | yes / yes | 10.0 |
| dev | taiwei_cui_076 | 1794166762743 | P-DARK | latent | at edge | subtraction offset > 2 px | 19.9 / 6.7 | 5.2 / 2.7 | yes | 1.0 | 3.0 | dip (0.56, 5.5) | yes / yes | 134.6 |
| dev | taiwei_cui_076 | 1794171670820 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 17.2 / 2.1 | 11.4 / 7.1 | yes | 0.5 | 2.8 | yes (0.95, 2.5) | no / no | 29.9 |
| dev | taiwei_cui_079 | 1794167278417 | P-SEAM | harmful | at edge | hysteresis (coarse) | 6.0 / 0.7 | 2.2 / 0.6 | yes | 0.5 | 36.8 | yes (0.87, 3.0) | no / no | 43.8 |
| dev | taiwei_cui_079 | 1794167293648 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 4.1 / 4.1 | 3.8 / 2.8 | yes | 0.8 | 2.2 | dip (1.14, 3.0) | yes / yes | 20.0 |
| dev | taiwei_cui_079 | 1794167346522 | P-SEAM | harmful | at edge | coarse gating | 2.6 / 5.1 | 1.8 / 1.7 | yes | 1.7 | 4.2 | yes (1.11, 5.0) | yes / yes | 9.2 |
| dev | taiwei_cui_079 | 1794167356478 | P-DARK | latent | at edge | hysteresis (coarse) | 8.9 / 7.1 | 1.9 / 1.9 | yes | 0.4 | 8.2 | dip (0.82, 2.5) | yes / yes | 15.3 |
| dev | taiwei_cui_079 | 1794167361215 | P-FAR | latent | on segment | subtraction offset > 2 px | 27.4 / 2.7 | 6.0 / 3.1 | yes | 1.3 | 4.2 | yes (1.27, 6.0) | yes / yes | 32.0 |
| dev | taiwei_cui_079 | 1794167364418 | P-FAR | harmful | at edge | min length (fine) | 13.2 / 11.7 | 3.3 / 2.9 | yes | 0.7 | 2.2 | dip (0.11, 5.5) | yes / yes | 29.4 |
| dev | taiwei_cui_080 | 1794167556570 | P-PARALLEL | harmful | at edge | subtraction offset > 2 px | 6.8 / 7.3 | 8.4 / 8.0 | yes | 0.8 | 7.0 | dip (0.59, 9.5) | yes / yes | 36.3 |
| dev | taiwei_cui_080 | 1794167662474 | P-DARK | latent | at edge | subtraction offset > 2 px | 12.0 / 5.0 | 5.1 / 3.7 | yes | 0.5 | 2.2 | dip (0.23, 2.5) | no / no | 11.7 |
| dev | taiwei_cui_082 | 1794168263346 | P-DARK | harmful | at edge | hysteresis (coarse) | 7.9 / 7.9 | 1.3 / 1.2 | yes | 0.7 | 27.7 | dip (0.02, 1.0) | no / yes | 5.0 |
| dev | taiwei_cui_083 | 1794168490277 | P-PATCH | harmful | on segment | subtraction offset > 2 px | 7.6 / 1.9 | 3.6 / 1.3 | yes | 1.3 | 4.2 | dip (0.08, 1.5) | yes / yes | 6.0 |
| dev | taiwei_cui_083 | 1794168502679 | P-SCALE? | harmful | at edge | coarse gating | 2.2 / 3.3 | 3.0 / 3.3 | yes | 1.4 | 28.3 | dip (0.91, 2.0) | yes / yes | 5.5 |
| dev | taiwei_cui_083 | 1794168504760 | P-GATING | latent | at edge | hysteresis (coarse) | 5.5 / 5.1 | 3.3 / 3.3 | yes | 1.1 | 15.0 | dip (0.75, 2.5) | yes / no | 11.0 |
| dev | taiwei_cui_083 | 1794168508809 | P-PATCH | harmful | at edge | hysteresis (coarse) | 33.3 / 7.2 | 2.3 / 0.9 | yes | 0.0 | 3.2 | yes (2.34, 4.5) | yes / yes | 35.1 |
| dev | taiwei_cui_083 | 1794168519614 | unclassified / needs review | harmful | on segment | subtraction offset > 2 px | 8.7 / 5.6 | 3.7 / 1.9 | yes | 1.0 | 3.2 | dip (0.81, 2.0) | yes / yes | 22.5 |
| dev | taiwei_cui_083 | 1794168685850 | unclassified / needs review | harmful | at edge | min length (fine) | 8.3 / 8.3 | 4.3 / 4.3 | yes | 0.2 | 10.0 | dip (0.09, 2.0) | yes / yes | 9.8 |
| dev | taiwei_cui_083 | 1794169171858 | P-PATCH | latent | on segment | hysteresis (coarse) | 5.2 / 0.9 | 2.8 / 1.0 | yes | 1.6 | 42.5 | dip (1.02, 2.5) | yes / yes | 4.1 |
| dev | taiwei_cui_083 | 1794169193600 | P-GATING | harmful | at edge | coarse gating | 4.1 / 3.8 | 0.8 / 0.7 | yes | 0.7 | 29.0 | dip (0.76, 6.0) | yes / yes | 6.7 |
| dev | taiwei_cui_083 | 1794169255438 | P-OFFSET | latent | at edge | min length (fine) | 8.0 / 4.4 | 5.2 / 5.4 | yes | 0.4 | 3.0 | dip (0.40, 2.0) | yes / yes | 7.3 |
| dev | taiwei_cui_083 | 1794169275043 | P-GATING | latent | at edge | hysteresis (coarse) | 12.2 / 6.3 | 2.9 / 2.9 | yes | 0.6 | 9.2 | dip (1.43, 7.0) | yes / yes | 30.2 |
| dev | taiwei_cui_083 | 1794169293096 | P-FAR | latent | at edge | hysteresis (coarse) | 10.1 / 6.3 | 2.6 / 2.4 | yes | 0.5 | 5.8 | dip (0.55, 1.5) | yes / yes | 8.5 |
| dev | taiwei_cui_083 | 1794169308487 | P-FAR | latent | at edge | subtraction offset > 2 px | 11.5 / 11.5 | 2.6 / 2.3 | yes | 0.9 | 3.0 | dip (0.48, 3.5) | yes / yes | 7.6 |
| dev | taiwei_cui_083 | 1794169320892 | P-FAR | latent | at edge | hysteresis (coarse) | 8.6 / 7.5 | 2.6 / 2.6 | yes | 0.2 | 9.2 | dip (0.13, 2.0) | yes / yes | 6.9 |
| dev | taiwei_cui_084 | 1794169457051 | P-SCALE? | harmful | at edge | coarse gating | 2.1 / 1.9 | 1.5 / 1.1 | yes | 1.0 | 17.0 | dip (1.41, 7.0) | yes / yes | 8.1 |
| dev | taiwei_cui_084 | 1794169464527 | P-DARK | harmful | at edge | min length (fine) | 7.7 / 3.8 | 3.9 / 3.1 | yes | 0.4 | 5.8 | dip (0.84, 5.5) | yes / yes | 4.1 |
| dev | taiwei_cui_084 | 1794169477383 | P-PATCH | harmful | on segment | min length (fine) | 6.1 / 6.1 | 1.9 / 1.5 | yes | 1.0 | 16.8 | dip (1.30, 3.0) | yes / yes | 6.2 |
| dev | taiwei_cui_084 | 1794169508980 | P-PATCH | latent | on segment | subtraction offset > 2 px | 26.8 / 4.4 | 5.6 / 1.3 | yes | 0.6 | 7.8 | dip (1.18, 3.5) | yes / yes | 11.6 |
| dev | taiwei_cui_084 | 1794169513333 | P-SEAM | latent | on segment | hysteresis (coarse) | 3.8 / 1.3 | 2.8 / 1.4 | yes | 0.9 | 13.5 | yes (1.12, 3.0) | yes / yes | 19.6 |
| dev | taiwei_cui_084 | 1794169517189 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 31.2 / 1.6 | 12.5 / 2.5 | yes | 0.2 | 3.0 | dip (0.19, 1.5) | no / no | 30.6 |
| dev | taiwei_cui_084 | 1794169542419 | P-PATCH | latent | on segment | subtraction offset > 2 px | 15.5 / 1.6 | 20.0 / 2.2 | yes | 0.9 | 9.8 | dip (0.03, 1.0) | yes / yes | 32.5 |
| dev | taiwei_cui_084 | 1794169555225 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 46.1 / 0.6 | 30.8 / 2.7 | yes | 1.0 | 5.4 | dip (0.35, 6.0) | yes / yes | 43.9 |
| dev | taiwei_cui_084 | 1794169558132 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 37.2 / 1.2 | 29.8 / 3.2 | yes | 0.4 | 4.0 | dip (0.19, 2.0) | no / no | 41.1 |
| dev | taiwei_cui_084 | 1794169559743 | P-PATCH | latent | on segment | subtraction offset > 2 px | 44.3 / 1.0 | 25.0 / 2.3 | yes | 0.1 | 6.0 | dip (0.20, 3.0) | no / no | 39.4 |
| dev | taiwei_cui_084 | 1794169560986 | P-PATCH | latent | on segment | subtraction offset > 2 px | 42.2 / 1.3 | 27.1 / 3.5 | yes | 0.2 | 3.6 | dip (0.06, 3.0) | yes / yes | 42.1 |
| dev | taiwei_cui_084 | 1794169562865 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 36.6 / 1.9 | 25.2 / 4.8 | yes | 0.5 | 3.0 | dip (0.06, 5.5) | yes / yes | 38.2 |
| dev | taiwei_cui_084 | 1794169570025 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 50.1 / 2.5 | 32.3 / 7.0 | yes | 0.5 | 3.0 | dip (0.57, 5.5) | yes / yes | 47.6 |
| dev | taiwei_cui_084 | 1794169571059 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 51.4 / 2.6 | 31.1 / 6.9 | yes | 0.0 | 3.2 | dip (0.56, 6.5) | yes / yes | 50.0 |
| dev | taiwei_cui_084 | 1794169572148 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 51.7 / 3.3 | 26.2 / 8.2 | yes | 0.4 | 3.0 | dip (0.62, 4.5) | yes / yes | 50.6 |
| dev | taiwei_cui_084 | 1794169675908 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 30.7 / 1.8 | 28.3 / 3.9 | yes | 0.7 | 4.0 | dip (0.13, 10.0) | yes / yes | 36.3 |
| dev | taiwei_cui_084 | 1794169687630 | P-GATING | latent | at edge | hysteresis (coarse) | 13.9 / 12.0 | 2.7 / 2.6 | yes | 1.4 | 11.0 | dip (-0.10, 0.5) | yes / yes | 30.4 |
| dev | taiwei_cui_084 | 1794169691255 | P-PATCH | latent | on segment | subtraction offset > 2 px | 33.8 / 1.2 | 22.2 / 3.8 | yes | 1.1 | 4.0 | dip (0.10, 2.0) | yes / no | 31.0 |
| dev | taiwei_cui_084 | 1794169692183 | P-PATCH | latent | at edge | subtraction offset > 2 px | 30.8 / 2.8 | 20.6 / 7.3 | yes | 0.5 | 3.0 | dip (0.20, 13.0) | yes / yes | 29.4 |
| dev | taiwei_cui_084 | 1794169693136 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 32.0 / 2.2 | 23.4 / 7.3 | yes | 0.1 | 2.2 | dip (0.21, 12.5) | yes / yes | 27.2 |
| dev | taiwei_cui_084 | 1794169697075 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 29.7 / 5.9 | 17.8 / 9.0 | yes | 0.1 | 2.2 | dip (0.15, 12.0) | yes / yes | 28.6 |
| dev | taiwei_cui_084 | 1794169697975 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 29.1 / 9.2 | 14.0 / 10.8 | yes | 0.8 | 2.2 | dip (0.10, 10.5) | yes / yes | 26.9 |
| dev | taiwei_cui_084 | 1794169700989 | P-GATING | latent | at edge | hysteresis (coarse) | 23.8 / 9.9 | 2.6 / 2.6 | yes | 1.0 | 23.2 | dip (0.50, 3.0) | yes / yes | 69.4 |
| dev | taiwei_cui_084 | 1794169710558 | P-FAR | latent | on segment | coarse gating | 3.2 / 2.2 | 2.8 / 3.0 | yes | 1.0 | 2.2 | dip (0.47, 4.5) | yes / yes | 11.5 |
| dev | taiwei_cui_084 | 1794169722875 | P-FAR | latent | at edge | hysteresis (coarse) | 7.4 / 6.7 | 2.8 / 2.7 | yes | 0.6 | 18.9 | dip (0.36, 2.0) | yes / yes | 5.2 |
| dev | taiwei_cui_084 | 1794169726751 | P-FAR | latent | at edge | coarse gating | 3.7 / 2.4 | 1.5 / 1.3 | yes | 0.9 | 5.8 | dip (0.27, 2.0) | yes / yes | 4.9 |
| dev | taiwei_cui_084 | 1794169737716 | P-FAR | latent | at edge | hysteresis (coarse) | 17.3 / 13.2 | 2.4 / 2.3 | yes | 1.2 | 11.4 | dip (0.36, 2.0) | no / yes | 10.3 |
| dev | taiwei_cui_084 | 1794169844537 | P-PATCH | latent | on segment | subtraction offset > 2 px | 30.0 / 2.4 | 3.2 / 1.5 | yes | 0.8 | 4.0 | dip (0.46, 2.5) | no / no | 37.4 |
| dev | taiwei_cui_084 | 1794169846892 | P-PATCH | latent | at edge | subtraction offset > 2 px | 12.9 / 1.6 | 3.1 / 2.2 | yes | 0.2 | 2.2 | yes (0.39, 2.5) | yes / no | 35.6 |
| dev | taiwei_cui_084 | 1794169852922 | P-PATCH | latent | at edge | subtraction offset > 2 px | 9.7 / 9.0 | 3.2 / 3.2 | yes | 0.6 | 5.4 | yes (0.67, 4.5) | yes / yes | 9.3 |
| dev | taiwei_cui_084 | 1794169854033 | P-PATCH | latent | on segment | subtraction offset > 2 px | 25.8 / 10.4 | 3.6 / 1.4 | yes | 1.0 | 5.8 | yes (0.63, 4.5) | yes / yes | 14.8 |
| dev | taiwei_cui_084 | 1794169854933 | P-SEAM | latent | at edge | hysteresis (coarse) | 16.4 / 13.9 | 2.2 / 2.2 | yes | 0.4 | 9.4 | yes (0.67, 4.0) | yes / yes | 10.3 |
| dev | taiwei_cui_084 | 1794169868152 | P-SEAM | latent | at edge | hysteresis (coarse) | 32.2 / 16.6 | 3.7 / 3.7 | yes | 1.0 | 9.1 | yes (0.50, 4.5) | yes / yes | 12.4 |
| dev | taiwei_cui_084 | 1794169871201 | P-GATING | latent | at edge | hysteresis (coarse) | 17.9 / 17.3 | 3.6 / 3.2 | yes | 1.0 | 9.0 | dip (0.56, 4.5) | yes / yes | 18.9 |
| dev | taiwei_cui_084 | 1794169888051 | P-PATCH | latent | on segment | hysteresis (coarse) | 29.8 / 3.7 | 2.0 / 0.7 | yes | 0.1 | 13.0 | – | – / – | 30.5 |
| dev | taiwei_cui_084 | 1794169899683 | P-GATING | latent | at edge | hysteresis (coarse) | 17.0 / 15.2 | 3.0 / 2.9 | yes | 0.5 | 8.0 | dip (0.46, 5.0) | yes / yes | 19.5 |
| dev | taiwei_cui_084 | 1794169901167 | P-GATING | latent | at edge | hysteresis (coarse) | 7.0 / 5.2 | 2.3 / 1.7 | yes | 0.5 | 8.0 | dip (0.57, 7.0) | yes / yes | 8.6 |
| dev | taiwei_cui_084 | 1794169902191 | P-SEAM | latent | at edge | hysteresis (coarse) | 29.6 / 29.6 | 2.8 / 2.5 | yes | 0.8 | 8.2 | yes (0.50, 4.5) | yes / yes | 14.0 |
| dev | taiwei_cui_084 | 1794169908089 | P-SEAM | latent | at edge | hysteresis (coarse) | 19.8 / 10.0 | 2.4 / 2.3 | yes | 1.0 | 8.1 | yes (0.49, 5.5) | yes / yes | 10.8 |
| dev | taiwei_cui_084 | 1794169909882 | P-SEAM | latent | at edge | hysteresis (coarse) | 11.8 / 8.9 | 2.6 / 2.0 | yes | 0.5 | 7.1 | yes (0.61, 5.5) | yes / yes | 11.5 |
| dev | taiwei_cui_084 | 1794169911190 | P-GATING | latent | at edge | coarse gating | 15.8 / 15.6 | 2.0 / 1.7 | yes | 0.8 | 7.1 | dip (0.67, 5.5) | yes / yes | 23.9 |
| dev | taiwei_cui_084 | 1794169913553 | P-PATCH | latent | on segment | subtraction offset > 2 px | 5.8 / 3.7 | 2.5 / 1.3 | yes | 0.5 | 9.1 | dip (0.04, 2.5) | yes / yes | 8.7 |
| dev | taiwei_cui_084 | 1794169914564 | P-SEAM | latent | at edge | hysteresis (coarse) | 11.2 / 9.9 | 2.4 / 1.9 | yes | 0.5 | 7.0 | yes (0.74, 5.5) | yes / yes | 8.6 |
| dev | taiwei_cui_084 | 1794169944878 | P-PATCH | latent | on segment | coarse gating | 10.5 / 6.6 | 1.6 / 1.4 | yes | 1.0 | 10.0 | dip (0.18, 2.5) | no / no | 10.6 |
| dev | taiwei_cui_084 | 1794170017465 | P-FAR | latent | on segment | subtraction offset > 2 px | 10.0 / 2.0 | 6.1 / 3.8 | yes | 0.3 | 4.0 | – | – / – | 8.8 |
| dev | taiwei_cui_084 | 1794170021106 | P-PATCH | latent | on segment | subtraction offset > 2 px | 6.8 / 5.4 | 4.1 / 1.1 | yes | 0.1 | 7.3 | – | – / – | 6.4 |
| dev | taiwei_cui_084 | 1794170053534 | P-PATCH | latent | on segment | subtraction offset > 2 px | 8.1 / 0.7 | 3.9 / 3.1 | yes | 0.2 | 5.8 | dip (0.18, 3.0) | yes / yes | 7.8 |
| dev | taiwei_cui_088 | 1794170393499 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 4.9 / 2.0 | 1.9 / 0.6 | yes | 1.1 | 3.6 | yes (1.75, 2.5) | yes / yes | 4.4 |
| dev | taiwei_cui_088 | 1794170396599 | P-GATING | harmful | at edge | coarse gating | 4.7 / 1.9 | 1.7 / 1.6 | yes | 0.4 | 22.5 | dip (0.67, 3.0) | yes / yes | 5.7 |
| dev | taiwei_cui_088 | 1794170406186 | P-REMOTE | latent | on segment | hysteresis (coarse) | 6.4 / 2.6 | 3.3 / 0.7 | yes | 1.0 | 15.6 | dip (0.70, 4.0) | yes / yes | 6.7 |
| dev | taiwei_cui_088 | 1794170622311 | P-SEAM | latent | on segment | subtraction offset > 2 px | 9.8 / 4.0 | 15.0 / 11.7 | yes | 1.1 | 3.0 | yes (0.51, 2.5) | yes / yes | 16.6 |
| dev | taiwei_cui_088 | 1794170624313 | unclassified / needs review | latent | on segment | subtraction offset > 2 px | 19.2 / 5.8 | 21.0 / 14.4 | yes | 0.5 | 5.0 | dip (0.04, 2.0) | yes / yes | 25.5 |
| dev | taiwei_cui_088 | 1794170625327 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 21.4 / 0.8 | 22.4 / 7.4 | yes | 1.1 | 3.2 | dip (0.12, 1.0) | no / no | 22.1 |
| dev | taiwei_cui_088 | 1794170627126 | unclassified / needs review | latent | on segment | subtraction offset > 2 px | 24.8 / 3.7 | 27.2 / 2.0 | yes | 0.7 | 2.2 | dip (0.25, 2.5) | yes / yes | 22.9 |
| dev | taiwei_cui_088 | 1794170649932 | P-SEAM | latent | at edge | subtraction offset > 2 px | 16.3 / 10.1 | 9.1 / 8.0 | yes | 1.2 | 2.8 | yes (1.54, 2.0) | no / no | 17.0 |
| dev | taiwei_cui_088 | 1794170652988 | P-SEAM | latent | on segment | subtraction offset > 2 px | 15.6 / 1.9 | 15.4 / 6.6 | yes | 0.1 | 3.6 | yes (2.10, 4.0) | yes / yes | 15.3 |
| dev | taiwei_cui_088 | 1794170654926 | P-SEAM | latent | at edge | subtraction offset > 2 px | 13.3 / 6.7 | 8.4 / 5.8 | yes | 1.0 | 2.2 | yes (0.85, 1.5) | no / no | 11.8 |
| dev | taiwei_cui_088 | 1794170656619 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 12.9 / 4.5 | 6.3 / 3.4 | yes | 0.6 | 2.2 | dip (0.71, 2.5) | no / no | 5.0 |
| dev | taiwei_cui_088 | 1794170665306 | P-SEAM | latent | at edge | coarse gating | 6.8 / 6.8 | 2.6 / 2.0 | yes | 1.1 | 6.1 | yes (0.90, 5.5) | yes / yes | 15.5 |
| dev | taiwei_cui_088 | 1794170669190 | P-PATCH | latent | on segment | subtraction offset > 2 px | 7.6 / 3.2 | 6.6 / 5.2 | yes | 1.2 | 2.2 | dip (0.42, 2.0) | yes / yes | 8.3 |
| dev | taiwei_cui_088 | 1794170670127 | P-PATCH | latent | on segment | subtraction offset > 2 px | 15.0 / 1.4 | 3.9 / 2.9 | yes | 1.2 | 5.0 | dip (0.23, 1.5) | yes / yes | 11.2 |
| dev | taiwei_cui_088 | 1794170695416 | P-SEAM | latent | at edge | subtraction offset > 2 px | 10.1 / 3.8 | 14.7 / 11.8 | yes | 2.1 | 3.0 | yes (0.81, 4.0) | yes / yes | 14.6 |
| dev | taiwei_cui_088 | 1794170696445 | P-DARK | latent | on segment | subtraction offset > 2 px | 10.0 / 5.8 | 19.4 / 13.6 | yes | 0.8 | 2.2 | dip (1.00, 9.5) | yes / yes | 20.8 |
| dev | taiwei_cui_088 | 1794170702764 | P-SEAM | latent | at edge | subtraction offset > 2 px | 13.1 / 3.1 | 11.7 / 11.2 | yes | 1.8 | 2.2 | yes (1.50, 4.5) | yes / yes | 19.0 |
| dev | taiwei_cui_088 | 1794170713745 | P-PATCH | latent | on segment | subtraction offset > 2 px | 9.2 / 3.2 | 4.2 / 1.5 | yes | 1.7 | 8.5 | dip (1.84, 2.0) | yes / yes | 7.5 |
| dev | taiwei_cui_088 | 1794170761361 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 7.2 / 4.5 | 3.8 / 3.8 | yes | 0.3 | 2.2 | dip (-0.01, 0.5) | yes / yes | 6.3 |
| dev | taiwei_cui_088 | 1794170763096 | P-SEAM | harmful | at edge | coarse gating | 6.5 / 5.6 | 2.6 / 2.6 | yes | 0.0 | 4.0 | yes (0.34, 2.5) | yes / yes | 6.2 |
| dev | taiwei_cui_088 | 1794170778285 | P-SEAM | harmful | at edge | hysteresis (coarse) | 13.3 / 12.4 | 2.1 / 1.5 | yes | 0.5 | 3.2 | yes (0.66, 4.0) | yes / yes | 4.9 |
| dev | taiwei_cui_088 | 1794170779766 | P-PATCH | harmful | at edge | subtraction offset > 2 px | 9.1 / 0.4 | 4.7 / 1.9 | yes | 0.7 | 2.8 | dip (0.09, 3.5) | yes / yes | 9.2 |
| dev | taiwei_cui_088 | 1794170781243 | P-PATCH | harmful | on segment | subtraction offset > 2 px | 9.3 / 9.5 | 4.1 / 1.9 | yes | 0.5 | 4.0 | dip (0.06, 2.0) | yes / yes | 11.2 |
| dev | taiwei_cui_088 | 1794170782232 | unclassified / needs review | harmful | at edge | coarse gating | 7.8 / 7.8 | 4.1 / 1.9 | yes | 0.4 | 9.5 | dip (0.08, 6.0) | yes / yes | 7.6 |
| dev | taiwei_cui_090 | 1794170831778 | P-GATING | harmful | at edge | hysteresis (coarse) | 4.9 / 4.9 | 2.9 / 2.9 | yes | 0.9 | 40.2 | dip (0.06, 1.0) | no / yes | 4.5 |
| dev | taiwei_cui_090 | 1794170955025 | P-GATING | latent | at edge | hysteresis (coarse) | 6.1 / 2.4 | 3.0 / 2.6 | yes | 0.6 | 8.6 | dip (0.25, 7.0) | yes / yes | 8.2 |
| dev | taiwei_cui_090 | 1794171227952 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 10.4 / 6.7 | 3.6 / 3.1 | yes | 0.7 | 2.2 | yes (0.97, 2.5) | yes / no | 14.0 |
| dev | taiwei_cui_090 | 1794171231516 | P-PATCH | latent | on segment | subtraction offset > 2 px | 16.3 / 4.1 | 10.4 / 4.1 | yes | 0.5 | 5.0 | yes (1.11, 5.5) | yes / yes | 26.3 |
| dev | taiwei_cui_090 | 1794171244017 | P-SCALE? | harmful | at edge | hysteresis (coarse) | 3.6 / 3.4 | 3.5 / 2.6 | yes | 0.4 | 101.0 | dip (0.45, 1.5) | no / yes | 14.7 |
| dev | taiwei_cui_090 | 1794171246797 | P-GATING | harmful | at edge | hysteresis (coarse) | 7.3 / 6.6 | 3.3 / 3.2 | yes | 0.4 | 38.6 | dip (0.40, 7.0) | yes / yes | 8.8 |
| dev | taiwei_cui_090 | 1794171259209 | P-FAR | harmful | at edge | hysteresis (coarse) | 13.0 / 12.3 | 2.0 / 1.7 | yes | 0.3 | 11.3 | yes (0.78, 3.0) | yes / no | 9.3 |
| dev | taiwei_cui_090 | 1794171268035 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 15.2 / 3.3 | 2.9 / 2.9 | yes | 0.8 | 5.4 | dip (0.31, 1.5) | no / no | 18.9 |
| dev | taiwei_cui_090 | 1794171271797 | P-FAR | latent | on segment | subtraction offset > 2 px | 11.3 / 3.2 | 4.1 / 1.8 | yes | 0.5 | 3.0 | dip (0.13, 1.0) | no / no | 15.2 |
| 15 | acharya_mrudula_039 | 1794275208193 | P-SEAM | harmful | on segment | subtraction offset > 2 px | 4.3 / 0.1 | 4.7 / 2.5 | yes | 1.7 | 5.1 | yes (1.11, 2.0) | no / yes | 4.8 |
| 15 | acharya_mrudula_039 | 1794275221456 | P-SEAM | harmful | on segment | subtraction offset > 2 px | 2.1 / 0.5 | 4.1 / 2.5 | yes | 0.2 | 7.0 | yes (1.49, 2.5) | yes / yes | 4.4 |
| 15 | acharya_mrudula_039 | 1794275249300 | P-PATCH | harmful | on segment | subtraction offset > 2 px | 4.1 / 0.7 | 2.9 / 2.3 | yes | 0.6 | 2.2 | dip (1.51, 2.5) | yes / yes | 4.0 |
| 15 | acharya_mrudula_039 | 1794275394824 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 16.3 / 12.5 | 17.3 / 16.1 | yes | 1.9 | 2.2 | dip (0.18, 2.5) | yes / yes | 17.6 |
| 15 | acharya_mrudula_039 | 1794275400878 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 12.5 / 9.7 | 16.6 / 15.1 | yes | 2.3 | 2.8 | dip (0.20, 3.5) | yes / yes | 18.5 |
| 15 | acharya_mrudula_079 | 1794271673632 | P-PATCH | latent | on segment | subtraction offset > 2 px | 50.6 / 2.2 | 9.4 / 2.2 | yes | 0.3 | 5.0 | dip (0.00, 1.0) | yes / yes | 52.2 |
| 15 | acharya_mrudula_079 | 1794271717057 | P-GATING | latent | at edge | min length (coarse) | 28.4 / 22.3 | 8.3 / 5.5 | yes | 1.0 | 8.9 | dip (0.68, 7.5) | yes / yes | 30.6 |
| 15 | acharya_mrudula_079 | 1794271718325 | unclassified / needs review | latent | on segment | subtraction offset > 2 px | 5.6 / 1.5 | 3.7 / 2.4 | yes | 1.0 | 8.2 | dip (0.58, 3.0) | no / yes | 5.5 |
| 15 | acharya_mrudula_079 | 1794271734144 | P-GATING | latent | at edge | coarse gating | 8.9 / 5.9 | 1.5 / 1.6 | yes | 0.4 | 5.8 | dip (-0.00, 0.5) | yes / yes | 5.3 |
| 15 | acharya_mrudula_079 | 1794271745664 | P-SEAM | latent | at edge | min length (fine) | 6.4 / 5.2 | 3.3 / 2.6 | yes | 0.9 | 4.1 | yes (0.80, 3.0) | yes / yes | 5.1 |
| 15 | acharya_mrudula_079 | 1794271758916 | P-GATING | harmful | at edge | coarse gating | 7.2 / 3.4 | 1.5 / 1.2 | yes | 1.1 | 8.2 | dip (1.21, 2.5) | no / yes | 8.0 |
| 15 | acharya_mrudula_079 | 1794271766215 | P-GATING | latent | at edge | coarse gating | 9.1 / 8.4 | 2.1 / 2.1 | yes | 1.0 | 21.5 | – | – / – | 6.4 |
| 15 | acharya_mrudula_079 | 1794271781848 | P-GATING | latent | at edge | coarse gating | 24.9 / 9.9 | 1.3 / 1.3 | yes | 0.2 | 44.0 | dip (1.40, 4.5) | yes / yes | 15.5 |
| 15 | acharya_mrudula_079 | 1794271814209 | P-SCALE? | latent | at edge | min length (fine) | 3.2 / 1.5 | 3.8 / 3.4 | yes | 1.2 | 9.9 | dip (0.68, 2.0) | yes / yes | 8.5 |
| 15 | acharya_mrudula_079 | 1794271828068 | P-SEAM | latent | at edge | min length (fine) | 21.6 / 14.2 | 3.2 / 3.1 | yes | 0.1 | 4.1 | yes (0.77, 2.0) | no / no | 23.0 |
| 15 | acharya_mrudula_079 | 1794271877414 | P-PATCH | latent | on segment | hysteresis (coarse) | 7.9 / 1.1 | 1.8 / 1.2 | yes | 1.0 | 6.4 | yes (0.53, 6.0) | yes / yes | 12.1 |
| 15 | acharya_mrudula_079 | 1794271914491 | P-SEAM | latent | at edge | coarse gating | 10.0 / 8.1 | 1.4 / 1.2 | yes | 1.5 | 11.0 | yes (0.91, 2.0) | yes / no | 5.9 |
| 15 | acharya_mrudula_079 | 1794271989533 | unclassified / needs review | latent | on segment | coarse gating | 4.0 / 1.1 | 2.5 / 2.3 | yes | 1.0 | 18.0 | dip (0.22, 1.5) | no / no | 4.2 |
| 15 | acharya_mrudula_079 | 1794271993340 | P-SCALE? | latent | on segment | coarse gating | 3.9 / 1.0 | 1.2 / 1.3 | yes | 1.0 | 12.0 | dip (0.01, 0.5) | no / no | 4.8 |
| 15 | acharya_mrudula_079 | 1794272003018 | P-PATCH | harmful | on segment | subtraction offset > 2 px | 10.6 / 3.3 | 9.7 / 2.8 | yes | 1.5 | 5.8 | dip (0.13, 1.0) | yes / no | 8.4 |
| 15 | acharya_mrudula_079 | 1794272003944 | P-FAR | harmful | at edge | min length (coarse) | 12.5 / 8.6 | 10.1 / 9.9 | yes | 1.5 | 10.8 | dip (0.06, 7.5) | yes / yes | 9.0 |
| 15 | acharya_mrudula_101 | 1794275911444 | P-GATING | harmful | at edge | min length (fine) | 9.0 / 7.3 | 2.6 / 1.3 | yes | 0.9 | 5.1 | dip (0.09, 4.0) | yes / yes | 7.7 |
| 15 | acharya_mrudula_101 | 1794275916639 | P-SCALE? | harmful | at edge | NMS displaced | 2.7 / 1.2 | 3.6 / 3.6 | no | 3.8 | 17.9 | dip (0.66, 7.5) | yes / yes | 7.9 |
| 15 | acharya_mrudula_101 | 1794275918504 | P-SEAM | latent | at edge | hysteresis (coarse) | 2.0 / 1.6 | 2.6 / 2.5 | yes | 1.4 | 20.6 | yes (0.86, 3.0) | yes / yes | 7.6 |
| 15 | acharya_mrudula_101 | 1794275963059 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 18.1 / 4.6 | 5.7 / 4.8 | yes | 0.4 | 2.2 | dip (0.12, 1.0) | no / no | 9.4 |
| 15 | acharya_mrudula_101 | 1794275980691 | P-PARALLEL | harmful | on segment | subtraction offset > 2 px | 7.4 / 1.2 | 4.7 / 1.5 | yes | 0.3 | 4.5 | dip (0.46, 4.5) | yes / yes | 13.5 |
| 15 | acharya_mrudula_101 | 1794276040194 | P-PATCH | latent | on segment | subtraction offset > 2 px | 15.3 / 3.7 | 11.0 / 1.0 | yes | 0.4 | 7.0 | dip (0.24, 2.5) | yes / yes | 17.4 |
| 15 | acharya_mrudula_103 | 1794269566612 | P-SCALE? | latent | at edge | hysteresis (coarse) | 3.0 / 2.9 | 1.5 / 1.6 | yes | 1.1 | 24.6 | dip (0.62, 4.0) | yes / yes | 12.0 |
| 15 | acharya_mrudula_103 | 1794269597435 | unclassified / needs review | latent | at edge | min length (fine) | 6.1 / 6.1 | 3.2 / 2.7 | yes | 0.4 | 6.1 | dip (0.17, 4.0) | yes / yes | 6.0 |
| 15 | acharya_mrudula_103 | 1794269618430 | P-PATCH | latent | on segment | subtraction offset > 2 px | 6.6 / 0.3 | 4.8 / 3.0 | yes | 0.4 | 6.0 | dip (0.08, 2.5) | no / yes | 6.2 |
| 15 | acharya_mrudula_103 | 1794269627758 | unclassified / needs review | latent | on segment | subtraction offset > 2 px | 3.8 / 1.7 | 4.8 / 3.7 | yes | 0.2 | 3.6 | dip (0.30, 3.5) | yes / yes | 6.5 |
| 15 | acharya_mrudula_103 | 1794269631207 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 6.4 / 0.3 | 4.4 / 1.5 | yes | 1.2 | 5.7 | dip (0.40, 10.5) | yes / yes | 5.3 |
| 15 | acharya_mrudula_103 | 1794269642574 | P-GATING | harmful | at edge | hysteresis (coarse) | 5.4 / 4.7 | 2.9 / 2.8 | yes | 0.5 | 11.0 | dip (-0.00, 0.5) | yes / yes | 5.2 |
| 15 | acharya_mrudula_103 | 1794269727984 | P-GATING | latent | at edge | hysteresis (coarse) | 9.5 / 9.5 | 1.9 / 1.5 | yes | 0.2 | 5.0 | dip (0.93, 2.5) | yes / yes | 44.5 |
| 15 | acharya_mrudula_103 | 1794269750887 | P-GATING | harmful | at edge | hysteresis (coarse) | 5.7 / 5.4 | 2.7 / 2.6 | yes | 0.6 | 35.4 | dip (0.23, 5.0) | yes / yes | 6.0 |
| 15 | amir_adnan_023 | 1794284099110 | P-PATCH | latent | on segment | subtraction offset > 2 px | 19.0 / 11.8 | 4.3 / 1.9 | yes | 1.2 | 7.8 | dip (0.94, 3.5) | yes / yes | 10.2 |
| 15 | amir_adnan_023 | 1794284101329 | P-PATCH | latent | on segment | subtraction offset > 2 px | 19.0 / 14.9 | 15.0 / 4.3 | yes | 1.0 | 3.0 | dip (1.32, 8.0) | yes / yes | 8.9 |
| 15 | amir_adnan_023 | 1794284103554 | P-GATING | latent | on segment | min length (coarse) | 7.3 / 8.4 | 3.3 / 8.8 | yes | 1.0 | 2.2 | dip (0.25, 3.0) | yes / yes | 7.9 |
| 15 | amir_adnan_023 | 1794284199929 | P-OFFSET | harmful | on segment | subtraction offset > 2 px | 10.4 / 2.9 | 7.1 / 6.1 | yes | 0.6 | 3.6 | dip (0.42, 5.0) | yes / yes | 8.2 |
| 15 | amir_adnan_023 | 1794284215325 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 22.8 / 18.6 | 4.8 / 3.6 | yes | 0.1 | 3.2 | dip (0.14, 4.5) | yes / yes | 21.8 |
| 15 | amir_adnan_023 | 1794284220091 | P-GATING | harmful | at edge | min length (fine) | 14.2 / 13.0 | 15.7 / 15.7 | yes | 0.8 | 11.0 | dip (0.23, 4.0) | yes / yes | 17.5 |
| 15 | amir_adnan_023 | 1794284291309 | unclassified / needs review | harmful | at edge | coarse gating | 4.9 / 2.5 | 6.9 / 6.9 | yes | 1.7 | 20.0 | dip (0.35, 9.0) | yes / yes | 9.1 |
| 15 | amir_adnan_023 | 1794284317242 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 6.3 / 4.2 | 6.4 / 6.1 | yes | 1.0 | 2.2 | yes (1.45, 4.0) | yes / yes | 4.2 |
| 15 | amir_adnan_096 | 1794284527210 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 6.5 / 2.8 | 6.0 / 5.8 | yes | 2.0 | 2.8 | dip (0.06, 2.5) | no / yes | 6.4 |
| 15 | amir_adnan_096 | 1794284534205 | P-FAR | latent | at edge | subtraction offset > 2 px | 9.8 / 8.0 | 14.1 / 12.8 | yes | 2.6 | 2.2 | yes (0.46, 2.5) | yes / yes | 17.4 |
| 15 | amir_adnan_096 | 1794284540964 | P-DARK | harmful | at edge | subtraction offset > 2 px | 7.0 / 6.2 | 7.3 / 7.2 | yes | 1.6 | 2.2 | dip (0.05, 1.5) | no / yes | 8.5 |
| 15 | amir_adnan_096 | 1794284542330 | P-DARK | harmful | at edge | subtraction offset > 2 px | 9.6 / 8.9 | 10.4 / 10.3 | yes | 1.0 | 2.2 | dip (0.14, 4.5) | yes / yes | 11.6 |
| 15 | amir_adnan_096 | 1794284566595 | P-FAR | latent | at edge | subtraction offset > 2 px | 9.5 / 4.6 | 13.7 / 9.9 | yes | 0.8 | 3.0 | dip (0.35, 7.0) | yes / yes | 16.7 |
| 15 | baskar_akilan_068 | 1794268740414 | P-GATING | latent | at edge | coarse gating | 12.1 / 11.9 | 2.7 / 2.1 | yes | 1.0 | 22.2 | dip (0.25, 4.0) | yes / yes | 14.0 |
| 15 | baskar_akilan_068 | 1794268776507 | P-SEAM | harmful | at edge | coarse gating | 3.6 / 2.3 | 1.3 / 1.3 | yes | 0.9 | 64.8 | yes (0.90, 2.0) | no / no | 6.7 |
| 15 | baskar_akilan_068 | 1794268906292 | P-PATCH | latent | at edge | subtraction offset > 2 px | 40.3 / 3.9 | 13.1 / 13.9 | yes | 1.2 | 3.2 | dip (2.06, 5.0) | yes / yes | 59.6 |
| 15 | baskar_akilan_068 | 1794269039212 | P-SEAM | harmful | at edge | hysteresis (coarse) | 4.1 / 3.2 | 3.6 / 2.7 | yes | 1.0 | 34.7 | yes (0.62, 2.5) | no / no | 6.2 |
| 15 | baskar_akilan_068 | 1794271098207 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 35.2 / 2.4 | 10.1 / 5.2 | yes | 0.0 | 3.2 | dip (0.17, 3.0) | yes / yes | 46.2 |
| 15 | baskar_akilan_068 | 1794271099769 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 32.1 / 1.2 | 7.0 / 3.6 | yes | 0.6 | 3.6 | dip (0.54, 1.5) | no / no | 37.0 |
| 15 | baskar_akilan_068 | 1794271103854 | P-SEAM | latent | on segment | subtraction offset > 2 px | 14.2 / 10.8 | 7.4 / 6.7 | yes | 0.8 | 2.2 | yes (0.63, 3.0) | yes / yes | 16.2 |
| 15 | baskar_akilan_068 | 1794271108140 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 30.5 / 17.8 | 4.2 / 3.7 | yes | 1.2 | 2.2 | yes (0.78, 4.0) | yes / yes | 21.3 |
| 15 | baskar_akilan_076 | 1794277554570 | P-SEAM | latent | on segment | subtraction offset > 2 px | 6.5 / 2.2 | 4.4 / 2.1 | yes | 1.0 | 6.0 | yes (0.77, 3.0) | yes / yes | 6.2 |
| 15 | baskar_akilan_076 | 1794277555633 | P-SEAM | latent | on segment | subtraction offset > 2 px | 4.2 / 1.4 | 4.5 / 2.1 | yes | 1.0 | 6.0 | yes (0.75, 4.0) | yes / yes | 5.6 |
| 15 | baskar_akilan_076 | 1794277556463 | P-SEAM | harmful | on segment | subtraction offset > 2 px | 3.7 / 1.9 | 3.4 / 1.9 | yes | 1.3 | 6.0 | yes (0.73, 3.5) | yes / yes | 4.9 |
| 15 | baskar_akilan_076 | 1794277623974 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 10.2 / 4.7 | 11.7 / 11.3 | yes | 1.1 | 2.2 | dip (0.10, 2.0) | no / no | 13.6 |
| 15 | baskar_akilan_099 | 1794267691756 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 9.7 / 3.2 | 12.7 / 8.7 | yes | 0.5 | 3.0 | dip (0.34, 4.0) | yes / yes | 16.2 |
| 15 | baskar_akilan_099 | 1794267715106 | P-PATCH | latent | on segment | subtraction offset > 2 px | 10.7 / 0.2 | 10.9 / 2.2 | yes | 0.1 | 7.8 | yes (0.43, 4.0) | yes / yes | 12.7 |
| 15 | baskar_akilan_099 | 1794267735304 | P-GATING | harmful | at edge | coarse gating | 4.5 / 0.4 | 2.4 / 2.0 | yes | 1.2 | 5.0 | dip (0.24, 2.5) | yes / yes | 5.3 |
| 15 | baskar_akilan_099 | 1794267768412 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 5.2 / 2.9 | 7.6 / 5.3 | yes | 1.7 | 2.2 | dip (0.43, 2.5) | yes / yes | 9.5 |
| 15 | baskar_akilan_099 | 1794267871432 | unclassified / needs review | harmful | on segment | subtraction offset > 2 px | 13.0 / 1.6 | 17.3 / 3.5 | yes | 1.4 | 5.7 | dip (0.21, 2.0) | yes / no | 18.0 |
| 15 | baskar_akilan_099 | 1794267885437 | P-PATCH | harmful | at edge | subtraction offset > 2 px | 3.9 / 3.0 | 4.5 / 4.5 | yes | 0.7 | 3.6 | dip (1.00, 2.5) | no / yes | 5.1 |
| 15 | gade_surabhi_003 | 1794272975945 | unclassified / needs review | harmful | at edge | coarse gating | 16.4 / 10.7 | 1.8 / 1.9 | yes | 1.2 | 19.7 | dip (0.91, 5.5) | yes / yes | 5.2 |
| 15 | gade_surabhi_003 | 1794273066555 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 17.2 / 5.8 | 8.8 / 6.0 | yes | 0.2 | 2.2 | dip (0.12, 3.0) | no / yes | 9.9 |
| 15 | gade_surabhi_003 | 1794273082697 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 22.8 / 8.2 | 12.7 / 7.0 | yes | 0.4 | 2.2 | dip (0.03, 0.5) | no / no | 19.0 |
| 15 | gade_surabhi_003 | 1794273085631 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 17.9 / 6.5 | 10.7 / 7.4 | yes | 0.1 | 2.2 | dip (0.60, 2.5) | yes / yes | 10.8 |
| 15 | gade_surabhi_003 | 1794273090067 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 17.2 / 4.1 | 3.9 / 4.2 | yes | 1.2 | 4.1 | dip (0.34, 8.5) | yes / yes | 11.8 |
| 15 | gade_surabhi_003 | 1794273095935 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 21.4 / 0.4 | 2.9 / 1.8 | yes | 0.3 | 2.2 | dip (0.44, 1.5) | yes / yes | 16.1 |
| 15 | gade_surabhi_003 | 1794273230873 | P-GATING | latent | at edge | min length (fine) | 16.4 / 12.9 | 2.0 / 1.9 | yes | 0.6 | 5.4 | dip (1.60, 4.0) | yes / yes | 21.8 |
| 15 | gade_surabhi_003 | 1794273238313 | P-GATING | harmful | at edge | min length (fine) | 15.3 / 11.7 | 1.7 / 1.5 | yes | 1.9 | 5.1 | dip (1.06, 2.5) | no / yes | 22.1 |
| 15 | gade_surabhi_046 | 1794272634180 | P-REMOTE | latent | on segment | subtraction offset > 2 px | 17.8 / 1.4 | 15.4 / 1.1 | yes | 0.7 | 10.3 | dip (0.18, 5.0) | yes / yes | 22.7 |
| 15 | visaria_keval_017 | 1794283021736 | P-OFFSET | harmful | on segment | subtraction offset > 2 px | 12.3 / 1.2 | 10.6 / 5.4 | yes | 0.5 | 3.6 | dip (0.26, 1.5) | yes / no | 13.8 |
| 15 | visaria_keval_017 | 1794283023256 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 6.1 / 6.1 | 5.7 / 4.4 | yes | 0.9 | 2.2 | dip (0.12, 2.0) | no / yes | 9.5 |
| 15 | visaria_keval_017 | 1794283039248 | P-PARALLEL | latent | on segment | subtraction offset > 2 px | 18.0 / 0.8 | 6.9 / 3.2 | yes | 0.2 | 3.0 | – | – / – | 14.3 |
| 15 | visaria_keval_017 | 1794283052636 | P-PATCH | harmful | at edge | subtraction offset > 2 px | 16.8 / 6.9 | 13.6 / 9.8 | yes | 0.8 | 4.5 | dip (0.40, 4.0) | yes / no | 14.2 |
| 15 | visaria_keval_017 | 1794283058723 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 16.2 / 7.6 | 9.1 / 4.1 | yes | 1.1 | 3.2 | dip (0.42, 10.0) | yes / yes | 18.3 |
| 15 | visaria_keval_017 | 1794283181557 | P-OFFSET | latent | on segment | subtraction offset > 2 px | 67.0 / 3.0 | 3.3 / 2.9 | yes | 0.7 | 2.2 | dip (0.49, 1.5) | no / no | 64.6 |
| 15 | visaria_keval_017 | 1794283187414 | P-OFFSET | latent | at edge | subtraction offset > 2 px | 52.3 / 14.7 | 6.9 / 5.2 | yes | 1.2 | 3.0 | dip (1.38, 4.0) | yes / no | 70.3 |
| 15 | visaria_keval_017 | 1794283202782 | P-SEAM | latent | at edge | subtraction offset > 2 px | 14.4 / 6.5 | 6.4 / 4.7 | yes | 0.9 | 2.2 | yes (1.17, 2.5) | no / no | 15.7 |
| 15 | visaria_keval_017 | 1794283212435 | P-SEAM | harmful | at edge | subtraction offset > 2 px | 30.8 / 13.0 | 22.3 / 16.6 | yes | 0.1 | 2.2 | yes (1.49, 2.0) | no / no | 27.9 |
| 15 | visaria_keval_017 | 1794283273039 | P-FAR | harmful | at edge | coarse gating | 5.4 / 3.3 | 2.7 / 1.0 | yes | 1.0 | 10.8 | dip (1.06, 5.5) | yes / yes | 6.3 |
| 15 | visaria_keval_076 | 1794270833056 | P-SCALE? | harmful | at edge | hysteresis (coarse) | 3.9 / 1.8 | 2.4 / 1.4 | yes | 1.8 | 8.1 | dip (0.17, 3.5) | yes / yes | 5.0 |
| 15 | visaria_keval_076 | 1794270974825 | P-PATCH | latent | on segment | subtraction offset > 2 px | 7.5 / 1.4 | 5.7 / 0.5 | yes | 0.4 | 12.0 | dip (0.10, 4.5) | yes / yes | 10.7 |
| 15 | visaria_keval_076 | 1794270981225 | P-OFFSET | harmful | on segment | subtraction offset > 2 px | 5.9 / 0.9 | 4.1 / 3.3 | yes | 0.1 | 3.2 | dip (0.05, 1.5) | yes / yes | 7.4 |
| 15 | visaria_keval_076 | 1794270983030 | P-OFFSET | harmful | at edge | subtraction offset > 2 px | 6.8 / 6.3 | 7.1 / 6.9 | yes | 0.7 | 2.2 | dip (-0.02, 0.5) | no / yes | 24.3 |
| 15 | visaria_keval_076 | 1794270985008 | P-REMOTE | latent | on segment | subtraction offset > 2 px | 7.7 / 0.4 | 9.0 / 0.6 | yes | 1.0 | 14.0 | dip (0.08, 5.0) | yes / yes | 22.8 |
| 15 | visaria_keval_076 | 1794270993093 | unclassified / needs review | harmful | on segment | coarse gating | 2.4 / 1.8 | 1.5 / 0.9 | yes | 1.5 | 19.6 | dip (0.19, 3.0) | yes / no | 4.4 |
| 15 | visaria_keval_076 | 1794270999872 | P-REMOTE | latent | on segment | subtraction offset > 2 px | 5.4 / 0.8 | 5.6 / 0.6 | yes | 1.1 | 15.1 | dip (0.32, 3.0) | yes / yes | 8.5 |
| 15 | visaria_keval_076 | 1794271033886 | unclassified / needs review | harmful | on segment | subtraction offset > 2 px | 5.0 / 3.2 | 3.7 / 4.2 | yes | 0.9 | 2.2 | dip (0.00, 1.0) | yes / yes | 7.3 |

## Reading (2026-11-13, round 2: anchors excluded; descriptive; dev = discovery, the 15 = confirmation)

**The top stage is the same in all three versions: the material edge is found but is not subtracted from the step.
Its share depends on which cases count.**

- **Share of "subtraction offset > 2 px"** (|s|-weighted), pooled; the dev and the 15 split is in the table above:
  - (a) all 220 cases: **0.56** (dev 0.52, the 15 0.60), median offset 3.2 px;
  - (b) without the 88 on-segment linkages: **0.39** (dev 0.31, the 15 0.47), median offset 2.2 px;
  - (c) without P-PATCH / P-REMOTE: **0.50** (dev 0.45, the 15 0.55).
- **So yes, the share changes, mostly in (b).**
  - 76 of the 128 offset cases are confusions linked away from the located boundary. The on-segment linkages are mostly
    P-PATCH, P-SEAM and P-OFFSET.
  - Among cases whose step pixel is at the boundary, the offset stage is 0.39, about equal to the coarse-scale stages
    combined: hysteresis 0.31 and gating 0.17.
  - The at-boundary offset cases sit just past the subtraction radius (median 2.2 px).
- **Coarse hysteresis and gating:** 0.35 in (a), 0.48 in (b). The fine response is present (median 9–10) but the coarse
  half-resolution response stays below hi (hysteresis) or below lo (gating).
- **Min length:** 0.09 in (a), 0.10 in (b). **NMS displaced:** 1 case. **No candidate:** 0.
- **Grooves:** 58 cases carry a groove flag. Their pixels fall inside the fine half-disk windows in 43 of 58 and inside
  the coarse windows in 38 of 58.
