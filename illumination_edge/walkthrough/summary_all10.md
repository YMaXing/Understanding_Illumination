# Walkthrough summary: all 10 dev images (descriptive; before Step 3)

Classes under the adopted rules (`TAXONOMY.md`, `QUEUE.md`); held-out is spent and shown for reference only. Cells: count (|s(4)|-weighted share of that column's failures). Per-image detail: `taiwei_cui_<stem>.md`.

## 1. Recall failures (i/b not hit) by primary class

| class | 070 | 075 | 076 | 079 | 080 | 082 | 083 | 084 | 088 | 090 | dev (10) | dev w/o 084 | held-out (15) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-SAT | 0 | 0 | 0 | 0 | 0 | 0 | 1 (0.42) | 0 | 0 | 0 | 1 (0.05) | 1 (0.11) | 0 |
| R-ADD | 0 | 1 (0.13) | 0 | 0 | 0 | 0 | 0 | 47 (0.94) | 0 | 0 | 48 (0.58) | 1 (0.03) | 3 (0.09) |
| R-THIN | 3 (1.00) | 1 (0.15) | 1 (1.00) | 0 | 0 | 5 (1.00) | 2 (0.16) | 0 | 0 | 0 | 12 (0.11) | 12 (0.27) | 26 (0.42) |
| R-OFFSET | 0 | 0 | 0 | 0 | 0 | 0 | 1 (0.11) | 0 | 0 | 0 | 1 (0.01) | 1 (0.03) | 2 (0.06) |
| R-COINC | 0 | 5 (0.72) | 0 | 0 | 0 | 0 | 1 (0.09) | 1 (0.06) | 3 (1.00) | 0 | 10 (0.21) | 9 (0.44) | 4 (0.18) |
| R-ISD | 0 | 0 | 0 | 2 (1.00) | 0 | 0 | 1 (0.17) | 0 | 0 | 0 | 3 (0.04) | 3 (0.11) | 2 (0.07) |
| R-WEAK | 0 | 0 | 0 | 0 | 0 | 0 | 1 (0.05) | 0 | 0 | 0 | 1 (0.01) | 1 (0.01) | 7 (0.05) |
| unclassified / needs review | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 (0.13) |
| **all** | 3 | 7 | 1 | 2 | 0 | 5 | 7 | 48 | 3 | 0 | 76 | 28 | 50 |

## 2. Precision failures (m confused) by primary class

| class | 070 | 075 | 076 | 079 | 080 | 082 | 083 | 084 | 088 | 090 | dev (10) | dev w/o 084 | held-out (15) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P-SAT | 0 | 3 (0.19) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 (0.04) | 3 (0.06) | 0 |
| P-PATCH | 3 (0.38) | 2 (0.09) | 1 (0.00) | 0 | 0 | 0 | 4 (0.26) | 16 (0.30) | 5 (0.10) | 1 (0.21) | 32 (0.15) | 16 (0.12) | 18 (0.03) |
| P-REMOTE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 (0.02) | 0 | 2 (0.00) | 2 (0.00) | 6 (0.01) |
| P-FAR | 2 (0.35) | 0 | 0 | 2 (0.22) | 0 | 0 | 3 (0.14) | 6 (0.11) | 5 (0.16) | 2 (0.32) | 20 (0.11) | 14 (0.11) | 37 (0.12) |
| P-SEAM | 0 | 9 (0.30) | 7 (0.38) | 3 (0.13) | 1 (0.26) | 0 | 0 | 7 (0.17) | 13 (0.42) | 1 (0.11) | 41 (0.22) | 34 (0.23) | 48 (0.21) |
| P-COLOURBLIND | 2 (0.12) | 3 (0.07) | 8 (0.35) | 5 (0.44) | 2 (0.21) | 1 (0.08) | 3 (0.14) | 0 | 2 (0.09) | 0 | 26 (0.12) | 26 (0.15) | 82 (0.35) |
| P-DARK | 1 (0.07) | 1 (0.03) | 1 (0.08) | 1 (0.12) | 1 (0.22) | 4 (0.77) | 0 | 1 (0.04) | 1 (0.03) | 0 | 11 (0.07) | 10 (0.08) | 5 (0.02) |
| P-GATING | 1 (0.09) | 4 (0.15) | 1 (0.14) | 0 | 0 | 1 (0.15) | 4 (0.21) | 6 (0.20) | 2 (0.04) | 3 (0.18) | 22 (0.13) | 16 (0.11) | 25 (0.11) |
| P-SCALE? | 0 | 0 | 0 | 0 | 0 | 0 | 1 (0.07) | 1 (0.04) | 0 | 1 (0.08) | 3 (0.02) | 2 (0.01) | 5 (0.01) |
| P-OFFSET | 0 | 2 (0.10) | 0 | 1 (0.09) | 0 | 0 | 1 (0.04) | 9 (0.13) | 3 (0.06) | 0 | 16 (0.07) | 7 (0.05) | 24 (0.07) |
| P-PARALLEL | 0 | 1 (0.03) | 0 | 0 | 1 (0.30) | 0 | 0 | 2 (0.02) | 1 (0.02) | 1 (0.10) | 6 (0.03) | 4 (0.03) | 5 (0.01) |
| unclassified / needs review | 0 | 1 (0.04) | 1 (0.05) | 0 | 0 | 0 | 2 (0.14) | 0 | 3 (0.06) | 0 | 7 (0.03) | 7 (0.04) | 21 (0.05) |
| **all** | 9 | 26 | 19 | 12 | 5 | 6 | 18 | 48 | 37 | 9 | 189 | 141 | 276 |

## 3. Harm (|s(4)|-weighted share of all m pairs)

Columns: harm now (zone / strict / weight), harm if Laplacian relaxation were restricted (same rules), standalone (no geometric cover: any-m confusion / at the boundary). The second block excludes the P-FOLD-SHADING? and P-PARALLEL pairs (relaxation physically justified).

| scope | m pairs | harm now | if Laplacian restricted | standalone |
|---|---|---|---|---|
| 070 | 21 | 0.037 / 0.101 / 0.101 | 0.157 / 0.157 / 0.427 | 0.642 / 0.200 |
| 075 | 46 | 0.195 / 0.257 / 0.391 | 0.257 / 0.257 / 0.437 | 0.520 / 0.298 |
| 076 | 31 | 0.380 / 0.380 / 0.474 | 0.380 / 0.380 / 0.474 | 0.641 / 0.453 |
| 079 | 22 | 0.079 / 0.079 / 0.297 | 0.172 / 0.224 / 0.524 | 0.750 / 0.555 |
| 080 | 15 | 0.226 / 0.226 / 0.368 | 0.226 / 0.226 / 0.368 | 0.473 / 0.226 |
| 082 | 9 | 0.336 / 0.336 / 0.399 | 0.336 / 0.336 / 0.461 | 0.834 / 0.643 |
| 083 | 44 | 0.090 / 0.122 / 0.394 | 0.173 / 0.205 / 0.633 | 0.516 / 0.237 |
| 084 | 100 | 0.039 / 0.039 / 0.055 | 0.158 / 0.170 / 0.238 | 0.544 / 0.257 |
| 088 | 78 | 0.160 / 0.173 / 0.223 | 0.266 / 0.266 / 0.323 | 0.568 / 0.385 |
| 090 | 51 | 0.155 / 0.155 / 0.216 | 0.163 / 0.163 / 0.291 | 0.261 / 0.163 |
| dev (10) | 417 | 0.150 / 0.173 / 0.269 | 0.223 / 0.230 / 0.389 | 0.538 / 0.307 |
| dev w/o 084 | 317 | 0.179 / 0.208 / 0.324 | 0.239 / 0.246 / 0.427 | 0.536 / 0.319 |
| held-out (15) | 501 | 0.248 / 0.271 / 0.417 | 0.417 / 0.431 / 0.602 | 0.740 / 0.560 |

| scope (exclusions applied) | m pairs | harm now | if Laplacian restricted | standalone |
|---|---|---|---|---|
| 070 | 19 | 0.037 / 0.102 / 0.102 | 0.158 / 0.158 / 0.431 | 0.648 / 0.202 |
| 075 | 43 | 0.203 / 0.267 / 0.395 | 0.267 / 0.267 / 0.425 | 0.501 / 0.300 |
| 076 | 31 | 0.380 / 0.380 / 0.474 | 0.380 / 0.380 / 0.474 | 0.641 / 0.453 |
| 079 | 13 | 0.139 / 0.139 / 0.524 | 0.304 / 0.304 / 0.833 | 0.649 / 0.304 |
| 080 | 14 | 0.263 / 0.263 / 0.263 | 0.263 / 0.263 / 0.263 | 0.386 / 0.263 |
| 082 | 7 | 0.485 / 0.485 / 0.576 | 0.485 / 0.485 / 0.664 | 0.761 / 0.485 |
| 083 | 42 | 0.094 / 0.127 / 0.409 | 0.180 / 0.213 / 0.656 | 0.517 / 0.228 |
| 084 | 98 | 0.040 / 0.040 / 0.055 | 0.160 / 0.172 / 0.242 | 0.538 / 0.261 |
| 088 | 77 | 0.163 / 0.176 / 0.226 | 0.270 / 0.270 / 0.328 | 0.562 / 0.390 |
| 090 | 48 | 0.165 / 0.165 / 0.231 | 0.174 / 0.174 / 0.310 | 0.250 / 0.174 |
| dev (10) | 392 | 0.159 / 0.183 / 0.277 | 0.235 / 0.241 / 0.396 | 0.519 / 0.295 |
| dev w/o 084 | 294 | 0.191 / 0.222 / 0.337 | 0.256 / 0.260 / 0.438 | 0.515 / 0.304 |
| held-out (15) | 454 | 0.286 / 0.310 / 0.461 | 0.481 / 0.490 / 0.666 | 0.710 / 0.537 |

## 4. H32-addressable share, saturation-limited, suppression stage

- **070:** zone 0/1 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 0/2 (0.00 / 0.00).
  - R-SAT 0 of 3 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 9 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 2, coarse hysteresis 3, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **075:** zone 6/9 (0.67 / 0.56); strict 7/11 (0.64 / 0.51); weight 14/18 (0.78 / 0.68).
  - R-SAT 0 of 7 recall failures (|s(4)|-weighted 0.00); P-SAT 3 of 26 precision failures (|s(4)|-weighted 0.19).
  - suppression: kept: material edge at the boundary 13, fine NMS: no peak above lo 0, no coarse candidate 4, coarse hysteresis 5, coarse min length 0, fine min length 1. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **076:** zone 6/12 (0.50 / 0.59); strict 6/12 (0.50 / 0.59); weight 7/15 (0.47 / 0.57).
  - R-SAT 0 of 1 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 19 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 3, fine NMS: no peak above lo 0, no coarse candidate 4, coarse hysteresis 4, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **079:** zone 0/2 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 1/4 (0.25 / 0.16).
  - R-SAT 0 of 2 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 12 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 2, coarse hysteresis 4, coarse min length 0, fine min length 1. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **080:** zone 1/3 (0.33 / 0.55); strict 1/3 (0.33 / 0.55); weight 1/4 (0.25 / 0.34).
  - R-SAT 0 of 0 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 5 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 2, fine NMS: no peak above lo 0, no coarse candidate 0, coarse hysteresis 1, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **082:** zone 0/2 (0.00 / 0.00); strict 0/2 (0.00 / 0.00); weight 1/3 (0.33 / 0.16).
  - R-SAT 0 of 5 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 6 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 0, fine NMS: no peak above lo 0, no coarse candidate 3, coarse hysteresis 2, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **083:** zone 1/4 (0.25 / 0.16); strict 1/5 (0.20 / 0.12); weight 2/9 (0.22 / 0.15).
  - R-SAT 1 of 7 recall failures (|s(4)|-weighted 0.42); P-SAT 0 of 18 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 4, fine NMS: no peak above lo 0, no coarse candidate 5, coarse hysteresis 6, coarse min length 0, fine min length 2. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 1 (1794168685850: fine min length).
- **084:** zone 1/2 (0.50 / 0.49); strict 1/2 (0.50 / 0.49); weight 2/3 (0.67 / 0.55).
  - R-SAT 0 of 48 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 48 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 25, fine NMS: no peak above lo 0, no coarse candidate 6, coarse hysteresis 15, coarse min length 0, fine min length 2. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **088:** zone 3/11 (0.27 / 0.19); strict 3/12 (0.25 / 0.17); weight 3/15 (0.20 / 0.14).
  - R-SAT 0 of 3 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 37 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 20, fine NMS: no peak above lo 0, no coarse candidate 10, coarse hysteresis 6, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 1 (1794170782232: no coarse candidate).
- **090:** zone 0/5 (0.00 / 0.00); strict 0/5 (0.00 / 0.00); weight 0/5 (0.00 / 0.00).
  - R-SAT 0 of 0 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 9 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 4, fine NMS: no peak above lo 0, no coarse candidate 0, coarse hysteresis 5, coarse min length 0, fine min length 0. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.
- **dev (10):** zone 18/51 (0.35 / 0.38); strict 19/56 (0.34 / 0.36); weight 31/78 (0.40 / 0.43).
  - R-SAT 1 of 76 recall failures (|s(4)|-weighted 0.05); P-SAT 3 of 189 precision failures (|s(4)|-weighted 0.04).
  - suppression: kept: material edge at the boundary 75, fine NMS: no peak above lo 0, no coarse candidate 36, coarse hysteresis 51, coarse min length 0, fine min length 6. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 2 (1794168685850: fine min length, 1794170782232: no coarse candidate).
- **dev w/o 084:** zone 17/49 (0.35 / 0.38); strict 18/54 (0.33 / 0.36); weight 29/75 (0.39 / 0.42).
  - R-SAT 1 of 28 recall failures (|s(4)|-weighted 0.11); P-SAT 3 of 141 precision failures (|s(4)|-weighted 0.06).
  - suppression: kept: material edge at the boundary 50, fine NMS: no peak above lo 0, no coarse candidate 30, coarse hysteresis 36, coarse min length 0, fine min length 4. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 2 (1794168685850: fine min length, 1794170782232: no coarse candidate).
- **held-out (15):** zone 32/88 (0.36 / 0.39); strict 36/96 (0.38 / 0.40); weight 50/139 (0.36 / 0.38).
  - R-SAT 0 of 50 recall failures (|s(4)|-weighted 0.00); P-SAT 0 of 276 precision failures (|s(4)|-weighted 0.00).
  - suppression: kept: material edge at the boundary 69, fine NMS: no peak above lo 1, no coarse candidate 79, coarse hysteresis 28, coarse min length 3, fine min length 9. Group "material evidence at the boundary, edge lost or displaced" (owner, 2026-11-11): 0.

## 5. Provisional and soft flags: counts on each side of the threshold

### dev

| flag | threshold | below / at-or-below | above | near the threshold |
|---|---|---|---|---|
| P-COLOURBLIND-WEAK | pair D 2 (lo) | P-COLOURBLIND with D < 2: 23 | weak (2 ≤ D < 4): 3 | D 1–2: 6 |
| P-SEAM-TEX? | flank roughness 0.1 log | ≤ 0.1: 42 | > 0.1: 10 | 0.08–0.12: 2 |
| P-SCALE? | pair D 4 (hi), near, fine D < hi | D < 2: 31; 2–4: 8 | ≥ 4: 5 | 4–6: 2 |
| P-FOLD-SHADING? | normal change 30° (fold cover, pair D < hi; all m pairs) | ≤ 30°: 4 | > 30°: 18 | 20–40°: 2 |
| P-PARALLEL (physical test) | shadow-like parallel step within 12 px: in-plane D < 2 (classification) | parallel geometry 2–12 px, < 20°: 27; P-PARALLEL flag (D < 2): 7 | bound at D < 4: 11 | D 2–4: 5 |
| P-LABEL? | ×/÷1.5 reference band | flagged: 5 | | ±25% band: see step1/addendum.md |

### held-out

| flag | threshold | below / at-or-below | above | near the threshold |
|---|---|---|---|---|
| P-COLOURBLIND-WEAK | pair D 2 (lo) | P-COLOURBLIND with D < 2: 69 | weak (2 ≤ D < 4): 13 | D 1–2: 6 |
| P-SEAM-TEX? | flank roughness 0.1 log | ≤ 0.1: 49 | > 0.1: 9 | 0.08–0.12: 12 |
| P-SCALE? | pair D 4 (hi), near, fine D < hi | D < 2: 119; 2–4: 17 | ≥ 4: 7 | 4–6: 2 |
| P-FOLD-SHADING? | normal change 30° (fold cover, pair D < hi; all m pairs) | ≤ 30°: 18 | > 30°: 38 | 20–40°: 23 |
| P-PARALLEL (physical test) | shadow-like parallel step within 12 px: in-plane D < 2 (classification) | parallel geometry 2–12 px, < 20°: 24; P-PARALLEL flag (D < 2): 9 | bound at D < 4: 12 | D 2–4: 4 |
| P-LABEL? | ×/÷1.5 reference band | flagged: 18 | | ±25% band: see step1/addendum.md |

## 6. Remaining unclassified (dev)

7 dev failures; held-out 27.

| image | t | type | \|s4\| | key descriptors | harm (zone / strict / weight) |
|---|---|---|---|---|---|
| 075 | 1794171646951 | m | 1.27 | 4.5 px off (2d); D_pair 11.4 (gap 0.343), angle 8.2 deg, sigma_dark 0.039; fine/coarse D 16.6/11.9, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 54 px); D_mu/D_tex fine 16.6/0.0,  | False / False / True |
| 076 | 1794166736655 | m | 0.59 | -6.5 px off (2d); D_pair 5.9 (gap 0.177), angle 10.5 deg, sigma_dark 0.007; fine/coarse D 3.4/2.9, support True; mat offset 7.2; suppression stage kept: material edge at the boundary (fine piece 34 px); D_mu/D_tex fine 3.4/0.0, co | False / False / False |
| 083 | 1794168519614 | m | 1.08 | -6.6 px off (2d); D_pair 22.5 (gap 0.675), angle 18.1 deg, sigma_dark 0.021; fine/coarse D 8.7/3.7, support True; mat offset 3.2; suppression stage kept: material edge at the boundary (fine piece 14 px); D_mu/D_tex fine 8.7/0.1, c | False / False / True |
| 083 | 1794168685850 | m | 0.53 | at boundary; D_pair 9.8 (gap 0.294), angle 17.3 deg, sigma_dark 0.018; fine/coarse D 8.3/4.3, support True; mat offset 10.0; suppression stage fine min length (fine piece 8 px); D_mu/D_tex fine 8.3/0.0, coarse 4.3/0.1; dip 0.09/2. | True / True / True |
| 088 | 1794170782232 | m | 0.45 | at boundary; D_pair 7.6 (gap 0.227), angle 23.4 deg, sigma_dark 0.036; fine/coarse D 7.8/4.1, support True; mat offset 9.5; suppression stage no coarse candidate (fine piece 0 px); D_mu/D_tex fine 7.8/0.0, coarse 4.1/0.0; dip 0.08 | False / True / True |
| 088 | 1794170627126 | m | 0.38 | -9.3 px off (2d); D_pair 22.9 (gap 0.686), angle 29.3 deg, sigma_dark 0.038; fine/coarse D 24.8/27.2, support True; mat offset 2.2; suppression stage kept: material edge at the boundary (fine piece 94 px); D_mu/D_tex fine 24.8/0.0 | False / False / False |
| 088 | 1794170624313 | m | 0.34 | -6.6 px off (2c); D_pair 25.5 (gap 0.765), angle 53.6 deg, sigma_dark 0.036; fine/coarse D 19.2/21.0, support True; mat offset 5.0; suppression stage kept: material edge at the boundary (fine piece 71 px); D_mu/D_tex fine 19.2/0.0 | False / False / False |

## 7. Reading (reviewer; 2026-11-11)

### What the 10 images say

- **Recall (dev 76 misses)** is two mechanisms.
  - **R-ADD:** 48 misses, 0.58 of the missed |s|; 47 are in 084. The additive term (A2(e)) removes shadow edges on
    glossy or ambient-lit surfaces. Geometry covers most of them only through the Laplacian channel.
  - **R-COINC:** 10 misses, 0.21; harmless, geometry relaxes them.
  - Without 084, R-COINC (0.44) and R-THIN (0.27) dominate. On held-out R-THIN leads (0.42), as thin bands below the
    method's σ* = 4 scale.
  - R-SAT, R-ISD, R-OFFSET and R-WEAK are minor (≤ 0.05 each on dev).
- **Precision (dev 189 confusions):** harm now is 0.150 / 0.173 / 0.269 (zone / strict / weight, |s|-weighted share
  of all m pairs).
  - The harmful mass comes from P-COLOURBLIND, P-SEAM and P-GATING.
  - P-PATCH, P-FAR and P-REMOTE are mostly harmless context.
  - Held-out is worse (0.248 / 0.271 / 0.417), with P-COLOURBLIND the largest class (82, 0.35 weighted).
- **Geometry, especially the Laplacian channel, hides much of the confusion today.** If Laplacian relaxation were
  restricted, dev harm rises to 0.223 / 0.230 / 0.389 and held-out to 0.417 / 0.431 / 0.602.
  - The most Laplacian-dependent images are 070, 079, 083, 084 and 088.
  - The LAP-FP? flags (Laplacian-only cover on smooth depth) mark where that cover is probably spurious.
- **Weight-based harm exceeds zone harm everywhere** (dev 0.269 vs 0.150). The soft map's reach (H33) matters about
  as much as the detections.
- **H32 (thin-band relaxation)** would address about 0.35–0.40 of the harmful confusions on both sets (|s|-weighted
  0.36–0.43).
- **Saturation is small:** R-SAT 1 and P-SAT 3 on dev (0.04–0.05 weighted), none on held-out.
- **Material-edge suppression** (where the fine pass sees material evidence): the coarse stage, not the length
  filter, loses most edges (supports H29).

### Provisional and soft flags: keep or drop

| flag | threshold sides (dev; held-out) | recommendation |
|---|---|---|
| **P-COLOURBLIND-WEAK** | D < 2: 23; 69. Weak (2 ≤ D < 4): 3; 13 | **Keep, as a sub-flag of P-COLOURBLIND.** The weak cases behave like the colour-blind ones (lightness-like, fine D < hi) and need the same non-chroma cue. The sub-flag stays for reporting. |
| **P-SEAM-TEX?** | ≤ 0.1: 42; 49. > 0.1: 10; 9. Within 0.08–0.12: 2; 12 | **Keep as a soft flag only; don't promote.** On dev the threshold sits in a clean gap (confirmed seams ≤ 0.055, the vegetation case 0.128), but held-out has 12 seams within 0.02 of it, and only one texture case has been confirmed. |
| **P-SCALE?** | pair D ≥ 4: 5; 7 (near 4–6: 2; 2) | **Keep the provisional class.** Small (3 dev / 5 held-out primaries), a coherent mechanism (patch-scale chroma that the detector's 4 px half-disks don't see), and stable near its threshold. |
| **P-LABEL?** | flagged 5; 18. ±25% band: dev 1 / 5 / 7, held-out 10 / 18 / 26 | **Keep as a soft flag only.** Very threshold-sensitive. Relabelling (G26) should use owner verdicts only (F10 → b), never the rule. |
| **P-FOLD-SHADING?** | ≤ 30°: 4; 18. > 30°: 18; 38. Within 20–40°: 2; 23 | **Keep as a label-semantics flag.** Clean on dev, fragile on held-out. The held-out sample inspection (H34) should decide before it is used for any exclusion beyond the sensitivity line. |
| **P-PARALLEL semantics** (adjacent illumination feature) | in window (4–8 px, < 20°): 9; 9. Near misses: 3 + 3; 2 + 1 (angle 20–30°; 8–12 px) | **Keep as is:** the 3 examined cases are real illumination features. Don't widen to 12 px without inspecting the gap cases (below); the owner decided no rule for 084's siding ridge. |

### Remaining unclassified (dev 7; held-out 27)

| group | cases | note |
|---|---|---|
| **8–12 px parallel gap** (material edge kept at the boundary, step 8.8–9.3 px off, < 20°) | 084 1794169555225 (siding ridge; no rule by decision), 088 1794170627126, 090 1794171268035 | Beyond P-PARALLEL's window, short of P-REMOTE's 12 px. If a decision is wanted: widen P-PARALLEL to 12 px after a cross-profile check of 088's and 090's cases. |
| **parallel geometry, angle fails** | 088 1794170624313 (6.6 px, 34°) | Shading band (2c); local orientation differs. |
| **texture inside an object** | 083 1794168519614 (grass clump, 6.6 px) | No rule by decision. |
| **material evidence at the boundary, edge lost or displaced** | 083 1794168685850 (fine min length, piece 8 px), 088 1794170782232 (fine candidates outside support) | Grouped by decision; candidates for H29. |

- Held-out's 27 (21 precision, 6 recall) were not walked; they are listed in the held-out review tool.
- **Harm among the 7 dev unclassified cases:**
  - 1794168685850 is harmful under all three rules (zone, strict, weight);
  - 1794170782232 under the strict and weight rules;
  - 1794168519614 under the weight rule only;
  - the other 4 are harmless.

### Before Step 3

- QUEUE F25, G26 and H27–H35 are pending.
- The two flags to re-test on held-out first are P-SEAM-TEX? and P-FOLD-SHADING? (H34).

### Update after the Step 3 review (2026-11-11): P-PARALLEL by the physical test

P-PARALLEL is now decided by a physical test (a shadow-like parallel step within 12 px; `TAXONOMY.md`), applied
uniformly. The tables above are regenerated under it.
- **Dev moves:**
  - 084's siding ridge (1794169555225) and 090's 1794171268035 → P-PARALLEL;
  - 075's rim (1794171646951; in-plane D 3.3) and 076's 1794166736655 (D 2.8) → unclassified.
- **The 088 gap case** (1794170627126, D 3.0) stays unclassified.
- **Held-out:** 1 moves each way.
- The per-image readings for 075, 076, 084 and 090 describe the earlier rule; their regenerated tables use the new one.
