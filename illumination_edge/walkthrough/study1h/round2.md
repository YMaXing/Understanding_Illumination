# Study 1h, round 2: class-change cue, SILT retest, Materialistic retest (25 development images; feasibility, no rule)

Population and harness as round 1 (`report.md`; i vs P-COLOURBLIND m, sat_touch excluded, image bootstrap 2000 / seed 0). Definitions: `study1h_models.py` and `models/run_models.py` docstrings; tone mappings `models/README.md`.

## 1. Mask2Former class change (patch-majority Mapillary class differs between A and B; any classes)

| cue | dev: with WEAK | the 15: with WEAK | pooled: with WEAK | pooled: without WEAK |
|---|---|---|---|---|
| class change (binary) | 0.768 [0.584, 0.903] (26 / 423) | 0.544 [0.492, 0.652] (81 / 498) | 0.596 [0.526, 0.719] (107 / 921) | 0.594 [0.522, 0.729] (91 / 921) |

Firing rate (n) on i pairs by |dpar| bin; colour-blind m for comparison:

| cue | i: \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i: all | CB m | b: all |
|---|---|---|---|---|---|---|---|---|
| class change (binary) | 0.000 (26) | 0.000 (139) | 0.032 (339) | 0.033 (359) | 0.103 (58) | 0.031 (921) | 0.224 (107) | 0.210 (124) |

Added to z (logistic, leave-one-image-out; pooled, with WEAK; paired difference on the same pairs, image draws 2000, seed 0):

| cue | z alone | z + cue | Δ AUC [CI] |
|---|---|---|---|
| class change (binary) | 0.702 [0.579, 0.817] (107 / 921) | 0.749 [0.633, 0.862] (107 / 921) | +0.047 [-0.017, +0.151] |

P-COLOURBLIND confusions by class pair across the boundary (patch-majority labels A / B; sat_touch excluded; 107 pairs). Harm = the frozen step − material weight-rule harm (desc harm_weight), |s|-weighted with w4.

| class pair | pairs | harmed pairs | Σ w4 (all) | Σ w4 (harmed) | share of harmed Σ w4 |
|---|---|---|---|---|---|
| same class (Building) | 61 | 29 | 89.63 | 43.07 | 0.66 |
| Lane Marking - General / Road | 10 | 10 | 6.02 | 6.02 | 0.09 |
| same class (Sidewalk) | 9 | 7 | 7.19 | 4.89 | 0.08 |
| same class (Banner) | 3 | 3 | 2.72 | 2.72 | 0.04 |
| Manhole / Pedestrian Area | 2 | 2 | 1.72 | 1.72 | 0.03 |
| same class (Wall) | 3 | 3 | 1.32 | 1.32 | 0.02 |
| Building / Pole | 1 | 1 | 1.19 | 1.19 | 0.02 |
| Curb / Road | 2 | 2 | 0.96 | 0.96 | 0.01 |
| Manhole / Road | 1 | 1 | 0.85 | 0.85 | 0.01 |
| same class (Road) | 1 | 1 | 0.83 | 0.83 | 0.01 |
| Manhole / Sidewalk | 1 | 1 | 0.72 | 0.72 | 0.01 |
| Parking / Sidewalk | 4 | 1 | 3.37 | 0.58 | 0.01 |
| Catch Basin / Manhole | 1 | 1 | 0.32 | 0.32 | 0.00 |
| Building / Sidewalk | 1 | 0 | 0.62 | 0.00 | 0.00 |
| same class (Junction Box) | 4 | 0 | 3.00 | 0.00 | 0.00 |
| Junction Box / Sidewalk | 1 | 0 | 0.80 | 0.00 | 0.00 |
| same class (Car) | 1 | 0 | 0.59 | 0.00 | 0.00 |
| same class (Person) | 1 | 0 | 1.22 | 0.00 | 0.00 |
| **all same-class** | 83 | 43 | 106.51 | 52.84 | 0.81 |

## 2. SILT retest: camera-like tone mapping (median luminance → 0.18, ACES filmic roll-off, sRGB)

Fraction of each image marked as shadow (official threshold 0.7):

| image | set | standard tone map | camera-like |
|---|---|---|---|
| taiwei_cui_070 | dev | 0.62 | 0.59 |
| taiwei_cui_075 | dev | 0.38 | 0.24 |
| taiwei_cui_076 | dev | 0.43 | 0.37 |
| taiwei_cui_079 | dev | 0.51 | 0.47 |
| taiwei_cui_080 | dev | 0.44 | 0.40 |
| taiwei_cui_082 | dev | 0.62 | 0.55 |
| taiwei_cui_083 | dev | 0.26 | 0.26 |
| taiwei_cui_084 | dev | 0.45 | 0.44 |
| taiwei_cui_088 | dev | 0.25 | 0.25 |
| taiwei_cui_090 | dev | 0.28 | 0.29 |
| baskar_akilan_099 | 15 | 0.57 | 0.53 |
| baskar_akilan_068 | 15 | 0.25 | 0.24 |
| acharya_mrudula_103 | 15 | 0.54 | 0.51 |
| acharya_mrudula_112 | 15 | 0.55 | 0.53 |
| visaria_keval_076 | 15 | 0.49 | 0.40 |
| acharya_mrudula_079 | 15 | 0.23 | 0.26 |
| gade_surabhi_046 | 15 | 0.56 | 0.41 |
| gade_surabhi_003 | 15 | 0.20 | 0.20 |
| acharya_mrudula_039 | 15 | 0.31 | 0.22 |
| acharya_mrudula_101 | 15 | 0.47 | 0.43 |
| baskar_akilan_047 | 15 | 0.61 | 0.57 |
| baskar_akilan_076 | 15 | 0.61 | 0.44 |
| visaria_keval_017 | 15 | 0.42 | 0.23 |
| amir_adnan_023 | 15 | 0.65 | 0.44 |
| amir_adnan_096 | 15 | 0.85 | 0.83 |
| **median (range)** | | 0.47 (0.20–0.85) | 0.41 (0.20–0.83) |

| cue | dev: with WEAK | the 15: with WEAK | pooled: with WEAK | pooled: without WEAK |
|---|---|---|---|---|
| SILT, standard tone map: distance to shadow boundary | 0.798 [0.659, 0.923] (26 / 423) | 0.708 [0.590, 0.910] (81 / 498) | 0.730 [0.632, 0.878] (107 / 921) | 0.702 [0.603, 0.871] (91 / 921) |
| SILT, camera-like tone map: distance to shadow boundary | 0.803 [0.652, 0.934] (26 / 423) | 0.704 [0.560, 0.899] (81 / 498) | 0.725 [0.602, 0.874] (107 / 921) | 0.697 [0.578, 0.865] (91 / 921) |

Firing rate (n) on i pairs by |dpar| bin; colour-blind m for comparison:

| cue | i: \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i: all | CB m | b: all |
|---|---|---|---|---|---|---|---|---|
| SILT, standard tone map: distance to shadow boundary | 0.962 (26) | 0.647 (139) | 0.413 (339) | 0.331 (359) | 0.500 (58) | 0.438 (921) | 0.757 (107) | 0.419 (124) |
| SILT, camera-like tone map: distance to shadow boundary | 0.923 (26) | 0.576 (139) | 0.342 (339) | 0.231 (359) | 0.259 (58) | 0.345 (921) | 0.757 (107) | 0.395 (124) |

Added to z (logistic, leave-one-image-out; pooled, with WEAK; paired difference on the same pairs, image draws 2000, seed 0):

| cue | z alone | z + cue | Δ AUC [CI] |
|---|---|---|---|
| SILT, standard tone map: distance to shadow boundary | 0.702 [0.579, 0.817] (107 / 921) | 0.749 [0.650, 0.879] (107 / 921) | +0.047 [-0.044, +0.184] |
| SILT, camera-like tone map: distance to shadow boundary | 0.702 [0.579, 0.817] (107 / 921) | 0.730 [0.620, 0.879] (107 / 921) | +0.028 [-0.075, +0.172] |

Fires = no shadow boundary within 3 px of the located edge (recall risk on i / b). Descriptive: A and B on opposite sides of the mask: standard i 0.770, b 0.718, CB 0.252; camera i 0.765, b 0.669, CB 0.271.

## 4. Materialistic retest (native-resolution 256 × 256 window → 512; 3 × 3 query grid per patch)

**Checkpoint check (strict state-dict):** missing keys 0, unexpected keys 0 (278 checkpoint keys, 278 model keys). DINO backbone: 150 of 150 keys present in the checkpoint, 150 differ from the random initialisation. Split forward vs the repo's forward: max |diff| 7.68e-04.

| cue | dev: with WEAK | the 15: with WEAK | pooled: with WEAK | pooled: without WEAK |
|---|---|---|---|---|
| Materialistic round 1 (downscaled image, centre queries): 1 − s | 0.680 [0.434, 0.897] (26 / 423) | 0.656 [0.475, 0.802] (81 / 498) | 0.673 [0.527, 0.795] (107 / 921) | 0.672 [0.496, 0.795] (91 / 921) |
| Materialistic retest, std tone map: 1 − s | 0.487 [0.208, 0.841] (26 / 423) | 0.692 [0.558, 0.779] (81 / 498) | 0.640 [0.490, 0.747] (107 / 921) | 0.624 [0.430, 0.743] (91 / 921) |
| Materialistic retest, camera tone map: 1 − s | 0.481 [0.215, 0.821] (26 / 423) | 0.688 [0.549, 0.775] (81 / 498) | 0.641 [0.486, 0.744] (107 / 921) | 0.616 [0.420, 0.734] (91 / 921) |

Firing rate (n) on i pairs by |dpar| bin, and positive controls (detection rate on chromatic m pairs and on b pairs); colour-blind m for comparison:

| cue | i: \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | i: all | CB m | chromatic m | b |
|---|---|---|---|---|---|---|---|---|---|
| Materialistic round 1 (downscaled image, centre queries): 1 − s | 0.000 (26) | 0.129 (139) | 0.053 (339) | 0.070 (359) | 0.121 (58) | 0.074 (921) | 0.290 (107) | 0.411 (397) | 0.379 (124) |
| Materialistic retest, std tone map: 1 − s | 0.000 (26) | 0.050 (139) | 0.038 (339) | 0.028 (359) | 0.103 (58) | 0.039 (921) | 0.280 (107) | 0.423 (397) | 0.274 (124) |
| Materialistic retest, camera tone map: 1 − s | 0.000 (26) | 0.022 (139) | 0.021 (339) | 0.028 (359) | 0.086 (58) | 0.027 (921) | 0.224 (107) | 0.395 (397) | 0.315 (124) |

Added to z (logistic, leave-one-image-out; pooled, with WEAK; paired difference on the same pairs, image draws 2000, seed 0):

| cue | z alone | z + cue | Δ AUC [CI] |
|---|---|---|---|
| Materialistic round 1 (downscaled image, centre queries): 1 − s | 0.702 [0.579, 0.817] (107 / 921) | 0.727 [0.616, 0.836] (107 / 921) | +0.025 [-0.091, +0.137] |
| Materialistic retest, std tone map: 1 − s | 0.702 [0.579, 0.817] (107 / 921) | 0.754 [0.651, 0.842] (107 / 921) | +0.051 [-0.033, +0.135] |
| Materialistic retest, camera tone map: 1 − s | 0.702 [0.579, 0.817] (107 / 921) | 0.755 [0.642, 0.845] (107 / 921) | +0.053 [-0.035, +0.134] |

## Runtime

| model / variant | runtime |
|---|---|
| materialistic | 205 ms / query (median; 512 x 512 window; 2 queries per pair) |
| mask2former | 0.72 s / image (median; input upscaled to the config's test size) |
| silt | 82 ms / image (median; 512 input + 2 x 2 crops, batch 5) |
| silt (camera tone map) | 304 ms / image (median; 512 input + 2 x 2 crops, batch 5) |
| materialistic retest (std) | 754 ms / pair (median; one 512 x 512 backbone pass + 18 queries) |
| materialistic retest (camera) | 752 ms / pair (median; one 512 x 512 backbone pass + 18 queries) |

## Reading (2026-11-13; 25 development images; feasibility only, no rule)

### 1. Mask2Former class change: semantic classes cannot reach most colour-blind confusions

- **The cue:** AUC 0.596 [0.526, 0.719] pooled (dev 0.768, the 15 0.544).
  - It fires on 3.1 % of i pairs (0 % at |dpar| < 2, 10 % at > 4), 21 % of b pairs and 22 % of colour-blind pairs.
  - Added to z: +0.047 [−0.017, +0.151].
- **Breakdown of the 107 colour-blind pairs:**
  - 83 have the same class on both sides, carrying 0.81 of the |s|-weighted harm. "Building / Building" alone is 61
    pairs and 0.66 of the harm (facade paint and material changes).
  - "Lane Marking - General / Road" is 10 pairs (0.09).
  - Sidewalk / Sidewalk is 9 pairs (0.08).
  - Curb / Road is 2 pairs (0.01).
- **So a class-change rule could address at most about a fifth of the colour-blind harm on these images**, mostly
  markings on road.

### 2. SILT retest: dropped (owner rule)

- **Shadow fraction per image, median (range):** 0.47 (0.20–0.83) with the standard tone map; 0.41 (0.20–0.83) with the
  camera-like one. All 25 images are sunny outdoor scenes with cast shadows. Under both mappings the median is
  > 25 %, so **SILT is dropped** under the owner's rule.
- **Under the camera-like mapping:**
  - AUC 0.725 [0.602, 0.874], against 0.730 standard;
  - "no boundary within 3 px" on i pairs 34.5 %, against 43.8 % standard;
  - Δ to z +0.028 [−0.075, +0.172].
- **[flag]** I read "a typical sunny scene" as the median of these 25 images. The true shadow fraction is not
  measured (there are no shadow labels), and some scenes may really be more than a quarter shadow (amir_adnan_096
  0.83 under both mappings). The rule was applied as stated.
- The SILT camera runtime (304 ms) was measured while another GPU job was running; the standard run (82 ms) ran
  alone.

### 4. Materialistic retest: the round-1 result was valid, and the retest is not better

- **(a) Checkpoint:** a strict load gives 0 missing and 0 unexpected keys (278 / 278). All 150 DINO backbone keys come
  from the checkpoint and differ from a random initialisation. **The round-1 Materialistic result is valid; no DINO
  weights were downloaded.**
- **(b–d) Native-resolution 256 × 256 window, 3 × 3 query grid, both tone maps:**
  - AUC pooled 0.640 [0.490, 0.747] (standard) and 0.641 [0.486, 0.744] (camera), against 0.673 in round 1.
  - Dev falls to about 0.48 (26 colour-blind pairs). The 15 rise from 0.656 to 0.692 / 0.688.
- **Firing on i pairs falls:** 3.9 % (standard) and 2.7 % (camera), against 7.4 %. At |dpar| < 1 it is 0 % in all
  versions.
- **Positive controls:**
  - chromatic m pairs: 42 % (standard), 40 % (camera), against 41 % in round 1;
  - b pairs: 27 %, 32 %, against 38 %.
  - **The model calls most of our real chromatic material boundaries "same material" at s = 0.5**, whatever the crop
    or tone map. The cue is weak on this imagery.
- **Added to z:** +0.051 [−0.033, +0.135] (standard), +0.053 [−0.035, +0.134] (camera). Both CIs include 0.
- **Runtime:** 0.75 s per pair, one 512 × 512 backbone pass and 18 queries in chunks of 6. 18 queries at once spill
  past 16 GB (7 s per pair).
