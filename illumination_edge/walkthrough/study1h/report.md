# Study 1h: model track, feasibility per cue (25 development images; no rule)

Definitions: `study1h_models.py` docstring; models, environment and tone mapping: `models/README.md`; licences `models/LICENCES.md`; downloads `models/DOWNLOADS.md`.

## AUC, i vs P-COLOURBLIND m (sat_touch excluded; larger cue = more material-like; image-bootstrap 95 % CI; n+ / n−)

| cue | dev: with WEAK | the 15: with WEAK | pooled: with WEAK | pooled: without WEAK | missing (i / CB) |
|---|---|---|---|---|---|
| (a) Materialistic: 1 − same-material score | 0.680 [0.434, 0.897] (26 / 423) | 0.656 [0.475, 0.802] (81 / 498) | 0.673 [0.527, 0.795] (107 / 921) | 0.672 [0.496, 0.795] (91 / 921) | 0 / 0 |
| (b) Mask2Former: road-marking share difference | 0.745 [0.430, 0.908] (26 / 423) | 0.536 [0.422, 0.693] (81 / 498) | 0.552 [0.440, 0.724] (107 / 921) | 0.591 [0.479, 0.782] (91 / 921) | 0 / 0 |
| (b') Mask2Former: any label differs (descriptive) | 0.768 [0.584, 0.903] (26 / 423) | 0.544 [0.492, 0.652] (81 / 498) | 0.596 [0.526, 0.719] (107 / 921) | 0.594 [0.522, 0.729] (91 / 921) | 0 / 0 |
| (c) SILT: distance from edge to shadow boundary (px) | 0.798 [0.659, 0.923] (26 / 423) | 0.708 [0.590, 0.910] (81 / 498) | 0.730 [0.632, 0.878] (107 / 921) | 0.702 [0.603, 0.871] (91 / 921) | 0 / 0 |
| reference: Study 1b z (1.8°) | 0.705 [0.524, 0.908] (26 / 423) | 0.774 [0.589, 0.859] (81 / 498) | 0.761 [0.641, 0.854] (107 / 921) | 0.743 [0.612, 0.845] (91 / 921) | – |

## Recall risk: rate the cue fires on i and b pairs, by |dpar| bin (pooled; sat_touch excluded)

Fires = (a) s < 0.5; (b) exactly one patch has a road-marking majority label; (b') majority labels differ; (c) NO shadow boundary within 3 px of the located edge. For comparison, the last column is the rate on P-COLOURBLIND m pairs (with WEAK). n per bin in brackets.

| cue | group | \|dpar\| 0–1 | \|dpar\| 1–2 | \|dpar\| 2–3 | \|dpar\| 3–4 | \|dpar\| 4–∞ | all | CB m (all) |
|---|---|---|---|---|---|---|---|---|
| (a) Materialistic: 1 − same-material score | i | 0.000 (26) | 0.129 (139) | 0.053 (339) | 0.070 (359) | 0.121 (58) | 0.074 (921) | 0.290 (107) |
| (a) Materialistic: 1 − same-material score | b | 0.667 (30) | 0.438 (16) | 0.265 (34) | 0.080 (25) | 0.474 (19) | 0.379 (124) | 0.290 (107) |
| (b) Mask2Former: road-marking share difference | i | 0.000 (26) | 0.000 (139) | 0.000 (339) | 0.003 (359) | 0.000 (58) | 0.001 (921) | 0.093 (107) |
| (b) Mask2Former: road-marking share difference | b | 0.067 (30) | 0.000 (16) | 0.029 (34) | 0.000 (25) | 0.000 (19) | 0.024 (124) | 0.093 (107) |
| (b') Mask2Former: any label differs (descriptive) | i | 0.000 (26) | 0.000 (139) | 0.032 (339) | 0.033 (359) | 0.103 (58) | 0.031 (921) | 0.224 (107) |
| (b') Mask2Former: any label differs (descriptive) | b | 0.200 (30) | 0.312 (16) | 0.147 (34) | 0.080 (25) | 0.421 (19) | 0.210 (124) | 0.224 (107) |
| (c) SILT: distance from edge to shadow boundary (px) | i | 0.962 (26) | 0.647 (139) | 0.413 (339) | 0.331 (359) | 0.500 (58) | 0.438 (921) | 0.757 (107) |
| (c) SILT: distance from edge to shadow boundary (px) | b | 0.367 (30) | 0.625 (16) | 0.324 (34) | 0.520 (25) | 0.368 (19) | 0.419 (124) | 0.757 (107) |

SILT, descriptive: A and B on opposite sides of the shadow mask (rate): i 0.770; b 0.718; CB m 0.252.

## Pairwise combination with z (logistic, leave-one-image-out; pooled; i vs P-COLOURBLIND with WEAK)

| features | pooled LOIO AUC [image-bootstrap CI of the out-of-fold scores] | n+ / n− |
|---|---|---|
| z | 0.702 [0.579, 0.817] (107 / 921) | 107 / 921 |
| z + mat_cue | 0.727 [0.616, 0.836] (107 / 921) | 107 / 921 |
| z + m2f_cue | 0.739 [0.621, 0.851] (107 / 921) | 107 / 921 |
| z + m2f_any | 0.749 [0.633, 0.862] (107 / 921) | 107 / 921 |
| z + silt_d | 0.749 [0.650, 0.879] (107 / 921) | 107 / 921 |

Rows with a cue use only pairs where the cue is defined; compare each with z alone on the same pairs (paired difference: same image draws, 2000, seed 0):

| cue | z alone on the same pairs | z + cue | Δ AUC (z + cue − z) [CI] |
|---|---|---|---|
| (a) Materialistic: 1 − same-material score | 0.702 [0.579, 0.817] (107 / 921) | 0.727 [0.616, 0.836] (107 / 921) | +0.025 [-0.091, +0.137] |
| (b) Mask2Former: road-marking share difference | 0.702 [0.579, 0.817] (107 / 921) | 0.739 [0.621, 0.851] (107 / 921) | +0.037 [-0.008, +0.119] |
| (b') Mask2Former: any label differs (descriptive) | 0.702 [0.579, 0.817] (107 / 921) | 0.749 [0.633, 0.862] (107 / 921) | +0.047 [-0.017, +0.151] |
| (c) SILT: distance from edge to shadow boundary (px) | 0.702 [0.579, 0.817] (107 / 921) | 0.749 [0.650, 0.879] (107 / 921) | +0.047 [-0.044, +0.184] |

## Runtime (RTX 4090 Laptop, 16 GB; per image unless stated) and licence

| model | runtime | licence (models/LICENCES.md) |
|---|---|---|
| materialistic | 205 ms / query (median; 512 x 512 window; 2 queries per pair) | no licence file (unlicensed; owner-accepted for internal feasibility only); DINO code Apache-2.0 |
| mask2former | 0.72 s / image (median; input upscaled to the config's test size) | MIT code; Mapillary Vistas training data CC BY-NC-SA 4.0 |
| silt | 82 ms / image (median; 512 input + 2 x 2 crops, batch 5) | no licence file (unlicensed; owner-accepted for internal feasibility only) |

## Reading (2026-11-13; 25 development images; feasibility only, no rule)

**No model cue beats Study 1b's z alone, and adding any one cue to z is not shown to help.**

- **Pooled AUC, i vs P-COLOURBLIND m:**
  - SILT 0.730 [0.632, 0.878];
  - Materialistic 0.673 [0.527, 0.795];
  - Mask2Former road marking 0.552 [0.440, 0.724];
  - for comparison, z 0.761 [0.641, 0.854].
- **Combination with z (logistic, leave-one-image-out), paired Δ AUC against z on the same pairs:**
  - SILT +0.047 [−0.044, +0.184];
  - "any label differs" +0.047 [−0.017, +0.151];
  - road marking +0.037 [−0.008, +0.119];
  - Materialistic +0.025 [−0.091, +0.137].
  - All four intervals include 0. **Best point estimate: z + SILT distance**, tied with the descriptive "any label differs".
  - z alone scores 0.702 under leave-one-image-out against 0.761 raw: per-fold intercepts differ when the scores are
    pooled.

### Per cue

- **(c) SILT: the strongest single cue, but a large recall risk.**
  - On i pairs, 44 % have no shadow boundary within 3 px of the located edge (96 % at |dpar| < 1, 65 % at 1–2); b pairs
    42 %.
  - SILT marks 25–85 % of each image as shadow (spot check of 7 images), so its boundaries often fall away from the
    edge we locate.
  - A and B lie on opposite sides of the mask for 77 % of i pairs and 25 % of colour-blind pairs. As a side-assignment
    cue it separates the groups better than the 3 px boundary test, but that was not declared as the cue. **[flag]**
- **(a) Materialistic: moderate AUC with a low i-pair firing rate (7 %).**
  - It fires on 38 % of b pairs. That is correct (b pairs are material boundaries) but would block their relaxation.
  - It fires on 29 % of colour-blind pairs.
  - Cost: about 200 ms per query on an idle GPU (DINO ViT-B/8, 4096 tokens), two queries per pair.
- **(b) Mask2Former road marking: rarely applicable on these images.**
  - Only 9 % of colour-blind pairs have a marking label on exactly one side (0.1 % of i pairs).
  - Its dev AUC (0.745) rests on very few pairs; on the 15 it is 0.536.
  - The descriptive "any label differs" fires on 22 % of colour-blind pairs, 3 % of i pairs and 21 % of b pairs.
- **Data caveat:** colour-blind pairs are few (26 dev / 81 the 15), so every CI is wide. The continuous metric is
  required before any rule is proposed (none is).
- **Licences:**
  - Mask2Former is MIT (its training data is non-commercial).
  - SILT and Materialistic are unlicensed: owner-accepted for internal feasibility only.
