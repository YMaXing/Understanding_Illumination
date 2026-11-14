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
