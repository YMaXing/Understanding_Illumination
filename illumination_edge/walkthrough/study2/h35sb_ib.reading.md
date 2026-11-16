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
