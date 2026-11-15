## Reading (2026-11-15; 12 glossy dev images; development data, descriptive)

- **The darkest-pixel bound blocks H35 on its own target misses.**
  - Of the 21 main-set G i/b misses classed R-ADD (thinned; 38 all pairs), the first failing condition is the
    darkest-pixel bound for 18, |s|-weighted 0.92 (all pairs 0.94).
  - Neutrality is next: 2 pairs, 0.06, both on acharya_mrudula_072.
  - 1 pair has no raw step pixel near its segment, so no release can help (0.02).
  - Surface-shared S and the direction cosine never fail first and are never sole blockers.
- **Sole blockers:**
  - dropping the bound alone recovers 16 of 21 (0.83);
  - dropping the release threshold (D < 2) alone recovers 17 (0.86);
  - neutrality alone recovers 1.
  - So under the bound, the best neutral S lowers D but not below 2. **The bound and the threshold bind together; the
    bound is the lever.**
- **The misses are concentrated:** 15 of the 21 are on baskar_akilan_030 and 3 on taiwei_cui_105. Any variant's effect
  will rest on 2–3 images.
- **The unconstrained ceiling** (per-pixel neutral S, no bound, no direction, D < 2; H35's own ablation):
  - G i/b recall 0.796 → 0.938 on step − material (0.789 → 0.938 on H29): 18 of the 194 thinned G i/b pairs newly
    relaxed.
  - G m conf_long 0.179 → 0.196 (3 G m pairs newly confused).
  - Main G set D(0.25) +0.137 [+0.006, +0.204] (SM base) and +0.145 [+0.006, +0.216] (H29 base). D(0.5) CIs touch 0;
    LOO ranges are positive.
  - **The cost is outside the G set:** 11 main-set m pairs newly confused (whole-main-set conf_long 0.274 → 0.312).
    Whole main set D(0.25) +0.035 [−0.006, +0.091], not shown.
  - **Bare-metal misfire check:** 1 released pixel near 1 of 31 bare-metal pairs; no bare-metal pair changes.
- **What the ceiling means:** almost all of the glossy shadow gap (0.80 vs 0.97 on matte) is recoverable by the
  additive model when the bound is lifted. The price is extra confusion on non-glossy material boundaries. The question
  for item 3 is whether a bound that is looser than the darkest pixel but still physical keeps most of the gain and less
  of that cost.
