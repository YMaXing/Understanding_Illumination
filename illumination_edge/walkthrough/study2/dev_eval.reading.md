## Reading (2026-11-15; 12 glossy dev images; development data, descriptive; thinned 30 px primary)

- **H35 does nothing measurable on the glossy risk measures, in either base.**
  - On the main G set, SM + H35 vs SM and H29 + H35 vs H29 change no pair: Δrecall 0, Δconf_long 0, and empty per-pair
    lists (a1) and (a2).
  - H35 releases few material pixels: 0–514 per image, about 700 in total on step − material. None of them changes the
    relaxation of a G pair.
  - On the whole main set, H35 newly confuses one non-G m pair's long-contour zone (Δconf_long +0.005; D(0.25) −0.001).
  - **Bare-metal misfire check: clean.** No released pixel lies near any of the 31 bare-metal pairs, and no bare-metal
    pair changes.
- **There is room to improve on glossy shadows.** Baseline G i/b recall is 0.796 (thinned; 0.775 all pairs), against
  0.970 on matte i/b in the same images.
  - The step − material G i/b misses carry 0.222 of the G i/b weight (thinned; 48 of 194 pairs).
  - **R-ADD dominates them: 0.78 of the missed weight**, which is 0.17 of all G i/b weight. These are shadows the material
    subtraction removes where a neutral additive term would make the step shadow-consistent, i.e. exactly H35's target.
  - The rest: R-ISD 0.08, R-WEAK 0.06, R-THIN 0.06.
- **So H35's constraints block it on its own target cases.**
  - The fitted S sits at its bound (the region's darkest 5 × 5 pixel) on up to 0.35 of surfaces: taiwei_cui_105 0.35,
    taiwei_cui_097 0.28, adke_neel_037 0.26.
  - Most surfaces release nothing.
  - **[hypothesis, not checked]** The darkest-pixel bound (or the shared-S / direction constraints) stops the release at
    the R-ADD misses. A per-miss check of which constraint fails would test this; it was not part of the plan and was not
    run.
- **H29 vs step − material** (G set, thinned):
  - G m conf_long 0.179 → 0.161, G i/b recall 0.796 → 0.789; D(0.25) −0.003 [−0.012, +0.015], not shown.
  - On glass-side m pairs H29 cuts confusion strongly: 0.366 → 0.096.
- **Loosen-only α (k = 1)** raised α on 6 of the 12 images (to 0.084–0.090).
  - It adds G m confusion (0.179 → 0.227; the 097 bands 0.76 → 0.86) for little recall (+0.005).
  - G set D(0.25): −0.007 [−0.027, +0.016].
  - Whole main set: −0.013 [−0.026, −0.003], worse than step − material. On all pairs the G-set point estimate is
    positive (+0.019) but its CI includes 0.
- **The 097 bands** (lightness-only glossy bands) are confused at 0.76 by step − material, the colour-blind failure on a
  glossy surface. No arm reduces it.
- **Strata (reported separately):**
  - glass-over-backing: i/b recall 1.00 (4); its 4 m pairs are all confused (1.00) under every arm.
  - glass-side: m conf_long 0.37 (SM), 0.10 (H29).
  - bare-metal: m conf_long 0.62 under every arm. H35 never touches it.
- **Caveats:**
  - 12 images; per-image n is small (G i/b per image 0–54 thinned).
  - Development data, and the frozen detector had run on these images before.
  - All CIs are descriptive.
