## Reading (2026-11-15)

- **P(a and b) is at most 0.16 at every N and scenario; 0.01–0.05 under the halved and without-030 effects.**
- **(b1) binds.** The dev Δ conf_long on all main-set m pairs (+0.0078) sits just under the +0.01 margin.
  - It comes from two images: taiwei_cui_105 (+0.068) and taiwei_cui_100 (+0.051). Every other image is 0.
  - P(b1) is 0.10–0.16 and does not grow with N.
  - For P(b1) = 0.8 the margin would have to be about +0.018 to +0.024 (last column).
- **(b2) carries no information from dev.** The L proxy (G m pairs that are "lightness-like", 32 thinned pairs) shows
  Δ = 0 on every image, so P(b2) = 1.
  - The synthetic glossy lightness-only rate rose 0.593 → 0.679 (+0.086, above +0.05). The real L risk is therefore
    untested, not shown to be absent.
- **(a) depends on how many benefiting images are drawn.** Only 030 and 105 gain, and no image loses.
  - Unshifted, P(a) equals the share of sets with ≥ 4 benefiting images: with fewer, a bootstrap draw holding none is
    too likely and the lower bound is 0.
  - **[flag]** At the dev effect the shift is negative (−0.005 to −0.008, the ratio estimator's bias), which lifts every
    lower bound above 0. So P(a) = 1.000 there is an artefact; read the unshifted column (0.44 / 0.76 / 0.93).
- **Share with ≥ 4 benefiting images:** 0.44 / 0.76 / 0.93 at N = 20 / 30 / 40.
  - This is identical across scenarios, since the draws are shared and shifting moves no image.
  - **[flag]** "without 030" still draws 030 (shift method). With an 11-image pool, where only 105 benefits, the
    binomial share is 0.10 / 0.29 / 0.50.
