## Reading (2026-11-12; image only)

- **The specular-highlight score fails the GLOSSY_PROTOCOL calibration check.**
  - 084 has no counted highlight: G = 0, the 33rd percentile, rank 172 of 503.
  - The matte dev images 075 and 076 rank in the top 12% (flagged), while 082 is at G = 0.
  - Of the 40 glossy dev images only 10 are flagged (A 8 / 27, B 1 / 5, C 0 / 3, D 1 / 5). Their median percentile
    is 0.33, the same as an image with G = 0.
- **The cause:** two thirds of the pool have no near-neutral highlight on a chromatic surface at all (G = 0 for 66%).
  The threshold T (the 80th percentile, G = 0.61) is set by the minority that do.
  - The gloss in 084 and in most category-A images is a sheen or an additive term on shadowed surfaces. It does not
    show as small saturated-white highlights.
- **Consequence:** the GLOSSY_PROTOCOL selection cannot be used as drafted. Per §2 the criterion may be revised on dev
  only.
  - Note: the calibrated bias, the obvious image-only alternative, was found not to be gloss-specific (C/D look like
    A).
  - **[flag, owner]** A revised criterion needs your decision before any selection. No revision has been attempted.
