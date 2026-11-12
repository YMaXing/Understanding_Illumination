## Reading (2026-11-12; numbers only; no overlays rendered or exported)

- **Coverage:** 33 of the 40 glossy images calibrate (≥ 3 continuing contours). Four of the 27 category-A images do
  not, so a gate would give them no release.
- **The medians barely separate:** A +2.09°, B +3.11°, C/D +1.82°, the 25 development images +1.47°.
  - A gate centred on the medians (mid +1.78°, s 0.25°) is a near-step function. It would release on 35% of the
    development images.
- **The upper tails separate.** Share of calibrated images with bias ≥ 3°: A 0.39, B 0.60, C/D 0.40, development
  0.10.
- **Proposal (to declare): the 75th-percentile gate**, g = 1 / (1 + exp(−(bias − 3.07°) / 0.44°)).
  - g = 0.12 at the development images' 75th percentile (+2.19°) and 0.88 at category A's (+3.96°).
  - Mean g: A 0.38, B 0.48, C/D 0.32, development 0.14.
  - Share with g ≥ 0.5: A 0.35, B 0.60, C/D 0.40, development 0.10. On the development images that admits 084
    (+6.32°) and baskar_akilan_076 (+3.09°).
- **[flag, owner] C/D look like A.** The bias is not specific to the audited gloss categories: it looks scene-level
  (ambient or sky light, or a sheen anywhere in the scene), not specific to the shadowed surface.
  - The gate therefore selects images where shadow steps lean toward neutral, whatever the cause. H35's surface-level
    tests (shared S, bound, tolerance) must still do the per-surface work.
