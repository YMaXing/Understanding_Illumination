## Reading (2026-11-13, round 2: anchors excluded; arm A includes WEAK; descriptive, no rule)

- **Contour-level chroma evidence separates chromatic misses from real shadows, best where the step pixel is at the
  boundary.**
  - At D ≥ 4, pooled: (a) all 139 of 220 arm-B cases (49 of 85 harmful); (b) at-boundary only 99 of 132 (46 of 66);
    (c) without P-PATCH / P-REMOTE 114 of 173 (47 of 76).
  - Real shadows flagged: 46 of 954 (|s|-weighted 0.036).
  - At D ≥ 2: 176 of 220 separated; flagged shadows 0.068.
- **Weaker on the 15.** At D ≥ 4, (a): dev 91 of 127, the 15 48 of 93. In (b) the gap narrows: 61 of 77 against 38 of
  55.
- **Arm A carries little evidence** (pooled median 0.0, 0.052 ≥ 4).
  - Its WEAK pairs (44) sit just above lo: median 2.2, 0.57 ≥ 2, 0.14 ≥ 4.
  - Evidence cannot reach arm A at the detector's own thresholds.
- **Glossy 084 is the main shadow-side risk.** 19 of its 54 relaxed i pairs reach D ≥ 4, which is 19 of the 46
  flagged shadows. Excluding 084, 27 of about 900 are flagged.
- **Caveats:**
  - Counts are per pair. A veto on a contour acts on every pair along it.
  - Short contours carry high evidence in general (1–15 px: median 2.8), so the per-pair separation overstates what a
    contour-level rule keeps (see `variants.md`).
