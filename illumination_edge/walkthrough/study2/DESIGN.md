# Study 2 design: glossy variants of H35 (draft; not run)

Status: design only (2026-11-12). Data: synthetic, plus dev 084 descriptively. The validation-era freeze is unchanged.

## Variants (owner, 2026-11-11), each defined before running

- **(a) Percentile bound.** The darkest-pixel bound comes from a low percentile of same-surface pixels: same
  S-corrected chroma, within 0.05.
- **(b) Coloured S.** S is constrained to the line between the image's direct and ambient illuminant colours, instead
  of neutral.
- **(c) Scene-calibrated S.**
  1. Estimate the shadow magnitude k from matte i-like contours elsewhere in the image, per surface orientation (geom
     normals).
  2. Compute S = shadow − (lit − shadow) / (exp(k v) − 1) per channel.
  3. Accept only if S ≥ 0, consistent along the surface, and colour-plausible.
- **Synthetic:** a coloured-S glossy variant (S tinted toward sky or sunlight colour), beside glossy and glossy
  lightness-only. Report glossy shadow recall and lightness-only illumination rates per variant.

## Added 2026-11-12 (owner): calibration-based gloss evidence and tolerance

The source is the per-image calibration of Study 1d: extended-continuation contours of the frozen detector,
calibrated once, with no feedback loop.

### Gloss evidence: a soft gate on H35's release (revised 2026-11-12, owner: do not fix 3.0°)

- **Calibration:** the 40 glossy dev images were calibrated with the frozen detector (`study2_gate.py`;
  `walkthrough/study2/gate.md`; numbers only).
- **Proposed gate (to declare):** g(bias) = 1 / (1 + exp(−(bias − 3.07°) / 0.44°)) multiplies H35's release strength.
  - Midpoint and slope come from the 75th percentiles of the 25 development images (+2.19°) and of category A
    (+3.96°), giving g = 0.12 and 0.88 there.
  - Uncalibrated images (< 3 contours): g = 0.
- **[flag]** The medians overlap (development +1.47°, A +2.09°, C/D +1.82°), so a median-based gate is rejected.
- **How g enters H35:** g scales the fitted S (S_eff = g S) before the release test. At g = 0 nothing is released; at
  g = 1, H35 runs as frozen.

### Acceptance tolerance (owner, 2026-11-12): 2 × the image's 68th-percentile scatter

- **Rule:** after the S correction, a candidate pixel's step direction must satisfy |θ1(S) − bias1| ≤ 2 × q68_img.
  q68_img is the empirical 68th percentile of |θ1 − bias1| over the image's calibration contours, noise not removed.
- **Pooled fallback:** for images with fewer than 3 contours (where g = 0 anyway).

### Relation to Study 1e

- On 084, loosening the material tolerance (alpha 0.09 from its σ_ISD 6.4°) recovers the same R-ADD misses H35 targets.
  On step − material it gives a weight recall gain of +0.165 on 084, for +0.024 confusion.
- Study 2 should report H35 variants beside the loosen-only tolerance arm on 084 and on the synthetic glossy sets, so
  the two mechanisms can be compared on the same pairs.

### Reporting additions

- For each variant: images passing the gloss gate; released pixels inside and outside gated images; and the share of
  releases rejected by the tolerance.
