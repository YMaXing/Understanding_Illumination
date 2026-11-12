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

### Gloss evidence (gate on H35 release)

- **Rule:** H35 may release material pixels only in images whose calibrated bias toward neutral (median θ1) is at
  least **θ_gloss = 3.0°**, and only where that image has its own calibration (≥ 3 contours; the pooled fallback never
  qualifies).
- **[flag, owner] Threshold choice:** θ_gloss = 3.0° is about twice the pooled median bias (+1.47°).
- **What it would admit on the 25 development images:** 084 (+6.32°) and baskar_akilan_076 (+3.09°).
- **Just below:** acharya_mrudula_103 (+2.97°) and baskar_akilan_047 (+2.82°).
- **Physics:** an additive neutral term pulls shadow steps toward neutral, and the calibrated bias measures that pull
  on real shadows in the same image.

### Acceptance tolerance (replaces nothing; added to H35's release test)

- **Rule:** after the S correction, a candidate pixel's step direction must lie within the image's own shadow scatter.
  That is |θ1(S) − bias1| ≤ q95_img, the empirical 95th percentile of |θ1 − bias1| over the image's calibration
  contours (noise not removed, because test pixels carry noise too).
- **Pooled fallback:** for images with fewer than 3 contours.
- **[flag, owner]** The alternative is 2 × q68 (spread-based).

### Relation to Study 1e

- On 084, loosening the material tolerance (alpha 0.09 from its σ_ISD 6.4°) recovers the same R-ADD misses H35 targets.
  On step − material it gives a weight recall gain of +0.165 on 084, for +0.024 confusion.
- Study 2 should report H35 variants beside the loosen-only tolerance arm on 084 and on the synthetic glossy sets, so
  the two mechanisms can be compared on the same pairs.

### Reporting additions

- For each variant: images passing the gloss gate; released pixels inside and outside gated images; and the share of
  releases rejected by the tolerance.
