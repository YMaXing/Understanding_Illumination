## Reading (reviewer; 2026-11-11)

**Recall:** 2 misses; weighted i+b recall 0.957. Both are R-ISD and uncovered.
- **t=1794167053496 and 1794167065411:** shadow edges in the dark scene. The raw step fires on the edge (raw edge
  "near"), but a material edge coincides with it (d_mat ≤ 0.4), so subtraction removes it.
- **The steps are 8.8° and 9.3° from the map ISD.**
  - Best S (786 / 805 counts) lowers that to 4.9° / 6.2°: a substantial partial additive effect, but not below 3.4°,
    so R-ADD doesn't apply.
  - These look like ISD error plus an additive term.
- **No geometric cover:** both are real recall losses whatever the geometry.

**Precision:** 12 m confusions, 0 unclassified.
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 4 confusions, 2 / 2 / 6 of all m pairs (|s|-weighted 0.079 / 0.079 / 0.297);
  - if Laplacian relaxation were restricted: 3 / 4 / 9 m pairs (0.172 / 0.224 / 0.524);
  - standalone: any-m 0.750, at the boundary 0.555.
- **079 has the largest zone-vs-weight gap so far** (0.079 vs 0.297).
  - Two of the six weight-harmful m pairs (1794167242979, 1794167337148) have **no** centre-rule detection at all.
  - A nearby detection's soft band (2 px plateau plus σ = 1 px fall-off) reaches their boundary.
  - Direct support for H33 (soft-map width).
- **P-COLOURBLIND (5, all latent through the fold channel, normal change 50–68°):** kerb top / kerb face / road
  boundaries.
  - Lightness-only (angle 1.9–6.0°, pair D ≤ 1.9) on real folds, with depth edges at 2 of them.
  - **A label-semantics question:** if both sides are the same concrete, the lightness step is orientation shading
    (illumination), not material. Geometry relaxes them in either case, so they are harmless and robust: fold, not
    Laplacian.
  - The same holds for the seam 1720792 (fold, 47°).
- **P-FAR (2):** 1364418 (dark/noisy, at the 100th depth percentile) and 1361215 (LAP-FP?). Both are Laplacian-only
  latent, harmful under the weight rule only (1364418).
- **P-SEAM (3):** 1720792 (above), 1346522 (weight-harmful) and 1278417 (zone-harmful, tiny weight 0.13).
- **P-OFFSET (1): 1293648,** the weed patch at the pavement. Material edge 2.2 px from the step pixels; harmful under
  all three rules.
- **P-DARK (1): 1356478** (σ 0.040, at the limit), Laplacian-only latent.
- **H32:** none of the zone-harmful confusions carries the thin-band or paired-edge flag; 1 of 4 weight-harmful
  (|s|-weighted 0.16).

**LABEL?:** none by the rule; see the fold-shading question above.

## Applied after review (2026-11-11)

- **R-ADD-PARTIAL** on both R-ISD misses (8.8 → 4.9°, 9.3 → 6.2°).
- **P-FOLD-SHADING?** on the 6 fold-covered confusions above. Relaxation there is physically correct: orientation
  shading is an illumination change.
  - The sensitivity line, excluding the 9 m pairs that meet the rule (6 confused, 3 not): harm |s|-weighted, zone /
    strict / weight, 0.139 / 0.139 / 0.524 (now) and 0.304 / 0.304 / 0.833 (if Laplacian relaxation were restricted);
    standalone any-m 0.649.
  - The *shares* rise because the excluded pairs were harmless, latent confusions.
- **Weight-only harm distances** (located boundary to the nearest step − material pixel): 1.9 / 1.5 px for the two
  pairs without a centre-rule detection, 1.8 / 1.9 px for the others. All lie inside the soft map's 2 px plateau.

## Proposed QUEUE.md edits (from 079; all approved 2026-11-11 and applied)

1. **R-ADD-PARTIAL flag** for R-ISD misses where best S lowers the angle to the ISD by ≥ 2° without reaching 3.4°.
   - It separates "ISD error only" from "ISD error plus additive term".
   - Cases: 1794167053496 (8.8 → 4.9°), 1794167065411 (9.3 → 6.2°).
2. **P-FOLD-SHADING? soft flag:** an m pair with no or weak chroma evidence, covered by the fold channel, with a normal
   change > 30° across the boundary. The lightness step may be orientation shading, not material: a label-semantics
   question, not a detector failure.
   - Cases: 1717869, 1714873, 1715630, 1714078, 1721695, 1720792.
3. **H33 input:** for weight-only harm (weight-harmful but not zone-harmful), record the distance from the boundary to
   the nearest w_illum < 0.5 detection pixel. That is the fall-off reach H33 will vary.
   - Cases: 1242979, 1337148 (no centre-rule detection), 1346522, 1364418.
