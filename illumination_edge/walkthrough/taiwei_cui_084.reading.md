## Reading (reviewer; 2026-11-11)

084 is the blue-wall siding scene: 101 i/b and 100 m pairs, 23% of v2.

**Recall:** 48 misses; weighted i+b recall 0.644 (0.525 unweighted). 0 unclassified.
- **R-ADD (47, 0.94 of the missed |s|):** all removed by material subtraction.
  - The material edge lies on the shadow edge (d_mat 0.0–0.2). Best S (median 409 counts) takes the angle to the ISD
    from 10–16° down to 0.3–2.8°.
  - A2(e) showed the chroma the material detector saw vanishes once S is removed (37 / 38 thin ones).
  - So 084's recall loss is one mechanism, the additive term, on the wall's shadow edges (F1 included).
- **Geometry:** it covers 39 of the 48, but mostly through the Laplacian channel (33, of which 13 are LAP-FP?); depth or
  fold covers only 6. If Laplacian relaxation were restricted, **42 of the 48 misses would be uncovered**.
- **R-COINC (1): 1794169744604** (b, |s4| 2.27), depth-covered.

**Precision:** 48 m confusions, 2 unclassified, 1 LABEL? (soft).
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 4 m pairs (|s|-weighted 0.039 / 0.039 / 0.055);
  - if Laplacian relaxation were restricted: 10 / 11 / 18 (0.158 / 0.170 / 0.238);
  - standalone: any-m 0.544, at the boundary 0.257.
- **Geometry does most of the work here:** 43 of 48 confusions are latent, and 33 of those are depth or fold. That is
  more robust than in 070 or 083.
- **P-PATCH (16, the largest class):** many detections inside the patches, on the siding ridges.
- **P-OFFSET (9), P-SEAM (7), P-GATING (6), P-FAR (6):** almost all latent. Only P-DARK 1794169464527 (a dark object
  in shadow, σ 0.052; fine min length, piece 6 px) is harmful now.
- **Material-edge suppression stage** (48 confusions with fine D ≥ lo): kept 25, coarse hysteresis 15, no coarse
  candidate 6, fine min length 2.

**Unclassified (2):**
- **1794169457051 (zone-harmful): patch chroma, detector blind.** A cluttered object with highlights.
  - Pair chroma is clear (D 8.1, angle 77.9°), but the detector's fine D at the boundary is only 2.1 (D_mu 1.4,
    D_tex 1.5), with no coarse candidate.
  - Same pattern as 083's 1794168502679 (pair D 5.5, fine D 2.2).
- **1794169555225: the neighbouring siding ridge.** The material edge is kept at the boundary, and the surviving step
  line is 8.8 px off, on the next ridge. Just beyond P-PARALLEL's 8 px window; the ridges are periodic.

**LABEL? (soft): 1794169700989** (P-GATING): the dark side is 1.17 × the shadow reference and the bright side 1.48 ×
the lit one, with a shadow-sized along-ISD step. Rule only.

## Proposed QUEUE.md edits (from 084)

1. **P-SCALE? class (patch chroma, detector blind)** after P-GATING.
   - Rule: near the boundary, valid, pair chroma D_pair ≥ hi, but the detector's fine D < hi at the boundary. The
     chroma difference exists at patch scale but not inside the detector's 4 px half-disks (an intermediate band,
     clutter, or the A / B patches beyond a transition).
   - Counts now: dev 5 (3 unclassified: 084's 1457051, 083's 1502679 and one in 090, not yet walked; the others are
     P-SEAM and P-FAR primaries), held-out 7 (5 unclassified).
   - It would absorb 8 unclassified cases across both sets.
2. No rule for 1794169555225 (periodic siding at 8.8 px). I checked a repeated-parallel-lines descriptor (≥ 3 raw-step
   crossings on the segment): it hits 38 dev confusions, mostly seams, so it doesn't separate. The case stays
   unclassified.

## Applied after the review (2026-11-11)

- 1794169457051: unclassified → **P-SCALE?** (provisional class: pair D 8.1, fine D 2.1). 084 now has 1 unclassified
  confusion (the siding ridge, 1794169555225; no rule, by decision).
