## Reading (reviewer; 2026-11-11)

**Recall:** 7 misses, none unclassified. Weighted i+b recall 0.807.
- **R-COINC (5, 0.72 of the missed |s|):** the grass / road b pairs (F11 and the four with it, E20).
  - All removed by subtraction (d_raw 0, d_mat ≤ 0.5).
  - All covered by depth (+ fold or Laplacian), so none is uncovered even if Laplacian relaxation were restricted.
  - Harmless today and robust to the geometry restriction.
- **R-ADD (1): F12.**
  - The raw step runs parallel 2.7 px off (raw edge "neither (parallel run)", so R-OFFSET stays).
  - Best S 3294 aligns the step (3.4° → 0.6°).
  - No geometric cover.
- **R-THIN (1): F13.** A 5.0 px dark band with no raw step within 3 px (raw edge "neither"); no geometric cover.
- **If Laplacian relaxation were restricted:** 2 misses uncovered (F12, F13); both are uncovered today anyway.

**Precision:** 26 m confusions; 0 unclassified after the two approved edits (3 before).
- **Harm, m pairs (|s|-weighted):**
  - now: zone 9 / strict 11 / weight 18 (0.195 / 0.257 / 0.391);
  - if Laplacian relaxation were restricted: 11 / 11 / 21 (0.257 / 0.257 / 0.437);
  - standalone (no geometric cover): any-m 0.520, at the boundary 0.298.
- **075 is mostly harmful now:** only 9 of 26 confusions are latent (5 Laplacian-only, 3 of them LAP-FP?; 4 depth or
  fold). The image's harm is driven by what step − material does, not by geometry.
- **Harmful classes now (zone / strict / weight):**
  - P-GATING 3 / 3 / 3: the bright stripes F16–F18, 5–9 px wide;
  - P-SEAM 2 / 2 / 7;
  - P-COLOURBLIND 2 / 2 / 2: the white road line, F20 and F21;
  - P-SAT 1 / 3 / 3: F15, F19, t=1794171641006;
  - P-OFFSET 1 / 1 / 1: F14.
- **P-SEAM (9, the largest class):**
  - F22–F24 (the joints);
  - the dark rims around the light arch shapes (t=1794171649570 and 1651044), where the step line runs along the
    rim's outer edge 6–7.5 px from the boundary;
  - 1636853 (2.1 px off, a 6 px groove with fine D 17.8 and no coarse support; P-GATING flag too).
- **P-SAT (3):** F15 and F19 (patch B fully saturated), and t=1794171641006 (fine half-disk only 29% valid; latent,
  Laplacian-only).
- **P-PATCH (2):** t=1794171624864 (12 px off, inside a patch, no cover) and 1599081 (LAP-FP?).

**Reclassified under the two approved edits (2026-11-11):**

| t | before | now | flags |
|---|---|---|---|
| 1794171646951 | unclassified | **P-PARALLEL** | P-PARALLEL (4.5 px off, 6.5°) |
| 1794171642560 | unclassified | **P-PARALLEL** | P-PARALLEL (5.2 px off, 0.0°), P-LATENT-LAP, P-LABEL? |
| 1794171602793 | unclassified | **P-COLOURBLIND** | P-COLOURBLIND-WEAK (pair D 3.4, fine D 2.0), P-LATENT-GEO, P-FOLD-SHADING? (added after the 079 review) |
| 1794171651044 | P-SEAM | P-SEAM | + P-PARALLEL flag (5.9 px, 5.0°) |
| 1794171594657 | P-SEAM | P-SEAM | + P-PARALLEL flag (6.3 px, 0.6°) |
| 1794171649570 | P-SEAM | P-SEAM | **no** P-PARALLEL flag: on the curved arch contour the step line is 24.6° off the material contour (limit 20°) |

**Updated precision table (075):**
- P-SEAM 9, P-GATING 4, P-SAT 3, P-COLOURBLIND 3 (1 weak), P-PATCH 2, P-OFFSET 2, P-PARALLEL 2, P-DARK 1,
  unclassified 0.
- P-PARALLEL harm: zone / strict / weight 0 / 0 / 1 now, 0 / 0 / 2 if Laplacian relaxation were restricted.
- Image totals unchanged (harm |s|-weighted 0.195 / 0.257 / 0.391).

**What the parallel line is (cross-profiles, `taiwei_cui_075/XPROF_*.png`; mean log RGB, along-ISD and in-plane change
relative to patch A):**
- **1646951: a dark rim, shadow-like.**
  - The light shape (9.46) drops at its material edge (t 6.7) into a 4 px dark rim (t 8–11, about 6.8).
  - Then it rises 0.4 to the dark background (t ≥ 12, 7.1–7.5).
  - The rim differs from the background along the ISD (−4.5 vs −4.0) with the same in-plane chroma (0.5–0.8 vs about
    0.5), so it looks like a narrow shadow or dark outline around a raised shape.
  - step − material survives on the rim's **outer** edge (t 12.0); the raw step on the material edge (t 7.0) was
    subtracted.
  - Not a bevel highlight or a halo (no bright band).
- **1642560: a real lit-strip edge alongside the boundary.**
  - From A (dark, 7.1) a 10 px bright strip rises at t 10.6 and falls at t 21.2 (+2.9 along the ISD, in-plane ≤ 0.3).
  - The surviving step lines are the strip's two edges. The material edge (t 16.9) and patch B lie **inside** the
    strip.
  - So A and B differ almost only along the ISD: this "m" pair looks like an illumination pair (i or b), which
    supports its soft LABEL? flag.

**Queue item 8, orientation-aware windows (`../item8_orientation.md`):** step − material minus raw pixels within k px
of a parallel (< 20°) material edge.

| set | k = 4 | k = 6 | k = 8 |
|---|---|---|---|
| i+b recall cost, dev (unweighted / weighted) | −0.040 / −0.026 | −0.064 / −0.049 | −0.086 / −0.074 |
| i+b recall cost, dev without 084 | −0.011 / −0.010 | −0.028 / −0.027 | −0.054 / −0.054 |
| i+b recall cost, held-out | −0.015 / −0.018 | −0.039 / −0.045 | −0.055 / −0.065 |
| any-m confusion (weighted), dev / held-out; baseline 0.538 / 0.740 | 0.440 / 0.688 | 0.365 / 0.635 | 0.314 / 0.620 |
| harm, zone rule (weighted), dev / held-out; baseline 0.150 / 0.248 | 0.122 / 0.219 | 0.111 / 0.211 | 0.107 / 0.207 |

**LABEL? (soft flag, 3; rule only, no verdicts; 1642560 now supported by its cross-profile):**
- t=1794171642560 (unclassified), 1643690 (P-DARK), 1649570 (P-SEAM).
- All three have a shadow-sized along-ISD step (0.88–1.28 × the image's i-pair median), with the dark side at
  0.71–0.81 × the shadow reference.
- The crops don't show a clear label error: 1649570 and 1642560 sit on rimmed or structured boundaries. Your call; no
  edit.

## Proposed QUEUE.md edits (from 075; both approved 2026-11-11 and applied)

1. **Parallel double edge (offset beyond the near rule).**
   - For m confusions where a material edge crosses the segment at the located boundary (d_mat ≤ 1 px), and the
     surviving step pixels lie 4–8 px off it on a contour parallel (< 20°) to that material contour: flag
     P-PARALLEL.
   - Report it under P-OFFSET (cap extended to 8 px for this geometry), or as its own class; your choice.
   - Cases: 1646951, 1642560 (both unclassified now), 1649570 and 1651044 (P-SEAM primary now, flag only).
2. **Weak chroma evidence (lo ≤ D_pair < hi, fine D < hi) at or near the boundary.**
   - No class covers this band.
   - Proposed: P-COLOURBLIND-WEAK as a sub-flag of P-COLOURBLIND, or a new class after P-COLOURBLIND.
   - Case: 1602793. To be checked against the other dev images before fixing a rule.
