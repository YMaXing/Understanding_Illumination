## Reading (reviewer; 2026-11-11)

**Recall:** 7 misses; weighted i+b recall 0.909 (67 pairs). 1 unclassified.
- **R-WEAK 1794169203876 (b, |s4| 3.06, the heaviest miss): really saturation.**
  - Patch A is 100% saturated (red in the crop), and the fine and coarse test windows are only 23% / 9% valid.
  - The step detector's validity mask (sat_frac 0.98) drops the saturated side, so Canny never fires near the edge,
    although the two-sided test reaches 3.36. R-WEAK fires only through "no Canny pixel".
  - There is no recall-side saturation class.
  - Covered by depth + fold + Laplacian, so it is latent.
- **R-WEAK 1794169235751 (b, |s4| 0.34):** a genuinely weak step (eq. 3 step 0.20); depth-covered.
- **R-ISD 1794168811854 (i, |s4| 1.26):** a shadow edge at 6.6° from the ISD, removed by a coinciding material edge.
  Best S does not help (S = 0). Uncovered.
- **R-THIN (2):**
  - 1794168942489: a 5.5 px dark band; the raw step runs 1.4 px off, crossing neither band edge.
  - 1794169130517: 2.6 px wide, no raw step within 14 px.
- **R-COINC (1): 1794169236848** (b), depth-covered.
- **Unclassified 1794169344198 (b):**
  - The raw step is 1.8 px off. raw_edge says "far" because the band-edge test found another opposite-sign edge 13.5 px
    away.
  - But this is a wide step (w 23.8 px), not a thin band, so R-FAREDGE should not apply and it should be R-OFFSET.
  - Fold + Laplacian cover, so it is latent.

**Precision:** 18 m confusions; 3 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 4 / 5 / 11 m pairs (|s|-weighted 0.090 / 0.122 / 0.394);
  - if Laplacian relaxation were restricted: 7 / 8 / 19 (0.173 / 0.205 / 0.633);
  - standalone: any-m 0.516, at the boundary 0.237.
- **Weight-only harm (7 pairs, median 3.0 px from the nearest relaxed pixel):** a large zone-vs-weight gap (0.090 vs
  0.394), as in 079.
- **P-GATING (4; 1 harmful):**
  - 1794169193600: at the boundary, fine D 4.1, no coarse support; harmful.
  - 1794168504760 (P-GATING-OFFSET, LAP-FP?): moved by the extension.
- **P-PATCH (4):** the heaviest (1794168490277, |s4| 1.81) is weight-harmful. 1794168508809 also carries P-SEAM and
  P-SEAM-TEX? (flank roughness above 0.1).
- **P-FAR (3):** at the 94th–97th depth percentile, all Laplacian-only latent. None is harmful now; 2 / 2 / 3 if
  Laplacian relaxation were restricted.
- **P-COLOURBLIND (3; 2–3 harmful):** lightness-like steps of 5–6°, pair D 1.2–2.0. One carries P-COLOURBLIND-WEAK
  (D 2.0) and P-FOLD-SHADING?.
- **P-OFFSET (1):** LAP-FP?, latent.

**Unclassified (3):**
- **1794168685850 (harmful under all three rules): brick and mortar.**
  - The material detector sees the boundary at both scales (fine D 8.3, coarse D 4.3, coarse support), but the
    nearest material edge is 8.9 px from the segment and 10 px from the step pixels.
  - So the evidence is there but the final edge is missing: non-maximum suppression, hysteresis or the 10 px minimum
    length removed it.
- **1794168519614: a grass clump on the pavement.**
  - Material edge at the boundary; the surviving step pixels are 6.6 px off, inside the clump.
  - Not parallel (P-PARALLEL fails on angle): clump texture.
- **1794168502679: a junction of crossing light lines** (rails or joints), 2.6 px off.
  - Pair chroma present (D 5.5), but the detector's fine D is only 2.2 (D_mu 1.5, D_tex 1.6), the reverse of 076's
    1788351.

## Proposed QUEUE.md edits (from 083)

1. **R-SAT recall class.**
   - Rule: the raw step misses and the step detector's input is saturated at the edge (fine test window valid
     fraction < 0.5, or a patch ≥ 50% saturated). The validity mask then removes the edge before Canny.
   - Order: first among recall classes (context first, as for precision).
   - Case: 1794169203876.
2. **R-FAREDGE only for thin bands.** For a non-thin step with the raw step 1–3 px off, use R-OFFSET as before.
   - Case: 1794169344198.
3. **Material-edge suppression descriptor:** at the boundary, is there a fine NMS peak above lo, is it inside coarse
   support, and how long is its connected component (vs min_len 10)? This tells "evidence present but the edge was
   removed after the evidence stage" (NMS / hysteresis / length) apart from the other mechanisms.
   - Case: 1794168685850.
   - A class to be decided once the descriptor exists.
4. 1794168519614 (clump texture) and 1794168502679 (line junction) stay unclassified; no rule proposed.

## Applied after the review (2026-11-11)

- **R-SAT** (now the first recall class): 1794169203876 moves R-WEAK → **R-SAT** (patch A 100% saturated, test window
  23% valid).
- **Far-edge label only for thin bands:** 1794169344198 moves unclassified → **R-OFFSET** (raw step 1.8 px off a 24 px
  wide step). 083's recall now has 0 unclassified.
- **Material-edge suppression stage** for 1794168685850: **fine min length**.
  - A fine NMS peak above lo sits at the boundary, inside coarse support, but its connected piece within support is
    8 px, under min_len 10. So the detector removes this material edge at the last stage.
- **Across the 7 walked images** (75 m confusions with fine D ≥ lo at the boundary):
  - material edge kept at the boundary 26 (confused anyway: offset, parallel, etc.);
  - coarse hysteresis 25 (a coarse candidate exists but never reaches hi);
  - no coarse candidate 20;
  - fine min length 4;
  - fine NMS and coarse min length 0.
- **All dev:** kept 75, coarse hysteresis 51, no coarse candidate 36, fine min length 6.
- **Held-out:** no coarse candidate 79, kept 69, coarse hysteresis 28, fine min length 9, coarse min length 3, fine
  NMS 1.
- No class yet.

## After the 084 review (2026-11-11)

- 1794168502679 (line junction): unclassified → **P-SCALE?** (provisional class: pair D 5.5 ≥ hi, fine D 2.2).
