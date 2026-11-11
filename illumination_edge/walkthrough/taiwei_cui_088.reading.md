## Reading (reviewer; 2026-11-11)

**Recall:** 3 misses; i+b recall 0.932 unweighted / 0.887 weighted (44 pairs; the misses are heavy). 0 unclassified.
- **R-COINC (3):** all removed by subtraction on coincident edges, all covered by depth or fold, so they stay covered
  even if Laplacian relaxation were restricted.

**Precision:** 37 m confusions (of 78 m pairs); 5 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 11 / 12 / 16 m pairs (|s|-weighted 0.160 / 0.173 / 0.223);
  - if Laplacian relaxation were restricted: 17 / 17 / 22 (0.266 / 0.266 / 0.323);
  - standalone: any-m 0.568, at the boundary 0.385.
- **P-SEAM (13, the largest class; 6 harmful):**
  - The 6 harmful seams have no geometric cover (dips 0.34–1.75 log, 2.5–5 px).
  - The other 7 are covered by depth or fold, so they are latent and robust.
  - 2 carry P-SEAM-TEX? (1794170393499, harmful; 1794170702764, latent).
- **P-FAR (5): all Laplacian-only covers flagged LAP-FP?.** None is harmful now, but all 5 become harmful if Laplacian
  relaxation were restricted. This is the image's whole Laplacian sensitivity.
- **P-OFFSET (3; 2 harmful), P-COLOURBLIND (2; both harmful), P-GATING (2; 1 harmful), P-PATCH (5; weight-harmful 2),
  P-DARK (1), P-PARALLEL (1).**
- **Material-edge suppression** (36 with fine D ≥ lo): kept 20, no coarse candidate 10, coarse hysteresis 6.

**Unclassified (5):**
- **1794170417792 and 1794170406186: remote detections.** The nearest detection on the segment is 27.4 / 36.4 px from
  the located material boundary.
  - These long m segments cross some other edge far from the boundary; the boundary itself is not relaxed.
  - Harmless under every rule. An annotation-geometry artifact, like P-PATCH.
- **1794170627126 and 1794170624313:** material edge kept at the boundary, surviving step 9.3 / 6.6 px off. Parallel-like,
  but beyond P-PARALLEL's 8 px, or 2c (shading band) and not parallel. Both depth + fold + Laplacian latent.
- **1794170782232 (strict- and weight-harmful): evidence at both scales, edge elsewhere.**
  - Fine D 7.8 and coarse D 4.1 at the boundary, coarse support, pair D 7.6. The nearest material edge is 9.5 px
    from the step pixels.
  - The fine NMS candidates near the zone fall outside support, so the stage reads "no coarse candidate".
  - Like 083's brick case, the material edge exists nearby but not on this boundary.
  - Laplacian-only cover (LAP-FP?).

## Proposed QUEUE.md edits (from 088)

1. **P-REMOTE context class** (annotation geometry), after P-PATCH.
   - Rule: the nearest detection on the segment is > 12 px from the located boundary (beyond the soft map's reach and
     P-PARALLEL's 8 px window), and not inside a patch.
   - The material boundary is not relaxed; the long m segment crosses another edge.
   - **Threshold choice:** a first count at > 8 px lumped in three 8.8–9.3 px cases (084's siding ridge, which you
     decided to leave without a rule; 088's 1794170627126; one in 090). Dev distances above 8 px are 8.8, 9.3, 9.3,
     27.4 and 36.4, so 12 px separates the truly remote ones.
   - Counts at > 12 px: dev 2 (088's 1794170417792 and 1794170406186, both currently unclassified), held-out 6 (4
     unclassified, 2 P-FAR). None is harmful under any rule.
   - Held-out has 6 more cases between 8 and 12 px (8.0–10.8). They stay where they are.
2. No rule yet for 1794170782232 (evidence at both scales, edge displaced). It stays unclassified with 083's brick
   case as a reference.

## Applied after the review (2026-11-11)

- **P-REMOTE** (context class after P-PATCH, nearest detection > 12 px from the boundary): 1794170417792 (27.4 px) and
  1794170406186 (36.4 px) move from unclassified to P-REMOTE. On held-out, 6 move (4 from unclassified, 2 from P-FAR).
- **Why the two parallel-like detections are not P-PARALLEL.** Both have the material edge at the boundary
  (mat_at_edge) and valid pixels; each fails a different condition:
  - 1794170627126 fails **distance**: the surviving step line is 9.3 px off, beyond the 4–8 px window. Its orientation
    passes (8.2° from the material contour, limit 20°).
  - 1794170624313 fails **orientation**: 6.6 px off is inside the window, but its contour is 34.0° from the material
    contour. It is category 2c (a shading band whose principal axis follows the boundary on a larger scale, while the
    local orientation at the crossing differs).
- **P-SEAM-TEX?:** 2 of 088's 13 P-SEAM cases carry it: 1794170393499 (harmful) and 1794170702764 (latent).
- **Suppression table:** 1794170782232 and 083's 1794168685850 are grouped as "material evidence at the boundary, edge
  lost or displaced" (stages: no coarse candidate / fine min length).
- 088 now has 3 unclassified confusions: the two parallel-like ones above and 1794170782232.
