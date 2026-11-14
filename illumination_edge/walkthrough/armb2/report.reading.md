## Reading (2026-11-13; 25 development images; descriptive; variants declared, not tuned)

### Part B

- **Item 3: mixed contours. None of (i)'s or (ii)'s recall cost is on mixed units (0.00 for both, with and without
  084).**
  - Every lost i / b pair was attributed to a dropped unit.
  - Each dropped unit carries pairs of one type only. Of 233 (i) units, 180 carry only m pairs, 47 only i and 6 only b.
  - **[caveat]** "Mixed" is detected only where both a shadow pair and an m / b pair were annotated on the same unit.
    Annotated pairs are sparse along contours, so mixing on unannotated stretches is not ruled out.
  - The item 7 condition (≥ 50 %) is not met, so item 7 is not run.
- **Item 4: shadows near material edges.**
  - i / b pairs whose located edge is within 8 px of a frozen material edge: 206 pairs, **0.181 of all i+b recall
    weight**. Excluding 084: 134 pairs, 0.133.
  - Their |s(4)| is slightly lower than all shadows: median 1.10 vs 1.28. Excluding 084 it is the same (1.29).
  - Distance to the material edge: 0–2 px 67, 2–4 px 48, 4–8 px 91.
  - **Weight split:** major (not thin, not geometry-covered) **0.42**; thin 0.27; not thin but geometry-covered 0.31.
    So about 7.6 % of all i+b weight is major and near a material edge.
  - Excluding 084: major 0.52, thin 0.10, covered 0.38.
  - On 084 the near-material shadows are mostly thin glossy bands: 0.73 thin, 0.15 major.
  - Geometry cover is almost all Laplacian: 109 of 110. With the Laplacian restricted, only 42 stay covered.
  - R-COINC flags: 51 (38 on 084). P-PARALLEL never applies to i / b pairs.
  - **Pairs lost by (ii):** 20 pairs, 0.013 of i+b weight. 59 % of that weight is thin and 27 % is covered (Laplacian),
    leaving 15 % major.
    - 14 of the 20 are on 084, of which 95 % thin.
    - Excluding 084: 6 pairs, 0.006 of weight.
  - **So (ii)'s recall cost is mostly thin or already-covered glossy shadows on 084.** The major near-material weight
    that a material-side rule would put at risk is about 7–8 % of all i+b weight.

### Part C

- **Item 5: H29h is no better than H29.**
  - vs H29, pooled: D(0.25) −0.000 [−0.004, +0.003], D(0.5) +0.002 [−0.002, +0.007]; continuous −0.003.
  - vs step − material: +0.010 [+0.003, +0.018], the same as H29's +0.010.
  - It recovers 4 more arm-B cases than H29 (all at the coarse-hysteresis stage; 2 harmful). It removes 4.0 of 212
    harm (P-SAT 6.1 → 2.5) and costs 0.002 of i+b weight.
  - The likely reason: H29 already skips the coarse check wherever fine strength ≥ 8, so seeding coarse components
    from the same pixels adds support only on their weaker continuations.
- **Item 6: continuation override, not shown.**
  - SM + override vs SM, pooled: D(0.25) +0.004 [−0.002, +0.012].
  - It recovers 8 i+b pairs (0.004 of weight), all R-COINC misses (8 of 42), and no b pairs.
  - It adds 0.004 of long-contour confusion, but no weight-rule harm in any class.
  - H29 + override vs H29: +0.004 [−0.002, +0.012]. The gains are all on dev; on the 15 the change is −0.000.
- **Item 7:** not run (condition not met).
- **Item 8: along-boundary decomposition.**
  - Marked stretches hold 1 of 125 b pairs (0.01) and 14 of 918 m pairs (0.02), including 9 of the 465 confused m
    pairs. H29's material gives 0.01 / 0.02.
  - **For 93 of the 125 b pairs no frozen material contour lies within 3 px of the located edge.** For most b pairs the
    material detector does not mark the boundary at all, so there is nothing to decompose.
  - Where a contour exists at the pair, 27 of 32 b pairs have an unshadowed window within 50 px.
  - The item 9 condition (b ≥ 30 % and m ≤ 5 %) is not met, so item 9 is not run.
