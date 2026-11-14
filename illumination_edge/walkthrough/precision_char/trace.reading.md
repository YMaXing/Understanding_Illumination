## Reading (2026-11-13, round 2: anchors excluded; descriptive; dev = discovery, the 15 = confirmation)

**The top stage is the same in all three versions: the material edge is found but is not subtracted from the step.
Its share depends on which cases count.**

- **Share of "subtraction offset > 2 px"** (|s|-weighted), pooled; the dev and the 15 split is in the table above:
  - (a) all 220 cases: **0.56** (dev 0.52, the 15 0.60), median offset 3.2 px;
  - (b) without the 88 on-segment linkages: **0.39** (dev 0.31, the 15 0.47), median offset 2.2 px;
  - (c) without P-PATCH / P-REMOTE: **0.50** (dev 0.45, the 15 0.55).
- **So yes, the share changes, mostly in (b).**
  - 76 of the 128 offset cases are confusions linked away from the located boundary. The on-segment linkages are mostly
    P-PATCH, P-SEAM and P-OFFSET.
  - Among cases whose step pixel is at the boundary, the offset stage is 0.39, about equal to the coarse-scale stages
    combined: hysteresis 0.31 and gating 0.17.
  - The at-boundary offset cases sit just past the subtraction radius (median 2.2 px).
- **Coarse hysteresis and gating:** 0.35 in (a), 0.48 in (b). The fine response is present (median 9–10) but the coarse
  half-resolution response stays below hi (hysteresis) or below lo (gating).
- **Min length:** 0.09 in (a), 0.10 in (b). **NMS displaced:** 1 case. **No candidate:** 0.
- **Grooves:** 58 cases carry a groove flag. Their pixels fall inside the fine half-disk windows in 43 of 58 and inside
  the coarse windows in 38 of 58.
