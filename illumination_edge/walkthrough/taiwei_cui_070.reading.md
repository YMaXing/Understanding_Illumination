## Reading (reviewer; 2026-11-11)

**Recall:** all 3 misses are R-THIN dark bands 4.9–6.4 px wide (|s(8)|/|s(2)| 0.12–0.37), so the step test's d = 12 px
reach is wider than the band.
- **Raw-step position (queue edit 2, applied retroactively):**
  - 7209 (F2): the raw step fired on the band's far edge (crossing 17.2, far edge 17.25), so it is now **R-FAREDGE**,
    not R-OFFSET.
  - 9119 (b): the only crossing is at −2.2, off the band (near edge 3.5, far edge 11.5), so R-OFFSET stays.
  - 2305: no crossing of the extended line; the raw step runs parallel 1.4 px away, so R-OFFSET stays.
  - Your notes tag all three "THIN, OFFSET"; the tool now says "far edge detected" for 7209.
- **Geometry:** two of the three are covered by the Laplacian channel only (R-LATENT-LAP), and 7209 is not covered.
  2305's cover is a likely false positive (LAP-FP?: no depth edge, normal change 3.1°). If Laplacian relaxation were
  restricted, all 3 misses would be uncovered.

**Precision:** 9 m confusions; none is unclassified.
- **Harm now:** only 1 by the zone rule (F3, P-COLOURBLIND) and 2 by the strict and weight rules (adding F8, P-FAR).
- **8 of 9 are latent** (geometry covers them).
- **4 of the 8 latent covers are Laplacian-only (queue edit 1, applied retroactively):**
  - LAP-FP? on F4 (normal change 0.8°, no depth edge; confirmed by you) and F8 (8.1°, no depth edge).
  - Not flagged: F9 (normals change 81° across it, far field) and t=1794171506648 (depth edge within 3 net px, 58°).
    Their Laplacian covers look geometric.
- **The rest:** F5 and F6 are depth + Laplacian; F7 and F10 are fold + Laplacian.
- **Why so many latent:** 070's geometry mask covers 19.1% of the image, almost all from the Laplacian channel (19.0%;
  depth 1.9%, fold 2.6%). So on 070, "latent" mostly means "relaxed by the Laplacian channel". If that channel is
  restricted, harm rises from zone 1 / strict 2 / weight 2 m pairs (|s|-weighted 0.037 / 0.101 / 0.101) to 3 / 3 / 7
  (0.157 / 0.157 / 0.427). Standalone (no geometric cover): any-m confusion 0.642, at the boundary 0.200.
- **P-FAR (2):**
  - F8 is at the boundary, colour-blind (2.6°) and harmful under the strict and weight rules, so far field does not mean
    harmless.
  - F10 is your b verdict. As b it is a recall hit: weighted recall 0.884 → 0.893, any-m confusion 0.642 → 0.574.
- **P-PATCH (3: F6, F7, F9):** all at the 99th–100th depth percentile, all latent. Excluding detections inside the
  patches clears all three.
- **P-GATING t=1794171506648:** a 13.7 px structure, fine D 7.0, no coarse support (coarse 2.5), angle 8.0°;
  Laplacian-only latent.

**LABEL? (soft flag):** only F10 (your verdict b). The rule flags nothing else in 070.

**Unclassified:** none.

## Proposed QUEUE.md edits (from 070; both approved 2026-11-11 and applied)

1. **Split P-LATENT by geometric channel, and add a Laplacian-only false-positive check.**
   - Flag P-LATENT-LAP when the cover is Laplacian-only.
   - Also flag LAP-FP? when, in addition, the depth profile across the boundary is smooth (no `depth_edge_mask` within
     3 net px) and the normals are constant.
   - Report harm "if Laplacian relaxation were restricted" beside harm now.
   - Cases: F4 (confirmed), F8, F9, t=1794171506648.
2. **Thin-band misses: record which band edge the raw step fired on** (near edge, far edge, or neither, from the dip
   or band geometry), so R-OFFSET on a thin band separates "far edge detected" from a genuine offset.
   - Cases: 7209 (far edge), 9119 (neither), 2305 (parallel run).
