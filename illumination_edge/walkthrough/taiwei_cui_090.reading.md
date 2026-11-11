## Reading (reviewer; 2026-11-11)

**Recall:** 0 misses; i+b recall 1.000 (75 pairs).

**Precision:** 9 m confusions (of 51 m pairs); 1 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 5 / 5 / 8 m pairs (|s|-weighted 0.155 / 0.155 / 0.216);
  - if Laplacian relaxation were restricted: 6 / 6 / 11 (0.163 / 0.163 / 0.291);
  - standalone: any-m 0.261, at the boundary 0.163.
  - None of the harmful confusions carries the thin-band or paired-edge flag, so H32 would not help here.
- **P-GATING (3; 2 harmful):**
  - 1794170831778: a small dark blob outlined by the step detector but not the material detector (fine D ≥ hi, no
    coarse support): a small structure.
  - 1794171246797: a gravel texture fragment.
  - 1794170955025: latent, Laplacian-only.
- **P-FAR (2; 1 harmful):** 1794171259209 (|s4| 1.67, the heaviest) is a bush at the 90th depth percentile and carries
  P-GATING, P-SEAM and P-SEAM-TEX? (vegetation dip). It is harmful under all three rules.
- **P-SCALE? (1; harmful): 1794171244017,** moved from unclassified by the provisional class.
- **P-SEAM (1; harmful), P-PATCH (1).**
- **Weight-only harm:** 3 pairs, none with a centre-rule detection, 2.7–4.3 px from the nearest relaxed pixel.
- **Suppression** (9 with fine D ≥ lo): kept 4, coarse hysteresis 5.

**Unclassified (1): 1794171268035.** The material edge is kept at the boundary and the surviving step line is 9.3 px
off. That is the same 8–12 px gap as 084's siding ridge and 088's 1794170627126: beyond P-PARALLEL's window, short of
P-REMOTE. Fold + Laplacian latent.

## Proposed QUEUE.md edits (from 090)

None new. The 8–12 px gap now holds 3 dev cases (084, 088, 090) and 6 on held-out; it is listed in the summary for a
decision.
