## Reading (reviewer; 2026-11-11)

**Recall:** 1 miss; weighted i+b recall 0.979.
- **R-THIN t=1794166815419:**
  - a 3.5 px bright band (|s(8)|/|s(2)| 0.35);
  - no raw step within 28 px (raw edge "neither"); best two-sided test 0.43, Canny silent near it;
  - no geometric cover;
  - low weight (|s4| 0.49).

**Precision:** 19 m confusions, 1 unclassified. 076 is harmful now, with almost no geometric help.
- **Harm:**
  - now: zone / strict / weight 12 / 12 / 15 confusions, 12 / 12 / 16 of all m pairs (|s|-weighted 0.380 / 0.380 /
    0.474);
  - unchanged if Laplacian relaxation were restricted: none of the 3 latent covers is Laplacian-only;
  - standalone: any-m 0.641, at the boundary 0.453.
- **P-COLOURBLIND (8; harm 7 / 7 / 8):** lightness-only paint.
  - Top case 1696525: a white stripe on grey (angle 1.0°, chroma gap 0).
  - Also 1695184 (1.3°) and 1666312 (3.7 px off, 4.9°).
  - All uncovered.
- **P-SEAM (7 after the noise guard, 8 before; harm 5 / 5 / 6):**
  - Most are pavement cracks or joints: 1683897 and 1679002 are 1.5–3 px dark grooves on light concrete (dip 1.40 /
    1.42 log). The step detector fires on both groove edges.
  - Their flags show the mechanism under the seam: P-GATING (fine D 5.6, no coarse support) and P-COLOURBLIND
    (pair D 1.5).
  - **1762743 → P-DARK** under the approved noise guard. Its 0.56 dip is shallower than 4 × the darker side's log σ
    (0.333), so it is a noise dip in a very dark region, not a groove. It also carries P-OFFSET.
- **P-PARALLEL (1): 1736655.** Material edge at the boundary, step line 6.5 px off; fold + Laplacian cover.
- **P-PATCH (1): 1571555,** negligible weight (|s4| 0.03).

**Formerly unclassified: t=1794166788351 → P-GATING + P-GATING-OFFSET** under the approved extension (2026-11-11: fine chroma term ≥ hi, no coarse support, surviving step pixel ≤ 8 px). It is the image's heaviest confusion (|s4| 1.81). 076 now has 0 unclassified.
- From a dark floor (A) to a tan, shaded surface (B).
- No pair chroma (D 0.0, angle 2.7°), but the material detector's fine D is 21.8 at the boundary, with no coarse
  support (coarse 3.6).
- The detection is 5.6 px off the boundary (2d).
- It would be P-GATING if the near-boundary rule reached 6 px, and P-COLOURBLIND by pair chroma if fine D didn't
  exceed hi.
- **Strength components (approved 2026-11-11):** fine D is all chroma-gap term (D_mu 21.8, D_tex 0.0); coarse D 3.6
  (D_mu 3.4, D_tex 1.0).
  - So the material detector is **not** firing on texture: its 4 px half-disks at the boundary see a strong in-plane
    chroma step that the patch medians (pair D 0.0) don't. A narrow chromatic rim at the boundary is a likely
    explanation.
  - Reclassified by the P-GATING offset extension (above).

**LABEL?:** none.

## Proposed QUEUE.md edits (from 076; both approved 2026-11-11 and applied)

1. **P-SEAM noise guard.** Require the dark dip to be deeper than the darker side's noise: depth ≥ 4 × that side's
   per-pixel log σ, or simply σ_dark < 0.04. Otherwise the pair falls through to P-DARK.
   - Case: 1762743 (σ_dark 0.333, dip 0.56).
   - Effect elsewhere to be reported with the change.
2. **No rule yet for 1788351.** Pair chroma 0 with a high fine D at the boundary is a mismatch between the patch
   statistics and the detector's half-disks.
   - Proposed: add the fine-D components (D_mu vs D_tex) to the descriptors, so we can see whether the material
     detector fires on texture contrast.
   - Decide the class once more cases accumulate. It stays unclassified for now.

## After the 080 review (2026-11-11): colour band or chromatic-aberration fringe at 1788351?

Per-channel log profile (`taiwei_cui_076/XPROF_CH_1794166788351.png`):
- From the dark floor (R / G / B about 6.8 / 6.7 / 7.1), all channels rise at t ≈ 11–13 into a **warm plateau** at
  t ≈ 13–18 (R 9.0, G 8.56, B 8.2; R − B about +0.8).
- At t ≈ 18–20, G and B rise to meet R on a neutral bright surface (about 9.0 / 9.1 / 9.2).
- That is a 5 px band with a flat plateau, a real colour band (a warm-toned rim), **not** a chromatic-aberration fringe.
  A fringe would be a 1–2 px opposite-coloured excursion at a single high-contrast edge.
- So I did not add the "possible CA fringe" flag.
- The channel-edge-spread descriptor (`chan_edge_spread`, 1.75 px here) is unreliable on its own: inside the ±4 px
  window R has no step, so its "edge position" is noise. It stays a descriptor only.
