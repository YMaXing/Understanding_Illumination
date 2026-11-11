## Reading (reviewer; 2026-11-11)

**Recall:** 5 misses, all R-THIN, all low weight (|s4| ≤ 0.58), so weighted i+b recall stays 0.971 over 61 pairs.
- **1983941 and 1980230:** thin dark cast-shadow lines (3.8 / 5.2 px, |s(8)|/|s(2)| 0.12 / 0.25) on light concrete.
  - No raw step within 4.7–7.1 px; best two-sided test 0.34 / 0.60 at most.
  - 1980230 has a large best S (3532) but an angle of only 1.4°: the additive term is irrelevant for a thin band.
- **2231799:** a 3.2 px bright line on a dark surface; the nearest raw step is 46 px away.
- **Two other R-THIN misses** (lower weight) are of the same kind.
- **Geometry:** one is covered by the Laplacian channel only (LAP-FP?); the others are uncovered. If Laplacian
  relaxation were restricted, all 5 would be uncovered.
- These are real thin illumination bands, below the scale the method targets (σ* = 4); H32 leaves them out by design.

**Precision:** 6 m confusions (of 9 m pairs), 0 unclassified, no LABEL?.
- **Harm:**
  - now: zone / strict / weight 2 / 2 / 3 m pairs (|s|-weighted 0.336 / 0.336 / 0.399);
  - if Laplacian relaxation were restricted: 2 / 2 / 4 (0.336 / 0.336 / 0.461);
  - standalone: any-m 0.834, at the boundary 0.643 (only 9 m pairs, so shares move in large steps).
- **P-DARK (4; 2 harmful):**
  - 1794168263346 (|s4| 1.34, the heaviest): stair-edge lines in a dark region, σ 0.057, fine D 7.9 with no coarse
    support (P-GATING flag).
  - Its darker-side noise is the limiting factor: harmful under all three rules.
  - Two are fold-covered vertical panel or door edges (1794168290389, 1794168297989), flagged P-FOLD-SHADING? (normal
    change across a real fold). They are latent, and the relaxation is physically correct there.
  - Excluding the 2 P-FOLD-SHADING? pairs, the |s|-weighted harm *share* rises (zone 0.485) because they were harmless.
- **P-GATING + P-GATING-OFFSET (1): 1794168206947** (formerly unclassified; moved by the extension).
  - A diagonal stair-edge line 5.3 px off the boundary, fine chroma term 5.5, no coarse support, σ 0.046.
  - Not harmful.
- **P-COLOURBLIND (1): 1794168301392,** 2.4 px off, angle 1.4°, weight-harmful only.
- **Weight-only harm (H33):** 1 pair (1301392), 2.5 px from the nearest relaxed pixel.

## Proposed QUEUE.md edits (from 082)

None. 082's failures fall into existing classes; no new pattern.
