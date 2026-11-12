## Reading (exploratory, post-validation; 2026-11-11)

- **H29 alone carries all of candidate 1's confusion gain at no recall cost.**
  - Δ weight conf_long −0.023; Δ recall exactly 0.
  - Post hoc D(0.25) +0.0058 [+0.0010, +0.0137]; LOO +0.0035 to +0.0076.
  - All of it is P-GATING: 6 frozen confusions are no longer relaxed, on 4 images. This is the H29 mechanism found on
    dev: coarse-check skips where the fine strength is ≥ 8.
- **The soft map at 1/1 alone carries all of the recall cost.**
  - Δ recall −0.0068 (6 pairs lost on 5 images: 3 thin bands, 1 R-ADD, 2 b / non-thin);
  - Δ conf_long −0.017 (P-SEAM, P-PATCH, P-OFFSET and unclassified);
  - D(0.25) −0.0026.
  - At λ 0.25 the narrower plateau is a net loss on the 15.
- **The components add up:** interaction recall 0.000, conf_long −0.003.
- **P-COLOURBLIND is untouched:** 82 frozen confusions, none changed. It remains the largest held-out class, as
  expected, since no frozen variant targets it.
- **Caution:** the H29-alone arm was not pre-registered. Picking it now, after seeing this split, is selection on the
  15. It can only be tested on new data (FRESH_PROTOCOL.md, flagged).
