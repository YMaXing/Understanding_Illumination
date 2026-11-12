
## Reading (2026-11-11; dev only, descriptive)

- **Candidate 1 vs frozen** passes D(0.25) and D(0.5) in both forms, with and without 084. Weight form:
  +0.024 [+0.011, +0.032] and +0.062.
- **No gate beats candidate 1 at λ 0.25 in the primary weight form.**
  - The best are one-sided q75 at τ 0.7 (−0.0015 [−0.019, +0.012]) and at τ 0.5 (−0.0034 [−0.023, +0.011]).
  - Every q90 and every τ 0.3 variant is clearly negative.
  - The gates trade about 1 unit of recall for 3.5 units of long-contour confusion, so they break even at λ ≈ 0.27–0.29.
  - None passes D(0.5) in the weight form either.
  - The centre form is more favourable (q75 τ 0.7 passes D(0.25) on dev (10) only). It is secondary.
- **One-sided vs two-sided:** one-sided is never worse. It restores the > 4 bin (q75 τ 0.5: 0.893 → 1.000) and
  P-SAT. Elsewhere the two are nearly identical, because few detections step above s_img.
- **Where the recall goes:** weak shadows (|dpar| 1–2: 0.893 → 0.560 at q75 τ 0.5; 0–1: 4 pairs → 0) and thin bands.
  These are the edges the λ 0.25 rationale treats as unrecoverable later.
- **H36** is the gentlest gate: −0.016 recall for −0.033 confusion_long, D(0.25) −0.007.
  - It cuts P-SEAM (16 → 11) and P-GATING (5 → 3), but barely touches P-COLOURBLIND (19 → 16). Colour-blind steps
    have shadow-like s(4) magnitudes.
  - Its s_det reproduces the pair-level |s(4)| at i-pair zones (median ratio 1.00, Spearman 0.98).
- **Profile polarity:** dropped from the candidates; kept as a descriptor (`walkthrough_rule.py`).
- **Flagged definition:** in the weight form, an m pair counts in confusion_long when an edge-zone pixel has
  w_illum < 0.5 and its nearest detection lies on a contour of 16 px or more. The protocol defines only the centre
  form.
