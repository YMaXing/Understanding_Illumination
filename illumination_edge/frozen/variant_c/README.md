# variant_c

**Definition.** Ablation C (`ablations.py`): Phase 4 at its frozen parameters, then a contour stage on Phase 4's
candidates linked into contours (`contours.py`, t_link 3):
- **veto:** illumination and ambiguous pixels on contours with L < 10, step non-constancy res_s > 0.1 or direction
  spread > 5° are dropped;
- **carry:** on kept contours whose own ISD lies within 7° of the map, unsupported runs of ≤ 50 px that touch a
  supported section become illumination;
- **ambiguous:** kept contours without colour evidence (no side-colour change K[0.05] ≥ 1; the neutral-margin test is
  off, m0 = 99) are output as ambiguous.

Material edges as Phase 4.

**Parameters** (`params.json`: `phase4` = the frozen Phase 4 parameters, `contour` = the C stage). Tuned on synthetic
data only: benchmark v2, the corrected lightness-only and coincident/partial stress sets, 400 random configurations,
2-fold CV. Only 10 configurations were feasible.

**Runtime.** 4.1–4.5 s per image on one thread: Phase 4 plus 0.9–1.1 s for the contour stage (measured on 075, 084 and 090).

**Soft map / weights.** `soft` from the hard masks (ambiguous at 0.5). Its real-curve family (`--sweep`) applies the
contour stage to Phase 4 swept at E.

**Dev results (v2, all images / without 084).**
- i+b recall 0.819 / 0.892 (illum + ambiguous 0.859).
- (a) 0.149 / 0.186; (b) 0.233 / 0.202; (c) 0.0066 / 0.0062: patch FA about half of Phase 4's.
- Rule 3 vs Phase 4: −0.12 [−0.20, −0.02] at m 0.1, within noise at 0.2 and 0.3 (+0.026 at 0.3).
- Synthetic: recall (illum) 0.602, far FA 35 / 1k: the contour stage makes errors much less local.

**Known weaknesses.** Worse than Phase 4 at strict confusion levels. Non-local false alarms on synthetic data.
The tuning had few feasible configurations.
