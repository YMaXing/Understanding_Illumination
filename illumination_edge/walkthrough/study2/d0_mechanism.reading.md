## Reading (2026-11-12): which mechanism explains the δ = 0 cost

**Not penumbra curvature, and not contour merging. It is the V2 gate's shallow sigmoid acting on short,
fragmented contours that never get the continuation veto.**

- **(a) The benchmark uses linear-light mixing,** so penumbra curvature exists in principle. But the lost contours
  sit near the ISD (median z −0.3, p about +0.3), and p does not grow with penumbra width (w 0–3: +0.32; w 10–16:
  +0.31). Curvature is not what drives the loss.
- **(b) The cost is V2's:** V2 alone −0.096, bundle −0.105, H29 alone −0.011.
- **(c) It grows with the injected penumbra width:** −0.03 at w < 6, −0.11 at w 6–10, −0.17 at w 10–16.
  - On real i pairs (dev + the 15) the measured 10–90 % widths are almost all 2–8 px (852 of 918). There, V2 costs
    about −0.03 in every bin; only 5 real pairs are wider than 8 px.
- **(d) Merging is not it:** 93 % of the V2-lost GT weight is on contours made only of injected pixels; 6 % on mixed
  contours.
- **(e) The actual mechanism:**
  - Wide penumbras fragment the step detection into many short pieces. Lost contours number 262 at w < 3 against
    2,750 at w 10–16, with a median size of 8–16 px.
  - **None of them carries the continuation veto** (that needs ≥ 16 px of contour on each side of a crossing).
  - The frozen gate (sigmoid, t = 1, w = 6) is so shallow that a near-ISD contour still gets m ≈ 0.5–0.65 (m = 0.54 at
    z = 0, 0.66 at z = −3). Lost pixels have median m 0.53.
  - With the 2 / 1 soft map, m < 0.526 removes relaxation even on the detection (32 % of the lost weight is within
    2 px). m ≈ 0.55 shrinks the relaxed band from about 3.1 px to about 2.3 px (61 % of the lost weight is 2.5–3.2 px
    from the nearest detection; 71 % at w 10–16).
- **[flag, owner] What this implies for the frozen bundle on real data:** for every contour without the continuation
  veto, V2 behaves largely as "roughly halve the relaxation". That applies to short contours whatever their z, so part
  of its development-set gain (and cost) may come from this blanket down-weighting rather than from the z
  discrimination.
  - **A control would settle it:** a z-free gate (constant m ≈ 0.55 on every non-vetoed contour) on the 25
    development images, compared with V2. Not run.
  - Until then, the bundle_h35 freeze stays on hold, as instructed.
