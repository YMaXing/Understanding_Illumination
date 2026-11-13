# Bundle recall cost at δ = 0 (synthetic): mechanism

Benchmark v2 δ = 0 twins (60 images); weight form (GT centreline pixels with w_illum < 0.5, |s(4)|-weighted). Frozen bundle_h29_v2 arms (soft 2 / 1). `study2.py d0-mechanism`.

## (a) Injection model (make_benchmark.py)

Linear-light mixing: I'_c = I_c k_c with k_c = exp(−v_c) (1 + γ (exp(v_c) − 1)) = (L_A + γ L_D) / (L_A + L_D), v = s n_inj, γ = 1 − blur(occluder, σ = w / 2.563) (10–90 % width w). The full lit-to-umbra step is exactly −v along n_inj (a straight log step); partial steps inside the penumbra follow the curved path log(1 + γ r). It is not a log-linear ramp.

## (b) Cost by arm (vs step − material)

| arm | recall | Δ vs step − material |
|---|---|---|
| step − material | 0.844 | +0.000 |
| H29 alone | 0.832 | -0.011 |
| V2 alone (SM + gate) | 0.747 | -0.096 |
| bundle (H29 + gate) | 0.739 | -0.105 |

## (c) Cost by penumbra width

Synthetic (injected w, δ = 0 twins):

| w (px) | images | step − material | H29 alone Δ | V2 alone Δ | bundle Δ |
|---|---|---|---|---|---|
| 0–3 | 8 | 0.859 | -0.006 | -0.025 | -0.029 |
| 3–6 | 14 | 0.972 | -0.011 | -0.025 | -0.044 |
| 6–10 | 16 | 0.881 | -0.009 | -0.111 | -0.112 |
| 10–16 | 22 | 0.715 | -0.014 | -0.164 | -0.168 |

Real: dev v2 + the 15, i pairs with a measured 10–90 % transition width (918 of 926); Δ = |s|-weighted share of the bin's i pairs relaxed (weight form), arm minus step − material.

| width (px) | i pairs | step − material relaxed | H29 alone Δ | V2 alone Δ | bundle Δ |
|---|---|---|---|---|---|
| 0–2 | 61 | 0.797 | -0.007 | -0.020 | -0.027 |
| 2–4 | 444 | 0.963 | -0.003 | -0.031 | -0.033 |
| 4–8 | 408 | 0.971 | -0.002 | -0.035 | -0.032 |
| 8–16 | 5 | 0.358 | +0.000 | +0.000 | +0.000 |

## (d) GT weight lost by V2 alone, by the relaxing contour's composition

Contour = the step − material component nearest to the lost GT pixel (the gate acts through the nearest detection). Real pixels: within 1 px of the original image's step − material detections and away from the injected centreline; injected: within max(2, w / 2) + 2 px of the injected centreline. Mixed = ≥ 20 % of each.

| contour type | share of the V2-lost GT weight | contours | median z (V2) | median p | median size (px) |
|---|---|---|---|---|---|
| injected only | 0.93 | 4731 | -0.29 | +0.29 | 13 |
| mixed (real + injected) | 0.06 | 327 | +0.10 | +0.58 | 28 |
| other | 0.01 | 93 | -0.09 | +0.45 | 115 |

## (e) Where the V2-lost GT pixels sit (distance to the nearest step − material detection; gate m there)

With the frozen soft map (plateau 2, σ 1) a pixel is relaxed when 0.95 · soft · m > 0.5: at m = 1 out to d ≈ 3.13 px; at m = 0.55 only out to d ≈ 2.3 px.

| d (px) | share of lost GT weight | share of kept GT weight (relaxed by both) | median m of lost pixels |
|---|---|---|---|
| 0–1.01 | 0.20 | 0.67 | 0.50 |
| 1.01–2.01 | 0.12 | 0.23 | 0.50 |
| 2.01–2.5 | 0.08 | 0.07 | 0.52 |
| 2.5–3.2 | 0.61 | 0.02 | 0.57 |
| 3.2–∞ | 0.00 | 0.00 | nan |

Gate m of the lost pixels: median 0.53, 10th–90th pct 0.46–0.65. For reference, the frozen sigmoid (t 1, w 6) gives m = 0.54 at z = 0, 0.58 at z = −1, 0.66 at z = −3, 0.76 at z = −6.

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
