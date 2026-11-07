# How the smoothness-loss weight w is computed

This document explains how the default pipeline, **geom_v1_1** (`configs/default.yaml`), computes the per-pixel
weight `w` for the smoothness term of a shading / illumination loss. Every constant below is geom_v1_1's setting. All
pixel sizes are network pixels: the image's long side is resized to 504 px.

## 1. The weight in one line

`w` is the elementwise minimum of three channel weights, all computed from one DA3 depth map, then upsampled once to
the photo's size:

$$
w_{\mathrm{net}}(x) = \min\big(w_{\mathrm{depth}}(x),\ w_{\mathrm{fold}}(x),\ w_{\mathrm{lap}}(x)\big),
\qquad
w = \mathrm{clip}\big(\mathrm{upsample}(w_{\mathrm{net}}),\ [0.05,\ 1]\big)
$$

- **w = 1** where the surface is smooth: the shading may be assumed continuous, so the smoothness loss applies in full.
- **w → w_min = 0.05** at geometric edges, where the illumination can jump:
  - occluding depth steps (the **depth channel**);
  - creases between two faces of one surface (the **fold channel**);
  - anything that bends the disparity above the noise (the **Laplacian channel**).

The minimum means that any one channel can relax a pixel, and no channel can undo another's relaxation.

```
TIFF ──► Stage A (GPU): sRGB, GeoCalib focal, DA3 depth D at 504 px, sky mask S
           │
           ▼
         shared fields (CPU): disparity ρ = 1/D, trilateral-filtered ρ_f, dense normals n̂ (σ_θ)
           │
     ┌─────┼──────────────────────┐
     ▼     ▼                      ▼
  depth   fold                 Laplacian
  w_depth w_fold                w_lap
     └─────┼──────────────────────┘
           ▼
         w_net = elementwise min (network resolution, upright frame)
           │
           ▼
         w = bilinear upsample to the original size, clip to [0.05, 1], back to the stored frame
```

Only Stage A runs on the GPU and reads the photo. Stage B is computed from the depth map alone. The RGB image is never
used to compute `w`.

## 2. Inputs and frames

1. **Stage A** (`illum_baseline/stage_a.py`):
   - the linear TIFF is converted to sRGB and turned upright by its EXIF orientation;
   - GeoCalib estimates the focal length, per image;
   - DA3METRIC-LARGE runs once on the image resized to 504 px (504 × 378 or 378 × 504).
2. **Depth.** DA3 returns canonical depth D. Metric depth is Z = f_n × D / 300, with f_n the GeoCalib focal rescaled
   to network pixels.
3. **Sky.** DA3's sky score above 0.5, cleaned by an opening and closing of radius 1 px, gives the sky mask S. Sky
   pixels get w = 1 unless the depth channel paints the sky boundary (section 4, step 7).
4. **Disparity.** ρ = 1/D off the sky. Disparity is affine in pixel coordinates on any plane, so a plane has zero
   second derivatives at any slant. That is why every channel works on ρ, not on D.
5. **Floor.** ρ_floor = 0.5 × the 1st percentile of ρ. It keeps divisions by ρ from blowing up on far surfaces.

Every channel runs in this upright frame at network resolution. Only the final step returns to the TIFF's stored frame
and original size.

## 3. Shared fields: filtered disparity and normals

Computed once and shared by the channels (`illum_baseline/geom/context.py`):

- **Filtered disparity ρ_f** is a trilateral (tangent-plane bilateral) filter of ρ. A neighbour's weight depends on
  three things:
  - its distance, with σ_s = 3 px;
  - its deviation from the pixel's local tangent plane, relative to ρ, with σ_r = 1 %;
  - the tangent plane's gradient, taken at scale σ_g = 3 px.

  It averages out DA3's 7-px grid ripple (relative amplitude 0.1–0.5 %), which the Laplacian would otherwise read as
  texture. Steps and folds keep their sharpness, because they leave the tangent plane by more than 1–1.5 % within
  2–3 px.
- **Dense normals n̂**: an edge-aware plane fit of ρ_f in a window around every pixel (σ 3 px, 3 px, 1 %, one refit).
  A plane in disparity is a plane in 3-D, so the fitted coefficients and the intrinsics give a unit normal per pixel.
  The fit's covariance gives each normal's angular uncertainty σ_θ.

The dense fit is the expensive step: about 4.5 s of Stage B's 7.7–7.9 s per image on the CPU.

## 4. Depth channel: occluding steps

The depth channel accepts an edge only where disparity jumps between two fitted planes. It weights the edge by the
metric depth gap ΔZ: a 10 cm gap gives w_c = 0.5 (`illum_baseline/geom/depth.py`).

1. **Field.** The Hessian of ρ_f at σ = 1.25 px gives, along the gradient direction n, the second derivative
   q = nᵀHn / max(ρ_s, ρ_floor). A disparity step shows up as a doublet in q: a positive lobe on the near side, a
   negative lobe on the far side, and a zero crossing between them.
2. **Candidates.** The zero crossings of q above a gradient floor, located to sub-pixel. Each must pass four tests:
   - polarity: the positive lobe is on the near side;
   - height: both lobes exceed 3 × the noise scale of q;
   - sharpness: the lobe separation lies between 2.0 and 3.23 px, the width of a step blurred by DA3;
   - centring: the crossing lies in the middle of its doublet.
3. **Jump fit.** A plane is fitted to ρ_f on each side, in windows 8 px long and 9 px wide. They start at a skip
   k_c = max(11, ⌈2σ_w⌉ + 1) px, where σ_w is the edge's blur width, so they clear the blurred edge. The jump at the
   candidate is Δρ* = ρ̂₊ − ρ̂₋, and its relative size is

   $$
   r = \frac{\Delta\rho^{*}}{\hat\rho_{-}(x_0)} = \frac{\Delta Z}{Z_{\mathrm{near}}}
   $$

   A side whose window holds no clean plane falls back to a shorter window (m = 4), then to a constant fit. If neither
   side gives a fit, the doublet's own height gives the jump, and the candidate is marked thin.
4. **Gates**, per candidate:
   - sign: Δρ* > 0;
   - significance: above z = 3.29 against the additive null, whose noise term is the fit's standard error inflated by
     λ_n = 104.6, plus a per-image geometric roughness;
   - relative jump: r > τ_low = 0.02.

   A candidate whose far window is at least half sky is a sky edge and passes with r = ∞.
5. **Components.** Survivors closer than 3 px are linked into contours. A contour is kept if it has at least 5
   distinct pixels and its largest r exceeds τ_high = 0.04.
6. **Magnitude.** ρ̂₊ and ρ̂₋ are smoothed by a 5-candidate running median along the contour. Then:

   $$
   \Delta Z = \frac{f_n}{300}\left(\frac{1}{\hat\rho_{-}} - \frac{1}{\hat\rho_{+}}\right),
   \qquad
   w_c = \max\!\left(0.05,\ \frac{\Delta Z_0}{\Delta Z + \Delta Z_0}\right),
   \quad \Delta Z_0 = 0.10\ \mathrm{m}
   $$

   A sky edge, or a far side consistent with infinite depth, gets w_c = 0.05.
7. **Rasterization.** Each accepted candidate paints its w_c over a disk of radius b = max(2, ⌈σ_w⌉ + 1) px.
   `w_depth` is the minimum over all disks, and 1 elsewhere. With `sky_band: depth_and_mask`, the sky-mask boundary
   ring (radius 2 px) also gets 0.05 within 4 px of an accepted sky edge.

## 5. Fold channel: creases between faces

The fold channel accepts an edge where the normals of two fitted side planes differ by more than their noise allows.
It weights the edge by the fold angle Δθ: w_c falls below 0.5 once Δθ exceeds about 20° (`illum_baseline/geom/fold.py`).

1. **Candidates.** The structure tensor of the dense normals (scales 1.0 and 1.5 px) gives a rotation rate r_n
   (rad/px) and the direction e1 across the fold. Non-maximum suppression along e1 keeps the ridge pixels with r_n above
   3 × the image median.
2. **Skip.** The fold's rounding width (2–12 px, read from the r_n profile) sets the skip
   k1 = max(6, ⌈width/2⌉ + 2) px. This keeps the side windows off DA3's rounded corner.
3. **Side planes.** A plane is fitted to ρ_f on each side, at skip k1, in windows 8 px long and 9 px wide. This gives
   normals n₊ and n₋ with covariances Σ₊ and Σ₋.
   - A window's rms residual must stay under a contamination threshold. The threshold is the largest of 3 × the image's
     typical residual, the 95th percentile of the null windows, and the trilateral filter's own bias.
   - A side over it retries with m = 4, then falls back to the dense normal.
4. **Gate.** With δ = n₊ − n₋ in the tangent plane:

   $$
   T = \delta^{\top}(\Sigma_{+} + \Sigma_{-})^{-1}\,\delta \;>\; \hat\lambda \cdot 2\ln(1/p_{\mathrm{fa}}),
   \qquad p_{\mathrm{fa}} = 10^{-3}\quad (2\ln 1000 = 13.8)
   $$

   λ̂ is the image's noise inflation: the median of T over a null grid (every 4th pixel, through the same fits), divided
   by 2 ln 2. It is typically 600–1500, because DA3's normals are much noisier than the fit's covariance alone says.
5. **Capped veto.** The fold is refitted at a wider skip k2 (up to 2 k1, capped by the next obstacle). A real fold
   keeps its angle; smooth curvature loses it. The test is

   $$
   C = \frac{\Delta\theta(k_1)}{\Delta\theta(k_2)} \;\ge\; C_{\min,\mathrm{eff}} = 1 - 0.4\,(1 - C_{\mathrm{curv}})
   $$

   When the cap leaves the test undecidable (C_curv > 0.8), only strictly planar sides pass (the narrow-face route).
6. **Components.** Accepted ridge pixels must form 8-connected pieces of at least 5 px.
7. **Crease rescue.** A candidate that fails only the gate, with Δθ ≥ 8° and J ≥ J_min, is kept when all three hold:
   - its veto passes;
   - its piece has at least 10 px;
   - at least 70 % of the piece's pixels carry the Laplacian's one-signed response, |L/ρ_f| > 3 ŝ_L.
8. **Weight.**

   $$
   J = \sin\big(\min(\Delta\theta,\ \pi/2)\big),
   \qquad
   w_c = \max\!\left(0.05,\ \frac{J_0}{\max(J - J_{\min},\ 0) + J_0}\right),
   \quad J_{\min} = 0.0872\ (= \sin 5^{\circ}),\ J_0 = 0.25
   $$

9. **Siting and rasterization.** geom_v1_1 sets `fold.site: hessian_peak`. Each band is centred on the peak of the
   disparity's second derivative along e1, within ±4 px, smoothed by a 5-candidate median along the fold. A candidate
   without a valid peak keeps its ridge pixel. Each accepted candidate paints w_c over a disk of radius
   b = max(2, ⌈width/2⌉) px. `w_fold` is the minimum over all disks, and 1 elsewhere.

## 6. Laplacian channel: any bend in the disparity

The Laplacian channel relaxes every pixel whose disparity Laplacian rises clearly above the image's noise. A pixel
reaches w < 0.5 once its response exceeds 2τ, i.e. 6 times the noise scale (`illum_baseline/detector.py`, the
tri_veto4 detector).

1. **Response.** The Laplacian of Gaussian of ρ_f at σ = 1.25 px, relative to the smoothed disparity:

   $$
   q = \frac{\left|\nabla^{2} G_{\sigma} * \rho_f\right|}{\max(\rho_{\sigma},\ \rho_{\mathrm{floor}})}
   $$

   The kernels sum to zero and have no odd moments, so q = 0 exactly on any plane. Steps, folds and texture all
   respond. Inside the sky, q is set to 0.
2. **Scale-ratio veto.** A smooth curved surface (a cylinder, a dome) has the same Laplacian at every scale, while
   edges sharpen. So q is capped by the band response between σ and 4σ:

   $$
   q' = \min\!\left(q,\ g\,\frac{\left|L_{\sigma} - L_{4\sigma}\right|}{\max(\rho_{\sigma},\ \rho_{\mathrm{floor}})}\right),
   \qquad g = \frac{1}{1 - 1/4} = \frac{4}{3}
   $$

3. **Noise scale.** ŝ = median(q) / 0.6745, over the pixels away from the sky and the image border, on the response
   before the veto. Noise dominates most pixels, so the median measures it.
4. **Threshold and pooling.** τ = 3ŝ and ε = 3ŝ. The excess over the threshold, q_eff = max(q′ − τ, 0), is pooled by
   taking its maximum over a disk of radius 2 px. This widens a thin response into a band.
5. **Weight.**

   $$
   w_{\mathrm{lap}} = \max\!\left(0.05,\ \frac{\varepsilon}{q_{\mathrm{pool}} + \varepsilon}\right),
   \qquad w_{\mathrm{lap}} = 1 \text{ where } q_{\mathrm{pool}} = 0
   $$

   So w_lap = 0.5 at q′ = 2τ, and it reaches the 0.05 floor at q′ = 20τ.

This channel keeps recall high: without it, the depth and fold channels alone miss 0.563 of the tri-only audit area
as true geometry. It also carries the cost, namely band excess around edges and responses on rough texture such as
grass.

## 7. Combination and the deliverable

The channel weights are combined, upsampled and stored by `illum_baseline/stage_b.py` and `illum_baseline/outputs.py`:

1. **Combine.** w_net = min(w_depth, w_fold, w_lap), pixel by pixel, at network resolution in the upright frame.
2. **Upsample.** Bilinear interpolation, with half-pixel centres, to the upright original size (e.g. 1023 × 768).
3. **Clip and store.** Clip to [0.05, 1], then rotate back to the TIFF's stored orientation. The result is `w` in
   `stage_b/geom_v1_1/<stem>.npz`, float16.
4. **Pair weights.** In the loss, each neighbour difference takes the smaller weight of its two pixels
   (`illum_baseline.outputs.pair_weights`):

   $$
   w_x[i,j] = \min\big(w[i,j],\ w[i,j{+}1]\big),
   \qquad
   w_y[i,j] = \min\big(w[i,j],\ w[i{+}1,j]\big)
   $$

   The smoothness term is then Σ w_x |∂_x I|^p + Σ w_y |∂_y I|^p, on the image in the same (stored) frame.

```python
import numpy as np
from illum_baseline.outputs import pair_weights

w = np.load("<output>/stage_b/geom_v1_1/<stem>.npz")["w"].astype(np.float32)  # (H, W), stored frame
w_x, w_y = pair_weights(w)   # (H, W-1), (H-1, W)
```

Multiply the neighbour differences by the weight; never divide by it. Use `w` as saved: re-filtering or
differentiating it would move its edges.

## 8. Worked numbers

Each channel's weight is a soft knee. w = 0.5 falls at a 10 cm depth gap, at about a 20° fold, and at a Laplacian
response of 2τ. These are the weights an accepted edge paints, computed from the formulas above:

| channel | input | w |
| --- | --- | --- |
| depth | ΔZ = 5 cm / 10 cm / 30 cm / 1 m / ≥ 1.9 m or sky | 0.67 / 0.50 / 0.25 / 0.09 / 0.05 |
| fold | Δθ = 10° / 20° / 45° / 90° | 0.74 / 0.50 / 0.29 / 0.215 |
| Laplacian | q′ = 1τ / 1.5τ / 2τ / 3τ / 20τ | 1.00 / 0.67 / 0.50 / 0.33 / 0.05 |

## 9. Constants

| constant | value | role |
| --- | --- | --- |
| w_min | 0.05 | floor of every weight |
| network long side | 504 px | resolution of every channel |
| Laplacian σ, band factor, pooling radius | 1.25 px, 4, 2 px | response scale, curvature veto, band width |
| k_τ, k_ε | 3, 3 | threshold and softness, in units of ŝ |
| trilateral σ_s, σ_r, σ_g | 3 px, 1 %, 3 px | ripple removal |
| dense fit σ_n, σ_r, σ_g | 3 px, 1 %, 3 px | normals |
| depth ΔZ₀ | 0.10 m | depth knee |
| depth τ_low, τ_high, z | 0.02, 0.04, 3.29 | jump gates |
| depth skip, window | ≥ 11 px, 8 × 9 px | jump fit |
| depth component minimum | 5 px | contour size |
| fold J_min, J₀ | 0.0872 (sin 5°), 0.25 | fold knee |
| fold skip, window, p_fa | ≥ 6 px, 8 × 9 px, 10⁻³ | side planes and gate |
| fold veto | k2 ≤ 2 k1, C_min,eff = 1 − 0.4 (1 − C_curv), decidable if C_curv ≤ 0.8 | curvature veto |
| crease rescue | Δθ ≥ 8°, k_L = 3, ≥ 10 px, ≥ 70 % support | moderate creases |
| band_min | 2 px | narrowest painted band (depth and fold) |

## 10. What the weight misses

The weight inherits DA3's resolution: an edge DA3 does not resolve gets no weight from any channel. On the labelled
audit, geom_v1_1 misses 0.079 of the tri-only area as true geometry per pixel. The main gaps:

- **Thin structures** (fences, railings): DA3 renders them as fragmented thin doublets, which the depth channel
  rejects. The Laplacian covers them.
- **Narrow faces** (risers narrower than about 14 px): the fold windows find no clean plane on the face.
- **Siding laps and shadowed edges**: DA3's ramps are too weak for the fold gate, and the Laplacian responds at only
  about 1.5τ.
- **Texture**: the Laplacian relaxes part of rough ground, e.g. 0.22–0.38 of the grass ROIs.

The full limitations table, with each limit's cause and what covers it, is `docs/geometric_edges.md` §5.1. The
channel details are in `docs/depth_channel.md`, `docs/fold_channel.md` and `docs/pipeline_tri_veto4.md`.
