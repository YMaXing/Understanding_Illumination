# Phase 5 design proposal: contour-level illumination edges (for review; not implemented)

**Priorities (user):**
1. Fragment and false-alarm suppression: linking, a minimum length, contour-level consistency of step and texture.
2. Lightness-only boundaries: contour-level step constancy across materials.
3. ISD-error tail and coincident edges: a per-contour ISD from the contour's own step, and carrying the step into
   mixed sections.

Tuning: synthetic v2 plus both stress sets. Real evaluation: the split metrics.

**Base:** the Phase 4 detector, as tuned (k = 3, lo = hi = 4). Phase 5 works on Phase 4's per-pixel candidates and
features, with illum ∪ ambiguous ∪ rejected all treated as contour candidates. Every decision moves from pixels to
contours.

**Why:** the diagnostics so far all point the same way.
- At matched real confusion the pixel test is equivalent to step − material.
- Its remaining errors are:
  - texture fragments: the median component on 088 is 5 px; off-boundary FA 0.265; patch FA 0.011;
  - lightness-like boundaries;
  - the ISD-error tail: the ISD direction depends on step size, and a per-image bias explains 32–44% of the error;
  - coincident edges: recall 0.15.
- None of these can be fixed inside a half-disk.

## 1. Contour formation (target i)

**Candidates:** Phase 4's NMS pixels with E ≥ t_link (a low threshold, tuned in 1.5–3), whatever their pixel class.

**Linking:**
- Trace 8-connected chains.
- Split them at junctions (pixels with more than 2 candidate neighbours) and wherever the orientation θ turns by
  more than 30° within 3 px.
- Close gaps of g ≤ 3 px between endpoints whose tangents agree within 30° and point at each other. This is Canny-style
  edge linking with gap bridging, done in numpy/scipy (label, then an endpoint KD-tree).

**Result:** ordered contours. Each pixel keeps the Phase 4 features (E, θ, Δ = dpar·n + de1·e1 + de2·e2, the standard
errors, rho/chi2, D, scale).

**Orientation:** each pixel's Δ is oriented so that dpar ≥ 0, so the lit side is consistent along a shadow contour.
For material contours, dpar may flip sign; that is used below.

## 2. Contour statistics (one vector per contour; all robust)

| feature | definition | targets |
|---|---|---|
| length L | pixels after linking | i |
| ISD estimate n_c | SE-weighted robust mean of the unit Δ (iterated with 2σ trimming); spread σ_dir = robust angular MAD | iii |
| map agreement a_map | angle(n_c, median map n along the contour) | iii |
| neutral margin | angle(n_c, g) − angle(n_c, n_map) | ii |
| step constancy | piecewise-constant fit of log\|Δ·n_c\| along the contour, change-point penalty; residual MAD and number of change points | ii, iii |
| constancy across materials | number of significant changes of the **side colours** (in-plane mean of each side, from the half-disk means) along the contour while the step stays constant (no change point in the step at those places) | ii |
| sign flips | share of pixels where the raw dpar changes sign (a material edge between two materials whose lightness order reverses) | i |
| texture | median chi2 / rho along the contour; the contour-level test uses the number of independent windows (L / window diameter) | i, ii |
| isolation | candidate density in a band around the contour (texture regions are dense) | i |

## 3. Contour classification

The rules are deliberately simple, with few parameters, all tuned on synthetic data:
- **reject** (not output) if L < L_min, or the step is not constant (residual MAD > τ_s with no change point explained
  by a side change), or σ_dir > τ_dir, or the isolation density is > τ_iso.
- **illumination** if a_map ≤ c_wide (tuned in 5–10°; the real error tail reaches about 10°), AND at least one of:
  - (A) neutral margin ≥ m₀: the contour's own ISD is clearly off neutral;
  - (B) constancy across materials: at least one side-colour change with the step unchanged, which is a shadow
    crossing materials;
  - (C) contour-level texture equality passes with enough power.
- **ambiguous** if a_map ≤ c_wide and none of A, B or C. This is the lightness-only case: the step is consistent with
  both a shadow and an albedo change, and nothing on the contour separates them.
- **material** otherwise. Material output stays the D edges, as in Phase 4.

## 4. Mixed sections and the per-contour ISD (target iii)

**Per-contour ISD.** n_c replaces the map direction in the classification. The map only has to agree within c_wide,
which handles both the ISD tail and the step-size dependence of the ISD direction.

**Carrying the step into mixed sections:**
- Along an ordered contour, pixels whose Δ fits n_c (and the local step level) are "clean".
- A run of non-clean pixels is labelled illumination (coincident) if:
  - clean sections bound it, on both sides or on one side with the run shorter than L_carry;
  - the contour geometry is continuous through it (no split);
  - its along-n_c component is within a factor of the carried step s.
- The material part Δ − s·n_c is reported, not used.

**[B] Limitation of the current coincident stress set.** Its shadow and albedo boundaries are identical along the
whole mask, so no clean section exists and nothing can be carried. There, a contour can't be separated, and the honest
output is "ambiguous".
- Proposal: add a **partially coincident** variant (b′), where the shadow occluder is the mask shifted or cut so that
  30–70% of the shadow boundary runs along the albedo boundary and the rest crosses clean surface. This is the
  realistic case: a shadow that runs into a curb and then along it.
- Keep (b) as a test whose expected output is "ambiguous or illumination, never material".

## 5. Tuning and evaluation

**Caches:**
- Contours and their features are computed once per (image, t_link) on the Phase 4 caches: v2, the stress sets and
  the originals.
- The rules are then cheap to re-evaluate, as in Phase 4's tuning.

**Tuning data (synthetic only):**
- v2 base: recall and FA;
- lightness-only stress set: illum rate (ambiguous is allowed);
- coincident sets (b) and (b′): coincident recall, albedo-only illum rate;
- shadow-only control.

**Objective:**
- Maximize v2 recall subject to:
  - synthetic material-edge illum rate (lightness + albedo) ≤ the reference's (0.352);
  - FA ≤ the reference's (185.5 / 1k);
  - coincident (b′) recall ≥ Phase 4's.
- Search: 2-fold cross-validation by image; random search over about 10 parameters.

**sv set (Phase 5's planned test).** The step changes at geometric edges in sv, so constancy is piecewise. Change
points are allowed but counted. Report sv against base.

**Real evaluation (never tuned on):**
- **Snapshots:** the frozen one and, once it exists, the blind-reviewed one.
- **Metrics:**
  - i+b recall (centre rule);
  - the split confusions: (a) boundary, (b) off-boundary FA, (c) patch FA;
  - rule-3 readings on (a) at 0.05 / 0.10 / 0.15 and on (c) at 0.001 / 0.002 / 0.003, against Phase 4, p4_k2 and
    ref_nogeom;
  - the m-confusion categories again, with the sub-types of (2).
- All of it with and without 084.
- **Targets:**
  - (i) should mainly lower (b) and (c) at unchanged recall;
  - (ii) should lower (a) on lightness-like pairs;
  - (iii) should raise recall at large ISD error and on b pairs.
- runtime target: under 5 s per image (Phase 4 features 3.3 s, plus linking and statistics, estimated < 1 s).

## Decisions requested before implementation
1. Add the partially coincident stress set (b′), and treat the fully coincident set (b) as "ambiguous allowed"?
   Lean: yes.
2. Lightness-only contours with no evidence A, B or C are output as **ambiguous**. Recall keeps counting illumination
   only, with ambiguous reported separately as now. That lowers recall on single-material shadows on near-neutral-ISD
   images (070, 079, 082). Lean: yes, it's the physically honest answer, and recall at matched confusion will show
   the cost.
3. Range for c_wide: 5–10°. Lean: tune within it.
4. The material output stays the D edges, unchanged from Phase 4. Lean: yes.
