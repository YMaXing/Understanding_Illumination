# Colour-blind boundaries: what we tried and why it didn't work

Nov 13, 2026 · @Yueren Xing

## Summary

No colour-blind fix works yet. Every rule that reduced relaxation at colour-blind boundaries removed a comparable or larger share of relaxation at real shadow edges. The one apparent success, the V2 gate, came mostly from weights falling just under the metric's 0.5 threshold; measured continuously, it keeps only 0.64 of shadow relaxation.

The photometric approach is now exhausted: the one informative cue is too weak against ISD uncertainty. The next step is learned contextual cues. Separately, H29 is a genuine improvement, but for a different failure mode (coarse gating).

## The problem

Colour-blind boundaries are lightness-only material changes, such as white paint on grey asphalt or light against dark concrete. They are the dominant precision failure of step − material: 123 of 186 boundary confusions on the 15 held-out images had no chroma evidence.

In log RGB, a shadow's step points along the ISD, log(1 + L\_D/L\_A). A lightness-only material step points along the neutral axis (1, 1, 1)/√3. The two directions differ only by the ISD's angle from neutral, θ, typically 3–6° outdoors.

The material detector tolerates an in-plane deviation of α·|dpar|, with α = 0.06 (about 3.4°), to absorb penumbra curvature and ISD error. For a neutral step the leftover chroma gap is:

```latex
\text{gap} = |\Delta| \cos\theta \, (\tan\theta - \alpha)
```

It is zero for θ ≤ 3.4° and tiny just above (0.022 for |Δ| = 2.2 at θ = 4°). So these boundaries pass as shadows, and the smoothness loss is wrongly relaxed there.

## How results were judged

All attempts were evaluated on 25 development images: the 10 original dev images plus the 15 former held-out images, which became development data after their validation run. Pairs are weighted by their step strength at the priority scale (|s(4)|), so major edges count most.

The decision statistic is D(λ) = Δrecall − λ·Δconfusion. Recall covers illumination pairs (i, b); confusion covers material pairs (m) relaxed by contours of 16 px or more. With the pre-registered λ = 0.25, losing 1 point of shadow recall must buy at least 4 points of confusion reduction. A change passes only if the lower bound of its 95% image-bootstrap CI is above 0.

Two forms of the metrics were used:

- **Pass/fail:** a pair counts as relaxed if the weight map `w_illum` is below 0.5 at its edge. Primary for changes that switch pixels on or off.
- **Continuous:** the mean relaxation (1 − `w_illum`) across the edge zone. Primary for anything that rescales weights, because it is what a smoothness loss actually sees. Added late, after the control study showed the pass/fail form can be gamed by weights near 0.5.

Parameters were chosen by leaving one image out at a time, to give an out-of-sample estimate.

## Measures taken and results

Of 16 measures, one cue (the neutral-vs-ISD direction) carries real information; no rule built on it passes the continuous metric while targeting colour-blind boundaries. Cue strength is the AUC for separating shadow pairs from colour-blind material pairs (0.5 = chance).

| Measure | Idea | Result | Verdict |
| --- | --- | --- | --- |
| Scene shadow-step magnitude (H27) | Colour-blind steps don't match the scene's typical shadow size | AUC 0.95 with the true step, 0.60–0.61 when estimated. Best soft gate: D(0.25) −0.003, break-even λ ≈ 0.28 | Failed |
| Edge sharpness (H30) | Paint edges are sharper than penumbras | AUC 0.61, CI reaching 0.43 | Dropped |
| Thin-band polarity (H31) | Thin bright bands are paint; thin dark bands are shadows | Too few cases to judge | Descriptor only |
| Lit/shadow reference (H28) | A shadowed material also appears lit elsewhere | AUC 0.74 with the true step, 0.55–0.57 estimated | Dropped |
| Texture equality | A shadow preserves texture; paint changes it | AUC 0.50–0.61, inverted on dev | Dropped |
| Contour continuation | A shadow continues across other materials with the same step | Covers 12% of shadows and 2 of 97 colour-blind pairs | Kept as a shadow veto |
| **Neutral-vs-ISD direction (z)** | The step points toward neutral, not along the ISD | **AUC 0.76 \[0.64, 0.85\]** | **The only real cue** |
| Logistic combination | Combine all cues | AUC 0.66, below z alone | Dropped |
| Rule V1: z gate, constant ISD error 1.8° | Down-weight relaxation on neutral-leaning contours | D(0.25) +0.025 \[−0.019, +0.058\]; lost strong shadows in two images | Failed |
| Rule V2: z gate, ISD error calibrated per image (0.8–7°) | Same, with honest per-image uncertainty | Pass/fail D(0.25) +0.014 \[−0.010, +0.039\] out of sample. **Continuous D(0.25) −0.257 \[−0.286, −0.233\]**; keeps 0.64 of shadow relaxation | Failed: blanket weakening |
| V3: V2 plus ISD bias correction (+1.5°) | Correct the shadows' lean toward neutral | Shrinks the separation; the fitted rule switches itself off | Dropped |
| V2g: V2 plus a strong-step guard | Protect strong shadows | D(0.25) +0.006; colour-blind harm removed falls 0.41 → 0.12 | Failed |
| Per-image material tolerance α | Tie the detector's tolerance to each image's scatter | Changes 36–38% of material-edge pixels; loosening helps one glossy image, tightening is redundant with V2 | Dropped |
| Control: constant gate (m = 0.563) | Is V2 just "relax less everywhere"? | Continuous D(0.25) −0.275, almost identical to V2 | Showed V2 is mostly blanket |
| Steep z gate (w = 1) | Use z more selectively | Most selective (colour-blind ÷ shadow relaxation kept: 0.78), but continuous D(0.25) −0.076 | Failed |
| Confident z gate (z ≥ 2, contours ≥ 16 px) | Act only where z is sure | Continuous D(0.25) +0.013, but selects 15 of 868 contours and removes 0.02 of colour-blind harm | Not a colour-blind fix |

## Why it didn't work

The limit is physical and statistical, not an implementation bug.

1. **The signal is about as small as the noise.** Shadow and lightness-only steps are separated by θ = 3–6°. The per-image scatter of real shadows around the ISD map is 0.8–7° (about 3° pooled). So z is rarely confident: the contours causing colour-blind harm have a median z of 0.21, and 54 of 64 sit below z = 2.
2. **Some cases are locally indistinguishable.** A material change whose colours happen to differ along the ISD lands at the shadow position (p ≈ 0), and so does any step in a scene whose ISD is close to neutral. Only 0.12 of dev's colour-blind harm could be removed for this reason.
3. **A soft gate spends a weak cue on everything.** The fitted gate's multiplier only ranged from 0.42 to 0.66 across z in \[−3, 3\], so it roughly halved relaxation on every contour without the veto. The pass/fail metric hid this: weights pushed to just under or just over 0.5 flip a pair's count without changing what the loss sees much.
4. **The other cues measure the wrong thing or rely on weak estimates.** Texture fails because relief texture comes partly from sun-cast micro-shadows that fade in skylight. Magnitude and references depend on an estimated scene shadow step that ranges from 0.34× to 2.04× the true value.

## What we keep

- **The diagnosis:** why the chroma test is blind to these boundaries, and which cases no local photometric cue can separate.
- **The z cue and per-image ISD calibration** (uncertainty and bias, estimated from shadows that continue across materials). Both are inputs any future rule can use.
- **The continuous metric and the constant-gate control,** now required for every change that rescales weights.
- **H29** (skipping the coarse check when fine material evidence is strong): continuous D(0.25) +0.009 \[+0.004, +0.015\], with no loss of shadow relaxation. It fixes coarse gating, not colour-blind boundaries.
- **The frozen V2 bundle,** kept as a record and labelled "mostly blanket weakening". It is neither the colour-blind fix nor a downstream arm.

## Next step: learned contextual cues

The physics says only non-local evidence (what the two sides are) can separate these cases, so the next track uses pretrained models:

| Cue | Candidate model | Question it answers |
| --- | --- | --- |
| Material similarity | Materialistic (SIGGRAPH 2023) | Are the two sides the same material, regardless of shading? |
| Road-marking segmentation | Mask2Former trained on Mapillary Vistas | Is one side a lane or crosswalk marking? |
| Shadow detection | SILT (ICCV 2023); fallback SDDNet | Is there a shadow boundary at this edge at all? |

Each cue is first tested for feasibility: how well it separates shadow pairs from colour-blind pairs, and how often it wrongly splits the two sides of a real shadow (the recall risk). A rule follows only if a cue is strong, and it is judged on the continuous D(0.25) with images held out. The models are used only where the photometric test is ambiguous.

Prerequisites: a scoped approval to download these weights, a separate environment, a licence check (research-only terms accepted for feasibility), and a fixed tone mapping from the 16-bit linear TIFFs to sRGB.

A cheaper side check needs no new model: run the existing ISD network at full resolution instead of resized to 512 px. The two maps differed by up to 5.3°, and better ISD accuracy directly strengthens z.
