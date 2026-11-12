# Illumination-edge detector: remaining failure modes and improvements

*Understanding Illumination project. Status as of 2026-11-11.*

## Context

The smoothness loss on illumination maps should be relaxed only where illumination really changes (shadow boundaries, shading discontinuities). Relaxing it at a material boundary is harmful, because it lets material changes leak into the illumination map. The adopted detector is **step − material**: log-brightness step edges, minus edges found by a material detector working in log-chromaticity and using the image's illuminant spectral direction (ISD). The loss uses the detections through a soft weight map (`w_illum`) and combines it with the geometry weight (`w_union = min(geom w, w_illum)`).

**Data.** The detector was analysed on 10 development images (871 annotated pairs) and evaluated on 15 held-out images (1,098 pairs). Each pair is labelled as crossing an illumination edge (*i*), a material boundary (*m*), or both at once (*b*).

**Metrics.** All figures are weighted by each pair's scale-space step at the priority scale σ* = 4 px, so major edges count more than faint or thin ones.

| Metric | Meaning |
|---|---|
| **Recall** | Share of *i* and *b* pairs whose edge is detected (or relaxed by the weight map) |
| **Harm** | Share of *m* pairs whose boundary is relaxed by the illumination detector and not already relaxed by geometry |
| **Zone rule / weight rule** | Harm counted from detections within ±2 px of the boundary, or from the actual weight map (`w_illum` < 0.5 at the boundary). The weight rule reflects what the loss really applies |
| **D(λ)** | The pre-registered decision statistic: recall gain − λ × reduction in confusion on long contours, with λ = 0.25 (recall-first: missed major edges cannot be recovered later, false relaxations can) |

The findings come from a case-by-case walkthrough of every failure on the 10 development images, which produced a failure taxonomy, followed by targeted what-if experiments and one pre-registered validation run on the 15 held-out images.

## Remaining failure modes of step − material

### Recall: missed illumination edges

| Failure mode | Mechanism | Where it bites | Status |
|---|---|---|---|
| **Glossy surfaces** | Semi-glossy paint mirrors bright surroundings, adding a roughly neutral term to both sides of a shadow edge. This rotates the measured step off the ISD, the material detector reads it as a colour change, and subtraction removes the edge. | Dev: 0.58 of the missed weight, almost all on one image (taiwei_cui_084, a blue painted wall and the shadows under its handrail). Held-out: 3 of 50 misses. | Partly fixed by H35 (below): 22 of 48 misses recovered on dev. The remaining 26 are limited by its darkest-pixel bound. Not validated, because the held-out images contain almost no glossy surfaces. |
| **Thin shadow bands** | The step detector compares brightness 12 px on either side of a candidate edge, wider than shadow bands 5–10 px across. | **The leading recall failure on held-out** (0.42 of the missed weight); 0.27 on dev without 084. | Not addressed. Thin features are deferred by the priority scale, and both pixel-level thin-band rules tried failed. |
| **Coincident edges** | A shadow lying exactly on a material boundary is removed together with the material edge. | Dev: 0.21 of the missed weight. | Practically absorbed for the loss: geometry relaxes every such case on dev, even with the Laplacian geometry channel restricted. |
| **Small residual classes** | Detections 1–3 px off the edge, local ISD error in dark near-neutral scenes, saturated pixels, weak steps. | A few cases each. | Minor. |

### Precision: material boundaries wrongly relaxed

| Failure mode | Mechanism | Where it bites | Status |
|---|---|---|---|
| **Colour-blind boundaries** | Lightness-only material changes, such as white paint on grey or faint lines on asphalt. Their chromaticity barely changes, so the colour-based material test cannot see them. | **The dominant held-out failure:** 123 of 186 boundary confusions. On dev, 19 harmful confusions under the weight rule. | **Unaddressed.** No photometric cue separated them at acceptable recall cost; a step-magnitude gate failed the decision rule. They need non-photometric evidence, such as learned or segmentation-based material cues, semantic priors (road markings), or region-level shadow-state reasoning. |
| **Seams** | Cracks, joints, manhole and mortar grooves are dark because of geometry. They are real but sub-scale illumination features that should not be relaxed. | The largest harmful class on dev (23 under the weight rule). | Partly helped by H29 (23 → 16). Thin-band rules and an importance-weighted map failed the decision rule. |
| **Coarse gating** | The material detector confirms each edge at a coarse scale (about 12 px), which drops thin or small material structures such as trims, stripes and knobs. | The largest boundary class on dev; smaller on held-out. | About half fixed by H29 on dev (harmful 8 → 5 under the weight rule). |
| **Minor classes** | Material and step edges offset by 2–5 px, dark noisy regions, saturation, junctions where the fine test is weak, short mortar segments lost to the minimum edge length. | A few cases each. | Mostly open. |
| **Mostly harmless context** | Detections inside an annotation patch, far-field clutter, detections far from the annotated boundary. | Many counts, little harm. | No action needed. |

### Two harm amplifiers outside the detections themselves

**The soft weight map spreads relaxation sideways.** A detection 2–3 px from a material boundary still lowers the weight at the boundary below 0.5. Harm measured on the actual weight map is therefore far above harm measured from detections alone (held-out 0.417 against 0.248; dev 0.269 against 0.150). Narrowing the map was the most effective single lever found.

**The Laplacian geometry channel is over-broad.** It currently relaxes many of the illumination detector's errors (latent harm), together with its own false positives on smooth depth ramps. If that channel is restricted later, held-out harm under the zone rule rises from 0.248 to 0.417. The illumination detector's standalone precision is therefore the number to track.

**Label semantics.** Some counted failures are labelling questions rather than detector errors: shading across kerb folds labelled as material, real shadow features running parallel to a material boundary, and a few pairs flagged as possible label errors. Held-out labels stay frozen; development labels change only through documented owner verdicts.

## Improvements made

Three fixes were developed, each targeting a failure class. They exist as frozen variants: **candidate 1** (H29 plus the narrow soft map) and **candidate 1 + H35**. None has been adopted yet.

| Fix | Failure mode targeted | Development evidence | Held-out evidence |
|---|---|---|---|
| **H29:** skip the coarse confirmation when the fine material evidence is strong | Coarse gating, seams | 28 material confusions removed for 4 lost illumination pairs; zone-rule harm 0.150 → 0.130 | Part of candidate 1's gain below |
| **Narrow soft map** (plateau 1 px, fall-off σ 1 px, instead of 2 px / 1 px) | Relaxation spreading onto nearby material boundaries | Weight-rule harm 0.269 → 0.225 alone, 0.187 combined with H29 | Part of candidate 1's gain below; costs some thin-band recall |
| **H35:** physically constrained additive term for glossy surfaces | Glossy surfaces | 22 of 48 misses recovered on the glossy wall; thin-band recall 0.656 → 0.829; no new confusions anywhere | Inert (no pair changed), as expected without glossy surfaces |

## Held-out validation of candidate 1

Candidate 1 was compared with step − material in a single pre-registered run on the 15 held-out images. These images had been used once before, so this is a re-use validation: protected from all tuning in this round, but not a pristine test.

| | Dev (selected the candidate) | Held-out (15 images) |
|---|---|---|
| Recall change | −0.013 | −0.007 [−0.013, −0.002] |
| Long-contour confusion change | −0.150 | −0.043 [−0.095, −0.012] |
| D(0.25) | +0.024 [+0.011, +0.032], passes | +0.004 [−0.006, +0.018], does not pass |
| D(0.5) | +0.062, passes | +0.015 [−0.001, +0.041], does not pass |
| Weight-rule harm | 0.269 → 0.187 | 0.417 → 0.356 |

**Outcome: not adopted under the pre-registered rule.** The gain shrank about 70% from dev to held-out. Candidate 1's main precision fix (H29) targets coarse gating, which dominates on dev, while held-out is dominated by colour-blind boundaries, which candidate 1 does not address. Candidate 1 is nevertheless a real trade rather than a regression: both the recall loss and the confusion reduction have intervals excluding zero, harm fell under every rule, and the break-even λ is about 0.16. It was not *demonstrated* better at the recall-first λ = 0.25 with 15 images.

## Tried and ruled out

Orientation-aware material subtraction (traded recall for harm at 1:1 or worse), two pixel-level thin-band dropping rules (one too broad, one with no effect), a penumbra-adaptive soft map (worse than fixed widths), step-magnitude gates for colour-blind boundaries (break-even λ ≈ 0.28, failing at 0.25), an importance-weighted soft map (failed the decision rule), and a seam continuity check (failed its regression cases). Thin-band polarity is kept as a descriptor only.

## Summary and next steps

Step − material's main remaining weaknesses are **colour-blind material boundaries** (the largest precision problem), **thin shadow bands** (the largest recall problem on held-out), **seams**, and **glossy surfaces**. Real but not yet validated progress has been made on coarse gating, seams, glossy surfaces and soft-map harm.

| Next step | Purpose |
|---|---|
| Carry step − material, candidate 1 and candidate 1 + H35 into the downstream loss experiments as separate arms, with the soft-map width declared as a loss hyperparameter | Measure what the detection-level differences actually mean for illumination-map quality |
| Fresh random test set (new images from the sampling order), with a pre-registered pooled analysis of the 15 and the new images | Resolve an effect of candidate 1's size and make any adoption a validated claim |
| Gloss-selected evaluation set, selected by an image-only gloss criterion and annotated blind | Measure H35's benefit where it applies, and test a pre-specified looser darkest-pixel bound |
| Non-photometric material cues | Address colour-blind boundaries, the dominant remaining harm |
