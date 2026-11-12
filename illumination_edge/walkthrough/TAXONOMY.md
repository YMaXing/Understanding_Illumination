# Failure taxonomy (step − material; extend only through an approved QUEUE.md edit)

## As given

Recall (i/b not hit):
- R-ADD: removed by material subtraction because of an additive term (glossy or specular; best neutral S > 0 aligns
  the step). Cases: F1, F12.
- R-THIN: thin band; the step detector is gapped or silent (band width < about 2σ*). Cases: F2, F13.
- R-OFFSET: the step detector fired 1–3 px off the segment (e.g. pulled by an adjacent highlight). Case: F12.
- R-COINC: coincident triple edge (depth + illumination + material) removed by subtraction; geom covers. Case: F11.
- R-ISD: removed by subtraction because of local ISD error > 3.4°.
- R-WEAK: weak or soft step below the step detector's thresholds.

Precision (m called illumination):
- P-COLOURBLIND: no chroma evidence after the correction (truly lightness-only). Cases: F3, F20, F21.
- P-DARK: dark/noisy side swamps the chroma test. Case: F5.
- P-GATING: fine D ≥ hi but no coarse support (thin or small material structure). Cases: F16, F17, F18.
- P-OFFSET: a material edge exists, but 2–5 px from the surviving step pixels. Cases: F14, F4.
- P-SAT: saturation on one side; the material test has no valid pixels. Cases: F15, F19.
- P-SEAM: a thin cavity seam, joint or groove (dark from geometry); sub-scale illumination that should not be
  relaxed. Cases: F22, F23, F24.
- P-PATCH: detections only inside a patch on texture or clutter (annotation artifact). Cases: F6, F7, F9.
- P-FAR: far-field clutter (depth percentile ≥ 90). Cases: F8, F10.
- P-LATENT: covered by geometry today; harmful if geometric relaxation is restricted (an overlay flag, not exclusive).
  Cases: F4, F5.
- P-LABEL?: possible label error. Case: F10.

A failure may carry several flags; the primary class is the first matching in the order above, plus all flags.

## Operational rules (`walkthrough.py classify`; my implementation, for approval)

Shared quantities (per pair, `outputs/walkthrough/desc_<set>.json`):
- **Located edge:** for i/b, the max |∇L₄| on the segment (`importance.pair_s`); for m, the `m_confusion` boundary.
- **Raw-step hit (`hit_raw`)** and **step − material hit (`hit`):** an illumination pixel within 1 px of the segment.
  - `sub_near`: the raw step hits but step − material does not, or raw-step pixels lie within 3 px and none of
    step − material's do.
- **thin:** |s(8)|/|s(2)| < 0.4, or a fitted band width < 2σ* = 8 px while |s| does attenuate (ratio < 0.6).
- **Valid fraction:** 0 < I < 65000 in every channel, in the material test's own half-disks at the located edge
  (normal = the segment). Fine: radius 4 with guard 1.5. Coarse: radius 12 (its 6 px at half resolution) with guard 2.
  - `sat_invalid` = either valid fraction < 0.5.
- **Dark dip (seam):** in the unsmoothed log luma along the segment (the step detector's own L), a true local minimum
  within ±6 px of the located edge that is
  - ≤ 6 px wide at half depth;
  - ≥ max(0.3, 4 × the flanks' roughness) deep;
  - ≥ 0.3 below both patch levels;
  - with a step − material crossing within 3 px of one of its edges.

Recall (order R-SAT, R-ADD, R-THIN, R-OFFSET, R-COINC, R-ISD, R-WEAK):
- **R-SAT** (added 2026-11-11, first): the raw step does not hit, and the step detector's input is saturated at the
  edge: fine test-window valid fraction < 0.5, or a patch ≥ 50% saturated. Its validity mask removes the edge before
  Canny.
- **R-ADD:** (`sub_near` or a material edge within 2 px of the segment) and the additive explanation holds (best S
  ≥ 20 counts lowers the angle to the ISD by ≥ 1° to ≤ 3.4°); not a b pair.
- **R-THIN:** raw step does not hit, and thin.
- **R-OFFSET:** raw step does not hit, and the nearest raw-step pixel is 1–3 px from the segment, unless the band is thin and the raw step sits on its far edge (then flag R-FAREDGE instead; 2026-11-11).
- **R-COINC:** `sub_near`, and geom w < 0.5 within 2 px of the located edge (channels recorded).
- **R-ISD:** `sub_near`, not additive, not a b pair, and an angle at S = 0 > 3.4°.
- **R-WEAK:** raw step does not hit, not thin, and the step is below a detector threshold:
  - eq. 3 step < ln 1.4;
  - or no Canny pixel within 3 px of the located edge at any σ;
  - or the best two-sided test < ln 1.4.

Precision (order P-SAT, P-PATCH, P-REMOTE, P-FAR, P-SEAM, P-COLOURBLIND, P-DARK, P-GATING, P-SCALE?, P-OFFSET, P-PARALLEL):
- **P-COLOURBLIND:** near the boundary (§ approved edit 2), valid, darker side σ < 0.04, pair chroma gap / floor < lo (2), and detector
  fine D < hi.
- **P-DARK:** near the boundary, valid, darker side σ ≥ 0.04.
- **P-GATING:** near the boundary, valid, fine D ≥ hi, and either no coarse support at the edge, or a thin structure
  (thin, or paired edges ≤ 8 px) whose nearest material edge is > 5 px from the surviving step pixels.
- **P-OFFSET:** near the boundary, valid, and the nearest material edge 2–5 px from
  the surviving step pixels.
- **P-GATING offset extension** (2026-11-11): valid, not in-patch, not near, the nearest surviving step pixel ≤ 8 px off,
  fine chroma term D_mu ≥ hi at the boundary, and no coarse support → P-GATING with the flag P-GATING-OFFSET.
- **P-FOLD-SHADING?** (flag, label semantics, 2026-11-11): pair D < hi, fold-channel cover, normal change > 30°.
- **R-ADD-PARTIAL** (recall flag, 2026-11-11): R-ISD and best S lowers the angle by ≥ 2° but not to ≤ 3.4°.
- **P-SCALE?** (provisional class after P-GATING, 2026-11-11): near the boundary, valid, pair chroma D_pair ≥ hi, but
  the detector's fine D < hi at the boundary. The chroma difference exists at patch scale but not inside the
  detector's 4 px half-disks. Cases: 083's 1794168502679, 084's 1794169457051.
- **P-PARALLEL**, physical test (owner, 2026-11-11; replaces the 4–8 px window). Valid, not in-patch, a material
  edge within 2 px of the located boundary, the nearest surviving detection 2–12 px off the boundary on a contour within
  20° of the material contour, and **shadow-like**. Shadow-like: across the detection, the log-RGB change between
  window medians 2–5 px on either side has an along-ISD part ≥ ln 1.4 and an in-plane D = max(0, dperp − 0.06|dpar|) /
  0.03 < lo (2). Applied uniformly (no exception for 084's siding ridge).
- **P-PARALLEL** (first version, superseded): valid, not in-patch, a material edge within 2 px of the located boundary, the
  nearest surviving step pixel 4–8 px off the boundary along the segment, and its contour within 20° of the material
  contour (structure-tensor orientations). Also reported as a flag under any primary class.
  - **Note (owner, 2026-11-11): P-PARALLEL = adjacent illumination feature.** In every case examined so far, the
    parallel line is a real illumination feature beside a material boundary, so the detection is correct:
    075's shadow-like dark rim (1646951), 075's lit strip (1642560), and 080's contact shadow (1556570).
    - Summaries report harm with the P-PARALLEL confusions excluded, as for P-FOLD-SHADING?.
- **P-SEAM-TEX?** (soft flag, 2026-11-11): P-SEAM with flank roughness > 0.1 log. The dip may be texture (080's
  vegetation case: 0.128; confirmed seams 0.031–0.055). No class change; revisit after all 10 images.
- **P-COLOURBLIND-WEAK** (provisional sub-flag, 2026-11-11): as P-COLOURBLIND but lo ≤ pair chroma / floor < hi (weak
  evidence); the pair takes P-COLOURBLIND with this sub-flag. Revisit after all 10 images.
- **P-SAT:** `sat_invalid`.
- **P-SEAM:** dark dip.
- **P-PATCH:** category 2a (every crossing pixel inside a patch).
- **P-REMOTE** (context class after P-PATCH, 2026-11-11): not in-patch, and the nearest detection on the segment is
  > 12 px from the located boundary. The long m segment crosses another edge; the boundary is not relaxed. An
  annotation-geometry artifact.
- **P-FAR:** depth percentile at the segment midpoint ≥ 90.
- **Flags:**
  - **P-LATENT:** the zone rule says geometry covers the boundary.
  - **P-LABEL?:** it looks like an i pair (no chroma evidence, |dpar| 0.7–1.3 × the image's median i-pair |dpar|)
    or like a b pair (|dpar| ≥ 0.7 × that median, with chroma evidence); and in both cases the darker / brighter
    side is within ×/÷1.5 of the image's shadow / lit reference.

## Approved edits (2026-11-11; applied)

1. **Precision order:** P-SAT, P-PATCH, P-FAR, P-SEAM, then P-COLOURBLIND, P-DARK, P-GATING, P-OFFSET.
   - Context classes first, so a far-field or seam failure isn't reported by its symptom.
   - Every report gives the primary class plus all flags.
   - The first-given order is still computed as `class_v0`, for reference.
2. **Near the boundary:** detections 2–4 px off the boundary (not in-patch) count as near it for P-COLOURBLIND /
   P-DARK / P-GATING / P-OFFSET.
   - F4 = P-COLOURBLIND + P-LATENT.
   - Its geometric cover is recorded as a Laplacian-only false positive on a smooth depth ramp
     (`case_notes.json`).
3. **P-LABEL?:** set by the rule, or by an owner's label verdict in `case_notes.json` (F10 -> b).
4. **Thresholds** are in `walkthrough.PARAMS`; ±25% sensitivity in `step1/addendum.md`.
5. **P-PARALLEL** class after P-OFFSET, and the provisional **P-COLOURBLIND-WEAK** sub-flag (from 075).
6. **P-GATING offset extension; flags P-FOLD-SHADING? and R-ADD-PARTIAL** (from 079).
7. **P-SEAM-TEX? soft flag; P-PARALLEL noted as an adjacent illumination feature** (from 082).
8. **R-SAT** first recall class; the far-edge label only for thin bands (from 083).
9. **P-SCALE?** provisional class after P-GATING (from 084).
10. **P-REMOTE** context class after P-PATCH (from 088).
11. **Flag dispositions (all-10 summary, accepted):** P-COLOURBLIND-WEAK a sub-flag; P-SEAM-TEX?, P-LABEL?, P-FOLD-SHADING? soft only; P-SCALE? kept; P-PARALLEL at 8 px pending the gap check.
12. **P-PARALLEL physical test** (shadow-like parallel step within 12 px), replacing the distance-only window (Step 3 review).
