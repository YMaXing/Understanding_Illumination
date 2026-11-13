# Study 2 synthetic: H35 variants and the H35 x V2 interaction (no annotation needed)

Definitions: `study2.py` docstring. |s(4)|-weighted (unweighted in brackets). Release on the frozen material edges; base step − material.

## Item 6: variants

| arm | glossy (neutral S): shadow recall ↑ (n 54) | glossy (coloured S): shadow recall ↑ (n 54) | lightness-only (no S): illum rate ↓ (n 30) | glossy lightness-only (neutral S): illum rate ↓ (n 30) | glossy lightness-only (coloured S): illum rate ↓ (n 30) |
|---|---|---|---|---|---|
| SM | 0.878 (0.774) | 0.878 (0.774) | 0.779 (0.648) | 0.593 (0.490) | 0.653 (0.533) |
| H35 | 0.885 (0.778) | 0.883 (0.778) | 0.783 (0.651) | 0.604 (0.498) | 0.665 (0.542) |
| H35+tol | 0.885 (0.778) | 0.883 (0.778) | 0.783 (0.651) | 0.603 (0.497) | 0.665 (0.542) |
| (a)+tol | 0.887 (0.780) | 0.885 (0.781) | 0.790 (0.657) | 0.679 (0.550) | 0.691 (0.561) |
| (b)+tol | 0.890 (0.781) | 0.884 (0.779) | 0.784 (0.652) | 0.634 (0.518) | 0.672 (0.547) |
| (c)+tol | 0.879 (0.774) | 0.879 (0.775) | 0.807 (0.670) | 0.644 (0.527) | 0.671 (0.547) |
| bias-gated | 0.878 (0.774) | 0.881 (0.776) | 0.779 (0.648) | 0.593 (0.490) | 0.653 (0.533) |
| loosen-only | 0.881 (0.777) | 0.885 (0.781) | 0.791 (0.656) | 0.640 (0.524) | 0.693 (0.561) |

Released candidate pixels (sum over images): glossy: H35 4402, H35+tol 4330, (a)+tol 14786, (b)+tol 5929, (c)+tol 1088, bias-gated 822; glossy_col: H35 3447, H35+tol 3371, (a)+tol 14346, (b)+tol 4478, (c)+tol 715, bias-gated 1358; lightness: H35 1399, H35+tol 1314, (a)+tol 6335, (b)+tol 1714, (c)+tol 635, bias-gated 314; glossy_lightonly: H35 1424, H35+tol 1357, (a)+tol 6690, (b)+tol 2007, (c)+tol 732, bias-gated 298; glossy_lightonly_col: H35 1548, H35+tol 1486, (a)+tol 6317, (b)+tol 2049, (c)+tol 461, bias-gated 315.
Calibration: images with own calibration 173 / 198; loosen-only alpha > 0.06 on 83; bias gate g ≥ 0.5 on 20; surfaces with a scene-calibrated S (c) 11287; surfaces with a percentile bound (a) 73006.

## Item 7: H35 × V2 (H29 base, frozen V2 gate; weight form: w_illum < 0.5 at the GT pixel)

| arm | glossy (neutral S): shadow recall ↑ | glossy (coloured S): shadow recall ↑ | lightness-only (no S): illum rate ↓ | glossy lightness-only (neutral S): illum rate ↓ | glossy lightness-only (coloured S): illum rate ↓ |
|---|---|---|---|---|---|
| H29 base | 0.796 (0.672) | 0.796 (0.673) | 0.785 (0.654) | 0.604 (0.499) | 0.661 (0.540) |
| bundle | 0.691 (0.563) | 0.691 (0.563) | 0.181 (0.148) | 0.066 (0.056) | 0.115 (0.097) |
| bundle + H35 | 0.692 (0.564) | 0.695 (0.565) | 0.182 (0.148) | 0.067 (0.056) | 0.118 (0.100) |
| bundle + H35, z on S-corrected step | 0.697 (0.567) | 0.697 (0.566) | 0.182 (0.148) | 0.070 (0.058) | 0.128 (0.107) |

### Dev 084 (descriptive; pairs, weight form)

Released material pixels (H35 on the H29 edges): 277; raw pixels with an S-corrected side vector: 499; calibration: image, bias θ1 +6.32°, σ_ISD 6.36°.

| arm | i+b weight-relaxed recall | R-ADD misses relaxed (of 47) | m relaxed (weight) | m weight-harmful |
|---|---|---|---|---|
| H29 base | 0.682 | 8 | 0.360 | 0.055 |
| bundle | 0.647 | 7 | 0.214 | 0.029 |
| bundle + H35 | 0.696 | 13 | 0.214 | 0.029 |
| bundle + H35, z on S-corrected step | 0.703 | 13 | 0.214 | 0.029 |

## Reading (2026-11-12; synthetic + dev 084 descriptive; no annotation used)

### Item 6: H35 variants on synthetic

- **Gains on synthetic glossy shadows are small for every arm** (step − material is already at 0.878).
  - H35 adds +0.007 with neutral S and +0.005 with coloured S, at a risk of +0.004 / +0.011 / +0.012 on the three
    lightness-only sets.
  - The coloured offset barely weakens H35 (neutral-S model).
- **The 2 × q68 acceptance tolerance changes almost nothing** (about 2% fewer releases, same rates). On synthetic,
  the image scatter is wide enough that it rarely binds.
- **(a) percentile bound:** releases 3–4× more pixels. Recall gain +0.009 / +0.007, but risk +0.086 on glossy
  lightness-only (0.593 → 0.679). **Worst trade.**
- **(b) illuminant-line S:** best neutral-glossy gain (+0.012), but on coloured S (+0.006) it is no better than H35,
  and risk is +0.041 / +0.019.
- **(c) scene-calibrated S:** no recall gain (+0.001), and the highest risk on plain lightness-only (+0.028).
- **Bias-gated:** g ≥ 0.5 on only 20 of 198 images, so it releases almost nothing (identical to SM on 4 of 5 sets).
- **Loosen-only:** recall +0.003 / +0.007, risk +0.012 / +0.047 / +0.040.
- **Reading:** no Study 2 variant improves on frozen H35's recall-for-risk trade on synthetic. (b) is the only one
  with a larger gain, and it pays for it in risk.

### Item 7: H35 × V2

- **The V2 gate almost removes the lightness-only risk on synthetic:** illumination rate 0.785 → 0.181 (plain),
  0.604 → 0.066 (glossy neutral), 0.661 → 0.115 (glossy coloured). That is what it was built for.
- **But it costs synthetic shadow recall, and not because of gloss.**
  - Weight form: 0.796 → 0.691 on glossy, and 0.824 → 0.717 on the plain v2 base (no S, 60 images).
  - Benchmark v2 injects shadows along the ISD rotated by a random 0–4° error, the error range taken from real
    i-pair statistics, while the detector gets the unrotated map. The gate reads part of those shadows as off-ISD,
    toward neutral.
  - On the real development pairs the bundle's recall cost was 0.03.
  - **[flag]** This synthetic cost (about 0.11) is a warning on the bundle's sensitivity to ISD error. The delta = 0
    twins of benchmark v2 would separate the ISD-error part; not run.
- **H35 on top of the bundle:** glossy recall +0.001 (neutral) / +0.004 (coloured), risk +0.001 to +0.003.
  - The S-corrected z adds +0.005 / +0.002 recall, at +0.003 / +0.010 risk on glossy lightness-only.
- **Dev 084, the one real glossy image** (weight form, pairs):
  - bundle + H35 raises i+b recall 0.647 → 0.696, with R-ADD misses relaxed 7 → 13, and adds no m relaxation or harm.
  - The S-corrected z adds +0.007 recall (R-ADD unchanged at 13).
  - The bundle alone costs 084 −0.035 against the H29 base.
- **Reading:** the correction helps a little on real 084 and on synthetic glossy, and costs a little risk on
  coloured-S lightness-only.
  - **[flag, owner]** Whether bundle + H35 uses the corrected z is a GLOSSY_PROTOCOL freeze decision. Lean: use it
    (gain on the target, risk ≤ +0.01). It is a small effect either way.
