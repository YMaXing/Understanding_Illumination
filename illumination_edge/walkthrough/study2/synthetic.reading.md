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
