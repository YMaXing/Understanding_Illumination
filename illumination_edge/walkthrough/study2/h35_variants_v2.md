# H35-SB variants v2 (NEXT_PLAN.md; descriptive; no variant adopted or frozen)

**None of these images can validate a variant; all are development data. Validation needs new captures.**

Arms and constants: `h35_variants_v2.py` docstring (fixed in NEXT_PLAN.md before any S was inspected). H29 base primary, SM base secondary. Real: 12 glossy dev + 9 confirmation (frozen labels / strata / 30 px thinning) + taiwei_cui_084 (dev v2 labels, thinned at 30 px here) + 5 B images. Weight form, |s(4)|-weighted; image bootstrap 2000 (seed 0); LOO = leave-one-image-out range.

SM base equals the frozen detector's material on all 27 real images: True. Frozen-SB replica asserted equal to glossy_h35sb.release_sb on every image.

## Real images, H29 base (primary)

### thinned 30 px (primary)

| arm | G i/b recall | share of base-missed G i/b weight recovered | G m conf_long | L conf_long | new conf vs base: G / L / non-G (main) | new conf in strata |
|---|---|---|---|---|---|---|
| base | 0.835 | – | 0.310 | 0.361 | – | – |
| frozen H35-SB | 0.896 | 0.370 | 0.325 | 0.539 | 1 / 1 / 2 | 1 |
| (1) dielectric cap | 0.896 | 0.370 | 0.325 | 0.539 | 1 / 1 / 2 | 1 |
| (1d) surface-ratio (descriptive) | 0.896 | 0.370 | 0.325 | 0.539 | 1 / 1 / 2 | 1 |
| (2) clean-surface bound | 0.896 | 0.370 | 0.325 | 0.539 | 1 / 1 / 2 | 1 |
| (3) illuminant-line S | 0.900 | 0.394 | 0.325 | 0.539 | 1 / 1 / 4 | 3 |

### all pairs (secondary)

| arm | G i/b recall | share of base-missed G i/b weight recovered | G m conf_long | L conf_long | new conf vs base: G / L / non-G (main) | new conf in strata |
|---|---|---|---|---|---|---|
| base | 0.822 | – | 0.295 | 0.307 | – | – |
| frozen H35-SB | 0.904 | 0.460 | 0.304 | 0.425 | 1 / 1 / 3 | 2 |
| (1) dielectric cap | 0.904 | 0.460 | 0.304 | 0.425 | 1 / 1 / 3 | 2 |
| (1d) surface-ratio (descriptive) | 0.904 | 0.460 | 0.304 | 0.425 | 1 / 1 / 3 | 2 |
| (2) clean-surface bound | 0.904 | 0.460 | 0.304 | 0.425 | 1 / 1 / 3 | 2 |
| (3) illuminant-line S | 0.907 | 0.475 | 0.304 | 0.425 | 1 / 1 / 5 | 4 |

### Overall D(λ), thinned main set, 22 images (all i/b recall and m conf_long)

| arm | vs | Δ recall | Δ conf_long | D(0.25) [CI] (LOO) | D(0.5) [CI] (LOO) |
|---|---|---|---|---|---|
| frozen H35-SB | base | +0.0280 | +0.0086 | +0.0259 [-0.0011, +0.0592] (+0.0138 to +0.0293) | +0.0237 [-0.0038, +0.0579] (+0.0115 to +0.0275) |
| (1) dielectric cap | base | +0.0280 | +0.0086 | +0.0259 [-0.0011, +0.0592] (+0.0138 to +0.0293) | +0.0237 [-0.0038, +0.0579] (+0.0115 to +0.0275) |
| (1) dielectric cap | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (1d) surface-ratio (descriptive) | base | +0.0280 | +0.0086 | +0.0259 [-0.0011, +0.0592] (+0.0138 to +0.0293) | +0.0237 [-0.0038, +0.0579] (+0.0115 to +0.0275) |
| (1d) surface-ratio (descriptive) | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (2) clean-surface bound | base | +0.0280 | +0.0086 | +0.0259 [-0.0011, +0.0592] (+0.0138 to +0.0293) | +0.0237 [-0.0038, +0.0579] (+0.0115 to +0.0275) |
| (2) clean-surface bound | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (3) illuminant-line S | base | +0.0334 | +0.0108 | +0.0307 [+0.0044, +0.0639] (+0.0189 to +0.0348) | +0.0280 [+0.0016, +0.0612] (+0.0160 to +0.0320) |
| (3) illuminant-line S | frozen H35-SB | +0.0054 | +0.0022 | +0.0048 [+0.0000, +0.0119] (+0.0023 to +0.0055) | +0.0043 [+0.0000, +0.0104] (+0.0023 to +0.0049) |

### Glass-side and bare-metal pairs: releases near them (≤ 6 px of the segment) and newly relaxed

| arm | glass-side: pairs with releases / px / newly relaxed | bare-metal: pairs with releases / px / newly relaxed |
|---|---|---|
| frozen H35-SB | 8 / 71 / 1 | 4 / 27 / 1 |
| (1) dielectric cap | 8 / 71 / 1 | 4 / 27 / 1 |
| (1d) surface-ratio (descriptive) | 8 / 71 / 1 | 4 / 27 / 1 |
| (2) clean-surface bound | 8 / 71 / 1 | 4 / 27 / 1 |
| (3) illuminant-line S | 14 / 115 / 2 | 7 / 56 / 3 |

Clean-surface bound fallbacks (< 10 remaining candidates → frozen SB bound): **10357 of 10357 surfaces** on the 27 real images.
Released material px per arm (all real images): frozen H35-SB 11992, (1) dielectric cap 11989, (1d) surface-ratio (descriptive) 11992, (2) clean-surface bound 11992, (3) illuminant-line S 19731.

## Real images, SM base (secondary)

### thinned 30 px (primary)

| arm | G i/b recall | share of base-missed G i/b weight recovered | G m conf_long | L conf_long | new conf vs base: G / L / non-G (main) | new conf in strata |
|---|---|---|---|---|---|---|
| base | 0.844 | – | 0.338 | 0.505 | – | – |
| frozen H35-SB | 0.902 | 0.372 | 0.352 | 0.683 | 1 / 1 / 2 | 1 |
| (1) dielectric cap | 0.902 | 0.372 | 0.352 | 0.683 | 1 / 1 / 2 | 1 |
| (1d) surface-ratio (descriptive) | 0.902 | 0.372 | 0.352 | 0.683 | 1 / 1 / 2 | 1 |
| (2) clean-surface bound | 0.902 | 0.372 | 0.352 | 0.683 | 1 / 1 / 2 | 1 |
| (3) illuminant-line S | 0.906 | 0.397 | 0.352 | 0.683 | 1 / 1 / 5 | 2 |

### all pairs (secondary)

| arm | G i/b recall | share of base-missed G i/b weight recovered | G m conf_long | L conf_long | new conf vs base: G / L / non-G (main) | new conf in strata |
|---|---|---|---|---|---|---|
| base | 0.832 | – | 0.329 | 0.402 | – | – |
| frozen H35-SB | 0.910 | 0.462 | 0.338 | 0.520 | 1 / 1 / 3 | 1 |
| (1) dielectric cap | 0.910 | 0.462 | 0.338 | 0.520 | 1 / 1 / 3 | 1 |
| (1d) surface-ratio (descriptive) | 0.910 | 0.462 | 0.338 | 0.520 | 1 / 1 / 3 | 1 |
| (2) clean-surface bound | 0.910 | 0.462 | 0.338 | 0.520 | 1 / 1 / 3 | 1 |
| (3) illuminant-line S | 0.912 | 0.477 | 0.338 | 0.520 | 1 / 1 / 7 | 2 |

### Overall D(λ), thinned main set, 22 images (all i/b recall and m conf_long)

| arm | vs | Δ recall | Δ conf_long | D(0.25) [CI] (LOO) | D(0.5) [CI] (LOO) |
|---|---|---|---|---|---|
| frozen H35-SB | base | +0.0271 | +0.0086 | +0.0249 [-0.0018, +0.0580] (+0.0130 to +0.0282) | +0.0227 [-0.0050, +0.0567] (+0.0107 to +0.0264) |
| (1) dielectric cap | base | +0.0271 | +0.0086 | +0.0249 [-0.0018, +0.0580] (+0.0130 to +0.0282) | +0.0227 [-0.0050, +0.0567] (+0.0107 to +0.0264) |
| (1) dielectric cap | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (1d) surface-ratio (descriptive) | base | +0.0271 | +0.0086 | +0.0249 [-0.0018, +0.0580] (+0.0130 to +0.0282) | +0.0227 [-0.0050, +0.0567] (+0.0107 to +0.0264) |
| (1d) surface-ratio (descriptive) | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (2) clean-surface bound | base | +0.0271 | +0.0086 | +0.0249 [-0.0018, +0.0580] (+0.0130 to +0.0282) | +0.0227 [-0.0050, +0.0567] (+0.0107 to +0.0264) |
| (2) clean-surface bound | frozen H35-SB | +0.0000 | +0.0000 | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) | +0.0000 [+0.0000, +0.0000] (+0.0000 to +0.0000) |
| (3) illuminant-line S | base | +0.0332 | +0.0117 | +0.0303 [+0.0035, +0.0643] (+0.0178 to +0.0344) | +0.0274 [+0.0004, +0.0618] (+0.0147 to +0.0314) |
| (3) illuminant-line S | frozen H35-SB | +0.0062 | +0.0030 | +0.0054 [+0.0009, +0.0124] (+0.0032 to +0.0062) | +0.0047 [+0.0008, +0.0104] (+0.0032 to +0.0054) |

### Glass-side and bare-metal pairs: releases near them (≤ 6 px of the segment) and newly relaxed

| arm | glass-side: pairs with releases / px / newly relaxed | bare-metal: pairs with releases / px / newly relaxed |
|---|---|---|
| frozen H35-SB | 5 / 47 / 0 | 4 / 16 / 1 |
| (1) dielectric cap | 5 / 47 / 0 | 4 / 16 / 1 |
| (1d) surface-ratio (descriptive) | 5 / 47 / 0 | 4 / 16 / 1 |
| (2) clean-surface bound | 5 / 47 / 0 | 4 / 16 / 1 |
| (3) illuminant-line S | 8 / 63 / 1 | 6 / 34 / 2 |

Clean-surface bound fallbacks (< 10 remaining candidates → frozen SB bound): **8878 of 8878 surfaces** on the 27 real images.
Released material px per arm (all real images): frozen H35-SB 10591, (1) dielectric cap 10588, (1d) surface-ratio (descriptive) 10591, (2) clean-surface bound 10591, (3) illuminant-line S 17020.

### taiwei_cui_084: the 47 R-ADD misses, weight-relaxed (H29 base)

| base | frozen H35-SB | (1) dielectric cap | (1d) surface-ratio (descriptive) | (2) clean-surface bound | (3) illuminant-line S |
|---|---|---|---|---|---|
| 8 | 42 | 42 | 42 | 42 | 42 |

## Metal check (5 B images, H29 base): released px inside the owner's judged groups

Groups = frozen H35-SB's released pixels, 8-connected after a 13 × 13 dilation, largest first (as the inspection page and verdict.json). Released px outside every group form NEW groups, rendered for the owner's judgement (not counted as metal / not metal).

| image | arm | released px | in judged-metal groups | in judged non-metal groups | in not-judged groups | NEW (outside all groups) | new groups |
|---|---|---|---|---|---|---|---|
| acharya_mrudula_111 | frozen H35-SB | 159 | 15 | 144 | 0 | 0 | 0 |
| acharya_mrudula_111 | (1) dielectric cap | 159 | 15 | 144 | 0 | 0 | 0 |
| acharya_mrudula_111 | (1d) surface-ratio (descriptive) | 159 | 15 | 144 | 0 | 0 | 0 |
| acharya_mrudula_111 | (2) clean-surface bound | 159 | 15 | 144 | 0 | 0 | 0 |
| acharya_mrudula_111 | (3) illuminant-line S | 263 | 20 | 145 | 0 | 98 | 8 |
| baskar_akilan_045 | frozen H35-SB | 203 | 203 | 0 | 0 | 0 | 0 |
| baskar_akilan_045 | (1) dielectric cap | 203 | 203 | 0 | 0 | 0 | 0 |
| baskar_akilan_045 | (1d) surface-ratio (descriptive) | 203 | 203 | 0 | 0 | 0 | 0 |
| baskar_akilan_045 | (2) clean-surface bound | 203 | 203 | 0 | 0 | 0 | 0 |
| baskar_akilan_045 | (3) illuminant-line S | 203 | 203 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | frozen H35-SB | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | (1) dielectric cap | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | (1d) surface-ratio (descriptive) | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | (2) clean-surface bound | 0 | 0 | 0 | 0 | 0 | 0 |
| baskar_akilan_057 | (3) illuminant-line S | 0 | 0 | 0 | 0 | 0 | 0 |
| taiwei_cui_104 | frozen H35-SB | 276 | 137 | 105 | 34 | 0 | 0 |
| taiwei_cui_104 | (1) dielectric cap | 273 | 134 | 105 | 34 | 0 | 0 |
| taiwei_cui_104 | (1d) surface-ratio (descriptive) | 276 | 137 | 105 | 34 | 0 | 0 |
| taiwei_cui_104 | (2) clean-surface bound | 276 | 137 | 105 | 34 | 0 | 0 |
| taiwei_cui_104 | (3) illuminant-line S | 1094 | 205 | 117 | 88 | 684 | 29 |
| visaria_keval_016 | frozen H35-SB | 1084 | 32 | 461 | 591 | 0 | 0 |
| visaria_keval_016 | (1) dielectric cap | 1084 | 32 | 461 | 591 | 0 | 0 |
| visaria_keval_016 | (1d) surface-ratio (descriptive) | 1084 | 32 | 461 | 591 | 0 | 0 |
| visaria_keval_016 | (2) clean-surface bound | 1084 | 32 | 461 | 591 | 0 | 0 |
| visaria_keval_016 | (3) illuminant-line S | 2294 | 38 | 540 | 772 | 944 | 101 |

Not judged by the owner (recorded as such): visaria_keval_016 57 groups / 591 px, taiwei_cui_104 7 groups / 34 px (frozen H35-SB release). NEW groups for judgement: 138 crops in `outputs/h35_variants_v2/metal_new/index.html`.

## New confusions vs H29 (any tag, any stratum, all pairs)

| arm | pairs (thinned-in) | list |
|---|---|---|
| frozen H35-SB | 7 (5) | 105 t=1794554546940 main; 105 t=1794554575438 main; 100 t=1794680294558 main; 048 t=1794790609947 bare_metal G; 048 t=1794790714960 main G L; 048 t=1794790852717 main G; 007 t=1794794322546 glass_side G |
| (1) dielectric cap | 7 (5) | 105 t=1794554546940 main; 105 t=1794554575438 main; 100 t=1794680294558 main; 048 t=1794790609947 bare_metal G; 048 t=1794790714960 main G L; 048 t=1794790852717 main G; 007 t=1794794322546 glass_side G |
| (1d) surface-ratio (descriptive) | 7 (5) | 105 t=1794554546940 main; 105 t=1794554575438 main; 100 t=1794680294558 main; 048 t=1794790609947 bare_metal G; 048 t=1794790714960 main G L; 048 t=1794790852717 main G; 007 t=1794794322546 glass_side G |
| (2) clean-surface bound | 7 (5) | 105 t=1794554546940 main; 105 t=1794554575438 main; 100 t=1794680294558 main; 048 t=1794790609947 bare_metal G; 048 t=1794790714960 main G L; 048 t=1794790852717 main G; 007 t=1794794322546 glass_side G |
| (3) illuminant-line S | 11 (9) | 105 t=1794554546940 main; 105 t=1794554575438 main; 100 t=1794680294558 main; 048 t=1794790407119 main; 048 t=1794790410584 main; 048 t=1794790600689 bare_metal G; 048 t=1794790606535 bare_metal G; 048 t=1794790609947 bare_metal G; 048 t=1794790714960 main G L; 048 t=1794790852717 main G; 007 t=1794794322546 glass_side G |

Crops: `outputs/h35_variants_v2/newconf/index.html`.

## Synthetic (H29 base)

Shadow recall = |s(4)|-weighted share of GT centreline pixels within max(2, w/2) px of an illumination detection (G1–G6, v1 glossy). Lightness-only illumination rate (G7, v1 glossy lightness-only) = the same share on lightness-only boundary pixels (within 2 px; lower is better). G5 / G6: share of the region's H29 material pixels released, and illumination pixels in the region (all images summed).

| case | n | base | frozen H35-SB | (1) dielectric cap | (1d) surface-ratio (descriptive) | (2) clean-surface bound | (3) illuminant-line S |
|---|---|---|---|---|---|---|---|
| G1 | 54 | 0.766 | 0.775 | 0.775 | 0.775 | 0.775 | 0.777 |
| G2 | 54 | 0.769 | 0.777 | 0.777 | 0.777 | 0.777 | 0.778 |
| G3 | 54 | 0.765 | 0.770 | 0.770 | 0.770 | 0.770 | 0.772 |
| G4 | 54 | 0.757 | 0.761 | 0.761 | 0.761 | 0.761 | 0.762 |
| G5 | 35 | 0.423 | 0.424 | 0.424 | 0.424 | 0.424 | 0.425 |
| G6 | 35 | 0.675 | 0.676 | 0.676 | 0.676 | 0.676 | 0.677 |
| G7 (illumination rate on lightness-only edges) | 54 | 0.261 | 0.261 | 0.261 | 0.261 | 0.261 | 0.261 |
| v1_glossy | 54 | 0.867 | 0.877 | 0.877 | 0.877 | 0.877 | 0.882 |
| v1_glossy_lightonly (illumination rate on lightness-only edges) | 30 | 0.592 | 0.679 | 0.679 | 0.679 | 0.679 | 0.705 |
| G5: region material released / illumination px in region | 35 | 0.000 / 209347 | 0.017 / 212059 | 0.017 / 212059 | 0.017 / 212059 | 0.017 / 212059 | 0.031 / 214319 |
| G6: region material released / illumination px in region | 35 | 0.000 / 343407 | 0.008 / 344897 | 0.008 / 344897 | 0.008 / 344897 | 0.008 / 344897 | 0.017 / 346452 |

G4 (mixed-material): bound-setting pixels lying on the second-material band — frozen H35-SB 3998 of 9216; clean-surface bound (pixels at or below its bound) 3998 of 9216.
Clean-surface bound fallbacks on synthetic images: 166852 surfaces in total.

## Fitted S / L_env (frozen H35-SB, H29 base; reported after the runs, descriptive; F_MAX = 0.2 was fixed before)

| kind | n | S / L_env median | min | max | share > F_MAX (0.2) |
|---|---|---|---|---|---|
| dev recovery | 61 | 0.0128 | 0.0018 | 0.0541 | 0.00 |
| confirmation new confusion | 4 | 0.0059 | 0.0033 | 0.0178 | 0.00 |
| metal-misfire group | 14 | 0.0206 | 0.0078 | 0.3086 | 0.14 |

S = median fitted S of the frozen H35-SB releases (S > 0) within 6 px of the pair's segment, or in the metal group.

Per item: conf 048 1794790609947 S 108 / L_env 32966 = 0.0033; conf 048 1794790714960 S 136 / L_env 32966 = 0.0041; conf 048 1794790852717 S 250 / L_env 32966 = 0.0076; conf 007 1794794322546 S 617 / L_env 34639 = 0.0178; meta 111 group 3 S 259 / L_env 33235 = 0.0078; meta 045 group 1 S 913 / L_env 38901 = 0.0235; meta 045 group 2 S 989 / L_env 38901 = 0.0254; meta 045 group 3 S 748 / L_env 38901 = 0.0192; meta 045 group 4 S 783 / L_env 38901 = 0.0201; meta 045 group 5 S 3445 / L_env 38901 = 0.0885; meta 104 group 3 S 887 / L_env 42957 = 0.0206; meta 104 group 4 S 1032 / L_env 42957 = 0.0240; meta 104 group 5 S 8877 / L_env 42957 = 0.2067; meta 104 group 6 S 13259 / L_env 42957 = 0.3086; meta 104 group 7 S 500 / L_env 42957 = 0.0116; meta 104 group 9 S 881 / L_env 42957 = 0.0205; meta 104 group 10 S 412 / L_env 42957 = 0.0096; meta 016 group 8 S 313 / L_env 39927 = 0.0078.

## Reading (2026-11-16; descriptive; no variant adopted or frozen)

**None of these images can validate a variant. All are development data; validation needs new captures.**

- **(1) Dielectric cap: almost no effect.** It is identical to frozen H35-SB everywhere except taiwei_cui_104, where 3
  fewer pixels are released (in a judged-metal group).
  - Why: 0.2 × L_env is about 6,600–11,200 DN on the real images, far above the surface bounds that already cap S.
  - The fitted S / L_env values, read after the runs, explain it. Dev recoveries have a median of 0.013 (max 0.054);
    the 4 confirmation confusions 0.003–0.018; the metal-misfire groups a median of 0.021, with 2 of 14 above 0.2.
  - Metal misfires and dielectric recoveries overlap on this scale. So an L_env-scaled cap at F_max = 0.2 cannot
    separate them, and a lower F_max would also cut the recoveries.
- **(1d) Surface-ratio form: inert by construction.** S is already bounded by 0.95 × the darker side, which is below
  the lit side, so k = 1 × lit-side brightness never binds.
- **(2) Clean-surface bound: degenerate as defined.** It falls back to the frozen bound on every surface: 10,357 of
  10,357 on the real images and all 166,852 on synthetic.
  - The candidates are material-edge pixels, and their dark-side chroma lies far from every lit-side cluster. On
    baskar_akilan_030 the median distance to the surface's own cluster is 0.60, against the 0.05 radius. Fewer than 10
    clean candidates ever remain.
  - The mechanism it targets is real. On synthetic G4, 43 % of frozen H35-SB's bound-setting pixels (3,998 of 9,216)
    lie on the second-material band. This variant's definition just cannot act on it.
- **(3) Illuminant-line S: a small gain at a cost.**
  - **Gains** (thinned, H29 base):
    - G i/b recall 0.896 → 0.900;
    - share of H29-missed weight recovered 0.370 → 0.394;
    - overall D(0.25) vs frozen H35-SB +0.0048 [+0.0000, +0.0119] (LOO +0.0023 to +0.0055).
  - **Costs:**
    - new non-G confusions 2 → 4 (main) and stratum confusions 1 → 3;
    - glass-side and bare-metal releases roughly double;
    - on the B images, 1,726 more released pixels (138 new groups, now rendered for the owner's judgement);
    - synthetic metal (G5) release rate 1.7 % → 3.1 %;
    - v1 glossy lightness-only illumination rate 0.679 → 0.705 (worse).
- **Synthetic v2 at the dielectric scale** (S = F · L_env, about 1,600–8,000 DN): every arm gains little over H29
  (G1 0.766 → 0.775–0.777). The S that the scene implies exceeds what the surface bound allows.
  - G7 (glossy lightness-only at this scale) is unchanged at 0.261 for all arms.
  - The v1 glossy lightness-only risk persists (0.592 → 0.679 for frozen H35-SB).
- **Builder fixes, recorded:**
  - 6 bases have no glossy region (6 per case; 5 in G5 / G6). They were excluded, as in v1, giving effective sizes
    54 / 54 / 54 / 54 / 35 / 35 / 54.
  - The G4 band masks were rewritten as the union over regions. A replay from the frozen spec reproduced every image
    byte-identically; the build had saved only the last region's band.
