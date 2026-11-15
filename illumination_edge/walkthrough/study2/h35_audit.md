# Glossy dev subset: H35 constraint audit and unconstrained ceiling (development data; descriptive)

Frozen labels verified (SHA-256 73a0f96b434e8159…). Definitions: `glossy_h35audit.py` docstring. Thinned (30 px) primary, all pairs secondary; |s(4)|-weighted.

## Item 1: R-ADD audit, thinned (30 px), primary: 21 main-set G i/b misses classed R-ADD (|s|-weight 38.8)

**First failing condition** (constraints dropped cumulatively in this order):

| first failing condition | pairs | |s|-weighted share |
|---|---|---|
| - darkest-pixel bound | 18 | 0.923 |
| - neutrality | 2 | 0.058 |
| no raw step pixel near the segment | 1 | 0.019 |

**Sole blocker** (the miss is recovered when only that constraint is dropped from full H35):

| constraint dropped alone | pairs recovered | |s|-weighted share |
|---|---|---|
| surface-shared S | 0 | 0.000 |
| darkest-pixel bound | 16 | 0.829 |
| neutrality | 1 | 0.029 |
| direction cosine | 0 | 0.000 |
| release threshold (D < 2) | 17 | 0.857 |

**Per image** (pairs; first failing condition counts):

| image | R-ADD misses | first failing conditions |
|---|---|---|
| acharya_mrudula_072 | 2 | - neutrality 2 |
| taiwei_cui_105 | 3 | - darkest-pixel bound 3 |
| baskar_akilan_030 | 15 | - darkest-pixel bound 15 |
| baskar_akilan_013 | 1 | no raw step pixel near the segment 1 |

## Item 1: R-ADD audit, all pairs, secondary: 38 main-set G i/b misses classed R-ADD (|s|-weight 62.9)

**First failing condition** (constraints dropped cumulatively in this order):

| first failing condition | pairs | |s|-weighted share |
|---|---|---|
| - darkest-pixel bound | 34 | 0.938 |
| - neutrality | 2 | 0.036 |
| no raw step pixel near the segment | 2 | 0.026 |

**Sole blocker** (the miss is recovered when only that constraint is dropped from full H35):

| constraint dropped alone | pairs recovered | |s|-weighted share |
|---|---|---|
| surface-shared S | 0 | 0.000 |
| darkest-pixel bound | 31 | 0.862 |
| neutrality | 3 | 0.053 |
| direction cosine | 0 | 0.000 |
| release threshold (D < 2) | 33 | 0.898 |

**Per image** (pairs; first failing condition counts):

| image | R-ADD misses | first failing conditions |
|---|---|---|
| acharya_mrudula_072 | 2 | - neutrality 2 |
| taiwei_cui_105 | 15 | - darkest-pixel bound 14; no raw step pixel near the segment 1 |
| baskar_akilan_030 | 20 | - darkest-pixel bound 20 |
| baskar_akilan_013 | 1 | no raw step pixel near the segment 1 |

## Item 2: unconstrained ceiling, thinned (30 px), primary

| arm | G i/b recall (n 194) | G m conf_long (n 120) | whole main set: i/b recall / m conf_long | G i/b newly relaxed vs base (n, |s|) | G m newly confused vs base (n, |s|) | main m newly confused vs base (n) |
|---|---|---|---|---|---|---|
| SM | 0.796 | 0.179 | 0.920 / 0.274 | – | – | – |
| SM + unconstrained | 0.938 | 0.196 | 0.965 / 0.312 | 18, 31.73 | 3, 1.47 | 11 |
| H29 | 0.789 | 0.161 | 0.916 / 0.257 | – | – | – |
| H29 + unconstrained | 0.938 | 0.178 | 0.963 / 0.295 | 19, 33.37 | 3, 1.47 | 11 |

D(λ) on the main G set, thinned (30 px), primary:

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) |
|---|---|---|---|---|---|---|
| SM + unconstrained | SM | +0.1417 | +0.0171 | +0.1374 [+0.0064, +0.2039] ✓; +0.0531 to +0.1564 | +0.1331 [-0.0036, +0.2010]; +0.0478 to +0.1521 | +0.1348 [+0.0061, +0.2007] ✓ |
| H29 + unconstrained | H29 | +0.1490 | +0.0171 | +0.1447 [+0.0064, +0.2159] ✓; +0.0531 to +0.1647 | +0.1405 [-0.0036, +0.2126]; +0.0478 to +0.1604 | +0.1371 [+0.0061, +0.2046] ✓ |
| H29 + unconstrained | SM | +0.1417 | -0.0009 | +0.1419 [+0.0122, +0.2056] ✓; +0.0587 to +0.1609 | +0.1421 [+0.0105, +0.2051] ✓; +0.0590 to +0.1611 | +0.1292 [+0.0089, +0.1871] ✓ |

D(λ) on the whole main set, thinned (30 px), primary:

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) |
|---|---|---|---|---|---|---|
| SM + unconstrained | SM | +0.0449 | +0.0383 | +0.0353 [-0.0064, +0.0908]; +0.0035 to +0.0461 | +0.0258 [-0.0200, +0.0834]; -0.0060 to +0.0395 | +0.0351 [-0.0059, +0.0897] |
| H29 + unconstrained | H29 | +0.0470 | +0.0373 | +0.0377 [-0.0060, +0.0962]; +0.0037 to +0.0490 | +0.0284 [-0.0191, +0.0890]; -0.0055 to +0.0427 | +0.0361 [-0.0054, +0.0920] |
| H29 + unconstrained | SM | +0.0427 | +0.0208 | +0.0375 [-0.0031, +0.0922]; +0.0056 to +0.0484 | +0.0323 [-0.0135, +0.0903]; +0.0010 to +0.0468 | +0.0351 [-0.0027, +0.0853] |

## Item 2: unconstrained ceiling, all pairs, secondary

| arm | G i/b recall (n 288) | G m conf_long (n 161) | whole main set: i/b recall / m conf_long | G i/b newly relaxed vs base (n, |s|) | G m newly confused vs base (n, |s|) | main m newly confused vs base (n) |
|---|---|---|---|---|---|---|
| SM | 0.775 | 0.161 | 0.907 / 0.286 | – | – | – |
| SM + unconstrained | 0.947 | 0.173 | 0.963 / 0.318 | 35, 55.88 | 3, 1.47 | 13 |
| H29 | 0.770 | 0.138 | 0.904 / 0.270 | – | – | – |
| H29 + unconstrained | 0.947 | 0.151 | 0.962 / 0.302 | 36, 57.53 | 3, 1.47 | 13 |

D(λ) on the main G set, all pairs, secondary:

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) |
|---|---|---|---|---|---|---|
| SM + unconstrained | SM | +0.1714 | +0.0129 | +0.1682 [+0.0026, +0.2479] ✓; +0.1010 to +0.1974 | +0.1649 [-0.0015, +0.2453]; +0.0967 to +0.1942 | +0.1632 [+0.0025, +0.2415] ✓ |
| H29 + unconstrained | H29 | +0.1764 | +0.0129 | +0.1732 [+0.0026, +0.2560] ✓; +0.1010 to +0.2033 | +0.1700 [-0.0015, +0.2536]; +0.0967 to +0.2001 | +0.1648 [+0.0025, +0.2440] ✓ |
| H29 + unconstrained | SM | +0.1714 | -0.0093 | +0.1737 [+0.0120, +0.2505] ✓; +0.1086 to +0.2029 | +0.1760 [+0.0127, +0.2528] ✓; +0.1117 to +0.2053 | +0.1617 [+0.0095, +0.2340] ✓ |

D(λ) on the whole main set, all pairs, secondary:

| arm | vs | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) |
|---|---|---|---|---|---|---|
| SM + unconstrained | SM | +0.0565 | +0.0329 | +0.0483 [-0.0057, +0.1099]; +0.0157 to +0.0619 | +0.0401 [-0.0161, +0.1034]; +0.0071 to +0.0569 | +0.0471 [-0.0053, +0.1077] |
| H29 + unconstrained | H29 | +0.0580 | +0.0322 | +0.0500 [-0.0054, +0.1142]; +0.0159 to +0.0640 | +0.0420 [-0.0154, +0.1075]; +0.0076 to +0.0592 | +0.0478 [-0.0049, +0.1092] |
| H29 + unconstrained | SM | +0.0549 | +0.0166 | +0.0508 [-0.0018, +0.1106]; +0.0184 to +0.0647 | +0.0466 [-0.0080, +0.1082]; +0.0146 to +0.0643 | +0.0479 [-0.0019, +0.1038] |

## Item 2: bare-metal misfire check (all bare-metal pairs)

| base | pairs with released pixels near them (zone or patch, + 2 px) | released pixels near them | m pairs newly relaxed | i/b pairs newly relaxed |
|---|---|---|---|---|
| SM | 1 of 31 | 1 | 0 of 18 | 0 of 13 |
| H29 | 1 of 31 | 1 | 0 of 18 | 0 of 13 |

Released material pixels per image (unconstrained): 072 SM 760 / H29 823; 005 SM 84 / H29 84; 037 SM 708 / H29 1221; 105 SM 3410 / H29 4070; 030 SM 2359 / H29 2525; 013 SM 580 / H29 645; 113 SM 1698 / H29 2059; 100 SM 843 / H29 864; 025 SM 842 / H29 885; 013 SM 1164 / H29 1314; 097 SM 2601 / H29 2731; 036 SM 864 / H29 991.

## Reading (2026-11-15; 12 glossy dev images; development data, descriptive)

- **The darkest-pixel bound blocks H35 on its own target misses.**
  - Of the 21 main-set G i/b misses classed R-ADD (thinned; 38 all pairs), the first failing condition is the
    darkest-pixel bound for 18, |s|-weighted 0.92 (all pairs 0.94).
  - Neutrality is next: 2 pairs, 0.06, both on acharya_mrudula_072.
  - 1 pair has no raw step pixel near its segment, so no release can help (0.02).
  - Surface-shared S and the direction cosine never fail first and are never sole blockers.
- **Sole blockers:**
  - dropping the bound alone recovers 16 of 21 (0.83);
  - dropping the release threshold (D < 2) alone recovers 17 (0.86);
  - neutrality alone recovers 1.
  - So under the bound, the best neutral S lowers D but not below 2. **The bound and the threshold bind together; the
    bound is the lever.**
- **The misses are concentrated:** 15 of the 21 are on baskar_akilan_030 and 3 on taiwei_cui_105. Any variant's effect
  will rest on 2–3 images.
- **The unconstrained ceiling** (per-pixel neutral S, no bound, no direction, D < 2; H35's own ablation):
  - G i/b recall 0.796 → 0.938 on step − material (0.789 → 0.938 on H29): 18 of the 194 thinned G i/b pairs newly
    relaxed.
  - G m conf_long 0.179 → 0.196 (3 G m pairs newly confused).
  - Main G set D(0.25) +0.137 [+0.006, +0.204] (SM base) and +0.145 [+0.006, +0.216] (H29 base). D(0.5) CIs touch 0;
    LOO ranges are positive.
  - **The cost is outside the G set:** 11 main-set m pairs newly confused (whole-main-set conf_long 0.274 → 0.312).
    Whole main set D(0.25) +0.035 [−0.006, +0.091], not shown.
  - **Bare-metal misfire check:** 1 released pixel near 1 of 31 bare-metal pairs; no bare-metal pair changes.
- **What the ceiling means:** almost all of the glossy shadow gap (0.80 vs 0.97 on matte) is recoverable by the
  additive model when the bound is lifted. The price is extra confusion on non-glossy material boundaries. The question
  for item 3 is whether a bound that is looser than the darkest pixel but still physical keeps most of the gain and less
  of that cost.
