# Study 3, arm-B round 2: diagnostics and declared variants (25 development images; descriptive; nothing tuned)

Definitions: `armb2.py` docstring. Weight-form cells from the frozen soft map 2 / 1 and study1c's zones. Check: coarse hysteresis rebuilt from the cache reproduces the detector's coarse edges on 24 / 25 images (others differ by 18 px: the cache stores the coarse strength in float16); H29h therefore adds seeded components to the detector's own coarse edges, so with the seed rule off it is the detector exactly; the rebuilt step − material and H29 cells equal precision_char's (mismatches: SM 0, H29 0).

## Part B, item 3: recall cost of (i) / (ii) on mixed contours

Lost i / b pair: relaxed under the base, not under the variant. Its cost goes to the dropped units holding the nearest detection of its relaxing zone pixels; a unit is mixed if it also carries an m pair or another b pair.

| variant | scope | lost i/b pairs | cost (\|s\|-weighted) | on mixed units: pairs / cost share | mixed via m pairs / via b pairs only | lost pairs with no dropped unit found |
|---|---|---|---|---|---|---|
| SM + (i) | pooled | 48 | 45.8 | 0 / 0.00 | 0 / 0 | 0 |
| SM + (i) | pooled excl. 084 | 24 | 28.5 | 0 / 0.00 | 0 / 0 | 0 |
| SM + (ii) | pooled | 20 | 17.9 | 0 / 0.00 | 0 / 0 | 0 |
| SM + (ii) | pooled excl. 084 | 6 | 8.2 | 0 / 0.00 | 0 / 0 | 0 |
| H29 + (i) | pooled | 45 | 43.7 | 0 / 0.00 | 0 / 0 | 0 |
| H29 + (i) | pooled excl. 084 | 23 | 28.1 | 0 / 0.00 | 0 / 0 | 0 |
| H29 + (ii) | pooled | 17 | 15.7 | 0 / 0.00 | 0 / 0 | 0 |
| H29 + (ii) | pooled excl. 084 | 6 | 8.2 | 0 / 0.00 | 0 / 0 | 0 |

Item 7 condition (≥ 50 % of (ii)'s cost on mixed units, pooled): SM 0.00, H29 0.00 → **not met: item 7 not run (computed, not reported)**.

## Part B, item 4: shadows near material edges (descriptive)

**i / b pairs within 8 px of a frozen material edge (all 25 images):** 206 pairs (i 155, b 51); recall weight 243.2 = **0.181** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.61 / 1.10 / 1.91 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 67, 2–4 px 48, 4–8 px 91, > 8 px 0.
- Thin band (walkthrough.thin_of): 74 pairs; band width (fit) p10 / median / p90: 3.46 / 13.82 / 134.02 px; transition width p10 / median / p90: 1.75 / 2.75 / 6.25 px.
- Geometry cover (w < 0.5 in the zone) now: 110 pairs (channels: laplacian 109, depth 28, fold 25); with the Laplacian restricted (depth and fold only): 42.
- R-COINC flags: 51; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.42; thin 0.27; not thin but geometry-covered 0.31.

**same, excluding 084:** 134 pairs (i 84, b 50); recall weight 179.1 = **0.133** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.60 / 1.29 / 2.14 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 29, 2–4 px 31, 4–8 px 74, > 8 px 0.
- Thin band (walkthrough.thin_of): 15 pairs; band width (fit) p10 / median / p90: 6.03 / 23.30 / 134.02 px; transition width p10 / median / p90: 2.00 / 3.88 / 6.75 px.
- Geometry cover (w < 0.5 in the zone) now: 50 pairs (channels: laplacian 50, depth 17, fold 12); with the Laplacian restricted (depth and fold only): 25.
- R-COINC flags: 13; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.52; thin 0.10; not thin but geometry-covered 0.38.

**same, 084 only:** 72 pairs (i 71, b 1); recall weight 64.1 = **0.048** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.61 / 0.76 / 1.41 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 38, 2–4 px 17, 4–8 px 17, > 8 px 0.
- Thin band (walkthrough.thin_of): 59 pairs; band width (fit) p10 / median / p90: 3.35 / 4.25 / 17.82 px; transition width p10 / median / p90: 1.50 / 2.00 / 3.72 px.
- Geometry cover (w < 0.5 in the zone) now: 60 pairs (channels: laplacian 59, fold 13, depth 11); with the Laplacian restricted (depth and fold only): 17.
- R-COINC flags: 38; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.15; thin 0.73; not thin but geometry-covered 0.12.

**i / b pairs lost by (ii) on step − material (all 25 images):** 20 pairs (i 17, b 3); recall weight 17.9 = **0.013** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.53 / 0.70 / 1.33 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 4, 2–4 px 10, 4–8 px 6, > 8 px 0.
- Thin band (walkthrough.thin_of): 14 pairs; band width (fit) p10 / median / p90: 3.13 / 3.59 / 18.93 px; transition width p10 / median / p90: 1.50 / 2.00 / 4.53 px.
- Geometry cover (w < 0.5 in the zone) now: 16 pairs (channels: laplacian 16, fold 6, depth 3); with the Laplacian restricted (depth and fold only): 6.
- R-COINC flags: 5; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.15; thin 0.59; not thin but geometry-covered 0.27.

**lost by (ii), excluding 084:** 6 pairs (i 3, b 3); recall weight 8.2 = **0.006** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.70 / 1.24 / 2.15 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 3, 2–4 px 2, 4–8 px 1, > 8 px 0.
- Thin band (walkthrough.thin_of): 1 pairs; band width (fit) p10 / median / p90: 8.13 / 15.75 / 80.00 px; transition width p10 / median / p90: 2.00 / 4.00 / 5.62 px.
- Geometry cover (w < 0.5 in the zone) now: 2 pairs (channels: fold 2, laplacian 2, depth 1); with the Laplacian restricted (depth and fold only): 2.
- R-COINC flags: 2; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.32; thin 0.15; not thin but geometry-covered 0.53.

**lost by (ii), 084 only:** 14 pairs (i 14, b 0); recall weight 9.7 = **0.007** of all i+b weight (1346.4).
- |s(4)| p10 / median / p90: 0.55 / 0.66 / 0.85 (all shadows: 0.59 / 1.28 / 1.94).
- Distance from the located edge to the frozen material edge: 0–2 px 1, 2–4 px 8, 4–8 px 5, > 8 px 0.
- Thin band (walkthrough.thin_of): 13 pairs; band width (fit) p10 / median / p90: 2.99 / 3.48 / 5.43 px; transition width p10 / median / p90: 1.50 / 1.88 / 2.68 px.
- Geometry cover (w < 0.5 in the zone) now: 14 pairs (channels: laplacian 14, fold 4, depth 2); with the Laplacian restricted (depth and fold only): 4.
- R-COINC flags: 3; P-PARALLEL: 0 (an m-pair class, so it never applies to i / b pairs).
- **Weight split:** major (not thin, not geometry-covered) 0.00; thin 0.95; not thin but geometry-covered 0.05.

## Part C, item 5: H29h (coarse hysteresis seeded by strong fine edges)

| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|---|
| H29h | step − material | dev | -0.0091 | -0.1194 | +0.0208 [+0.0128, +0.0299] ✓; +0.0187 to +0.0229 | +0.0507 [+0.0324, +0.0664] ✓; +0.0469 to +0.0553 | +0.0117 [+0.0008, +0.0225] ✓ | +0.0345 [+0.0218, +0.0475] ✓ |
| H29h | step − material | the 15 | -0.0017 | -0.0240 | +0.0043 [-0.0023, +0.0125]; +0.0016 to +0.0064 | +0.0103 [-0.0008, +0.0264]; +0.0051 to +0.0139 | +0.0041 [-0.0024, +0.0131] | +0.0105 [-0.0007, +0.0276] |
| H29h | step − material | pooled | -0.0049 | -0.0600 | +0.0101 [+0.0033, +0.0178] ✓; +0.0086 to +0.0124 | +0.0251 [+0.0109, +0.0406] ✓; +0.0222 to +0.0300 | +0.0065 [-0.0002, +0.0142] | +0.0191 [+0.0080, +0.0323] ✓ |
| H29h | step − material | pooled excl. 084 | -0.0024 | -0.0504 | +0.0102 [+0.0029, +0.0181] ✓; +0.0084 to +0.0125 | +0.0228 [+0.0090, +0.0389] ✓; +0.0192 to +0.0275 | +0.0084 [+0.0019, +0.0158] ✓ | +0.0190 [+0.0069, +0.0333] ✓ |
| H29h | H29 | dev | -0.0033 | -0.0214 | +0.0020 [-0.0038, +0.0103]; +0.0001 to +0.0047 | +0.0073 [-0.0006, +0.0214]; +0.0040 to +0.0106 | -0.0032 [-0.0147, +0.0070] | +0.0007 [-0.0104, +0.0142] |
| H29h | H29 | the 15 | -0.0017 | -0.0008 | -0.0015 [-0.0053, +0.0006]; -0.0018 to +0.0002 | -0.0013 [-0.0052, +0.0012]; -0.0018 to +0.0004 | -0.0020 [-0.0058, +0.0006] | -0.0017 [-0.0056, +0.0013] |
| H29h | H29 | pooled | -0.0024 | -0.0086 | -0.0003 [-0.0035, +0.0028]; -0.0010 to +0.0007 | +0.0019 [-0.0021, +0.0067]; +0.0005 to +0.0029 | -0.0028 [-0.0083, +0.0016] | -0.0011 [-0.0062, +0.0039] |
| H29h | H29 | pooled excl. 084 | -0.0010 | -0.0067 | +0.0006 [-0.0025, +0.0035]; -0.0001 to +0.0017 | +0.0023 [-0.0018, +0.0073]; +0.0009 to +0.0035 | -0.0002 [-0.0032, +0.0024] | +0.0010 [-0.0025, +0.0053] |
| H29 | step − material | dev | -0.0057 | -0.0981 | +0.0188 [+0.0099, +0.0252] ✓; +0.0165 to +0.0206 | +0.0433 [+0.0242, +0.0548] ✓; +0.0394 to +0.0472 | +0.0150 [+0.0072, +0.0193] ✓ | +0.0338 [+0.0166, +0.0428] ✓ |
| H29 | step − material | the 15 | +0.0000 | -0.0232 | +0.0058 [+0.0009, +0.0131] ✓; +0.0035 to +0.0076 | +0.0116 [+0.0019, +0.0262] ✓; +0.0069 to +0.0153 | +0.0061 [+0.0009, +0.0140] ✓ | +0.0122 [+0.0019, +0.0280] ✓ |
| H29 | step − material | pooled | -0.0025 | -0.0514 | +0.0104 [+0.0045, +0.0167] ✓; +0.0087 to +0.0124 | +0.0232 [+0.0105, +0.0363] ✓; +0.0199 to +0.0276 | +0.0092 [+0.0041, +0.0152] ✓ | +0.0202 [+0.0091, +0.0320] ✓ |
| H29 | step − material | pooled excl. 084 | -0.0013 | -0.0437 | +0.0096 [+0.0037, +0.0168] ✓; +0.0076 to +0.0116 | +0.0205 [+0.0085, +0.0350] ✓; +0.0165 to +0.0247 | +0.0086 [+0.0032, +0.0153] ✓ | +0.0180 [+0.0071, +0.0313] ✓ |

Recall change by |dpar| bin (pooled; |s|-weighted share of i+b pairs; gain = relaxed under the arm and not the reference, cost = the reverse):

| arm | vs | \|dpar\| 0–1 gain / cost | \|dpar\| 1–2 gain / cost | \|dpar\| 2–3 gain / cost | \|dpar\| 3–4 gain / cost | \|dpar\| 4–∞ gain / cost | i+b gain / cost |
|---|---|---|---|---|---|---|---|
| H29h | step − material | 0.000 / 0.010 | 0.000 / 0.000 | 0.000 / 0.008 | 0.000 / 0.005 | 0.000 / 0.000 | 0.000 / 0.005 |
| H29h | H29 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.003 | 0.000 / 0.003 | 0.000 / 0.000 | 0.000 / 0.002 |
| H29 | step − material | 0.000 / 0.010 | 0.000 / 0.000 | 0.000 / 0.005 | 0.000 / 0.001 | 0.000 / 0.000 | 0.000 / 0.002 |

Weight-rule harm by primary class (pooled; |s|-weighted, reference → arm):

| arm | vs | P-COLOURBLIND | P-DARK | P-FAR | P-GATING | P-OFFSET | P-PARALLEL | P-PATCH | P-REMOTE | P-SAT | P-SCALE? | P-SEAM | unclassified / needs review | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H29h | step − material | 65.2 → 65.2 | 8.6 → 8.6 | 14.3 → 13.3 | 25.3 → 16.1 | 17.7 → 15.5 | 2.3 → 2.3 | 6.0 → 5.7 | 0 | 6.1 → 2.5 | 4.2 → 4.2 | 66.1 → 63.7 | 11.7 → 10.8 | 227.6 → 208.0 |
| H29h | H29 | 65.2 → 65.2 | 8.6 → 8.6 | 13.3 → 13.3 | 16.5 → 16.1 | 15.5 → 15.5 | 2.3 → 2.3 | 5.7 → 5.7 | 0 | 6.1 → 2.5 | 4.2 → 4.2 | 63.7 → 63.7 | 10.8 → 10.8 | 212.0 → 208.0 |
| H29 | step − material | 65.2 → 65.2 | 8.6 → 8.6 | 14.3 → 13.3 | 25.3 → 16.5 | 17.7 → 15.5 | 2.3 → 2.3 | 6.0 → 5.7 | 0 | 6.1 → 6.1 | 4.2 → 4.2 | 66.1 → 63.7 | 11.7 → 10.8 | 227.6 → 212.0 |

Recall change by |dpar| bin (pooled excl. 084; |s|-weighted share of i+b pairs; gain = relaxed under the arm and not the reference, cost = the reverse):

| arm | vs | \|dpar\| 0–1 gain / cost | \|dpar\| 1–2 gain / cost | \|dpar\| 2–3 gain / cost | \|dpar\| 3–4 gain / cost | \|dpar\| 4–∞ gain / cost | i+b gain / cost |
|---|---|---|---|---|---|---|---|
| H29h | step − material | 0.000 / 0.010 | 0.000 / 0.000 | 0.000 / 0.006 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.002 |
| H29h | H29 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.003 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.001 |
| H29 | step − material | 0.000 / 0.010 | 0.000 / 0.000 | 0.000 / 0.003 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.001 |

Weight-rule harm by primary class (pooled excl. 084; |s|-weighted, reference → arm):

| arm | vs | P-COLOURBLIND | P-DARK | P-FAR | P-GATING | P-OFFSET | P-PARALLEL | P-PATCH | P-REMOTE | P-SAT | P-SCALE? | P-SEAM | unclassified / needs review | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H29h | step − material | 65.2 → 65.2 | 7.6 → 7.6 | 14.3 → 13.3 | 25.3 → 16.1 | 17.7 → 15.5 | 2.3 → 2.3 | 5.7 → 5.4 | 0 | 6.1 → 2.5 | 3.2 → 3.2 | 66.1 → 63.7 | 11.7 → 10.8 | 225.2 → 205.6 |
| H29h | H29 | 65.2 → 65.2 | 7.6 → 7.6 | 13.3 → 13.3 | 16.5 → 16.1 | 15.5 → 15.5 | 2.3 → 2.3 | 5.4 → 5.4 | 0 | 6.1 → 2.5 | 3.2 → 3.2 | 63.7 → 63.7 | 10.8 → 10.8 | 209.6 → 205.6 |
| H29 | step − material | 65.2 → 65.2 | 7.6 → 7.6 | 14.3 → 13.3 | 25.3 → 16.5 | 17.7 → 15.5 | 2.3 → 2.3 | 5.7 → 5.4 | 0 | 6.1 → 6.1 | 3.2 → 3.2 | 66.1 → 63.7 | 11.7 → 10.8 | 225.2 → 209.6 |

Arm-B cases (220, anchors excluded) no longer relaxed: H29h vs step − material 39 (harmful 14); vs H29 4 (harmful 2); H29 vs step − material 35. By stage (trace): hysteresis (coarse) 4.
Step-mask pixels: H29 453927, H29h 442864.

## Part C, item 6: continuation override in the subtraction

| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO | continuous D(0.25) | continuous D(0.5) |
|---|---|---|---|---|---|---|---|---|
| SM + override | step − material | dev | +0.0100 | +0.0064 | +0.0084 [-0.0061, +0.0262]; -0.0020 to +0.0112 | +0.0068 [-0.0124, +0.0254]; -0.0040 to +0.0104 | +0.0077 [-0.0058, +0.0240] | +0.0061 [-0.0118, +0.0233] |
| SM + override | step − material | the 15 | +0.0000 | +0.0018 | -0.0005 [-0.0019, +0.0000]; -0.0006 to +0.0000 | -0.0009 [-0.0037, +0.0000]; -0.0012 to +0.0000 | -0.0004 [-0.0018, +0.0000] | -0.0009 [-0.0035, +0.0000] |
| SM + override | step − material | pooled | +0.0044 | +0.0036 | +0.0035 [-0.0024, +0.0122]; -0.0010 to +0.0042 | +0.0026 [-0.0048, +0.0118]; -0.0019 to +0.0039 | +0.0032 [-0.0023, +0.0111] | +0.0023 [-0.0046, +0.0107] |
| SM + override | step − material | pooled excl. 084 | +0.0000 | +0.0039 | -0.0010 [-0.0031, +0.0000]; -0.0012 to -0.0003 | -0.0019 [-0.0063, +0.0000]; -0.0023 to -0.0006 | -0.0009 [-0.0030, +0.0000] | -0.0018 [-0.0060, +0.0000] |
| H29 + override | step − material | dev | +0.0064 | -0.0850 | +0.0277 [+0.0088, +0.0435] ✓; +0.0187 to +0.0319 | +0.0490 [+0.0181, +0.0701] ✓; +0.0383 to +0.0554 | +0.0241 [+0.0057, +0.0402] ✓ | +0.0408 [+0.0104, +0.0628] ✓ |
| H29 + override | step − material | the 15 | +0.0000 | -0.0214 | +0.0053 [+0.0002, +0.0128] ✓; +0.0030 to +0.0070 | +0.0107 [+0.0005, +0.0256] ✓; +0.0060 to +0.0141 | +0.0057 [+0.0003, +0.0138] ✓ | +0.0114 [+0.0005, +0.0276] ✓ |
| H29 + override | step − material | pooled | +0.0028 | -0.0454 | +0.0142 [+0.0045, +0.0250] ✓; +0.0096 to +0.0164 | +0.0255 [+0.0094, +0.0426] ✓; +0.0196 to +0.0298 | +0.0131 [+0.0040, +0.0238] ✓ | +0.0229 [+0.0078, +0.0395] ✓ |
| H29 + override | step − material | pooled excl. 084 | -0.0003 | -0.0398 | +0.0096 [+0.0030, +0.0169] ✓; +0.0076 to +0.0116 | +0.0196 [+0.0064, +0.0341] ✓; +0.0154 to +0.0235 | +0.0086 [+0.0024, +0.0154] ✓ | +0.0170 [+0.0049, +0.0304] ✓ |
| H29 + override | H29 | dev | +0.0122 | +0.0131 | +0.0089 [-0.0044, +0.0237]; +0.0006 to +0.0121 | +0.0056 [-0.0103, +0.0190]; -0.0014 to +0.0092 | +0.0091 [-0.0045, +0.0241] | +0.0069 [-0.0101, +0.0220] |
| H29 + override | H29 | the 15 | +0.0000 | +0.0018 | -0.0005 [-0.0019, +0.0000]; -0.0006 to +0.0000 | -0.0009 [-0.0037, +0.0000]; -0.0012 to +0.0000 | -0.0004 [-0.0018, +0.0000] | -0.0009 [-0.0035, +0.0000] |
| H29 + override | H29 | pooled | +0.0053 | +0.0061 | +0.0038 [-0.0020, +0.0115]; +0.0001 to +0.0045 | +0.0023 [-0.0045, +0.0091]; -0.0009 to +0.0036 | +0.0038 [-0.0019, +0.0116] | +0.0027 [-0.0042, +0.0106] |
| H29 + override | H29 | pooled excl. 084 | +0.0010 | +0.0039 | +0.0001 [-0.0025, +0.0025]; -0.0010 to +0.0007 | -0.0009 [-0.0055, +0.0023]; -0.0020 to +0.0004 | -0.0000 [-0.0025, +0.0023] | -0.0010 [-0.0053, +0.0021] |

Recall change by |dpar| bin (pooled; |s|-weighted share of i+b pairs; gain = relaxed under the arm and not the reference, cost = the reverse):

| arm | vs | \|dpar\| 0–1 gain / cost | \|dpar\| 1–2 gain / cost | \|dpar\| 2–3 gain / cost | \|dpar\| 3–4 gain / cost | \|dpar\| 4–∞ gain / cost | i+b gain / cost |
|---|---|---|---|---|---|---|---|
| SM + override | step − material | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.010 / 0.000 | 0.000 / 0.000 | 0.004 / 0.000 |
| H29 + override | H29 | 0.000 / 0.000 | 0.000 / 0.000 | 0.003 / 0.000 | 0.010 / 0.000 | 0.000 / 0.000 | 0.005 / 0.000 |

Weight-rule harm by primary class (pooled; |s|-weighted, reference → arm):

| arm | vs | P-COLOURBLIND | P-DARK | P-FAR | P-GATING | P-OFFSET | P-PARALLEL | P-PATCH | P-REMOTE | P-SAT | P-SCALE? | P-SEAM | unclassified / needs review | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SM + override | step − material | 65.2 → 65.2 | 8.6 → 8.6 | 14.3 → 14.3 | 25.3 → 25.3 | 17.7 → 17.7 | 2.3 → 2.3 | 6.0 → 6.0 | 0 | 6.1 → 6.1 | 4.2 → 4.2 | 66.1 → 66.1 | 11.7 → 11.7 | 227.6 → 227.6 |
| H29 + override | H29 | 65.2 → 65.2 | 8.6 → 8.6 | 13.3 → 13.3 | 16.5 → 16.5 | 15.5 → 15.5 | 2.3 → 2.3 | 5.7 → 5.7 | 0 | 6.1 → 6.1 | 4.2 → 4.2 | 63.7 → 63.7 | 10.8 → 10.8 | 212.0 → 212.0 |

Recall change by |dpar| bin (pooled excl. 084; |s|-weighted share of i+b pairs; gain = relaxed under the arm and not the reference, cost = the reverse):

| arm | vs | \|dpar\| 0–1 gain / cost | \|dpar\| 1–2 gain / cost | \|dpar\| 2–3 gain / cost | \|dpar\| 3–4 gain / cost | \|dpar\| 4–∞ gain / cost | i+b gain / cost |
|---|---|---|---|---|---|---|---|
| SM + override | step − material | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| H29 + override | H29 | 0.000 / 0.000 | 0.000 / 0.000 | 0.003 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.001 / 0.000 |

Weight-rule harm by primary class (pooled excl. 084; |s|-weighted, reference → arm):

| arm | vs | P-COLOURBLIND | P-DARK | P-FAR | P-GATING | P-OFFSET | P-PARALLEL | P-PATCH | P-REMOTE | P-SAT | P-SCALE? | P-SEAM | unclassified / needs review | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SM + override | step − material | 65.2 → 65.2 | 7.6 → 7.6 | 14.3 → 14.3 | 25.3 → 25.3 | 17.7 → 17.7 | 2.3 → 2.3 | 5.7 → 5.7 | 0 | 6.1 → 6.1 | 3.2 → 3.2 | 66.1 → 66.1 | 11.7 → 11.7 | 225.2 → 225.2 |
| H29 + override | H29 | 65.2 → 65.2 | 7.6 → 7.6 | 13.3 → 13.3 | 16.5 → 16.5 | 15.5 → 15.5 | 2.3 → 2.3 | 5.4 → 5.4 | 0 | 6.1 → 6.1 | 3.2 → 3.2 | 63.7 → 63.7 | 10.8 → 10.8 | 209.6 → 209.6 |

**SM + override:** contours with extended continuation 219, restored pixels 3105. i+b recall gained 8 pairs (|s|-weighted 0.004 of i+b weight); b alone 0 of 125 b pairs (0.000 of b weight); R-COINC misses recovered 8 of 42 still missed under step − material.

**H29 + override:** contours with extended continuation 240, restored pixels 3205. i+b recall gained 9 pairs (|s|-weighted 0.005 of i+b weight); b alone 0 of 125 b pairs (0.000 of b weight); R-COINC misses recovered 8 of 42 still missed under H29.


## Part B / C, item 8: along-boundary decomposition (diagnostic)

s_cal per image from study1c (pooled fallback 2.533); windows of 12 px, stride 3; marked if dpar ≥ dpar_ref + 0.5 s_cal and |dperp − dperp_ref| ≤ 0.2 dperp_ref.

| base material | scope | contours with a step | windows | marked windows | b pairs on marked stretches | m pairs on marked stretches | confused m on marked | b pairs with an unshadowed window ≤ 50 px |
|---|---|---|---|---|---|---|---|---|
| step − material | dev | 2387 | 19859 | 419 | 1 of 28 (0.04) | 9 of 417 (0.02) | 7 of 189 | 13 of 13 (no contour at the pair: 15) |
| step − material | the 15 | 2861 | 28797 | 856 | 0 of 97 (0.00) | 5 of 501 (0.01) | 2 of 276 | 14 of 19 (no contour at the pair: 78) |
| step − material | pooled | 5248 | 48656 | 1275 | 1 of 125 (0.01) | 14 of 918 (0.02) | 9 of 465 | 27 of 32 (no contour at the pair: 93) |
| H29 | dev | 3239 | 27421 | 562 | 1 of 28 (0.04) | 9 of 417 (0.02) | 6 of 189 | 11 of 13 (no contour at the pair: 15) |
| H29 | the 15 | 3424 | 35632 | 989 | 0 of 97 (0.00) | 7 of 501 (0.01) | 4 of 276 | 15 of 20 (no contour at the pair: 77) |
| H29 | pooled | 6663 | 63053 | 1551 | 1 of 125 (0.01) | 16 of 918 (0.02) | 10 of 465 | 26 of 33 (no contour at the pair: 92) |

Item 9 condition (≥ 30 % of b pairs and ≤ 5 % of m pairs on marked stretches, pooled): step − material: b 0.01, m 0.02; H29: b 0.01, m 0.02 → **not met: item 9 not run (computed, not reported)**.


## Reading (2026-11-13; 25 development images; descriptive; variants declared, not tuned)

### Part B

- **Item 3: mixed contours. None of (i)'s or (ii)'s recall cost is on mixed units (0.00 for both, with and without
  084).**
  - Every lost i / b pair was attributed to a dropped unit.
  - Each dropped unit carries pairs of one type only. Of 233 (i) units, 180 carry only m pairs, 47 only i and 6 only b.
  - **[caveat]** "Mixed" is detected only where both a shadow pair and an m / b pair were annotated on the same unit.
    Annotated pairs are sparse along contours, so mixing on unannotated stretches is not ruled out.
  - The item 7 condition (≥ 50 %) is not met, so item 7 is not run.
- **Item 4: shadows near material edges.**
  - i / b pairs whose located edge is within 8 px of a frozen material edge: 206 pairs, **0.181 of all i+b recall
    weight**. Excluding 084: 134 pairs, 0.133.
  - Their |s(4)| is slightly lower than all shadows: median 1.10 vs 1.28. Excluding 084 it is the same (1.29).
  - Distance to the material edge: 0–2 px 67, 2–4 px 48, 4–8 px 91.
  - **Weight split:** major (not thin, not geometry-covered) **0.42**; thin 0.27; not thin but geometry-covered 0.31.
    So about 7.6 % of all i+b weight is major and near a material edge.
  - Excluding 084: major 0.52, thin 0.10, covered 0.38.
  - On 084 the near-material shadows are mostly thin glossy bands: 0.73 thin, 0.15 major.
  - Geometry cover is almost all Laplacian: 109 of 110. With the Laplacian restricted, only 42 stay covered.
  - R-COINC flags: 51 (38 on 084). P-PARALLEL never applies to i / b pairs.
  - **Pairs lost by (ii):** 20 pairs, 0.013 of i+b weight. 59 % of that weight is thin and 27 % is covered (Laplacian),
    leaving 15 % major.
    - 14 of the 20 are on 084, of which 95 % thin.
    - Excluding 084: 6 pairs, 0.006 of weight.
  - **So (ii)'s recall cost is mostly thin or already-covered glossy shadows on 084.** The major near-material weight
    that a material-side rule would put at risk is about 7–8 % of all i+b weight.

### Part C

- **Item 5: H29h is no better than H29.**
  - vs H29, pooled: D(0.25) −0.000 [−0.004, +0.003], D(0.5) +0.002 [−0.002, +0.007]; continuous −0.003.
  - vs step − material: +0.010 [+0.003, +0.018], the same as H29's +0.010.
  - It recovers 4 more arm-B cases than H29 (all at the coarse-hysteresis stage; 2 harmful). It removes 4.0 of 212
    harm (P-SAT 6.1 → 2.5) and costs 0.002 of i+b weight.
  - The likely reason: H29 already skips the coarse check wherever fine strength ≥ 8, so seeding coarse components
    from the same pixels adds support only on their weaker continuations.
- **Item 6: continuation override, not shown.**
  - SM + override vs SM, pooled: D(0.25) +0.004 [−0.002, +0.012].
  - It recovers 8 i+b pairs (0.004 of weight), all R-COINC misses (8 of 42), and no b pairs.
  - It adds 0.004 of long-contour confusion, but no weight-rule harm in any class.
  - H29 + override vs H29: +0.004 [−0.002, +0.012]. The gains are all on dev; on the 15 the change is −0.000.
- **Item 7:** not run (condition not met).
- **Item 8: along-boundary decomposition.**
  - Marked stretches hold 1 of 125 b pairs (0.01) and 14 of 918 m pairs (0.02), including 9 of the 465 confused m
    pairs. H29's material gives 0.01 / 0.02.
  - **For 93 of the 125 b pairs no frozen material contour lies within 3 px of the located edge.** For most b pairs the
    material detector does not mark the boundary at all, so there is nothing to decompose.
  - Where a contour exists at the pair, 27 of 32 b pairs have an unshadowed window within 50 px.
  - The item 9 condition (b ≥ 30 % and m ≤ 5 %) is not met, so item 9 is not run.
