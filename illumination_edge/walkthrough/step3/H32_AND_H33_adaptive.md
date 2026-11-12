# Step 3 (1)+(2), second pass: H32 stricter rule and H33 adaptive plateau (dev v2; descriptive)

Held-out protected. Same evaluation as `H33_H32.md`; the frozen row reproduces the walkthrough descriptors. |s(4)|-weighted.

Pixels removed by the H32 rules (OR / AND) per image: 070 1054/27 of 5402, 075 9516/680 of 23171, 076 7948/384 of 19694, 079 5580/205 of 22965, 080 13429/1205 of 31271, 082 7294/252 of 19924, 083 2912/172 of 12707, 084 4092/261 of 11958, 088 2239/54 of 10104, 090 7691/556 of 20094.
Adaptive plateau (half the 10-90% transition width, 1-3 px), median per image: 070 2.5, 075 1.75, 076 1.75, 079 1.75, 080 1.5, 082 2.0, 083 2.0, 084 2.25, 088 2.0, 090 1.5 px.

## dev (10)

| variant | non-thin i+b recall (centre) | thin-pair recall (centre; loss intended) | i+b weight-relaxed: non-thin / thin | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted: zone / strict / weight |
|---|---|---|---|---|---|---|
| frozen (2/1) | 0.935 | 0.599 | 0.940 / 0.715 | 0.538 | 0.150 / 0.173 / 0.269 | 0.223 / 0.230 / 0.389 |
| H33 1/1 | 0.935 | 0.599 | 0.935 / 0.674 | 0.538 | 0.150 / 0.173 / 0.225 | 0.223 / 0.230 / 0.323 |
| H33 adaptive plateau, sigma 1 | 0.935 | 0.599 | 0.947 / 0.702 | 0.538 | 0.150 / 0.173 / 0.286 | 0.223 / 0.230 / 0.396 |
| H32 OR, 2/1 | 0.890 | 0.164 | 0.904 / 0.225 | 0.422 | 0.114 / 0.128 / 0.212 | 0.165 / 0.173 / 0.307 |
| H32 AND, 2/1 | 0.935 | 0.585 | 0.940 / 0.715 | 0.535 | 0.150 / 0.173 / 0.269 | 0.223 / 0.230 / 0.389 |
| H32 AND, 1/1 | 0.935 | 0.585 | 0.935 / 0.662 | 0.535 | 0.150 / 0.173 / 0.225 | 0.223 / 0.230 / 0.323 |

Harmful confusions by class:

| class | confusions | frozen (2/1): zone / weight harmful | H33 1/1: zone / weight harmful | H33 adaptive plateau, sigma 1: zone / weight harmful | H32 OR, 2/1: zone / weight harmful | H32 AND, 2/1: zone / weight harmful | H32 AND, 1/1: zone / weight harmful |
|---|---|---|---|---|---|---|---|
| P-SAT | 3 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 2 | 1 / 3 | 1 / 3 |
| P-PATCH | 32 | 0 / 6 | 0 / 4 | 0 / 7 | 0 / 5 | 0 / 6 | 0 / 4 |
| P-REMOTE | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| P-FAR | 20 | 1 / 3 | 1 / 3 | 1 / 4 | 1 / 3 | 1 / 3 | 1 / 3 |
| P-SEAM | 41 | 16 / 23 | 16 / 19 | 16 / 22 | 11 / 16 | 16 / 23 | 16 / 19 |
| P-COLOURBLIND | 26 | 16 / 19 | 16 / 19 | 16 / 19 | 13 / 17 | 16 / 19 | 16 / 19 |
| P-DARK | 11 | 3 / 4 | 3 / 4 | 3 / 4 | 3 / 3 | 3 / 4 | 3 / 4 |
| P-GATING | 22 | 7 / 8 | 7 / 8 | 7 / 10 | 5 / 7 | 7 / 8 | 7 / 8 |
| P-SCALE? | 3 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 |
| P-OFFSET | 16 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| P-PARALLEL | 6 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 1 |
| unclassified / needs review | 7 | 1 / 4 | 1 / 2 | 1 / 4 | 1 / 4 | 1 / 4 | 1 / 2 |

## dev without 084

| variant | non-thin i+b recall (centre) | thin-pair recall (centre; loss intended) | i+b weight-relaxed: non-thin / thin | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted: zone / strict / weight |
|---|---|---|---|---|---|---|
| frozen (2/1) | 0.955 | 0.787 | 0.961 / 0.910 | 0.536 | 0.179 / 0.208 / 0.324 | 0.239 / 0.246 / 0.427 |
| H33 1/1 | 0.955 | 0.787 | 0.956 / 0.865 | 0.536 | 0.179 / 0.208 / 0.272 | 0.239 / 0.246 / 0.355 |
| H33 adaptive plateau, sigma 1 | 0.955 | 0.787 | 0.968 / 0.899 | 0.536 | 0.179 / 0.208 / 0.342 | 0.239 / 0.246 / 0.434 |
| H32 OR, 2/1 | 0.922 | 0.236 | 0.937 / 0.291 | 0.435 | 0.133 / 0.151 / 0.253 | 0.179 / 0.186 / 0.339 |
| H32 AND, 2/1 | 0.955 | 0.751 | 0.961 / 0.910 | 0.536 | 0.179 / 0.208 / 0.324 | 0.239 / 0.246 / 0.427 |
| H32 AND, 1/1 | 0.955 | 0.751 | 0.956 / 0.834 | 0.536 | 0.179 / 0.208 / 0.272 | 0.239 / 0.246 / 0.355 |

Harmful confusions by class:

| class | confusions | frozen (2/1): zone / weight harmful | H33 1/1: zone / weight harmful | H33 adaptive plateau, sigma 1: zone / weight harmful | H32 OR, 2/1: zone / weight harmful | H32 AND, 2/1: zone / weight harmful | H32 AND, 1/1: zone / weight harmful |
|---|---|---|---|---|---|---|---|
| P-SAT | 3 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 2 | 1 / 3 | 1 / 3 |
| P-PATCH | 16 | 0 / 5 | 0 / 4 | 0 / 6 | 0 / 5 | 0 / 5 | 0 / 4 |
| P-REMOTE | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| P-FAR | 14 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 |
| P-SEAM | 34 | 16 / 23 | 16 / 19 | 16 / 22 | 11 / 16 | 16 / 23 | 16 / 19 |
| P-COLOURBLIND | 26 | 16 / 19 | 16 / 19 | 16 / 19 | 13 / 17 | 16 / 19 | 16 / 19 |
| P-DARK | 10 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 2 | 2 / 3 | 2 / 3 |
| P-GATING | 16 | 7 / 8 | 7 / 8 | 7 / 10 | 5 / 7 | 7 / 8 | 7 / 8 |
| P-SCALE? | 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| P-OFFSET | 7 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| P-PARALLEL | 4 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 1 |
| unclassified / needs review | 7 | 1 / 4 | 1 / 2 | 1 / 4 | 1 / 4 | 1 / 4 | 1 / 2 |

