# Study 3, item 4: chroma-gap evidence at the step, aggregated over each step − material contour (descriptive, no rule)

Per step − material pixel: both sides sampled along the L₂ luminance normal at 3–6 px (the ±2 px transition excluded), log-RGB means, Δ = side⁺ − side⁻, pixel ISD u: chroma gap = max(|Δ⊥| − 0.06 |Δ∥|, 0), in floor units D = gap / 0.03 (the pair chroma gap's formula). Contour evidence = the median over the contour's pixels (8-connected). Each pair takes the contour of the step − material pixel nearest its located edge (≤ 3 px: "at edge"); otherwise the step − material pixel on the A–B segment (1.5 px band) nearest the edge along it ("on segment", e.g. P-PATCH / P-OFFSET confusions away from the boundary); pairs with neither are counted as missing. Thresholds shown: the detector's own lo = 2 and hi = 4. **Anchors excluded**; arm A includes the weak-evidence pairs (2 ≤ pair D < 4; WEAK, owner 2026-11-13).

## dev (discovery)

| group | with a contour | missing | contour D: p10 / p25 / median / p75 / p90 | share ≥ 2 (n) | share ≥ 4 (n) |
|---|---|---|---|---|---|
| arm B (a) all arm B cases | 127 | 0 | 1.5 / 3.5 / 7.6 / 16.8 / 26.1 | 0.858 (109) | 0.717 (91) |
| arm B (b) without the nearest-step-pixel (on-segment) linkages | 77 | 0 | 2.4 / 5.9 / 9.1 / 17.9 / 26.7 | 0.922 (71) | 0.792 (61) |
| arm B (c) without P-PATCH and P-REMOTE (primary class) | 96 | 0 | 1.7 / 4.1 / 7.9 / 16.8 / 26.1 | 0.885 (85) | 0.750 (72) |
| arm A (colour-blind), all incl. WEAK | 48 | 0 | 0.0 / 0.4 / 1.6 / 2.6 / 3.7 | 0.417 (20) | 0.083 (4) |
| arm A, WEAK only (2 ≤ pair D < 4) | 18 | 0 | 1.3 / 1.6 / 2.2 / 2.8 / 4.5 | 0.667 (12) | 0.111 (2) |
| i pairs, |dpar| 0–1 (excl. 084) | 3 | 1 | 1.4 / 3.4 / 6.6 / 8.6 / 9.7 | 0.667 (2) | 0.667 (2) |
| i pairs, |dpar| 1–2 (excl. 084) | 43 | 3 | 0.0 / 0.0 / 0.0 / 0.9 / 3.4 | 0.186 (8) | 0.093 (4) |
| i pairs, |dpar| 2–3 (excl. 084) | 130 | 6 | 0.0 / 0.0 / 0.0 / 0.0 / 0.9 | 0.062 (8) | 0.023 (3) |
| i pairs, |dpar| 3–4 (excl. 084) | 129 | 1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 0.023 (3) | 0.016 (2) |
| i pairs, |dpar| 4–∞ (excl. 084) | 13 | 0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 0.000 (0) | 0.000 (0) |
| i pairs, all (excl. 084) | 318 | 11 | 0.0 / 0.0 / 0.0 / 0.0 / 0.8 | 0.066 (21) | 0.035 (11) |
| b pairs, |dpar| 0–1 (excl. 084) | 2 | 1 | 1.4 / 1.6 / 2.0 / 2.3 / 2.5 | 0.500 (1) | 0.000 (0) |
| b pairs, |dpar| 1–2 (excl. 084) | 2 | 3 | 0.1 / 0.2 / 0.4 / 0.6 / 0.7 | 0.000 (0) | 0.000 (0) |
| b pairs, |dpar| 2–3 (excl. 084) | 6 | 2 | 0.0 / 0.0 / 0.2 / 0.5 / 2.3 | 0.167 (1) | 0.000 (0) |
| b pairs, |dpar| 3–4 (excl. 084) | 2 | 0 | 1.9 / 4.4 / 8.4 / 12.5 / 14.9 | 0.500 (1) | 0.500 (1) |
| b pairs, |dpar| 4–∞ (excl. 084) | 3 | 2 | 0.3 / 0.8 / 1.6 / 1.9 / 2.0 | 0.333 (1) | 0.000 (0) |
| b pairs, all (excl. 084) | 15 | 9 | 0.0 / 0.0 / 0.6 / 1.9 / 3.5 | 0.267 (4) | 0.067 (1) |
| glossy 084: i pairs | 54 | 43 | 0.0 / 0.0 / 0.0 / 23.4 / 31.3 | 0.370 (20) | 0.352 (19) |
| glossy 084: b pairs | 3 | 1 | 0.0 / 0.0 / 0.1 / 0.6 / 0.9 | 0.000 (0) | 0.000 (0) |
| glossy 084: arm B cases | 47 | 0 | 2.0 / 5.4 / 16.8 / 22.5 / 26.2 | 0.894 (42) | 0.809 (38) |

Separation (contour evidence ≥ threshold): arm-B misses separated / real shadows (i + b with a linked contour) flagged:

- (a) all arm B cases, ≥ 2: arm B 109 of 127 (harmful 37 of 41); real shadows flagged 45 of 390 (|s|-weighted 0.073)
- (a) all arm B cases, ≥ 4: arm B 91 of 127 (harmful 26 of 41); real shadows flagged 31 of 390 (|s|-weighted 0.051)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 2: arm B 71 of 77 (harmful 31 of 34); real shadows flagged 45 of 390 (|s|-weighted 0.073)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 4: arm B 61 of 77 (harmful 23 of 34); real shadows flagged 31 of 390 (|s|-weighted 0.051)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 2: arm B 85 of 96 (harmful 33 of 36); real shadows flagged 45 of 390 (|s|-weighted 0.073)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 4: arm B 72 of 96 (harmful 25 of 36); real shadows flagged 31 of 390 (|s|-weighted 0.051)

## the 15 (confirmation)

| group | with a contour | missing | contour D: p10 / p25 / median / p75 / p90 | share ≥ 2 (n) | share ≥ 4 (n) |
|---|---|---|---|---|---|
| arm B (a) all arm B cases | 93 | 0 | 0.5 / 1.9 / 4.5 / 10.8 / 17.0 | 0.720 (67) | 0.516 (48) |
| arm B (b) without the nearest-step-pixel (on-segment) linkages | 55 | 0 | 1.7 / 3.1 / 6.7 / 12.0 / 17.8 | 0.855 (47) | 0.691 (38) |
| arm B (c) without P-PATCH and P-REMOTE (primary class) | 77 | 0 | 1.4 / 2.2 / 5.0 / 10.9 / 17.6 | 0.766 (59) | 0.545 (42) |
| arm A (colour-blind), all incl. WEAK | 183 | 0 | 0.0 / 0.0 / 0.0 / 0.9 / 2.7 | 0.142 (26) | 0.044 (8) |
| arm A, WEAK only (2 ≤ pair D < 4) | 26 | 0 | 0.1 / 1.2 / 2.0 / 3.6 / 4.3 | 0.500 (13) | 0.154 (4) |
| i pairs, |dpar| 0–1 (excl. 084) | 14 | 8 | 0.0 / 0.7 / 1.3 / 1.7 / 2.1 | 0.214 (3) | 0.000 (0) |
| i pairs, |dpar| 1–2 (excl. 084) | 91 | 2 | 0.0 / 0.0 / 1.1 / 1.7 / 2.0 | 0.121 (11) | 0.000 (0) |
| i pairs, |dpar| 2–3 (excl. 084) | 171 | 7 | 0.0 / 0.0 / 0.0 / 0.0 / 1.5 | 0.058 (10) | 0.029 (5) |
| i pairs, |dpar| 3–4 (excl. 084) | 158 | 5 | 0.0 / 0.0 / 0.0 / 0.0 / 0.3 | 0.044 (7) | 0.025 (4) |
| i pairs, |dpar| 4–∞ (excl. 084) | 43 | 1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.2 | 0.023 (1) | 0.023 (1) |
| i pairs, all (excl. 084) | 477 | 23 | 0.0 / 0.0 / 0.0 / 0.3 / 1.8 | 0.067 (32) | 0.021 (10) |
| b pairs, |dpar| 0–1 (excl. 084) | 20 | 7 | 0.0 / 0.0 / 0.5 / 2.4 / 3.2 | 0.300 (6) | 0.050 (1) |
| b pairs, |dpar| 1–2 (excl. 084) | 10 | 1 | 0.0 / 0.0 / 0.0 / 0.0 / 2.4 | 0.100 (1) | 0.100 (1) |
| b pairs, |dpar| 2–3 (excl. 084) | 26 | 0 | 0.0 / 0.0 / 0.0 / 0.0 / 1.4 | 0.077 (2) | 0.038 (1) |
| b pairs, |dpar| 3–4 (excl. 084) | 20 | 2 | 0.0 / 0.0 / 0.0 / 1.5 / 4.0 | 0.200 (4) | 0.100 (2) |
| b pairs, |dpar| 4–∞ (excl. 084) | 11 | 0 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 0.000 (0) | 0.000 (0) |
| b pairs, all (excl. 084) | 87 | 10 | 0.0 / 0.0 / 0.0 / 0.5 / 2.9 | 0.149 (13) | 0.057 (5) |

Separation (contour evidence ≥ threshold): arm-B misses separated / real shadows (i + b with a linked contour) flagged:

- (a) all arm B cases, ≥ 2: arm B 67 of 93 (harmful 32 of 44); real shadows flagged 45 of 564 (|s|-weighted 0.065)
- (a) all arm B cases, ≥ 4: arm B 48 of 93 (harmful 23 of 44); real shadows flagged 15 of 564 (|s|-weighted 0.025)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 2: arm B 47 of 55 (harmful 26 of 32); real shadows flagged 45 of 564 (|s|-weighted 0.065)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 4: arm B 38 of 55 (harmful 23 of 32); real shadows flagged 15 of 564 (|s|-weighted 0.025)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 2: arm B 59 of 77 (harmful 30 of 40); real shadows flagged 45 of 564 (|s|-weighted 0.065)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 4: arm B 42 of 77 (harmful 22 of 40); real shadows flagged 15 of 564 (|s|-weighted 0.025)

## pooled

| group | with a contour | missing | contour D: p10 / p25 / median / p75 / p90 | share ≥ 2 (n) | share ≥ 4 (n) |
|---|---|---|---|---|---|
| arm B (a) all arm B cases | 220 | 0 | 1.2 / 2.6 / 6.2 / 12.8 / 21.6 | 0.800 (176) | 0.632 (139) |
| arm B (b) without the nearest-step-pixel (on-segment) linkages | 132 | 0 | 2.0 / 4.1 / 8.1 / 16.5 / 23.1 | 0.894 (118) | 0.750 (99) |
| arm B (c) without P-PATCH and P-REMOTE (primary class) | 173 | 0 | 1.4 / 2.9 / 6.9 / 13.1 / 24.5 | 0.832 (144) | 0.659 (114) |
| arm A (colour-blind), all incl. WEAK | 231 | 0 | 0.0 / 0.0 / 0.0 / 1.6 / 3.2 | 0.199 (46) | 0.052 (12) |
| arm A, WEAK only (2 ≤ pair D < 4) | 44 | 0 | 0.5 / 1.3 / 2.2 / 3.6 / 4.3 | 0.568 (25) | 0.136 (6) |
| i pairs, |dpar| 0–1 (excl. 084) | 17 | 9 | 0.1 / 0.6 / 1.4 / 2.0 / 4.0 | 0.294 (5) | 0.118 (2) |
| i pairs, |dpar| 1–2 (excl. 084) | 134 | 5 | 0.0 / 0.0 / 0.4 / 1.7 / 2.3 | 0.142 (19) | 0.030 (4) |
| i pairs, |dpar| 2–3 (excl. 084) | 301 | 13 | 0.0 / 0.0 / 0.0 / 0.0 / 1.4 | 0.060 (18) | 0.027 (8) |
| i pairs, |dpar| 3–4 (excl. 084) | 287 | 6 | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | 0.035 (10) | 0.021 (6) |
| i pairs, |dpar| 4–∞ (excl. 084) | 56 | 1 | 0.0 / 0.0 / 0.0 / 0.0 / 0.1 | 0.018 (1) | 0.018 (1) |
| i pairs, all (excl. 084) | 795 | 34 | 0.0 / 0.0 / 0.0 / 0.0 / 1.6 | 0.067 (53) | 0.026 (21) |
| b pairs, |dpar| 0–1 (excl. 084) | 22 | 8 | 0.0 / 0.0 / 0.5 / 2.4 / 3.1 | 0.318 (7) | 0.045 (1) |
| b pairs, |dpar| 1–2 (excl. 084) | 12 | 4 | 0.0 / 0.0 / 0.0 / 0.2 / 1.8 | 0.083 (1) | 0.083 (1) |
| b pairs, |dpar| 2–3 (excl. 084) | 32 | 2 | 0.0 / 0.0 / 0.0 / 0.2 / 1.5 | 0.094 (3) | 0.031 (1) |
| b pairs, |dpar| 3–4 (excl. 084) | 22 | 2 | 0.0 / 0.0 / 0.0 / 1.6 / 4.5 | 0.227 (5) | 0.136 (3) |
| b pairs, |dpar| 4–∞ (excl. 084) | 14 | 2 | 0.0 / 0.0 / 0.0 / 0.0 / 1.2 | 0.071 (1) | 0.000 (0) |
| b pairs, all (excl. 084) | 102 | 19 | 0.0 / 0.0 / 0.0 / 0.7 / 3.1 | 0.167 (17) | 0.059 (6) |
| glossy 084: i pairs | 54 | 43 | 0.0 / 0.0 / 0.0 / 23.4 / 31.3 | 0.370 (20) | 0.352 (19) |
| glossy 084: b pairs | 3 | 1 | 0.0 / 0.0 / 0.1 / 0.6 / 0.9 | 0.000 (0) | 0.000 (0) |
| glossy 084: arm B cases | 47 | 0 | 2.0 / 5.4 / 16.8 / 22.5 / 26.2 | 0.894 (42) | 0.809 (38) |

Separation (contour evidence ≥ threshold): arm-B misses separated / real shadows (i + b with a linked contour) flagged:

- (a) all arm B cases, ≥ 2: arm B 176 of 220 (harmful 69 of 85); real shadows flagged 90 of 954 (|s|-weighted 0.068)
- (a) all arm B cases, ≥ 4: arm B 139 of 220 (harmful 49 of 85); real shadows flagged 46 of 954 (|s|-weighted 0.036)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 2: arm B 118 of 132 (harmful 57 of 66); real shadows flagged 90 of 954 (|s|-weighted 0.068)
- (b) without the nearest-step-pixel (on-segment) linkages, ≥ 4: arm B 99 of 132 (harmful 46 of 66); real shadows flagged 46 of 954 (|s|-weighted 0.036)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 2: arm B 144 of 173 (harmful 63 of 76); real shadows flagged 90 of 954 (|s|-weighted 0.068)
- (c) without P-PATCH and P-REMOTE (primary class), ≥ 4: arm B 114 of 173 (harmful 47 of 76); real shadows flagged 46 of 954 (|s|-weighted 0.036)

## All step − material contours (every contour, unweighted)

| contour length | contours | D: p10 / p25 / median / p75 / p90 | share ≥ 2 | share ≥ 4 |
|---|---|---|---|---|
| 1–15 px | 31842 | 0.0 / 0.6 / 2.8 / 6.5 / 11.5 | 0.580 | 0.403 |
| 16–63 px | 5562 | 0.0 / 0.0 / 1.5 / 4.3 / 8.1 | 0.438 | 0.264 |
| 64–∞ px | 1229 | 0.0 / 0.0 / 0.2 / 2.0 / 4.1 | 0.252 | 0.104 |

## Reading (2026-11-13, round 2: anchors excluded; arm A includes WEAK; descriptive, no rule)

- **Contour-level chroma evidence separates chromatic misses from real shadows, best where the step pixel is at the
  boundary.**
  - At D ≥ 4, pooled: (a) all 139 of 220 arm-B cases (49 of 85 harmful); (b) at-boundary only 99 of 132 (46 of 66);
    (c) without P-PATCH / P-REMOTE 114 of 173 (47 of 76).
  - Real shadows flagged: 46 of 954 (|s|-weighted 0.036).
  - At D ≥ 2: 176 of 220 separated; flagged shadows 0.068.
- **Weaker on the 15.** At D ≥ 4, (a): dev 91 of 127, the 15 48 of 93. In (b) the gap narrows: 61 of 77 against 38 of
  55.
- **Arm A carries little evidence** (pooled median 0.0, 0.052 ≥ 4).
  - Its WEAK pairs (44) sit just above lo: median 2.2, 0.57 ≥ 2, 0.14 ≥ 4.
  - Evidence cannot reach arm A at the detector's own thresholds.
- **Glossy 084 is the main shadow-side risk.** 19 of its 54 relaxed i pairs reach D ≥ 4, which is 19 of the 46
  flagged shadows. Excluding 084, 27 of about 900 are flagged.
- **Caveats:**
  - Counts are per pair. A veto on a contour acts on every pair along it.
  - Short contours carry high evidence in general (1–15 px: median 2.8), so the per-pair separation overstates what a
    contour-level rule keeps (see `variants.md`).
