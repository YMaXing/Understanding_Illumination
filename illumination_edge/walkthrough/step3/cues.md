# Step 3 (4): cue feasibility for P-COLOURBLIND (H27, H28, H30, H31; dev v2, descriptive)

Held-out protected (dev only). Saturation-touching pairs excluded. Definitions: `walkthrough_cues.py` docstring. AUC > 0.5 means the cue ranks colour-blind m pairs above i pairs (separates them); 0.5 = no separation.

## H27: scene shadow-step magnitude, x = | |dpar| - s_img | / s_img

Per image s_img, oracle (median |dpar| of i pairs) vs automatic median / 75th / 90th percentile (long step - material contours): 070 3.33 / 1.11 / 1.97 / 3.11, 075 3.22 / 1.51 / 2.63 / 3.64, 076 3.12 / 1.38 / 2.42 / 3.52, 079 2.97 / 1.20 / 2.03 / 2.90, 080 2.96 / 1.65 / 2.41 / 3.25, 082 2.34 / 1.69 / 2.31 / 3.33, 083 2.58 / 1.49 / 2.13 / 2.83, 084 3.31 / 1.60 / 2.35 / 3.53, 088 2.85 / 1.31 / 2.21 / 2.98, 090 3.50 / 1.68 / 2.78 / 3.42.

| group vs i pairs | s_img | AUC [95% CI] (n m / n i) | AUC on 070 / 079 / 082 only [CI] |
|---|---|---|---|
| CB-angle (lightness-like m) | oracle | 0.930 [0.854, 0.971] (136 / 423) | 0.922 [0.901, 0.984] |
| CB-angle (lightness-like m) | auto (median) | 0.203 [0.084, 0.378] (136 / 423) | 0.385 [0.156, 0.656] |
| CB-angle (lightness-like m) | auto (75th pct) | 0.749 [0.651, 0.842] (136 / 423) | 0.761 [0.433, 0.984] |
| CB-angle (lightness-like m) | auto (90th pct) | 0.904 [0.786, 0.97] (136 / 423) | 0.888 [0.881, 0.989] |
| CB-detector (no chroma evidence) | oracle | 0.962 [0.91, 0.991] (68 / 423) | 0.937 [0.893, 1.0] |
| CB-detector (no chroma evidence) | auto (median) | 0.200 [0.11, 0.328] (68 / 423) | 0.359 [0.0, 0.439] |
| CB-detector (no chroma evidence) | auto (75th pct) | 0.814 [0.695, 0.905] (68 / 423) | 0.764 [0.508, 0.881] |
| CB-detector (no chroma evidence) | auto (90th pct) | 0.957 [0.909, 0.989] (68 / 423) | 0.918 [0.889, 1.0] |
| P-COLOURBLIND confusions | oracle | 0.952 [0.898, 0.991] (26 / 423) | 0.912 [0.862, 1.0] |
| P-COLOURBLIND confusions | auto (median) | 0.122 [0.039, 0.246] (26 / 423) | 0.301 [0.0, 0.557] |
| P-COLOURBLIND confusions | auto (75th pct) | 0.735 [0.555, 0.865] (26 / 423) | 0.745 [0.333, 0.984] |
| P-COLOURBLIND confusions | auto (90th pct) | 0.947 [0.885, 0.99] (26 / 423) | 0.870 [0.819, 1.0] |

## H28: lit / shadow reference availability for the darker patch

| group | pairs | reference available: share [95% CI] |
|---|---|---|
| i pairs | 423 | 0.820 [0.763, 0.903] |
| b pairs | 27 | 0.556 [0.389, 0.706] |
| CB-angle (lightness-like m) | 136 | 0.324 [0.211, 0.481] |
| CB-detector (no chroma evidence) | 68 | 0.324 [0.176, 0.492] |
| P-COLOURBLIND confusions | 26 | 0.346 [0.119, 0.684] |

- Cue 'no reference', CB-angle (lightness-like m) vs i: AUC 0.748 [0.663, 0.822] (136 / 423).
- Cue 'no reference', CB-detector (no chroma evidence) vs i: AUC 0.748 [0.658, 0.832] (68 / 423).
- Cue 'no reference', P-COLOURBLIND confusions vs i: AUC 0.737 [0.553, 0.868] (26 / 423).

## H30: edge sharpness, 10-90% transition width (cue = -width; sharper = more m-like)

| group vs i pairs | AUC [95% CI] (n m / n i) | excluding far-field (depth pct >= 90) | median width m / i (px) |
|---|---|---|---|
| CB-angle (lightness-like m) | 0.674 [0.505, 0.812] (126 / 421) | 0.680 [0.499, 0.828] (100 / 390) | 2.5 / 3.5 |
| CB-detector (no chroma evidence) | 0.658 [0.491, 0.802] (59 / 421) | 0.661 [0.489, 0.815] (52 / 390) | 2.8 / 3.5 |
| P-COLOURBLIND confusions | 0.607 [0.428, 0.766] (26 / 421) | 0.607 [0.424, 0.776] (26 / 390) | 2.8 / 3.5 |

## H31: thin-band polarity among thin pairs

| group (thin pairs only) | n | dark band | bright band | step |
|---|---|---|---|---|
| i pairs | 97 | 83 (0.86) | 8 (0.08) | 6 (0.06) |
| b pairs | 5 | 4 (0.80) | 0 (0.00) | 1 (0.20) |
| CB-angle (lightness-like m) | 30 | 6 (0.20) | 16 (0.53) | 8 (0.27) |
| CB-detector (no chroma evidence) | 16 | 5 (0.31) | 8 (0.50) | 3 (0.19) |
| P-COLOURBLIND confusions | 4 | 1 (0.25) | 3 (0.75) | 0 (0.00) |
| all m pairs | 96 | 22 (0.23) | 41 (0.43) | 33 (0.34) |

## Reading (reviewer; 2026-11-11)

All on dev v2 (held-out protected), saturation-touching pairs excluded. AUCs compare i pairs with colour-blind m pairs.
A high AUC means the cue separates them, not that a rule built on it would cost no recall; that is the next step's
question.

| cue | P-COLOURBLIND confusions vs i: AUC [95% CI] | verdict |
|---|---|---|
| **H27 shadow-step magnitude**, oracle s_img | 0.952 [0.898, 0.991] | strong (upper bound: uses the i labels, leave-one-out) |
| H27, automatic s_img = **90th percentile** of long-contour along-ISD steps | **0.947 [0.885, 0.990]** | strong; **post-hoc choice on dev** (median: 0.122, inverted; 75th: 0.735) |
| **H31 thin-band polarity** (thin pairs only) | dark band: i 0.86 vs P-COLOURBLIND 0.25 (CB-angle 0.20, CB-detector 0.31) | strong among thin pairs; few cases (4 P-COLOURBLIND, 30 CB-angle thin) |
| **H28 lit / shadow reference availability** | 0.737 [0.553, 0.868] (availability: i 0.82, CB 0.32–0.35) | moderate; needs s_img |
| **H30 edge sharpness** (10–90% width) | 0.607 [0.428, 0.766] (widths 2.8 vs 3.5 px) | weak; CIs reach 0.5; same excluding far field |

**What they mean for P-COLOURBLIND.**
- **H27 is the strongest cue.** Within an image, shadow steps have a typical along-ISD magnitude (oracle median 2.3–3.5
  log), and colour-blind material steps don't match it.
  - The automatic estimate works only from the upper tail of long step − material contours. The median is pulled
    down by the many weaker non-shadow steps on those contours.
  - The 90th percentile tracks the oracle per image (e.g. 070: 3.11 vs 3.33, 079: 2.90 vs 2.97, 088: 2.98 vs 2.85).
    It was chosen after seeing dev, so it needs held-out validation before use.
- **H31 is strong but narrow:** a thin **dark** band is shadow-like and a thin **bright** band (paint lines, lit
  strips) is material-like. It applies only to thin pairs.
- **H28 helps moderately and inherits H27's dependence on s_img.**
- **H30 alone is not a usable cue on dev.**
- **Possible combination for P-COLOURBLIND (not run):** H27 (90th-percentile s_img) as the main cue, H31 for thin
  bands, H28 as support. Next: report recall lost vs confusions fixed for a rule built on them (the same table as
  H29), on dev only.
