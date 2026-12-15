# ISD diagnostic: taiwei_cui_084 against the other 19 val images (report only)

Val images only (development data); no test image or annotation was read. OpenCV + numpy; script `codebase-report/illumination_edge/report_assets/isd084_diag.py`. Per pair: `pairs.csv`; all numbers: `numbers.json`.

**Definitions.** Δ = P_lit − P_dark, with P the per-channel median of log(max(I, 1)) over the end's square (2r + 1)² patch (valid pixels; the evaluator's statistic; equal to its stored medians on every val shadow pair, max |Δ| 0.0e+00). n̂ = normalise(n_A/‖n_A‖ + n_B/‖n_B‖), n the per-channel median of the image's estimated ISD (configuration 3's bundle isd map) over the same patch pixels. θ = the angle between Δ and n̂. 084's surfaces from the registered group rule (check084_groups.py): the line = upper rail line, blue wall = lower rail band + wall cast shadow, stone stairs = steps.

## 1. Angle between the lit-minus-dark step and the ISD

| set | shadow pairs | median θ (°) | IQR (°) | 10th–90th (°) | eligible at τ 0.30 | median θ, eligible (°) |
|---|---|---|---|---|---|---|
| 084: blue wall (lower rail band + wall cast shadow) | 39 | 3.7 | 1.8–5.0 | 0.9–10.7 | 39 | 3.7 |
| 084: stone stairs (steps) | 7 | 1.5 | 1.2–1.9 | 0.8–2.8 | 7 | 1.5 |
| 084: the line (upper rail line) | 51 | 8.8 | 7.5–10.3 | 6.5–14.5 | 51 | 8.8 |
| 084: all shadow pairs | 97 | 6.9 | 3.3–9.4 | 1.4–12.9 | 97 | 6.9 |
| other 19 val images, pooled | 467 | 1.5 | 0.7–3.1 | 0.4–5.3 | 466 | 1.5 |
| 084: lower rail band (part of the blue wall) | 33 | 3.0 | 1.6–4.6 | 0.8–5.1 | 33 | 3.0 |
| 084: wall cast shadow (part of the blue wall) | 6 | 12.3 | 10.8–15.4 | 10.3–16.4 | 6 | 12.3 |

Per-image median θ on the other 19 images: 0.5, 0.5, 0.7, 0.7, 0.7, 1.4, 1.5, 1.5, 1.6, 1.8, 2.0, 2.0, 2.1, 2.9, 3.5, 3.5, 3.9, 5.9 (°).

Surface check (patch colour, log B − log R ≥ 0.8 = blue paint):

| 084 group | pairs | lit end on blue paint | dark end on blue paint |
|---|---|---|---|
| upper rail line | 51 | 51 | 51 |
| lower rail band | 33 | 33 | 33 |
| wall cast shadow | 6 | 6 | 6 |
| steps | 7 | 0 | 3 |

The line: 51 eligible at τ 0.30; failing: configuration 3 48, d 51, c 51.

## 2. Blue wall: linear values on both sides of the shadow boundary

39 pairs (lower rail band and wall cast shadow); per-channel median DN of each patch, then the median over pairs. Noise SD = 1.4826 · MAD of horizontal neighbour differences / √2 within the patch (numpy; an upper bound where the patch has texture).

| | R | G | B |
|---|---|---|---|
| lit side: median DN (10th–90th over pairs) | 5202 (1504–8748) | 20729 (6157–31536) | 31519 (9765–45600) |
| lit side: noise SD, DN (median) | 154.1 | 262.6 | 490.1 |
| lit side: median DN / noise SD | 29.9 | 79.9 | 56.8 |
| dark side: median DN (10th–90th over pairs) | 649 (317–739) | 2157 (969–3175) | 4996 (1956–6886) |
| dark side: noise SD, DN (median) | 31.5 | 28.8 | 59.2 |
| dark side: median DN / noise SD | 16.4 | 78.6 | 75.0 |
| image 0.1st-percentile DN (pedestal check) | 205 | 274 | 445 |

Blue clipping: 0 of 39 lit patches have a blue pixel ≥ 65,000 DN (the evaluator's saturation level), 0 one ≥ 64,224; the largest blue value in a lit wall patch is 50259 DN. Over the whole image, 75 of 541013 blue-paint pixels have blue ≥ 65,000 (167 ≥ 64,224).

## 3. Is the wall's dark side redder than sky light alone would make it?

Sky-only shading multiplies each channel by sky / (sun + sky); skylight is bluer than sunlight, so the dark / lit ratio should satisfy ratio_R ≤ ratio_G ≤ ratio_B whatever the ISD estimate. The residual column takes the dark end minus its prediction from the lit end along the image's ISD (P_lit − (Δ·n̂) n̂); a positive red excess means the dark end is redder than the ISD step predicts.

| set | pairs | dark/lit R | dark/lit G | dark/lit B | pairs with ratio_R > ratio_G | dark-end residual after the ISD step, R / G / B (median, log) | red excess: res_R − mean(res_G, res_B) (median, IQR) |
|---|---|---|---|---|---|---|---|
| 084: blue wall | 39 | 0.115 | 0.105 | 0.159 | 24 | +0.148 / -0.072 / -0.139 | +0.243 (+0.119 to +0.355) |
| 084: stone stairs | 7 | 0.152 | 0.201 | 0.300 | 0 | -0.027 / +0.016 / +0.046 | -0.047 (-0.110 to -0.031) |
| 084: the line | 51 | 0.190 | 0.118 | 0.163 | 51 | +0.383 / -0.196 / -0.242 | +0.609 (+0.514 to +0.693) |
| other 19 val images, pooled | 467 | 0.178 | 0.204 | 0.257 | 80 | -0.002 / +0.002 / -0.002 | -0.003 (-0.065 to +0.066) |

Blue wall with the image's 0.1st-percentile DN subtracted as a pedestal: dark/lit ratios 0.077 / 0.095 / 0.150; ratio_R > ratio_G on 3 of 39 pairs.

By group (pedestal = the image's 0.1st-percentile DN per channel, 205 / 274 / 445; whether it is a true offset or real dark content is not known from the image alone):

| 084 group | pairs | dark side median DN, R / G / B | dark/lit, raw, R / G / B | dark/lit, pedestal subtracted, R / G / B | ratio_R > ratio_G, pedestal subtracted |
|---|---|---|---|---|---|
| upper rail line | 51 | 783 / 2573 / 5321 | 0.190 / 0.118 / 0.163 | 0.139 / 0.107 / 0.152 | 48 |
| lower rail band | 33 | 667 / 2471 / 5389 | 0.108 / 0.103 / 0.158 | 0.076 / 0.094 / 0.148 | 0 |
| wall cast shadow | 6 | 312 / 694 / 1578 | 0.282 / 0.171 / 0.222 | 0.134 / 0.112 / 0.169 | 3 |
| steps | 7 | 2318 / 3359 / 4237 | 0.152 / 0.201 / 0.300 | 0.114 / 0.165 / 0.259 | 0 |
