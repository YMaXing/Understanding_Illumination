# Bundle × ISD error on benchmark v2 (synthetic; weight form)

Shadow recall = GT centreline pixels with w_illum < 0.5 (|s(4)|-weighted; unweighted in brackets). The bundle is the frozen bundle_h29_v2; step − material the frozen baseline (soft 2 / 1). δ = the injected ISD error; the detector gets the unrotated map. Toward neutral = the rotation moves the image-mean ISD closer to (1,1,1). `study2.py isd-error`.

| group | images | step − material | bundle | Δ (bundle − SM) |
|---|---|---|---|---|
| δ = 0 twins (d0) | 60 | 0.844 (0.720) | 0.739 (0.610) | -0.105 |
| benchmark v2 base, all | 60 | 0.836 (0.717) | 0.717 (0.595) | -0.119 |
| base, δ 0–1° | 17 | 0.808 (0.747) | 0.661 (0.608) | -0.147 |
| base, δ 1–2° | 16 | 0.880 (0.729) | 0.802 (0.640) | -0.078 |
| base, δ 2–3° | 13 | 0.877 (0.731) | 0.771 (0.599) | -0.106 |
| base, δ 3–4° | 4 | 0.884 (0.796) | 0.792 (0.665) | -0.092 |
| base, δ > 4° | 10 | 0.756 (0.613) | 0.613 (0.500) | -0.143 |
| base, rotated toward neutral | 31 | 0.820 (0.725) | 0.678 (0.582) | -0.142 |
| base, rotated away from neutral | 29 | 0.849 (0.710) | 0.748 (0.607) | -0.101 |
| base, δ 0–2°, toward | 21 | 0.845 | 0.723 | -0.122 |
| base, δ 0–2°, away | 12 | 0.813 | 0.691 | -0.123 |
| base, δ 2–max°, toward | 10 | 0.741 | 0.540 | -0.201 |
| base, δ 2–max°, away | 17 | 0.867 | 0.776 | -0.091 |

## Reading (2026-11-12; synthetic)

- **The bundle's recall cost on synthetic shadows does NOT vanish at δ = 0:** −0.105 on the zero-error twins, against
  −0.119 on the base set. ISD error is not the main driver.
- **ISD error adds to it, in the expected direction.**
  - At δ ≥ 2° (up to 8.7°), rotations toward neutral cost −0.201, rotations away −0.091.
  - At δ < 2° the direction makes no difference (−0.122 / −0.123).
- **[hypothesis, flagged] What remains at δ = 0 is most likely penumbra physics, not an ISD problem.**
  - In the two-illuminant model, log(L_A + γ L_D) is not linear in γ. A partial step measured across a soft penumbra
    (the gate's side means sit 2–5 px from the edge) points closer to neutral than the full lit-to-shadow ISD step.
  - The V2 gate then reads part of those shadow contours as neutral-ish.
  - Real shadows have the same physics. That would make V2's real-image recall cost depend on penumbra width, which is
    not yet measured on the development pairs.
