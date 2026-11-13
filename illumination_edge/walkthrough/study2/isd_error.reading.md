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
