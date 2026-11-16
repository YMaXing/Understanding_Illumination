# H35-SB: next variants (plan; nothing run)

Status 2026-11-15: H29 + H35-SB is the working default by owner judgement. It failed blind confirmation (efficacy,
safety 1 and safety 3: misfires on bare / polished metal in 4 of 5 B images) and is not validated
(GLOSSY_PROTOCOL.md §0.6; DECISIONS.md 2026-11-15).

**Rules for every variant below:**
- Develop on the glossy dev subset + taiwei_cui_084 only.
- Validate only on new captures.
- The 9 confirmation and 5 metal images are spent for selection.

## Variants, in order

1. **Dielectric plausibility cap** (owner: first).
   - **Aim:** stop releases on bare / polished metal by allowing only an additive term that a dielectric (non-metal)
     specular reflection could produce.
   - **[draft, owner to define]** One reading: cap S relative to the lit side's brightness at a level plausible for
     a dielectric's Fresnel reflection. Additionally or instead, refuse releases where the observed residual implies
     the specular term dominates the body reflection (metal-like).
   - Checked on the dev subset's 31 bare-metal pairs and on synthetic metal / dielectric cases before anything else.
2. **Clean-surface bound** (parked 2026-11-15). Exclude material-boundary pixels from the surface bound.
   - Pixels whose darker side lies on another material (trim, tyre, tail light) should no longer set it.
   - Motivated by acharya_mrudula_048 t 1794789519882.
3. **Illuminant-line S** (parked 2026-11-15). Study 2 variant (b), closed only on synthetic data.

## Known weaknesses these address

| weakness | evidence | variant |
|---|---|---|
| misfires on bare / polished metal (4 of 5 B images) | safety 3: 387 of 1,722 released px on metal | 1 |
| surface mixing at material boundaries (bound set by trim / tyre / tail light) | 048 t 1794789519882: bound 309.5, S needed 338–374 | 2 |
| new confusions at glossy material boundaries on cars | 048: 2 new G m confusions | 1, 2 |
| coloured (bluish) reflections no neutral S explains | 048 t 1794789534175, t 1794789539852 (R-ISD) | 3 |
| no runtime distinction between sheen and mirror reflections | 6 of 17 confirmation misses with S = 0 | (open) |
