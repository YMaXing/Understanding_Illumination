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
