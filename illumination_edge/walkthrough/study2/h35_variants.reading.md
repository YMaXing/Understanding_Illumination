## Reading (2026-11-15; 12 glossy dev images; development data; descriptive; rule pre-declared in DECISIONS.md)

- **Pre-declared selection: H35-SB (surface bound) on both bases.**
  - Median leave-one-out whole-main-set D(0.25) +0.027 (H35-RP +0.016).
  - Glossy-recall gain 0.67 of the ceiling's on SM (0.64 on H29), against the ≥ 0.50 requirement.
  - Whole-main-set conf_long +0.0078 (≤ +0.01).
  - H35-RP fails the recall condition (0.42 / 0.40).
- **H35-SB, thinned:**
  - glossy shadow recall 0.796 → 0.892 (SM) and 0.789 → 0.884 (H29);
  - main G m conf_long and the 097 bands unchanged (0.179 / 0.760);
  - whole-main-set conf_long +0.008.
  - Main glossy set D(0.25) +0.096 [+0.000, +0.148]. Whole main set D(0.25) +0.025 [−0.001, +0.062]; every LOO value is
    positive (+0.003 to +0.031).
  - All pairs agree (recall 0.775 → 0.904; whole-main-set D(0.25) +0.037 [−0.001, +0.074]).
- **[caution] The gains rest on two images.**
  - All 26 newly relaxed G i/b pairs are on baskar_akilan_030 (11) and taiwei_cui_105 (15).
  - Without 030, the main-glossy-set D(0.25) falls to +0.030 and the whole-main-set D(0.25) to +0.003.
  - The bootstrap CIs touch or include 0.
- **Cost:** 3 m pairs newly confused, none glossy-tagged (taiwei_cui_100 ×1, taiwei_cui_105 ×2). No bare-metal pair is
  touched (0 released pixels near the 31).
- **[caution] Synthetic stress check.** H35-SB behaves like H35 with the bound removed:
  - glossy recall 0.878 → 0.887;
  - lightness-only illumination rate 0.779 → 0.795;
  - **glossy lightness-only illumination rate 0.593 → 0.679 (+0.086)**, against +0.011 for H35 itself (`walkthrough/step3/H35.md`).
  - On real data the 097 bands (lightness-only glossy) did not move. The synthetic result still says H35-SB can relax
    lightness-only boundaries on glossy surfaces that H35's bound protected.
- **H35-RP** is a milder version of H35-SB: a subset of H35-SB's releases (20 G i/b pairs, the same 3 m pairs).
- **H35-CS (coloured S, descriptive)** recovers the most (glossy recall 0.929, including the acharya_mrudula_072 neutrality
  cases). But it adds broad confusion: whole-main-set conf_long +0.13, 40 m pairs newly confused (many on
  visaria_keval_025's facade and 113), 2 bare-metal m pairs relaxed, and the largest synthetic lightness-only rates
  (0.772 glossy lightness-only). The neutrality constraint is doing real work.
- **Status:** H35-SB is selected under the dev rule only. It is not frozen and not validated: development data, two images
  carry the effect, and the synthetic lightness-only risk is open.
