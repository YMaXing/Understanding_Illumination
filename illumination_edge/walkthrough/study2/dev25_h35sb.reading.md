## Reading (2026-11-15; descriptive, no tuning)

- **084: H35-SB recovers 36 of the 47 R-ADD misses on SM (centre rule; 43 weight-relaxed).** Frozen H35 on the same base
  recovers 22 / 30, frozen H35 on candidate 1 22 / 28, and loosen-only α 19 (centre).
  - On the H29 base: 35 / 42.
  - 084 weight recall: 0.697 → 0.945 on SM (+0.248, against +0.165 for loosen-only), 0.682 → 0.940 on H29.
  - No new confusion on 084 on either base; its conf_long is unchanged.
  - **[flag]** The colour heuristic puts all 47 on the blue wall: the rail shadows are cast on the wall. The wall /
    rail split is therefore not separable by colour; the crops show both.
- **Remaining 084 misses (SM + H35-SB, 11):**
  - 6: D(S) ≥ 2 with S below the bound. The fit, not the bound, blocks them.
  - 3: S = 0 on their surface.
  - 1: S at the surface bound.
  - 1: no raw step pixel near the segment.
  - Each is blocked by only 2–6 material pixels (yellow in the crops).
- **All 25 images:**
  - SM + H35-SB vs SM: D(0.25) +0.022 [−0.000, +0.066]. Lower bound not > 0.
  - Without 084: Δ recall +0.001, Δ conf +0.0004, D(0.25) +0.001 [−0.000, +0.003].
  - H29 + H35-SB vs H29, without 084: D(0.25) −0.000 [−0.003, +0.003]; Δ conf +0.005.
- **Outside 084, almost nothing changes.**
  - Recall: one i/b pair gained (gade_surabhi_003, held-out). Of the 3 held-out R-ADD misses, 2 are recovered.
  - Confusion: 6 newly confused m pairs, all on dev, 5 of them on the H29 base (088: 4; 075: 1), and 1 on SM (088).
    Weights are low (|s(4)| 0.25–0.41) except 075's dark/noisy pair (1.81).
  - The 15 held-out images: no new confusion on either base.
- So on the 25 images H35-SB behaves like frozen H35 with a larger effect on the one image that needs it (084). As
  before, that is a one-image effect.
