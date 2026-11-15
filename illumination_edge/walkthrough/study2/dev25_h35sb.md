# Frozen H35-SB on the 25 development images (dev v2 + the 15 held-out; descriptive, no tuning)

Definitions: `dev25_h35sb.py` docstring. Arms from the frozen runner's code (`frozen/sm_h35sb`, `frozen/h29_h35sb`; manifests checked); soft map 2 / 1; weight form, |s(4)|-weighted. Base check (sm arm = frozen detector illum and material): ok on all 25.

## 1. taiwei_cui_084

R-ADD misses of the frozen detector: **47 on 084** (the step-3 "48" also holds 1 on taiwei_cui_075, shown below). Split by the lit patch's colour ([flag] heuristic, B / R ≥ 1.2): blue wall 47, other (rails etc.) 0.

| arm | R-ADD recovered, centre / weight-relaxed (all 47) | blue wall | rails / other | 084 weight recall (i+b) | 084 weight conf_long | m pairs newly confused vs base (weight, long) | released material px |
|---|---|---|---|---|---|---|---|
| SM | 0 / 9 | 0 / 9 | 0 / 0 | 0.697 | 0.383 | – | – |
| SM + H35 (frozen H35) | 22 / 30 | 22 / 30 | 0 / 0 | 0.845 | 0.383 | 0 | 498 |
| SM + H35-SB | 36 / 43 | 36 / 43 | 0 / 0 | 0.945 | 0.383 | 0 | 1875 |
| H29 | 0 / 8 | 0 / 8 | 0 / 0 | 0.682 | 0.238 | – | – |
| H29 + H35 (frozen H35) | 22 / 29 | 22 / 29 | 0 / 0 | 0.830 | 0.238 | 0 | 490 |
| H29 + H35-SB | 35 / 42 | 35 / 42 | 0 / 0 | 0.940 | 0.238 | 0 | 1935 |
| *frozen H35 on candidate 1 (H29 + soft 1 / 1; step3/H35.md, quoted)* | *22 / 28 (dev, all on 084)* | | | | | *0* | |
| *loosen-only α, k 1 (SM; Study 1e, quoted)* | *19 (centre, dev)* | | | *Δ +0.165 on 084* | | | |

taiwei_cui_075 R-ADD t=1794166338440: SM miss / relaxed; SM + H35 (frozen H35) miss / relaxed; SM + H35-SB miss / relaxed; H29 miss / relaxed; H29 + H35 (frozen H35) miss / relaxed; H29 + H35-SB miss / relaxed.
Held-out R-ADD (3): 003 t=1794272752785: SM + H35-SB hit / relaxed; H29 + H35-SB hit / relaxed; 003 t=1794272786982: SM + H35-SB hit / relaxed; H29 + H35-SB hit / relaxed; 017 t=1794281887035: SM + H35-SB miss / relaxed; H29 + H35-SB miss / relaxed.

### Remaining 084 R-ADD misses (centre rule): first failing H35-SB condition

| arm | remaining | S = 0 on its surface | D(S) >= 2, S at the surface bound | D(S) >= 2, S below the bound | direction cosine < 0.5 | no raw step pixel near the segment | other |
|---|---|---|---|---|---|---|---|
| SM + H35-SB | 11 | 3 | 1 | 6 | 0 | 1 | 0 |
| H29 + H35-SB | 12 | 4 | 1 | 6 | 0 | 1 | 0 |

Crops (all 47, wall and rails, released pixels, blockers of remaining misses with their first failing condition): `outputs/dev25_h35sb/lists/084.html`.

## 2. All 25 images: each H35-SB arm vs its base

D(λ) = Δ weight recall − λ Δ weight conf_long (contours ≥ 16 px); 95 % image bootstrap (2000, seed 0); ✓ = lower bound > 0.

| comparison | images | Δ weight recall [CI] | Δ conf_long [CI] | D(0.25) [CI] | D(0.5) [CI] |
|---|---|---|---|---|---|
| SM + H35-SB vs SM | all 25 | +0.0219 [+0.0000, +0.0658] | +0.0004 [+0.0000, +0.0013] | +0.0219 [-0.0002, +0.0658] | +0.0218 [-0.0003, +0.0657] |
| SM + H35-SB vs SM | without 084 | +0.0010 [+0.0000, +0.0034] | +0.0004 [+0.0000, +0.0014] | +0.0009 [-0.0003, +0.0033] | +0.0008 [-0.0005, +0.0033] |
| SM + H35-SB vs SM | dev v2 (10) | +0.0482 [+0.0000, +0.1318] | +0.0010 [+0.0000, +0.0032] | +0.0480 [-0.0008, +0.1318] | +0.0478 [-0.0015, +0.1318] |
| SM + H35-SB vs SM | held-out (15) | +0.0016 [+0.0000, +0.0052] | +0.0000 [+0.0000, +0.0000] | +0.0016 [+0.0000, +0.0052] | +0.0016 [+0.0000, +0.0052] |
| H29 + H35-SB vs H29 | all 25 | +0.0228 [+0.0000, +0.0686] | +0.0047 [+0.0000, +0.0116] | +0.0217 [-0.0021, +0.0679] | +0.0205 [-0.0046, +0.0669] |
| H29 + H35-SB vs H29 | without 084 | +0.0010 [+0.0000, +0.0034] | +0.0051 [+0.0000, +0.0124] | -0.0003 [-0.0028, +0.0027] | -0.0016 [-0.0057, +0.0022] |
| H29 + H35-SB vs H29 | dev v2 (10) | +0.0503 [+0.0000, +0.1373] | +0.0124 [+0.0000, +0.0236] | +0.0472 [-0.0059, +0.1352] | +0.0440 [-0.0117, +0.1328] |
| H29 + H35-SB vs H29 | held-out (15) | +0.0016 [+0.0000, +0.0052] | +0.0000 [+0.0000, +0.0000] | +0.0016 [+0.0000, +0.0052] | +0.0016 [+0.0000, +0.0052] |

### Per image

| image | set | released px SM / H29 | SM + H35-SB vs SM: Δ recall / Δ conf_long / i+b pairs gained / m newly confused | H29 + H35-SB vs H29: same |
|---|---|---|---|---|
| taiwei_cui_070 | dev | 193 / 203 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_075 | dev | 316 / 455 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.029 / 0 / 1 |
| taiwei_cui_076 | dev | 145 / 223 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_079 | dev | 33 / 13 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_080 | dev | 201 / 221 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_082 | dev | 438 / 481 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_083 | dev | 74 / 81 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| taiwei_cui_084 | dev | 1875 / 1935 | +0.248 / +0.000 / 34 / 0 | +0.258 / +0.000 / 35 / 0 |
| taiwei_cui_088 | dev | 45 / 80 | +0.000 / +0.007 / 0 / 1 | +0.000 / +0.040 / 0 / 4 |
| taiwei_cui_090 | dev | 36 / 34 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| acharya_mrudula_039 | heldout | 54 / 89 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| acharya_mrudula_079 | heldout | 17 / 21 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| acharya_mrudula_101 | heldout | 122 / 150 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| acharya_mrudula_103 | heldout | 350 / 335 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| acharya_mrudula_112 | heldout | 0 / 0 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| amir_adnan_023 | heldout | 51 / 51 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| amir_adnan_096 | heldout | 0 / 0 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| baskar_akilan_047 | heldout | 16 / 16 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| baskar_akilan_068 | heldout | 63 / 64 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| baskar_akilan_076 | heldout | 99 / 107 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| baskar_akilan_099 | heldout | 50 / 48 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| gade_surabhi_003 | heldout | 230 / 330 | +0.026 / +0.000 / 1 / 0 | +0.026 / +0.000 / 1 / 0 |
| gade_surabhi_046 | heldout | 0 / 0 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| visaria_keval_017 | heldout | 81 / 275 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |
| visaria_keval_076 | heldout | 84 / 88 | +0.000 / +0.000 / 0 / 0 | +0.000 / +0.000 / 0 / 0 |

### Newly confused m pairs (weight form, long; 6 pair-arm cases)

| image | arm | t | angle class | \|s(4)\| |
|---|---|---|---|---|
| taiwei_cui_075 | H29 + H35-SB | 1794171649570 | dark/noisy | 1.81 |
| taiwei_cui_088 | SM + H35-SB | 1794170765611 | chromatic | 0.25 |
| taiwei_cui_088 | H29 + H35-SB | 1794170777114 | lightness-like | 0.32 |
| taiwei_cui_088 | H29 + H35-SB | 1794170778285 | lightness-like | 0.37 |
| taiwei_cui_088 | H29 + H35-SB | 1794170779766 | chromatic | 0.41 |
| taiwei_cui_088 | H29 + H35-SB | 1794170781243 | chromatic | 0.28 |

Crops: `outputs/dev25_h35sb/lists/newly_confused.html`.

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
