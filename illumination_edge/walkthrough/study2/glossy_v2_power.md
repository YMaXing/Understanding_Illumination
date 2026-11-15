# GLOSSY_PROTOCOL_v2 (draft): power / precision for the primary (H29 + H35-SB vs H29)

Development data (12 glossy dev images; thinned main set). Method and flags: `glossy_power_v2.py` docstring (2000 simulated sets, seed 1; inner image bootstrap 2000, seed 0).

Pairs: G i/b 194 (missed by H29: 48), m 372, L proxy 32; i/b pairs relaxed by H29 but not by H29 + H35-SB: 0 (H35-SB only removes material, so it cannot lose a relaxation).

| statistic | dev (12) | halved | without 030 (11) | criterion |
|---|---|---|---|---|
| efficacy (share of H29-missed G i/b weight recovered) | 0.452 | 0.226 | 0.169 | point ≥ 0.33 |
| overall D(0.25), H29 + H35-SB vs H29 | +0.0254 | +0.0117 | +0.0034 | 95 % lower bound > −0.005 |
| Δ conf_long, L proxy | +0.0000 | +0.0000 | +0.0000 | point ≤ +0.05 |

Per image (dev): acharya_mrudula_072 eff 0.00 (missed w 8.8), D +0.000; baskar_akilan_005 eff 0.00 (missed w 4.7), D +0.000; adke_neel_037 eff 0.00 (missed w 0.6), D +0.000; taiwei_cui_105 eff 0.83 (missed w 4.2), D +0.012; baskar_akilan_030 eff 0.67 (missed w 26.6), D +0.116; gade_surabhi_013 eff – (missed w 0.0), D +0.000; acharya_mrudula_113 eff – (missed w 0.0), D +0.000; taiwei_cui_100 eff – (missed w 0.0), D -0.013; visaria_keval_025 eff 0.00 (missed w 0.3), D +0.000; baskar_akilan_013 eff 0.00 (missed w 2.1), D +0.000; taiwei_cui_097 eff – (missed w 0.0), D +0.000; visaria_keval_036 eff – (missed w 0.0), D +0.000.

| scenario | N | P(efficacy ≥ 0.33) | P(D lower bound > −0.005) | P(L ≤ +0.05) | P(safety) | **P(efficacy and safety)** | median efficacy 95 % CI | share ≥ 4 benefiting | P(efficacy ≥ 0.33) unshifted |
|---|---|---|---|---|---|---|---|---|---|
| dev effect | 29 | 0.858 | 1.000 | 1.000 | 1.000 | **0.858** | [0.14, 0.63] (width 0.45) | 0.740 | 0.819 |
| dev effect | 39 | 0.889 | 1.000 | 1.000 | 1.000 | **0.889** | [0.21, 0.60] (width 0.38) | 0.917 | 0.868 |
| halved | 29 | 0.188 | 0.242 | 1.000 | 0.242 | **0.126** | [-0.08, 0.40] (width 0.45) | 0.740 | 0.819 |
| halved | 39 | 0.118 | 0.361 | 1.000 | 0.361 | **0.100** | [-0.02, 0.38] (width 0.38) | 0.917 | 0.868 |
| without 030 | 29 | 0.041 | 0.052 | 1.000 | 0.052 | **0.013** | [-0.14, 0.34] (width 0.45) | 0.740 | 0.819 |
| without 030 | 39 | 0.014 | 0.070 | 1.000 | 0.070 | **0.004** | [-0.07, 0.32] (width 0.38) | 0.917 | 0.868 |

## Reading (2026-11-15) — SUPERSEDED

Computed for the 29 / 39-image design (9 hand-picked + 20 / 30 screened). The owner then reported that the 40
hand-picked images are all the glossy images in the dataset (pool exhausted). The design was replaced by the 9-image
confirmation set (GLOSSY_PROTOCOL.md §0), which has descriptive criteria and no power claim. Kept for the record.

- P(efficacy ≥ 0.33 and safety) at N = 29 / 39:
  - dev effect: 0.86 / 0.89;
  - halved: 0.13 / 0.10;
  - without 030: 0.01 / 0.004.
- Efficacy on dev is 0.452. It is 0.169 without 030, which is below the 0.33 threshold.
