# Glossy test: power for an alternative part (b') — non-inferiority on overall D(0.25) (not in the protocol)

SM + H35-SB vs SM; thinned 30 px; main set. (a) Δ recall G i/b, 95 % lower bound > 0 (unchanged). (b') overall weight-form D(0.25) (all main-set pairs), 95 % lower bound > −δ, AND the L point check ≤ +0.05 (unchanged). Method: `glossy_power_2part.py` docstring (shift method; 2000 simulated sets, seed 1; inner image bootstrap 2000, seed 0); the draws are those of `h35sb_power_2part.md`.

| quantity | dev (12 images) | halved | without 030 (11 images) |
|---|---|---|---|
| Δ recall, all main-set i/b | +0.0274 | +0.0137 | +0.0056 |
| Δ conf_long, all main-set m | +0.0078 | +0.0078 | +0.0088 |
| **overall D(0.25)** | **+0.0254** | **+0.0117** | **+0.0034** |

Per image: overall D(0.25) acharya_mrudula_072 +0.000, baskar_akilan_005 +0.000, adke_neel_037 +0.000, taiwei_cui_105 +0.012, baskar_akilan_030 +0.116, gade_surabhi_013 +0.000, acharya_mrudula_113 +0.000, taiwei_cui_100 -0.013, visaria_keval_025 +0.000, baskar_akilan_013 +0.000, taiwei_cui_097 +0.000, visaria_keval_036 +0.000.

| scenario | N | P(a) | P(b'), δ = 0.005 | P(a and b'), δ = 0.005 | P(b'), δ = 0.010 | P(a and b'), δ = 0.010 | P(D lower bound > −δ) alone, 0.005 / 0.010 |
|---|---|---|---|---|---|---|---|
| dev effect | 20 | 1.000 | 1.000 | **1.000** | 1.000 | **1.000** | 1.000 / 1.000 |
| dev effect | 30 | 1.000 | 1.000 | **1.000** | 1.000 | **1.000** | 1.000 / 1.000 |
| dev effect | 40 | 1.000 | 1.000 | **1.000** | 1.000 | **1.000** | 1.000 / 1.000 |
| halved | 20 | 0.179 | 0.102 | **0.102** | 0.271 | **0.174** | 0.102 / 0.271 |
| halved | 30 | 0.302 | 0.244 | **0.227** | 0.442 | **0.298** | 0.244 / 0.442 |
| halved | 40 | 0.405 | 0.358 | **0.325** | 0.593 | **0.405** | 0.358 / 0.593 |
| without 030 | 20 | 0.102 | 0.046 | **0.042** | 0.084 | **0.068** | 0.046 / 0.084 |
| without 030 | 30 | 0.156 | 0.051 | **0.051** | 0.152 | **0.115** | 0.051 / 0.152 |
| without 030 | 40 | 0.205 | 0.083 | **0.083** | 0.187 | **0.155** | 0.083 / 0.187 |

## Reading (2026-11-15)

- **(b′) is much less binding than (b1).** Overall D(0.25) carries the recall gain, so the +0.0078 confusion rise is
  offset rather than tested against its own +0.01 margin.
  - At the dev effect, P(b′) = 1.00 also unshifted: every simulated lower bound is ≥ −0.0054.
  - Under the halved effect, P(b′) is 0.10–0.36 (δ = 0.005) or 0.27–0.59 (δ = 0.010).
- **P(a and b′) is then limited by (a)**, especially at δ = 0.010 (0.17 / 0.30 / 0.41 halved, against P(a) 0.18 / 0.30
  / 0.41).
- **[flag]** At the dev effect, P(a and b′) = 1.00 inherits the shift artefact in P(a). Unshifted it is 0.44 / 0.76 /
  0.93 (δ = 0.005), the same as the share of sets with ≥ 4 benefiting images.
- **Without 030, overall D(0.25) is +0.0034** and P(a and b′) is ≤ 0.16 at every N and δ.
- (b′) admits net harm up to δ in D units. With λ = 0.25, a confusion rise of up to 4δ (+0.02 / +0.04) passes when
  there is no recall gain. Under (b1) the limit was +0.01.
