# Glossy test: power for the two-part primary (SM + H35-SB vs SM; thinned 30 px; main set)

Development data (12 glossy dev images, frozen labels). Method and flags: `glossy_power_2part.py` docstring (shift method; 2000 simulated sets, seed 1; inner image bootstrap 2000, seed 0).

Pairs (thinned main set): G i/b 194, m 372, L proxy (G m, lightness-like) 32.

| statistic | dev (12 images) | halved | without 030 (11 images) | criterion |
|---|---|---|---|---|
| (a) Δ recall, G i/b | +0.0956 | +0.0478 | +0.0303 | 95 % lower bound > 0 |
| (b1) Δ conf_long, all main-set m | +0.0078 | +0.0078 | +0.0088 | 95 % upper bound ≤ +0.01 |
| (b2) Δ conf_long, L m (proxy) | +0.0000 | +0.0000 | +0.0000 | point ≤ +0.05 |

Per image (thinned): Δ recall G i/b / Δ conf m / Δ conf L (weights G i/b, m, L):

| image | Δ recall G i/b | Δ conf m | Δ conf L | w G i/b | w m | w L |
|---|---|---|---|---|---|---|
| acharya_mrudula_072 | +0.000 | +0.000 | +0.000 | 16.9 | 7.7 | 0.4 |
| baskar_akilan_005 | +0.000 | +0.000 | – | 24.7 | 11.0 | 0.0 |
| adke_neel_037 | +0.000 | +0.000 | – | 0.6 | 29.5 | 0.0 |
| taiwei_cui_105 | +0.242 | +0.068 | – | 14.5 | 18.3 | 0.0 |
| baskar_akilan_030 | +0.165 | +0.000 | +0.000 | 108.6 | 25.5 | 3.2 |
| gade_surabhi_013 | +0.000 | +0.000 | +0.000 | 3.0 | 20.5 | 0.1 |
| acharya_mrudula_113 | – | +0.000 | +0.000 | 0.0 | 29.2 | 1.3 |
| taiwei_cui_100 | +0.000 | +0.051 | – | 3.7 | 11.1 | 0.0 |
| visaria_keval_025 | +0.000 | +0.000 | +0.000 | 15.9 | 31.2 | 7.1 |
| baskar_akilan_013 | +0.000 | +0.000 | – | 26.5 | 6.9 | 0.0 |
| taiwei_cui_097 | +0.000 | +0.000 | +0.000 | 9.8 | 23.2 | 9.1 |
| visaria_keval_036 | – | +0.000 | – | 0.0 | 16.8 | 0.0 |

Benefiting dev images (Δ recall G i/b > 0): taiwei_cui_105, baskar_akilan_030.

| scenario | N | P(a) | P(b1) conf | P(b2) L | P(b) | P(a and b) | share ≥ 4 benefiting | P(a and b and ≥ 4) | P(b), L by upper bound | P(a and b), L by upper bound | sets without L pairs | P(a) unshifted | (b1) margin for P(b1) = 0.8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev effect | 20 | 1.000 | 0.148 | 1.000 | 0.148 | **0.148** | 0.437 | 0.029 | 0.148 | 0.148 | 0.000 | 0.437 | +0.0234 |
| dev effect | 30 | 1.000 | 0.149 | 1.000 | 0.149 | **0.149** | 0.756 | 0.067 | 0.149 | 0.149 | 0.000 | 0.756 | +0.0200 |
| dev effect | 40 | 1.000 | 0.158 | 1.000 | 0.158 | **0.158** | 0.927 | 0.127 | 0.158 | 0.158 | 0.000 | 0.927 | +0.0183 |
| halved | 20 | 0.179 | 0.148 | 1.000 | 0.148 | **0.025** | 0.437 | 0.025 | 0.148 | 0.025 | 0.000 | 0.437 | +0.0234 |
| halved | 30 | 0.302 | 0.149 | 1.000 | 0.149 | **0.035** | 0.756 | 0.035 | 0.149 | 0.035 | 0.000 | 0.756 | +0.0200 |
| halved | 40 | 0.405 | 0.158 | 1.000 | 0.158 | **0.045** | 0.927 | 0.045 | 0.158 | 0.045 | 0.000 | 0.927 | +0.0183 |
| without 030 | 20 | 0.102 | 0.121 | 1.000 | 0.121 | **0.011** | 0.437 | 0.011 | 0.121 | 0.011 | 0.000 | 0.437 | +0.0244 |
| without 030 | 30 | 0.156 | 0.110 | 1.000 | 0.110 | **0.010** | 0.756 | 0.010 | 0.110 | 0.010 | 0.000 | 0.756 | +0.0210 |
| without 030 | 40 | 0.205 | 0.102 | 1.000 | 0.102 | **0.018** | 0.927 | 0.018 | 0.102 | 0.018 | 0.000 | 0.927 | +0.0193 |

## Reading (2026-11-15)

- **P(a and b) is at most 0.16 at every N and scenario; 0.01–0.05 under the halved and without-030 effects.**
- **(b1) binds.** The dev Δ conf_long on all main-set m pairs (+0.0078) sits just under the +0.01 margin.
  - It comes from two images: taiwei_cui_105 (+0.068) and taiwei_cui_100 (+0.051). Every other image is 0.
  - P(b1) is 0.10–0.16 and does not grow with N.
  - For P(b1) = 0.8 the margin would have to be about +0.018 to +0.024 (last column).
- **(b2) carries no information from dev.** The L proxy (G m pairs that are "lightness-like", 32 thinned pairs) shows
  Δ = 0 on every image, so P(b2) = 1.
  - The synthetic glossy lightness-only rate rose 0.593 → 0.679 (+0.086, above +0.05). The real L risk is therefore
    untested, not shown to be absent.
- **(a) depends on how many benefiting images are drawn.** Only 030 and 105 gain, and no image loses.
  - Unshifted, P(a) equals the share of sets with ≥ 4 benefiting images: with fewer, a bootstrap draw holding none is
    too likely and the lower bound is 0.
  - **[flag]** At the dev effect the shift is negative (−0.005 to −0.008, the ratio estimator's bias), which lifts every
    lower bound above 0. So P(a) = 1.000 there is an artefact; read the unshifted column (0.44 / 0.76 / 0.93).
- **Share with ≥ 4 benefiting images:** 0.44 / 0.76 / 0.93 at N = 20 / 30 / 40.
  - This is identical across scenarios, since the draws are shared and shifting moves no image.
  - **[flag]** "without 030" still draws 030 (shift method). With an 11-image pool, where only 105 benefits, the
    binomial share is 0.10 / 0.29 / 0.50.
