# Glossy confirmation set: result (GLOSSY_PROTOCOL.md §0; H29 + H35-SB vs H29)

Frozen labels `glossy_confirm/frozen/pairs_2026-11-16T05-27-35.json` (SHA-256 46b0a9645b8600cf…, re-checked with the strata). Frozen arms (manifests checked; base arm = frozen detector on all 14 images: True). Sky rule: 1 pairs dropped. Main set 1450 pairs; thinned (30 px) 876. Definitions: `glossy_confirm_score.py` docstring.

## Outcome label: **failed (new confusion on 2 G m / L pair(s); released pixels on metal (B images); efficacy 0.086 < 0.23)**

Sensitivity line (without visaria_keval_042, the image with the largest |s(4)|-weighted share of thinned main-set G i/b weight, 63%): **failed (new confusion on 2 G m / L pair(s); released pixels on metal (B images); efficacy 0.103 < 0.23)**.

| criterion | value | rule | pass |
|---|---|---|---|
| efficacy (share of H29-missed G i/b weight recovered) | 0.086 (CI 0.000–0.199); 1 of 13 missed pairs, missed weight 13.7 | ≥ 0.23, evaluable with ≥ 5 missed pairs | no |
| safety 1: new confusion on G m / L pairs (main set, all pairs) | 2 | 0 | no |
| safety 2: overall D(0.25), thinned main set | -0.0007 [-0.0077, +0.0051] (Δ recall +0.0019, Δ conf_long +0.0106) | ≥ -0.005 | yes |
| safety 3: released pixels on metal (5 B images) | owner's crop check | none | no |
| L pairs (thinned; part of safety 1) | 12 pairs; Δ conf_long 0.178; new confusions 1 | – | – |

i/b pairs relaxed by H29 but not by H29 + H35-SB: 0 (H35-SB only removes material).

## Per image (thinned main set; H29 + H35-SB vs H29)

| image | G i/b missed by H29 (pairs / weight) | recovered (pairs) | efficacy | Δ recall (i/b) | Δ conf_long (m) | D(0.25) | new G m confusions (all pairs) | released material px |
|---|---|---|---|---|---|---|---|---|
| acharya_mrudula_048 | 3 / 2.8 | 0 | 0.000 | +0.000 | +0.083 | -0.021 | 2 | 698 |
| acharya_mrudula_076 | 4 / 4.5 | 1 | 0.259 | +0.014 | +0.000 | +0.014 | 0 | 179 |
| adke_neel_006 | 2 / 0.7 | 0 | 0.000 | +0.000 | +0.000 | +0.000 | 0 | 275 |
| adke_neel_007 | 0 / 0.0 | 0 | – | +0.000 | +0.000 | +0.000 | 0 | 215 |
| amir_adnan_044 | 1 / 2.7 | 0 | 0.000 | +0.000 | +0.000 | +0.000 | 0 | 167 |
| taiwei_cui_089 | 0 / 0.0 | 0 | – | +0.000 | +0.000 | +0.000 | 0 | 128 |
| visaria_keval_042 (dominant) | 2 / 2.3 | 0 | 0.000 | +0.000 | +0.000 | +0.000 | 0 | 39 |
| visaria_keval_069 | 1 / 0.7 | 0 | 0.000 | +0.000 | +0.000 | +0.000 | 0 | 485 |
| visaria_keval_094 | 0 / 0.0 | 0 | – | +0.000 | +0.000 | +0.000 | 0 | 445 |

## Sensitivity line: without visaria_keval_042

- efficacy 0.103 (CI 0.000–0.225); 1 of 11 missed pairs (evaluable);
- new G m / L confusions 2; overall D(0.25) -0.0002 [-0.0083, +0.0067];
- label: **failed (new confusion on 2 G m / L pair(s); released pixels on metal (B images); efficacy 0.103 < 0.23)**.

## Reported, no role in the label

| comparison / set | efficacy (missed pairs) | new G m confusions | D(0.25) [CI] | D(0.5) [CI] |
|---|---|---|---|---|
| H29 + H35-SB vs H29, thinned (primary) | 0.086 (13) | 2 | -0.0007 [-0.0077, +0.0051] | -0.0034 [-0.0158, +0.0048] |
| H29 + H35-SB vs H29, all pairs | 0.114 (19) | 2 | +0.0008 [-0.0050, +0.0071] | -0.0008 [-0.0100, +0.0068] |
| SM + H35-SB vs SM, thinned | 0.000 (11) | 2 | -0.0026 [-0.0084, +0.0000] | -0.0053 [-0.0167, +0.0000] |

Glass-over-backing stratum (8 pairs, all): i/b relaxed H29 3 / 6, H29 + H35-SB 3 / 6; m confused (long) H29 0, H29 + H35-SB 0.

## Newly confused G m / L pairs (main set, all pairs)

- acharya_mrudula_048 t=1794790714960 (L), |s(4)| 1.16, thinned-in
- acharya_mrudula_048 t=1794790852717, |s(4)| 1.31, thinned-in
- crops: `outputs/glossy_confirm_run/lists/newly_confused.html`
