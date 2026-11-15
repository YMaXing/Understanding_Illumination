# Glossy test: power for the primary (SM + H35-SB vs SM, weight-form D(0.25) on main-set pairs; adopt if the 95 % lower bound > 0)

Development data (12 glossy dev images, frozen labels). Method: `glossy_power.py` docstring (shift method; 2000 simulated sets, seed 1; inner image bootstrap 2000, seed 0).

| measure | dev effect (12 images) | without baskar_akilan_030 | halved dev effect |
|---|---|---|---|
| thinned | +0.0254 | +0.0034 | +0.0127 |
| all pairs | +0.0371 | +0.0172 | +0.0186 |

| design | target effect | N = 20 | N = 30 | N = 40 |
|---|---|---|---|---|
| dev density, thinned (primary) | halved dev effect (+0.0127) | 0.081 | 0.133 | 0.168 |
| dev density, thinned (primary) | without 030 (+0.0034) | 0.021 | 0.022 | 0.028 |
| dev density, all pairs (secondary) | halved dev effect (+0.0186) | 0.184 | 0.282 | 0.370 |
| dev density, all pairs (secondary) | without 030 (+0.0172) | 0.155 | 0.242 | 0.319 |
| 15 i + 15 m per image (from the thinned pool) | halved dev effect (+0.0127) | 0.117 | 0.232 | 0.336 |
| 15 i + 15 m per image (from the thinned pool) | without 030 (+0.0034) | 0.013 | 0.013 | 0.025 |

Mean pairs per image (main set): thinned 79, all 112; 15 + 15 design about 34.
