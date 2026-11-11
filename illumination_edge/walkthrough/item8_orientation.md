# Queue item 8, extended: orientation-aware subtraction windows (descriptive)

Variant: step - material (radius 2) minus every raw-step pixel within k px of a material-edge pixel whose normal is < 20 deg from its own (k = 4 / 6 / 8). Recall cost = change in i+b recall vs the frozen radius 2. Unweighted / |s(4)|-weighted.

| subset | i/b | i+b recall | m | any-m confusion | boundary confusion | harmful zone | harmful strict | harmful weight |
|---|---|---|---|---|---|---|---|---|
| dev: all: radius 2 (frozen) | 454 | 0.833 / 0.885 | 417 | 0.453 / 0.538 | 0.254 / 0.307 | 0.122 / 0.150 | 0.134 / 0.173 | 0.211 / 0.269 |
| dev: all: + parallel within 4 px (recall cost -0.040 / -0.026) | 454 | 0.793 / 0.858 | 417 | 0.365 / 0.440 | 0.216 / 0.249 | 0.106 / 0.122 | 0.115 / 0.135 | 0.173 / 0.214 |
| dev: all: + parallel within 6 px (recall cost -0.064 / -0.049) | 454 | 0.769 / 0.835 | 417 | 0.305 / 0.365 | 0.201 / 0.233 | 0.096 / 0.111 | 0.106 / 0.125 | 0.149 / 0.186 |
| dev: all: + parallel within 8 px (recall cost -0.086 / -0.074) | 454 | 0.747 / 0.811 | 417 | 0.266 / 0.314 | 0.180 / 0.211 | 0.089 / 0.107 | 0.098 / 0.120 | 0.132 / 0.151 |
| dev: without 084: radius 2 (frozen) | 353 | 0.921 / 0.943 | 317 | 0.445 / 0.536 | 0.278 / 0.319 | 0.155 / 0.179 | 0.170 / 0.208 | 0.265 / 0.324 |
| dev: without 084: + parallel within 4 px (recall cost -0.011 / -0.010) | 353 | 0.909 / 0.933 | 317 | 0.375 / 0.443 | 0.230 / 0.248 | 0.132 / 0.143 | 0.145 / 0.160 | 0.215 / 0.254 |
| dev: without 084: + parallel within 6 px (recall cost -0.028 / -0.027) | 353 | 0.892 / 0.916 | 317 | 0.319 / 0.363 | 0.211 / 0.228 | 0.120 / 0.130 | 0.132 / 0.146 | 0.186 / 0.222 |
| dev: without 084: + parallel within 8 px (recall cost -0.054 / -0.054) | 353 | 0.867 / 0.888 | 317 | 0.287 / 0.321 | 0.196 / 0.215 | 0.110 / 0.124 | 0.123 / 0.141 | 0.164 / 0.179 |
| heldout: all: radius 2 (frozen) | 597 | 0.916 / 0.944 | 501 | 0.551 / 0.740 | 0.371 / 0.560 | 0.176 / 0.248 | 0.192 / 0.271 | 0.315 / 0.417 |
| heldout: all: + parallel within 4 px (recall cost -0.015 / -0.018) | 597 | 0.901 / 0.926 | 501 | 0.501 / 0.688 | 0.341 / 0.517 | 0.158 / 0.219 | 0.174 / 0.242 | 0.259 / 0.357 |
| heldout: all: + parallel within 6 px (recall cost -0.039 / -0.045) | 597 | 0.878 / 0.899 | 501 | 0.459 / 0.635 | 0.327 / 0.500 | 0.152 / 0.211 | 0.168 / 0.234 | 0.236 / 0.327 |
| heldout: all: + parallel within 8 px (recall cost -0.055 / -0.065) | 597 | 0.861 / 0.879 | 501 | 0.443 / 0.620 | 0.317 / 0.490 | 0.148 / 0.207 | 0.162 / 0.227 | 0.224 / 0.310 |
