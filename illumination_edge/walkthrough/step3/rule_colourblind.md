# P-COLOURBLIND soft rule on top of candidate 1 (dev v2; descriptive what-if)

Held-out protected. Definitions: `walkthrough_rule.py` docstring. |s(4)|-weighted. Centre-rule quantities use the effective detections (m >= 0.5); weight-based ones use w_illum. Frozen check: ok.

## (a) s_img estimates per image (log along-ISD step)

| image | oracle (i pairs) | per-pixel oracle (i zones) | P-COLOURBLIND zones (per pixel) | shadow-like contours | 75th | 90th | 95th pct (all long contours) | long contours: all / ISD-consistent / + texture-equal / + reference |
|---|---|---|---|---|---|---|---|---|
| 070 | 3.33 | 2.55 | 0.93 | 1.33 | 2.03 | 3.13 | 3.38 | 81 / 54 / 27 / 26 |
| 075 | 3.22 | 2.82 | 2.17 | 1.68 | 2.56 | 3.54 | 3.95 | 274 / 149 / 67 / 57 |
| 076 | 3.12 | 3.03 | 0.92 | 1.89 | 2.42 | 3.55 | 4.46 | 259 / 156 / 67 / 65 |
| 079 | 2.97 | 2.88 | 1.40 | 2.31 | 2.19 | 2.99 | 3.41 | 302 / 67 / 37 / 33 |
| 080 | 2.96 | 2.37 | 0.59 | 2.89 | 2.44 | 3.26 | 3.56 | 391 / 81 / 44 / 41 |
| 082 | 2.34 | 1.89 | nan | 1.79 | 2.31 | 3.34 | 3.80 | 243 / 182 / 90 / 85 |
| 083 | 2.58 | 2.04 | 1.25 | 1.65 | 2.11 | 2.80 | 3.11 | 203 / 143 / 87 / 80 |
| 084 | 3.31 | 3.57 | nan | 1.91 | 2.39 | 3.58 | 3.75 | 156 / 57 / 40 / 35 |
| 088 | 2.85 | 2.41 | 1.40 | 1.10 | 2.23 | 2.98 | 3.18 | 123 / 95 / 70 / 70 |
| 090 | 3.50 | 3.25 | nan | 2.68 | 2.81 | 3.42 | 3.62 | 229 / 129 / 54 / 51 |

Ratio to the per-pixel oracle, median [min, max] over images: shadow 0.71 [0.46, 1.22]; q75 0.89 [0.67, 1.22]; q90 1.23 [1.00, 1.76]; q95 1.36 [1.05, 2.01].
Pairs (with a detection in the zone) whose zone has a bright-band detection pixel (rule c): det: i 11 / 345 (thin 1 / 41); P-COLOURBLIND 0 / 23 (thin 0 / 3); profile: i 16 / 345 (thin 5 / 41); P-COLOURBLIND 3 / 23 (thin 2 / 3).

## dev (10)

Total (each row's own values; Δ vs candidate 1 for weight harm and non-thin weight-relaxed recall in brackets):

| variant | non-thin recall: centre (eff.) / weight-relaxed | thin recall: centre / weight | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted |
|---|---|---|---|---|---|
| frozen (2/1) | 0.935 / 0.940 | 0.599 / 0.715 | 0.538 | 0.150 / 0.173 / 0.269 | 0.223 / 0.230 / 0.389 |
| candidate 1 | 0.932 / 0.935 | 0.582 / 0.656 | 0.451 | 0.130 / 0.153 / 0.187 | 0.175 / 0.183 / 0.243 |
| C1 + rule: s_img shadow, tau 0.3 [Δ harm_w -0.127, Δ rec_w non-thin -0.388] | 0.561 / 0.547 | 0.262 / 0.277 | 0.190 | 0.056 / 0.062 / 0.060 | 0.083 / 0.086 / 0.091 |
| C1 + rule: s_img shadow, tau 0.3, + polarity (det) [Δ harm_w -0.127, Δ rec_w non-thin -0.396] | 0.552 / 0.538 | 0.247 / 0.277 | 0.186 | 0.056 / 0.062 / 0.060 | 0.083 / 0.086 / 0.090 |
| C1 + rule: s_img shadow, tau 0.3, + polarity (profile) [Δ harm_w -0.134, Δ rec_w non-thin -0.396] | 0.553 / 0.539 | 0.250 / 0.264 | 0.167 | 0.049 / 0.055 / 0.053 | 0.070 / 0.073 / 0.078 |
| C1 + rule: s_img shadow, tau 0.5 [Δ harm_w -0.082, Δ rec_w non-thin -0.256] | 0.689 / 0.678 | 0.350 / 0.377 | 0.270 | 0.077 / 0.083 / 0.105 | 0.104 / 0.110 / 0.146 |
| C1 + rule: s_img shadow, tau 0.5, + polarity (det) [Δ harm_w -0.086, Δ rec_w non-thin -0.272] | 0.679 / 0.663 | 0.335 / 0.377 | 0.263 | 0.077 / 0.083 / 0.101 | 0.104 / 0.110 / 0.140 |
| C1 + rule: s_img shadow, tau 0.5, + polarity (profile) [Δ harm_w -0.093, Δ rec_w non-thin -0.266] | 0.679 / 0.668 | 0.343 / 0.361 | 0.244 | 0.070 / 0.076 / 0.094 | 0.091 / 0.097 / 0.128 |
| C1 + rule: s_img shadow, tau 0.7 [Δ harm_w -0.057, Δ rec_w non-thin -0.085] | 0.858 / 0.850 | 0.536 / 0.570 | 0.349 | 0.104 / 0.110 / 0.131 | 0.132 / 0.137 / 0.175 |
| C1 + rule: s_img shadow, tau 0.7, + polarity (det) [Δ harm_w -0.057, Δ rec_w non-thin -0.100] | 0.848 / 0.834 | 0.536 / 0.570 | 0.343 | 0.104 / 0.110 / 0.131 | 0.132 / 0.137 / 0.174 |
| C1 + rule: s_img shadow, tau 0.7, + polarity (profile) [Δ harm_w -0.068, Δ rec_w non-thin -0.095] | 0.848 / 0.840 | 0.530 / 0.554 | 0.317 | 0.093 / 0.099 / 0.119 | 0.115 / 0.120 / 0.157 |
| C1 + rule: s_img q75, tau 0.5 [Δ harm_w -0.089, Δ rec_w non-thin -0.031] | 0.903 / 0.903 | 0.534 / 0.574 | 0.261 | 0.082 / 0.098 / 0.098 | 0.119 / 0.124 / 0.129 |
| C1 + rule: s_img q75, tau 0.5, + polarity (det) [Δ harm_w -0.089, Δ rec_w non-thin -0.047] | 0.891 / 0.888 | 0.519 / 0.574 | 0.255 | 0.082 / 0.098 / 0.098 | 0.119 / 0.124 / 0.128 |
| C1 + rule: s_img q75, tau 0.5, + polarity (profile) [Δ harm_w -0.104, Δ rec_w non-thin -0.041] | 0.892 / 0.893 | 0.527 / 0.558 | 0.232 | 0.071 / 0.087 / 0.083 | 0.102 / 0.107 / 0.108 |
| C1 + rule: s_img q90, tau 0.5 [Δ harm_w -0.109, Δ rec_w non-thin -0.125] | 0.811 / 0.809 | 0.486 / 0.524 | 0.175 | 0.057 / 0.075 / 0.079 | 0.075 / 0.078 / 0.081 |
| C1 + rule: s_img q90, tau 0.5, + polarity (det) [Δ harm_w -0.109, Δ rec_w non-thin -0.137] | 0.798 / 0.797 | 0.471 / 0.524 | 0.171 | 0.057 / 0.075 / 0.079 | 0.075 / 0.078 / 0.081 |
| C1 + rule: s_img q90, tau 0.5, + polarity (profile) [Δ harm_w -0.127, Δ rec_w non-thin -0.132] | 0.804 / 0.802 | 0.479 / 0.496 | 0.150 | 0.048 / 0.060 / 0.060 | 0.057 / 0.060 / 0.060 |
| C1 + rule: s_img q95, tau 0.5 [Δ harm_w -0.122, Δ rec_w non-thin -0.153] | 0.780 / 0.781 | 0.427 / 0.495 | 0.152 | 0.037 / 0.055 / 0.065 | 0.052 / 0.055 / 0.065 |
| C1 + rule: s_img q95, tau 0.5, + polarity (det) [Δ harm_w -0.122, Δ rec_w non-thin -0.165] | 0.767 / 0.769 | 0.412 / 0.483 | 0.147 | 0.037 / 0.055 / 0.065 | 0.052 / 0.055 / 0.065 |
| C1 + rule: s_img q95, tau 0.5, + polarity (profile) [Δ harm_w -0.141, Δ rec_w non-thin -0.160] | 0.773 / 0.774 | 0.421 / 0.479 | 0.130 | 0.027 / 0.040 / 0.046 | 0.037 / 0.040 / 0.046 |

Recall cost by i-pair |dpar| (pair-level along-ISD step; weight-relaxed recall, |s|-weighted). Polarity (det) columns are in the JSON; they only add cost.

| \|dpar\| bin | i pairs | candidate 1 | shadow, tau 0.3 | shadow, tau 0.3, + polarity (profile) | shadow, tau 0.5 | shadow, tau 0.5, + polarity (profile) | shadow, tau 0.7 | shadow, tau 0.7, + polarity (profile) | q75, tau 0.5 | q90, tau 0.5 | q95, tau 0.5 | q75, tau 0.5, + polarity (profile) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0–1 | 4 | 0.698 | 0.000 | 0.000 | 0.000 | 0.000 | 0.445 | 0.445 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1–2 | 46 | 0.893 | 0.544 | 0.489 | 0.711 | 0.671 | 0.804 | 0.764 | 0.560 | 0.131 | 0.078 | 0.520 |
| 2–3 | 161 | 0.903 | 0.567 | 0.549 | 0.751 | 0.729 | 0.845 | 0.823 | 0.889 | 0.696 | 0.621 | 0.867 |
| 3–4 | 200 | 0.920 | 0.503 | 0.503 | 0.598 | 0.595 | 0.851 | 0.848 | 0.918 | 0.902 | 0.898 | 0.914 |
| 4–∞ | 15 | 1.000 | 0.324 | 0.324 | 0.543 | 0.543 | 0.673 | 0.673 | 0.893 | 0.923 | 0.923 | 0.893 |

Harmful confusions per class, zone (effective) / weight:

| class | confusions | frozen (2/1) | candidate 1 | tau 0.3 | tau 0.3, + polarity (profile) | tau 0.5 | tau 0.5, + polarity (profile) | tau 0.7 | tau 0.7, + polarity (profile) | C1 + rule: s_img q75, tau 0.5 | C1 + rule: s_img q75, tau 0.5, + polarity (profile) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P-SAT | 3 | 1 / 3 | 1 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 2 |
| P-PATCH | 32 | 0 / 6 | 0 / 3 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 1 | 0 / 1 |
| P-REMOTE | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| P-FAR | 20 | 1 / 3 | 1 / 2 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| P-SEAM | 41 | 16 / 23 | 14 / 16 | 8 / 8 | 8 / 8 | 11 / 12 | 11 / 12 | 12 / 13 | 12 / 13 | 10 / 11 | 10 / 11 |
| P-COLOURBLIND | 26 | 16 / 19 | 16 / 19 | 6 / 6 | 3 / 3 | 10 / 10 | 7 / 8 | 14 / 15 | 11 / 13 | 5 / 5 | 2 / 2 |
| P-DARK | 11 | 3 / 4 | 3 / 4 | 1 / 1 | 1 / 1 | 1 / 3 | 1 / 2 | 2 / 3 | 2 / 2 | 1 / 2 | 1 / 1 |
| P-GATING | 22 | 7 / 8 | 4 / 5 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 | 3 / 4 | 3 / 4 | 2 / 3 | 2 / 3 |
| P-SCALE? | 3 | 2 / 3 | 2 / 3 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 1 / 2 | 0 / 2 | 1 / 1 | 0 / 0 |
| P-OFFSET | 16 | 4 / 4 | 4 / 4 | 2 / 2 | 2 / 2 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 2 | 3 / 2 |
| P-PARALLEL | 6 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| unclassified / needs review | 7 | 1 / 4 | 1 / 2 | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 |

## dev without 084

Total (each row's own values; Δ vs candidate 1 for weight harm and non-thin weight-relaxed recall in brackets):

| variant | non-thin recall: centre (eff.) / weight-relaxed | thin recall: centre / weight | any-m confusion | harm now: zone / strict / weight | harm if Laplacian restricted |
|---|---|---|---|---|---|
| frozen (2/1) | 0.955 / 0.961 | 0.787 / 0.910 | 0.536 | 0.179 / 0.208 / 0.324 | 0.239 / 0.246 / 0.427 |
| candidate 1 | 0.952 / 0.955 | 0.787 / 0.865 | 0.481 | 0.153 / 0.182 / 0.225 | 0.199 / 0.205 / 0.276 |
| C1 + rule: s_img shadow, tau 0.3 [Δ harm_w -0.150, Δ rec_w non-thin -0.366] | 0.605 / 0.589 | 0.479 / 0.423 | 0.197 | 0.070 / 0.078 / 0.075 | 0.094 / 0.097 / 0.103 |
| C1 + rule: s_img shadow, tau 0.3, + polarity (det) [Δ harm_w -0.150, Δ rec_w non-thin -0.376] | 0.594 / 0.579 | 0.441 / 0.423 | 0.192 | 0.070 / 0.078 / 0.075 | 0.094 / 0.097 / 0.101 |
| C1 + rule: s_img shadow, tau 0.3, + polarity (profile) [Δ harm_w -0.158, Δ rec_w non-thin -0.375] | 0.595 / 0.579 | 0.446 / 0.390 | 0.186 | 0.061 / 0.069 / 0.066 | 0.085 / 0.088 / 0.094 |
| C1 + rule: s_img shadow, tau 0.5 [Δ harm_w -0.103, Δ rec_w non-thin -0.218] | 0.749 / 0.737 | 0.633 / 0.610 | 0.284 | 0.096 / 0.104 / 0.122 | 0.120 / 0.127 / 0.160 |
| C1 + rule: s_img shadow, tau 0.5, + polarity (det) [Δ harm_w -0.103, Δ rec_w non-thin -0.236] | 0.737 / 0.719 | 0.595 / 0.610 | 0.277 | 0.096 / 0.104 / 0.122 | 0.120 / 0.127 / 0.159 |
| C1 + rule: s_img shadow, tau 0.5, + polarity (profile) [Δ harm_w -0.117, Δ rec_w non-thin -0.230] | 0.737 / 0.725 | 0.616 / 0.569 | 0.268 | 0.087 / 0.095 / 0.107 | 0.111 / 0.118 / 0.145 |
| C1 + rule: s_img shadow, tau 0.7 [Δ harm_w -0.071, Δ rec_w non-thin -0.097] | 0.867 / 0.858 | 0.670 / 0.664 | 0.368 | 0.121 / 0.129 / 0.154 | 0.144 / 0.151 / 0.194 |
| C1 + rule: s_img shadow, tau 0.7, + polarity (det) [Δ harm_w -0.071, Δ rec_w non-thin -0.114] | 0.856 / 0.841 | 0.670 / 0.664 | 0.362 | 0.121 / 0.129 / 0.154 | 0.144 / 0.151 / 0.193 |
| C1 + rule: s_img shadow, tau 0.7, + polarity (profile) [Δ harm_w -0.086, Δ rec_w non-thin -0.108] | 0.856 / 0.847 | 0.653 / 0.623 | 0.347 | 0.112 / 0.120 / 0.139 | 0.135 / 0.142 / 0.179 |
| C1 + rule: s_img q75, tau 0.5 [Δ harm_w -0.107, Δ rec_w non-thin -0.036] | 0.918 / 0.919 | 0.663 / 0.689 | 0.278 | 0.098 / 0.118 / 0.118 | 0.134 / 0.140 / 0.146 |
| C1 + rule: s_img q75, tau 0.5, + polarity (det) [Δ harm_w -0.107, Δ rec_w non-thin -0.053] | 0.906 / 0.902 | 0.625 / 0.689 | 0.271 | 0.098 / 0.118 / 0.118 | 0.134 / 0.140 / 0.144 |
| C1 + rule: s_img q75, tau 0.5, + polarity (profile) [Δ harm_w -0.121, Δ rec_w non-thin -0.047] | 0.907 / 0.908 | 0.647 / 0.648 | 0.259 | 0.089 / 0.109 / 0.104 | 0.125 / 0.131 / 0.132 |
| C1 + rule: s_img q90, tau 0.5 [Δ harm_w -0.131, Δ rec_w non-thin -0.124] | 0.829 / 0.831 | 0.557 / 0.614 | 0.203 | 0.067 / 0.090 / 0.094 | 0.086 / 0.090 / 0.094 |
| C1 + rule: s_img q90, tau 0.5, + polarity (det) [Δ harm_w -0.131, Δ rec_w non-thin -0.138] | 0.815 / 0.817 | 0.519 / 0.614 | 0.198 | 0.067 / 0.090 / 0.094 | 0.086 / 0.090 / 0.094 |
| C1 + rule: s_img q90, tau 0.5, + polarity (profile) [Δ harm_w -0.150, Δ rec_w non-thin -0.132] | 0.821 / 0.823 | 0.541 / 0.542 | 0.179 | 0.060 / 0.076 / 0.075 | 0.072 / 0.076 / 0.075 |
| C1 + rule: s_img q95, tau 0.5 [Δ harm_w -0.148, Δ rec_w non-thin -0.156] | 0.797 / 0.799 | 0.446 / 0.558 | 0.178 | 0.041 / 0.064 / 0.076 | 0.060 / 0.064 / 0.076 |
| C1 + rule: s_img q95, tau 0.5, + polarity (det) [Δ harm_w -0.148, Δ rec_w non-thin -0.170] | 0.782 / 0.785 | 0.408 / 0.528 | 0.172 | 0.041 / 0.064 / 0.076 | 0.060 / 0.064 / 0.076 |
| C1 + rule: s_img q95, tau 0.5, + polarity (profile) [Δ harm_w -0.167, Δ rec_w non-thin -0.164] | 0.789 / 0.791 | 0.430 / 0.517 | 0.153 | 0.034 / 0.050 / 0.058 | 0.046 / 0.050 / 0.058 |

Recall cost by i-pair |dpar| (pair-level along-ISD step; weight-relaxed recall, |s|-weighted). Polarity (det) columns are in the JSON; they only add cost.

| \|dpar\| bin | i pairs | candidate 1 | shadow, tau 0.3 | shadow, tau 0.3, + polarity (profile) | shadow, tau 0.5 | shadow, tau 0.5, + polarity (profile) | shadow, tau 0.7 | shadow, tau 0.7, + polarity (profile) | q75, tau 0.5 | q90, tau 0.5 | q95, tau 0.5 | q75, tau 0.5, + polarity (profile) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0–1 | 4 | 0.698 | 0.000 | 0.000 | 0.000 | 0.000 | 0.445 | 0.445 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1–2 | 46 | 0.893 | 0.544 | 0.489 | 0.711 | 0.671 | 0.804 | 0.764 | 0.560 | 0.131 | 0.078 | 0.520 |
| 2–3 | 136 | 0.969 | 0.584 | 0.564 | 0.795 | 0.770 | 0.904 | 0.878 | 0.956 | 0.784 | 0.703 | 0.931 |
| 3–4 | 130 | 0.996 | 0.642 | 0.642 | 0.758 | 0.753 | 0.906 | 0.901 | 0.996 | 0.984 | 0.978 | 0.991 |
| 4–∞ | 13 | 1.000 | 0.373 | 0.373 | 0.624 | 0.624 | 0.624 | 0.624 | 0.878 | 0.912 | 0.912 | 0.878 |

Harmful confusions per class, zone (effective) / weight:

| class | confusions | frozen (2/1) | candidate 1 | tau 0.3 | tau 0.3, + polarity (profile) | tau 0.5 | tau 0.5, + polarity (profile) | tau 0.7 | tau 0.7, + polarity (profile) | C1 + rule: s_img q75, tau 0.5 | C1 + rule: s_img q75, tau 0.5, + polarity (profile) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P-SAT | 3 | 1 / 3 | 1 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 2 |
| P-PATCH | 16 | 0 / 5 | 0 / 3 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 1 | 0 / 1 |
| P-REMOTE | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| P-FAR | 14 | 1 / 3 | 1 / 2 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 | 1 / 2 |
| P-SEAM | 34 | 16 / 23 | 14 / 16 | 8 / 8 | 8 / 8 | 11 / 12 | 11 / 12 | 12 / 13 | 12 / 13 | 10 / 11 | 10 / 11 |
| P-COLOURBLIND | 26 | 16 / 19 | 16 / 19 | 6 / 6 | 3 / 3 | 10 / 10 | 7 / 8 | 14 / 15 | 11 / 13 | 5 / 5 | 2 / 2 |
| P-DARK | 10 | 2 / 3 | 2 / 3 | 1 / 1 | 1 / 1 | 1 / 2 | 1 / 1 | 1 / 2 | 1 / 1 | 1 / 2 | 1 / 1 |
| P-GATING | 16 | 7 / 8 | 4 / 5 | 2 / 3 | 2 / 3 | 2 / 3 | 2 / 3 | 3 / 4 | 3 / 4 | 2 / 3 | 2 / 3 |
| P-SCALE? | 2 | 1 / 2 | 1 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |
| P-OFFSET | 7 | 4 / 4 | 4 / 4 | 2 / 2 | 2 / 2 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 2 | 3 / 2 |
| P-PARALLEL | 4 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| unclassified / needs review | 7 | 1 / 4 | 1 / 2 | 0 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 |


## Reading (2026-11-11; dev only, descriptive)

- **(a) s_img.**
  - **Shadow-like estimate:** it undershoots, at 0.71 of the per-pixel oracle (range 0.46–1.22). Its three filters keep
    many weak, ISD-consistent contours (soft shading, low-contrast shadows).
  - **75th percentile:** the closest, at 0.89 (0.67–1.22).
  - **90th percentile:** overshoots on this per-pixel scale (1.23). The 2–5 px window steps read about 15% below the
    pair-level step (oracle column 2 vs 3), so H27's pair-scale ratio (1.08) does not carry over.
- **(b) Shadow estimate:** too costly at every τ. At τ 0.5 it costs −0.256 non-thin weight recall for −0.082 weight
  harm. The loss spans every |dpar| bin, including 3–4 and > 4: a low s_img penalises strong true shadows.
- **(b) 75th percentile, τ 0.5** (picked post hoc on dev; needs validation):
  - **Trade:** −0.031 non-thin weight recall (−0.036 without 084) for −0.089 weight harm (−0.107). Harm goes
    0.187 → 0.098 now and 0.243 → 0.129 with the Laplacian restricted.
  - **P-COLOURBLIND:** harmful (weight rule) 19 → 5.
  - **Cost location:** weak shadows (1–2 bin, 0.893 → 0.560) and thin recall (weight 0.656 → 0.574).
  - **Not P-COLOURBLIND-specific.** P-SEAM goes 16 → 11 and P-GATING 5 → 3: the rule acts as a step-magnitude gate.
- **(c) Polarity.**
  - **Detection-pair form** (opposite-polarity detection within 8 px): marks 0 / 23 P-COLOURBLIND zones and 11 i
    pairs. Pure cost; drop.
  - **Profile form** (H31's pair test at each pixel): P-COLOURBLIND 3 / 23 (thin 2 / 3), i 16 / 345 (thin 5 / 41). On
    q75 it adds −0.015 weight harm for −0.010 non-thin recall and −0.016 thin weight recall. Only 3 thin colour-blind
    pairs on dev: too few to judge.
- **Borderline (flagged).** A soft rule leaves detections in place, so the centre-rule, any-m, zone and strict figures
  use the "effective" detections (m ≥ 0.5). The weight-based figures need no such choice. Lean: keep m ≥ 0.5 for the
  centre-rule view and read the weight-based figures as primary.
