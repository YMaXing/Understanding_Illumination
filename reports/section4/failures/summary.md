# Default-detector failures, dev_v2 train/val images (reports/section4/failure_summary.py)

Images (9): taiwei_cui_070, taiwei_cui_075, taiwei_cui_076, taiwei_cui_079, taiwei_cui_080, taiwei_cui_082, taiwei_cui_083, taiwei_cui_088, taiwei_cui_090; pairs 670; excluded: {'test-split pairs (taiwei_cui_084)': 201}

Default (h29_h35sb) failures: 162 (recall misses 30, m confused 132); step_minus_material: recall misses 28, m confused 141

Flips default vs step_minus_material: {'fixed': 10, 'broken': 3}

| category | recall misses | m confused | total | taxonomy classes (n) | examples |
|---|---|---|---|---|---|
| thin shadows | 12 | 0 | 12 | R-THIN 12 | taiwei_cui_070 t=1794176887209 (i, R-THIN); taiwei_cui_070 t=1794179119792 (b, R-THIN) |
| glossy/specular | 1 | 0 | 1 | R-ADD 1 | taiwei_cui_075 t=1794166338440 (i, R-ADD) |
| lightness-only material boundaries | 0 | 26 | 26 | P-COLOURBLIND 26 | taiwei_cui_079 t=1794171717869 (m, P-COLOURBLIND); taiwei_cui_088 t=1794170321786 (m, P-COLOURBLIND) |
| material edge missed by material detector, caught by step | 0 | 19 | 19 | P-GATING 11, P-OFFSET 6, P-SCALE? 2 | taiwei_cui_075 t=1794171635191 (m, P-OFFSET); taiwei_cui_075 t=1794171638908 (m, P-GATING) |
| narrow geometric seams | 0 | 33 | 33 | P-SEAM 33 | taiwei_cui_075 t=1794171649570 (m, P-SEAM); taiwei_cui_088 t=1794170702764 (m, P-SEAM) |
| other | 17 | 54 | 71 | P-PATCH 15, P-FAR 12, P-DARK 10, R-COINC 9, unclassified / needs review 7, P-PARALLEL 4, P-SAT 3, R-ISD 3, new under default 3, P-REMOTE 2, R-SAT 1, R-WEAK 1, R-OFFSET 1 | taiwei_cui_083 t=1794169203876 (b, R-SAT); taiwei_cui_075 t=1794171615774 (m, P-SAT) |

Fixed by default (type, class): {('m', 'P-PATCH'): 1, ('m', 'P-GATING'): 5, ('m', 'P-OFFSET'): 1, ('m', 'P-SEAM'): 1, ('m', 'P-FAR'): 2}

Broken by default: ['taiwei_cui_079 t=1794167152646 (i, recall)', 'taiwei_cui_079 t=1794167177831 (i, recall)', 'taiwei_cui_080 t=1794167698017 (m, precision)']

