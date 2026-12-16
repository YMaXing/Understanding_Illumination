# Annotation status (reports/section4/annotation_status.py)

snapshot taken 2026-11-20T23:13:03-08:00 from metrics/annotations; newest source mtime: 2026-11-20 20:30:03.000000000 baskar_akilan_099.json

## Pairs: annotated / eligible (eligible = none of invalid, unsure, low_snr, low_contrast; test not scored)

| split | group | i | m | b | s_random | s_targeted | d:different/same | d:different/unsure | d:same/different | d:same/same | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | dev | 508 / 508 | 507 / 482 | 53 / 52 | 113 / 113 | 0 / 0 | 0 / 0 | 0 / 0 | 38 / 38 | 20 / 20 | 1239 / 1213 |
| train | glossy | 772 / 770 | 945 / 904 | 189 / 189 | 151 / 151 | 0 / 0 | 1 / 1 | 0 / 0 | 70 / 70 | 25 / 25 | 2153 / 2110 |
| train | draw54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| val | dev | 160 / 160 | 151 / 141 | 23 / 23 | 75 / 75 | 0 / 0 | 0 / 0 | 1 / 1 | 38 / 38 | 26 / 26 | 474 / 464 |
| val | glossy | 495 / 495 | 260 / 239 | 47 / 47 | 59 / 59 | 0 / 0 | 0 / 0 | 0 / 0 | 46 / 46 | 15 / 14 | 922 / 900 |
| val | draw54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| test | dev | 258 / – | 259 / – | 50 / – | 94 / – | 0 / – | 0 / – | 0 / – | 51 / – | 21 / – | 733 / – |
| test | glossy | 119 / – | 187 / – | 28 / – | 83 / – | 0 / – | 0 / – | 0 / – | 33 / – | 16 / – | 466 / – |
| test | draw54 | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – | 0 / – |

## Images with at least one pair (of all images in the cell)

| split | dev | glossy | draw54 |
|---|---|---|---|
| train | 15 / 15 | 13 / 13 | 0 / 32 |
| val | 5 / 5 | 4 / 4 | 0 / 11 |
| test | 5 / 5 | 4 / 4 | 0 / 11 |

## Per annotator (pair.annotator)

| group | annotator | images with pairs | pairs |
|---|---|---|---|
| dev | yueren | 25 | 2446 |
| glossy | yueren | 21 | 3541 |

Assignment (file field assigned_to): {('draw54', 'annotator_b'): 54, ('dev', 'yueren'): 25, ('glossy', 'yueren'): 21}

Images with pairs from more than one annotator: none

