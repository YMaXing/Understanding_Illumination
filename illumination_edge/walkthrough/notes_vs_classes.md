# Review notes vs computed classes

Notes file: `illumination_edge/outputs/failure_review/dev/failure_review_notes_dev.csv` (7 notes).

| set | image | t | type | computed class | flags | your tags | note |
|---|---|---|---|---|---|---|---|
| dev | taiwei_cui_070 | 1794176887209 | i | R-THIN | R-THIN, R-OFFSET | OFFSET, THIN | THIN, OFFSET |
| dev | taiwei_cui_070 | 1794179119792 | b | R-THIN | R-THIN, R-OFFSET | OFFSET, THIN | THIN, OFFSET |
| dev | taiwei_cui_070 | 1794179092305 | i | R-THIN | R-THIN, R-OFFSET | OFFSET, THIN | THIN, OFFSET |
| dev | taiwei_cui_070 | 1794165809557 | m | P-DARK | P-DARK, P-LATENT |  | An object outline (depth edge plus a lightness-only material change) inside the alley shadow. Both sides get ambient lig |
| dev | taiwei_cui_070 | 1794165862685 | m | P-COLOURBLIND | P-COLOURBLIND |  | A lightness-only material boundary in the most neutral-ISD image of the set (ISD 2.4° from neutral). Here the direction  |
| dev | taiwei_cui_070 | 1794165859549 | m | P-COLOURBLIND | P-COLOURBLIND, P-LATENT |  | Same lightness-blind case. The tool calls it harmless only because the step detection is 2.5 px off and geometry covers  |
| dev | taiwei_cui_075 | 1794166338440 | i | R-ADD | R-ADD, R-OFFSET | GLOSS, OFFSET | GLOSS, OFFSET |

## Tags x computed primary class

| tag | R-ADD | R-THIN | R-OFFSET | R-COINC | R-ISD | R-WEAK | P-SAT | P-PATCH | P-FAR | P-SEAM | P-COLOURBLIND | P-DARK | P-GATING | P-OFFSET | unclassified / needs review |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (no tag) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 0 |
| GLOSS | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OFFSET | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| THIN | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
