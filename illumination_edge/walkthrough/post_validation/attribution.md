# Candidate 1 on the 15: attribution by component and class

**EXPLORATORY, POST-VALIDATION.** The validation (VALIDATION_PROTOCOL.md) is USED: (a) not adopted. Nothing here changes that outcome or any frozen variant. Definitions: `post_validation.py` docstring.

## Components (weight form unless stated; Δ vs baseline)

| arm | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI] | centre Δrecall / Δconf_long |
|---|---|---|---|---|---|
| H29 alone | +0.0000 [+0.0000, +0.0000] | -0.0232 [-0.0549, -0.0041] | +0.0058 [+0.0010, +0.0137]; +0.0035 to +0.0076 | +0.0116 [+0.0020, +0.0275] | +0.0000 / -0.0237 |
| soft 1/1 alone | -0.0068 [-0.0132, -0.0016] | -0.0168 [-0.0389, -0.0042] | -0.0026 [-0.0085, +0.0047]; -0.0041 to -0.0005 | +0.0016 [-0.0059, +0.0127] | +0.0000 / +0.0000 |
| candidate 1 | -0.0068 [-0.0132, -0.0016] | -0.0426 [-0.0953, -0.0122] | +0.0038 [-0.0056, +0.0183]; -0.0005 to +0.0063 | +0.0145 [-0.0014, +0.0411] | +0.0000 / -0.0237 |

Interaction (C − H − S + B): recall +0.0000, conf_long -0.0026.

## Confusion_long change by frozen class (weight form; share of all m |s|; negative = fewer confusions)

| class (frozen walkthrough) | m pairs | H29 alone | soft alone | candidate 1 | pairs no longer / newly confused (C) |
|---|---|---|---|---|---|
| P-GATING | 25 | -0.0233 | +0.0000 | -0.0233 | 6 / 0 |
| P-SEAM | 48 | +0.0000 | -0.0056 | -0.0064 | 4 / 0 |
| unclassified / needs review | 21 | +0.0000 | -0.0062 | -0.0062 | 5 / 0 |
| P-PATCH | 18 | +0.0000 | -0.0035 | -0.0035 | 2 / 0 |
| P-FAR | 37 | +0.0000 | +0.0000 | -0.0017 | 1 / 0 |
| P-OFFSET | 24 | +0.0000 | -0.0016 | -0.0016 | 2 / 0 |
| not a frozen confusion | 225 | +0.0001 | +0.0000 | +0.0000 | 0 / 0 |
| P-COLOURBLIND | 82 | +0.0000 | +0.0000 | +0.0000 | 0 / 0 |
| P-SCALE? | 5 | +0.0000 | +0.0000 | +0.0000 | 0 / 0 |
| P-PARALLEL | 5 | +0.0000 | +0.0000 | +0.0000 | 0 / 0 |
| P-REMOTE | 6 | +0.0000 | +0.0000 | +0.0000 | 0 / 0 |
| P-DARK | 5 | +0.0000 | +0.0000 | +0.0000 | 0 / 0 |

## Recall change (weight form; share of all i+b |s|)

| group | i+b pairs | H29 alone | soft alone | candidate 1 | pairs lost / gained (C) |
|---|---|---|---|---|---|
| non-thin, b | 73 | +0.0000 | -0.0023 | -0.0023 | 1 / 0 |
| non-thin, i, frozen miss R-ADD | 3 | +0.0000 | -0.0018 | -0.0018 | 1 / 0 |
| thin, i, frozen miss R-THIN | 20 | +0.0000 | -0.0017 | -0.0017 | 2 / 0 |
| thin, b, frozen miss R-THIN | 6 | +0.0000 | -0.0006 | -0.0006 | 1 / 0 |
| non-thin, i | 424 | +0.0000 | -0.0004 | -0.0004 | 1 / 0 |

(Groups with no change under any arm are omitted.)

## Per image (weight form; Δ vs baseline as a share of the pooled totals, so rows add up to the pooled Δ)

| image | Δrecall: H / S / C | Δconf_long: H / S / C | D(0.25) contribution (C) |
|---|---|---|---|
| baskar_akilan_099 | +0.0000 / +0.0000 / +0.0000 | -0.0029 / -0.0030 / -0.0059 | +0.0015 |
| baskar_akilan_068 | +0.0000 / +0.0000 / +0.0000 | -0.0044 / -0.0005 / -0.0050 | +0.0012 |
| acharya_mrudula_103 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |
| acharya_mrudula_112 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |
| visaria_keval_076 | +0.0000 / -0.0029 / -0.0029 | +0.0000 / -0.0023 / -0.0023 | -0.0023 |
| acharya_mrudula_079 | +0.0000 / +0.0000 / +0.0000 | -0.0104 / -0.0043 / -0.0172 | +0.0043 |
| gade_surabhi_046 | +0.0000 / -0.0004 / -0.0004 | +0.0000 / +0.0000 / +0.0000 | -0.0004 |
| gade_surabhi_003 | +0.0000 / -0.0008 / -0.0008 | +0.0000 / +0.0000 / +0.0000 | -0.0008 |
| acharya_mrudula_039 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |
| acharya_mrudula_101 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |
| baskar_akilan_047 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |
| baskar_akilan_076 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / -0.0059 / -0.0059 | +0.0015 |
| visaria_keval_017 | +0.0000 / -0.0018 / -0.0018 | +0.0000 / -0.0008 / -0.0008 | -0.0017 |
| amir_adnan_023 | +0.0000 / -0.0009 / -0.0009 | -0.0055 / +0.0000 / -0.0055 | +0.0005 |
| amir_adnan_096 | +0.0000 / +0.0000 / +0.0000 | +0.0000 / +0.0000 / +0.0000 | +0.0000 |

## Reading (exploratory, post-validation; 2026-11-11)

- **H29 alone carries all of candidate 1's confusion gain at no recall cost.**
  - Δ weight conf_long −0.023; Δ recall exactly 0.
  - Post hoc D(0.25) +0.0058 [+0.0010, +0.0137]; LOO +0.0035 to +0.0076.
  - All of it is P-GATING: 6 frozen confusions are no longer relaxed, on 4 images. This is the H29 mechanism found on
    dev: coarse-check skips where the fine strength is ≥ 8.
- **The soft map at 1/1 alone carries all of the recall cost.**
  - Δ recall −0.0068 (6 pairs lost on 5 images: 3 thin bands, 1 R-ADD, 2 b / non-thin);
  - Δ conf_long −0.017 (P-SEAM, P-PATCH, P-OFFSET and unclassified);
  - D(0.25) −0.0026.
  - At λ 0.25 the narrower plateau is a net loss on the 15.
- **The components add up:** interaction recall 0.000, conf_long −0.003.
- **P-COLOURBLIND is untouched:** 82 frozen confusions, none changed. It remains the largest held-out class, as
  expected, since no frozen variant targets it.
- **Caution:** the H29-alone arm was not pre-registered. Picking it now, after seeing this split, is selection on the
  15. It can only be tested on new data (FRESH_PROTOCOL.md, flagged).
