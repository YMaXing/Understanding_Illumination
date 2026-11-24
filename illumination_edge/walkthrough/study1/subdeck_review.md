# Dev sub-deck review: merge, mapping and Phase B (2026-11-24)

The owner's blind review of the Study 1 dev sub-deck (118 items on the 10 dev v2 images).
- Mapping and definitions: DECISIONS.md 2026-11-24, recorded before raw types or key.json were read (commit
  `a936bb9`).
- Generated tables: `subdeck_review_tables.md`.
- Code: `study1/subdeck_verdicts.py`, `study1/merge_verdicts.py`, `study1/m2i_check.py`, `study1/phaseb.py`,
  `study1/phaseb_auc.py`, `study1/phaseb_md.py`.
- `review_15_subset40` was not opened or tabulated.

## 1. Verdicts

- **Conversion:** the CSV export was converted to the page JSON; the round trip back to CSV is byte-identical.
- **Merge:** with the `review_dev` saves `…2026-11-24T00-13-42.json` and `…2026-11-24T19-05-40.json`, newest verdict
  wins → `outputs/study1/review_subdeck/verdicts_merged_v2.json`.
- **Result:** 118 items, exactly one verdict each (107 shown, 11 carried over).
  - Between the two merges only R-dev-001 changed: "unsure" → "material + geometry" (owner re-review).
  - No other conflict anywhere.
  - The 9 older `review_dev` records outside the deck are excluded.
- **Groups:** 105 non-anchor `review_dev` items, R-dev-379 (added by the sub-deck), 12 anchors.
  - The anchors' verdicts correct only their own labels. They are excluded from blind counts and rates; they appear
    in the "with unblinded" lines only.

## 2. What the deck contains (raw types)

| raw type | Study 3 role | sub-deck role | n |
|---|---|---|---|
| m | arm A (colour-blind) | target 36 / control 4 | 40 |
| m | arm B (chromatic misses) | target 11 / control 24 | 35 |
| m | anchor | target 11 / control 1 | 12 |
| m | Study 1 target added to the deck (R-dev-379) | target | 1 |
| i | Study 3 matched control (same image and \|d∥\| bin as a case) | control | 30 |

- **Phase A corrections (owner):** the m → i list and "every deck item is an m pair" are withdrawn.
  - The sub-deck's controls were drawn from `review_dev`'s non-target items, which hold Study 3 cases (m) and their
    matched i controls.
  - **Phase A's blind counts therefore mix m cases and i controls.**
- **The earlier 31-item check:**
  - the 30 cast-shadow / shading verdicts are on raw-type i pairs, consistent in every annotation export, with no
    type edits;
  - R-dev-304 (m) has two raw step edges 7 px apart. It stays unresolved, and is tested both ways in sensitivity S2.

## 3. Results

**Blind set:** 84 non-anchor items (54 m, 30 i). The previously unblinded items (anchors; the 070 / 075 / 084
walkthrough pairs, including R-dev-304; diag_076's pair; R-dev-254, R-dev-127, R-dev-077) are excluded from rates
and reported alongside.

**Weights:** |s(4)| / π. π = 1 for Study 1 targets and 59/320 for sub-deck controls, so controls weigh about 5.4×
a target of the same |s(4)|.

- **No label-type correction (primary and every sensitivity).**
  - m → i among the 54 blind m cases: 0 of 54. i → m among the 30 blind i controls: 0 of 30.
  - The same holds with the unblinded items included (0 of 88, 0 of 30).
  - All 30 i controls carry cast-shadow or shading verdicts. No m case carries one.
- **Status shares, primary** (weighted, 95% image bootstrap):
  - **i controls:** should relax 0.869 [0.631, 1.000]; indifferent 0.131 (all 6 are thin shadows).
  - **m cases:** should not relax 0.346 [0.113, 0.706]; indifferent 0.613 [0.214, 0.881]; unresolved 0.041.
  - The 25 blind m indifferents are 17 material + geometry pairs that geometry covers, 7 relaxed only by contours
    < 16 px and 1 thin shadow.
- **By stratum:**
  - Lightness-like m: should not relax 0.700, indifferent 0.217.
  - Chromatic m (14): 13 of 14 indifferent (10 geometry-covered material + geometry, 3 relaxed only by contours
    < 16 px); 1 should not relax (groove).
  - By-image and by-signature tables are in the tables file.
- **Corrected recall and confusion** (dev v2, working default; direct corrections on the 118 reviewed items, blind
  rates extrapolated to the 252 unreviewed non-anchor items of the 320-item `review_dev` non-target pool (100 m, 152
  i; its 9 unreviewed anchors get no correction), nothing outside it):
  - every change is within ±0.03 and every 95% CI includes 0;
  - weight-rule confusion 0.253 → 0.240 (Δ −0.013 [−0.051, +0.020]);
  - lightness-like confusion 0.384 → 0.370 (Δ −0.014 [−0.085, +0.028]);
  - recall 0.951 → 0.950.
  - The change comes only from indifferent exclusions, not from relabelling. S1, S2a and S2b agree.
- **labels_v2** (`outputs/study1/phaseb/labels_v2/`; the frozen labels are untouched):
  - 0 type changes in the primary;
  - 41 items marked indifferent and 2 unresolved (R-dev-304, R-dev-350), both keeping their frozen type;
  - sensitivity types in extra columns: S1 makes 3 m pairs b; S2a makes R-dev-304 b;
  - `diff_log.csv` lists the 44 rows whose status or a sensitivity type differs.
- **Phase 1 lightness-like AUCs on labels_v2:** unchanged. θ 0.756, D(0.06) 0.731, S_A 0.687 (weighted), and every
  |Δ| vs frozen ≤ 0.002 with CIs spanning 0, in all variants.
- **Previously unblinded items** (all 118): the same picture.
  - m cases: should not relax 0.487, indifferent 0.434; no type change.
  - Every rate is tabulated with and without them.

## 4. Discovery: the non-local brightness fields (not adoption-eligible)

**"Brighter side brighter than any sunlit surface of the darker side's material":**
- 0 of 30 i controls answer yes (0.000).
- 25 of 40 lightness-like m cases answer yes (weighted 0.518 [0.192, 0.902]).
- 24 of 31 "true material" verdicts answer yes (0.699).
- So on this deck a "yes" never occurs on a shadow, and occurs on about half of the lightness-like material pairs.
  That is consistent with the non-local brightness-bound cue.

**"Darker side's material visible in shadow elsewhere":**
- yes on all 30 i controls;
- yes on 29 of 40 lightness-like m cases (0.731);
- so it separates little.

Mixed rows are dominated by the higher-weighted i controls; the × raw type rows are the readable ones.

## 5. Reporting statement

**i → m was measured on matched i controls only; i pairs outside that population were not reviewed.** The i rates
were extrapolated only to the unreviewed matched controls in the sampled pool, never to all i pairs.
