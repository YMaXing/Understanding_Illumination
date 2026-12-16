# Semantic class boundaries as material edges (owner brief 2026-12-15; val 19; information only)

Development data only: the 19 decision-scope val images (stage 6 scope val_without_084). No test-split image or result
was opened. Stored results were only read; nothing about the method, METRICS.md or any registered number changes.
Scripts live in codebase-report/illumination_edge/report_assets/: semantic_masks.py, semantic_common.py,
semantic_check.py, semantic_jobs.py, semantic_solve.py, semantic_report.py, and the `semantic` part of mt_grade.py.

## Layout

- masks/sam3/: SAM 3 (facebook/sam3, transformers Sam3Model, ~/.venvs/objmask) instances per image with score >= 0.25,
  plus record.json. The 19 prompts were fixed before the run: the 16 class prompts and tile, paving stone, brick.
  masks_sam3.log is the run log.
  - The earlier 094 #2 exclusion (objmask SAM 3 "person", the photographer's cast shadow) has no counterpart here.
    The rule was any instance with IoU >= 0.5 against it, and none qualifies: the best match is a "paving stone",
    score 0.30, IoU 0.27. So nothing is excluded.
- check/: the step 3 annotation check, run before any solve.
  - check.md / check.json hold the shares, the go rule per cell, per-image counts and the adke_neel_083 named check.
  - pairs.csv gives, for every eligible i / m / d_R pair, the labels at both patch centres per cell.
  - sheet_<variant>_t<t>.png: class boundaries green, detected illumination edges (stored w_illum_term <= 0.5) blue,
    and boundary runs longer than 20 px along an illumination edge red.
  - check/firstpass_* is the first pass of the check, superseded and kept. Its piece-variant rule had a defect: only
    touching instances were joined, and the pair check read that partition. So two same-class instances that do not
    touch (for example tiles with unmasked grout between them) were always separated, with no d test. That contradicts
    the amendment. The pair check now applies the amendment's pairwise rule (semantic_common.piece_separated). The
    class-change (cls) cells are identical in both passes.
- work/: step 4 inputs: per cell and image the split regions and recomputed w (<cell>/<stem>.npz), jobs.json and
  plan.json.
- solves/<cell>_<split|split_edge>/<stem>/: configuration 3 re-solves (mt_solve.py through semantic_solve.py).
  solves.log is the run log.
- a4/: the A4 Part 2 measures on the new solves (mt_a4.py).
- report.md, report.json, per_image.csv: the step 5 measures and the success criterion.

## Definitions fixed before the numbers

- **Label map:** where masks overlap, the smaller mask wins; unmasked pixels get background (0).
  - cls: the label is the class.
  - Piece variants: tile, paving stone and brick are added to the instance map. The pair check separates two different
    instances of one piece class when their median log I differ by more than d (RMS over channels).
  - The split partition joins the instances of a piece class whose difference is <= d. Joins chain, and the chained
    pairs are counted in check.md.
- **Class boundary:** a 4-neighbour label change, marked on one side of each crack (mt_common.crack).
- **Missed by the material detector:** configuration 3's stored relaxation at the pair (review CSV cfg3_relaxation, the
  max of 1 − w over the pair band) is >= 0.5.
- **Lightness-like:** labels.angle_classes with folded angle <= 15°, read from sizing/work/link.json.
- **Region split:** within each stored region, the largest label piece keeps the id; other pieces of 50 px or more
  become new regions; smaller pieces stay with the parent. The eligible mask is unchanged.
- **split_edge:** in the ±2 px band (pixels within 2 px of a boundary pixel), w = w_geom_term, which is 1 everywhere in
  configuration 3; elsewhere w is as stored.

## Results (details in check/check.md and report.md)

- **Step 3 go rule:**
  - cls meets it at both thresholds. Shadow pairs separated: 4.7 % at each. Lightness-like missed m pairs separated:
    50.0 % at t 0.3 and 46.3 % at t 0.5.
  - The piece variants fail on shadow, 13.7–17.0 %, so no piece solves were run.
- **Step 4–5 success criterion:**
  - cls_t0.3_split passes, exactly at the boundary: lightness-like m +10, shadow −2, total +10.
  - The other three arms fail. split_edge loses 19–21 shadow passes, 8 of them on 094. cls_t0.5_split gains only +8
    lightness-like.
- **Solver region padding:** the split on adke_neel_074 has 385 regions, more than the solver's padding of 384
  (pd_solver R_PAD). From then on every remaining solve ran at R_PAD 1024: 57 of the 74; the first 17 ran at 384
  (report.md lists them per arm). R_PAD is inert padding: the parity re-solve of stored adke_neel_026 gives max |Δ log R| 1.8e-5 and 0 pair calls
  changed.
- **Timing:** the owner allowed GPU sharing with the pipeline-study runs at about 13:40. The solves finished after the
  15:00 time box, because the session was paused by usage limits.
