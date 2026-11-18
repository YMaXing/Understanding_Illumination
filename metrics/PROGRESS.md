# Metrics v1: progress log

Spec: `metrics/SPEC_v1.md` (Part A §1–§8 normative; Part B phases 0–5). `metrics/DESIGN.md` = Part A verbatim +
"Deltas from Checkpoint 0" (the owner's rulings; they override Part A). This file is the resume point: phase status,
approved decisions, deviations with reasons, open questions.

## Phase status

| phase | status | date |
|---|---|---|
| 0 Recon | done; Checkpoint 0 approved with rulings (DESIGN.md deltas) | 2026-11-18 |
| 1 Schema, I/O, migration | done; Checkpoint 1 approved with rulings (DESIGN.md deltas) | 2026-11-18 |
| 2 Pair metrics and tests | **in progress** | 2026-11-18 |
| 3 Aggregation, diagnostics, CLI | not started (baselines only: no network, B1) | |
| 4 Annotation tool | not started | |
| 5 Review mode and docs | not started | |

Git: metrics/ is committed on branch **`metrics-v1`** (owner, Checkpoint 1). The shared working tree stays on `study1`
because a parallel session (`material_edge_detector_upgrade`, Study 1) works in it; switching branches under it would
move its commits. So metrics commits are made with plumbing that never touches HEAD, the index or the working tree:
`metrics/tools/commit_metrics.sh "message"` (temporary index from `metrics-v1`, `git add metrics/`, commit-tree,
update-ref). On `study1`, metrics/ shows as untracked; that is expected.

## How to run

- `metrics/run.sh SCRIPT.py ...` / `metrics/run.sh -m pytest -q -p no:cacheprovider` (drops PYTHONPATH, no bytecode).
- Env: `metrics/pyproject.toml`, python 3.12, pinned to the log_chromaticity env's exact versions (numpy 2.5.4,
  scipy 1.18.1, opencv-headless 5.0.0.93, tifffile 2026.10.15, imagecodecs 2026.10.10) + pyyaml 6.0.3, pytest 9.2.0.
  `uv sync` in metrics/ (UV_LINK_MODE=copy on this WSL mount).
- `migrate_v0.py run [--force] | verify | counts`; `tools/ck1_report.py` (read-only reports → `runs/ck1/`).

## Approved decisions (Checkpoint 0, 2026-11-18)

Full text in DESIGN.md "Deltas from Checkpoint 0". Short form:
B1 interim ℓI hook = illumination_edge/common.py (imported); parity vs frozen_v2_pairs_fullres.csv at 5e-6; prediction
`<pred>/<stem>.npz` key `log_R` float32 (H, W, 3) natural log, optional `log_L` (identity checked); Phase 3 baselines
only; report black-level pedestal read-only. B2 pluggable region source; detector_split/D4/A1/A2 = "n/a: no region
source"; never derive regions from open contours. B3 eval list in config, all annotated images eval, train empty,
per-image seen_in_training default unknown. C1 sat 65000 (config); report [64224, 65000) counts. C2 near-black floor
not in the mask. C3 square patches, annotated half-size per end; disc a config option; keep the auto-sizer in the
tool; report low-SNR for both shapes on dev. C4 type decides near/distant; lengths = tool warnings + flag; 80–150 px
pairs scored as near, flagged, in the headline. C5 migrate all four sets with source + hash, all eval; headline = dev v2
+ held-out; glossy dev / confirm separate strata; deleted pairs in legacy, never scored. C6 per-pair annotator (CSV
column everywhere; migrated = "Yueren"); tool name-tag selector, annotators.json, no anonymous pairs,
last_edited_by, filter/count by annotator, guide section; merge command (union by id, report conflicts); annotator
stratification. C7 own uv project. C8 new tool. C9 old keys stay (u = undo); confidence toggle on another key.

## Approved decisions (Checkpoint 1, 2026-11-18)

Full text in DESIGN.md "Deltas from Checkpoint 1". Short form: C8 new tool in metrics/annotate/. Deviations 1–4
approved. Q1 noise and texture separate: low_snr from the imported sensor-noise model SE (still excludes);
se_tex = MAD SE on ℓI, reported + textured/smooth stratum, never excludes; R-flat types (i, s, same-material d):
E ≤ τ_eff = max(τ, 2·se_tex) and H_R ≤ max(τ, H_I); m keeps plain τ; synthetic textured material (GT passes;
report its i failures under plain τ); Checkpoint 2 shows plain vs widened side by side. Q2 lit_end as inferred;
list 13 corrected + 2 marginal in the Phase 3 report. Q3 commit metrics/ incl. annotations/ on metrics-v1; runs/
and caches ignored. No further writes outside metrics/ (the 9 venv .pyc stay). Empty types report "n/a: 0 pairs".

## Phase 1: what was built

- `DESIGN.md`: Part A verbatim (diff-checked against SPEC_v1.md lines 11–200) + deltas.
- `config.yaml`: all Part A constants and the rulings; sets with source SHA-256; eval lists (46 images).
- `schema/pairs.schema.json` + `core/schema.py` (stdlib validator for exactly the keywords the schema uses; a test
  fails if the schema uses any other keyword). The Phase 4 server will reuse it.
- `core/config.py` (config, paths, `import_hook` by file path, never copying), `core/io.py` (load_image via the hook,
  validity mask, load_prediction with the contract checks, derive_log_L), `core/patches.py` (square/disc, median,
  MAD SE, 70% rule, low-SNR guard).
- `migrate_v0.py`: 46 files in `annotations/` (+ `annotators.json` = ["Yueren"]); `migration_v0/manifest.json`
  (source headers, code/config SHA-256, annotation file SHA-256, relabels, lit_end summary) and `counts.csv`
  (with the annotator column). `verify` rebuilds every source's pairs and deleted lists exactly.
- `tests/`: 44 tests (schema cases, lossless migration + tamper detection, 070 ruling, defaults, parity, validity mask
  = detectors' valid_mask, hook imported not copied, identity incl. degenerate R = I / R = 0, log_L key check,
  prediction contract rejections, patch shapes, out-of-bounds counting).
- `tools/ck1_report.py`: read-only Checkpoint 1 reports.

## Phase 1 results

- Migration: 5011 → 5011 pairs (dev v2 871, held-out 1098, glossy dev 1428, glossy confirm 1614); 070
  t=1794165897383 m → b (dev m 417 → 416, b 28 → 29); 387 deleted v0 records kept in legacy. verify OK.
- lit_end (§3 brighter b(P(ℓI))): 2312 i pairs; 15 have B brighter, i.e. disagree with the guides' "A lit" rule
  (13 held-out, 2 glossy confirm; dev 0). 13 differ by 1.0–2.1 in b (clear A/B swaps, mostly "major" tagged); 2 are
  marginal: heldout baskar_akilan_068 t=1794268381568 (0.208), glossy_confirm visaria_keval_042 t=1794796442046 (0.104).
  No fallbacks (every i patch has valid pixels).
- Parity: 1737 non-empty dev patch medians × 3 channels: max |dev| 5e-6 (= the CSV's rounding); **all 1737 identical
  after the exporter's round(x, 5)**; valid-pixel counts identical for all 1742 patches (5 have 0 valid px).
- Identity: exact in float64 (0 deviation); log_L key check rejects a 1e-3 perturbation.
- Black level: no TIFF metadata beyond baseline tags (12 structural tags; no BlackLevel/DNG/EXIF). Per-channel
  minima 0–1696 DN, 0.1th percentiles 26–2045 DN, varying widely by image and channel; 7 images have pixels with a 0
  channel (075: 421, amir_adnan_044: 85, 076: 27, baskar_akilan_013: 11, 079 / 084 / baskar_akilan_030: 1). Exact
  zeros and near-zero minima suggest any pedestal was already subtracted (clipped at 0) before the TIFFs were
  written; nothing indicates a residual constant pedestal. Convention unchanged.
- [64224, 65000): 1–1029 px per image (dev max 083: 1029 = 0.13%); full table in `runs/ck1/ck1.md`.
- Low-SNR (§2 guard, MAD SE, tau 0.10): see "Open questions" Q1.

## Deviations from Part A (implementation; approved at Checkpoint 1)

1. **Patch size per end inside A/B:** `A = {x, y, r}`, `B = {x, y, r}` instead of one pair-level `r` (old pairs have
   per-end half sizes; C3 keeps them). r = square half-size (or disc radius under `patch.shape: disc`).
2. **Per-image file fields** beyond §3's pair fields: `set`, `seen_in_training` (unknown/yes/no), `width`, `height`,
   `image_sha256`, `s_seed_log` (Phase 4 random-pool log), `legacy` (source set/file/hash, deleted v0 records).
   `set` is per image because no image or pair id occurs in two sets.
3. **Optional pair fields:** `last_edited_by`, `edited`, `history` (Phase 4 audit), `legacy` ({v0 record verbatim,
   v0_index, lit_end inference record, relabel}).
4. `schema_version` = "1.0". `created` for migrated pairs = ISO time of t (the old tool's Date.now() id).
5. Held-out images are read from `image_data/val_set` (byte-identical to `illumination_edge/outputs/heldout/images`,
   checked on two; the per-image SHA-256 is stored). Glossy sets read from the tracked `glossy_*/frozen/` copies
   (same SHA-256 as the `annotation/` copies).
6. `predictions.log_L_tol` = 1e-5 for the optional float32 `log_L` key (two float32 roundings at |log| ≈ 11 already
   reach ~1e-6); our own ℓL is float64 and meets 1e-6 exactly.

## Open questions

Checkpoint 1 questions Q1–Q3 are resolved (see Approved decisions, Checkpoint 1).

## Housekeeping

- Phase 0 recon ran one version check in the log_chromaticity env without PYTHONDONTWRITEBYTECODE; it wrote 9 scipy
  `.pyc` caches inside `log_chromaticity/.venv/` (git-ignored). Nothing else outside metrics/ was written.

## Phase 0 recon notes (reference)

- Old tool: `illumination_edge/annotate_pairs.py` (frozen, SCORER_v4) / `annotate_pairs_v5.py`; static HTML,
  localStorage autosave, `s` downloads JSON v2; coords row/col 0-based full res; square patches (2h+1)², default h 4;
  display = 99.5th pct → 1, gamma 2.2, `e` ×4, `x` bad pixels, `c` candidate overlay; old `u` = undo.
- Maps (full res, stored frame): geom_v1_1 `geometry/dedicated/baseline_output/stage_b/geom_v1_1/<stem>.npz` key `w`
  (edge = w < 0.5, a band); default illumination detector h29_h35sb: `loss/outputs/dev/weights/default/<stem>.npz`
  (`illum`, `w_illum`, `w_union`); its material edges: `illumination_edge/outputs/failure_review/dev_default/det/h29_h35sb/<stem>.npz`
  key `material` (dev only so far); smoothness weight w_union = clip(min(geom w, w_illum), 0.05, 1): 1 away from edges.
  Held-out geom/ISD/det under `illumination_edge/outputs/heldout/`; glossy maps to be located in Phase 2/3.
- No training code, loader, network, predictions or train/eval lists anywhere (all branches).
