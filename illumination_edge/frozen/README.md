# Frozen illumination-edge candidates (Phase 6)

## Working default detector (2026-11-15)

**Working default: H29 + H35-SB on step − material (`h29_h35sb/`).** This is an engineering decision on development
evidence, **not a validated adoption**. The **validated reference stays `step_minus_material/`** (this folder's
`MANIFEST.json`; held-out result in `REPORT.md` §11).

- **Get it:** `illumination_edge/run.sh export_weights.py run ... --arms default`. `default` is an alias for
  `h29_h35sb`; it is the exporter's default. The resolved arm is recorded in `meta.json` and in every npz.
  - **A run without `--arms` exports only the default.** Comparisons need **`--arms default,sm`** (`sm` = short alias
    for step_minus_material, written to `<out>/sm/`).
  - Every other arm (step_minus_material, candidate1, c1_h35, h29, bundle, sm_h35sb) stays available by name.
  - Frozen runner: `glossy_h35sb.py run`. Soft map: plateau 2 px, σ 1 px.
- **Exporter check:** `export_weights.py verify-default` reproduces the frozen runner bit-exactly (dev v2 + the 15
  held-out images).
- **Evidence and open risks:** DECISIONS.md, 2026-11-15, "working default detector".

| folder | what it is | status |
|---|---|---|
| `step_minus_material/` | step − material | **validated reference** (held-out, 2026-11-09) |
| `h29_h35sb/` | H29 + H35-SB (surface bound) | **working default** (development evidence; not validated) |
| `sm_h35sb/` | step − material + H35-SB | frozen; glossy-test primary arm (GLOSSY_PROTOCOL.md, draft) |
| `candidate1/`, `c1_h35/` | step − material + H29 (soft 1 / 1), + H35 | frozen; not adopted (re-use validation, 2026-11-11) |
| `bundle_h29_v2/` | H29 + V2 colour-blind gate | frozen; not adopted |
| `phase4/`, `variant_c/` | Phase 6 candidates | frozen; not chosen |

## Phase 6 candidates

Three candidates, frozen 2026-11-09 after the Phase 5 ablations, when the stopping rule fired. Each folder holds its
parameters (`params.json`) and a short README. `MANIFEST.json` (read-only) records the SHA-256 of every parameter
file and of every code file each candidate runs. `candidates.py run` refuses to start if any of them changed.

| folder | what it is | dev name |
|---|---|---|
| `step_minus_material/` | ../edges step detector minus material edges (the Phase 3 reference without its geometric mask) | diag_mat / ref_nogeom |
| `phase4/` | the Phase 4 pixel detector at its tuned parameters | p4 |
| `variant_c/` | Phase 4 + contour veto + coincident carry + ambiguous class (ablation C) | ablC |

Run any of them on new images:

```bash
illumination_edge/run.sh candidates.py run IMAGES/ --isd-dir ISD/ --out OUT/ [--geom-dir GEOM/] [--sweep]
```

Outputs per image and candidate: `illum`, `ambiguous` and `material` masks, a soft illumination map `soft`, a
smoothness weight `w_illum`, and, with `--geom-dir`, `w_union` = min(geom_v1_1 w, w_illum) for the smoothness loss.
The formats are in the `candidates.py` docstring.

`candidates.py verify` reruns all three (plus step_raw and ref_w0.5) on the 10 dev originals and checks that every
mask and every curve point is bit-identical to the detections the dev results were computed from.

**Development status:** all three were selected and compared on the v2 real pairs (the development set). Their v2
numbers are not an unbiased estimate; see `REPORT.md`. The held-out protocol is in `HELDOUT_PROTOCOL.md`.
