# Frozen illumination-edge candidates (Phase 6)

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
