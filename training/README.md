# training/: the training layer (Phase 7)

Reads loss inputs only from edge_pipeline bundles, through the standalone bundle_reader (content hash and env_hash
checked). Reads log I only from the grader's loader (metrics/core/io.load_image). The split guard (split100.json) refuses
test images everywhere, and the grader is never called with test=True. metrics/ is imported read-only. Rulings:
illumination_edge/DECISIONS.md, 2026-11-27 (Phase 6 review and Phase 7 scope). Metric definitions: edge_pipeline/docs/
METRICS.md, "Phase 7".

| piece | file | env |
|---|---|---|
| paths, split guard, bundles, log I, provenance | `training/common.py` | both |
| loss: S (Charbonnier, min-of-pair links, Σw-normalised), M (stop-gradient region q-quantile anchor, near-L1, masks) | `training/loss.py` | torch |
| per-image optimisation of a(x) | `training/optimize.py` | torch |
| U-Net (5 levels, base 32, cap 512, GroupNorm, zero-init output) | `training/unet.py` | torch |
| grading (headline, secondaries), MIT colour Retinex (evaluation only) | `training/grade.py`, `training/retinex.py` | grader |

- `./run.sh` runs in the torch env: the geometry/dedicated uv project, torch 2.14.1 + CUDA 13.0. Its uv.lock SHA-256 is
  in each run record.
- `./grade.sh` runs in the grader's own pinned env (metrics/).
- Nothing is installed.
- Tests: `./run.sh -m pytest -q tests`.
- Status (Phase 7c): the amended loss S + λ_m M + δQ + η mean(a²) is solved jointly in (a, c) by a Condat–Vũ
  primal–dual solver (`training/pd_solver.py`, `tools/phase7c_solve.py`).
  - The solver passes its checks on synthetic cases and on the gate images.
  - It recovers the truth on the oracle synthetic scene (`tools/phase7c_oracle.py`).
  - On real images no δ ≤ 1e-1 gives a unique solution within 40,000 iterations: the region-level modes are nearly
    flat. The B3 stop fired.
  - Diagnostics are in `tools/phase7c_diag.py` and `tools/phase7c_a4.py`; grading is in `tools/phase7c_grade.py`.
  - The sweep and the smoke re-run are not run. They await the owner's ruling (DECISIONS.md, Phase 7c results).
