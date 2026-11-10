# Major-boundary variants (frozen 2026-11-09)

New variants on top of the frozen step_minus_material. The three frozen candidates are untouched. Code:
`major_edges.py` and `importance.py`. Tuned per σ* on synthetic data only (benchmark v2 base + glossy set; the
lightness-only, coincident albedo-only and partial albedo edges count as confusion). `outputs/major/tune.json`
holds the full tuning record.

| variant | stage | σ* = 2 | σ* = 4 | σ* = 8 |
|---|---|---|---|---|
| `a_s<σ>` | + (a) offset-tolerant material test | off (no feasible configuration) | off | off |
| `b_s<σ>` | + (b) protected step contours | L ≥ 128, |dpar| ≥ 0.5, spread ≤ 12°, CV ≤ 0.6, ratio ≤ 3 | same | L ≥ 16, |dpar| ≥ 0.3, spread ≤ 12°, CV ≤ 0.4, ratio ≤ 1.5 |
| `c_s<σ>` | + (c) importance filter Σ s² ≥ θ | θ 0.66 | θ 0.66 | θ 0.45 |

- **Why (a) is off.** Every (a) configuration raised the weighted synthetic confusion by 0.028–0.041, over the
  +0.02 budget. A neutral additive term also aligns lightness-only material edges with the ISD.
- **Run on new images:**
  `major_edges.py run IMAGES --isd-dir D --step-dir <candidates out>/_step --material-dir <candidates out>/step_minus_material --out O`.
  `heldout.py score` does this automatically.
- **`MANIFEST.json`** (read-only) holds the SHA-256 of the parameters and of every code file.
