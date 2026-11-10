  # edges/: batch edge detection on linear raw TIFFs

This tool finds edges on the project's linear RGB TIFFs with one of two detectors:

| `--detector` | what it is |
|---|---|
| `canny` (default) | single-scale `skimage.feature.canny` |
| `step` | a multi-scale detector that keeps only two-sided illumination-like steps; see [Step detector](#step-detector---detector-step) |

The edges are written in the **exact stored pixel frame of each input**, so that a later step can set-subtract the
geometric edges (geom_v1_1) and the material edges and keep only the illumination edges. Nothing is resized, cropped,
padded, rotated or transposed, and the TIFF Orientation tag is never applied.

`edges/eval/` scores detectors against hand-placed illumination-boundary labels; see [Evaluation](#evaluation-edgeseval).

## Setup and usage

`edges/` is its own uv project. Run everything **from the repo root**. Prefix each command with `env -u PYTHONPATH`,
so that ROS stays off `sys.path`.

```bash
env -u PYTHONPATH uv sync --project edges                       # once
env -u PYTHONPATH uv run --project edges python -m edges.run_canny_batch \
    --in image_data --out edges/runs/default --preview --workers 8
env -u PYTHONPATH uv run --project edges python -m edges.run_canny_batch --detector step \
    --in image_data --out edges/runs/step --workers 8
env -u PYTHONPATH uv run --project edges python -m edges.eval.run --split dev --reference edges/prototype_ref
env -u PYTHONPATH uv run --project edges pytest edges/tests     # tests
```

Run it as a module (`-m edges.run_canny_batch`). The file is called `edges/io.py`, and that name only works as
`edges.io`, so running the script by its path is refused.

| flag | default | meaning |
|---|---|---|
| `--in` | (required) | input folder, searched recursively for `.tif` / `.tiff` in any case; hidden files (`._x.tif`, partial copies) are skipped |
| `--out` | (required) | output folder; the input tree is mirrored under it |
| `--detector {canny,step}` | `canny` | which detector |
| `--channels {luma,union}` | `luma` | see Defaults; `step` accepts `luma` only |
| `--domain {log,linear}` | `log` | see Defaults; `step` accepts `log` only |
| `--eps-rel` | `1e-3` | log domain: `eps = eps_rel × p99(I)` |
| `--sat-frac` | `0.98` | integer input: saturated if `≥ sat_frac × dtype max` (use > 1 to disable) |
| `--sat-value` | none | float input: saturated if `≥ sat_value`; with no value, float input has no saturation check |
| `--sigma` | `2.0` | Gaussian σ in pixels, shared by Canny and the Sobel magnitude/orientation |
| `--threshold-mode {quantile,absolute}` | `quantile` | how `--low` and `--high` are read |
| `--low`, `--high` | `0.8`, `0.9` | hysteresis thresholds |
| `--sigmas` | `2 4 8 16` | `step` only: the scales, ascending |
| `--r-hi`, `--r-lo` | `1.5`, `1.25` | `step` only: Canny thresholds as illumination ratios |
| `--r-step` | `1.4` | `step` only: the minimum two-sided step ratio |
| `--persistence` | off | `step` only: require the edge at the next coarser scale too (prototype v3) |
| `--preview` | off | also write `<stem>_preview.png` |
| `--workers` | half the CPUs | process pool size; each worker is pinned to 1 BLAS thread |
| `--overwrite` | off | recompute files that already have outputs |

A flag that the chosen detector would ignore is refused: e.g. `--sigma` or `--low` with `--detector step`, or
`--r-step` or `--persistence` with `canny`.

How reruns work:
- **Skipping.** A rerun skips files whose `.npz` and `_edges.png` exist (and `_preview.png` too when `--preview` is
  given). Their `index.csv` rows are read back from the npz, with status `skipped`. Files that failed are retried.
- **Mixing settings.** A different detection config into an existing `--out` is refused, so one output folder never
  holds outputs from two configs. Use a new `--out`, or `--overwrite`.
  - Every config carries a `"detector"` key, so two detectors can't share a folder either.
  - Run folders written before the step detector existed have no `"detector"` key. They're read as
    `"detector": "canny"`, so they still skip and resume.
- **Errors.** Each file runs inside its own try/except. A failure becomes `status=error` in `index.csv`, and the
  traceback goes to `run.log`. The exit code is 1 if any file failed.
- **Atomic writes.** Files are written to a temp file and renamed into place, so an interrupted run never leaves a
  partial npz that a later run would skip.

## Outputs

For `<in>/<sub>/<stem>.tif`, the outputs go in `<out>/<sub>/`:

| file | contents |
|---|---|
| `<stem>.npz` | `coords` int32 (N, 2), **(row, col)**, sorted row-major · `shape` int64 (2,) = (H, W) · `magnitude` float32 (N,) · `orientation` float32 (N,) · `valid` uint8 = `np.packbits(valid_mask.ravel())` · `meta`, a JSON string (config, eps, the thresholds actually used, invalid count, source path, TIFF info, runtime) |
| `<stem>.npz`, `step` only | also `scale` float32 (N,), the σ that selected each pixel, and `step_contrast` float32 (N,), the two-sided step in log units (≥ ln r_step); `meta["per_scale"]` holds each scale's thresholds and pixel counts |
| `<stem>_edges.png` | uint8 (H, W), 0 / 255; the same pixels as `coords` |
| `<stem>_preview.png` | only with `--preview`; for **visual inspection only**, never read downstream. The image is tone-mapped (exposure set so luma p99 maps to 0.9, then the sRGB curve), with edges in red and invalid pixels tinted blue |

Each run also writes these files to `<out>/`:

| file | contents |
|---|---|
| `run_config.json` | the CLI args, the resolved detection config, versions (python, numpy, scipy, skimage, tifffile), git commit and a dirty flag for `edges/`, a timestamp, argv |
| `index.csv` | `path, H, W, dtype, channels, n_edges, edge_fraction, n_invalid, runtime_s, status, error`. `path` is relative to `--in`; `edge_fraction = n_edges / (H·W)`; `status` is `ok`, `skipped` or `error` |
| `run.log` | the run's log, including the full traceback of every failure |

### Loading (for the subtraction step)

```python
from edges.io import load_edges, detectable_mask, coords_to_mask, mask_to_coords

coords, mask, ex = load_edges("edges/runs/default/val_set/<stem>.npz")
# coords (N, 2) int32 (row, col); mask (H, W) bool, mask[r, c] True at an edge
# ex["valid"] (H, W) bool; ex["magnitude"], ex["orientation"] (N,), aligned with coords; ex["meta"] dict
# step outputs also have ex["scale"], ex["step_contrast"] (N,); every npz array beyond the core keys lands in ex
unknown = ~detectable_mask(ex["valid"])   # where "no edge" means "can't tell", not "no edge"
```

Files written before `scale` / `step_contrast` existed load unchanged (tested against a frozen fixture,
`tests/data/pre_step/`).

## Coordinate and frame convention

| item | convention |
|---|---|
| frame | the **stored** frame of the TIFF: `tifffile.TiffFile(p).pages[0].asarray()`; the Orientation tag is not applied |
| array layout | (H, W), row-major; `coords[i] = (row, col)`, so `image[row, col]` is the edge pixel; row 0 is the first stored row |
| sort order | row-major (`np.argwhere`), so coords are sorted by row, then by col |
| resolution | native: every output is H × W of its own input, in both orientations |

This matches geom_v1_1. Its `w` (`geometry/dedicated/.../stage_b/geom_v1_1/<stem>.npz["w"]`) is an (H, W) array at
the TIFF's original resolution, in the stored frame. So `w[coords[:, 0], coords[:, 1]]` reads the geometric weight at
each Canny edge pixel, and `w < t` is directly comparable with `mask`.

The one layout difference is the folder structure. geom_v1_1 writes one flat folder keyed by stem; this tool mirrors
the input tree. To pair the two, join on the stem.

The image_data TIFFs have no Orientation tag, so for this data the stored frame and the upright frame are the same.

### Orientation

`orientation = atan2(g_row, g_col)`, in radians, in [-π, π]. It is the direction of the intensity gradient of the
smoothed, preprocessed image, which points from dark to bright:

| angle | intensity increases toward |
|---|---|
| 0 | +col (rightward) |
| +π/2 | +row (downward), so the angle turns clockwise on screen |
| ±π | −col (leftward) |

- The edge tangent is at `orientation + π/2`.
- For matching that ignores polarity, use `orientation mod π`. A shadow edge and a material edge at the same place can
  have opposite polarity.
- In `union` mode, a pixel takes the gradient of the strongest channel that detected it.

### Gradient scaling (absolute thresholds and `magnitude`)

The magnitude is computed with exactly the operations `skimage.feature.canny` uses internally. A test checks this
against skimage's own `_preprocess`:

1. The preprocessed plane `f` is smoothed with a mask-normalised Gaussian:
   `S = G_σ * (f·valid) / (G_σ * valid)`, with `mode='constant'` and `truncate=4`. Invalid pixels contribute nothing.
2. `scipy.ndimage.sobel` is applied along each axis. Its kernel is unnormalised: [−1, 0, 1] across the edge times
   [1, 2, 1] along it.
3. `magnitude = sqrt(sobel_row² + sobel_col²)`.

So:
- **On a locally linear image,** `magnitude = 8·|∇S|` in preprocessed units per pixel (log units per pixel in the log
  domain).
- **On an ideal step of height h between two pixels,** the peak is `4h·[Φ(0.5/σ) − Φ(−1.5/σ)]`. For σ ≫ 1 this tends
  to `8h / (σ√(2π))`.
- **At σ = 2, in the log domain,** a 2× illumination step (h = ln 2) peaks at about 1.03, and a 4× step at about 2.06.

skimage divides absolute thresholds by the dtype max. Canny always receives float64 here, where that max is 1, so
`--low` and `--high` in absolute mode are in these units exactly.

## Defaults and their rationale

- **The image is cast to float64** before any arithmetic. Integer and float inputs then go through identical code,
  and u16 and float32 copies of the same values give identical edges (tested).
- **`--channels luma`**: Y = 0.2126 R + 0.7152 G + 0.0722 B (Rec.709), applied to the *linear* RGB.
  - One plane gives one consistent gradient field and matches what a single-channel illumination model sees.
  - The weights assume roughly Rec.709/sRGB primaries. On camera-native RGB, luma is an approximation, which is
    acceptable for edge finding.
  - `union` runs Canny on each channel and ORs the masks. This adds chromatic edges, which are mostly material
    edges, with equal-luminance colour changes being the main case luma misses.
- **`--domain log`**: `log(max(I, 0) + eps)`.
  - Illumination is multiplicative (`I = R·L`). In log space a shadow edge becomes a step of `ln(L1/L2)` whatever
    the albedo or exposure. Its gradient therefore measures the illumination ratio, not absolute brightness, so the
    same shadow is equally strong on dark asphalt and on a white wall (tested: a 4× step at a 10× brighter level gives
    the same edge and the same magnitude to within 2%).
  - Linear-domain Canny would instead mostly find edges in bright regions.
- **`--eps-rel 1e-3`**: `eps = 1e-3 × p99` of the plane, with p99 taken over valid pixels.
  - eps sets how much dark-region noise the log amplifies. Below about `eps`, the log flattens out.
  - Because eps scales with p99, the log domain is exactly invariant to a global exposure change.
  - With these TIFFs (p99 about 35k–65k DN, p1 about 100–1200 DN), eps is about 35–65 DN. That damps the darkest
    pixels without compressing real shadows. On a 4× step whose dark side sits at 1000 DN, eps costs about 2% of the
    log contrast.
- **The validity mask** is passed as `mask=` to canny. A pixel is invalid if any channel is non-finite or saturated:
  - **integer input:** `≥ sat_frac × dtype max`, with `--sat-frac 0.98`, i.e. ≥ 64224 for uint16;
  - **float input:** `≥ --sat-value`, and only when that flag is given.

  Why mask saturated pixels:
  - Clipping flattens highlights and creates a false boundary where the clip starts, so those edges are artefacts.
  - Inside the mask, skimage's normalised smoothing ignores invalid pixels. It also erodes the mask by 1 px, so no
    edge is ever reported inside, or directly next to, an invalid region (tested).
  - Invalid means **unknown**. Downstream must not read it as "no edge". Use `detectable_mask(valid)` for the exact
    support.
  - On image_data, the median invalid fraction is 0.07%, and the maximum is 5% (gade_surabhi_015, a sun-washed scene).
- **`--sigma 2.0`**:
  - Real shadow edges are spatially soft (penumbrae) and the data has visible sensor noise. σ = 2 suppresses
    pixel-level noise and still localises edges to about 1 px (tested on synthetic steps).
  - The same σ is used for the stored magnitude and orientation, so they describe the edge Canny found.
- **`--threshold-mode quantile`, `--low 0.8`, `--high 0.9`**: an edge is seeded where the gradient is in the top 10%
  of the image's valid pixels and extended through the top 20%. A quantile threshold adapts to each scene, with no
  per-dataset tuning.
  - **Deviation from skimage's `use_quantiles`.** skimage takes its percentiles over the *whole* frame, including the
    border and masked pixels, whose magnitude is zero. That would lower the thresholds in proportion to the saturated
    area. Here the percentiles are taken over the eroded valid mask only, and the resulting values are passed to
    canny as absolute thresholds. The values used are stored in `meta["thresholds"]`.
  - **Consequence: about 4% of every image is edges** (median 3.9%, 1st–99th percentile 1.9–6.1% on image_data),
    because a fixed fraction of pixels passes the threshold.
    - Low-contrast scenes fill that budget with texture, such as asphalt grain or brick mortar.
    - High-contrast scenes spend it on their strongest boundaries.
  - **When to use absolute mode instead:** when you need the same physical contrast to mean the same thing in every
    image, e.g. "an illumination ratio of at least 1.5×". In the log domain with σ = 2, `--high ≈ 0.6` corresponds to
    about a 1.5× step (see Gradient scaling).

## Step detector (`--detector step`)

`edges/step_edges.py`, a port of `prototype_ref/stepdet.py` (v1) and `stepdet3.py` (v3). On the dev images its masks,
scales and contrasts are identical pixel for pixel to the prototype's. It's built for illumination edges: two-sided
steps in log luminance, at whatever scale they are sharp.

**Preprocessing** is `canny_edges.preprocess`, unchanged: luma, log domain, `eps = eps_rel × p99`, the same validity
mask. Then, for each σ in `--sigmas` (2, 4, 8, 16), fine to coarse:

1. **Canny at σ** with `mask=valid` and absolute thresholds `low = k·ln(r_lo)` and `high = k·ln(r_hi)`, where
   `k = 8/(σ√(2π))`.
   - k is the *asymptotic* Sobel peak per unit log step, used as written to match the prototype.
   - The exact peak for a step between two pixels is `4[Φ(0.5/σ) − Φ(−1.5/σ)]` per unit step (see Gradient
     scaling).
   - The asymptotic k is too high by 7.2% at σ = 2, 1.8% at σ = 4 and under 0.5% beyond. So at σ = 2 the effective
     ratios are r_hi ≈ 1.545 and r_lo ≈ 1.27, not 1.5 and 1.25.
2. **Step test.** For each Canny pixel p:
   - n is the edge normal, from Sobel of the mask-normalised Gaussian at σ (`smooth_and_gradient`);
   - `a = max(σ, 4)` and `d = 3a`;
   - `Sa` is the mask-normalised Gaussian of L at scale a, sampled at p ± d·n (bilinear, `mode="nearest"`).

   p is kept if `|Sa(p+dn) − Sa(p−dn)| ≥ ln(r_step)`, with `--r-step 1.4`. Lines (seams, grout, wires) and zero-mean
   texture have the same level on both far sides, so they fail (tested: a 3 px line is fully rejected; 2–4 px
   blobs give 0 edges, against 33,810 for vanilla).
3. **Fine-to-coarse fill-in.** At every scale after the first, a pixel is kept only if it is more than σ from every
   pixel already kept. Each edge is therefore reported once, at the finest scale that found it.

**`--persistence`** is the prototype's v3:
- An edge at σ also needs an accepted edge at the next coarser scale within `max(3, σ/2)` px.
- The coarsest scale uses `r_step_top = 1.6` instead.
- The step test is **signed**, `Sa(p+dn) − Sa(p−dn)` with n pointing dark → bright, as in stepdet3.py. v1 takes the
  absolute value. In practice both keep the same steps, because n is the gradient direction.

**Outputs.**
- `magnitude` and `orientation` are taken at each pixel's selected scale.
- `scale` and `step_contrast` are extra npz arrays.
- Every parameter is in the config, and so in `meta["config"]` and `run_config.json`. That includes `d_mult = 3`,
  `a_min = 4` and `r_step_top = 1.6`, which have no CLI flags.

**Refused combinations.**
- `--channels union`: the detector was only validated on luma.
- `--domain linear`: the thresholds are log illumination ratios, so in the linear domain they'd be meaningless.

**Known behaviours** (for downstream):
- **Wide penumbrae: the edge lands near the dark end.** For a ramp that's linear in intensity, the log gradient peaks
  at its dark end (`d ln I/dx = I′/I` is largest where I is smallest), and smoothing pulls the edge back in a little.
  Measured on a 3× ramp 30 px wide: one contour at σ = 4, 6 px into the ramp from the dark end, 9 px from its midpoint.
  Downstream matching should use `scale` (and the ramp width it implies) as the relaxation width, not a fixed 1–2 px.
- **Sunlit grass still produces false positives.** Its blades are separated by deep shadows, so they really are
  two-sided steps. On dev, step cuts canny's false positives in the negative boxes from 49.5 to 26.7 per 1000 px on
  079 and from 65.5 to 45.9 on 080, against 40.4 → 0.7 on 070 (walls and pavement). `--persistence` roughly halves
  what's left (17.6 and 23.8), at a cost in recall.
- **Prototype quirk kept, in persistence mode.** When the next coarser scale has *no* accepted edges, scipy's distance
  transform of an all-background mask measures distance to the outside of the frame. Edges within `max(3, σ/2)` px of
  the image border then pass the persistence check. This is kept for fidelity to the prototype. It only matters
  for images with no coarse-scale steps at all.
- **Runtime:** about 0.6–0.7 s per image on one core, 2–3× canny's.

## Evaluation (`edges/eval/`)

```bash
env -u PYTHONPATH uv run --project edges python -m edges.eval.run --split dev --reference edges/prototype_ref
env -u PYTHONPATH uv run --project edges python -m edges.eval.run --split dev \
    --detectors canny step "step:persistence=true,r_step=1.3" --out edges/eval/results/dev_sweep
```

**Detectors** are given as `name[:key=value,...]` over the config fields, e.g. `canny:sigma=4` or
`step:sigmas=2/4/8`. The default list is:
- `canny`
- `canny:sigma=4`, same quantile mode
- `step`
- `step:persistence=true`
- `step:r_step=1.0`, the ablation: multi-scale Canny with no step test

Each detector runs through the same `detect` / `detect_step` code as the batch CLI.

### Labels: `edges/eval/labels/<split>/<stem>.json`

```json
{
 "stem": "taiwei_cui_079",
 "image": "depth_and_surface_normal_edges/taiwei_cui_079.tif",
 "boundaries": [
  {"dark_seed": [150, 450], "lit_seed": [60, 350], "roi": [40, 330, 250, 580]}
 ],
 "negatives": [[330, 720, 520, 880]]
}
```

- **Label coordinates are (x, y) = (col, row)**, the reverse of the edges' `coords`. Boxes are half-open: cols
  x0..x1−1, rows y0..y1−1, in the stored frame.
- A **boundary** is one illumination edge: a seed on its dark (shadow) side, a seed on its lit side, and an ROI that
  contains it.
- A **negative** is a box of texture with no illumination change.
- `image` is relative to `--images` (default `image_data`). When it's omitted, the stem must be unique under
  `--images`.
- **Splits:**
  - `dev` is `prototype_ref/gt_specs.py` converted by `python -m edges.eval.convert_prototype_specs` (10 images,
    26 boundaries).
  - `heldout` is for labels that are never used to choose parameters (see `labels/heldout/README.md`). The eval
    refuses a heldout stem that's also in dev, or a heldout image byte-identical to a dev image.
  - **Leak risk:** the 10 dev images are also in `image_data/val_set/` as byte-identical copies.

### Ground truth (exact port of `make_gt.py`)

For each boundary:
1. Smooth L with a σ = 3 mask-normalised Gaussian to get S.
2. Take the 9×9 median of S at each seed, and set `mid` to the mean of the two. A boundary whose dark median isn't
   below its lit median is reported as `BAD SEED` and skipped.
3. Find the 4-connected component of `S < mid` that contains the dark seed, inside the ROI expanded to include both
   seeds ± 5 px.
4. Take its inner boundary, restricted to the ROI shrunk by 3 px and to the valid mask cross-eroded 3 times.
5. Keep a boundary point p if, for some t ∈ {6, 15, 30}, `S(p+tn) − S(p−tn) ≥ (lit − dark)/2` (bilinear,
   `mode="constant"`). This admits both sharp shadow edges and soft ones with wide penumbrae.

GT preprocessing is the default luma/log config, the same for every detector.

**Check the labels before trusting any metric:** `results/<split>/gt/<stem>_gt.png` shows the GT (magenta), the ROIs
(yellow, labelled with the measured ratio and the GT pixel count), the negative boxes (cyan) and the dark and lit
seeds (blue and orange).

### Metrics (port of `evaluate.py` and `evaluate2.py`)

| metric | definition |
|---|---|
| `r3`, `r6` | fraction of GT pixels within 3 / 6 px of a detection (distance transform of the detection mask, read at the GT pixels) |
| `r3o` | orientation-aware recall at 3 px: 12 bins of gradient direction (30° each, polarity kept), match allowed in the same or an adjacent bin. Detections take their direction from σ = 2 smoothing, for every detector (as in the prototype); GT from σ = 3 |
| per boundary | `r3`, `r6`, `r3o` over that boundary's GT pixels; `n_boundaries_r6_lt_0.5` and `n_boundaries_r3o_lt_0.8` count the weak ones |
| `fp_per_1k_neg` | 1000 × the fraction of the valid negative-box pixels that are detections |
| `edge_pct` | 100 × detections / all pixels |

- **Aggregation, as in the prototype:** recalls are pooled over all GT pixels; `fp` and `edge_pct` are averaged
  over images.
- **One deliberate difference: the distance to an empty set is +∞.** In the prototype, an orientation bin with no
  detections "matched" GT pixels near the image border; that's the scipy quirk described under the step detector.
  `summary.csv`'s `max_recall_change_if_prototype_edt` shows the effect, which is 0 on dev.

### Outputs: `edges/eval/results/<split>/`

| file | contents |
|---|---|
| `summary.csv` | one row per detector |
| `per_image.csv` | one row per (detector, image) |
| `per_boundary.csv` | one row per (detector, image, boundary), with the boundary's measured ratio |
| `compare/<stem>.png` | vanilla (red) next to step (green shades by scale: σ 2 lime, 4 yellow-green, 8 mint, 16 dark teal); GT in magenta under both; per-image metrics in the header. Pick the pair with `--compare` |
| `gt/<stem>_gt.png`, `gt/<stem>.npz` | GT overlay; GT / GID / NEG arrays |
| `eval_config.json` | detector configs, label hash, image paths, versions, git, timestamp. Like a run folder, a results folder refuses a different detector list, labels or images unless `--overwrite` |
| `reference_check.csv` | with `--reference prototype_ref`: ours against the prototype's numbers, per metric, with tolerance and pass |

### Dev results

They reproduce `prototype_ref/results.json` and `results2.json` exactly: zero difference on every metric, on every
per-image `r6`, and on every per-image GT pixel count.

| detector | R@3 | R@6 | R@3 oriented | worst boundary R@6 | boundaries R@6 < 0.5 | boundaries R@3o < 0.8 | FP / 1k neg | edge % |
|---|---|---|---|---|---|---|---|---|
| canny | 0.851 | 0.951 | 0.847 | 0.53 | 0 / 26 | 6 | 24.1 | 3.93 |
| canny σ=4 | 0.808 | 0.914 | 0.807 | 0.43 | 2 / 26 | 7 | 5.1 | 1.87 |
| step | 0.876 | 0.977 | 0.871 | 0.82 | 0 / 26 | 6 | 8.9 | 2.85 |
| step `--persistence` | 0.835 | 0.948 | 0.832 | 0.74 | 0 / 26 | 8 | 5.1 | 1.85 |
| step `--r-step 1.0` (ablation) | 0.887 | 0.980 | 0.882 | 0.85 | 0 / 26 | 4 | 41.3 | 5.64 |

How to read the table:
- **Step test vs ablation:** the step test removes 78% of the multi-scale false positives (41.3 → 8.9) for 0.003
  of R@6.
- **step vs canny:** step beats canny on recall and on its worst boundary, at about a third of canny's false
  positives.
- **`--persistence`:** it buys canny-σ=4-level false positives without canny σ=4's two missed boundaries.

**These are dev numbers, from the 10 images the method was designed on.** Treat them as a development reference, not
as a generalisation estimate; that's what `heldout` is for.

## Input assumptions (checked on image_data, 563 files)

- **Format:** every file is a single-page, LZW-compressed, 3-channel uint16 RGB TIFF, already demosaiced. In every
  channel of every file, the 2×2 phase means agree to within 1.3%, so there's no Bayer pattern. None has an Orientation tag.
- **Sizes:** they vary more than 1023×768.

  | size (H × W) | files |
  |---|---|
  | 1023×768 | 288 |
  | 1020×768 | 143 |
  | 1365×768 | 59 |
  | 768×1023 | 32 |
  | other near-1024 and near-1365 sizes, portrait and landscape | 41 |

  The tool is size-agnostic and works at native resolution.
- **Refused:** multi-page TIFFs, CFA (Bayer) TIFFs, and arrays that aren't (H, W) or (H, W, 3). Each of these
  becomes an `error` row. Planar (C, H, W) storage is read as (H, W, C).

## Tests

`edges/tests/test_canny_edges.py` covers:
- **Frame:** vertical and horizontal steps at 1023×768 and 768×1023 are found within 1 px of the true edge, rows and
  columns aren't swapped, and the orientation sign is correct.
- **dtype:** uint16 and float32 copies give equal edges, both with the same values and with values normalised to
  [0, 1].
- **Log domain:** contrast invariance (a 4× step at two brightness levels) and global-exposure invariance.
- **Saturation:** no edges inside, or right next to, a saturated region, plus a control run with the check disabled.
- **Fidelity:** the Gaussian and mask erosion are identical to skimage's internal ones, and the gradient-scaling
  formula holds.
- **I/O:** the coords↔mask round trip is exact, save/load round-trips, the PNG matches `coords`, the Orientation tag
  isn't applied, and multi-page files are refused.
- **Batch CLI:** the nested tree is mirrored, `.TIFF` is matched, hidden files are skipped, a broken file is logged
  and the run carries on, reruns skip finished files, and a config change is refused.

`edges/tests/test_step_edges.py` covers:
- **Soft step:** a 3× step with a 30 px ramp that's linear in intensity gives one contour within 10 px of the ramp,
  for both orientations and both image shapes.
- **Lines and texture:** a 3 px dark line is rejected while a 3× step next to it is kept; random 2–4 px texture
  blobs give under 10% of vanilla's edges.
- **Outputs:** the `scale` / `step_contrast` arrays and `meta`; the config is validated (`union` and `linear` are
  refused).
- **Backward compatibility,** against the frozen fixture `tests/data/pre_step/`:
  - `--detector canny` output arrays and the PNG are byte-identical to before this change;
  - a pre-change npz still loads;
  - a pre-change run folder, with no `"detector"` key, still resumes;
  - a second detector into that folder is refused.
- **Batch:** the step detector runs through the batch CLI, and flags that don't apply to the chosen detector are
  refused.
- **Eval:** GT construction is deterministic and lands on the true boundary; labels round-trip through JSON and match
  `gt_specs.py`; the metrics give 1 for a perfect detection and 0 for an empty one.
