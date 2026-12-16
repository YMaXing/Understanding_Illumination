# ISD maps and log-chromaticity images

Tools for estimating pixel-wise **ISD** (illuminant spectral direction) maps from
linear RGB images and using them to produce **log-chromaticity** images, in which
the shading/shadow component along the ISD is projected out.

ISD maps come from one of two sources:

- **ViT prediction**: `ViT_Patch2Patch_ver3` with the `vit_12_linear.pth` checkpoint.
- **Ground truth**: sparse click annotations interpolated into dense maps.

```
images (.tif) ──► ViT (model/) ──────────────┐
                                             ├──► <stem>_isd.tiff ──► log-chroma ──► <stem>_chroma16.tiff / _chroma8.png
annotations (.csv) ──► generate_isd_map.py ──┘          │
                                                        └──► isd_viz.py ──► <stem>_isd_preview.png

images (.tif) ──► clustering/lcp2d_shared.py ──► <stem>_lcp.npz, _C1.tiff, _C2.tiff   (shared-plane coords for clustering)
```

## Repository layout

The layout is required: `model/model_utils.py` resolves the checkpoint as
`<repo>/model/vit_12_linear.pth`, and `lcp2d_shared.py` resolves relative paths
against its parent's parent, i.e. the repo root.

```
repo/
├── model/
│   ├── map_ViT_models.py        # ViT architecture (ViT_Patch2Patch_ver3)
│   ├── model_utils.py           # load_model(), ISDMapEstimator
│   └── vit_12_linear.pth        # checkpoint — NOT in the repo, obtain separately
├── clustering/
│   └── lcp2d_shared.py          # must stay one level below the repo root
├── log_chroma_utils.py          # per-pixel log-chroma projection (library)
├── generate_isd_map.py          # annotations -> dense ground-truth ISD maps
├── make_isd_and_logchroma.py    # end-to-end: images -> ISD maps + log-chroma
├── isd_viz.py                   # rescaled ISD previews (visualization only)
├── pyproject.toml / uv.lock
└── data/                        # default input folder for lcp2d_shared.py
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Run all commands from the repo root.

```bash
uv sync                          # if pyproject.toml + uv.lock are present

# first-time setup otherwise:
uv init --bare --python 3.12
uv add numpy scipy opencv-python-headless tifffile imagecodecs torch
```

Check the install:

```bash
uv run python -c "import torch, cv2, scipy, tifffile, imagecodecs; print(torch.__version__, torch.cuda.is_available())"
```

Notes:

- Use `opencv-python-headless`, not `opencv-python`, on servers. The GUI build fails with
  `libGL.so.1` errors, and the two packages conflict.
- `imagecodecs` is required: tifffile cannot read LZW-compressed TIFFs (cv2's default) without it.
- **CUDA.** PyPI's Linux torch wheels are CUDA builds. If `torch.cuda.is_available()` is
  `False` on a GPU node, the build is likely newer than the driver supports (`nvidia-smi`
  shows the maximum CUDA version). Pin torch to the matching PyTorch index in `pyproject.toml`,
  then run `uv sync`:

  ```toml
  [tool.uv.sources]
  torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]

  [[tool.uv.index]]
  name = "pytorch-cu128"                       # match nvidia-smi
  url = "https://download.pytorch.org/whl/cu128"
  explicit = true
  ```

  For a CPU-only Linux machine, use `https://download.pytorch.org/whl/cpu`.
- macOS runs on CPU: `ISDMapEstimator` supports `cpu` and `cuda` only.

## Input images

Inputs must be demosaiced, three-channel **linear** RGB TIFFs, either uint16 or float in [0, 1].
Bayer mosaics, grayscale images, multi-page TIFFs and gamma-encoded images are not supported.
`lcp2d_shared.py` additionally requires the TIFF photometric tag to be RGB and the orientation tag to be 1.

## Quick start

```bash
# ISD maps from the ViT + log-chroma images
uv run python make_isd_and_logchroma.py data/images out/

# Ground-truth ISD maps from annotations, then log-chroma from them
uv run python generate_isd_map.py annotations.csv images.csv data/images data/isd_gt --size-suffix .tif --preview
uv run python make_isd_and_logchroma.py data/images out_gt/ --isd-dir data/isd_gt

# Look at any ISD map
uv run python isd_viz.py out/
```

## Scripts

### `make_isd_and_logchroma.py` — end-to-end ISD + log-chroma

```bash
uv run python make_isd_and_logchroma.py INPUT OUTPUT_DIR [options]
```

`INPUT` is a `.tif`/`.tiff` file or a folder of them.

| Option | Effect |
|---|---|
| *(default)* | Predict ISD with the ViT at 512×512, then resize back to full resolution (same convention as `lcp2d_shared.py`). |
| `--isd-dir DIR` | Skip the ViT and use existing `DIR/<stem>_isd.tiff` maps, e.g. from `generate_isd_map.py`. No ISD map is written. |
| `--full-res` | Run the ViT at native resolution instead (ver3 reflect-pads to a multiple of 16 and interpolates the positional embedding). |
| `--anchor A` | Log-space anchor for the projection (default 10.4). |
| `--device {auto,cpu,cuda}` | Default `auto`. |
| `--no-preview` | Don't write `<stem>_isd_preview.png`. |

Outputs per image: `<stem>_isd.tiff` (ViT route only), `<stem>_chroma16.tiff`,
`<stem>_chroma8.png` and `<stem>_isd_preview.png`. See [Output formats](#output-formats).

512 versus native resolution is an open choice. Resizing to 512×512 is anisotropic for
non-square images; native resolution may be off the training distribution. Compare both
against ground-truth ISD maps (angular error) on annotated images before switching.

### `generate_isd_map.py` — ground-truth ISD maps from annotations

```bash
uv run python generate_isd_map.py SOURCE_CSV IMAGES_CSV SIZE_DIR OUTPUT_DIR [options]
```

- `SOURCE_CSV`: annotations with columns `filename, click_row, click_col, ndiff_logR, ndiff_logG, ndiff_logB`.
- `IMAGES_CSV`: any CSV whose `filename` column lists the images to build.
- `SIZE_DIR`: images used only for their height and width, matched as `<basename><size-suffix>`.

| Option | Effect |
|---|---|
| `--method {linear,nearest,cubic,rbf}` | `linear` (default) and `cubic` triangulate inside the convex hull and fill outside it with nearest-neighbour; `nearest` is Voronoi; `rbf` is a thin-plate spline (global, extrapolates). |
| `--size-suffix S` | Default `_seg.png`. Use `.tif` with `SIZE_DIR` set to the image folder if you have no seg maps. |
| `--scale X` | Magnitude of the stored unit vectors (default 65535). |
| `--preview` | Also write `<basename>_isd_preview.png`. Off by default. |

Images with no annotations or no size reference are skipped with a warning.

### `isd_viz.py` — rescaled ISD previews

```bash
uv run python isd_viz.py PATH [PATH ...] [-o OUT_DIR]
```

`PATH` can be:

- an ISD file: `*.tif`/`*.tiff`, `*.npy`, or `*.npz` with key `isd_map`, as written by `lcp2d_shared.py`;
- a folder, which is scanned for `*_isd.tif[f]`, `*_isd.npy` and `*_lcp.npz`.

Each input produces `<base>_isd_preview.png`, written beside it or into `OUT_DIR`.

ISD TIFFs look **white** in normal viewers. They are float32 with values around 25k–46k,
which viewers clip to 1. Even after dividing by 65535 they look nearly uniform, because ISD
direction typically varies by only a few degrees across an image.

The preview stretches each channel to its own [min, max] within the image. Colors therefore show
*relative* spatial variation in that image only: they are not the ISD's true hue and are not
comparable across images. A stats line gives the actual scale:

```
unit ISD R [0.582, 0.594]  G [0.593, 0.603]  B [0.535, 0.552] | deviation from mean: median 0.16 deg, max 0.61 deg
```

NaN or zero pixels (invalid) are black. Use from Python:
`from isd_viz import load_isd, write_preview`.

### `clustering/lcp2d_shared.py` — shared-plane 2D coordinates for clustering

For each image, this script averages the unit ISDs over valid pixels into one shared direction *n*,
projects log RGB onto the plane perpendicular to *n*, and stores the signed 2D coordinates `C1`, `C2`.
The plane is defined per image, so coordinates are not comparable across images.
This is **not** a log-chroma image: no exponentiation, channel-sum normalization or quantization is applied.

```bash
uv run python clustering/lcp2d_shared.py                                  # data/ -> results/
uv run python clustering/lcp2d_shared.py --input-dir data/images --output-dir results
uv run python clustering/lcp2d_shared.py --single data/images/x.tif --isd-map x_isd.npy
```

Relative paths resolve against the repo root, not the current directory.

| Option | Effect |
|---|---|
| `--single FILE` / `--input-dir DIR` | Input (default `data/`). |
| `--output-dir DIR` | Default `results/`. |
| `--isd-map FILE` | Precomputed ISD, `.npy` or `.npz` (key `isd_map`), R,G,B order. Only with `--single`. |
| `--model-root`, `--model-path` | Override where the model code and checkpoint are found. |
| `--black-level`, `--white-level` | Sensor levels; set `--white-level` for 12/14-bit data stored in uint16. |
| `--shared-isd NX NY NZ` | Use this ISD direction instead of the per-image mean. |
| `--anchor A` | Default 10.4. |
| `--overwrite` | Required to replace existing outputs. |

To use an ISD TIFF as `--isd-map`, convert it first with cv2, not tifffile (see channel order below):

```bash
uv run python -c "import cv2, numpy as np; np.save('x_isd.npy', cv2.imread('x_isd.tiff', -1))"
```

`<stem>_lcp.npz` contains:

- `lcp` (H×W×2), `basis` (3×2), `shared_isd`, `anchor`;
- `isd_map` (unit, R,G,B order, NaN where invalid), `isd_angle_degrees`, `projected_log_rgb`;
- the masks `valid_mask`, `valid_isd`, `valid_positive_rgb`, `saturated_mask`;
- `mean_isd_resultant_length` and `metadata_json`.

`_C1.tiff` and `_C2.tiff` are float32 single-channel images with NaN at invalid pixels.
Use `valid_mask` when clustering.

### Libraries

**`log_chroma_utils.py`.** Per-pixel projection: log RGB → remove the component along the
pixel's ISD → exp → sum-normalize. Its `main()` is a demo with hardcoded paths.

```python
from log_chroma_utils import LogChromaUtils as LCU
img = LCU.load_tiff("x.tif", as_float=False, as_rgb=True)                     # RGB
isd = LCU.load_tiff("x_isd.tiff", expected_shape_hw=img.shape[:2],
                    as_float=True, as_rgb=False)                              # R,G,B array order
res = LCU.get_log_chroma(img, isd, anchor=10.4)
# keys: projected_log_rgb, linear_chroma, chroma_uint16, chroma_8bit
```

`get_log_chroma` rejects ISD maps with any negative component. `make_isd_and_logchroma.py`
handles this by flipping each pixel's ISD to a positive sum, which leaves the projection unchanged.

**`model/model_utils.py`.**

```python
from model.model_utils import load_model, ISDMapEstimator
model, weights = load_model("vit")
est = ISDMapEstimator(model, str(weights), device="cuda")
isd_rgb, _ = est.predict(img_bgr01)   # float32 BGR in [0,1] -> unit ISD, R,G,B order
```

`predict()` clips its input to [0, 1], so passing raw uint16 silently produces a binary image.
`load_model("resnet")` needs `unet_models3.py`, which is not in the repo.

## Output formats

| File | Type | Content | Read with |
|---|---|---|---|
| `<stem>_isd.tiff` | float32, 3-ch, uncompressed | unit ISD × 65535 | `cv2.imread(p, -1)` → R,G,B array order; or `load_tiff(as_float=True, as_rgb=False)` → unit vectors |
| `<stem>_isd_preview.png` | uint8 | per-channel-stretched ISD | any viewer (visualization only) |
| `<stem>_chroma16.tiff` | uint16 | log-chroma: round(chroma × 65535), R+G+B = 1 per pixel | any viewer; use this file for analysis |
| `<stem>_chroma8.png` | uint8 | the same data as chroma16, requantized to 8 bits | viewing only; bands in smooth regions |
| `<stem>_lcp.npz`, `_C1/_C2.tiff` | float32 | shared-plane coordinates | see `lcp2d_shared.py` above |

**Channel order.** ISD TIFFs are written with cv2 from an R,G,B-ordered array. cv2 round-trips
that order, but **tifffile reads the same file as B,G,R**. Always read ISD TIFFs with cv2 or
`load_tiff(..., as_rgb=False)`.

`chroma16` and `chroma8` differ only in quantization: steps of about 1.5×10⁻⁵ versus about 0.004.
Neither is gamma-corrected or stretched, so both look darkish, with each channel around 1/3 of full scale.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| ISD maps are completely white | Expected; see `isd_viz.py`. |
| `Weights only load failed` / `UnpicklingError` | torch ≥ 2.6 defaults to `weights_only=True`. Add `weights_only=False` to `torch.load` in `model/model_utils.py` (trusted checkpoint only), or `uv add "torch<2.6"`. |
| `Model checkpoint not found` / `vit_12_linear.pth not found` | Put `vit_12_linear.pth` in `model/`, or pass `--model-path` to `lcp2d_shared.py`. |
| `ImportError: libGL.so.1` | Replace `opencv-python` with `opencv-python-headless`. |
| `COMPRESSION.LZW requires the 'imagecodecs' package` | `uv add imagecodecs`. |
| `sr_map values out of range [0,1]` | Negative ISD components passed to `LogChromaUtils` directly; flip each pixel to a positive sum first. |
| `warning: X% px with mixed-sign ISD, clipped to 0` | Those pixels' directions were altered before projection. A non-trivial fraction suggests poor ISD quality there. |
| `An output already exists` (`lcp2d_shared.py`) | Use a new `--output-dir` or `--overwrite`. |
| `Expected RGB TIFF photometric interpretation` / `Orientation must be 1` | Re-save the image as a plain RGB TIFF with orientation applied. |
| `CUDA unavailable` / `torch.cuda.is_available()` is `False` | See the CUDA note under [Setup](#setup). |
