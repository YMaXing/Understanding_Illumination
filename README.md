# Understanding Illumination

Separating a single linear 16-bit RGB photograph into **illumination** (shading and shadows) and **reflectance**
(surface colour), I = R · L. The method frozen at the end of the project is **configuration 3**, a *per-image
optimum*: hand-designed and pretrained edge detectors produce per-pixel evidence. A short pipeline turns that
evidence into loss inputs ("bundles"). A convex loss is then minimised for that one image on the GPU. Nothing is
trained per image.

This is the CS 7980 research capstone codebase (Northeastern University, Seattle). The final report is in
`report/final_report/main.tex`.

## How configuration 3 works

```
raw TIFF ─► ISD ViT (log_chromaticity)       illuminant spectral direction n per pixel
        ─► step detector (edges, illumination_edge)    shadow / shading step edges
        ─► geometry (geometry/dedicated: Depth Anything 3 + GeoCalib)   depth, normals, sky
        ─► export fields (illumination_edge)  material edges (H29) and the release rule (H35-SB)
        ─► edge_pipeline                      relaxation weights, contour scores, region merge (S1 → S2)
        ─► bundle  ─► per-image optimum (training/)   primal–dual solve at a 20,000-iteration cap → R, L
```

One command runs every stage for one image (GPU required):

```bash
edge_pipeline/run.sh tools/e2e_optimum.py path/to/image.tif --out /path/to/workdir
```

It writes `<stem>_R.tiff`, `<stem>_L.tiff`, `<stem>_optimum.npz/.json` and `timing.json` into the work folder.
`methods_optimum.md` describes each stage with file and line references.

## Repository layout

| folder | contents |
|---|---|
| `edge_pipeline/` | evidence → weights → regions → bundles; `tools/e2e_optimum.py` (the runner); `configs/`; `docs/METRICS.md` |
| `illumination_edge/` | illumination / material edge detectors, frozen detector snapshots (`frozen/`), export fields; `DECISIONS.md`; `report_assets/` scripts |
| `edges/` | the step-edge detector and the Sobel base detector |
| `geometry/dedicated/` | the geometry stage (`geometry/baseline/` is a frozen earlier version) |
| `log_chromaticity/` | ISD ViT (`make_isd_and_logchroma.py`), log-chromaticity utilities, the material-edge detector |
| `training/` | the solver (`training/training/`) and its tools (`training/tools/`: e2e_solve, pipeline study, evaluation) |
| `metrics/` | sparse pair-annotation metrics and the browser annotation tool (`metrics/annotate/`); annotations in `metrics/annotations/` |
| `pipeline/` | an alternative depth / ISD / U-Net training pipeline (Sanvidha Haribhakta) |
| `point-annotator/` | the click tool for ground-truth ISD annotations |
| `report/`, `scripts/` | the final report (LaTeX), its figures and the scripts that build its figures and tables |
| `reports/section4/`, `loss/` | an earlier report section's map builder and the unified-weight exporter it uses |
| `cpu_solve/` | the CPU solver feasibility study (results in `cpu_solve/RESULTS.md`) |

## Records

- `illumination_edge/DECISIONS.md` and `edge_pipeline/docs/METRICS.md` are **authoritative**: every registered
  definition, ruling and result, in order. New entries are appended; existing blocks are never edited.
- `methods_optimum.md`: configuration 3 stage by stage. `methods_facts.md`: a methods fact sheet.
- `CLEANUP_LOG.md`: the December 2026 repository cleanup, with every deleted output and its regeneration command.
- `DATA_MANIFEST.txt`: SHA-256 of every raw image (`sha256sum -c DATA_MANIFEST.txt` verifies a copy).
- The definitive pair annotations are frozen at git tag `annotations-v1.1`.

## Setup

### 1. Data roots (`project_paths.py`)

The repository never hard-codes a path outside itself. Every data root comes from `project_paths.py`. Its defaults
assume this layout: the repository sits next to the shared folders `pipeline_study/`, `report_assets/` and
`artifacts/`, and holds `image_data/` itself. To use a different layout, copy the template and edit it:

```bash
cp paths.example.json paths.local.json      # untracked; every key is optional
python3 project_paths.py check               # which roots exist
```

Any key can also be set with an environment variable, `UI_PATH_<KEY>` (for example `UI_PATH_PIPELINE_STUDY`). The
keys are:

| key | holds |
|---|---|
| `project` | the folder with the shared study folders |
| `main` | the checkout holding the canonical outputs |
| `pipeline_study`, `report_assets` | the shared study folders |
| `artifacts` | data relocated from old worktrees |
| `image_data` | the raw images |
| `vit_weights` | the ViT checkpoint |
| `da3` | the Depth Anything 3 clone |
| `scratch` | scratch space for one-off scripts |
| `chrome`, `powershell`, `win_temp` | Windows tools for the browser self-tests under WSL |

### 2. Data that is not in git

- **Raw images:** 603 linear 16-bit TIFFs, about 3.4 GB. Point `image_data` at them.
- **ISD ViT weights:** `vit_12_linear.pth` (1.1 GB). Point `vit_weights` at it.
- **Depth Anything 3:** a clone of its repository. Point `da3` at it.
- **Model caches:** the Depth Anything 3 metric-large and GeoCalib weights, in the Hugging Face cache. The runner
  works offline.

In a fresh clone, link these in place, and restore configuration 3's pinned score model from `edge_pipeline/pinned/`:

```bash
python3 project_paths.py setup
```

### 3. Python environments

Each component has its own [uv](https://docs.astral.sh/uv/) project with a committed `uv.lock`:

```bash
for p in log_chromaticity geometry/dedicated edges metrics; do (cd "$p" && uv sync --frozen); done
```

The `run.sh` wrappers (`edge_pipeline/run.sh`, `illumination_edge/run.sh`, `training/run.sh`) pick the right
environment. Run Python with `PYTHONPATH` unset (`env -u PYTHONPATH ...`), as the wrappers do, so that system
packages do not leak in. Image data is read and written with OpenCV and numpy only.

The SAM 2.1, DINOv2 / DINOv3 and ADE20K segmentation scripts (`training/tools/dino_feats.py`, `semseg_maps.py`,
`semseg_screen.py`, `edge_pipeline/tools/sam_dump.py`) use a separate pinned environment:

```bash
uv venv --python 3.12 segmodel/.venv && uv pip install --python segmodel/.venv/bin/python -r segmodel/requirements.txt
```

## Compatibility folders (temporary)

The branch `three-layer` (an active prototype, checked out in the worktree `codebase-3layer`) reads three data paths
inside two worktrees that were removed during the December 2026 cleanup. Small folders at those old paths keep it
working. Each holds only links into `<Project>/artifacts/` and a `README_COMPAT.txt`:

| folder | contents |
|---|---|
| `<Project>/codebase-prep-8a/` | `edge_pipeline/outputs/phase8j/ext/dms46` and `edge_pipeline/outputs/phase8i/sam/masks` (links) |
| `<Project>/codebase-reflection/` | `training/outputs/surface_picker` (link), plus `.git`: a `--shared`, `--no-checkout` clone holding only branch `reflection-sizing`, for three-layer's `git -C codebase-reflection show reflection-sizing:...` gate |

**Remove both folders when `three-layer` merges into `consolidated`** (after switching its paths to `project_paths`).

## Status

Configuration 3 is frozen. Train, val and test numbers are in the final report and in `DECISIONS.md`. Pre-cleanup
branch tips are kept as `archive/<branch>` tags.
