# Setting up the annotation tool on a new machine

For a second annotator working on their own laptop. You will clone the repository, point it at your copy of the
image set, import the overlay maps the project lead sends you, and start the tool. Nothing you build (caches, maps)
goes into git; only your annotation files do.

Total time: about 20 minutes, most of it waiting for `uv sync` and `prepare.py`.

## Prerequisites

- **uv** (the Python package manager): <https://docs.astral.sh/uv/getting-started/installation/>. uv installs the
  right Python (3.12) by itself.
- **git**.
- **On Windows: WSL2** with Ubuntu (`wsl --install` in an administrator PowerShell, then reboot). Run every command
  below inside WSL. Open the tool in your normal Windows browser at `http://localhost:8765/`.
- **The image set**: the project's `val_set` folder (503 `.tif` files; every image we annotate is in it). It can be
  anywhere on your disk.
- **Disk space**: about 1 GB for the tool's cache.

## Steps

1. **Clone** the repository and switch to the metrics branch:

   ```
   git clone <repository URL> codebase
   cd codebase
   git checkout metrics-v1
   ```

2. **Install** the environment (Python 3.12 and the pinned packages from `metrics/uv.lock`):

   ```
   cd metrics
   env -u PYTHONPATH uv sync
   cd ..
   ```

   (`env -u PYTHONPATH` keeps other Python installations, for example ROS, out of the way. It is harmless otherwise.)

3. **Tell the tool where your images are.** Copy the example local config and edit one line:

   ```
   cp metrics/config.local.example.yaml metrics/config.local.yaml
   ```

   In `metrics/config.local.yaml`, set:

   ```
   dataset:
     val_set: /path/to/your/val_set
   ```

   On WSL, a Windows folder `D:\data\val_set` is `/mnt/d/data/val_set`. This file is yours: git ignores it.

4. **Check the setup:**

   ```
   metrics/run.sh doctor.py
   ```

   It checks Python and the packages, your image folder, every image's SHA-256 against the annotation files, and
   the tool's cache. Each problem comes with a `fix:` line. At this point it will still report the cache as missing
   (step 6) and overlays as absent (step 5). Everything else should be `ok`.

   If it reports a SHA-256 mismatch: your copy of an image differs from the one the pairs were placed on (for
   example re-saved by a photo app). Get the original file from the project lead. Never annotate a mismatched image.

5. **Import the overlay maps.** The project lead sends you an archive (`overlays_<date>.tar.gz`). The maps come
   from detector pipelines you do not need to run (one needs a large depth network on a GPU). Import it:

   ```
   metrics/run.sh tools/overlays.py import /path/to/overlays_<date>.tar.gz
   ```

   It checks every file's hash and refuses images whose SHA-256 differs from yours. Without the archive the tool
   still works, but overlays show as n/a and targeted s pairs are disabled.

6. **Build the cache** (the display data for each image; about 2 minutes for 100 images):

   ```
   metrics/run.sh annotate/prepare.py
   ```

   Run `metrics/run.sh doctor.py` again: it should now print `READY`.

7. **Start the tool:**

   ```
   metrics/annotate/run.sh
   ```

   Open `http://localhost:8765/`, then follow `docs/ANNOTATION_GUIDE.md` from section 1, step 5.

To stop the tool, press **Ctrl+C** in the terminal. To start it again later, only step 7 is needed.

## Sharing your work (how we merge)

Each image has its own annotation file (`metrics/annotations/<image>.json`), and each of us annotates different
images, so our changes almost never touch the same file. Only two kinds of file can conflict:

- `metrics/annotations/annotators.json` (the list of name tags), when we each add a name;
- the image lists in `metrics/config.yaml`, if the project lead adds images.

To send your work:

1. Commit only your annotation files (not caches, not `config.local.yaml`; git ignores those anyway):

   ```
   git add metrics/annotations/
   git commit -m "annotations: <images>"
   git push
   ```

2. The project lead pulls and merges. If both of you changed `annotators.json`, keep both names (the file is a
   list).

If you ever work on the same image on two machines, do not merge with git. Copy the other machine's
`metrics/annotations/` folder and use the merge tool, which unions pairs by id and reports conflicts instead of
overwriting:

```
python3 metrics/annotate/merge.py --from /path/to/other/annotations            # dry run: shows what would change
python3 metrics/annotate/merge.py --from /path/to/other/annotations --apply
```

## For the project lead: building the detector maps for all 100 images

The overlays (and, for training, the loss weights) come from the repository's frozen pipelines. On the lead's
machine (GPU, the `geometry/dedicated` and `log_chromaticity` environments, the DA3 checkout):

```
STEMS=$(python3 -c "import json; print(' '.join(x['stem'] for x in json.load(open('metrics/splits/split100.json'))['images']))")

# 1. geometry (DA3, GPU) -> ISD maps -> raw step -> default-arm weights (illum, w_illum, w_union), one folder
loss/run.sh unified_weight.py run --images image_data/val_set --stems $STEMS --out loss/outputs/split100

# 2. the default arm's material edges (frozen runner; refuses if a frozen file changed)
illumination_edge/run.sh glossy_h35sb.py run --stems $STEMS --img-dir image_data/val_set \
    --isd-dir loss/outputs/split100/isd --raw-dir loss/outputs/split100/candidates/step_raw \
    --geom-dir loss/outputs/split100/geometry/stage_b/geom_v1_1 --out loss/outputs/split100/det
```

Then point `metrics/config.local.yaml` at them for every image set (`dev_v2`, `heldout`, `glossy_dev`,
`glossy_confirm`, `draw54`):

```
maps:
  geom_v1_1: {dirs: {dev_v2: loss/outputs/split100/geometry/stage_b/geom_v1_1, ...}}
  smoothness_weight: {dev_v2: {dir: loss/outputs/split100/weights/default, key: w_union}, ...}
  illum_edges:       {dev_v2: {dir: loss/outputs/split100/weights/default, key: illum}, ...}
  material_edges:    {dev_v2: {dir: loss/outputs/split100/det/h29_h35sb, key: material}, ...}
```

and rebuild the cache and export the archive for the second annotator:

```
metrics/run.sh annotate/prepare.py
metrics/run.sh tools/overlays.py export --out overlays_$(date +%F).tar.gz
```

## What the tool needs from outside metrics/

| needed | why | in git? |
|---|---|---|
| `illumination_edge/common.py` | the ℓI loader hook (`load_rgb`, `log_rgb`) and the sensor-noise model (`estimate_noise_robust`) | yes |
| `log_chromaticity/material_edges.py` | imported by `common.py` at import time, but unused by the hooks | **no** (git-ignored): an inert placeholder is used, and doctor reports it |
| `illumination_edge/heldout_frozen/sample.json` | the FRESH_PROTOCOL exclusion span for image draws | yes |
| the four migrated source pair files under `illumination_edge/` | only `migrate_v0.py verify` and its test | yes |
| the image set (`val_set`) | images | no: `dataset.val_set` in `config.local.yaml` |
| detector maps (`loss/outputs/`, `illumination_edge/outputs/`, `geometry/.../baseline_output/`) | overlays, `geom_cross`, dense diagnostics | no: overlay archive, or `maps.*` in `config.local.yaml` |
| `illumination_edge/outputs/annotate/frozen_v2_pairs_fullres.csv` | the parity test only (it skips without it) | no |
| Windows Chrome + PowerShell | the browser self-test only | no: `tools.*` in `config.local.yaml` |

The display transform (99.5th-percentile scaling, gamma 2.2) is reimplemented in `metrics/annotate/lib.js` for
display only; ℓI itself always comes from the loader hook.
