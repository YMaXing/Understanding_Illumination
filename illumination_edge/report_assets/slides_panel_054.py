"""Monday slides: adke_neel_054 panel row, rerunnable (da3 env).

    python slides_panel_054.py [--stem adke_neel_054] [--crop x0 y0 size]

Row 1: the input image, then the smoothness weight maps of arms a–e (and f when its bundle exists), read-only from
<Project>/pipeline_study/bundles/<bundle id>/<stem>.npz (key w; geometry none, so w = the illumination weight), on one
colour scale [0.05, 1]. Row 2: the same crop of each, on the cast shadow crossing the tactile paving (default x 150–450,
y 330–630, chosen by eye on the image, no labels). Image: canonical TIFF, cv2 (BGR→RGB explicit), display-scaled.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse

import cv2
import numpy as np

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note

BUN = PP.root("pipeline_study") / "bundles"
ARMRUN = [("a", "cfg3", "a_cfg3.g_none.r_frozen"), ("b", "cand", "b_disc_cand.g_none.r_frozen"), ("c", "dconf", "c_disc_conf.g_none.r_frozen"),
          ("d", "sconf", "d_soft_conf.g_none.r_frozen"), ("e", "cont", "e_sobel_cont.g_none.r_frozen"), ("f", "ceil", "ceiling_contour_weight")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="adke_neel_054")
    ap.add_argument("--crop", nargs=3, type=int, default=[150, 330, 300], metavar=("X0", "Y0", "SIZE"))
    a = ap.parse_args()
    P = Part(f"slides_panel_{a.stem}", "Monday slides, panel row")
    tif = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "e2e_cfg3" / a.stem / "images" / f"{a.stem}.tif"
    P.src(tif, "canonical image")
    rgb = cv2.cvtColor(cv2.imread(str(tif), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)
    rgb = np.clip(rgb / np.percentile(rgb, 99.5), 0, 1) ** (1 / 2.2)
    maps = []
    for k, key, run in ARMRUN:
        f = BUN / run / f"{a.stem}.npz"
        if not f.exists():
            continue
        P.src(f, "pipeline-study bundle (read-only)")
        w = np.load(f)["w"].astype(np.float64)
        assert w.shape == rgb.shape[:2]
        maps.append((k, key, w))
    x0, y0, sz = a.crop
    crop = lambda im: im[y0:y0 + sz, x0:x0 + sz]
    ncol = 1 + len(maps)

    def draw(mode, base):
        fig, ax = new_fig(mode, 2, ncol, gridspec_kw=dict(height_ratios=[1.36, 1]))
        ax[0, 0].imshow(rgb)
        ax[0, 0].add_patch(__import__("matplotlib").patches.Rectangle((x0, y0), sz, sz, fill=False, ec="#FFD400", lw=2 if mode == "slides" else 0.8))
        ax[0, 0].set_title("input", fontsize=base * 0.8)
        ax[1, 0].imshow(crop(rgb))
        im = None
        for j, (k, key, w) in enumerate(maps, start=1):
            im = ax[0, j].imshow(w, cmap="magma", vmin=0.05, vmax=1.0, interpolation="nearest")
            ax[1, j].imshow(crop(w), cmap="magma", vmin=0.05, vmax=1.0, interpolation="nearest")
            ax[0, j].set_title(f"{k}  {ARMS[key]['name']}".replace("discrete candidate + ceiling contour", "cand. + ceiling contour"), fontsize=base * 0.62)
        for a_ in ax.flat:
            a_.set_xticks([]), a_.set_yticks([]), a_.grid(False)
            for sp in a_.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax[:, -1], fraction=0.05, pad=0.02)
        cb.set_label("smoothness weight w (low = relaxed)", fontsize=base * 0.7)
        cb.ax.tick_params(labelsize=base * 0.65)
        fig.suptitle(f"{a.stem}: smoothness weight per arm (one scale, 0.05–1); bottom row: crop on the cast shadow")
        note(fig, f"Weights: pipeline_study/bundles/<arm>.g_none.r_frozen/{a.stem}.npz (w), read-only. Crop x {x0}–{x0 + sz}, y {y0}–{y0 + sz}. "
                  "Configuration 3 = arm a.", base)
        return fig

    files = figure(f"AB1_panel_{a.stem}", draw)
    P.add("figure", f"AB1_panel_{a.stem}",
          f"{a.stem}: input and the smoothness weight maps of arms {', '.join(k for k, _, _ in maps)} on one colour scale (0.05–1), with a crop on the cast shadow "
          f"crossing the tactile paving (x {x0}–{x0 + sz}, y {y0}–{y0 + sz}).", files, [str(BUN / r / f"{a.stem}.npz") for k, _, r in ARMRUN if (BUN / r / f"{a.stem}.npz").exists()])
    P.write()


if __name__ == "__main__":
    main()
