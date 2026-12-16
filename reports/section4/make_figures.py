#!/usr/bin/env python3
"""Section 4 figures (train/val images only). Run in the geometry/dedicated env (it has matplotlib):

    env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py edges STEM1 STEM2
    env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py gallery
    env -u PYTHONPATH uv run --project geometry/dedicated python reports/section4/make_figures.py baselines

Tone map: illumination_edge/common.py:tone (99.5th percentile -> 1, gamma 2.2), the project's display convention.
Sizes: ACM sigconf, full width 7 in (edges) and column 3.33 in (gallery, baselines); PDF (vector text) + 300-dpi PNG.
  edges      image | w_geom | E_mat | E_step | E_ill (default) | w   for two train/val images. E_mat = the default arm's
             material edges (after H35-SB, maps/det/h29_h35sb key material), E_step = raw step (maps/candidates/step_raw
             key illum), E_ill = default illumination edges (maps/weights/default key illum), w = default w_union.
             Edge masks are dilated with a 3x3 box before area downsampling so 1-px edges stay visible at print size.
  gallery    one crop per failure category (failures/examples.json, first example), with the pair (A/B patch squares
             and the A-B segment) drawn; overlays: default illumination edges (orange) and default material edges
             (blue) from the failure review's own detections (illumination_edge/outputs/failure_review/dev_default/det).
  baselines  Split / Leak / Long-range with 95% image-bootstrap CIs for all_R, all_L, blur_L, train and val
             (metrics_baselines/summary.json).
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "illumination_edge"))
import common as C  # noqa: E402

MAPS = HERE / "maps"
FIG = HERE / "figures"
SPLIT_OF = {x["stem"]: x["split"] for x in json.loads((REPO / "metrics/splits/split100.json").read_text())["images"]}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42, "font.family": "sans-serif"})
ORANGE, BLUE, AQUA = "#eb6834", "#2a78d6", "#1baf7a"   # dataviz reference palette, categorical slots 2, 1, 3


def check_trainval(stem):
    if SPLIT_OF.get(stem) not in ("train", "val"):
        raise SystemExit(f"{stem}: split {SPLIT_OF.get(stem)}; figures use train/val images only")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(FIG / f"{name}.pdf")


def edge_disp(mask, size):
    m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    return 1.0 - cv2.resize(m, size, interpolation=cv2.INTER_AREA).clip(0, 1)


def cmd_edges(stems):
    cols = ["image", r"$w_\mathrm{geom}$", r"$E_\mathrm{mat}$", r"$E_\mathrm{step}$", r"$E_\mathrm{ill}$ (default)", r"$w$"]
    W_IN = 7.0
    pw = W_IN / 6
    imgs = []
    for s in stems:
        check_trainval(s)
        img = C.load_rgb(REPO / "image_data/val_set" / f"{s}.tif")
        H, W = img.shape[:2]
        size = (int(round(pw * 300)), int(round(pw * 300 * H / W)))
        g = np.load(MAPS / "geometry/stage_b/geom_v1_1" / f"{s}.npz")["w"].astype(np.float32)
        det = np.load(MAPS / "det/h29_h35sb" / f"{s}.npz")
        raw = np.load(MAPS / "candidates/step_raw" / f"{s}.npz")["illum"].astype(bool)
        de = np.load(MAPS / "weights/default" / f"{s}.npz")
        rs = lambda a: cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        imgs.append((s, H / W, [cv2.resize(C.tone(img), size, interpolation=cv2.INTER_AREA), rs(g),
                                edge_disp(det["material"], size), edge_disp(raw, size), edge_disp(de["illum"], size),
                                rs(de["w_union"])]))
    hs = [pw * a for _, a, _ in imgs]
    fig, axs = plt.subplots(len(imgs), 6, figsize=(W_IN, sum(hs) + 0.15), gridspec_kw=dict(height_ratios=hs, wspace=0.03, hspace=0.04))
    for i, (s, _, panels) in enumerate(imgs):
        for j, p in enumerate(panels):
            ax = axs[i, j]
            if j == 0:
                ax.imshow(p)
                ax.set_ylabel(s.replace("_", r"\_") if False else s, fontsize=5.5)
            else:
                ax.imshow(p, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.3)
            if i == 0:
                ax.set_title(cols[j], pad=2)
    save(fig, "fig_edges")


def crop_box(a, b, shape, margin=28, min_side=72):
    (ar, ac), (br, bc) = a, b
    cr, cc = (ar + br) / 2, (ac + bc) / 2
    side = max(min_side, int(max(abs(ar - br), abs(ac - bc))) + 2 * margin)
    r0 = int(np.clip(cr - side / 2, 0, shape[0] - side))
    c0 = int(np.clip(cc - side / 2, 0, shape[1] - side))
    return r0, c0, side


def cmd_gallery():
    ex = json.loads((HERE / "failures/examples.json").read_text())
    short = {"thin shadows": "thin shadow", "glossy/specular": "glossy / specular",
             "lightness-only material boundaries": "lightness-only material",
             "material edge missed by material detector, caught by step": "material edge missed",
             "narrow geometric seams": "narrow seam", "other": "other"}
    DET = REPO / "illumination_edge/outputs/failure_review/dev_default/det/h29_h35sb"
    cats = [c for c in short if ex.get(c)]
    ncol = 3
    nrow = int(np.ceil(len(cats) / ncol))
    pw = 3.33 / ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.33, nrow * (pw + 0.3)), gridspec_kw=dict(wspace=0.04, hspace=0.42))
    for ax in axs.ravel():
        ax.axis("off")
    rec = {}
    for ax, c in zip(axs.ravel(), cats):
        e = ex[c][0]
        s = e["image"]
        check_trainval(s)
        img = C.load_rgb(REPO / "image_data/val_set" / f"{s}.tif")
        det = np.load(DET / f"{s}.npz")
        r0, c0, side = crop_box(e["a"], e["b"], img.shape)
        sl = (slice(r0, r0 + side), slice(c0, c0 + side))
        t = C.tone(img)[sl].astype(np.float32) / 255
        for m, col, al in ((det["material"][sl], BLUE, 0.85), (det["illum"][sl], ORANGE, 0.95)):
            rgb = np.array(matplotlib.colors.to_rgb(col))
            t[m] = (1 - al) * t[m] + al * rgb
        ax.imshow(t, interpolation="nearest", extent=(c0 - 0.5, c0 + side - 0.5, r0 + side - 0.5, r0 - 0.5))
        (ar, ac), (br, bc) = e["a"], e["b"]
        stroke = [pe.withStroke(linewidth=1.6, foreground="black")]
        ax.plot([ac, bc], [ar, br], color="white", lw=0.7, path_effects=stroke)
        for (r, cc_), half in (((ar, ac), e["half"][0]), ((br, bc), e["half"][1])):
            ax.add_patch(plt.Rectangle((cc_ - half - 0.5, r - half - 0.5), 2 * half + 1, 2 * half + 1, fill=False,
                                       ec="white", lw=0.7, path_effects=stroke))
        ax.set_title(f"{short[c]}\n{s}\n{e['id']} ({e['type']})", fontsize=5, pad=1.5, linespacing=1.05)
        ax.axis("off")
        rec[c] = dict(image=s, id=e["id"], type=e["type"], crop=[r0, c0, side])
    fig.text(0.5, 0.0, "orange: default illumination edges; blue: default material edges;\nwhite: annotated pair (A, B patches and segment)",
             ha="center", va="top", fontsize=5)
    save(fig, "fig_failure_gallery")
    (FIG / "fig_failure_gallery.json").write_text(json.dumps(rec, indent=1))


def cmd_baselines(run="metrics_baselines"):
    S = json.loads((HERE / run / "summary.json").read_text())
    from baselines_table import headline_rows   # noqa: E402  (reports/section4/baselines_table.py)
    rows = headline_rows(S)
    metrics = [("split", "Split"), ("leak", "Leak"), ("long_range", "Long-range")]
    methods = [("all_R", BLUE), ("all_L", ORANGE), ("blur_L", AQUA)]
    fig, axs = plt.subplots(1, 3, figsize=(3.33, 1.25), sharey=True, gridspec_kw=dict(wspace=0.18))
    for ax, (mk, mt) in zip(axs, metrics):
        for yi, (m, col) in enumerate(methods):
            for dy, sp, filled in ((-0.14, "train", True), (0.14, "val", False)):
                r = rows.get((m, sp, mk))
                if not r or r["value"] is None:
                    continue
                y = yi + dy
                if r["lo"] is not None:
                    ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.0, solid_capstyle="round")
                ax.plot([r["value"]], [y], "o", ms=3.2, mfc=col if filled else "white", mec=col, mew=0.9)
        ax.set_title(mt, pad=2)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="x", lw=0.3, color="#d9d8d4")
        ax.set_axisbelow(True)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.4)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", width=0.4, length=2)
    axs[0].set_yticks(range(len(methods)))
    axs[0].set_yticklabels([m for m, _ in methods])
    axs[0].invert_yaxis()
    axs[1].set_xlabel("error rate (fraction of eligible pairs failing)", labelpad=1)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc="#52514e", mec="#52514e", label="train"),
         plt.Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec="#52514e", label="val")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.2)
    save(fig, "fig_baselines")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    cmd = sys.argv[1]
    if cmd == "edges":
        cmd_edges(sys.argv[2:4])
    elif cmd == "gallery":
        cmd_gallery()
    elif cmd == "baselines":
        cmd_baselines(*sys.argv[2:3])
    else:
        raise SystemExit(__doc__)
