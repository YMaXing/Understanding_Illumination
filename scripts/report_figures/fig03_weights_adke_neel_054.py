"""Figure 3: adke_neel_054 (train), input and each weight arm's relaxation 1 - w on one fixed 0-1 scale, with a crop on
the cast shadow over the tactile paving (the crop of slides_panel_054.py @ 4b68b92: x 150-450, y 330-630).

Read-only. Inputs (each hash-checked, see figimg_common.py):
  - canonical image, against image_sha256 in metrics/annotations/adke_neel_054.json @ annotations-v1.1;
  - <Project>/pipeline_study/bundles/<arm bundle>/adke_neel_054.npz (key w; geometry none, frozen regions, so w is
    the illumination weight), each through DECISIONS.md @ d05f4ac (entry 64170c9) -> ready_index.json -> the
    __panel4 manifest -> the npz. Configuration 3's bundle a_cfg3.g_none.r_frozen is bit-equal to its canonical
    bundle on all 80 (same entry).
An arm whose bundle fails the check is skipped (listed in the sources json). No solve is read.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig03_weights_adke_neel_054.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402
import figimg_common as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIGSTEM = "fig03_weights_adke_neel_054"
STEM = "adke_neel_054"
X0, Y0, SZ = 150, 330, 300  # slides_panel_054.py default crop
ARMS = [("configuration 3", "a_cfg3.g_none.r_frozen"), ("discrete candidate", "b_disc_cand.g_none.r_frozen"),
        ("discrete + confidence", "c_disc_conf.g_none.r_frozen"), ("soft step + confidence", "d_soft_conf.g_none.r_frozen"),
        ("Sobel continuous", "e_sobel_cont.g_none.r_frozen"), ("discrete candidate + ceiling contour", "ceiling_contour_weight")]
SHORT = {"discrete candidate + ceiling contour": "discrete candidate\n+ ceiling contour", "soft step + confidence": "soft step\n+ confidence",
         "discrete + confidence": "discrete\n+ confidence", "discrete candidate": "discrete\ncandidate", "Sobel continuous": "Sobel\ncontinuous",
         "configuration 3": "configuration 3\n"}


def main():
    FS.setup()
    S = C.Sources(FIGSTEM)
    assert C.split_of(STEM) == "train"
    img = S.verify_image(STEM, C.image_candidates(STEM))
    rgb = C.read_rgb(img)
    H, W = rgb.shape[:2]
    maps, stats = [], {}
    for name, bid in ARMS:
        p, h = S.verify_bundle(bid, STEM)
        if p is None:
            S.skipped.append(dict(panel=name, reason=f"bundle {bid}/{STEM}.npz has no matching committed hash record"))
            continue
        w = np.load(p)["w"].astype(np.float64)
        assert w.shape == (H, W), (bid, w.shape)
        relax = 1 - w
        crop = relax[Y0:Y0 + SZ, X0:X0 + SZ]
        stats[name] = dict(bundle=bid, w_min=float(w.min()), w_mean=float(w.mean()), relax_mean_crop=float(crop.mean()),
                           relax_max=float(relax.max()))
        maps.append((name, relax))
    inp = C.show_input(rgb)

    n = 1 + len(maps)
    cw, gap, top, bot, left, cbw = 0.93, 0.04, 0.42, 0.05, 0.22, 0.09   # inches
    rows_h = [cw * H / W, cw * SZ / SZ]
    fw = left + n * cw + (n - 1) * gap + 0.12 + cbw + 0.62
    fh = top + sum(rows_h) + gap + bot
    fig = plt.figure(figsize=(fw, fh))
    ax = np.empty((2, n), dtype=object)
    for i in range(2):
        y = fh - top - (rows_h[0] if i == 0 else rows_h[0] + gap + rows_h[1])
        for j in range(n):
            x = left + j * (cw + gap)
            ax[i, j] = fig.add_axes([x / fw, y / fh, cw / fw, rows_h[i] / fh])
    cax = fig.add_axes([(left + n * cw + (n - 1) * gap + 0.12) / fw, bot / fh, cbw / fw, (sum(rows_h) + gap) / fh])
    ax[0, 0].imshow(inp, interpolation="lanczos")
    ax[0, 0].add_patch(Rectangle((X0, Y0), SZ, SZ, fill=False, ec=C.MARK, lw=0.9))
    ax[0, 0].set_title("input\n", fontsize=7)
    ax[1, 0].imshow(inp[Y0:Y0 + SZ, X0:X0 + SZ], interpolation="lanczos")
    im = None
    for j, (name, relax) in enumerate(maps, start=1):
        im = ax[0, j].imshow(relax, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[1, j].imshow(relax[Y0:Y0 + SZ, X0:X0 + SZ], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[0, j].set_title(SHORT.get(name, name), fontsize=7)
    for a in ax.flat:
        C.clean(a)
    for j, (name, _) in enumerate(maps, start=1):
        C.arm_rule(ax[0, j], name)
    ax[1, 0].set_ylabel("crop", fontsize=7)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("relaxation 1 − w  (0 = full smoothness)", fontsize=7)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.outline.set_linewidth(0.4)
    out = FS.save(fig, FIGSTEM)
    S.notes.append(f"crop x {X0}-{X0 + SZ}, y {Y0}-{Y0 + SZ} (image {W} x {H}); relaxation 1 - w, magma, fixed [0, 1]")
    S.write(dict(split_check=f"{STEM}: train in split100.json @ annotations-v1.1", per_arm=stats,
                 display="input: linear / own 99.5th percentile, clipped, gamma 1/2.2 (val_page.py @ 4b68b92)"))
    for k, v in stats.items():
        print(f"{k:40s} min w {v['w_min']:.4f}  mean w {v['w_mean']:.4f}  mean relaxation in crop {v['relax_mean_crop']:.4f}")
    print(*out, sep="\n")


if __name__ == "__main__":
    main()
