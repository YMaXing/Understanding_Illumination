#!/usr/bin/env python3
"""Crop figure for diag_076 (matplotlib; run with the geometry/dedicated venv):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 geometry/dedicated/.venv/bin/python illumination_edge/diagnostics/diag_076_fig.py

Panels (57 x 57 px crop centred on the crossing pixel): raw image (tone-mapped); the half-disk masks of the best fine
orientation at the crossing (zoomed); fine D(0.06); coarse D (upsampled); final material / H29 material / raw step /
illumination masks; final w_illum. The pair segment and the crossing are drawn on every map panel.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "diag_076"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
Z = np.load(OUT / "crops.npz")
o = Z["origin"]
X = Z["crossing"] - o
seg = Z["seg"] - o[None]
rawtr = Z["raw_trace"] - o[None]


def mark(ax):
    ax.plot(seg[:, 1], seg[:, 0], color="#eb6834", lw=1.5)
    ax.plot([X[1]], [X[0]], marker="+", color="#eb6834", ms=10, mew=2)
    ax.set_xticks([])
    ax.set_yticks([])


fig, axs = plt.subplots(2, 3, figsize=(12, 8.4), facecolor=SURF)
img = Z["img"].astype(np.float64)
tone = np.clip(img / np.percentile(img, 99.5), 0, 1) ** (1 / 2.2)
ax = axs[0, 0]
ax.imshow(tone)
mark(ax)
ax.set_title("Raw image (tone-mapped); pair A→B, crossing +", color=INK, fontsize=9, loc="left")
ax = axs[0, 1]
kL, kR = Z["kL"], Z["kR"]
R = kL.shape[0] // 2
pad = 8
zoom = tone[X[0] - pad: X[0] + pad + 1, X[1] - pad: X[1] + pad + 1]
ax.imshow(zoom, interpolation="nearest")
ov = np.zeros(zoom.shape[:2] + (4,))
ov[pad - R: pad + R + 1, pad - R: pad + R + 1][kL > 0] = [0.165, 0.471, 0.839, 0.55]
ov[pad - R: pad + R + 1, pad - R: pad + R + 1][kR > 0] = [0.922, 0.408, 0.204, 0.55]
ax.imshow(ov, interpolation="nearest")
for (r, c) in rawtr:
    rr, cc = r - (X[0] - pad), c - (X[1] - pad)
    if 0 <= rr < zoom.shape[0] and 0 <= cc < zoom.shape[1]:
        ax.plot(cc, rr, "s", mfc="none", mec="#ffffff", ms=4.5, mew=0.8)
ax.plot(pad, pad, marker="+", color="#ffffff", ms=10, mew=2)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(f"Half-disks at the crossing (r 4, guard 1.5, θ {float(Z['best_orient_deg']):.1f}°);\nblue L, orange R; white squares = raw step", color=INK, fontsize=9, loc="left")
for ax, key, title in ((axs[0, 2], "fineD", "Fine D(0.06); contour D = 2"), (axs[1, 0], "coarseD", "Coarse D (half res., upsampled); contour D = 2")):
    im = ax.imshow(Z[key], cmap="Blues", vmin=0, vmax=max(4.0, float(np.percentile(Z[key], 99))))
    ax.contour(Z[key], levels=[2.0], colors=["#0b0b0b"], linewidths=0.8)
    mark(ax)
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
ax = axs[1, 1]
lay = np.zeros(Z["raw"].shape, int)
lay[Z["raw"]] = 1
lay[Z["illum"]] = 2
lay[Z["m29"]] = 3
lay[Z["mat"]] = 4
ax.imshow(lay, cmap=ListedColormap(["#f0efec", "#c3c2b7", "#2a78d6", "#eda100", "#1baf7a"]), vmin=0, vmax=4, interpolation="nearest")
mark(ax)
ax.set_title("Masks: grey raw step, blue illumination,\nyellow H29 material, green final material (none in crop)", color=INK, fontsize=9, loc="left")
ax = axs[1, 2]
im = ax.imshow(Z["w_illum"], cmap="Blues_r", vmin=0, vmax=1)
mark(ax)
ax.set_title("Final w_illum (low = relaxed)", color=INK, fontsize=9, loc="left")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
fig.suptitle("taiwei_cui_076, pair t = 1794166675999 (m): trace through the material detector", color=INK, fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "crops.png", dpi=140, facecolor=SURF)
print(OUT / "crops.png")
