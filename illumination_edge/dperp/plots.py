#!/usr/bin/env python3
"""d-perp study figures (matplotlib; not in the uv env - run with the geometry/dedicated venv):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 geometry/dedicated/.venv/bin/python illumination_edge/dperp/plots.py roc

curves: in-sample D(0.25) / D(0.5) vs threshold per Phase 2 family -> outputs/dperp/fig/d025_vs_threshold.png
roc: pooled |s(4)|-weighted ROC curves (m vs i/b) of D(0.06), S_A, S_A_seg and theta with pointwise 95% image-bootstrap
bands, from outputs/dperp/p1b_results.json -> outputs/dperp/fig/roc_pooled_w.png. Panels: full ROC; the i/b flag-rate
range 0-0.2; each statistic minus D(0.06) with its own pointwise band (bands of the difference, not of the curves).
Colours: the reference categorical slots 1-4 in fixed order (dataviz palette.md; validated there), direct labels + legend.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "dperp"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = [("D06", "D(0.06) current", "#2a78d6"), ("S_A", "S_A = d⊥", "#eb6834"), ("S_A_seg", "S_A_seg", "#1baf7a"),
          ("theta", "θ", "#eda100")]


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def roc():
    R = json.loads((OUT / "p1b_results.json").read_text())["pooled"]["w"]["roc"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), facecolor=SURF)
    for ax, xmax in ((axs[0], 1.0), (axs[1], 0.2)):
        style(ax)
        for k, lab, col in SERIES:
            e = R[k]
            f = np.array(e["fpr"])
            sel = f <= xmax + 1e-9
            ax.fill_between(f[sel], np.array(e["lo"])[sel], np.array(e["hi"])[sel], color=col, alpha=0.14, lw=0)
            ax.plot(f[sel], np.array(e["tpr"])[sel], color=col, lw=2, label=lab)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1)
        ax.set_xlabel("i/b flag rate (weighted FPR)", color=INK2, fontsize=9)
        ax.set_ylabel("m catch rate (weighted TPR)", color=INK2, fontsize=9)
    axs[0].plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    axs[0].set_title("ROC, pooled 46 images, |s(4)|-weighted", color=INK, fontsize=10, loc="left")
    axs[1].set_title("Zoom: i/b flag rate 0–20 %", color=INK, fontsize=10, loc="left")
    for x in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20):
        axs[1].axvline(x, color=GRID, lw=1.2)
    # direct labels on the zoom panel at FPR 0.2
    ends = sorted(((np.interp(0.2, R[k]["fpr"], R[k]["tpr"]), lab, col) for k, lab, col in SERIES), key=lambda x: x[0])
    ys = []
    for y, lab, col in ends:
        y = max(y, ys[-1] + 0.045) if ys else y
        ys.append(y)
        axs[1].annotate(lab, (0.2, y), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8, va="center",
                        annotation_clip=False)
    ax = axs[2]
    style(ax)
    ax.axhline(0, color=AXIS, lw=1)
    d0 = np.array(R["D06"]["tpr"])
    f = np.array(R["D06"]["fpr"])
    for k, lab, col in SERIES[1:]:
        e = R[f"{k}_minus_D06"]
        ax.fill_between(f, e["lo"], e["hi"], color=col, alpha=0.14, lw=0)
        ax.plot(f, e["d"], color=col, lw=2, label=f"{lab} − D(0.06)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("i/b flag rate (weighted FPR)", color=INK2, fontsize=9)
    ax.set_ylabel("Δ m catch vs D(0.06)", color=INK2, fontsize=9)
    ax.set_title("Difference vs D(0.06), pointwise 95 % band", color=INK, fontsize=10, loc="left")
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    (OUT / "fig").mkdir(exist_ok=True)
    fig.savefig(OUT / "fig" / "roc_pooled_w.png", dpi=150, facecolor=SURF)
    print(OUT / "fig" / "roc_pooled_w.png")


def curves():
    """In-sample pass/fail D(0.25) (and D(0.5)) vs each family's grid (i/b flag rate), 95% image-bootstrap bands."""
    R = json.loads((OUT / "p2x_results.json").read_text())
    rates = np.array([1, 2, 5, 10, 15, 20, 30, 43])
    fams = [("sa_rep", "S_A REPLACE", "#2a78d6"), ("sa_or", "S_A OR", "#eb6834"), ("th_rep", "θ REPLACE (post hoc)", "#1baf7a"),
            ("th_or", "θ OR (post hoc)", "#eda100"), ("dre", "re-tuned D(0.06)", "#e87ba4")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURF)
    for ax, key, title in ((axs[0], "D(0.25)", "pass/fail D(0.25) vs working default"), (axs[1], "D(0.5)", "pass/fail D(0.5) vs working default")):
        style(ax)
        ax.axhline(0, color=AXIS, lw=1)
        for fam, lab, col in fams:
            arms = R["loio"][fam]["arms"]
            v = np.array([R["per_arm"][a]["pooled"]["pass/fail"][key] for a in arms])
            ax.fill_between(rates, v[:, 1], v[:, 2], color=col, alpha=0.12, lw=0)
            ax.plot(rates, v[:, 0], color=col, lw=2, marker="o", ms=4, label=lab)
        ax.set_xscale("log")
        ax.set_xticks(rates)
        ax.set_xticklabels([f"{r}%" for r in rates])
        ax.set_xlabel("grid point: |s(4)|-weighted i/b pair flag rate (pair level)", color=INK2, fontsize=9)
        ax.set_ylabel(key, color=INK2, fontsize=9)
        ax.set_title(f"In-sample {title}", color=INK, fontsize=10, loc="left")
    axs[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig" / "d025_vs_threshold.png", dpi=150, facecolor=SURF)
    print(OUT / "fig" / "d025_vs_threshold.png")


if __name__ == "__main__":
    {"roc": roc, "curves": curves}[sys.argv[1]]()
