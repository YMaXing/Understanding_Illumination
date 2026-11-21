#!/usr/bin/env python3
"""d-perp study figures (matplotlib; not in the uv env - run with the geometry/dedicated venv):

    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 geometry/dedicated/.venv/bin/python illumination_edge/dperp/plots.py roc

gap: gap-check ECDFs, i vs precision-failure m classes -> outputs/dperp/fig/gap_check.png
cls: weighted ECDFs of S_A by class + flat floor -> outputs/dperp/fig/dperp_by_class.png
dlam: pass/fail D(lambda) small multiples per Phase 2 arm -> outputs/dperp/fig/d_lambda.png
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


def dlam():
    """Pass/fail D(lambda) vs lambda for every Phase 2 arm: small multiples (rows = families), pointwise 95% bands."""
    R = json.loads((OUT / "p2y_lam.json").read_text())
    lams = np.array(R["lams"])
    rows = [("incumbent allowance ablation", ["a0", "a003"], ["α = 0", "α = 0.03"]),
            ("S_A REPLACE", [f"sa_rep_{j}" for j in range(8)] + ["sa_rep_vm"], RATES_L + ["max-vol"]),
            ("S_A OR", [f"sa_or_{j}" for j in range(8)], RATES_L),
            ("θ REPLACE (post hoc)", [f"th_rep_{j}" for j in range(8)], RATES_L),
            ("θ OR (post hoc)", [f"th_or_{j}" for j in range(8)], RATES_L),
            ("re-tuned D(0.06)", [f"dre_{j}" for j in range(8)], RATES_L)]
    ncol = 9
    fig, axs = plt.subplots(len(rows), ncol, figsize=(2.0 * ncol, 1.75 * len(rows)), facecolor=SURF, sharex=True, sharey=True)
    for i, (fam, arms, labs) in enumerate(rows):
        for j in range(ncol):
            ax = axs[i, j]
            if j >= len(arms):
                ax.axis("off")
                continue
            style(ax)
            e = R["arms"][arms[j]]["pass/fail"]
            ax.axhline(0, color=AXIS, lw=1)
            ax.axvline(0.25, color=MUTED, lw=0.8, ls="--")
            ax.fill_between(lams, e["D_lo"], e["D_hi"], color="#2a78d6", alpha=0.18, lw=0)
            ax.plot(lams, e["D"], color="#2a78d6", lw=2)
            ax.set_title(labs[j], color=INK2, fontsize=8, loc="left")
            if j == 0:
                ax.set_ylabel(fam, color=INK, fontsize=8)
            if i == len(rows) - 1:
                ax.set_xlabel("λ", color=INK2, fontsize=8)
    fig.suptitle("Pass/fail D(λ) vs the working default, every Phase 2 arm (95% image-bootstrap band; dashed λ = 0.25)", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig" / "d_lambda.png", dpi=130, facecolor=SURF)
    print(OUT / "fig" / "d_lambda.png")


RATES_L = ["1%", "2%", "5%", "10%", "15%", "20%", "30%", "43%"]


def cls():
    """Weighted (|s(4)|) ECDFs of S_A by class plus the unweighted flat-segment floor; log x; threshold markers."""
    import csv
    R = list(csv.DictReader(open(OUT / "pairs.csv")))
    groups = [("i (shadow)", lambda r: r["type"] == "i", "#2a78d6"), ("b", lambda r: r["type"] == "b", "#eb6834"),
              ("lightness-like m", lambda r: r["type"] == "m" and r["m_stratum"] == "lightness", "#1baf7a"),
              ("chromatic m", lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic", "#eda100")]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=SURF)
    style(ax)
    for lab, f, col in groups:
        S = [r for r in R if f(r)]
        x = np.array([float(r["S_A"]) for r in S])
        w = np.array([float(r["w4"]) for r in S])
        o = np.argsort(x)
        ax.step(np.maximum(x[o], 1e-4), np.cumsum(w[o]) / w.sum(), where="post", color=col, lw=2, label=f"{lab} (n {len(S)}, |s(4)|-weighted)")
    fl = json.loads((OUT / "p1_floor.json").read_text())
    x = np.sort([v[0] for f_ in fl.values() for v in f_["vals"]])
    ax.step(np.maximum(x, 1e-4), np.arange(1, len(x) + 1) / len(x), where="post", color=MUTED, lw=1.5, ls="--",
            label=f"flat-segment floor (n {len(x)}, unweighted)")
    for tv, nm in ((0.089, "0.089 flat p90"), (0.175, "0.175 REPLACE pick"), (0.296, "0.296 OR pick")):
        ax.axvline(tv, color=AXIS, lw=1)
        ax.text(tv * 1.04, 0.03, nm, color=INK2, fontsize=7.5, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(3e-3, 5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("S_A = d⊥ of the scale-4 step (log-RGB units, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("cumulative share", color=INK2, fontsize=9)
    ax.set_title("d⊥ by class, pooled 46 images", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig" / "dperp_by_class.png", dpi=150, facecolor=SURF)
    print(OUT / "fig" / "dperp_by_class.png")


def gap():
    """Gap check: |s(4)|-weighted ECDFs of S_A, i vs the precision-failure m classes; log x; threshold markers."""
    import csv
    R = list(csv.DictReader(open(OUT / "pairs.csv")))
    groups = [("i (shadow)", lambda r: r["type"] == "i", "#2a78d6", "-"),
              ("failures, lightness-like m", lambda r: r["type"] == "m" and r["m_stratum"] == "lightness" and r["def_wrel_long"] == "1", "#1baf7a", "-"),
              ("failures, chromatic m", lambda r: r["type"] == "m" and r["m_stratum"] == "chromatic" and r["def_wrel_long"] == "1", "#eda100", "-"),
              ("failures, all m", lambda r: r["type"] == "m" and r["def_wrel_long"] == "1", "#eb6834", "--")]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=SURF)
    style(ax)
    for lab, f, col, ls in groups:
        S = [r for r in R if f(r)]
        x = np.array([float(r["S_A"]) for r in S])
        w = np.array([float(r["w4"]) for r in S])
        o = np.argsort(x)
        ax.step(np.maximum(x[o], 1e-4), np.cumsum(w[o]) / w.sum(), where="post", color=col, lw=2, ls=ls, label=f"{lab} (n {len(S)})")
    for tv, nm in ((0.089, "0.089 flat p90"), (0.175, "0.175 REPLACE pick"), (0.296, "0.296 OR pick")):
        ax.axvline(tv, color=AXIS, lw=1)
        ax.text(tv * 1.04, 0.03, nm, color=INK2, fontsize=7.5, rotation=90, va="bottom")
    ax.axhline(0.9, color=GRID, lw=1)
    ax.axhline(0.1, color=GRID, lw=1)
    ax.set_xscale("log")
    ax.set_xlim(3e-3, 5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("S_A = d⊥ of the scale-4 step (log-RGB units, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("cumulative share (|s(4)|-weighted)", color=INK2, fontsize=9)
    ax.set_title("Gap check: shadows (i) vs material pairs the working default relaxes", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig" / "gap_check.png", dpi=150, facecolor=SURF)
    print(OUT / "fig" / "gap_check.png")


if __name__ == "__main__":
    {"roc": roc, "curves": curves, "dlam": dlam, "cls": cls, "gap": gap}[sys.argv[1]]()
