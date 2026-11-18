#!/usr/bin/env python3
"""Study 1 figures, drawn from the diagnostics' JSON only (no detector code, no images).

matplotlib is not installed in the detector environment (../log_chromaticity), so this runs in another one:
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 geometry/dedicated/.venv/bin/python illumination_edge/study1/plots.py u1

Colours: one fixed categorical order (hit i pairs slot 1 blue, lightness-like 56 slot 2 orange, dev P-COLOURBLIND slot 3
aqua), the reference palette of the dataviz guidance.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "outputs" / "study1"
COL = {"i_hit": "#2a78d6", "lightness56": "#eb6834", "cb26": "#1baf7a"}
LAB = {"i_hit": "hit i pairs (397)", "lightness56": "lightness-like m confusions (56)", "cb26": "dev P-COLOURBLIND (26)"}
STEMS = ["taiwei_cui_070", "taiwei_cui_075", "taiwei_cui_076", "taiwei_cui_079", "taiwei_cui_080", "taiwei_cui_082",
         "taiwei_cui_083", "taiwei_cui_084", "taiwei_cui_088", "taiwei_cui_090"]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "text.color": "#222",
                     "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444"})


def u1():
    d = OUT / "u1_diag"
    D = json.loads((d / "pairs.json").read_text())
    Sm = json.loads((d / "summary.json").read_text())
    rows = D["rows"]
    ev = lambda g, k="eps": np.array([r[k] for r in rows if r["group"] == g])
    n = {g: len(ev(g)) for g in COL}

    b = np.array(D["theta_bins"])
    fig, ax = plt.subplots(2, 5, figsize=(13, 5), sharex=True)
    for k, s in enumerate(STEMS):
        h = np.array(D["theta_hist"][s], float)
        x = ax.flat[k]
        x.bar(b[:-1], h / h.sum(), width=0.45, align="edge", color=COL["i_hit"])
        x.set_title(f"{s[-3:]}: median {D['theta_img'][s]['median']:.1f}°", fontsize=9)
        x.set_xlim(0, 16)
    fig.supxlabel("θ = angle between the ISD and the grey axis (degrees), valid pixels")
    fig.supylabel("fraction of pixels")
    fig.suptitle("Per-image θ histograms")
    fig.tight_layout()
    fig.savefig(d / "theta_hist.png", dpi=130)
    plt.close(fig)

    Q = Sm["eps_i_quantiles"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for g in COL:
        x = np.sort(np.maximum(ev(g), 1e-4))
        ax[0].step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=2, color=COL[g], label=LAB[g])
    for q, v in Q.items():
        ax[0].axvline(v, color="#777", lw=0.8, ls="--")
        ax[0].text(v, 0.03, f" Q{q}(ε, i) = {v:.3f}", rotation=90, fontsize=7, color="#444", va="bottom")
    ax[0].axvline(0.06, color="#222", lw=1)
    ax[0].text(0.06, 0.25, " α = 0.06 (frozen)", fontsize=8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("ε = dperp / |dpar| at the orientation maximising D_mu (boundary pixel)")
    ax[0].set_ylabel("cumulative fraction")
    ax[0].legend(loc="lower right", frameon=False)
    ax[0].set_title("Sideways leak at the boundary: shadows vs lightness-like m confusions")
    sw = Sm["sweep"]
    xs = [float(k) for k in sw]
    for g, lab in (("i_hit", "hit i pairs reaching lo"), ("lightness56", "56 reaching lo")):
        ax[1].plot(xs, [sw[k][g] / n[g] for k in sw], lw=2, marker="o", ms=5, color=COL[g], label=lab + ", boundary pixel")
        ax[1].plot(xs, [sw[k][g + "_2px"] / n[g] for k in sw], lw=2, ls="--", color=COL[g], label=lab + ", within 2 px")
    ax[1].set_xlabel("constant α")
    ax[1].set_ylabel("fraction with fine D_mu ≥ lo (α < α*)")
    ax[1].set_title("α sweep: fine pass only (coarse gating, D_tex, H29, H35-SB ignored)")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "eps_cdf_sweep.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for g in ("i_hit", "lightness56"):
        ax.scatter(ev(g, "sigma_n"), np.maximum(ev(g), 1e-4), s=12, color=COL[g], label=LAB[g], alpha=0.75,
                   edgecolors="white", linewidths=0.4)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel("σ_n: ISD angular spread within 8 px (degrees)")
    ax.set_ylabel("ε")
    r = Sm["rho_eps_sigma_n"]
    ax.set_title(f"ε vs local ISD dispersion (i pairs: Spearman ρ {r['pooled']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}])", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "eps_vs_sigma_n.png", dpi=130)
    plt.close(fig)
    print("figures:", *(d / f for f in ("theta_hist.png", "eps_cdf_sweep.png", "eps_vs_sigma_n.png")), sep="\n  ")


if __name__ == "__main__":
    {"u1": u1}[sys.argv[1]]()
