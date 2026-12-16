#!/usr/bin/env python3
"""Phase 8p step 1 figure: the shadow curve −s(γ) and the labelled contour steps in the (ĝ, ê) plane, from
outputs/phase8p/smoke/smoke.json. Needs only numpy + matplotlib (run with an env that has them, e.g.
geometry/dedicated/.venv/bin/python -I tools/phase8p_plot.py <smoke.json> <out.png>)."""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = dict(material="#1f77b4", shadow="#d62728", both="#9467bd", unsure="#7f7f7f")


def main(src, dst):
    rep = json.load(open(src))
    fig, axs = plt.subplots(1, len(rep), figsize=(5.6 * len(rep), 5.4))
    for ax, (st, x) in zip(np.atleast_1d(axs), rep.items()):
        P, im = x["plot"], x["image"]
        L = float(np.hypot(*P["N_ge"])) * 1.15
        if "curve_ge" in P:
            cv = np.array(P["curve_ge"])
            ax.plot(cv[:, 0], cv[:, 1], "k-", lw=1.6, label="shadow curve −s(γ)")
            for k, nm, ls in (("lit_tangent_ge", "1/(1+S) (lit tangent)", ":"), ("umbra_tangent_ge", "1/S (umbra tangent)", "--")):
                u = np.array(P[k]) * L
                ax.plot([0, u[0]], [0, u[1]], color="k", ls=ls, lw=0.9, label=nm)
        ax.plot([0, P["N_ge"][0]], [0, P["N_ge"][1]], color="#2ca02c", lw=0.9, label="N (ISD chord)")
        ax.plot([0, L], [0, 0], color="0.6", lw=0.9, label="grey ĝ")
        for s in P["steps"]:
            ax.plot(*s["ge"], "o", ms=4, color=COL[s["label"]], alpha=0.8, label=s["label"])
        h, lb = ax.get_legend_handles_labels()
        u = dict(zip(lb, h))
        ax.legend(u.values(), u.keys(), fontsize=7, loc="upper left")
        ax.set_title(f"{st}\nα={im['alpha_deg']:.1f}°  φ_lit={im['phi_lit_deg']:.1f}°  φ_umbra={im['phi_umbra_deg']:.1f}°  σ_n={np.degrees(im['sigma_n']):.1f}°",
                     fontsize=9)
        ax.set_xlabel("Δ·ĝ (log units)")
        ax.set_ylabel("Δ·ê (log units)")
        ax.axhline(0, color="0.85", lw=0.5)
        ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(dst, dpi=110)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
