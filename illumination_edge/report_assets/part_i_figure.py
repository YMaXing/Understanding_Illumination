"""Part I figure: train i recall at rho 0.5 against the shaping exponent p (from part_i_calibration.py's stored grid)."""
import json

import numpy as np

from ra_common import ARMS, OUT, Part, figure, new_fig, note, INK, MUTED, rel

P = Part("I_fig", "Calibration prep figure")
res = json.loads(P.src(OUT / "sources" / "I_calibration_results.json", "report-assets (part_i_calibration.py output)").read_text())
T = res["targets"]


def draw(mode, base):
    fig, ax = new_fig(mode)
    ms = 9 if mode == "slides" else 4
    for arm in ("dconf", "sconf", "cont"):
        st = ARMS[arm]
        f = res["arms"][arm]["fits"]["primary_train_recall"]
        g, r = np.array(f["grid"]), np.array(f["grid_recall"]) * 100
        ax.plot(g, r, color=st["color"], ls=st["ls"], marker=st["marker"], ms=ms, label=st["name"])
        for tk, mk in (("primary_train_recall", "o"), ("secondary_quoted_0.966", "s")):
            ff = res["arms"][arm]["fits"][tk]
            ax.plot(ff["p"], ff["train_recall_at_p"] * 100, marker=mk, ms=ms * 1.8, mfc="none", mec=st["color"], mew=2 if mode == "slides" else 0.8)
            ax.annotate(f"p {ff['p']:.2f}" + (" (bound)" if ff["flag"] else ""), (ff["p"], ff["train_recall_at_p"] * 100),
                        textcoords="offset points", xytext=(8, -18) if tk.startswith("primary") else (8, 6), fontsize=base * 0.7)
    ax.axhline(T["primary_train_recall"] * 100, color=INK, lw=1.4 if mode == "slides" else 0.7)
    ax.axhline(T["secondary_quoted_0.966"] * 100, color=MUTED, ls="--", lw=1.4 if mode == "slides" else 0.7)
    ax.text(0.26, T["primary_train_recall"] * 100 + 0.3, f"primary target: discrete candidate's train i recall {T['primary_train_recall'] * 100:.2f} %",
            fontsize=base * 0.72)
    ax.text(0.26, 96.6 + 0.3, "96.6 %: an error in the brief; these fits are kept but unused", fontsize=base * 0.72, color="#555555")
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("shaping exponent p (w' = w^p)")
    ax.set_ylabel("train i recall at ρ 0.5 (%)")
    ax.set_ylim(60, 100)
    ax.legend(loc="lower right")
    ax.set_title("Calibration prep: the p that brings each arm's train i recall to the discrete candidate's (nothing adopted)")
    note(fig, "Registered in report-assets 5c6eb69; computed from stored per-pair max relaxation (shaped 1 − (1 − r)^p). Circles: primary fit (used by Stage 5); squares: secondary fit (unused). Sobel continuous: pair-run weight; its bundle-weight fit (calibration.json) is in table I1.", base)
    return fig


files = figure("I1_calibration_recall_vs_p", draw)
P.add("figure", "I1_calibration_recall_vs_p",
      "Train i recall at ρ 0.5 against p for the three arms, with the primary target (92.79 %, used by Stage 5) and the brief's erroneous 96.6 % (secondary fits, unused): "
      + "; ".join(f"{ARMS[a]['name']} p {res['arms'][a]['fits']['primary_train_recall']['p']:.3f} / {res['arms'][a]['fits']['secondary_quoted_0.966']['p']:.3f}"
                  + (" (bound)" if res['arms'][a]['fits']['secondary_quoted_0.966']['flag'] else "") for a in ("dconf", "sconf", "cont")) + ".",
      files, [str(OUT / "sources" / "I_calibration_results.json")])
P.write()
