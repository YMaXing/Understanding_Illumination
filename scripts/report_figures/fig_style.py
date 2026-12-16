"""Shared style for report/figures/: one arm colour map for every figure, plain names only, PDF + PNG at 300 dpi.

Arm colours extend the report palette already used on report-assets (illumination_edge/report_assets/ra_common.py:
Okabe-Ito + dark grey for configuration 3). Every arm also has a marker (secondary encoding), and every figure labels
arms by name, so colour is never the only cue.
Colour-blind check (OKLab ΔE×100 after Machado protan / deutan / tritan simulation; scratch helper, 2026-12-15) on the
sets of arms that share a figure:
- weight arms {configuration 3, discrete candidate, discrete + confidence, soft step + confidence, Sobel continuous,
  discrete candidate + ceiling contour}: worst pair 7.6 (deutan, soft step + confidence / Sobel continuous): markers and
  labels carry identity;
- cue fusion {q02, q05, q10, discrete + confidence, configuration 3}: worst 6.7 (tritan, q02 / q10), normal vision ≥ 11.9;
- {configuration 3, discrete + confidence, cue fusion q02, soft step + confidence}: worst 11.2.
Arms that are never plotted together may sit closer (e.g. cue fusion q05 and Sobel continuous).

Added 2026-12-15 (so that figure 12 can be re-run with any arm of the pooled final-candidate rule): the four soft-step
arms of the deviation (Sobel soft step r0 0.5, k 8; cue fusion q02 / combined refit q02 / combined refit q05 + soft step)
and the rule's other arms that had no colour (combined refit q02 / q05; discrete + confidence + level control / + ceiling
contour; soft step + confidence, candidate regions / mixed loss). Names are always printed beside or above every arm in
every figure, so colour is secondary. With 19 arms the map cannot keep every pair apart: same check as above, each added
colour against the arms that always share figure 12 and the final-selection figure {configuration 3, discrete +
confidence, cue fusion q02}: normal vision ≥ 11.8, worst simulated CVD 6.6 (discrete + confidence + ceiling contour);
any pair of the 19 in normal vision ≥ 6.9 (the existing soft step + confidence / cue fusion q10), added pairs ≥ 8.2;
under CVD some added pairs fall to 1.1 (Sobel soft step / cue fusion q02 + soft step, tritan), so they rely on the names.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = PP.root("project")  # project folder (project_paths.py)
REPO = Path(__file__).resolve().parents[2]             # repository root
FIG = REPO / "report" / "figures"

INK, MUTED, GRID = "#222222", "#8A8A8A", "#E3E3E3"

# plain name -> style. Keys are the plain names used in report/tables_for_report.md (item A legend gives the ids).
ARMS = {
    "configuration 3": dict(color="#4D4D4D", marker="s", ls=(0, (5, 3))),
    "discrete candidate": dict(color="#0072B2", marker="o", ls="-"),
    "discrete + confidence": dict(color="#E69F00", marker="^", ls="-"),
    "soft step + confidence": dict(color="#009E73", marker="D", ls="-"),
    "Sobel continuous": dict(color="#CC79A7", marker="v", ls=(0, (6, 2, 1, 2))),
    "discrete candidate + ceiling contour": dict(color="#D55E00", marker="P", ls=(0, (1, 1.5))),
    "cue fusion q02": dict(color="#56B4E9", marker="o", ls="-"),
    "cue fusion q05": dict(color="#332288", marker="h", ls="-"),
    "cue fusion q10": dict(color="#44AA99", marker="X", ls="-"),
    # added 2026-12-15: the four soft-step arms of the deviation and the pooled rule's other arms (see the docstring)
    "Sobel soft step r0 0.5, k 8": dict(color="#AA4499", marker="<", ls="-"),
    "cue fusion q02 + soft step": dict(color="#008695", marker=">", ls="-"),
    "combined refit q02": dict(color="#5E8C31", marker="p", ls="-"),
    "combined refit q05": dict(color="#997700", marker="H", ls="-"),
    "combined refit q02 + soft step": dict(color="#EE6677", marker="*", ls="-"),
    "combined refit q05 + soft step": dict(color="#CC3311", marker="d", ls="-"),
    "discrete + confidence + level control": dict(color="#7F3C8D", marker="8", ls=(0, (4, 2))),
    "discrete + confidence + ceiling contour": dict(color="#8C564B", marker="P", ls=(0, (4, 2))),
    "soft step + confidence, candidate regions": dict(color="#117733", marker="D", ls=(0, (4, 2))),
    "soft step + confidence, mixed loss": dict(color="#E7298A", marker="o", ls=(0, (4, 2))),
}
# scopes (not arms): ink + fill, as the report's earlier figures
SCOPES = {
    "train": dict(label="train (60)", mfc="#BBBBBB", mec="#777777"),
    "val_without_084": dict(label="val without 084 (19, decision scope)", mfc=INK, mec=INK),
    "val": dict(label="val with 084 (20)", mfc="white", mec=INK),
    "pooled79": dict(label="pooled train + val without 084 (79)", mfc="#666666", mec="#666666"),
}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
        "axes.grid": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def arm(name):
    if name not in ARMS:
        raise KeyError(f"arm {name!r} has no colour in fig_style.ARMS; add it there (one map for all figures)")
    return ARMS[name]


def save(fig, stem):
    """Write report/figures/<stem>.pdf and .png (300 dpi); returns the two paths."""
    FIG.mkdir(parents=True, exist_ok=True)
    out = [FIG / f"{stem}.pdf", FIG / f"{stem}.png"]
    fig.savefig(out[0], bbox_inches="tight")
    fig.savefig(out[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
