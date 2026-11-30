#!/usr/bin/env python3
"""Phase 7m Part 0, item 5 (torch env, for matplotlib): render the review entries written by phase7m_part0.py report.

    training/run.sh tools/phase7m_review.py [--dir look084]

Reads outputs/phase7m/part0/review_entries.json and review_arrays.npz; writes outputs/phase7m/part0/review/NN_<kind>_<image>_<id>.png
and review/index.md. Each entry: crops of ℓI, ℓR and ℓL (display: exp, each crop scaled by its own 99.5th percentile of
brightness over valid pixels, gamma 2.2) with both patches and the segment drawn; the grader's profiles p_I, p_R, p_L
per channel (U-Net solid, the per-image optimum dashed), the straight line between the endpoint patch medians, and the
point where the scored excursion H is attained.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import common as CM  # noqa: E402

D = CM.OUT / "phase7m" / "part0"
COL = ("tab:red", "tab:green", "tab:blue")


def disp(l, valid):
    b = l.mean(-1)
    ref = np.percentile(b[valid], 99.5) if valid.any() else b.max()
    v = np.exp(l - ref)
    return np.clip(v, 0, 1) ** (1 / 2.2)


def seg_dist(p, a, b):
    """Channel-norm distance of each p(t) to the segment [a, b] in C-space, as the grader's excursion."""
    d = b - a
    dd = float(d @ d)
    u = np.clip(((p - a) @ d) / dd, 0, 1) if dd > 0 else np.zeros(len(p))
    q = a + u[:, None] * d
    return np.sqrt(np.mean((p - q) ** 2, axis=1))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="a subfolder of outputs/phase7m/part0 holding review_entries.json (default: part0 itself)")
    D_ = D / ap.parse_args().dir if ap.parse_args().dir else D
    meta = json.loads((D_ / "review_entries.json").read_text())
    Z = np.load(D_ / "review_arrays.npz")
    out = D_ / "review"
    out.mkdir(exist_ok=True)
    lines = ["# Phase 7m Part 0: review entries (U-Net step 14,000, val, failing at τ* 0.30)", "",
             f"Drawn with numpy default_rng({meta['seed']}): {sum(e['kind'] == 'i' for e in meta['entries'])} of {meta['failing_pool']['i']} failing shadow (i) pairs, "
             f"{sum(e['kind'] == 'm' for e in meta['entries'])} of {meta['failing_pool']['m']} failing material (m) pairs. Solid: U-Net; dashed: per-image optimum.", "",
             "| # | kind | image | id | ‖ΔℓI‖ | E (tol) | H (tol) | split fraction | bin | optimum passes | file |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in meta["entries"]:
        n, k = e["index"], e["kind"]
        y0, y1, x0, x1 = e["box"]
        lI, lR, lRo, valid = Z[f"{n}_lI"], Z[f"{n}_lR"], Z[f"{n}_lR_opt"], Z[f"{n}_valid"]
        fig = plt.figure(figsize=(14, 7.5))
        gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
        for j, (nm, im) in enumerate((("ℓI", lI), ("ℓR U-Net", lR), ("ℓL U-Net", lI - lR), ("ℓL optimum", lI - lRo))):
            ax = fig.add_subplot(gs[0, j])
            ax.imshow(disp(im, valid), interpolation="nearest")
            for (x, y, r), lab in ((e["A"], "A"), (e["B"], "B")):
                ax.add_patch(plt.Rectangle((x - x0 - r - 0.5, y - y0 - r - 0.5), 2 * r + 1, 2 * r + 1, fill=False,
                                           ec="yellow" if lab == e["lit_end"] else "cyan", lw=1.2))
                ax.text(x - x0, y - y0 - r - 2, lab, color="white", ha="center", va="bottom", fontsize=8)
            ax.plot([e["A"][0] - x0, e["B"][0] - x0], [e["A"][1] - y0, e["B"][1] - y0], color="white", lw=0.6, ls=":")
            ax.set_title(nm, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        PA = dict(I=np.array(e["PA_I"]), R=np.array(e["PA_R"]))
        PB = dict(I=np.array(e["PB_I"]), R=np.array(e["PB_R"]))
        PA["L"], PB["L"] = PA["I"] - PA["R"], PB["I"] - PB["R"]
        oA, oB = np.array(e["optimum"]["PA_R"]), np.array(e["optimum"]["PB_R"])
        scored = "R" if k == "i" else "L"
        for j, X in enumerate(("I", "R", "L")):
            ax = fig.add_subplot(gs[1, j])
            t, p = Z[f"{n}_u_t"], Z[f"{n}_u_{X}"]
            for c in range(3):
                ax.plot(t, p[:, c], color=COL[c], lw=1.3)
                ax.plot([t[0], t[-1]], [PA[X][c], PB[X][c]], color=COL[c], lw=0.7, ls=":")
                if X != "I":
                    ax.plot(Z[f"{n}_o_t"], Z[f"{n}_o_{X}"][:, c], color=COL[c], lw=0.9, ls="--", alpha=0.7)
            if X == scored or X == "I":
                d = seg_dist(p.astype(float), PA[X], PB[X])
                ti = int(np.argmax(d))
                ax.axvline(t[ti], color="k", lw=0.6)
                ax.set_title(f"p_{X}" + (f"  H_{X} {d[ti]:.3f} at t={t[ti]:.0f}" if X == scored else f"  H_I {e['H_I']:.3f}"), fontsize=9)
            else:
                ax.set_title(f"p_{X}", fontsize=9)
            ax.set_xlabel("t (px, A → B)", fontsize=8)
            ax.tick_params(labelsize=7)
        ax = fig.add_subplot(gs[1, 3])
        ax.axis("off")
        sf = "n/a (α undefined)" if e["split_fraction"] is None else f"{e['split_fraction']:+.3f}"
        txt = [f"{k} pair  {e['image']}  {e['id']}", f"|dlog I| {e['nI']:.3f}   lit end {e['lit_end']}",
               f"U-Net: E {e['E']:.3f} (tol {e['tolE']:.3f})", f"       H {e['H']:.3f} (tol {e['tolH']:.3f})" if e["tolH"] is not None else "",
               f"       {'α' if k == 'i' else 'β'} {sf}, bin {e['bin']}",
               f"optimum: E {e['optimum']['E']:.3f}, H {e['optimum']['H']:.3f}, {'passes' if e['optimum']['pass_tau_star'] else 'fails'} at τ*",
               f"textured {e['textured']}  σ_t {e['sigma_t']}", f"wandering path (H_I > τ*) {e['input_excursion']}",
               f"glossy pool {e['glossy_pool']}  geom_cross {e['geom_cross']}"]
        ax.text(0, 1, "\n".join(x for x in txt if x), va="top", family="DejaVu Sans Mono", fontsize=8)
        fig.suptitle(f"#{n}  {k}  {e['image']}  {e['id']}", fontsize=10)
        fig.tight_layout()
        fn = f"{n:02d}_{k}_{e['image']}_{e['id'].replace('=', '').replace(':', '')}.png"
        fig.savefig(out / fn, dpi=90)
        plt.close(fig)
        tolH = "-" if e["tolH"] is None else f"{e['H']:.3f} ({e['tolH']:.3f})"
        lines.append(f"| {n} | {k} | {e['image']} | {e['id']} | {e['nI']:.3f} | {e['E']:.3f} ({e['tolE']:.3f}) | {tolH} | {sf} | {e['bin']} | "
                     f"{'yes' if e['optimum']['pass_tau_star'] else 'no'} | {fn} |")
    (out / "index.md").write_text("\n".join(lines) + "\n")
    print("rendered", len(meta["entries"]), flush=True)


if __name__ == "__main__":
    main()
