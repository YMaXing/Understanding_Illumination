"""Region trade-off figure for the report and the email to Prof. Maxwell (da3 env).

    python region_tradeoff.py        # after region_tradeoff_data.py (metrics env) wrote sources/region_tradeoff.json

Every region and linking arm solved on the 12 screening images, ΔS (y) against Δlong-range error (x), both against d
with frozen regions (d first derivative, geometry none; S 27.31 on the 12), paired 95% CIs as error bars (the
evaluator's image bootstrap). Shaded: the registered acceptance region for linking arms (long-range change < 0 and
ΔS ≤ +0.5; also not blocked). Two versions: the 12 images (as registered) and the 11 without taiwei_cui_075
(information). Names are plain; the key maps numbers to names.
"""
import json

import numpy as np

from ra_common import OUT, Part, figure, new_fig, note

FAM = {  # family -> colour, marker (Okabe-Ito; categorical, fixed order)
    "hard-link variant": ("#0072B2", "o"),
    "hard link + lift-only merge guard": ("#D55E00", "s"),
    "soft link (symmetric)": ("#009E73", "D"),
    "soft link (lift-only)": ("#E69F00", "v"),
    "Stage 4 region arm": ("#CC79A7", "^"),
}
FAM_LABEL = {
    "hard-link variant": "hard-link variants",
    "hard link + lift-only merge guard": "hard link + lift-only merge guard",
    "soft link (symmetric)": "soft link, symmetric (λ 1e-3)",
    "soft link (lift-only)": "soft link, lift-only",
    "Stage 4 region arm": "Stage 4 region arms",
}
NAMES = {
    "cand": "region candidate",
    "candlink": "candidate + linking (Stage 4)",
    "v1_cand_c0.10_a200": "candidate + linking, χ cut 0.10, area ≥ 200",
    "v1_cand_c0.08_a50": "candidate + linking, χ cut 0.08, area ≥ 50",
    "v2_cand_c0.10_a200_g0.7": "candidate + guarded linking",
    "v2_frozen_c0.10_a200_g0.7": "frozen + guarded linking",
    "v3_frozen_tier2_c0.06_a200": "frozen + linking, χ cut 0.06",
    "split_cand_far0.15": "candidate + split linking, far cut 0.15",
    "split_cand_far0.20": "candidate + split linking, far cut 0.20",
    "split_frozen_far0.15": "frozen + split linking, far cut 0.15",
    "split_frozen_far0.20": "frozen + split linking, far cut 0.20",
    "v4_frozen": "frozen + forced links across relaxed boundaries",
    "v2b_cand_c0.10_a200_g0.7": "candidate + guarded linking (one ISD), χ 0.10",
    "v2b_cand_c0.15_a200_g0.7": "candidate + guarded linking (one ISD), χ 0.15",
    "v2_frozen_c0.10_a200_g0.7_lift0.1": "frozen + guarded linking, guard δ 0.1",
    "v2_frozen_c0.10_a200_g0.7_lift0.2": "frozen + guarded linking, guard δ 0.2",
    "v2b_cand_c0.10_a200_g0.7_lift0.1": "candidate + guarded linking (one ISD), guard δ 0.1",
    "v2b_cand_c0.10_a200_g0.7_lift0.2": "candidate + guarded linking (one ISD), guard δ 0.2",
    "frozen.sl_v2f_sym_l1e-3": "soft link, frozen + guarded links",
    "cand.sl_v2b_sym_l1e-3": "soft link, candidate + guarded links (one ISD)",
}


def plain(run):
    key = run.split(".r_", 1)[1]
    if key in NAMES:
        return NAMES[key]
    if ".sl_" in run:  # lift-only soft-link arms, once scored: base + λ
        base, sl = key.split(".sl_", 1)
        lam = sl.rsplit("_l", 1)[-1]
        return f"lift-only soft link on {'frozen' if base == 'frozen' else 'candidate'}, λ {lam}"
    raise KeyError(f"no plain name for {run}: add one to NAMES")


def place_labels(ax, xs, ys, texts, fs):
    """Greedy: for each point try 8 offsets, keep the one overlapping least with points and earlier labels."""
    fig = ax.figure
    fig.canvas.draw()
    tr = ax.transData
    pts = tr.transform(np.c_[xs, ys])
    placed = []
    r = fs * 1.15
    offs = [(r, r * 0.6), (-r, r * 0.6), (r, -r * 0.9), (-r, -r * 0.9), (0, r * 1.2), (0, -r * 1.4), (r * 1.6, 0), (-r * 1.6, 0)]
    for (px, py), t in zip(pts, texts):
        w, h = fs * 0.62 * len(t) + 4, fs * 1.1
        best, bscore = None, None
        for dx, dy in offs:
            cx, cy = px + dx, py + dy
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            score = sum(max(0, min(box[2], b[2]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[1], b[1])) for b in placed)
            score += sum(100 * fs for qx, qy in pts if box[0] - 3 < qx < box[2] + 3 and box[1] - 3 < qy < box[3] + 3)
            if bscore is None or score < bscore:
                best, bscore = (cx, cy, box), score
        cx, cy, box = best
        placed.append(box)
        x, y = tr.inverted().transform((cx, cy))
        ax.text(x, y, t, fontsize=fs, ha="center", va="center", weight="bold", color="#222", zorder=6)


def main():
    P = Part("region_tradeoff", "Region trade-off: ΔS against Δlong-range, against d with frozen regions, on the 12 screening images")
    D = P.json(OUT / "sources" / "region_tradeoff.json", "region_tradeoff_data.py (stored rows via pipeline_eval.paired)")
    if D["mismatches"]:
        raise SystemExit(f"data mismatches: {D['mismatches']}")
    P.notes.append(f"{len(D['checks'])} checks of the computed paired values against the stored rank / compare blocks, all passed")
    for k, v in D["sources"].items():
        P.sources[k] = dict(path=f"pipeline_study/{k}", sha256=v["sha256"], commit=v["entry"], expected=v["expected"], hash_ok=v["ok"])
    # registered numbers spot-checked against the results entries
    A = {a["run"].split(".r_", 1)[1]: a for a in D["arms"]}
    P.check("B v2b c0.10 dS", 2.31, A["v2b_cand_c0.10_a200_g0.7"]["the12"]["dS"]["value"], 0.005)
    P.check("B v4 dS", 5.62, A["v4_frozen"]["the12"]["dS"]["value"], 0.005)
    P.check("B split_frozen 0.20 dLR", -7.43, A["split_frozen_far0.20"]["the12"]["dLR"]["value"], 0.005)
    P.check("Stage 4 cand dLR", 4.05, A["cand"]["the12"]["dLR"]["value"], 0.005)
    P.check("Stage 4 candlink dS", 1.11, A["candlink"]["the12"]["dS"]["value"], 0.005)
    P.check("guard v2_frozen 0.2 dLR hi", -2.27, A["v2_frozen_c0.10_a200_g0.7_lift0.2"]["the12"]["dLR"]["ci"][1], 0.005)
    P.check("soft v2f dS", 3.63, A["frozen.sl_v2f_sym_l1e-3"]["the12"]["dS"]["value"], 0.005)
    P.check("soft v2b vs frozen dS w/o 075", 1.99, A["cand.sl_v2b_sym_l1e-3"]["without_075"]["dS"]["value"], 0.005)
    P.check("guard v2b 0.1 dS w/o 075", 1.67, A["v2b_cand_c0.10_a200_g0.7_lift0.1"]["without_075"]["dS"]["value"], 0.005)

    order = sorted(D["arms"], key=lambda a: (list(FAM).index(a["family"]), a["the12"]["dS"]["value"]))
    num = {a["run"]: i + 1 for i, a in enumerate(order)}
    fams_present = [f for f in FAM if any(a["family"] == f for a in order)]
    # one set of axis limits for both versions, so they compare by eye
    allx = [v for a in order for sc in ("the12", "without_075") for v in a[sc]["dLR"]["ci"] + [a[sc]["dLR"]["value"]]]
    ally = [v for a in order for sc in ("the12", "without_075") for v in a[sc]["dS"]["ci"] + [a[sc]["dS"]["value"]]]
    xlim = (min(allx) - 1.0, max(allx) + 1.0)
    ylim = (min(ally) - 0.8, max(ally) + 0.8)

    for scope, tag, title, sub in (("the12", "12img", "Region and linking arms on the 12 screening images",
                                    "against d with frozen regions (S 27.31); paired 95% CIs; as registered"),
                                   ("without_075", "12img_without_075", "Region and linking arms, the 12 without taiwei_cui_075 (11 images)",
                                    "against d with frozen regions; paired 95% CIs; information only")):
        inside = [a for a in order if a[scope]["dLR"]["value"] < 0 and a[scope]["dS"]["value"] <= 0.5 and not a["blocked"]]

        def draw(mode, base):
            fig, ax = new_fig(mode, 1, 1)
            fig.set_layout_engine(None)
            fig.subplots_adjust(left=0.07, right=0.53, top=0.84, bottom=0.17)
            ax.axvspan(xlim[0], 0, ymin=0, ymax=(0.5 - ylim[0]) / (ylim[1] - ylim[0]), color="#2E7D32", alpha=0.10, lw=0, zorder=0)
            ax.axhline(0, color="#777", lw=0.9, zorder=1)
            ax.axvline(0, color="#777", lw=0.9, zorder=1)
            ax.axhline(0.5, color="#2E7D32", lw=1.0, ls="--", zorder=1)
            ax.text(xlim[0] + 0.25, ylim[0] + 0.25, "acceptance region: long-range improves, ΔS ≤ +0.5", color="#1B5E20",
                    fontsize=base * 0.72, va="bottom", ha="left", zorder=6)
            ax.plot([0], [0], marker="+", ms=base * 0.9, mew=2, color="k", zorder=5)
            ax.text(0.15, -0.25, "d, frozen regions", fontsize=base * 0.7, ha="left", va="top", color="#222")
            xs, ys, labs = [], [], []
            for a in order:
                c, m = FAM[a["family"]]
                v = a[scope]
                x, y = v["dLR"]["value"], v["dS"]["value"]
                ax.errorbar(x, y, xerr=[[x - v["dLR"]["ci"][0]], [v["dLR"]["ci"][1] - x]], yerr=[[y - v["dS"]["ci"][0]], [v["dS"]["ci"][1] - y]],
                            fmt="none", ecolor=c, elinewidth=1.0 if mode == "slides" else 0.5, alpha=0.35, capsize=0, zorder=2)
                ax.plot(x, y, m, color=c, mec="white", mew=1.2 if mode == "slides" else 0.5, ms=base * 0.62, zorder=4)
                xs.append(x), ys.append(y), labs.append(str(num[a["run"]]))
            ax.set_xlim(*xlim), ax.set_ylim(*ylim)
            ax.set_xlabel("Δ long-range error vs d frozen (points; < 0 = better)")
            ax.set_ylabel("ΔS vs d frozen (points; < 0 = better)")
            place_labels(ax, xs, ys, labs, base * 0.7)
            # key on the right, grouped by family
            y0 = 0.86
            kfs = base * (0.7 if mode == "slides" else 0.62)
            lh = kfs * 1.45 / 72 / fig.get_figheight()
            for f in fams_present:
                c, m = FAM[f]
                fig.text(0.555, y0, "■" if m == "s" else {"o": "●", "D": "◆", "^": "▲", "v": "▼"}[m], color=c, fontsize=base * 0.8, va="top")
                fig.text(0.575, y0, FAM_LABEL[f], fontsize=kfs * 1.05, weight="bold", va="top")
                y0 -= lh * 1.05
                for a in order:
                    if a["family"] != f:
                        continue
                    v = a[scope]
                    star = "  ← inside" if a in inside else ""
                    fig.text(0.575, y0, f"{num[a['run']]:>2}  {plain(a['run'])}  ({v['dS']['value']:+.2f}, {v['dLR']['value']:+.2f}){star}".replace("-", "−"),
                             fontsize=kfs, va="top", color="#1a1a1a")
                    y0 -= lh
                y0 -= lh * 0.4
            fig.text(0.575, y0, "(ΔS, Δlong-range) in brackets", fontsize=kfs, va="top", color="#555")
            fig.suptitle(title, x=0.07, ha="left")
            fig.text(0.07, 0.895, sub, fontsize=base * 0.75, color="#444", ha="left")
            nin = ", ".join(plain(a["run"]) for a in inside) or "none"
            note(fig, f"In-sample screen on the 12 (the hard-link variants, the guard arms and the soft link were designed with these images in view). Acceptance as "
                      f"registered for linking arms: long-range change < 0, ΔS ≤ +0.5, not blocked; inside here: {nin}. Lift-only soft-link arms: not "
                      "scored yet (excluded as unconverged). Values: pipeline_eval.paired on each stage's stored rows.json (regionvars12, linkfix12, "
                      "stage4, softlink12), checked against the stored rank / compare blocks.", base)
            return fig

        files = figure(f"REG_tradeoff_{tag}", draw)
        P.add("figure", f"REG_tradeoff_{tag}",
              f"{title}: ΔS against Δlong-range error, both against d with frozen regions, paired 95% CIs; shaded = registered acceptance region "
              f"(long-range improves, ΔS ≤ +0.5). Inside: {', '.join(plain(a['run']) for a in inside) or 'none'}.", files,
              [f"pipeline_study/eval/{f}/rows.json" for f in ("regionvars12", "linkfix12", "stage4", "softlink12")])
    P.write()


if __name__ == "__main__":
    main()
