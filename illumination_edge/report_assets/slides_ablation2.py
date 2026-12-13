"""Monday slides, ablation 2 (loss term × weight), ready to run on the evaluation session's Stage 2 results. da3 env.

    python slides_ablation2.py --eval <Project>/pipeline_study/eval/stage2 --gap-threshold G --gap-source "DECISIONS <commit>"
                               [--runs-root <Project>/pipeline_study/runs] [--first-from <Project>/pipeline_study/eval/stage1]
                               [--scope train] [--name AB2_loss_terms]

S (100 × Split at τ*, with the tool's 95% CI) by loss term (first derivative, Hessian, Laplacian, first + Hessian 0.5/0.5)
× smoothness weight, from the evaluation tool's results.json. Each run's term and weight are read from its solves'
<stem>_optimum.json (fields variant, arm, gap_rel, cap) in the runs root, falling back to the run name. A point is drawn
hollow when any of its solves stopped with relative gap above G (the GPU session registers G in DECISIONS.md; it is
passed with --gap-threshold and its source with --gap-source, both required and printed on the figure), and is labelled
with the count above G and the median gap: under the matched-convergence rule such runs are reported, not ranked. With --first-from, a weight
with no first-derivative run in the Stage 2 results takes it from that evaluation (marked "Stage 1").
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note, INK, MUTED

TERMS = [("first", "first derivative"), ("hessian", "Hessian"), ("laplacian", "Laplacian"), ("mix", "first + Hessian\n0.5 / 0.5")]
TERM_ALIASES = {"first": "first", "d1": "first", "grad": "first", "hessian": "hessian", "hess": "hessian", "laplacian": "laplacian",
                "lap": "laplacian", "mix": "mix", "first_hessian": "mix", "first+hessian": "mix", "mix0.5": "mix"}
WEIGHT_KEY = {"a_cfg3": "cfg3", "b_disc_cand": "cand", "c_disc_conf": "dconf", "d_soft_conf": "sconf", "e_sobel_cont": "cont",
              "ceiling_contour_weight": "ceil"}


def weight_of(s):
    for k in WEIGHT_KEY:
        if s and s.startswith(k):
            return k
    return None


def term_of(variant, run):
    if variant:
        v = str(variant).lower()
        for k, t in TERM_ALIASES.items():
            if v == k or v.startswith(k):
                return t
    for k, t in sorted(TERM_ALIASES.items(), key=lambda x: -len(x[0])):
        if re.search(rf"(^|[._-]){re.escape(k)}($|[._-])", run.lower()):
            return t
    return "first"


def solves(root, run, stems):
    recs = []
    for s in stems:
        for f in (root / run / s / f"{s}_optimum.json", root / run / f"{s}_optimum.json"):
            if f.exists():
                recs.append(json.loads(f.read_text()))
                break
    return recs


G = None   # set from --gap-threshold in main()


def collect(res, root, scope, P, tag):
    sc = res["scopes"][scope]
    out = []
    for run, blk in sc["runs"].items():
        recs = solves(root, run, sc["images"])
        for f in recs[:1]:
            pass
        variant = recs[0].get("variant") if recs else None
        arm = recs[0].get("arm") if recs else run
        gaps = [r.get("gap_rel") for r in recs if r.get("gap_rel") is not None]
        if len(gaps) < len(recs):
            P.mismatches.append(f"{run}: {len(recs) - len(gaps)} solve records without gap_rel (counted as above G)")
        out.append(dict(run=run, term=term_of(variant, run), weight=weight_of(arm) or weight_of(run), S=blk["S"]["value"], ci=blk["S"]["ci"],
                        n=len(recs), n_cap=sum(1 for r in recs if r.get("gap_rel") is None or r["gap_rel"] > G), gap_med=float(np.median(gaps)) if gaps else None,
                        src=tag))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=PROJECT / "pipeline_study" / "runs")
    ap.add_argument("--first-from", type=Path)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--name", default="AB2_loss_terms")
    ap.add_argument("--gap-threshold", type=float, required=True, help="G: a solve whose relative gap at stop exceeds G is drawn hollow")
    ap.add_argument("--gap-source", required=True, help="where G is registered, e.g. 'DECISIONS.md <commit> (GPU session)'")
    a = ap.parse_args()
    global G
    G = a.gap_threshold
    P = Part(f"slides_ablation2_{a.name}", "Monday slides, ablation 2")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    R = collect(res, a.runs_root, a.scope, P, "Stage 2")
    n_img = res["scopes"][a.scope]["n_images"]
    if a.first_from:
        r1 = P.json(a.first_from / "results.json", "evaluation session (pipeline_eval output)")
        have = {(r["weight"], r["term"]) for r in R}
        for r in collect(r1, a.runs_root, a.scope, P, "Stage 1"):
            if r["term"] == "first" and r["weight"] in {x["weight"] for x in R} and ("first" not in [t for w, t in have if w == r["weight"]]):
                R.append(r)
    weights = [w for w in WEIGHT_KEY if any(r["weight"] == w for r in R)]
    cfg_S = next((r["S"] for r in R if r["weight"] == "a_cfg3" and r["term"] == "first"), None)

    def draw(mode, base):
        fig, ax = new_fig(mode)
        ms = 15 if mode == "slides" else 6
        nw = max(len(weights), 1)
        width = 0.7
        for j, w in enumerate(weights):
            st = ARMS[WEIGHT_KEY[w]]
            off = (j - (nw - 1) / 2) * width / nw
            for i, (t, tl) in enumerate(TERMS):
                rr = [r for r in R if r["weight"] == w and r["term"] == t]
                if not rr:
                    continue
                r = rr[0]
                x = i + off
                hollow = r["n_cap"] > 0
                ax.errorbar(x, r["S"], yerr=[[r["S"] - r["ci"][0]], [r["ci"][1] - r["S"]]], fmt=st["marker"], color=st["color"], ms=ms,
                            mfc="white" if hollow else st["color"], mec=st["color"], mew=2 if mode == "slides" else 0.8,
                            capsize=5 if mode == "slides" else 2, lw=1.6 if mode == "slides" else 0.7,
                            label=st["name"] if i == min(k for k, (tt, _) in enumerate(TERMS) if any(q["weight"] == w and q["term"] == tt for q in R)) else None)
                lab = f"{r['S']:.1f}"
                if hollow:
                    lab += f"\n{r['n_cap']}/{r['n']} > G" + (f"\ngap {r['gap_med'] * 100:.2g} %" if r["gap_med"] is not None else "")
                if r["src"] != "Stage 2":
                    lab += f"\n({r['src']})"
                ax.annotate(lab, (x, r["ci"][1]), textcoords="offset points", xytext=(0, 6 + (28 if mode == "slides" else 11) * (j % 2)), ha="center",
                            va="bottom", fontsize=base * 0.55)
        if cfg_S is not None:
            ax.axhline(cfg_S, color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"], lw=1.2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.15 * (hi - lo))
        ax.set_xticks(range(len(TERMS)), [tl for _, tl in TERMS])
        ax.set_xlim(-0.6, len(TERMS) - 0.4)
        ax.set_ylabel("S = 100 × Split at τ* 0.30 (lower is better)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="best", fontsize=base * 0.72)
        ax.set_title(f"Ablation 2: S by loss term × weight ({n_img} images; hollow = gap at stop > G = {G:g})")
        note(fig, f"Source: {a.eval}/results.json (pipeline_eval; scope '{a.scope}'), solve records in {a.runs_root}/<run>/<stem>/<stem>_optimum.json "
                  f"(variant, arm, gap_rel). G = {G:g} from {a.gap_source}. 95 % image-bootstrap CIs.", base)
        return fig

    files = figure(a.name, draw)
    P.add("figure", a.name, "Ablation 2: S by loss term × weight; " + "; ".join(
        f"{ARMS[WEIGHT_KEY[r['weight']]]['name'] if r['weight'] else r['run']} / {r['term']} {r['S']:.2f}" + (f" ({r['n_cap']}/{r['n']} solves with gap > G = {G:g})" if r["n_cap"] else "")
        for r in R) + ".", files, [str(a.eval / "results.json")])
    P.write()


if __name__ == "__main__":
    main()
