"""Monday slides, ablation 2 (loss term × weight), ready to run on the evaluation session's Stage 2 results. da3 env.

    python slides_ablation2.py --eval <Project>/pipeline_study/eval/stage2 [--runs-root <Project>/pipeline_study/runs]
                               [--first-from <Project>/pipeline_study/eval/stage1] [--scope train] [--name AB2_loss_terms]

S (100 × Split at τ*, with the tool's 95% CI) by loss term (first derivative, Hessian, Laplacian, first + Hessian 0.5/0.5)
× smoothness weight, from the evaluation tool's results.json.

Stage 2 layout (GPU amendment 6, training 2681644; ranking rule pipeline-study 517cd6f): each second-derivative term ×
weight has its 2× solution in runs/<weight bundle id>.l_<term>/ (the ranked one) and its stop-at-G solution in
runs/<weight bundle id>.l_<term>.stopG/. A term × weight is ranked only if S moves by ≤ 0.5 points between the two (over
the screening images) and every image has both saves; otherwise it is reported unranked.

Hollow = unranked under that stability rule:
  1. the evaluation session's own mark, if its results.json carries one for the run (any record keyed by the run with a
     ranked / unranked / stable flag, and the S change if given);
  2. otherwise derived from the same results.json: |S(<run>) − S(<run>.stopG)| > 0.5 on the scope, or any image without
     both saves in the runs root. The figure says which source was used.
Each hollow point is labelled with its S change and the median relative gap (at G / at 2×, from the solve records).
First-derivative solves reuse Stage 1 and count by definition. The Laplacian column is marked "not identifiable" (its
log L is not determined: amendment 6; reported, never carried). If Stage 2 includes arm e (Sobel continuous), it is plotted
as a third weight labelled "reference arm, requested (blocked at Stage 1 by the shadow-pair guard)".
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note

TERMS = [("first", "first derivative"), ("hessian", "Hessian"), ("laplacian", "Laplacian"), ("mix", "first + Hessian\n0.5 / 0.5")]
TERM_ALIASES = {"first": "first", "d1": "first", "grad": "first", "hessian": "hessian", "hess": "hessian", "laplacian": "laplacian",
                "lap": "laplacian", "mix": "mix", "first_hessian": "mix", "first+hessian": "mix", "mix0.5": "mix"}
WEIGHT_KEY = {"a_cfg3": "cfg3", "b_disc_cand": "cand", "c_disc_conf": "dconf", "d_soft_conf": "sconf", "e_sobel_cont": "cont",
              "ceiling_contour_weight": "ceil"}
STAB = 0.5   # points, the registered Stage 2 stability rule
# owner (2026-12-13): arm e, when Stage 2 includes it, is a third weight shown as a requested reference
WEIGHT_NOTE = {"e_sobel_cont": "reference arm, requested (blocked at Stage 1 by the shadow-pair guard)"}


def weight_label(w):
    n = ARMS[WEIGHT_KEY[w]]["name"]
    return f"{n}:\n{WEIGHT_NOTE[w].replace(' (', chr(10) + '(')}" if w in WEIGHT_NOTE else n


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
    recs = {}
    for s in stems:
        for f in (root / run / s / f"{s}_optimum.json", root / run / f"{s}_optimum.json"):
            if f.exists():
                recs[s] = json.loads(f.read_text())
                break
    return recs


def session_mark(res, run):
    """The evaluation session's own stability record for a run, if any: (unranked bool, dS or None, where) or None."""
    def walk(x, path):
        if isinstance(x, dict):
            if run in x and isinstance(x[run], dict):
                yield path + [run], x[run]
            for k, v in x.items():
                if k != "scopes":
                    yield from walk(v, path + [str(k)])
    for path, d in walk(res, []):
        keys = {k.lower(): k for k in d}
        flag = None
        for k in ("unranked", "not_ranked"):
            if k in keys and isinstance(d[keys[k]], bool):
                flag = d[keys[k]]
        for k in ("ranked", "stable", "is_ranked"):
            if flag is None and k in keys and isinstance(d[keys[k]], bool):
                flag = not d[keys[k]]
        if flag is None:
            continue
        ds = None
        for k in ("ds", "delta_s", "s_change", "ds_stop_2x"):
            if k in keys and isinstance(d[keys[k]], (int, float)):
                ds = float(d[keys[k]])
        return flag, ds, "/".join(path)
    return None


def collect(res, root, scope, tag, P):
    sc = res["scopes"][scope]
    stems = sc["images"]
    out = []
    for run, blk in sc["runs"].items():
        if run.endswith(".stopG"):
            continue
        recs = solves(root, run, stems)
        r0 = next(iter(recs.values()), {})
        term = term_of(r0.get("variant"), run)
        weight = weight_of(r0.get("arm") or run) or weight_of(run)
        row = dict(run=run, term=term, weight=weight, S=blk["S"]["value"], ci=blk["S"]["ci"], n=len(stems), src=tag,
                   unranked=False, dS=None, mark=None, gap2x=None, gapG=None)
        if term != "first":
            stop = run + ".stopG"
            recG = solves(root, stop, stems)
            g2 = [r.get("gap_rel") for r in recs.values() if r.get("gap_rel") is not None]
            gG = [r.get("gap_rel") for r in recG.values() if r.get("gap_rel") is not None]
            row["gap2x"] = float(np.median(g2)) if g2 else None
            row["gapG"] = float(np.median(gG)) if gG else None
            m = session_mark(res, run)
            if m is not None:
                row["unranked"], row["dS"], row["mark"] = m[0], m[1], f"evaluation session ({m[2]})"
                if row["dS"] is None and stop in sc["runs"]:
                    row["dS"] = blk["S"]["value"] - sc["runs"][stop]["S"]["value"]
            else:
                missing = [s for s in stems if s not in recs or s not in recG]
                if stop in sc["runs"]:
                    row["dS"] = blk["S"]["value"] - sc["runs"][stop]["S"]["value"]
                row["unranked"] = bool(missing) or row["dS"] is None or abs(row["dS"]) > STAB
                row["mark"] = "derived from results.json S (2× vs .stopG) and the saves present" + (
                    f"; {len(missing)} image(s) without both saves" if missing else "")
                P.notes.append(f"{run}: no stability mark found in the evaluation output; unranked status derived ({row['mark']})")
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=PROJECT / "pipeline_study" / "runs")
    ap.add_argument("--first-from", type=Path)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--name", default="AB2_loss_terms")
    a = ap.parse_args()
    P = Part(f"slides_ablation2_{a.name}", "Monday slides, ablation 2")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    R = collect(res, a.runs_root, a.scope, "Stage 2", P)
    n_img = res["scopes"][a.scope]["n_images"]
    if a.first_from:
        r1 = P.json(a.first_from / "results.json", "evaluation session (pipeline_eval output)")
        ws = {x["weight"] for x in R}
        have = {(r["weight"], r["term"]) for r in R}
        for r in collect(r1, a.runs_root, a.scope, "Stage 1", P):
            if r["term"] == "first" and r["weight"] in ws and (r["weight"], "first") not in have:
                R.append(r)
    weights = [w for w in WEIGHT_KEY if any(r["weight"] == w for r in R)]
    cfg_S = next((r["S"] for r in R if r["weight"] == "a_cfg3" and r["term"] == "first"), None)
    marks = sorted({r["mark"].split(" (")[0].split(";")[0] for r in R if r["mark"]})

    def draw(mode, base):
        fig, ax = new_fig(mode)
        ms = 15 if mode == "slides" else 6
        nw = max(len(weights), 1)
        width = 0.7
        li = [t for t, _ in TERMS].index("laplacian")
        ax.axvspan(li - 0.45, li + 0.45, color="#000000", alpha=0.06, lw=0)
        for j, w in enumerate(weights):
            st = ARMS[WEIGHT_KEY[w]]
            off = (j - (nw - 1) / 2) * width / nw
            first_i = min(k for k, (tt, _) in enumerate(TERMS) if any(q["weight"] == w and q["term"] == tt for q in R))
            for i, (t, tl) in enumerate(TERMS):
                rr = [r for r in R if r["weight"] == w and r["term"] == t]
                if not rr:
                    continue
                r = rr[0]
                x = i + off
                hollow = r["unranked"]
                ax.errorbar(x, r["S"], yerr=[[r["S"] - r["ci"][0]], [r["ci"][1] - r["S"]]], fmt=st["marker"], color=st["color"], ms=ms,
                            mfc="white" if hollow else st["color"], mec=st["color"], mew=2 if mode == "slides" else 0.8,
                            capsize=5 if mode == "slides" else 2, lw=1.6 if mode == "slides" else 0.7, label=weight_label(w) if i == first_i else None)
                lab = f"{r['S']:.1f}"
                if hollow:
                    lab += "\nunranked"
                    if r["dS"] is not None:
                        lab += f"\nΔS {r['dS']:+.2f}".replace("-", "−")
                    if r["gapG"] is not None or r["gap2x"] is not None:
                        f = lambda g: "–" if g is None else f"{g * 100:.2g}"
                        lab += f"\ngap {f(r['gapG'])} / {f(r['gap2x'])} %"
                if r["src"] != "Stage 2":
                    lab += f"\n({r['src']})"
                ax.annotate(lab, (x, r["ci"][1]), textcoords="offset points", xytext=(0, 6 + (28 if mode == "slides" else 11) * (j % 2)),
                            ha="center", va="bottom", fontsize=base * 0.55)
        if cfg_S is not None:
            ax.axhline(cfg_S, color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"], lw=1.2)
        lo, hi = ax.get_ylim()
        nleg = len(weights) + sum(1 for w in weights if w in WEIGHT_NOTE) * 2
        ax.set_ylim(lo - 0.16 * (hi - lo), hi + (0.12 + 0.06 * nleg) * (hi - lo))
        ax.text(li, ax.get_ylim()[0], "not identifiable\n(log L not determined;\nreported, never carried)\n", ha="center", va="bottom",
                fontsize=base * 0.62, color="#444444")
        ax.set_xticks(range(len(TERMS)), [tl for _, tl in TERMS])
        ax.set_xlim(-0.6, len(TERMS) - 0.4)
        ax.set_ylabel("S = 100 × Split at τ* 0.30 (lower is better)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=base * 0.66)
        ax.set_title(f"Ablation 2: S by loss term × weight ({n_img} images; hollow = unranked)")
        note(fig, f"Unranked = S moves > {STAB} points between the stop-at-G and 2× solutions, or a save is missing. "
                  f"Source: {a.eval}/results.json (pipeline_eval; scope '{a.scope}'); 2× solutions plotted; labels: ΔS (2× − stop) and median gap at G / at 2×. "
                  f"Unranked status: {', '.join(marks) if marks else 'n/a (no second-derivative runs)'}. Rule: pipeline-study 517cd6f; layout and "
                  "Laplacian ruling: training 2681644 (amendment 6). 95 % image-bootstrap CIs.", base)
        return fig

    files = figure(a.name, draw)
    P.add("figure", a.name, "Ablation 2: S by loss term × weight; " + "; ".join(
        f"{weight_label(r['weight']) if r['weight'] else r['run']} / {r['term']} {r['S']:.2f}"
        + (f" (unranked, ΔS {r['dS']:+.2f})" if r["unranked"] and r["dS"] is not None else (" (unranked)" if r["unranked"] else ""))
        for r in R) + ". The Laplacian is marked not identifiable.", files, [str(a.eval / "results.json")])
    P.write()


if __name__ == "__main__":
    main()
