"""Monday slides, ablation 2 (loss term × weight) on the evaluation session's Stage 2 results. da3 env.

    python slides_ablation2.py --eval <Project>/pipeline_study/eval/stage2_all --weights d c e
                               [--gap-threshold 0.03747 --gap-source "<DECISIONS entry>"] [--runs-root <Project>/pipeline_study/runs]
                               [--first-from <Project>/pipeline_study/eval/stage1] [--scope train] [--name AB2_loss_terms]

Three panels per loss term (first derivative, Hessian, Laplacian, first + Hessian 0.5/0.5) × weight, from the evaluation
tool's results.json (2× solutions for the second-derivative terms; first-derivative solves are Stage 1's):
  S (100 × Split at τ*), the shadow failure rate ER_i and the material failure rate ER_m, each with the tool's 95% CI and
  configuration 3 (the evaluation's reference run) as a line.

Hollow = unranked under the Stage 2 stability rule (pipeline-study 517cd6f: S moves > 0.5 points between the stop-at-G
and 2× solutions, or an image lacks a save):
  1. the evaluation session's own mark: stage2_rank.json combos (stable, complete, blocked) or any ranked/unranked/stable
     record keyed by the run in results.json;
  2. otherwise derived from results.json (<run> vs <run>.stopG) and the saves present; the figure says which.
Hollow points are labelled "unranked" with ΔS (2× − stop) and the median gap at G / at 2× (solve records); combinations the
tolerance rule blocks are labelled "blocked". G (--gap-threshold) is information: printed in the footer, and every
stop-at-G save is checked to have gap ≤ G. The Laplacian is marked "not identifiable" (log L not determined: amendment 6;
reported, never carried). Arm e, when present, is labelled "reference arm, requested (blocked at Stage 1 by the shadow-pair
guard)".
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse
import json
import re
from pathlib import Path

import numpy as np

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note, INK, MUTED

TERMS = [("first", "first\nderivative"), ("hessian", "Hessian"), ("laplacian", "Laplacian"), ("mix", "first +\nHessian 0.5/0.5")]
TERM_ALIASES = {"first-derivative": "first", "first_derivative": "first", "first": "first", "d1": "first", "grad": "first", "hessian": "hessian",
                "hess": "hessian", "laplacian": "laplacian", "lap": "laplacian", "mix": "mix", "first_hessian": "mix", "first+hessian": "mix"}
WEIGHT_KEY = {"a_cfg3": "cfg3", "b_disc_cand": "cand", "c_disc_conf": "dconf", "d_soft_conf": "sconf", "e_sobel_cont": "cont",
              "ceiling_contour_weight": "ceil"}
LETTER = {"a": "a_cfg3", "b": "b_disc_cand", "c": "c_disc_conf", "d": "d_soft_conf", "e": "e_sobel_cont", "f": "ceiling_contour_weight"}
STAB = 0.5   # points, the registered Stage 2 stability rule
WEIGHT_NOTE = {"e_sobel_cont": "reference arm, requested (blocked at Stage 1 by the shadow-pair guard)"}
# numbers quoted in the Stage 2 results entries (pipeline-study f9cf5ad for d / c, 679c629 for e), checked when read
ENTRY = {"stage2_all": dict(S={"d_soft_conf.g_none.r_frozen": 27.31, "d_soft_conf.g_none.r_frozen.l_mix": 28.05, "d_soft_conf.g_none.r_frozen.l_hessian": 36.55,
                               "d_soft_conf.g_none.r_frozen.l_laplacian": 37.52, "c_disc_conf.g_none.r_frozen": 30.35, "c_disc_conf.g_none.r_frozen.l_mix": 30.93,
                               "c_disc_conf.g_none.r_frozen.l_hessian": 37.45, "c_disc_conf.g_none.r_frozen.l_laplacian": 38.78, "e_sobel_cont.g_none.r_frozen": 28.67,
                               "e_sobel_cont.g_none.r_frozen.l_hessian": 36.83, "e_sobel_cont.g_none.r_frozen.l_mix": 29.40, "e_sobel_cont.g_none.r_frozen.l_laplacian": 36.05},
                            dS={"d_soft_conf.g_none.r_frozen.l_hessian": 0.00, "d_soft_conf.g_none.r_frozen.l_mix": 0.10, "d_soft_conf.g_none.r_frozen.l_laplacian": 0.19,
                                "c_disc_conf.g_none.r_frozen.l_hessian": 0.38, "c_disc_conf.g_none.r_frozen.l_mix": 0.27, "c_disc_conf.g_none.r_frozen.l_laplacian": 0.65,
                                "e_sobel_cont.g_none.r_frozen.l_hessian": -0.19, "e_sobel_cont.g_none.r_frozen.l_mix": -0.19, "e_sobel_cont.g_none.r_frozen.l_laplacian": -0.58},
                            dER={"d_soft_conf.g_none.r_frozen": (-4.86, -6.02), "d_soft_conf.g_none.r_frozen.l_mix": (-7.89, -1.50),
                                 "d_soft_conf.g_none.r_frozen.l_hessian": (-9.31, 16.92), "d_soft_conf.g_none.r_frozen.l_laplacian": (-8.50, 18.05),
                                 "c_disc_conf.g_none.r_frozen": (-1.42, -3.38), "c_disc_conf.g_none.r_frozen.l_mix": (-6.28, 2.63),
                                 "c_disc_conf.g_none.r_frozen.l_hessian": (-7.89, 17.29), "c_disc_conf.g_none.r_frozen.l_laplacian": (-7.49, 19.55),
                                 "e_sobel_cont.g_none.r_frozen.l_mix": (-7.09, 0.38), "e_sobel_cont.g_none.r_frozen.l_hessian": (-9.51, 17.67),
                                 "e_sobel_cont.g_none.r_frozen.l_laplacian": (-10.32, 16.92)}, S_ref=32.75)}


def weight_of(s):
    for k in WEIGHT_KEY:
        if s and s.startswith(k):
            return k
    return None


def weight_label(w, wrap=True):
    n = ARMS[WEIGHT_KEY[w]]["name"]
    if w not in WEIGHT_NOTE:
        return n
    return f"{n}:\n{WEIGHT_NOTE[w].replace(' (', chr(10) + '(')}" if wrap else f"{n}: {WEIGHT_NOTE[w]}"


def term_of(variant, run):
    if variant:
        v = str(variant).lower()
        for k, t in sorted(TERM_ALIASES.items(), key=lambda x: -len(x[0])):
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


def session_mark(res, rank, run):
    """(unranked, dS, blocked list, where) from the evaluation session's own outputs, or None."""
    if rank and run in rank.get("combos", {}):
        c = rank["combos"][run]
        unr = not (bool(c.get("stable", True)) and bool(c.get("complete", True)))
        ds = (c["S"] - c["S_stopG"]) if c.get("S_stopG") is not None else None
        return unr, ds, list(c.get("blocked") or []), "stage2_rank.json combos"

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
        ds = next((float(d[keys[k]]) for k in ("ds", "delta_s", "s_change", "ds_stop_2x") if k in keys and isinstance(d[keys[k]], (int, float))), None)
        return flag, ds, [], "results.json/" + "/".join(path)
    return None


def collect(res, rank, root, scope, tag, P):
    sc = res["scopes"][scope]
    stems = sc["images"]
    out = []
    for run, blk in sc["runs"].items():
        if run.endswith(".stopG") or run == res.get("ref"):
            continue
        recs = solves(root, run, stems)
        r0 = next(iter(recs.values()), {})
        cb = (rank or {}).get("combos", {}).get(run, {})
        term = term_of(cb.get("term") or r0.get("variant"), run)
        weight = weight_of(cb.get("weight") or r0.get("arm") or run) or weight_of(run)
        row = dict(run=run, term=term, weight=weight, S=blk["S"]["value"], ci=blk["S"]["ci"], ERi=blk["ER_i@0.30"], ERm=blk["ER_m@0.30"],
                   n=len(stems), src=tag, unranked=False, dS=None, mark=None, gap2x=None, gapG=None, gapG_max=None,
                   blocked=list(cb.get("blocked") or []))
        if term != "first":
            stop = run + ".stopG"
            recG = solves(root, stop, stems)
            g2 = [r.get("gap_rel") for r in recs.values() if r.get("gap_rel") is not None]
            gG = [r.get("gap_rel") for r in recG.values() if r.get("gap_rel") is not None]
            row["gap2x"] = float(np.median(g2)) if g2 else None
            row["gapG"] = float(np.median(gG)) if gG else None
            row["gapG_max"] = float(max(gG)) if gG else None
            m = session_mark(res, rank, run)
            if m is not None:
                row["unranked"], row["dS"], bl, row["mark"] = m[0], m[1], m[2], f"evaluation session ({m[3]})"
                row["blocked"] = bl or row["blocked"]
                if row["dS"] is None and stop in sc["runs"]:
                    row["dS"] = blk["S"]["value"] - sc["runs"][stop]["S"]["value"]
            else:
                missing = [s for s in stems if s not in recs or s not in recG]
                if stop in sc["runs"]:
                    row["dS"] = blk["S"]["value"] - sc["runs"][stop]["S"]["value"]
                row["unranked"] = bool(missing) or row["dS"] is None or abs(row["dS"]) > STAB
                row["mark"] = "derived from results.json S (2× vs .stopG) and the saves present"
                P.notes.append(f"{run}: no stability mark found in the evaluation output; unranked status derived")
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=PP.root("pipeline_study") / "runs")
    ap.add_argument("--first-from", type=Path)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--weights", nargs="*", help="arm letters in plot order, e.g. d c e (default: every weight in the results)")
    ap.add_argument("--gap-threshold", type=float, help="G, information only (footer; stop-at-G saves checked to have gap ≤ G)")
    ap.add_argument("--gap-source", default="")
    ap.add_argument("--name", default="AB2_loss_terms")
    a = ap.parse_args()
    a.eval = a.eval.resolve()
    P = Part(f"slides_ablation2_{a.name}", "Monday slides, ablation 2")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    rank = P.json(a.eval / "stage2_rank.json", "evaluation session (Stage 2 ranking)") if (a.eval / "stage2_rank.json").exists() else None
    ref = res.get("ref")
    R = collect(res, rank, a.runs_root, a.scope, "Stage 2", P)
    sc = res["scopes"][a.scope]
    n_img = sc["n_images"]
    if a.first_from:
        r1 = P.json(a.first_from / "results.json", "evaluation session (pipeline_eval output)")
        ws = {x["weight"] for x in R}
        have = {(r["weight"], r["term"]) for r in R}
        for r in collect(r1, None, a.runs_root, a.scope, "Stage 1", P):
            if r["term"] == "first" and r["weight"] in ws and (r["weight"], "first") not in have:
                R.append(r)
    weights = [LETTER[k] for k in a.weights] if a.weights else [w for w in WEIGHT_KEY if w != "a_cfg3" and any(r["weight"] == w for r in R)]
    R = [r for r in R if r["weight"] in weights]
    REFB = sc["runs"][ref] if ref in sc["runs"] else None
    # ---- checks
    E = ENTRY.get(a.eval.name)
    if E:
        P.check(f"{a.eval.name}: configuration 3 S", E["S_ref"], REFB["S"]["value"], 0.005)
        byrun = {r["run"]: r for r in R}
        for run, v in E["S"].items():
            if run in byrun:
                P.check(f"{a.eval.name}: S {run}", v, byrun[run]["S"], 0.005)
        for run, v in E["dS"].items():
            if run in byrun:
                P.check(f"{a.eval.name}: S(2×) − S(G) {run}", v, byrun[run]["dS"], 0.005)
        for run, (di, dm) in E["dER"].items():
            if run in byrun:
                P.check(f"{a.eval.name}: ΔER_i {run}", di, (byrun[run]["ERi"]["value"] - REFB["ER_i@0.30"]["value"]) * 100, 0.005)
                P.check(f"{a.eval.name}: ΔER_m {run}", dm, (byrun[run]["ERm"]["value"] - REFB["ER_m@0.30"]["value"]) * 100, 0.005)
    gmax = max([r["gapG_max"] for r in R if r["gapG_max"] is not None], default=None)
    if a.gap_threshold is not None and gmax is not None and gmax > a.gap_threshold + 1e-12:
        P.mismatches.append(f"a stop-at-G save has gap {gmax:.6g} > G {a.gap_threshold}")
    marks = sorted({r["mark"].split(" (")[0] for r in R if r["mark"]})
    msrc = sorted({r["mark"] for r in R if r["mark"]})

    def draw(mode, base):
        fig, (a1, a2, a3) = new_fig(mode, 1, 3, gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
        ms = 13 if mode == "slides" else 5
        cap = 4 if mode == "slides" else 1.5
        lw = 1.5 if mode == "slides" else 0.6
        nw = max(len(weights), 1)
        width = 0.72
        li = [t for t, _ in TERMS].index("laplacian")
        for ax, key, scale, ttl, yl in ((a1, "S", 1.0, "Split error S", "S = 100 × Split at τ* (lower is better)"),
                                        (a2, "ERi", 100.0, "Shadow failure rate", "ER_i at τ* (%)"),
                                        (a3, "ERm", 100.0, "Material failure rate", "ER_m at τ* (%)")):
            ax.axvspan(li - 0.45, li + 0.45, color="#000000", alpha=0.06, lw=0)
            for j, w in enumerate(weights):
                st = ARMS[WEIGHT_KEY[w]]
                off = (j - (nw - 1) / 2) * width / nw
                for i, (t, tl) in enumerate(TERMS):
                    rr = [r for r in R if r["weight"] == w and r["term"] == t]
                    if not rr:
                        continue
                    r = rr[0]
                    x = i + off
                    if key == "S":
                        v, c = r["S"], np.array(r["ci"])
                    else:
                        d = r[key]
                        v, c = d["value"] * scale, np.array(d["ci"]) * scale
                    hollow = r["unranked"]
                    ax.errorbar(x, v, yerr=[[v - c[0]], [c[1] - v]], fmt=st["marker"], color=st["color"], ms=ms, mfc="white" if hollow else st["color"],
                                mec=st["color"], mew=1.8 if mode == "slides" else 0.7, capsize=cap, lw=lw,
                                label=weight_label(w) if (ax is a1 and i == 0) else None)
                    if key == "S":
                        if hollow:
                            lab = f"{v:.1f} unranked"
                            if r["dS"] is not None:
                                lab += f"\nΔS {r['dS']:+.2f}".replace("-", "−")
                            if r["gapG"] is not None or r["gap2x"] is not None:
                                f = lambda g: "–" if g is None else f"{g * 100:.2g}"
                                lab += f"\ngap {f(r['gapG'])}/{f(r['gap2x'])} %"
                            side = 0 if j == (nw - 1) / 2 else (-1 if j < (nw - 1) / 2 else 1)
                            # labels stay inside their term's column: centre for the middle weight, right-aligned for the others
                            ax.annotate(lab, (x, c[0]), textcoords="offset points", xytext=(0, -4), va="top",
                                        ha="center" if side == 0 else "right", fontsize=base * 0.5)
                        else:
                            ax.annotate(f"{v:.1f}", (x, c[1]), textcoords="offset points", xytext=(0, 4 + (9 if mode == "slides" else 3.5) * (j % 2)),
                                        ha="center", va="bottom", fontsize=base * 0.5)
            if REFB is not None:
                rv = REFB["S"]["value"] if key == "S" else REFB["ER_i@0.30" if key == "ERi" else "ER_m@0.30"]["value"] * scale
                ax.axhline(rv, color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"], lw=1.3 if mode == "slides" else 0.6)
                ax.text(len(TERMS) - 0.45, rv, f"config. 3\n{rv:.1f}", fontsize=base * 0.55, va="center", ha="left", color="#444444")
            ax.set_xticks(range(len(TERMS)), [tl for _, tl in TERMS], fontsize=base * 0.62)
            ax.set_xlim(-0.6, len(TERMS) - 0.4)
            ax.set_title(ttl, fontsize=base * 0.95)
            ax.set_ylabel(yl, fontsize=base * 0.75)
            ax.grid(axis="x", visible=False)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.14 * (hi - lo), hi + (0.10 if ax is a1 else (0.55 if ax is a2 else 0.08)) * (hi - lo))
            for i, (t, _) in enumerate(TERMS):
                col = [r for r in R if r["term"] == t]
                nb = sum(1 for r in col if r["blocked"])
                txt = []
                if t == "laplacian":
                    txt.append("not\nidentifiable")
                if col and nb == len(col):
                    reasons = sorted({b for r in col for b in r["blocked"]})
                    txt.append("blocked" + ("\n(material)" if all(b.endswith("_m") for b in reasons) and t != "laplacian" else ""))
                if txt and (ax is a1 or t == "laplacian"):
                    ax.text(i, ax.get_ylim()[0], "\n".join(txt), ha="center", va="bottom", fontsize=base * 0.5, color="#444444")
        h, l = a1.get_legend_handles_labels()
        a2.legend(h, l, loc="upper center", fontsize=base * 0.52)
        fig.suptitle("Second derivatives fix shadows but cost material pairs; the mix keeps most of the shadow gain at a small material cost",
                     fontsize=base * (1.0 if mode == "slides" else 0.95))
        gtxt = f" G = {a.gap_threshold:g} ({a.gap_source}); largest gap at the G save {gmax:.4g}." if a.gap_threshold is not None and gmax is not None else ""
        note(fig, f"Source: {a.eval.relative_to(PROJECT) if PROJECT in a.eval.parents else a.eval}/results.json + stage2_rank.json (pipeline_eval; scope '{a.scope}', "
                  f"{n_img} images; reference {ref}); 2× solutions for second-derivative terms; first derivative = Stage 1 solves. "
                  f"Hollow = unranked (S moves > {STAB} between stop-at-G and 2×, or a missing save; status: {', '.join(marks) or 'n/a'}); labels: ΔS and median gap "
                  f"at G / at 2×; 'blocked' = tolerance-rule block.{gtxt} Laplacian not identifiable: log L not determined (amendment 6), never carried. "
                  "95 % image-bootstrap CIs.", base)
        return fig

    files = figure(a.name, draw)

    def summ(r):
        s = f"{weight_label(r['weight'], wrap=False) if r['weight'] else r['run']} / {r['term']}: S {r['S']:.2f}, ER_i {r['ERi']['value'] * 100:.1f} %, ER_m {r['ERm']['value'] * 100:.1f} %"
        if r["unranked"]:
            s += f" (unranked, ΔS {r['dS']:+.2f})" if r["dS"] is not None else " (unranked)"
        elif r["blocked"]:
            s += f" (blocked: {', '.join(r['blocked'])})"
        return s
    P.add("figure", a.name, (f"Ablation 2 ({n_img} images): configuration 3 S {REFB['S']['value']:.2f}, ER_i {REFB['ER_i@0.30']['value'] * 100:.1f} %, "
                             f"ER_m {REFB['ER_m@0.30']['value'] * 100:.1f} %; " if REFB else "") + "; ".join(summ(r) for r in R)
          + ". The Laplacian is marked not identifiable.", files, [str(a.eval / "results.json")] + ([str(a.eval / "stage2_rank.json")] if rank else []))
    P.notes.append(f"stability marks from: {msrc}")
    P.write()


if __name__ == "__main__":
    main()
