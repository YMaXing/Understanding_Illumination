"""Monday slides, ablation 1 (smooth vs discrete smoothness weights), rerunnable. da3 env.

    python slides_ablation1.py [--eval <Project>/pipeline_study/eval/stage1] [--tag 12]
    python slides_ablation1.py --eval <Project>/pipeline_study/eval/<60-image re-rank folder> --tag 60

Reads only the evaluation session's outputs (results.json, tables.md). Writes, labelled with the image count:
  slides/AB1_forest_dS_<tag>img.png   ΔS vs configuration 3 (paired 95% CI) for arms b–f, ordered by S, smooth (d, e)
                                       and discrete (b, c, f) in two colours; second panel: the controlled pairs d vs c
                                       and e vs b once the evaluation outputs carry them (otherwise marked pending)
  slides/AB1_scopes_dS_<tag>img.png   ΔS vs configuration 3 per scope, the 42 against the 38, same arms
(+ report/ versions at 300 dpi, sources/slides_ablation1_<tag>.json)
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

from ra_common import ARMS, OUT, PROJECT, Part, figure, new_fig, note, INK, MUTED

RUN = {"b": "b_disc_cand.g_none.r_frozen", "c": "c_disc_conf.g_none.r_frozen", "d": "d_soft_conf.g_none.r_frozen",
       "e": "e_sobel_cont.g_none.r_frozen", "f": "ceiling_contour_weight"}
ARMKEY = {"b": "cand", "c": "dconf", "d": "sconf", "e": "cont", "f": "ceil"}
SMOOTH = {"d", "e"}
COL = {"smooth": "#B07A2A", "discrete": "#3D2203"}   # two family colours (off the per-arm hues; arm markers kept)
REF = "a_cfg3.g_none.r_frozen"
PAIRS = [("d", "c", "soft step + confidence − discrete + confidence"), ("e", "b", "Sobel continuous − discrete candidate")]


CSCOPES = [("train", "train"), ("the42", "the 42"), ("the38", "the 38")]
# numbers quoted in the evaluation session's results entries, checked against the stored values when that eval is read
ENTRY = {"stage1_rerank60": dict(  # pipeline-study febbf31
    arms={"d": (-4.60, -0.36, -8.84), "e": (-3.66, 1.51, -8.84), "c": (-2.90, -0.67, -5.13), "f": (-2.28, 0.31, -4.87)},
    dc={"train": (-1.70, -3.09, -0.37), "the42": (-0.68, None, None), "the38": (-3.33, None, None)}, S_ref=36.84)}


def controlled_by_scope(res):
    """{(x, y): {scope: {value, ci, source}}} from results.json 'compare' ('<run x> - <run y>' → scope → split)."""
    out = {}
    comp = res.get("compare", {})
    for x, y, _ in PAIRS:
        key = f"{RUN[x]} - {RUN[y]}"
        if key in comp:
            out[(x, y)] = {sc: dict(value=v["split"]["value"], ci=v["split"]["ci"], source=f"results.json:compare/{key}/{sc}/split")
                           for sc, v in comp[key].items() if isinstance(v, dict) and "split" in v}
    return out


def find_controlled(res, tables_md):
    """Paired ΔS for d vs c and e vs b if the evaluation outputs carry them: any results.json entry whose key names both
    runs (or 'controlled'), else a tables.md row naming both runs with a 'v [lo, hi]' value. None when absent."""
    out = {}
    num = r"(-?\d+\.\d+)\s*\[\s*(-?\d+\.\d+),\s*(-?\d+\.\d+)\]"

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from walk(v, path + [str(k)])
        else:
            yield path, x
    for x, y, _ in PAIRS:
        rx, ry = RUN[x], RUN[y]
        for path, val in walk(res, []):
            p = "/".join(path)
            if (rx in p and ry in p) or ("controlled" in p and rx in p):
                if p.endswith("S/value"):
                    base = path[:-1]
                    node = res
                    for k in base:
                        node = node[k]
                    out[x + y] = dict(value=node["value"], ci=node["ci"], source=f"results.json:{'/'.join(base)}")
                    break
        if x + y in out:
            continue
        for line in tables_md.splitlines():
            if rx in line and ry in line and line.startswith("|"):
                m = re.search(num, line.replace("−", "-"))
                if m:
                    out[x + y] = dict(value=float(m.group(1)), ci=[float(m.group(2)), float(m.group(3))], source=f"tables.md: {line[:80]}")
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=PP.root("pipeline_study") / "eval" / "stage1")
    ap.add_argument("--tag", default=None, help="image count label (default: the train scope's image count)")
    ap.add_argument("--scope", default="train")
    a = ap.parse_args()
    a.eval = a.eval.resolve()
    P = Part(f"slides_ablation1_{a.tag or 'auto'}", "Monday slides, ablation 1")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    md = P.src(a.eval / "tables.md", "evaluation session (pipeline_eval output)").read_text()
    sc = res["scopes"][a.scope]
    n = sc["n_images"]
    tag = a.tag or str(n)
    arms = [k for k in "bcdef" if RUN[k] in sc["runs"]]
    order = sorted(arms, key=lambda k: sc["runs"][RUN[k]]["S"]["value"])
    ref = res.get("ref", REF)
    ctrl = find_controlled(res, md)
    cps = controlled_by_scope(res)
    for (x, y), d in cps.items():
        if a.scope in d:
            ctrl[x + y] = d[a.scope]
    s_ref = sc["runs"][ref]["S"]["value"]
    E = ENTRY.get(a.eval.name)
    if E:
        P.check(f"{a.eval.name}: configuration 3 S", E["S_ref"], s_ref, 0.005)
        for k, (dS, di, dm) in E["arms"].items():
            v = sc["runs"][RUN[k]]["vs_ref"]
            P.check(f"{a.eval.name}: {k} ΔS", dS, v["S"]["value"], 0.005)
            P.check(f"{a.eval.name}: {k} ΔER_i (points)", di, v["ER_i@0.30"]["value"], 0.005, 100)
            P.check(f"{a.eval.name}: {k} ΔER_m (points)", dm, v["ER_m@0.30"]["value"], 0.005, 100)
        for scn, (val, lo, hi) in E["dc"].items():
            got = cps.get(("d", "c"), {}).get(scn)
            P.check(f"{a.eval.name}: d − c ΔS {scn}", val, None if got is None else got["value"], 0.005)
            if got and lo is not None:
                P.check(f"{a.eval.name}: d − c CI low {scn}", lo, got["ci"][0], 0.005)
                P.check(f"{a.eval.name}: d − c CI high {scn}", hi, got["ci"][1], 0.005)

    def draw(mode, base):
        fig, (a1, a3, a2) = new_fig(mode, 1, 3, gridspec_kw=dict(width_ratios=[1.45, 1.25, 1]))
        ms = 14 if mode == "slides" else 5.5
        cap = 5 if mode == "slides" else 2
        lw = 1.8 if mode == "slides" else 0.7
        y = np.arange(len(order))[::-1]
        for yy, k in zip(y, order):
            d = sc["runs"][RUN[k]]["vs_ref"]["S"]
            fam = "smooth" if k in SMOOTH else "discrete"
            a1.errorbar(d["value"], yy, xerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], fmt=ARMS[ARMKEY[k]]["marker"], color=COL[fam],
                        ms=ms, capsize=cap, lw=lw)
            a1.text(d["ci"][1] + 0.25, yy, f"{d['value']:+.2f}\n(S {sc['runs'][RUN[k]]['S']['value']:.1f})".replace("-", "−"), va="center", fontsize=base * 0.62)
        a1.axvline(0, color=MUTED, lw=1.2)
        a1.set_yticks(y, [f"{k}  {ARMS[ARMKEY[k]]['name']}".replace("discrete candidate + ceiling contour", "cand. + ceiling contour") for k in order],
                      fontsize=base * 0.75)
        a1.grid(axis="y", visible=False)
        a1.set_xlabel(f"ΔS vs config. 3\n(S {s_ref:.1f}; points)", fontsize=base * 0.8)
        a1.set_title(f"ΔS, ordered by S", fontsize=base * 0.95)
        for fam, lab in (("smooth", "smooth weights (d, e)"), ("discrete", "discrete weights (b, c, f)")):
            a1.plot([], [], "o", color=COL[fam], ms=ms * 0.8, label=lab)
        a1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.26), ncols=1, fontsize=base * 0.7)
        # ΔS = (ΔER_i + ΔER_m) / 2: the shadow and material halves
        for yy, k in zip(y, order):
            v = sc["runs"][RUN[k]]["vs_ref"]
            fam = "smooth" if k in SMOOTH else "discrete"
            for key, off, mfc, mk in (("ER_i@0.30", 0.17, "white", "o"), ("ER_m@0.30", -0.17, COL[fam], "s")):
                d = v[key]
                x0, c = d["value"] * 100, np.array(d["ci"]) * 100
                a3.errorbar(x0, yy + off, xerr=[[x0 - c[0]], [c[1] - x0]], fmt=mk, color=COL[fam], mfc=mfc, mec=COL[fam], ms=ms * 0.8,
                            capsize=cap, lw=lw, mew=1.6 if mode == "slides" else 0.7)
                a3.text(c[1] + 0.3, yy + off, f"{x0:+.1f}".replace("-", "−"), va="center", fontsize=base * 0.58)
        a3.plot([], [], "o", mfc="white", mec=INK, color=INK, ms=ms * 0.8, label="Δ shadow failure rate (ER_i)")
        a3.plot([], [], "s", color=INK, ms=ms * 0.8, label="Δ material failure rate (ER_m)")
        a3.axvline(0, color=MUTED, lw=1.2)
        a3.set_yticks(y, [k for k in order], fontsize=base * 0.75)
        a3.grid(axis="y", visible=False)
        a3.set_xlabel("Δ failure rate vs config. 3\n(points; ΔS = their mean)", fontsize=base * 0.8)
        a3.set_title("Where ΔS comes from", fontsize=base * 0.95)
        a3.legend(loc="upper left", bbox_to_anchor=(0.0, -0.26), fontsize=base * 0.7)
        # controlled pairs, per scope
        a2.set_title("Controlled pairs", fontsize=base * 0.95)
        a2.axvline(0, color=MUTED, lw=1.2)
        a2.grid(axis="y", visible=False)
        rows = []
        for x, yb, lab in PAIRS:
            d = cps.get((x, yb))
            if d:
                for scn, sl in CSCOPES:
                    if scn in d:
                        rows.append((f"{x} − {yb}, {sl}", d[scn]))
            elif x + yb in ctrl:
                rows.append((f"{x} − {yb}, {a.scope}", ctrl[x + yb]))
            else:
                rows.append((f"{x} − {yb}", None))
        yp = np.arange(len(rows))[::-1]
        for yy, (lab, c) in zip(yp, rows):
            if c:
                a2.errorbar(c["value"], yy, xerr=[[c["value"] - c["ci"][0]], [c["ci"][1] - c["value"]]], fmt="D", color=COL["smooth"], ms=ms * 0.8,
                            capsize=cap, lw=lw)
                a2.text(c["ci"][1] + 0.2, yy, f"{c['value']:+.2f}".replace("-", "−"), va="center", fontsize=base * 0.62)
            else:
                why = "not run on these images" if (lab.startswith("e − b") and any(k not in sc["runs"] for k in ("b",)) and RUN["b"] not in sc["runs"]) else "pending"
                a2.text(0.5, yy, why, ha="center", va="center", fontsize=base * 0.62, color=MUTED, transform=a2.get_yaxis_transform())
        a2.set_ylim(-0.7, len(rows) - 0.3)
        a2.set_yticks(yp, [r[0] for r in rows], fontsize=base * 0.68)
        a2.set_xlabel("paired ΔS\n(smooth − discrete)", fontsize=base * 0.8)
        if not any(c for _, c in rows):
            a2.set_xlim(-5, 5)
        missing = [k for k in "bcdef" if k not in arms]
        fig.suptitle(f"Ablation 1: smooth vs discrete weights ({n} images; paired 95 % CIs)")
        note(fig, f"Source: {a.eval.relative_to(PROJECT)}/results.json (pipeline_eval; scope '{a.scope}'; reference {ref}). S = 100 × Split at τ* 0.30 = "
                  "100 × (ER_i + ER_m) / 2. d − c = soft step + confidence − discrete + confidence; e − b = Sobel continuous − discrete candidate."
                  + (f" Not on these images: {', '.join(missing)} (see the 12-image version)." if missing else ""), base)
        return fig

    files = figure(f"AB1_forest_dS_{tag}img", draw)
    P.add("figure", f"AB1_forest_dS_{tag}img",
          f"Ablation 1 ({n} images): ΔS against configuration 3 (S {s_ref:.2f}) with paired CIs, ordered by S: " + "; ".join(
              f"{k} {ARMS[ARMKEY[k]]['name']} {sc['runs'][RUN[k]]['vs_ref']['S']['value']:+.2f}" for k in order)
          + "; split into Δ shadow / Δ material failure rate (points): " + "; ".join(
              f"{k} {sc['runs'][RUN[k]]['vs_ref']['ER_i@0.30']['value'] * 100:+.2f} / {sc['runs'][RUN[k]]['vs_ref']['ER_m@0.30']['value'] * 100:+.2f}" for k in order)
          + (". Controlled pair d − c: " + "; ".join(f"{sl} {cps[('d', 'c')][scn]['value']:+.2f} [{cps[('d', 'c')][scn]['ci'][0]:+.2f}, {cps[('d', 'c')][scn]['ci'][1]:+.2f}]"
                                                    for scn, sl in CSCOPES if scn in cps.get(("d", "c"), {}))
             if ("d", "c") in cps else (". Controlled pairs: " + "; ".join(f"{x}−{y} {ctrl[x + y]['value']:+.2f}" for x, y, _ in PAIRS if x + y in ctrl) if ctrl else ". Controlled pairs pending.")),
          files, [str(a.eval / "results.json"), str(a.eval / "tables.md")])

    def draw_sc(mode, base):
        fig, ax = new_fig(mode)
        x = np.arange(len(order))
        wdt = 0.36
        for j, (scn, hatch) in enumerate((("the42", None), ("the38", "//"))):
            if scn not in res["scopes"]:
                continue
            S = res["scopes"][scn]
            for i, k in enumerate(order):
                d = S["runs"][RUN[k]]["vs_ref"]["S"]
                fam = "smooth" if k in SMOOTH else "discrete"
                xx = i + (j - 0.5) * wdt
                ax.bar(xx, d["value"], width=wdt * 0.95, color=COL[fam] if j == 0 else "white", edgecolor=COL[fam], hatch=hatch,
                       lw=1.5 if mode == "slides" else 0.6, label=(f"the {scn[3:]} ({S['n_images']} images)" if i == 0 else None))
                ax.errorbar(xx, d["value"], yerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], color=INK, capsize=4 if mode == "slides" else 1.5,
                            lw=1.2 if mode == "slides" else 0.5)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(x, [f"{k}\n{ARMS[ARMKEY[k]]['name']}" for k in order], fontsize=base * 0.7)
        ax.set_ylabel("ΔS against configuration 3 (points)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower left", fontsize=base * 0.75)
        ax.set_title(f"ΔS per scope: the 42 (filled) vs the 38 (hatched); smooth tan, discrete dark ({n} images)")
        note(fig, f"Source: {a.eval.relative_to(PROJECT)}/results.json scopes the42 / the38 (pipeline_eval); paired 95 % image-bootstrap CIs.", base)
        return fig

    files = figure(f"AB1_scopes_dS_{tag}img", draw_sc)
    P.add("figure", f"AB1_scopes_dS_{tag}img",
          f"ΔS against configuration 3 per scope ({n} images), the 42 vs the 38: " + "; ".join(
              f"{k} {res['scopes']['the42']['runs'][RUN[k]]['vs_ref']['S']['value']:+.2f} / {res['scopes']['the38']['runs'][RUN[k]]['vs_ref']['S']['value']:+.2f}"
              for k in order if 'the42' in res['scopes'] and 'the38' in res['scopes']) + ".",
          files, [str(a.eval / "results.json")])
    P.notes.append(f"controlled pairs found: {sorted(ctrl)}" if ctrl else "controlled pairs not yet in the evaluation outputs")
    P.write()


if __name__ == "__main__":
    main()
