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
    ap.add_argument("--eval", type=Path, default=PROJECT / "pipeline_study" / "eval" / "stage1")
    ap.add_argument("--tag", default=None, help="image count label (default: the train scope's image count)")
    ap.add_argument("--scope", default="train")
    a = ap.parse_args()
    P = Part(f"slides_ablation1_{a.tag or 'auto'}", "Monday slides, ablation 1")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    md = P.src(a.eval / "tables.md", "evaluation session (pipeline_eval output)").read_text()
    sc = res["scopes"][a.scope]
    n = sc["n_images"]
    tag = a.tag or str(n)
    arms = [k for k in "bcdef" if RUN[k] in sc["runs"]]
    order = sorted(arms, key=lambda k: sc["runs"][RUN[k]]["S"]["value"])
    ctrl = find_controlled(res, md)
    s_ref = sc["runs"][REF]["S"]["value"]

    def draw(mode, base):
        fig, (a1, a2) = new_fig(mode, 1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
        ms = 15 if mode == "slides" else 6
        y = np.arange(len(order))[::-1]
        for yy, k in zip(y, order):
            d = sc["runs"][RUN[k]]["vs_ref"]["S"]
            fam = "smooth" if k in SMOOTH else "discrete"
            a1.errorbar(d["value"], yy, xerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], fmt=ARMS[ARMKEY[k]]["marker"], color=COL[fam],
                        ms=ms, capsize=6 if mode == "slides" else 2, lw=2 if mode == "slides" else 0.8)
            a1.text(d["ci"][1] + 0.25, yy, f"{d['value']:+.2f}  (S {sc['runs'][RUN[k]]['S']['value']:.1f})".replace("-", "−"), va="center", fontsize=base * 0.75)
        a1.axvline(0, color=MUTED, lw=1.2)
        a1.set_yticks(y, [f"{k}  {ARMS[ARMKEY[k]]['name']}" for k in order])
        a1.grid(axis="y", visible=False)
        a1.set_xlabel(f"ΔS against configuration 3 (S {s_ref:.1f}); points, lower is better")
        a1.set_title(f"Weight arms, ordered by S ({n} images)")
        for fam, lab in (("smooth", "smooth weights (d, e)"), ("discrete", "discrete weights (b, c, f)")):
            a1.plot([], [], "o", color=COL[fam], ms=ms * 0.8, label=lab)
        a1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), ncols=2, fontsize=base * 0.75)
        a2.set_title("Controlled pairs")
        a2.axvline(0, color=MUTED, lw=1.2)
        a2.grid(axis="y", visible=False)
        yp = np.arange(len(PAIRS))[::-1]
        for yy, (x, yb, lab) in zip(yp, PAIRS):
            c = ctrl.get(x + yb)
            if c:
                a2.errorbar(c["value"], yy, xerr=[[c["value"] - c["ci"][0]], [c["ci"][1] - c["value"]]], fmt="o", color=COL["smooth"], ms=ms,
                            capsize=6 if mode == "slides" else 2, lw=2 if mode == "slides" else 0.8)
                a2.text(c["ci"][1] + 0.2, yy, f"{c['value']:+.2f}".replace("-", "−"), va="center", fontsize=base * 0.75)
            else:
                a2.text(0.5, yy, "pending: not yet in\nthe evaluation outputs", ha="center", va="center", fontsize=base * 0.7, color=MUTED,
                        transform=a2.get_yaxis_transform())
        a2.set_ylim(-0.7, len(PAIRS) - 0.3)
        a2.set_yticks(yp, [f"{x} − {yb}\n{lab.split(' − ')[0]}\nvs {lab.split(' − ')[1]}" for x, yb, lab in PAIRS], fontsize=base * 0.65)
        a2.set_xlabel("ΔS (smooth − discrete)")
        if not ctrl:
            a2.set_xlim(-5, 5)
        fig.suptitle(f"Ablation 1: smooth vs discrete smoothness weights ({n} images; ΔS with paired 95 % CI)")
        note(fig, f"Source: {a.eval.relative_to(PROJECT)}/results.json (pipeline_eval; scope '{a.scope}'). S = 100 × Split at τ* 0.30. "
                  "Configuration 3 = a_cfg3.g_none.r_frozen.", base)
        return fig

    files = figure(f"AB1_forest_dS_{tag}img", draw)
    P.add("figure", f"AB1_forest_dS_{tag}img",
          f"Ablation 1 ({n} images): ΔS against configuration 3 (S {s_ref:.2f}) with paired CIs, ordered by S: " + "; ".join(
              f"{k} {ARMS[ARMKEY[k]]['name']} {sc['runs'][RUN[k]]['vs_ref']['S']['value']:+.2f}" for k in order)
          + (". Controlled pairs: " + "; ".join(f"{x}−{y} {ctrl[x + y]['value']:+.2f}" for x, y, _ in PAIRS if x + y in ctrl) if ctrl else ". Controlled pairs pending."),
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
