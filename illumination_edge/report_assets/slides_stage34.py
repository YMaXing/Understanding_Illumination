"""Monday slides, Stages 3 and 4 (registered pipeline-study 5b42734; ranking script 9a0aac4), ready to run when each
stage's evaluation is committed. da3 env; read-only on pipeline_study/eval and runs.

    python slides_stage34.py stage3 --eval <Project>/pipeline_study/eval/<stage3 folder> [--expect expect.json] [--tag 12]
    python slides_stage34.py stage4 --eval <Project>/pipeline_study/eval/<stage4 folder> [--expect expect.json] [--tag 12]

Stage 3: S, shadow and material failure rate per geometry option (none, depth, depth + folds, full geom_v1_1) for d first
derivative and d + mix (runs d_soft_conf.g_<geometry>.r_frozen[.l_mix]); configuration 3 as a line; the geometry
pre-screen's prediction under each option (from stage3_rank.json).
Stage 4: the same per region arm (frozen, α rule + depth bounds, + tier-2 linking; runs <carried>.r_frozen → .r_cand /
.r_candlink) for each carried combination, plus a fourth panel: long-range error on the glossy vs non-glossy images of the
42 (scopes the42_glossy / the42_non_glossy). Winners from stage4_rank.json are marked.
Hollow = unranked (stable / complete false in the stage's *_rank.json); 'blocked' = the tolerance rule's block list.
Numbers: the rank file's S must equal results.json's; with --expect (JSON {run: S, ...} copied from the stage's results
entry) every listed S is checked too. Output names end in _<tag>img (default: the train scope's image count), so a
later 60-image version sits beside the 12-image one.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note, INK, MUTED
from slides_common import draw_three, rank_marks, val

GEOMS = [("none", "no\ngeometry"), ("depth", "depth"), ("depthfold", "depth +\nfolds"), ("full", "full\ngeom_v1_1")]
REGIONS = [("frozen", "frozen"), ("cand", "α rule +\ndepth"), ("candlink", "+ tier-2\nlinking")]
SERIES_COL = {"first": ARMS["sconf"]["color"], "mix": "#00573F"}
RUNS = PROJECT / "pipeline_study" / "runs"


def median_gaps(run, stems):
    def med(r):
        g = []
        for s in stems:
            f = RUNS / r / s / f"{s}_optimum.json"
            if f.exists():
                x = json.loads(f.read_text()).get("gap_rel")
                if x is not None:
                    g.append(x)
        return float(np.median(g)) if g else None
    a, b = med(run + ".stopG"), med(run)
    if a is None and b is None:
        return None
    f = lambda g: "–" if g is None else f"{g * 100:.2g}"
    return f"{f(a)}/{f(b)} %"


def point(res, sc, marks, run, P):
    blk = res["scopes"][sc]["runs"].get(run)
    if blk is None:
        return None
    m = marks.get(run, {})
    if m and abs(m.get("S", blk["S"]["value"]) - blk["S"]["value"]) > 1e-9 and sc == "train":
        P.mismatches.append(f"{run}: rank file S {m['S']} differs from results.json {blk['S']['value']}")
    hollow = not (bool(m.get("stable", True)) and bool(m.get("complete", True)))
    return dict(blk=blk, hollow=hollow, blocked=list(m.get("blocked") or []), dS=m.get("dS_2x_minus_G"),
                gap=median_gaps(run, res["scopes"][sc]["images"]) if hollow else None)


def check_expect(P, res, expect, label):
    if not expect:
        return
    for run, s in json.loads(Path(expect).read_text()).items():
        got = res["scopes"]["train"]["runs"].get(run, {}).get("S", {}).get("value")
        P.check(f"{label}: S {run} (results entry)", s, got, 0.005)


def stage3(a):
    P = Part(f"slides_stage3_{a.tag or 'auto'}", "Monday slides, Stage 3")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    marks = rank_marks(a.eval)
    for f in a.eval.glob("*rank*.json"):
        P.src(f, "evaluation session (stage ranking)")
    rank = json.loads((a.eval / "stage3_rank.json").read_text()) if (a.eval / "stage3_rank.json").exists() else {}
    sc = a.scope
    n = res["scopes"][sc]["n_images"]
    tag = a.tag or str(n)
    ref = res["scopes"][sc]["runs"].get(res.get("ref"))
    series = []
    for term, suffix in (("first", ""), ("mix", ".l_mix")):
        pts = {}
        for g, _ in GEOMS:
            p = point(res, sc, marks, f"d_soft_conf.g_{g}.r_frozen{suffix}", P)
            if p:
                pts[g] = p
        series.append(dict(label=("d first derivative" if term == "first" else "d + mix (first + Hessian 0.5 / 0.5)"), color=SERIES_COL[term],
                           marker="D" if term == "first" else "o", points=pts))
    notes = {}
    for g, _ in GEOMS:
        pr = (marks.get(f"d_soft_conf.g_{g}.r_frozen") or {}).get("prescreen")
        if pr:
            notes[g] = f"pre-screen\ni {pr['new_i_0p50'] * 100:.1f} / m {pr['new_m_0p50'] * 100:.1f} %"
    check_expect(P, res, a.expect, "Stage 3")
    carry = rank.get("carry", [])

    def draw(mode, base):
        fig, axes = new_fig(mode, 1, 3, gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
        draw_three(fig, axes, GEOMS, series, ref, mode, base, cat_notes=notes)
        fig.suptitle(f"Stage 3, geometry: S and the shadow / material split for d ({n} images)", fontsize=base * (1.0 if mode == "slides" else 0.95))
        note(fig, f"Source: {a.eval}/results.json + stage3_rank.json (pipeline_eval; scope '{sc}'; reference {res.get('ref')}). Hollow = unranked (mix: S moves > 0.5 "
                  f"between stop-at-G and 2×, or a missing save); 'blocked' = tolerance rule vs configuration 3. Stage 3 carry: {', '.join(carry) or 'n/a'}. "
                  "Pre-screen = pairs newly relaxed at ρ 0.5 by the option in the pair-level pre-screen (pipeline-study d1c024c). 95 % image-bootstrap CIs.", base)
        return fig

    files = figure(f"AB3_stage3_geometry_{tag}img", draw)
    P.add("figure", f"AB3_stage3_geometry_{tag}img", f"Stage 3 ({n} images): " + "; ".join(
        f"{s['label'].split(' (')[0]} / {g}: S {p['blk']['S']['value']:.2f}, ER_i {p['blk']['ER_i@0.30']['value'] * 100:.1f} %, ER_m {p['blk']['ER_m@0.30']['value'] * 100:.1f} %"
        + (" (unranked)" if p["hollow"] else "") + (f" (blocked: {', '.join(p['blocked'])})" if p["blocked"] else "")
        for s in series for g, p in s["points"].items()) + f". Carry: {', '.join(carry) or 'n/a'}.", files, [str(a.eval / "results.json")])
    P.write()


def stage4(a):
    P = Part(f"slides_stage4_{a.tag or 'auto'}", "Monday slides, Stage 4")
    res = P.json(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    marks = rank_marks(a.eval)
    for f in a.eval.glob("*rank*.json"):
        P.src(f, "evaluation session (stage ranking)")
    rank = json.loads((a.eval / "stage4_rank.json").read_text()) if (a.eval / "stage4_rank.json").exists() else {}
    sc = a.scope
    n = res["scopes"][sc]["n_images"]
    tag = a.tag or str(n)
    ref = res["scopes"][sc]["runs"].get(res.get("ref"))
    carried = list(rank.get("per_combination", {}).keys()) or [r for r in res["scopes"][sc]["runs"] if r.startswith("d_soft_conf") and ".r_frozen" in r and not r.endswith(".stopG")]
    winners = rank.get("winners", {})
    series = []
    for c in carried:
        term = "mix" if c.endswith(".l_mix") else "first"
        geom = c.split(".g_")[1].split(".r_")[0]
        pts = {}
        for rg, _ in REGIONS:
            p = point(res, sc, marks, c.replace(".r_frozen", f".r_{rg}"), P)
            if p:
                if winners.get(c) == c.replace(".r_frozen", f".r_{rg}"):
                    p["blocked"] = p["blocked"]
                    p["winner"] = True
                pts[rg] = p
        series.append(dict(run=c, label=f"d {'+ mix' if term == 'mix' else 'first derivative'}, {dict(GEOMS)[geom].replace(chr(10), ' ')}" + ("" if geom == "none" else " geometry"),
                           color=SERIES_COL[term],
                           marker="D" if term == "first" else "o", points=pts))
    check_expect(P, res, a.expect, "Stage 4")
    carry = rank.get("carry", [])

    def draw(mode, base):
        fig, axes = new_fig(mode, 1, 4, gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1.15]))
        draw_three(fig, axes[:3], REGIONS, series, ref, mode, base)
        for s in series:                                   # winner marks on the S panel
            j = series.index(s)
            off = (j - (len(series) - 1) / 2) * 0.6 / max(len(series), 1)
            for i, (rg, _) in enumerate(REGIONS):
                p = s["points"].get(rg)
                if p and p.get("winner"):
                    v = p["blk"]["S"]["value"]
                    axes[0].plot(i + off, v, marker="*", ms=(22 if mode == "slides" else 9), mfc="none", mec=INK, mew=1.2)
        ax = axes[3]
        width = 0.8 / max(len(series), 1)
        for j, s in enumerate(series):
            for i, (rg, _) in enumerate(REGIONS):
                run = s["run"].replace(".r_frozen", f".r_{rg}")
                for k, (scn, hatch) in enumerate((("the42_glossy", None), ("the42_non_glossy", "//"))):
                    b = res["scopes"].get(scn, {}).get("runs", {}).get(run)
                    if not b:
                        continue
                    v, c = val(b, "ER_d_R@0.30", 100.0)
                    x = i + (j - (len(series) - 1) / 2) * width + (k - 0.5) * width * 0.48
                    ax.bar(x, v, width=width * 0.45, color=s["color"] if k == 0 else "white", edgecolor=s["color"], hatch=hatch, lw=1.2 if mode == "slides" else 0.5)
                    ax.errorbar(x, v, yerr=[[v - c[0]], [c[1] - v]], color=INK, capsize=2 if mode == "slides" else 1, lw=0.8 if mode == "slides" else 0.4)
        import matplotlib.patches as mpatches
        handles = []
        for k, (scn, lab) in enumerate((("the42_glossy", "glossy"), ("the42_non_glossy", "non-glossy"))):
            nn = res["scopes"].get(scn, {}).get("n_images")
            handles.append(mpatches.Patch(facecolor="#777777" if k == 0 else "white", edgecolor=INK, hatch=None if k == 0 else "//",
                                          label=f"{lab} of the 42" + (f" ({nn} images)" if nn else "")))
        if ref is not None:
            for k, scn in enumerate(("the42_glossy", "the42_non_glossy")):
                rb = res["scopes"].get(scn, {}).get("runs", {}).get(res.get("ref"))
                if rb:
                    rv, _ = val(rb, "ER_d_R@0.30", 100.0)
                    ax.axhline(rv, color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"] if k == 0 else ":", lw=1.1 if mode == "slides" else 0.5,
                               label=f"config. 3, {'glossy' if k == 0 else 'non-glossy'} {rv:.1f}")
        ax.set_xticks(range(len(REGIONS)), [t for _, t in REGIONS], fontsize=base * 0.62)
        ax.set_title("Long-range, the 42", fontsize=base * 0.95)
        ax.set_ylabel("ER_d_R at τ* (%)", fontsize=base * 0.75)
        ax.grid(axis="x", visible=False)
        h2, l2 = ax.get_legend_handles_labels()
        ax.legend(handles + h2, [x.get_label() for x in handles] + l2, loc="upper right", fontsize=base * 0.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(0, hi * 1.3)
        fig.suptitle(f"Stage 4, regions: S, the shadow / material split and long-range on glossy images ({n} images; ☆ = Stage 4 winner)",
                     fontsize=base * (1.0 if mode == "slides" else 0.9))
        note(fig, f"Source: {a.eval}/results.json + stage4_rank.json (pipeline_eval; scope '{sc}'; reference {res.get('ref')}). Hollow = unranked; 'blocked' = tolerance rule. "
                  f"Region arms are compared with each combination's frozen-region solve (long-range co-primary). Stage 4 carry: {', '.join(carry) or 'n/a'}. "
                  "95 % image-bootstrap CIs.", base)
        return fig

    files = figure(f"AB4_stage4_regions_{tag}img", draw)
    P.add("figure", f"AB4_stage4_regions_{tag}img", f"Stage 4 ({n} images): " + "; ".join(
        f"{s['label']} / {rg}: S {p['blk']['S']['value']:.2f}" + (" (winner)" if p.get("winner") else "") + (" (unranked)" if p["hollow"] else "")
        + (f" (blocked: {', '.join(p['blocked'])})" if p["blocked"] else "") for s in series for rg, p in s["points"].items())
        + f". Carry: {', '.join(carry) or 'n/a'}.", files, [str(a.eval / "results.json")])
    P.write()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("stage3", "stage4"))
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--scope", default="train")
    ap.add_argument("--tag")
    ap.add_argument("--expect", help="JSON {run: S} copied from the stage's results entry; each is checked against results.json")
    a = ap.parse_args()
    a.eval = a.eval.resolve()
    (stage3 if a.stage == "stage3" else stage4)(a)
