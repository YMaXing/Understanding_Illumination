"""Monday slides: gloss, from the reflection session's follow-ups (read-only: ../codebase-reflection/training/outputs/
reflection_sizing/followups/followups.json, reflection-sizing bf3f69f). da3 env.

    python slides_gloss.py

(a) split error and long-range error on glossy (17) vs non-glossy (25) images within the 42 at τ* 0.30, with the session's
    95% image-bootstrap CIs and the glossy − non-glossy difference: val without 084 (decision scope), val, and train + val
    (descriptive).
(b) d-pair (long-range) failure rate when both patches share a region group in configuration 3's material term vs when
    they do not, glossy and non-glossy of the 42 (τ*), and the share of d pairs split across groups (glossy 172 / 226,
    non-glossy 200 / 335, from the stored pair counts).
Every plotted number is checked against the bf3f69f results entry; the file's SHA-256 against the prefix it quotes.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import numpy as np

from ra_common import PROJECT, Part, figure, new_fig, note, INK, MUTED

P = Part("slides_gloss", "Monday slides, gloss")
F = PP.legacy("codebase-reflection") / "training" / "outputs" / "reflection_sizing" / "followups" / "followups.json"
d = P.json(F, "reflection-sizing bf3f69f", "843822e20f2dceefbea3")
W = d["part1"]["within42"]
FL = PP.legacy("codebase-reflection") / "training" / "outputs" / "reflection_labels" / "step1.json"
LAB = P.json(FL, "reflection-sizing e8fb6a3", "488ab971fc7ac32ed6d0")
REF_KIND = "unsure as no"   # the entry's headline column; 'unsure as yes' in the footer
TAKEAWAY = "Gloss's long-range penalty runs through depth-separated pieces and ISD drift, not visible reflections."
SC = [("the 42, val without 084", "val without 084"), ("the 42, val", "val with 084"), ("the 42, train + val (descriptive)", "train + val\n(descriptive)")]
G3 = d["part3"]
COL = {"glossy": "#3D2203", "non-glossy": "#D9B46E"}


def g3(group, cut, kind):
    return G3[f"{group}|{cut}|region_group|{kind}"]


GL, NG = "glossy (17)", "non-glossy of the 42 (25)"
# ---- checks against bf3f69f
chk = [("val w/o 084 split glossy", 30.5, W["the 42, val without 084"]["glossy@0.3"]["split"]["value"]),
       ("val w/o 084 split non-glossy", 41.8, W["the 42, val without 084"]["non-glossy@0.3"]["split"]["value"]),
       ("val w/o 084 split difference", -11.3, W["the 42, val without 084"]["diff@0.3"]["split"]["value"]),
       ("val w/o 084 long-range difference", 3.8, W["the 42, val without 084"]["diff@0.3"]["long_range"]["value"]),
       ("train+val split difference", -1.2, W["the 42, train + val (descriptive)"]["diff@0.3"]["split"]["value"]),
       ("train+val long-range difference", 15.4, W["the 42, train + val (descriptive)"]["diff@0.3"]["long_range"]["value"]),
       ("glossy same-group d failure", 0.0, g3(GL, "0.3", "same group")["rate"]["value"]),
       ("glossy different-group d failure", 57.0, g3(GL, "0.3", "different groups")["rate"]["value"]),
       ("glossy same − different", -57.0, g3(GL, "0.3", "difference")["value"]),
       ("non-glossy same-group d failure", 1.6, g3(NG, "0.3", "same group")["rate"]["value"]),
       ("non-glossy different-group d failure", 46.5, g3(NG, "0.3", "different groups")["rate"]["value"]),
       ("non-glossy same − different", -44.9, g3(NG, "0.3", "difference")["value"])]
for lab, rep, st in chk:
    P.check(f"gloss: {lab}", rep, st, 0.05)
for lab, rep, ci in (("val w/o 084 split difference CI", (-31.7, 4.7), W["the 42, val without 084"]["diff@0.3"]["split"]["ci"]),
                     ("train+val long-range difference CI", (3.4, 27.9), W["the 42, train + val (descriptive)"]["diff@0.3"]["long_range"]["ci"]),
                     ("glossy same − different CI", (-66.9, -47.1), g3(GL, "0.3", "difference")["ci"]),
                     ("non-glossy same − different CI", (-55.1, -33.6), g3(NG, "0.3", "difference")["ci"])):
    for x, y in zip(rep, ci):
        if abs(x - y) > 0.05 + 1e-9:
            P.mismatches.append(f"gloss: {lab}: entry {rep}, stored {ci}")
for t, (yf, nf, yp, np_, dv, lo, hi) in {"d": (9, 103, 9, 103, 0.0, -10.0, 9.8), "i": (12, 214, 11, 214, 0.5, -6.6, 7.6),
                                          "m": (66, 404, 35, 404, 7.7, 1.4, 12.8)}.items():
    r = LAB[t][REF_KIND]
    P.check(f"labels: {t} yes failing", yf, r["yes_failing"], 0)
    P.check(f"labels: {t} n failing", nf, r["n_failing"], 0)
    P.check(f"labels: {t} yes passing", yp, r["yes_passing"], 0)
    P.check(f"labels: {t} n passing", np_, r["n_passing"], 0)
    P.check(f"labels: {t} failing − passing", dv, r["diff"], 0.05)
    P.check(f"labels: {t} difference CI low", lo, r["diff_ci"][0], 0.05)
    P.check(f"labels: {t} difference CI high", hi, r["diff_ci"][1], 0.05)
P.check("labels: m failing − passing, unsure as yes (+6.9)", 6.9, LAB["m"]["unsure as yes"]["diff"], 0.05)
share = {}
for grp, nm in ((GL, "glossy"), (NG, "non-glossy")):
    n = {k: g3(grp, "0.3", k)["n_pairs"] for k in ("same group", "different groups", "no group")}
    share[nm] = (n["different groups"], sum(n.values()))
P.check("gloss: glossy d pairs across groups (172 of 226)", 172, share["glossy"][0], 0)
P.check("gloss: glossy d pairs total (226)", 226, share["glossy"][1], 0)
P.check("gloss: non-glossy d pairs across groups (200 of 335)", 200, share["non-glossy"][0], 0)
P.check("gloss: non-glossy d pairs total (335)", 335, share["non-glossy"][1], 0)
P.check("gloss: glossy same-group n (49)", 49, g3(GL, "0.3", "same group")["n_pairs"], 0)
P.check("gloss: non-glossy same-group failures (2 of 127)", 2, g3(NG, "0.3", "same group")["n_fail"], 0)


def bars(ax, metric, mode, base, title):
    x = np.arange(len(SC))
    w = 0.36
    for k, (key, nm) in enumerate((("glossy@0.3", "glossy"), ("non-glossy@0.3", "non-glossy"))):
        for i, (sc, _) in enumerate(SC):
            m = W[sc][key][metric]
            n = W[sc][key].get("n")
            xx = i + (k - 0.5) * w
            ax.bar(xx, m["value"], width=w * 0.92, color=COL[nm], label=nm + " images of the 42" if i == 0 else None)
            ax.errorbar(xx, m["value"], yerr=[[m["value"] - m["ci"][0]], [m["ci"][1] - m["value"]]], color=INK if k else "#888888",
                        capsize=4 if mode == "slides" else 1.5, lw=1.2 if mode == "slides" else 0.5)
            ax.text(xx, 1.0, f"{m['value']:.1f}", ha="center", va="bottom", fontsize=base * 0.55, color="white" if k == 0 else INK)
    for i, (sc, _) in enumerate(SC):
        dd = W[sc]["diff@0.3"][metric]
        top = max(W[sc][k][metric]["ci"][1] for k in ("glossy@0.3", "non-glossy@0.3"))
        ax.text(i, top + 2, f"Δ {dd['value']:+.1f}\n[{dd['ci'][0]:+.1f}, {dd['ci'][1]:+.1f}]".replace("-", "−"), ha="center", va="bottom",
                fontsize=base * 0.55, fontweight="bold" if (dd["ci"][0] > 0 or dd["ci"][1] < 0) else "normal")
    ax.set_xticks(x, [t for _, t in SC], fontsize=base * 0.65)
    ax.set_ylabel(f"{title} (points, τ* 0.30)", fontsize=base * 0.75)
    ax.set_title(title, fontsize=base * 0.95)
    ax.grid(axis="x", visible=False)
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi * 1.6)


def draw(mode, base):
    fig, grid = new_fig(mode, 2, 2)
    a1, a2, a3, a4 = grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]
    bars(a1, "split", mode, base, "Split error")
    bars(a2, "long_range", mode, base, "Long-range error")
    a1.legend(loc="upper left", fontsize=base * 0.55)
    x = np.arange(2)
    w = 0.36
    for k, (kind, hatch) in enumerate((("same group", None), ("different groups", None))):
        for i, (grp, nm) in enumerate(((GL, "glossy"), (NG, "non-glossy"))):
            r = g3(grp, "0.3", kind)
            v, c = r["rate"]["value"], r["rate"]["ci"]
            xx = i + (k - 0.5) * w
            a3.bar(xx, v, width=w * 0.92, color=COL[nm] if k else "white", edgecolor=COL[nm], hatch=hatch, lw=1.5 if mode == "slides" else 0.6)
            a3.errorbar(xx, v, yerr=[[v - c[0]], [c[1] - v]], color=INK, capsize=4 if mode == "slides" else 1.5, lw=1.2 if mode == "slides" else 0.5)
            a3.text(xx, c[1] + 1.5, f"{v:.1f} %\n({r['n_fail']} / {r['n_pairs']})", ha="center", va="bottom", fontsize=base * 0.52)
    import matplotlib.patches as mpatches
    a3.legend(handles=[mpatches.Patch(facecolor="white", edgecolor=INK, label="both patches in one region group (open)"),
                       mpatches.Patch(facecolor="#777777", edgecolor=INK, label="patches in different groups (solid)")], loc="upper left", fontsize=base * 0.55)
    a3.set_xticks(x, [f"glossy (17)\nsplit across groups:\n{share['glossy'][0]} / {share['glossy'][1]} = {100 * share['glossy'][0] / share['glossy'][1]:.0f} %",
                      f"non-glossy of the 42 (25)\nsplit across groups:\n{share['non-glossy'][0]} / {share['non-glossy'][1]} = {100 * share['non-glossy'][0] / share['non-glossy'][1]:.0f} %"],
                  fontsize=base * 0.6)
    a3.set_ylabel("d-pair failure rate (%, τ* 0.30)", fontsize=base * 0.75)
    a3.set_title("d pairs fail across region groups", fontsize=base * 0.95)
    a3.set_ylim(0, 128)
    a3.set_yticks([0, 20, 40, 60, 80, 100])
    a3.grid(axis="x", visible=False)
    # labelled comparison: visible reflection in either patch, failing vs passing pairs (17 glossy images)
    types = [("d", "d (long-range)"), ("i", "i (shadow)"), ("m", "m (material)")]
    x = np.arange(len(types))
    for k, (side, nm, fc) in enumerate((("failing", "failing pairs", "#3D2203"), ("passing", "passing pairs", "white"))):
        for i, (t, _) in enumerate(types):
            r = LAB[t][REF_KIND]
            v, c = r[side], r[f"{side}_ci"]
            xx = i + (k - 0.5) * 0.36
            a4.bar(xx, v, width=0.33, color=fc, edgecolor="#3D2203", lw=1.5 if mode == "slides" else 0.6, label=nm if i == 0 else None)
            a4.errorbar(xx, v, yerr=[[v - c[0]], [c[1] - v]], color=INK if k else "#999999", capsize=4 if mode == "slides" else 1.5, lw=1.2 if mode == "slides" else 0.5)
            a4.text(xx, c[1] + 0.6, f"{r[f'yes_{side}']} / {r[f'n_{side}']}", ha="center", va="bottom", fontsize=base * 0.5)
    for i, (t, _) in enumerate(types):
        r = LAB[t][REF_KIND]
        top = max(r["failing_ci"][1], r["passing_ci"][1])
        a4.text(i, top + 3.2, f"Δ {r['diff']:+.1f} [{r['diff_ci'][0]:+.1f}, {r['diff_ci'][1]:+.1f}]".replace("-", "−"), ha="center", va="bottom",
                fontsize=base * 0.55, fontweight="bold" if (r["diff_ci"][0] > 0 or r["diff_ci"][1] < 0) else "normal")
    a4.set_xticks(x, [t for _, t in types], fontsize=base * 0.65)
    a4.set_ylabel("reflection visible in either patch (%)", fontsize=base * 0.7)
    a4.set_title("Labelled: visible reflection, failing vs passing pairs", fontsize=base * 0.9)
    a4.set_ylim(0, 34)
    a4.grid(axis="x", visible=False)
    a4.legend(loc="upper left", fontsize=base * 0.55)
    fig.suptitle("Gloss in the 42: split error is alike; the long-range excess sits on d pairs that the region map splits\n" + TAKEAWAY,
                 fontsize=base * (0.95 if mode == "slides" else 0.85))
    note(fig, "Sources (read-only): reflection-sizing bf3f69f, reflection_sizing/followups/followups.json (SHA-256 843822e2…), and e8fb6a3, reflection_labels/step1.json "
              "(488ab971…); configuration 3, τ* 0.30; 95 % image bootstrap (10,000, seed 0); bold Δ = CI excludes 0. Val has 4 glossy images of the 42. Region-group panel: "
              "train + val pooled, pairs with no group (glossy 5, non-glossy 8) not shown. Labels: 1,442 blind-labelled pairs on the 17 glossy images, unsure counted as no "
              f"(as yes: d {LAB['d']['unsure as yes']['diff']:+.1f}, i {LAB['i']['unsure as yes']['diff']:+.1f}, m {LAB['m']['unsure as yes']['diff']:+.1f}). "
              "Depth splits and ISD drift: e8fb6a3 step 2 (45 of 86 failing glossy d pairs depth-split) and step 3 (region chromaticity spread 0.208 glossy vs 0.129).", base)
    return fig


files = figure("GL1_gloss_within42", draw)
P.add("figure", "GL1_gloss_within42",
      "Gloss within the 42 (configuration 3, τ*): split error glossy vs non-glossy 30.5 vs 41.8 (val without 084; Δ −11.3 [−31.7, +4.7]) and "
      "−1.2 [−10.4, +7.6] pooled; long-range +3.8 [−29.4, +38.1] (val without 084) but +15.4 [+3.4, +27.9] pooled. d pairs fail almost only "
      "across region groups: glossy 0.0 % (0 / 49) same group vs 57.0 % different; non-glossy 1.6 % (2 / 127) vs 46.5 %; glossy images split "
      f"more d pairs across groups ({share['glossy'][0]} / {share['glossy'][1]}, 76 %) than non-glossy ({share['non-glossy'][0]} / {share['non-glossy'][1]}, 60 %)."
      + " Labelled reflections (17 glossy images, unsure as no): failing vs passing yes rate d 8.7 vs 8.7 % (+0.0 [−10.0, +9.8]), i 5.6 vs 5.1 % (+0.5 [−6.6, +7.6]), "
      "m 16.3 vs 8.7 % (+7.7 [+1.4, +12.8]). " + TAKEAWAY, files, [str(F), str(FL)])
P.write()
