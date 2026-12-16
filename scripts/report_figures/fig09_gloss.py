"""Figure 9: gloss within the 42 (train + val).

(a) glossy − non-glossy, configuration 3 (40k solves of the reflection session), ΔS (split error) and Δ long-range
    failure rate with the stored CIs: val without 084 (4 / 5 images), val with 084 (4 / 6), train + val, all 42
    (17 / 25; descriptive, in-sample for train). Stored: followups.json (reflection-sizing bf3f69f).
(b) per arm, paired against configuration 3 (20k) inside the glossy and the non-glossy images of the 42: ΔS and
    Δ long-range, val without 084 (4 / 5), train (13 / 19), pooled train + val without 084 (17 / 24). DERIVED by the
    committed scripts/report_tables/R_gloss_by_arm.py (its paired() is called here; its validation gate is re-run).
(c) long-range (d_R) failure rate when both patches lie in one region group of configuration 3's material term vs in
    different groups, per arm, glossy (17) and non-glossy of the 42 (25), train + val with 084, τ* 0.30; text gives the
    share of long-range failures that lie across groups. Configuration 3 (40k) rates and CIs: stored (followups.json);
    the other arms: DERIVED by the committed scripts/report_tables/R_region_groups_by_arm.py (its main() output is
    parsed here); no CIs exist for those.

Inputs are hash-checked against committed records: followups.json and longrange_d_pairs.csv against DECISIONS.md @
a99ebab (reflection-sizing, entry bf3f69f); pipeline-study rows / results against DECISIONS.md @ d05f4ac (entries
febbf31, 6c0b387, 87f7ae3). Scope images checked against split100.json @ annotations-v1.1.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig09_gloss.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STEM = "fig09_gloss"
EV = PP.root("pipeline_study") / "eval"
RS = PP.legacy("codebase-reflection") / "training" / "outputs" / "reflection_sizing" / "followups"
TABLES = FS.REPO / "scripts" / "report_tables"
DEC = "illumination_edge/DECISIONS.md"
INPUTS = [  # path, recorded prefix, pin, entry
    (RS / "followups.json", "843822e20f2dceefbea3", "a99ebab", "bf3f69f (reflection / gloss follow-ups 1-3)"),
    (RS / "longrange_d_pairs.csv", "f23284051a3efbc6f15d", "a99ebab", "bf3f69f (reflection / gloss follow-ups 1-3)"),
    (EV / "stage1_rerank60" / "rows.json", "b8c726ef5bd7e31b46d8", "d05f4ac", "febbf31 (Stage 1 re-rank, 60 train)"),
    (EV / "stage1_rerank60" / "results.json", "64087bd3e99c3f5aa01f", "d05f4ac", "febbf31 (Stage 1 re-rank, 60 train)"),
    (EV / "losscheck60" / "rows.json", "23ee889e5be2e4b5441c", "d05f4ac", "6c0b387 (loss-term re-rank, 60 train)"),
    (EV / "stage6" / "rows.json", "ad5f1244ab888099d93d", "d05f4ac", "87f7ae3 (Stage 6, val confirmation)"),
    (EV / "stage6" / "results.json", "0cbee1117ae97fe52dc5", "d05f4ac", "87f7ae3 (Stage 6, val confirmation)"),
]
DIFF_SCOPES = [("the 42, val without 084", "val_without_084", "val without 084"),
               ("the 42, val", "val", "val with 084"),
               ("the 42, train + val (descriptive)", "pooled79", "train + val, all 42 (descriptive)")]
ARM_SCOPES = [("val without 084", "val_without_084"), ("train", "train"), ("pooled 79", "pooled79")]
ARMS = [("d", "soft step + confidence"), ("c", "discrete + confidence")]
GL_GROUPS = [("glossy", "glossy (17)|0.3|region_group|"), ("non-glossy of the 42", "non-glossy of the 42 (25)|0.3|region_group|")]
RG_ARMS = [("configuration 3 (40k, csv)", "configuration 3", "configuration 3, 40k (stored)"),
           ("configuration 3 (20k)", "configuration 3", "configuration 3, 20k (derived)"),
           ("soft step + confidence", "soft step + confidence", "soft step + confidence (derived)"),
           ("discrete + confidence", "discrete + confidence", "discrete + confidence (derived)")]


def git_show(spec):
    return subprocess.run(["git", "-C", str(FS.REPO), "show", spec], check=True, capture_output=True, text=True).stdout


def verify(inputs):
    recs, out = {}, []
    for p, prefix, pin, entry in inputs:
        rec = recs.setdefault(pin, git_show(f"{pin}:{DEC}"))
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = h.startswith(prefix) and prefix in rec
        print(f"input {p} sha256 {h} | record {prefix} in {DEC} @ {pin} ({entry}): {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(f"hash check failed for {p}")
        out.append(dict(path=str(p.relative_to(FS.PROJECT)), sha256=h, record=f"{DEC} @ {pin}, entry {entry}",
                        recorded_prefix=prefix))
    return out


def split_check(stems, allowed, what):
    sp = json.loads(git_show("annotations-v1.1:metrics/splits/split100.json"))
    split = {r["stem"]: r["split"] for r in sp["images"]}
    bad = [s for s in stems if split.get(s) not in allowed]
    if bad:
        raise SystemExit(f"split check failed ({what}): {bad}")
    print(f"split check OK ({what}): {len(stems)} stems, all in {sorted(allowed)} (split100.json @ annotations-v1.1)")


def load(name):
    spec = importlib.util.spec_from_file_location(name, TABLES / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fmt(v, lo, hi, d=2):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]".replace("-", "−")


def style_ax(ax):
    ax.grid(axis="x", color=FS.GRID, lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    FS.setup()
    srcs = verify(INPUTS)
    F = json.loads(INPUTS[0][0].read_text())
    W, G3 = F["part1"]["within42"], F["part3"]

    # ---- derived per-arm values (R_gloss_by_arm.py: paired, same rows / bootstrap as the table script)
    RG = load("R_gloss_by_arm")
    R1 = json.loads((EV / "stage1_rerank60/rows.json").read_text())
    RL = json.loads((EV / "losscheck60/rows.json").read_text())
    R6 = json.loads((EV / "stage6/rows.json").read_text())
    sc1 = json.loads((EV / "stage1_rerank60/results.json").read_text())["scopes"]
    sc6 = json.loads((EV / "stage6/results.json").read_text())["scopes"]
    train, val = sorted(sc1["train"]["images"]), sorted(sc6["val"]["images"])
    split_check(train, {"train"}, "train")
    split_check(val, {"val"}, "val")
    the42 = set(sc1["the42"]["images"]) | set(sc6["the42"]["images"])
    glossy = set(sc1["glossy"]["images"]) | set(sc6["glossy"]["images"])
    rows = {"cfg3": {**R1["a_cfg3.snapshot20k"], **{s: R6["cfg3.batch20k"][s] for s in val}},
            "d": {**RL["d_long"], **{s: R6["final.d_long"][s] for s in val}},
            "c": {**R1["c_disc_conf.g_none.r_frozen"], **{s: R6["info.c_long"][s] for s in val}}}
    v19 = [s for s in val if s != "taiwei_cui_084"]
    sets = {"val without 084": v19, "train": train, "pooled 79": train + v19}
    vg = [s for s in val if s in the42 and s in glossy]
    vn = [s for s in val if s in the42 and s not in glossy]
    g1, g2 = RG.paired(rows, "d", "cfg3", vg)["S"], RG.paired(rows, "d", "cfg3", vn)["S"]
    assert (round(g1[0], 2), round(g1[1][0], 2), round(g1[1][1], 2)) == (1.10, -0.27, 1.91), g1
    assert (round(g2[0], 2), round(g2[1][0], 2), round(g2[1][1], 2)) == (0.18, -3.05, 4.33), g2
    print("gate OK: R_gloss_by_arm reproduces stored val the42_glossy / the42_non_glossy ΔS (stage6 tables.md)")
    arm_vals = {}
    for sn, im in sets.items():
        for gname, sel in (("glossy", lambda s: s in the42 and s in glossy),
                           ("non-glossy of the 42", lambda s: s in the42 and s not in glossy)):
            ims = [s for s in im if sel(s)]
            for x, _ in ARMS:
                p = RG.paired(rows, x, "cfg3", ims)
                arm_vals[(sn, gname, x)] = dict(n=len(ims), S=(p["S"][0], *p["S"][1]), LR=(p["LR"][0], *p["LR"][1]))

    # ---- derived region-group counts (R_region_groups_by_arm.py main() output)
    RR = load("R_region_groups_by_arm")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        RR.main()
    rg = {}
    pat = r"(\d+) / (\d+) \(([\d.]+) %\)"
    for ln in buf.getvalue().splitlines():
        if not ln.startswith("| ") or "fail / eligible" in ln or ln.startswith("|---"):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        arm, grp = cells[0], cells[1]
        diff, nog, same, share = (re.match(pat, c) for c in cells[2:6])
        rg[(arm, grp)] = dict(diff=(int(diff[1]), int(diff[2])), same=(int(same[1]), int(same[2])),
                              share=(int(share[1]), int(share[2])))
    # gate: the csv column reproduces the stored configuration 3 (40k) counts
    for gname, key in GL_GROUPS:
        for k, kk in (("same", "same group"), ("diff", "different groups")):
            st = G3[key + kk]
            assert rg[("configuration 3 (40k, csv)", gname)][k] == (st["n_fail"], st["n_pairs"]), (gname, k)
    print("gate OK: R_region_groups_by_arm reproduces the stored configuration 3 (40k) same / different-group counts")

    # ---- figure
    fig = plt.figure(figsize=(7.2, 8.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 1.35, 1.0], hspace=0.78, wspace=0.08, left=0.27, right=0.98,
                          top=0.95, bottom=0.08)
    plotted = []
    c3 = FS.arm("configuration 3")
    # (a)
    axa = [fig.add_subplot(gs[0, 0]), None]
    axa[1] = fig.add_subplot(gs[0, 1], sharey=axa[0])
    ya = list(range(len(DIFF_SCOPES)))[::-1]
    for j, (metric, title) in enumerate((("split", "ΔS (split error)"), ("long_range", "Δ long-range failure rate"))):
        ax = axa[j]
        style_ax(ax)
        ax.axvline(0, color=FS.MUTED, lw=0.8, zorder=1)
        for (key, sk, lab), yy in zip(DIFF_SCOPES, ya):
            d = W[key]["diff@0.3"][metric]
            v, lo, hi = d["value"], *d["ci"]
            if sk == "val_without_084":
                ax.axhspan(yy - 0.42, yy + 0.42, color="#F2F2F2", zorder=0, lw=0)
            ax.hlines(yy, lo, hi, color=c3["color"], lw=1.1, zorder=2)
            ax.plot(v, yy, marker=c3["marker"], ms=5, mfc=FS.SCOPES[sk]["mfc"], mec=c3["color"], mew=1.0, ls="none", zorder=3)
            ax.annotate(fmt(v, lo, hi, 1), (v, yy), xytext=(0, 4.5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=5.6)
            plotted.append(dict(panel="a", arm="configuration 3 (40k)", scope=lab, measure=title + " glossy − non-glossy",
                                value=v, ci=[lo, hi], source="stored"))
        ax.set_title(title + " (points)", fontsize=7.6)
        ax.set_xlabel("glossy − non-glossy, configuration 3 (40k)")
    axa[0].set_yticks(ya)
    axa[0].set_yticklabels([f"{lab} ({W[k]['glossy@0.3']['n']['images']} / {W[k]['non-glossy@0.3']['n']['images']})"
                            for k, _, lab in DIFF_SCOPES])
    axa[0].get_yticklabels()[0].set_fontweight("bold")
    plt.setp(axa[1].get_yticklabels(), visible=False)
    axa[0].set_ylim(-0.6, len(ya) - 0.2)

    # (b)
    axb = [fig.add_subplot(gs[1, 0]), None]
    axb[1] = fig.add_subplot(gs[1, 1], sharey=axb[0])
    brow, by = [], []
    y = 0.0
    for x, nm in reversed(ARMS):
        for gname in ("non-glossy of the 42", "glossy"):
            brow.append((x, gname))
            by.append(y)
            y += 1
        y += 0.5
    off = {"val_without_084": 0.26, "train": 0.0, "pooled79": -0.26}
    for j, (m, title) in enumerate((("S", "ΔS (split error)"), ("LR", "Δ long-range failure rate"))):
        ax = axb[j]
        style_ax(ax)
        ax.axvline(0, color=c3["color"], lw=0.8, ls=c3["ls"], zorder=1)
        for (x, gname), yy in zip(brow, by):
            st = FS.arm(dict(ARMS)[x])
            for sn, sk in ARM_SCOPES:
                r = arm_vals[(sn, gname, x)]
                v, lo, hi = r[m]
                yo = yy + off[sk]
                ax.hlines(yo, lo, hi, color=st["color"], lw=1.3 if sk == "val_without_084" else 0.9, zorder=2)
                ax.plot(v, yo, marker=st["marker"], ms=4.2, mfc=FS.SCOPES[sk]["mfc"], mec=st["color"], mew=0.9,
                        ls="none", zorder=3)
                plotted.append(dict(panel="b", arm=dict(ARMS)[x], images=gname, scope=sn, n=r["n"],
                                    measure=title + " vs configuration 3 (20k)", value=v, ci=[lo, hi], source="derived"))
        ax.set_title(title + " (points)", fontsize=7.6)
        ax.set_xlabel("arm − configuration 3 (20k), paired")
    nlab = {g: " / ".join(str(arm_vals[(sn, g, "d")]["n"]) for sn, _ in ARM_SCOPES) for g in ("glossy", "non-glossy of the 42")}
    axb[0].set_yticks(by)
    axb[0].set_yticklabels([f"{g} ({nlab[g]})" for _, g in brow])
    for x, nm in ARMS:
        top = max(yy for (a, _), yy in zip(brow, by) if a == x)
        axb[0].text(-0.02, top + 0.42, nm, transform=axb[0].get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=7.2, fontweight="bold", color=FS.arm(nm)["color"])
    plt.setp(axb[1].get_yticklabels(), visible=False)
    axb[0].set_ylim(-0.5, max(by) + 0.75)
    hb = [Line2D([], [], marker="o", ls="none", mfc=FS.SCOPES[sk]["mfc"], mec=FS.INK, ms=4.5,
                 label={"val_without_084": "val without 084 (decision scope)", "train": "train",
                        "pooled79": "pooled train + val without 084"}[sk]) for _, sk in ARM_SCOPES]
    axb[0].legend(handles=hb, loc="upper center", bbox_to_anchor=(1.04, -0.2), ncol=3, fontsize=6.2, frameon=False,
                  title="scope (top to bottom within each row); n per row = val without 084 / train / pooled",
                  title_fontsize=6.0)

    # (c)
    axc = [fig.add_subplot(gs[2, 0]), None]
    axc[1] = fig.add_subplot(gs[2, 1], sharey=axc[0])
    yc = list(range(len(RG_ARMS)))[::-1]
    for j, (gname, key) in enumerate(GL_GROUPS):
        ax = axc[j]
        style_ax(ax)
        for (rk, arm, lab), yy in zip(RG_ARMS, yc):
            st = FS.arm(arm)
            r = rg[(rk, gname)]
            vs, vd = 100 * r["same"][0] / r["same"][1], 100 * r["diff"][0] / r["diff"][1]
            ax.hlines(yy, vs, vd, color=st["color"], lw=0.6, ls=":", zorder=1)
            if rk.startswith("configuration 3 (40k"):
                for kk, vv in (("same group", vs), ("different groups", vd)):
                    s = G3[key + kk]
                    assert abs(s["rate"]["value"] - vv) < 1e-9
                    ax.hlines(yy, *s["rate"]["ci"], color=st["color"], lw=1.1, zorder=2)
            ax.plot(vs, yy, marker=st["marker"], ms=5, mfc="white", mec=st["color"], mew=1.0, ls="none", zorder=3)
            ax.plot(vd, yy, marker=st["marker"], ms=5, mfc=st["color"], mec=st["color"], mew=1.0, ls="none", zorder=3)
            ax.annotate(f"{r['same'][0]} / {r['same'][1]}", (vs, yy), xytext=(0, 4.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.4)
            ax.annotate(f"{r['diff'][0]} / {r['diff'][1]}", (vd, yy), xytext=(0, 4.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.4)
            sh = r["share"]
            ax.text(101, yy, f"{sh[0]} / {sh[1]}\n({100 * sh[0] / sh[1]:.1f} %)", fontsize=5.4, va="center", ha="left",
                    color=FS.INK)
            plotted.append(dict(panel="c", arm=lab, images=gname, same_group=list(r["same"]), different_groups=list(r["diff"]),
                                share_of_failures_across=list(sh), source="stored" if "40k" in rk else "derived"))
        n_img = "17" if gname == "glossy" else "25"
        ax.set_title(f"{gname} ({n_img} images)", fontsize=7.6)
        ax.set_xlim(-9, 124)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("long-range failure rate (%, τ* 0.30)")
        ax.text(101, max(yc) + 0.62, "share of failures\nacross groups", fontsize=5.4, ha="left", va="bottom", color=FS.MUTED)
    axc[0].set_yticks(yc)
    axc[0].set_yticklabels([lab for _, _, lab in RG_ARMS])
    plt.setp(axc[1].get_yticklabels(), visible=False)
    axc[0].set_ylim(-0.6, len(yc) + 0.1)
    hc = [Line2D([], [], marker="o", ls="none", mfc="white", mec=FS.INK, ms=4.5, label="both patches in one region group"),
          Line2D([], [], marker="o", ls="none", mfc=FS.INK, mec=FS.INK, ms=4.5, label="patches in different groups")]
    fig.legend(handles=hc, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.62, 0.0))
    for ax, txt in ((axa[0], "(a) Glossy − non-glossy within the 42, configuration 3 (40k; stored)"),
                    (axb[0], "(b) Arm − configuration 3 (20k), paired, inside glossy and inside non-glossy images of the 42 (derived)"),
                    (axc[0], "(c) Long-range failure rate by region group of configuration 3's material term, train + val, all 42")):
        fig.text(0.015, ax.get_position().y1 + 0.03, txt, fontsize=8, fontweight="bold", ha="left", va="bottom")
    out = FS.save(fig, STEM)
    print("wrote", *out)
    for p in plotted:
        if p["panel"] == "c":
            print(f"plotted c | {p['arm']} | {p['images']} | same {p['same_group']} | different {p['different_groups']} | share {p['share_of_failures_across']}")
        else:
            print(f"plotted {p['panel']} | {p['arm']} | {p.get('images', '')} | {p['scope']} | {p['measure']} | {fmt(p['value'], *p['ci'])}")
    sd = FS.FIG / "sources"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{STEM}.json").write_text(json.dumps(dict(
        figure=STEM, script=f"scripts/report_figures/{Path(__file__).name}", inputs=srcs,
        derived_by=["scripts/report_tables/R_gloss_by_arm.py (panel b)", "scripts/report_tables/R_region_groups_by_arm.py (panel c, all but configuration 3 40k)"],
        split_check="train images all 'train', val images all 'val' (split100.json @ annotations-v1.1)",
        plotted=plotted), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
