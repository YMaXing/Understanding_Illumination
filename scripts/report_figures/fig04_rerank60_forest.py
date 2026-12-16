"""Figure 4: weight re-rank (60 train images), paired ΔS vs configuration 3 with the shadow / material split.

Read-only. Inputs (hash-checked against the pipeline-study DECISIONS.md @ d05f4ac, re-rank results entry febbf31):
  <Project>/pipeline_study/eval/stage1_rerank60/results.json   (plotted values: vs_ref S, ER_i@0.30, ER_m@0.30; guards)
  <Project>/pipeline_study/eval/stage1_rerank60/tables.md      (self-check: the "ΔS split" rows, stored at 2 decimals)
Every plotted value is checked against tables.md before drawing. Scope images are checked against split100.json at
annotations-v1.1 (train only; no test image). Writes report/figures/fig04_rerank60_forest.{pdf,png} and
report/figures/sources/fig04_rerank60_forest.json.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig04_rerank60_forest.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fig_style as FS  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STEM = "fig04_rerank60_forest"
EV = PP.root("pipeline_study") / "eval" / "stage1_rerank60"
PIN, DEC = "d05f4ac", "illumination_edge/DECISIONS.md"
INPUTS = [  # path, recorded SHA-256 prefix, entry that records it
    (EV / "results.json", "64087bd3e99c3f5aa01f", "febbf31 (Stage 1 re-rank on all 60 train images)"),
    (EV / "tables.md", "777ae415476ad9bd0994", "febbf31 (Stage 1 re-rank on all 60 train images)"),
]
REF = "a_cfg3.snapshot20k"
RUNS = {  # run id -> plain name
    "d_soft_conf.g_none.r_frozen": "soft step + confidence",
    "e_sobel_cont.g_none.r_frozen": "Sobel continuous",
    "c_disc_conf.g_none.r_frozen": "discrete + confidence",
    "ceiling_contour_weight": "discrete candidate + ceiling contour",
}
GUARD = {"meanE_i": "shadow mean E", "meanE_m": "material mean E", "meanE_d_R": "long-range mean E", "leak": "leak",
         "meanE_s_random": "random-pair mean E", "leakfrac_i": "shadow leak fraction", "leakfrac_m": "material leak fraction"}


def git_show(spec):
    return subprocess.run(["git", "-C", str(FS.REPO), "show", spec], check=True, capture_output=True, text=True).stdout


def verify(inputs):
    rec = git_show(f"{PIN}:{DEC}")
    out = []
    for p, prefix, entry in inputs:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = h.startswith(prefix) and prefix in rec
        print(f"input {p} sha256 {h} | record {prefix} in {DEC} @ {PIN} ({entry}): {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(f"hash check failed for {p}")
        out.append(dict(path=str(p.relative_to(FS.PROJECT)), sha256=h, record=f"{DEC} @ {PIN}, entry {entry}",
                        recorded_prefix=prefix))
    return out


def split_check(stems, allowed):
    sp = json.loads(git_show("annotations-v1.1:metrics/splits/split100.json"))
    split = {r["stem"]: r["split"] for r in sp["images"]}
    bad = [s for s in stems if split.get(s) not in allowed]
    if bad:
        raise SystemExit(f"split check failed: {bad}")
    print(f"split check OK: {len(stems)} stems, all in {sorted(allowed)} (split100.json @ annotations-v1.1)")


def fmt(v, lo, hi):
    return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-", "−")


def main():
    FS.setup()
    srcs = verify(INPUTS)
    res = json.loads(INPUTS[0][0].read_text())
    md = INPUTS[1][0].read_text()
    sc = res["scopes"]["train"]
    split_check(sc["images"], {"train"})
    assert res["ref"] == REF and sc["n_images"] == 60
    blocked = res["stage_rule"]["blocked_train"]

    # plotted values (points): ΔS, ΔER_i ×100, ΔER_m ×100 against configuration 3
    M = [("S", 1, "ΔS (split error)"), ("ER_i@0.30", 100, "Δ shadow failure rate"), ("ER_m@0.30", 100, "Δ material failure rate")]
    vals = {}
    for rid in RUNS:
        v = sc["runs"][rid]["vs_ref"]
        vals[rid] = [(v[k]["value"] * f, v[k]["ci"][0] * f, v[k]["ci"][1] * f) for k, f, _ in M]
    # self-check against the stored "ΔS split" table (2 decimals)
    num = r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]"
    for rid in RUNS:
        line = next(ln for ln in md.splitlines() if ln.startswith(f"| train | {rid} |"))
        stored = [tuple(float(x) for x in m) for m in re.findall(num, line)]
        for (v, lo, hi), (sv, slo, shi) in zip(vals[rid], stored):
            assert max(abs(v - sv), abs(lo - slo), abs(hi - shi)) <= 0.005 + 1e-9, (rid, v, lo, hi, sv, slo, shi)
    print("self-check OK: plotted values equal tables.md 'ΔS split' rows (train) at the stored precision")

    order = sorted(RUNS, key=lambda r: sc["runs"][r]["S"]["value"])          # best S first (top)
    s_ref = sc["runs"][REF]["S"]["value"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharey=True, gridspec_kw=dict(wspace=0.08, width_ratios=[1, 1.15, 1]))
    y = {rid: len(order) - 1 - i for i, rid in enumerate(order)}
    plotted = []
    for j, (ax, (_, _, title)) in enumerate(zip(axes, M)):
        ax.axvline(0, color=FS.arm("configuration 3")["color"], lw=0.8, ls=FS.arm("configuration 3")["ls"], zorder=1)
        ax.grid(axis="x", color=FS.GRID, lw=0.5, zorder=0)
        for rid in order:
            st = FS.arm(RUNS[rid])
            v, lo, hi = vals[rid][j]
            is_b = bool(blocked.get(rid))
            ax.hlines(y[rid], lo, hi, color=st["color"], lw=1.1, zorder=2)
            ax.plot(v, y[rid], marker=st["marker"], ms=5.2, mec=st["color"], mew=1.0,
                    mfc="white" if is_b else FS.SCOPES["train"]["mfc"], zorder=3, ls="none")
            ax.annotate(fmt(v, lo, hi), (v, y[rid]), xytext=(0, 5.5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=5.6, color=FS.INK)
            plotted.append(dict(arm=RUNS[rid], measure=title, value=v, ci=[lo, hi], blocked=is_b))
        ax.set_title(title + " (points)")
        ax.set_xlabel("arm − configuration 3")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        lo_all = min(vals[r][j][1] for r in order)
        hi_all = max(vals[r][j][2] for r in order)
        pad = 0.12 * (hi_all - min(lo_all, 0))
        ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + pad)
    axes[0].set_yticks([y[r] for r in order])
    axes[0].set_yticklabels([RUNS[r] + ("\n(blocked: " + ", ".join(GUARD[g] for g in blocked[r]) + ")" if blocked.get(r) else "")
                             for r in order])
    axes[0].set_ylim(-0.6, len(order) - 0.25)
    axes[0].text(-0.08, len(order) - 0.45, f"configuration 3 (S {s_ref:.2f})", fontsize=5.8, color=FS.MUTED,
                 ha="right", va="center")
    handles = [Line2D([], [], marker="o", ls="none", mfc=FS.SCOPES["train"]["mfc"], mec=FS.INK, ms=5, label="passes every guard"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec=FS.INK, ms=5,
                      label="blocked by a guard (tolerance rule, margin 0.5)"),
               Line2D([], [], color=FS.arm("configuration 3")["color"], ls=FS.arm("configuration 3")["ls"], lw=0.8,
                      label="configuration 3 (reference, 0)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.17))
    out = FS.save(fig, STEM)
    print("wrote", *out)
    for p in plotted:
        print(f"plotted | {p['arm']} | {p['measure']} | {fmt(p['value'], *p['ci'])} | blocked={p['blocked']}")
    sd = FS.FIG / "sources"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{STEM}.json").write_text(json.dumps(dict(
        figure=STEM, script=f"scripts/report_figures/{Path(__file__).name}", inputs=srcs,
        split_check="train scope images all 'train' in metrics/splits/split100.json @ annotations-v1.1",
        reference=f"{REF} (configuration 3, 20k snapshot), S {s_ref}",
        guard_rule="results.json stage_rule.blocked_train (tolerance rule, margin 0.5; registered 7ba22fc)",
        plotted=plotted), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
