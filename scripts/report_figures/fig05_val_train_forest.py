"""Figure 5: soft step + confidence and discrete + confidence against configuration 3 on train (60), val without 084
(19, decision scope) and val with 084 (20): ΔS (split error), Δ shadow failure rate, Δ material failure rate.

Read-only; stored values only (nothing derived). Inputs, hash-checked against the pipeline-study DECISIONS.md @ d05f4ac:
  train: <Project>/pipeline_study/eval/stage1_rerank60/results.json + tables.md (entry febbf31; the registered 60-image
         comparison 7c7e506 / 339a8a6 -> febbf31; runs d_soft_conf.g_none.r_frozen, c_disc_conf.g_none.r_frozen vs
         a_cfg3.snapshot20k)
  val:   <Project>/pipeline_study/eval/stage6/results.json + tables.md (entry 87f7ae3; runs final.d_long, info.c_long vs
         cfg3.batch20k)
Plotted values come from results.json (vs_ref S, ER_i@0.30 x 100, ER_m@0.30 x 100) and are checked against each
tables.md "ΔS split" row before drawing. Scope images checked against split100.json @ annotations-v1.1.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig05_val_train_forest.py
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

STEM = "fig05_val_train_forest"
EV = PP.root("pipeline_study") / "eval"
PIN, DEC = "d05f4ac", "illumination_edge/DECISIONS.md"
E_RR, E_S6 = "febbf31 (Stage 1 re-rank on all 60 train images)", "87f7ae3 (Stage 6, val confirmation)"
INPUTS = [
    (EV / "stage1_rerank60" / "results.json", "64087bd3e99c3f5aa01f", E_RR),
    (EV / "stage1_rerank60" / "tables.md", "777ae415476ad9bd0994", E_RR),
    (EV / "stage6" / "results.json", "0cbee1117ae97fe52dc5", E_S6),
    (EV / "stage6" / "tables.md", "b16f476178ee742cbe42", E_S6),
]
ARMS = ["soft step + confidence", "discrete + confidence"]
# (scope key in fig_style.SCOPES, eval index into INPUTS, results scope, run id per arm)
SCOPES = [
    ("val_without_084", 2, "val_without_084", {"soft step + confidence": "final.d_long", "discrete + confidence": "info.c_long"}),
    ("val", 2, "val", {"soft step + confidence": "final.d_long", "discrete + confidence": "info.c_long"}),
    ("train", 0, "train", {"soft step + confidence": "d_soft_conf.g_none.r_frozen",
                           "discrete + confidence": "c_disc_conf.g_none.r_frozen"}),
]
M = [("S", 1, "ΔS (split error)"), ("ER_i@0.30", 100, "Δ shadow failure rate"), ("ER_m@0.30", 100, "Δ material failure rate")]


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
    res = {i: json.loads(INPUTS[i][0].read_text()) for i in (0, 2)}
    md = {i: INPUTS[i + 1][0].read_text() for i in (0, 2)}
    num = r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]"
    vals = {}
    for sk, i, rs, runs in SCOPES:
        sc = res[i]["scopes"][rs]
        split_check(sc["images"], {"train"} if sk == "train" else {"val"})
        for arm in ARMS:
            v = sc["runs"][runs[arm]]["vs_ref"]
            vals[(sk, arm)] = [(v[k]["value"] * f, v[k]["ci"][0] * f, v[k]["ci"][1] * f) for k, f, _ in M]
            line = next(ln for ln in md[i].splitlines() if ln.startswith(f"| {rs} | {runs[arm]} |"))
            stored = [tuple(float(x) for x in m) for m in re.findall(num, line)]
            assert len(stored) == 3
            for (a, lo, hi), (sa, slo, shi) in zip(vals[(sk, arm)], stored):
                assert max(abs(a - sa), abs(lo - slo), abs(hi - shi)) <= 0.005 + 1e-9, (sk, arm, a, sa)
    print("self-check OK: plotted values equal the tables.md 'ΔS split' rows at the stored precision")

    # rows: arm groups, scopes in SCOPES order (decision scope first, at the top of each group)
    rows, ypos, labels = [], [], []
    y = 0.0
    for arm in reversed(ARMS):
        for sk, *_ in reversed(SCOPES):
            rows.append((arm, sk))
            ypos.append(y)
            labels.append(FS.SCOPES[sk]["label"])
            y += 1
        y += 0.9
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    plotted = []
    for j, (ax, (_, _, title)) in enumerate(zip(axes, M)):
        ax.axvline(0, color=FS.arm("configuration 3")["color"], lw=0.8, ls=FS.arm("configuration 3")["ls"], zorder=1)
        ax.grid(axis="x", color=FS.GRID, lw=0.5, zorder=0)
        for (arm, sk), yy in zip(rows, ypos):
            st, sc = FS.arm(arm), FS.SCOPES[sk]
            v, lo, hi = vals[(sk, arm)][j]
            dec = sk == "val_without_084"
            if dec:
                ax.axhspan(yy - 0.45, yy + 0.45, color="#F2F2F2", zorder=0, lw=0)
            ax.hlines(yy, lo, hi, color=st["color"], lw=1.6 if dec else 1.0, zorder=2)
            ax.plot(v, yy, marker=st["marker"], ms=5.6 if dec else 4.8, mfc=sc["mfc"], mec=st["color"], mew=1.0, ls="none", zorder=3)
            ax.annotate(fmt(v, lo, hi), (v, yy), xytext=(0, 4.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=5.4, color=FS.INK, fontweight="bold" if dec else "normal")
            plotted.append(dict(arm=arm, scope=sc["label"], measure=title, value=v, ci=[lo, hi]))
        ax.set_title(title + " (points)")
        ax.set_xlabel("arm − configuration 3")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        lo_all = min(vals[k][j][1] for k in vals)
        hi_all = max(vals[k][j][2] for k in vals)
        ax.set_xlim(min(lo_all, 0) - 0.1 * (hi_all - lo_all), max(hi_all, 0) + 0.06 * (hi_all - lo_all))
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels)
    for t, (arm, sk) in zip(axes[0].get_yticklabels(), rows):
        if sk == "val_without_084":
            t.set_fontweight("bold")
    for arm in ARMS:
        top = max(yy for (a, _), yy in zip(rows, ypos) if a == arm)
        axes[0].text(-0.02, top + 0.62, arm, transform=axes[0].get_yaxis_transform(), ha="right", va="bottom",
                     fontsize=7.2, fontweight="bold", color=FS.arm(arm)["color"])
    axes[0].set_ylim(-0.6, max(ypos) + 1.1)
    handles = [Line2D([], [], marker="o", ls="none", mfc=FS.SCOPES[sk]["mfc"], mec=FS.INK, ms=5, label=FS.SCOPES[sk]["label"])
               for sk, *_ in SCOPES]
    handles.append(Line2D([], [], color=FS.arm("configuration 3")["color"], ls=FS.arm("configuration 3")["ls"], lw=0.8,
                          label="configuration 3 (reference, 0)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    out = FS.save(fig, STEM)
    print("wrote", *out)
    for p in plotted:
        print(f"plotted | {p['arm']} | {p['scope']} | {p['measure']} | {fmt(p['value'], *p['ci'])}")
    sd = FS.FIG / "sources"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{STEM}.json").write_text(json.dumps(dict(
        figure=STEM, script=f"scripts/report_figures/{Path(__file__).name}", inputs=srcs,
        split_check="train scope all 'train', val scopes all 'val' in metrics/splits/split100.json @ annotations-v1.1",
        runs={"train": "stage1_rerank60: d_soft_conf.g_none.r_frozen, c_disc_conf.g_none.r_frozen vs a_cfg3.snapshot20k",
              "val": "stage6: final.d_long, info.c_long vs cfg3.batch20k"},
        plotted=plotted), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
