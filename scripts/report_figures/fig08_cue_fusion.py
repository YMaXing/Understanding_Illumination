"""Figure 8: cue fusion q02 / q05 / q10, paired ΔS against discrete + confidence on pooled train + val without 084 (79),
train (60) and val without 084 (19), with each arm's guard status against configuration 3 under the pooled rule.

Read-only; stored values only. Inputs, hash-checked against the pipeline-study DECISIONS.md @ d05f4ac (entry 471aaf2,
full SHA-256 recorded):
  <Project>/pipeline_study/eval/cfuse/results.json  (compare 'c_fuse_qXX - c' / scope / split; blocks pooled79 runs
                                                     blocked_by and tolerance = guard status vs configuration 3)
  <Project>/pipeline_study/eval/cfuse/tables.md     (self-check of every plotted ΔS at the stored 2 decimals)
Scope images checked against split100.json @ annotations-v1.1.

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python scripts/report_figures/fig08_cue_fusion.py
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

STEM = "fig08_cue_fusion"
EV = PP.root("pipeline_study") / "eval" / "cfuse"
PIN, DEC = "d05f4ac", "illumination_edge/DECISIONS.md"
ENTRY = "471aaf2 (cue fusion solved results)"
INPUTS = [
    (EV / "results.json", "08cfe69f6dc24a44180cd3b92b0b6bf16edf16721fa794c6c96d1860d5449396", ENTRY),
    (EV / "tables.md", "b58ec043238dd93a32d046340f210160c812a353b9877b2498cc47ecc7dda2ea", ENTRY),
]
ARMS = [("c_fuse_q02", "cue fusion q02"), ("c_fuse_q05", "cue fusion q05"), ("c_fuse_q10", "cue fusion q10")]
SCOPES = [("pooled79", "pooled79", {"train", "val"}), ("train60", "train", {"train"}),
          ("val_without_084", "val_without_084", {"val"})]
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
        print(f"input {p} sha256 {h} | record {prefix[:20]}… in {DEC} @ {PIN} ({entry}): {'OK' if ok else 'MISMATCH'}")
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
    num = r"([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]"
    for sk, _, allowed in SCOPES:
        split_check(res["blocks"][sk]["images"], allowed)
    vals, guard = {}, {}
    for rid, _ in ARMS:
        for sk, _, _ in SCOPES:
            d = res["compare"][f"{rid} - c"][sk]["split"]
            vals[(rid, sk)] = (d["value"], d["ci"][0], d["ci"][1])
            line = next(ln for ln in md.splitlines() if ln.startswith(f"| {rid} - c | {sk} |"))
            sv, slo, shi = (float(x) for x in re.findall(num, line)[0])
            v, lo, hi = vals[(rid, sk)]
            assert max(abs(v - sv), abs(lo - slo), abs(hi - shi)) <= 0.005 + 1e-9, (rid, sk, v, sv)
        r = res["blocks"]["pooled79"]["runs"][rid]
        guard[rid] = [(GUARD[g], r["tolerance"][g]["value"], *r["tolerance"][g]["ci"]) for g in r["blocked_by"]]
    print("self-check OK: plotted ΔS equal tables.md 'c_fuse_qXX - c' rows at the stored precision")

    rows, ypos = [], []
    y = 0.0
    for rid, _ in reversed(ARMS):
        for sk, _, _ in reversed(SCOPES):
            rows.append((rid, sk))
            ypos.append(y)
            y += 1
        y += 0.9
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.axvline(0, color=FS.arm("discrete + confidence")["color"], lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.grid(axis="x", color=FS.GRID, lw=0.5, zorder=0)
    plotted = []
    names = dict(ARMS)
    for (rid, sk), yy in zip(rows, ypos):
        st = FS.arm(names[rid])
        scope_style = FS.SCOPES[SCOPES[[s[0] for s in SCOPES].index(sk)][1]]
        v, lo, hi = vals[(rid, sk)]
        blocked = sk == "pooled79" and bool(guard[rid])
        dec = sk == "val_without_084"
        if dec:
            ax.axhspan(yy - 0.45, yy + 0.45, color="#F2F2F2", zorder=0, lw=0)
        ax.hlines(yy, lo, hi, color=st["color"], lw=1.4 if sk == "pooled79" else 1.0, zorder=2)
        ax.plot(v, yy, marker=st["marker"], ms=5.4, mfc="white" if blocked else scope_style["mfc"], mec=st["color"],
                mew=1.1, ls="none", zorder=3)
        ax.annotate(fmt(v, lo, hi), (v, yy), xytext=(0, 4.5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=5.6, color=FS.INK)
        plotted.append(dict(arm=names[rid], scope=scope_style["label"], measure="ΔS vs discrete + confidence",
                            value=v, ci=[lo, hi], pooled_rule_blocked=blocked))
    ax.set_yticks(ypos)
    ax.set_yticklabels([FS.SCOPES[SCOPES[[s[0] for s in SCOPES].index(sk)][1]]["label"] for _, sk in rows])
    for t, (_, sk) in zip(ax.get_yticklabels(), rows):
        if sk == "val_without_084":
            t.set_fontweight("bold")
    lo_all = min(v[1] for v in vals.values())
    hi_all = max(v[2] for v in vals.values())
    ax.set_xlim(lo_all - 0.08 * (hi_all - lo_all), max(hi_all, 0) + 0.85 * (hi_all - lo_all))
    for rid, nm in ARMS:
        top = max(yy for (r, _), yy in zip(rows, ypos) if r == rid)
        ax.text(-0.02, top + 0.62, nm, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.2,
                fontweight="bold", color=FS.arm(nm)["color"])
        if guard[rid]:
            txt = "pooled rule vs configuration 3:\nblocked by " + "; ".join(f"{g} {fmt(v, lo, hi)}" for g, v, lo, hi in guard[rid])
        else:
            txt = "pooled rule vs configuration 3:\npasses every guard"
        ax.text(0.985, top + 0.62, txt, transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=5.8,
                color=FS.INK if guard[rid] else FS.MUTED, linespacing=1.15)
    ax.set_ylim(-0.6, max(ypos) + 1.1)
    ax.set_xlabel("ΔS (split error, points): cue fusion − discrete + confidence")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="none", mfc=FS.SCOPES[k]["mfc"], mec=FS.INK, ms=5, label=FS.SCOPES[k]["label"])
               for _, k, _ in SCOPES]
    handles += [Line2D([], [], marker="o", ls="none", mfc="white", mec=FS.INK, ms=5,
                       label="pooled 79, blocked by a guard (open)"),
                Line2D([], [], color=FS.arm("discrete + confidence")["color"], ls=(0, (5, 3)), lw=0.9,
                       label="discrete + confidence (reference, 0)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.45, -0.2))
    out = FS.save(fig, STEM)
    print("wrote", *out)
    for p in plotted:
        print(f"plotted | {p['arm']} | {p['scope']} | {fmt(p['value'], *p['ci'])} | pooled blocked={p['pooled_rule_blocked']}")
    for rid, nm in ARMS:
        print(f"guard (pooled 79 vs configuration 3) | {nm} | " + ("; ".join(f"{g} {fmt(v, lo, hi)}" for g, v, lo, hi in guard[rid]) or "passes"))
    sd = FS.FIG / "sources"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{STEM}.json").write_text(json.dumps(dict(
        figure=STEM, script=f"scripts/report_figures/{Path(__file__).name}", inputs=srcs,
        split_check="pooled79 images in train/val, train60 all 'train', val_without_084 all 'val' (split100.json @ annotations-v1.1)",
        guard_status={nm: [dict(guard=g, worsening=v, ci=[lo, hi]) for g, v, lo, hi in guard[rid]] for rid, nm in ARMS},
        guard_rule="blocks/pooled79/runs/<arm>/blocked_by (tolerance rule, margin 0.5, vs configuration 3; pooled rule 196a811)",
        plotted=plotted), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
