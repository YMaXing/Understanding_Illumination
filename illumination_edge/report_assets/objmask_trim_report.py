"""SAM 3 outline follow-up, Step 3 report: highlight-trimmed anchor (owner 2026-12-15; registered in METRICS.md,
Diagnostics, "SAM 3 outline follow-up"; information only; val only; any numpy + scipy + cv2 + matplotlib env):

    env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python <abs path of this file>

Arms: k0 = the split-alone solve (OUT/objmask/solves/t0.5_s+0), k2, k5, k10, k20 (OUT/objmask/trim/solves/k<k>), with the
stored configuration 3 solve as reference. Per arm, instance (the four SAM 3 instances) and side (lit / shadow,
objmask_segments):
- log L profile, -40 ... +12 px (objmask_interior_grad.profile40);
- outline step = mean over bins +3..+5 minus mean over -5..-3;
- band ridge = max over bins -3..+3 minus the mean of bins -8..-6 and +6..+8;
- interior - exterior level = mean over -12..-8 minus mean over +8..+12;
- L share and R offset against the ring (mt_a4.py on the trim solves; the split and stored rows from earlier runs).
The 4-column figure per instance (rows = arms; input, R, L, w; objmask_figs' display rule; w is as stored in every arm).
Pair metric: annotated val pairs (review CSVs) whose A and B patch centres lie on opposite sides of one of the instance
masks, call per arm (pass / fail / not scored) from OUT/work/grades_objmask_trim.json (objmask_combo_grade.py trim).
Writes OUT/objmask/trim/report.md, report.json and figs/<stem>_<object>_sheet.png.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_common as MT  # noqa: E402
import objmask_figs as FG  # noqa: E402
import objmask_interior_grad as IG  # noqa: E402
import objmask_outline_report as OR  # noqa: E402
import objmask_profiles as PR  # noqa: E402

OM = MT.OUT / "objmask"
O = OM / "trim"
ARMS = ["stored", "k0", "k2", "k5", "k10", "k20"]


def arm_dir(stem, a):
    if a == "stored":
        return MT.stored_run("cfg3", stem)
    if a == "k0":
        return OM / "solves" / "t0.5_s+0" / stem
    return O / "solves" / a / stem


def m_of(P, lo, hi):
    v = [P[d] for d in range(lo, hi + 1) if d != 0 and P.get(d) is not None]
    return float(np.mean(v)) if v else None


def readouts(P):
    step = None if m_of(P, 3, 5) is None or m_of(P, -5, -3) is None else m_of(P, 3, 5) - m_of(P, -5, -3)
    core = [P[d] for d in range(-3, 4) if d != 0 and P.get(d) is not None]
    fl = [P[d] for d in list(range(-8, -5)) + list(range(6, 9)) if P.get(d) is not None]
    ridge = float(max(core) - np.mean(fl)) if core and fl else None
    lev = None if m_of(P, -12, -8) is None or m_of(P, 8, 12) is None else m_of(P, -12, -8) - m_of(P, 8, 12)
    return dict(outline_step=step, band_ridge=ridge, in_minus_out=lev)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (O / "figs").mkdir(parents=True, exist_ok=True)
    a4_new = OR.rows(O / "a4" / "part1.csv")
    a4_cell = OR.rows(OM / "a4" / "part1.csv")
    grades = json.loads((MT.OUT / "work" / "grades_objmask_trim.json").read_text())["grades"]
    res = dict(objects={}, pairs={})
    for stem, obj in PR.OBJS:
        MT.split_guard(stem)
        m, valid, C, k = PR.object_setup(stem, obj)
        e = dict(instance=k, arms={})
        sols = {}
        for a in ARMS:
            z = np.load(arm_dir(stem, a) / f"{stem}_optimum.npz")
            sols[a] = z
            mL = z["log_L"].astype(np.float64).mean(-1)
            P = IG.profile40(mL, valid, C)
            a4 = a4_new.get((stem, obj, "cfg3")) if a == "stored" else (a4_cell.get((stem, obj, "t0.5_s+0")) if a == "k0" else a4_new.get((stem, obj, a)))
            e["arms"][a] = dict(profile40=P, lit=readouts(P["lit"]), shadow=readouts(P["shadow"]), a4=a4)
        res["objects"][f"{stem}/{obj}"] = e
        # figure: rows = arms; input, R, L, w (w as stored in every arm)
        b = np.load(MT.bundle_dir("cfg3", stem) / f"{stem}.npz")
        D = float(np.percentile(np.concatenate([np.exp(sols[a]["log_R"].astype(np.float64))[valid].ravel() for a in ARMS]), 99.5))
        lit = FG.lit_level(sols["stored"]["log_L"].astype(np.float64), valid)
        lin = MT.load_linear(stem)
        inp = np.clip(lin / np.percentile(lin, 99.5), 0, 1) ** (1 / 2.2)
        regs = {"stored": b["group_ids"].astype(np.int64), "split": np.load(OM / "work" / "t0.5_s+0" / f"{stem}_regions.npz")["regions"].astype(np.int64)}
        ys, xs = np.nonzero(m)
        r0, r1 = max(0, ys.min() - FG.MARGIN), min(m.shape[0], ys.max() + FG.MARGIN + 1)
        c0, c1 = max(0, xs.min() - FG.MARGIN), min(m.shape[1], xs.max() + FG.MARGIN + 1)
        crop = (slice(r0, r1), slice(c0, c1))
        Wd = np.repeat(np.clip(b["w"].astype(np.float64), 0, 1)[..., None], 3, -1)
        asp = (r1 - r0) / max(r1 - r0, c1 - c0)
        fig, axes = plt.subplots(len(ARMS), 4, figsize=(4 * 3.2 * (c1 - c0) / max(r1 - r0, c1 - c0) + 1.5, len(ARMS) * 3.2 * asp + 1.8), squeeze=False)
        for i, a in enumerate(ARMS):
            shb = FG.shared_boundaries(regs["stored" if a == "stored" else "split"], m, valid)
            R = np.clip(np.exp(sols[a]["log_R"].astype(np.float64)) / D, 0, 1) ** (1 / 2.2)
            Ld = np.clip(np.exp(sols[a]["log_L"].astype(np.float64) - lit), 0, 1) ** (1 / 2.2)
            for j, (im, ttl) in enumerate(((inp, "input"), (R, "R"), (Ld, "L"), (Wd, "w"))):
                ax = axes[i, j]
                ax.imshow(FG.paint(im, C["ol"], C["shadow"], shb)[crop], interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if i == 0:
                    ax.set_title(ttl, fontsize=9)
                if j == 0:
                    ax.set_ylabel({"stored": "stored", "k0": "split alone (k 0)"}.get(a, f"split + trim top {a[1:]} %"), fontsize=8)
        fig.suptitle(f"{stem} {obj} (SAM 3 instance {k}); highlight-trimmed anchor inside the instance regions\n"
                     f"input / its own p99.5;  R / D, D = {D:.0f} (p99.5 of R pooled over the rows; one divisor per image)\n"
                     f"L / exp(lit), lit = {lit:.2f} (stored solve's lit level; one divisor per image);  clipped to [0, 1], gamma 1/2.2;  w grey 0-1 (as stored in every row)\n"
                     "overlays: outline lit-side green, shadow-side red; boundaries of regions still shared with the surroundings yellow", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.savefig(O / "figs" / f"{stem}_{obj}_sheet.png", dpi=150)
        plt.close(fig)
    # pair metric: pairs crossing an instance outline
    for stem in OR.STEMS:
        masks = {o: PR.object_setup(stem, o)[0] for s, o in PR.OBJS if s == stem}
        rows = []
        for p in MT.pairs(stem):
            ya, xa, yb, xb = int(float(p["A_y"])), int(float(p["A_x"])), int(float(p["B_y"])), int(float(p["B_x"]))
            for o, m in masks.items():
                if m[ya, xa] != m[yb, xb]:
                    calls = {}
                    for nm, g in grades[stem].items():
                        q = g["pairs"].get(p["pair_id"])
                        calls[nm] = "-" if q is None else ("not scored" if not q["eligible"] else ("pass" if q["passed"] else "fail"))
                    rows.append(dict(pair=p["pair_id"], type=p["type_code"], object=o, calls=calls))
        res["pairs"][stem] = rows
    (O / "report.json").write_text(json.dumps(res, indent=1, default=float))
    f2 = lambda x: "-" if x is None else f"{x:+.2f}"  # noqa: E731
    L = ["# Step 3: highlight-trimmed anchor inside the SAM 3 instance regions (on the split; 008 and 037; information only)", "",
         "Outline step = mean log L over +3..+5 minus -5..-3; band ridge = max over -3..+3 minus the mean of -8..-6 and +6..+8;"
         " interior - exterior = mean over -12..-8 minus +8..+12 (mean-channel log L, per side).", ""]
    for seg in ("lit", "shadow"):
        L += [f"## {seg}-side segments", "", "| instance | arm | outline step | band ridge | interior - exterior | L share; R offset (whole object) |", "|---|---|---|---|---|---|"]
        for kk, e in res["objects"].items():
            for a, x in e["arms"].items():
                r, a4 = x[seg], x["a4"]
                L.append(f"| {kk} | {a} | {f2(r['outline_step'])} | {f2(r['band_ridge'])} | {f2(r['in_minus_out'])} | "
                         + ("-" if a4 is None or a4["L_share"] is None else f"{a4['L_share']:.2f}; {a4['R_offset']:+.2f}") + " |")
        L.append("")
    L += ["## Pairs crossing the instance outlines (call per arm)", ""]
    for stem, rows in res["pairs"].items():
        if not rows:
            L.append(f"- {stem}: no annotated pair has its two patch centres on opposite sides of an instance outline")
            continue
        names = list(rows[0]["calls"])
        L += [f"| {stem} pair | type | instance | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        for r in rows:
            L.append(f"| {r['pair']} | {r['type']} | {r['object']} | " + " | ".join(r["calls"][n] for n in names) + " |")
        L.append("")
    L += ["## log L along the outline normal (every 4 px, -40 ... +12; lit / shadow)", ""]
    ds = [d for d in range(-40, 13, 4) if d != 0]
    L += ["| instance | arm | seg | " + " | ".join(map(str, ds)) + " |", "|---|---|---|" + "---|" * len(ds)]
    for kk, e in res["objects"].items():
        for a, x in e["arms"].items():
            for seg in ("lit", "shadow"):
                P = x["profile40"][seg]
                L.append(f"| {kk} | {a} | {seg} | " + " | ".join("-" if P.get(d) is None else f"{P[d]:.2f}" for d in ds) + " |")
    (O / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
