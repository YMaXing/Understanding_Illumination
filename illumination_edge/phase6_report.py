#!/usr/bin/env python3
"""Phase 6 tables (draft report) on the development set: the three frozen candidates + the Phase 3 baselines.

    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh phase6_report.py [--workers 8]

Methods (dev detection folders; candidates.py verify checks they are bit-identical to the frozen CLI):
  step_raw      Phase 3: raw step edges                            det*/step_raw
  ref_w0.5      Phase 3 reference: step - (geom w < 0.5 | material)  det*/ref_w0.5
  ref_nogeom    candidate step_minus_material                      det/diag_mat (det_stress_*/ref_nogeom built here)
  p4            candidate phase4                                   det*/p4
  ablC          candidate variant_c                                det*/ablC
Synthetic: benchmark v2 (bench_score.py) and the four stress sets. Real: snapshot v2 (sky rule), default points
(i+b recall, split confusions (a) / (b) / (c)), rule-3 curves on the m, (a) and (c) axes with image-bootstrap CIs,
all images and without taiwei_cui_084, paired differences vs phase4 and vs step_minus_material. No operating point is
chosen on real pairs. Curves: the dev families (step-contrast r for step / reference methods, lo = hi = E for
phase4, the contour stage on Phase 4 at E for variant_c), counting illumination OR ambiguous.
Outputs: outputs/phase6/tables.md, tables.json, curves_m.png (pooled curves, defaults marked).
"""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np

import ablation_report as AR
import baseline_ref as BR
import common as C
import operating_curves as OC
import pairs_score as PS
import phase45_diag as PD
import split_metrics as SM

OUT = C.OUT / "phase6"
METHODS = ["step_raw", "ref_w0.5", "ref_nogeom", "p4", "ablC"]
NAMES = {"step_raw": "step_raw (Phase 3)", "ref_w0.5": "ref_w0.5 (Phase 3 reference)",
         "ref_nogeom": "step_minus_material", "p4": "phase4", "ablC": "variant_c"}
V2_DIR = {"ref_nogeom": "diag_mat"}
STRESS = {"stress_lightness": "stress_lightness", "stress_neutral_shadow": "stress_neutral_shadow",
          "stress_coincident": "stress_coincident", "stress_partial": "stress_partial"}   # det folder suffix: step sub
COLORS = {"step_raw": (160, 160, 160), "ref_w0.5": (90, 90, 90), "ref_nogeom": (40, 120, 220), "p4": (220, 110, 30),
          "ablC": (60, 170, 60)}


def build_stress_nogeom():
    """det_stress_*/ref_nogeom = step minus material within 2 px, from the stored step and material outputs."""
    for root, sub in STRESS.items():
        d = C.OUT / f"det_{root}" / "ref_nogeom"
        d.mkdir(parents=True, exist_ok=True)
        ref = C.OUT / f"det_{root}" / "ref_w0.5"
        for f in sorted(ref.glob("*.npz")):
            if (d / f.name).exists():
                continue
            name = f.stem
            step, _ = BR.load_step(name, None, sub=sub)
            mat = np.load(BR.BASE / "material" / f"{name}.npz")["edges"].astype(bool)
            np.savez_compressed(d / f.name, illum=step & ~(C.dist_to(mat) <= 2), material=mat)


def bench(m):
    out = C.OUT / "scores_v2" / V2_DIR.get(m, m)
    r = subprocess.run([str(C.ROOT / "run.sh"), "bench_score.py", "--bench", str(C.OUT / "benchmark_v2"), "--det",
                        str(C.OUT / "det_v2" / V2_DIR.get(m, m)), "--out", str(out)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads((out / "summary.json").read_text())["sets"]


def families():
    P = PD.p4_params()
    return {"step_raw": [("step:r", x, None) for x in PD.R_GRID], "ref_w0.5": [("ref:r", x, None) for x in PD.R_GRID],
            "ref_nogeom": [("refnogeom:r", x, None) for x in PD.R_GRID],
            "p4": [("p4:E", x, dict(P, lo=x, hi=x)) for x in PD.E_GRID],
            "ablC": [("ablC:e", x, dict(dir=f"ablC_sweep/e{x:g}", cand=True)) for x in AR.SWEEP_E]}


def plot_curves(mrows, fb, scopes, path):
    """Pooled recall vs m-confusion per method (upper envelope as read by rule 3), one panel per scope."""
    Wp, Hp, pad = 520, 420, 60
    img = np.full((Hp + 70, Wp * len(scopes), 3), 255, np.uint8)
    for k, (scope, keep) in enumerate(scopes.items()):
        ox = k * Wp
        X = lambda c: int(ox + pad + c / 0.7 * (Wp - pad - 20))
        Y = lambda r: int(20 + (1 - r) * (Hp - 20 - pad))
        cv2.rectangle(img, (X(0), Y(1)), (X(0.7), Y(0)), (0, 0, 0), 1)
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            cv2.line(img, (X(t), Y(0)), (X(t), Y(1)), (225, 225, 225) if t not in (0.1, 0.2, 0.3) else (255, 200, 170), 1)
            cv2.putText(img, f"{t:.1f}", (X(t) - 10, Y(0) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        for t in (0.2, 0.4, 0.6, 0.8, 1.0):
            cv2.line(img, (X(0), Y(t)), (X(0.7), Y(t)), (225, 225, 225), 1)
            cv2.putText(img, f"{t:.1f}", (X(0) - 30, Y(t) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"real v2, {scope}: i+b recall vs m-confusion", (X(0), 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
        for m, fm in fb.items():
            fam = fm[0][0]
            pts = []
            for _, x, _ in fm:
                R = [r for r in mrows if r["fam"] == fam and r["x"] == x and r["stem"] in keep]
                ib = [r for r in R if r["set"] == "real_ib"]
                mm = [r for r in R if r["set"] == "real_m"]
                pts.append((sum(r["hit"] for r in mm) / sum(r["n"] for r in mm), sum(r["hit"] for r in ib) / sum(r["n"] for r in ib), x))
            pts.sort()
            col = COLORS[m][::-1]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, (X(a[0]), Y(a[1])), (X(b[0]), Y(b[1])), col, 2, cv2.LINE_AA)
            dflt = {"step:r": 1.4, "ref:r": 1.4, "refnogeom:r": 1.4, "p4:E": 4.0, "ablC:e": 4.0}[fam]
            for c, r, x in pts:
                cv2.circle(img, (X(c), Y(r)), 6 if x == dflt else 2, col, -1 if x == dflt else 1, cv2.LINE_AA)
    for i, m in enumerate(fb):
        cv2.line(img, (20 + i * 200, Hp + 45), (45 + i * 200, Hp + 45), COLORS[m][::-1], 3)
        cv2.putText(img, NAMES[m].split(" (")[0], (50 + i * 200, Hp + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "filled dot = default point; rule-3 levels 0.1 / 0.2 / 0.3 in blue", (20, Hp + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cv2.setNumThreads(1)                        # before any pool forks (see ablation_report.py)
    if PS.snapshot()[0] != "v2":
        raise SystemExit("run with PAIRS_SNAPSHOT=v2")
    OUT.mkdir(parents=True, exist_ok=True)
    build_stress_nogeom()
    L = ["# Phase 6 tables: development set (benchmark v2, stress sets, real snapshot v2)", "",
         f"Real-pair snapshot: {PS.snapshot()[0]}, sky rule applied. Generated by phase6_report.py.", ""]
    data = dict(synthetic={}, real={}, rule3={})
    # ---- synthetic
    L += ["## Synthetic benchmark v2 (base set; image CIs)", "",
          "| method | recall illum [CI] | recall illum+amb | recall_new | coverage | recall t+1 | chance recall | d0 recall | sv recall | FA / 1k | far FA (>20 px) / 1k |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        b = bench(m)
        a = b["base"]["all"]
        data["synthetic"][m] = {k: b[k]["all"] for k in b}
        L.append(f"| {NAMES[m]} | {a['recall']:.3f} {a['recall_ci']} | {a['recall'] + a['ambiguous']:.3f} | "
                 f"{a['recall_new']:.3f} | {a['coverage']:.3f} | {a['recall_t1']:.3f} | {a['recall_chance']:.3f} | "
                 f"{b['d0']['all']['recall']:.3f} | {b['sv']['all']['recall']:.3f} | {a['fa_per_1k_center']:.0f} | "
                 f"{a['fa_far_per_1k_center']:.1f} |")
    L += ["", "## Stress sets (pooled boundary pixels, t = 2 px or w/2)", "",
          "| method | lightness-only (single material): illum / amb (expected: not illum) | neutral-shadow: illum+amb (expected: illum or amb) | "
          "coincident set: coinc illum+amb / albedo illum / shadow illum | partial: coinc illum / shadow / albedo-in-shadow / albedo |",
          "|---|---|---|---|---|"]
    for m in METHODS:
        s = AR.stress_rates(m)
        data["synthetic"][m]["stress"] = s
        L.append(f"| {NAMES[m]} | {s['lightonly_illum']:.3f} / {s['lightonly_cand'] - s['lightonly_illum']:.3f} | "
                 f"{s['neutral_shadow_cand']:.3f} | {s['coincset_coinc_cand']:.3f} / {s['coincset_albedo_illum']:.3f} / "
                 f"{s['coincset_shadow_illum']:.3f} | {s['partial_coincident_illum']:.3f} / {s['partial_shadow_illum']:.3f} / "
                 f"{s['partial_albedo_in_shadow_illum']:.3f} / {s['partial_albedo_illum']:.3f} |")
    # ---- real default points
    L += ["", "## Real v2: default points (image-bootstrap CIs)", "",
          "| method | images | i+b recall illum | i+b recall illum+amb | (a) boundary confusion | (b) off-boundary FA | (c) patch FA |",
          "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        rd = AR.real_default(m, args.workers)
        data["real"][m] = rd
        for sc in ("all", "w/o 084"):
            L.append(f"| {NAMES[m]} | {sc} | {rd[sc + '|ib'][0]:.3f} {rd[sc + '|ib'][1]} | " +
                     (f"{rd['all|ib_cand']:.3f}" if sc == "all" else "") + " | " +
                     " | ".join(f"{rd[sc + '|' + k][0]:.4f} {rd[sc + '|' + k][1]}" if k == "patch" else
                                f"{rd[sc + '|' + k][0]:.3f} {rd[sc + '|' + k][1]}" for k in ("m_boundary", "m_off", "patch")) + " |")
    # ---- rule 3
    fb = families()
    fams = [f for v in fb.values() for f in v]
    stems = [p.stem for p in C.list_images()]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        mrows = [r for res in ex.map(partial(OC.eval_real, fams=fams), stems) for r in res]
        srows = [r for res in ex.map(partial(SM.eval_image, fams=fams), stems) for r in res]
    scopes = {"all": set(stems), "w/o 084": set(stems) - {"taiwei_cui_084"}}
    plot_curves(mrows, fb, scopes, OUT / "curves_m.png")
    cmp_ = [(m, "p4") for m in METHODS if m != "p4"] + [(m, "ref_nogeom") for m in METHODS if m not in ("p4", "ref_nogeom")]
    for scope, keep in scopes.items():
        res, diffs = PD.rule3_table([r for r in mrows if r["stem"] in keep], fb, compare=cmp_)
        data["rule3"][f"m|{scope}"] = dict(res=res, diffs={k: {kk: vv for kk, vv in v.items() if kk != "boot"} for k, v in diffs.items()})
        L += ["", f"## Rule 3, m-confusion axis (recall at 0.1 / 0.2 / 0.3), {scope}", ""]
        L += PD.rule3_md({NAMES[k]: v for k, v in res.items()}, {}, "curves")[2:]
        L += ["", "| paired difference | @ 0.1 | @ 0.2 | @ 0.3 |", "|---|---|---|---|"]
        for (a, b) in cmp_:
            cells = []
            for lv in PD.LEVELS:
                v = diffs[f"{a} - {b} @ {lv}"]
                cells.append("not reached" if v["diff"] is None else f"{v['diff']:+.3f} {v['ci']} ({v['reach']:.2f})")
            L.append(f"| {NAMES[a]} - {NAMES[b]} | " + " | ".join(cells) + " |")
        for conf_key, title in (("m_boundary", "(a) boundary confusion"), ("patch", "(c) patch FA")):
            lv = SM.LEVELS[conf_key]
            L += ["", f"## Rule 3, {title} axis (recall at {' / '.join(str(x) for x in lv)}), {scope}", "",
                  "| method | curve range | " + " | ".join(f"@ {x}" for x in lv) + " | vs phase4 | vs step_minus_material |",
                  "|---|---|" + "---|" * len(lv) + "---|---|"]
            boots, rngs = {}, {}
            for name, fm in fb.items():
                boots[name], rngs[name] = SM.read_curve(srows, fm[0][0], conf_key, lv, keep)
            data["rule3"][f"{conf_key}|{scope}"] = {n: {str(x): {k: v for k, v in boots[n][x].items() if k != "boot"} for x in lv} for n in fb}
            for name in fb:
                rd = boots[name]
                cells = ["not reached" if rd[x]["recall"] is None else f"{rd[x]['recall']:.3f} {rd[x]['ci']} ({rd[x]['reach']:.2f})" for x in lv]
                dcells = []
                for other in ("p4", "ref_nogeom"):
                    if other == name:
                        dcells.append("-")
                        continue
                    parts = []
                    for x in lv:
                        d = rd[x]["boot"] - boots[other][x]["boot"]
                        ok = np.isfinite(d)
                        fa, fo = rd[x]["recall"], boots[other][x]["recall"]
                        parts.append("n/r" if fa is None or fo is None else f"{fa - fo:+.3f} {PS.ci(d[ok])}")
                    dcells.append("; ".join(parts))
                L.append(f"| {NAMES[name]} | {rngs[name]} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
    (OUT / "tables.json").write_text(json.dumps(data, indent=1, default=float))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
