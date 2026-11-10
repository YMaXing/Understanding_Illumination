#!/usr/bin/env python3
"""Report for the Phase 5 ablations: synthetic v2, all stress sets and real v2 (split metrics, rule-3 curves,
far false alarms), with and without taiwei_cui_084.

    PAIRS_SNAPSHOT=v2 illumination_edge/run.sh ablation_report.py [--methods p4 ablA ablAstar ablB ablC ablD]

Real curves: Phase 4 sweeps lo = hi = E; ablations A / A* / B / C apply their contour stage to Phase 4 swept the same
way (det/<tag>_sweep/e<E>); D sweeps its contour strength e_c; step - material (ref_nogeom) sweeps the step-contrast
threshold upward from its default. Phase 4-style detections count illumination OR ambiguous on the curves (as in
rule 3 before); the default-point tables give illumination only and illumination OR ambiguous.
Output: outputs/ablations/report.md (+ report.json).
"""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np

import common as C
import operating_curves as OC
import pairs_score as PS
import phase45_diag as PD
import split_metrics as SM
import stress_lightness as SL
import stress_lightonly as LO
import stress_partial as SPa

OUT = C.OUT / "ablations"
SWEEP_E = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0]
NAMES = {"p4": "Phase 4", "ablA": "A: veto (tuned)", "ablAstar": "A*: veto (Phase 5 params)", "ablB": "B: A + carry",
         "ablC": "C: B + ambiguous", "ablD": "D: full Phase 5 (re-tuned)", "ref_nogeom": "step - material", "p5": "Phase 5 (first tuning)"}


def families(methods):
    P = PD.p4_params()
    fb = {}
    for m in methods:
        if m == "p4":
            fb[m] = [("p4:E", x, dict(P, lo=x, hi=x)) for x in PD.E_GRID]
        elif m == "ref_nogeom":
            fb[m] = [("refnogeom:r", x, None) for x in PD.R_GRID]
        else:
            fb[m] = [(f"{m}:e", x, dict(dir=f"{m}_sweep/e{x:g}", cand=True)) for x in SWEEP_E]
    return fb


def bench(m):
    out = C.OUT / "scores_v2" / m
    r = subprocess.run([str(C.ROOT / "run.sh"), "bench_score.py", "--bench", str(C.OUT / "benchmark_v2"), "--det",
                        str(C.OUT / "det_v2" / m), "--out", str(out)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return json.loads((out / "summary.json").read_text())["sets"]


def stress_rates(m):
    """Pooled rates on the four stress sets: illumination / illumination-or-ambiguous."""
    out = {}
    R = LO.score_rows(m, C.OUT / "det_stress_lightness" / m)
    n = sum(r["n"] for r in R)
    out["lightonly_illum"] = sum(r["illum"] for r in R) / n
    out["lightonly_cand"] = (sum(r["illum"] for r in R) + sum(r["ambiguous"] for r in R)) / n
    ill = cand = nn = 0
    for r in SL.manifest(SL.STRESS):
        gt = np.load(SL.STRESS / "gt" / f"{r['id']}.npz")
        B = gt["boundary"]
        d = SL.load(C.OUT / "det_stress_neutral_shadow" / m / f"{r['id']}.npz")
        hi = C.dist_to(d["illum"])[B] <= 2
        ha = C.dist_to(d["illum"] | d["ambiguous"])[B] <= 2
        ill, cand, nn = ill + hi.sum(), cand + ha.sum(), nn + B.sum()
    out["neutral_shadow_illum"], out["neutral_shadow_cand"] = ill / nn, cand / nn
    import stress_coincident as SCo
    acc = {}
    for r in SL.manifest(SCo.ROOT):
        gt = np.load(SCo.ROOT / "gt" / f"{r['id']}.npz")
        B, k, w = gt["boundary"], gt["kind"][gt["boundary"]], gt["w"][gt["boundary"]]
        d = SL.load(C.OUT / "det_stress_coincident" / m / f"{r['id']}.npz")
        t = np.maximum(2.0, w / 2)
        hi, ha = C.dist_to(d["illum"])[B] <= t, C.dist_to(d["illum"] | d["ambiguous"])[B] <= t
        for kk, nm in ((1, "coinc"), (2, "albedo"), (3, "shadow")):
            a = acc.setdefault(nm, [0, 0, 0])
            a[0] += hi[k == kk].sum(); a[1] += ha[k == kk].sum(); a[2] += (k == kk).sum()
    for nm, (a, b, n_) in acc.items():
        out[f"coincset_{nm}_illum"], out[f"coincset_{nm}_cand"] = a / n_, b / n_
    R = SPa.score_rows(m, C.OUT / "det_stress_partial" / m)
    for kind in ("coincident", "shadow", "albedo_in_shadow", "albedo"):
        S = [r for r in R if r["kind"] == kind]
        n_ = sum(r["n"] for r in S)
        out[f"partial_{kind}_illum"] = sum(r["illum"] for r in S) / n_
        out[f"partial_{kind}_cand"] = sum(r["cand"] for r in S) / n_
    return {k: round(float(v), 4) for k, v in out.items()}


def real_default(m, workers):
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        rows = [r for res in ex.map(SM.eval_default, [(p.stem, m) for p in C.list_images()]) for r in res]
    out = {}
    stems = {p.stem for p in C.list_images()}
    for sc, keep in (("all", stems), ("w/o 084", stems - {"taiwei_cui_084"})):
        for k in ("ib", "m_boundary", "m_off", "patch"):
            v, ci = SM.pooled_ci([r for r in rows if r["set"] == k and r["stem"] in keep])
            out[f"{sc}|{k}"] = (round(float(v), 4), ci)
    # illum OR ambiguous i+b recall
    pairs = PS.read_pairs(PS.snapshot()[1]["csv"])
    hits = n = 0
    for p in C.list_images():
        z = np.load(C.OUT / "det" / m / f"{p.stem}.npz")
        d = z["illum"].astype(bool) | (z["ambiguous"].astype(bool) if "ambiguous" in z.files else False)
        Q = [q for q in pairs if q["image"] == p.stem and q["type"] in ("i", "b")]
        hits += sum(PS.near_segment(q, d) for q in Q)
        n += len(Q)
    out["all|ib_cand"] = round(hits / n, 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["p4", "ablA", "ablAstar", "ablB", "ablC", "ablD"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    # one OpenCV thread in the parent before any pool forks: forking while OpenCV's thread pool is active can
    # deadlock the children (this hung the first run of this report)
    cv2.setNumThreads(1)
    methods = args.methods
    L = ["# Phase 5 ablations", "", f"Real-pair snapshot: {PS.snapshot()[0]} (sky rule applied). Variants tuned on synthetic "
         "data only (outputs/ablations/tune_*.json).", ""]
    # synthetic v2 + stress
    L += ["## Synthetic: benchmark v2 and stress sets", "",
          "| method | v2 recall illum | v2 recall illum+amb | v2 d0 | v2 sv | v2 FA/1k | v2 FA far (>20 px)/1k | "
          "lightness-only illum (amb) | neutral-shadow illum+amb | coincident set: coinc illum+amb / albedo illum | "
          "partial: coinc illum / shadow / albedo-in-shadow |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    syn = {}
    for m in methods:
        b, s = bench(m), stress_rates(m)
        syn[m] = dict(bench={k: b[k]["all"] for k in b}, stress=s)
        a = b["base"]["all"]
        L.append(f"| {NAMES.get(m, m)} | {a['recall']:.3f} | {a['recall'] + a['ambiguous']:.3f} | {b['d0']['all']['recall']:.3f} | "
                 f"{b['sv']['all']['recall']:.3f} | {a['fa_per_1k_center']:.0f} | {a['fa_far_per_1k_center']:.1f} | "
                 f"{s['lightonly_illum']:.3f} ({s['lightonly_cand'] - s['lightonly_illum']:.3f}) | {s['neutral_shadow_cand']:.3f} | "
                 f"{s['coincset_coinc_cand']:.3f} / {s['coincset_albedo_illum']:.3f} | "
                 f"{s['partial_coincident_illum']:.3f} / {s['partial_shadow_illum']:.3f} / {s['partial_albedo_in_shadow_illum']:.3f} |")
    # real default points
    L += ["", "## Real v2: default points (image CIs)", "",
          "| method | images | i+b recall illum | i+b recall illum+amb | (a) boundary confusion | (b) off-boundary FA | (c) patch FA |",
          "|---|---|---|---|---|---|---|"]
    real = {}
    for m in methods + ["ref_nogeom"]:
        rd = real_default(m, args.workers)
        real[m] = rd
        for sc in ("all", "w/o 084"):
            L.append(f"| {NAMES.get(m, m)} | {sc} | {rd[sc + '|ib'][0]:.3f} {rd[sc + '|ib'][1]} | " +
                     (f"{rd['all|ib_cand']:.3f}" if sc == "all" else "") + " | " +
                     " | ".join(f"{rd[sc + '|' + k][0]:.4f} {rd[sc + '|' + k][1]}" if k == "patch" else
                                f"{rd[sc + '|' + k][0]:.3f} {rd[sc + '|' + k][1]}" for k in ("m_boundary", "m_off", "patch")) + " |")
    # rule 3 curves
    fb = families(methods + ["ref_nogeom"])
    fams = [f for v in fb.values() for f in v]
    stems = [p.stem for p in C.list_images()]
    with ProcessPoolExecutor(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        mrows = [r for res in ex.map(partial(OC.eval_real, fams=fams), stems) for r in res]
        srows = [r for res in ex.map(partial(SM.eval_image, fams=fams), stems) for r in res]
    rule3 = {}
    cmp_ = [(m, "p4") for m in methods if m != "p4"] + [(m, "ref_nogeom") for m in methods]
    for scope, keep in (("all", set(stems)), ("w/o 084", set(stems) - {"taiwei_cui_084"})):
        rows_m = [r for r in mrows if r["stem"] in keep]
        res, diffs = PD.rule3_table(rows_m, fb, compare=cmp_)
        rule3[f"m|{scope}"] = dict(res=res, diffs=diffs)
        L += ["", f"## Rule 3, real m-confusion axis (recall at 0.1 / 0.2 / 0.3), {scope}", ""]
        L += PD.rule3_md({NAMES.get(k, k): v for k, v in res.items()}, {}, "curves")[2:]
        L += ["", "| paired difference | @ 0.1 | @ 0.2 | @ 0.3 |", "|---|---|---|---|"]
        for (a, b) in cmp_:
            cells = []
            for lv in PD.LEVELS:
                v = diffs[f"{a} - {b} @ {lv}"]
                cells.append("not reached" if v["diff"] is None else f"{v['diff']:+.3f} {v['ci']} ({v['reach']:.2f})")
            L.append(f"| {NAMES.get(a, a)} - {NAMES.get(b, b)} | " + " | ".join(cells) + " |")
        for conf_key, title in (("m_boundary", "(a) boundary confusion"), ("patch", "(c) patch FA")):
            lv = SM.LEVELS[conf_key]
            L += ["", f"## Rule 3, {title} axis (recall at {' / '.join(str(x) for x in lv)}), {scope}", "",
                  "| method | curve range | " + " | ".join(f"@ {x}" for x in lv) + " | difference vs Phase 4 | difference vs step - material |",
                  "|---|---|" + "---|" * len(lv) + "---|---|"]
            boots, rngs = {}, {}
            for name, fm in fb.items():
                boots[name], rngs[name] = SM.read_curve(srows, fm[0][0], conf_key, lv, keep)
            for name in fb:
                rd, rng_ = boots[name], rngs[name]          # (fixed 2026-11-09: rng_ was the last family's range)
                cells = ["not reached" if rd[x]["recall"] is None else f"{rd[x]['recall']:.3f} ({rd[x]['reach']:.2f})" for x in lv]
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
                L.append(f"| {NAMES.get(name, name)} | {rng_} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(dict(synthetic=syn, real=real), indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
