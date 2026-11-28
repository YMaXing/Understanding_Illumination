#!/usr/bin/env python3
"""Phase 6 Part C: paired weight-level A/B of the geometry arms (METRICS.md "Phase 6 Part C"; informative only — no
arm is eliminated at weight level).

    edge_pipeline/run.sh tools/phase6_ab.py [--workers 8]

Arms: the schema-0.4 bundles of working_default_regions_v1 and illum_only_regions_v1 (and working_default_nolap_regions_v1
if its bundles exist). Every pair of arms, A − B (A = the arm with more geometric relaxation). Per set (the 42, the 38):
each arm's combined rates and the paired Δrecall, Δconfusion_long, D(0.25), D(0.5) (pass/fail, continuous; weighted,
unweighted; paired image bootstrap), the contour diagnostic alongside, the break-even λ, and the confusion change split
into chromatic / lightness-like m (contributions summing to the total, and within-class rates).
Writes outputs/phase6/ab.json and ab.md. Aggregates only.
"""

import argparse
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_pipeline import harness as HA  # noqa: E402
from edge_pipeline import sources as SRC  # noqa: E402

OUT = SRC.OUT / "phase6"
LABELS = SRC.OUT / "phase4b" / "labels.json"
ARMS_ALL = ["working_default_regions_v1", "working_default_nolap_regions_v1", "illum_only_regions_v1"]   # most -> least geometry
CLS = ("lightness", "chromatic", "nan")


def arms_present():
    return [a for a in ARMS_ALL if (SRC.OUT / "bundles" / a).is_dir() and len(list((SRC.OUT / "bundles" / a).glob("*.json"))) == 80]


def decorate(cells, cls):
    out = {}
    for t, c in cells.items():
        c = dict(c, mcls=cls.get(t, ""))
        for k in CLS:
            on = c["type"] == "m" and c["mcls"] == k
            c[f"wrel_long_{k}"] = c["wrel_long"] if on else False
            c[f"relax_long_{k}"] = c["relax_long"] if on else 0.0
        out[t] = c
        if c["type"] == "m":
            out[f"{t}#cls"] = dict(c, type=f"m:{c['mcls'] or 'nan'}")
    return out


def _one(job):
    import cv2
    cv2.setNumThreads(1)
    from edge_pipeline import bundle as BU
    from edge_pipeline import labels as LB
    setname, stem, pairs, arms = job
    ang = LB.angle_classes(setname, stem, pairs)
    cls = {p["t"]: ang[p["t"]][1] for p in pairs if p["type"] == "m"}
    res = dict(set=setname, stem=stem, arms={})
    a1 = None
    for a in arms:
        b = BU.read(SRC.OUT / "bundles" / a, stem)
        if a1 is None:
            a1 = HA.illum_node_set(b)
        Z = b.w < 0.5
        res["arms"][a] = dict(merged=decorate(HA.combined_cells(b.w, pairs), cls),
                              contour=decorate(HA.combined_cells(b.w, pairs, long_rule=HA.contour_long_on(Z, a1)), cls),
                              bundle_hash=b.content_hash())
    return res


def forms():
    f = dict(HA.FORMS)
    for k in CLS:
        f[f"conf_long_pf_part_{k}"] = (("m",), f"wrel_long_{k}")
        f[f"conf_long_cont_part_{k}"] = (("m",), f"relax_long_{k}")
        f[f"conf_long_pf_within_{k}"] = ((f"m:{k}",), "wrel_long")
        f[f"conf_long_cont_within_{k}"] = ((f"m:{k}",), "relax_long")
    return f


def breakeven(PA, PB, idx):
    dr = HA._ratio(PA["recall_pf"]["w"]) - HA._ratio(PB["recall_pf"]["w"])
    dc = HA._ratio(PA["conf_long_pf"]["w"]) - HA._ratio(PB["conf_long_pf"]["w"])
    br = HA._ratio(PA["recall_pf"]["w"], idx) - HA._ratio(PB["recall_pf"]["w"], idx)
    bc = HA._ratio(PA["conf_long_pf"]["w"], idx) - HA._ratio(PB["conf_long_pf"]["w"], idx)
    ok = bc != 0
    lam = dr / dc if dc != 0 else float("nan")
    if dr > 0 and dc > 0:
        reading = f"A better for λ < {lam:.3f} (both Δ positive)"
    elif dr < 0 and dc < 0:
        reading = f"A better for λ > {lam:.3f} (both Δ negative)"
    elif dr >= 0 and dc <= 0:
        reading = "A dominates (D ≥ 0 for every λ ≥ 0)"
    else:
        reading = "A dominated (D ≤ 0 for every λ ≥ 0)"
    return dict(lambda_star=lam, ci95=np.percentile(br[ok] / bc[ok], [2.5, 97.5]).tolist() if ok.any() else [float("nan")] * 2,
                d_recall_pf_w=dr, d_conf_long_pf_w=dc, reading=reading, n_boot_used=int(ok.sum()))


def summarize(res, arms):
    idx = HA.boot_index(len(res))
    F = forms()
    out = dict(images=len(res), arms={}, comparisons={})
    P = {}
    for a in arms:
        for rule in ("merged", "contour"):
            P[(a, rule)] = HA.per_image([r["arms"][a][rule] for r in res], F)
        out["arms"][a] = {rule: HA.rate_table(P[(a, rule)], idx) for rule in ("merged", "contour")}
    for A, B in combinations(arms, 2):
        nm = f"{A} − {B}"
        out["comparisons"][nm] = {rule: dict(delta=HA.delta_table(P[(A, rule)], P[(B, rule)], idx), breakeven=breakeven(P[(A, rule)], P[(B, rule)], idx))
                                  for rule in ("merged", "contour")}
    return out


def fmt(d, sign=True):
    v, c = d["value"], d["ci95"]
    s = "{:+.4f}" if sign else "{:.4f}"
    return "n/a" if v != v else f"{s.format(v)} [{s.format(c[0])}, {s.format(c[1])}]"


def render(S, sha):
    L = ["# Phase 6 Part C: paired weight-level A/B of the geometry arms", "",
         "**Informative only.** No arm is eliminated at weight level; every built arm goes to the training-side sweep. "
         f"Combined metric, v1.1 i / b / m. Source `outputs/phase6/ab.json` (SHA-256 `{sha}`). Weighted [95% paired image-bootstrap CI]; "
         "unweighted after the slash.", "", f"Arms: {', '.join(S['arms'])}. {S['nolap_note']}", ""]
    for nm in ("the 42", "the 38"):
        X = S[nm]
        L += [f"## {nm} ({X['images']} images)", "", "### Arm rates (merged band; contour diagnostic in brackets)", "",
              "| arm | recall p/f | confusion_long p/f | recall cont. | confusion_long cont. |", "|---|---|---|---|---|"]
        for a, t in X["arms"].items():
            m, c = t["merged"], t["contour"]
            L.append(f"| {a} | {fmt(m['recall_pf']['w'], False)} | {fmt(m['conf_long_pf']['w'], False)} ({c['conf_long_pf']['w']['value']:.4f}) | "
                     f"{fmt(m['recall_cont']['w'], False)} | {fmt(m['conf_long_cont']['w'], False)} ({c['conf_long_cont']['w']['value']:.4f}) |")
        for cmp_, C in X["comparisons"].items():
            for rule, lab in (("merged", "combined (merged band)"), ("contour", "contour diagnostic")):
                D, be = C[rule]["delta"], C[rule]["breakeven"]
                L += ["", f"### {cmp_}: {lab}", "", "| form | weighted | unweighted |", "|---|---|---|"]
                for k, lb in (("recall_pf", "Δrecall p/f"), ("conf_long_pf", "Δconfusion_long p/f"), ("D_pf_0.25", "D(0.25) p/f"),
                              ("D_pf_0.5", "D(0.5) p/f"), ("recall_cont", "Δrecall cont."), ("conf_long_cont", "Δconfusion_long cont."),
                              ("D_cont_0.25", "D(0.25) cont."), ("D_cont_0.5", "D(0.5) cont.")):
                    L.append(f"| {lb} | {fmt(D[k]['w'])} | {fmt(D[k]['u'])} |")
                for kind in ("pf", "cont"):
                    for k in ("lightness", "chromatic"):
                        L.append(f"| Δconfusion_long {kind}: {k} m part (of all m) | {fmt(D[f'conf_long_{kind}_part_{k}']['w'])} | "
                                 f"{fmt(D[f'conf_long_{kind}_part_{k}']['u'])} |")
                    for k in ("lightness", "chromatic"):
                        L.append(f"| Δconfusion_long {kind}: within {k} m | {fmt(D[f'conf_long_{kind}_within_{k}']['w'])} | "
                                 f"{fmt(D[f'conf_long_{kind}_within_{k}']['u'])} |")
                L.append(f"| break-even λ* (p/f, weighted) | {be['lambda_star']:.3f} [{be['ci95'][0]:.3f}, {be['ci95'][1]:.3f}] | {be['reading']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT), help="output folder (Phase 6: outputs/phase6; Phase 7 three-arm run: outputs/phase7)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    arms = arms_present()
    if "working_default_regions_v1" not in arms or "illum_only_regions_v1" not in arms:
        raise SystemExit(f"arms missing: {arms}")
    L = json.loads(LABELS.read_text())
    T = {(r["set"], r["stem"]): r["v11"] for r in L["images"]}
    jobs = [(s, st, T[(s, st)], arms) for s, st in SRC.jobs_42() + SRC.jobs_38()]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_one, jobs))
    S = {"arms": arms, "the 42": summarize([r for r in res if r["set"] != SRC.FRESH_SET], arms),
         "the 38": summarize([r for r in res if r["set"] == SRC.FRESH_SET], arms),
         "nolap_note": "working_default_nolap_regions_v1 not built (Part B recipe check failed)." if "working_default_nolap_regions_v1" not in arms else ""}
    out.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(dict(summary=S, bundle_hashes={r["stem"]: {k: v["bundle_hash"] for k, v in r["arms"].items()} for r in res}),
                     indent=1, default=float)
    (out / "ab.json").write_text(txt)
    (out / "ab.md").write_text(render(S, hashlib.sha256(txt.encode()).hexdigest()).replace("`outputs/phase6/ab.json`", f"`{out.relative_to(SRC.ROOT)}/ab.json`"))
    print("wrote ab.json / ab.md;", hashlib.sha256(txt.encode()).hexdigest())


if __name__ == "__main__":
    main()
