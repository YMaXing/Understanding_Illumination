#!/usr/bin/env python3
"""Contour on d, round 7: SAM 2.1 segment boundaries (c_sam) (owner; quick screen; METRICS.md "Contour on d, round 7").
Train only for readouts; acharya_mrudula_039 (val) as development; never the test split. Cached label maps only.

    illumination_edge/run.sh sam_run.py [--workers 4]

Contours = components of c-relaxed k = 7 centres linked as round 2; boundary share = share of a contour's centres within
2 px of a SAM 2.1 base-plus segment boundary; c_sam_s<s>: un-relax contours with share >= s (5 px exact attribution).
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

import argparse
import json
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import contour_on_d as X
import floor_run as F
import m_confusion as MC
import material_trace as MT
import pipeline_weight_contour_d as PWC
import tex_run as TX

PB, WE, SBR, CV = X.PB, X.WE, X.SBR, X.CV
OUT7 = X.OUT / "round7"
PREP = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs"
SAM = {"bplus": PREP / "phase8j" / "sam_bplus" / "masks", "small": PREP / "phase8i" / "sam" / "masks"}
SS = (0.5, 0.8)
SETTINGS = [f"s{str(s).replace('.', '')}" for s in SS]          # s05, s08
DEV = TX.DEV


def boundary(lab):
    b = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    d = lab[1:, :] != lab[:-1, :]
    b[1:, :] |= d
    b[:-1, :] |= d
    return b


def one(job):
    stem, at7, man, cman = job
    cv2.setNumThreads(1)
    Rc, rc = TX.c_relax(stem, cman)
    labs, shas = {}, {}
    for k, d in SAM.items():
        f = d / f"{stem}.npz"
        shas[k] = X.sha(f)
        labs[k] = np.load(f)["label"]
        if labs[k].shape != Rc.shape:
            raise SystemExit(f"{stem}: SAM {k} shape {labs[k].shape} != {Rc.shape}")
    near = PWC._min_d2(boundary(labs["bplus"]), 2.0) <= 4 + 1e-9
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    r, c, t = rows[sel], cols[sel], ang[sel]
    E = np.concatenate([CV.link_edges(r, c, t, Rc.shape, 40.0, 0), CV.link_edges(r, c, t, Rc.shape, 20.0, 11)])
    comp = CV.components(len(r), E)
    K = int(comp.max()) + 1 if len(comp) else 0
    share = np.bincount(comp, weights=near[r, c].astype(float), minlength=K) / np.maximum(np.bincount(comp, minlength=K), 1)
    node_share = share[comp] if len(comp) else np.zeros(0)
    maps = {f"s{str(s).replace('.', '')}": F.unrelax_exact(Rc, r, c, node_share >= s) for s in SS}
    relax = {k: 1.0 - WE.shape(v)[0].astype(np.float64) for k, v in maps.items()}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rc.shape, bool)
    out = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in X.TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        x = at7[(stem, p["id"])]
        nn = np.hypot(r - x[0], c - x[1]) <= 3.0 + 1e-9
        diff = {}
        for k, L in labs.items():
            la = X.patch_label(L, int(round(p["A"]["x"])), int(round(p["A"]["y"])), int(p["A"]["r"]))
            lb = X.patch_label(L, int(round(p["B"]["x"])), int(round(p["B"]["y"])), int(p["B"]["r"]))
            diff[k] = la != lb
        out.append(dict(image=stem, id=p["id"], type=p["type"], d=float(rc[b[:, 0], b[:, 1]].max()),
                        v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()}, diff=diff,
                        score=float(node_share[nn].max()) if nn.any() else 0.0))
    info = dict(sam_sha256=shas, nodes=int(sel.sum()), contours=K, boundary_px=int(boundary(labs["bplus"]).sum()),
                z={f"s{str(s).replace('.', '')}": int((node_share >= s).sum()) for s in SS},
                n_segments=int(len(np.unique(labs["bplus"]))))
    return stem, out, info


def auc_of(rows, stems, key):
    rr = [q for q in rows if q["image"] in stems and q["type"] in ("i", "m") and q["d"] >= 0.5]
    img = np.array([q["image"] for q in rr])
    pos = np.array([q["type"] == "m" for q in rr])
    x = np.array([float(key(q)) for q in rr])
    Wb = X.boot(sorted(set(img)), img)
    return dict(n_i=int((~pos).sum()), n_m=int(pos.sum()), v=float(X.CSN.weighted_auc(x, pos, np.ones((1, len(rr))))[0]),
                ci=X.ci(X.CSN.weighted_auc(x, pos, Wb)))


def run(workers):
    man, cman = X.manifests(), TX.cmanifest()
    train = TX.stems_all()
    at7 = X.at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, {k: v for k, v in at7.items() if k[0] == s}, man, cman) for s in train + [DEV]]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    trows = [q for q in rows if q["image"] in train]
    meta = json.loads((X.PRESCREEN / "pair_meta.json").read_text())
    pv = np.load(X.PRESCREEN / "pair_values.npz")["c_disc_conf__none"]
    ref = {(m["image"], m["id"]): float(v) for m, v in zip(meta, pv)}
    chk = max(abs(q["d"] - ref[(q["image"], q["id"])]) for q in trows)
    if chk > 1e-6:
        raise SystemExit(f"c pair values differ from the pre-screen: {chk}")
    out = dict(check_c_vs_prescreen=chk, diag={}, arms={})
    for k in SAM:
        dg = {}
        for t_ in ("i", "m"):
            al = [q["diff"][k] for q in trows if q["type"] == t_]
            rl = [q["diff"][k] for q in trows if q["type"] == t_ and q["d"] >= 0.5]
            dg[t_] = dict(all=float(np.mean(al)), n_all=len(al), relaxed=float(np.mean(rl)), n_relaxed=len(rl))
        dg["auc_relaxed"] = auc_of(trows, train, lambda q, k=k: q["diff"][k])
        out["diag"][k] = dg
    out["score_auc"] = auc_of(trows, train, lambda q: q["score"])
    sc = X.scopes_of(train)
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    drows = [q for q in rows if q["image"] == DEV]
    for key in SETTINGS:
        va = [q["v"][key] for q in trows]
        k_ = sum(1 for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5)
        blk = {s_: X.compare(trows, st_, va) for s_, st_ in sc.items()}
        if k_ > 0:
            P = X.choose_p(np.array([q["d"] for q in trows if q["type"] == "i" and q["d"] >= 0.5]), k_)
            vc = [1.0 - (1.0 - q["d"]) ** P["p"] for q in trows]
            blk["control"] = dict(p=P, all60=X.compare(trows, train, vc), paired=X.paired(trows, train, va, vc))
        else:
            blk["control"] = None
        b = X.bar(blk["train"])
        b["auc"] = out["score_auc"]["v"]
        b["passed_all"] = bool(b["passed"] and b["auc"] > 0.6)
        blk["bar"] = b
        blk["dev"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                          failing_unrelaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_unrelaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_c_relaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5))
        out["arms"][key] = blk
    best = max(SETTINGS, key=lambda k: out["arms"][k]["train"]["net"]["v"])
    bb = out["arms"][best]["bar"]
    out["bar"] = dict(best=best, net=bb["net"], ci=bb["ci"], auc=bb["auc"], passed=bb["passed_all"],
                      passing=[k for k in SETTINGS if out["arms"][k]["bar"]["passed_all"]] if bb["passed_all"] else [])
    OUT7.mkdir(parents=True, exist_ok=True)
    (OUT7 / "rows.json").write_text(json.dumps(rows))
    (OUT7 / "info.json").write_text(json.dumps(info, indent=1))
    (OUT7 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables(out)
    (OUT7 / "tables.md").write_text(md)
    print(md)


def tables(out):
    L = ["# Round 7: SAM 2.1 segment boundaries (c_sam), train; 039 count", "",
         f"c vs pre-screen max |diff| {out['check_c_vs_prescreen']:.1e}.", "",
         "## 1. Diagnostic: pairs whose two patches fall in different SAM segments", "",
         "| model | i: all / c-relaxed | m: all / c-relaxed | AUC of 'different' (m vs i) among c-relaxed [CI] |", "|---|---|---|---|"]
    for k, d in out["diag"].items():
        a = d["auc_relaxed"]
        L.append(f"| {k} | {100 * d['i']['all']:.1f}% / {100 * d['i']['relaxed']:.1f}% | {100 * d['m']['all']:.1f}% / {100 * d['m']['relaxed']:.1f}% | "
                 f"{a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] (i {a['n_i']}, m {a['n_m']}) |")
    a = out["score_auc"]
    L += ["", f"Pair score (largest contour boundary share within 3 px) AUC among c-relaxed: {a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}].",
          "", "## 2. Arms against c (all 60 train) with level controls", ""] + X.HDR2
    for k, b in out["arms"].items():
        L.append(X.row2(f"c_sam_{k}", b["train"]))
        if b["control"]:
            L.append(X.row2(f"  control w_c^{b['control']['p']['p']:.4f}", b["control"]["all60"]))
    L += ["", "| setting | arm − control caught m (count), points [CI] | 039 failing m un-relaxed / c-relaxed / failing | 039 i un-relaxed / c-relaxed |",
          "|---|---|---|---|"]
    for k, b in out["arms"].items():
        pc = b["control"]["paired"] if b["control"] else None
        dv = b["dev"]
        L.append(f"| {k} | " + (f"{pc['caught_m_count']:+d}, {X.fmt(pc['caught_m'], 2)}" if pc else "–") +
                 f" | {dv['failing_unrelaxed']} / {dv['failing_c_relaxed']} / {dv['failing']} | {dv['i_unrelaxed']} / {dv['i_c_relaxed']} |")
    L += ["", "| setting | the42 | the38 | α low | α mid | α high |", "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        L.append(f"| {k} | " + " | ".join(X.fmt(b[s]["net"], 2) for s in ("the42", "the38", "alpha_low", "alpha_mid", "alpha_high")) + " |")
    b = out["bar"]
    L += ["", f"**Bar:** best = {b['best']}: net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}], pair-score AUC "
          f"{b['auc']:.3f} → {'PASSES' if b['passed'] else 'FAILS'}. Code for: {b['passing'] or 'none'}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    run(ap.parse_args().workers)


if __name__ == "__main__":
    main()
