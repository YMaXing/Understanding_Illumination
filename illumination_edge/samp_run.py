#!/usr/bin/env python3
"""Contour on d, round 8: SAM 2.1 at each edge point's own two sides (c_samp) (owner; in-sample, follows round 7's
diagnostic; METRICS.md "Contour on d, round 8"). Train only for readouts; acharya_mrudula_039 (val) as development;
never the test split. Cached label maps; no GPU, no solve.

    illumination_edge/run.sh samp_run.py [--workers 4]

At each c-relaxed k = 7 centre p: P x P side patches centred at round(p +- (o + P/2) e); majority label + purity per side;
un-relax p (5 px exact attribution) where the majorities differ with both purities >= pi (base-plus, or both models).
"""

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
import sam_run as SR
import tex_run as TX

PB, WE, SBR, SB = X.PB, X.WE, X.SBR, X.SB
OUT8 = X.OUT / "round8"
OS_, PS_, PIS, SRCS = (3, 5), (3, 5), (0.7, 0.9), ("bp", "both")
SETTINGS = [f"o{o}_p{p}_u{int(round(pi * 10))}_{s}" for o in OS_ for p in PS_ for pi in PIS for s in SRCS]
DEV = TX.DEV
RERANK = PB.SHARED / "eval" / "stage1_rerank60" / "rows.json"


def side_mode(lab, rows, cols, ang, o, P, s):
    """Majority label (ties to the smaller) and purity of the P x P patch centred at round(p + s (o + P/2) e)."""
    H, W = lab.shape
    cr = np.rint(rows + s * (o + P / 2) * np.sin(ang)).astype(np.int64)
    cc = np.rint(cols + s * (o + P / 2) * np.cos(ang)).astype(np.int64)
    h = P // 2
    dy, dx = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1), indexing="ij")
    R_ = cr[:, None] + dy.ravel()[None]
    C_ = cc[:, None] + dx.ravel()[None]
    ok = (R_ >= 0) & (R_ < H) & (C_ >= 0) & (C_ < W)
    L = np.where(ok, lab[np.clip(R_, 0, H - 1), np.clip(C_, 0, W - 1)], -1).astype(np.int64)
    cnt = np.where(ok, (L[:, :, None] == L[:, None, :]).sum(2), -1)
    key = cnt * 10 ** 7 - np.where(ok, L, 0)
    j = np.argmax(key, 1)
    maj = L[np.arange(len(L)), j]
    nvalid = ok.sum(1)
    pur = np.where(nvalid > 0, cnt[np.arange(len(L)), j] / np.maximum(nvalid, 1), 0.0)
    return maj, pur


def tests(labs, rows, cols, ang):
    """{setting: bool array} at points."""
    rows, cols, ang = np.asarray(rows, np.float64), np.asarray(cols, np.float64), np.asarray(ang, np.float64)
    res = {}
    for o in OS_:
        for P in PS_:
            side = {k: (side_mode(L, rows, cols, ang, o, P, +1), side_mode(L, rows, cols, ang, o, P, -1)) for k, L in labs.items()}
            for pi in PIS:
                one = {k: (a[0] != b[0]) & (a[1] >= pi - 1e-12) & (b[1] >= pi - 1e-12) for k, (a, b) in side.items()}
                res[f"o{o}_p{P}_u{int(round(pi * 10))}_bp"] = one["bplus"]
                res[f"o{o}_p{P}_u{int(round(pi * 10))}_both"] = one["bplus"] & one["small"]
    return res


def one(job):
    stem, at7, man, cman = job
    cv2.setNumThreads(1)
    Rc, rc = TX.c_relax(stem, cman)
    labs = {}
    for k, d in SR.SAM.items():
        labs[k] = np.load(d / f"{stem}.npz")["label"]
        if labs[k].shape != Rc.shape:
            raise SystemExit(f"{stem}: SAM {k} shape mismatch")
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    r, c, t = rows[sel], cols[sel], ang[sel]
    Tn = tests(labs, r, c, t)
    relax = {k: 1.0 - WE.shape(F.unrelax_exact(Rc, r, c, Tn[k]))[0].astype(np.float64) for k in SETTINGS}
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in X.TYPES]
    P7 = np.array([at7[(stem, p["id"])] for p in pairs], np.int64).reshape(-1, 2)
    e7 = SB.read_cache(SBR.CACHE, stem, 7)[0]["e_angle"]
    Tp = tests(labs, P7[:, 0], P7[:, 1], e7[P7[:, 0], P7[:, 1]].astype(np.float64))
    ones = np.ones(Rc.shape, bool)
    out = []
    for j, p in enumerate(pairs):
        b = MC.seg_hits(MT.qd(p), ones)
        out.append(dict(image=stem, id=p["id"], type=p["type"], d=float(rc[b[:, 0], b[:, 1]].max()),
                        v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()},
                        t={k: bool(Tp[k][j]) for k in SETTINGS}))
    return stem, out, dict(nodes=int(sel.sum()), z={k: int(Tn[k].sum()) for k in SETTINGS})


def guard(trows, train, key):
    """Anticipated Δ shadow failure rate (tau* 0.30) and Δ shadow mean E (tau 0.10 eligibility), arm - c, full-leak worst case."""
    G = json.loads(RERANK.read_text())["c_disc_conf.g_none.r_frozen"]
    lost = {(q["image"], q["id"]) for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5}
    per = np.zeros((len(train), 6))       # el30, fail30_c, fail30_arm, el10, sumE_c, sumE_arm
    for i, s in enumerate(train):
        for g in G[s]:
            if g["kind"] != "i":
                continue
            L_ = (s, g["id"]) in lost
            E_ = g["E"]
            Ea = max(E_, g["nI"]) if L_ and np.isfinite(g["nI"]) else E_
            if g["el0.30"]:
                per[i, 0] += 1
                per[i, 1] += g["fail0.30"]
                per[i, 2] += (Ea > 0.30) if L_ else g["fail0.30"]
            if g["el0.10"] and np.isfinite(E_):
                per[i, 3] += 1
                per[i, 4] += E_
                per[i, 5] += Ea
    idx = np.random.default_rng(0).integers(0, len(train), (2000, len(train)))

    def f(w):
        s_ = (per[None] * w[..., None]).sum(1) if w.ndim == 2 else (per * w[:, None]).sum(0)
        return 100 * (s_[..., 2] - s_[..., 1]) / s_[..., 0], 100 * (s_[..., 5] - s_[..., 4]) / s_[..., 3]
    cnt = np.stack([np.bincount(r, minlength=len(train)) for r in idx]).astype(float)
    a, b = f(np.ones(len(train)))
    A, B = f(cnt)
    return dict(lost_i=len(lost), d_ER_i=dict(v=float(a), ci=[float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]),
                d_meanE=dict(v=float(b), ci=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))]))


def auc_bin(trows, train, key):
    return SR.auc_of(trows, train, lambda q: q["t"][key])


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
    sc = X.scopes_of(train)
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    drows = [q for q in rows if q["image"] == DEV]
    out = dict(check_c_vs_prescreen=chk, arms={})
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
        blk["auc_rel"] = auc_bin(trows, train, key)
        blk["guard"] = guard(trows, train, key)
        b = X.bar(blk["train"])
        b["auc"] = blk["auc_rel"]["v"]
        b["passed_all"] = bool(b["passed"] and b["auc"] > 0.6)
        blk["bar"] = b
        blk["dev"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                          failing_unrelaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_unrelaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_c_relaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5))
        out["arms"][key] = blk
    order = sorted(SETTINGS, key=lambda k: -out["arms"][k]["train"]["net"]["v"])
    best = order[0]
    bb = out["arms"][best]["bar"]
    passing = [k for k in order if out["arms"][k]["bar"]["passed_all"]][:2] if bb["passed_all"] else []
    out["bar"] = dict(best=best, net=bb["net"], ci=bb["ci"], auc=bb["auc"], passed=bb["passed_all"], code_for=passing)
    OUT8.mkdir(parents=True, exist_ok=True)
    (OUT8 / "rows.json").write_text(json.dumps(rows))
    (OUT8 / "info.json").write_text(json.dumps(info, indent=1))
    (OUT8 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables(out)
    (OUT8 / "tables.md").write_text(md)
    print(md)


def tables(out):
    L = ["# Round 8: SAM 2.1 at each edge point's two sides (c_samp), train; 039 count (in-sample)", "",
         f"c vs pre-screen max |diff| {out['check_c_vs_prescreen']:.1e}.", "",
         "| setting | caught m | lost i | net, points [CI] | AUC rel. (binary at at7) [CI] | ΔAUC arm | arm − control caught m | Δ ER_i τ* (pts) [CI] | Δ shadow mean E (pts) [CI] | 039 failing m | bar |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(out["arms"], key=lambda k: -out["arms"][k]["train"]["net"]["v"]):
        b = out["arms"][k]
        t, a, g, pc = b["train"], b["auc_rel"], b["guard"], b["control"]["paired"] if b["control"] else None
        L.append(f"| {k} | {t['counts']['caught_m']} | {t['counts']['lost_i']} | {X.fmt(t['net'], 2)} | {a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] | "
                 f"{t['d_auc']['v']:+.4f} | " + (f"{pc['caught_m_count']:+d} ({X.fmt(pc['caught_m'], 2)})" if pc else "–") +
                 f" | {g['d_ER_i']['v']:+.2f} [{g['d_ER_i']['ci'][0]:+.2f}, {g['d_ER_i']['ci'][1]:+.2f}] | {g['d_meanE']['v']:+.2f} [{g['d_meanE']['ci'][0]:+.2f}, {g['d_meanE']['ci'][1]:+.2f}] | "
                 f"{b['dev']['failing_unrelaxed']} / {b['dev']['failing']} | {'pass' if b['bar']['passed_all'] else 'fail'} |")
    L += ["", "## Full readouts (all 60) with level controls", ""] + X.HDR2
    for k, b in out["arms"].items():
        L.append(X.row2(f"c_samp_{k}", b["train"]))
        if b["control"]:
            L.append(X.row2(f"  control w_c^{b['control']['p']['p']:.4f}", b["control"]["all60"]))
    L += ["", "| setting | the42 | the38 | α low | α mid | α high |", "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        L.append(f"| {k} | " + " | ".join(X.fmt(b[s]["net"], 2) for s in ("the42", "the38", "alpha_low", "alpha_mid", "alpha_high")) + " |")
    b = out["bar"]
    L += ["", f"**Bar:** best = {b['best']}: net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}], AUC {b['auc']:.3f} → "
          f"{'PASSES' if b['passed'] else 'FAILS'}. Code for: {b['code_for'] or 'none'}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    run(ap.parse_args().workers)


if __name__ == "__main__":
    main()
