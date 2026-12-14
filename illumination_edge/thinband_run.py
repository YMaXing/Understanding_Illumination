#!/usr/bin/env python3
"""Report-only pair-level screen (owner; NOT registered, not part of any pooled rule): a thin-bright-band cue for
lightness-like material edges, on top of arm c. Train 60 for the screen; acharya_mrudula_039 (val) as a diagnostic; never
the test split. OpenCV + numpy on image data. log_chromaticity env:

    illumination_edge/run.sh thinband_run.py [--workers 4]

Band centres: ceiling contour dense k = 7 centres whose stored b(t) profile class is bright band (beta >= 0.5, polarity
+1: two opposite-polarity walls, band brighter than both sides) with half-maximum width W_b <= W (finite, not censored).
Along-band length: band centres linked with contour_vote (omega 40, g 2); a component with >= L centres qualifies.
Arm: c-relaxed centres that are qualifying band centres are un-relaxed (R_c = 0 within 5 px, exact; as c_fuse).
Control: the same number of c-relaxed centres per image drawn at random (10 draws, numpy default_rng(seed of the image)),
un-relaxed the same way; per pair the share of draws that un-relax it.
"""

import argparse
import hashlib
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
import tex_run as TX

PB, WE, SBR, CV = X.PB, X.WE, X.SBR, X.CV
OUTT = X.OUT / "thinband"
WS, LS = (4, 8, 12, 16), (20, 40, 80)
SETTINGS = [f"W{w}_L{l}" for w in WS for l in LS]
NDRAW = 10
DEV = TX.DEV
BRIGHT_BAND = 1


def one(job):
    stem, man, cman = job
    cv2.setNumThreads(1)
    Rc, rc = TX.c_relax(stem, cman)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    nsel = rc[rows, cols] >= 0.5
    nidx = np.nonzero(nsel)[0]
    r, c = rows[nidx], cols[nidx]
    band = (dense["cls"] == BRIGHT_BAND) & np.isfinite(dense["W"]) & ~dense["W_cens"]
    Z, info = {}, {}
    for W in WS:
        bi = np.nonzero(band & (dense["W"] <= W))[0]
        if len(bi):
            E = CV.link_edges(rows[bi], cols[bi], ang[bi], Rc.shape, 40.0, 2)
            lab = CV.components(len(bi), E)
            ln = np.bincount(lab)[lab]
        else:
            ln = np.zeros(0, np.int64)
        for L in LS:
            q = np.zeros(len(rows), bool)
            q[bi[ln >= L]] = True
            Z[f"W{W}_L{L}"] = q[nidx]
            info[f"W{W}_L{L}"] = dict(band_centres=int(len(bi)), qualifying=int((ln >= L).sum()), z=int(q[nidx].sum()))
    maps = {k: F.unrelax_exact(Rc, r, c, z) for k, z in Z.items()}
    seed = int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    ctrl = {}
    for k, z in Z.items():
        n = int(z.sum())
        draws = []
        for _ in range(NDRAW):
            zz = np.zeros(len(r), bool)
            if n:
                zz[rng.choice(len(r), n, replace=False)] = True
            draws.append(F.unrelax_exact(Rc, r, c, zz) if n else Rc)
        ctrl[k] = draws
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ones = np.ones(Rc.shape, bool)
    shape = lambda R_: 1.0 - WE.shape(R_)[0].astype(np.float64)
    relax = {k: shape(m) for k, m in maps.items()}
    crel = {k: [shape(m) for m in v] for k, v in ctrl.items()}
    out = []
    for p in json.loads(txt)["pairs"]:
        if p["type"] not in X.TYPES:
            continue
        b = MC.seg_hits(MT.qd(p), ones)
        d = float(rc[b[:, 0], b[:, 1]].max())
        out.append(dict(image=stem, id=p["id"], type=p["type"], d=d, A=p["A"], B=p["B"],
                        v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()},
                        ctl={k: float(np.mean([mm[b[:, 0], b[:, 1]].max() < 0.5 for mm in v])) if d >= 0.5 else 0.0
                             for k, v in crel.items()}))
    return stem, out, dict(nodes=int(len(r)), settings=info)


def boot_rate(img, num, den, stems):
    ix = {s: i for i, s in enumerate(stems)}
    pi = np.array([ix[s] for s in img])
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    cnt = np.stack([np.bincount(r_, minlength=len(stems)) for r_ in idx]).astype(float)[:, pi]
    v = num.sum() / max(den.sum(), 1e-300)
    bs = (cnt * num).sum(1) / np.maximum((cnt * den).sum(1), 1e-300)
    return dict(v=float(v), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def summarise(rows, train, key, base_mask=None):
    rr = [q for q in rows if q["image"] in train]
    img = np.array([q["image"] for q in rr])
    t = np.array([q["type"] for q in rr])
    rel = np.array([q["d"] >= 0.5 for q in rr])
    un = rel & np.array([q["v"][key] < 0.5 for q in rr])
    pc = np.array([q["ctl"][key] for q in rr])
    keep = np.ones(len(rr), bool) if base_mask is None else np.array([base_mask(q) for q in rr])
    m, i = t == "m", t == "i"
    u, p = un & keep, pc * keep
    res = dict(caught_m=int((u & m).sum()), lost_i=int((u & i).sum()), ctl_caught_m=float((p * m).sum()), ctl_lost_i=float((p * i).sum()))
    ones = np.ones(len(rr))
    res["caught_m_rate"] = boot_rate(img, (u & m).astype(float), m.astype(float), sorted(train))
    res["lost_i_rate"] = boot_rate(img, (u & i).astype(float), i.astype(float), sorted(train))
    # net = caught m rate - lost i rate: bootstrap jointly
    ix = {s: k for k, s in enumerate(sorted(train))}
    pi = np.array([ix[s] for s in img])
    idx = np.random.default_rng(0).integers(0, len(train), (2000, len(train)))
    cnt = np.stack([np.bincount(r_, minlength=len(train)) for r_ in idx]).astype(float)[:, pi]

    def nets(w, a_m, a_i):
        return (w * a_m).sum(-1) / np.maximum((w * m).sum(-1), 1e-300) - (w * a_i).sum(-1) / np.maximum((w * i).sum(-1), 1e-300)
    am, ai = (u & m).astype(float), (u & i).astype(float)
    cm, ci_ = p * m, p * i
    res["net"] = dict(v=float(nets(ones, am, ai)), ci=np.percentile(nets(cnt, am, ai), [2.5, 97.5]).tolist())
    res["ctl_net"] = dict(v=float(nets(ones, cm, ci_)), ci=np.percentile(nets(cnt, cm, ci_), [2.5, 97.5]).tolist())
    d_ = nets(cnt, am, ai) - nets(cnt, cm, ci_)
    res["net_minus_ctl"] = dict(v=float(nets(ones, am, ai) - nets(ones, cm, ci_)), ci=np.percentile(d_, [2.5, 97.5]).tolist())
    return res


def run(workers):
    man, cman = X.manifests(), TX.cmanifest()
    train = TX.stems_all()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(one, [(s, man, cman) for s in train + [DEV]]))
    rows = [q for _, R_, _ in res for q in R_]
    info = {s: i for s, _, i in res}
    r9 = {(q["image"], q["id"]): q for q in json.loads((X.OUT / "round9" / "rows.json").read_text())}
    trows = [q for q in rows if q["image"] in train]
    chk = max(abs(q["d"] - r9[(q["image"], q["id"])]["d"]) for q in trows)
    if chk > 1e-6:
        raise SystemExit(f"c pair values differ from round 9: {chk}")
    q02_unchanged = lambda q: not (r9[(q["image"], q["id"])]["d"] >= 0.5 and r9[(q["image"], q["id"])]["v"]["q02"] < 0.5)
    g3 = json.loads(X.STAGE6.read_text())["cfg3.batch20k"][DEV]
    fail = {q["id"] for q in g3 if q["kind"] == "m" and q["el0.30"] and q["fail0.30"]}
    drows = [q for q in rows if q["image"] == DEV]
    out = dict(check_c_vs_round9=chk, settings={})
    for k in SETTINGS:
        lost = [dict(image=q["image"], id=q["id"]) for q in trows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][k] < 0.5]
        out["settings"][k] = dict(
            all=summarise(rows, train, k), incr_q02=summarise(rows, train, k, q02_unchanged), lost_i=lost,
            dev=dict(failing=len(fail), failing_caught=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][k] < 0.5),
                     i_lost=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][k] < 0.5),
                     i_c_relaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5)),
            z_train=int(sum(info[s]["settings"][k]["z"] for s in train)))
    OUTT.mkdir(parents=True, exist_ok=True)
    (OUTT / "rows.json").write_text(json.dumps(rows))
    (OUTT / "info.json").write_text(json.dumps(info, indent=1))
    (OUTT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: (v["all"]["caught_m"], v["all"]["lost_i"], round(100 * v["all"]["net"]["v"], 2),
                          [round(100 * x, 2) for x in v["all"]["net"]["ci"]], round(v["all"]["ctl_caught_m"], 1), round(v["all"]["ctl_lost_i"], 1),
                          v["incr_q02"]["caught_m"], v["incr_q02"]["lost_i"], v["dev"]["failing_caught"], v["dev"]["i_lost"])
                      for k, v in out["settings"].items()}, indent=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    run(ap.parse_args().workers)


if __name__ == "__main__":
    main()
