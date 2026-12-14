#!/usr/bin/env python3
"""Contour on d, round 6: texture continuity across an edge (c_tex) (owner; METRICS.md "Contour on d, round 6"). Train
only for design and readouts; acharya_mrudula_039 (val) as development; never the test split. log_chromaticity env:

    illumination_edge/run.sh tex_run.py nodes [--workers 4]   # label-free: D at c-relaxed k = 7 centres, 6 descriptors
    illumination_edge/run.sh tex_run.py run   [--workers 4]   # thresholds (pooled train), maps, pair readouts, bar

Descriptor: on l = mean log I, Sobel/8 gradients; per side window (W x W at p + s u e + v tau, u from o + 0.5) the
window-mean gradient is removed; h = 8-bin magnitude-weighted unsigned orientation histogram; E = mean |g|^2.
D = chi2(h+, h-) + |ln(E+ / E-)|; abstain where both E < 2 * 0.375 sigma^2 (Immerkaer sigma on l).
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

PB, WE, SBR, SB = X.PB, X.WE, X.SBR, X.SB
OUT6 = X.OUT / "round6"
WS, OS, PCTS = (7, 11, 15), (3, 5), (80, 90, 95)
DESC = [f"w{w}_o{o}" for w in WS for o in OS]
SETTINGS = [f"{d}_p{p}" for d in DESC for p in PCTS]
NB = 8
DEV = "acharya_mrudula_039"
CHUNK = 4000


def image_arrays(stem):
    ell = SB.log_image(SB.load_rgb(SBR.img_path(stem))).astype(np.float64).mean(-1).astype(np.float32)
    gx = cv2.Sobel(ell, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(ell, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    Mk = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    lap = cv2.filter2D(ell, cv2.CV_32F, Mk, borderType=cv2.BORDER_REFLECT_101)[1:-1, 1:-1]
    H, W = ell.shape
    sigma = float(np.sqrt(np.pi / 2) * np.abs(lap.astype(np.float64)).sum() / (6 * (W - 2) * (H - 2)))
    return gx, gy, sigma


def side_desc(gx, gy, rows, cols, ang, W, o, s):
    """(N, NB) histograms and (N,) energies of the side-s window at each point."""
    N = len(rows)
    u = o + 0.5 + np.arange(W, dtype=np.float64)
    v = np.arange(W, dtype=np.float64) - (W - 1) / 2
    ex, ey = np.cos(ang), np.sin(ang)
    H = np.zeros((N, NB))
    E = np.zeros(N)
    ch = min(CHUNK, 32000 // W)                        # cv2.remap needs dst rows < SHRT_MAX
    for a in range(0, N, ch):
        sl = slice(a, a + ch)
        n = len(rows[sl])
        uu, vv = np.meshgrid(u, v, indexing="ij")
        X_ = cols[sl, None, None] + s * uu[None] * ex[sl, None, None] - vv[None] * ey[sl, None, None]
        Y_ = rows[sl, None, None] + s * uu[None] * ey[sl, None, None] + vv[None] * ex[sl, None, None]
        mx = X_.reshape(n * W, W).astype(np.float32)
        my = Y_.reshape(n * W, W).astype(np.float32)
        sx = cv2.remap(gx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(n, W * W).astype(np.float64)
        sy = cv2.remap(gy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(n, W * W).astype(np.float64)
        sx -= sx.mean(1, keepdims=True)
        sy -= sy.mean(1, keepdims=True)
        mag = np.hypot(sx, sy)
        th = np.mod(np.arctan2(sy, sx), np.pi)
        b = np.minimum((th / np.pi * NB).astype(np.int64), NB - 1)
        h = np.zeros((n, NB))
        np.add.at(h, (np.repeat(np.arange(n), W * W), b.ravel()), mag.ravel())
        tot = h.sum(1, keepdims=True)
        H[sl] = np.where(tot > 0, h / np.maximum(tot, 1e-300), 0.0)
        E[sl] = (mag ** 2).mean(1)
    return H, E


def dissim(gx, gy, sigma, rows, cols, ang):
    """{desc: (D, abstain)} at points."""
    rows, cols, ang = np.asarray(rows, np.float64), np.asarray(cols, np.float64), np.asarray(ang, np.float64)
    floor = 2 * 0.375 * sigma * sigma
    out = {}
    for W in WS:
        for o in OS:
            Hp, Ep = side_desc(gx, gy, rows, cols, ang, W, o, +1)
            Hm, Em = side_desc(gx, gy, rows, cols, ang, W, o, -1)
            ssum = Hp + Hm
            with np.errstate(invalid="ignore", divide="ignore"):
                chi = 0.5 * np.where(ssum > 0, (Hp - Hm) ** 2 / np.where(ssum > 0, ssum, 1), 0.0).sum(1)
                lr = np.abs(np.log(np.maximum(Ep, 1e-30) / np.maximum(Em, 1e-30)))
            ab = (Ep < floor) & (Em < floor)
            out[f"w{W}_o{o}"] = (np.where(ab, 0.0, chi + lr), ab)
    return out


def c_relax(stem, cman):
    f = PB.OUTW / "c_disc_conf" / f"{stem}.npz"
    if cman[stem] != X.sha(f):
        raise SystemExit(f"{f}: not the registered R file")
    Rc = np.load(f)["R"]
    return Rc, 1.0 - WE.shape(Rc)[0].astype(np.float64)


def cmanifest():
    ccfg = json.loads((PB.CFG_DIR / "weights" / "c_disc_conf.json").read_text())
    mp = X.C.CODEBASE / ccfg["reference"]["manifest"]
    if X.sha(mp) != ccfg["reference"]["manifest_sha256"]:
        raise SystemExit("c manifest not pinned")
    return {s: e["file_sha256"] for s, e in json.loads(mp.read_text())["images"].items()}


def nodes_one(job):
    stem, man, cman = job
    cv2.setNumThreads(1)
    Rc, rc = c_relax(stem, cman)
    dense, _ = F._dense(stem, man)
    rows, cols, ang = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64), dense["ang"].astype(np.float64)
    sel = rc[rows, cols] >= 0.5
    gx, gy, sigma = image_arrays(stem)
    Dd = dissim(gx, gy, sigma, rows[sel], cols[sel], ang[sel])
    OUT6.mkdir(parents=True, exist_ok=True)
    (OUT6 / "nodes").mkdir(exist_ok=True)
    np.savez_compressed(OUT6 / "nodes" / f"{stem}.npz", r=rows[sel], c=cols[sel],
                        **{f"D_{k}": v[0].astype(np.float32) for k, v in Dd.items()}, **{f"A_{k}": v[1] for k, v in Dd.items()})
    return stem, dict(sigma=sigma, nodes=int(sel.sum()), abstain={k: float(v[1].mean()) for k, v in Dd.items()})


def stems_all():
    st = PB.split_table()
    train = sorted(s for s, r in st.items() if r["split"] == "train")
    if len(train) != 60 or st[DEV]["split"] != "val":
        raise SystemExit("split check failed")
    return train


def nodes(workers):
    man, cman = X.manifests(), cmanifest()
    train = stems_all()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(nodes_one, [(s, man, cman) for s in train + [DEV]]))
    info = {s: i for s, i in res}
    thr = {}
    for k in DESC:
        allD = np.concatenate([np.load(OUT6 / "nodes" / f"{s}.npz")[f"D_{k}"][~np.load(OUT6 / "nodes" / f"{s}.npz")[f"A_{k}"]]
                               for s in train]).astype(np.float64)
        thr[k] = {str(p): float(np.percentile(allD, p)) for p in PCTS}
    (OUT6 / "nodes_info.json").write_text(json.dumps(dict(info=info, thresholds=thr), indent=1))
    files = sorted((OUT6 / "nodes").glob("*.npz"))
    (OUT6 / "nodes_sha256.txt").write_text("".join(f"{X.sha(f)}  ./nodes/{f.name}\n" for f in files))
    print(json.dumps(thr, indent=1))


def run_one(job):
    stem, at7, cman, thr = job
    cv2.setNumThreads(1)
    Rc, rc = c_relax(stem, cman)
    Z = np.load(OUT6 / "nodes" / f"{stem}.npz")
    r, c = Z["r"], Z["c"]
    maps = {}
    for k in DESC:
        Dn, An = Z[f"D_{k}"].astype(np.float64), Z[f"A_{k}"]
        for p in PCTS:
            maps[f"{k}_p{p}"] = F.unrelax_exact(Rc, r, c, (Dn > thr[k][str(p)]) & ~An)
    relax = {k: 1.0 - WE.shape(v)[0].astype(np.float64) for k, v in maps.items()}
    gx, gy, sigma = image_arrays(stem)
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    pairs = [p for p in json.loads(txt)["pairs"] if p["type"] in X.TYPES]
    P7 = np.array([at7[(stem, p["id"])] for p in pairs], np.int64).reshape(-1, 2)
    e7 = SB.read_cache(SBR.CACHE, stem, 7)[0]["e_angle"]
    Dp = dissim(gx, gy, sigma, P7[:, 0], P7[:, 1], e7[P7[:, 0], P7[:, 1]].astype(np.float64))
    ones = np.ones(Rc.shape, bool)
    rows = []
    for j, p in enumerate(pairs):
        b = MC.seg_hits(MT.qd(p), ones)
        rows.append(dict(image=stem, id=p["id"], type=p["type"], d=float(rc[b[:, 0], b[:, 1]].max()),
                         v={k: float(m[b[:, 0], b[:, 1]].max()) for k, m in relax.items()},
                         D={k: float(Dp[k][0][j]) for k in DESC}, A={k: bool(Dp[k][1][j]) for k in DESC}))
    z = {k: int(((Z[f"D_{k.rsplit('_p', 1)[0]}"].astype(np.float64) > thr[k.rsplit('_p', 1)[0]][k.rsplit('_p', 1)[1]])
                 & ~Z[f"A_{k.rsplit('_p', 1)[0]}"]).sum()) for k in SETTINGS}
    return stem, rows, dict(z=z, nodes=int(len(r)))


def dauc(rows, stems, k, measurable_only=False):
    rr = [q for q in rows if q["image"] in stems and q["type"] in ("i", "m") and q["d"] >= 0.5 and not (measurable_only and q["A"][k])]
    img = np.array([q["image"] for q in rr])
    pos = np.array([q["type"] == "m" for q in rr])
    x = np.array([q["D"][k] for q in rr])
    Wb = X.boot(sorted(set(img)), img)
    return dict(n_i=int((~pos).sum()), n_m=int(pos.sum()), v=float(X.CSN.weighted_auc(x, pos, np.ones((1, len(rr))))[0]),
                ci=X.ci(X.CSN.weighted_auc(x, pos, Wb)))


def run(workers):
    cman = cmanifest()
    train = stems_all()
    thr = json.loads((OUT6 / "nodes_info.json").read_text())["thresholds"]
    at7 = X.at7_map()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(run_one, [(s, {k: v for k, v in at7.items() if k[0] == s}, cman, thr) for s in train + [DEV]]))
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
    out = dict(check_c_vs_prescreen=chk, thresholds=thr, desc={}, arms={})
    for k in DESC:
        ab = {t_: float(np.mean([q["A"][k] for q in trows if q["type"] == t_ and q["d"] >= 0.5])) for t_ in ("i", "m")}
        out["desc"][k] = dict(auc=dauc(trows, train, k), auc_measurable=dauc(trows, train, k, True), abstained_relaxed=ab)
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
        b["auc"] = out["desc"][key.rsplit("_p", 1)[0]]["auc"]["v"]
        b["passed_all"] = bool(b["passed"] and b["auc"] > 0.6)
        blk["bar"] = b
        blk["dev"] = dict(failing=len(fail), failing_c_relaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5),
                          failing_unrelaxed=sum(1 for q in drows if q["id"] in fail and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          m_unrelaxed=sum(1 for q in drows if q["type"] == "m" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_unrelaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5 and q["v"][key] < 0.5),
                          i_c_relaxed=sum(1 for q in drows if q["type"] == "i" and q["d"] >= 0.5))
        out["arms"][key] = blk
    best = max(SETTINGS, key=lambda k: out["arms"][k]["train"]["net"]["v"])
    bb = out["arms"][best]["bar"]
    out["bar"] = dict(best=best, net=bb["net"], ci=bb["ci"], auc=bb["auc"], passed=bb["passed_all"],
                      passing=[k for k in SETTINGS if out["arms"][k]["bar"]["passed_all"]] if bb["passed_all"] else [])
    OUT6.mkdir(parents=True, exist_ok=True)
    (OUT6 / "rows.json").write_text(json.dumps(rows))
    (OUT6 / "run_info.json").write_text(json.dumps(info, indent=1))
    (OUT6 / "results.json").write_text(json.dumps(out, indent=1, default=float))
    md = tables(out, train)
    (OUT6 / "tables.md").write_text(md)
    print(md)


def tables(out, train):
    L = ["# Round 6: texture continuity (c_tex), train; development count on 039", "",
         f"c vs pre-screen max |diff| {out['check_c_vs_prescreen']:.1e}.", "",
         "## Descriptors: AUC of D (m vs i) among c-relaxed pairs; thresholds (pooled train nodes)", "",
         "| descriptor | AUC (abstained = 0) [CI] | AUC measurable only | abstained i / m | t80 / t90 / t95 |", "|---|---|---|---|---|"]
    for k, d in out["desc"].items():
        a, am = d["auc"], d["auc_measurable"]
        t = out["thresholds"][k]
        L.append(f"| {k} | {a['v']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] (i {a['n_i']}, m {a['n_m']}) | {am['v']:.3f} | "
                 f"{100 * d['abstained_relaxed']['i']:.1f}% / {100 * d['abstained_relaxed']['m']:.1f}% | {t['80']:.3f} / {t['90']:.3f} / {t['95']:.3f} |")
    L += ["", "## Arms against c (all 60 train) with level controls", ""] + X.HDR2
    for k, b in out["arms"].items():
        L.append(X.row2(f"c_tex_{k}", b["train"]))
        if b["control"]:
            L.append(X.row2(f"  control w_c^{b['control']['p']['p']:.4f}", b["control"]["all60"]))
    L += ["", "| setting | arm − control caught m (count), points [CI] | net > 0 & lower CI > −0.5 | AUC > 0.6 | 039 failing m un-relaxed / c-relaxed / failing | 039 i un-relaxed / c-relaxed |",
          "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        pc = b["control"]["paired"] if b["control"] else None
        dv = b["dev"]
        L.append(f"| {k} | " + (f"{pc['caught_m_count']:+d}, {X.fmt(pc['caught_m'], 2)}" if pc else "–") +
                 f" | {b['bar']['passed']} | {b['bar']['auc'] > 0.6} ({b['bar']['auc']:.3f}) | {dv['failing_unrelaxed']} / {dv['failing_c_relaxed']} / {dv['failing']} | "
                 f"{dv['i_unrelaxed']} / {dv['i_c_relaxed']} |")
    L += ["", "## Scopes (net, points)", "", "| setting | the42 | the38 | α low | α mid | α high |", "|---|---|---|---|---|---|"]
    for k, b in out["arms"].items():
        L.append(f"| {k} | " + " | ".join(X.fmt(b[s]["net"], 2) for s in ("the42", "the38", "alpha_low", "alpha_mid", "alpha_high")) + " |")
    b = out["bar"]
    L += ["", f"**Bar:** best = {b['best']}: net {100 * b['net']:+.2f} [{100 * b['ci'][0]:+.2f}, {100 * b['ci'][1]:+.2f}], AUC {b['auc']:.3f} → "
          f"{'PASSES' if b['passed'] else 'FAILS'}. Code for: {b['passing'] or 'none'}.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("nodes", "run"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    nodes(a.workers) if a.cmd == "nodes" else run(a.workers)


if __name__ == "__main__":
    main()
