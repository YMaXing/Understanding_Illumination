#!/usr/bin/env python3
"""lstep_p25: the L-step flag on relaxed edges, pixel-level check (registered in DECISIONS.md, 2026-12-14,
"REGISTRATION: L-step flag on relaxed edges"). Report only. Train 60 (in-sample: direction and P25 chosen post hoc),
val 19 (the 20 val images without taiwei_cui_084; 084 beside). Never test.

    illumination_edge/run.sh lstep_run.py run    [--workers 4]   # per image and arm: flags, w', pair relaxations
    illumination_edge/run.sh lstep_run.py report                  # readouts, level controls, bootstrap CIs

Per image and arm (configuration 3: registered a_cfg3 R; c: registered c_disc_conf R; w = shape(R)):
  reference = the confident-shadow L steps stored by iter_pairs.py (|delta l| at +-6 px, >= 0.2); fewer than 20: no flag;
  t_P = the P-th percentile (P 10 / 25 / 40; the decision uses 25);
  candidates = ceiling_contour dense/ k = 7 centres with 1 - w >= 0.5; |delta l| measured as the reference
  (Sobel normal of the Gaussian(1.5) mean log I, 3 x 3 valid medians of l = mean_c log L at +-6 px);
  flagged = both sides valid and |delta l| < t_P; R' = floor_run.unrelax_exact(R, candidates, flagged, 5 px); w' = shape(R').
Pair relaxation = max(1 - w) within 1 px of the A-B segment (m_confusion.seg_hits), for w and each w'.
"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import contour_on_d as X
import floor_run as F
import iter_common as IC
import iter_geo as GEO
import iter_pairs as IP
import iter_report as IR
import m_confusion as MC

PB, WE = X.PB, X.WE
OUT = X.OUT / "lstep"
PS = (10, 25, 40)
P_DEC = 25
MIN_REF = 20
RAD = 5.0
WEAK = (0.5, 0.8)
ARM_W = {"cfg3": "a_cfg3", "c": "c_disc_conf"}
V084 = "taiwei_cui_084"


def arm_R(arm, stem):
    """The arm's registered R through pipeline_bundles' export gate (a_cfg3: export record and bit-equality gate;
    c_disc_conf: pinned manifest and registered gate)."""
    return PB.weight_R(stem, ARM_W[arm])[0]


def val_stems():
    st = IC.split_table()
    v = sorted(s for s, r in st.items() if r["split"] == "val")
    if len(v) != 20 or V084 not in v or IC.DEV not in v:
        raise SystemExit("val split check failed")
    return v


def one(job):
    stem, man = job
    cv2.setNumThreads(1)
    IC.guard(stem)
    I = IC.image(stem)
    ok = IC.valid(I)
    lI = IC.log_I(I)
    gray = cv2.GaussianBlur(lI.mean(-1), (0, 0), 1.5)
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    dense, _ = F._dense(stem, man)
    rows, cols = dense["rows"].astype(np.int64), dense["cols"].astype(np.int64)
    ann = [p for p in GEO.annotations(stem) if p["type"] in ("i", "m")]
    nz = np.load(X.OUT / "iter" / "pairs" / f"{stem}_nodes.npz")
    prev = {a: {q["id"]: q["r"] for q in d["pairs"]}
            for a, d in json.loads((X.OUT / "iter" / "pairs" / f"{stem}.json").read_text())["arms"].items()}
    ones = np.ones(ok.shape, bool)
    hits = {p["id"]: MC.seg_hits(dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"]), ones) for p in ann}
    out = dict(stem=stem, arms={})
    save = {}
    for arm in IC.ARMS:
        R = arm_R(arm, stem)
        w = WE.shape(R)[0].astype(np.float64)
        with np.load(IP.BUND[arm] / f"{stem}.npz") as z:
            wb = z["w"].astype(np.float64)
        lR, lL, f, h = IC.solved(arm, stem, lI)
        lev = lL.mean(-1)
        ref = nz[f"{arm}/dl"]
        thr = {P: (float(np.percentile(ref, P)) if len(ref) >= MIN_REF else None) for P in PS}
        sel = (1.0 - w[rows, cols]) >= 0.5
        r0, c0 = rows[sel], cols[sel]
        gxs, gys = gx[r0, c0], gy[r0, c0]
        gm = np.hypot(gxs, gys)
        ux, uy = np.where(gm > 1e-9, gxs / np.maximum(gm, 1e-12), 0.0), np.where(gm > 1e-9, gys / np.maximum(gm, 1e-12), 0.0)
        rf, cf = r0.astype(np.float64), c0.astype(np.float64)
        Lp, okp = IP.side_med(lev[..., None], ok, rf + IP.SIDE * uy, cf + IP.SIDE * ux)
        Lm, okm = IP.side_med(lev[..., None], ok, rf - IP.SIDE * uy, cf - IP.SIDE * ux)
        Rp, _ = IP.side_med(lR.mean(-1)[..., None], ok, rf + IP.SIDE * uy, cf + IP.SIDE * ux)
        Rm, _ = IP.side_med(lR.mean(-1)[..., None], ok, rf - IP.SIDE * uy, cf - IP.SIDE * ux)
        dl = np.abs((Lp - Lm)[:, 0])
        good = okp & okm & np.isfinite(dl) & (gm > 1e-9)
        relax = {"w": 1.0 - w}
        zinfo = {}
        for P in PS:
            z = good & (dl < thr[P]) if thr[P] is not None else np.zeros(len(dl), bool)
            Rn = F.unrelax_exact(R, r0, c0, z, RAD)
            relax[f"p{P}"] = 1.0 - WE.shape(Rn)[0].astype(np.float64)
            zinfo[P] = int(z.sum())
            save[f"{arm}/z{P}"] = z
        save[f"{arm}/r"], save[f"{arm}/c"], save[f"{arm}/dl"], save[f"{arm}/good"] = r0, c0, dl, good
        save[f"{arm}/dR"] = np.abs((Rp - Rm)[:, 0])
        save[f"{arm}/ux"], save[f"{arm}/uy"] = ux, uy
        recs = []
        for p in ann:
            b = hits[p["id"]]
            v = {k: (float(m[b[:, 0], b[:, 1]].max()) if len(b) else 0.0) for k, m in relax.items()}
            recs.append(dict(id=p["id"], type=p["type"], **v))
        chk_r = max((abs(q["w"] - prev[arm][q["id"]]) for q in recs if q["id"] in prev[arm]), default=0.0)
        out["arms"][arm] = dict(source=f, source_sha256=h, thr={str(k): v for k, v in thr.items()}, n_ref=int(len(ref)),
                                candidates=int(sel.sum()), measured=int(good.sum()), flagged={str(k): v for k, v in zinfo.items()},
                                w_vs_bundle=float(np.abs(w - wb).max()), r_vs_iter_pairs=float(chk_r), pairs=recs)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "images" / f"{stem}.json").write_text(json.dumps(out))
    np.savez_compressed(OUT / "images" / f"{stem}.npz", **save)
    return stem, {a: (d["w_vs_bundle"], d["r_vs_iter_pairs"], d["flagged"]) for a, d in out["arms"].items()}


def run(workers):
    man = X.manifests()
    stems = IC.stems() + val_stems()
    with ProcessPoolExecutor(min(workers, 4), mp_context=multiprocessing.get_context("spawn")) as ex:
        for s, info in ex.map(one, [(s, man) for s in stems]):
            print(s, info, flush=True)


# ------------------------------------------------------------------------------------------------------- readouts
def graded_all():
    """{arm: {(stem, id): (eligible, failing)}}: train 60 from stage1_rerank60, val 20 from stage6."""
    out = {a: {} for a in IC.ARMS}
    tr, va = set(IC.stems()), set(val_stems())
    for sc, f in IR.ROWS.items():
        d = json.loads(f.read_text())
        keep = tr if sc == "train" else va
        for arm, run_ in IR.RUN[sc].items():
            for s, rr in d[run_].items():
                if s in keep:
                    for q in rr:
                        out[arm][(s, q["id"])] = (bool(q["el0.30"]), bool(q["el0.30"] and q["fail0.30"]))
    return out


def readout(rows, key):
    """Flag vs level control on one set of pair rows (one arm), for the w' named key."""
    img = np.array([q["image"] for q in rows])
    typ = np.array([q["type"] for q in rows])
    r = np.array([q["w"] for q in rows])
    x = np.array([q[key] for q in rows])
    fail = np.array([q["fail"] for q in rows], bool)
    isel, msel = typ == "i", typ == "m"
    rel = r >= IR.RHO
    F_ = rel & (x < IR.RHO)
    mf = msel & fail
    k = int((F_ & isel).sum())
    pc, ctrl = IR.level_control(r, rel, isel, k)
    W = X.boot(sorted(set(img)), img)

    def f(w):
        cf, ca, li = X.rate(F_ & mf, msel, w), X.rate(F_ & msel, msel, w), X.rate(F_ & isel, isel, w)
        kf, ka, ki = X.rate(ctrl * mf, msel, w), X.rate(ctrl * msel, msel, w), X.rate(ctrl * isel, isel, w)
        return np.stack([cf - li, kf - ki, (cf - li) - (kf - ki), ca - li, ka - ki, (ca - li) - (ka - ki)])
    pv, bv = f(np.ones(len(img))), f(W)
    nm = ("net_failing", "control_net_failing", "flag_minus_control_failing", "net_all", "control_net_all", "flag_minus_control_all")
    res = dict(n_images=len(set(img)), n_i=int(isel.sum()), n_m=int(msel.sum()), relaxed_i=int((isel & rel).sum()),
               relaxed_m=int((msel & rel).sum()), relaxed_m_failing=int((mf & rel).sum()), failing_m=int(mf.sum()),
               caught_m=int((F_ & msel).sum()), caught_m_failing=int((F_ & mf).sum()), lost_i=k,
               lost_i_failing=int((F_ & isel & fail).sum()), lost_i_weak=int((F_ & isel & (r < WEAK[1])).sum()),
               relaxed_i_weak=int((isel & rel & (r < WEAK[1])).sum()),
               control=pc, control_caught_m=float((ctrl * msel).sum()), control_caught_m_failing=float((ctrl * mf).sum()),
               newly_relaxed=int((~rel & (x >= IR.RHO)).sum()),
               **{n: dict(v=float(pv[j]), ci=X.ci(bv[j])) for j, n in enumerate(nm)})
    res["passes"] = bool(res["flag_minus_control_failing"]["v"] > 0 and res["flag_minus_control_failing"]["ci"][0] > 0)
    res["weak_lost"] = [dict(image=q["image"], id=q["id"], r=round(q["w"], 3), fail=q["fail"])
                        for q, l_ in zip(rows, F_ & isel & (r < WEAK[1])) if l_]
    res["per_image"] = {s: [int((F_ & mf & (img == s)).sum()), int((F_ & isel & (img == s)).sum())]
                        for s in sorted(set(img)) if (F_ & (mf | isel) & (img == s)).any()}
    return res


def report():
    tr, va = IC.stems(), val_stems()
    gr = graded_all()
    sets = {"train60": tr, "val19": [s for s in va if s != V084], "val084": [V084]}
    res = dict(checks={}, arms={})
    for arm in IC.ARMS:
        rows, chk = [], dict(w_vs_bundle=0.0, r_vs_iter_pairs=0.0, missing_grade=0, no_ref_images=[])
        info = {}
        for s in tr + va:
            d = json.loads((OUT / "images" / f"{s}.json").read_text())["arms"][arm]
            chk["w_vs_bundle"] = max(chk["w_vs_bundle"], d["w_vs_bundle"])
            chk["r_vs_iter_pairs"] = max(chk["r_vs_iter_pairs"], d["r_vs_iter_pairs"])
            if d["thr"][str(P_DEC)] is None:
                chk["no_ref_images"].append(s)
            info[s] = dict(thr=d["thr"], n_ref=d["n_ref"], candidates=d["candidates"], measured=d["measured"], flagged=d["flagged"])
            for q in d["pairs"]:
                g = gr[arm].get((s, q["id"]))
                if g is None:
                    chk["missing_grade"] += 1
                    g = (False, False)
                rows.append(dict(image=s, **q, el=g[0], fail=g[1]))
        res["checks"][arm] = chk
        A = res["arms"][arm] = dict(images=info, sets={})
        for nm, st in sets.items():
            rr = [q for q in rows if q["image"] in st]
            A["sets"][nm] = {f"p{P}": readout(rr, f"p{P}") for P in PS}
            A["sets"][nm]["flagged_centres"] = {f"p{P}": int(sum(info[s]["flagged"][str(P)] for s in st)) for P in PS}
            A["sets"][nm]["candidates"] = int(sum(info[s]["candidates"] for s in st))
        A["passes_gate"] = A["sets"]["val19"][f"p{P_DEC}"]["passes"]
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(tables(res))
    (OUT / "tables.md").write_text(tables(res))


def fmt(d, s=100):
    return f"{s * d['v']:+.2f} [{s * d['ci'][0]:+.2f}, {s * d['ci'][1]:+.2f}]"


def tables(res):
    L = ["# lstep_p25 pixel-level check (registered); nets in points of all m / all i", ""]
    for arm, A in res["arms"].items():
        L += [f"## {arm} (checks {json.dumps(res['checks'][arm])})", "",
              "| set | P | centres flagged / candidates | caught m (failing) | control m (failing) | lost i (failing, weak) | net failing | control | flag − control | net all-m flag − control | gate (val19, P25 only) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for nm, S in A["sets"].items():
            for P in PS:
                b = S[f"p{P}"]
                L.append(f"| {nm} | {P} | {S['flagged_centres'][f'p{P}']} / {S['candidates']} | {b['caught_m']} ({b['caught_m_failing']}) | "
                         f"{b['control_caught_m']:.1f} ({b['control_caught_m_failing']:.1f}) | {b['lost_i']} ({b['lost_i_failing']}, {b['lost_i_weak']}) | "
                         f"{fmt(b['net_failing'])} | {fmt(b['control_net_failing'])} | {fmt(b['flag_minus_control_failing'])} | "
                         f"{fmt(b['flag_minus_control_all'])} | {('pass' if b['passes'] else 'fail') if (P == P_DEC and nm == 'val19') else '–'} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.only:
            man = X.manifests()
            for s in a.only:
                print(one((s, man)))
        else:
            run(a.workers)
    else:
        report()


if __name__ == "__main__":
    main()
