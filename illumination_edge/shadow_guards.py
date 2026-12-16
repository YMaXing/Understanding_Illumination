#!/usr/bin/env python3
"""Shadow guards for the wider subtraction tolerance (METRICS.md "Shadow guards for the wider subtraction tolerance, plus
the combined region arm", items 1-3 and 5). log_chromaticity env:

    illumination_edge/run.sh shadow_guards.py masks [--workers 16]   # label-free: 60 configurations' masks, manifest, configs
    illumination_edge/run.sh shadow_guards.py eval [--workers 16]    # labelled: pair readouts, thin-shadow erasure, spot checks
    illumination_edge/run.sh shadow_guards.py tables

A guard acts only in the ring 2 < d <= t (d = distance to the base's released material); within 2 px the subtraction is
the frozen one. Decision scope: val without taiwei_cui_084 (Yueren); val with 084 beside.
"""

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import common as C
import cone_sweep as CS
import m_confusion as MC
import material_trace as MT
import pairs_score as PS
import sobel_base_run as SBR

sys.path.insert(0, str(C.ROOT.parent))
from edges import edge_profile as EP  # noqa: E402
from edges import sobel_base as SB    # noqa: E402

OUT = C.OUT / "shadow_guards"
CFG_DIR = C.ROOT / "detector_configs" / "shadow_guards"
MV = C.OUT / "material_variants"
MV_MAN_SHA = "fbc2561d3852444d84adc51cd65f8473567d89f9a13a5c6609a6c5c9552714a5"
SL_RES = C.OUT / "signed_lightness" / "results.json"
SL_SHA = "569904972d8a3eb9f925"
V2 = C.OUT / "edge_profile_v2" / "pairs.jsonl"
BASES = {"tol3_now": ("now", 3), "tol4_now": ("now", 4), "tol3_cap": ("cap", 3), "tol4_cap": ("cap", 4)}
RS_, TS_, WS_ = (0.5, 0.7), (0.5, 0.7), (8, 12)
SCOPES = ("train", "val_without_084", "val", "the42", "the38")
SPOT = {"taiwei_cui_070": ["t=1794176887209", "t=1794165897383"],
        "taiwei_cui_075": ["t=1794171635191", "t=1794171617879", "t=1794171590032", "t=1794171588342", "t=1794166135247",
                           "t=1794166422173", "t=1794166444532"]}


def guards():
    g = {"none": lambda V: np.zeros(len(V["P"]), bool)}
    for r in RS_:
        g[f"g1r{r}"] = (lambda r_: lambda V: V["g1"] < r_)(r)
    for t in TS_:
        g[f"g2t{t}"] = (lambda t_: lambda V: V["P"] >= t_)(t)
    for w in WS_:
        g[f"g3w{w}"] = (lambda w_: lambda V: (V["pol"] == -1) & (V["beta"] >= 0.5) & (V["W"] <= w_))(w)
    for r in RS_:
        for t in TS_:
            g[f"g1r{r}_g2t{t}"] = (lambda r_, t_: lambda V: (V["g1"] < r_) | (V["P"] >= t_))(r, t)
    for r in RS_:
        for w in WS_:
            g[f"g1r{r}_g3w{w}"] = (lambda r_, w_: lambda V: (V["g1"] < r_) | ((V["pol"] == -1) & (V["beta"] >= 0.5) & (V["W"] <= w_)))(r, w)
    return g


def cfg_ids():
    return [f"{b}_{g}" for b in BASES for g in guards()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def colour_model():
    if not sha(SL_RES).startswith(SL_SHA):
        raise SystemExit("signed_lightness results.json: SHA-256 differs from the registered one")
    m = json.loads(SL_RES.read_text())["models"]["colour"]
    if m["features"] != ["log_theta", "log_dperp"]:
        raise SystemExit("colour model features changed")
    return m


# ---------------------------------------------------------------- guard values at ring pixels
OFFS = sorted([(float(np.hypot(dy, dx)), dy, dx) for dy in range(-5, 6) for dx in range(-5, 6) if np.hypot(dy, dx) <= 4.0 + 1e-6])


def nearest(m1, rr, cc):
    H, W = m1.shape
    q = np.full((len(rr), 2), -1, int)
    left = np.ones(len(rr), bool)
    for _, dy, dx in OFFS:
        if not left.any():
            break
        y, x = rr + dy, cc + dx
        ok = left & (y >= 0) & (y < H) & (x >= 0) & (x < W)
        hit = np.zeros(len(rr), bool)
        hit[ok] = m1[y[ok], x[ok]]
        q[hit] = np.stack([y[hit], x[hit]], 1)
        left &= ~hit
    return q


def g1_samples(vmag3, rr, cc, q):
    L = np.hypot(q[:, 0] - rr, q[:, 1] - cc)
    K = np.ceil(L / 0.5 - 1e-9).astype(int)
    k = np.arange(9)[None, :]
    t = np.minimum(k, K[:, None]) / K[:, None]
    Y = (rr[:, None] + t * (q[:, 0] - rr)[:, None]).astype(np.float32)
    X = (cc[:, None] + t * (q[:, 1] - cc)[:, None]).astype(np.float32)
    s = cv2.remap(np.ascontiguousarray(vmag3, np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float64)
    ends = np.minimum(s[:, 0], s[np.arange(len(K)), K])
    interior = (k >= 1) & (k <= K[:, None] - 1)
    mn = np.where(interior, s, np.inf).min(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ends > 0, mn / ends, np.inf)
    return ratio, s, K


def guard_values(rr, cc, m1, vmag3, v7, e7, isdu, logI, model):
    q = nearest(m1, rr, cc)
    if (q < 0).any():
        raise SystemExit("a ring pixel has no material pixel within 4 px")
    g1, s, K = g1_samples(vmag3, rr, cc, q)
    v = v7[rr, cc].astype(np.float64)
    n = isdu[rr, cc].astype(np.float64)
    vn = (v * n).sum(1)
    dp = np.linalg.norm(v - vn[:, None] * n, axis=1)
    th = np.arctan2(dp, np.abs(vn))
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.stack([np.log(th), np.log(dp)], 1)
        z = ((X - np.array(model["mean"])) / np.array(model["sd"])) @ np.array(model["coef_std"]) + model["intercept_std"]
        P = 1.0 / (1.0 + np.exp(-z))
    P = np.where(np.isfinite(P), P, 0.0)
    if len(rr):
        D = EP.descriptors(EP.project(EP.sample_profiles(logI, rr, cc, e7[rr, cc]), n))
        pol, beta, W = D["pol"], D["beta"], np.where(np.isfinite(D["W"]), D["W"], np.inf)
    else:
        pol = beta = W = np.zeros(0)
    return dict(q=q, g1=g1, samples=s, K=K, P=P, pol=pol, beta=beta, W=W, d=np.hypot(q[:, 0] - rr, q[:, 1] - cc))


def image_data(stem):
    img = SB.load_rgb(SBR.img_path(stem))
    isdu = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    isdu /= np.linalg.norm(isdu, axis=-1, keepdims=True)
    c7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    c3 = SB.read_cache(SBR.CACHE, stem, 3)[0]
    raw = np.load(CS.S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    return dict(logI=SB.log_image(img), isdu=isdu, v7=c7["v"], e7=c7["e_angle"], vmag3=c3["vmag"], raw=raw)


# ---------------------------------------------------------------- label-free masks
def masks_one(stem):
    cv2.setNumThreads(1)
    model = colour_model()
    D = image_data(stem)
    raw = D["raw"]
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    G = guards()
    checks = {}
    stats = {}
    for tex in ("now", "cap"):
        m1 = np.load(MV / "masks" / f"tol4_{tex}" / f"{stem}.npz")["m1"].astype(bool)
        d = C.dist_to(m1)
        if tex == "now":
            checks["frozen_illum"] = bool(np.array_equal(raw & ~(d <= 2.0), ref["illum"].astype(bool)))
        rr, cc = np.nonzero(raw & (d > 2.0) & (d <= 4.0))
        V = guard_values(rr, cc, m1, D["vmag3"], D["v7"], D["e7"], D["isdu"], D["logI"], model)
        checks[f"dist_{tex}"] = bool(np.allclose(V["d"], d[rr, cc], atol=1e-3)) if len(rr) else True
        for t in (3, 4):
            b = f"tol{t}_{tex}"
            stored = np.load(MV / "masks" / b / f"{stem}.npz")["illum"].astype(bool)
            base_il = raw & ~(d <= t)
            checks[f"base_{b}"] = bool(np.array_equal(base_il, stored))
            inr = d[rr, cc] <= t
            stats[b] = dict(ring=int(inr.sum()))
            for g, f in G.items():
                keep = f(V) & inr
                il = base_il.copy()
                il[rr[keep], cc[keep]] = True
                if g == "none":
                    checks[f"none_{b}"] = bool(np.array_equal(il, stored))
                stats[b][g] = int(keep.sum())
                p = OUT / "masks" / f"{b}_{g}"
                p.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p / f"{stem}.npz", illum=il)
    return stem, checks, stats


def masks(workers):
    man_mv = MV / "masks_sha256.txt"
    if sha(man_mv) != MV_MAN_SHA:
        raise SystemExit("material_variants manifest differs from the registered one")
    listed = {l.split("  ")[1]: l.split("  ")[0] for l in man_mv.read_text().splitlines() if l}
    stems = [s for _, s in SBR.jobs()]
    for b in BASES:
        for s in stems:
            if listed[f"./{b}/{s}.npz"] != sha(MV / "masks" / b / f"{s}.npz"):
                raise SystemExit(f"{b}/{s}: base mask is not the registered file")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(masks_one, stems))
    bad = [(s, k) for s, c, _ in res for k, v in c.items() if not v]
    if bad:
        raise SystemExit(f"GATE FAILED: {bad[:20]}")
    lines = [f"{sha(OUT / 'masks' / cid / f'{s}.npz')}  ./{cid}/{s}.npz" for cid in cfg_ids() for s in sorted(stems)]
    man = OUT / "masks_sha256.txt"
    man.write_text("\n".join(lines) + "\n")
    msha = sha(man)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    for cid in cfg_ids():
        b, g = cid.split("_", 2)[0] + "_" + cid.split("_", 2)[1], cid.split("_", 2)[2]
        tex, t = BASES[b]
        params = dict(alpha=0.06, tex=tex, subtract=dict(kind="isotropic", tol=t, ring_guard=g, ring=[2, t]))
        cfg = dict(id=f"shadow_guard_{cid}", params=params, base_manifest_sha256=MV_MAN_SHA, colour_model_sha256_prefix=SL_SHA,
                   reference=dict(kind="registered guard masks (illum)", masks_dir=PP.portable(OUT / "masks" / cid), manifest=PP.portable(man), manifest_sha256=msha))
        (CFG_DIR / f"{cid}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (OUT / "mask_stats.json").write_text(json.dumps({s: st for s, _, st in res}, indent=1))
    print(f"gates ok on {len(res)} (frozen illum, base masks, none = base, distances); manifest {msha}; {len(cfg_ids())} configurations")


# ---------------------------------------------------------------- labelled
def eval_one(job):
    cv2.setNumThreads(1)
    stem, thin = job
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    F = {"frozen": np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["illum"].astype(bool)}
    for cid in cfg_ids():
        F[cid] = np.load(OUT / "masks" / cid / f"{stem}.npz")["illum"].astype(bool)
    rows, prof = [], []
    D = None
    for p in ann["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = MT.qd(p)
        r = dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                 thin=bool(thin.get(p["id"], False)), F={k: bool(PS.near_segment(q, f)) for k, f in F.items()})
        rows.append(r)
        if r["type"] == "i" and r["thin"] and r["F"]["frozen"] and not r["F"]["tol4_cap_none"]:
            if D is None:
                D = image_data(stem)
                m1 = np.load(MV / "masks" / "tol4_cap" / f"{stem}.npz")["m1"].astype(bool)
                dcap = C.dist_to(m1)
            hits = MC.seg_hits(q, F["frozen"] & ~F["tol4_cap_none"] & (dcap > 2.0))
            if not len(hits):
                n_in2 = len(MC.seg_hits(q, F["frozen"] & ~F["tol4_cap_none"]))
                prof.append(dict(image=stem, id=p["id"], no_ring_pixel=True, n_erased_within_2px_of_capped_material=n_in2))
                continue
            mid = np.array([(q["a_row"] + q["b_row"]) / 2, (q["a_col"] + q["b_col"]) / 2])
            j = int(np.argmin(np.hypot(hits[:, 0] - mid[0], hits[:, 1] - mid[1])))
            V = guard_values(hits[j:j + 1, 0], hits[j:j + 1, 1], m1, D["vmag3"], D["v7"], D["e7"], D["isdu"], D["logI"], colour_model())
            prof.append(dict(image=stem, id=p["id"], p=hits[j].tolist(), q=V["q"][0].tolist(), K=int(V["K"][0]),
                             samples=V["samples"][0][:int(V["K"][0]) + 1].tolist(), g1=float(V["g1"][0]), P=float(V["P"][0]),
                             pol=float(V["pol"][0]), beta=float(V["beta"][0]), W=float(V["W"][0])))
    return stem, rows, prof


def boot_idx(n):
    return np.random.default_rng(0).integers(0, n, (2000, n))


def block(recs, stems, X, Y="frozen"):
    cnt = lambda t, k: np.array([sum(r["F"][k] for r in recs[s] if r["type"] == t) for s in stems], float)
    n = {t: np.array([sum(r["type"] == t for r in recs[s]) for s in stems], float) for t in ("i", "m")}
    di, dm = cnt("i", X) - cnt("i", Y), cnt("m", X) - cnt("m", Y)
    idx = boot_idx(len(stems))
    bi, bm = di[idx].sum(1) / n["i"][idx].sum(1), dm[idx].sum(1) / n["m"][idx].sum(1)
    ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    vi, vm = di.sum() / n["i"].sum(), dm.sum() / n["m"].sum()
    return dict(d_recall=dict(v=float(vi), ci=ci(bi)), d_false_relax=dict(v=float(vm), ci=ci(bm)), net=dict(v=float(vi - vm), ci=ci(bi - bm)))


def thin_block(recs, stems, X):
    base = np.array([sum(r["F"]["frozen"] for r in recs[s] if r["type"] == "i" and r["thin"]) for s in stems], float)
    er = np.array([sum(r["F"]["frozen"] and not r["F"][X] for r in recs[s] if r["type"] == "i" and r["thin"]) for s in stems], float)
    idx = boot_idx(len(stems))
    with np.errstate(invalid="ignore"):
        b = er[idx].sum(1) / base[idx].sum(1)
    return dict(n=int(base.sum()), erased=int(er.sum()), share=float(er.sum() / base.sum()) if base.sum() else None,
                ci=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))])


def plot_profile(pr, path):
    Wd, Ht, l, r_, t_, b_ = 760, 460, 80, 30, 80, 70
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    s = np.array(pr["samples"])
    K = pr["K"]
    L = float(np.hypot(pr["q"][0] - pr["p"][0], pr["q"][1] - pr["p"][1]))
    x = np.linspace(0, L, K + 1)
    ymax = float(s.max()) * 1.15 or 1.0
    X0, X1, Y0, Y1 = l, Wd - r_, t_, Ht - b_
    fx = lambda v: int(round(X0 + v / max(L, 1e-9) * (X1 - X0)))
    fy = lambda v: int(round(Y1 - v / ymax * (Y1 - Y0)))
    ink, grey = (60, 60, 60), (225, 225, 225)
    for k in range(5):
        v = ymax * k / 4
        cv2.line(img, (X0, fy(v)), (X1, fy(v)), grey, 1)
        cv2.putText(img, f"{v:.3f}", (8, fy(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ink, 1, cv2.LINE_AA)
    ends = min(s[0], s[K])
    for rr, col in ((0.5, (60, 60, 200)), (0.7, (60, 160, 60))):
        cv2.line(img, (X0, fy(rr * ends)), (X1, fy(rr * ends)), col, 1, cv2.LINE_AA)
        cv2.putText(img, f"r {rr} x min(ends)", (X1 - 150, fy(rr * ends) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    pts = np.array([[fx(a), fy(b)] for a, b in zip(x, s)], np.int32)
    cv2.polylines(img, [pts], False, (150, 90, 30), 2, cv2.LINE_AA)
    for pnt in pts:
        cv2.circle(img, tuple(int(c) for c in pnt), 4, (150, 90, 30), -1, cv2.LINE_AA)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), ink, 1)
    cv2.putText(img, "step pixel p", (X0, Y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(img, "material q", (X1 - 85, Y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(img, f"distance along p->q (px), |pq| = {L:.2f}", (X0 + 170, Y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(img, f"{pr['image']} {pr['id']}  p={pr['p']} q={pr['q']}  |v| (k3)", (X0, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    cv2.putText(img, f"G1 ratio {pr['g1']:.2f}   G2 P {pr['P']:.2f}   G3 pol {pr['pol']:+.0f} beta {pr['beta']:.2f} W {pr['W']:.1f}",
                (X0, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def evaluate(workers):
    thin = {}
    for line in open(V2):
        r = json.loads(line)
        if r["type"] == "i":
            thin.setdefault(r["image"], {})[r["id"]] = bool(r["beta"] >= 0.5 and r["W"] <= 10.0)
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        out = list(ex.map(eval_one, [(s, thin.get(s, {})) for _, s in J]))
    recs = {s: rows for s, rows, _ in out}
    profs = [p for _, _, pr in out for p in pr]
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
              "the42": s42, "the38": s38}
    res = dict(configs={}, scopes=scopes)
    for cid in cfg_ids():
        b = "_".join(cid.split("_")[:2])
        e = dict(base=b, guard=cid[len(b) + 1:], scopes={})
        for sc, st in scopes.items():
            x = block(recs, st, cid)
            gb = block(recs, st, cid, f"{b}_none")["d_false_relax"]
            nonefr = block(recs, st, f"{b}_none")["d_false_relax"]["v"]
            x["giveback"] = dict(gb, share=float(gb["v"] / -nonefr) if nonefr < 0 else None)
            x["thin"] = thin_block(recs, st, cid)
            e["scopes"][sc] = x
        res["configs"][cid] = e
    res["thin_frozen"] = {sc: dict(n_thin_i=int(sum(r["thin"] for s in st for r in recs[s] if r["type"] == "i")),
                                   n_thin_i_relaxed_frozen=int(sum(r["thin"] and r["F"]["frozen"] for s in st for r in recs[s] if r["type"] == "i")))
                          for sc, st in scopes.items()}
    tr = {k: v["scopes"]["train"] for k, v in res["configs"].items()}
    res["frontier"] = sorted([k for k, e in tr.items() if not any(
        e2["d_recall"]["v"] >= e["d_recall"]["v"] and e2["d_false_relax"]["v"] <= e["d_false_relax"]["v"]
        and (e2["d_recall"]["v"] > e["d_recall"]["v"] or e2["d_false_relax"]["v"] < e["d_false_relax"]["v"]) for k2, e2 in tr.items() if k2 != k)],
        key=lambda k: -tr[k]["net"]["v"])
    order = sorted(tr, key=lambda k: -tr[k]["net"]["v"])
    hold = lambda k, sc: bool(res["configs"][k]["scopes"][sc]["net"]["v"] > 0 and res["configs"][k]["scopes"][sc]["net"]["ci"][0] > 0)
    res["top3"] = [dict(id=k, train_net=tr[k]["net"], decision_net=res["configs"][k]["scopes"]["val_without_084"]["net"],
                        val_net=res["configs"][k]["scopes"]["val"]["net"], holds_decision=hold(k, "val_without_084"), holds_val_with_084=hold(k, "val"))
                   for k in order[:3]]
    res["order_by_train_net"] = order
    # spot checks
    show = [f"{b}_none" for b in BASES] + [t["id"] for t in res["top3"] if t["id"] not in [f"{b}_none" for b in BASES]]
    g = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for ty in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"] if r["type"] == ty and SBR.group_of(r["mx"], r["my"]) == grp]
            if R:
                g[f"{grp} / {ty}"] = dict(n=len(R), **{k: float(np.mean([r["F"][k] for r in R])) for k in ["frozen"] + show})
    pairs = []
    for s, ids in SPOT.items():
        for i in ids:
            r = next(r for r in recs[s] if r["id"] == i)
            pairs.append(dict(image=s, id=i, type=r["type"], **{k: r["F"][k] for k in ["frozen"] + show}))
    t4 = [c for c in cfg_ids() if c.startswith("tol4_cap_")]
    cand = [r for s in allst for r in recs[s] if r["type"] == "i" and r["thin"] and r["F"]["frozen"] and not r["F"]["tol4_cap_none"]]
    cand_all = sorted(cand, key=lambda r: -sum(not r["F"][c] for c in t4))
    (OUT / "profiles").mkdir(parents=True, exist_ok=True)
    res_five = {}
    for key, cl in (("five", cand_all[:5]), ("five_without_084_information", [r for r in cand_all if r["image"] != "taiwei_cui_084"][:5])):
        res_five[key] = five_rows(cl, profs, t4, split)
    res["spot"] = dict(shown=show, g084=g, pairs=pairs, **res_five,
                       n_thin_erased_tol4cap=len(cand_all),
                       n_without_ring_pixel=sum(1 for p in profs if p.get("no_ring_pixel")))
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("top3:", [(t["id"], t["holds_decision"]) for t in res["top3"]])


def five_rows(cl, profs, t4, split):
    five = []
    for r in cl:
        pr = next((p for p in profs if p["image"] == r["image"] and p["id"] == r["id"]), None)
        path = None
        if pr and not pr.get("no_ring_pixel"):
            path = OUT / "profiles" / f"{r['image']}_{r['id'].replace('=', '')}.png"
            plot_profile(pr, path)
        five.append(dict(image=r["image"], id=r["id"], split=split[r["image"]], n_tol4cap_erasing=sum(not r["F"][c] for c in t4),
                         kept_by=[c[len("tol4_cap_"):] for c in t4 if r["F"][c]], profile=pr, plot=str(path) if path else None))
    return five


# ---------------------------------------------------------------- tables
def pp(e, signed=True):
    f = (lambda v: f"{100 * v:+.1f}") if signed else (lambda v: f"{100 * v:.1f}")
    return f"{f(e['v'])} [{f(e['ci'][0])}, {f(e['ci'][1])}]"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = ["Percentage points against the frozen configuration. net = Δ i recall − Δ m false-relax. Decision scope: val without 084.",
         "G2 numbers on train are in-sample (the colour logistic was fitted on train pairs).", ""]
    for b in BASES:
        L += [f"## Guards on {b}", ""]
        L += ["| guard | train net | **val − 084 net** | val net | the42 net | the38 net | train Δ recall / Δ false-relax | val − 084 Δ recall / Δ false-relax | give-back (train FR, share of base gain) | give-back val − 084 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for cid, e in R["configs"].items():
            if e["base"] != b:
                continue
            S = e["scopes"]
            gbs = lambda sc: (f"{pp(S[sc]['giveback'])}" + (f", {S[sc]['giveback']['share']:.2f}" if S[sc]["giveback"]["share"] is not None else ""))
            L.append(f"| {e['guard']} | {pp(S['train']['net'])} | **{pp(S['val_without_084']['net'])}** | {pp(S['val']['net'])} | {pp(S['the42']['net'])} | "
                     f"{pp(S['the38']['net'])} | {pp(S['train']['d_recall'])} / {pp(S['train']['d_false_relax'])} | "
                     f"{pp(S['val_without_084']['d_recall'])} / {pp(S['val_without_084']['d_false_relax'])} | {gbs('train')} | {gbs('val_without_084')} |")
        L.append("")
    L += ["## Thin-shadow i pairs erased (share of those relaxed by the frozen configuration; β ≥ 0.5, W ≤ 10 px)", "",
          "frozen-relaxed thin i pairs: " + ", ".join(f"{sc} {v['n_thin_i_relaxed_frozen']} of {v['n_thin_i']}" for sc, v in R["thin_frozen"].items()), "",
          "| configuration | " + " | ".join(SCOPES) + " |", "|---|" + "---|" * len(SCOPES)]
    for cid, e in R["configs"].items():
        L.append(f"| {cid} | " + " | ".join(
            (f"{100 * e['scopes'][sc]['thin']['share']:.1f} [{100 * e['scopes'][sc]['thin']['ci'][0]:.1f}, {100 * e['scopes'][sc]['thin']['ci'][1]:.1f}] ({e['scopes'][sc]['thin']['erased']})"
             if e["scopes"][sc]["thin"]["share"] is not None else "–") for sc in SCOPES) + " |")
    L += ["", "## Train frontier (Δ recall ↑, Δ false-relax ↓), val without 084 beside", "",
          "| configuration | train Δ recall | train Δ false-relax | train net | val − 084 net | val net |", "|---|---|---|---|---|---|"]
    for k in R["frontier"]:
        S = R["configs"][k]["scopes"]
        L.append(f"| {k} | {pp(S['train']['d_recall'])} | {pp(S['train']['d_false_relax'])} | {pp(S['train']['net'])} | {pp(S['val_without_084']['net'])} | {pp(S['val']['net'])} |")
    L += ["", "## Top three by train net", "", "| rank | configuration | train net | val − 084 net | holds (decision) | val net | holds with 084 |",
          "|---|---|---|---|---|---|---|"]
    for i, t in enumerate(R["top3"], 1):
        L.append(f"| {i} | {t['id']} | {pp(t['train_net'])} | {pp(t['decision_net'])} | {t['holds_decision']} | {pp(t['val_net'])} | {t['holds_val_with_084']} |")
    sp = R["spot"]
    L += ["", "## Spot checks: 084 groups (share relaxed)", "", "| group | n | frozen | " + " | ".join(sp["shown"]) + " |", "|---|---|---|" + "---|" * len(sp["shown"])]
    for gname, e in sp["g084"].items():
        L.append(f"| {gname} | {e['n']} | {e['frozen']:.2f} | " + " | ".join(f"{e[k]:.2f}" for k in sp["shown"]) + " |")
    L += ["", "## Spot checks: 070 / 075 pairs (1 = relaxed)", "", "| image | id | type | frozen | " + " | ".join(sp["shown"]) + " |",
          "|---|---|---|---|" + "---|" * len(sp["shown"])]
    for r in sp["pairs"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {int(r['frozen'])} | " + " | ".join(str(int(r[k])) for k in sp["shown"]) + " |")
    L += ["", f"Thin-shadow i pairs erased by tol4_cap_none: {sp['n_thin_erased_tol4cap']}; of those, erased only within 2 px of the capped material "
          f"(no ring pixel on the pair, so no guard can apply): {sp['n_without_ring_pixel']}."]
    for key, title in (("five", "Five thin-shadow i pairs most often erased by tol4_cap (registered)"),
                       ("five_without_084_information", "The same ranking without 084 (information, not registered)")):
        L += ["", f"## {title}", "",
              "| image | split | id | tol4_cap configs erasing (of 15) | G1 ratio | G2 P | G3 pol / β / W | kept by | plot |", "|---|---|---|---|---|---|---|---|---|"]
        L += five_table(sp[key])
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def five_table(rows):
    L = []
    for f_ in rows:
        p = f_["profile"] or {}
        if p.get("no_ring_pixel"):
            L.append(f"| {f_['image']} | {f_['split']} | {f_['id']} | {f_['n_tol4cap_erasing']} | erased within 2 px of the capped material (no guard applies) | | | | – |")
            continue
        L.append(f"| {f_['image']} | {f_['split']} | {f_['id']} | {f_['n_tol4cap_erasing']} | {p.get('g1', float('nan')):.2f} | {p.get('P', float('nan')):.2f} | "
                 f"{p.get('pol', float('nan')):+.0f} / {p.get('beta', float('nan')):.2f} / {p.get('W', float('nan')):.1f} | {', '.join(f_['kept_by']) or '–'} | "
                 f"{Path(f_['plot']).name if f_['plot'] else '–'} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("masks", "eval", "tables"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    dict(masks=lambda: masks(a.workers), eval=lambda: evaluate(a.workers), tables=tables)[a.cmd]()


if __name__ == "__main__":
    main()
