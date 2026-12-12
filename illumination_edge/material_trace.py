#!/usr/bin/env python3
"""What blocks missed material edges, Part A (METRICS.md "What blocks missed material edges, Part A"). log_chromaticity env:

    illumination_edge/run.sh material_trace.py run [--workers 16]
    illumination_edge/run.sh material_trace.py tables

A gated diagnostic replica of material_edges.boundary_strength keeps every quantity at the winning orientation; the H29 /
H35-SB / subtraction stages are rebuilt as in cone_sweep.py. Nothing frozen is written; outputs go to
outputs/material_trace/.
"""

import argparse
import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import cone_sweep as CS
import cone_sweep_eval as CE
import m_confusion as MC
import pairs_score as PS
import signed_lightness_run as SLR
import sobel_base_run as SBR

ME = C.ME
OUT = C.OUT / "material_trace"
A_NOW, A_2 = 0.06, float(np.tan(np.deg2rad(2.0)))
CONES = {"now": A_NOW, "2.0": A_2}
PAINT = ["t=1794166422173", "t=1794166444532"]
STAGES = {1: "cone (colour score 0)", 2: "texture normalisation", 3: "below thresholds / no support", 4: "NMS",
          5: "component < 10", 6: "add-on rule (H35-SB)", 7: "material present, > 2 px from relaxing step"}
RELAX = {"cap_median": dict(cap="median"), "cap_p75": dict(cap="p75"), "hyst_x0.75": dict(h=0.75), "hyst_x0.5": dict(h=0.5),
         "minlen_7": dict(min_len=7), "minlen_5": dict(min_len=5), "tol_3": dict(tol=3.0), "tol_4": dict(tol=4.0)}


# ---------------------------------------------------------------- replica
def bs_diag(img, isd, radius, n_orient, alpha, floor, guard, noise, cap=None):
    """material_edges.boundary_strength, line for line, keeping the winning orientation's components."""
    H, W, _ = img.shape
    I = img.astype(np.float64)
    valid = np.all((I > 0) & (I < 65000), axis=-1)
    p = np.log(np.maximum(I, 1.0))
    p -= p[valid].mean(axis=0)
    noise = noise or ME.estimate_noise(img)
    var_log = np.stack([(g * I[..., c] + r2) / np.maximum(I[..., c], 1.0) ** 2 for c, (g, r2) in enumerate(noise)], -1).mean(-1)
    inv = np.where(valid, 1.0 / var_log, 0.0)
    k = inv[valid].mean()
    w = inv / k
    u = isd.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    chans = [w] + [w * p[..., c] for c in range(3)] + [w * p[..., a] * p[..., b] for a, b in zip(*ME.IU)] + [valid.astype(np.float64)]
    chans = [c.astype(np.float32) for c in chans]
    u = u.astype(np.float32)
    pairs, thetas = ME.half_disk_kernels(radius, n_orient, guard)
    best, best_t = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    keep = {n_: np.zeros((H, W), np.float32) for n_ in ("dmu", "dpar", "gap", "N", "Dmu", "Dtex")}
    best_i = np.zeros((H, W), np.int16)
    for i, (t, (kL, kR)) in enumerate(zip(thetas, pairs)):
        mL, SL, wL, nL = ME._side([ME.conv(f, kL) for f in chans])
        mR, SR, wR, nR = ME._side([ME.conv(f, kR) for f in chans])
        dm = [a - b for a, b in zip(mL, mR)]
        dpar = sum(u[..., c] * dm[c] for c in range(3))
        dmu = np.sqrt(np.maximum(sum(x * x for x in dm) - dpar ** 2, 0))
        TL = np.maximum(ME._inplane_trace(SL, u) - 2 * nL / (k * wL), 0)
        TR = np.maximum(ME._inplane_trace(SR, u) - 2 * nR / (k * wR), 0)
        gap = np.maximum(dmu - alpha * np.abs(dpar), 0)
        Nn = np.sqrt(floor ** 2 + (TL + TR) / 4)
        if cap is not None:
            Nn = np.minimum(Nn, cap)
        Dmu = gap / Nn
        Dtex = 0.5 * np.abs(np.log((TL / 2 + floor ** 2) / (TR / 2 + floor ** 2)))
        D = np.hypot(Dmu, Dtex)
        upd = D > best
        best[upd], best_t[upd] = D[upd], t
        best_i[upd] = i
        for n_, v in (("dmu", dmu), ("dpar", dpar), ("gap", gap), ("N", Nn), ("Dmu", Dmu), ("Dtex", Dtex)):
            keep[n_][upd] = v[upd]
    best[~valid] = 0
    return dict(strength=best, theta=best_t, orient=best_i, valid=valid, **keep)


def pipeline(img, isd, raw, gw, a, caps=(None, None), h=1.0, min_len=10, tol=2.0, need_m1=True):
    H, W = img.shape[:2]
    noise = ME.estimate_noise(img)
    fine = bs_diag(img, isd, 4.0, 8, a, 0.03, 1.5, noise, caps[0])
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    coarse = bs_diag(small, small_isd, 6.0, 8, a, 0.03, 1.0, [(g / 4, r2 / 4) for g, r2 in noise], caps[1])
    return dict(fine=fine, coarse=coarse, **stages(fine, coarse, img, isd, raw, gw, h, min_len, tol, need_m1))


def stages(fine, coarse, img, isd, raw, gw, h=1.0, min_len=10, tol=2.0, need_m1=True):
    H, W = fine["strength"].shape
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(coarse["strength"])
    Tc = (np.arctan2(up(np.sin(2 * coarse["theta"])), up(np.cos(2 * coarse["theta"]))) / 2) % np.pi
    lo, hi = 2.0 * h, 4.0 * h
    coarse_edges = ME.thin_edges(Sc, Tc, lo, hi, min_len)
    support = cv2.dilate(coarse_edges.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    S, T = fine["strength"], fine["theta"]
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a_ = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b_ = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    nms = (S >= a_) & (S >= b_)
    fcand = (S * nms) > lo
    skip = S.astype(np.float16).astype(np.float32) >= CS.SKIP
    pre = fcand & (support | skip)
    lab, n = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    complen = ln[lab]
    mat29 = pre & (complen >= min_len)
    out = dict(Sc=Sc, coarse_edges=coarse_edges, support=support, nms=nms, skip=skip, pre=pre, complen=complen, mat29=mat29, lo=lo, hi=hi)
    if need_m1:
        m1, illum = CS.release_and_subtract(img, isd, raw, gw, mat29)
        if tol != 2.0:
            illum = raw & ~(C.dist_to(m1) <= tol)
        out.update(m1=m1, illum=illum)
    return out


def stage_map(P):
    f = P["fine"]
    D, gap, lo = f["strength"], f["gap"], P["lo"]
    st = np.full(D.shape, 3, np.uint8)
    st[(gap == 0) & (D <= lo)] = 1
    st[(gap > 0) & (gap / 0.03 > lo) & (D <= lo)] = 2
    thr = (D > lo) & (P["support"] | P["skip"])
    st[thr & ~P["nms"]] = 4
    st[P["pre"]] = 5
    st[P["mat29"]] = 6
    st[P["m1"]] = 7
    return st


def qd(p):
    return dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])


def trace_pair(q, st, D, ones):
    px = MC.seg_hits(q, ones)
    s, d = st[px[:, 0], px[:, 1]], D[px[:, 0], px[:, 1]]
    j = int(np.lexsort((-d, -s.astype(int)))[0])
    return int(s[j]), [int(px[j, 0]), int(px[j, 1])], px


# ---------------------------------------------------------------- per image
def one(stem):
    cv2.setNumThreads(1)
    img, isd, raw, gw = CS.inputs(stem)
    H, W = img.shape[:2]
    ones = np.ones((H, W), bool)
    ref29 = np.load(CS.S6 / "runner" / "h29" / f"{stem}.npz")["material"].astype(bool)
    ref = np.load(CS.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F0, M0 = ref["illum"].astype(bool), ref["material"].astype(bool)
    P = {}
    gate = {}
    P["now"] = pipeline(img, isd, raw, gw, A_NOW)
    bs = ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=ME.estimate_noise(img))
    gate["fine_D"] = bool(np.array_equal(bs["strength"], P["now"]["fine"]["strength"]) and np.array_equal(bs["theta"], P["now"]["fine"]["theta"]))
    noise = ME.estimate_noise(img)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    bc = ME.boundary_strength(small, small_isd, 6.0, 8, 0.06, 0.03, guard=1.0, noise=[(g / 4, r2 / 4) for g, r2 in noise])
    gate["coarse_D"] = bool(np.array_equal(bc["strength"], P["now"]["coarse"]["strength"]) and np.array_equal(bc["theta"], P["now"]["coarse"]["theta"]))
    gate["now_masks"] = bool(np.array_equal(P["now"]["mat29"], ref29) and np.array_equal(P["now"]["m1"], M0) and np.array_equal(P["now"]["illum"], F0))
    P["2.0"] = pipeline(img, isd, raw, gw, A_2)
    z = np.load(CS.OUT / "masks" / CS.sname(2.0, 1.0) / f"{stem}.npz")
    gate["cone2_masks"] = bool(np.array_equal(P["2.0"]["mat29"], z["m29"]) and np.array_equal(P["2.0"]["m1"], z["m1"]) and np.array_equal(P["2.0"]["illum"], z["illum"]))
    gate["m1_subset"] = bool(not (P["now"]["m1"] & ~P["now"]["mat29"]).any())
    st = {c: stage_map(P[c]) for c in CONES}
    # relaxations (current cone)
    fN = P["now"]["fine"]
    cN = P["now"]["coarse"]
    caps = {"median": (float(np.median(fN["N"][fN["valid"]])), float(np.median(cN["N"][cN["valid"]]))),
            "p75": (float(np.percentile(fN["N"][fN["valid"]], 75)), float(np.percentile(cN["N"][cN["valid"]], 75)))}
    V = {}
    for name, r in RELAX.items():
        if "cap" in r:
            Q = pipeline(img, isd, raw, gw, A_NOW, caps=caps[r["cap"]])
        elif "tol" in r:
            Q = dict(m1=P["now"]["m1"], illum=raw & ~(C.dist_to(P["now"]["m1"]) <= r["tol"]))
        else:
            Q = stages(fN, cN, img, isd, raw, gw, h=r.get("h", 1.0), min_len=r.get("min_len", 10))
        V[name] = (Q["m1"], Q["illum"])
    txt = subprocess.run(["git", "show", f"{SBR.TAG}:metrics/annotations/{stem}.json"], cwd=SBR.ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    rows, dumps = [], []
    for p in ann["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = qd(p)
        r = dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                 M0=bool(PS.near_segment(q, M0)), F0=bool(PS.near_segment(q, F0)),
                 M={k: bool(PS.near_segment(q, m)) for k, (m, _) in V.items()}, F={k: bool(PS.near_segment(q, f)) for k, (_, f) in V.items()})
        for c in CONES:
            s, pt, px = trace_pair(q, st[c], P[c]["fine"]["strength"], ones)
            m1 = P[c]["m1"]
            r[f"stage_{c}"] = s
            r[f"pt_{c}"] = pt
            r[f"F_{c}"] = bool(PS.near_segment(q, P[c]["illum"]))
            r[f"M_{c}"] = bool(PS.near_segment(q, m1))
            onm = px[m1[px[:, 0], px[:, 1]]]
            if len(onm):
                g = P[c]["fine"]["gap"][onm[:, 0], onm[:, 1]]
                r[f"route_{c}"] = dict(colour=bool((g > 0).any()), support=bool(P[c]["support"][onm[:, 0], onm[:, 1]].any()))
        rows.append(r)
        if stem == "taiwei_cui_075" and p["id"] in PAINT:
            dumps.append(dump_pair(p, q, P, raw, ones))
            for c in CONES:
                panel(p, P[c], raw, OUT / "panels" / f"075_{p['id'].replace('=', '')}_cone{c}.png", dumps[-1][c])
    return dict(stem=stem, gate=gate, rows=rows, dumps=dumps, caps=caps)


def dump_point(Pc, raw, y, x):
    f = Pc["fine"]
    D, lo, hi = float(f["strength"][y, x]), Pc["lo"], Pc["hi"]
    cls = lambda v: "above hi" if v > hi else ("between lo and hi" if v > lo else "below lo")
    dr = float(C.dist_to(raw)[y, x])
    dm = float(C.dist_to(Pc["m1"])[y, x]) if Pc["m1"].any() else float("inf")
    return dict(at=[y, x], d_par=float(f["dpar"][y, x]), d_mu=float(f["dmu"][y, x]), gap=float(f["gap"][y, x]),
                orient=int(f["orient"][y, x]), theta_deg=float(np.degrees(f["theta"][y, x])), N=float(f["N"][y, x]),
                D_mu=float(f["Dmu"][y, x]), D_tex=float(f["Dtex"][y, x]), D=D, fine_class=cls(D), nms=bool(Pc["nms"][y, x]),
                Sc=float(Pc["Sc"][y, x]), coarse_class=cls(float(Pc["Sc"][y, x])), coarse_edge=bool(Pc["coarse_edges"][y, x]),
                support=bool(Pc["support"][y, x]), skip=bool(Pc["skip"][y, x]), pre=bool(Pc["pre"][y, x]), complen=int(Pc["complen"][y, x]),
                mat29=bool(Pc["mat29"][y, x]), m1=bool(Pc["m1"][y, x]), released=bool(Pc["mat29"][y, x] and not Pc["m1"][y, x]),
                dist_raw=dr, dist_m1=dm, stage=int(stage_map(Pc)[y, x]))


def dump_pair(p, q, P, raw, ones):
    px = MC.seg_hits(q, ones)
    A = np.array([q["a_row"], q["a_col"]], float)
    B = np.array([q["b_row"], q["b_col"]], float)
    d = B - A
    L2 = d @ d
    out = dict(id=p["id"])
    for c in CONES:
        Pc = P[c]
        g = Pc["fine"]["gap"][px[:, 0], px[:, 1]]
        jc = int(np.argmax(g))
        e = dict(P_col=dump_point(Pc, raw, int(px[jc, 0]), int(px[jc, 1])))
        onr = px[raw[px[:, 0], px[:, 1]]]
        if len(onr):
            t = np.clip(((onr - A) @ d) / L2, 0, 1)
            dist = np.linalg.norm(onr - (A + t[:, None] * d), axis=1)
            mid = np.linalg.norm(onr - (A + 0.5 * d), axis=1)
            js = int(np.lexsort((mid, dist))[0])
            e["P_step"] = dump_point(Pc, raw, int(onr[js, 0]), int(onr[js, 1]))
        else:
            e["P_step"] = None
        out[c] = e
    return out


def panel(p, Pc, raw, path, dmp):
    path.parent.mkdir(parents=True, exist_ok=True)
    img, isd, _, _ = CS.inputs("taiwei_cui_075")
    H, W = raw.shape
    cy, cx = int(round((p["A"]["y"] + p["B"]["y"]) / 2)), int(round((p["A"]["x"] + p["B"]["x"]) / 2))
    y0, x0 = int(np.clip(cy - 40, 0, H - 80)), int(np.clip(cx - 40, 0, W - 80))
    sl = (slice(y0, y0 + 80), slice(x0, x0 + 80))
    f = Pc["fine"]
    lm = np.log(np.maximum(img.astype(np.float64), 1.0)).mean(-1)[sl]
    lo_, hi_ = np.percentile(lm, [1, 99])
    tiles = [("log I", np.clip((lm - lo_) / (hi_ - lo_ + 1e-9), 0, 1), "grey"), ("d_mu [0,1]", np.clip(f["dmu"][sl], 0, 1), "cmap"),
             ("|d_par| [0,1]", np.clip(np.abs(f["dpar"][sl]), 0, 1), "cmap"), ("N [0,0.3]", np.clip(f["N"][sl] / 0.3, 0, 1), "cmap"),
             ("D [0,8]", np.clip(f["strength"][sl] / 8, 0, 1), "cmap"),
             ("material: m1 white, H29 grey", np.where(Pc["m1"][sl], 1.0, np.where(Pc["mat29"][sl], 0.5, 0.0)), "grey"),
             ("raw step", raw[sl].astype(float), "grey")]
    out = []
    for name, v, kind in tiles:
        t = SBR.cmap(v) if kind == "cmap" else np.repeat((255 * v).astype(np.uint8)[..., None], 3, -1)
        t = np.ascontiguousarray(cv2.resize(t, (320, 320), interpolation=cv2.INTER_NEAREST)[..., ::-1])
        s = lambda y, x: (int((x - x0 + 0.5) * 4), int((y - y0 + 0.5) * 4))
        for e in ("A", "B"):
            r_ = p[e]["r"]
            (ax, ay) = s(p[e]["y"] - r_, p[e]["x"] - r_)
            (bx, by) = s(p[e]["y"] + r_, p[e]["x"] + r_)
            cv2.rectangle(t, (ax - 2, ay - 2), (bx + 2, by + 2), (0, 0, 255) if e == "A" else (0, 200, 0), 1)
        cv2.line(t, s(p["A"]["y"], p["A"]["x"]), s(p["B"]["y"], p["B"]["x"]), (0, 255, 255), 1, cv2.LINE_AA)
        for key, col in (("P_col", (255, 0, 255)), ("P_step", (255, 255, 0))):
            if dmp.get(key):
                cv2.circle(t, s(*dmp[key]["at"]), 6, col, 1, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(t, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(t)
    out.append(np.zeros_like(out[0]))
    cv2.imwrite(str(path), np.concatenate([np.concatenate(out[:4], 1), np.concatenate(out[4:], 1)], 0))


# ---------------------------------------------------------------- aggregation
def run(workers):
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(one, [s for _, s in J])}
    bad = {s: g for s, r in recs.items() for g in [r["gate"]] if not all(g.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gates.json").write_text(json.dumps({s: r["gate"] for s, r in recs.items()}, indent=1))
    if bad:
        raise SystemExit(f"GATE FAILED on {len(bad)} images: {list(bad.items())[:3]}")
    strict = {}
    for line in open(C.OUT / "signed_lightness" / "pairs.jsonl"):
        r = json.loads(line)
        strict[(r["image"], r["id"])] = r["strict"]
    split = SBR.split_map()
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    for s in allst:
        for r in recs[s]["rows"]:
            r["strict"] = strict.get((s, r["id"]))
    res = dict(attribution={}, cost={}, relax={}, scopes=scopes, caps={s: recs[s]["caps"] for s in allst})
    for c in CONES:
        res["attribution"][c] = {}
        res["cost"][c] = {}
        for sc, st in scopes.items():
            R = [r for s in st for r in recs[s]["rows"]]
            e = {}
            for lab, sel in (("missed m", [r for r in R if r["type"] == "m" and r[f"F_{c}"]]),
                             ("missed m, strict", [r for r in R if r["type"] == "m" and r[f"F_{c}"] and r["strict"]])):
                n = len(sel)
                e[lab] = dict(n=n, **{str(k): dict(count=sum(r[f"stage_{c}"] == k for r in sel),
                                                   share=(sum(r[f"stage_{c}"] == k for r in sel) / n) if n else None) for k in STAGES})
            res["attribution"][c][sc] = e
            I = [r for r in R if r["type"] == "i"]
            FM = [r for r in I if r[f"M_{c}"]]
            res["cost"][c][sc] = dict(n_i=len(I), stage_dist={str(k): sum(r[f"stage_{c}"] == k for r in I) / len(I) for k in STAGES},
                                      n_false_material=len(FM),
                                      route=dict(colour=sum(r[f"route_{c}"]["colour"] for r in FM), texture_only=sum(not r[f"route_{c}"]["colour"] for r in FM),
                                                 support=sum(r[f"route_{c}"]["support"] for r in FM), skip_only=sum(not r[f"route_{c}"]["support"] for r in FM),
                                                 illum_removed=sum(not r[f"F_{c}"] for r in FM)))
    for k in RELAX:
        res["relax"][k] = {sc: CE.metrics(CE.counts(recs, st, k)) for sc, st in scopes.items()}
    res["dumps"] = [d for s in allst for d in recs[s]["dumps"]]
    with open(OUT / "pairs.jsonl", "w") as f:
        for s in allst:
            for r in recs[s]["rows"]:
                f.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("gates ok on", len(recs))


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = ["## A1. Painted lines: stage-by-stage", ""]
    keys = ["at", "d_par", "d_mu", "gap", "orient", "theta_deg", "N", "D_mu", "D_tex", "D", "fine_class", "nms", "Sc", "coarse_class",
            "coarse_edge", "support", "skip", "pre", "complen", "mat29", "m1", "released", "dist_raw", "dist_m1", "stage"]
    for d in R["dumps"]:
        L += [f"### {d['id']}", "", "| field | " + " | ".join(f"{c} {pt}" for c in CONES for pt in ("P_col", "P_step")) + " |",
              "|---|" + "---|" * 4]
        for k in keys:
            cells = []
            for c in CONES:
                for pt in ("P_col", "P_step"):
                    v = d[c].get(pt)
                    x = None if v is None else v[k]
                    cells.append("—" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x)))
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## A2. Gate attribution of missed m pairs (count / share)", ""]
    for c, E in R["attribution"].items():
        for lab in ("missed m", "missed m, strict"):
            L += [f"### cone {c}: {lab}", "", "| scope | n | " + " | ".join(f"{k} {v}" for k, v in STAGES.items()) + " |", "|---|---|" + "---|" * len(STAGES)]
            for sc, e in E.items():
                x = e[lab]
                L.append(f"| {sc} | {x['n']} | " + " | ".join("—" if x[str(k)]["share"] is None else f"{x[str(k)]['count']} / {100 * x[str(k)]['share']:.1f}%" for k in STAGES) + " |")
            L.append("")
    L += ["## A2 cost side: i pairs", ""]
    for c, E in R["cost"].items():
        L += [f"### cone {c}", "", "| scope | i pairs | " + " | ".join(f"stage {k}" for k in STAGES) + " | false-material i | colour / texture-only | support / skip-only | illum removed |",
              "|---|---|" + "---|" * len(STAGES) + "---|---|---|---|"]
        for sc, x in E.items():
            ro = x["route"]
            L.append(f"| {sc} | {x['n_i']} | " + " | ".join(f"{100 * x['stage_dist'][str(k)]:.1f}%" for k in STAGES) +
                     f" | {x['n_false_material']} | {ro['colour']} / {ro['texture_only']} | {ro['support']} / {ro['skip_only']} | {ro['illum_removed']} |")
        L.append("")
    L += ["## A3. Single-stage relaxations (percentage points)", "", "| relaxation | scope | recovered misses | new false material | Δ i recall | Δ m false-relax |", "|---|---|---|---|---|---|"]
    for k, E in R["relax"].items():
        for sc in ("train", "val", "val_without_084", "the42", "the38"):
            x = E[sc]
            L.append(f"| {k} | {sc} | {CE.pp(x['recovered'], False)} | {CE.pp(x['new_false'], False)} | {CE.pp(x['d_recall'])} | {CE.pp(x['d_false_relax'])} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tables"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else tables()


if __name__ == "__main__":
    main()
