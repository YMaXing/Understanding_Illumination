#!/usr/bin/env python3
"""Three uses of the ISD-to-grey angle alpha (METRICS.md "Three uses of the ISD-to-grey angle alpha"). log_chromaticity env:

    illumination_edge/run.sh alpha_run.py run [--workers 12]
    illumination_edge/run.sh alpha_run.py tables

OpenCV and numpy only on image data; the scatter is drawn with cv2.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)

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
from scipy.stats import spearmanr

import common as C
import edge_profile_run as EPR
import pairs_score as PS
import signed_lightness_run as SLR
import sobel_base_run as SBR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import edge_profile as EP        # noqa: E402
from edges import lightness_channel as LC   # noqa: E402
from edges import shadow_isd as SI          # noqa: E402
from edges import signed_lightness as SL    # noqa: E402
from edges import sobel_base as SB          # noqa: E402

OUT = C.OUT / "alpha"
SAM = PP.legacy("codebase-prep-8a") / "edge_pipeline" / "outputs" / "phase8i" / "sam" / "masks"
CFG3 = PP.legacy("codebase") / "training" / "outputs" / "oracle_headroom" / "rows" / "snapshot_60.json"
RHOS = (1.1, 1.25, 1.5, 2.0, 3.0)
KS = (0, 1, 2, 3)
FLOORS = (2.0, 3.1, 4.0)
RK = [(r, k) for r in RHOS for k in KS]
TAG = SBR.TAG


def key(r, k):
    return f"r{r}_k{k}"


def image_one(job):
    cv2.setNumThreads(1)
    stem, rows_prev, alpha_img = job
    M7 = SB.read_cache(SBR.CACHE, stem, 7)[0]
    img = SB.load_rgb(SBR.img_path(stem))
    H, W = img.shape[:2]
    logI = SB.log_image(img)
    nmap = SB.load_isd(SBR.isd_path(stem), img.shape).astype(np.float64)
    nmap /= np.linalg.norm(nmap, axis=-1, keepdims=True)
    rn = np.load(SBR.S6 / "runner" / "h29_h35sb" / f"{stem}.npz")
    F, M1 = rn["illum"].astype(bool), rn["material"].astype(bool)
    raw = np.load(SBR.S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    gate = bool(np.array_equal(F, raw & ~(C.dist_to(M1) <= 2.0)))
    gz = np.load(SBR.S6 / "inputs" / "geom" / f"{stem}.npz")
    geomw = gz["w"].astype(np.float32) < 0.5
    dep = cv2.resize(gz["depth_w_net"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) < 0.5
    lab = np.load(SAM / f"{stem}.npz")["label"]
    if lab.shape != (H, W):
        raise ValueError(f"{stem}: SAM label {lab.shape} vs image {(H, W)}")
    samb = np.zeros((H, W), bool)
    samb[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    samb[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    samb[1:, :] |= lab[1:, :] != lab[:-1, :]
    samb[:-1, :] |= lab[1:, :] != lab[:-1, :]
    # lightness channel at the edge centres
    cen = SI.edge_centres(M7["vmag"], M7["e_angle"])
    rr, cc = np.nonzero(cen)
    cimp = np.empty(len(rr))
    gr = np.empty(len(rr))
    for s in range(0, len(rr), 30000):
        r_, c_ = rr[s:s + 30000], cc[s:s + 30000]
        P = EP.sample_profiles(logI, r_, c_, M7["e_angle"][r_, c_])
        cimp[s:s + 30000], gr[s:s + 30000], _ = LC.c_imp(LC.step_delta(P), nmap[r_, c_])
    Lm, Fn = {}, {}
    for (rho, k) in RK:
        sel = LC.calls(cimp, gr, rho, k)
        m = np.zeros((H, W), bool)
        m[rr[sel], cc[sel]] = True
        Lm[key(rho, k)] = m
        Fn[key(rho, k)] = raw & ~(C.dist_to(M1 | m) <= 2.0)
    txt = subprocess.run(["git", "show", f"{TAG}:metrics/annotations/{stem}.json"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    ann = json.loads(txt)
    prev = {r["id"]: r for r in rows_prev}
    alpha_px = np.degrees(np.arccos(np.clip(nmap @ SL.G, -1, 1)))
    out = []
    for p in ann["pairs"]:
        if p["type"] not in ("i", "m", "b"):
            continue
        q = dict(a_row=p["A"]["y"], a_col=p["A"]["x"], b_row=p["B"]["y"], b_col=p["B"]["x"])
        o = dict(image=stem, id=p["id"], type=p["type"], mx=(p["A"]["x"] + p["B"]["x"]) / 2, my=(p["A"]["y"] + p["B"]["y"]) / 2,
                 M1=bool(PS.near_segment(q, M1)), F=bool(PS.near_segment(q, F)), depth=bool(PS.near_segment(q, dep)),
                 geom=bool(PS.near_segment(q, geomw)), sam=bool(PS.near_segment(q, samb)),
                 L={k_: bool(PS.near_segment(q, m)) for k_, m in Lm.items()}, Fnew={k_: bool(PS.near_segment(q, m)) for k_, m in Fn.items()})
        pr = prev.get(p["id"])
        if pr is not None:
            y, x = pr["at"]
            P = EP.sample_profiles(logI, [y], [x], [M7["e_angle"][y, x]])
            d = LC.step_delta(P)
            c1, g1, _ = LC.c_imp(d, nmap[y:y + 1, x])
            o.update(at=[y, x], alpha_px=float(alpha_px[y, x]), delta=d[0].tolist(), cimp_x=float(c1[0]), gr_x=float(g1[0]))
        out.append(o)
    OUT.joinpath("cimp").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "cimp" / f"{stem}.npz", rows=rr.astype(np.int16), cols=cc.astype(np.int16), c_imp=cimp.astype(np.float32),
                        guard_ratio=gr.astype(np.float32))
    return dict(stem=stem, alpha_img=alpha_img, gate=gate, n_centres=int(len(rr)), n_calls={k_: int(m.sum()) for k_, m in Lm.items()},
                rows=out, ann_sha256=hashlib.sha256(txt.encode()).hexdigest())


# ---------------------------------------------------------------- aggregation helpers
def counts(recs, stems, rk, floor):
    """Per image arrays for a setting; refused images get no calls (new == old)."""
    A = []
    for s in stems:
        R = recs[s]["rows"]
        refused = recs[s]["alpha_img"] < floor
        kk = key(*rk)
        L = lambda r: (not refused) and r["L"][kk]
        Fn = lambda r: r["F"] if refused else r["Fnew"][kk]
        i = [r for r in R if r["type"] == "i"]
        m = [r for r in R if r["type"] == "m"]
        b = [r for r in R if r["type"] == "b"]
        A.append([sum(not r["M1"] for r in m), sum((not r["M1"]) and L(r) for r in m),
                  sum(not r["M1"] for r in i), sum((not r["M1"]) and L(r) for r in i),
                  sum(not r["M1"] for r in b), sum((not r["M1"]) and L(r) for r in b),
                  len(i), sum(r["F"] for r in i), sum(Fn(r) for r in i),
                  len(m), sum(r["F"] for r in m), sum(Fn(r) for r in m), 0 if refused else 1])
    return np.array(A, float)


def share_ci(num, den, idx):
    pt = num.sum() / den.sum() if den.sum() > 0 else np.nan
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    ok = den[idx].sum(1) > 0
    return dict(v=float(pt), ci=[float(np.percentile(b[ok], 2.5)), float(np.percentile(b[ok], 97.5))] if ok.any() else None, den=float(den.sum()))


def diff_ci(n_new, n_old, den, idx):
    pt = (n_new.sum() - n_old.sum()) / den.sum() if den.sum() > 0 else np.nan
    b = (n_new[idx].sum(1) - n_old[idx].sum(1)) / np.maximum(den[idx].sum(1), 1e-12)
    ok = den[idx].sum(1) > 0
    return dict(v=float(pt), ci=[float(np.percentile(b[ok], 2.5)), float(np.percentile(b[ok], 97.5))] if ok.any() else None)


def setting_metrics(A, idx_all, nonref):
    out = {}
    for basis, mask in (("nonrefused", nonref), ("all", np.ones(len(A), bool))):
        X = A[mask]
        if len(X) == 0:
            out[basis] = None
            continue
        idx = np.random.default_rng(0).integers(0, len(X), (2000, len(X)))
        e = dict(n_images=int(len(X)), recovered=share_ci(X[:, 1], X[:, 0], idx), new_false=share_ci(X[:, 3], X[:, 2], idx),
                 b_cross=share_ci(X[:, 5], X[:, 4], idx), d_recall=diff_ci(X[:, 8], X[:, 7], X[:, 6], idx),
                 d_false_relax=diff_ci(X[:, 11], X[:, 10], X[:, 9], idx))
        out[basis] = e
    return out


def spearman_ci(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    pt = float(spearmanr(x, y).statistic)
    bs = []
    for b in np.random.default_rng(0).integers(0, len(x), (2000, len(x))):
        if len(np.unique(x[b])) > 2 and len(np.unique(y[b])) > 2:
            bs.append(spearmanr(x[b], y[b]).statistic)
    return dict(rho=pt, ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n=int(len(x)))


def rate_ci(recs, stems, typ, field):
    num = np.array([sum(r[field] for r in recs[s]["rows"] if r["type"] == typ) for s in stems], float)
    den = np.array([sum(r["type"] == typ for r in recs[s]["rows"]) for s in stems], float)
    if den.sum() == 0:
        return None
    return share_ci(num, den, np.random.default_rng(0).integers(0, len(stems), (2000, len(stems))))


def scatter(points, path, title):
    Wd, Ht, l, r_, t_, b_ = 900, 640, 80, 40, 70, 70
    img = np.full((Ht, Wd, 3), 255, np.uint8)
    xs = [p[0] for p in points]
    xr = (0.0, max(14.0, np.ceil(max(xs))))
    yr = (0.0, 1.0)
    X0, X1, Y0, Y1 = l, Wd - r_, t_, Ht - b_
    fx = lambda v: int(round(X0 + (v - xr[0]) / (xr[1] - xr[0]) * (X1 - X0)))
    fy = lambda v: int(round(Y1 - (v - yr[0]) / (yr[1] - yr[0]) * (Y1 - Y0)))
    for v in range(0, int(xr[1]) + 1, 2):
        cv2.line(img, (fx(v), Y0), (fx(v), Y1), EPR.GRID, 1)
        EPR._txt(img, f"{v}", (fx(v) - 6, Y1 + 20), 0.45, EPR.INK2)
    for v in np.arange(0, 1.01, 0.2):
        cv2.line(img, (X0, fy(v)), (X1, fy(v)), EPR.GRID, 1)
        EPR._txt(img, f"{v:.1f}", (X0 - 36, fy(v) + 5), 0.45, EPR.INK2)
    for v in (3.1, 6.0):
        for yy in range(Y0, Y1, 10):
            cv2.line(img, (fx(v), yy), (fx(v), min(yy + 5, Y1)), EPR.INK2, 1)
    for a, y, is38, n in points:
        col = EPR.ORANGE if is38 else EPR.BLUE
        rad = int(4 + 4 * min(1.0, n / 100))
        cv2.circle(img, (fx(a), fy(y)), rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (fx(a), fy(y)), rad, col, -1, cv2.LINE_AA)
    cv2.rectangle(img, (X0, Y0), (X1, Y1), EPR.INK2, 1)
    EPR._txt(img, title, (X0, 25), 0.5)
    EPR._txt(img, "m-pair false-relaxation rate (frozen default)", (8, 52), 0.45, EPR.INK2)
    EPR._txt(img, "image alpha (deg): angle of the median map ISD from grey; dashed: 3.1 and 6", (X0, Ht - 22), 0.45, EPR.INK2)
    cv2.circle(img, (X1 - 150, Y0 + 15), 5, EPR.BLUE, -1, cv2.LINE_AA)
    EPR._txt(img, "the 42", (X1 - 138, Y0 + 20), 0.45)
    cv2.circle(img, (X1 - 75, Y0 + 15), 5, EPR.ORANGE, -1, cv2.LINE_AA)
    EPR._txt(img, "the 38", (X1 - 63, Y0 + 20), 0.45)
    cv2.imwrite(str(path), img)


def run(workers):
    E = json.loads((C.OUT / "shadow_isd" / "shadow_isd.json").read_text())
    prev = {}
    for line in open(C.OUT / "signed_lightness" / "pairs.jsonl"):
        r = json.loads(line)
        prev.setdefault(r["image"], []).append(r)
    J = SBR.jobs()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(image_one, [(s, prev.get(s, []), E[s]["alpha_map"]) for _, s in J])}
    if not all(r["gate"] for r in recs.values()):
        raise SystemExit("gate: F != raw & ~(dist_to(M1) <= 2) on " + str([s for s, r in recs.items() if not r["gate"]]))
    split = SBR.split_map()
    gl = {x["stem"]: x["glossy_pool"] for x in json.loads(SBR.SPLIT.read_text())["images"]}
    s42 = [s for n, s in J if n != "draw54"]
    s38 = [s for n, s in J if n == "draw54"]
    allst = s42 + s38
    val = [s for s in allst if split[s] == "val"]
    scopes = {"the42": s42, "the38": s38, "train": [s for s in allst if split[s] == "train"], "val": val,
              "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": allst}
    res = dict(n_centres_median=float(np.median([r["n_centres"] for r in recs.values()])), grid={})
    for f in FLOORS:
        for rk in RK:
            sk = f"f{f}_{key(*rk)}"
            res["grid"][sk] = dict(floor=f, rho=rk[0], k=rk[1], calls_median=float(np.median([recs[s]["n_calls"][key(*rk)] for s in allst])), scopes={})
            for sc, st in scopes.items():
                A = counts(recs, st, rk, f)
                res["grid"][sk]["scopes"][sc] = setting_metrics(A, None, A[:, 12] > 0)
    # frontier on train (non-refused)
    res["frontier"] = {}
    for f in FLOORS:
        pts = [(rk, res["grid"][f"f{f}_{key(*rk)}"]["scopes"]["train"]["nonrefused"]) for rk in RK]
        front = []
        for rk, e in pts:
            rec, nf = e["recovered"]["v"], e["new_false"]["v"]
            dom = any((e2["recovered"]["v"] >= rec and e2["new_false"]["v"] <= nf) and (e2["recovered"]["v"] > rec or e2["new_false"]["v"] < nf)
                      for rk2, e2 in pts if rk2 != rk)
            if not dom:
                front.append(key(*rk))
        res["frontier"][str(f)] = sorted(front, key=lambda s: res["grid"][f"f{f}_{s}"]["scopes"]["train"]["nonrefused"]["recovered"]["v"])
    # alpha table and fallback evidence
    res["alpha_table"] = [dict(stem=s, set="38" if s in s38 else "42", split=split[s], glossy=gl[s], alpha=recs[s]["alpha_img"],
                               flagged={str(f): recs[s]["alpha_img"] < f for f in FLOORS}) for s in allst]
    res["fallback"] = {}
    for f in FLOORS:
        fl = [s for s in allst if recs[s]["alpha_img"] < f]
        e = dict(images=fl)
        for t in ("i", "m", "b"):
            R = [r for s in fl for r in recs[s]["rows"] if r["type"] == t]
            e[t] = dict(n=len(R), **{c: float(np.mean([r[c] for r in R])) if R else None for c in ("depth", "geom", "sam", "M1", "F")},
                        any=float(np.mean([r["depth"] or r["geom"] or r["sam"] for r in R])) if R else None)
        res["fallback"][str(f)] = e
    # alpha groups
    alph = {s: recs[s]["alpha_img"] for s in allst}
    t1, t2 = np.percentile([alph[s] for s in allst], [100 / 3, 200 / 3])
    groups = {"physics": {"< 3.1": lambda a: a < 3.1, "3.1-6": lambda a: 3.1 <= a < 6.0, ">= 6": lambda a: a >= 6.0},
              "tercile": {f"T1 < {t1:.2f}": lambda a: a < t1, f"T2 {t1:.2f}-{t2:.2f}": lambda a: t1 <= a < t2, f"T3 >= {t2:.2f}": lambda a: a >= t2}}
    sl_rows = [r for v in prev.values() for r in v]
    colour = SLR.fit([r for r in sl_rows if r["split"] == "train" and r["type"] in ("i", "m")], ("log_theta", "log_dperp"))
    cfg = json.loads(CFG3.read_text())["rows"]
    res["groups"] = {}
    for view, G in groups.items():
        res["groups"][view] = {}
        for g, fn in G.items():
            st = [s for s in allst if fn(alph[s])]
            e = dict(n_images=len(st), n_42=sum(s in s42 for s in st), n_38=sum(s in s38 for s in st), n_val=sum(s in val for s in st),
                     **{f"n_{t}": sum(r["type"] == t for s in st for r in recs[s]["rows"]) for t in ("i", "m", "b")},
                     i_recall=rate_ci(recs, st, "i", "F"), m_false_relax=rate_ci(recs, st, "m", "F"))
            for lab, sub in (("all", st), ("val", [s for s in st if s in val])):
                R = [r for s in sub for r in prev.get(s, []) if r["type"] in ("i", "m")]
                if R and any(r["type"] == "i" for r in R) and any(r["type"] == "m" for r in R):
                    sc = SLR.score(colour, R)
                    y = np.array([r["type"] == "i" for r in R])
                    e[f"colour_auc_{lab}"] = SBR.auc(sc[y], sc[~y])
            cr = [r for r in cfg if r["image"] in set(st)]
            for t in ("i", "m"):
                el = [r for r in cr if r["kind"] == t and r.get("elig_0.10")]
                e[f"cfg3_{t}_fail"] = dict(n=len(el), rate=float(np.mean([r["fail_0.10"] for r in el])) if el else None)
            res["groups"][view][g] = e
    pts = []
    for s in allst:
        m = [r for r in recs[s]["rows"] if r["type"] == "m"]
        if m:
            pts.append((alph[s], float(np.mean([r["F"] for r in m])), s in s38, len(m), s))
    res["spearman_alpha_mfr"] = {"all80": spearman_ci([p[0] for p in pts], [p[1] for p in pts]),
                                 "the42": spearman_ci([p[0] for p in pts if not p[2]], [p[1] for p in pts if not p[2]]),
                                 "the38": spearman_ci([p[0] for p in pts if p[2]], [p[1] for p in pts if p[2]])}
    res["scatter_points"] = [dict(stem=p[4], alpha=p[0], m_false_relax=p[1], set38=p[2], n_m=p[3]) for p in pts]
    scatter([p[:4] for p in pts], OUT / "alpha_vs_m_false_relax.png",
            f"image alpha vs m-pair false relaxation (frozen default); Spearman {res['spearman_alpha_mfr']['all80']['rho']:+.3f}")
    # spot checks
    keep = ("image", "id", "type", "alpha_px", "cimp_x", "gr_x", "delta", "M1", "F")
    spot = []
    for st, ids in SLR.SPOT_IDS.items():
        for i in ids:
            r = next(r for r in recs[st]["rows"] if r["id"] == i)
            spot.append({k: r.get(k) for k in keep} | dict(alpha_img=alph[st], L_r15_k2=r["L"][key(1.5, 2)], Fnew_r15_k2=r["Fnew"][key(1.5, 2)],
                                                          guard={k: bool(r["gr_x"] >= np.sin(np.deg2rad(k * LC.EPS0_DEG))) for k in KS},
                                                          call_x={str(rho): bool(r["cimp_x"] >= np.log(rho) and r["gr_x"] >= np.sin(np.deg2rad(2 * LC.EPS0_DEG))
                                                                                 and alph[st] >= 3.1) for rho in RHOS}))
    res["spot"] = spot
    g84 = {}
    for grp in ("upper rail line", "wall cast shadow"):
        for t in ("i", "m"):
            R = [r for r in recs["taiwei_cui_084"]["rows"] if r["type"] == t and SBR.group_of(r["mx"], r["my"]) == grp and "cimp_x" in r]
            if R:
                g84[f"{grp} / {t}"] = dict(n=len(R), cimp_median=float(np.median([r["cimp_x"] for r in R])), M1=float(np.mean([r["M1"] for r in R])),
                                           L=float(np.mean([r["L"][key(1.5, 2)] for r in R])), F=float(np.mean([r["F"] for r in R])),
                                           Fnew=float(np.mean([r["Fnew"][key(1.5, 2)] for r in R])))
    res["g084"] = g84
    res["alpha_084"] = alph["taiwei_cui_084"]
    res["labels"] = {s: recs[s]["ann_sha256"] for s in allst}
    with open(OUT / "pairs.jsonl", "w") as fo:
        for s in allst:
            for r in recs[s]["rows"]:
                fo.write(json.dumps(r) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("gate ok; frontier:", res["frontier"])


# ---------------------------------------------------------------- tables
def cis(e, pct=True):
    if e is None:
        return "—"
    m = 100 if pct else 1
    c = e.get("ci")
    return f"{m * e['v']:+.1f} [{m * c[0]:+.1f}, {m * c[1]:+.1f}]" if c else f"{m * e['v']:+.1f}"


def sh(e):
    if e is None:
        return "—"
    c = e.get("ci")
    return f"{100 * e['v']:.1f} [{100 * c[0]:.1f}, {100 * c[1]:.1f}]" if c else f"{100 * e['v']:.1f}"


def tables():
    R = json.loads((OUT / "results.json").read_text())
    L = [f"Edge centres per image (median): {R['n_centres_median']:.0f}. Shares and changes in percentage points.", ""]
    for sc in ("train", "val", "val_without_084", "the42", "the38"):
        L += [f"## Grid, {sc}, non-refused images", "",
              "| floor | ρ | k | images | calls/img (median, all 80) | recovered misses | new false material | b crossed | Δ i recall | Δ m false-relax |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for sk, g in R["grid"].items():
            e = g["scopes"][sc]["nonrefused"]
            if e is None:
                continue
            L.append(f"| {g['floor']} | {g['rho']} | {g['k']} | {e['n_images']} | {g['calls_median']:.0f} | {sh(e['recovered'])} | {sh(e['new_false'])} | "
                     f"{sh(e['b_cross'])} | {cis(e['d_recall'])} | {cis(e['d_false_relax'])} |")
        L.append("")
    L += ["## Frontier (train, non-refused; not beaten on recovered ↑ and new false ↓) with val beside", "",
          "| floor | setting | train recovered | train new false | train Δ recall | train Δ false-relax | val recovered | val new false | val Δ recall | val Δ false-relax | val−084 Δ recall | val−084 Δ false-relax |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, keys in R["frontier"].items():
        for k in keys:
            g = R["grid"][f"f{f}_{k}"]["scopes"]
            t, v, w = g["train"]["nonrefused"], g["val"]["nonrefused"], g["val_without_084"]["nonrefused"]
            L.append(f"| {f} | {k} | {sh(t['recovered'])} | {sh(t['new_false'])} | {cis(t['d_recall'])} | {cis(t['d_false_relax'])} | "
                     f"{sh(v['recovered'])} | {sh(v['new_false'])} | {cis(v['d_recall'])} | {cis(v['d_false_relax'])} | {cis(w['d_recall'])} | {cis(w['d_false_relax'])} |")
    L += ["", "## All-image basis (refused images unchanged), val: Δ i recall / Δ m false-relax", "", "| floor | ρ | k | Δ recall | Δ false-relax |", "|---|---|---|---|---|"]
    for sk, g in R["grid"].items():
        e = g["scopes"]["val"]["all"]
        L.append(f"| {g['floor']} | {g['rho']} | {g['k']} | {cis(e['d_recall'])} | {cis(e['d_false_relax'])} |")
    L += ["", "## Per-image α", "", "| image | set | split | glossy | α° | flagged <2.0 / <3.1 / <4.0 |", "|---|---|---|---|---|---|"]
    for t in sorted(R["alpha_table"], key=lambda t: t["alpha"]):
        L.append(f"| {t['stem']} | {t['set']} | {t['split']} | {'G' if t['glossy'] else ''} | {t['alpha']:.2f} | "
                 + " / ".join("Y" if t["flagged"][str(f)] else "·" for f in FLOORS) + " |")
    L += ["", "## Fallback evidence on flagged images (share crossed)", "", "| floor | images | type | n | depth ch. | geom w<0.5 | SAM boundary | any | M1 | F |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f, e in R["fallback"].items():
        for t in ("i", "m", "b"):
            x = e[t]
            if not x["n"]:
                continue
            L.append(f"| {f} | {len(e['images'])} | {t} | {x['n']} | {x['depth']:.3f} | {x['geom']:.3f} | {x['sam']:.3f} | {x['any']:.3f} | {x['M1']:.3f} | {x['F']:.3f} |")
    L += ["", "## Metrics by α group", "", "| view | group | images (42/38/val) | i / m / b | frozen i recall | frozen m false-relax | colour AUC all / val | cfg3 train i fail (n) | cfg3 train m fail (n) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for view, G in R["groups"].items():
        for g, e in G.items():
            ca = f"{e.get('colour_auc_all', float('nan')):.3f} / {e.get('colour_auc_val', float('nan')):.3f}"
            cf = lambda t: "—" if e[f"cfg3_{t}_fail"]["rate"] is None else f"{e[f'cfg3_{t}_fail']['rate']:.3f} ({e[f'cfg3_{t}_fail']['n']})"
            L.append(f"| {view} | {g} | {e['n_images']} ({e['n_42']}/{e['n_38']}/{e['n_val']}) | {e['n_i']} / {e['n_m']} / {e['n_b']} | {sh(e['i_recall'])} | "
                     f"{sh(e['m_false_relax'])} | {ca} | {cf('i')} | {cf('m')} |")
    L += ["", "Spearman(α_img, per-image m false-relax, frozen): " + "; ".join(
        f"{k} {v['rho']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] (n {v['n']})" for k, v in R["spearman_alpha_mfr"].items())]
    L += ["", "## Spot checks", "", "| image | id | type | α img° | α px° | Δ (R,G,B) | c_imp | guard k0/1/2/3 | call at x ρ 1.1/1.25/1.5/2/3 (k2, floor 3.1) | M1 crossed | calls crossed (ρ1.5 k2) | F | F new |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["spot"]:
        L.append(f"| {r['image'][-3:]} | {r['id']} | {r['type']} | {r['alpha_img']:.2f} | {r['alpha_px']:.2f} | {', '.join(f'{x:.2f}' for x in r['delta'])} | "
                 f"{r['cimp_x']:+.2f} | {'/'.join('Y' if r['guard'][str(k)] else 'n' for k in KS)} | {'/'.join('Y' if r['call_x'][str(x)] else 'n' for x in RHOS)} | "
                 f"{r['M1']} | {r['L_r15_k2']} | {r['F']} | {r['Fnew_r15_k2']} |")
    L += ["", f"084 α_img {R['alpha_084']:.2f}°", "", "| 084 group / type | n | median c_imp at x | M1 crossed | calls crossed (ρ1.5 k2) | F | F new |", "|---|---|---|---|---|---|---|"]
    for k, x in R["g084"].items():
        L.append(f"| {k} | {x['n']} | {x['cimp_median']:+.2f} | {x['M1']:.2f} | {x['L']:.2f} | {x['F']:.2f} | {x['Fnew']:.2f} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tables"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else tables()


if __name__ == "__main__":
    main()
