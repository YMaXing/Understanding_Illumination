#!/usr/bin/env python3
"""Phase 2b: calibrated and structured confidence weighting for the material subtraction (METRICS.md "Phase 2b").

    illumination_edge/run.sh cbase_p2b.py gate [--workers 8]   # step 1 gate: hard Delta 0 == frozen default (80)
    illumination_edge/run.sh cbase_p2b.py run  [--workers 8]   # steps 1-5: all arms on the 80, panels, metrics, decision

Hard reference curve: the frozen material path with its thresholds shifted by Delta, then the frozen release rule,
subtraction and fall-off. Soft-calibrated: the Phase 2a gate at Delta-m in {+1, +1.5, +2, +3}. Soft-structured:
permissive frozen thinning -> 8-connected contours -> contour confidence (mean fine strength, length) -> Phase 2a conf.
Reuses Phase 1 step 6's frozen side and Phase 1b's zones; writes only under outputs/cbase_p2b/.
"""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import common as C
import cbase_p2a as P2A

S6 = P2A.S6
OUT = C.OUT / "cbase_p2b"
HARD = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
CAL = (1.0, 1.5, 2.0, 3.0)
STR = (-1.0, -0.5, 0.0, 0.5, 1.0)
CHECK = P2A.CHECK
ONES7 = np.ones((7, 7), np.uint8)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arm_names():
    return ["frozen"] + [f"hard@{d:+.1f}" for d in HARD] + [f"cal@{d:+.1f}" for d in CAL] + [f"str@{d:+.1f}" for d in STR]


def material_quantities(img, isd):
    """noise, fine (S, T), coarse (Sc, Tc), fine NMS and f16, exactly as material_edges.detect / candidates_v2.material_h29."""
    ME = C.ME
    H, W = img.shape[:2]
    noise = ME.estimate_noise(img)
    fine = ME.boundary_strength(img, isd, 4.0, 8, 0.06, 0.03, guard=1.5, noise=noise)
    small = cv2.resize(img.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_isd = cv2.resize(isd.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    coarse = ME.boundary_strength(small, small_isd, 6.0, 8, 0.06, 0.03, guard=1.0, noise=[(g / 4, r2 / 4) for g, r2 in noise])
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    Sc = up(coarse["strength"])
    Tc = (np.arctan2(up(np.sin(2 * coarse["theta"])), up(np.cos(2 * coarse["theta"]))) / 2) % np.pi
    S, T = fine["strength"], fine["theta"]
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    dy, dx = np.sin(T), np.cos(T)
    a = ndi.map_coordinates(S, [rr + dy, cc + dx], order=1, mode="nearest")
    b = ndi.map_coordinates(S, [rr - dy, cc - dx], order=1, mode="nearest")
    return dict(S=S, Sc=Sc, Tc=Tc, nms=S * ((S >= a) & (S >= b)), f16=S.astype(np.float16).astype(np.float32), valid=fine["valid"])


def prune(m, n_min):
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    ln = np.bincount(lab.ravel(), minlength=n + 1)
    ln[0] = 0
    return m & (ln >= n_min)[lab]


def hard_material(q, d):
    ce = C.ME.thin_edges(q["Sc"], q["Tc"], 2 + d, 4 + d, 10)
    support = cv2.dilate(ce.astype(np.uint8), ONES7) > 0
    return prune((q["nms"] > 2 + d) & (support | (q["f16"] >= 8 + d)), 10)


def hard_arm(img, isd, d_in, q, regions, d):
    import glossy_h35sb as GH
    import candidates_v2 as CV
    pre = hard_material(q, d)
    rel = GH.sb_material(img, isd, d_in["raw"], pre, regions)
    il = d_in["raw"] & ~(C.dist_to(rel) <= 2.0)
    wI = CV.w_illum(il, 2.0, 1.0, P2A.W_MIN)
    return pre, rel, wI, np.clip(np.minimum(d_in["gw"], wI), P2A.W_MIN, 1).astype(np.float32)


def conf_from_smat(d_in, sm):
    conf = 1 - cv2.dilate(sm.astype(np.float32), P2A.DISK2)
    resc = d_in["raw"] & (C.dist_to(d_in["m29"]) <= 2.0) & ~(C.dist_to(d_in["m1"]) <= 2.0)
    conf = np.where(resc, 1.0, conf).astype(np.float32)
    return np.where(d_in["raw"], conf, 0).astype(np.float32)


def structured(q):
    ce = C.ME.thin_edges(q["Sc"], q["Tc"], 1.0, 2.0, 0)
    support = cv2.dilate(ce.astype(np.uint8), ONES7) > 0
    cand = (q["nms"] > 1.0) & (support | (q["f16"] >= 6.0))
    lab, n = ndi.label(cand, structure=np.ones((3, 3)))
    cnt = np.bincount(lab.ravel(), minlength=n + 1).astype(np.float64)
    meanS = np.bincount(lab.ravel(), weights=q["S"].ravel().astype(np.float64), minlength=n + 1) / np.maximum(cnt, 1)
    return cand, lab, cnt, meanS


def structured_smat(lab, cnt, meanS, ds):
    c = P2A.logistic((meanS - (2 + ds)) / 0.5) * P2A.logistic((cnt - 10) / 3)
    c[0] = 0
    return c[lab].astype(np.float32)


def load_img(stem):
    img = C.load_rgb(S6 / "inputs" / "img" / f"{stem}.tif")
    isd = cv2.imread(str(S6 / "inputs" / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    return img, isd


# ---------------------------------------------------------------- step 1 gate
def _gate_one(stem):
    cv2.setNumThreads(1)
    import make_benchmark as MB
    img, isd = load_img(stem)
    d_in = P2A.load(stem)
    q = material_quantities(img, isd)
    pre, rel, wI, w = hard_arm(img, isd, d_in, q, MB.geom_regions(d_in["gw"]), 0.0)
    return dict(stem=stem, pre=bool(np.array_equal(pre, d_in["m29"])), rel=bool(np.array_equal(rel, d_in["m1"])),
                w_illum=bool(np.array_equal(wI, d_in["w_illum"])), w_union=bool(np.array_equal(w, d_in["w_union"])))


def cmd_gate(a):
    stems = [j["stem"] for j in json.loads((S6 / "frozen_gates.json").read_text())["jobs"]]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(_gate_one, stems))
    OUT.mkdir(parents=True, exist_ok=True)
    res = {k: sum(r[k] for r in rows) for k in ("pre", "rel", "w_illum", "w_union")}
    res.update(n=len(rows), failed=[r["stem"] for r in rows if not all(r[k] for k in ("pre", "rel", "w_illum", "w_union"))])
    res["ok"] = not res["failed"]
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    print(res)
    if not res["ok"]:
        raise SystemExit("hard Delta-0 gate failed: stop")


# ---------------------------------------------------------------- per image
def cells_of(arms, stem, valid):
    z = np.load(P2A.ZON / f"{stem}.npz")
    rr, cc, off, meta = z["rr"], z["cc"], z["off"], json.loads(str(z["meta"]))
    n = len(meta)
    cells, area = {}, {}
    for k, (wI, wC) in arms.items():
        vI, vC = wI[rr, cc].astype(np.float64), wC[rr, cc].astype(np.float64)
        relI, relC = np.zeros((n, 3), bool), np.zeros((n, 3), bool)
        cI, cC = np.zeros(n), np.zeros(n)
        for j in range(n):
            xi, xc = vI[off[j]:off[j + 1]], vC[off[j]:off[j + 1]]
            relI[j] = [bool((xi < t).any()) for t in P2A.THR]
            relC[j] = [bool((xc < t).any()) for t in P2A.THR]
            cI[j], cC[j] = float(np.mean(1 - xi)), float(np.mean(1 - xc))
        cells[k] = dict(relI=relI, relC=relC, cI=cI, cC=cC)
        area[k] = int(((wI < 0.5) & valid).sum())
    return cells, area, [p["type"] for p in meta], np.array([p["w4"] for p in meta])


def _run_one(stem):
    cv2.setNumThreads(1)
    import make_benchmark as MB
    img, isd = load_img(stem)
    d_in = P2A.load(stem)
    valid = P2A.step_valid(img)
    q = material_quantities(img, isd)
    regions = MB.geom_regions(d_in["gw"])
    raw = d_in["raw"]
    arms = {"frozen": (d_in["w_illum"].astype(np.float32), d_in["w_union"].astype(np.float32))}
    stats = dict(n_raw=int(raw.sum()), frozen_kept=int((raw & ~(C.dist_to(d_in["m1"]) <= 2.0)).sum()), cal_conf_sum={},
                 str_lt_half={}, hard_pre_px={}, hard_rel_px={})
    keep = {}
    for d in HARD:
        pre, rel, wI, w = hard_arm(img, isd, d_in, q, regions, d)
        arms[f"hard@{d:+.1f}"] = (wI, w)
        stats["hard_pre_px"][f"{d:+.1f}"], stats["hard_rel_px"][f"{d:+.1f}"] = int(pre.sum()), int(rel.sum())
    for dm in CAL:
        sm = P2A.s_mat(q["S"], q["Sc"], q["valid"], dm)
        conf = conf_from_smat(d_in, sm)
        arms[f"cal@{dm:+.1f}"] = P2A.weights(P2A.edgeness(conf), d_in["gw"])
        stats["cal_conf_sum"][f"{dm:+.1f}"] = float(conf[raw].astype(np.float64).sum())
        if dm == 2.0:
            keep["cal"] = sm
    cand, lab, cnt, meanS = structured(q)
    stats["cover"] = dict(m29=int((cand & d_in["m29"]).sum()), m29_n=int(d_in["m29"].sum()), m1=int((cand & d_in["m1"]).sum()),
                          m1_n=int(d_in["m1"].sum()), n_contours=int(len(cnt) - 1))
    for ds in STR:
        sm = structured_smat(lab, cnt, meanS, ds)
        conf = conf_from_smat(d_in, sm)
        arms[f"str@{ds:+.1f}"] = P2A.weights(P2A.edgeness(conf), d_in["gw"])
        stats["str_lt_half"][f"{ds:+.1f}"] = int((conf[raw] < 0.5).sum())
        if ds == 0.0:
            keep["str"] = sm
    cells, area, types, w4 = cells_of(arms, stem, valid)
    if stem in CHECK:
        (OUT / "check").mkdir(parents=True, exist_ok=True)
        x = img.astype(np.float64)
        rgb = (255 * np.clip(x / np.percentile(x[valid], 99.5), 0, 1) ** (1 / 2.2)).astype(np.uint8)[..., ::-1]
        mm = np.zeros(rgb.shape, np.uint8)
        mm[d_in["m29"]] = (110, 110, 110)
        mm[d_in["m1"]] = (255, 255, 255)
        tiles = [rgb, mm, P2A.tile_cmap(keep["cal"]), P2A.tile_cmap(keep["str"])]
        labels = [stem, "frozen material: pre-release (grey), released (white)", "s_mat soft-calibrated (dm +2)",
                  "s_mat soft-structured (ds 0)"]
        cv2.imwrite(str(OUT / "check" / f"{stem}.png"), P2A.panel(tiles, labels, 2))
    return dict(stem=stem, types=types, w4=w4, cells=cells, area=area, n_valid=int(valid.sum()), stats=stats)


# ---------------------------------------------------------------- decision: pair bootstrap and interpolation
def interp_hard(R, Hm, r):
    """Hard curve through points in Delta order; lowest harm among segments containing r; else the nearest end
    segment extended linearly."""
    vals = []
    for k in range(len(R) - 1):
        lo, hi = min(R[k], R[k + 1]), max(R[k], R[k + 1])
        if lo <= r <= hi:
            vals.append(min(Hm[k], Hm[k + 1]) if R[k] == R[k + 1] else Hm[k] + (r - R[k]) * (Hm[k + 1] - Hm[k]) / (R[k + 1] - R[k]))
    if vals:
        return min(vals), True
    k = 0 if abs(r - R[0]) <= abs(r - R[-1]) else len(R) - 2
    if R[k] == R[k + 1]:
        return min(Hm[k], Hm[k + 1]), False
    return Hm[k] + (r - R[k]) * (Hm[k + 1] - Hm[k]) / (R[k + 1] - R[k]), False


def pooled(recs, stems, arm, ptype, field):
    w, x = [], []
    for s in stems:
        r = recs[s]
        m = np.array([t == ptype for t in r["types"]])
        w.append(r["w4"][m])
        x.append(r["cells"][arm][field][m, 1].astype(np.float64))
    return np.concatenate(w), np.concatenate(x)


def decide(recs, scopes):
    soft = [f"cal@{d:+.1f}" for d in CAL] + [f"str@{d:+.1f}" for d in STR]
    hard = [f"hard@{d:+.1f}" for d in HARD]
    out = {}
    for sc in ("the42", "the38"):
        st = scopes[sc]
        wi, _ = pooled(recs, st, "frozen", "i", "relI")
        wm, _ = pooled(recs, st, "frozen", "m", "relC")
        rng = np.random.default_rng(0)
        Ii = rng.integers(0, len(wi), (2000, len(wi)))
        Im = rng.integers(0, len(wm), (2000, len(wm)))
        rec_b, harm_b, rec_p, harm_p = {}, {}, {}, {}
        for a in hard + soft + ["frozen"]:
            _, xi = pooled(recs, st, a, "i", "relI")
            _, xm = pooled(recs, st, a, "m", "relC")
            rec_p[a], harm_p[a] = float((wi * xi).sum() / wi.sum()), float((wm * xm).sum() / wm.sum())
            rec_b[a] = (wi * xi)[Ii].sum(1) / wi[Ii].sum(1)
            harm_b[a] = (wm * xm)[Im].sum(1) / wm[Im].sum(1)
        Rh, Hh = [rec_p[a] for a in hard], [harm_p[a] for a in hard]
        rows = {}
        for a in soft:
            ih, inside = interp_hard(Rh, Hh, rec_p[a])
            diffs = np.array([harm_b[a][b] - interp_hard([rec_b[h][b] for h in hard], [harm_b[h][b] for h in hard], rec_b[a][b])[0]
                              for b in range(2000)])
            ci = np.percentile(diffs, [2.5, 97.5]).tolist()
            in_win = abs(rec_p[a] - rec_p["frozen"]) <= 0.03
            rows[a] = dict(recall=rec_p[a], harm=harm_p[a], hard_interp_harm=ih, inside_hard_range=inside, in_window=bool(in_win),
                           diff=harm_p[a] - ih, ci=ci, qualifies=bool(in_win and inside and ci[1] < 0))
        out[sc] = dict(frozen=dict(recall=rec_p["frozen"], harm=harm_p["frozen"]),
                       hard={a: dict(recall=rec_p[a], harm=harm_p[a]) for a in hard}, soft=rows)
    both = [a for a in soft if out["the42"]["soft"][a]["qualifies"] and out["the38"]["soft"][a]["qualifies"]]
    close = lambda a: np.mean([abs(out[sc]["soft"][a]["recall"] - out[sc]["frozen"]["recall"]) for sc in ("the42", "the38")])
    out["qualifying"] = both
    out["adopt"] = min(both, key=close) if both else None
    return out


def plot(dec, path):
    panels = []
    for sc in ("the42", "the38"):
        D = dec[sc]
        pts = [(v["recall"], v["harm"]) for v in D["hard"].values()] + [(v["recall"], v["harm"]) for v in D["soft"].values()]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1 = min(xs) - 0.01, max(xs) + 0.01
        y0, y1 = min(ys) - 0.01, max(ys) + 0.01
        Wd, Ht, m = 900, 700, 80
        img = np.full((Ht, Wd, 3), 255, np.uint8)
        X = lambda x: int(m + (x - x0) / (x1 - x0) * (Wd - 2 * m))
        Y = lambda y: int(Ht - m - (y - y0) / (y1 - y0) * (Ht - 2 * m))
        cv2.rectangle(img, (m, m), (Wd - m, Ht - m), (0, 0, 0), 1)
        for t in np.linspace(x0, x1, 6):
            cv2.putText(img, f"{t:.3f}", (X(t) - 20, Ht - m + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        for t in np.linspace(y0, y1, 6):
            cv2.putText(img, f"{t:.3f}", (10, Y(t) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        fr = D["frozen"]["recall"]
        for r in (fr - 0.03, fr + 0.03):
            if x0 < r < x1:
                cv2.line(img, (X(r), m), (X(r), Ht - m), (200, 200, 200), 1)
        hp = [(X(v["recall"]), Y(v["harm"])) for v in D["hard"].values()]
        cv2.polylines(img, [np.array(hp, np.int32)], False, (0, 0, 0), 2)
        for (k, v), p in zip(D["hard"].items(), hp):
            cv2.circle(img, p, 5, (0, 0, 0), -1)
            cv2.putText(img, k.split("@")[1], (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        for k, v in D["soft"].items():
            col = (200, 90, 0) if k.startswith("cal") else (0, 120, 255)
            p = (X(v["recall"]), Y(v["harm"]))
            cv2.circle(img, p, 6, col, -1 if v["qualifies"] else 2)
            cv2.putText(img, k, (p[0] + 7, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        p = (X(fr), Y(D["frozen"]["harm"]))
        cv2.circle(img, p, 10, (0, 0, 220), 2)
        cv2.putText(img, f"{sc}: recall (x) vs harm with geometry (y), weighted, w < 0.5", (m, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "black: hard curve (Delta); blue: soft-calibrated; orange: soft-structured; red ring: frozen; grey: +-3 pt",
                    (m, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(img)
    cv2.imwrite(str(path), np.concatenate(panels, 1))


def cmd_run(a):
    if not json.loads((OUT / "gate.json").read_text())["ok"]:
        raise SystemExit("hard Delta-0 gate has not passed")
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    stems = [j["stem"] for j in jobs]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(_run_one, stems)}
    split = json.loads(P2A.SPLIT.read_text())["images"]
    split = {r["stem"]: r["split"] for r in split} if isinstance(split, list) else {k: v["split"] for k, v in split.items()}
    val = [s for s in stems if split[s] == "val"]
    scopes = {"the42": [j["stem"] for j in jobs if j["set"] != "draw54"], "the38": [j["stem"] for j in jobs if j["set"] == "draw54"],
              "val": val, "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": stems,
              "train": [s for s in stems if split[s] == "train"]}
    arms = arm_names()
    res = dict(scope_n={k: len(v) for k, v in scopes.items()})
    # sanity / calibration statistics
    def stat(st):
        S = [recs[s]["stats"] for s in st]
        nraw = sum(x["n_raw"] for x in S)
        cov = {k: sum(x["cover"][k] for x in S) for k in ("m29", "m29_n", "m1", "m1_n", "n_contours")}
        return dict(frozen_keep_share=sum(x["frozen_kept"] for x in S) / nraw,
                    frozen_subtracted_share=1 - sum(x["frozen_kept"] for x in S) / nraw,
                    cal_mean_conf={dm: sum(x["cal_conf_sum"][dm] for x in S) / nraw for dm in S[0]["cal_conf_sum"]},
                    str_conf_lt_half={ds: sum(x["str_lt_half"][ds] for x in S) / nraw for ds in S[0]["str_lt_half"]},
                    cover_pre=cov["m29"] / cov["m29_n"], cover_released=cov["m1"] / cov["m1_n"], n_contours=cov["n_contours"],
                    hard_pre_px={d: sum(x["hard_pre_px"][d] for x in S) for d in S[0]["hard_pre_px"]})
    res["stats"] = dict(all80=stat(stems), check=stat(CHECK))
    # step 4 relaxed area on the check images
    res["check_relaxed_area"] = {a_: dict(pooled=sum(recs[s]["area"][a_] for s in CHECK) / sum(recs[s]["n_valid"] for s in CHECK),
                                          **{s: recs[s]["area"][a_] / recs[s]["n_valid"] for s in CHECK}) for a_ in arms}
    # step 5 tables
    res["scopes"] = {k: P2A.scope(recs, v, arms) for k, v in scopes.items()}
    res["hard0_equals_frozen_cells"] = all(np.array_equal(recs[s]["cells"]["hard@+0.0"][f], recs[s]["cells"]["frozen"][f])
                                           for s in stems for f in ("relI", "relC", "cI", "cC"))
    res["decision"] = decide(recs, scopes)
    plot(res["decision"], OUT / "recall_harm.png")
    res["outputs_sha256"] = {p.name: sha(p) for p in sorted((OUT / "check").glob("*.png"))} | {"recall_harm.png": sha(OUT / "recall_harm.png")}
    res["inputs"] = dict(gate_sha256=sha(OUT / "gate.json"), zones_sha256=sha(C.OUT / "cbase_p1b" / "zones.json"))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(stats=res["stats"], hard0=res["hard0_equals_frozen_cells"], qualifying=res["decision"]["qualifying"],
                          adopt=res["decision"]["adopt"]), indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "run"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dict(gate=cmd_gate, run=cmd_run)[a.cmd](a)


if __name__ == "__main__":
    main()
