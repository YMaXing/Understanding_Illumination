#!/usr/bin/env python3
"""Phase 2a: confidence-weighted material subtraction on the frozen step edges (METRICS.md "Phase 2a").

    illumination_edge/run.sh cbase_p2a.py gate   [--workers 12]   # step 4: binary conf reproduces the frozen default (80)
    illumination_edge/run.sh cbase_p2a.py check                   # step 5: 084 / 070 / 075 panels and relaxed area
    illumination_edge/run.sh cbase_p2a.py pairs  [--workers 12]   # step 6: edge-zone pair metrics, Delta-m sweep

Soft material evidence s_mat = f * max(c, h) from material_edges.detect's D_fine / D_coarse; conf(p) = 1 - max of
s_mat within 2 px on raw step pixels (raw pixels the frozen release rescued keep conf 1); e(x) = max_p conf(p) g(|x - p|)
with the frozen fall-off g; w_I = 1 - 0.95 e; combined w = clip(min(w_geom, w_I), 0.05, 1). Reuses Phase 1 step 6's
frozen runner / exporter / inputs; writes only under outputs/cbase_p2a/.
"""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
S6 = C.OUT / "cbase_p1" / "step6"
ZON = C.OUT / "cbase_p1b" / "zones"
OUT = C.OUT / "cbase_p2a"
SPLIT = C.CODEBASE / "metrics" / "splits" / "split100.json"
W_MIN, R0, SIG = 0.05, 2.0, 1.0
DMS = (-1.0, -0.5, 0.0, 0.5, 1.0)
THR = (0.75, 0.5, 0.25)
CHECK = ["taiwei_cui_084", "taiwei_cui_070", "taiwei_cui_075"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def logistic(z):
    return 0.5 * (1 + np.tanh(np.asarray(z, np.float64) / 2))


def falloff(d):
    """The frozen fall-off, candidates_v2.w_illum's own expression on float32 distances."""
    d = np.asarray(d, np.float32)
    return np.where(d <= R0 + 3 * SIG, np.exp(-np.maximum(d - R0, 0) ** 2 / (2 * SIG ** 2)), 0).astype(np.float32)


def offsets():
    """[(dy, dx, g)] for integer offsets within the cut-off; distances from the frozen dist_to of a single seed."""
    R = int(np.floor(R0 + 3 * SIG))
    seed = np.zeros((2 * R + 1, 2 * R + 1), bool)
    seed[R, R] = True
    d = C.dist_to(seed)
    g = falloff(d)
    return [(dy - R, dx - R, np.float32(g[dy, dx])) for dy in range(2 * R + 1) for dx in range(2 * R + 1) if g[dy, dx] > 0]


OFFS = None


def edgeness(conf_map):
    """e(x) = max over offsets o of g(o) * conf_map(x + o) (zero outside the image)."""
    global OFFS
    if OFFS is None:
        OFFS = offsets()
    H, W = conf_map.shape
    R = int(np.floor(R0 + 3 * SIG))
    pad = np.pad(conf_map.astype(np.float32), R)
    e = np.zeros((H, W), np.float32)
    for dy, dx, g in OFFS:
        np.maximum(e, g * pad[R + dy:R + dy + H, R + dx:R + dx + W], out=e)
    return e


def weights(e, gw):
    wI = (1 - (1 - W_MIN) * e).astype(np.float32)
    return wI, np.clip(np.minimum(gw, wI), W_MIN, 1).astype(np.float32)


DISK2 = (np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2) <= 4).astype(np.uint8)


def s_mat(Df, Dc, valid, dm):
    f = logistic((Df - (2 + dm)) / 0.5)
    c = cv2.dilate(logistic((Dc - (3 + dm)) / 0.5).astype(np.float32), np.ones((7, 7), np.uint8), borderType=cv2.BORDER_REPLICATE)
    h = logistic((Df - (8 + dm)) / 1.0)
    return np.where(valid, f * np.maximum(c, h), 0).astype(np.float32)


def load(stem):
    raw = np.load(S6 / "inputs" / "raw" / f"{stem}.npz")["illum"].astype(bool)
    m1 = np.load(S6 / "runner" / "h29_h35sb" / f"{stem}.npz")["material"].astype(bool)
    m29 = np.load(S6 / "runner" / "h29" / f"{stem}.npz")["material"].astype(bool)
    ax = np.load(S6 / "aux" / f"{stem}.npz")
    ex = np.load(S6 / "export" / "default" / f"{stem}.npz")
    return dict(raw=raw, m1=m1, m29=m29, gw=ax["w_geom"].astype(np.float32), w_illum=ex["w_illum"], w_union=ex["w_union"])


def soft_conf(d, Df, Dc, valid, dm):
    sm = s_mat(Df, Dc, valid, dm)
    conf = 1 - cv2.dilate(sm, DISK2)
    near0 = C.dist_to(d["m29"]) <= 2.0
    near1 = C.dist_to(d["m1"]) <= 2.0
    conf = np.where(d["raw"] & near0 & ~near1, 1.0, conf).astype(np.float32)
    return np.where(d["raw"], conf, 0).astype(np.float32), sm


def step_valid(img):
    return ~(img >= 0.98 * 65535).any(-1)


# ---------------------------------------------------------------- step 4
def _gate_one(stem):
    cv2.setNumThreads(1)
    d = load(stem)
    conf = (d["raw"] & ~(C.dist_to(d["m1"]) <= 2.0)).astype(np.float32)
    wI, w = weights(edgeness(conf), d["gw"])
    return stem, bool(np.array_equal(wI, d["w_illum"])), bool(np.array_equal(w, d["w_union"])), \
        float(np.abs(wI - d["w_illum"]).max()), float(np.abs(w - d["w_union"]).max())


def cmd_gate(a):
    stems = [j["stem"] for j in json.loads((S6 / "frozen_gates.json").read_text())["jobs"]]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(_gate_one, stems))
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(n=len(rows), w_illum_equal=sum(r[1] for r in rows), w_union_equal=sum(r[2] for r in rows),
               max_abs=dict(w_illum=max(r[3] for r in rows), w_union=max(r[4] for r in rows)),
               failed=[r[0] for r in rows if not (r[1] and r[2])], offsets=[(int(a_), int(b_), float(g)) for a_, b_, g in offsets()])
    res["ok"] = not res["failed"]
    (OUT / "gate.json").write_text(json.dumps(res, indent=1))
    print({k: res[k] for k in ("n", "w_illum_equal", "w_union_equal", "max_abs", "failed", "ok")})
    if not res["ok"]:
        raise SystemExit("parity gate failed: stop")


# ---------------------------------------------------------------- step 5
def tile_cmap(x):
    return cv2.applyColorMap((255 * np.clip(x, 0, 1)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)


def tile_grey(x):
    return cv2.cvtColor((255 * np.clip(x, 0, 1)).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def panel(tiles, labels, ncol):
    H, W = tiles[0].shape[:2]
    pad = 24
    rows = (len(tiles) + ncol - 1) // ncol
    cv_ = np.full((rows * (H + pad), ncol * W, 3), 255, np.uint8)
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        r, c = divmod(k, ncol)
        cv_[r * (H + pad) + pad:r * (H + pad) + pad + H, c * W:(c + 1) * W] = t
        cv2.putText(cv_, lab, (c * W + 4, r * (H + pad) + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return cv_


def cmd_check(a):
    (OUT / "check").mkdir(parents=True, exist_ok=True)
    acc = dict(valid=0, p2a=0, frozen=0)
    per = {}
    for st in CHECK:
        img = C.load_rgb(S6 / "inputs" / "img" / f"{st}.tif")
        isd = cv2.imread(str(S6 / "inputs" / "isd" / f"{st}_isd.tiff"), cv2.IMREAD_UNCHANGED)
        d = load(st)
        r = C.ME.detect(img, isd)
        conf, sm = soft_conf(d, r["fine_strength"], r["coarse_strength"], r["valid"], 0.0)
        wI, w = weights(edgeness(conf), d["gw"])
        valid = step_valid(img)
        rp, rf = int(((wI < 0.5) & valid).sum()), int(((d["w_illum"] < 0.5) & valid).sum())
        per[st] = dict(p2a=rp / valid.sum(), frozen=rf / valid.sum(), raw_px=int(d["raw"].sum()),
                       raw_conf_mean=float(conf[d["raw"]].mean()), raw_conf_lt_half=float((conf[d["raw"]] < 0.5).mean()),
                       frozen_kept_share=float((d["raw"] & ~(C.dist_to(d["m1"]) <= 2)).sum() / d["raw"].sum()))
        acc["valid"] += int(valid.sum()); acc["p2a"] += rp; acc["frozen"] += rf
        x = img.astype(np.float64)
        rgb = (255 * np.clip(x / np.percentile(x[valid], 99.5), 0, 1) ** (1 / 2.2)).astype(np.uint8)[..., ::-1]
        ct = (rgb // 4).copy()
        cm = tile_cmap(conf)
        ct[d["raw"]] = cm[d["raw"]]
        diff = w - d["w_union"]
        dt = np.full(w.shape + (3,), 255, np.uint8)
        dt[..., 0] = (255 * (1 - np.clip(-diff, 0, 1))).astype(np.uint8)         # more relaxed than frozen: red
        dt[..., 1] = (255 * (1 - np.clip(np.abs(diff), 0, 1))).astype(np.uint8)
        dt[..., 2] = (255 * (1 - np.clip(diff, 0, 1))).astype(np.uint8)          # less relaxed than frozen: blue
        tiles = [rgb, tile_cmap(sm), ct, tile_grey(w), tile_grey(d["w_union"]), dt]
        labels = [st, "s_mat [0, 1]", "conf on raw step pixels (viridis; dark = not raw)", "w Phase 2a (dm 0)",
                  "w frozen default (h29_h35sb)", "w Phase 2a - w frozen (red: more relaxed, blue: less)"]
        cv2.imwrite(str(OUT / "check" / f"{st}.png"), panel(tiles, labels, 3))
    res = dict(per_image=per, pooled=dict(p2a=acc["p2a"] / acc["valid"], frozen=acc["frozen"] / acc["valid"]),
               panels_sha256={p.name: sha(p) for p in sorted((OUT / "check").glob("*.png"))})
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- step 6
def _pairs_one(stem):
    cv2.setNumThreads(1)
    img = C.load_rgb(S6 / "inputs" / "img" / f"{stem}.tif")
    isd = cv2.imread(str(S6 / "inputs" / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED)
    d = load(stem)
    r = C.ME.detect(img, isd)
    valid = step_valid(img)
    arms = {"frozen": (d["w_illum"].astype(np.float32), d["w_union"].astype(np.float32))}
    for dm in DMS:
        conf, _ = soft_conf(d, r["fine_strength"], r["coarse_strength"], r["valid"], dm)
        arms[f"p2a@{dm:+.1f}"] = weights(edgeness(conf), d["gw"])
    z = np.load(ZON / f"{stem}.npz")
    rr, cc, off, meta = z["rr"], z["cc"], z["off"], json.loads(str(z["meta"]))
    n = len(meta)
    cells, area = {}, {}
    for k, (wI, wC) in arms.items():
        vI, vC = wI[rr, cc].astype(np.float64), wC[rr, cc].astype(np.float64)
        relI, relC = np.zeros((n, 3), bool), np.zeros((n, 3), bool)
        cI, cC = np.zeros(n), np.zeros(n)
        for j in range(n):
            xi, xc = vI[off[j]:off[j + 1]], vC[off[j]:off[j + 1]]
            relI[j] = [bool((xi < t).any()) for t in THR]
            relC[j] = [bool((xc < t).any()) for t in THR]
            cI[j], cC[j] = float(np.mean(1 - xi)), float(np.mean(1 - xc))
        cells[k] = dict(relI=relI, relC=relC, cI=cI, cC=cC)
        area[k] = int(((wI < 0.5) & valid).sum())
    return dict(stem=stem, types=[p["type"] for p in meta], w4=np.array([p["w4"] for p in meta]), cells=cells, area=area,
                n_valid=int(valid.sum()))


def sums(recs, stems, arm, ptype, field, col=None):
    A = np.zeros((len(stems), 2, 2))
    for i, s in enumerate(stems):
        r = recs[s]
        m = np.array([t == ptype for t in r["types"]])
        x = r["cells"][arm][field]
        x = (x[:, col] if col is not None else x)[m].astype(np.float64)
        w = r["w4"][m]
        A[i, 0] = ((w * x).sum(), w.sum())
        A[i, 1] = (x.sum(), m.sum())
    return A


def ratio(A, idx=None):
    if idx is None:
        S = A.sum(0)
        return [float(S[0, 0] / S[0, 1]) if S[0, 1] else None, float(S[1, 0] / S[1, 1]) if S[1, 1] else None]
    S = A[idx].sum(1)
    return S[:, 0, 0] / np.maximum(S[:, 0, 1], 1e-12)


SPEC = {"i": ("i", "relI", "cI"), "b": ("b", "relI", "cI"), "m_geo": ("m", "relC", "cC"), "m_illum": ("m", "relI", "cI")}


def scope(recs, stems, arms):
    idx = np.random.default_rng(0).integers(0, len(stems), (2000, len(stems)))
    out = {}
    for a in arms:
        row = {}
        for nm, (pt, rel, cont) in SPEC.items():
            row[nm] = {}
            for key, field, col in [(f"lt{t}", rel, j) for j, t in enumerate(THR)] + [("cont", cont, None)]:
                A, F = sums(recs, stems, a, pt, field, col), sums(recs, stems, "frozen", pt, field, col)
                v, f = ratio(A), ratio(F)
                ent = dict(w=v[0], u=v[1], d_w=v[0] - f[0], d_u=v[1] - f[1])
                if a != "frozen":
                    ent["ci_d_w"] = np.percentile(ratio(A, idx) - ratio(F, idx), [2.5, 97.5]).tolist()
                row[nm][key] = ent
            row[nm]["n"] = int(sums(recs, stems, a, pt, cont)[:, 1, 1].sum())
        nv = sum(recs[s]["n_valid"] for s in stems)
        row["relaxed_area"] = dict(pooled=sum(recs[s]["area"][a] for s in stems) / nv,
                                   per_image_median=float(np.median([recs[s]["area"][a] / recs[s]["n_valid"] for s in stems])))
        out[a] = row
    return out


def cmd_pairs(a):
    if not json.loads((OUT / "gate.json").read_text())["ok"]:
        raise SystemExit("parity gate has not passed")
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    stems = [j["stem"] for j in jobs]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        recs = {r["stem"]: r for r in ex.map(_pairs_one, stems)}
    split = json.loads(SPLIT.read_text())["images"]
    split = {r["stem"]: r["split"] for r in split} if isinstance(split, list) else {k: v["split"] for k, v in split.items()}
    val = [s for s in stems if split[s] == "val"]
    scopes = {"the42": [j["stem"] for j in jobs if j["set"] != "draw54"], "the38": [j["stem"] for j in jobs if j["set"] == "draw54"],
              "val": val, "val_without_084": [s for s in val if s != "taiwei_cui_084"], "all80": stems,
              "train": [s for s in stems if split[s] == "train"]}
    arms = ["frozen"] + [f"p2a@{dm:+.1f}" for dm in DMS]
    res = dict(scopes={k: scope(recs, v, arms) for k, v in scopes.items()}, scope_n={k: len(v) for k, v in scopes.items()})
    # frozen-arm parity with Phase 1b's frozen arm (same pairs, same read-out)
    p1b = json.loads((C.OUT / "cbase_p1b" / "pairs_results.json").read_text())["scopes"]
    res["frozen_matches_p1b"] = all(abs(res["scopes"][sc]["frozen"][nm][k]["w"] - p1b[sc]["frozen"][nm][k][0]) < 1e-12
                                    for sc in ("the42", "the38") for nm in SPEC for k in ("lt0.75", "lt0.5", "lt0.25", "cont"))
    dec, imp = {}, {}
    for dm in DMS:
        k = f"p2a@{dm:+.1f}"
        per, ip = {}, {}
        for sc in ("the42", "the38"):
            T = res["scopes"][sc][k]
            di, dh = T["i"]["lt0.5"]["d_w"], T["m_geo"]["lt0.5"]["d_w"]
            per[sc] = dict(d_recall=di, d_harm=dh, ok=bool(di >= 0 and dh <= 0.02))
            ci_i, ci_h = T["i"]["lt0.5"]["ci_d_w"], T["m_geo"]["lt0.5"]["ci_d_w"]
            fav = ci_i[0] > 0 or ci_h[1] < 0
            unfav = ci_i[1] < 0 or ci_h[0] > 0
            ip[sc] = dict(ci_recall=ci_i, ci_harm=ci_h, favourable=bool(fav), unfavourable=bool(unfav), improves=bool(fav and not unfav))
        dec[f"{dm:+.1f}"] = dict(per_scope=per, qualifies=all(x["ok"] for x in per.values()),
                                 relaxed_area_80=res["scopes"]["all80"][k]["relaxed_area"]["pooled"])
        imp[f"{dm:+.1f}"] = dict(per_scope=ip, improves_both=all(x["improves"] for x in ip.values()))
    quals = [d for d in dec if dec[d]["qualifies"]]
    chosen = min(quals, key=lambda d: (dec[d]["relaxed_area_80"], abs(float(d)))) if quals else None
    res["decision"] = dict(by_dm=dec, adopt=chosen is not None, dm=chosen)
    res["improvement"] = dict(by_dm=imp, any=any(v["improves_both"] for v in imp.values()))
    res["inputs"] = dict(gate_sha256=sha(OUT / "gate.json"), zones_sha256=sha(C.OUT / "cbase_p1b" / "zones.json"),
                         frozen_gates_sha256=sha(S6 / "frozen_gates.json"))
    (OUT / "pairs_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(frozen_matches_p1b=res["frozen_matches_p1b"], decision=res["decision"],
                          improvement_any=res["improvement"]["any"]), indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("gate", "check", "pairs"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dict(gate=cmd_gate, check=cmd_check, pairs=cmd_pairs)[a.cmd](a)


if __name__ == "__main__":
    main()
