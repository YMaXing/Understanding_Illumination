#!/usr/bin/env python3
"""Failure decomposition of the frozen default h29_h35sb (diagnostic; METRICS.md "Failure decomposition of the frozen
default h29_h35sb"). Log_chromaticity env:

    illumination_edge/run.sh cbase_diag.py [--workers 8]

Per pair of the 80 (registered edge zone): harmed m pairs -> geometry-only / released / gate miss / material silent
(+ overlap), photometry r = |d_perp| / |d|, thin-structure flag; missed i / b pairs -> step miss (blur width, glossy) /
subtracted (r, glossy); panels. Reuses Phase 1 step 6's frozen side and Phase 1b's zones; writes only under
outputs/cbase_diag/.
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
ZON = P2A.ZON
OUT = C.OUT / "cbase_diag"
LAB = C.CODEBASE / "edge_pipeline" / "outputs" / "phase4b" / "labels.json"
P1J = C.OUT / "cbase_p1" / "step56" / "pairs.jsonl"
SPLIT = P2A.SPLIT
REC709 = np.array([0.2126, 0.7152, 0.0722])
RBINS = (("[0,0.1)", 0, 0.1), ("[0.1,0.25)", 0.1, 0.25), ("[0.25,0.5)", 0.25, 0.5), (">=0.5", 0.5, np.inf))
BBINS = (("<=4", -np.inf, 4), ("4-8", 4, 8), ("8-16", 8, 16), (">16", 16, np.inf))
LN11 = float(np.log(1.1))
M_CAUSES = ("geometry-only", "released", "gate miss", "material silent")
IB_CAUSES = ("step miss", "subtracted")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- copies of cbase_p1.line / sample / rise_width_v2 (PIL-free env), unchanged
def line(p, ext, step=0.25):
    A = np.array([p["A"]["y"], p["A"]["x"]], float)
    B = np.array([p["B"]["y"], p["B"]["x"]], float)
    Ls = float(np.linalg.norm(B - A))
    e, M = (B - A) / Ls, (A + B) / 2
    u = np.arange(-(Ls / 2 + ext), Ls / 2 + ext + 1e-9, step)
    return u, M[None] + u[:, None] * e[None], Ls


def sample(img, pts, order=1):
    return ndi.map_coordinates(img.astype(np.float64), [pts[:, 0], pts[:, 1]], order=order, mode="nearest")


def rise_width_v2(Ls1, p):
    u, pts, Ls = line(p, 0.0)
    v = sample(Ls1, pts)
    q = max(1, len(v) // 4)
    a, b = float(np.median(v[:q])), float(np.median(v[-q:]))
    if a > b:
        u, v, a, b = -u[::-1], v[::-1], b, a
    dlt = b - a
    if dlt <= 0:
        return float("nan"), 0.0
    c = np.maximum.accumulate(v)
    return float(u[np.argmax(c >= a + 0.9 * dlt)] - u[np.argmax(c >= a + 0.1 * dlt)]), dlt


def step_L(img):
    x = img.astype(np.float64)
    valid = ~(img >= 0.98 * 65535).any(-1)
    Y = np.tensordot(x, REC709, axes=([2], [0]))
    eps = 1e-3 * float(np.percentile(Y[valid], 99))
    return np.log(np.maximum(Y, 0) + eps), valid


def smooth_masked(L, valid, s):
    """canny_edges.smooth_and_gradient's smoothing: mask-normalised gaussian, mode constant, truncate 4."""
    m = valid.astype(np.float64)
    masked = np.where(valid, L, 0.0)
    bleed = ndi.gaussian_filter(m, s, mode="constant", cval=0.0, truncate=4.0) + np.finfo(np.float64).eps
    return ndi.gaussian_filter(masked, s, mode="constant", cval=0.0, truncate=4.0) / bleed


def band_full(q, shape):
    a = np.array([float(q["a_row"]), float(q["a_col"])])
    b = np.array([float(q["b_row"]), float(q["b_col"])])
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    H, W = shape
    r0, r1 = int(max(np.floor(min(a[0], b[0]) - 1), 0)), int(min(np.ceil(max(a[0], b[0]) + 1), H - 1))
    c0, c1 = int(max(np.floor(min(a[1], b[1]) - 1), 0)), int(min(np.ceil(max(a[1], b[1]) + 1), W - 1))
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    rr, cc = rr.ravel(), cc.ravel()
    t = (rr - a[0]) * u[0] + (cc - a[1]) * u[1]
    tc = np.clip(t, 0, L)
    ok = np.hypot(rr - a[0] - tc * u[0], cc - a[1] - tc * u[1]) <= 1 + 1e-9
    return rr[ok], cc[ok], t[ok], a, u


def patch_mean_log(img, valid_m, row, col, r):
    H, W = valid_m.shape
    r = int(round(r))
    r0, r1 = max(int(round(row)) - r, 0), min(int(round(row)) + r, H - 1)
    c0, c1 = max(int(round(col)) - r, 0), min(int(round(col)) + r, W - 1)
    v = valid_m[r0:r1 + 1, c0:c1 + 1]
    if not v.any():
        return None
    return np.log(np.maximum(img[r0:r1 + 1, c0:c1 + 1][v].astype(np.float64), 1.0)).mean(0)


def rbin(r):
    if r is None or not np.isfinite(r):
        return "undefined"
    return next(n for n, lo, hi in RBINS if lo <= r < hi)


def resp_offsets():
    """Offsets (dy, dx) at which a step pixel alone gives w_I < 0.5 (frozen fall-off and transfer in float32)."""
    out = []
    for dy, dx, g in P2A.offsets():
        w = (1 - (1 - P2A.W_MIN) * np.array([g], np.float32)).astype(np.float32)[0]
        if w < 0.5:
            out.append((dy, dx))
    return out


def one_image(job):
    cv2.setNumThreads(1)
    stem, edge_pos = job
    img = C.load_rgb(S6 / "inputs" / "img" / f"{stem}.tif")
    isd = cv2.imread(str(S6 / "inputs" / "isd" / f"{stem}_isd.tiff"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    d = P2A.load(stem)
    raw, M0, M1 = d["raw"], d["m29"], d["m1"]
    dM0, dM1 = C.dist_to(M0), C.dist_to(M1)
    F = raw & ~(dM1 <= 2.0)
    wI, wU, gw = d["w_illum"], d["w_union"], d["gw"]
    L, valid = step_L(img)
    Ls1 = smooth_masked(L, valid, 1.0)
    G = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 2.0)
    gr, gc = np.gradient(G.astype(np.float64))
    vm = np.all((img > 0) & (img < 65000), -1)
    roff = resp_offsets()
    H, W = raw.shape
    z = np.load(ZON / f"{stem}.npz")
    rr, cc, off, meta = z["rr"], z["cc"], z["off"], json.loads(str(z["meta"]))
    recs = []
    for j, p in enumerate(meta):
        q, t = p["q"], p["t"]
        zr, zc = rr[off[j]:off[j + 1]], cc[off[j]:off[j + 1]]
        ep = edge_pos[t]
        rec = dict(image=stem, t=t, type=p["type"], w4=p["w4"], q=q, edge_pos=ep)
        Iz = bool((wI[zr, zc] < 0.5).any())
        Gz = bool((gw[zr, zc] < 0.5).any())
        Uz = bool((wU[zr, zc] < 0.5).any())
        rec.update(I=Iz, G=Gz, U=Uz)
        # photometry
        mA = patch_mean_log(img, vm, q["a_row"], q["a_col"], q["half_a"])
        mB = patch_mean_log(img, vm, q["b_row"], q["b_col"], q["half_b"])
        r_ = None
        if mA is not None and mB is not None:
            dv = mA - mB
            a = np.array([q["a_row"], q["a_col"]], float)
            b = np.array([q["b_row"], q["b_col"]], float)
            pt = a + ep * (b - a) / max(np.linalg.norm(b - a), 1e-9)
            u = np.array([ndi.map_coordinates(isd[..., c], [[pt[0]], [pt[1]]], order=1, mode="nearest")[0] for c in range(3)])
            u /= max(np.linalg.norm(u), 1e-12)
            nd = float(np.linalg.norm(dv))
            if nd > 0:
                r_ = float(np.linalg.norm(dv - (dv @ u) * u) / nd)
        rec["r"] = r_
        if p["type"] == "m" and Uz:
            if Gz and not Iz:
                cause = "geometry-only"
            else:
                rel = False
                for x_r, x_c in zip(zr[wI[zr, zc] < 0.5], zc[wI[zr, zc] < 0.5]):
                    for dy, dx in roff:
                        y, x = x_r + dy, x_c + dx
                        if 0 <= y < H and 0 <= x < W and F[y, x] and dM0[y, x] <= 2.0:
                            rel = True
                            break
                    if rel:
                        break
                cause = "released" if rel else ("gate miss" if M0[zr, zc].any() else "material silent")
            rec["cause"] = cause
            # thin-structure flag
            br, bc, bt, a, u2 = band_full(q, raw.shape)
            on = raw[br, bc]
            if not on.any():
                rec["thin"] = None
            else:
                br, bc, bt = br[on], bc[on], bt[on]
                proj = gr[br, bc] * u2[0] + gc[br, bc] * u2[1]
                inz = np.abs(bt - ep) <= 2
                if inz.any():
                    sgn, tm = np.sign(proj[inz].sum()), float(bt[inz].mean())
                else:
                    k = int(np.argmin(np.abs(bt - ep)))
                    sgn, tm = np.sign(proj[k]), float(bt[k])
                rec["thin"] = None if sgn == 0 else bool(((np.abs(bt - tm) <= 6) & (np.sign(proj) == -sgn)).any())
        if p["type"] in ("i", "b"):
            rec["rise_v2"], rec["delta"] = rise_width_v2(Ls1, dict(A=dict(y=q["a_row"], x=q["a_col"]), B=dict(y=q["b_row"], x=q["b_col"])))
            if not Iz:
                rz = raw[zr, zc]
                if not rz.any():
                    rec["cause"] = "step miss"
                else:
                    rec["cause"] = "subtracted"
                    rec["subtracted_all_near_M1"] = bool((dM1[zr, zc][rz] <= 2.0).all())
        recs.append(rec)
    return stem, recs


# ---------------------------------------------------------------- aggregation
def tally(rows, all_rows):
    W = sum(r["w4"] for r in all_rows)
    N = len(all_rows)
    return dict(n=len(rows), share_u=len(rows) / N if N else None, w=sum(r["w4"] for r in rows),
                share_w=sum(r["w4"] for r in rows) / W if W else None)


def rhist(rows):
    out = {}
    for n in [b[0] for b in RBINS] + ["undefined"]:
        sel = [r for r in rows if rbin(r["r"]) == n]
        W = sum(r["w4"] for r in rows)
        out[n] = dict(n=len(sel), share_u=len(sel) / len(rows) if rows else None,
                      share_w=sum(r["w4"] for r in sel) / W if W else None)
    return out


def blur_bin(r):
    if not (r["delta"] >= LN11) or not np.isfinite(r["rise_v2"]):
        return "not measured"
    return next(n for n, lo, hi in BBINS if lo < r["rise_v2"] <= hi)


def panels(chosen, cause_name, path):
    rows = []
    for r in chosen:
        st, q = r["image"], r["q"]
        img = C.load_rgb(S6 / "inputs" / "img" / f"{st}.tif")
        d = P2A.load(st)
        F = d["raw"] & ~(C.dist_to(d["m1"]) <= 2.0)
        H, W = F.shape
        a = np.array([q["a_row"], q["a_col"]], float)
        b = np.array([q["b_row"], q["b_col"]], float)
        Ls = float(np.linalg.norm(b - a))
        side = int(max(64, 4 * Ls))
        m = (a + b) / 2
        r0, c0 = int(np.clip(round(m[0] - side / 2), 0, max(H - side, 0))), int(np.clip(round(m[1] - side / 2), 0, max(W - side, 0)))
        r1, c1 = min(r0 + side, H), min(c0 + side, W)
        valid = ~(img >= 0.98 * 65535).any(-1)
        x = img.astype(np.float64)
        rgb = (255 * np.clip(x / np.percentile(x[valid], 99.5), 0, 1) ** (1 / 2.2)).astype(np.uint8)[..., ::-1]
        crop = lambda t_: cv2.resize(np.ascontiguousarray(t_[r0:r1, c0:c1]), (256, 256), interpolation=cv2.INTER_NEAREST)
        sy, sx = 256 / (r1 - r0), 256 / (c1 - c0)
        P = lambda pt: (int((pt[1] - c0 + 0.5) * sx), int((pt[0] - r0 + 0.5) * sy))
        t1 = crop(rgb).copy()
        zr, zc, _, _ = __import__("validation").band(q, (H, W), r["edge_pos"])
        for y, x_ in zip(zr, zc):
            if r0 <= y < r1 and c0 <= x_ < c1:
                cv2.rectangle(t1, P((y - 0.5, x_ - 0.5)), P((y + 0.5, x_ + 0.5)), (255, 255, 0), 1)
        cv2.line(t1, P(a), P(b), (0, 255, 255), 1)
        cv2.circle(t1, P(a), 4, (0, 0, 255), -1)
        cv2.circle(t1, P(b), 4, (0, 255, 0), -1)
        rs = np.zeros(rgb.shape, np.uint8)
        rs[d["raw"]] = (255, 255, 255)
        rs[F] = (255, 255, 0)
        mt = np.zeros(rgb.shape, np.uint8)
        mt[d["m29"]] = (110, 110, 110)
        mt[d["m1"]] = (255, 255, 255)
        wt = cv2.cvtColor((255 * np.clip(d["w_union"], 0, 1)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        row = np.concatenate([t1, crop(rs), crop(mt), crop(wt)], 1)
        lab = np.full((22, row.shape[1], 3), 255, np.uint8)
        rtxt = "none" if r["r"] is None else f"{r['r']:.2f}"
        cv2.putText(lab, f"{st}  t={r['t']}  {r['set']}  w4={r['w4']:.2f}  r={rtxt}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([lab, row], 0))
    head = np.full((26, 1024, 3), 255, np.uint8)
    cv2.putText(head, f"{cause_name}: image+pair (zone cyan) | raw step (white), final illum (cyan) | material M0 grey, M1 white | final w",
                (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    if not rows:
        cv2.putText(head, "  (no pairs)", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate([head] + rows, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = json.loads((S6 / "frozen_gates.json").read_text())["jobs"]
    setof = {j["stem"]: ("the38" if j["set"] == "draw54" else "the42") for j in jobs}
    lab = {r["stem"]: {str(p["t"]): float(p["edge_pos"]) for p in r["v11"]} for r in json.loads(LAB.read_text())["images"]}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        allr = [x for _, rs in ex.map(one_image, [(j["stem"], lab[j["stem"]]) for j in jobs]) for x in rs]
    split = json.loads(SPLIT.read_text())["images"]
    glossy = {r["stem"]: bool(r.get("glossy_pool")) for r in split}
    for r in allr:
        r["set"], r["glossy"] = setof[r["image"]], glossy[r["image"]]
    # gates
    p1 = {}
    for ln in P1J.read_text().splitlines():
        x = json.loads(ln)
        if x["type"] == "i":
            p1[(x["image"], x["id"][2:] if x["id"].startswith("t=") else x["id"])] = x["rise_v2"]
    rise_bad = 0
    for r in allr:
        if r["type"] == "i":
            v = p1[(r["image"], r["t"])]
            a_, b_ = r["rise_v2"], v
            if not ((np.isnan(a_) and np.isnan(b_)) or (np.isfinite(a_) and np.isfinite(b_) and abs(a_ - b_) <= 1e-6)):
                rise_bad += 1
    res = dict(gates=dict(rise_v2_mismatch_i=rise_bad, n_i=sum(r["type"] == "i" for r in allr),
                          harmed_eq_G_or_I=all(r["U"] == (r["G"] or r["I"]) for r in allr if r["type"] == "m"),
                          subtracted_all_near_M1=all(r.get("subtracted_all_near_M1", True) for r in allr)))
    res["sets"] = {}
    for sc in ("the42", "the38"):
        R = [r for r in allr if r["set"] == sc]
        allm = [r for r in R if r["type"] == "m"]
        harmed = [r for r in allm if r["U"]]
        S = dict(m=dict(all=tally(allm, allm), harmed=tally(harmed, allm),
                        overlap=tally([r for r in harmed if r["G"] and r["I"]], allm),
                        causes={c: tally([r for r in harmed if r["cause"] == c], allm) for c in M_CAUSES},
                        r_all_m=rhist(allm), r_harmed=rhist(harmed),
                        r_by_cause={c: rhist([r for r in harmed if r["cause"] == c]) for c in M_CAUSES},
                        thin_by_cause={c: dict(n=len(sel), flagged=sum(r["thin"] is True for r in sel),
                                               undefined=sum(r["thin"] is None for r in sel),
                                               share_u=(sum(r["thin"] is True for r in sel) / len(sel)) if sel else None,
                                               share_w=(sum(r["w4"] for r in sel if r["thin"] is True) / sum(r["w4"] for r in sel)) if sel else None)
                                       for c in M_CAUSES for sel in [[r for r in harmed if r["cause"] == c]]}))
        for pt in ("i", "b"):
            allp = [r for r in R if r["type"] == pt]
            missed = [r for r in allp if not r["I"]]
            sm = [r for r in missed if r["cause"] == "step miss"]
            sb = [r for r in missed if r["cause"] == "subtracted"]
            S[pt] = dict(all=tally(allp, allp), missed=tally(missed, allp),
                         causes={c: tally([r for r in missed if r["cause"] == c], allp) for c in IB_CAUSES},
                         step_miss_by_blur={b: tally([r for r in sm if blur_bin(r) == b], allp) for b in [x[0] for x in BBINS] + ["not measured"]},
                         step_miss_by_glossy={str(g): tally([r for r in sm if r["glossy"] == g], allp) for g in (True, False)},
                         subtracted_by_r={b: tally([r for r in sb if rbin(r["r"]) == b], allp) for b in [x[0] for x in RBINS] + ["undefined"]},
                         subtracted_by_glossy={str(g): tally([r for r in sb if r["glossy"] == g], allp) for g in (True, False)},
                         all_by_glossy={str(g): tally([r for r in allp if r["glossy"] == g], allp) for g in (True, False)})
        res["sets"][sc] = S
    # panels
    (OUT / "panels").mkdir(parents=True, exist_ok=True)
    key = lambda r: (-r["w4"], r["image"], r["t"])
    sel = {f"m_{c}": sorted([r for r in allr if r["type"] == "m" and r["U"] and r["cause"] == c], key=key)[:5] for c in M_CAUSES}
    for pt in ("i", "b"):
        for c in IB_CAUSES:
            sel[f"{pt}_{c}"] = sorted([r for r in allr if r["type"] == pt and not r["I"] and r["cause"] == c], key=key)[:5]
    res["panel_pairs"] = {k: [dict(image=r["image"], t=r["t"], set=r["set"], w4=r["w4"], r=r["r"]) for r in v] for k, v in sel.items()}
    for k, v in sel.items():
        panels(v, k, OUT / "panels" / f"{k.replace(' ', '_')}.png")
    res["outputs_sha256"] = {p.name: sha(p) for p in sorted((OUT / "panels").glob("*.png"))}
    res["inputs"] = dict(labels_sha256=sha(LAB), zones_sha256=sha(C.OUT / "cbase_p1b" / "zones.json"), frozen_gates_sha256=sha(S6 / "frozen_gates.json"))
    with open(OUT / "pairs.jsonl", "w") as f:
        for r in allr:
            f.write(json.dumps({k: v for k, v in r.items() if k != "q"}, default=float) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main()
