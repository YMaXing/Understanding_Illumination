#!/usr/bin/env python3
"""Continuous base detector, Phase 1, steps 1-4 (METRICS.md "Continuous base edge detector, Phase 1"). Edges env:

    env -u PYTHONPATH uv run --project edges python illumination_edge/cbase_p1.py      # after cbase_p1_frozen.py

Step 1 exact k; step 2 dense maps (edges/continuous_base.py) and tau; step 3 s_E, R_i = s_E (1 - G) and the Phase 1
weight; step 4 the few-image check (noise floor, transition widths at registered i-pair sites, peak s at the named
pairs, panels). Reads outputs/cbase_p1/frozen/aux (the frozen side) and metrics/annotations; writes only under
outputs/cbase_p1/.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edges import continuous_base as CB          # noqa: E402
from edges.canny_edges import load_tiff, smooth_and_gradient   # noqa: E402

OUT = HERE / "outputs" / "cbase_p1"
AUX = OUT / "frozen" / "aux"
IMG_DIR = ROOT / "image_data" / "depth_and_surface_normal_edges"
ANN = ROOT / "metrics" / "annotations"
STEMS = ["taiwei_cui_084", "taiwei_cui_070", "taiwei_cui_075"]
W_MIN, BG_PX, STEP_U, EXT = 0.05, 20.0, 0.25, 15.0
MAPS = ("sobel_fine", "sobel_max", "dc", "step_soft")
VARIANTS = ("sobel_fine", "sobel_max", "step_soft")
SEAMS = {"taiwei_cui_075": ["t=1794171590032", "t=1794171588342", "t=1794166135247"]}
FAILS = {"taiwei_cui_070": ["t=1794176887209"], "taiwei_cui_075": ["t=1794166338440", "t=1794166046021"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def phase1_weight(R_i, w_geom):
    """T(R_i) = 1 - (1 - w_min) R_i (gamma 1), then clip(min(T, w_geom), w_min, 1): the exporter's own op order."""
    wi = (1 - (1 - W_MIN) * R_i.astype(np.float32)).astype(np.float32)
    return np.clip(np.minimum(w_geom, wi), W_MIN, 1).astype(np.float32)


# ---------------------------------------------------------------- profiles
def line(p, ext):
    A = np.array([p["A"]["y"], p["A"]["x"]], float)
    B = np.array([p["B"]["y"], p["B"]["x"]], float)
    Ls = float(np.linalg.norm(B - A))
    e, M = (B - A) / Ls, (A + B) / 2
    u = np.arange(-(Ls / 2 + ext), Ls / 2 + ext + 1e-9, STEP_U)
    pts = M[None] + u[:, None] * e[None]
    return u, pts, Ls


def sample(img, pts, order=1):
    return ndi.map_coordinates(img.astype(np.float64), [pts[:, 0], pts[:, 1]], order=order, mode="nearest")


def rise_width(Ls1, p):
    u, pts, Ls = line(p, 0.0)
    g = np.abs(np.diff(sample(Ls1, pts)))
    if g.sum() <= 0:
        return float("nan")
    c = np.concatenate([[0], np.cumsum(g)]) / g.sum()
    return float(np.interp(0.9, c, u) - np.interp(0.1, c, u))


def rise_width_v2(Ls1, p):
    """Amendment 1: 10-90 % level crossings of the running maximum of S1 from the dark plateau to the lit one.
    Returns (rise px, delta log units)."""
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
    u10 = u[np.argmax(c >= a + 0.1 * dlt)]
    u90 = u[np.argmax(c >= a + 0.9 * dlt)]
    return float(u90 - u10), dlt


def fwhm(w, p):
    u, pts, Ls = line(p, EXT)
    q = 1 - sample(w, pts)
    seg = np.abs(u) <= Ls / 2 + 1e-9
    i0 = int(np.flatnonzero(seg)[np.argmax(q[seg])])
    pk = float(q[i0])
    if pk < 0.05:
        return dict(peak=round(pk, 4), fwhm=None, note="no transition")
    l = r = i0
    while l > 0 and q[l - 1] >= pk / 2:
        l -= 1
    while r < len(q) - 1 and q[r + 1] >= pk / 2:
        r += 1
    width = (r - l + 1) * STEP_U
    cens = l == 0 or r == len(q) - 1
    return dict(peak=round(pk, 4), fwhm=round(width, 2), note=">=" if cens else "")


# ---------------------------------------------------------------- panels
CMAP = np.array([[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383],
                 [0.993, 0.906, 0.144]])          # viridis anchors


def cmap(x):
    x = np.clip(x, 0, 1) * (len(CMAP) - 1)
    i = np.minimum(x.astype(int), len(CMAP) - 2)
    f = (x - i)[..., None]
    return (255 * (CMAP[i] * (1 - f) + CMAP[i + 1] * f)).astype(np.uint8)


def grey(x, lo=0.0, hi=1.0):
    v = (255 * np.clip((x - lo) / (hi - lo), 0, 1)).astype(np.uint8)
    return np.repeat(v[..., None], 3, -1)


def tone(img, valid):
    x = img.astype(np.float64)
    x = x / np.percentile(x[valid], 99.5)
    return (255 * np.clip(x, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def panel(tiles, labels, ncol):
    H, W = tiles[0].shape[:2]
    pad = 22
    rows = (len(tiles) + ncol - 1) // ncol
    canvas = Image.new("RGB", (ncol * W, rows * (H + pad)), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        r, c = divmod(k, ncol)
        canvas.paste(Image.fromarray(t), (c * W, r * (H + pad) + pad))
        d.text((c * W + 4, r * (H + pad) + 4), lab, fill=(0, 0, 0))
    return canvas


def draw_pairs(rgb, plist):
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for p, col in plist:
        d.line([(p["A"]["x"], p["A"]["y"]), (p["B"]["x"], p["B"]["y"])], fill=col, width=2)
    return np.asarray(im)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "maps").mkdir(exist_ok=True)
    (OUT / "panels").mkdir(exist_ok=True)
    res = dict(k={}, gates={}, inputs={})

    # step 1
    for s in CB.SIGMAS:
        k = CB.exact_k(s)
        res["k"][str(int(s))] = dict(k_exact=k, k_asymptotic=CB.k_asymptotic(s), asym_over_exact=CB.k_asymptotic(s) / k,
                                     k_continuous_phi=CB.k_continuous(s), half_step_reads=CB.step_peak(s, 0.5) / k,
                                     diagonal_over_exact=CB.step_peak(s, 1.0, True) / k)
    # step 2: maps without tau, then tau
    data = {}
    for st in STEMS:
        img, _ = load_tiff(IMG_DIR / f"{st}.tif")
        L, valid = CB.luma_log(img)
        m = CB.maps(L, valid)
        ax = np.load(AUX / f"{st}.npz")
        bg = valid & (ax["d_bg"] >= BG_PX)
        data[st] = dict(img=img, L=L, valid=valid, m=m, ax={k: ax[k] for k in ax.files}, bg=bg)
        res["inputs"][st] = dict(image_sha256=sha(IMG_DIR / f"{st}.tif"), aux_sha256=sha(AUX / f"{st}.npz"),
                                 n_valid=int(valid.sum()), n_bg=int(bg.sum()), n_zero_gradient=int(m["n_zero"]))
    pooled = np.concatenate([d["m"]["sobel_fine"][d["bg"]] for d in data.values()])
    tau = float(np.percentile(pooled, 90))
    res["tau"] = tau
    res["tau_per_image_p90"] = {st: float(np.percentile(d["m"]["sobel_fine"][d["bg"]], 90)) for st, d in data.items()}

    # step 3
    for st, d in data.items():
        m, ax = d["m"], d["ax"]
        m["step_soft"] = np.where(d["valid"], m["dc"] * np.tanh(m["sobel_fine"] / tau), 0).astype(np.float32)
        G = ax["G"].astype(bool)
        d["s"] = {v: CB.logistic(m[v]) for v in VARIANTS}
        d["R"] = {v: (d["s"][v] * (1 - G)).astype(np.float32) for v in VARIANTS}
        d["w"] = {v: phase1_weight(d["R"][v], ax["w_geom"]) for v in VARIANTS}
        d["w"]["frozen"] = ax["w_union"]
        w_chk = phase1_weight(ax["R_frozen"], ax["w_geom"])
        res["gates"][st] = dict(phase1_path_reproduces_frozen_w=bool(np.array_equal(w_chk, ax["w_union"])),
                                max_abs_diff=float(np.abs(w_chk - ax["w_union"]).max()))
        np.savez_compressed(OUT / "maps" / f"{st}.npz", **{k: m[k] for k in MAPS},
                            **{f"s_{v}": d["s"][v] for v in VARIANTS}, **{f"w_{v}": d["w"][v] for v in VARIANTS})
    if not all(g["phase1_path_reproduces_frozen_w"] for g in res["gates"].values()):
        (OUT / "results.json").write_text(json.dumps(res, indent=1))
        raise SystemExit(f"gate 2 failed: {res['gates']}")

    # step 4: noise floor
    nf = {}
    for k in MAPS:
        nf[k] = {st: dict(median=float(np.median(d["m"][k][d["bg"]])), p90=float(np.percentile(d["m"][k][d["bg"]], 90)))
                 for st, d in data.items()}
        allv = np.concatenate([d["m"][k][d["bg"]] for d in data.values()])
        nf[k]["pooled"] = dict(median=float(np.median(allv)), p90=float(np.percentile(allv, 90)))
    res["noise_floor"] = nf
    for v in VARIANTS:   # also: share of background pixels with s > 0.5 (information)
        res.setdefault("bg_share_s_gt_half", {})[v] = {st: float((d["s"][v][d["bg"]] > 0.5).mean()) for st, d in data.items()}

    # step 4: labels
    ann = {st: json.loads((ANN / f"{st}.json").read_text()) for st in STEMS}
    res["labels"] = {st: dict(path=f"metrics/annotations/{st}.json", sha256=sha(ANN / f"{st}.json")) for st in STEMS}
    byid = {st: {p["id"]: p for p in a["pairs"]} for st, a in ann.items()}
    excluded = {i for v in FAILS.values() for i in v}

    # transition sites
    cands = []
    for st, d in data.items():
        Ls1 = smooth_and_gradient(d["L"], d["valid"], 1.0)[0]
        for p in ann[st]["pairs"]:
            if p["type"] != "i" or p["id"] in excluded:
                continue
            u, pts, Ls = line(p, EXT)
            if Ls < 2 or sample(d["ax"]["w_geom"], pts).min() < 0.999:
                continue
            r2, dl = rise_width_v2(Ls1, p)
            cands.append(dict(image=st, id=p["id"], rise=rise_width(Ls1, p), rise_v2=r2, delta=dl, p=p))
    sites = {}
    LN11 = float(np.log(1.1))
    for cls, field, ok0, ok1, key in (
            ("sharp", "rise_v2", lambda c: c["delta"] >= LN11 and c["rise_v2"] <= 3,           # amendment 1
             lambda c: c["delta"] >= LN11 and c["rise_v2"] <= 4, lambda c: c["rise_v2"]),
            ("soft", "rise", lambda c: c["rise"] >= 8, lambda c: c["rise"] >= 6, lambda c: -c["rise"])):
        def pick(ok):
            chosen, per = [], {}
            for c in sorted([c for c in cands if ok(c)], key=lambda c: (key(c), c["image"], c["id"])):
                if per.get(c["image"], 0) >= 2:
                    continue
                mid = np.array([(c["p"]["A"]["y"] + c["p"]["B"]["y"]) / 2, (c["p"]["A"]["x"] + c["p"]["B"]["x"]) / 2])
                if any(o["image"] == c["image"] and np.linalg.norm(mid - o["mid"]) < 30 for o in chosen):
                    continue
                chosen.append(dict(c, mid=mid))
                per[c["image"]] = per.get(c["image"], 0) + 1
                if len(chosen) == 5:
                    break
            return chosen
        ch, relaxed = pick(ok0), False
        if len(ch) < 3:
            ch, relaxed = pick(ok1), True
        rows = []
        for c in ch:
            d = data[c["image"]]
            rows.append(dict(image=c["image"], id=c["id"], A=[c["p"]["A"]["x"], c["p"]["A"]["y"]],
                             B=[c["p"]["B"]["x"], c["p"]["B"]["y"]], rise_px=round(c["rise"], 2),
                             rise_v2_px=round(c["rise_v2"], 2), delta_log=round(c["delta"], 3), selected_by=field,
                             **{v: fwhm(d["w"][v], c["p"]) for v in ("frozen",) + VARIANTS}))
        sites[cls] = dict(relaxed=relaxed, n_candidates=int(sum(bool(ok1(c) if relaxed else ok0(c)) for c in cands)),
                          rows=rows)
    res["n_i_candidates_geometry_free"] = len(cands)
    res["candidate_rises"] = [dict(image=c["image"], id=c["id"], rise=round(c["rise"], 2), rise_v2=round(c["rise_v2"], 2),
                                   delta=round(c["delta"], 3)) for c in cands]
    res["transition"] = sites

    # peaks at the named pairs
    peaks = []
    for group, src in (("manhole seam (m)", SEAMS), ("thin-shadow recall failure (i)", FAILS)):
        for st, ids in src.items():
            d = data[st]
            for i in ids:
                p = byid[st][i]
                u, pts, Ls = line(p, 0.0)
                G = sample(d["ax"]["G"].astype(np.float64), pts, order=0)
                row = dict(group=group, image=st, id=i, type=p["type"], A=[p["A"]["x"], p["A"]["y"]], B=[p["B"]["x"], p["B"]["y"]],
                           gate_on_segment=bool(G.max() > 0),
                           frozen_R=round(float(sample(d["ax"]["R_frozen"], pts).max()), 4))
                for v in VARIANTS:
                    sv = sample(d["s"][v], pts)
                    row[f"s_{v}"] = round(float(sv.max()), 4)
                    row[f"R_{v}"] = round(float((sv * (1 - G)).max()), 4)
                for k in MAPS:
                    row[f"E_{k}"] = round(float(sample(d["m"][k], pts).max()), 4)
                peaks.append(row)
    res["peaks"] = peaks

    # panels
    for st, d in data.items():
        rgb = tone(d["img"], d["valid"])
        marks = [(byid[st][i], (0, 220, 255)) for i in SEAMS.get(st, [])] + [(byid[st][i], (255, 40, 40)) for i in FAILS.get(st, [])]
        marks += [(c["p"], (255, 230, 0)) for c in cands if any(r["id"] == c["id"] for r in sites["sharp"]["rows"]) and c["image"] == st]
        marks += [(c["p"], (60, 255, 60)) for c in cands if any(r["id"] == c["id"] for r in sites["soft"]["rows"]) and c["image"] == st]
        G = d["ax"]["G"].astype(bool)
        gate_tile = rgb.copy() // 3
        gate_tile[G] = (255, 120, 0)
        gate_tile[d["ax"]["illum"].astype(bool)] = (0, 200, 255)
        tiles = [draw_pairs(rgb, marks)] + [cmap(d["m"][k]) for k in MAPS] + \
                [grey(d["w"]["frozen"])] + [grey(d["w"][v]) for v in VARIANTS] + [gate_tile]
        labels = [f"{st} (cyan seams m, red thin-shadow i fails, yellow sharp / green soft sites)"] + \
                 [f"{k} [0, 1] log units" for k in MAPS] + ["w frozen default (h29_h35sb)"] + \
                 [f"w Phase 1, E = {v}" for v in VARIANTS] + ["gate G (orange) and frozen illum (cyan)"]
        panel(tiles, labels, 5).save(OUT / "panels" / f"{st}.png", optimize=True)
    res["outputs_sha256"] = {str(p.relative_to(OUT)): sha(p) for p in sorted((OUT / "panels").glob("*.png"))}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("tau", "gates")}, indent=1))


if __name__ == "__main__":
    main()
