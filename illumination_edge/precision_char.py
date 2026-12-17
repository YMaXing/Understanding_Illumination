#!/usr/bin/env python3
"""Study 3: first-principles characterisation of step - material precision failures (development data only; dev v2
and the 15 former held-out images; no detector change; descriptive, no rule).

    illumination_edge/run.sh precision_char.py cases               # arms, anchors, matched controls -> outputs/precision_char/
    illumination_edge/run.sh precision_char.py compute [--workers 6] # per-image descriptors, trace inputs, contour evidence, crops
    illumination_edge/run.sh precision_char.py trace               # arm B mechanism trace -> walkthrough/precision_char/trace.md
    illumination_edge/run.sh precision_char.py evidence            # evidence-at-the-step diagnostic -> .../evidence.md
    illumination_edge/run.sh precision_char.py update              # round 2: weak pairs into arm A, anchors out of the arms (ids kept)
    illumination_edge/run.sh precision_char.py package             # review pages (dev, 15, 15 subset 40 %) + contact sheets + anchors
    illumination_edge/run.sh precision_char.py merge [CSV ...]     # exported answers + key + harm status -> review_merged.csv
    illumination_edge/run.sh precision_char.py variants [--workers 6]  # item 6 what-if -> walkthrough/precision_char/variants.md

Arms (frozen step - material; desc_dev_frozen / heldout_frozen desc; "confused" = desc failure == "precision", i.e. an m
pair the step detector calls illumination; harmful = the weight-rule harm (harm_weight), latent = confused but not
harmful, i.e. covered by geometry):
  A colour-blind       confused m pairs with det_class "no chroma evidence" (pair D < 2), any primary class
  B chromatic misses   confused m pairs with det_class "evidence present" (pair D >= 4), any primary class
  (confused m pairs with "weak evidence", 2 <= D < 4, are in neither arm unless they are anchors.)
Anchors (always included, whatever their confusion status; identified from the Mapillary classes and descriptors):
  076 white paint / asphalt: the m pairs labelled Road / Lane Marking - General; 076 signal-box frame: the Junction Box /
  Junction Box m pairs (lightness-like and chromatic, some with a groove); 080 1794167608397 (green / dry-yellow grass);
  080 tiled wall: the Wall / Wall lightness-like m pairs.
Controls: for every case, one i pair from the same image and the same |dpar| bin (0-1, 1-2, 2-3, 3-4, > 4), drawn
without replacement (seed 0); if the bin is used up, the i pair of the same image with the nearest |dpar|; if the
image has no i pair left, the case is unmatched (counted in the report).
Review order: the 10 dev images (discovery) and the 15 (confirmation) are separate pages; within each, cases and
controls are shuffled (seed 0) and unlabelled (review ids R-dev-001 ... / R-15-001 ...). The arm / control key is
written to outputs/precision_char/key.json, never into the pages.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PJ  # noqa: E402  (data roots: project_paths.py; PP is another module here)

import argparse
import base64
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import common as C
import study1b_cues as S1
import walkthrough as W

HERE = Path(__file__).resolve().parent
OUT = C.OUT / "precision_char"
DOC = HERE / "walkthrough" / "precision_char"
LO, HI, ALPHA, FLOOR = W.LO, W.HI, W.ALPHA, W.FLOOR
DBINS = S1.DBINS
SETS = (("dev", HERE / "walkthrough" / "desc_dev_frozen.json"), ("heldout", HERE / "heldout_frozen" / "desc_heldout.json"))
GLOSSY = "taiwei_cui_084"


def dbin(x):
    for k, (lo, hi) in enumerate(DBINS):
        if lo <= abs(x) < hi:
            return k
    return len(DBINS) - 1


def load_desc():
    R = []
    for s, f in SETS:
        for r in json.loads(f.read_text())["recs"]:
            r = dict(r)
            r["set"], r["t"] = s, str(r["t"])
            R.append(r)
    return R


# ---------------------------------------------------------------- cases
def cmd_cases(a):
    OUT.mkdir(parents=True, exist_ok=True)
    R = load_desc()
    m2f = json.loads((C.OUT / "models" / "mask2former" / "pair_cues.json").read_text())["pairs"]
    conf = lambda r: r["type"] == "m" and r.get("failure") == "precision"
    cases = {}
    for r in R:
        if conf(r) and r["det_class"] == "no chroma evidence":
            cases[r["t"]] = dict(arm="A")
        elif conf(r) and r["det_class"] == "evidence present":
            cases[r["t"]] = dict(arm="B")
    anchors = []
    for r in R:
        if r["type"] != "m":
            continue
        la, lb = m2f.get(r["t"], {}).get("m2f_label_a"), m2f.get(r["t"], {}).get("m2f_label_b")
        lab = {la, lb}
        tag = None
        if r["image"] == "taiwei_cui_076" and lab == {"Road", "Lane Marking - General"}:
            tag = "076 white paint / asphalt"
        elif r["image"] == "taiwei_cui_076" and lab == {"Junction Box"}:
            tag = "076 signal-box frame"
        elif r["t"] == "1794167608397":
            tag = "080 yellow / green grass"
        elif r["image"] == "taiwei_cui_080" and lab == {"Wall"} and r["angle_class"] == "lightness-like":
            tag = "080 tiled wall (lightness-like)"
        if tag:
            anchors.append(r["t"])
            c = cases.setdefault(r["t"], dict(arm="anchor only"))
            c["anchor"] = tag
            c["confused"] = conf(r)
    # matched i controls
    rng = np.random.default_rng(0)
    byimg = {}
    for r in R:
        if r["type"] == "i":
            byimg.setdefault((r["set"], r["image"]), []).append(r)
    D = {r["t"]: r for r in R}
    used, unmatched, controls = set(), [], {}
    order = sorted(cases, key=lambda t: (D[t]["set"], D[t]["image"], t))
    for t in [order[i] for i in rng.permutation(len(order))]:
        r = D[t]
        pool = [x for x in byimg.get((r["set"], r["image"]), []) if x["t"] not in used]
        same = [x for x in pool if dbin(x["dpar"]) == dbin(r["dpar"])]
        if same:
            c = same[rng.integers(len(same))]
            how = "same bin"
        elif pool:
            c = min(pool, key=lambda x: (abs(abs(x["dpar"]) - abs(r["dpar"])), x["t"]))
            how = "nearest |dpar|"
        else:
            unmatched.append(t)
            continue
        used.add(c["t"])
        controls[c["t"]] = dict(arm="control", matched_to=t, match=how)
    items = {**cases, **controls}
    # review ids: per set, shuffled (seed 0)
    key = {}
    for s in ("dev", "heldout"):
        ts = sorted(t for t in items if D[t]["set"] == s)
        perm = np.random.default_rng(0).permutation(len(ts))
        for k, j in enumerate(perm):
            t = ts[j]
            rid = f"R-{'dev' if s == 'dev' else '15'}-{k + 1:03d}"
            key[rid] = dict(t=t, set=s, image=D[t]["image"], type=D[t]["type"], **items[t])
    (OUT / "key.json").write_text(json.dumps(dict(key=key, unmatched=unmatched), indent=1))
    from collections import Counter
    print("items", len(key), Counter((v["set"], v["arm"]) for v in key.values()))
    print("anchors", len(anchors), Counter(cases[t]["anchor"] for t in anchors))
    print("controls by match", Counter(v["match"] for v in controls.values()), "unmatched", len(unmatched))


def cmd_update(a):
    """Round 2 (owner, 2026-11-13). Existing review ids and their pairs are kept (answers already saved in the pages'
    storage stay attached to the same items):
    - the 45 confused weak-evidence pairs (2 <= pair D < 4) join arm A with weak = True, each with a matched i control
      (same procedure, from i pairs not yet used); new ids continue the numbering of their set;
    - anchors get arm "anchor" (excluded from all arm counts and shares); arm_base keeps the arm they would have had;
    - page order: the previous order, with the new items inserted at seeded random positions (seed 0).
    The previous key is kept as key_v1.json."""
    K = json.loads((OUT / "key.json").read_text())
    if K.get("version") == 2:
        raise SystemExit("key.json is already version 2")
    (OUT / "key_v1.json").write_text(json.dumps(K, indent=1))
    key = K["key"]
    R = load_desc()
    D = {r["t"]: r for r in R}
    conf = lambda r: r["type"] == "m" and r.get("failure") == "precision"
    base_arm = lambda r: ("A" if r["det_class"] == "no chroma evidence" else "B" if r["det_class"] == "evidence present" else "A (weak)") if conf(r) else "not confused"
    have = {v["t"] for v in key.values()}
    for v in key.values():
        if v.get("anchor"):
            v["arm_base"] = base_arm(D[v["t"]])
            v["arm"] = "anchor"
        elif v["arm"] == "A":
            v["weak"] = False
    new = [r for r in R if conf(r) and r["det_class"] == "weak evidence" and r["t"] not in have]
    rng = np.random.default_rng(0)
    used = {v["t"] for v in key.values() if v["arm"] == "control"}
    byimg = {}
    for r in R:
        if r["type"] == "i":
            byimg.setdefault((r["set"], r["image"]), []).append(r)
    add, unmatched = {}, list(K.get("unmatched", []))
    for r in [new[i] for i in rng.permutation(len(new))]:
        add[r["t"]] = dict(arm="A", weak=True)
        pool = [x for x in byimg.get((r["set"], r["image"]), []) if x["t"] not in used and x["t"] not in have]
        same = [x for x in pool if dbin(x["dpar"]) == dbin(r["dpar"])]
        if same:
            c, how = same[rng.integers(len(same))], "same bin"
        elif pool:
            c, how = min(pool, key=lambda x: (abs(abs(x["dpar"]) - abs(r["dpar"])), x["t"])), "nearest |dpar|"
        else:
            unmatched.append(r["t"])
            continue
        used.add(c["t"])
        add[c["t"]] = dict(arm="control", matched_to=r["t"], match=how)
    order = {}
    for s in ("dev", "heldout"):
        tag = "dev" if s == "dev" else "15"
        old = sorted((k for k, v in key.items() if v["set"] == s), key=lambda k: int(k.split("-")[-1]))
        n0 = len(old)
        nw = sorted(t for t in add if D[t]["set"] == s)
        nw = [nw[i] for i in rng.permutation(len(nw))]
        ids = []
        for j, t in enumerate(nw):
            rid = f"R-{tag}-{n0 + j + 1:03d}"
            key[rid] = dict(t=t, set=s, image=D[t]["image"], type=D[t]["type"], **add[t])
            ids.append(rid)
        seq = list(old)
        for rid in ids:
            seq.insert(int(rng.integers(len(seq) + 1)), rid)
        order[s] = seq
    K.update(version=2, key=key, unmatched=unmatched, order=order)
    (OUT / "key.json").write_text(json.dumps(K, indent=1))
    from collections import Counter
    print("items", len(key), Counter((v["set"], v["arm"], v.get("weak", "")) for v in key.values()))
    print("added", len(add), "unmatched total", len(unmatched))


# ---------------------------------------------------------------- per-image compute
def _image(job):
    cv2.setNumThreads(1)
    import importance as IM
    s, stem, need = job
    cfg = W.set_config(s)
    desc = {str(r["t"]): r for r in json.loads(dict(SETS)[s].read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    I = img.astype(np.float64)
    lp = C.log_rgb(img).astype(np.float64)
    isd = C.unit(cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED).astype(np.float64))
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    il = det["illum"].astype(bool)
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    fine, coarse = me["fine"].astype(np.float32), me["coarse"].astype(np.float32)
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    fcand, ccand, final = sp["fcand"].astype(bool), sp["ccand"].astype(bool), sp["final"].astype(bool)
    edt_fcand = C.dist_to(fcand)
    edt_final = C.dist_to(final)
    Lraw = W.load_probe(stem, (H, Wd))["L"].astype(np.float64)
    noise = C.ME.estimate_noise(img)
    nv = sum((g * np.maximum(I[..., c], 1) + r2) / np.maximum(I[..., c], 1) ** 2 for c, (g, r2) in enumerate(noise)) / 9
    # ---- contour evidence (item 4): every step - material pixel, both sides along the L2 normal at 3-6 px
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)
    gy, gx = np.gradient(L2)
    rr, cc = np.nonzero(il)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    side = {}
    for sg in (1, -1):
        acc = 0
        for d in (3, 4, 5, 6):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sg * d * ny, cc + sg * d * nx], order=1, mode="nearest") for k in range(3)], 1)
        side[sg] = acc / 4
    dd = side[1] - side[-1]
    u = isd[rr, cc]
    par = (dd * u).sum(1)
    perp = np.sqrt(np.maximum((dd * dd).sum(1) - par ** 2, 0))
    Dpx = np.maximum(perp - ALPHA * np.abs(par), 0) / FLOOR
    lab, n = ndi.label(il, structure=np.ones((3, 3)))
    cid = lab[rr, cc]
    cmed = np.zeros(n + 1)
    clen = np.bincount(cid, minlength=n + 1)
    order = np.argsort(cid, kind="stable")
    bounds = np.searchsorted(cid[order], np.arange(n + 2))
    for k in range(1, n + 1):
        v = Dpx[order[bounds[k]:bounds[k + 1]]]
        cmed[k] = float(np.median(v)) if len(v) else np.nan
    tree = cKDTree(np.stack([rr, cc], 1)) if len(rr) else None
    zg = np.load(Path(cfg["geom"]) / f"{stem}.npz")
    Dn, nhat, nval = zg["D"].astype(np.float64), zg["n_hat"].astype(np.float64), zg["normal_valid"].astype(bool)
    Hn, Wn = Dn.shape
    out = {}
    tone = C.tone(img) if need else None
    cropdir = OUT / "review" / "crops"
    cropdir.mkdir(parents=True, exist_ok=True)
    for t, q in pairs.items():
        r = desc[t]
        a_, b_, Lseg, uu = W.geo(q)
        te = float(r["edge_pos"]) if r.get("edge_pos") is not None else Lseg / 2
        ep = a_ + te * uu
        o = {}
        # contour evidence of the step - material contour at the located edge
        if tree is not None:
            dist, j = tree.query(ep)
            link = "at edge" if dist <= 3 else None
            if link is None:
                # fallback: the step - material pixel on the A-B segment (1.5 px band) nearest the located edge along t
                br, bc, bt, _ = W.band_pixels(q, (H, Wd), tol=1.5)
                on = il[br, bc]
                if on.any():
                    kk = int(np.argmin(np.abs(bt[on] - te)))
                    dist, j = tree.query([br[on][kk], bc[on][kk]])
                    dist, link = float(abs(bt[on][kk] - te)), "on segment"
            if link is not None:
                k = int(cid[j])
                o.update(ev_contour_D=float(cmed[k]), ev_contour_len=int(clen[k]), ev_local_D=float(Dpx[j]), ev_dist=float(dist), ev_link=link)
                o["step_fine"], o["step_coarse"] = float(fine[rr[j], cc[j]]), float(coarse[rr[j], cc[j]])
        # trace inputs
        er, ec = float(ep[0]), float(ep[1])
        o["nms_disp_px"] = float(W.samp(edt_fcand, [er], [ec])[0])
        o["final_dist_px"] = float(W.samp(edt_final, [er], [ec])[0])
        zr, zc, zt, _ = W.band_pixels(q, (H, Wd), tol=1.0)
        zs = np.abs(zt - te) <= 2
        zm = np.zeros((H, Wd), bool)
        zm[zr[zs], zc[zs]] = True
        zd = cv2.dilate(zm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        o["coarse_cand_zone"] = bool((ccand & zd).any())
        # darker side by mean log luminance (mean of the patch log-RGB means, as exported)
        try:
            o["logL_A"] = float(np.mean([float(q["a_logR"]), float(q["a_logG"]), float(q["a_logB"])]))
            o["logL_B"] = float(np.mean([float(q["b_logR"]), float(q["b_logG"]), float(q["b_logB"])]))
        except (KeyError, ValueError):
            o["logL_A"] = o["logL_B"] = None
        # transition width (10-90 %, unsmoothed log luma; study2.pair_widths, for every pair type)
        tt, r1, c1 = W.line_samples(q, 16.0, step=0.25)
        p = W.samp(Lraw, r1, c1)
        gp = np.gradient(p, 0.25)
        near = np.abs(tt - te) <= 3
        o["width"] = None
        if near.any():
            j = int(np.flatnonzero(near)[np.argmax(np.abs(gp[near]))])
            sgn = np.sign(gp[j])
            los = p[max(j - 24, 0):max(j - 12, 1)] if sgn > 0 else p[j + 12:j + 24]
            his = p[j + 12:j + 24] if sgn > 0 else p[max(j - 24, 0):max(j - 12, 1)]
            if len(los) and len(his):
                lo, hi = float(np.median(los)), float(np.median(his))
                if hi - lo >= 0.05:
                    x10, x90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
                    k0 = k1 = j
                    while k0 > 0 and (p[k0] > x10 if sgn > 0 else p[k0] < x90):
                        k0 -= 1
                    while k1 < len(p) - 1 and (p[k1] < x90 if sgn > 0 else p[k1] > x10):
                        k1 += 1
                    o["width"] = float(tt[k1] - tt[k0])
        # texture roughness per patch: sqrt(max(var L - mean noise var, 0)), L = unsmoothed log luma
        for nm, (pr_, pc_), h in (("A", (int(float(q["a_row"])), int(float(q["a_col"]))), int(float(q.get("half_a", q["half"])))),
                                  ("B", (int(float(q["b_row"])), int(float(q["b_col"]))), int(float(q.get("half_b", q["half"]))))):
            sl = (slice(max(pr_ - h, 0), pr_ + h + 1), slice(max(pc_ - h, 0), pc_ + h + 1))
            o[f"rough_{nm}"] = float(np.sqrt(max(Lraw[sl].var() - nv[sl].mean(), 0)))
        # geom_v1_1 depth / normal profile along the extended segment (net resolution, nearest)
        tp = np.arange(-20, Lseg + 20 + 1e-9, 1.0)
        pr2, pc2 = a_[0] + tp * uu[0], a_[1] + tp * uu[1]
        ir = np.clip(np.round(pr2 * Hn / H).astype(int), 0, Hn - 1)
        ic = np.clip(np.round(pc2 * Wn / Wd).astype(int), 0, Wn - 1)
        dv = Dn[ir, ic]
        nA = nhat[ir[20], ic[20]]
        nA = nA / max(np.linalg.norm(nA), 1e-9)
        ang = [float(np.degrees(np.arccos(np.clip((nhat[i, j_] / max(np.linalg.norm(nhat[i, j_]), 1e-9)) @ nA, -1, 1)))) if nval[i, j_] else None
               for i, j_ in zip(ir, ic)]
        o["prof"] = dict(t=tp.tolist(), depth=[float(x) if np.isfinite(x) else None for x in dv], normal_deg=ang, L=float(Lseg), te=te)
        # crops (review items only): context 200 px, close 60 px (x4), pair drawn; no detector output
        if t in need:
            mid = (a_ + b_) / 2
            for nm, S, sc in (("ctx", 200, 1), ("close", 60, 4)):
                r0 = int(np.clip(round(mid[0]) - S // 2, 0, max(H - S, 0)))
                c0 = int(np.clip(round(mid[1]) - S // 2, 0, max(Wd - S, 0)))
                cr = tone[r0:r0 + S, c0:c0 + S].copy()
                cr = cv2.resize(cr, (cr.shape[1] * sc, cr.shape[0] * sc), interpolation=cv2.INTER_NEAREST) if sc > 1 else cr
                cr = np.ascontiguousarray(cr[..., ::-1])
                P = lambda v: (int(round((v[1] - c0 + 0.5) * sc - 0.5)), int(round((v[0] - r0 + 0.5) * sc - 0.5)))
                ha, hb = int(float(q.get("half_a", q["half"]))), int(float(q.get("half_b", q["half"])))
                cv2.line(cr, P(a_), P(b_), (255, 255, 255), 1, cv2.LINE_AA)
                fs, th_ = (0.55, 1) if sc == 1 else (0.9, 2)
                for v, h, col, txt in ((a_, ha, (80, 220, 80), "A"), (b_, hb, (220, 80, 220), "B")):
                    x, y = P(v)
                    cv2.rectangle(cr, (x - h * sc, y - h * sc), (x + h * sc, y + h * sc), col, 2 if sc > 1 else 1)
                    # label outside the patch, on the side away from the other patch, with a dark outline
                    o_ = np.array(P(a_ if txt == "B" else b_), float)
                    d_ = np.array([x, y], float) - o_
                    d_ = d_ / max(np.linalg.norm(d_), 1e-9)
                    tw_, tht = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th_)[0]
                    lx = int(np.clip(x + d_[0] * (h * sc + 4 + tw_) - tw_ / 2, 1, cr.shape[1] - tw_ - 1))
                    ly = int(np.clip(y + d_[1] * (h * sc + 4 + tht) + tht / 2, tht + 1, cr.shape[0] - 2))
                    cv2.putText(cr, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th_ + 3, cv2.LINE_AA)
                    cv2.putText(cr, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th_, cv2.LINE_AA)
                x, y = P(ep)
                cv2.circle(cr, (x, y), 2 if sc == 1 else 4, (0, 200, 255), 1, cv2.LINE_AA)
                cv2.imwrite(str(cropdir / f"{t}_{nm}.jpg"), cr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out[t] = o
    # contour-level table (every step - material contour) for the distribution of evidence
    contours = [dict(len=int(clen[k]), D=float(cmed[k])) for k in range(1, n + 1)]
    return s, stem, out, contours


def cmd_compute(a):
    key = json.loads((OUT / "key.json").read_text())["key"]
    need = {}
    for v in key.values():
        need.setdefault((v["set"], v["image"]), set()).add(v["t"])
    jobs = []
    for s, _ in SETS:
        cfg = W.set_config(s)
        jobs += [(s, st, need.get((s, st), set())) for st in cfg["stems"]]
    res = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for s, st, o, cons in ex.map(_image, jobs):
            res[f"{s}|{st}"] = dict(pairs=o, contours=cons)
            print("computed", s, st, len(o), "pairs", flush=True)
    (OUT / "per_pair.json").write_text(json.dumps(res))


def load_all():
    R = {r["t"]: r for r in load_desc()}
    PP = json.loads((OUT / "per_pair.json").read_text())
    for k, v in PP.items():
        for t, o in v["pairs"].items():
            R[t].update(o)
    E = {e["t"]: e for e in json.loads((C.OUT / "study1b" / "cues.json").read_text())["pairs"]}
    m2f = json.loads((C.OUT / "models" / "mask2former" / "pair_cues.json").read_text())["pairs"]
    for t, r in R.items():
        r["z"], r["p"] = (E[t]["z"], E[t]["p"]) if t in E else (None, None)
        r["m2f_a"], r["m2f_b"] = m2f.get(t, {}).get("m2f_label_a"), m2f.get(t, {}).get("m2f_label_b")
    K = json.loads((OUT / "key.json").read_text())
    return R, K, PP


# ---------------------------------------------------------------- item 3: arm B mechanism trace
STAGE_MAP = {"fine NMS: no peak above lo": None, "coarse hysteresis": "hysteresis (coarse)", "coarse min length": "min length (coarse)",
             "fine min length": "min length (fine)", "no coarse candidate": "coarse gating", "kept: material edge at the boundary": None}


def lost_stage(r):
    st = r.get("supp_stage")
    if st == "fine NMS: no peak above lo":
        return "no candidate (fine strength < lo)" if r["fine_D"] < LO else "NMS displaced"
    if st == "kept: material edge at the boundary":
        return "subtraction offset > 2 px" if (r.get("mat_offset") is not None and r["mat_offset"] > 2) else "material edge kept, offset <= 2 px (other)"
    return STAGE_MAP.get(st, str(st))


def groove_in_windows(r):
    """Groove pixels inside the half-disk windows at the boundary: any groove position t (dip_edges) with
    guard < |t - edge_pos| <= radius. Fine scale: guard 1.5, radius 4 px; coarse (half resolution): guard 1.0, radius 6
    half-res px = 2 and 12 full-res px. None if no dip."""
    if not r.get("dip_edges") or r.get("dip_width") is None:
        return None, None
    e0, e1 = r["dip_edges"]
    te = r["edge_pos"]
    ts = np.arange(e0, e1 + 1e-9, 0.25)
    d = np.abs(ts - te)
    return bool(((d > 1.5) & (d <= 4)).any()), bool(((d > 2.0) & (d <= 12)).any())


def arms_of(K, R):
    """Arm per pair from key.json v2: A (with weak flag), B; anchors and controls excluded."""
    return {v["t"]: ("A" if v["arm"] == "A" else "B") for v in K["key"].values() if v["arm"] in ("A", "B")}


B_SUBSETS = (("(a) all arm B cases", lambda r: True),
             ("(b) without the nearest-step-pixel (on-segment) linkages", lambda r: r.get("ev_link") != "on segment"),
             ("(c) without P-PATCH and P-REMOTE (primary class)", lambda r: r.get("class") not in ("P-PATCH", "P-REMOTE")))


def trace_table(X, title):
    from collections import Counter
    c = Counter(lost_stage(r) for r in X)
    wsum = lambda Y: sum(r["w4"] for r in Y)
    L = [f"### {title} ({len(X)} cases; harmful {sum(r['harm_weight'] for r in X)})", "",
         "| stage | cases | harmful | latent | share (\\|s\\|-weighted) | median fine D zone / at step | median coarse D zone / at step | median NMS displacement (px) | median offset (px) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for st, k in c.most_common():
        Y = [r for r in X if lost_stage(r) == st]
        med = lambda key: (f"{np.median([r[key] for r in Y if r.get(key) is not None]):.1f}" if any(r.get(key) is not None for r in Y) else "–")
        L.append(f"| {st} | {k} | {sum(r['harm_weight'] for r in Y)} | {sum(not r['harm_weight'] for r in Y)} | {wsum(Y) / max(wsum(X), 1e-12):.2f} | "
                 f"{med('fine_D')} / {med('step_fine')} | {med('coarse_D')} / {med('step_coarse')} | {med('nms_disp_px')} | {med('mat_offset')} |")
    gi = [groove_in_windows(r) for r in X]
    dk = [r for r in X if r.get("dark_dip")]
    L += ["", f"Grooves: {len(dk)} cases carry a dark-dip (groove) flag; groove pixels inside the half-disk windows (any dip): "
          f"fine {sum(1 for g in gi if g[0])} / {sum(1 for g in gi if g[0] is not None)}, coarse {sum(1 for g in gi if g[1])} / {sum(1 for g in gi if g[1] is not None)}; "
          f"among groove-flagged cases: fine {sum(1 for r in dk if groove_in_windows(r)[0])} / {len(dk)}, coarse {sum(1 for r in dk if groove_in_windows(r)[1])} / {len(dk)}.", ""]
    off = wsum([r for r in X if lost_stage(r) == "subtraction offset > 2 px"]) / max(wsum(X), 1e-12)
    return L, off


def cmd_trace(a):
    DOC.mkdir(parents=True, exist_ok=True)
    R, K, _ = load_all()
    arm = arms_of(K, R)
    B = [R[t] for t, v in arm.items() if v == "B"]
    L = ["# Study 3, item 3: arm B mechanism trace (chromatic misses: confused m pairs with chroma evidence present)", "",
         "Automatic, per case, from the frozen material detector's own stages (walkthrough cache, which reproduces the detector "
         "bit-exactly). Definitions: `precision_char.py` (`lost_stage`, `groove_in_windows`). Fine / coarse strength: max over the "
         "edge zone (located edge ± 2 px along the segment, 1 px band) and at the step − material pixel linked to the pair (item 4's "
         "link). NMS displacement: distance from the located edge point to the nearest fine NMS peak above lo. Offset: step − material "
         "pixels at the boundary to the nearest material edge (desc mat_offset). **Anchors are excluded** from every count and share "
         "(owner, 2026-11-13; they are listed separately in `anchors.md`).", ""]
    offs = {}
    for sub, f in B_SUBSETS:
        L += [f"## {sub}", ""]
        for scope, sel in (("dev (discovery)", "dev"), ("the 15 (confirmation)", "heldout"), ("pooled", None)):
            X = [r for r in B if (sel is None or r["set"] == sel) and f(r)]
            T, off = trace_table(X, scope)
            L += T
            offs[(sub, scope)] = (off, len(X))
    L += ["## Does the 'subtraction offset > 2 px' share change? (|s|-weighted share of the subset's cases)", "",
          "| subset | dev | the 15 | pooled |", "|---|---|---|---|"]
    for sub, _ in B_SUBSETS:
        L.append(f"| {sub} | " + " | ".join(f"{offs[(sub, sc)][0]:.2f} ({offs[(sub, sc)][1]})" for sc in ("dev (discovery)", "the 15 (confirmation)", "pooled")) + " |")
    cols = ["set", "image", "t", "class", "harm_weight", "ev_link", "stage", "fine_D", "coarse_D", "step_fine", "step_coarse", "supp_fine_peak",
            "nms_disp_px", "coarse_cand_zone", "mat_offset", "final_dist_px", "dark_dip", "dip_depth", "dip_width", "groove_in_fine_windows",
            "groove_in_coarse_windows", "D_pair", "chroma_gap", "ev_contour_D"]
    rows = []
    for r in sorted(B, key=lambda r: (r["set"] != "dev", r["image"], r["t"])):
        g = groove_in_windows(r)
        rows.append({**{k: r.get(k) for k in cols}, "stage": lost_stage(r), "groove_in_fine_windows": g[0], "groove_in_coarse_windows": g[1]})
    with open(DOC / "trace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fx = lambda v, d=1: "–" if v is None else (("yes" if v else "no") if isinstance(v, bool) else f"{v:.{d}f}" if isinstance(v, float) else str(v))
    L += ["", "## Per case (also `trace.csv`)", "",
          "| set | image | pair | class | harm | link | stage | fine D zone / step | coarse D zone / step | fine peak | NMS disp. | offset | groove (depth, width) | groove in fine / coarse windows | pair D |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        gv = "–" if x["dip_width"] is None else f"{'yes' if x['dark_dip'] else 'dip'} ({x['dip_depth']:.2f}, {fx(x['dip_width'])})"
        L.append(f"| {'dev' if x['set'] == 'dev' else '15'} | {x['image']} | {x['t']} | {x['class']} | {'harmful' if x['harm_weight'] else 'latent'} | {x['ev_link']} | "
                 f"{x['stage']} | {fx(x['fine_D'])} / {fx(x['step_fine'])} | {fx(x['coarse_D'])} / {fx(x['step_coarse'])} | "
                 f"{fx(x['supp_fine_peak'])} | {fx(x['nms_disp_px'])} | {fx(x['mat_offset'])} | {gv} | "
                 f"{fx(x['groove_in_fine_windows'])} / {fx(x['groove_in_coarse_windows'])} | {x['D_pair']:.1f} |")
    rd = DOC / "trace.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "trace.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12] + [l for l in L if l.startswith("| (")]))


# ---------------------------------------------------------------- item 4: evidence at the step
def cmd_evidence(a):
    DOC.mkdir(parents=True, exist_ok=True)
    R, K, PP = load_all()
    arm = arms_of(K, R)
    weak = {v["t"] for v in K["key"].values() if v["arm"] == "A" and v.get("weak")}
    L = ["# Study 3, item 4: chroma-gap evidence at the step, aggregated over each step − material contour (descriptive, no rule)", "",
         "Per step − material pixel: both sides sampled along the L₂ luminance normal at 3–6 px (the ±2 px transition excluded), "
         "log-RGB means, Δ = side⁺ − side⁻, pixel ISD u: chroma gap = max(|Δ⊥| − 0.06 |Δ∥|, 0), in floor units D = gap / 0.03 "
         "(the pair chroma gap's formula). Contour evidence = the median over the contour's pixels (8-connected). Each pair "
         "takes the contour of the step − material pixel nearest its located edge (≤ 3 px: \"at edge\"); otherwise the "
         "step − material pixel on the A–B segment (1.5 px band) nearest the edge along it (\"on segment\", e.g. P-PATCH / P-OFFSET "
         "confusions away from the boundary); pairs with neither are counted as missing. Thresholds shown: the detector's own lo = 2 "
         "and hi = 4. **Anchors excluded**; arm A includes the weak-evidence pairs (2 ≤ pair D < 4; WEAK, owner 2026-11-13).", ""]
    q = lambda v: " / ".join(f"{x:.1f}" for x in np.percentile(v, [10, 25, 50, 75, 90])) if len(v) else "–"

    def row(nm, Y):
        v = [r["ev_contour_D"] for r in Y if r.get("ev_contour_D") is not None and np.isfinite(r["ev_contour_D"])]
        f2 = f"{np.mean(np.array(v) >= LO):.3f} ({int(np.sum(np.array(v) >= LO))})" if v else "–"
        f4 = f"{np.mean(np.array(v) >= HI):.3f} ({int(np.sum(np.array(v) >= HI))})" if v else "–"
        return f"| {nm} | {len(v)} | {len(Y) - len(v)} | {q(v)} | {f2} | {f4} |"
    hdr = ["| group | with a contour | missing | contour D: p10 / p25 / median / p75 / p90 | share ≥ 2 (n) | share ≥ 4 (n) |", "|---|---|---|---|---|---|"]
    for scope, sel in (("dev (discovery)", "dev"), ("the 15 (confirmation)", "heldout"), ("pooled", None)):
        Rs = [r for r in R.values() if sel is None or r["set"] == sel]
        L += [f"## {scope}", ""] + hdr
        for sub, f in B_SUBSETS:
            L.append(row(f"arm B {sub}", [r for r in Rs if arm.get(r["t"]) == "B" and f(r)]))
        L.append(row("arm A (colour-blind), all incl. WEAK", [r for r in Rs if arm.get(r["t"]) == "A"]))
        L.append(row("arm A, WEAK only (2 ≤ pair D < 4)", [r for r in Rs if r["t"] in weak]))
        for g in ("i", "b"):
            for k, (lo, hi) in enumerate(DBINS):
                L.append(row(f"{g} pairs, |dpar| {lo}–{hi if hi < 99 else '∞'} (excl. 084)", [r for r in Rs if r["type"] == g and lo <= abs(r["dpar"]) < hi and r["image"] != GLOSSY]))
            L.append(row(f"{g} pairs, all (excl. 084)", [r for r in Rs if r["type"] == g and r["image"] != GLOSSY]))
        if sel in (None, "dev"):
            for g in ("i", "b"):
                L.append(row(f"glossy 084: {g} pairs", [r for r in Rs if r["type"] == g and r["image"] == GLOSSY]))
            L.append(row("glossy 084: arm B cases", [r for r in Rs if arm.get(r["t"]) == "B" and r["image"] == GLOSSY]))
        S = [r for r in Rs if r["type"] in ("i", "b") and r.get("ev_contour_D") is not None]
        L += ["", "Separation (contour evidence ≥ threshold): arm-B misses separated / real shadows (i + b with a linked contour) flagged:", ""]
        for sub, f in B_SUBSETS:
            Bc = [r for r in Rs if arm.get(r["t"]) == "B" and f(r) and r.get("ev_contour_D") is not None]
            for thr in (LO, HI):
                L.append(f"- {sub}, ≥ {thr:g}: arm B {sum(r['ev_contour_D'] >= thr for r in Bc)} of {len(Bc)} "
                         f"(harmful {sum(r['ev_contour_D'] >= thr and r['harm_weight'] for r in Bc)} of {sum(r['harm_weight'] for r in Bc)}); "
                         f"real shadows flagged {sum(r['ev_contour_D'] >= thr for r in S)} of {len(S)} "
                         f"(|s|-weighted {sum(r['w4'] for r in S if r['ev_contour_D'] >= thr) / max(sum(r['w4'] for r in S), 1e-12):.3f})")
        L.append("")
    allc = [c for v in PP.values() for c in v["contours"]]
    L += ["## All step − material contours (every contour, unweighted)", "", "| contour length | contours | D: p10 / p25 / median / p75 / p90 | share ≥ 2 | share ≥ 4 |", "|---|---|---|---|---|"]
    for lo, hi in ((1, 16), (16, 64), (64, 10 ** 9)):
        v = [c["D"] for c in allc if lo <= c["len"] < hi and np.isfinite(c["D"])]
        L.append(f"| {lo}–{hi - 1 if hi < 10 ** 9 else '∞'} px | {len(v)} | {q(v)} | {np.mean(np.array(v) >= LO):.3f} | {np.mean(np.array(v) >= HI):.3f} |")
    rd = DOC / "evidence.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "evidence.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- items 1, 2, 5: review package
FORM = [
    ("structure", "Physical structure", ["panel seam", "trim", "frame", "sign", "paint marking", "brick-mortar", "tile tone",
                                         "recess or corner shading", "attached shadow", "reflection edge", "vegetation or texture boundary",
                                         "object / occlusion boundary", "other"]),
    ("metal_glass", "Bare metal or glass on either side", ["yes", "no", "unsure"]),
    ("label", "Label check", ["true material under the same light", "material + geometry (different objects or orientations)",
                              "shading or attached shadow", "cast shadow", "reflection", "unsure"]),
    ("groove", "Groove or seam at the boundary", ["yes", "no", "unsure"]),
    ("sharp", "Boundary", ["sharp", "diffuse", "unsure"]),
    ("plane", "Same plane on both sides", ["yes", "no", "unsure"]),
    ("orient", "Orientation vs the scene's structural directions", ["aligned (along a structural direction)", "oblique (along none)", "curved / irregular", "unsure"]),
    ("repeat", "Repetition or closure", ["repeated", "closed shape", "both", "neither", "unsure"]),
    ("occluder", "Visible occluder", ["yes", "no", "unsure", "n/a (outline of an object or material region)"]),
    ("dark_sun", "Darker side in direct sunlight", ["yes", "no", "unsure"]),
    ("dark_mat_shadow", "Darker side's material visible in shadow elsewhere", ["yes", "no", "unsure"]),
    ("bright_vs_sun", "Brighter side brighter than any sunlit surface of the darker side's material", ["yes", "no", "unsure"]),
]
# help per field (REVIEW_GUIDE.md is the long form); examples are anchors (t, caption)
EX = {"paint": ("1794166666312", "076: white crosswalk paint on asphalt, both lit"), "frame": ("1794166726029", "076: frame / sticker border on the signal box"),
      "grass": ("1794167608397", "080: green / dry-yellow grass, both lit"), "tile": ("1794167680811", "080: tile tone change on the planter wall"),
      "base": ("1794166588871", "076: signal-box base against the plinth (one object in front of another)")}
HELP = {
    "structure": ("What physical thing makes the boundary at the located edge (yellow ring)? Pick the most specific option.",
                  ["Paint marking: paint on a surface (road or kerb paint). Sign: a sign or label face. Frame / trim: a border, moulding or "
                   "edge strip of an object. Panel seam: the joint between two panels. Brick-mortar / tile tone: masonry or tile pattern.",
                   "Recess or corner shading / attached shadow: the surface turns away from the light (no separate occluder).",
                   "Object / occlusion boundary: one object in front of another (outline of a box, pole, kerb top against road).",
                   "If two apply (a frame that is also a seam), pick the one that explains the colour or brightness change; mention the other in the note.",
                   "Bare metal or glass is a separate flag below, not a structure."], ["frame", "paint", "base"]),
    "metal_glass": ("Is either side bare (unpainted) metal, chrome or glass?", ["Painted metal counts as paint: answer no.",
                    "Answer yes if either patch, or the surface right at the boundary, is bare metal or glass."], []),
    "label": ("What really causes the change between A and B?",
              ["True material under the same light: different materials, same illumination state AND similar surface orientation on both sides.",
               "Material + geometry: different objects or surface orientations (a box face vs the pavement, a wall vs the ground).",
               "Shading or attached shadow: the same surface turning away from the light. Cast shadow: an occluder blocks the light on one side.",
               "Reflection: a specular highlight or mirrored scene on one side.",
               "If both a material change and a cast shadow coincide, pick cast shadow and note the material change."], ["paint", "base"]),
    "groove": ("Is there a groove, joint or seam line exactly at the boundary?", ["A thin dark line (crack, joint, panel gap) counts as yes.",
               "A wide shadow band is not a groove."], ["frame"]),
    "sharp": ("Sharp: the change happens within about 2 px at the close crop's scale. Diffuse: a gradual transition (a soft shadow edge, a blurred mark).", [], []),
    "plane": ("Are A and B on the same flat surface?", ["Same plane = same surface and orientation (both on the road, both on one wall face).",
              "A kerb top vs the road, or a box face vs the pavement, is no."], ["paint", "base"]),
    "orient": ("Does the boundary run along a structural direction of that part of the scene?",
               ["Aligned: along any structural direction there: facade horizontals and verticals, stair or ramp slope, rails, kerbs, "
                "paving and road axes.", "Oblique: along none of them (typical of cast shadows, whose direction follows the sun).",
                "Curved / irregular: no straight run over the close crop."], ["paint", "grass"]),
    "repeat": ("Repetition or closure of the boundary in the context crop.", ["Repeated: parallel copies of the same edge nearby (stripes, tiles, "
               "panel seams, rails).", "Closed shape: the boundary closes on itself around a region (a sign, a patch, a manhole).",
               "Both: repeated closed shapes (tiles)."], ["tile", "paint"]),
    "occluder": ("For shadow-like edges: is there an object in view that could cast this edge?", ["Yes / no / unsure for shadow-like edges.",
                 "n/a: the edge is the outline of an object or of a material region, so the question does not apply."], ["base"]),
    "dark_sun": ("Is the darker side (shown above) in direct sunlight?", ["Direct sunlight: lit by the sun, not in a cast shadow or turned away.",
                 "Compare with nearby surfaces you are sure are sunlit."], ["paint"]),
    "dark_mat_shadow": ("Can you see the darker side's material in shadow somewhere else in the context crop?",
                        ["Yes if the same material appears in a clear cast shadow elsewhere, so you can compare its shadowed look."], []),
    "bright_vs_sun": ("Is the brighter side brighter than any sunlit surface of the darker side's material?",
                      ["Yes means the brighter side cannot be the darker material in sun: a material change.",
                       "Unsure if no sunlit sample of the darker material is visible."], []),
}
PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Precision review</title><style>
:root{--bg:#141414;--panel:#1f1f1f;--fg:#e6e6e6;--dim:#9a9a9a;--acc:#ffcc00;--ok:#2e7d32}
html,body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
#bar{position:sticky;top:0;z-index:2;background:var(--panel);padding:6px 10px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;border-bottom:1px solid #333}
#bar button,#bar label{font:inherit}
#main{display:flex;gap:14px;padding:10px;flex-wrap:wrap}
.imgs{display:flex;flex-direction:column;gap:8px}
.imgs img{display:block;image-rendering:pixelated;border:1px solid #333}
.info{min-width:280px;max-width:420px}
.info table{border-collapse:collapse;font-size:13px}.info td{padding:2px 6px;border-bottom:1px solid #2a2a2a;vertical-align:top}
.info td:first-child{color:var(--dim)}
form{min-width:320px;max-width:480px}
fieldset{border:1px solid #333;margin:0 0 6px;padding:4px 8px}legend{color:var(--acc);font-size:13px}
.q{margin-left:6px;font:12px system-ui;padding:0 6px;cursor:pointer}.help{display:none;background:#101820;border:1px solid #2c4a66;padding:6px;margin:4px 0;font-size:12.5px}
.help.on{display:block}.help ul{margin:4px 0 4px 16px;padding:0}.help img{image-rendering:pixelated;border:1px solid #333;margin:4px 6px 0 0}
.dark{color:#ffcc00;font-weight:600}
fieldset label{display:inline-block;margin:1px 8px 1px 0;font-size:13px}
textarea{width:100%;height:60px;background:#111;color:var(--fg);border:1px solid #333;font:inherit}
.done{color:var(--ok)}svg text{fill:var(--dim);font-size:10px}
</style></head><body>
<div id="bar"><b id="ttl"></b><span id="pos"></span><span id="cnt"></span>
<button id="prev">◀ prev (←)</button><button id="next">next (→)</button><button id="nextun">next unreviewed (n)</button>
<a href="../../../REVIEW_GUIDE.md" style="color:#8cf">guide</a><button id="csv">export CSV</button><button id="save">save JSON</button><label>load JSON <input type="file" id="load" accept=".json"></label></div>
<div id="main"><div class="imgs"><img id="ctx" width="300" height="300" alt="context crop"><img id="close" width="300" height="300" alt="close crop"></div>
<div class="info"><table id="tab"></table><div id="prof"></div></div><form id="f"></form></div>
<script>
"use strict";
const D = __DATA__, KEY = D.key, $ = id => document.getElementById(id);
let S = {i: 0, rec: {}};
try { const st = JSON.parse(localStorage.getItem(KEY) || "null"); if (st && st.key === KEY && st.rec) S.rec = st.rec; } catch (e) {}
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify({key: KEY, rec: S.rec})); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function buildForm() {
  let h = "";
  for (const [k, lab, opts] of D.form) {
    const hp = D.help[k];
    const ex = hp ? hp[2].map(e => `<figure style="display:inline-block;margin:0"><img src="${D.ex[e][0]}" width="160"><figcaption>${esc(D.ex[e][1])}</figcaption></figure>`).join("") : "";
    const help = hp ? `<div class="help" id="help_${k}"><div>${esc(hp[0])}</div>${hp[1].length ? "<ul>" + hp[1].map(x => `<li>${esc(x)}</li>`).join("") + "</ul>" : ""}${ex}</div>` : "";
    h += `<fieldset><legend><span class="lg" data-k="${k}">${esc(lab)}</span><button type="button" class="q" data-k="${k}" aria-label="help">?</button></legend>${help}` +
         opts.map(o => `<label><input type="radio" name="${k}" value="${esc(o)}"> ${esc(o)}</label>`).join("") + "</fieldset>";
  }
  h += `<fieldset><legend>Free note</legend><textarea name="note"></textarea></fieldset>`;
  $("f").innerHTML = h;
  $("f").addEventListener("click", e => { const b = e.target.closest(".q"); if (b) $("help_" + b.dataset.k).classList.toggle("on"); });
  $("f").addEventListener("change", save1); $("f").addEventListener("input", save1);
}
function save1() {
  const it = D.items[S.i], r = {}, fd = new FormData($("f"));
  for (const [k] of D.form) r[k] = fd.get(k) || "";
  r.note = fd.get("note") || ""; r.at = new Date().toISOString();
  S.rec[it.rid] = r; persist(); count();
}
function prof(p) {
  const W = 300, H = 90, ts = p.t, n = ts.length, x = t => 4 + (t - ts[0]) / (ts[n - 1] - ts[0]) * (W - 8);
  const line = (vals, lo, hi) => vals.map((v, j) => v === null ? null : `${x(ts[j]).toFixed(1)},${(H - 6 - (v - lo) / Math.max(hi - lo, 1e-9) * (H - 14)).toFixed(1)}`).filter(Boolean).join(" ");
  const dv = p.depth.filter(v => v !== null), nv = p.normal_deg.filter(v => v !== null);
  const dlo = Math.min(...dv), dhi = Math.max(...dv), nhi = Math.max(10, ...nv);
  return `<svg width="${W}" height="${H + 14}" role="img" aria-label="depth and normal profile">
   <rect x="0" y="0" width="${W}" height="${H}" fill="#1a1a1a"/>
   <line x1="${x(0)}" x2="${x(0)}" y1="0" y2="${H}" stroke="#50dc50" stroke-dasharray="2,2"/><line x1="${x(p.L)}" x2="${x(p.L)}" y1="0" y2="${H}" stroke="#dc50dc" stroke-dasharray="2,2"/>
   <line x1="${x(p.te)}" x2="${x(p.te)}" y1="0" y2="${H}" stroke="#ffc800"/>
   <polyline fill="none" stroke="#6fb3ff" stroke-width="1.5" points="${line(p.depth, dlo, dhi)}"/>
   <polyline fill="none" stroke="#ff8a65" stroke-width="1.5" points="${line(p.normal_deg, 0, nhi)}"/>
   <text x="4" y="${H + 11}">depth (blue, ${dlo.toFixed(2)}–${dhi.toFixed(2)}); normal vs A (orange, 0–${nhi.toFixed(0)}°); A | B dashed, located edge yellow</text></svg>`;
}
function show() {
  const it = D.items[S.i];
  $("ttl").textContent = D.title; $("pos").textContent = `${S.i + 1} / ${D.items.length} — ${it.rid}`;
  $("ctx").src = it.ctx; $("close").src = it.close;
  $("tab").innerHTML = it.rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("");
  $("prof").innerHTML = prof(it.prof);
  for (const el of document.querySelectorAll(".lg")) {
    const base = D.form.find(f => f[0] === el.dataset.k)[1];
    el.innerHTML = ["dark_sun", "dark_mat_shadow", "bright_vs_sun"].includes(el.dataset.k)
      ? esc(base) + ` <span class="dark">(darker side = ${it.darker})</span>` : esc(base);
  }
  const r = S.rec[it.rid] || {};
  for (const el of $("f").elements) {
    if (el.type === "radio") el.checked = r[el.name] === el.value;
    else if (el.name === "note") el.value = r.note || "";
  }
  count();
}
function count() { const n = D.items.filter(x => S.rec[x.rid]).length; $("cnt").innerHTML = `<span class="${n === D.items.length ? "done" : ""}">reviewed ${n} / ${D.items.length}</span>`; }
function go(d) { S.i = Math.max(0, Math.min(D.items.length - 1, S.i + d)); show(); window.scrollTo(0, 0); }
function nextUn() { for (let k = 1; k <= D.items.length; k++) { const j = (S.i + k) % D.items.length; if (!S.rec[D.items[j].rid]) { S.i = j; show(); return; } } }
function dl(name, text, type) { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; a.click(); }
const stamp = () => new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
$("csv").onclick = () => {
  const cols = ["rid", "stem", "pair", ...D.form.map(f => f[0]), "note", "at"];
  const q = v => `"${String(v === undefined ? "" : v).replace(/"/g, '""')}"`;
  const lines = [cols.join(",")].concat(D.items.filter(x => S.rec[x.rid]).map(x => { const r = S.rec[x.rid];
    return [x.rid, x.stem, x.t, ...D.form.map(f => r[f[0]]), r.note, r.at].map(q).join(","); }));
  dl(`precision_review_${D.page}_${stamp()}.csv`, lines.join("\n") + "\n", "text/csv");
};
$("save").onclick = () => dl(`precision_review_${D.page}_${stamp()}.json`, JSON.stringify({key: KEY, saved_at: new Date().toISOString(), rec: S.rec}, null, 1), "application/json");
$("load").onchange = e => { const f = e.target.files[0]; if (!f) return; f.text().then(t => { const o = JSON.parse(t);
  if (o.key !== KEY) { alert("refused: this file belongs to another review page"); return; } Object.assign(S.rec, o.rec); persist(); show(); }); };
$("prev").onclick = () => go(-1); $("next").onclick = () => go(1); $("nextun").onclick = nextUn;
addEventListener("keydown", e => { if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1); else if (e.key === "n") nextUn(); });
buildForm(); show();
</script></body></html>
"""


def darker(r):
    a_, b_ = r.get("logL_A"), r.get("logL_B")
    return "–" if a_ is None or b_ is None else ("A" if a_ < b_ else "B")


def item_rows(r):
    """Fields shown per item (no harm status: kept for the merge only, owner 2026-11-13)."""
    f3 = lambda v, d=2: "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"
    dk = darker(r)
    return [("stem", r["image"]), ("pair id", r["t"]),
            ("darker side (mean log luminance A / B)", f"{dk} ({f3(r.get('logL_A'))} / {f3(r.get('logL_B'))})"),
            ("Mapillary class A / B", f"{r.get('m2f_a')} / {r.get('m2f_b')}"),
            ("z / p", f"{f3(r.get('z'))} / {f3(r.get('p'))}"), ("|dpar|", f3(abs(r["dpar"]))),
            ("transition width (10–90 %, px)", f3(r.get("width"), 1)), ("chroma gap (pair D)", f"{r['chroma_gap']:.3f} ({r['D_pair']:.1f})"),
            ("band width (fit, px)", f3(r.get("band_w_fit"), 1)), ("texture roughness A / B (log)", f"{f3(r.get('rough_A'), 3)} / {f3(r.get('rough_B'), 3)}"),
            ("depth / normal change at edge (geom_v1_1)", f"depth pct {f3(r.get('depth_pct'), 0)}; normal change {f3(r.get('normal_change_deg'), 1)}°; "
                                                          f"depth edge near: {'yes' if r.get('depth_edge_near') else 'no'}")]


def write_page(rev, R, K, rids, page, key, title):
    items = []
    for rid in rids:
        t = K["key"][rid]["t"]
        r = R[t]
        items.append(dict(rid=rid, stem=r["image"], t=t, ctx=f"crops/{t}_ctx.jpg", close=f"crops/{t}_close.jpg", rows=item_rows(r), prof=r["prof"],
                          darker=darker(r)))
    ex = {k: (f"crops/{t}_close.jpg", cap) for k, (t, cap) in EX.items()}
    data = dict(key=key, page=page, form=FORM, items=items, title=title, help=HELP, ex=ex)
    (rev / f"review_{page}.html").write_text(PAGE.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    cs = rev / "contact_sheets"
    cs.mkdir(exist_ok=True)
    for old in cs.glob(f"contact_{page}_*.png"):
        old.unlink()
    tw, th = 420, 230
    for pg in range(0, len(items), 12):
        sheet = np.full((4 * th, 3 * tw, 3), 20, np.uint8)
        for k, it in enumerate(items[pg:pg + 12]):
            x, y = (k % 3) * tw, (k // 3) * th
            sheet[y + 22:y + 222, x + 6:x + 206] = cv2.resize(cv2.imread(str(rev / it["ctx"])), (200, 200), interpolation=cv2.INTER_AREA)
            sheet[y + 22:y + 222, x + 212:x + 412] = cv2.resize(cv2.imread(str(rev / it["close"])), (200, 200), interpolation=cv2.INTER_AREA)
            cv2.putText(sheet, f"{it['rid']}  {it['stem']}  {it['t']}", (x + 6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.imwrite(str(cs / f"contact_{page}_{pg // 12 + 1:02d}.png"), sheet)
    print(f"{rev / f'review_{page}.html'}: {len(items)} items (key {key}); contact sheets {(len(items) + 11) // 12}")


def cmd_package(a):
    R, K, _ = load_all()
    if K.get("version") != 2:
        raise SystemExit("run `update` first (key.json version 2)")
    rev = OUT / "review"
    rev.mkdir(parents=True, exist_ok=True)
    O = K["order"]
    write_page(rev, R, K, O["dev"], "dev", "precision_review_v1__dev",
               "Precision review — dev (10 images; discovery) — cases and controls shuffled, unlabelled")
    write_page(rev, R, K, O["heldout"], "15", "precision_review_v1__15",
               "Precision review — the 15 (confirmation; full set) — cases and controls shuffled, unlabelled")
    # 40 % subset of the 15, stratified by arm (A incl. weak, B, anchor, control), seed 0; page order = full-page order
    rng = np.random.default_rng(0)
    pick = set()
    for st in ("A", "B", "anchor", "control"):
        ids = sorted((rid for rid in O["heldout"] if K["key"][rid]["arm"] == st), key=lambda k: int(k.split("-")[-1]))
        k = int(round(0.4 * len(ids)))
        pick |= {ids[i] for i in rng.choice(len(ids), k, replace=False)} if k else set()
    sub = [rid for rid in O["heldout"] if rid in pick]
    write_page(rev, R, K, sub, "15_subset40", "precision_review_v1__15_subset40",
               "Precision review — the 15, random 40 % subset (confirmation) — cases and controls shuffled, unlabelled")
    K["subset40_15"] = sub
    (OUT / "key.json").write_text(json.dumps(K, indent=1))
    # anchor list for the owner's confirmation
    ad = OUT / "anchors"
    ad.mkdir(exist_ok=True)
    rows = []
    for rid, v in sorted(K["key"].items(), key=lambda kv: (kv[1].get("anchor", ""), kv[1]["t"])):
        if v["arm"] != "anchor":
            continue
        r = R[v["t"]]
        for nm in ("ctx", "close"):
            src = rev / "crops" / f"{v['t']}_{nm}.jpg"
            (ad / src.name).write_bytes(src.read_bytes())
        rows.append(dict(anchor=v["anchor"], rid=rid, image=r["image"], t=v["t"], confused=v.get("confused"), arm_if_not_anchor=v.get("arm_base"),
                         primary_class=r.get("class"), angle_class=r["angle_class"], det_class=r["det_class"], D_pair=round(r["D_pair"], 2),
                         m2f=f"{r.get('m2f_a')} / {r.get('m2f_b')}", confirmed=""))
    with open(ad / "anchors.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hd = "".join(f"<tr><td>{x['anchor']}</td><td>{x['rid']}<br>{x['image']}<br>{x['t']}</td><td>confused: {x['confused']}<br>arm if not anchor: "
                 f"{x['arm_if_not_anchor']}<br>class: {x['primary_class']}<br>{x['angle_class']}, {x['det_class']} (D {x['D_pair']})<br>Mapillary: {x['m2f']}</td>"
                 f"<td><img src='{x['t']}_ctx.jpg' width='200'></td><td><img src='{x['t']}_close.jpg' width='240'></td></tr>" for x in rows)
    (ad / "anchors.html").write_text("<!doctype html><meta charset='utf-8'><title>Study 3 anchors</title><style>body{background:#141414;color:#e6e6e6;"
                                     "font:13px system-ui;margin:16px}td{padding:4px 8px;border-bottom:1px solid #333;vertical-align:top}</style>"
                                     f"<h1>Study 3 anchors ({len(rows)}): please confirm</h1><p>Reply with any to drop or relabel; anchors.csv has an empty "
                                     f"'confirmed' column.</p><table>{hd}</table>", encoding="utf-8")
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "anchors.md").write_text("# Study 3 anchors (excluded from all arm counts and shares)\n\nCrops: `outputs/precision_char/anchors/anchors.html`.\n\n"
                                    "| anchor | review id | image | pair | confused | arm if not anchor | primary class | angle / chroma class | Mapillary A / B |\n|---|---|---|---|---|---|---|---|---|\n" +
                                    "".join(f"| {x['anchor']} | {x['rid']} | {x['image']} | {x['t']} | {x['confused']} | {x['arm_if_not_anchor']} | {x['primary_class']} | "
                                            f"{x['angle_class']}, {x['det_class']} (D {x['D_pair']}) | {x['m2f']} |\n" for x in rows))
    print("anchors:", ad / "anchors.html", len(rows))
    print("open in a browser (from Windows):", PJ.to_windows(rev))


def cmd_merge(a):
    """Join exported review CSVs (any of the pages) with the key, harm status and descriptors -> review_merged.csv."""
    R, K, _ = load_all()
    rows = {}
    for f in sorted((OUT / "review" / "exports").glob("*.csv")) if not a.files else a.files:
        for x in csv.DictReader(open(f)):
            rows[x["rid"]] = dict(x, source=Path(f).name)
    out = []
    for rid, x in rows.items():
        v = K["key"][rid]
        r = R[v["t"]]
        out.append(dict(x, arm=v["arm"], weak=v.get("weak", ""), anchor=v.get("anchor", ""), matched_to=v.get("matched_to", ""), type=r["type"],
                        primary_class=r.get("class"), det_class=r["det_class"], harmful=r.get("harm_weight"), sm_relaxes=r.get("w_illum_lt05"),
                        geometry_covers=r.get("geom_zone"), dpar=r["dpar"], D_pair=r["D_pair"], z=r.get("z"), ev_contour_D=r.get("ev_contour_D")))
    if not out:
        raise SystemExit("no exported CSVs found (put them in outputs/precision_char/review/exports/ or pass them as arguments)")
    with open(OUT / "review_merged.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), "rows ->", OUT / "review_merged.csv")


# ---------------------------------------------------------------- item 6: arm-B what-if (mask changes)
EV_THR, PAR_DIST, PAR_ANG, ORI_WIN = 4.0, 4.0, 20.0, 9


def evidence_px(mask, lp, isd, L2):
    """Per mask pixel: chroma-gap evidence D (sides at 3-6 px along the L2 normal; item 4's formula). NaN elsewhere."""
    rr, cc = np.nonzero(mask)
    out = np.full(mask.shape, np.nan)
    if not len(rr):
        return out
    gy, gx = np.gradient(L2)
    g = np.hypot(gy[rr, cc], gx[rr, cc]) + 1e-12
    ny, nx = gy[rr, cc] / g, gx[rr, cc] / g
    side = {}
    for sg in (1, -1):
        acc = 0
        for d in (3, 4, 5, 6):
            acc = acc + np.stack([ndi.map_coordinates(lp[..., k], [rr + sg * d * ny, cc + sg * d * nx], order=1, mode="nearest") for k in range(3)], 1)
        side[sg] = acc / 4
    dd = side[1] - side[-1]
    u = isd[rr, cc]
    par = (dd * u).sum(1)
    perp = np.sqrt(np.maximum((dd * dd).sum(1) - par ** 2, 0))
    out[rr, cc] = np.maximum(perp - ALPHA * np.abs(par), 0) / FLOOR
    return out


def orientation(mask, win=ORI_WIN):
    """Principal direction (radians, mod pi) of the mask's own pixels in a win x win window (box-filter moments)."""
    m = mask.astype(np.float64)
    H, Wd = m.shape
    yy, xx = np.mgrid[0:H, 0:Wd].astype(np.float64)
    bf = lambda a: cv2.boxFilter(a, -1, (win, win), normalize=False, borderType=cv2.BORDER_CONSTANT)
    n = bf(m) + 1e-12
    my, mx = bf(m * yy) / n, bf(m * xx) / n
    syy, sxx, sxy = bf(m * yy * yy) / n - my ** 2, bf(m * xx * xx) / n - mx ** 2, bf(m * xx * yy) / n - mx * my
    return (0.5 * np.arctan2(2 * sxy, sxx - syy)) % np.pi       # angle of the major axis in (x, y)


def variant_i(mask, D):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if not n:
        return mask.copy(), 0
    med = ndi.median(np.nan_to_num(D, nan=0.0), lab, index=np.arange(1, n + 1))
    drop = np.concatenate([[False], np.asarray(med) >= EV_THR])
    return mask & ~drop[lab], int(drop.sum())


def variant_ii(mask, mat, D):
    """Drop contour sections that have a parallel material contour (nearest material pixel within 4 px, orientation
    difference < 20 deg) AND section evidence (median D over the section) >= 4. Section = an 8-connected run of such
    pixels within the mask."""
    if not mat.any() or not mask.any():
        return mask.copy(), 0
    dist, (ir, ic) = ndi.distance_transform_edt(~mat, return_indices=True)
    om, ot = orientation(mask), orientation(mat)
    dth = np.abs(((om - ot[ir, ic]) + np.pi / 2) % np.pi - np.pi / 2)
    cand = mask & (dist <= PAR_DIST) & (np.degrees(dth) < PAR_ANG)
    lab, n = ndi.label(cand, structure=np.ones((3, 3)))
    if not n:
        return mask.copy(), 0
    med = ndi.median(np.nan_to_num(D, nan=0.0), lab, index=np.arange(1, n + 1))
    drop = np.concatenate([[False], np.asarray(med) >= EV_THR])
    return mask & ~drop[lab], int(drop.sum())


def _variants_image(job):
    cv2.setNumThreads(1)
    import importance as IM
    import candidates_v2 as CV
    import major_edges as MJ
    import validation as V
    import make_benchmark as MB
    import walkthrough_h35 as WH
    s, stem = job
    cfg = W.set_config(s)
    desc = {str(r["t"]): r for r in json.loads(dict(SETS)[s].read_text())["recs"] if r["image"] == stem}
    pairs = {str(q["t"]): q for q in cfg["pairs"] if str(q["t"]) in desc}
    img = C.load_rgb(cfg["img"][stem])
    H, Wd = img.shape[:2]
    lp = C.log_rgb(img).astype(np.float64)
    isd_raw = cv2.imread(str(cfg["isd"][stem]), cv2.IMREAD_UNCHANGED)
    isd = C.unit(isd_raw.astype(np.float64))
    raw = np.load(Path(cfg["raw"]) / f"{stem}.npz")["illum"].astype(bool)
    det = np.load(Path(cfg["det"]) / f"{stem}.npz")
    sm, mat = det["illum"].astype(bool), det["material"].astype(bool)
    sp = np.load(W.CACHE / "me" / f"{stem}_supp.npz")
    me = np.load(W.CACHE / "me" / f"{stem}_me.npz")
    pre = sp["fcand"].astype(bool) & (sp["support"].astype(bool) | (me["fine"].astype(np.float32) >= 2 * W.HI))
    lab_, n_ = ndi.label(pre, structure=np.ones((3, 3)))
    ln = np.bincount(lab_.ravel(), minlength=n_ + 1)
    ln[0] = 0
    mat29 = pre & (ln >= 10)[lab_]
    h29 = raw & ~(C.dist_to(mat29) <= 2)
    gw = np.load(Path(cfg["geom"]) / f"{stem}.npz")["w"].astype(np.float32)
    regions = MB.geom_regions(gw)
    L2 = IM.smooth(IM.lum(img), 2.0).astype(np.float64)

    def h35(material):
        cand = material & (C.dist_to(raw) <= 2)
        rr, cc, rec = MJ.me_stats(img, isd_raw, cand)
        P = WH.prep(rec)
        surf, reg = WH.surfaces(P, regions, rr, cc)
        rel, _ = WH.release(P, surf, reg, WH.region_dark(img, regions), WH.CONFIGS["H35 (all constraints)"])
        return WH.released_material(material, rr, cc, rel)

    masks, info = {}, {}
    for bn, base, bmat in (("SM", sm, mat), ("H29", h29, mat29)):
        Db = evidence_px(base, lp, isd, L2)
        masks[bn] = base
        masks[f"{bn} + (i)"], info[f"{bn} + (i)"] = variant_i(base, Db)
        masks[f"{bn} + (ii)"], info[f"{bn} + (ii)"] = variant_ii(base, bmat, Db)
        m35 = h35(bmat)
        b35 = raw & ~(C.dist_to(m35) <= 2)
        masks[f"{bn} + H35"] = b35
        masks[f"{bn} + (iii)"], info[f"{bn} + (iii)"] = variant_ii(b35, m35, evidence_px(b35, lp, isd, L2))
    cells = {}
    for nm, mask in masks.items():
        wi = CV.w_illum(mask, 2.0, 1.0)
        lg = MJ.long_only(mask, 16)
        if mask.any():
            _, (ir, ic) = ndi.distance_transform_edt(~mask, return_indices=True)
            nl = lg[ir, ic]
        else:
            nl = np.zeros(mask.shape, bool)
        c = {}
        for t, r in desc.items():
            zr, zc, _, _ = V.band(pairs[t], mask.shape, r["edge_pos"])
            w_, n_l, g_ = wi[zr, zc].astype(np.float64), nl[zr, zc], gw[zr, zc] >= 0.5
            rel = w_ < 0.5
            c[t] = dict(wrel=bool(rel.any()), wrel_long=bool((rel & n_l).any()), harm=bool((rel & g_).any()),
                        relax=float(np.mean(1 - w_)) if len(w_) else 0.0, relax_long=float(np.mean((1 - w_) * n_l)) if len(w_) else 0.0)
        cells[nm] = c
    px = {nm: int(m.sum()) for nm, m in masks.items()}
    return s, stem, cells, px, info


def cstats(by_img, ks, ca, cr, reps=2000):
    """Continuous D(lambda) (study1f): delta mean relaxation on i+b - lambda delta mean relaxation (contours >= 16 px)
    on m pairs; |s|-weighted pooled ratios; image bootstrap (2000, seed 0)."""
    A = {nm: (np.zeros((len(ks), 2)), np.zeros((len(ks), 2))) for nm in ("a", "r")}
    for i, k in enumerate(ks):
        for r in by_img[k]:
            for nm, cl in (("a", ca), ("r", cr)):
                if r["type"] != "m":
                    A[nm][0][i] += (r["w4"] * cl[r["t"]]["relax"], r["w4"])
                else:
                    A[nm][1][i] += (r["w4"] * cl[r["t"]]["relax_long"], r["w4"])
    idx = np.random.default_rng(0).integers(0, len(ks), (reps, len(ks)))
    rat = lambda x: x[:, 0].sum() / max(x[:, 1].sum(), 1e-12)
    bs = lambda x: x[idx, 0].sum(1) / np.maximum(x[idx, 1].sum(1), 1e-12)
    dr, dc = rat(A["a"][0]) - rat(A["r"][0]), rat(A["a"][1]) - rat(A["r"][1])
    drb, dcb = bs(A["a"][0]) - bs(A["r"][0]), bs(A["a"][1]) - bs(A["r"][1])
    o = dict(dr=dr, dc=dc)
    for lam in (0.25, 0.5):
        o[lam] = (dr - lam * dc, *np.percentile(drb - lam * dcb, [2.5, 97.5]))
    return o


def cmd_variants(a):
    import bundle_v2 as BV
    import study1c as S1C
    import study1d as S1D
    DOC.mkdir(parents=True, exist_ok=True)
    jobs = [(s, st) for s, _ in SETS for st in W.set_config(s)["stems"]]
    cache = OUT / "variants.json"
    if cache.exists() and not a.recompute:
        V_ = json.loads(cache.read_text())
    else:
        V_ = dict(cells={}, px={}, info={})
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for s, st, cells, px, info in ex.map(_variants_image, jobs):
                for nm, c in cells.items():
                    V_["cells"].setdefault(nm, {}).update(c)
                V_["px"][f"{s}|{st}"], V_["info"][f"{s}|{st}"] = px, info
                print("variants", s, st, flush=True)
        cache.write_text(json.dumps(V_))
    cells = V_["cells"]
    Z, desc, keys, by_img = BV.dev_load()
    # check: the rebuilt SM / H29 cells reproduce study1c's zone cells (wrel)
    import study1f as S1F
    ref = {}
    for nm, base in (("SM", "SM"), ("H29", "H29")):
        rc = {}
        for k in keys:
            rc.update(S1F.eval_arm(Z[k], base, None))
        ref[nm] = sum(rc[t]["wrel"] != cells[nm][t]["wrel"] or rc[t]["wrel_long"] != cells[nm][t]["wrel_long"] for t in rc)
    scopes = (("dev", [k for k in keys if k.startswith("dev|")]), ("the 15", [k for k in keys if k.startswith("heldout|")]),
              ("pooled", keys), ("pooled excl. 084", [k for k in keys if GLOSSY not in k]))
    fm = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]{' ✓' if t[1] > 0 else ''}"
    arms = [("SM + (i)", "SM"), ("SM + (ii)", "SM"), ("SM + H35", "SM"), ("SM + (iii)", "SM"),
            ("H29", "SM"), ("H29 + (i)", "SM"), ("H29 + (ii)", "SM"), ("H29 + H35", "SM"), ("H29 + (iii)", "SM"),
            ("H29 + (i)", "H29"), ("H29 + (ii)", "H29"), ("H29 + H35", "H29"), ("H29 + (iii)", "H29"), ("H29 + (iii)", "H29 + H35"), ("SM + (iii)", "SM + H35")]
    names = {"SM": "step − material"}
    L = ["# Study 3, item 6: arm-B what-if on the 25 development images (mask changes; descriptive, nothing tuned)", "",
         "**Variants** (declared 2026-11-13; thresholds not tuned): evidence D as item 4 (per pixel; sides at 3–6 px along the L₂ "
         f"normal; D = gap / 0.03); threshold {EV_THR:g} = the material detector's hi.",
         "- **(i) evidence veto:** drop a contour (8-connected) of the base step mask if its median evidence ≥ 4.",
         f"- **(ii) proximity + evidence:** drop contour sections (8-connected runs of base-mask pixels whose nearest material-edge pixel "
         f"is ≤ {PAR_DIST:g} px away with an orientation difference < {PAR_ANG:g}°; orientation = principal axis of each mask's own pixels "
         f"in a {ORI_WIN} × {ORI_WIN} window) if the section's median evidence ≥ 4.",
         "- **(iii):** H35 (all constraints, frozen settings) releases material pixels from the base material edges first; the step mask "
         "is rebuilt from the released material (raw step − dilation 2), then (ii) with the released material as the parallel reference.",
         "- Bases: step − material (frozen material edges) and H29 (its material edges, rebuilt from the cache). All arms use the frozen "
         "soft map 2 / 1 and study1c's zones (validation band). `SM + H35` / `H29 + H35` are references for (iii).",
         f"- Check: the rebuilt step − material and H29 cells reproduce study1c's (mismatches: SM {ref['SM']}, H29 {ref['H29']}).",
         "- Metric rule (DECISIONS 2026-11-12): mask changes → **pass/fail D primary**, continuous D secondary.", ""]
    # pixels dropped
    L += ["## Pixels and contours dropped (pooled)", "", "| arm | step-mask pixels | vs base | contours / sections dropped |", "|---|---|---|---|"]
    pxs = lambda nm: sum(v[nm] for v in V_["px"].values())
    for nm, base in (("SM + (i)", "SM"), ("SM + (ii)", "SM"), ("SM + H35", "SM"), ("SM + (iii)", "SM + H35"),
                     ("H29 + (i)", "H29"), ("H29 + (ii)", "H29"), ("H29 + H35", "H29"), ("H29 + (iii)", "H29 + H35")):
        dr = sum(v.get(nm, 0) for v in V_["info"].values()) if nm in next(iter(V_["info"].values())) else "–"
        L.append(f"| {nm} | {pxs(nm)} | {pxs(nm) / max(pxs(base), 1) - 1:+.3f} vs {base} | {dr} |")
    L += ["", "## Decision statistics, pass/fail weight form (primary): D(λ) = Δrecall − λ Δconf_long; image-bootstrap CI; LOO range", "",
          "| arm | vs | scope | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI]; LOO |", "|---|---|---|---|---|---|---|"]
    for nm, ref_ in arms:
        for sc, ks in scopes:
            R_ = [r for k in ks for r in by_img[k]]
            o = S1C.stats(R_, cells[nm], cells[ref_], ks)
            l25, l5 = S1D.loo(by_img, ks, cells[nm], cells[ref_], 0.25), S1D.loo(by_img, ks, cells[nm], cells[ref_], 0.5)
            L.append(f"| {nm} | {names.get(ref_, ref_)} | {sc} | {o['dr']:+.4f} | {o['dc']:+.4f} | {fm(o[0.25])}; {l25[0]:+.4f} to {l25[1]:+.4f} | "
                     f"{fm(o[0.5])}; {l5[0]:+.4f} to {l5[1]:+.4f} |")
    L += ["", "## Continuous D(λ) (secondary): Δ mean relaxation (i+b) − λ Δ mean relaxation (m, contours ≥ 16 px)", "",
          "| arm | vs | scope | Δ(i+b) / Δ(m long) | D(0.25) | D(0.5) |", "|---|---|---|---|---|---|"]
    for nm, ref_ in arms:
        for sc, ks in scopes:
            o = cstats(by_img, ks, cells[nm], cells[ref_])
            L.append(f"| {nm} | {names.get(ref_, ref_)} | {sc} | {o['dr']:+.4f} / {o['dc']:+.4f} | {fm(o[0.25])} | {fm(o[0.5])} |")
    # recall cost by |dpar| bin and harm by class
    Rd = {r["t"]: r for r in load_desc()}
    for sc, ks in (("pooled", keys), ("pooled excl. 084", [k for k in keys if GLOSSY not in k])):
        R_ = [r for k in ks for r in by_img[k]]
        IB = [r for r in R_ if r["type"] != "m"]
        L += ["", f"## Recall cost by |dpar| bin vs step − material ({sc}; |s|-weighted share of i+b pairs relaxed under step − material and not under the arm)", "",
              "| arm | " + " | ".join(f"\\|dpar\\| {lo}–{hi if hi < 99 else '∞'}" for lo, hi in DBINS) + " | i+b total |", "|---|" + "---|" * (len(DBINS) + 1)]
        cr = cells["SM"]
        for nm in ("SM + (i)", "SM + (ii)", "SM + H35", "SM + (iii)", "H29", "H29 + (i)", "H29 + (ii)", "H29 + H35", "H29 + (iii)"):
            ca = cells[nm]
            cost = lambda Y: sum(r["w4"] for r in Y if cr[r["t"]]["wrel"] and not ca[r["t"]]["wrel"]) / max(sum(r["w4"] for r in Y), 1e-12)
            db = [cost([r for r in IB if np.isfinite(Rd[r["t"]]["dpar"]) and lo <= abs(Rd[r["t"]]["dpar"]) < hi]) for lo, hi in DBINS]
            L.append(f"| {nm} | " + " | ".join(f"{x:.3f}" for x in db) + f" | {cost(IB):.3f} |")
        M_ = [r for r in R_ if r["type"] == "m" and Rd[r["t"]].get("failure") == "precision"]
        cls = sorted({Rd[r["t"]]["class"] or "–" for r in M_}, key=lambda c: -sum(r["w4"] for r in M_ if (Rd[r["t"]]["class"] or "–") == c and cr[r["t"]]["harm"]))
        L += ["", f"## Weight-rule harm by primary class ({sc}): |s|-weighted harm under step − material → arm (removed share)", "",
              "| arm | " + " | ".join(f"{c} (n {sum(1 for r in M_ if (Rd[r['t']]['class'] or '–') == c and cr[r['t']]['harm'])})" for c in cls) + " | all |",
              "|---|" + "---|" * (len(cls) + 1)]
        for nm in ("SM + (i)", "SM + (ii)", "SM + H35", "SM + (iii)", "H29", "H29 + (i)", "H29 + (ii)", "H29 + H35", "H29 + (iii)"):
            ca = cells[nm]
            def rm(Y):
                h0 = sum(r["w4"] for r in Y if cr[r["t"]]["harm"])
                h1 = sum(r["w4"] for r in Y if ca[r["t"]]["harm"])
                return f"{h0:.1f} → {h1:.1f} ({(h0 - h1) / h0:+.2f})" if h0 else f"0 → {h1:.1f}"
            L.append(f"| {nm} | " + " | ".join(rm([r for r in M_ if (Rd[r['t']]['class'] or '–') == c]) for c in cls) + f" | {rm(M_)} |")
    rd = DOC / "variants.reading.md"
    if rd.exists():
        L += ["", rd.read_text().rstrip()]
    (DOC / "variants.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cases", "update", "compute", "trace", "evidence", "package", "merge", "variants"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--recompute", action="store_true", help="variants: recompute the per-image masks and cells")
    ap.add_argument("files", nargs="*", type=Path, help="merge: exported review CSVs (default: outputs/precision_char/review/exports/*.csv)")
    a = ap.parse_args()
    {"cases": cmd_cases, "update": cmd_update, "compute": cmd_compute, "trace": cmd_trace, "evidence": cmd_evidence,
     "package": cmd_package, "merge": cmd_merge, "variants": cmd_variants}[a.cmd](a)


if __name__ == "__main__":
    main()
